// The drafter's GPU kernels against the CPU reference, on tiny random models.
#include "hip/drafter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "reference.hpp"
#include "tiny_gguf.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

/// Candidates may swap places when their logits nearly tie, so scores are
/// compared by token. Returns the largest difference.
double Compare(const rocm::DraftLattice& got, const DraftReference::Block& want,
               bool* same_chain) {
  constexpr std::size_t k = rocm::kCandidates;
  double worst = 0.0;
  std::size_t at[2] = {};
  *same_chain = true;
  for (std::size_t t = 0; t + 1 < rocm::kDraftBlock; ++t) {
    const std::int32_t* a = got.candidates + t * k;
    const std::int32_t* b = &want.candidates[t * k];
    const auto find = [&](std::int32_t token, const std::int32_t* row) {
      const auto i =
          static_cast<std::size_t>(std::find(row, row + k, token) - row);
      CHECK(i < k);
      return i;
    };
    for (std::size_t p = 0; p < k; ++p) {
      const std::size_t q = t == 0 ? p
                                   : find(got.candidates[(t - 1) * k + p],
                                          &want.candidates[(t - 1) * k]);
      for (std::size_t n = 0; n < k; ++n) {
        const float x = got.scores[(t * k + p) * k + n];
        const float y = want.scores[(t * k + q) * k + find(a[n], b)];
        CHECK(std::isfinite(x));
        worst = std::max(worst, std::fabs(double{x} - y));
      }
    }
    const float* x = got.scores + (t * k + at[0]) * k;
    const float* y = &want.scores[(t * k + at[1]) * k];
    at[0] = static_cast<std::size_t>(std::max_element(x, x + k) - x);
    at[1] = static_cast<std::size_t>(std::max_element(y, y + k) - y);
    *same_chain &= a[at[0]] == b[at[1]];
  }
  return worst;
}

/// MultiplyBrain against exact sums, for partial groups and tiles.
void TestMultiplyBrain(std::uint32_t m, std::uint32_t cols,
                       std::uint32_t rows) {
  std::mt19937 random(m + cols + rows);
  std::normal_distribution<float> normal;
  const auto round = [](float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7FFF + (bits >> 16 & 1)) >> 16);
  };
  const auto widen = [](std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
  };
  std::vector<std::uint16_t> matrix(std::size_t{m} * cols), grouped(matrix);
  for (auto& value : matrix)
    value = round(normal(random));
  rocm::GroupRows(reinterpret_cast<const std::uint8_t*>(matrix.data()),
                  reinterpret_cast<std::uint8_t*>(grouped.data()), m,
                  cols / rocm::kBrainUnit, std::size_t{2} * rocm::kBrainUnit);
  const std::size_t outputs = std::size_t{rows + 1} * m;
  std::uint16_t* d_matrix = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CHECK(hipHostMalloc(&d_matrix, matrix.size() * 2) == hipSuccess);
  CHECK(hipHostMalloc(&d_x, std::size_t{rows} * cols * 4) == hipSuccess);
  CHECK(hipHostMalloc(&d_y, outputs * 4) == hipSuccess);
  std::ranges::copy(grouped, d_matrix);
  for (std::size_t i = 0; i < std::size_t{rows} * cols; ++i)
    d_x[i] = normal(random);
  std::fill_n(d_y, outputs, 12345.0F);
  rocm::MultiplyBrain(d_matrix, m, d_x, d_y, rows, cols, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  double worst = 0.0;
  for (std::size_t t = 0; t < rows; ++t) {
    for (std::size_t r = 0; r < m; ++r) {
      double sum = 0.0;
      double size = 0.0;
      for (std::size_t i = 0; i < cols; ++i) {
        const double term = double{widen(matrix[r * cols + i])} *
                            widen(round(d_x[t * cols + i]));
        sum += term;
        size += std::fabs(term);
      }
      worst = std::max(worst, std::fabs(sum - d_y[t * m + r]) / size);
    }
  }
  std::printf("bfloat16 %u x %u, %u rows: largest relative error %.2e\n", m,
              cols, rows, worst);
  // The matrix core's own sums are this coarse: about 1e-6 of the summed
  // sizes at 6,656 columns, without bias.
  CHECK(worst < 4e-6);
  for (std::size_t i = std::size_t{rows} * m; i < outputs; ++i)
    CHECK(d_y[i] == 12345.0F);
  (void)hipHostFree(d_matrix);
  (void)hipHostFree(d_x);
  (void)hipHostFree(d_y);
}

template<class T>
class Device {
public:
  explicit Device(const std::vector<T>& values) : size_(values.size()) {
    CHECK(hipMalloc(reinterpret_cast<void**>(&data), size_ * sizeof(T)) ==
          hipSuccess);
    CHECK(hipMemcpy(data, values.data(), size_ * sizeof(T),
                    hipMemcpyHostToDevice) == hipSuccess);
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] std::vector<T> Read() const {
    std::vector<T> out(size_);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), data, size_ * sizeof(T),
                    hipMemcpyDeviceToHost) == hipSuccess);
    return out;
  }
  T* data{nullptr};

private:
  std::size_t size_;
};

/// The checkpoint's vocabulary. A thread of a block of 256 takes 789 values of
/// a row, and the first 64 take one more.
constexpr std::uint32_t kVocab = 202048;
constexpr std::size_t kTop = rocm::kCandidates;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

/// Values in [-1, 1) in steps of 1/16, so that sums of a few are exact. Many
/// are equal.
std::vector<float> Noise(std::size_t count, unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_int_distribution<int> level(-16, 15);
  std::vector<float> out(count);
  for (auto& value : out)
    value = static_cast<float>(level(random)) / 16.0F;
  return out;
}

/// What TopCandidates promises: the indices of the largest values, best first
/// and the lowest index first among equals. NaN and -inf never qualify; the
/// kernel fills what is left with index 0.
std::vector<std::int32_t> TopReference(const float* row, std::size_t cols) {
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < cols; ++i) {
    if (row[i] > -kInf)
      ids.push_back(static_cast<std::int32_t>(i));
  }
  std::ranges::stable_sort(
      ids, [&](std::int32_t a, std::int32_t b) { return row[a] > row[b]; });
  ids.resize(std::min(ids.size(), kTop));
  ids.resize(kTop, 0);
  return ids;
}

/// What ArgmaxRows promises: the lowest index of the largest value. NaN and
/// -inf never win, and a row without any other value gives 0.
std::int32_t ArgmaxReference(const float* row, std::size_t cols) {
  std::int32_t best = 0;
  float top = -kInf;
  for (std::size_t i = 0; i < cols; ++i) {
    if (row[i] > top) {
      top = row[i];
      best = static_cast<std::int32_t>(i);
    }
  }
  return best;
}

std::vector<std::int32_t> TopRow(const std::vector<std::int32_t>& all,
                                 std::size_t row) {
  return {all.data() + row * kTop, all.data() + (row + 1) * kTop};
}

std::vector<std::int32_t> RunTop(const std::vector<float>& logits,
                                 std::uint32_t rows, std::uint32_t cols) {
  const Device<float> d_logits(logits);
  const Device<std::int32_t> d_best(std::vector<std::int32_t>(rows * kTop, -1));
  rocm::TopCandidates(d_logits.data, d_best.data, rows, cols, nullptr);
  return d_best.Read();
}

std::vector<std::int32_t> RunArgmax(const std::vector<float>& logits,
                                    std::uint32_t rows, std::uint32_t cols) {
  const Device<float> d_logits(logits);
  const Device<std::int32_t> d_best(std::vector<std::int32_t>(rows, -1));
  rocm::ArgmaxRows(d_logits.data, d_best.data, rows, cols, nullptr);
  return d_best.Read();
}

/// The tiny models have 16 values per row, one for a thread. Here a row has
/// 202,048: many for every thread, so the per-thread lists overflow and the
/// merge rounds run over all 256 of them. The device is compared with the
/// rules in the headers, and the first rows also with answers worked out by
/// hand.
void TestTopCandidates() {
  constexpr std::uint32_t kRows = 7;
  auto logits = Noise(std::size_t{kRows} * kVocab, 1);
  const auto at = [&](std::uint32_t row, std::uint32_t id) -> float& {
    return logits[std::size_t{row} * kVocab + id];
  };
  // 0: 15 large values spread out, the 16th largest in the last, partial pass
  // of the threads (the last id), and a 17th just below it, which is left out.
  for (std::uint32_t j = 0; j < 15; ++j)
    at(0, 5 + j * 12641) = 100.0F - static_cast<float>(j);
  at(0, kVocab - 1) = 50.0F;
  at(0, kVocab - 2) = std::nextafter(50.0F, 0.0F);
  // 1: 20 large values in one thread, so that the 17th to the 20th must be
  // dropped from its list, and the best ones come last; one value from another
  // thread among them.
  for (std::uint32_t k = 0; k < 20; ++k)
    at(1, 5 + 256 * k) = 10.0F + static_cast<float>(k);
  at(1, 7) = 32.5F;
  at(1, kVocab - 1) = 40.0F;
  // 2: 20 equal values, in one thread and in others. The 16 lowest indices
  // are the answer, in order.
  for (std::uint32_t k = 0; k < 10; ++k) {
    at(2, 3 + 256 * k) = 7.0F;
    at(2, 1000 * (k + 1)) = 7.0F;
  }
  // 3: NaN and -inf, which never qualify, and two equal +inf.
  for (const std::uint32_t id : {0U, 77U, 150000U, kVocab - 1})
    at(3, id) = kNan;
  for (const std::uint32_t id : {1U, 2U, 3U, kVocab - 2})
    at(3, id) = -kInf;
  at(3, 99999) = kInf;
  at(3, 12345) = kInf;
  // 4: fewer than 16 values above -inf. The rest of the list is index 0.
  std::fill_n(&at(4, 0), kVocab, -kInf);
  at(4, kVocab - 1) = 2.0F;
  at(4, 5) = 2.0F;
  at(4, 100) = -3.0e38F;
  at(4, 3) = kNan;
  at(4, kVocab - 8) = 3.0F;
  // 5 and 6: nothing qualifies.
  std::fill_n(&at(5, 0), kVocab, -kInf);
  std::fill_n(&at(6, 0), kVocab, kNan);

  const auto got = RunTop(logits, kRows, kVocab);
  const auto row = [&](std::uint32_t r) { return TopRow(got, r); };
  for (std::uint32_t r = 0; r < kRows; ++r) {
    if (row(r) != TopReference(&at(r, 0), kVocab))
      std::fprintf(stderr, "TopCandidates differs in row %u\n", r);
    CHECK(row(r) == TopReference(&at(r, 0), kVocab));
  }
  std::vector<std::int32_t> hand;
  for (std::int32_t j = 0; j < 15; ++j)
    hand.push_back(5 + j * 12641);
  hand.push_back(kVocab - 1);
  CHECK(row(0) == hand);  // not kVocab - 2
  CHECK(row(1)[0] == static_cast<std::int32_t>(kVocab - 1));
  CHECK(row(1)[1] == 7);
  CHECK(row(1)[2] == 5 + 256 * 19);
  CHECK(row(1)[15] == 5 + 256 * 6);
  CHECK(std::ranges::is_sorted(row(2)));
  CHECK(row(2) == (std::vector<std::int32_t>{3, 259, 515, 771, 1000, 1027, 1283,
                                             1539, 1795, 2000, 2051, 2307, 3000,
                                             4000, 5000, 6000}));
  CHECK(row(3)[0] == 12345 && row(3)[1] == 99999);
  CHECK(row(4) ==
        (std::vector<std::int32_t>{static_cast<std::int32_t>(kVocab - 8), 5,
                                   static_cast<std::int32_t>(kVocab - 1), 100,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
  CHECK(row(5) == std::vector<std::int32_t>(kTop, 0));
  CHECK(row(6) == std::vector<std::int32_t>(kTop, 0));

  // Rows narrower than a block of threads, and as wide as the list.
  for (const std::uint32_t cols : {16U, 20U, 300U, 4097U}) {
    const std::uint32_t rows = 5;
    auto small = Noise(std::size_t{rows} * cols, cols);
    small[1 * cols + cols - 1] = kNan;
    small[2 * cols + 3] = -kInf;
    std::fill_n(small.data() + 3 * cols, cols, 0.5F);
    const auto narrow = RunTop(small, rows, cols);
    for (std::uint32_t r = 0; r < rows; ++r) {
      CHECK(TopRow(narrow, r) ==
            TopReference(&small[std::size_t{r} * cols], cols));
    }
  }
  std::printf("TopCandidates at %u columns: ok\n", kVocab);
}

/// ArgmaxRows on the same kind of rows. Every thread holds many values, and
/// the answer comes from a reduction over threads.
void TestArgmaxRows() {
  constexpr std::uint32_t kRows = 12;
  auto logits = Noise(std::size_t{kRows} * kVocab, 2);
  const auto at = [&](std::uint32_t row, std::uint32_t id) -> float& {
    return logits[std::size_t{row} * kVocab + id];
  };
  at(0, 150001) = 5.0F;
  // 1: equal maxima in one thread (7 and 263), in others, and in the tail.
  for (const std::uint32_t id : {kVocab - 1, 100000U, 263U, 7U})
    at(1, id) = 9.0F;
  // 2: equal maxima without the lowest index of the first thread.
  for (const std::uint32_t id : {kVocab - 1, 100000U, 263U})
    at(2, id) = 9.0F;
  // 3: NaN before and after the best value in its thread, and in another.
  at(3, 5) = kNan;
  at(3, 5 + 256 * 300) = 5.0F;
  at(3, 5 + 256 * 700) = kNan;
  at(3, kVocab - 1) = kNan;
  // 4 and 5: nothing qualifies.
  std::fill_n(&at(4, 0), kVocab, -kInf);
  std::fill_n(&at(5, 0), kVocab, kNan);
  // 6: -inf except a NaN and one very low value.
  std::fill_n(&at(6, 0), kVocab, -kInf);
  at(6, 201000) = -3.0e38F;
  at(6, 9) = kNan;
  // 7: three equal +inf, in different threads.
  at(7, 300) = kInf;
  at(7, 20) = kInf;
  at(7, 1) = kInf;
  // 8: the only value above -inf is in the last pass of the threads.
  std::fill_n(&at(8, 0), kVocab, -kInf);
  at(8, 0) = kNan;
  at(8, kVocab - 1) = -1.0F;
  // 9: only the first value is above -inf.
  std::fill_n(&at(9, 0), kVocab, -kInf);
  at(9, 0) = 0.0F;
  // 10: all equal. 11: the last value is the largest.
  std::fill_n(&at(10, 0), kVocab, 1.0F);
  at(11, kVocab - 1) = 4.0F;

  const auto got = RunArgmax(logits, kRows, kVocab);
  for (std::uint32_t row = 0; row < kRows; ++row) {
    const auto want = ArgmaxReference(&at(row, 0), kVocab);
    if (got[row] != want)
      std::fprintf(stderr, "ArgmaxRows: row %u gives %d, not %d\n", row,
                   got[row], want);
    CHECK(got[row] == want);
  }
  const std::vector<std::int32_t> by_hand{
      150001,
      7,
      263,
      5 + 256 * 300,
      0,
      0,
      201000,
      1,
      static_cast<std::int32_t>(kVocab - 1),
      0,
      0,
      static_cast<std::int32_t>(kVocab - 1)};
  CHECK(got == by_hand);

  for (const std::uint32_t cols : {1U, 16U, 100U, 256U, 257U, 1000U}) {
    const std::uint32_t rows = 6;
    auto small = Noise(std::size_t{rows} * cols, cols);
    std::fill_n(small.data() + 1 * cols, cols, -kInf);
    std::fill_n(small.data() + 2 * cols, cols, kNan);
    std::fill_n(small.data() + 3 * cols, cols, 0.25F);
    small[4 * cols + cols - 1] = kInf;
    small[5 * cols] = kNan;
    const auto narrow = RunArgmax(small, rows, cols);
    for (std::uint32_t r = 0; r < rows; ++r)
      CHECK(narrow[r] == ArgmaxReference(&small[std::size_t{r} * cols], cols));
  }
  std::printf("ArgmaxRows at %u columns: ok\n", kVocab);
}

std::uint16_t BrainBits(float value) {
  return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

/// TopCandidates and ScoreCandidates together, as the drafter uses them: 16
/// rows, which are a block of 15 and the first row of the next. Every number
/// is a small multiple of 1/16 or of 1/2, so the sums are exact and the device
/// must give exactly what the formula gives.
void TestScoreCandidates() {
  constexpr std::uint32_t kRows = 16;
  constexpr std::uint32_t kRank = 8;
  constexpr std::size_t k = rocm::kCandidates;
  auto logits = Noise(std::size_t{kRows} * kVocab, 3);
  // Per row: 15 large values, the 16th largest in the last id and a 17th
  // just below it.
  for (std::uint32_t r = 0; r < kRows; ++r) {
    float* row = &logits[std::size_t{r} * kVocab];
    for (std::uint32_t j = 0; j < 15; ++j)
      row[5 + 101 * r + j * 12641] = 100.0F - static_cast<float>(j);
    row[kVocab - 1] = 80.0F;
    row[kVocab - 2] = std::nextafter(80.0F, 0.0F);
  }
  std::vector<std::int32_t> candidates;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const auto top = TopReference(&logits[std::size_t{r} * kVocab], kVocab);
    candidates.insert(candidates.end(), top.begin(), top.end());
  }
  const std::vector<std::int32_t> anchors{31337, 4242};

  // Transition weights, from -1 to 1 in halves, and conditions from -2 to 2.
  std::mt19937 random(4);
  std::uniform_int_distribution<int> half(-2, 2);
  std::vector<float> predecessor(std::size_t{kVocab} * kRank);
  std::vector<float> successor(predecessor.size());
  for (auto& value : predecessor)
    value = static_cast<float>(half(random)) / 2.0F;
  for (auto& value : successor)
    value = static_cast<float>(half(random)) / 2.0F;
  std::vector<float> condition(std::size_t{kRows} * kRank);
  for (auto& value : condition)
    value = static_cast<float>(half(random));
  const auto set = [&](std::vector<float>& weights, std::int32_t token,
                       float value) {
    std::fill_n(weights.data() + std::size_t(token) * kRank, kRank, value);
  };
  const auto candidate = [&](std::uint32_t row, std::uint32_t n) {
    return candidates[std::size_t{row} * k + n];
  };
  // Row 0 follows an anchor. Its 16th candidate gains 64 from the transition,
  // so it beats the first (100); the 17th would too, but is not a candidate.
  std::fill_n(condition.data(), kRank, 2.0F);
  set(predecessor, anchors[0], 2.0F);
  set(successor, kVocab - 1, 2.0F);
  set(successor, kVocab - 2, 2.0F);
  // Row 1 follows candidate p of row 0. The third candidate gains 64 after the
  // first, and loses 64 after the second, which the ninth gains instead.
  std::fill_n(condition.data() + kRank, kRank, 2.0F);
  set(predecessor, candidate(0, 0), 2.0F);
  set(predecessor, candidate(0, 1), -2.0F);
  set(successor, candidate(1, 3), 2.0F);
  set(successor, candidate(1, 9), -2.0F);
  // Row 15 opens the second block: it follows anchors[1], not row 14.
  std::fill_n(condition.data() + 15 * kRank, kRank, 2.0F);
  set(predecessor, anchors[1], 2.0F);

  std::vector<std::uint16_t> predecessor_bits;
  std::vector<std::uint16_t> successor_bits;
  for (const float value : predecessor)
    predecessor_bits.push_back(BrainBits(value));
  for (const float value : successor)
    successor_bits.push_back(BrainBits(value));

  const Device<float> d_logits(logits);
  const Device<std::int32_t> d_candidates(
      std::vector<std::int32_t>(kRows * k, -1));
  const Device<float> d_condition(condition);
  const Device<std::uint16_t> d_predecessor(predecessor_bits);
  const Device<std::uint16_t> d_successor(successor_bits);
  const Device<std::int32_t> d_anchors(anchors);
  const Device<float> d_scores(std::vector<float>(kRows * k * k, kNan));
  rocm::TopCandidates(d_logits.data, d_candidates.data, kRows, kVocab, nullptr);
  rocm::ScoreCandidates({.logits = d_logits.data,
                         .candidates = d_candidates.data,
                         .condition = d_condition.data,
                         .predecessor = d_predecessor.data,
                         .successor = d_successor.data,
                         .anchors = d_anchors.data,
                         .scores = d_scores.data,
                         .vocab = kVocab,
                         .rank = kRank},
                        kRows, nullptr);
  CHECK(d_candidates.Read() == candidates);
  const auto scores = d_scores.Read();
  for (std::uint32_t r = 0; r < kRows; ++r) {
    for (std::uint32_t p = 0; p < k; ++p) {
      const std::int32_t before =
          r % 15 == 0 ? anchors[r / 15] : candidate(r - 1, p);
      for (std::uint32_t n = 0; n < k; ++n) {
        const std::int32_t token = candidate(r, n);
        float want = logits[std::size_t{r} * kVocab + std::size_t(token)];
        for (std::uint32_t i = 0; i < kRank; ++i)
          want += condition[r * kRank + i] *
                  predecessor[std::size_t(before) * kRank + i] *
                  successor[std::size_t(token) * kRank + i];
        const float got = scores[(r * k + p) * k + n];
        if (got != want)
          std::fprintf(stderr, "row %u, from %u to %u: %g, not %g\n", r, p, n,
                       got, want);
        CHECK(got == want);
      }
    }
  }
  const auto best = [&](std::uint32_t r, std::uint32_t p) {
    const float* row = &scores[(r * k + p) * k];
    return static_cast<std::uint32_t>(std::max_element(row, row + k) - row);
  };
  for (std::uint32_t p = 0; p < k; ++p) {
    CHECK(best(0, p) == k - 1);
    CHECK(best(15, p) == k - 1);
    for (std::uint32_t n = 0; n < k; ++n)  // Not from row 14.
      CHECK(scores[(15 * k + p) * k + n] == scores[15 * k * k + n]);
  }
  CHECK(best(1, 0) == 3);
  CHECK(best(1, 1) == 9);
  std::printf("ScoreCandidates at %u columns: ok\n", kVocab);
}

}  // namespace

/// Compares the drafts of `draft_weights` with the CPU reference on `packed`,
/// the same drafter in INT4. A GGUF drafter's FP32 matrices take their inputs
/// unrounded.
void TestDrafts(const ModelWeights& weights, const DraftWeights& packed,
                const DraftWeights& draft_weights) {
  std::string error;
  const auto model = rocm::DeviceModel::Upload(weights, &error);
  const auto draft = rocm::DraftModel::Upload(draft_weights, &error);
  CHECK(model && draft);

  std::vector<std::int32_t> tokens(400);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3) % 16);
  ReferenceOptions options;
  std::vector<std::vector<float>> residuals;
  options.residuals = &residuals;
  (void)ReferenceLogits(weights, tokens, options);
  std::vector<float> features;
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    for (const std::uint32_t layer : draft_weights.config.target_layers)
      features.insert(features.end(), &residuals[layer][t * 512],
                      &residuals[layer][t * 512] + 512);
  }
  const DraftReference reference(weights, packed, features,
                                 !draft_weights.config.is_gguf);

  constexpr std::uint32_t kContext = 448;
  rocm::Executor prefill(*model, 40, 1, kContext, draft.get());
  rocm::Executor decode(*model, 16, 16, kContext, draft.get());
  rocm::Drafter drafter(*model, *draft, 3);
  const auto one = prefill.CreateCache(kContext, &error);
  const auto two = prefill.CreateCache(kContext, &error);
  CHECK(one && two);
  const auto feed = [&](rocm::Executor& executor, rocm::KvCache& cache,
                        std::uint32_t from, std::uint32_t to,
                        std::uint32_t step) {
    for (; from < to; from += step)
      executor.Forward(
          cache, std::span(tokens).subspan(from, std::min(step, to - from)),
          from, 0);
    executor.Synchronize();
  };
  double worst = 0.0;
  int chains = 0;
  int compared = 0;
  const auto check = [&](std::size_t request, std::uint32_t position) {
    bool same = false;
    const double error =
        Compare(drafter.Lattice(request),
                reference.Draft(position, tokens[position]), &same);
    std::printf("position %u: score error %.2e%s\n", position, error,
                same ? "" : ", another best chain");
    worst = std::max(worst, error);
    chains += same ? 1 : 0;
    ++compared;
  };
  // Inside the window, past it, and after the ring wrapped; with the context
  // from prefill and from small forwards, after blocks that were abandoned.
  std::uint32_t done = 0;
  for (const std::uint32_t position : {1U, 17U, 39U, 47U, 160U, 333U}) {
    feed(prefill, *one, done, position, 40);
    feed(decode, *two, done, position, 5);
    done = position;
    const rocm::Drafter::Request requests[] = {
        {one.get(), position, tokens[position]},
        {two.get(), position, tokens[position]}};
    drafter.Draft(requests);
    check(0, position);
    check(1, position);
    drafter.Draft(std::span(requests).last(1));
    check(0, position);
  }
  std::printf("largest score error %.2e; %d of %d best chains equal\n", worst,
              chains, compared);
  // Scores are around 10. A position with almost no context rests on few INT8
  // codes, which rounding may move.
  CHECK(worst < 0.25 && chains * 10 >= compared * 9);
}

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  TestMultiplyBrain(300, 6656, 31);
  TestMultiplyBrain(1664, 576, 16);
  TestTopCandidates();
  TestArgmaxRows();
  TestScoreCandidates();
  const test::TinyModel files;
  const test::TinyDraft draft_files;
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  const auto draft_weights =
      DraftWeights::Open(draft_files.path, weights->config, &error);
  if (!draft_weights)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(draft_weights);
  {
    const test::TinyDraft broken("layers.1.mlp_conv.base_kernel");
    CHECK(!DraftWeights::Open(broken.path, weights->config, &error));
    CHECK(error.find("base_kernel") != std::string::npos);
    CHECK(!DraftWeights::Open(files.path, weights->config, &error));
  }
  TestDrafts(*weights, *draft_weights, *draft_weights);
  std::printf("the same drafter as GGUF\n");
  const test::TinyDraftGguf gguf_files(draft_files);
  const auto gguf_weights =
      DraftWeights::Open(gguf_files.file, weights->config, &error);
  if (!gguf_weights)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(gguf_weights);
  TestDrafts(*weights, *draft_weights, *gguf_weights);
  return 0;
}
