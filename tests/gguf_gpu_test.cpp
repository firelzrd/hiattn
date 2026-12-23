// GPU checks for the GGUF path: ProjectGgml across every supported format
// (accuracy against CPU dequantization, bit-exact batch invariance for 1..16
// rows, and prefill > 16 rows), plus Executor against ReferenceLogits on a
// mixed-format TinyGguf model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <random>
#include <vector>

#include "check.hpp"
#include "hip/device_model.hpp"
#include "hip/executor.hpp"
#include "hip/ggml_gemv.hpp"
#include "reference.hpp"
#include "tiny_gguf.hpp"
#include "weights.hpp"

using namespace gufo::models::muse_glimmer;
using gufo::core::GgmlType;

namespace {

constexpr std::array kTypes{
    GgmlType::kF32,  GgmlType::kF16,    GgmlType::kBF16,  GgmlType::kQ4_0,
    GgmlType::kQ8_0, GgmlType::kIQ4_NL, GgmlType::kIQ3_S, GgmlType::kQ4_K,
    GgmlType::kQ5_K, GgmlType::kQ6_K,   GgmlType::kIQ4_XS};

rocm::GgmlKind ToKind(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return rocm::GgmlKind::kF32;
    case GgmlType::kF16:
      return rocm::GgmlKind::kF16;
    case GgmlType::kBF16:
      return rocm::GgmlKind::kBF16;
    case GgmlType::kQ4_0:
      return rocm::GgmlKind::kQ4_0;
    case GgmlType::kQ8_0:
      return rocm::GgmlKind::kQ8_0;
    case GgmlType::kIQ4_NL:
      return rocm::GgmlKind::kIQ4_NL;
    case GgmlType::kIQ3_S:
      return rocm::GgmlKind::kIQ3_S;
    case GgmlType::kQ4_K:
      return rocm::GgmlKind::kQ4_K;
    case GgmlType::kQ5_K:
      return rocm::GgmlKind::kQ5_K;
    case GgmlType::kQ6_K:
      return rocm::GgmlKind::kQ6_K;
    case GgmlType::kIQ4_XS:
      return rocm::GgmlKind::kIQ4_XS;
    default:
      CHECK(false);
      return rocm::GgmlKind::kF32;
  }
}

void HipCheck(hipError_t status) {
  CHECK(status == hipSuccess);
}

std::vector<std::uint8_t> RandomMatrix(GgmlType type, std::uint32_t rows,
                                       std::uint32_t cols,
                                       std::mt19937& random) {
  const auto layout = test::LayoutOf(type);
  const std::size_t blocks = std::size_t{rows} * cols / layout.block_elements;
  std::vector<std::uint8_t> bytes(blocks * layout.block_bytes);
  for (auto& byte : bytes)
    byte = static_cast<std::uint8_t>(random());
  for (std::size_t b = 0; b < blocks && layout.scale_offset >= 0; ++b) {
    std::uint8_t* block = bytes.data() + b * layout.block_bytes;
    for (const int at : {layout.scale_offset, layout.second_scale_offset}) {
      if (at < 0)
        continue;
      const auto value = std::uint16_t(0x1400 + (random() & 0xFFU));
      std::memcpy(block + at, &value, 2);
    }
  }
  if (type == GgmlType::kF32 || type == GgmlType::kF16 ||
      type == GgmlType::kBF16) {
    for (std::size_t i = 0; i + layout.block_bytes <= bytes.size();
         i += layout.block_bytes) {
      if (type == GgmlType::kF32) {
        const float value = float(int(random() & 0xFFU) - 128) / 1024.0F;
        std::memcpy(&bytes[i], &value, 4);
      } else {
        const std::uint16_t value =
            type == GgmlType::kBF16
                ? std::uint16_t(0x3B80 + (random() & 0x7FU) +
                                ((random() & 1U) << 15U))
                : std::uint16_t(0x1C00 + (random() & 0x3FFU) +
                                ((random() & 1U) << 15U));
        std::memcpy(&bytes[i], &value, 2);
      }
    }
  }
  return bytes;
}

/// Gives the 8 sub-blocks of each Q4_K block the same scale and minimum.
void MakeUniform(std::vector<std::uint8_t>* blocks, std::mt19937& random) {
  for (std::size_t at = 0; at < blocks->size(); at += 144) {
    const std::uint32_t scale = random() % 63 + 1;
    const std::uint32_t min = random() % 63 + 1;
    std::uint8_t* const header = blocks->data() + at + 4;
    std::memset(header, int(scale | scale >> 4U << 6U), 4);
    std::memset(header + 4, int(min | min >> 4U << 6U), 4);
    std::memset(header + 8, int((scale & 15U) | (min & 15U) << 4U), 4);
  }
}

void TestProjections() {
  constexpr std::uint32_t kRows = 19;
  constexpr std::uint32_t kCols = 512;
  constexpr std::uint32_t kPrefill = 150;
  std::mt19937 random(42);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x_host(std::size_t{kPrefill} * kCols);
  for (float& v : x_host)
    v = dist(random);

  float* x_dev = nullptr;
  float* y_dev = nullptr;
  HipCheck(hipMalloc(&x_dev, x_host.size() * sizeof(float)));
  HipCheck(hipMalloc(&y_dev, std::size_t{kPrefill} * kRows * sizeof(float)));
  HipCheck(hipMemcpy(x_dev, x_host.data(), x_host.size() * sizeof(float),
                     hipMemcpyHostToDevice));

  hipStream_t stream = nullptr;
  HipCheck(hipStreamCreate(&stream));

  // Every format, then Q4_K with one scale and minimum per block.
  for (std::size_t test = 0; test <= kTypes.size(); ++test) {
    const bool uniform = test == kTypes.size();
    const GgmlType type = uniform ? GgmlType::kQ4_K : kTypes[test];
    auto w_host = RandomMatrix(type, kRows, kCols, random);
    if (type == GgmlType::kQ4_K) {
      constexpr std::size_t kUnits = kCols / 256;
      CHECK(!rocm::UniformQ4K(w_host.data(), kRows, kUnits));
      if (uniform) {
        MakeUniform(&w_host, random);
        CHECK(rocm::UniformQ4K(w_host.data(), kRows, kUnits));
        // One different sub-block is enough to tell.
        for (std::size_t field = 4; field < 16; ++field) {
          auto other = w_host;
          other[other.size() - 144 + field] ^= 0x10U;
          CHECK(!rocm::UniformQ4K(other.data(), kRows, kUnits));
        }
      }
    }
    const std::size_t row_bytes = gufo::core::EncodedSizeBytes(type, kCols);
    const std::size_t unit_bytes = rocm::GgmlRowBytes(ToKind(type), 256);
    CHECK(row_bytes == rocm::GgmlRowBytes(ToKind(type), kCols));
    const bool split_hdr = (type == GgmlType::kQ4_K || type == GgmlType::kQ5_K);
    std::uint8_t* w_dev = nullptr;
    std::uint8_t* meta_dev = nullptr;
    if (split_hdr) {
      constexpr std::size_t kHdr = 16;
      const std::size_t payload_bytes = unit_bytes - kHdr;
      const std::size_t meta_bytes = uniform ? 2 * sizeof(float) : kHdr;
      const std::size_t units = kCols / 256;
      std::vector<std::uint8_t> p_grouped(std::size_t{kRows} * units *
                                          payload_bytes);
      std::vector<std::uint8_t> h_grouped(std::size_t{kRows} * units *
                                          meta_bytes);
      if (uniform)
        rocm::GroupUniformRows(w_host.data(), p_grouped.data(),
                               reinterpret_cast<float*>(h_grouped.data()),
                               kRows, units);
      else
        rocm::GroupSplitRows(w_host.data(), p_grouped.data(), h_grouped.data(),
                             kRows, units, unit_bytes, kHdr);
      HipCheck(hipMalloc(&w_dev, p_grouped.size()));
      HipCheck(hipMalloc(&meta_dev, h_grouped.size()));
      HipCheck(hipMemcpy(w_dev, p_grouped.data(), p_grouped.size(),
                         hipMemcpyHostToDevice));
      HipCheck(hipMemcpy(meta_dev, h_grouped.data(), h_grouped.size(),
                         hipMemcpyHostToDevice));
    } else {
      std::vector<std::uint8_t> w_grouped(w_host.size());
      rocm::GroupRows(w_host.data(), w_grouped.data(), kRows, kCols / 256,
                      unit_bytes);
      HipCheck(hipMalloc(&w_dev, w_grouped.size()));
      HipCheck(hipMemcpy(w_dev, w_grouped.data(), w_grouped.size(),
                         hipMemcpyHostToDevice));
    }
    const rocm::DeviceGgml w{
        .rows = kRows,
        .cols = kCols,
        .kind = uniform ? rocm::GgmlKind::kQ4_KUniform : ToKind(type),
        .data = w_dev,
        .meta = meta_dev};

    // CPU reference (per-32-element Q8_1 activations for INT8-WMMA formats,
    // exact FP32 otherwise).
    const bool q8_act = (type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
                         type == GgmlType::kIQ3_S || type == GgmlType::kQ6_K);
    std::vector<float> x_ref = x_host;
    if (q8_act) {
      for (std::size_t off = 0; off < x_ref.size(); off += 32) {
        float top = 0.0F;
        for (std::size_t k = 0; k < 32; ++k)
          top = std::max(top, std::fabs(x_ref[off + k]));
        const float scale = top / 127.0F;
        const float inv = top > 0.0F ? 127.0F / top : 0.0F;
        for (std::size_t k = 0; k < 32; ++k) {
          x_ref[off + k] = std::clamp(std::nearbyint(x_ref[off + k] * inv),
                                      -127.0F, 127.0F) *
                           scale;
        }
      }
    }
    std::vector<float> ref(std::size_t{kPrefill} * kRows);
    std::vector<float> decoded(kCols);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      CHECK(gufo::quant::DequantizeRow(type, w_host.data() + r * row_bytes,
                                       decoded.data(), kCols));
      for (std::uint32_t t = 0; t < kPrefill; ++t) {
        double sum = 0.0;
        for (std::uint32_t c = 0; c < kCols; ++c)
          sum += double{decoded[c]} * x_ref[std::size_t{t} * kCols + c];
        ref[std::size_t{t} * kRows + r] = static_cast<float>(sum);
      }
    }

    // Batch invariance: single-row output must equal batch-16 bit-for-bit.
    std::vector<float> single(kRows);
    rocm::ProjectGgml(w, x_dev, y_dev, 1, stream);
    HipCheck(hipStreamSynchronize(stream));
    HipCheck(hipMemcpy(single.data(), y_dev, kRows * sizeof(float),
                       hipMemcpyDeviceToHost));

    std::vector<float> batch16(std::size_t{rocm::kMaxGemvRows} * kRows);
    rocm::ProjectGgml(w, x_dev, y_dev, rocm::kMaxGemvRows, stream);
    HipCheck(hipStreamSynchronize(stream));
    HipCheck(hipMemcpy(batch16.data(), y_dev, batch16.size() * sizeof(float),
                       hipMemcpyDeviceToHost));

    for (std::uint32_t r = 0; r < kRows; ++r) {
      CHECK(std::memcmp(&single[r], &batch16[r], sizeof(float)) == 0);
    }
    const float abs_tol = q8_act ? 1e-3F : 2e-2F;
    const float rel_tol = q8_act ? 1e-3F : 5e-3F;
    for (std::size_t i = 0; i < batch16.size(); ++i) {
      const float diff = std::fabs(batch16[i] - ref[i]);
      const float tol = abs_tol + rel_tol * std::fabs(ref[i]);
      if (!std::isfinite(batch16[i]) || diff > tol) {
        std::fprintf(stderr,
                     "batch16 type=%s i=%zu got=%g ref=%g diff=%g tol=%g\n",
                     std::string(gufo::core::ToString(type)).c_str(), i,
                     batch16[i], ref[i], diff, tol);
        CHECK(false);
      }
    }

    // Prefill (> kMaxGemvRows) uses WMMA tiles.
    std::vector<float> full(std::size_t{kPrefill} * kRows);
    rocm::ProjectGgml(w, x_dev, y_dev, kPrefill, stream);
    HipCheck(hipStreamSynchronize(stream));
    HipCheck(hipMemcpy(full.data(), y_dev, full.size() * sizeof(float),
                       hipMemcpyDeviceToHost));

    // Its rows have the bits of the narrow kernels'.
    CHECK(std::memcmp(full.data(), batch16.data(),
                      batch16.size() * sizeof(float)) == 0);
    // As do those of two narrow tiles and of two such passes, the last tile
    // partly filled.
    for (const std::uint32_t count : {27U, 61U}) {
      CHECK(count <= kPrefill);
      std::vector<float> some(std::size_t{count} * kRows);
      rocm::ProjectGgml(w, x_dev, y_dev, count, stream);
      HipCheck(hipStreamSynchronize(stream));
      HipCheck(hipMemcpy(some.data(), y_dev, some.size() * sizeof(float),
                         hipMemcpyDeviceToHost));
      CHECK(std::memcmp(some.data(), full.data(),
                        some.size() * sizeof(float)) == 0);
    }
    for (std::size_t i = 0; i < full.size(); ++i) {
      const float diff = std::fabs(full[i] - ref[i]);
      const float tol = abs_tol + rel_tol * std::fabs(ref[i]);
      if (!std::isfinite(full[i]) || diff > tol) {
        std::fprintf(stderr, "type=%s i=%zu full=%g ref=%g diff=%g tol=%g\n",
                     std::string(gufo::core::ToString(type)).c_str(), i,
                     full[i], ref[i], diff, tol);
        CHECK(false);
      }
    }

    HipCheck(hipFree(w_dev));
    if (meta_dev != nullptr)
      HipCheck(hipFree(meta_dev));
  }

  HipCheck(hipStreamDestroy(stream));
  HipCheck(hipFree(x_dev));
  HipCheck(hipFree(y_dev));
}

void TestExecutor() {
  const test::TinyGguf files(kTypes);
  std::string error;
  const auto weights = ModelWeights::Open(files.file, &error);
  CHECK(weights && weights->IsGguf());

  auto model = rocm::DeviceModel::Upload(*weights, &error);
  CHECK(model);

  const std::vector<std::int32_t> tokens{1, 5, 3, 3, 9, 15, 0, 2};
  const auto ref = ReferenceLogits(*weights, tokens, {.half_attention = true});

  rocm::Executor executor(*model, 16, 16, 64);
  auto cache = executor.CreateCache(64, &error);
  CHECK(cache);
  executor.Forward(*cache, tokens, 0,
                   static_cast<std::uint32_t>(tokens.size()));
  std::vector<float> got;
  executor.ReadLogits(&got);
  CHECK(got.size() == ref.size());

  float max_diff = 0.0F;
  for (std::size_t i = 0; i < got.size(); ++i) {
    CHECK(std::isfinite(got[i]));
    max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
  }
  CHECK(max_diff < 5e-2F);

  // Step-by-step decode must match the batch forward bit-for-bit.
  auto step_cache = executor.CreateCache(64, &error);
  CHECK(step_cache);
  for (std::uint32_t t = 0; t < tokens.size(); ++t) {
    executor.Forward(*step_cache, std::span(tokens).subspan(t, 1), t, 1);
    std::vector<float> row;
    executor.ReadLogits(&row);
    for (std::uint32_t v = 0; v < weights->config.vocab_size; ++v) {
      CHECK(std::memcmp(&row[v],
                        &got[std::size_t{t} * weights->config.vocab_size + v],
                        sizeof(float)) == 0);
    }
  }
}

}  // namespace

int main() {
  TestProjections();
  TestExecutor();
  return 0;
}
