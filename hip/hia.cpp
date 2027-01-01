#include "hip/hia.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>

namespace gufo::models::muse_glimmer::rocm {

namespace {

/// Reads MIN, a number or "auto", and returns what follows its comma.
const char* ReadMin(const char* text, std::uint32_t* min, bool* measure) {
  constexpr char kAuto[] = "auto,";
  if (std::strncmp(text, kAuto, sizeof(kAuto) - 1) == 0)
    return text + sizeof(kAuto) - 1;
  int length = 0;
  *measure = false;
  return std::sscanf(text, "%u,%n", min, &length) == 1 && length != 0
             ? text + length
             : "";
}

HiaOptions& Options() {
  static HiaOptions options = [] {
    HiaOptions o;
    const auto off = [](const char* text) {
      return text != nullptr && std::strcmp(text, "0") == 0;
    };
    const char* text = std::getenv("MUSE_GLIMMER_HIA");
    if (off(text))
      o.min = 0;
    else if (text != nullptr &&
             (std::sscanf(ReadMin(text, &o.min, &o.measure), "%u,%u,%u",
                          &o.open, &o.tiles, &o.every) != 3 ||
              o.open == 0 || o.tiles == 0 || o.every == 0 ||
              o.tiles > o.open * kHiaChunkTiles))
      throw std::invalid_argument(
          "MUSE_GLIMMER_HIA must be MIN,OPEN,TILES,EVERY or 0");
    // The choice needs that many whole chunks.
    if (o.min != 0 && (o.measure || o.min < (o.open + 1) * kHiaChunk))
      o.min = (o.open + 1) * kHiaChunk;
    text = std::getenv("MUSE_GLIMMER_HIA_PROMPT");
    if (off(text))
      o.prompt_min = 0;
    else if (text != nullptr &&
             (std::sscanf(ReadMin(text, &o.prompt_min, &o.measure_prompt),
                          "%u,%u", &o.prompt_open, &o.prompt_tiles) != 2 ||
              o.prompt_open == 0 || o.prompt_tiles == 0 ||
              o.prompt_tiles > o.prompt_open * kHiaChunkTiles))
      throw std::invalid_argument(
          "MUSE_GLIMMER_HIA_PROMPT must be MIN,OPEN,TILES or 0");
    if (o.prompt_min != 0 &&
        (o.measure_prompt || o.prompt_min < (o.prompt_open + 1) * kHiaChunk))
      o.prompt_min = (o.prompt_open + 1) * kHiaChunk;
    o.measure &= o.min != 0;
    o.measure_prompt &= o.prompt_min != 0;
    return o;
  }();
  return options;
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer: measuring HIA: ") +
                             hipGetErrorString(status));
}

struct Free {
  void operator()(void* data) const { (void)hipFree(data); }
};
template<class T>
using Buffer = std::unique_ptr<T[], Free>;
template<class T>
Buffer<T> Allocate(std::size_t count) {
  void* data = nullptr;
  Check(hipMalloc(&data, count * sizeof(T)));
  Buffer<T> out(static_cast<T*>(data));
  Check(hipMemset(data, 0, count * sizeof(T)));
  return out;
}
template<class T>
Buffer<T> Upload(const std::vector<T>& values) {
  Buffer<T> out = Allocate<T>(values.size());
  Check(hipMemcpy(out.get(), values.data(), values.size() * sizeof(T),
                  hipMemcpyHostToDevice));
  return out;
}

/// Milliseconds of `run`, the median of an odd number of `runs`, after passes
/// that wake the device.
template<class Run>
double Time(std::size_t runs, const Run& run) {
  constexpr std::size_t kWarm = 2;
  std::vector<double> times;
  Check(hipDeviceSynchronize());
  for (std::size_t i = 0; i < kWarm + runs; ++i) {
    const auto start = std::chrono::steady_clock::now();
    run();
    Check(hipDeviceSynchronize());
    const std::chrono::duration<double, std::milli> taken =
        std::chrono::steady_clock::now() - start;
    if (i >= kWarm)
      times.push_back(taken.count());
  }
  std::ranges::sort(times);
  return times[runs / 2];
}

}  // namespace

const HiaOptions& Hia() {
  return Options();
}

std::uint32_t HiaStart(const HiaTimes& t, std::uint32_t least) {
  constexpr double kStep = 1024;
  constexpr double kTop = 1 << 20;
  const double span = static_cast<double>(t.keys[1]) - t.keys[0];
  const double gain = ((t.full[1] - t.full[0]) - (t.hia[1] - t.hia[0])) / span;
  const double behind = t.hia[0] - t.full[0];
  if (!(gain > 0))
    return behind <= 0 && t.hia[1] <= t.full[1] ? least : 0;
  const double from = t.keys[0] + behind / gain;
  if (from <= least)
    return least;
  const double start = std::ceil(from / kStep) * kStep;
  return start <= kTop ? static_cast<std::uint32_t>(start) : 0;
}

HiaTimes HiaMeasure(std::uint32_t kv_heads, std::uint32_t rows) {
  constexpr std::uint32_t kPass = 4096;
  const bool prompt = rows > kMaxGemvRows;
  // A prompt's passes are long, and vary little.
  const std::size_t runs = prompt ? 3 : 7;
  HiaTimes out{.keys = {65536, 196608}, .full = {}, .hia = {}};
  const std::uint32_t passes = (out.keys[1] + rows + kPass - 1) / kPass;
  const std::uint32_t keys = passes * kPass;
  const std::uint32_t tiles = keys / kKeyTile;
  const std::uint32_t mean_tiles = (keys / kHiaChunk + kKeyTile) / kKeyTile;
  const std::size_t slots = std::size_t{mean_tiles} * kKeyTile;
  const std::size_t kv_row = std::size_t{kv_heads} * kHeadDim;
  const std::size_t q_row = kv_row * kShare;

  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  std::vector<float> values(2 * kPass * kv_row);
  for (float& value : values)
    value = normal(random);
  std::vector<std::uint16_t> queries(rows * q_row);
  for (std::uint16_t& value : queries)
    value = __builtin_bit_cast(std::uint16_t,
                               static_cast<_Float16>(normal(random)));

  // Four bits per value, and a scale and minimum per group.
  const auto packed = [&](std::size_t count) {
    return count * kKeyTile * kv_row / 8;
  };
  const auto meta = [&](std::size_t count) {
    return count * kKeyTile * kv_heads * kKvGroups;
  };
  const auto k = Allocate<std::uint32_t>(packed(tiles));
  const auto v = Allocate<std::uint32_t>(packed(tiles));
  const auto k_meta = Allocate<std::uint32_t>(meta(tiles));
  const auto v_meta = Allocate<std::uint32_t>(meta(tiles));
  const KvView cache{.k = reinterpret_cast<std::uint16_t*>(k.get()),
                     .v = reinterpret_cast<std::uint16_t*>(v.get()),
                     .ring_tiles = tiles,
                     .k_meta = k_meta.get(),
                     .v_meta = v_meta.get(),
                     .packed = true};
  {
    const auto source = Upload(values);
    for (std::uint32_t pass = 0; pass < passes; ++pass)
      PrepareAttention({.k = source.get(),
                        .v = source.get() + kPass * kv_row,
                        .cache = cache,
                        .rows = kPass,
                        .kv_heads = kv_heads,
                        .first_position = pass * kPass,
                        .eps = 1e-6F,
                        .qk_scale = 1.0F,
                        .int4_kv = true},
                       nullptr);
    Check(hipDeviceSynchronize());
  }

  const auto means_k = Allocate<std::uint16_t>(slots * kv_row);
  const auto means_v = Allocate<std::uint16_t>(slots * kv_row);
  const auto subs = Allocate<std::uint32_t>(packed(slots));
  const auto subs_meta = Allocate<std::uint32_t>(meta(slots));
  const auto sub_bias = Allocate<float>(slots * kv_heads * kKeyTile);
  const auto bias = Allocate<float>(slots * kv_heads);
  const auto read =
      Allocate<std::uint32_t>(std::size_t{kv_heads} * Hia().tiles);
  const HiaLayer layer{
      .means = {.k = means_k.get(),
                .v = means_v.get(),
                .ring_tiles = mean_tiles},
      .subs = {.k = reinterpret_cast<std::uint16_t*>(subs.get()),
               .ring_tiles = static_cast<std::uint32_t>(slots),
               .k_meta = subs_meta.get(),
               .packed = true},
      .sub_bias = sub_bias.get(),
      .bias = bias.get(),
      .read = read.get()};
  const auto scratch = Allocate<float>(HiaScratchFloats(kv_heads, keys, rows));
  const auto partials =
      Allocate<float>(AttentionPartialFloats(kv_heads, keys, kGlobalSegments));
  const auto q = Upload(queries);
  const auto gate = Allocate<float>(rows * q_row);
  const auto result = Allocate<float>(rows * q_row);

  for (std::size_t i = 0; i < 2; ++i) {
    const AttentionArgs args{.q = q.get(),
                             .gate = gate.get(),
                             .cache = cache,
                             .out = result.get(),
                             .partials = partials.get(),
                             .rows = rows,
                             .kv_heads = kv_heads,
                             .first_position = out.keys[i],
                             .window = 0,
                             .segments = kGlobalSegments};
    out.full[i] = Time(runs, [&] { Attention(args, nullptr); });
    HiaCache state;
    state.chunks = state.built = out.keys[i] / kHiaChunk;
    // The first choice sums up all chunks, later ones those of a pass.
    if (prompt) {
      HiaPrompt(args, state, layer, scratch.get(), nullptr);
      state.old_chunks = state.built - rows / kHiaChunk;
      out.hia[i] = Time(
          runs, [&] { HiaPrompt(args, state, layer, scratch.get(), nullptr); });
    } else {
      HiaChoose(args, state, layer, scratch.get(), nullptr);
      state.old_chunks = state.built;
      out.hia[i] =
          Time(runs, [&] { HiaAttention(args, state, layer, nullptr); }) +
          Time(runs, [&] {
            HiaChoose(args, state, layer, scratch.get(), nullptr);
          }) / Hia().every;
    }
  }
  return out;
}

void HiaCalibrate(std::uint32_t kv_heads, std::uint32_t max_context,
                  std::uint32_t prompt_rows) {
  static std::mutex mutex;
  const std::scoped_lock lock(mutex);
  HiaOptions& o = Options();
  const auto measure = [&](bool* wanted, std::uint32_t* min,
                           std::uint32_t rows) {
    if (!*wanted || max_context <= *min)
      return;
    *wanted = false;
    try {
      *min = HiaStart(HiaMeasure(kv_heads, rows), *min);
    } catch (const std::exception&) {
      // The least length stays.
    }
  };
  measure(&o.measure, &o.min, kMaxGemvRows);
  if (prompt_rows > kMaxGemvRows)
    measure(&o.measure_prompt, &o.prompt_min, prompt_rows);
}

HiaCache::~HiaCache() {
  if (allocation != nullptr)
    (void)hipFree(allocation);
}

void HiaCache::Begin(std::uint32_t first_position, std::uint32_t rows) {
  const HiaOptions& o = Hia();
  // A forward that does not follow the last one may be of another text.
  if (first_position <= last || first_position > next)
    Reset();
  last = first_position;
  next = first_position + rows;
  const bool prompt = rows > kMaxGemvRows;
  const std::uint32_t min = prompt ? o.prompt_min : o.min;
  choose = false;
  if (prompt)
    step = 0;
  // Full attention cannot read pruned chunks.
  if (layers.empty() || (pruned == 0 && (min == 0 || first_position < min))) {
    chunks = step = 0;
    return;
  }
  choose = prompt || step++ % o.every == 0;
  if (choose) {
    old_chunks = built;
    chunks = built = first_position / kHiaChunk;
  }
}

}  // namespace gufo::models::muse_glimmer::rocm
