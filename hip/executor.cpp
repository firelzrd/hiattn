#include "hip/executor.hpp"

#include <algorithm>
#include <stdexcept>

#include "hip/draft_layers.hpp"
#include "hip/packed_gemm.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer: ") + what + ": " +
                             hipGetErrorString(status));
}

constexpr std::uint32_t RoundUp(std::uint32_t value, std::uint32_t unit) {
  return (value + unit - 1) / unit * unit;
}

}  // namespace

KvCache::~KvCache() {
  if (allocation != nullptr)
    (void)hipFree(allocation);
}

Executor::Executor(const DeviceModel& model, std::uint32_t max_rows,
                   std::uint32_t max_logit_rows, std::uint32_t max_context,
                   const DraftModel* draft, std::shared_ptr<KvPool> pool)
    : model_(model),
      draft_(draft),
      pool_(std::move(pool)),
      max_rows_(max_rows),
      max_logit_rows_(std::min(max_logit_rows, max_rows)),
      max_context_(max_context) {
  const Config& c = model.config;
  if (max_rows == 0 || max_logit_rows == 0 || max_context == 0)
    throw std::invalid_argument("muse_glimmer: empty executor");
  if (pool_ && !c.qat_rounding)
    throw std::invalid_argument(
        "muse_glimmer: MUSE_GLIMMER_KV_BUDGET needs Meta's INT4 weights");
  if (Hia().On() && c.qat_rounding)
    HiaCalibrate(c.num_kv_heads, max_context, max_rows);
  const std::size_t widest = std::max({c.hidden_size, c.ffn_size, c.QDim()});
  // The first pass measures, the second assigns.
  std::uint8_t* base = nullptr;
  std::size_t size = 0;
  const auto place = [&](auto*& pointer, std::size_t count) {
    using T = std::remove_reference_t<decltype(*pointer)>;
    if (base != nullptr)
      pointer = reinterpret_cast<T*>(base + size);
    size += (count * sizeof(T) + 255) / 256 * 256;
  };
  const auto layout = [&] {
    size = 0;
    const std::size_t rows = max_rows_;
    place(x_, rows * c.hidden_size);
    place(hidden_, rows * c.hidden_size);
    place(q_, rows * c.QDim());
    place(q_half_, rows * c.QDim());
    place(k_, rows * c.KvDim());
    place(v_, rows * c.KvDim());
    place(attn_gate_, rows * c.QDim());
    place(attn_, rows * c.QDim());
    place(gate_, rows * c.ffn_size);
    place(up_, rows * c.ffn_size);
    place(act_.codes, rows * widest / 4);
    place(act_.sums, rows * widest / kGroupSize);
    place(act_.scale, rows);
    if (!c.qat_rounding) {
      place(xn_, rows * c.hidden_size);
      place(q8_act_.codes, rows * widest / 4);
      place(q8_act_.scales, rows * widest / 32);
      place(q8_act_.sums, rows * widest / 32);
    }
    place(logits_, std::size_t{max_logit_rows_} * c.vocab_size);
    place(partials_,
          std::max(AttentionPartialFloats(c.num_kv_heads, max_context_,
                                          kGlobalSegments),
                   AttentionPartialFloats(
                       c.num_kv_heads,
                       std::min(max_context_, c.sliding_window + kMaxGemvRows),
                       kSlidingSegments)));
    if ((Hia().On() || pool_) && c.qat_rounding)
      place(hia_, HiaScratchFloats(c.num_kv_heads, max_context_, max_rows_));
    if (draft_ != nullptr) {
      // They hold the drafter's keys and values afterwards.
      const std::size_t width = std::max(c.hidden_size, draft_->config.KvDim());
      place(fused_, rows * width);
      place(fused_part_, rows * width);
      place(draft_act_.codes, rows * c.hidden_size / 4);
      place(draft_act_.sums, rows * c.hidden_size / kGroupSize);
      place(draft_act_.scale, rows);
    }
  };
  layout();
  Check(hipStreamCreate(&stream_), "stream");
  if (pool_)
    pool_->AddStream(stream_);
  Check(hipMalloc(&scratch_, size), "scratch memory");
  base = static_cast<std::uint8_t*>(scratch_);
  layout();
  Check(hipHostMalloc(reinterpret_cast<void**>(&tokens_),
                      max_rows_ * sizeof(std::int32_t)),
        "host memory");
  Check(hipHostMalloc(reinterpret_cast<void**>(&argmax_),
                      max_logit_rows_ * sizeof(std::int32_t)),
        "host memory");
}

Executor::~Executor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    if (pool_)
      pool_->RemoveStream(stream_);
    (void)hipStreamDestroy(stream_);
  }
  (void)hipFree(scratch_);
  (void)hipHostFree(tokens_);
  (void)hipHostFree(argmax_);
}

std::uint32_t Executor::RingRows(std::uint32_t max_context) const {
  const std::uint32_t window =
      std::max(model_.config.sliding_window,
               draft_ != nullptr ? draft_->config.sliding_window : 0);
  // A draft block may reach past the context's end.
  const std::uint32_t end = max_context + (draft_ != nullptr ? kDraftBlock : 0);
  return std::min(
      RoundUp(end, kKeyTile),
      RoundUp(window + max_rows_ + std::max(max_rows_, kCheckpointRows),
              kKeyTile));
}

std::size_t Executor::CacheBytes(std::uint32_t max_context) const {
  const Config& c = model_.config;
  const std::size_t ring = RingRows(max_context);
  const std::size_t all = RoundUp(max_context, kKeyTile);
  std::size_t bytes = 0;
  // Packed global row: 2 (K+V) * kv_heads * (128/2 code B + 4*4 meta B).
  const std::size_t packed_row =
      std::size_t{2} * c.num_kv_heads * (kHeadDim / 2 + kKvGroups * 4);
  const std::size_t half_row =
      std::size_t{2} * c.KvDim() * sizeof(std::uint16_t);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    if (c.IsSliding(i))
      bytes += ring * half_row;
    else if (!pool_)
      bytes += all * (c.qat_rounding ? packed_row : half_row);
  }
  if (draft_ != nullptr)
    bytes += ring * 2 * draft_->config.KvDim() * draft_->layers.size() *
             sizeof(std::uint16_t);
  return bytes;
}

std::unique_ptr<KvCache> Executor::CreateCache(std::uint32_t max_context,
                                               std::string* error) const {
  const Config& c = model_.config;
  if (max_context == 0 || max_context > max_context_)
    throw std::invalid_argument("muse_glimmer: cache context out of range");
  auto cache = std::make_unique<KvCache>();
  cache->max_context = max_context;
  const std::uint32_t all = RoundUp(max_context, kKeyTile) / kKeyTile;
  const std::uint32_t ring = RingRows(max_context) / kKeyTile;
  const std::size_t half_tile =
      std::size_t{c.KvDim()} * kKeyTile * sizeof(std::uint16_t);
  const std::size_t code_tile =
      std::size_t{c.num_kv_heads} * kKeyTile * (kHeadDim / 2);
  const std::size_t meta_tile = std::size_t{c.num_kv_heads} * kKeyTile *
                                kKvGroups * sizeof(std::uint32_t);
  cache->bytes = CacheBytes(max_context);
  if (hipMalloc(&cache->allocation, cache->bytes) != hipSuccess) {
    cache->allocation = nullptr;
    if (error != nullptr)
      *error = "muse_glimmer: no device memory for " +
               std::to_string(cache->bytes >> 20) + " MiB of context";
    return nullptr;
  }
  // Attention multiplies masked slots by zero, so they must be finite.
  Check(hipMemset(cache->allocation, 0, cache->bytes), "clearing a cache");
  auto* at = static_cast<std::uint8_t*>(cache->allocation);
  std::vector<std::uint32_t> pooled;
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    // Without the trained rounding a global layer keeps binary16 keys and
    // values of every position, like a sliding one a ring.
    if (c.IsSliding(i) || !c.qat_rounding) {
      const std::uint32_t tiles = c.IsSliding(i) ? ring : all;
      const std::size_t half = half_tile * tiles;
      cache->layers.push_back({.k = reinterpret_cast<std::uint16_t*>(at),
                               .v = reinterpret_cast<std::uint16_t*>(at + half),
                               .ring_tiles = tiles,
                               .k_meta = nullptr,
                               .v_meta = nullptr,
                               .packed = false});
      at += 2 * half;
    } else if (pool_) {
      pooled.push_back(i);
      cache->layers.emplace_back();  // below
    } else {
      const std::size_t codes = code_tile * all;
      const std::size_t meta = meta_tile * all;
      cache->layers.push_back(
          {.k = reinterpret_cast<std::uint16_t*>(at),
           .v = reinterpret_cast<std::uint16_t*>(at + codes),
           .ring_tiles = all,
           .k_meta = reinterpret_cast<std::uint32_t*>(at + 2 * codes),
           .v_meta = reinterpret_cast<std::uint32_t*>(at + 2 * codes + meta),
           .packed = true});
      at += 2 * (codes + meta);
    }
  }
  if (draft_ != nullptr) {
    const std::size_t half = std::size_t{draft_->config.KvDim()} * kKeyTile *
                             ring * sizeof(std::uint16_t);
    for (std::size_t i = 0; i < draft_->layers.size(); ++i, at += 2 * half)
      cache->draft.push_back({.k = reinterpret_cast<std::uint16_t*>(at),
                              .v = reinterpret_cast<std::uint16_t*>(at + half),
                              .ring_tiles = ring});
  }
  if ((Hia().On() || pool_) && c.qat_rounding) {
    const std::uint32_t tiles =
        RoundUp(max_context / kHiaChunk + 1, kKeyTile) / kKeyTile;
    const std::size_t half = half_tile * tiles;
    const std::size_t bias =
        std::size_t{c.num_kv_heads} * tiles * kKeyTile * sizeof(float);
    const std::size_t read =
        std::size_t{c.num_kv_heads} * Hia().tiles * sizeof(std::uint32_t);
    // A chunk's 16 means of alike keys take a tile of packed keys.
    const std::size_t chunks = std::size_t{tiles} * kKeyTile;
    const std::size_t counts =
        chunks * c.num_kv_heads * kKeyTile * sizeof(float);
    const std::size_t subs = chunks * (code_tile + meta_tile) + counts;
    const std::size_t each = 2 * half + (subs + bias + read + 255) / 256 * 256;
    std::size_t global = 0;
    for (std::uint32_t i = 0; i < c.num_layers; ++i)
      global += c.IsSliding(i) ? 0 : 1;
    if (hipMalloc(&cache->hia.allocation, each * global) != hipSuccess) {
      cache->hia.allocation = nullptr;
      if (error != nullptr)
        *error = "muse_glimmer: no device memory for the means of chunks";
      return nullptr;
    }
    Check(hipMemset(cache->hia.allocation, 0, each * global), "clearing means");
    auto* to = static_cast<std::uint8_t*>(cache->hia.allocation);
    cache->hia.layers.resize(c.num_layers);
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      if (c.IsSliding(i))
        continue;
      cache->hia.layers[i] = {
          .means = {.k = reinterpret_cast<std::uint16_t*>(to),
                    .v = reinterpret_cast<std::uint16_t*>(to + half),
                    .ring_tiles = tiles},
          .subs = {.k = reinterpret_cast<std::uint16_t*>(to + 2 * half),
                   .ring_tiles = static_cast<std::uint32_t>(chunks),
                   .k_meta = reinterpret_cast<std::uint32_t*>(
                       to + 2 * half + chunks * code_tile),
                   .packed = true},
          .sub_bias = reinterpret_cast<float*>(to + 2 * half + subs - counts),
          .bias = reinterpret_cast<float*>(to + 2 * half + subs),
          .read =
              reinterpret_cast<std::uint32_t*>(to + 2 * half + subs + bias)};
      to += each;
    }
  }
  if (pool_) {
    cache->blocks =
        std::make_unique<KvBlocks>(pool_, cache->hia, pooled, max_context);
    for (std::size_t i = 0; i < pooled.size(); ++i)
      cache->layers[pooled[i]] = cache->blocks->View(i);
  }
  return cache;
}

void Executor::LayerGguf(std::span<const Run> runs, std::uint32_t index,
                         std::uint32_t rows) {
  const Config& c = model_.config;
  const DeviceLayer& w = model_.layers[index];
  const bool sliding = c.IsSliding(index);
  // xn_ and q8_act_ hold the normalized attention input.
  ProjectGgml({{w.gq, q_}, {w.gk, k_}, {w.gv, v_}, {w.gattn_gate, attn_gate_}},
              xn_, rows, stream_, &q8_act_);
  std::size_t row = 0;
  for (const Run& run : runs) {
    const KvView& view = run.cache->layers[index];
    std::uint16_t* const q = q_half_ + row * c.QDim();
    PrepareAttention({.q = q_ + row * c.QDim(),
                      .k = k_ + row * c.KvDim(),
                      .v = v_ + row * c.KvDim(),
                      .q_out = q,
                      .cache = view,
                      .rows = run.rows,
                      .heads = c.num_heads,
                      .kv_heads = c.num_kv_heads,
                      .first_position = run.first_position,
                      .eps = c.rms_eps,
                      .qk_scale = c.qk_scale,
                      .q_gain = w.q_norm,
                      .k_gain = w.k_norm,
                      .turns = w.turns,
                      .int4_kv = false,
                      .interleaved_rope = c.interleaved_rope},
                     stream_);
    Attention({.q = q,
               .gate = attn_gate_ + row * c.QDim(),
               .cache = view,
               .out = attn_ + row * c.QDim(),
               .partials = partials_,
               .rows = run.rows,
               .kv_heads = c.num_kv_heads,
               .first_position = run.first_position,
               .window = sliding ? c.sliding_window : 0,
               .segments = sliding ? kSlidingSegments : kGlobalSegments},
              stream_);
    row += run.rows;
  }
  ProjectGgml(w.go, attn_, hidden_, rows, stream_);
  AddNormArgs norm{.x = x_,
                   .add = hidden_,
                   .add_gain = w.post_attn_norm,
                   .add_eps = c.post_norm_eps,
                   .gain = w.ffn_norm,
                   .eps = c.rms_eps,
                   .out = {},
                   .rows = rows,
                   .cols = c.hidden_size,
                   .out_float = xn_,
                   .out_q8 = q8_act_};
  AddNormQuantize(norm, stream_);
  ProjectGgml({{w.gffn_gate, gate_}, {w.gffn_up, up_}}, xn_, rows, stream_,
              &q8_act_);
  SwiGluQ8(gate_, up_, ReadsQ8(w.gffn_down.kind) ? nullptr : gate_, q8_act_,
           rows, c.ffn_size, stream_);
  ProjectGgml(w.gffn_down, gate_, hidden_, rows, stream_, &q8_act_);
  norm.add_gain = w.post_ffn_norm;
  norm.gain = index + 1 < c.num_layers ? model_.layers[index + 1].attn_norm
                                       : model_.output_norm;
  AddNormQuantize(norm, stream_);
}

void Executor::Layer(std::span<const Run> runs, std::uint32_t index,
                     std::uint32_t rows) {
  const Config& c = model_.config;
  if (!c.qat_rounding) {
    LayerGguf(runs, index, rows);
    return;
  }
  const DeviceLayer& w = model_.layers[index];
  const bool sliding = c.IsSliding(index);
  // act_ holds the normalized attention input.
  Project({{w.q, q_}, {w.k, k_}, {w.v, v_}, {w.attn_gate, attn_gate_}}, act_,
          rows, stream_);
  std::size_t row = 0;
  bool fused_quantize = c.num_kv_heads == 2;
  for (const Run& run : runs) {
    if (run.rows > kMaxGemvRows)
      fused_quantize = false;
  }
  for (const Run& run : runs) {
    const KvView& view = run.cache->layers[index];
    std::uint16_t* const q = q_half_ + row * c.QDim();
    PrepareAttention({.q = q_ + row * c.QDim(),
                      .k = k_ + row * c.KvDim(),
                      .v = v_ + row * c.KvDim(),
                      .q_out = q,
                      .cache = view,
                      .rows = run.rows,
                      .heads = c.num_heads,
                      .kv_heads = c.num_kv_heads,
                      .first_position = run.first_position,
                      .eps = c.rms_eps,
                      .qk_scale = c.qk_scale,
                      .q_gain = nullptr,
                      .k_gain = nullptr,
                      .turns = w.turns,
                      .int4_kv = !sliding},
                     stream_);
    DeviceActivations run_act{};
    if (fused_quantize) {
      run_act = {.codes = act_.codes + row * (c.QDim() / 4),
                 .sums = act_.sums + row * (c.QDim() / kGroupSize),
                 .scale = act_.scale + row};
    }
    const AttentionArgs attend{
        .q = q,
        .gate = attn_gate_ + row * c.QDim(),
        .cache = view,
        .out = attn_ + row * c.QDim(),
        .partials = partials_,
        .rows = run.rows,
        .kv_heads = c.num_kv_heads,
        .first_position = run.first_position,
        .window = sliding ? c.sliding_window : 0,
        .segments = sliding ? kSlidingSegments : kGlobalSegments,
        .out_act = run_act};
    const HiaCache& hia = run.cache->hia;
    if (!sliding && hia.chunks != 0 && run.rows > kMaxGemvRows) {
      HiaPrompt(attend, hia, hia.layers[index], hia_, stream_);
    } else if (!sliding && hia.chunks != 0) {
      if (hia.choose)
        HiaChoose(attend, hia, hia.layers[index], hia_, stream_);
      HiaAttention(attend, hia, hia.layers[index], stream_);
    } else {
      Attention(attend, stream_);
    }
    row += run.rows;
  }
  if (!fused_quantize)
    QuantizeActivationRows(attn_, act_, rows, c.QDim(), stream_);
  Project({{w.o, hidden_}}, act_, rows, stream_);
  AddNormArgs norm{.x = x_,
                   .add = hidden_,
                   .add_gain = w.post_attn_norm,
                   .add_eps = c.post_norm_eps,
                   .gain = w.ffn_norm,
                   .eps = c.rms_eps,
                   .out = act_,
                   .rows = rows,
                   .cols = c.hidden_size};
  AddNormQuantize(norm, stream_);
  Project({{w.ffn_gate, gate_}, {w.ffn_up, up_}}, act_, rows, stream_);
  SwiGluQuantize(gate_, up_, act_, rows, c.ffn_size, stream_);
  Project({{w.ffn_down, hidden_}}, act_, rows, stream_);
  norm.add_gain = w.post_ffn_norm;
  norm.gain = index + 1 < c.num_layers ? model_.layers[index + 1].attn_norm
                                       : model_.output_norm;
  AddNormQuantize(norm, stream_);
}

void Executor::FuseDraft(std::span<const Run> runs, std::uint32_t index,
                         std::uint32_t rows) {
  const DraftConfig& c = draft_->config;
  const auto tap = std::ranges::find(c.target_layers, index);
  if (tap == c.target_layers.end())
    return;
  const auto part = static_cast<std::size_t>(tap - c.target_layers.begin());
  if (c.is_gguf) {
    ProjectGgml({{draft_->gfuse[part], part == 0 ? fused_ : fused_part_}}, x_,
                rows, stream_);
  } else {
    QuantizeActivationRows(x_, draft_act_, rows, c.hidden_size, stream_);
    Project({{draft_->fuse[part], part == 0 ? fused_ : fused_part_}},
            draft_act_, rows, stream_);
  }
  if (part != 0)
    AddRows(fused_, fused_part_, std::size_t{rows} * c.hidden_size, stream_);
  if (part + 1 != c.target_layers.size())
    return;
  AddNormQuantize({.x = fused_,
                   .add = nullptr,
                   .add_gain = nullptr,
                   .add_eps = 0.0F,
                   .gain = draft_->context_norm,
                   .eps = c.rms_eps,
                   .out = draft_act_,
                   .rows = rows,
                   .cols = c.hidden_size,
                   .out_float = c.is_gguf ? hidden_ : nullptr},
                  stream_);
  const std::size_t kv_dim = c.KvDim();
  const std::size_t buf_width = std::max<std::size_t>(c.hidden_size, kv_dim);
  const auto prepare_draft = [&](std::size_t layer_idx, const float* k_buf,
                                 const float* v_buf) {
    const DraftLayer& w = draft_->layers[layer_idx];
    std::size_t row = 0;
    for (const Run& run : runs) {
      PrepareAttention({.q = nullptr,
                        .k = k_buf + row * kv_dim,
                        .v = v_buf + row * kv_dim,
                        .q_out = nullptr,
                        .cache = run.cache->draft[layer_idx],
                        .rows = run.rows,
                        .heads = 0,
                        .kv_heads = c.num_kv_heads,
                        .first_position = run.first_position,
                        .eps = c.rms_eps,
                        .qk_scale = 1.0F,
                        .q_gain = nullptr,
                        .k_gain = w.k_norm,
                        .turns = draft_->turns,
                        .int4_kv = false},
                       stream_);
      row += run.rows;
    }
  };
  const bool pair_kv = 2 * kv_dim <= buf_width;
  for (std::size_t i = 0; i < draft_->layers.size();) {
    if (pair_kv && i + 1 < draft_->layers.size()) {
      const DraftLayer& w0 = draft_->layers[i];
      const DraftLayer& w1 = draft_->layers[i + 1];
      float* const k0 = fused_;
      float* const v0 = fused_ + std::size_t{rows} * kv_dim;
      float* const k1 = fused_part_;
      float* const v1 = fused_part_ + std::size_t{rows} * kv_dim;
      if (c.is_gguf) {
        ProjectGgml({{w0.gk, k0}, {w0.gv, v0}, {w1.gk, k1}, {w1.gv, v1}},
                    hidden_, rows, stream_);
      } else {
        Project({{w0.k, k0}, {w0.v, v0}, {w1.k, k1}, {w1.v, v1}}, draft_act_,
                rows, stream_);
      }
      prepare_draft(i, k0, v0);
      prepare_draft(i + 1, k1, v1);
      i += 2;
    } else {
      const DraftLayer& w = draft_->layers[i];
      if (c.is_gguf) {
        ProjectGgml({{w.gk, fused_}, {w.gv, fused_part_}}, hidden_, rows,
                    stream_);
      } else {
        Project({{w.k, fused_}, {w.v, fused_part_}}, draft_act_, rows, stream_);
      }
      prepare_draft(i, fused_, fused_part_);
      ++i;
    }
  }
}

void Executor::Forward(KvCache& cache, std::span<const std::int32_t> tokens,
                       std::uint32_t first_position, std::uint32_t logit_rows) {
  const Run run{.cache = &cache,
                .rows = static_cast<std::uint32_t>(tokens.size()),
                .first_position = first_position};
  (void)Forward(std::span(&run, 1), tokens, logit_rows);
}

bool Executor::Forward(std::span<const Run> runs,
                       std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, const Between& between) {
  const Config& c = model_.config;
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (tokens.empty() || tokens.size() > max_rows_ || logit_rows > rows ||
      logit_rows > max_logit_rows_)
    throw std::invalid_argument("muse_glimmer: forward out of range");
  std::size_t total = 0;
  for (const Run& run : runs) {
    if (run.rows == 0 || run.first_position > run.cache->max_context ||
        run.rows > run.cache->max_context - run.first_position)
      throw std::invalid_argument("muse_glimmer: run out of range");
    for (const InputRows& input : run.inputs) {
      if (input.row > run.rows || input.count > run.rows - input.row)
        throw std::invalid_argument("muse_glimmer: input rows out of range");
    }
    total += run.rows;
  }
  if (total != rows)
    throw std::invalid_argument("muse_glimmer: runs and tokens differ");
  for (const std::int32_t token : tokens) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
      throw std::invalid_argument("muse_glimmer: token out of range");
  }
  std::unique_lock<std::recursive_mutex> lock;
  if (pool_) {
    lock = pool_->Lock();
    // Room for one run may come from another, which then has to choose anew.
    for (const Run& run : runs)
      run.cache->blocks->Write(run.first_position,
                               run.first_position + run.rows);
  }
  for (const Run& run : runs)
    run.cache->hia.Begin(run.first_position, run.rows);
  // The previous forward may still be reading the token buffer.
  Check(hipStreamSynchronize(stream_), "forward");
  std::ranges::copy(tokens, tokens_);
  if (c.qat_rounding)
    EmbedTokens(model_.embedding, tokens_, x_, rows, c.rms_eps, stream_);
  else
    EmbedGgml(model_.gembedding, tokens_, x_, rows, c.rms_eps, stream_);
  std::size_t first = 0;
  for (const Run& run : runs) {
    for (const InputRows& input : run.inputs) {
      Check(hipMemcpyAsync(
                x_ + (first + input.row) * c.hidden_size, input.data,
                std::size_t{input.count} * c.hidden_size * sizeof(float),
                hipMemcpyDeviceToDevice, stream_),
            "input rows");
    }
    first += run.rows;
  }
  AddNormQuantize({.x = x_,
                   .add = nullptr,
                   .add_gain = nullptr,
                   .add_eps = 0.0F,
                   .gain = model_.layers[0].attn_norm,
                   .eps = c.rms_eps,
                   .out = act_,
                   .rows = rows,
                   .cols = c.hidden_size,
                   .out_float = c.qat_rounding ? nullptr : xn_,
                   .out_q8 = c.qat_rounding ? Q8Activations{} : q8_act_},
                  stream_);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    Layer(runs, i, rows);
    if (draft_ != nullptr)
      FuseDraft(runs, i, rows);
    if (tap_)
      tap_(i, x_, rows, stream_);
    if (between && i + 1 < c.num_layers && !between(i)) {
      last_rows_ = last_logit_rows_ = 0;
      return false;
    }
  }
  for (const Run& run : runs)
    run.cache->hia.ready = run.cache->hia.built;
  last_rows_ = rows;
  Logits(rows - logit_rows, logit_rows);
  return true;
}

void Executor::SelectLogits(std::uint32_t row) {
  if (row >= last_rows_)
    throw std::invalid_argument("muse_glimmer: no such row");
  Logits(row, 1);
}

void Executor::Logits(std::uint32_t first_row, std::uint32_t rows) {
  const Config& c = model_.config;
  last_logit_rows_ = rows;
  if (rows == 0)
    return;
  const std::size_t skip = first_row;
  if (!c.qat_rounding) {
    // xn_ and q8_act_ hold the normalized output rows.
    const Q8Activations q8_slice{
        .codes = q8_act_.codes + skip * (c.hidden_size / 4),
        .scales = q8_act_.scales + skip * (c.hidden_size / 32),
        .sums = q8_act_.sums + skip * (c.hidden_size / 32)};
    ProjectGgml(model_.glm_head, xn_ + skip * c.hidden_size, logits_, rows,
                stream_, &q8_slice);
    CapLogits(logits_, std::size_t{rows} * c.vocab_size, c.output_multiplier,
              c.final_logit_softcap, stream_);
    return;
  }
  // act_ holds the normalized output rows.
  Project({{model_.lm_head, logits_}},
          {.codes = act_.codes + skip * (c.hidden_size / 4),
           .sums = act_.sums + skip * (c.hidden_size / kGroupSize),
           .scale = act_.scale + skip},
          rows, stream_);
  CapLogits(logits_, std::size_t{rows} * c.vocab_size, c.output_multiplier,
            c.final_logit_softcap, stream_);
}

void Executor::Synchronize() const {
  Check(hipStreamSynchronize(stream_), "forward");
}

void Executor::ReadLogits(std::vector<float>* out) {
  out->resize(std::size_t{last_logit_rows_} * model_.config.vocab_size);
  Check(hipStreamSynchronize(stream_), "forward");
  Check(hipMemcpy(out->data(), logits_, out->size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "reading logits");
}

std::vector<std::int32_t> Executor::ReadArgmax() {
  ArgmaxRows(logits_, argmax_, last_logit_rows_, model_.config.vocab_size,
             stream_);
  Check(hipStreamSynchronize(stream_), "forward");
  return {argmax_, argmax_ + last_logit_rows_};
}

}  // namespace gufo::models::muse_glimmer::rocm
