#include "hip/drafter.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "hip/packed_gemm.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer drafter: ") + what +
                             ": " + hipGetErrorString(status));
}

/// Places arrays in one allocation; with a null base it only measures.
struct Layout {
  template<class T>
  void operator()(T*& pointer, std::size_t count) {
    if (base != nullptr)
      pointer = reinterpret_cast<T*>(base + size);
    size += (count * sizeof(T) + 255) / 256 * 256;
  }
  std::uint8_t* base{nullptr};
  std::size_t size{0};
};

constexpr std::uint32_t kDrafts = kDraftBlock - 1;

}  // namespace

Drafter::Drafter(const DeviceModel& target, const DraftModel& draft,
                 std::uint32_t max_blocks)
    : target_(target), draft_(draft), max_blocks_(max_blocks) {
  const DraftConfig& c = draft.config;
  const std::size_t rows = std::size_t{max_blocks} * kDraftBlock;
  const std::size_t drafts = std::size_t{max_blocks} * kDrafts;
  const std::size_t widest = std::max({c.hidden_size, c.ffn_size, c.QDim()});
  const auto device = [&](Layout place) {
    place(x_, rows * c.hidden_size);
    place(h_, rows * c.hidden_size);
    place(y_, rows * c.hidden_size);
    place(dynamic_, rows * 2 * kConvTaps * c.ConvGroups());
    place(q_, rows * c.QDim());
    place(q_half_, rows * c.QDim());
    place(k_, rows * c.KvDim());
    place(v_, rows * c.KvDim());
    place(gate_, rows * c.ffn_size);
    place(up_, rows * c.ffn_size);
    place(condition_, drafts * c.rank);
    place(logits_, drafts * c.vocab_size);
    place(act_.codes, rows * widest / 4);
    place(act_.sums, rows * widest / kGroupSize);
    place(act_.scale, rows);
    return place.size;
  };
  const auto host = [&](Layout place) {
    place(tokens_, rows);
    place(anchors_, max_blocks);
    place(candidates_, drafts * kCandidates);
    place(scores_, drafts * kCandidates * kCandidates);
    return place.size;
  };
  Check(hipStreamCreate(&stream_), "stream");
  Check(hipMalloc(&scratch_, device({})), "scratch memory");
  (void)device({.base = static_cast<std::uint8_t*>(scratch_)});
  Check(hipHostMalloc(&host_, host({})), "host memory");
  (void)host({.base = static_cast<std::uint8_t*>(host_)});
}

Drafter::~Drafter() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  (void)hipFree(scratch_);
  (void)hipHostFree(host_);
}

void Drafter::Draft(std::span<const Request> requests) {
  const DraftConfig& c = draft_.config;
  if (requests.empty() || requests.size() > max_blocks_)
    throw std::invalid_argument("muse_glimmer: draft out of range");
  const auto blocks = static_cast<std::uint32_t>(requests.size());
  const std::uint32_t rows = blocks * kDraftBlock;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    if (requests[b].anchor < 0 ||
        static_cast<std::uint32_t>(requests[b].anchor) >= c.vocab_size)
      throw std::invalid_argument("muse_glimmer: token out of range");
    std::int32_t* const tokens = tokens_ + std::size_t{b} * kDraftBlock;
    std::fill_n(tokens, kDraftBlock, c.mask_token);
    tokens[0] = anchors_[b] = requests[b].anchor;
  }
  const std::uint32_t projected = 2 * kConvTaps * c.ConvGroups();
  const std::uint32_t hidden = c.hidden_size;
  if (target_.config.qat_rounding)
    EmbedTokens(target_.embedding, tokens_, x_, rows, 0.0F, stream_, false);
  else
    EmbedGgml(target_.gembedding, tokens_, x_, rows, 0.0F, stream_, false);
  ResidualNorm(x_, nullptr, draft_.layers[0].attn_norm, c.rms_eps, h_, rows,
               hidden, stream_);
  for (std::size_t i = 0; i < draft_.layers.size(); ++i) {
    const DraftLayer& w = draft_.layers[i];
    MultiplyBrain(w.attn_conv.projection, projected, h_, dynamic_, rows, hidden,
                  stream_);
    if (c.is_gguf) {
      Convolve(w.attn_conv, 0, dynamic_, h_, y_, rows, hidden, stream_);
      ProjectGgml({{w.gq, q_}, {w.gk, k_}, {w.gv, v_}}, y_, rows, stream_);
    } else {
      ConvolveQuantize(w.attn_conv, dynamic_, h_, act_, rows, hidden, stream_);
      Project({{w.q, q_}, {w.k, k_}, {w.v, v_}}, act_, rows, stream_);
    }
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const std::size_t row = std::size_t{b} * kDraftBlock;
      const KvView& view = requests[b].cache->draft[i];
      std::uint16_t* const q = q_half_ + row * c.QDim();
      PrepareAttention({.q = q_ + row * c.QDim(),
                        .k = k_ + row * c.KvDim(),
                        .v = v_ + row * c.KvDim(),
                        .q_out = q,
                        .cache = view,
                        .rows = kDraftBlock,
                        .heads = c.num_heads,
                        .kv_heads = c.num_kv_heads,
                        .first_position = requests[b].position,
                        .eps = c.rms_eps,
                        .qk_scale = 1.0F,
                        .q_gain = w.q_norm,
                        .k_gain = w.k_norm,
                        .turns = draft_.turns,
                        .int4_kv = false},
                       stream_);
      BlockAttention({.q = q,
                      .cache = view,
                      .out = q_ + row * c.QDim(),
                      .kv_heads = c.num_kv_heads,
                      .position = requests[b].position,
                      .window = c.sliding_window},
                     stream_);
    }
    if (c.is_gguf) {
      ProjectGgml({{w.go, y_}}, q_, rows, stream_);
    } else {
      QuantizeActivationRows(q_, act_, rows, c.QDim(), stream_);
      Project({{w.o, y_}}, act_, rows, stream_);
    }
    ConvolveResidualNorm(w.attn_conv, dynamic_, y_, x_, w.ffn_norm, c.rms_eps,
                         h_, rows, hidden, stream_);
    MultiplyBrain(w.ffn_conv.projection, projected, h_, dynamic_, rows, hidden,
                  stream_);
    if (c.is_gguf) {
      Convolve(w.ffn_conv, 0, dynamic_, h_, y_, rows, hidden, stream_);
      ProjectGgml({{w.gffn_gate, gate_}, {w.gffn_up, up_}}, y_, rows, stream_);
      SwiGluFloat(gate_, up_, gate_, std::size_t{rows} * c.ffn_size, stream_);
      ProjectGgml({{w.gffn_down, y_}}, gate_, rows, stream_);
    } else {
      ConvolveQuantize(w.ffn_conv, dynamic_, h_, act_, rows, hidden, stream_);
      Project({{w.ffn_gate, gate_}, {w.ffn_up, up_}}, act_, rows, stream_);
      SwiGluQuantize(gate_, up_, act_, rows, c.ffn_size, stream_);
      Project({{w.ffn_down, y_}}, act_, rows, stream_);
    }
    const float* next_norm = i + 1 < draft_.layers.size()
                                 ? draft_.layers[i + 1].attn_norm
                                 : draft_.output_norm;
    ConvolveResidualNorm(w.ffn_conv, dynamic_, y_, x_, next_norm, c.rms_eps, h_,
                         rows, hidden, stream_);
  }
  // The anchors' rows propose nothing.
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::size_t row = std::size_t{b} * kDraftBlock + 1;
    const std::size_t out = std::size_t{b} * kDrafts;
    MultiplyBrain(draft_.selector, c.rank, h_ + row * hidden,
                  condition_ + out * c.rank, kDrafts, hidden, stream_);
    if (target_.config.qat_rounding) {
      QuantizeActivationRows(h_ + row * hidden,
                             {.codes = act_.codes + out * (hidden / 4),
                              .sums = act_.sums + out * (hidden / kGroupSize),
                              .scale = act_.scale + out},
                             kDrafts, hidden, stream_);
    } else {
      Check(hipMemcpyAsync(y_ + out * hidden, h_ + row * hidden,
                           std::size_t{kDrafts} * hidden * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "packing rows");
    }
  }
  if (target_.config.qat_rounding)
    Project({{target_.lm_head, logits_}}, act_, blocks * kDrafts, stream_);
  else
    ProjectGgml({{target_.glm_head, logits_}}, y_, blocks * kDrafts, stream_);
  TopCandidates(logits_, candidates_, blocks * kDrafts, c.vocab_size, stream_,
                gate_);
  ScoreCandidates({.logits = logits_,
                   .candidates = candidates_,
                   .condition = condition_,
                   .predecessor = draft_.predecessor,
                   .successor = draft_.successor,
                   .anchors = anchors_,
                   .scores = scores_,
                   .vocab = c.vocab_size,
                   .rank = c.rank},
                  blocks * kDrafts, stream_);
  Check(hipStreamSynchronize(stream_), "drafting");
}

DraftLattice Drafter::Lattice(std::size_t request) const {
  return {.candidates = candidates_ + request * kDrafts * kCandidates,
          .scores = scores_ + request * kDrafts * kCandidates * kCandidates};
}

}  // namespace gufo::models::muse_glimmer::rocm
