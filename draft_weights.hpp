#ifndef GUFO_MODELS_MUSE_GLIMMER_DRAFT_WEIGHTS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_DRAFT_WEIGHTS_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "weights.hpp"

namespace gufo::models::muse_glimmer {

/// The DFlash2 drafter, from its `config.json`. The comments give the values
/// of the 30B model's.
struct DraftConfig {
  std::uint32_t num_layers{0};      ///< 5, all sliding
  std::uint32_t hidden_size{0};     ///< 6656
  std::uint32_t ffn_size{0};        ///< 19968
  std::uint32_t num_heads{0};       ///< 32
  std::uint32_t num_kv_heads{0};    ///< 8
  std::uint32_t head_dim{0};        ///< 128
  std::uint32_t vocab_size{0};      ///< 202048
  std::uint32_t sliding_window{0};  ///< 2048
  float rms_eps{0.0F};              ///< 1e-5
  float rope_theta{0.0F};           ///< 5e5
  std::uint32_t block_size{0};      ///< 16: the anchor and 15 masks
  std::int32_t mask_token{0};       ///< 201818
  std::uint32_t conv_group{0};      ///< 16 columns share a dynamic coefficient
  std::uint32_t rank{0};            ///< 256, of the candidate selector
  std::uint32_t top_k{0};           ///< 16 candidates per position
  /// Target layers whose outputs it reads: 1, 13, 25, 37, 49.
  std::vector<std::uint32_t> target_layers;
  bool is_gguf{false};

  [[nodiscard]] std::uint32_t QDim() const noexcept {
    return num_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t KvDim() const noexcept {
    return num_kv_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t ConvGroups() const noexcept {
    return hidden_size / conv_group;
  }

  /// Parses a `config.json` for a drafter of `target`.
  [[nodiscard]] static std::optional<DraftConfig> Parse(std::string_view json,
                                                        const Config& target,
                                                        std::string* error);
  /// Reads the `dflash.*` keys of a GGUF drafter for `target`.
  [[nodiscard]] static std::optional<DraftConfig> FromGguf(
      const core::GgufReader& reader, const Config& target, std::string* error);
};

/// Taps of the two-row convolutions: a row and the one before it.
inline constexpr std::uint32_t kConvTaps = 2;

/// A convolution pair around a sublayer. The coefficient of tap t of side s
/// (0 before the sublayer, 1 after it) for column c is
///   base[s][t][c] + (projection * input)[s][t][c / conv_group]
/// where `input` is the sublayer's normalized input row.
struct DraftConv {
  const std::uint8_t* base{nullptr};        ///< bf16 [2][2][hidden]
  const std::uint8_t* projection{nullptr};  ///< bf16 [4 * groups][hidden]
};

struct DraftGgmlLayer {
  GgmlMatrix q, k, v, o, ffn_gate, ffn_up, ffn_down;
};

struct DraftLayerWeights {
  PackedMatrix q, k, v, o, ffn_gate, ffn_up, ffn_down;
  DraftGgmlLayer ggml;
  DraftConv attn_conv, ffn_conv;
  std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
};

/// The drafter's files, which stay mapped. It embeds and scores with the
/// target's matrices.
class DraftWeights {
public:
  [[nodiscard]] static std::unique_ptr<DraftWeights> Open(
      const std::filesystem::path& path, const Config& target,
      std::string* error);

  [[nodiscard]] bool IsGguf() const noexcept { return gguf_ != nullptr; }

  DraftConfig config;
  PackedMatrix fuse;     ///< [hidden][target layers * hidden]
  GgmlMatrix ggml_fuse;  ///< GGUF drafters
  std::vector<float> context_norm, output_norm;
  std::vector<DraftLayerWeights> layers;
  const std::uint8_t* selector{nullptr};     ///< bf16 [rank][hidden]
  const std::uint8_t* predecessor{nullptr};  ///< bf16 [vocab][rank]
  const std::uint8_t* successor{nullptr};    ///< bf16 [vocab][rank]

private:
  DraftWeights() = default;
  std::vector<platform::ReadOnlyMappedFile> shards_;
  std::unique_ptr<core::GgufReader> gguf_;
  /// Owned BF16 copies of F32/F16 tensors (such as conv bases) in GGUF files.
  std::vector<std::vector<std::uint8_t>> owned_bf16_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_DRAFT_WEIGHTS_HPP_
