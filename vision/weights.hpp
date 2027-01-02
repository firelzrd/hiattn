#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_WEIGHTS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::muse_glimmer::vision {

/// Weights of one scale in the encoder's quantized matrices.
inline constexpr std::uint32_t kVisionGroup = 32;
inline constexpr std::uint32_t kChannels = 3;

/// Image encoder, read from `config.json`. The comments give the 30B values.
struct VisionConfig {
  std::uint32_t num_layers{0};      ///< 50
  std::uint32_t hidden_size{0};     ///< 1536
  std::uint32_t ffn_size{0};        ///< 8960
  std::uint32_t num_heads{0};       ///< 16
  std::uint32_t patch_size{0};      ///< 14
  std::uint32_t patch_temporal{0};  ///< 2; an image repeats its only frame.
  std::uint32_t merge_size{0};      ///< 2; merge_size^2 patches a token.
  std::uint32_t grid_side{0};       ///< 32: position table and window side.
  std::uint32_t adapter_size{0};    ///< 4096
  std::uint32_t output_size{0};     ///< 6656, the text model's width.
  float norm_eps{0.0F};             ///< 1e-5
  float output_eps{0.0F};           ///< 1e-5, the text model's RMS norm.
  float rope_theta{0.0F};           ///< 10000
  std::vector<std::uint8_t> full;   ///< Per layer: 1 attends everywhere.

  [[nodiscard]] std::uint32_t HeadDim() const noexcept {
    return hidden_size / num_heads;
  }
  /// Channel values of one patch of one frame.
  [[nodiscard]] std::uint32_t PatchValues() const noexcept {
    return kChannels * patch_size * patch_size;
  }
  [[nodiscard]] std::uint32_t MergedSize() const noexcept {
    return hidden_size * merge_size * merge_size;
  }

  /// Null with `*error` set when the encoder is not one this runtime
  /// implements, and with `*error` empty when the model has none.
  [[nodiscard]] static std::optional<VisionConfig> Parse(std::string_view json,
                                                         std::string* error);
};

/// Non-owning view of a quantized matrix. With `minimum`, column 2i is the low
/// nibble of byte i of its row and a weight is code * scale + minimum;
/// otherwise codes are INT8 and a weight is code * scale. Both round to
/// bfloat16. The fp16 data, [rows][cols / 32], is only byte-aligned.
struct QuantizedMatrix {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint8_t* codes{nullptr};
  const std::uint8_t* scale{nullptr};
  const std::uint8_t* minimum{nullptr};
  /// GGUF mmproj files: when non-null, rows are decoded from GGML storage.
  core::GgmlType ggml_type{core::GgmlType::kF32};
  const std::uint8_t* ggml_data{nullptr};
  /// Non-zero when the GGUF file interleaves the rows of each head of this
  /// many: see GgufHeadRow.
  std::uint32_t ggml_head{0};
};

/// Where a GGUF file has row `row` of the queries or keys. Rotated pairs are
/// `head` / 2 rows apart in Meta's files and here, and neighbors in GGUF.
[[nodiscard]] constexpr std::uint32_t GgufHeadRow(std::uint32_t row,
                                                  std::uint32_t head) noexcept {
  const std::uint32_t at = row % head;
  return row - at + 2 * (at % (head / 2)) + at / (head / 2);
}
void DecodeRow(const QuantizedMatrix& matrix, std::uint32_t row, float* out);

/// bfloat16 [rows][cols] (or GGML-stored rows when `ggml_data` is non-null).
struct BrainMatrix {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint8_t* data{nullptr};
  core::GgmlType ggml_type{core::GgmlType::kF32};
  const std::uint8_t* ggml_data{nullptr};
};
void DecodeRow(const BrainMatrix& matrix, std::uint32_t row, float* out);

struct VisionLinear {
  QuantizedMatrix weight;
  std::vector<float> bias;
};
struct VisionNorm {
  std::vector<float> weight, bias;
};
struct VisionLayer {
  VisionNorm norm1, norm2;
  VisionLinear q, k, v, o;
  VisionLinear up, down;
};

/// The image encoder of a Muse Glimmer INT4 directory; matrices stay mapped.
class VisionWeights {
public:
  /// Null as VisionConfig::Parse is, or with `*error` set when a tensor is
  /// absent or has the wrong type or shape.
  [[nodiscard]] static std::unique_ptr<VisionWeights> Open(
      const std::filesystem::path& directory, std::string* error);

  VisionConfig config;
  /// [hidden][patch values]: the sum over the frames, which are equal.
  std::vector<float> patch;
  std::vector<float> positions;  ///< [grid_side^2][hidden]
  VisionNorm norm_pre, norm_post;
  std::vector<VisionLayer> layers;
  BrainMatrix adapter_in, adapter_out;  ///< [4096][6144], [4096][4096]
  BrainMatrix projection;               ///< [6656][4096]

private:
  VisionWeights() = default;
  std::vector<platform::ReadOnlyMappedFile> shards_;
  std::unique_ptr<core::GgufReader> gguf_;
};

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_WEIGHTS_HPP_
