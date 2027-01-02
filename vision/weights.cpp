#include "vision/weights.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <system_error>

#include "json_fields.hpp"
#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

using safetensors::Dtype;

std::uint16_t Bits(const std::uint8_t* data, std::size_t index) {
  std::uint16_t bits;
  std::memcpy(&bits, data + 2 * index, 2);
  return bits;
}

float Brain(const std::uint8_t* data, std::size_t index) {
  return std::bit_cast<float>(std::uint32_t{Bits(data, index)} << 16U);
}

float Half(const std::uint8_t* data, std::size_t index) {
  const std::uint16_t bits = Bits(data, index);
  const int exponent = (bits >> 10U) & 0x1F;
  const auto fraction = static_cast<float>(bits & 0x3FFU);
  // A trained scale or minimum is never infinite; reading one as a large
  // number keeps this total.
  const float magnitude = exponent == 0
                              ? std::ldexp(fraction, -24)
                              : std::ldexp(fraction + 1024.0F, exponent - 25);
  return (bits & 0x8000U) != 0 ? -magnitude : magnitude;
}

/// To the nearest bfloat16, ties to even.
float RoundToBrain(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return std::bit_cast<float>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) &
                              0xFFFF0000U);
}

std::optional<VisionConfig> ParseOrThrow(std::string_view text) {
  const json::Value root = json::parse(text);
  const json::Value* vision = root.find("vision_config");
  if (vision == nullptr || vision->is_null())
    return std::nullopt;
  const json::Value& v = *vision;
  const json::Value& t = Member(root, "text_config");
  VisionConfig c;
  c.num_layers = Positive(v, "num_hidden_layers");
  c.hidden_size = Positive(v, "hidden_size");
  c.ffn_size = Positive(v, "intermediate_size");
  c.num_heads = Positive(v, "num_attention_heads");
  c.patch_size = Positive(v, "patch_size");
  c.patch_temporal = Positive(v, "patch_temporal");
  c.merge_size = Positive(v, "merge_size");
  c.grid_side = Positive(v, "pos_emb_height");
  c.adapter_size = Positive(root, "projector_hidden_size");
  c.output_size = Positive(t, "hidden_size");
  c.norm_eps = PositiveReal(v, "layer_norm_eps");
  c.output_eps = PositiveReal(t, "rms_norm_eps");
  c.rope_theta = PositiveReal(Member(v, "rope_parameters"), "rope_theta");
  Require(Positive(v, "pos_emb_width") == c.grid_side,
          "the position table is not square");
  Require(v.member_str("hidden_act") == "gelu" &&
              root.member_str("projector_hidden_act") == "gelu",
          "the activation is not gelu");
  Require(c.hidden_size % c.num_heads == 0 && c.HeadDim() % 4 == 0 &&
              c.hidden_size % kVisionGroup == 0 &&
              c.ffn_size % kVisionGroup == 0,
          "unsupported dimensions");
  Require(c.MergedSize() == Positive(root, "out_hidden_size"),
          "out_hidden_size is not the merged patches' width");
  const auto& types = Member(v, "layer_types").items();
  Require(types.size() == c.num_layers,
          "layer_types does not cover every layer");
  for (const json::Value& type : types) {
    const bool full = type.str() == "full_attention";
    Require(full || type.str() == "window_attention",
            "unknown attention type in layer_types");
    c.full.push_back(full ? 1 : 0);
  }
  return c;
}

class Reader {
public:
  explicit Reader(const TensorFiles& tensors) : tensors_(tensors) {}

  [[nodiscard]] std::vector<float> Vector(const std::string& name,
                                          std::uint32_t size) const {
    const std::uint8_t* data = tensors_.Get(name, Dtype::kBF16, {size});
    std::vector<float> out(size);
    for (std::uint32_t i = 0; i < size; ++i)
      out[i] = Brain(data, i);
    return out;
  }
  [[nodiscard]] VisionNorm Norm(const std::string& name,
                                std::uint32_t size) const {
    return {Vector(name + ".weight", size), Vector(name + ".bias", size)};
  }
  [[nodiscard]] BrainMatrix Matrix(const std::string& name, std::uint32_t rows,
                                   std::uint32_t cols) const {
    return {rows, cols,
            tensors_.Get(name + ".weight", Dtype::kBF16, {rows, cols})};
  }
  /// 4-bit codes with a minimum, or INT8.
  [[nodiscard]] VisionLinear Linear(const std::string& name, std::uint32_t rows,
                                    std::uint32_t cols, bool int8) const {
    const std::uint64_t groups = cols / kVisionGroup;
    QuantizedMatrix m{.rows = rows, .cols = cols};
    if (int8) {
      m.codes = tensors_.Get(name + ".weight", Dtype::kI8, {rows, cols});
    } else {
      m.codes =
          tensors_.Get(name + ".weight_packed", Dtype::kU8, {rows, cols / 2});
      m.minimum =
          tensors_.Get(name + ".weight_min", Dtype::kF16, {rows, groups});
    }
    m.scale = tensors_.Get(name + ".weight_scale", Dtype::kF16, {rows, groups});
    return {m, Vector(name + ".bias", rows)};
  }

private:
  const TensorFiles& tensors_;
};

}  // namespace

std::optional<VisionConfig> VisionConfig::Parse(std::string_view json,
                                                std::string* error) {
  if (error != nullptr)
    error->clear();
  try {
    return ParseOrThrow(json);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("config.json, vision: ") + failure.what();
    return std::nullopt;
  }
}

void DecodeRow(const QuantizedMatrix& matrix, std::uint32_t row, float* out) {
  if (matrix.ggml_data != nullptr) {
    if (matrix.ggml_head != 0)
      row = GgufHeadRow(row, matrix.ggml_head);
    const std::size_t row_bytes =
        core::EncodedSizeBytes(matrix.ggml_type, matrix.cols);
    if (!quant::DequantizeRow(matrix.ggml_type,
                              matrix.ggml_data + std::size_t{row} * row_bytes,
                              out, matrix.cols))
      throw std::runtime_error("vision: cannot decode GGUF row");
    return;
  }
  const std::size_t groups = matrix.cols / kVisionGroup;
  const bool nibbles = matrix.minimum != nullptr;
  const std::uint8_t* codes =
      matrix.codes + std::size_t{row} * matrix.cols / (nibbles ? 2 : 1);
  for (std::size_t g = 0; g < groups; ++g) {
    const float scale = Half(matrix.scale, row * groups + g);
    const float minimum =
        nibbles ? Half(matrix.minimum, row * groups + g) : 0.0F;
    for (std::size_t i = 0; i < kVisionGroup; ++i) {
      const std::size_t at = g * kVisionGroup + i;
      const int code =
          nibbles ? (codes[at / 2] >> (4 * (at % 2))) & 0x0F
                  : static_cast<int>(static_cast<std::int8_t>(codes[at]));
      *out++ = RoundToBrain(static_cast<float>(code) * scale + minimum);
    }
  }
}

void DecodeRow(const BrainMatrix& matrix, std::uint32_t row, float* out) {
  if (matrix.ggml_data != nullptr) {
    const std::size_t row_bytes =
        core::EncodedSizeBytes(matrix.ggml_type, matrix.cols);
    if (!quant::DequantizeRow(matrix.ggml_type,
                              matrix.ggml_data + std::size_t{row} * row_bytes,
                              out, matrix.cols))
      throw std::runtime_error("vision: cannot decode GGUF row");
    return;
  }
  for (std::size_t i = 0; i < matrix.cols; ++i)
    out[i] = Brain(matrix.data, std::size_t{row} * matrix.cols + i);
}

namespace {

bool GgufTrailingOnes(std::span<const std::uint64_t> dims, std::size_t from) {
  for (std::size_t i = from; i < dims.size(); ++i) {
    if (dims[i] != 1)
      return false;
  }
  return true;
}

std::uint32_t GgufPositive(const core::GgufReader& reader,
                           const std::string& key) {
  const auto v = reader.GetMetadataUint32(key);
  if (!v || *v == 0 || *v > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error(key + " is missing or not a positive integer");
  return *v;
}

std::vector<float> GgufVec(const core::GgufReader& reader,
                           const std::string& name, std::uint32_t size) {
  const core::GgufTensorInfo* t = reader.FindTensor(name);
  if (t == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!t->sized || t->dimensions.empty() || t->dimensions[0] != size ||
      !GgufTrailingOnes(t->dimensions, 1))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  std::vector<float> out(size);
  if (!quant::DequantizeRow(t->type, t->data, out.data(), size))
    throw std::runtime_error("cannot decode tensor " + name);
  return out;
}

const core::GgufTensorInfo& GgufMat(const core::GgufReader& reader,
                                    const std::string& name, std::uint32_t rows,
                                    std::uint32_t cols) {
  const core::GgufTensorInfo* t = reader.FindTensor(name);
  if (t == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!t->sized || t->dimensions.size() < 2 || t->dimensions[0] != cols ||
      t->dimensions[1] != rows || !GgufTrailingOnes(t->dimensions, 2))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  return *t;
}

bool LoadGgufVision(const std::filesystem::path& file,
                    std::unique_ptr<core::GgufReader>* gguf_owner,
                    VisionWeights* out, std::string* error) {
  try {
    *gguf_owner = core::GgufReader::OpenFile(file, error);
    if (!*gguf_owner)
      return false;
    const core::GgufReader& r = **gguf_owner;
    Require(r.GetMetadataString("general.architecture") == "clip" &&
                r.GetMetadataBool("clip.has_vision_encoder").value_or(false),
            "not a clip vision mmproj GGUF");
    Require(
        r.GetMetadataString("clip.vision.projector_type") == "muse-glimmer-1.5",
        "unsupported clip.vision.projector_type");
    VisionConfig c;
    c.num_layers = GgufPositive(r, "clip.vision.block_count");
    c.hidden_size = GgufPositive(r, "clip.vision.embedding_length");
    c.ffn_size = GgufPositive(r, "clip.vision.feed_forward_length");
    c.num_heads = GgufPositive(r, "clip.vision.attention.head_count");
    c.patch_size = GgufPositive(r, "clip.vision.patch_size");
    c.merge_size = GgufPositive(r, "clip.vision.spatial_merge_size");
    c.output_size = GgufPositive(r, "clip.vision.projection_dim");
    c.norm_eps =
        r.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
            .value_or(1e-5F);
    c.output_eps = c.norm_eps;
    c.rope_theta = 10000.0F;
    c.patch_temporal = r.FindTensor("v.patch_embd.weight.1") != nullptr ? 2 : 1;

    const core::GgufTensorInfo* pos = r.FindTensor("v.position_embd.weight");
    Require(pos != nullptr && pos->sized && pos->dimensions.size() >= 2 &&
                pos->dimensions[0] == c.hidden_size &&
                GgufTrailingOnes(pos->dimensions, 2),
            "missing or malformed v.position_embd.weight");
    const auto grid_side = static_cast<std::uint32_t>(
        std::llround(std::sqrt(static_cast<double>(pos->dimensions[1]))));
    Require(std::uint64_t{grid_side} * grid_side == pos->dimensions[1],
            "position table is not square");
    c.grid_side = grid_side;

    const core::GgufTensorInfo* mm0 = r.FindTensor("mm.0.weight");
    Require(mm0 != nullptr && mm0->sized && mm0->dimensions.size() >= 2 &&
                mm0->dimensions[0] == c.MergedSize() &&
                GgufTrailingOnes(mm0->dimensions, 2),
            "missing or malformed mm.0.weight");
    c.adapter_size = static_cast<std::uint32_t>(mm0->dimensions[1]);
    Require(c.hidden_size % c.num_heads == 0 && c.HeadDim() % 4 == 0 &&
                c.hidden_size % kVisionGroup == 0 &&
                c.ffn_size % kVisionGroup == 0,
            "unsupported vision dimensions");
    c.full.resize(c.num_layers);
    for (std::uint32_t i = 0; i < c.num_layers; ++i)
      c.full[i] = (i % 4 == 3 || i + 1 == c.num_layers) ? 1 : 0;

    // Patch embedding: sum temporal frames [14, 14, 3, hidden] -> [hidden][588]
    const std::uint32_t values = c.PatchValues();
    const std::size_t patch_elems = std::size_t{c.hidden_size} * values;
    out->patch.assign(patch_elems, 0.0F);
    const auto add_patch = [&](const std::string& name) {
      const core::GgufTensorInfo* t = r.FindTensor(name);
      Require(t != nullptr && t->sized && t->ElementCount() == patch_elems,
              "missing or malformed patch embedding");
      std::vector<float> tmp(patch_elems);
      Require(quant::DequantizeRow(t->type, t->data, tmp.data(), patch_elems),
              "cannot decode patch embedding");
      for (std::size_t i = 0; i < patch_elems; ++i)
        out->patch[i] += tmp[i];
    };
    add_patch("v.patch_embd.weight");
    if (c.patch_temporal == 2)
      add_patch("v.patch_embd.weight.1");

    // Position table [grid_side^2][hidden]
    const std::size_t pos_elems =
        std::size_t{c.grid_side} * c.grid_side * c.hidden_size;
    out->positions.resize(pos_elems);
    Require(quant::DequantizeRow(pos->type, pos->data, out->positions.data(),
                                 pos_elems),
            "cannot decode v.position_embd.weight");

    const auto norm = [&](const std::string& name) -> VisionNorm {
      return {GgufVec(r, name + ".weight", c.hidden_size),
              GgufVec(r, name + ".bias", c.hidden_size)};
    };
    out->norm_pre = norm("v.pre_ln");
    out->norm_post = norm("v.post_ln");

    const auto linear = [&](const std::string& name, std::uint32_t rows,
                            std::uint32_t cols) -> VisionLinear {
      const std::string weight_name = name + ".weight";
      const auto& t = GgufMat(r, weight_name, rows, cols);
      QuantizedMatrix m{.rows = rows,
                        .cols = cols,
                        .ggml_type = t.type,
                        .ggml_data = static_cast<const std::uint8_t*>(t.data)};
      return {m, GgufVec(r, name + ".bias", rows)};
    };
    // Queries and keys, back in the order that the rotation expects.
    const auto rotated = [&](const std::string& name) -> VisionLinear {
      VisionLinear out = linear(name, c.hidden_size, c.hidden_size);
      out.weight.ggml_head = c.HeadDim();
      const std::vector<float> bias = out.bias;
      for (std::uint32_t i = 0; i < c.hidden_size; ++i)
        out.bias[i] = bias[GgufHeadRow(i, c.HeadDim())];
      return out;
    };
    out->layers.reserve(c.num_layers);
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      const std::string blk = "v.blk." + std::to_string(i) + ".";
      out->layers.push_back({
          .norm1 = norm(blk + "ln1"),
          .norm2 = norm(blk + "ln2"),
          .q = rotated(blk + "attn_q"),
          .k = rotated(blk + "attn_k"),
          .v = linear(blk + "attn_v", c.hidden_size, c.hidden_size),
          .o = linear(blk + "attn_out", c.hidden_size, c.hidden_size),
          .up = linear(blk + "ffn_up", c.ffn_size, c.hidden_size),
          .down = linear(blk + "ffn_down", c.hidden_size, c.ffn_size),
      });
    }
    const auto brain = [&](const std::string& name, std::uint32_t rows,
                           std::uint32_t cols) -> BrainMatrix {
      const auto& t = GgufMat(r, name, rows, cols);
      return {.rows = rows,
              .cols = cols,
              .ggml_type = t.type,
              .ggml_data = static_cast<const std::uint8_t*>(t.data)};
    };
    out->adapter_in = brain("mm.0.weight", c.adapter_size, c.MergedSize());
    out->adapter_out = brain("mm.1.weight", c.adapter_size, c.adapter_size);
    out->projection = brain("mm.2.weight", c.output_size, c.adapter_size);
    out->config = std::move(c);
    return true;
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("mmproj gguf: ") + failure.what();
    return false;
  }
}

}  // namespace

std::unique_ptr<VisionWeights> VisionWeights::Open(
    const std::filesystem::path& directory, std::string* error) {
  std::error_code ignored;
  if (std::filesystem::is_regular_file(directory, ignored)) {
    std::unique_ptr<VisionWeights> out(new VisionWeights());
    if (!LoadGgufVision(directory, &out->gguf_, out.get(), error))
      return nullptr;
    return out;
  }
  std::string why;
  std::unique_ptr<VisionWeights> out(new VisionWeights());
  try {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read " +
                               (directory / "config.json").string());
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    auto config = VisionConfig::Parse(text, &why);
    if (config) {
      const VisionConfig& c = *config;
      const TensorFiles tensors(directory, &out->shards_);
      const Reader read(tensors);
      const std::string tower = "model.vision_tower.";
      const std::uint32_t values = c.PatchValues();
      const BrainMatrix frames =
          read.Matrix(tower + "patch_embedder.patch_embedding", c.hidden_size,
                      values * c.patch_temporal);
      out->patch.assign(std::size_t{c.hidden_size} * values, 0.0F);
      std::vector<float> row(frames.cols);
      for (std::uint32_t r = 0; r < frames.rows; ++r) {
        DecodeRow(frames, r, row.data());
        for (std::uint32_t i = 0; i < frames.cols; ++i)
          out->patch[std::size_t{r} * values + i % values] += row[i];
      }
      const BrainMatrix table =
          read.Matrix(tower + "patch_embedder.position_embedding_table",
                      c.grid_side * c.grid_side, c.hidden_size);
      out->positions.resize(std::size_t{table.rows} * table.cols);
      for (std::uint32_t r = 0; r < table.rows; ++r)
        DecodeRow(table, r,
                  out->positions.data() + std::size_t{r} * table.cols);
      out->norm_pre = read.Norm(tower + "ln_pre", c.hidden_size);
      out->norm_post = read.Norm(tower + "ln_post", c.hidden_size);
      for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string layer = tower + "layers." + std::to_string(i) + ".";
        const std::uint32_t n = c.hidden_size;
        out->layers.push_back({
            .norm1 = read.Norm(layer + "norm1", n),
            .norm2 = read.Norm(layer + "norm2", n),
            .q = read.Linear(layer + "attn.q_proj", n, n, false),
            .k = read.Linear(layer + "attn.k_proj", n, n, false),
            .v = read.Linear(layer + "attn.v_proj", n, n, true),
            .o = read.Linear(layer + "attn.proj", n, n, false),
            .up = read.Linear(layer + "mlp.fc1", c.ffn_size, n, false),
            .down = read.Linear(layer + "mlp.fc2", n, c.ffn_size, true),
        });
      }
      out->adapter_in = read.Matrix("model.vision_adapter.fc1", c.adapter_size,
                                    c.MergedSize());
      out->adapter_out = read.Matrix("model.vision_adapter.fc2", c.adapter_size,
                                     c.adapter_size);
      out->projection =
          read.Matrix("model.vision_projection", c.output_size, c.adapter_size);
      out->config = std::move(*config);
      if (error != nullptr)
        error->clear();
      return out;
    }
  } catch (const std::exception& failure) {
    why = std::string("vision: ") + failure.what();
  }
  if (error != nullptr)
    *error = why;
  return nullptr;
}

}  // namespace gufo::models::muse_glimmer::vision
