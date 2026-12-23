#include "draft_weights.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <limits>
#include <span>
#include <system_error>
#include <utility>
#include <variant>

#include "json_fields.hpp"
#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using safetensors::Dtype;

DraftConfig ParseOrThrow(std::string_view text, const Config& target) {
  const json::Value root = json::parse(text);
  const json::Value& names = Member(root, "architectures");
  Require(names.is_array() && names.items().size() == 1 &&
              names.items()[0].str() == "DFlash2DraftModel",
          "not a DFlash2 drafter");
  const json::Value& quant = Member(root, "quantization_config");
  Require(quant.member_str("quant_method") == "fractional_q4" &&
              quant.member_str("format") == "packed" &&
              quant.member_size("bits") == 4 &&
              quant.member_size("group_size") == kGroupSize,
          "weights are not packed INT4 with groups of 256 (use the "
          "Muse-Glimmer-1.5-30B-INT4-assistant repository)");
  DraftConfig c;
  c.num_layers = Positive(root, "num_hidden_layers");
  c.hidden_size = Positive(root, "hidden_size");
  c.ffn_size = Positive(root, "intermediate_size");
  c.num_heads = Positive(root, "num_attention_heads");
  c.num_kv_heads = Positive(root, "num_key_value_heads");
  c.head_dim = Positive(root, "head_dim");
  c.vocab_size = Positive(root, "vocab_size");
  c.sliding_window = Positive(root, "sliding_window");
  c.rms_eps = PositiveReal(root, "rms_norm_eps");
  const json::Value& rope = Member(root, "rope_parameters");
  c.rope_theta = PositiveReal(rope, "rope_theta");
  Require(rope.member_str("rope_type") == "default", "unknown rope_type");
  Require(root.member_str("hidden_act") == "silu", "hidden_act is not silu");
  Require(!Member(root, "attention_bias").as_bool(true),
          "attention biases are not supported");
  const auto& types = Member(root, "layer_types").items();
  Require(types.size() == c.num_layers,
          "layer_types does not cover every layer");
  for (const json::Value& type : types)
    Require(type.str() == "sliding_attention",
            "only sliding attention is supported");

  const json::Value& d = Member(root, "dflash_config");
  c.block_size = Positive(d, "block_size");
  c.mask_token = static_cast<std::int32_t>(Positive(d, "mask_token_id"));
  c.conv_group = Positive(d, "conv_group_size");
  c.rank = Positive(d, "selector_rank");
  c.top_k = Positive(d, "selector_top_k");
  Require(Positive(d, "conv_kernel_size") == kConvTaps,
          "conv_kernel_size is not 2");
  for (const json::Value& layer : Member(d, "target_layer_ids").items()) {
    const std::size_t id = layer.as_size(target.num_layers);
    Require(id < target.num_layers &&
                (c.target_layers.empty() || id > c.target_layers.back()),
            "target_layer_ids are not ascending layers of the model");
    c.target_layers.push_back(static_cast<std::uint32_t>(id));
  }
  Require(!c.target_layers.empty(), "target_layer_ids is empty");
  Require(Positive(root, "num_target_layers") == target.num_layers &&
              c.hidden_size == target.hidden_size &&
              c.vocab_size == target.vocab_size,
          "it drafts for another model");
  Require(c.block_size > 1 && c.top_k <= c.vocab_size &&
              static_cast<std::uint32_t>(c.mask_token) < c.vocab_size,
          "invalid dflash_config");
  Require(c.num_heads % c.num_kv_heads == 0 && c.head_dim % 2 == 0 &&
              c.hidden_size % c.conv_group == 0 &&
              c.ffn_size % kGroupSize == 0 && c.QDim() % kGroupSize == 0,
          "unsupported dimensions");
  return c;
}

std::uint32_t GgufCount(const core::GgufReader& reader,
                        const std::string& key) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value || *value == 0 ||
      *value > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error(key + " is missing or not a positive integer");
  return *value;
}

float GgufReal(const core::GgufReader& reader, const std::string& key) {
  const auto value = reader.GetMetadataFloat32(key);
  if (!value || !std::isfinite(*value) || *value <= 0.0F)
    throw std::runtime_error(key + " is missing or not a positive number");
  return *value;
}

bool HasTrailingOnes(std::span<const std::uint64_t> dims, std::size_t from) {
  for (std::size_t i = from; i < dims.size(); ++i) {
    if (dims[i] != 1)
      return false;
  }
  return true;
}

DraftConfig FromGgufOrThrow(const core::GgufReader& reader,
                            const Config& target) {
  constexpr std::string_view kPrefix = "dflash";
  Require(reader.GetMetadataString("general.architecture") == kPrefix,
          "general.architecture is not dflash");
  const auto key = [&](const char* name) {
    return std::string(kPrefix) + "." + name;
  };
  DraftConfig c;
  c.num_layers = GgufCount(reader, key("block_count"));
  c.hidden_size = GgufCount(reader, key("embedding_length"));
  c.ffn_size = GgufCount(reader, key("feed_forward_length"));
  c.num_heads = GgufCount(reader, key("attention.head_count"));
  c.num_kv_heads = GgufCount(reader, key("attention.head_count_kv"));
  c.head_dim = GgufCount(reader, key("attention.key_length"));
  Require(GgufCount(reader, key("attention.value_length")) == c.head_dim,
          "key and value lengths differ");
  c.vocab_size = target.vocab_size;
  c.sliding_window = GgufCount(reader, key("attention.sliding_window"));
  c.rms_eps = GgufReal(reader, key("attention.layer_norm_rms_epsilon"));
  c.rope_theta = GgufReal(reader, key("rope.freq_base"));
  c.block_size = GgufCount(reader, key("block_size"));
  c.conv_group = GgufCount(reader, key("conv_group_size"));
  c.rank = GgufCount(reader, key("selector_rank"));
  c.top_k = GgufCount(reader, key("selector_top_k"));
  Require(GgufCount(reader, key("conv_kernel_size")) == kConvTaps,
          "conv_kernel_size is not 2");
  const auto mask = reader.GetMetadataUint32("tokenizer.ggml.mask_token_id");
  Require(mask.has_value() && *mask < c.vocab_size,
          "missing or invalid tokenizer.ggml.mask_token_id");
  c.mask_token = static_cast<std::int32_t>(*mask);

  // GGUF dflash.target_layers records 1-based target layer inputs (e.g.
  // [2, 14, 26, 38, 50]), which are the outputs of 0-based layers [1, 13, ...].
  const auto* meta = reader.FindMetadata(key("target_layers"));
  Require(meta != nullptr, "missing dflash.target_layers");
  std::vector<std::uint64_t> raw_layers;
  if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    raw_layers = *u;
  } else if (const auto* s =
                 std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    for (const auto v : *s) {
      Require(v > 0, "invalid dflash.target_layers entry");
      raw_layers.push_back(static_cast<std::uint64_t>(v));
    }
  }
  Require(!raw_layers.empty(), "dflash.target_layers is empty");
  for (const std::uint64_t entry : raw_layers) {
    Require(entry >= 1 && entry <= target.num_layers,
            "dflash.target_layers out of range for target model");
    const auto id = static_cast<std::uint32_t>(entry - 1);
    Require(c.target_layers.empty() || id > c.target_layers.back(),
            "dflash.target_layers are not ascending");
    c.target_layers.push_back(id);
  }
  Require(c.hidden_size == target.hidden_size, "it drafts for another model");
  Require(c.block_size > 1 && c.top_k <= c.vocab_size, "invalid dflash config");
  Require(c.num_heads % c.num_kv_heads == 0 && c.head_dim % 2 == 0 &&
              c.hidden_size % c.conv_group == 0 &&
              c.ffn_size % kGroupSize == 0 && c.QDim() % kGroupSize == 0,
          "unsupported dimensions");
  c.is_gguf = true;
  return c;
}

GgmlMatrix GgufMatrix(const core::GgufReader& reader, const std::string& name,
                      std::uint32_t rows, std::uint32_t cols) {
  const core::GgufTensorInfo* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!tensor->sized || tensor->dimensions.size() < 2 ||
      tensor->dimensions[0] != cols || tensor->dimensions[1] != rows ||
      !HasTrailingOnes(tensor->dimensions, 2))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  if (!SupportedGgmlType(tensor->type))
    throw std::runtime_error("tensor " + name + " has an unsupported type");
  GgmlMatrix m{.rows = rows,
               .cols = cols,
               .type = tensor->type,
               .data = static_cast<const std::uint8_t*>(tensor->data)};
  if (m.RowBytes() == 0 || m.SizeBytes() != tensor->size_bytes)
    throw std::runtime_error("tensor " + name + " has an unexpected size");
  return m;
}

std::vector<float> GgufVector(const core::GgufReader& reader,
                              const std::string& name, std::uint32_t size) {
  const core::GgufTensorInfo* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!tensor->sized || tensor->dimensions.empty() ||
      tensor->dimensions[0] != size || !HasTrailingOnes(tensor->dimensions, 1))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  std::vector<float> out(size);
  if (!quant::DequantizeRow(tensor->type, tensor->data, out.data(), size))
    throw std::runtime_error("cannot read tensor " + name);
  return out;
}

const std::uint8_t* GgufBrain(const core::GgufReader& reader,
                              const std::string& name,
                              std::initializer_list<std::uint64_t> dims,
                              std::vector<std::vector<std::uint8_t>>* owned) {
  const core::GgufTensorInfo* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!tensor->sized || tensor->dimensions.size() < dims.size() ||
      !HasTrailingOnes(tensor->dimensions, dims.size()))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  std::size_t idx = 0;
  std::size_t total = 1;
  for (const std::uint64_t d : dims) {
    if (tensor->dimensions[idx++] != d)
      throw std::runtime_error("tensor " + name + " has an unexpected shape");
    total *= d;
  }
  if (tensor->type == core::GgmlType::kBF16)
    return static_cast<const std::uint8_t*>(tensor->data);
  // Convert F32/F16/quantized tensor (e.g. F32 conv bases) to BF16.
  std::vector<float> floats(total);
  if (!quant::DequantizeRow(tensor->type, tensor->data, floats.data(), total))
    throw std::runtime_error("cannot decode tensor " + name);
  std::vector<std::uint8_t> bf16(total * 2);
  for (std::size_t i = 0; i < total; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(floats[i]);
    const auto rounded = static_cast<std::uint16_t>(
        (bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
    std::memcpy(&bf16[2 * i], &rounded, 2);
  }
  owned->push_back(std::move(bf16));
  return owned->back().data();
}

}  // namespace

std::optional<DraftConfig> DraftConfig::FromGguf(const core::GgufReader& reader,
                                                 const Config& target,
                                                 std::string* error) {
  try {
    return FromGgufOrThrow(reader, target);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("drafter gguf: ") + failure.what();
    return std::nullopt;
  }
}

std::optional<DraftConfig> DraftConfig::Parse(std::string_view json,
                                              const Config& target,
                                              std::string* error) {
  try {
    return ParseOrThrow(json, target);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("drafter config.json: ") + failure.what();
    return std::nullopt;
  }
}

std::unique_ptr<DraftWeights> DraftWeights::Open(
    const std::filesystem::path& path, const Config& target,
    std::string* error) {
  std::error_code ignored;
  if (std::filesystem::is_regular_file(path, ignored)) {
    try {
      std::unique_ptr<DraftWeights> out(new DraftWeights());
      out->gguf_ = core::GgufReader::OpenFile(path, error);
      if (!out->gguf_)
        return nullptr;
      const core::GgufReader& reader = *out->gguf_;
      auto config = DraftConfig::FromGguf(reader, target, error);
      if (!config)
        return nullptr;
      const DraftConfig& c = *config;
      const std::uint64_t hidden = c.hidden_size;
      const auto fused =
          c.hidden_size * static_cast<std::uint32_t>(c.target_layers.size());
      out->ggml_fuse = GgufMatrix(reader, "fc.weight", c.hidden_size, fused);
      out->context_norm =
          GgufVector(reader, "enc.output_norm.weight", c.hidden_size);
      out->output_norm =
          GgufVector(reader, "output_norm.weight", c.hidden_size);
      out->selector = GgufBrain(reader, "selector_hidden.weight",
                                {hidden, c.rank}, &out->owned_bf16_);
      out->predecessor = GgufBrain(reader, "selector_predecessor.weight",
                                   {c.rank, c.vocab_size}, &out->owned_bf16_);
      out->successor = GgufBrain(reader, "selector_successor.weight",
                                 {c.rank, c.vocab_size}, &out->owned_bf16_);
      for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string blk = "blk." + std::to_string(i) + ".";
        const auto conv = [&](const std::string& kind) -> DraftConv {
          return {.base = GgufBrain(reader, blk + kind + "_conv_base",
                                    {hidden, kConvTaps, 2}, &out->owned_bf16_),
                  .projection = GgufBrain(
                      reader, blk + kind + "_conv_proj.weight",
                      {hidden, std::uint64_t{2} * kConvTaps * c.ConvGroups()},
                      &out->owned_bf16_)};
        };
        DraftLayerWeights layer;
        layer.ggml = {
            .q = GgufMatrix(reader, blk + "attn_q.weight", c.QDim(),
                            c.hidden_size),
            .k = GgufMatrix(reader, blk + "attn_k.weight", c.KvDim(),
                            c.hidden_size),
            .v = GgufMatrix(reader, blk + "attn_v.weight", c.KvDim(),
                            c.hidden_size),
            .o = GgufMatrix(reader, blk + "attn_output.weight", c.hidden_size,
                            c.QDim()),
            .ffn_gate = GgufMatrix(reader, blk + "ffn_gate.weight", c.ffn_size,
                                   c.hidden_size),
            .ffn_up = GgufMatrix(reader, blk + "ffn_up.weight", c.ffn_size,
                                 c.hidden_size),
            .ffn_down = GgufMatrix(reader, blk + "ffn_down.weight",
                                   c.hidden_size, c.ffn_size),
        };
        layer.attn_conv = conv("attn");
        layer.ffn_conv = conv("ffn");
        layer.attn_norm =
            GgufVector(reader, blk + "attn_norm.weight", c.hidden_size);
        layer.ffn_norm =
            GgufVector(reader, blk + "ffn_norm.weight", c.hidden_size);
        layer.q_norm =
            GgufVector(reader, blk + "attn_q_norm.weight", c.head_dim);
        layer.k_norm =
            GgufVector(reader, blk + "attn_k_norm.weight", c.head_dim);
        out->layers.push_back(std::move(layer));
      }
      out->config = std::move(*config);
      return out;
    } catch (const std::exception& failure) {
      if (error != nullptr)
        *error = std::string("drafter: ") + failure.what();
      return nullptr;
    }
  }
  const std::filesystem::path& directory = path;
  try {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read " +
                               (directory / "config.json").string());
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    auto config = DraftConfig::Parse(text, target, error);
    if (!config)
      return nullptr;
    std::unique_ptr<DraftWeights> out(new DraftWeights());
    const TensorFiles tensors(directory, &out->shards_);
    const DraftConfig& c = *config;
    const std::uint64_t hidden = c.hidden_size;
    const auto fused =
        c.hidden_size * static_cast<std::uint32_t>(c.target_layers.size());
    out->fuse = tensors.Packed("fc", c.hidden_size, fused);
    out->context_norm = tensors.Norm("hidden_norm", c.hidden_size, 0.0F);
    out->output_norm = tensors.Norm("norm", c.hidden_size, 0.0F);
    const std::string selector = "candidate_selector.";
    out->selector = tensors.Get(selector + "hidden_projection.weight",
                                Dtype::kBF16, {c.rank, hidden});
    out->predecessor = tensors.Get(selector + "predecessor_codebook",
                                   Dtype::kBF16, {c.vocab_size, c.rank});
    out->successor = tensors.Get(selector + "successor_codebook", Dtype::kBF16,
                                 {c.vocab_size, c.rank});
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      const std::string layer = "layers." + std::to_string(i) + ".";
      const std::string attn = layer + "self_attn.";
      const std::string mlp = layer + "mlp.";
      const auto conv = [&](const std::string& name) -> DraftConv {
        return {.base = tensors.Get(layer + name + ".base_kernel", Dtype::kBF16,
                                    {2, kConvTaps, hidden}),
                .projection = tensors.Get(
                    layer + name + ".kernel_projection.weight", Dtype::kBF16,
                    {std::uint64_t{2} * kConvTaps * c.ConvGroups(), hidden})};
      };
      out->layers.push_back({
          .q = tensors.Packed(attn + "q_proj", c.QDim(), c.hidden_size),
          .k = tensors.Packed(attn + "k_proj", c.KvDim(), c.hidden_size),
          .v = tensors.Packed(attn + "v_proj", c.KvDim(), c.hidden_size),
          .o = tensors.Packed(attn + "o_proj", c.hidden_size, c.QDim()),
          .ffn_gate =
              tensors.Packed(mlp + "gate_proj", c.ffn_size, c.hidden_size),
          .ffn_up = tensors.Packed(mlp + "up_proj", c.ffn_size, c.hidden_size),
          .ffn_down =
              tensors.Packed(mlp + "down_proj", c.hidden_size, c.ffn_size),
          .attn_conv = conv("attention_conv"),
          .ffn_conv = conv("mlp_conv"),
          .attn_norm =
              tensors.Norm(layer + "input_layernorm", c.hidden_size, 0.0F),
          .ffn_norm = tensors.Norm(layer + "post_attention_layernorm",
                                   c.hidden_size, 0.0F),
          .q_norm = tensors.Norm(attn + "q_norm", c.head_dim, 0.0F),
          .k_norm = tensors.Norm(attn + "k_norm", c.head_dim, 0.0F),
      });
    }
    out->config = std::move(*config);
    return out;
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("drafter: ") + failure.what();
    return nullptr;
  }
}

}  // namespace gufo::models::muse_glimmer
