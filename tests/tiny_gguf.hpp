#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_

// A random GGUF model of the shape of tiny_model.hpp's, for tests of the
// GGUF path that need no checkpoint.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "tiny_model.hpp"
#include "vision/weights.hpp"

namespace gufo::models::muse_glimmer::test {

/// Bytes of one row of `cols` values and where the binary16 scale of its first
/// block sits (-1 without one).
struct GgmlLayout {
  std::size_t block_elements;
  std::size_t block_bytes;
  int scale_offset;
  int second_scale_offset;  ///< Q4_K's and Q5_K's minimum
};

inline GgmlLayout LayoutOf(core::GgmlType type) {
  using core::GgmlType;
  switch (type) {
    case GgmlType::kF32:
      return {1, 4, -1, -1};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2, -1, -1};
    case GgmlType::kQ4_0:
    case GgmlType::kIQ4_NL:
      return {32, 18, 0, -1};
    case GgmlType::kQ8_0:
      return {32, 34, 0, -1};
    case GgmlType::kIQ3_S:
      return {256, 110, 0, -1};
    case GgmlType::kQ2_K:
      return {256, 84, 80, 82};
    case GgmlType::kQ4_K:
      return {256, 144, 0, 2};
    case GgmlType::kQ5_K:
      return {256, 176, 0, 2};
    case GgmlType::kQ6_K:
      return {256, 210, 208, -1};
    case GgmlType::kIQ4_XS:
      return {256, 136, 0, -1};
    default:
      return {0, 0, -1, -1};
  }
}

/// Collects metadata and tensors and writes them as a GGUF file.
class GgufFiles : public TinyFiles {
public:
  using TinyFiles::TinyFiles;

  std::filesystem::path file;

protected:
  struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    core::GgmlType type;
    std::vector<std::uint8_t> bytes;
  };

  template<typename T>
  static void Put(std::vector<std::uint8_t>* out, T value) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    out->insert(out->end(), bytes, bytes + sizeof(T));
  }
  static void PutString(std::vector<std::uint8_t>* out,
                        const std::string& text) {
    Put<std::uint64_t>(out, text.size());
    out->insert(out->end(), text.begin(), text.end());
  }
  static void Key(std::vector<std::uint8_t>* out, const std::string& key,
                  std::uint32_t type) {
    PutString(out, key);
    Put<std::uint32_t>(out, type);
  }

  void Text(const std::string& key, const std::string& value) {
    Key(&head_, key, 8);
    PutString(&head_, value);
    ++count_;
  }
  void U32(const std::string& key, std::uint32_t value) {
    Key(&head_, key, 4);
    Put(&head_, value);
    ++count_;
  }
  void Bool(const std::string& key, bool value) {
    Key(&head_, key, 7);
    Put<std::uint8_t>(&head_, value ? 1 : 0);
    ++count_;
  }
  void F32(const std::string& key, float value) {
    Key(&head_, key, 6);
    Put(&head_, value);
    ++count_;
  }
  template<typename T>
  void Array(const std::string& key, std::uint32_t type,
             std::initializer_list<T> values) {
    Key(&head_, key, 9);
    Put<std::uint32_t>(&head_, type);
    Put<std::uint64_t>(&head_, values.size());
    for (const T value : values)
      Put(&head_, value);
    ++count_;
  }

  void WriteFile() {
    std::vector<std::uint8_t> infos;
    std::vector<std::uint8_t> data;
    for (const auto& tensor : tensors_gguf_) {
      while (data.size() % 32 != 0)
        data.push_back(0);
      PutString(&infos, tensor.name);
      Put<std::uint32_t>(&infos, std::uint32_t(tensor.dims.size()));
      for (const std::uint64_t dim : tensor.dims)
        Put(&infos, dim);
      Put<std::uint32_t>(&infos, std::uint32_t(tensor.type));
      Put<std::uint64_t>(&infos, data.size());
      data.insert(data.end(), tensor.bytes.begin(), tensor.bytes.end());
    }
    std::vector<std::uint8_t> out{'G', 'G', 'U', 'F'};
    Put<std::uint32_t>(&out, 3);
    Put<std::uint64_t>(&out, tensors_gguf_.size());
    Put<std::uint64_t>(&out, count_);
    out.insert(out.end(), head_.begin(), head_.end());
    out.insert(out.end(), infos.begin(), infos.end());
    while (out.size() % 32 != 0)
      out.push_back(0);
    out.insert(out.end(), data.begin(), data.end());
    std::ofstream stream(file, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(out.data()),
                 std::streamsize(out.size()));
  }

  std::vector<GgufTensor> tensors_gguf_;

private:
  std::vector<std::uint8_t> head_;
  std::uint64_t count_{0};
};

class TinyGguf : public GgufFiles {
public:
  /// Matrix `n` is stored as types[n % types.size()].
  explicit TinyGguf(std::span<const core::GgmlType> types, unsigned seed = 13)
      : GgufFiles(seed), types_(types.begin(), types.end()) {
    Add("token_embd.weight", 16, 512);
    Add("output.weight", 16, 512);
    Floats("output_norm.weight", 512, 1.5F);
    for (int i = 0; i < 4; ++i) {
      const std::string blk = "blk." + std::to_string(i) + ".";
      Add(blk + "attn_q.weight", 4096, 512);
      Add(blk + "attn_k.weight", 256, 512);
      Add(blk + "attn_v.weight", 256, 512);
      Add(blk + "attn_gate.weight", 4096, 512);
      Add(blk + "attn_output.weight", 512, 4096);
      Add(blk + "ffn_gate.weight", 1024, 512);
      Add(blk + "ffn_up.weight", 1024, 512);
      Add(blk + "ffn_down.weight", 512, 1024);
      for (const char* norm :
           {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
        Floats(blk + norm + ".weight", 512, 1.5F);
      Floats(blk + "attn_q_norm.weight", 128, 3.87F);
      Floats(blk + "attn_k_norm.weight", 128, 1.0F);
    }
    file = path / "model.gguf";
    Write();
  }

private:
  void Add(const std::string& name, int rows, int cols) {
    const core::GgmlType type = types_[next_++ % types_.size()];
    const GgmlLayout layout = LayoutOf(type);
    const std::size_t blocks = std::size_t(rows) * cols / layout.block_elements;
    std::vector<std::uint8_t> bytes(blocks * layout.block_bytes);
    for (auto& byte : bytes)
      byte = std::uint8_t(random_());
    for (std::size_t b = 0; b < blocks && layout.scale_offset >= 0; ++b) {
      std::uint8_t* block = bytes.data() + b * layout.block_bytes;
      // Finite binary16 scales of about 1e-3 to 3e-3.
      for (const int at : {layout.scale_offset, layout.second_scale_offset}) {
        if (at < 0)
          continue;
        const auto value = std::uint16_t(0x1400 + (random_() & 0xFFU));
        std::memcpy(block + at, &value, 2);
      }
    }
    if (type == core::GgmlType::kF32 || type == core::GgmlType::kF16 ||
        type == core::GgmlType::kBF16) {
      // Small finite values.
      for (std::size_t i = 0; i + layout.block_bytes <= bytes.size();
           i += layout.block_bytes) {
        if (type == core::GgmlType::kF32) {
          const float value = float(int(random_() & 0xFFU) - 128) / 1024.0F;
          std::memcpy(&bytes[i], &value, 4);
        } else {
          // 2^-8 .. 2^-7 in magnitude, either sign.
          const std::uint16_t value =
              type == core::GgmlType::kBF16
                  ? std::uint16_t(0x3B80 + (random_() & 0x7FU) +
                                  ((random_() & 1U) << 15U))
                  : std::uint16_t(0x1C00 + (random_() & 0x3FFU) +
                                  ((random_() & 1U) << 15U));
          std::memcpy(&bytes[i], &value, 2);
        }
      }
    }
    tensors_gguf_.push_back({name,
                             {std::uint64_t(cols), std::uint64_t(rows)},
                             type,
                             std::move(bytes)});
  }

  void Floats(const std::string& name, int size, float base) {
    std::vector<std::uint8_t> bytes(std::size_t(size) * 4);
    for (int i = 0; i < size; ++i) {
      const float value = base * (1.0F + float(random_() & 0x3FU) / 256.0F);
      std::memcpy(&bytes[std::size_t(i) * 4], &value, 4);
    }
    tensors_gguf_.push_back(
        {name, {std::uint64_t(size)}, core::GgmlType::kF32, std::move(bytes)});
  }

  void Write() {
    const std::string p = "muse-glimmer.";
    Text("general.architecture", "muse-glimmer");
    U32(p + "block_count", 4);
    U32(p + "embedding_length", 512);
    U32(p + "feed_forward_length", 1024);
    U32(p + "attention.head_count", 32);
    U32(p + "attention.head_count_kv", 2);
    U32(p + "attention.key_length", 128);
    U32(p + "attention.value_length", 128);
    U32(p + "rope.dimension_count", 128);
    U32(p + "vocab_size", 16);
    U32(p + "context_length", 64);
    U32(p + "attention.sliding_window", 3);
    F32(p + "attention.layer_norm_rms_epsilon", 1e-5F);
    F32(p + "rope.freq_base", 500000.0F);
    F32(p + "rope.freq_base_swa", 500000.0F);
    F32(p + "logit_scale", 0.2F);
    F32(p + "final_logit_softcapping", 20.0F);
    Array<std::uint8_t>(p + "attention.sliding_window_pattern", 7,
                        {1, 1, 1, 0});
    WriteFile();
  }

  std::vector<core::GgmlType> types_;
  std::size_t next_{0};
};

/// The weights of a TinyDraft as a GGUF drafter, its matrices in FP32.
class TinyDraftGguf : public GgufFiles {
public:
  explicit TinyDraftGguf(const TinyDraft& from) : GgufFiles(0) {
    for (const auto& tensor : from.tensors())
      source_[tensor.name] = &tensor;
    Matrix("fc", "fc", 512, 3 * 512);
    Copy("hidden_norm.weight", "enc.output_norm.weight", {512});
    Copy("norm.weight", "output_norm.weight", {512});
    const std::string selector = "candidate_selector.";
    Copy(selector + "hidden_projection.weight", "selector_hidden.weight",
         {512, 32});
    Copy(selector + "predecessor_codebook", "selector_predecessor.weight",
         {32, 16});
    Copy(selector + "successor_codebook", "selector_successor.weight",
         {32, 16});
    for (int i = 0; i < 2; ++i) {
      const std::string layer = "layers." + std::to_string(i) + ".";
      const std::string blk = "blk." + std::to_string(i) + ".";
      // Query and key rows keep their order, as in Unsloth's file.
      Matrix(layer + "self_attn.q_proj", blk + "attn_q", 4096, 512);
      Matrix(layer + "self_attn.k_proj", blk + "attn_k", 1024, 512);
      Matrix(layer + "self_attn.v_proj", blk + "attn_v", 1024, 512);
      Matrix(layer + "self_attn.o_proj", blk + "attn_output", 512, 4096);
      Matrix(layer + "mlp.gate_proj", blk + "ffn_gate", 1024, 512);
      Matrix(layer + "mlp.up_proj", blk + "ffn_up", 1024, 512);
      Matrix(layer + "mlp.down_proj", blk + "ffn_down", 512, 1024);
      Copy(layer + "input_layernorm.weight", blk + "attn_norm.weight", {512});
      Copy(layer + "post_attention_layernorm.weight", blk + "ffn_norm.weight",
           {512});
      Copy(layer + "self_attn.q_norm.weight", blk + "attn_q_norm.weight",
           {128});
      Copy(layer + "self_attn.k_norm.weight", blk + "attn_k_norm.weight",
           {128});
      for (const auto& [name, conv] : {std::pair{"attention_conv", "attn_conv"},
                                       {"mlp_conv", "ffn_conv"}}) {
        Copy(layer + name + ".base_kernel", blk + conv + "_base", {512, 2, 2});
        Copy(layer + name + ".kernel_projection.weight",
             blk + conv + "_proj.weight", {512, 128});
      }
    }
    const std::string p = "dflash.";
    Text("general.architecture", "dflash");
    U32(p + "block_count", 2);
    U32(p + "embedding_length", 512);
    U32(p + "feed_forward_length", 1024);
    U32(p + "attention.head_count", 32);
    U32(p + "attention.head_count_kv", 8);
    U32(p + "attention.key_length", 128);
    U32(p + "attention.value_length", 128);
    U32(p + "attention.sliding_window", 40);
    F32(p + "attention.layer_norm_rms_epsilon", 1e-5F);
    F32(p + "rope.freq_base", 500000.0F);
    U32(p + "block_size", 16);
    U32(p + "conv_kernel_size", 2);
    U32(p + "conv_group_size", 16);
    U32(p + "selector_rank", 32);
    U32(p + "selector_top_k", 16);
    U32("tokenizer.ggml.mask_token_id", 15);
    Array<std::int32_t>(p + "target_layers", 5, {1, 2, 4});  // one more each
    file = path / "draft.gguf";
    WriteFile();
  }

private:
  void Copy(const std::string& from, const std::string& to,
            std::vector<std::uint64_t> dims) {
    tensors_gguf_.push_back(
        {to, std::move(dims), core::GgmlType::kBF16, source_.at(from)->bytes});
  }
  void Matrix(const std::string& from, const std::string& to, int rows,
              int cols) {
    const auto& codes = source_.at(from + ".weight_packed")->bytes;
    const auto half = [&](const char* kind, std::size_t at) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, &source_.at(from + kind)->bytes[2 * at], 2);
      // These are all normal numbers.
      const float value = std::ldexp(float(0x400U | (bits & 0x3FFU)),
                                     int(bits >> 10U & 31U) - 25);
      return (bits & 0x8000U) != 0 ? -value : value;
    };
    std::vector<std::uint8_t> bytes(std::size_t(rows) * cols * 4);
    for (std::size_t i = 0; i < std::size_t(rows) * cols; ++i) {
      const std::uint32_t code = codes[i / 2] >> (4 * (i % 2)) & 15U;
      const float value = (float(code) + half(".weight_offset", i / 256)) *
                          half(".weight_scale", i / 256);
      std::memcpy(&bytes[4 * i], &value, 4);
    }
    tensors_gguf_.push_back({to + ".weight",
                             {std::uint64_t(cols), std::uint64_t(rows)},
                             core::GgmlType::kF32,
                             std::move(bytes)});
  }

  std::map<std::string, const Tensor*> source_;
};

/// An image encoder as an mmproj file, its matrices in FP32. Queries and keys
/// are interleaved per head, as in Meta's file: row 2j + r of a head is row
/// j + r * head / 2 of the safetensors.
class TinyVisionGguf : public GgufFiles {
public:
  explicit TinyVisionGguf(const vision::VisionWeights& from) : GgufFiles(0) {
    const auto& c = from.config;
    const std::uint64_t n = c.hidden_size;
    Floats("v.patch_embd.weight", {c.patch_size, c.patch_size, 3, n},
           from.patch);
    Floats("v.position_embd.weight",
           {n, std::uint64_t{c.grid_side} * c.grid_side}, from.positions);
    Norm("v.pre_ln", from.norm_pre);
    Norm("v.post_ln", from.norm_post);
    for (std::size_t i = 0; i < from.layers.size(); ++i) {
      const auto& layer = from.layers[i];
      const std::string blk = "v.blk." + std::to_string(i) + ".";
      Norm(blk + "ln1", layer.norm1);
      Norm(blk + "ln2", layer.norm2);
      Linear(blk + "attn_q", layer.q, c.HeadDim());
      Linear(blk + "attn_k", layer.k, c.HeadDim());
      Linear(blk + "attn_v", layer.v);
      Linear(blk + "attn_out", layer.o);
      Linear(blk + "ffn_up", layer.up);
      Linear(blk + "ffn_down", layer.down);
    }
    Matrix("mm.0.weight", from.adapter_in);
    Matrix("mm.1.weight", from.adapter_out);
    Matrix("mm.2.weight", from.projection);
    const std::string p = "clip.vision.";
    Text("general.architecture", "clip");
    Bool("clip.has_vision_encoder", true);
    Text(p + "projector_type", "muse-glimmer-1.5");
    U32(p + "block_count", c.num_layers);
    U32(p + "embedding_length", c.hidden_size);
    U32(p + "feed_forward_length", c.ffn_size);
    U32(p + "attention.head_count", c.num_heads);
    U32(p + "patch_size", c.patch_size);
    U32(p + "spatial_merge_size", c.merge_size);
    U32(p + "projection_dim", c.output_size);
    F32(p + "attention.layer_norm_epsilon", c.norm_eps);
    file = path / "mmproj.gguf";
    WriteFile();
  }

private:
  void Floats(const std::string& name, std::vector<std::uint64_t> dims,
              const std::vector<float>& values) {
    std::vector<std::uint8_t> bytes(values.size() * 4);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    tensors_gguf_.push_back(
        {name, std::move(dims), core::GgmlType::kF32, std::move(bytes)});
  }
  void Norm(const std::string& name, const vision::VisionNorm& norm) {
    Floats(name + ".weight", {norm.weight.size()}, norm.weight);
    Floats(name + ".bias", {norm.bias.size()}, norm.bias);
  }
  /// `head`: rows of a head to interleave, 0 to keep their order.
  template<class From>
  void Matrix(const std::string& name, const From& from,
              std::uint32_t head = 0) {
    std::vector<float> values(std::size_t{from.rows} * from.cols);
    for (std::uint32_t row = 0; row < from.rows; ++row)
      DecodeRow(from, Source(row, head),
                values.data() + std::size_t{row} * from.cols);
    Floats(name, {from.cols, from.rows}, values);
  }
  void Linear(const std::string& name, const vision::VisionLinear& from,
              std::uint32_t head = 0) {
    Matrix(name + ".weight", from.weight, head);
    std::vector<float> bias(from.bias.size());
    for (std::uint32_t i = 0; i < bias.size(); ++i)
      bias[i] = from.bias[Source(i, head)];
    Floats(name + ".bias", {bias.size()}, bias);
  }
  static std::uint32_t Source(std::uint32_t row, std::uint32_t head) {
    if (head == 0)
      return row;
    const std::uint32_t at = row % head;
    return row - at + at / 2 + at % 2 * (head / 2);
  }
};

}  // namespace gufo::models::muse_glimmer::test

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_
