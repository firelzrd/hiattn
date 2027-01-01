#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_HIA_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_HIA_HPP_

// Hierarchical attention for global layers in decoding. Every few steps a
// layer chooses, from the step's own queries, the key tiles it reads exactly;
// all other keys take part as the means of chunks of 64. A row then depends
// on the step that chose. MUSE_GLIMMER_HIA=MIN,OPEN,TILES,EVERY changes the
// defaults, 0 turns it off. With MIN "auto", the default, the length from which
// it is faster is measured once, when the first executor is made.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

inline constexpr std::uint32_t kHiaChunk = 64;  ///< keys per mean
inline constexpr std::uint32_t kHiaChunkTiles = kHiaChunk / kKeyTile;

struct HiaOptions {
  std::uint32_t min{49216};   ///< keys from which it is used; 0: never
  std::uint32_t open{768};    ///< chunks whose tiles are scored
  std::uint32_t tiles{2048};  ///< tiles read exactly
  std::uint32_t every{8};     ///< steps between choices
  /// The same for prompts, MUSE_GLIMMER_HIA_PROMPT=MIN,OPEN,TILES: each piece
  /// of kHiaPiece rows chooses for itself, by 16 of its rows.
  std::uint32_t prompt_min{24640};
  std::uint32_t prompt_open{384};
  std::uint32_t prompt_tiles{512};
  /// Whether HiaCalibrate is to replace min and prompt_min.
  bool measure{true};
  bool measure_prompt{true};

  [[nodiscard]] bool On() const { return min != 0 || prompt_min != 0; }
};
inline constexpr std::uint32_t kHiaPiece = 128;
/// From the environment; throws std::invalid_argument when malformed.
[[nodiscard]] const HiaOptions& Hia();

/// Milliseconds of one layer at two lengths, with full attention and with HIA.
struct HiaTimes {
  std::uint32_t keys[2];
  double full[2];
  double hia[2];
};
/// The length from which HIA is faster, both taken as lines in the length, but
/// not below `least`; 0 when it never is.
[[nodiscard]] std::uint32_t HiaStart(const HiaTimes& times,
                                     std::uint32_t least);
/// Times passes of `rows` rows, of a prompt when they are more than
/// kMaxGemvRows, over random keys. Throws when the device refuses.
[[nodiscard]] HiaTimes HiaMeasure(std::uint32_t kv_heads, std::uint32_t rows);
/// Sets the measured lengths for the process; only the first call that can use
/// them measures. `prompt_rows` is the size of a prompt's passes. The lengths
/// stay as they are when the device refuses.
void HiaCalibrate(std::uint32_t kv_heads, std::uint32_t max_context,
                  std::uint32_t prompt_rows);

/// One session's state of one global layer, all device memory.
struct HiaLayer {
  KvView means;  ///< binary16; a key is a chunk
  /// 16 means of alike keys per chunk, a tile of packed keys, for the choice.
  KvView subs;
  float* sub_bias{nullptr};      ///< [chunk][kv_head][16] log2 of their keys
  float* bias{nullptr};          ///< [kv_head][chunk] log2 of the keys left
  std::uint32_t* read{nullptr};  ///< [kv_head][tiles], ascending
  /// With a budget, per block of the text: how often decoding opened one of its
  /// chunks, where prompts count once at most, and when that was last.
  std::uint32_t* seen{nullptr};
  std::uint32_t* last{nullptr};
};

struct HiaCache {
  HiaCache() = default;
  ~HiaCache();
  HiaCache(const HiaCache&) = delete;
  HiaCache& operator=(const HiaCache&) = delete;
  /// Forgets everything; the cache may hold another text.
  void Reset() { chunks = built = ready = step = next = last = 0; }
  /// Called once per forward, before its first layer.
  void Begin(std::uint32_t first_position, std::uint32_t rows);

  std::vector<HiaLayer> layers;  ///< empty entries for sliding layers
  void* allocation{nullptr};
  std::uint32_t chunks{0};      ///< chunks the choice covers; 0: not in use
  std::uint32_t built{0};       ///< chunks whose means exist after this forward
  std::uint32_t old_chunks{0};  ///< and before it
  std::uint32_t ready{0};       ///< chunks whose means exist in all layers
  std::uint32_t pruned{0};      ///< chunks without rows, summed over layers
  std::uint32_t now{0};         ///< the time of an opening
  std::uint32_t step{0};
  std::uint32_t last{0}, next{0};  ///< positions the last forward wrote
  bool choose{false};
};

/// Makes the means of chunks [from, to), but not of pruned ones.
void HiaSummarize(const KvView& cache, const HiaLayer& layer,
                  std::uint32_t kv_heads, std::uint32_t from, std::uint32_t to,
                  hipStream_t stream);
/// Device memory for choosing, shared by all caches.
[[nodiscard]] std::size_t HiaScratchFloats(std::uint32_t kv_heads,
                                           std::uint32_t max_keys,
                                           std::uint32_t max_rows);
void HiaChoose(const AttentionArgs& args, const HiaCache& cache,
               const HiaLayer& layer, float* scratch, hipStream_t stream);
void HiaAttention(const AttentionArgs& args, const HiaCache& cache,
                  const HiaLayer& layer, hipStream_t stream);
/// Choice and attention for more than kMaxGemvRows rows.
void HiaPrompt(const AttentionArgs& args, const HiaCache& cache,
               const HiaLayer& layer, float* scratch, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_HIA_HPP_
