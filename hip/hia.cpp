#include "hip/hia.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace gufo::models::muse_glimmer::rocm {

const HiaOptions& Hia() {
  static const HiaOptions options = [] {
    HiaOptions o;
    const char* text = std::getenv("MUSE_GLIMMER_HIA");
    if (text != nullptr && (std::sscanf(text, "%u,%u,%u,%u", &o.min, &o.open,
                                        &o.tiles, &o.every) != 4 ||
                            o.open == 0 || o.tiles == 0 || o.every == 0 ||
                            o.tiles > o.open * kHiaChunkTiles))
      throw std::invalid_argument(
          "MUSE_GLIMMER_HIA must be MIN,OPEN,TILES,EVERY");
    // The choice needs that many whole chunks.
    if (o.min != 0 && o.min < (o.open + 1) * kHiaChunk)
      o.min = (o.open + 1) * kHiaChunk;
    text = std::getenv("MUSE_GLIMMER_HIA_PROMPT");
    if (text != nullptr && (std::sscanf(text, "%u,%u,%u", &o.prompt_min,
                                        &o.prompt_open, &o.prompt_tiles) != 3 ||
                            o.prompt_open == 0 || o.prompt_tiles == 0 ||
                            o.prompt_tiles > o.prompt_open * kHiaChunkTiles))
      throw std::invalid_argument(
          "MUSE_GLIMMER_HIA_PROMPT must be MIN,OPEN,TILES");
    if (o.prompt_min != 0 && o.prompt_min < (o.prompt_open + 1) * kHiaChunk)
      o.prompt_min = (o.prompt_open + 1) * kHiaChunk;
    return o;
  }();
  return options;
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
  if (layers.empty() || min == 0 || first_position < min) {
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
