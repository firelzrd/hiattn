#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_KV_RULES_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_KV_RULES_HPP_

// What gives way when the pool of keys and values (hip/kv_pool.hpp) may take no
// more: the order alone, without a GPU. Change it here and nowhere else.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <vector>

namespace gufo::models::muse_glimmer::rocm {

/// One layer's block of a text.
struct KvItem {
  std::uint32_t text;   ///< which session
  std::uint32_t block;  ///< its place in the text
  std::uint32_t seen;   ///< times decoding opened it; prompts count once
  std::uint32_t last;   ///< when it was opened or written last
  bool may_go;
  std::uint32_t idle{0};  ///< KvIdle() of its session
};

/// For how many passes a session has not been used, or 0 while it is in use.
/// Every session that decodes runs between two passes of a prompt, so one that
/// did not run since the `previous` pass of the session that needs room is
/// waiting for its user.
[[nodiscard]] constexpr std::uint32_t KvIdle(std::uint32_t now,
                                             std::uint32_t used,
                                             std::uint32_t previous) {
  return used < previous ? now - used : 0;
}

/// Up to `count` items of one layer to prune, first to go first: by how often
/// they were opened, in powers of two, then by when that was last, then by
/// their place. The first block of a text stays, and `keep` more. With a `keep`
/// of 0, when no session has more than it needs, those of the session that was
/// left longest ago go first, and those of sessions in use last.
[[nodiscard]] inline std::vector<KvItem> ChooseKvItems(
    std::span<const KvItem> items, std::uint32_t keep, std::size_t count) {
  std::vector<std::uint32_t> left;
  std::vector<KvItem> order;
  for (const KvItem& item : items) {
    left.resize(std::max<std::size_t>(left.size(), item.text + 1));
    // The first block is not one of those that `keep` counts.
    left[item.text] += item.block != 0 ? 1 : 0;
    if (item.may_go && item.block != 0)
      order.push_back(item);
  }
  std::ranges::sort(order, {}, [keep](const KvItem& item) {
    return std::tuple(keep == 0 ? ~item.idle : 0U, std::bit_width(item.seen),
                      item.last, item.block, item.text);
  });
  std::vector<KvItem> out;
  for (const KvItem& item : order) {
    if (out.size() == count)
      break;
    if (left[item.text] <= keep)
      continue;
    --left[item.text];
    out.push_back(item);
  }
  return out;
}

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_KV_RULES_HPP_
