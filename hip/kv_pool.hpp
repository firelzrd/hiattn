#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_KV_POOL_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_KV_POOL_HPP_

// A budget for the packed keys and values of the global layers of all
// sessions. They lie in one pool, in blocks of 512 positions of one layer, and
// stay where they are written. The pool takes memory as texts grow. When it may
// take no more, the blocks least likely to be read again are pruned: their rows
// go, their summaries (hip/hia.hpp) stay.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "hip/hia.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// MUSE_GLIMMER_KV_BUDGET in bytes, given in GiB; 0 is no budget, and nothing,
/// when unset, leaves it to Engine. Throws std::invalid_argument when
/// malformed.
[[nodiscard]] std::optional<std::size_t> KvBudget();

/// Whether the GPU's memory is the system's.
[[nodiscard]] bool IsIntegratedGpu();

/// Memory that a pool may take, in bytes.
struct KvRoom {
  std::size_t device{0};  ///< free for the GPU
  std::size_t host{0};    ///< available in the system, less Gufo's reserve
  std::size_t later{0};   ///< what others are still going to take of it
  [[nodiscard]] std::size_t Bytes() const {
    const std::size_t free = std::min(device, host);
    return free - std::min(free, later);
  }
};
/// The room there is now; `later` is left to the caller.
[[nodiscard]] KvRoom MeasureKvRoom();

/// One layer's block of a text.
struct KvItem {
  std::uint32_t text;   ///< which session
  std::uint32_t block;  ///< its place in the text
  std::uint32_t seen;   ///< times decoding opened it; prompts count once
  std::uint32_t last;   ///< when it was opened or written last
  bool may_go;
};
/// Up to `count` items of one layer to prune, first to go first: by how often
/// they were opened, in powers of two, then by when that was last, then by
/// their place. The first block of a text stays, and `keep` more.
[[nodiscard]] std::vector<KvItem> ChooseKvItems(std::span<const KvItem> items,
                                                std::uint32_t keep,
                                                std::size_t count);
/// Blocks that ChooseKvItems is to keep of a text: 1.25 times what decoding
/// opens.
[[nodiscard]] std::uint32_t KvKeep();

class KvPool;

/// What one session has in the pool.
class KvBlocks {
public:
  /// `layers` are the numbers of the global layers, whose summaries `hia` has.
  KvBlocks(std::shared_ptr<KvPool> pool, HiaCache& hia,
           std::vector<std::uint32_t> layers, std::uint32_t max_context);
  ~KvBlocks();
  KvBlocks(const KvBlocks&) = delete;
  KvBlocks& operator=(const KvBlocks&) = delete;

  /// The keys and values of the `index`th global layer.
  [[nodiscard]] KvView View(std::size_t index) const;
  [[nodiscard]] KvPool& pool() const { return *pool_; }
  [[nodiscard]] std::size_t layers() const { return layers_.size(); }
  [[nodiscard]] const HiaLayer& Sums(std::size_t index) const {
    return hia_.layers[layers_[index]];
  }
  [[nodiscard]] bool IsPruned(std::size_t index, std::uint32_t chunk) const;

  /// Makes room for a forward's rows [first, end); all before them stay as
  /// they are. Throws std::runtime_error when nothing more can be pruned.
  void Write(std::uint32_t first, std::uint32_t end);
  /// Gives everything back, for another text.
  void Release();
  /// The same for rows of a checkpoint; `pruned` tells whether they hold the
  /// summaries of a chunk of the `index`th layer.
  using IsSummary = std::function<bool(std::size_t index, std::uint32_t chunk)>;
  void Load(std::uint32_t first, std::uint32_t end, const IsSummary& pruned);
  /// Rows [0, end) are loaded.
  void Loaded(std::uint32_t end) { fixed_ = end; }
  /// Keeps the chunk that a checkpoint ends in: its summaries would cover
  /// later keys too. Only the latest few are kept.
  void Hold(std::uint32_t position);
  /// The same for a chunk of which only a part is copied out, until the copy
  /// of the rest.
  void Copied(std::uint32_t first, std::uint32_t end);

private:
  friend class KvPool;
  [[nodiscard]] std::uint32_t& Entry(std::size_t index, std::uint32_t block) {
    return map_[index * stride_ + block];
  }
  void Rewind(std::uint32_t first);
  void Take(std::size_t index, std::uint32_t block);
  void Upload();

  std::shared_ptr<KvPool> pool_;
  HiaCache& hia_;
  std::vector<std::uint32_t> layers_;
  std::size_t stride_;  ///< blocks of one layer
  /// Device memory, each [layer][block]: KvView::map, HiaLayer::seen and last.
  std::uint32_t* tables_{nullptr};
  std::vector<std::uint32_t> map_;             ///< the host's copy
  std::uint32_t fixed_{0};                     ///< rows before it do not change
  std::vector<std::uint32_t> held_, partial_;  ///< positions inside chunks
};

class KvPool {
public:
  /// Tells what the pool may still take.
  using Room = std::function<KvRoom()>;

  /// At most `bytes`, and with `room` never more than that says at the time,
  /// but always Least(). Throws std::invalid_argument when `bytes` is less.
  KvPool(std::size_t bytes, std::uint32_t kv_heads, std::size_t layers,
         std::uint32_t pass_rows, Room room = {});
  ~KvPool();
  KvPool(const KvPool&) = delete;
  KvPool& operator=(const KvPool&) = delete;

  /// Bytes that one session of `layers` layers whose passes have `pass_rows`
  /// rows cannot do without.
  [[nodiscard]] static std::size_t Least(std::uint32_t kv_heads,
                                         std::size_t layers,
                                         std::uint32_t pass_rows);
  /// Whether the device can map memory piece by piece. If not, the pool takes
  /// all of it at once.
  [[nodiscard]] static bool CanGrow();
  /// Lowers the limit to `bytes`, but not below Least().
  void Limit(std::size_t bytes);

  /// Held by a forward from start to end, by copies and by whatever changes
  /// the tables: then no kernel of another thread reads them.
  [[nodiscard]] std::unique_lock<std::recursive_mutex> Lock() {
    return std::unique_lock(mutex_);
  }
  /// The pool waits for these before it changes a table.
  void AddStream(hipStream_t stream) { streams_.push_back(stream); }
  void RemoveStream(hipStream_t stream) { std::erase(streams_, stream); }

  [[nodiscard]] std::size_t blocks() const { return blocks_; }
  [[nodiscard]] std::size_t free_blocks() const {
    return free_.size() + blocks_ - ready_;
  }
  /// Blocks that have memory.
  [[nodiscard]] std::size_t ready_blocks() const { return ready_; }
  [[nodiscard]] std::size_t block_bytes() const;
  /// Whether the limit follows the memory that is free.
  [[nodiscard]] bool automatic() const { return room_ != nullptr; }
  /// Bytes the pool still takes, at most, when the sessions there are fill
  /// their contexts.
  [[nodiscard]] std::size_t Outstanding();
  /// Blocks pruned so far, and those of them that KvKeep would have kept.
  [[nodiscard]] std::size_t pruned() const { return pruned_; }
  [[nodiscard]] std::size_t pruned_below_keep() const { return below_keep_; }

private:
  friend class KvBlocks;
  /// Codes and scales of keys and of values: k, v, k_meta, v_meta.
  static constexpr std::size_t kParts = 4;
  struct Piece {
    void* at;
    std::size_t bytes;
    hipMemGenericAllocationHandle_t memory;
  };
  void Synchronize() const;
  /// Memory for more blocks; false when there is none or the limit is reached.
  bool Grow();
  bool Map(std::size_t part, std::size_t bytes);
  void Free();
  void Summarize();
  bool Prune(std::size_t index, std::size_t count);

  std::recursive_mutex mutex_;
  std::uint32_t kv_heads_;
  std::size_t least_;   ///< blocks of Least()
  std::size_t blocks_;  ///< the limit
  std::size_t ready_{0};
  Room room_;
  void* memory_{nullptr};
  std::size_t reserved_{0};  ///< bytes of addresses at memory_, if it grows
  std::size_t granularity_{0};
  std::array<std::size_t, kParts> part_{}, mapped_{};  ///< starts, and bytes
  std::vector<Piece> pieces_;
  KvView view_;
  hipStream_t stream_{nullptr};
  std::vector<hipStream_t> streams_;
  std::vector<std::uint32_t> free_;
  std::vector<KvBlocks*> texts_;
  std::uint32_t now_{0};
  std::size_t pruned_{0}, below_keep_{0};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_KV_POOL_HPP_
