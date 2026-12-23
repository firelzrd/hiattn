#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "hip/ggml_gemv.hpp"
#include "hip/layers.hpp"
#include "tensor_files.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer::rocm {

inline GgmlKind KindOf(core::GgmlType type) {
  using core::GgmlType;
  switch (type) {
    case GgmlType::kF32:
      return GgmlKind::kF32;
    case GgmlType::kF16:
      return GgmlKind::kF16;
    case GgmlType::kBF16:
      return GgmlKind::kBF16;
    case GgmlType::kQ4_0:
      return GgmlKind::kQ4_0;
    case GgmlType::kQ8_0:
      return GgmlKind::kQ8_0;
    case GgmlType::kIQ4_NL:
      return GgmlKind::kIQ4_NL;
    case GgmlType::kIQ3_S:
      return GgmlKind::kIQ3_S;
    case GgmlType::kQ4_K:
      return GgmlKind::kQ4_K;
    case GgmlType::kQ5_K:
      return GgmlKind::kQ5_K;
    case GgmlType::kQ6_K:
      return GgmlKind::kQ6_K;
    case GgmlType::kIQ4_XS:
      return GgmlKind::kIQ4_XS;
    default:
      throw std::runtime_error("weight upload: unsupported GGML type");
  }
}

/// Whether every block of a Q4_K matrix has one scale and one minimum.
inline bool IsUniformQ4K(const GgmlMatrix& m) {
  constexpr std::size_t kThreads = 16;
  const std::size_t share = (m.rows + kThreads - 1) / kThreads;
  std::atomic<bool> uniform{true};
  std::vector<std::jthread> workers;
  for (std::size_t first = 0; first < m.rows; first += share) {
    workers.emplace_back([&, first] {
      constexpr std::size_t kRows = 8;  // between looks at the other threads
      const std::size_t end = std::min<std::size_t>(first + share, m.rows);
      for (std::size_t r = first; r < end && uniform; r += kRows) {
        if (!UniformQ4K(m.data + r * m.RowBytes(), std::min(kRows, end - r),
                        m.cols / kGroupSize))
          uniform = false;
      }
    });
  }
  workers.clear();
  return uniform;
}

/// Lays arrays out back to back; with a null base it only measures.
class Arena {
public:
  explicit Arena(std::uint8_t* base) : base_(base) {}

  const void* Add(const void* source, std::size_t bytes) {
    std::uint8_t* at = base_ == nullptr ? nullptr : base_ + size_;
    size_ += (bytes + 255) / 256 * 256;
    if (at != nullptr) {
      Check(hipMemcpy(at, source, bytes, hipMemcpyHostToDevice));
      ReleaseCopied(source, bytes);
    }
    return at;
  }
  DeviceMatrix Add(const PackedMatrix& m) {
    DeviceMatrix out{.rows = m.rows, .cols = m.cols};
    out.codes = static_cast<const std::uint32_t*>(
        AddGrouped(m.codes, m.rows, m.cols / kGroupSize, kGroupSize / 2));
    out.scale = static_cast<const std::uint16_t*>(
        AddGrouped(m.scale, m.rows, m.cols / kGroupSize, 2));
    out.offset = static_cast<const std::uint16_t*>(
        AddGrouped(m.offset, m.rows, m.cols / kGroupSize, 2));
    return out;
  }
  /// A GGUF matrix in GroupRows order, for ProjectGgml.
  /// For Q4_K and Q5_K, splits the 16-byte block headers into `out.meta` and
  /// the 128-/160-byte payloads into `out.data` (zero extra memory). Q4_K with
  /// one scale and minimum per block becomes kQ4_KUniform.
  DeviceGgml Add(const GgmlMatrix& m) {
    DeviceGgml out{.rows = m.rows, .cols = m.cols, .kind = KindOf(m.type)};
    if (GgmlRowBytes(out.kind, m.cols) != m.RowBytes())
      throw std::runtime_error("weight upload: unexpected GGML row size");
    const std::size_t units = m.cols / kGroupSize;
    const std::size_t unit = GgmlRowBytes(out.kind, kGroupSize);
    if (out.kind == GgmlKind::kQ4_K || out.kind == GgmlKind::kQ5_K) {
      const bool uniform = out.kind == GgmlKind::kQ4_K && IsUniformQ4K(m);
      if (uniform)
        out.kind = GgmlKind::kQ4_KUniform;
      constexpr std::size_t kHdr = 16;
      const std::size_t payload = unit - kHdr;
      const std::size_t meta = uniform ? 2 * sizeof(float) : kHdr;
      const std::size_t p_bytes = std::size_t{m.rows} * units * payload;
      const std::size_t h_bytes = std::size_t{m.rows} * units * meta;
      std::uint8_t* const p_at = base_ == nullptr ? nullptr : base_ + size_;
      size_ += (p_bytes + 255) / 256 * 256;
      std::uint8_t* const h_at = base_ == nullptr ? nullptr : base_ + size_;
      size_ += (h_bytes + 255) / 256 * 256;
      if (p_at != nullptr) {
        const std::size_t row_bytes = units * unit;
        const std::size_t p_row = units * payload;
        const std::size_t h_row = units * meta;
        constexpr std::size_t kThreads = 16;
        const std::size_t share =
            std::max<std::size_t>(
                1, kStageBytes / kThreads / (row_bytes * kRowGroup)) *
            kRowGroup;
        std::vector<std::uint8_t> hdr_stage;
        for (std::size_t first = 0; first < m.rows; first += share * kThreads) {
          const std::size_t rows = std::min(share * kThreads, m.rows - first);
          stage_.resize(std::max(stage_.size(), rows * p_row));
          hdr_stage.resize(std::max(hdr_stage.size(), rows * h_row));
          {
            std::vector<std::jthread> workers;
            for (std::size_t r = 0; r < rows; r += share) {
              workers.emplace_back([=, &hdr_stage, this] {
                const std::uint8_t* const from =
                    m.data + (first + r) * row_bytes;
                std::uint8_t* const to = stage_.data() + r * p_row;
                std::uint8_t* const to_meta = hdr_stage.data() + r * h_row;
                const std::size_t count = std::min(share, rows - r);
                if (uniform)
                  GroupUniformRows(from, to, reinterpret_cast<float*>(to_meta),
                                   count, units);
                else
                  GroupSplitRows(from, to, to_meta, count, units, unit, kHdr);
              });
            }
          }
          Check(hipMemcpy(p_at + first * p_row, stage_.data(), rows * p_row,
                          hipMemcpyHostToDevice));
          Check(hipMemcpy(h_at + first * h_row, hdr_stage.data(), rows * h_row,
                          hipMemcpyHostToDevice));
          ReleaseCopied(m.data + first * row_bytes, rows * row_bytes);
        }
      }
      out.data = p_at;
      out.meta = h_at;
      return out;
    }
    out.data = static_cast<const std::uint8_t*>(
        AddGrouped(m.data, m.rows, units, unit));
    return out;
  }
  /// A GGUF matrix in the file's order, for EmbedGgml.
  DeviceGgml AddTable(const GgmlMatrix& m) {
    DeviceGgml out{.rows = m.rows, .cols = m.cols, .kind = KindOf(m.type)};
    if (GgmlRowBytes(out.kind, m.cols) != m.RowBytes())
      throw std::runtime_error("weight upload: unexpected GGML row size");
    out.data = static_cast<const std::uint8_t*>(Add(m.data, m.SizeBytes()));
    return out;
  }
  /// In the file's order, for looking rows up.
  DeviceTable AddTable(const PackedMatrix& m) {
    const std::size_t halves = std::size_t{m.rows} * (m.cols / kGroupSize);
    DeviceTable out{.rows = m.rows, .cols = m.cols};
    out.codes = static_cast<const std::uint32_t*>(
        Add(m.codes, std::size_t{m.rows} * m.cols / 2));
    out.scale = static_cast<const std::uint16_t*>(Add(m.scale, halves * 2));
    out.offset = static_cast<const std::uint16_t*>(Add(m.offset, halves * 2));
    return out;
  }
  const float* Add(const std::vector<float>& values) {
    return static_cast<const float*>(
        Add(values.data(), values.size() * sizeof(float)));
  }
  /// GroupRows of [rows][units] elements of `unit` bytes, a stage at a time.
  const void* AddGrouped(const std::uint8_t* source, std::size_t count,
                         std::size_t units, std::size_t unit) {
    const std::size_t row = units * unit;
    std::uint8_t* const at = base_ == nullptr ? nullptr : base_ + size_;
    size_ += (count * row + 255) / 256 * 256;
    if (at == nullptr)
      return at;
    constexpr std::size_t kThreads = 16;
    const std::size_t share =
        std::max<std::size_t>(1, kStageBytes / kThreads / (row * kRowGroup)) *
        kRowGroup;
    for (std::size_t first = 0; first < count; first += share * kThreads) {
      const std::size_t rows = std::min(share * kThreads, count - first);
      stage_.resize(std::max(stage_.size(), rows * row));
      {
        std::vector<std::jthread> workers;
        for (std::size_t r = 0; r < rows; r += share) {
          workers.emplace_back([=, this] {
            GroupRows(source + (first + r) * row, stage_.data() + r * row,
                      std::min(share, rows - r), units, unit);
          });
        }
      }
      Check(hipMemcpy(at + first * row, stage_.data(), rows * row,
                      hipMemcpyHostToDevice));
      ReleaseCopied(source + first * row, rows * row);
    }
    return at;
  }
  /// Rotary turns per position of each pair of a head.
  const double* AddTurns(double theta) {
    std::vector<double> turns(kHeadDim / 2);
    for (std::size_t p = 0; p < turns.size(); ++p)
      turns[p] = std::pow(theta, -2.0 * static_cast<double>(p) / kHeadDim) /
                 (2.0 * std::numbers::pi);
    return static_cast<const double*>(
        Add(turns.data(), turns.size() * sizeof(double)));
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
  static void Check(hipError_t status) {
    if (status != hipSuccess)
      throw std::runtime_error(std::string("weight upload: ") +
                               hipGetErrorString(status));
  }

  static constexpr std::size_t kStageBytes = std::size_t{64} << 20;
  std::vector<std::uint8_t> stage_;
  std::uint8_t* base_;
  std::size_t size_{0};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_
