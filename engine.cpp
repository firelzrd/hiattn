#include "engine.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

/// A cancelled pass stops within a twelfth of its time or so.
constexpr std::size_t kCancelGroups = 13;

std::shared_ptr<rocm::KvPool> MakePool(const Config& c,
                                       const EngineOptions& options) {
  if (options.kv_budget == 0)
    return nullptr;
  const auto global =
      static_cast<std::size_t>(std::ranges::count(c.sliding, 0));
  if (options.kv_budget)
    return std::make_shared<rocm::KvPool>(*options.kv_budget, c.num_kv_heads,
                                          global, options.pass_rows);
  if (!c.qat_rounding || global == 0 || !rocm::IsIntegratedGpu())
    return nullptr;
  const std::size_t room = options.kv_room().Bytes();
  if (!rocm::KvPool::CanGrow() ||
      room < rocm::KvPool::Least(c.num_kv_heads, global, options.pass_rows)) {
    std::fprintf(stderr,
                 "muse_glimmer: no automatic KV budget: %s; sessions take the "
                 "memory of their contexts\n",
                 rocm::KvPool::CanGrow() ? "too little memory is free"
                                         : "the GPU cannot map memory later");
    return nullptr;
  }
  return std::make_shared<rocm::KvPool>(room, c.num_kv_heads, global,
                                        options.pass_rows, options.kv_room);
}

double Gib(std::size_t bytes) {
  return static_cast<double>(bytes) / static_cast<double>(1ULL << 30U);
}

}  // namespace

Engine::Engine(std::unique_ptr<rocm::DeviceModel> model,
               std::unique_ptr<rocm::DraftModel> draft, EngineOptions options)
    : model_(std::move(model)),
      draft_(std::move(draft)),
      options_(options),
      pool_(MakePool(model_->config, options)),
      prefill_(*model_, options.pass_rows, 1, options.max_context, draft_.get(),
               pool_),
      decode_(*model_, kMaxVerifyRows, kMaxVerifyRows, options.max_context,
              draft_.get(), pool_) {
  if (draft_)
    drafter_ =
        std::make_unique<rocm::Drafter>(*model_, *draft_, kMaxDraftSessions);
  if (pool_ && pool_->automatic()) {
    // The weights and the engine's own memory are taken now, a session's are
    // not. The pool has its first blocks already.
    rocm::KvRoom room = options_.kv_room();
    room.later += SessionBytes();
    pool_->Limit(room.Bytes() + pool_->ready_blocks() * pool_->block_bytes());
    std::fprintf(
        stderr,
        "muse_glimmer: KV budget %.1f GiB, automatic for an integrated GPU: "
        "%.1f GiB free for the GPU, %.1f GiB available in the system less its "
        "reserve, %.1f GiB of it for images and a session's other state; taken "
        "as texts grow\n",
        Gib(pool_->blocks() * pool_->block_bytes()), Gib(room.device),
        Gib(room.host), Gib(room.later));
  }
}

std::size_t Engine::LeastKvBytes() const {
  const Config& c = config();
  return rocm::KvPool::Least(
      c.num_kv_heads,
      static_cast<std::size_t>(std::ranges::count(c.sliding, 0)),
      options_.pass_rows);
}

std::unique_ptr<Session> Engine::NewSession() const {
  auto session = std::make_unique<Session>();
  std::string error;
  session->cache = prefill_.CreateCache(options_.max_context, &error);
  if (!session->cache)
    throw std::runtime_error(error);
  return session;
}

void Engine::Announce(Session& session, std::uint32_t rows) {
  const std::uint32_t end = session.position + rows;
  if (session.hook != nullptr)
    session.hook->BeforeWrite(session.position, end);
  session.written = std::max(session.written, end);
}

bool Engine::Prefill(Session& session, std::span<const std::int32_t> tokens,
                     const PrefillControl& control) {
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (tokens.empty() || tokens.size() > options_.pass_rows ||
      rows > options_.max_context - session.position)
    throw std::invalid_argument("muse_glimmer: prefill out of range");
  Announce(session, rows);
  const std::uint32_t start = session.position;
  const std::uint32_t layers = config().num_layers;
  const std::size_t groups =
      std::max(control.yield ? control.groups : 1,
               control.cancelled ? kCancelGroups : std::size_t{1});
  rocm::Executor::Between between;
  if (groups > 1) {
    between = [&](std::uint32_t layer) {
      const auto group = [&](std::size_t l) { return l * groups / layers; };
      if (group(layer + 1) == group(layer))
        return true;
      prefill_.Synchronize();
      if (control.cancelled && control.cancelled())
        return false;
      if (control.yield)
        control.yield();
      return true;
    };
  }
  const rocm::Executor::Run run{.cache = session.cache.get(),
                                .rows = rows,
                                .first_position = start,
                                .inputs = control.inputs};
  if (!prefill_.Forward(std::span(&run, 1), tokens, 1, between))
    return false;
  std::vector<float> last;
  prefill_.ReadLogits(&last);
  if (control.reached) {
    for (std::size_t i = 0; i < control.boundaries.size(); ++i) {
      const std::size_t boundary = control.boundaries[i];
      if (boundary <= start || boundary >= start + rows)
        throw std::invalid_argument("muse_glimmer: boundary outside the pass");
      session.position = static_cast<std::uint32_t>(boundary);
      prefill_.SelectLogits(session.position - start - 1);
      prefill_.ReadLogits(&session.logits);
      control.reached(i);
    }
  }
  session.position = start + rows;
  session.logits = std::move(last);
  return true;
}

void Engine::Decode(std::span<Session* const> sessions,
                    std::span<const std::int32_t> tokens) {
  if (sessions.size() > kMaxBatch || sessions.size() != tokens.size())
    throw std::invalid_argument("muse_glimmer: decode out of range");
  std::vector<Sequence> sequences;
  for (std::size_t i = 0; i < sessions.size(); ++i)
    sequences.push_back({sessions[i], tokens.subspan(i, 1)});
  Verify(sequences);
  for (std::size_t i = 0; i < sessions.size(); ++i)
    Accept(*sessions[i], i);
}

void Engine::Verify(std::span<const Sequence> sequences) {
  std::vector<rocm::Executor::Run> runs;
  std::vector<std::int32_t> tokens;
  for (const auto& [session, next] : sequences) {
    if (next.empty() || next.size() > kMaxSessionRows ||
        next.size() > options_.max_context - session->position)
      throw std::invalid_argument("muse_glimmer: decode out of range");
    tokens.insert(tokens.end(), next.begin(), next.end());
    runs.push_back({.cache = session->cache.get(),
                    .rows = static_cast<std::uint32_t>(next.size()),
                    .first_position = session->position});
  }
  if (tokens.empty() || tokens.size() > kMaxVerifyRows)
    throw std::invalid_argument("muse_glimmer: decode out of range");
  for (const auto& [session, next] : sequences)
    Announce(*session, static_cast<std::uint32_t>(next.size()));
  (void)decode_.Forward(runs, tokens,
                        static_cast<std::uint32_t>(tokens.size()));
  decode_.ReadLogits(&rows_);
}

std::span<const float> Engine::VerifiedLogits(std::size_t row) const {
  const std::size_t vocab = config().vocab_size;
  if ((row + 1) * vocab > rows_.size())
    throw std::invalid_argument("muse_glimmer: no such row");
  return std::span(rows_).subspan(row * vocab, vocab);
}

void Engine::Accept(Session& session, std::size_t row) const {
  const auto logits = VerifiedLogits(row);
  session.logits.assign(logits.begin(), logits.end());
  ++session.position;
}

void Engine::Draft(std::span<const DraftRequest> requests) {
  if (!drafter_)
    throw std::logic_error("muse_glimmer: no drafter is loaded");
  std::vector<rocm::Drafter::Request> blocks;
  for (const auto& [session, anchor] : requests)
    blocks.push_back({.cache = session->cache.get(),
                      .position = session->position,
                      .anchor = anchor});
  // A block's keys and values take the slots after the context.
  for (const auto& request : requests)
    Announce(*request.session, rocm::kDraftBlock);
  drafter_->Draft(blocks);
}

}  // namespace gufo::models::muse_glimmer
