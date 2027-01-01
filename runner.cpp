#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <exception>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sha256.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "cache_adapter.hpp"
#include "chat_template.hpp"
#include "draft_policy.hpp"
#include "draft_weights.hpp"
#include "engine.hpp"
#include "output_stream.hpp"
#include "tokenizer.hpp"
#include "vision/encoder.hpp"
#include "vision/prompt.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using Token = ext::TextRunnerToken;

constexpr std::string_view kStateAbi = "muse-glimmer-session-v2";
/// Context when none is asked for. The model takes 1,048,576 tokens, whose
/// keys and values take 14 GB per session.
constexpr std::uint32_t kDefaultContext = 262144;
constexpr std::size_t kMaxInPassCheckpoints = 4;
/// Layer groups of a pass beside decoders, of two layers each.
constexpr std::size_t kLayerGroups = 26;

/// What a chat request's reply starts from. Completions have none, and their
/// text is literal.
struct ReplyContext final : ext::TextPromptContext {
  bool in_answer{false};
  std::vector<std::string> tools;  ///< The offered tools' names.
  TokenId patch{0};
  std::vector<vision::PlacedImage> images;
  std::vector<std::int32_t> prompt_tokens;

  void Place(std::vector<vision::PlacedImage> placed) {
    images = std::move(placed);
    auto identity = vision::Identify(images);
    cache_identity = std::move(identity.all);
    cache_prefixes = std::move(identity.prefixes);
  }
  [[nodiscard]] bool TokenizationIndependent() const override {
    return images.empty();
  }
  [[nodiscard]] std::shared_ptr<const ext::TextPromptContext> Realigned(
      std::span<const Token> tokens, std::size_t common, std::size_t seam,
      std::size_t aligned_seam) const override {
    auto moved =
        vision::Realign(images, tokens, patch, common, seam, aligned_seam);
    if (!moved)
      return nullptr;
    auto out = std::make_shared<ReplyContext>();
    out->in_answer = in_answer;
    out->tools = tools;
    out->patch = patch;
    out->Place(std::move(*moved));
    return out;
  }
};

/// Ends a thought that spent its budget. The host's own budget counts from
/// one opening token, but a thought opens with a header of three that begins
/// like any other message's.
struct ThoughtBudget {
  std::shared_ptr<const sampling::ReasoningBudget> limit;
  std::size_t spent{0};
  std::size_t closed{0};      ///< Thoughts ended so far.
  bool mid_character{false};  ///< The last token ends inside a character.
  std::vector<TokenId> forced;
  std::size_t forced_at{0};
};

/// Device memory that the encoder takes when the first image arrives.
std::size_t LaterVisionBytes(const vision::Encoder* encoder) {
  return encoder ? encoder->MaxBytes() -
                       std::min(encoder->MaxBytes(), encoder->ResidentBytes())
                 : 0;
}

class State final : public ext::TextRunnerState {
public:
  State(CacheSlot& slot, cache::Adapter& adapter)
      : slot_(slot), adapter_(adapter) {}
  void Invalidate() noexcept override { (void)adapter_.Invalidate(slot_); }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  [[nodiscard]] ext::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes =
                slot_.IsValid() ? slot_.session().cache->bytes : std::size_t{0},
            .temporary_scratch_bytes = 0};
  }
  [[nodiscard]] Session& session() const { return slot_.session(); }

  CancellationCheck cancelled;
  std::shared_ptr<const ReplyContext> reply;
  /// Each image's rows, from when a prefill reaches it until it is past it.
  std::vector<std::shared_ptr<const vision::Encoder::Embedding>> image_rows;
  OutputStream stream;
  ThoughtBudget budget;
  DraftBackoff backoff;
  std::vector<std::int32_t> history;
  speculative::PromptLookup<std::int32_t> lookup;

private:
  CacheSlot& slot_;
  cache::Adapter& adapter_;
};

State& Get(ext::TextRunnerState& state) {
  return dynamic_cast<State&>(state);
}
const State& Get(const ext::TextRunnerState& state) {
  return dynamic_cast<const State&>(state);
}

std::vector<std::int32_t> EngineTokens(std::span<const Token> tokens) {
  return {tokens.begin(), tokens.end()};
}

std::string Today() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
#if defined(_WIN32)
  (void)localtime_s(&local, &now);
#else
  (void)localtime_r(&now, &local);
#endif
  char text[16];
  return {text, std::strftime(text, sizeof(text), "%Y-%m-%d", &local)};
}

class Runner final : public ext::HipTextModelRunner {
public:
  /// `vision` is null for a model without an image encoder.
  Runner(std::shared_ptr<Engine> engine, std::unique_ptr<Tokenizer> tokenizer,
         std::unique_ptr<vision::Encoder> vision, cache::Identity identity,
         bool durable, std::string model_id)
      : engine_(std::move(engine)),
        vision_(std::move(vision)),
        tokenizer_(std::move(tokenizer)),
        identity_(std::move(identity)),
        durable_(durable),
        model_id_(std::move(model_id)),
        start_(Special("<|start|>")),
        message_(Special("<|message|>")),
        eom_(Special("<|eom|>")),
        eot_(Special("<|eot|>")),
        end_of_text_(Special("<|end_of_text|>")),
        close_thought_(tokenizer_->Encode("<|eom|><|start|>assistant")),
        close_into_answer_(tokenizer_->Encode(
            "<|eom|><|start|>assistant to=user<|message|>")) {
    if (vision_)
      image_tokens_ = {.start = Special("<|image_start|>"),
                       .patch = Special(kImagePlaceholder),
                       .end = Special("<|image_end|>")};
  }

  [[nodiscard]] ext::TextRunnerDescriptor Descriptor() const override {
    ext::TextRunnerDescriptor out;
    out.model_id = model_id_;
    out.state_abi = kStateAbi;
    out.max_context = engine_->options().max_context;
    out.capabilities.incremental_prefill = true;
    out.capabilities.final_token_advance_required = false;
    out.capabilities.incremental_text_is_exact = true;
    out.capabilities.prefix_reuse = true;
    out.capabilities.in_pass_checkpoint = true;
    out.capabilities.max_in_pass_checkpoints = kMaxInPassCheckpoints;
    out.capabilities.prefill_rollback = true;
    out.capabilities.supports_vision = vision_ != nullptr;
    out.capabilities.multi_token_decode = true;
    out.capabilities.batched_multi_token_decode = true;
    out.capabilities.batched_multi_token_decode_max_width =
        Engine::kMaxDraftSessions;
    sampling::TextSamplingValues values;  // generation_config.json
    values.temperature = 1.0F;
    values.top_p = 0.95F;
    values.top_k = 64;
    out.sampling_defaults =
        sampling::TextSamplingDefaults{values, values, values};
    out.scheduling = {.pass_tokens = engine_->options().pass_rows,
                      .max_layer_groups = kLayerGroups,
                      .max_yield_decode_width = Engine::kMaxBatch};
    return out;
  }

  [[nodiscard]] ext::TextRunnerResourceClaim ResourceClaim() const override {
    ext::TextRunnerResourceClaim out;
    out.resident_weights_bytes = engine_->WeightBytes();
    std::size_t per_request = engine_->SessionBytes();
    out.temporary_scratch_bytes = 0;  // allocated with the engine
    std::size_t snapshots = ext::HostSnapshotBudgetBytes();
    std::size_t ceiling = ext::HostSnapshotCeilingBytes();
    std::size_t free = 0;
    std::size_t total = 0;
    std::size_t later = LaterVisionBytes(vision_.get());
    if (rocm::KvPool* const pool = engine_->pool()) {
      // The prompt cache leaves what the sessions there are may still write,
      // as it does when they take it at once.
      const std::size_t kv = pool->Outstanding();
      snapshots -= std::min(snapshots, kv / 2);
      ceiling -= std::min(ceiling, kv);
      if (pool->automatic())
        per_request += engine_->LeastKvBytes();
      else
        later += (pool->blocks() - pool->ready_blocks()) * pool->block_bytes();
    }
    out.per_request_state_bytes = per_request;
    out.retained_snapshot_capacity_bytes = snapshots;
    out.retained_snapshot_ceiling_bytes = ceiling;
    if (hipMemGetInfo(&free, &total) == hipSuccess)
      out.state_capacity_bytes = free - std::min(free, later);
    out.requires_device_runtime_lock = true;
    return out;
  }

  [[nodiscard]] std::vector<ext::TextExecutionPlan> SupportedPlans()
      const override {
    std::vector<ext::TextExecutionPlan> out{{}};
    for (std::size_t width = 2; width <= Engine::kMaxBatch; ++width)
      out.push_back({.kind = ext::TextExecutionPlanKind::kBatched,
                     .physical_width = width});
    return out;
  }

  // Text.

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        VocabularySize(), [this](std::uint32_t token) {
          return sampling::ConstraintVocabulary::Piece{
              std::string(tokenizer_->Bytes(token)), IsStop(token)};
        });
  }
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;  // OutputStream's
  }
  [[nodiscard]] std::optional<sampling::JsonConstraint::ToolSyntax>
  ToolGrammarSyntax(const ext::ChatRequest& request) const override {
    return CallGrammar(request);
  }
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {.open = std::string(kThoughtOpen),
            .close = std::string(kThoughtClose),
            .repeats = true};
  }
  [[nodiscard]] std::optional<ReasoningMarkup> ReasoningGrammarMarkers(
      const ext::ChatRequest& request) const override {
    return ThoughtGrammar(request);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<|message|>", "<|eom|><|start|>assistant", {"<|eom|>"}};
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return engine_->config().vocab_size;
  }

  [[nodiscard]] std::vector<Token> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }
  [[nodiscard]] std::string Decode(
      std::span<const Token> tokens) const override {
    return tokenizer_->Decode(tokens);
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& request) const override {
    return Render(request).text;
  }
  [[nodiscard]] std::optional<std::vector<Token>> RenderAndTokenize(
      const ext::ChatRequest& request) const override {
    return Tokenize(request).tokens;
  }
  [[nodiscard]] std::optional<ext::TextPreparedPrompt> PreparePrompt(
      const ext::ChatRequest& request) const override {
    auto prompt = Tokenize(request);
    ext::TextPreparedPrompt out;
    out.tokens = std::move(prompt.tokens);
    out.shared_prefix_tokens = prompt.system_tokens;
    auto reply = std::make_shared<ReplyContext>();
    if (!prompt.images.empty()) {
      reply->patch = image_tokens_.patch;
      reply->Place(std::move(prompt.images));
    }
    for (const auto& tool : Tools(request))
      reply->tools.push_back(tool.name);
    reply->in_answer =
        ResolveChatOptions(request.reasoning, !reply->tools.empty())
            .answer_directly;
    reply->prompt_tokens.assign(out.tokens.begin(), out.tokens.end());
    out.context = std::move(reply);
    return out;
  }
  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ext::ChatRequest& request) const override {
    return ResolveChatOptions(request.reasoning, !Tools(request).empty())
                   .answer_directly
               ? ext::InitialOutputState::kText
               : ext::InitialOutputState::kAuto;
  }
  void SetPromptContext(
      ext::TextRunnerState& state,
      std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto& s = Get(state);
    s.reply = std::dynamic_pointer_cast<const ReplyContext>(context);
    if (context && !s.reply)
      throw std::invalid_argument("not a Muse Glimmer prompt context");
    s.image_rows.clear();
    if (s.reply)
      s.image_rows.resize(s.reply->images.size());
    s.stream = s.reply ? OutputStream(s.reply->in_answer, s.reply->tools)
                       : OutputStream();
    s.budget = {};
    s.backoff = {};
    s.lookup.BeginRequest();
  }

  // State.

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return CacheResources(ledger, Hooks());
  }
  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    auto hooks = Hooks();
    const auto plan = hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = plan.native_streams;
    hooks.transfer_leases = plan.leases;
    return CacheResources(ledger, std::move(hooks));
  }
  [[nodiscard]] std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<State>(dynamic_cast<CacheSlot&>(slot), adapter);
  }
  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override {
    auto& s = Get(state);
    if (s.session().position != position)
      throw std::logic_error("muse_glimmer: restored position differs");
    if (s.history.size() != position) {
      s.history.clear();
      s.lookup.Clear();
    }
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const ext::TextRunnerState& state) const override {
    return !Get(state).session().logits.empty();
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    return Get(state).session().position;
  }

  // Execution.

  [[nodiscard]] ext::TextPrefillStep Prefill(
      ext::TextRunnerState& state, std::span<const Token> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    return PrefillThrough(state, prompt, offset, max_input_tokens, {}, {});
  }
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const ext::TextRunnerState& state, std::span<const Token> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override {
    if (offset != Get(state).session().position || offset >= prompt.size() ||
        boundary <= offset ||
        boundary >= offset + PassRows(prompt, offset, max_input_tokens))
      return std::nullopt;
    return std::size_t{VocabularySize()} * sizeof(float);
  }
  [[nodiscard]] ext::TextPrefillStep PrefillThrough(
      ext::TextRunnerState& state, std::span<const Token> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& s = Get(state);
    if (offset != s.session().position || offset >= prompt.size())
      throw std::logic_error("muse_glimmer: prefill offset differs");
    const std::size_t rows = PassRows(prompt, offset, max_input_tokens);
    double checkpoint_ms = 0.0;
    Engine::PrefillControl control;
    if (s.prefill_yield_groups() > 1) {
      control.groups = s.prefill_yield_groups();
      control.yield = [&s] { s.YieldPrefill(); };
    }
    control.cancelled = s.cancelled;
    if (!boundaries.empty()) {
      control.boundaries = boundaries;
      control.reached = [&](std::size_t index) {
        const auto start = std::chrono::steady_clock::now();
        consume(index);
        checkpoint_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
      };
    }
    std::vector<rocm::Executor::InputRows> inputs;
    if (!ImageInputs(s, offset, rows, &inputs))
      return {.interrupted = true};
    control.inputs = inputs;
    if (!engine_->Prefill(s.session(),
                          EngineTokens(prompt.subspan(offset, rows)), control))
      return {.interrupted = true};
    if (s.history.size() != offset) {
      s.history.assign(prompt.begin(),
                       prompt.begin() + static_cast<std::ptrdiff_t>(offset));
      s.lookup.Clear();
    }
    const auto added = prompt.subspan(offset, rows);
    s.history.insert(s.history.end(), added.begin(), added.end());
    for (std::size_t i = 0; i < s.image_rows.size(); ++i) {
      if (s.reply->images[i].end() <= offset + rows)
        s.image_rows[i].reset();
    }
    return {.consumed_tokens = rows,
            .decode_ready = offset + rows == prompt.size(),
            .checkpoint_ms = checkpoint_ms};
  }

  [[nodiscard]] std::optional<ext::TextDecodeSelection> PreviewFirstToken(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  [[nodiscard]] ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& s = Get(state);
    return SelectFromLogits(s, s.session().logits, state.stop_at_eos(),
                            sampler);
  }
  void Advance(ext::TextRunnerState& state, Token token) const override {
    auto& s = Get(state);
    Session* const session = &s.session();
    const auto id = static_cast<std::int32_t>(token);
    engine_->Decode(std::span(&session, 1), std::span(&id, 1));
    Commit(s, token);
  }
  void AdvanceBatch(
      std::span<const ext::TextRunnerAdvance> advances) const override {
    for (; advances.size() > Engine::kMaxBatch;
         advances = advances.subspan(Engine::kMaxBatch))
      AdvanceBatch(advances.first(Engine::kMaxBatch));
    if (advances.empty())
      return;
    try {
      std::vector<Session*> sessions;
      std::vector<std::int32_t> tokens;
      for (const auto& advance : advances) {
        sessions.push_back(&Get(advance.state.get()).session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      engine_->Decode(sessions, tokens);
      for (const auto& advance : advances)
        Commit(Get(advance.state.get()), advance.token);
    } catch (...) {
      for (const auto& advance : advances) {
        if (advance.failure == nullptr)
          throw;
        *advance.failure = std::current_exception();
      }
    }
  }
  [[nodiscard]] ext::TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 0)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    const ext::TextRunnerDecode decode{
        .state = state, .max_tokens = max_tokens, .sampler = sampler};
    return std::move(DraftAndVerify(std::span(&decode, 1)).front());
  }
  [[nodiscard]] std::vector<ext::TextDecodeStep> DecodeBatch(
      std::span<const ext::TextRunnerDecode> decodes) const override {
    std::vector<ext::TextDecodeStep> out;
    while (!decodes.empty()) {
      const auto some = decodes.first(
          std::min<std::size_t>(decodes.size(), Engine::kMaxDraftSessions));
      decodes = decodes.subspan(some.size());
      try {
        for (auto& step : DraftAndVerify(some)) {
          if (some.size() > 1)
            step.execution_plan = {.kind = ext::TextExecutionPlanKind::kBatched,
                                   .physical_width = some.size()};
          out.push_back(std::move(step));
        }
      } catch (...) {
        // Device work failed: none of these sessions can go on.
        for (std::size_t i = 0; i < some.size(); ++i)
          out.emplace_back().failure = std::current_exception();
      }
    }
    return out;
  }
  [[nodiscard]] std::string HeldText(
      const ext::TextRunnerState& state,
      std::optional<Token> unadvanced) const override {
    const auto& s = Get(state);
    if (!s.reply)
      return {};
    OutputStream stream = s.stream;
    if (unadvanced)
      (void)Push(s, stream, *unadvanced);
    return stream.Held();
  }

private:
  [[nodiscard]] TokenId Special(std::string_view spelling) const {
    const auto token = tokenizer_->FindSpecial(spelling);
    if (!token)
      throw std::runtime_error("tokenizer.json has no " +
                               std::string(spelling));
    return *token;
  }
  [[nodiscard]] bool IsStop(TokenId token) const {
    return token == eot_ || token == end_of_text_;
  }
  /// With tool_choice "none" the prompt offers no tools.
  static std::span<const ext::ChatTool> Tools(const ext::ChatRequest& request) {
    if (request.tool_choice == ext::ChatRequest::ToolChoice::kNone)
      return {};
    return request.tools;
  }
  static RenderedPrompt Render(const ext::ChatRequest& request) {
    const auto tools = Tools(request);
    auto options = ResolveChatOptions(request.reasoning, !tools.empty());
    options.current_date = Today();
    options.response_schema = ResponseSchema(request.response_format_json,
                                             request.response_format_responses);
    return RenderChat(request.messages, tools, options);
  }
  struct Prompt {
    std::vector<TokenId> tokens;
    std::size_t system_tokens{0};
    std::vector<vision::PlacedImage> images;
  };
  [[nodiscard]] Prompt Tokenize(const ext::ChatRequest& request) const {
    const auto rendered = Render(request);
    std::vector<std::shared_ptr<const vision::PreparedImage>> images;
    for (const auto& message : request.messages) {
      for (const auto& image : message.images) {
        if (!vision_)
          throw std::invalid_argument("this model has no image encoder");
        if (!image.bytes)
          throw std::invalid_argument("an image has no data");
        images.push_back(vision::PrepareImage(*image.bytes, vision_->config()));
      }
    }
    Prompt out;
    std::span<const std::shared_ptr<const vision::PreparedImage>> left = images;
    const auto append = [&](std::string_view text) {
      const auto tokens = tokenizer_->Encode(text);
      if (images.empty())
        out.tokens.insert(out.tokens.end(), tokens.begin(), tokens.end());
      else
        vision::Expand(tokens, image_tokens_, &left, &out.tokens, &out.images);
    };
    // The system message ends in a special token, so the halves tokenize
    // apart.
    const std::string_view text = rendered.text;
    append(text.substr(0, rendered.system_end));
    out.system_tokens = out.tokens.size();
    append(text.substr(rendered.system_end));
    if (!left.empty())
      throw std::logic_error("muse_glimmer: an image has no place");
    return out;
  }

  /// The image rows of the pass of `rows` tokens at `offset`, encoding the
  /// images it reaches first. False when the request was cancelled.
  [[nodiscard]] bool ImageInputs(
      State& state, std::size_t offset, std::size_t rows,
      std::vector<rocm::Executor::InputRows>* inputs) const {
    for (std::size_t i = 0; i < state.image_rows.size(); ++i) {
      const auto& placed = state.reply->images[i];
      const std::size_t first = std::max(offset, placed.first);
      const std::size_t end = std::min(offset + rows, placed.end());
      if (first >= end)
        continue;
      auto& encoded = state.image_rows[i];
      if (!encoded) {
        encoded =
            vision_->Encode(placed.image->pixels,
                            {.between =
                                 [&state] {
                                   if (state.cancelled && state.cancelled())
                                     return false;
                                   if (state.prefill_yield_groups() > 1)
                                     state.YieldPrefill();
                                   return true;
                                 },
                             .residuals = {}});
        if (!encoded)
          return false;
      }
      inputs->push_back(
          {.data = encoded->data() +
                   (first - placed.first) * std::size_t{encoded->width()},
           .row = static_cast<std::uint32_t>(first - offset),
           .count = static_cast<std::uint32_t>(end - first)});
    }
    return true;
  }
  [[nodiscard]] std::size_t PassRows(std::span<const Token> prompt,
                                     std::size_t offset,
                                     std::size_t budget) const {
    return std::min({prompt.size() - offset, std::max<std::size_t>(budget, 1),
                     std::size_t{engine_->options().pass_rows}});
  }

  [[nodiscard]] std::string Push(const State& state, OutputStream& stream,
                                 TokenId token) const {
    const std::string_view bytes = tokenizer_->Bytes(token);
    if (!state.reply)
      return std::string(bytes);
    using Control = OutputStream::Control;
    const Control control = token == start_                  ? Control::kStart
                            : token == message_              ? Control::kMessage
                            : token == eom_ || IsStop(token) ? Control::kEnd
                                                             : Control::kNone;
    return stream.Push(bytes, control);
  }

  /// Follows the thought budget and the output past an evaluated token.
  void Commit(State& state, TokenId token) const {
    state.history.push_back(static_cast<std::int32_t>(token));
    auto& budget = state.budget;
    const bool thinking = state.stream.InThought();
    (void)Push(state, state.stream, token);
    if (budget.forced_at < budget.forced.size()) {
      ++budget.forced_at;
      return;
    }
    if (thinking && !state.stream.InThought())
      ++budget.closed;
    else if (thinking)
      ++budget.spent;
    const auto& partial = budget.limit ? budget.limit->partial_utf8 : nullptr;
    budget.mid_character =
        partial && token < partial->size() && (*partial)[token];
  }

  /// The token that ends a thought whose budget is spent, if one must come
  /// next. Takes the budget over from a request's fresh sampler.
  [[nodiscard]] std::optional<TokenId> ForcedToken(
      State& state, sampling::SamplerState& sampler) const {
    auto& budget = state.budget;
    if (sampler.config().reasoning_budget && state.reply) {
      // Nothing was accepted yet, so a new sampler differs only in this.
      auto config = sampler.config();
      budget.limit = std::exchange(config.reasoning_budget, nullptr);
      sampling::SamplerState fresh(std::move(config), sampler.history());
      fresh.CopyDrawStateFrom(sampler);
      sampler = std::move(fresh);
    }
    if (budget.forced_at < budget.forced.size())
      return budget.forced[budget.forced_at];
    if (!budget.limit || !state.stream.InThought() || budget.mid_character ||
        budget.spent < budget.limit->tokens)
      return std::nullopt;
    // Without tools only the answer can follow. With them the model chooses,
    // but a second spent thought must lead to an answer, or it could reopen
    // thoughts forever; a grammar already prevents that.
    const bool answer = state.reply->tools.empty() ||
                        (budget.closed != 0 && !sampler.config().constraint);
    budget.forced = answer ? close_into_answer_ : close_thought_;
    budget.forced_at = 0;
    ++budget.closed;
    return budget.forced.front();
  }

  [[nodiscard]] const DraftCosts& Costs() const {
    return engine_->config().qat_rounding ? kInt4Costs : kGgufCosts;
  }
  /// One step of up to kMaxDraftSessions requests. Each emits the token its
  /// logits select, drafts after it, and keeps the drafts its own sampler
  /// selects from the verified logits: the tokens and draws of plain decoding.
  std::vector<ext::TextDecodeStep> DraftAndVerify(
      std::span<const ext::TextRunnerDecode> decodes) const {
    struct Lane {
      State* state;
      const ext::TextRunnerDecode* decode;
      ext::TextDecodeStep* step;
      sampling::SamplerState sampler;  ///< Past the step's tokens.
      std::vector<std::int32_t> tokens;
      DraftChain chain;
      std::size_t drafted{0};
      std::size_t lookup_start{0};
      std::size_t lookup_count{0};
    };
    std::vector<ext::TextDecodeStep> steps(decodes.size());
    std::vector<Lane> lanes;
    lanes.reserve(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      const auto& decode = decodes[i];
      try {
        auto selection = SelectNext(decode.state, decode.sampler);
        if (selection.stop) {
          steps[i].stop = true;
          steps[i].terminal_logprobs = std::move(selection.logprobs);
          continue;
        }
        lanes.push_back({.state = &Get(decode.state.get()),
                         .decode = &decode,
                         .step = &steps[i],
                         .sampler = decode.sampler.get(),
                         .tokens = {static_cast<std::int32_t>(selection.token)},
                         .chain = {}});
        lanes.back().sampler.Accept(selection.token);
        steps[i].selections.push_back(std::move(selection));
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    if (lanes.empty())
      return steps;

    // Prompt lookup first (skips the drafter when a copy matches), then draft.
    std::vector<Lane*> drafting;
    std::vector<Engine::DraftRequest> requests;
    std::size_t budget_rows = Engine::kMaxVerifyRows - lanes.size();
    for (Lane& lane : lanes) {
      const Session& session = lane.state->session();
      const bool can_spec =
          lane.decode->max_tokens > 1 &&
          session.position + 1 < engine_->options().max_context &&
          budget_rows > 0;
      if (!can_spec)
        continue;
      const bool sampled = lane.sampler.config().temperature > 0.0F;
      auto& lookup = lane.state->lookup;
      auto& history = lane.state->history;
      if (history.size() != session.position && lane.state->reply &&
          lane.state->reply->prompt_tokens.size() >= session.position) {
        history.assign(lane.state->reply->prompt_tokens.begin(),
                       lane.state->reply->prompt_tokens.begin() +
                           static_cast<std::ptrdiff_t>(session.position));
        lookup.Clear();
      }
      if (lookup.Step(history.size()) && history.size() == session.position) {
        lookup.Extend(history, sampled);
        using Lookup = speculative::PromptLookup<std::int32_t>;
        const auto is_boundary = [&](std::int32_t tok) {
          const auto t = static_cast<TokenId>(tok);
          return t == start_ || t == message_ || t == eom_ || IsStop(t);
        };
        const std::size_t min_match = (sampled || engine_->has_drafter())
                                          ? Lookup::kSampledMinMatch
                                          : Lookup::kMinMatch;
        const auto match = lookup.Find(
            history, std::span<const std::int32_t>(lane.tokens), min_match,
            [&](std::size_t start) {
              const std::size_t avail = std::min<std::size_t>(
                  Engine::kMaxDrafts, lookup.IndexedTokens() - start);
              return std::ranges::none_of(
                  std::span(history).subspan(start, avail), is_boundary);
            });
        if (match.length > 0 && match.start < lookup.IndexedTokens()) {
          const std::size_t cap = std::min<std::size_t>(
              {Engine::kMaxDrafts, lane.decode->max_tokens - 1,
               engine_->options().max_context - session.position - 1,
               lookup.IndexedTokens() - match.start, budget_rows});
          if (cap > 0) {
            lane.lookup_start = match.start;
            lane.lookup_count = cap;
            lane.tokens.insert(
                lane.tokens.end(),
                history.begin() + static_cast<std::ptrdiff_t>(match.start),
                history.begin() +
                    static_cast<std::ptrdiff_t>(match.start + cap));
            budget_rows -= cap;
            continue;
          }
        }
      }
      if (engine_->has_drafter() && lane.state->backoff.Draft()) {
        drafting.push_back(&lane);
        requests.push_back({&lane.state->session(), lane.tokens.front()});
      }
    }
    if (!requests.empty()) {
      engine_->Draft(requests);
      std::vector<DraftChain> chains;
      for (std::size_t i = 0; i < drafting.size(); ++i) {
        const Lane& lane = *drafting[i];
        const auto lattice = engine_->Lattice(i);
        constexpr std::size_t k = rocm::kCandidates;
        const std::size_t drafts = std::min<std::size_t>(
            {Engine::kMaxDrafts, lane.decode->max_tokens - 1,
             engine_->options().max_context - lane.state->session().position -
                 1});
        chains.push_back(WalkLattice({lattice.candidates, drafts * k},
                                     {lattice.scores, drafts * k * k}, drafts,
                                     k, lane.sampler));
      }
      const bool sampled = std::ranges::any_of(drafting, [](const Lane* lane) {
        return lane->sampler.config().temperature > 0.0F;
      });
      const auto widths = ChooseWidths(chains, calibration_[sampled ? 1 : 0],
                                       budget_rows + chains.size(), Costs());
      for (std::size_t i = 0; i < drafting.size(); ++i) {
        Lane& lane = *drafting[i];
        lane.chain = std::move(chains[i]);
        lane.drafted = widths[i];
        lane.tokens.insert(
            lane.tokens.end(), lane.chain.tokens.begin(),
            lane.chain.tokens.begin() + static_cast<std::ptrdiff_t>(widths[i]));
      }
    }

    // Verify.
    std::vector<Engine::Sequence> sequences;
    std::size_t rows = 0;
    for (const Lane& lane : lanes) {
      sequences.push_back({&lane.state->session(), lane.tokens});
      rows += lane.tokens.size();
    }
    engine_->Verify(sequences);
    std::size_t row = 0;
    for (Lane& lane : lanes) {
      try {
        KeepVerified(*lane.state, row, lane.tokens, lane.sampler, *lane.step);
        lane.decode->sampler.get().CopyDrawStateFrom(lane.sampler);
      } catch (...) {
        lane.step->failure = std::current_exception();
      }
      row += lane.tokens.size();
      const std::size_t kept = lane.step->selections.size();
      if (lane.lookup_count > 0) {
        lane.state->lookup.Observe(lane.lookup_start, lane.lookup_count,
                                   kept - 1);
        lane.step->draft_rounds = 1;
        lane.step->draft_tokens = lane.lookup_count;
        lane.step->draft_accepted_tokens = kept - 1;
        continue;
      }
      if (!lane.chain.tokens.empty())
        lane.state->backoff.Observe(kept, drafting.size(), rows, Costs());
      if (lane.drafted == 0)
        continue;
      lane.step->draft_rounds = 1;
      lane.step->draft_tokens = lane.drafted;
      lane.step->draft_accepted_tokens = kept - 1;
      auto& calibration =
          calibration_[lane.sampler.config().temperature > 0.0F ? 1 : 0];
      for (std::size_t i = 0; i < std::min(lane.drafted, kept); ++i)
        calibration.Observe(lane.chain.confidence[i], i + 1 < kept);
    }
    return steps;
  }

  [[nodiscard]] ext::TextDecodeSelection SelectFromLogits(
      State& s, std::span<const float> logits, bool stop_at_eos,
      sampling::SamplerState& sampler) const {
    const Session& session = s.session();
    ext::TextDecodeSelection out;
    if (session.position >= engine_->options().max_context) {
      out.stop = true;
      return out;
    }
    if (logits.empty())
      throw std::logic_error("muse_glimmer: no logits to sample");
    const auto forced = ForcedToken(s, sampler);
    const TokenId token =
        forced ? *forced : static_cast<TokenId>(sampler.Sample(logits));
    out.logprobs =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    if (stop_at_eos && IsStop(token)) {
      out.stop = true;
      return out;
    }
    out.token = token;
    OutputStream preview = s.stream;
    out.piece = Push(s, preview, token);
    return out;
  }

  /// Moves the session past tokens[0], which `step` holds, and past each draft
  /// after it that is what the sampler selects there.
  void KeepVerified(State& state, std::size_t row,
                    std::span<const std::int32_t> tokens,
                    sampling::SamplerState& sampler,
                    ext::TextDecodeStep& step) const {
    std::size_t accepted = 0;
    const auto finish = [&] {
      const auto logits = engine_->VerifiedLogits(row + accepted);
      state.session().logits.assign(logits.begin(), logits.end());
    };
    for (std::size_t i = 0;; ++i) {
      accepted = i;
      ++state.session().position;
      Commit(state, static_cast<TokenId>(tokens[i]));
      if (i + 1 == tokens.size()) {
        finish();
        return;
      }
      const auto draws = sampler.SaveDrawState();
      auto selection = SelectFromLogits(state, engine_->VerifiedLogits(row + i),
                                        state.stop_at_eos(), sampler);
      if (selection.stop) {
        finish();
        step.stop = true;
        step.terminal_logprobs = std::move(selection.logprobs);
        return;
      }
      if (static_cast<std::int32_t>(selection.token) != tokens[i + 1]) {
        finish();
        // The next step selects it again, with the same draw.
        sampler.RestoreDrawState(draws);
        return;
      }
      sampler.Accept(selection.token);
      step.selections.push_back(std::move(selection));
    }
  }

  static hip::ComponentCacheHooks Hooks() {
    hip::ComponentCacheHooks out;
    out.host_ceiling = [] { return ext::HostSnapshotCeilingBytes(); };
    out.warn = [](std::string_view text) {
      server::Logger::Warn("cache", text);
    };
    out.info = [](std::string_view text) {
      server::Logger::Info("cache", text);
    };
    return out;
  }
  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources> CacheResources(
      cache::ResourceLedger& ledger, hip::ComponentCacheHooks hooks) const {
    return hip::CreateHipComponentCacheResources(
        std::make_unique<CacheAdapter>(engine_, identity_, durable_), ledger,
        std::move(hooks));
  }

  std::shared_ptr<Engine> engine_;
  std::unique_ptr<vision::Encoder> vision_;
  std::unique_ptr<Tokenizer> tokenizer_;
  cache::Identity identity_;
  bool durable_;
  std::string model_id_;
  TokenId start_, message_, eom_, eot_, end_of_text_;
  std::vector<TokenId> close_thought_, close_into_answer_;
  vision::ImageTokens image_tokens_;
  /// Greedy and sampled drafts, learned across requests. The host runs decode
  /// steps one at a time.
  mutable DraftCalibration calibration_[2] = {DraftCalibration(false),
                                              DraftCalibration(true)};
};

/// Everything a checkpoint's meaning depends on. Without `artifact` it names
/// this process's engine, so checkpoints stay in memory.
cache::Identity Identity(const Engine& engine, const std::string& artifact) {
  std::ostringstream text;
  text << "schema=muse-glimmer-component-cache-v1\n"
       << "state_abi=" << kStateAbi << "\nartifact=";
  if (artifact.empty())
    text << "process:" << &engine;
  else
    text << "sha256:" << artifact;
  text << "\ncontext=" << engine.options().max_context
       << "\npass_rows=" << engine.options().pass_rows
       << "\nring_rows=" << engine.RingRows()
       << "\ndrafter=" << (engine.has_drafter() ? "dflash2" : "none") << "\n";
  const std::string out = text.str();
  return {out.begin(), out.end()};
}

/// Hash of the configuration, tokenizer and weights.
std::string Fingerprint(const std::filesystem::path& directory) {
  std::set<std::filesystem::path> files;
  for (const char* name : {"config.json", "tokenizer.json"}) {
    if (std::filesystem::exists(directory / name))
      files.insert(directory / name);
  }
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() == ".safetensors")
      files.insert(entry.path());
  }
  std::string list;
  for (const auto& file : files)
    list += file.filename().string() + "=" + crypto::Sha256FileHex(file) + "\n";
  return crypto::Sha256Hex(
      {reinterpret_cast<const std::uint8_t*>(list.data()), list.size()});
}

/// Hash of a single GGUF file.
std::string FingerprintFile(const std::filesystem::path& file) {
  const std::string line =
      file.filename().string() + "=" + crypto::Sha256FileHex(file) + "\n";
  return crypto::Sha256Hex(
      {reinterpret_cast<const std::uint8_t*>(line.data()), line.size()});
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateMuseGlimmerRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = "Muse Glimmer: " + why;
    return nullptr;
  };
  try {
    std::error_code ignored;
    const std::filesystem::path model_path(options.model_path);
    const bool is_gguf = std::filesystem::is_regular_file(model_path, ignored);
    const auto& speculative = options.speculative;
    const bool drafts =
        speculative.backend == ext::TextSpeculativeBackend::kDFlash;
    if (!drafts &&
        speculative.backend != ext::TextSpeculativeBackend::kDisabled)
      return fail("only dflash2 drafting is supported");
    if (!is_gguf && !options.vision_model_path.empty()) {
      return fail(
          "the image encoder is in the model directory; "
          "leave --mmproj out");
    }
    std::string why;
    std::unique_ptr<Tokenizer> tokenizer;
    if (!is_gguf) {
      tokenizer = Tokenizer::FromDirectory(options.model_path, &why);
      if (!tokenizer)
        return fail(why);
    }
    const auto weights = ModelWeights::Open(options.model_path, &why);
    if (!weights)
      return fail(why);
    if (is_gguf) {
      tokenizer = Tokenizer::FromGguf(*weights->gguf(), &why);
      if (!tokenizer)
        return fail(why);
    }
    const Config& config = weights->config;
    if (tokenizer->size() != config.vocab_size)
      return fail(is_gguf
                      ? "GGUF tokenizer and config differ in vocabulary"
                      : "tokenizer.json and config.json differ in vocabulary");
    std::string model_id = "Muse-Glimmer-1.5-30B-INT4";
    if (is_gguf) {
      if (const auto name = weights->gguf()->GetMetadataString("general.name");
          name && !name->empty()) {
        model_id = std::string(*name);
      } else if (!model_path.stem().empty()) {
        model_id = model_path.stem().string();
      } else {
        model_id = "Muse-Glimmer-1.5-30B-GGUF";
      }
    }
    std::unique_ptr<vision::Encoder> vision;
    if (!is_gguf) {
      auto vision_weights =
          vision::VisionWeights::Open(options.model_path, &why);
      if (!vision_weights && !why.empty())
        return fail(why);
      if (vision_weights)
        vision = std::make_unique<vision::Encoder>(std::move(vision_weights));
    } else if (!options.vision_model_path.empty()) {
      auto vision_weights =
          vision::VisionWeights::Open(options.vision_model_path, &why);
      if (!vision_weights)
        return fail(why.empty() ? "cannot open vision model" : why);
      vision = std::make_unique<vision::Encoder>(std::move(vision_weights));
    }
    const std::uint32_t context =
        options.max_context != 0
            ? options.max_context
            : std::min(config.context_length, kDefaultContext);
    if (context > config.context_length)
      return fail("the model's context is " +
                  std::to_string(config.context_length) + " tokens");
    const bool durable = !options.disk_cache.directory.empty();
    std::string artifact;
    if (durable) {
      const auto& given = options.disk_cache;
      artifact = given.model_artifact_fingerprint.empty()
                     ? (is_gguf ? FingerprintFile(model_path)
                                : Fingerprint(options.model_path))
                     : given.model_artifact_fingerprint;
      if (drafts) {
        const std::filesystem::path draft_path(speculative.draft_model_path);
        const bool draft_is_file =
            std::filesystem::is_regular_file(draft_path, ignored);
        artifact += "+" + (given.draft_model_artifact_fingerprint.empty()
                               ? (draft_is_file ? FingerprintFile(draft_path)
                                                : Fingerprint(draft_path))
                               : given.draft_model_artifact_fingerprint);
      }
    }
    std::unique_ptr<DraftWeights> draft_weights;
    if (drafts) {
      draft_weights =
          DraftWeights::Open(speculative.draft_model_path, config, &why);
      if (!draft_weights)
        return fail(why);
    }
    auto model = rocm::DeviceModel::Upload(*weights, &why);
    if (!model)
      return fail(why);
    std::unique_ptr<rocm::DraftModel> draft;
    if (drafts) {
      draft = rocm::DraftModel::Upload(*draft_weights, &why);
      if (!draft)
        return fail(why);
    }
    auto engine = std::make_shared<Engine>(
        std::move(model), std::move(draft),
        EngineOptions{.max_context = context,
                      .kv_budget = rocm::KvBudget(),
                      .kv_room = [encoder = vision.get()] {
                        rocm::KvRoom room = rocm::MeasureKvRoom();
                        room.later = LaterVisionBytes(encoder);
                        return room;
                      }});
    auto identity = Identity(*engine, artifact);
    return std::make_shared<Runner>(std::move(engine), std::move(tokenizer),
                                    std::move(vision), std::move(identity),
                                    durable, std::move(model_id));
  } catch (const std::exception& exception) {
    return fail(exception.what());
  }
}

}  // namespace gufo::models::muse_glimmer
