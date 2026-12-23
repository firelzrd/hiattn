#include "output_stream.hpp"

#include <algorithm>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

constexpr std::string_view kRole = "assistant";
constexpr std::string_view kTo = " to=";
constexpr std::string_view kCallsOpen = "<atem:function_calls>";
constexpr std::string_view kCallsClose = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:invoke name=\"";
constexpr std::string_view kInvokeClose = "</atem:invoke>";
constexpr std::string_view kParameterOpen = "<atem:parameter name=\"";
constexpr std::string_view kParameterClose = "</atem:parameter>";
constexpr std::string_view kNameClose = "\">";

/// Bytes at the end of `text` that may begin `tag`.
std::size_t PartialTag(std::string_view text, std::string_view tag) {
  for (std::size_t size = std::min(text.size(), tag.size() - 1); size > 0;
       --size) {
    if (tag.starts_with(text.substr(text.size() - size)))
      return size;
  }
  return 0;
}

std::string UnescapeAttribute(std::string_view text) {
  constexpr std::pair<std::string_view, char> kEntities[] = {{"&amp;", '&'},
                                                             {"&quot;", '"'},
                                                             {"&#39;", '\''},
                                                             {"&lt;", '<'},
                                                             {"&gt;", '>'}};
  std::string out;
  while (!text.empty()) {
    const auto entity = std::ranges::find_if(
        kEntities, [&](const auto& e) { return text.starts_with(e.first); });
    if (entity != std::end(kEntities)) {
      out += entity->second;
      text.remove_prefix(entity->first.size());
    } else {
      out += text.front();
      text.remove_prefix(1);
    }
  }
  return out;
}

/// The tool a call names: NAME for "NAME.NAME" when only NAME is offered.
std::string_view CalledTool(std::string_view name,
                            std::span<const std::string> tools) {
  const std::string_view tool = name.substr(0, name.size() / 2);
  const auto offered = [&](std::string_view candidate) {
    return std::ranges::find(tools, candidate) != tools.end();
  };
  if (name.size() % 2 == 1 && name[tool.size()] == '.' &&
      name.substr(tool.size() + 1) == tool && offered(tool) && !offered(name))
    return tool;
  return name;
}

}  // namespace

std::string OutputStream::OpenMessage() {
  const std::string header = std::exchange(held_, {});
  role_ = false;
  const std::size_t to = header.find(kTo);
  std::string_view recipient;
  if (to != std::string::npos) {
    recipient = std::string_view(header).substr(to + kTo.size());
    recipient = recipient.substr(0, recipient.find(' '));
  }
  if (recipient == "self") {
    phase_ = Phase::kThought;
    return std::string(kThoughtOpen);
  }
  // A call's message looks like any other until its block opens.
  phase_ = Phase::kBody;
  separate_ = wrote_body_;
  return {};
}

std::string OutputStream::Text(std::string_view bytes) {
  held_ += bytes;
  std::string out;
  const auto body = [&](std::string_view text) {
    if (text.empty())
      return;
    if (std::exchange(separate_, false))
      out += "\n\n";
    wrote_body_ = true;
    out += text;
  };
  const auto take = [&](std::size_t size) {
    std::string text = held_.substr(0, size);
    held_.erase(0, size);
    return text;
  };
  for (;;) {
    switch (phase_) {
      case Phase::kHeader: {
        // Hold back what can still be a header. A reply that starts without
        // one, as a JSON answer may, is an answer.
        std::string_view text = held_;
        if (role_) {
          if (kRole.starts_with(text) || !text.starts_with(kRole))
            return out;
          text.remove_prefix(kRole.size());
        }
        if (kTo.starts_with(text) || text.starts_with(kTo))
          return out;
        held_ = std::string(text);
        role_ = false;
        phase_ = Phase::kBody;
        separate_ = wrote_body_;
        break;
      }
      case Phase::kThought:
        out += std::exchange(held_, {});
        return out;
      case Phase::kBetween:
      case Phase::kBody: {
        if (tools_.empty()) {
          body(std::exchange(held_, {}));
          return out;
        }
        const std::size_t open = held_.find(kCallsOpen);
        if (open == std::string::npos) {
          body(take(held_.size() - PartialTag(held_, kCallsOpen)));
          return out;
        }
        body(take(open));
        held_.erase(0, kCallsOpen.size());
        phase_ = Phase::kCall;
        break;
      }
      case Phase::kCall: {
        const std::size_t begin = held_.find_first_not_of(" \t\r\n");
        held_.erase(0, std::min(begin, held_.size()));
        if (held_.empty())
          return out;
        const std::string_view text = held_;
        if (text.starts_with(kCallsClose)) {
          held_.erase(0, kCallsClose.size());
          phase_ = Phase::kBody;
          break;
        }
        if (text.starts_with(kInvokeClose)) {
          held_.erase(0, kInvokeClose.size());
          out += "</function>\n</tool_call>";
          break;
        }
        const bool invoke = text.starts_with(kInvokeOpen);
        const bool parameter = text.starts_with(kParameterOpen);
        if (invoke || parameter) {
          const std::size_t from =
              invoke ? kInvokeOpen.size() : kParameterOpen.size();
          const std::size_t end = text.find(kNameClose, from);
          if (end == std::string_view::npos)
            return out;
          const std::string name =
              UnescapeAttribute(text.substr(from, end - from));
          held_.erase(0, end + kNameClose.size());
          if (invoke) {
            out += "<tool_call>\n<function=";
            out += CalledTool(name, tools_);
            out += ">\n";
          } else {
            out += "<parameter=" + name + ">\n";
            phase_ = Phase::kValue;
          }
          break;
        }
        if (std::ranges::any_of(
                std::initializer_list<std::string_view>{
                    kCallsClose, kInvokeClose, kInvokeOpen, kParameterOpen},
                [&](std::string_view tag) { return tag.starts_with(text); }))
          return out;
        phase_ = Phase::kBody;  // not a call after all
        break;
      }
      case Phase::kValue: {
        const std::size_t close = held_.find(kParameterClose);
        if (close == std::string::npos) {
          out += take(held_.size() - PartialTag(held_, kParameterClose));
          return out;
        }
        out += take(close) + "\n</parameter>\n";
        held_.erase(0, kParameterClose.size());
        phase_ = Phase::kCall;
        break;
      }
    }
  }
}

std::string OutputStream::Push(std::string_view bytes, Control control) {
  if (control == Control::kNone)
    return Text(bytes);
  if (control == Control::kMessage && phase_ == Phase::kHeader)
    return OpenMessage();
  // Any other control token ends the message it interrupts.
  std::string out = phase_ == Phase::kHeader ? std::string() : Held();
  held_.clear();
  phase_ = control == Control::kStart ? Phase::kHeader : Phase::kBetween;
  role_ = control == Control::kStart;
  return out;
}

std::string OutputStream::Held() const {
  switch (phase_) {
    case Phase::kHeader:
      return {};
    case Phase::kThought:
      return held_ + std::string(kThoughtClose);
    default:
      return held_;
  }
}

sampling::JsonConstraint::ToolSyntax CallGrammar(
    const ext::ChatRequest& request) {
  using Choice = ext::ChatRequest::ToolChoice;
  sampling::JsonConstraint::TaggedArguments arguments;
  arguments.parameter_open = kParameterOpen;
  arguments.raw_value_open = kNameClose;
  arguments.typed_value_open = kNameClose;
  arguments.value_close = std::string(kParameterClose) + "\n";
  sampling::JsonConstraint::ToolSyntax syntax;
  syntax.name_delimiters = "<>&\"' ";
  syntax.tagged = std::move(arguments);
  const std::string invoke =
      std::string(kCallsOpen) + "\n" + std::string(kInvokeOpen);
  syntax.close = std::string(kInvokeClose) + "\n" + std::string(kCallsClose);
  if (!request.tools.empty() && request.tool_choice == Choice::kRequired) {
    // Whole messages, whose header names the function first.
    syntax.open = std::string(kTo);
    syntax.name_suffix = "<|message|>";
    syntax.repeat_prefix = invoke;
    syntax.repeat_suffix = std::string(kNameClose) + "\n";
    syntax.call_separator = "<|eom|><|start|>assistant";
    return syntax;
  }
  // An optional call is recognized by its block, as the header of an answer
  // begins like a call's. Nothing can follow such a call in the grammar, and
  // the next call's header names a function it cannot know, so calls that may
  // come in parallel are left to the model: this marker never occurs.
  const bool free = !request.tools.empty() &&
                    request.tool_choice == Choice::kAuto &&
                    request.parallel_tool_calls && !request.response_format;
  syntax.open = free ? "<|muse_unconstrained_call|>" : std::string(kCallsOpen);
  syntax.name_prefix = "\n" + std::string(kInvokeOpen);
  syntax.name_suffix = std::string(kNameClose) + "\n";
  return syntax;
}

ext::ReasoningMarkup ThoughtGrammar(const ext::ChatRequest& request) {
  std::string close = "<|start|>assistant";
  // A constrained answer is the bare JSON; its header belongs to the close.
  if (request.response_format &&
      (request.tools.empty() ||
       request.tool_choice == ext::ChatRequest::ToolChoice::kNone))
    close += " to=user<|message|>";
  return {.open = " to=self<|message|>", .close = std::move(close)};
}

}  // namespace gufo::models::muse_glimmer
