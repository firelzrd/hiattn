#include "output_stream.hpp"

#include <array>
#include <gufo/ext/json.hpp>
#include <memory>
#include <string>
#include <vector>

#include "check.hpp"

using namespace gufo::models::muse_glimmer;
using gufo::sampling::JsonConstraint;
namespace ext = gufo::ext;

namespace {

constexpr std::array<std::pair<std::string_view, OutputStream::Control>, 4>
    kControls{{{"<|start|>", OutputStream::Control::kStart},
               {"<|message|>", OutputStream::Control::kMessage},
               {"<|eom|>", OutputStream::Control::kEnd},
               {"<|eot|>", OutputStream::Control::kEnd}}};

/// Streams `text` with ordinary text in pieces of `step` bytes.
std::string Run(OutputStream stream, std::string_view text, std::size_t step) {
  std::string out;
  while (!text.empty()) {
    bool control = false;
    for (const auto& [spelling, kind] : kControls) {
      if (text.starts_with(spelling)) {
        out += stream.Push(spelling, kind);
        text.remove_prefix(spelling.size());
        control = true;
        break;
      }
    }
    if (control)
      continue;
    const auto size = std::min(step, std::max<std::size_t>(text.find("<|"), 1));
    out += stream.Push(text.substr(0, size), OutputStream::Control::kNone);
    text.remove_prefix(std::min(size, text.size()));
  }
  return out + stream.Held();
}

void Expect(OutputStream stream, std::string_view text, std::string_view want) {
  for (const std::size_t step : {1U, 2U, 3U, 7U, 1000U}) {
    const auto got = Run(stream, text, step);
    if (got != want)
      std::fprintf(stderr, "step %zu\n got: %s\nwant: %.*s\n", step,
                   got.c_str(), int(want.size()), want.data());
    CHECK(got == want);
  }
}

constexpr std::string_view kCall =
    " to=get<|message|><atem:function_calls>\n<atem:invoke name=\"get\">\n"
    "<atem:parameter name=\"a&amp;b\">x\n</b> </atem:param </atem:parameter>\n"
    "<atem:parameter name=\"n\">42</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>";
constexpr std::string_view kQwen =
    "<tool_call>\n<function=get>\n<parameter=a&b>\nx\n</b> </atem:param \n"
    "</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>";

void TestStream() {
  const std::vector<std::string> names{"get", "a.a", "b", "b.b"};
  const OutputStream plain(false, {});
  const OutputStream tools(false, names);
  const std::string call(kCall);
  const std::string qwen(kQwen);
  Expect(plain, " to=user<|message|>Hi <b>", "Hi <b>");
  Expect(plain,
         " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hi",
         "<|think|>hm<|/think|>Hi");
  Expect(plain, " to=self<|message|>cut", "<|think|>cut<|/think|>");
  Expect(plain, " to=us", "");
  Expect(plain, "{\"a\": 1}", "{\"a\": 1}");
  Expect(plain, " to=self<|message|>x<|eom|><|start|>assistant{}",
         "<|think|>x<|/think|>{}");
  Expect(OutputStream(true, {}), "direct to=x", "direct to=x");
  // Without tools, call markup is part of an answer about it.
  Expect(OutputStream(true, {}), "<atem:function_calls>",
         "<atem:function_calls>");
  Expect(tools, call, qwen);
  Expect(tools,
         " to=self<|message|>a<|eom|><|start|>assistant to=commentary"
         "<|message|>Looking.<|eom|><|start|>assistant" +
             call + "<|eom|><|start|>assistant" + call + "<|eot|>",
         "<|think|>a<|/think|>Looking." + qwen + qwen);
  Expect(tools,
         " to=commentary<|message|>A<|eom|><|start|>assistant to=user"
         "<|message|>B",
         "A\n\nB");
  Expect(tools, " to=x<|message|>no call <atem:fun", "no call <atem:fun");
  Expect(tools, " to=x<|message|><atem:function_calls>\noops", "oops");
  // A tool used as its own namespace is that tool, unless the name is offered.
  const auto named = [](std::string_view name) {
    return " to=x<|message|><atem:function_calls>\n<atem:invoke name=\"" +
           std::string(name) + "\">\n</atem:invoke>\n</atem:function_calls>";
  };
  constexpr std::pair<std::string_view, std::string_view> kNames[] = {
      {"get.get", "get"},
      {"a.a", "a.a"},
      {"a.a.a.a", "a.a"},
      {"b.b", "b.b"},
      {"other.get", "other.get"},
      {"get.other", "get.other"},
      {"getget", "getget"},
      {"x.x", "x.x"},
      {".", "."}};
  for (const auto& [written, called] : kNames) {
    Expect(tools, named(written),
           "<tool_call>\n<function=" + std::string(called) +
               ">\n</function>\n</tool_call>");
  }
}

/// Whether the grammar accepts `text`, and whether it may end there.
std::pair<bool, bool> Match(const JsonConstraint& grammar,
                            std::string_view text) {
  auto state = grammar.Start();
  for (const char c : text) {
    state = grammar.Advance(state, static_cast<unsigned char>(c));
    if (state.empty())
      return {false, false};
  }
  return {true, grammar.Complete(state)};
}

void TestGrammar() {
  ext::ChatRequest request;
  request.tools.emplace_back();
  request.tools.back().name = "get";
  const auto schema = gufo::json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"}},"required":["city","n"],"additionalProperties":false})");
  const auto grammar = [&](bool required) {
    request.tool_choice = required ? ext::ChatRequest::ToolChoice::kRequired
                                   : ext::ChatRequest::ToolChoice::kAuto;
    const auto syntax = CallGrammar(request);
    const auto thought = ThoughtGrammar(request);
    return JsonConstraint::WithReasoning(
        JsonConstraint::WithTools(
            nullptr,
            {{"get", JsonConstraint::ToolParameters(schema, true, syntax)}},
            required, request.parallel_tool_calls, syntax),
        thought.close, thought.open);
  };
  const auto call = [](std::string_view arguments) {
    return " to=get<|message|><atem:function_calls>\n<atem:invoke "
           "name=\"get\">\n" +
           std::string(arguments) + "</atem:invoke>\n</atem:function_calls>";
  };
  const std::string city =
      "<atem:parameter name=\"city\">Forl\xC3\xAC</atem:parameter>\n"
      "<atem:parameter name=\"n\">42</atem:parameter>\n";
  const std::string thought = " to=self<|message|>hm<|eom|><|start|>assistant";
  const std::string next = "<|eom|><|start|>assistant";
  const std::pair<bool, bool> yes{true, true};

  const auto required = grammar(true);
  CHECK(Match(*required, call(city)) == yes);
  CHECK(Match(*required, thought + call(city) + next + call(city)) == yes);
  CHECK(!Match(*required, " to=user").first);
  CHECK(!Match(*required, call("")).first);
  CHECK(!Match(*required, call("<atem:parameter name=\"n\">x")).first);

  const auto parallel = grammar(false);
  CHECK(Match(*parallel, thought + " to=user<|message|>Hi") == yes);
  CHECK(Match(*parallel, thought + call(city) + next + call(city)) == yes);

  request.parallel_tool_calls = false;
  const auto single = grammar(false);
  CHECK(Match(*single, thought + " to=user<|message|>Hi") == yes);
  CHECK(Match(*single, thought + call(city)) == yes);
  CHECK(!Match(*single, thought + call("")).first);
  CHECK(!Match(*single, thought + call(city) + next).first);
}

}  // namespace

int main() {
  TestStream();
  TestGrammar();
  return 0;
}
