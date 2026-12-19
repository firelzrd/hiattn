# SPDX-License-Identifier: Apache-2.0
"""Which parser pair fits Glimmer's real output format? Render an assistant
turn (reasoning + tool call) with the model's own chat template, take the
generated part, and run both the 'muse' and 'muse_glimmer' parsers on it."""
import json

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

tok = AutoTokenizer.from_pretrained("/models/model")
W = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
     "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}
user = [{"role": "user", "content": "Weather in Atlanta in F?"}]
prompt = tok.apply_chat_template(user, tools=[W], add_generation_prompt=True, tokenize=False, reasoning_effort="low")
full = tok.apply_chat_template(user + [{"role": "assistant", "reasoning_content": "User wants Atlanta weather in F.",
                                        "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                                            "name": "get_weather", "arguments": {"city": "Atlanta", "unit": "f"}}}]}],
                               tools=[W], tokenize=False, reasoning_effort="low")
if not full.startswith(prompt):
    i = next(k for k in range(min(len(full), len(prompt))) if full[k] != prompt[k])
    print("prefix differs at", i, repr(prompt[i - 40:i + 80]), "|||", repr(full[i - 40:i + 80]))
gen = full[len(prompt):] if full.startswith(prompt) else full[full.rfind("<|start|>assistant") if "<|start|>assistant" in full else 0:]
print("PROMPT TAIL:", repr(prompt[-160:]))
print("GEN:", repr(gen[:700]))
full2 = tok.apply_chat_template(user + [{"role": "assistant", "reasoning_content": "Simple question.",
                                         "content": "It is sunny."}], tokenize=False, reasoning_effort="low")
gen2 = full2[len(tok.apply_chat_template(user, add_generation_prompt=True, tokenize=False, reasoning_effort="low")):]
print("GEN2:", repr(gen2[:400]))
req = ChatCompletionRequest(model="m", messages=user, tools=[W], tool_choice="auto")
for rp, tp in (("muse", "muse"), ("muse_glimmer", "muse_glimmer")):
    for label, g in (("tool", gen), ("text", gen2)):
        try:
            R = ReasoningParserManager.get_reasoning_parser(rp)(tok)
            T = ToolParserManager.get_tool_parser(tp)(tok)
            r = R.extract_reasoning(g, req)
            t = T.extract_tool_calls(g, req)
            print(f"[{rp}/{label}] reasoning={r[0]!r:.80} content={r[1]!r:.80} | tools_called={t.tools_called} "
                  f"calls={[ (c.function.name, c.function.arguments) for c in t.tool_calls]} tcontent={t.content!r:.60}")
        except Exception as e:  # noqa
            print(f"[{rp}/{label}] ERROR {e!r:.300}")
