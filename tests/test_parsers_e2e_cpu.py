# SPDX-License-Identifier: Apache-2.0
"""Serving-path parser check: compose the parser exactly like the OpenAI
chat server does (ParserManager.get_parser), then run parse() (non-stream)
and parse_delta() token by token (stream) on Glimmer outputs rendered by the
model's own chat template, for both the 'muse' and 'muse_glimmer' names."""
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager

tok = AutoTokenizer.from_pretrained("/models/model")
W = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
     "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}
user = [{"role": "user", "content": "Weather in Atlanta in F?"}]
kw = dict(tokenize=False, reasoning_effort="low")


def gen_of(asst, tools):
    p = tok.apply_chat_template(user, tools=tools, add_generation_prompt=True, **kw)
    f = tok.apply_chat_template(user + asst, tools=tools, **kw)
    assert f.startswith(p)
    return f[len(p):]


cases = {
    "tool": (gen_of([{"role": "assistant", "reasoning_content": "User wants Atlanta weather in F.", "content": "",
                      "tool_calls": [{"id": "c1", "type": "function", "function": {
                          "name": "get_weather", "arguments": {"city": "Atlanta", "unit": "f"}}}]}], [W]), [W]),
    "text": (gen_of([{"role": "assistant", "reasoning_content": "Simple question.",
                      "content": "It is sunny, 72 F."}], [W]), [W]),
    "notools": (gen_of([{"role": "assistant", "reasoning_content": "Hm.", "content": "Paris."}], None), None),
}
# the model may also skip <|eom|><|start|>assistant between messages (parser doc says so)
cases["tool_noeom"] = (cases["tool"][0].replace("<|eom|><|start|>assistant", ""), [W])
ok_all = True
for name in ("muse", "muse_glimmer"):
    P = ParserManager.get_parser(tool_parser_name=name, reasoning_parser_name=name, enable_auto_tools=True,
                                 tokenizer=tok)
    for cname, (g, tools) in cases.items():
        req = ChatCompletionRequest(model="m", messages=user, tools=tools, tool_choice="auto" if tools else None)
        try:
            r, c, tc = P(tok, req.tools).parse(g, req, enable_auto_tools=True,
                                                model_output_token_ids=tok.encode(g, add_special_tokens=False))
            ids = tok.encode(g, add_special_tokens=False)
            ps = P(tok, req.tools)
            sr, sc, calls = "", "", {}
            for i, t in enumerate(ids):
                d = ps.parse_delta(tok.decode([t]), [t], req, finished=(i == len(ids) - 1))
                if d is None:
                    continue
                sr += getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or ""
                sc += d.content or ""
                for x in d.tool_calls or []:
                    e = calls.setdefault(x.index, {"name": "", "args": ""})
                    if x.function and x.function.name:
                        e["name"] += x.function.name
                    if x.function and x.function.arguments:
                        e["args"] += x.function.arguments
            want_tool = cname.startswith("tool")
            good = (bool(tc) == want_tool and bool(calls) == want_tool and "<|" not in (c or "") + sc
                    and "atem" not in (c or "") + sc and bool(r) and bool(sr))
            ok_all &= good if name == "muse" else True
            print(f"{'OK ' if good else 'BAD'} [{name}/{cname}] parse: r={r!r:.40} c={c!r:.40} "
                  f"tools={[(f.name, f.arguments) for f in (tc or [])]} | stream: r={sr!r:.40} c={sc!r:.40} "
                  f"tools={list(calls.values())}")
        except Exception as e:  # noqa
            ok_all = False if name == "muse" else ok_all
            print(f"BAD [{name}/{cname}] ERROR {e!r:.300}")
print("MUSE_PARSER_OK" if ok_all else "MUSE_PARSER_BAD")
