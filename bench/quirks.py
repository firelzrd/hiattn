#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Request-option checks behind the README "Known quirks" list (one request at a time).

  python3 -I bench/quirks.py --url http://localhost:8021 --out results/quirks.json
"""
import argparse
import json
import time
import urllib.error
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8021")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--out", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
Q = [{"role": "user", "content": "What is 15% of 240? Reply with just the number."}]
ORDER = [{"role": "user", "content": "Extract the order details as JSON.\n\nOrder #A-7731 by Jordan Ellis on "
          "2026-12-02: 2x USB-C cable at $9.99, 1x 65W charger at $34.50. Gift wrap requested."}]
SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}, "gift_wrap": {"type": "boolean"},
          "items": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"},
                    "qty": {"type": "integer"}}, "required": ["name", "qty"]}}},
          "required": ["order_id", "gift_wrap", "items"], "additionalProperties": False}
CASES = [
    ("reasoning_effort none", {"messages": Q, "reasoning_effort": "none", "max_tokens": 4096}),
    ("reasoning_effort minimal", {"messages": Q, "reasoning_effort": "minimal", "max_tokens": 2048}),
    ("reasoning_effort max", {"messages": Q, "reasoning_effort": "max", "max_tokens": 2048}),
    ("reasoning_effort LOW (uppercase)", {"messages": Q, "reasoning_effort": "LOW", "max_tokens": 2048}),
    ("reasoning_effort unset", {"messages": Q, "max_tokens": 8192}),
    ("max_tokens 64, effort low", {"messages": Q, "reasoning_effort": "low", "max_tokens": 64}),
    ("tool_choice none (tool-worthy question)", {"messages": [{"role": "user", "content": "Weather in Atlanta?"}],
     "tools": [WEATHER], "tool_choice": "none", "reasoning_effort": "low", "max_tokens": 2048}),
    ("tool_choice required (chit-chat)", {"messages": [{"role": "user", "content": "Hi, how are you?"}],
     "tools": [WEATHER], "tool_choice": "required", "reasoning_effort": "low", "max_tokens": 2048}),
    ("response_format json_schema strict", {"messages": ORDER, "reasoning_effort": "low", "max_tokens": 2048,
     "response_format": {"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": SCHEMA}}}),
    ("response_format json_schema strict, rep 2", {"messages": ORDER, "reasoning_effort": "low", "max_tokens": 2048,
     "response_format": {"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": SCHEMA}}}),
    ("response_format json_object", {"messages": ORDER, "reasoning_effort": "low", "max_tokens": 2048,
     "response_format": {"type": "json_object"}}),
    ("structured_outputs json (vLLM extra)", {"messages": ORDER, "reasoning_effort": "low", "max_tokens": 2048,
     "structured_outputs": {"json": SCHEMA}}),
]


def call(body):
    body = dict(model=A.model, temperature=1.0, top_p=0.95, top_k=64, **body)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())
        ch = out["choices"][0]
        m = ch["message"]
        content = m.get("content") or ""
        try:
            json.loads(content)
            is_json = True
        except Exception:
            is_json = False
        return {"http": 200, "finish": ch.get("finish_reason"), "content": content[:300],
                "content_is_json": is_json, "tool_calls": m.get("tool_calls"),
                "reasoning_tokens": (out.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "completion_tokens": out.get("usage", {}).get("completion_tokens"), "wall_s": round(time.time() - t0, 2)}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "error": e.read().decode("utf-8", "replace")[:300], "wall_s": round(time.time() - t0, 2)}


rows = []
for name, body in CASES:
    r = {"case": name, **call(body)}
    rows.append(r)
    print(json.dumps(r)[:400], flush=True)
if A.out:
    json.dump({"url": BASE, "time": time.time(), "rows": rows}, open(A.out, "w"), indent=1)
