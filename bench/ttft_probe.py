#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Where does the chat time to first token go? Sends N requests at once and records when each
gets its first streamed chunk, for three request kinds:

  completions_ids : /v1/completions with the chat prompt already rendered to token ids
  chat            : /v1/chat/completions with the same message (reasoning_effort low)
  chat_tools      : the same plus one tool definition

If N simultaneous chat requests each wait about N times the single-request delay for their first
chunk while the token-id requests start almost together, the cost is per-request pre-processing
that the API server runs one request at a time (blocking), not GPU prefill.

  python3 -I bench/ttft_probe.py --url http://localhost:8021 --n 1,8 --out results/ttft_probe.json
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8021")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--n", default="1,8")
P.add_argument("--out", default="")
A = P.parse_args()
B = A.url.rstrip("/")
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"}), timeout=300)


def first_chunk(path, body, out, i):
    t0 = time.time()
    with post(path, dict(body, stream=True)) as r:
        for raw in r:
            if raw.startswith(b"data:"):
                out[i] = time.time() - t0
                break


def run(kind, n):
    msg = [{"role": "user", "content": "Name one prime number above 50."}]
    if kind == "completions_ids":
        with post("/tokenize", {"model": A.model, "messages": msg, "add_generation_prompt": True,
                                "chat_template_kwargs": {"reasoning_effort": "low"}}) as r:
            ids = json.loads(r.read())["tokens"]
        path, body = "/v1/completions", {"model": A.model, "prompt": ids, "max_tokens": 32}
    else:
        path, body = "/v1/chat/completions", {"model": A.model, "messages": msg, "reasoning_effort": "low",
                                              "max_tokens": 2048}
        if kind == "chat_tools":
            body["tools"] = [W]
    out = [None] * n
    ths = [threading.Thread(target=first_chunk, args=(path, body, out, i)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    out = sorted(out)
    return {"kind": kind, "n": n, "first_chunk_s": [round(x, 3) for x in out],
            "median_s": round(statistics.median(out), 3), "spread_s": round(out[-1] - out[0], 3)}


rows = []
for n in [int(x) for x in A.n.split(",")]:
    for kind in ("completions_ids", "chat", "chat_tools"):
        r = run(kind, n)
        rows.append(r)
        print(json.dumps(r), flush=True)
        time.sleep(3)
if A.out:
    json.dump({"url": B, "time": time.time(), "rows": rows}, open(A.out, "w"), indent=1)
