#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch bench (all N requests start together). Same workloads and sampling as
scripts/bench.py in the llama.cpp recipe (github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090),
so the numbers line up, but timed from the OpenAI stream (vLLM has no llama.cpp "timings").
For the concurrency sweep in the README use bench/sweep.py (closed loop).

  python3 -I vbench.py --url http://localhost:8021 --conc 1,4 --out results/x.json
  python3 -I vbench.py --workloads prefill --prefill-tokens 46000 --conc 1

prefill_tps  = prompt_tokens / time-to-first-token (fresh nonce: no cache hit)
stream tps   = completion_tokens / (last token - first token), per stream
draft_acc_%  = accepted / drafted tokens, from vLLM /metrics
"""
import argparse
import json
import random
import statistics
import string
import threading
import time
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8021")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--conc", default="1,4")
P.add_argument("--workloads", default="code,reason,tool,prose,prefill")
P.add_argument("--prefill-tokens", type=int, default=16000)
P.add_argument("--out", default="")
P.add_argument("--label", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                          "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def metrics():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("#") or not line.startswith("vllm:"):
                    continue
                k, v = line.rsplit(" ", 1)
                k = k.split("{")[0]
                out[k] = out.get(k, 0.0) + float(v)
    except Exception:
        pass
    return out


def filler(n_tokens, seed):
    rnd = random.Random(seed)
    words = ["system", "cache", "river", "packet", "lantern", "orbit", "ledger", "copper", "signal", "harbor",
             "matrix", "glacier", "thread", "beacon", "vector", "meadow", "kernel", "summit", "parcel", "quartz"]
    return " ".join(rnd.choice(words) for _ in range(int(n_tokens / 1.05)))


def workload(name, idx):
    nonce = "".join(random.choice(string.ascii_lowercase) for _ in range(8))
    base = {"model": A.model, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 1234 + idx}
    if name == "code":
        return {**base, "reasoning_effort": "low", "max_tokens": 1200, "messages": [{"role": "user", "content":
                "Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
                "OrderedDict, plus 5 pytest tests. Code only."}]}
    if name == "reason":
        return {**base, "reasoning_effort": "high", "max_tokens": 3000, "messages": [{"role": "user", "content":
                "How many integers from 1 to 5000 inclusive are divisible by 6 or by 15 or by 35, but not by 10? "
                "Show your reasoning briefly, end with ANSWER: <n>."}]}
    if name == "tool":
        return {**base, "reasoning_effort": "low", "max_tokens": 600, "tools": [WEATHER], "messages": [
                {"role": "user", "content": "What's the weather in Atlanta right now, in fahrenheit?"}]}
    if name == "prose":
        return {**base, "reasoning_effort": "low", "max_tokens": 1000, "messages": [{"role": "user", "content":
                "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in "
                "about 350 words for a junior engineer."}]}
    if name == "prefill":
        return {**base, "reasoning_effort": "low", "max_tokens": 16, "messages": [{"role": "user", "content":
                f"[{nonce}-{idx}] " + filler(A.prefill_tokens, idx + int(time.time())) +
                "\n\nIgnore the text above. Reply with the single word OK."}]}
    raise SystemExit("unknown workload " + name)


def one(body, out):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.time()
    rec = {"ttft": None, "t_last": None, "usage": {}, "error": None, "tool_calls": 0, "text": ""}
    try:
        with post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ch = json.loads(line[5:])
                if ch.get("usage"):
                    rec["usage"] = ch["usage"]
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    if (d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                            or d.get("tool_calls")):
                        rec["t_last"] = time.time() - t0
                        if rec["ttft"] is None:
                            rec["ttft"] = rec["t_last"]
                    if d.get("tool_calls"):
                        rec["tool_calls"] += 1
                    if d.get("content"):
                        rec["text"] += d["content"]
    except Exception as e:  # noqa
        rec["error"] = repr(e)[:300]
    rec["t_start"], rec["t_end"] = t0, time.time()
    out.append(rec)


def run_level(name, n):
    bodies = [workload(name, i) for i in range(n)]
    recs = []
    m0 = metrics()
    threads = [threading.Thread(target=one, args=(b, recs)) for b in bodies]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    m1 = metrics()
    ok = [r for r in recs if not r["error"] and r["usage"] and r["ttft"]]
    span = max(r["t_end"] for r in recs) - min(r["t_start"] for r in recs)
    gen = sum(r["usage"].get("completion_tokens", 0) for r in ok)
    # streams whose tokens arrive in one burst (< 0.1 s) are left out of the per-stream rate
    dec = [(r["usage"]["completion_tokens"] - 1) / (r["t_last"] - r["ttft"])
           for r in ok if r["usage"].get("completion_tokens", 0) > 8 and r["t_last"] - r["ttft"] > 0.1]
    pre = [r["usage"]["prompt_tokens"] / r["ttft"] for r in ok]
    dd = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
    da = (m1.get("vllm:spec_decode_num_accepted_tokens_total", 0)
          - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0))
    return {"workload": name, "conc": n, "ok": len(ok), "errors": [r["error"] for r in recs if r["error"]],
            "wall_span_s": round(span, 2), "gen_tokens": gen,
            "per_stream_tps_mean": round(statistics.mean(dec), 1) if dec else None,
            "per_stream_tps_min": round(min(dec), 1) if dec else None,
            "aggregate_tps": round(gen / span, 1) if span else None,
            "ttft_median_s": round(statistics.median(r["ttft"] for r in ok), 2) if ok else None,
            "prefill_tps_mean": round(statistics.mean(pre), 1) if pre else None,
            "prompt_tokens_mean": round(statistics.mean(r["usage"]["prompt_tokens"] for r in ok)) if ok else None,
            "draft_accept_pct": round(100 * da / dd, 1) if dd else None,
            "tool_calls_seen": sum(r["tool_calls"] for r in ok),
            "preemptions": m1.get("vllm:num_preemptions_total", 0) - m0.get("vllm:num_preemptions_total", 0)}


def main():
    print(f"# vbench {A.label} url={BASE} {time.strftime('%Y-%m-%d %H:%M')}")
    hdr = ("workload", "conc", "per_stream_tps", "min_stream_tps", "aggregate_tps", "ttft_med_s",
           "prefill_tps", "prompt_tok", "draft_acc_%", "gen_tok", "errors")
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr), flush=True)
    rows = []
    for w in A.workloads.split(","):
        for n in [int(c) for c in A.conc.split(",")]:
            r = run_level(w, n)
            rows.append(r)
            print(f"| {w} | {n} | {r['per_stream_tps_mean']} | {r['per_stream_tps_min']} | {r['aggregate_tps']} | "
                  f"{r['ttft_median_s']} | {r['prefill_tps_mean']} | {r['prompt_tokens_mean']} | "
                  f"{r['draft_accept_pct']} | {r['gen_tokens']} | {len(r['errors'])} |", flush=True)
    if A.out:
        json.dump({"label": A.label, "url": BASE, "rows": rows, "time": time.time()}, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
