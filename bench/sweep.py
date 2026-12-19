#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Concurrency sweep for Muse Glimmer 1.5 30B on vLLM: C1, C2, C4, C8, C16 (closed loop).

For each workload and level N, N workers send requests back to back for --seconds
(no new request starts after that; running ones finish). Every request carries a
unique tag at the start of the prompt, so no request reuses another's cached prefix.

  aggregate tok/s   = all completion tokens / (last request end - first request start)
  per-stream tok/s  = median over requests of completion tokens / (first to last token)
  TTFT              = time to the first reasoning, content or tool-call token
  draft acceptance  = accepted / drafted tokens from /metrics over the level

  python3 -I bench/sweep.py --url http://localhost:8021 --conc 1,2,4,8,16 --out results/sweep.json

--api completions renders each chat prompt to token ids with /tokenize first (outside the timing)
and sends them to /v1/completions: same tokens in and out, but it skips the chat endpoint's
per-request pre-processing, so it shows what the engine and GPUs do on their own.
Stdlib only.
"""
import argparse
import json
import random
import statistics
import string
import threading
import time
import urllib.error
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8021")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--conc", default="1,2,4,8,16")
P.add_argument("--workloads", default="code,prose,tool")
P.add_argument("--seconds", default="code=20,prose=25,tool=15")
P.add_argument("--api", default="chat", choices=["chat", "completions"])
P.add_argument("--out", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")
SECS = {k: float(v) for k, v in (x.split("=") for x in A.seconds.split(","))}

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                          "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
PROMPTS = {
    "code": ("Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
             "OrderedDict, plus 5 pytest tests. Code only.", {}),
    "prose": ("Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in "
              "about 350 words for a junior engineer.", {}),
    "tool": ("What's the weather in Atlanta right now, in fahrenheit?", {"tools": [WEATHER]}),
}


def metrics():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("vllm:"):
                    k, v = line.rsplit(" ", 1)
                    out[k.split("{")[0]] = out.get(k.split("{")[0], 0.0) + float(v)
    except Exception:
        pass
    return out


def one(workload, seed):
    text, extra = PROMPTS[workload]
    tag = "".join(random.choice(string.ascii_lowercase) for _ in range(8))
    msgs = [{"role": "user", "content": f"[req {tag}] {text}"}]
    body = {"model": A.model, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": seed,
            "max_tokens": 2048, "stream": True, "stream_options": {"include_usage": True}}
    path = "/v1/chat/completions"
    if A.api == "completions":
        tk = {"model": A.model, "messages": msgs, "add_generation_prompt": True,
              "chat_template_kwargs": {"reasoning_effort": "low"}, **extra}
        with urllib.request.urlopen(urllib.request.Request(BASE + "/tokenize", data=json.dumps(tk).encode(),
                                    headers={"Content-Type": "application/json"}), timeout=60) as r:
            body["prompt"] = json.loads(r.read())["tokens"]
        path = "/v1/completions"
    else:
        body.update(reasoning_effort="low", messages=msgs, **extra)
    rec = {"ttft": None, "t_last": None, "usage": {}, "error": None, "tool_calls": 0}
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ch = json.loads(line[5:])
                if ch.get("usage"):
                    rec["usage"] = ch["usage"]
                for c in ch.get("choices", []):
                    d = c.get("delta") or {"content": c.get("text")}
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                        now = time.time() - t0
                        rec["ttft"] = rec["ttft"] or now
                        rec["t_last"] = now
                        rec["tool_calls"] += 1 if d.get("tool_calls") else 0
    except urllib.error.HTTPError as e:
        rec["error"] = f"HTTP {e.code}"
    except Exception as e:  # noqa
        rec["error"] = repr(e)[:200]
    rec["t_start"], rec["t_end"] = t0, time.time()
    return rec


def level(workload, n):
    recs, lock = [], threading.Lock()
    stop_at = time.time() + SECS[workload]

    def worker(w):
        i = 0
        while time.time() < stop_at:
            r = one(workload, 1000 * w + i)
            with lock:
                recs.append(r)
            i += 1

    m0 = metrics()
    ths = [threading.Thread(target=worker, args=(w,)) for w in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    m1 = metrics()
    ok = [r for r in recs if not r["error"] and r["usage"] and r["ttft"]]
    span = max(r["t_end"] for r in recs) - min(r["t_start"] for r in recs)
    gen = sum(r["usage"].get("completion_tokens", 0) for r in ok)
    per = [(r["usage"]["completion_tokens"] - 1) / (r["t_last"] - r["ttft"]) for r in ok
           if r["usage"].get("completion_tokens", 0) > 8 and r["t_last"] - r["ttft"] > 0.1]
    d = lambda k: m1.get(k, 0) - m0.get(k, 0)
    dd, da = d("vllm:spec_decode_num_draft_tokens_total"), d("vllm:spec_decode_num_accepted_tokens_total")
    ttfts = sorted(r["ttft"] for r in ok)
    return {"workload": workload, "conc": n, "requests": len(recs), "ok": len(ok),
            "errors": [r["error"] for r in recs if r["error"]], "span_s": round(span, 2), "gen_tokens": gen,
            "aggregate_tps": round(gen / span, 1) if span else None,
            "per_stream_tps_median": round(statistics.median(per), 1) if per else None,
            "per_stream_tps_min": round(min(per), 1) if per else None,
            "per_stream_samples": len(per),
            "ttft_median_s": round(statistics.median(ttfts), 2) if ttfts else None,
            "ttft_p90_s": round(ttfts[min(len(ttfts) - 1, int(0.9 * len(ttfts)))], 2) if ttfts else None,
            "completion_tokens_median": statistics.median(r["usage"]["completion_tokens"] for r in ok) if ok else None,
            "draft_accept_pct": round(100 * da / dd, 1) if dd else None,
            "server_gen_tokens": round(d("vllm:generation_tokens_total")),
            "other_traffic_gen_tokens": max(0, round(d("vllm:generation_tokens_total") - gen)),
            "preemptions": d("vllm:num_preemptions_total"),
            "tool_calls_seen": sum(1 for r in ok if r["tool_calls"])}


def main():
    print(f"# sweep url={BASE} api={A.api} {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    hdr = ("workload", "conc", "reqs", "aggregate_tps", "per_stream_med", "per_stream_min", "ttft_med_s",
           "ttft_p90_s", "draft_acc_%", "errors", "other_traffic_tok")
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr), flush=True)
    rows = []
    for w in A.workloads.split(","):
        for n in [int(c) for c in A.conc.split(",")]:
            r = level(w, n)
            rows.append(r)
            print(f"| {w} | {n} | {r['requests']} | {r['aggregate_tps']} | {r['per_stream_tps_median']} | "
                  f"{r['per_stream_tps_min']} | {r['ttft_median_s']} | {r['ttft_p90_s']} | {r['draft_accept_pct']} | "
                  f"{len(r['errors'])} | {r['other_traffic_gen_tokens']} |", flush=True)
            time.sleep(2)
    if A.out:
        with open(A.out, "w") as f:
            json.dump({"url": BASE, "api": A.api, "time": time.time(), "seconds": SECS, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
