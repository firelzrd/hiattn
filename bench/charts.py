#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the README charts from results/suite.json and results/sweep.json (matplotlib).

  python3 bench/charts.py --results results --out charts
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P = argparse.ArgumentParser()
P.add_argument("--results", default="results")
P.add_argument("--out", default="charts")
A = P.parse_args()
os.makedirs(A.out, exist_ok=True)

INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 15, "axes.titlelocation": "left", "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF,
})
FOOT = "Muse Glimmer 1.5 30B, vLLM + glimmer_q4 (INT4 weights, INT8 activations), DFlash-2 (15 draft tokens), 2x RTX 3090 (240 W, NVLink)"


def style(ax, grid_axis="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fmt(v):
    return f"{v:,.0f}"


# ---------------------------------------------------------------- (a) C1-C16 sweep (engine path)
titles = {"code": "Code (Python class + tests)", "prose": "Prose (350-word explanation)",
          "tool": "Tool call (one function call)"}


def sweep_chart(rows, works, title, sub, out, subtitle=""):
    fig, axes = plt.subplots(len(works), 1, figsize=(10, 3.9 * len(works) + 1.5), squeeze=False)
    for ax, w in zip(axes[:, 0], works):
        rs = sorted([r for r in rows if r["workload"] == w], key=lambda r: r["conc"])
        ymax = max(max(r["aggregate_tps"] or 0, r["per_stream_tps_median"] or 0) for r in rs) * 1.25
        x = list(range(len(rs)))
        agg = [r["aggregate_tps"] for r in rs]
        per = [r["per_stream_tps_median"] for r in rs]
        bw = 0.38
        b1 = ax.bar([i - bw / 2 - 0.01 for i in x], agg, bw, color=BLUE, label="Aggregate (all streams)")
        b2 = ax.bar([i + bw / 2 + 0.01 for i in x], per, bw, color=ORANGE, label="Per stream (median)")
        for bars, vals in ((b1, agg), (b2, per)):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt(v), ha="center", va="bottom",
                        fontsize=11.5, color=INK)
        ax.set_xticks(x, [f"C{r['conc']}" for r in rs], fontsize=13, color=INK)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("tokens / s")
        ax.set_title(titles[w], pad=10)
        style(ax)
    axes[0, 0].legend(loc="upper left", frameon=False, ncol=2, fontsize=12, bbox_to_anchor=(0, 1.0))
    fig.suptitle(title, x=0.02, ha="left", fontsize=19, fontweight="bold", y=0.995)
    if subtitle:
        fig.text(0.02, 0.955, subtitle, fontsize=12, color=INK2, va="top")
    fig.text(0.02, 0.006, sub + "\n" + FOOT, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94 if subtitle else 0.975))
    fig.savefig(os.path.join(A.out, out), dpi=150)
    plt.close(fig)


eng = json.load(open(os.path.join(A.results, "sweep_engine.json")))
sweep_chart(eng["rows"], [w for w in ("code", "prose") if any(r["workload"] == w for r in eng["rows"])],
            "Throughput by concurrent requests",
            "Completion tokens incl. reasoning. Closed loop, each stream sends requests back to back. Prompts sent as "
            "token ids (/v1/completions).", "concurrency_c1_c16.png",
            subtitle="Engine path: chat prompts sent as token ids. Chat endpoint: see the README.")

# ---------------------------------------------------------------- (a2) chat endpoint vs token ids, aggregate
chat = json.load(open(os.path.join(A.results, "sweep_chat.json")))
works = [w for w in ("code", "prose") if any(r["workload"] == w for r in eng["rows"])]
fig, axes = plt.subplots(1, len(works), figsize=(11, 4.9), squeeze=False, sharey=True)
ymax = max(r["aggregate_tps"] for r in eng["rows"] + chat["rows"]) * 1.2
for ax, w in zip(axes[0], works):
    ends = []
    for rows, color, lab in ((eng["rows"], BLUE, "Token ids, /v1/completions"),
                             (chat["rows"], ORANGE, "Chat, /v1/chat/completions")):
        rs = sorted([r for r in rows if r["workload"] == w], key=lambda r: r["conc"])
        x = list(range(len(rs)))
        v = [r["aggregate_tps"] for r in rs]
        ax.plot(x, v, color=color, linewidth=2.5, marker="o", markersize=8, label=lab,
                markeredgecolor=SURF, markeredgewidth=2)
        ends.append((v[0], v[-1]))
        ax.text(x[-1] + 0.12, v[-1], fmt(v[-1]), va="center", fontsize=12, color=INK)
    (a0, _), (b0, _) = ends
    gap = ymax * 0.06
    if abs(a0 - b0) < gap:  # keep the two C1 labels apart
        hi, lo = max(a0, b0), min(a0, b0)
        mid = (hi + lo) / 2
        pos = {hi: mid + gap / 2, lo: mid - gap / 2}
    else:
        pos = {a0: a0, b0: b0}
    for v0 in (a0, b0):
        ax.text(-0.12, pos[v0], fmt(v0), va="center", ha="right", fontsize=12, color=INK)
    ax.set_xticks(x, [f"C{r['conc']}" for r in rs], fontsize=13, color=INK)
    ax.set_xlim(-0.75, len(x) - 0.3)
    ax.set_ylim(0, ymax)
    ax.set_title(titles[w].split(" (")[0], pad=10)
    style(ax)
axes[0, 0].set_ylabel("aggregate tokens / s")
axes[0, 0].legend(loc="upper left", frameon=False, fontsize=11.5)
fig.suptitle("Same prompts, two endpoints: aggregate throughput", x=0.02, ha="left", fontsize=17, fontweight="bold")
fig.text(0.02, 0.01, "The chat endpoint spends about 1 s of API-server CPU per request before the first token, one "
         "request at a time (bench/ttft_probe.py).\n" + FOOT, fontsize=9.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(os.path.join(A.out, "chat_vs_token_ids.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- (b) per-category TTFT + throughput
suite = json.load(open(os.path.join(A.results, "suite.json")))
S = suite["summary"]
cats = [c for c in ("tool", "code", "math", "sql", "image", "json", "prose", "narrative") if c in S]
cats.sort(key=lambda c: S[c]["throughput_median_tps"])  # ascending: largest bar on top
label = {"tool": "Tool call", "code": "Code", "math": "Math", "sql": "SQL", "image": "Image (vision)",
         "json": "JSON", "prose": "Prose", "narrative": "Narrative"}
ylabels = [f"{label[c]}  {S[c]['pass']}/{S[c]['n']}" for c in cats]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 6.4), gridspec_kw={"width_ratios": [1.7, 1]}, sharey=True)
tps = [S[c]["throughput_median_tps"] for c in cats]
ttft = [S[c]["ttft_median_s"] for c in cats]
y = list(range(len(cats)))
a1.barh(y, tps, 0.62, color=BLUE)
for i, v in zip(y, tps):
    a1.text(v + max(tps) * 0.015, i, fmt(v), va="center", fontsize=12, color=INK)
a1.set_xlim(0, max(tps) * 1.17)
a1.set_yticks(y, ylabels, fontsize=13, color=INK)
a1.set_title("Throughput, tokens / s", pad=10)
a1.set_xlabel("median of the prompts in each category")
style(a1, "x")
a2.barh(y, ttft, 0.62, color=BLUE)
for i, v in zip(y, ttft):
    a2.text(v + max(ttft) * 0.03, i, f"{v:.2f} s", va="center", fontsize=12, color=INK)
a2.set_xlim(0, max(ttft) * 1.35)
a2.set_title("Time to first token", pad=10)
a2.set_xlabel("seconds, prompts of 170-920 tokens")
style(a2, "x")
fig.suptitle("Prompt suite, one request at a time", x=0.02, ha="left", fontsize=19, fontweight="bold")
fig.text(0.02, 0.008, "reasoning_effort low (one math prompt medium). Pass/fail next to each category. "
         "Throughput counts reasoning tokens.\n" + FOOT, fontsize=9.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig(os.path.join(A.out, "prompt_suite.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- (c) long-context TTFT
lc = [r for r in suite["rows"] if r["category"] == "long_ctx"]
if lc:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    names = []
    for r in lc:
        k = round(r["prompt_tokens"] / 1000)
        names.append(f"{k}K tokens\ncached prefix" if "cached" in r["name"] else f"{k}K tokens\nfresh")
    vals = [r["ttft_s"] for r in lc]
    x = list(range(len(lc)))
    bars = ax.bar(x, vals, 0.58, color=BLUE)
    for b, r in zip(bars, lc):
        txt = f"{r['ttft_s']:.1f} s"
        if "cached" not in r["name"]:
            txt += f"\n{fmt(r['prefill_tps'])} tok/s"
        ax.text(b.get_x() + b.get_width() / 2, r["ttft_s"] + max(vals) * 0.02, txt, ha="center", va="bottom",
                fontsize=12, color=INK)
    ax.set_xticks(x, names, fontsize=12.5, color=INK)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel("seconds to first token")
    style(ax)
    fig.suptitle("Long prompts: time to first token", x=0.02, ha="left", fontsize=19, fontweight="bold")
    fig.text(0.02, 0.01, "Needle question over filler text, unique tag first so nothing is cached. The follow-up "
             "asks a new question on the same 100K document.\n" + FOOT, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(A.out, "long_context_ttft.png"), dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------- (d) engine comparison, same box
cmp_path = os.path.join(A.results, "engine_compare.json")
if os.path.exists(cmp_path):
    E = json.load(open(cmp_path))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    metrics = E["metrics"]
    x = list(range(len(metrics)))
    bw = 0.36
    for off, key, color, lab in ((-bw / 2 - 0.01, "vllm", BLUE, E["labels"]["vllm"]),
                                 (bw / 2 + 0.01, "llamacpp", ORANGE, E["labels"]["llamacpp"])):
        vals = [m[key] for m in metrics]
        bars = ax.bar([i + off for i in x], vals, bw, color=color, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 25, fmt(v), ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(x, [m["name"] for m in metrics], fontsize=12.5, color=INK)
    ax.set_ylim(0, max(max(m["vllm"], m["llamacpp"]) for m in metrics) * 1.2)
    ax.set_ylabel("tokens / s")
    ax.legend(loc="upper right", frameon=False, fontsize=12)
    style(ax)
    fig.suptitle("Same box, same 2 GPUs: vLLM vs our llama.cpp recipe", x=0.02, ha="left", fontsize=17,
                 fontweight="bold")
    fig.text(0.02, 0.01, E["note"], fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(A.out, "engine_vllm_vs_llamacpp.png"), dpi=150)
    plt.close(fig)
print("charts written to", A.out)
