#!/usr/bin/env python3
# Charts of the README, light and dark. All values are measured; their sources are the tables of the paper.
# Usage: python3 charts.py   -> speed-{light,dark}.png, vram-{light,dark}.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = {
    "light": dict(bg="#ffffff", text="#1f2328", muted="#59636e", grid="#d8dee4", full="#9aa4ae", hia="#e8622a"),
    "dark": dict(bg="#0d1117", text="#f0f6fc", muted="#9198a1", grid="#2a313a", full="#6e7781", hia="#f47b45"),
}
# engine, what was run, generation (full, HIA, unit, higher is better?), prompt (the same)
SPEED = [
    ("llama.cpp, 2x RTX 3090", "Qwen2.5-7B, 512k tokens", (25.4, 70.2, "tok/s", True), (630, 1509, "tok/s", True)),
    ("llama.cpp, Radeon 8060S", "Qwen2.5-7B, 131k tokens", (14.8, 27.3, "tok/s", True), (366, 221, "s", False)),
    ("QEngine, 2x RTX 3090", "Inkling-2-Mini, 520k tokens", (59.15, 149.9, "tok/s", True), (123.6, 65.0, "s", False)),
    ("vLLM, 2x RTX 3090", "Muse-Glimmer-1.5-30B, 1,039k tokens", (67.8, 27.1, "ms/step", False), (800, 2218, "tok/s", True)),
    ("Gufo, Radeon 8060S", "Muse-Glimmer-1.5-30B, 241k tokens", (108.7, 85.3, "ms/step", False), (372, 559, "tok/s", True)),
]
# what was run, before (GB per GPU or None), after, names of both, note
VRAM = [
    ("llama.cpp: Qwen4-35B-A3B, 1,038k tokens, 2 GPUs", 18.2, 12.4, "generation 57.9 -> 90.2 tok/s"),
    ("llama.cpp: Qwen2.5-7B with HIA, 254k tokens, 1 GPU", 13.6, 8.0, "generation 66.6 -> 61.7 tok/s"),
    ("QEngine: Inkling-2-Mini, 4 x 125k tokens, 2 GPUs", 23.3, 19.7, "total 221 -> 275 tok/s"),
]
num = lambda v: f"{v:,.0f}" if v >= 200 else f"{v:.1f}"

def base(c, w, h, n):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": c["text"]})
    fig, ax = plt.subplots(1, n, figsize=(w, h), sharey=True, facecolor=c["bg"], squeeze=False)
    for a in ax[0]:
        a.set_facecolor(c["bg"]); a.tick_params(length=0, colors=c["muted"], labelsize=8); a.set_axisbelow(True); a.grid(axis="x", color=c["grid"], lw=0.7)
        for s in a.spines.values(): s.set_visible(False)
    return fig, ax[0]

for mode, c in MODES.items():
    fig, axes = base(c, 9.6, 4.3, 2)
    for a, k, title in zip(axes, (2, 3), ("Generation", "Reading the prompt")):
        for i, row in enumerate(SPEED):
            f, h, unit, up = row[k]; x = h / f if up else f / h
            a.barh(i, x, height=0.46, color=c["hia"])
            a.text(x + 0.05, i - 0.02, f"{x:.1f}x", va="center", ha="left", fontsize=11, fontweight="bold")
            a.text(x + 0.66, i, f"{num(f)} \u2192 {num(h)} {unit}", va="center", ha="left", fontsize=8, color=c["muted"])
        a.axvline(1, color=c["text"], lw=1.1, ls=(0, (3, 2)))
        a.set_xlim(0, 5.1); a.set_xticks([0, 1, 2, 3], ["0", "1x", "2x", "3x"]); a.set_title(title, loc="left", fontsize=11, fontweight="bold", color=c["text"], pad=16)
        a.text(1, -0.55, "full attention = 1x", ha="center", va="bottom", fontsize=7.5, color=c["muted"])
    axes[0].set_ylim(len(SPEED) - 0.55, -0.6); axes[0].set_yticks(range(len(SPEED)), [""] * len(SPEED))
    for i, row in enumerate(SPEED):
        axes[0].text(-0.08, i - 0.13, row[0], ha="right", va="center", fontsize=9, fontweight="bold"); axes[0].text(-0.08, i + 0.17, row[1], ha="right", va="center", fontsize=7.5, color=c["muted"])
    fig.subplots_adjust(left=0.245, right=0.995, top=0.87, bottom=0.07, wspace=0.05)
    fig.savefig(f"speed-{mode}.png", dpi=200, facecolor=c["bg"]); plt.close(fig)

    fig, (a,) = base(c, 9.6, 2.9, 1)
    for i, (name, b, h, note) in enumerate(VRAM):
        for y, v, col in ((i - 0.17, b, c["full"]), (i + 0.17, h, c["hia"])):
            a.barh(y, v, height=0.30, color=col); a.text(v + 0.25, y, f"{v:.1f} GB", va="center", ha="left", fontsize=9, fontweight="bold")
        a.text(-0.3, i - 0.13, name, ha="right", va="center", fontsize=8.5, fontweight="bold"); a.text(-0.3, i + 0.19, note.replace("->", "\u2192"), ha="right", va="center", fontsize=7.5, color=c["muted"])
    a.set_xlim(0, 27); a.set_ylim(len(VRAM) - 0.5, -0.6); a.set_yticks([]); a.set_xticks([0, 6, 12, 18, 24], ["0", "6", "12", "18", "24 GB"])
    keys = [plt.Rectangle((0, 0), 1, 1, color=c[k]) for k in ("full", "hia")]
    fig.legend(keys, ["whole KV cache in VRAM", "older cells moved to RAM"], loc="upper right", ncol=2, frameon=False, fontsize=8.5, labelcolor=c["text"], bbox_to_anchor=(0.995, 1.0), handlelength=1.0)
    fig.text(0.01, 0.955, "Peak VRAM per GPU", fontsize=11, fontweight="bold", va="center")
    fig.subplots_adjust(left=0.385, right=0.995, top=0.84, bottom=0.09)
    fig.savefig(f"vram-{mode}.png", dpi=200, facecolor=c["bg"]); plt.close(fig)
