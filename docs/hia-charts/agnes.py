#!/usr/bin/env python3
# Chart of Agnes-3.1-Flash in QEngine, light and dark. All values are measured on the server.
# Usage: python3 agnes.py   -> agnes-{light,dark}.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
MODES = {
    "light": dict(bg="#ffffff", text="#1f2328", muted="#59636e", grid="#d8dee4", on="#e8622a", rng="#f4b295"),
    "dark": dict(bg="#0d1117", text="#f0f6fc", muted="#9198a1", grid="#2a313a", on="#f47b45", rng="#8f4a2b"),
}
GEN = [("JSON", 532, 532), ("Code (Rust)", 491, 532), ("English prose", 279, 354)]  # low and high of several texts
for mode, c in MODES.items():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": c["text"]})
    fig = plt.figure(figsize=(9.6, 4.5), facecolor=c["bg"])
    t = lambda x, y, s, size, col="text", w="normal", **k: fig.text(x, y, s, fontsize=size, color=c[col], fontweight=w, va="baseline", **k)
    t(0.02, 0.915, "Agnes-3.1-Flash on two RTX 3090s", 15, w="bold")
    t(0.02, 0.855, "QEngine (branch hia-qengine-plus), one conversation, 4-bit experts", 9.5, "muted")
    t(0.02, 0.69, "Reading the prompt", 11, w="bold")
    t(0.02, 0.50, "13,000", 40, "on", "bold")
    t(0.02, 0.42, "tokens per second", 11)
    t(0.02, 0.33, "114k tokens in 8.6 s", 9.5, "muted")
    t(0.385, 0.69, "Generation, tokens per second", 11, w="bold")
    a = fig.add_axes([0.505, 0.235, 0.475, 0.42], facecolor=c["bg"])
    for i, (name, lo, hi) in enumerate(GEN):
        if hi > lo: a.barh(i, hi, height=0.52, color=c["rng"])
        a.barh(i, lo, height=0.52, color=c["on"])
        a.text(hi + 10, i, f"{lo}" if hi == lo else f"{lo}\u2013{hi}", va="center", ha="left", fontsize=14, fontweight="bold")
        a.text(-12, i, name, va="center", ha="right", fontsize=10)
    a.set_xlim(0, 680); a.set_ylim(len(GEN) - 0.5, -0.5); a.set_yticks([]); a.set_xticks([0, 200, 400])
    a.tick_params(length=0, colors=c["muted"], labelsize=8); a.set_axisbelow(True); a.grid(axis="x", color=c["grid"], lw=0.7)
    for s in a.spines.values(): s.set_visible(False)
    t(0.02, 0.085, "Measured on the server. Prompt: --max-ctx 131072, first long conversation (10,700 for the next one); includes a reply of 76 tokens.", 8, "muted")
    t(0.02, 0.035, "Generation: --max-ctx 65536, DFlash2 drafts, up to 500 tokens without sampling and thinking; prose: three texts.", 8, "muted")
    fig.savefig(f"agnes-{mode}.png", dpi=170, facecolor=c["bg"]); plt.close(fig)
