#!/usr/bin/env python3
"""Uncalibrated 4- or 6-bit routed experts (g128) of a BF16 checkpoint with fused experts (gate_up_proj [NE, 2I, H],
down_proj [NE, H, I]), as the experts_L<l>.safetensors files that convert_flash_next.py --experts-gptq links.

  python tools/experts_rtn.py --src BF16_DIR --out DIR [--format kf|int4|int6] [--workers N]

kf (default) has the same size as INT4 and a smaller error: 16 levels placed for normally distributed weights. Round to
nearest with the clip search of qformats/rtn.py, fp16 scales; numpy only. Calibrated files of the same names and shapes
give better replies.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qformats import families, rtn, spec, st as qst  # noqa: E402


def quantize(w, fmt):
    """fp32 [N, K] -> ({suffix: (array, dtype)}, the dequantized weight)"""
    if fmt == "kf":
        q, s = rtn.lut4(w, spec.kf_levels())
        return {"weight_packed": (q, "I32"), "weight_scale": (s, "F16")}, spec.lut4_g128(q, s, spec.kf_tag())
    if fmt == "int6":
        q, hi, s = rtn.int6(w)
        return {"weight_packed": (q, "I32"), "weight_hi": (hi, "I32"), "weight_scale": (s, "F16")}, spec.int6_g128(q, hi, s)
    q, s = rtn.int4(w, "F16")
    return {"weight_packed": (q, "I32"), "weight_scale": (s, "F16")}, spec.int4_g128(q, s, "F16")


def layer(job):
    L, src, out, pre, fmt = job
    t0 = time.time()
    S = qst.Source(src)
    res, err = {}, []
    for nm in ("gate_up_proj", "down_proj"):
        b = f"{pre}layers.{L}.mlp.experts.{nm}"
        w = S.get(b)  # bf16 bits
        parts, e2, n2 = [], 0.0, 0.0
        for e in range(w.shape[0]):
            x = qst.bf16_to_f32(w[e])
            q, d = quantize(x, fmt)
            parts.append(q)
            e2 += float(((d - x) ** 2).sum(dtype=np.float64))
            n2 += float((x ** 2).sum(dtype=np.float64))
        for k, (_, dt) in parts[0].items():
            res[f"{b}.{k}"] = (np.stack([p[k][0] for p in parts]), dt)
        err.append((e2 / n2) ** 0.5)
    if fmt == "kf":
        res[f"{pre}layers.{L}.mlp.experts.kf_levels"] = (spec.kf_tag(), "F16")
    S.close()
    f = os.path.join(out, f"experts_L{L:02d}.safetensors")
    qst.save_file(res, f + ".tmp")
    os.replace(f + ".tmp", f)
    return L, err, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=("kf", "int4", "int6"), default="kf")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    fam = families.flash_family(a.src)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "experts.json"), "w") as f:  # (convert_flash_next.py describes the checkpoint with it)
        json.dump({"format": a.format, "calibrated": False}, f)
    jobs = [(L, a.src, a.out, fam.P, a.format) for L in range(fam.LAYERS)
            if not os.path.exists(os.path.join(a.out, f"experts_L{L:02d}.safetensors"))]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        for L, err, dt in ex.map(layer, jobs):
            print(f"layer {L:2d} {dt:6.1f} s, relative error gate / up {err[0]:.4f}, down {err[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
