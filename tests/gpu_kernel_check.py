# SPDX-License-Identifier: Apache-2.0
"""GPU check of the glimmer_q4 kernels (run on ONE GPU, ~1 GB VRAM).

  1. A16 production path is bit-exact on the GPU: gemm_a16(identity rows)
     returns W_ref columns exactly, for the small-M and large-M tile configs
     (in-kernel dequant + cvt.rn.bf16 rounding, compared with Meta's CPU
     reference dequant).
  2. act_quant on the GPU == Meta's formula on the CPU, bit for bit.
  3. A8 GEMM on the GPU == fp64 reference of the decomposition (to bf16
     output rounding).
  4. Microbenchmark of A16 / A8 vs a cuBLAS bf16 matmul on the dequantized
     weights, for the TP2 shard shapes, M = 1..8192.
Prints one JSON summary line at the end ("GPU_KERNELS_OK" / "GPU_KERNELS_BAD").
"""
import json
import os
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, "/overlay")
from glimmer_q4 import kernels as K  # noqa: E402

D = "/models/VLLM-glimmerq4"
WM = json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"]
SMOKE = os.environ.get("SMOKE") == "1"   # CPU/interpreter dry run of this script's plumbing only
dev = torch.device("cpu" if SMOKE else "cuda:0")


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


torch.manual_seed(0)
res = {"exact": {}, "act_quant_exact": None, "a8_rel": {}, "bench": []}


def trip(name, rows=None):
    out = []
    for s in (".weight_packed", ".weight_scale", ".weight_offset"):
        with safe_open(f"{D}/{WM[name + s]}", "pt") as f:
            sl = f.get_slice(name + s)
            out.append(sl[rows[0]:rows[1]] if rows else sl[:])
    return out


ok = True
cases = [("model.language_model.layers.0.self_attn.q_proj", (0, 2048)),
         ("model.language_model.layers.51.mlp.down_proj", (0, 1024)),
         ("lm_head", (101024 - 512, 101024 + 512)),
         ("model.language_model.layers.3.self_attn.o_proj", (0, 2048))]
if SMOKE:
    cases = [(cases[0][0], (0, 64))]
for name, rows in cases:
    p, s, o = trip(name, rows)
    wref = K.ref_dequant(p, s, o)                      # CPU, Meta's formula
    qw, ws, wo = (t.to(dev) for t in K.repack(p.to(dev), s.to(dev), o.to(dev)))
    Kd = p.shape[1] * 2
    mism = 0
    for M in ((16,) if SMOKE else (16, 64, Kd)):       # small, mid and large configs
        cols = torch.arange(min(M, Kd), device=dev)
        eye = torch.zeros((len(cols), Kd), dtype=torch.bfloat16, device=dev)
        eye[torch.arange(len(cols)), cols] = 1
        y = K.gemm_a16(eye, qw, ws, wo)                 # [M, N] = W_ref[:, cols]^T
        ref = wref[:, cols.cpu()].t().contiguous()
        mism += (y.cpu().view(torch.int16) != ref.view(torch.int16)).sum().item()
    res["exact"][name] = mism
    ok &= mism == 0

    x = (torch.randn(300, Kd) * 2).to(torch.bfloat16)
    xq_g, sa_g = K.act_quant(x.to(dev))
    xq_c, sa_c = K.ref_act_quant(x)
    aq = torch.equal(xq_g.cpu(), xq_c) and torch.equal(sa_g.cpu(), sa_c)
    res["act_quant_exact"] = aq if res["act_quant_exact"] is None else (res["act_quant_exact"] and aq)
    ok &= aq
    y8 = K.gemm_a8(xq_g, sa_g, qw, ws, wo).float().cpu().double()
    r8 = K.ref_a8_fp64(xq_c, sa_c, p, s, o)
    rel = ((y8 - r8).abs() / (r8.abs() + 1e-30)).masked_fill(r8.abs() < 1e-3 * r8.abs().max(), 0).max().item()
    res["a8_rel"][name] = rel
    ok &= rel < 5e-3                                    # bf16 RTNE output rounding <= 2^-8 (truncation would be 2^-7)
    print(name, "a16 mismatches", mism, "act_quant_exact", aq, "a8 max rel", f"{rel:.2e}", flush=True)
    del qw, ws, wo


WARM_ONLY = os.environ.get("WARM_ONLY") == "1"   # compile + correctness only, ~no GPU load


def bench(fn, iters=20):
    if WARM_ONLY:
        fn()
        sync()
        return float("nan")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters / 1e3


shapes = {"qkv": (2304, 6656), "out_gate": (2048, 6656), "o_proj": (6656, 2048),
          "gate_up": (19968, 6656), "down": (6656, 9984), "lm_head": (101024, 6656)}
if SMOKE:
    shapes = {"qkv": (64, 512)}
for lname, (N, Kd) in shapes.items():
    qw = torch.randint(0, 256, (N, Kd // 2), dtype=torch.uint8, device=dev)
    ws = (torch.rand(Kd // 256, N, device=dev) * 0.01).half()
    wo = (-torch.rand(Kd // 256, N, device=dev) * 10).half()
    wd = torch.randn(N, Kd, device=dev, dtype=torch.bfloat16)
    # every tile bucket x Triton int specialization (==1, %16==0, other), so one run
    # also pre-compiles what the server will launch (shared cache dir)
    Ms = (1, 7, 16, 24, 32, 40, 64, 100, 256, 2048, 8192) if lname != "lm_head" else (1, 7, 16, 64, 100, 256)
    for M in ((1, 7) if SMOKE else Ms):
        x = torch.randn(M, Kd, device=dev, dtype=torch.bfloat16)
        t16 = bench(lambda: K.gemm_a16(x, qw, ws, wo))
        t8 = bench(lambda: K.gemm_a8(*K.act_quant(x), qw, ws, wo))
        tcb = bench(lambda: torch.matmul(x, wd.t()))
        fl = 2 * M * N * Kd
        row = {"layer": lname, "M": M, "a16_us": round(t16 * 1e6, 1), "a8_us": round(t8 * 1e6, 1),
               "cublas_bf16_us": round(tcb * 1e6, 1), "a16_tflops": round(fl / t16 / 1e12, 1),
               "a8_tops": round(fl / t8 / 1e12, 1), "w_gbps_a16": round(N * Kd / 2 / t16 / 1e9, 1)}
        res["bench"].append(row)
        print(row, flush=True)
    del qw, ws, wo, wd

# warm the external-amax act_quant variant (row-parallel layers under TP)
for Kd in ((2048,) if SMOKE else (2048, 9984, 6656)):
    x = torch.randn(7 if SMOKE else 100, Kd, device=dev, dtype=torch.bfloat16)
    am = x.float().abs().amax(dim=1)
    q1, s1 = K.act_quant(x, am)
    q0, s0 = K.act_quant(x)
    res["act_quant_amax_matches"] = bool(torch.equal(q1, q0) and torch.equal(s1, s0))
    ok &= res["act_quant_amax_matches"]
sync()

# per-token time model for one full forward (52 layers) at M=8192, per GPU
by = {(r["layer"], r["M"]): r for r in res["bench"]}
for mode in (() if WARM_ONLY else ("a16_us", "a8_us", "cublas_bf16_us")):
    t = 52 * sum(by[(l, 8192)][mode] for l in ("qkv", "out_gate", "o_proj", "gate_up", "down"))
    res[f"linear_ms_per_8192_tokens_{mode[:-3]}"] = round(t / 1e3, 1)
    res[f"linear_only_prefill_tok_s_{mode[:-3]}"] = round(8192 / (t / 1e6))
res["ok"] = ok
print(json.dumps({k: v for k, v in res.items() if k != "bench"}))
print("GPU_KERNELS_OK" if ok else "GPU_KERNELS_BAD")
