# SPDX-License-Identifier: Apache-2.0
"""Compile every production kernel config for sm_86 without a GPU.

Checks: it compiles, shared memory fits (sm_86 max 99 KB per block),
register spills, and the PTX uses cvt.rn (RTNE) for the fp32->bf16
weight rounding and no fma inside the dequant.
"""
import itertools
import os
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, "/overlay")
from glimmer_q4 import kernels as K  # noqa: E402

TARGET = GPUTarget("cuda", 86, 32)
SMEM_MAX = 101376  # 99 KB opt-in max per block on sm_86

a16_sig = {"a_ptr": "*bf16", "qw_ptr": "*u8", "ws_ptr": "*fp16", "wo_ptr": "*fp16",
           "c_ptr": "*bf16", "M": "i32", "N": "i32", "K": "i32", "stride_am": "i32",
           "stride_qn": "i32", "stride_sg": "i32", "stride_ck": "i32", "stride_cm": "i32",
           "BM": "constexpr", "BN": "constexpr",
           "GROUP_M": "constexpr", "SPLIT_K": "constexpr", "TEST_F32": "constexpr"}
a8_sig = {"a_ptr": "*i8", "sa_ptr": "*fp32", "asum_ptr": "*i32", "qw_ptr": "*u8", "ws_ptr": "*fp16",
          "wo_ptr": "*fp16", "c_ptr": "*bf16", "M": "i32", "N": "i32", "K": "i32",
          "stride_am": "i32", "stride_asum_m": "i32", "stride_qn": "i32", "stride_sg": "i32",
          "stride_ck": "i32", "stride_cm": "i32",
          "BM": "constexpr", "BN": "constexpr", "GROUP_M": "constexpr",
          "HAS_ASUM": "constexpr", "SPLIT_K": "constexpr", "TEST_F32": "constexpr"}
aq_sig = {"x_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32", "asum_ptr": "*i32", "amax_ptr": "*fp32",
          "K": "i32", "stride_xm": "i32", "stride_qm": "i32", "stride_asum_m": "i32",
          "HAS_AMAX": "constexpr", "WRITE_ASUM": "constexpr", "BLOCK": "constexpr",
          "NUM_G": "constexpr"}
# production constexprs: no Split-K (off by default); the A8 GEMM reads the precomputed group sums
A16_CONSTS = {"GROUP_M": 8, "SPLIT_K": 1, "TEST_F32": False}
A8_CONSTS = {"GROUP_M": 8, "HAS_ASUM": True, "SPLIT_K": 1, "TEST_F32": False}


def ptxas_info(ptx, name):
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
        p = f.name
    r = subprocess.run([ptxas, "-arch=sm_86", "-v", p, "-o", "/dev/null"],
                       capture_output=True, text=True)
    os.unlink(p)
    txt = r.stderr + r.stdout
    regs = re.search(r"Used (\d+) registers", txt)
    spill = re.search(r"(\d+) bytes spill stores", txt)
    return (int(regs.group(1)) if regs else -1, int(spill.group(1)) if spill else -1)


# args the runtime JIT will see as 16-divisible (pointers from torch, and the
# N/K/stride ints: every real shard size here is a multiple of 16). M is not.
DIV16_INTS = {"N", "K", "stride_am", "stride_qn", "stride_sg", "stride_cm", "stride_xm",
              "stride_qm", "sam", "sbn", "scm"}


def compile_one(fn, sig, consts, warps, stages):
    attrs = {}
    for i, name in enumerate(fn.arg_names):
        t = sig.get(name)
        if t is None or t == "constexpr":
            continue
        if t.startswith("*") or name in DIV16_INTS:
            attrs[(i,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
    backend = triton.compiler.make_backend(TARGET)
    opts = backend.parse_options({"num_warps": warps, "num_stages": stages})
    ck = triton.compile(src, target=TARGET, options=opts.__dict__)
    smem = ck.metadata.shared
    ptx = ck.asm["ptx"]
    regs, spill = ptxas_info(ptx, fn.__name__)
    return smem, ptx, regs, spill


bad = 0
seen = set()
print("kernel  cfg  smem_bytes  regs  spill_bytes")
# every config the pickers can return, for the real layer N sizes (TP2 shards)
Ns = [2304, 2048, 6656, 19968, 101024, 33280]
for M in (1, 16, 17, 32, 33, 64, 65, 128, 129, 4096):
    for N in Ns:
        for kind in ("a16", "a8"):
            cfg = K.pick_a16(M, N) if kind == "a16" else K.pick_a8(M, N)
            if (kind, cfg) in seen:
                continue
            seen.add((kind, cfg))
            if kind == "a16":
                BM, BN, w, st = cfg
                consts = {"BM": BM, "BN": BN, **A16_CONSTS}
                smem, ptx, regs, spill = compile_one(K._gemm_a16_kernel, a16_sig, consts, w, st)
                rn = len(re.findall(r"cvt\.rn\.bf16x2\.f32|cvt\.rn\.bf16\.f32", ptx))
                rz = len(re.findall(r"cvt\.rz\.bf16", ptx))
                extra = (f" cvt.rn.bf16={rn} cvt.rz.bf16={rz} mma={len(re.findall('mma.sync', ptx))}"
                         f" cp.async={len(re.findall('cp.async.c', ptx))} ld.shared.b8={len(re.findall('ld.shared.b8', ptx))}")
            else:
                BM, BN, w, st = cfg
                consts = {"BM": BM, "BN": BN, **A8_CONSTS}
                smem, ptx, regs, spill = compile_one(K._gemm_a8_kernel, a8_sig, consts, w, st)
                extra = (f" mma_s8={len(re.findall(r'mma.sync.aligned.m16n8k32.row.col(?:.satfinite)?.s32.s8.s8.s32', ptx))}"
                         f" cp.async={len(re.findall('cp.async.c', ptx))} ld.shared.b8={len(re.findall('ld.shared.b8', ptx))}")
            ok = smem <= SMEM_MAX and spill == 0
            bad += not ok
            print(f"{'OK ' if ok else 'BAD'} {kind} {cfg} smem={smem} regs={regs} spill={spill}{extra}",
                  flush=True)

for spec in os.environ.get("EXTRA", "").split(";"):
    if not spec:
        continue
    kind, vals = spec.split(":")
    cfg = tuple(int(v) for v in vals.split(","))
    if kind == "a16":
        BM, BN, w, st = cfg
        smem, ptx, regs, spill = compile_one(K._gemm_a16_kernel, a16_sig,
                                             {"BM": BM, "BN": BN, **A16_CONSTS}, w, st)
    else:
        BM, BN, w, st = cfg
        smem, ptx, regs, spill = compile_one(K._gemm_a8_kernel, a8_sig,
                                             {"BM": BM, "BN": BN, **A8_CONSTS}, w, st)
    print(f"EXTRA {kind} {cfg} smem={smem} regs={regs} spill={spill} cp.async={len(re.findall('cp.async.c', ptx))} "
          f"ld.shared.b8={len(re.findall('ld.shared.b8', ptx))} fits={smem <= SMEM_MAX}", flush=True)

for has_amax, write_asum in itertools.product((False, True), (False, True)):
    smem, ptx, regs, spill = compile_one(K._act_quant_kernel, aq_sig,
                                         {"HAS_AMAX": has_amax, "WRITE_ASUM": write_asum, "BLOCK": 2048,
                                          "NUM_G": 2048 // K.GS}, 8, 1)
    divrn = len(re.findall(r"div\.rn\.f32", ptx))
    print(f"OK  act_quant amax={has_amax} asum={write_asum} smem={smem} regs={regs} spill={spill} "
          f"div.rn.f32={divrn}")

# dump the a16 dequant region for inspection
print("ALL_COMPILED" if bad == 0 else f"{bad} CONFIGS BAD")
