# SPDX-License-Identifier: Apache-2.0
"""CPU proof for the glimmer_q4 Triton kernels (TRITON_INTERPRET=1).

Runs the real kernel code in Triton's interpreter on real checkpoint tensors
(row slices) and checks:
  1. repack is a lossless bit permutation (round trip == checkpoint bytes)
  2. in-kernel dequant == Meta's reference dequant, bit for bit
  3. A16 GEMM == fp32 matmul of X and W_ref (only fp32 summation order differs)
  4. INT8 activation quant == Meta's formula, bit for bit
  5. A8 GEMM == fp64 reference of the decomposition
"""
import os
import sys
import json
import time

os.environ.setdefault("TRITON_INTERPRET", "1")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

sys.path.insert(0, "/overlay")
from glimmer_q4 import kernels as K  # noqa: E402

ROOT = "/models"
torch.manual_seed(0)


def tensor_index(d):
    idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"] \
        if os.path.exists(f"{d}/model.safetensors.index.json") else None
    return idx


def load_rows(d, name, rows):
    idx = tensor_index(d)
    fn = idx[name + ".weight_packed"] if idx else "model.safetensors"
    with safe_open(f"{d}/{fn}", "pt") as f:
        out = []
        for suf in ("weight_packed", "weight_scale", "weight_offset"):
            sl = f.get_slice(f"{name}.{suf}")
            out.append(sl[rows[0]:rows[1]])
    return out


CASES = [
    ("INT4", "model.language_model.layers.0.self_attn.q_proj", (0, 64)),
    ("INT4", "model.language_model.layers.0.self_attn.k_proj", (64, 128)),
    ("INT4", "model.language_model.layers.0.self_attn.v_proj", (0, 64)),
    ("INT4", "model.language_model.layers.3.self_attn.gate_proj", (1000, 1064)),
    ("INT4", "model.language_model.layers.3.self_attn.o_proj", (0, 64)),
    ("INT4", "model.language_model.layers.25.mlp.gate_proj", (5000, 5064)),
    ("INT4", "model.language_model.layers.25.mlp.up_proj", (19904, 19968)),
    ("INT4", "model.language_model.layers.51.mlp.down_proj", (0, 64)),
    ("INT4", "model.language_model.layers.51.self_attn.q_proj", (4032, 4096)),
    ("INT4", "model.language_model.embed_tokens", (201800, 201864)),
    ("INT4", "lm_head", (200000, 200064)),
    ("INT4-assistant", "fc", (0, 64)),
    ("INT4-assistant", "layers.4.mlp.down_proj", (6592, 6656)),
    ("INT4-assistant", "layers.2.self_attn.k_proj", (0, 64)),
]

M = int(os.environ.get("TEST_M", "24"))
allok = True
t0 = time.time()
for sub, name, rows in CASES:
    p, s, o = load_rows(f"{ROOT}/{sub}", name, rows)
    N, Kh = p.shape
    Kdim = 2 * Kh
    # 1. repack round trip
    qw, ws, wo = K.repack(p, s, o)
    p2, s2, o2 = K.unrepack(qw, ws, wo)
    rt = torch.equal(p2, p) and torch.equal(s2, s) and torch.equal(o2, o)
    # 2. in-kernel dequant vs reference
    wref = K.ref_dequant(p, s, o)
    wk32 = K.dequant_tile_check(qw, ws, wo, BN=32)
    # fp32 values before rounding must equal torch's fp32 (q + off) * s ...
    codes = torch.stack([p & 0x0F, p >> 4], -1).reshape(N, Kdim)
    w32 = ((codes.float().view(N, -1, 256) + o.float()[..., None]) * s.float()[..., None]).view(N, Kdim)
    f32_mism = (wk32.view(torch.int32) != w32.view(torch.int32)).sum().item()
    # ... and RTNE of them (what cvt.rn.bf16.f32 does) must equal Meta's W_ref
    wk = wk32.to(torch.bfloat16)
    deq_mism = (wk.view(torch.int16) != wref.view(torch.int16)).sum().item() + f32_mism
    # the integer RTNE used by the fp32 test GEMM must equal torch RTNE too
    b = w32.view(torch.int32).to(torch.int64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).to(torch.int64)
    b = torch.where(b >= 2**31, b - 2**32, b).to(torch.int32)
    rtne_emul_ok = torch.equal(b.view(torch.float32), wref.float())
    # 3. A16 GEMM (fp32 test mode: same indexing and dequant, fp32 operands)
    x = (torch.randn(M, Kdim) * 0.5).to(torch.bfloat16)
    y16 = K.gemm_a16(x.float(), qw, ws, wo, _test_f32=True)
    yref = (x.double() @ wref.double().t())
    rel16 = ((y16.double() - yref).abs().max() / yref.abs().max()).item()
    # 4. act quant
    xq, sa = K.act_quant(x)
    rq, rs = K.ref_act_quant(x)
    aq_ok = torch.equal(xq, rq) and torch.equal(sa, rs)
    # 5. A8 GEMM
    y8 = K.gemm_a8(xq, sa, qw, ws, wo, _test_f32=True)
    y8ref = K.ref_a8_fp64(xq, sa, p, s, o)
    rel8 = ((y8.double() - y8ref).abs().max() / y8ref.abs().max()).item()
    # info: A8 vs exact-weight bf16-activation result
    rel8v16 = ((y8.double() - yref).abs().max() / yref.abs().max()).item()
    ok = rt and deq_mism == 0 and rtne_emul_ok and rel16 < 1e-5 and aq_ok and rel8 < 1e-5
    allok &= ok
    print(f"{'OK ' if ok else 'BAD'} {sub}:{name}[{rows[0]}:{rows[1]}] N={N} K={Kdim} "
          f"roundtrip={rt} dequant_mismatch={deq_mism}/{wref.numel()} rtne_emul={rtne_emul_ok} "
          f"a16_rel={rel16:.2e} actq_exact={aq_ok} a8_rel={rel8:.2e} "
          f"a8_vs_a16={rel8v16:.2e}", flush=True)

# global-amax path (row-parallel TP shards share one amax)
x = (torch.randn(5, 512) * 3).to(torch.bfloat16)
amax = x.float().abs().amax(-1) * 1.7
q1, s1 = K.act_quant(x, amax)
q2, s2 = K.ref_act_quant(x, amax)
print("act_quant with external amax exact:", torch.equal(q1, q2) and torch.equal(s1, s2))
# edge: zero row and tiny values -> scale floor 2^-24
x = torch.zeros(3, 256, dtype=torch.bfloat16)
x[1, 7] = 1e-9
x[2, :] = 65504
q1, s1 = K.act_quant(x)
q2, s2 = K.ref_act_quant(x)
print("act_quant edge rows exact:", torch.equal(q1, q2) and torch.equal(s1, s2), s1.tolist())
print("ALL_OK" if allok else "SOME_FAILED", f"{time.time()-t0:.1f}s")
