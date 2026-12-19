# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Meta's fractional_q4 format (Muse Glimmer 1.5).

Checkpoint layout (read as is, never re-quantized):
  weight_packed uint8 [N, K/2]  low nibble = even column
  weight_scale  fp16  [N, K/256]
  weight_offset fp16  [N, K/256]  fractional zero point
  W_ref = bf16( (q.f32 + offset.f32) * scale.f32 )   (Meta's reference)

Runtime layout (built once at load time, a pure bit permutation):
  qw uint8 [N, K/2], K-contiguous rows. Inside every 128-wide k chunk c,
  byte c*64 + j holds
      low nibble  = q[n, c*128 + j]
      high nibble = q[n, c*128 + 64 + j]          (j = 0..63)
  so each kernel step reads one 64-byte run per row and two contiguous
  64-wide activation slices. Two chunks make one 256-group.
  ws, wo fp16 [K/256, N]

Two GEMMs:
  A16 (W4A16): every weight is rebuilt inside the kernel with Meta's exact
      formula, in fp32, rounded once to bf16 (RTNE). The tensor-core operand
      is bit-identical to W_ref; accumulation is fp32.
  A8  (W4A8, the trained INT8-activation recipe): per-token int8 activations
      (Meta's formula), int8 x uint4 tensor-core dot per 256-group in int32
      (exact), then the group is scaled in fp32:
          y = sa * sum_g s_g * (sum_k a_k q_k + off_g * sum_k a_k)
      which is (q + off) * s on the fractional grid without the final bf16
      rounding of W_ref.
"""

import os

import torch
import triton
import triton.language as tl

GS = 256
CH = 64  # bytes per chunk row-run (128 k values)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


@triton.jit
def _deq_f32(nib, o, s):
    """nib: uint8 [BN, 64] in 0..15 (one row per output n), o/s: fp32 [BN]
    -> fp32 [BN, 64]. Same op order as Meta's reference: (q + offset) * scale
    in fp32 (an add then a multiply, so no FMA contraction is possible)."""
    qf = nib.to(tl.float32)
    return (qf + o[:, None]) * s[:, None]


@triton.jit
def _deq_bf16(nib, o, s):
    """... then one RTNE rounding to bf16 (PTX cvt.rn.bf16[x2].f32)."""
    return _deq_f32(nib, o, s).to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _round_bf16_in_f32(w):
    """Test-only: RTNE to bf16 done with integer ops, result kept in fp32.
    (Triton's CPU interpreter has no real bf16, so the CPU proof uses this.)"""
    b = w.to(tl.int32, bitcast=True)
    b = b + 0x7FFF + ((b >> 16) & 1)
    b = b & -65536
    return b.to(tl.float32, bitcast=True)


@triton.jit
def _i32_to_f32_exact(v):
    # exact for |v| < 2^22: bits(1.5 * 2^23) + v, reinterpret, subtract
    return (v + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0


# --------------------------------------------------------------------------
# W4A16 exact GEMM
# --------------------------------------------------------------------------


@triton.jit
def _gemm_a16_kernel(
    a_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_qn, stride_sg, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr,
    GROUP_M: tl.constexpr, TEST_F32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)

    a_lo_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    s_ptrs = ws_ptr + offs_n
    o_ptrs = wo_ptr + offs_n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_chunks = K // 128
    for c in range(0, n_chunks):
        g = c // 2
        s = tl.load(s_ptrs + g * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
        o = tl.load(o_ptrs + g * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
        p = tl.load(q_ptrs, mask=mask_n[:, None], other=0)          # [BN, 64]
        a_lo = tl.load(a_lo_ptrs, mask=mask_m[:, None], other=0.0)  # [BM, 64]
        a_hi = tl.load(a_lo_ptrs + 64, mask=mask_m[:, None], other=0.0)
        if TEST_F32:
            w_lo = _round_bf16_in_f32(_deq_f32(p & 0xF, o, s))
            w_hi = _round_bf16_in_f32(_deq_f32(p >> 4, o, s))
            acc = tl.dot(a_lo, tl.trans(w_lo), acc, input_precision="ieee")
            acc = tl.dot(a_hi, tl.trans(w_hi), acc, input_precision="ieee")
        else:
            w_lo = _deq_bf16(p & 0xF, o, s)
            w_hi = _deq_bf16(p >> 4, o, s)
            acc = tl.dot(a_lo, tl.trans(w_lo), acc)
            acc = tl.dot(a_hi, tl.trans(w_hi), acc)
        a_lo_ptrs += 128
        q_ptrs += 64

    if TEST_F32:
        c_out = acc
    else:
        c_out = acc.to(tl.bfloat16)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], c_out,
             mask=mask_m[:, None] & mask_n[None, :])


# --------------------------------------------------------------------------
# W4A8 GEMM (trained INT8 activation recipe)
# --------------------------------------------------------------------------


@triton.jit
def _gemm_a8_kernel(
    a_ptr, sa_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_qn, stride_sg, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr,
    GROUP_M: tl.constexpr, TEST_F32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    s_ptrs = ws_ptr + offs_n
    o_ptrs = wo_ptr + offs_n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    n_groups = K // 256
    for g in range(0, n_groups):
        s = tl.load(s_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        o = tl.load(o_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        # chunk 0 of the group: k = 0..127, chunk 1: k = 128..255
        p0 = tl.load(q_ptrs, mask=mask_n[:, None], other=0)
        p1 = tl.load(q_ptrs + 64, mask=mask_n[:, None], other=0)
        a0 = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        a1 = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0)
        a2 = tl.load(a_ptrs + 128, mask=mask_m[:, None], other=0)
        a3 = tl.load(a_ptrs + 192, mask=mask_m[:, None], other=0)
        d = tl.dot(a0, tl.trans((p0 & 0xF).to(tl.int8)), out_dtype=tl.int32)
        d = tl.dot(a1, tl.trans((p0 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        d = tl.dot(a2, tl.trans((p1 & 0xF).to(tl.int8)), d, out_dtype=tl.int32)
        d = tl.dot(a3, tl.trans((p1 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        asum = (tl.sum(a0.to(tl.int32), axis=1) + tl.sum(a1.to(tl.int32), axis=1)
                + tl.sum(a2.to(tl.int32), axis=1) + tl.sum(a3.to(tl.int32), axis=1))
        df = _i32_to_f32_exact(d)
        af = _i32_to_f32_exact(asum)
        acc += (df + af[:, None] * o[None, :]) * s[None, :]
        a_ptrs += 256
        q_ptrs += 128
        s_ptrs += stride_sg
        o_ptrs += stride_sg

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0)
    acc = acc * sa[:, None]
    if TEST_F32:
        c_out = acc
    else:
        c_out = acc.to(tl.bfloat16)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], c_out,
             mask=mask_m[:, None] & mask_n[None, :])


# --------------------------------------------------------------------------
# per-token INT8 activation quantization (Meta's formula)
#   scale = fp16(max(amax / 127, 2^-24));  q = rtne(x / scale).clamp(-127, 127)
# --------------------------------------------------------------------------


@triton.jit
def _act_quant_kernel(
    x_ptr, q_ptr, s_ptr, amax_ptr, K, stride_xm, stride_qm,
    HAS_AMAX: tl.constexpr, BLOCK: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    if HAS_AMAX:
        amax = tl.load(amax_ptr + m).to(tl.float32)
    else:
        amax = tl.full([], 0.0, tl.float32)
        for k0 in range(0, K, BLOCK):
            x = tl.load(x_ptr + m * stride_xm + k0 + offs, mask=(k0 + offs) < K,
                        other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    sc = tl.math.div_rn(amax, 127.0)
    sc = tl.maximum(sc, 5.960464477539063e-08)
    sc = sc.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(s_ptr + m, sc)
    for k0 in range(0, K, BLOCK):
        msk = (k0 + offs) < K
        x = tl.load(x_ptr + m * stride_xm + k0 + offs, mask=msk, other=0.0).to(tl.float32)
        v = tl.math.div_rn(x, sc)
        # clamp first (127 is an integer, so clamp/round commute), then
        # round half to even with the 1.5*2^23 trick (pure IEEE fp32 ops,
        # identical in the interpreter and on the GPU)
        v = tl.minimum(tl.maximum(v, -127.0), 127.0)
        v = (v + 12582912.0) - 12582912.0
        tl.store(q_ptr + m * stride_qm + k0 + offs, v.to(tl.int8), mask=msk)


# --------------------------------------------------------------------------
# tile dequant (used only by tests to prove the in-kernel weights are W_ref)
# --------------------------------------------------------------------------


@triton.jit
def _dequant_kernel(qw_ptr, ws_ptr, wo_ptr, w_ptr, N, K, stride_qn, stride_sg,
                    stride_wn, BN: tl.constexpr):
    c = tl.program_id(0)        # 128-wide k chunk
    pn = tl.program_id(1)
    offs_n = pn * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)
    g = c // 2
    s = tl.load(ws_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    o = tl.load(wo_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    p = tl.load(qw_ptr + offs_n[:, None] * stride_qn + (c * 64 + offs_j)[None, :],
                mask=mask_n[:, None], other=0)
    w_lo = _deq_f32(p & 0xF, o, s)
    w_hi = _deq_f32(p >> 4, o, s)
    klo = c * 128 + offs_j
    tl.store(w_ptr + offs_n[:, None] * stride_wn + klo[None, :], w_lo, mask=mask_n[:, None])
    tl.store(w_ptr + offs_n[:, None] * stride_wn + (klo + 64)[None, :], w_hi,
             mask=mask_n[:, None])


# --------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------


def repack(weight_packed: torch.Tensor, weight_scale: torch.Tensor,
           weight_offset: torch.Tensor):
    """Checkpoint layout -> runtime layout. Bit permutation only."""
    N, Kh = weight_packed.shape
    K = Kh * 2
    assert K % GS == 0, f"K={K} not a multiple of {GS}"
    p = weight_packed
    q = torch.stack([p & 0x0F, p >> 4], dim=-1).reshape(N, K // 128, 2, CH)
    qw = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).reshape(N, Kh).contiguous()
    ws = weight_scale.t().contiguous()
    wo = weight_offset.t().contiguous()
    return qw, ws, wo


def unrepack(qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor):
    """Runtime layout -> checkpoint layout (tests only)."""
    N, Kh = qw.shape
    pk = qw.reshape(N, Kh // CH, CH)
    q = torch.stack([pk & 0x0F, pk >> 4], dim=2).reshape(N, 2 * Kh)  # codes [N, K]
    q = q.reshape(N, Kh, 2)
    packed = q[..., 0] | (q[..., 1] << 4)
    return packed.contiguous(), ws.t().contiguous(), wo.t().contiguous()


def _env_cfg(name):
    v = os.environ.get(name)
    if not v:
        return None
    return tuple(int(x) for x in v.split(","))


def pick_a16(M, N):
    c = _env_cfg("GLIMMER_Q4_A16_CFG_LARGE" if M > 64 else "GLIMMER_Q4_A16_CFG_SMALL")
    if c:
        return c  # BM, BN, warps, stages
    if M <= 16:
        return (16, 64 if N >= 8192 else 32, 4, 4)
    if M <= 64:
        return (32 if M <= 32 else 64, 64, 4, 3)
    return (128, 64, 4, 3)


def pick_a8(M, N):
    c = _env_cfg("GLIMMER_Q4_A8_CFG_LARGE" if M > 64 else "GLIMMER_Q4_A8_CFG_SMALL")
    if c:
        return c  # BM, BN, warps, stages
    if M <= 16:
        return (16, 64 if N >= 8192 else 32, 4, 3)
    if M <= 64:
        return (32, 64, 4, 2) if M <= 32 else (64, 64, 4, 4)
    return (128, 64, 8, 2)


def gemm_a16(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor,
             wo: torch.Tensor, out: torch.Tensor | None = None,
             _test_f32: bool = False) -> torch.Tensor:
    M, K = x.shape
    N, Kh = qw.shape
    assert K == 2 * Kh and K % GS == 0
    assert x.stride(1) == 1 and qw.stride(1) == 1 and ws.stride(1) == 1
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32 if _test_f32 else torch.bfloat16,
                          device=x.device)
    if M == 0:
        return out
    BM, BN, warps, stages = pick_a16(M, N)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gemm_a16_kernel[grid](
        x, qw, ws, wo, out, M, N, K,
        x.stride(0), qw.stride(0), ws.stride(0), out.stride(0),
        BM=BM, BN=BN, GROUP_M=8, TEST_F32=_test_f32,
        num_warps=warps, num_stages=stages,
    )
    return out


def act_quant(x: torch.Tensor, amax: torch.Tensor | None = None):
    M, K = x.shape
    q = torch.empty((M, K), dtype=torch.int8, device=x.device)
    s = torch.empty((M,), dtype=torch.float32, device=x.device)
    if M == 0:
        return q, s
    BLOCK = 2048 if K >= 2048 else triton.next_power_of_2(K)
    _act_quant_kernel[(M,)](
        x, q, s, amax if amax is not None else s, K, x.stride(0), q.stride(0),
        HAS_AMAX=amax is not None, BLOCK=BLOCK, num_warps=8,
    )
    return q, s


def gemm_a8(xq: torch.Tensor, sa: torch.Tensor, qw: torch.Tensor,
            ws: torch.Tensor, wo: torch.Tensor,
            out: torch.Tensor | None = None, _test_f32: bool = False) -> torch.Tensor:
    M, K = xq.shape
    N, Kh = qw.shape
    assert K == 2 * Kh and K % GS == 0 and xq.dtype == torch.int8
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32 if _test_f32 else torch.bfloat16,
                          device=xq.device)
    if M == 0:
        return out
    BM, BN, warps, stages = pick_a8(M, N)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gemm_a8_kernel[grid](
        xq, sa, qw, ws, wo, out, M, N, K,
        xq.stride(0), qw.stride(0), ws.stride(0), out.stride(0),
        BM=BM, BN=BN, GROUP_M=8, TEST_F32=_test_f32,
        num_warps=warps, num_stages=stages,
    )
    return out


def dequant_tile_check(qw, ws, wo, BN=32):
    """Rebuild W [N, K] with the in-kernel dequant arithmetic, in fp32 before
    the final bf16 rounding (callers round with .to(torch.bfloat16))."""
    N, Kh = qw.shape
    K = Kh * 2
    w = torch.empty((N, K), dtype=torch.float32, device=qw.device)
    grid = (K // 128, triton.cdiv(N, BN))
    _dequant_kernel[grid](qw, ws, wo, w, N, K, qw.stride(0), ws.stride(0),
                          w.stride(0), BN=BN)
    return w


# --------------------------------------------------------------------------
# torch references (CPU or GPU), Meta's formulas
# --------------------------------------------------------------------------


def ref_dequant(weight_packed, weight_scale, weight_offset):
    N, Kh = weight_packed.shape
    K = Kh * 2
    q = torch.stack([weight_packed & 0x0F, weight_packed >> 4], -1).reshape(N, K)
    return ((q.float().view(N, K // GS, GS) + weight_offset.float()[..., None])
            * weight_scale.float()[..., None]).view(N, K).to(torch.bfloat16)


def ref_act_quant(x: torch.Tensor, amax: torch.Tensor | None = None):
    xf = x.float()
    if amax is None:
        amax = xf.abs().amax(-1)
    sc = torch.clamp(amax.float() / 127.0, min=2.0 ** -24).to(torch.float16).float()
    q = torch.round(xf / sc[:, None]).clamp(-127, 127).to(torch.int8)
    return q, sc


def ref_a8_fp64(q, sa, weight_packed, weight_scale, weight_offset):
    N, Kh = weight_packed.shape
    K = Kh * 2
    G = K // GS
    codes = torch.stack([weight_packed & 0x0F, weight_packed >> 4], -1).reshape(N, K)
    w = ((codes.double().view(N, G, GS) + weight_offset.double()[..., None])
         * weight_scale.double()[..., None]).view(N, K)
    return (q.double() @ w.t()) * sa.double()[:, None]
