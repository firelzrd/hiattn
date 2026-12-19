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

Tuning pass (2026-12-18):
  1. act_quant_with_sum() writes the int32 per-256-group activation sums
     asum[M, K/256] once, while quantizing (`_act_quant_kernel` with
     WRITE_ASUM), so `_gemm_a8_kernel` no longer recomputes them for every
     N tile. The sums are exact integers either way.
  2. `_gemm_a8_kernel` streams one 128-wide chunk at a time (fewer live
     registers).
  3. Optional deterministic Split-K (fp32 partials + one reduce kernel).
     Off by default: it slowed small batches. GLIMMER_Q4_SPLIT_K=n turns it on.
  4. Retuned tile picks for M = 17..128 (the old picks had a step at M=40..64).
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


@triton.jit
def _splitk_reduce_kernel(
    partial_ptr, sa_ptr, out_ptr,
    M, N,
    stride_pk, stride_pm, stride_om,
    SPLIT_K: tl.constexpr,
    HAS_SA: tl.constexpr,
    TEST_F32: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = partial_ptr + m * stride_pm + offs_n
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, SPLIT_K):
        acc += tl.load(base + k * stride_pk, mask=mask_n, other=0.0)
    if HAS_SA:
        sa = tl.load(sa_ptr + m).to(tl.float32)
        acc = acc * sa
    if TEST_F32:
        c_out = acc
    else:
        c_out = acc.to(tl.bfloat16)
    tl.store(out_ptr + m * stride_om + offs_n, c_out, mask=mask_n)


# --------------------------------------------------------------------------
# W4A16 exact GEMM
# --------------------------------------------------------------------------


@triton.jit
def _gemm_a16_kernel(
    a_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_qn, stride_sg, stride_ck, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
    TEST_F32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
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

    n_chunks = K // 128
    # Split on 256-group boundaries (pairs of chunks) so scales align cleanly.
    n_groups = K // 256
    g_per_split = tl.cdiv(n_groups, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(g_start + g_per_split, n_groups)
    c_start = g_start * 2
    c_end = g_end * 2

    a_lo_ptrs = a_ptr + offs_m[:, None] * stride_am + (c_start * 128 + offs_j)[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + (c_start * 64 + offs_j)[None, :]
    s_ptrs = ws_ptr + offs_n
    o_ptrs = wo_ptr + offs_n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for c in range(c_start, c_end):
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

    if SPLIT_K > 1:
        tl.store(
            c_ptr + pid_k * stride_ck + offs_m[:, None] * stride_cm + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        c_out = acc if TEST_F32 else acc.to(tl.bfloat16)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
            c_out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


# --------------------------------------------------------------------------
# W4A8 GEMM (trained INT8 activation recipe)
# --------------------------------------------------------------------------


@triton.jit
def _gemm_a8_kernel(
    a_ptr, sa_ptr, asum_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_asum_m, stride_qn, stride_sg, stride_ck, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_ASUM: tl.constexpr = False,
    SPLIT_K: tl.constexpr = 1,
    TEST_F32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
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

    n_groups = K // 256
    g_per_split = tl.cdiv(n_groups, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(g_start + g_per_split, n_groups)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (g_start * 256 + offs_j)[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + (g_start * 128 + offs_j)[None, :]
    s_ptrs = ws_ptr + g_start * stride_sg + offs_n
    o_ptrs = wo_ptr + g_start * stride_sg + offs_n
    if HAS_ASUM:
        asum_ptrs = asum_ptr + offs_m * stride_asum_m + g_start

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(g_start, g_end):
        s = tl.load(s_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        o = tl.load(o_ptrs, mask=mask_n, other=0.0).to(tl.float32)

        # Stream chunk 0 (k=0..127), then chunk 1 (k=128..255) to halve live regs.
        p0 = tl.load(q_ptrs, mask=mask_n[:, None], other=0)
        a0 = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        d = tl.dot(a0, tl.trans((p0 & 0xF).to(tl.int8)), out_dtype=tl.int32)
        if not HAS_ASUM:
            asum = tl.sum(a0.to(tl.int32), axis=1)
        a1 = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0)
        d = tl.dot(a1, tl.trans((p0 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        if not HAS_ASUM:
            asum += tl.sum(a1.to(tl.int32), axis=1)

        p1 = tl.load(q_ptrs + 64, mask=mask_n[:, None], other=0)
        a2 = tl.load(a_ptrs + 128, mask=mask_m[:, None], other=0)
        d = tl.dot(a2, tl.trans((p1 & 0xF).to(tl.int8)), d, out_dtype=tl.int32)
        if not HAS_ASUM:
            asum += tl.sum(a2.to(tl.int32), axis=1)
        a3 = tl.load(a_ptrs + 192, mask=mask_m[:, None], other=0)
        d = tl.dot(a3, tl.trans((p1 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        if HAS_ASUM:
            asum = tl.load(asum_ptrs, mask=mask_m, other=0)
            asum_ptrs += 1
        else:
            asum += tl.sum(a3.to(tl.int32), axis=1)

        df = _i32_to_f32_exact(d)
        af = _i32_to_f32_exact(asum)
        acc += (df + af[:, None] * o[None, :]) * s[None, :]
        a_ptrs += 256
        q_ptrs += 128
        s_ptrs += stride_sg
        o_ptrs += stride_sg

    if SPLIT_K > 1:
        tl.store(
            c_ptr + pid_k * stride_ck + offs_m[:, None] * stride_cm + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0)
        acc = acc * sa[:, None]
        c_out = acc if TEST_F32 else acc.to(tl.bfloat16)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
            c_out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


# --------------------------------------------------------------------------
# per-token INT8 activation quantization (Meta's formula)
#   scale = fp16(max(amax / 127, 2^-24));  q = rtne(x / scale).clamp(-127, 127)
# --------------------------------------------------------------------------


@triton.jit
def _act_quant_kernel(
    x_ptr, q_ptr, s_ptr, asum_ptr, amax_ptr,
    K, stride_xm, stride_qm, stride_asum_m,
    HAS_AMAX: tl.constexpr,
    WRITE_ASUM: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_G: tl.constexpr,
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
    n_groups = K // 256
    offs_g = tl.arange(0, NUM_G)
    for k0 in range(0, K, BLOCK):
        msk = (k0 + offs) < K
        x = tl.load(x_ptr + m * stride_xm + k0 + offs, mask=msk, other=0.0).to(tl.float32)
        v = tl.math.div_rn(x, sc)
        # clamp first (127 is an integer, so clamp/round commute), then
        # round half to even with the 1.5*2^23 trick (pure IEEE fp32 ops,
        # identical in the interpreter and on the GPU)
        v = tl.minimum(tl.maximum(v, -127.0), 127.0)
        v = (v + 12582912.0) - 12582912.0
        qi = v.to(tl.int8)
        tl.store(q_ptr + m * stride_qm + k0 + offs, qi, mask=msk)
        if WRITE_ASUM:
            q_g = tl.reshape(qi.to(tl.int32), (NUM_G, 256))
            asum_g = tl.sum(q_g, axis=1)
            g_idx = (k0 // 256) + offs_g
            tl.store(asum_ptr + m * stride_asum_m + g_idx, asum_g, mask=g_idx < n_groups)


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


def _pick_split_k(M, N, K, BM, BN):
    # Split-K adds a scratch alloc + reduce launch that hurt M<=16 latency on 3090.
    env = os.environ.get("GLIMMER_Q4_SPLIT_K")
    if env is not None:
        return max(1, int(env))
    return 1


def pick_a16(M, N, K=256):
    c = _env_cfg("GLIMMER_Q4_A16_CFG_LARGE" if M > 128 else "GLIMMER_Q4_A16_CFG_SMALL")
    if c:
        return c  # BM, BN, warps, stages
    if M <= 16:
        return (16, 64 if N >= 8192 else 32, 4, 4)
    if M <= 32:
        return (16, 64 if N >= 8192 else 32, 4, 4)
    if M <= 64:
        return (32, 64, 4, 3)
    if M <= 128:
        return (64, 64, 4, 3)
    return (128, 64, 4, 3)


def pick_a8(M, N, K=256):
    c = _env_cfg("GLIMMER_Q4_A8_CFG_LARGE" if M > 128 else "GLIMMER_Q4_A8_CFG_SMALL")
    if c:
        return c  # BM, BN, warps, stages
    if M <= 16:
        return (16, 64 if N >= 8192 else 32, 4, 3)
    if M <= 32:
        return (16, 64 if N >= 8192 else 32, 4, 3)
    if M <= 64:
        return (32, 64, 4, 3)
    if M <= 128:
        return (64, 64, 4, 3)
    return (128, 64, 4, 3)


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
    BM, BN, warps, stages = pick_a16(M, N, K)
    split_k = 1 if _test_f32 else _pick_split_k(M, N, K, BM, BN)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), split_k)
    if split_k > 1:
        partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
        _gemm_a16_kernel[grid](
            x, qw, ws, wo, partial, M, N, K,
            x.stride(0), qw.stride(0), ws.stride(0), partial.stride(0), partial.stride(1),
            BM=BM, BN=BN, GROUP_M=8, SPLIT_K=split_k, TEST_F32=_test_f32,
            num_warps=warps, num_stages=stages,
        )
        block_n = 256 if N >= 256 else triton.next_power_of_2(N)
        _splitk_reduce_kernel[(triton.cdiv(N, block_n), M)](
            partial, partial, out, M, N,
            partial.stride(0), partial.stride(1), out.stride(0),
            SPLIT_K=split_k, HAS_SA=False, TEST_F32=_test_f32,
            BLOCK_N=block_n, num_warps=4,
        )
    else:
        _gemm_a16_kernel[grid](
            x, qw, ws, wo, out, M, N, K,
            x.stride(0), qw.stride(0), ws.stride(0), 0, out.stride(0),
            BM=BM, BN=BN, GROUP_M=8, SPLIT_K=1, TEST_F32=_test_f32,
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
        x, q, s, s, amax if amax is not None else s,
        K, x.stride(0), q.stride(0), 0,
        HAS_AMAX=amax is not None, WRITE_ASUM=False,
        BLOCK=BLOCK, NUM_G=BLOCK // GS, num_warps=8,
    )
    return q, s


def act_quant_with_sum(x: torch.Tensor, amax: torch.Tensor | None = None):
    M, K = x.shape
    assert K % GS == 0
    q = torch.empty((M, K), dtype=torch.int8, device=x.device)
    s = torch.empty((M,), dtype=torch.float32, device=x.device)
    asum = torch.empty((M, K // GS), dtype=torch.int32, device=x.device)
    if M == 0:
        return q, s, asum
    BLOCK = 2048 if K >= 2048 else triton.next_power_of_2(K)
    _act_quant_kernel[(M,)](
        x, q, s, asum, amax if amax is not None else s,
        K, x.stride(0), q.stride(0), asum.stride(0),
        HAS_AMAX=amax is not None, WRITE_ASUM=True,
        BLOCK=BLOCK, NUM_G=BLOCK // GS, num_warps=8,
    )
    return q, s, asum


def gemm_a8(xq: torch.Tensor, sa: torch.Tensor, qw: torch.Tensor,
            ws: torch.Tensor, wo: torch.Tensor,
            out: torch.Tensor | None = None, _test_f32: bool = False,
            asum: torch.Tensor | None = None) -> torch.Tensor:
    M, K = xq.shape
    N, Kh = qw.shape
    assert K == 2 * Kh and K % GS == 0 and xq.dtype == torch.int8
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32 if _test_f32 else torch.bfloat16,
                          device=xq.device)
    if M == 0:
        return out
    BM, BN, warps, stages = pick_a8(M, N, K)
    split_k = 1 if _test_f32 else _pick_split_k(M, N, K, BM, BN)
    has_asum = asum is not None
    asum_arg = asum if has_asum else sa
    asum_stride = asum.stride(0) if has_asum else 0
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), split_k)
    if split_k > 1:
        partial = torch.empty((split_k, M, N), dtype=torch.float32, device=xq.device)
        _gemm_a8_kernel[grid](
            xq, sa, asum_arg, qw, ws, wo, partial, M, N, K,
            xq.stride(0), asum_stride, qw.stride(0), ws.stride(0),
            partial.stride(0), partial.stride(1),
            BM=BM, BN=BN, GROUP_M=8, HAS_ASUM=has_asum, SPLIT_K=split_k,
            TEST_F32=_test_f32, num_warps=warps, num_stages=stages,
        )
        block_n = 256 if N >= 256 else triton.next_power_of_2(N)
        _splitk_reduce_kernel[(triton.cdiv(N, block_n), M)](
            partial, sa, out, M, N,
            partial.stride(0), partial.stride(1), out.stride(0),
            SPLIT_K=split_k, HAS_SA=True, TEST_F32=_test_f32,
            BLOCK_N=block_n, num_warps=4,
        )
    else:
        _gemm_a8_kernel[grid](
            xq, sa, asum_arg, qw, ws, wo, out, M, N, K,
            xq.stride(0), asum_stride, qw.stride(0), ws.stride(0),
            0, out.stride(0),
            BM=BM, BN=BN, GROUP_M=8, HAS_ASUM=has_asum, SPLIT_K=1,
            TEST_F32=_test_f32, num_warps=warps, num_stages=stages,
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
