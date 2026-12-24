# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for Q8_0 weights: int8 codes [N, K], fp16 scales [N, K/32].

W = q * s, rebuilt inside the kernel in fp32 and rounded once to bf16;
bf16 activations, fp32 accumulation. Large batches rebuild W in a buffer first.
"""

import os

import torch
import triton
import triton.language as tl

from . import kernels

GS = 32


@triton.jit
def _gemm_q8_kernel(
    a_ptr, q_ptr, s_ptr, c_ptr,
    M, N, K,
    stride_am, stride_qn, stride_sn, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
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
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + tl.arange(0, BK)[None, :]
    q_ptrs = q_ptr + offs_n[:, None] * stride_qn + tl.arange(0, BK)[None, :]
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + tl.arange(0, BK // 32)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        q = tl.load(q_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
        s = tl.load(s_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        q = tl.reshape(q, (BN, BK // 32, 32))
        w = tl.reshape(q * s[:, :, None], (BN, BK)).to(tl.bfloat16)
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BK
        q_ptrs += BK
        s_ptrs += BK // 32
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _dequant_kernel(
    q_ptr, s_ptr, w_ptr, N, K, stride_qn, stride_sn,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_k = tl.program_id(0)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_s = pid_k * (BK // 32) + tl.arange(0, BK // 32)
    mask = (offs_n < N)[:, None]
    q = tl.load(q_ptr + offs_n[:, None] * stride_qn + offs_k[None, :], mask=mask, other=0).to(tl.float32)
    s = tl.load(s_ptr + offs_n[:, None] * stride_sn + offs_s[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.reshape(tl.reshape(q, (BN, BK // 32, 32)) * s[:, :, None], (BN, BK)).to(tl.bfloat16)
    tl.store(w_ptr + offs_n[:, None] * K + offs_k[None, :], w, mask=mask)


# From this many rows on, the weight is rebuilt once per call (the same bf16 values), some rows at a time in a
# buffer of at most BUF bytes, and the BLAS does the product: about 1.8x as fast at 8192 rows on a 3090.
TWO_STEP_M = int(os.environ.get("GLIMMER_Q8_TWO_STEP_M", "2048"))
BUF = 64 << 20


def _gemm_two_step(x, q, s, out):
    N, K = q.shape
    rows = min(N, max(256, BUF // (2 * K) // 256 * 256))
    w = torch.empty((rows, K), dtype=torch.bfloat16, device=x.device)
    for a in range(0, N, rows):
        n = min(rows, N - a)
        _dequant_kernel[(K // 256, triton.cdiv(n, 8))](
            q[a:a + n], s[a:a + n], w, n, K, q.stride(0), s.stride(0), BN=8, BK=256)
        out[:, a:a + n] = x @ w[:n].T
    return out


def pick(M, N):
    c = kernels._env_cfg("GLIMMER_Q8_CFG_LARGE" if M > 128 else "GLIMMER_Q8_CFG_SMALL")
    if c:
        return c  # BM, BN, warps, stages
    if M <= 32:
        return (16, 64, 4, 4)
    if M <= 64:
        return (32, 64, 4, 3)
    if M <= 128:
        return (64, 64, 4, 3)
    return (128, 64, 4, 3)


def gemm_q8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = q.shape[0]
    assert q.shape[1] == K and K % 64 == 0 and s.shape == (N, K // GS)
    assert x.stride(1) == 1 and q.stride(1) == 1 and s.stride(1) == 1
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    if M >= TWO_STEP_M and K % 256 == 0:
        return _gemm_two_step(x, q, s, out)
    BM, BN, warps, stages = pick(M, N)
    _gemm_q8_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](
        x, q, s, out, M, N, K,
        x.stride(0), q.stride(0), s.stride(0), out.stride(0),
        BM=BM, BN=BN, BK=128 if M <= 64 and K % 128 == 0 else 64, GROUP_M=8, num_warps=warps, num_stages=stages,
    )
    return out


def ref_weight(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return (q.float() * s.float().repeat_interleave(GS, 1)).to(torch.bfloat16)
