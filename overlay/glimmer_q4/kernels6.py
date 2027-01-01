# SPDX-License-Identifier: Apache-2.0
"""Products with Q6_K weights. As in the checkpoint (convert_q8.py), codes of 6 bits in two planes:
  weight_lo uint8 [N, K/2]  low 4 bits, low nibble = even column
  weight_hi uint8 [N, K/4]  high 2 bits, lowest = first of four columns
  weight_scale int8 [N, K/16], weight_unit fp16 [N, K/256]
W = (code - 32) * scale * unit. The kernels (gemm6.cu) read all four as the tiles that `tiles` makes.
"""

import ctypes as C
import os

import torch

GROUP = 256
TILE = 1680          # bytes of 8 rows and 256 columns
_lib = None


class _Args(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ("x", "w", "out")] + \
               [(n, C.c_longlong) for n in ("sx", "sw", "so")] + \
               [(n, C.c_int) for n in ("M", "N", "K")]


def _load():
    global _lib
    if _lib is None:
        _lib = C.CDLL(os.environ["GLIMMER_GEMM6_LIB"])
        _lib.g6_run.argtypes = [C.POINTER(_Args), C.c_int, C.c_int, C.c_void_p]
        _lib.g6_weight_run.argtypes = [C.POINTER(_Args), C.c_void_p, C.c_void_p]
    return _lib


# From this many rows on the weight is rebuilt as bf16 once per call, some rows at a time in a buffer of at most BUF bytes,
# and the BLAS does the product.
TWO_STEP_M = int(os.environ.get("GLIMMER_Q6_TWO_STEP_M", "300"))
BUF = 64 << 20


def pick(M: int, N: int) -> tuple[int, int]:
    """Tiles of 16 rows of x and of 8 rows of the weight that a warp takes at once."""
    c = os.environ.get("GLIMMER_Q6_CFG")
    if c:
        m, n = c.split(",")
        return int(m), int(n)
    return (1 if M <= 16 else 2, 2 if N > 12000 else 1)


def gemm_q6(x: torch.Tensor, w: torch.Tensor, N: int) -> torch.Tensor:
    """x bf16 [M, K] times the N rows of the weight with the tiles w."""
    M, K = x.shape
    assert w.shape == ((N + 7) // 8, K // GROUP, TILE) and x.dtype == torch.bfloat16
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    if x.data_ptr() % 16 or x.stride(0) % 8:
        x = x.clone(memory_format=torch.contiguous_format)
    lib, stream = _load(), torch.cuda.current_stream().cuda_stream

    def args(a, n):
        return _Args(x.data_ptr(), w[a // 8:].data_ptr(), out.data_ptr(), x.stride(0), w.stride(0), out.stride(0), M, n, K)

    if M < TWO_STEP_M:
        assert lib.g6_run(C.byref(args(0, N)), *pick(M, N), stream) == 0
        return out
    rows = min(N, max(256, BUF // (2 * K) // 256 * 256))
    b = torch.empty((rows, K), dtype=torch.bfloat16, device=x.device)
    for a in range(0, N, rows):
        n = min(rows, N - a)
        assert lib.g6_weight_run(C.byref(args(a, n)), b.data_ptr(), stream) == 0
        out[:, a:a + n] = x @ b[:n].T
    return out


def tiles(lo: torch.Tensor, hi: torch.Tensor, s: torch.Tensor, u: torch.Tensor, rows: int = 2048) -> torch.Tensor:
    """The tensors of the checkpoint as the tiles of gemm6.cu, uint8 [N / 8, K / 256, TILE]."""
    N, T = lo.shape[0], u.shape[1]
    out = torch.zeros((N + 7) // 8, T, TILE, dtype=torch.uint8, device=lo.device)
    for a in range(0, N, rows):
        n = min(rows, N - a)
        o = out[a // 8:(a + n + 7) // 8]

        def put(at, v, *shape):                                   # v: [row][tile][i][...], bytes
            v = torch.cat([v, v.new_zeros(-n % 8, *v.shape[1:])]).unflatten(0, (-1, 8))     # [][r][tile][i][...]
            v = v.movedim(1, 3).flatten(2) if v.dim() > 4 else v.movedim(1, 2).flatten(2)
            o[..., at:at + v.shape[-1]] = v

        def words(q, bits):                                       # q: codes [n, tile, i, group, half, 4 pairs, 2], `bits` of each
            q = q.permute(0, 1, 2, 5, 3, 4, 6).flatten(4, 5)      # [n, tile, i, l, pair, 2]
            k = 16 // bits
            q = q.unflatten(4, (-1, k)).int()                     # pairs of a word
            at = torch.arange(k, device=q.device) * bits
            w = (q[..., 0] << at).sum(-1) | (q[..., 1] << at).sum(-1) << 16
            return w.int().contiguous().view(torch.uint8).flatten(3)

        q = lo[a:a + n]
        put(0, words(torch.stack([q & 15, q >> 4], -1).reshape(n, T, 2, 8, 2, 4, 2), 4))
        q = hi[a:a + n]
        put(1024, words(torch.stack([q & 3, q >> 2 & 3, q >> 4 & 3, q >> 6], -1).reshape(n, T, 2, 8, 2, 4, 2), 2))
        put(1536, s[a:a + n].reshape(n, T, 2, 8).view(torch.uint8) ^ 128)
        put(1664, u[a:a + n].contiguous().view(torch.uint8).reshape(n, T, 2))
    return out


def pack(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes 0..63 [..., K] to the two planes of the checkpoint."""
    l, h = (q & 15).unflatten(-1, (-1, 2)), (q >> 4).unflatten(-1, (-1, 4))
    return l[..., 0] | l[..., 1] << 4, h[..., 0] | h[..., 1] << 2 | h[..., 2] << 4 | h[..., 3] << 6


def ref_weight(lo: torch.Tensor, hi: torch.Tensor, s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """fp32, from the order of the checkpoint."""
    q = torch.stack([lo & 15, lo >> 4], -1).flatten(-2)
    h = torch.stack([hi & 3, hi >> 2 & 3, hi >> 4 & 3, hi >> 6], -1).flatten(-2)
    q = (q | h << 4).float() - 32
    return q * (s.float() * u.float().repeat_interleave(16, -1)).repeat_interleave(16, -1)
