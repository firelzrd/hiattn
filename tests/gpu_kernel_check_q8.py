"""glimmer_q8 kernel on a GPU: against a fp64 product with the same bf16 weights, and its speed next to INT4."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'overlay'))
import torch
from glimmer_q4 import kernels, kernels8 as k8
g = torch.Generator('cuda').manual_seed(1); bad = 0
for N, K in ((9984 * 2, 6656), (6656, 9984), (2304, 6656), (6656, 2048), (101024, 6656)):
    q = torch.randint(-127, 128, (N, K), dtype=torch.int8, device='cuda', generator=g)
    s = (torch.rand(N, K // 32, device='cuda', generator=g) * 1e-3 + 1e-4).half()
    qw = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device='cuda', generator=g)
    ws = torch.rand(K // 256, N, device='cuda').half() * 1e-2; wo = ws * 0 - 7.5
    for M in (1, 16, 64, 200, 2048, 8192):
        if N > 50000 and M > 64: continue
        x = torch.randn(M, K, device='cuda', generator=g).bfloat16(); y = k8.gemm_q8(x, q, s)
        n = slice(0, min(N, 4096)); r = x.double() @ k8.ref_weight(q[n], s[n]).double().T
        e = float((y[:, n].double() - r).abs().max() / r.abs().max()); bad += e > 6e-3
        def t(f):
            for _ in range(3): f()
            torch.cuda.synchronize(); a = time.perf_counter()
            for _ in range(20): f()
            torch.cuda.synchronize(); return (time.perf_counter() - a) * 50
        line = f'N {N} K {K} M {M}: error {e:.1e}, Q8 {t(lambda: k8.gemm_q8(x, q, s)):.3f} ms, INT4 a16 {t(lambda: kernels.gemm_a16(x, qw, ws, wo)):.3f} ms'
        if M >= 200: line += f', INT4 a8 {t(lambda: kernels.gemm_a8(*kernels.act_quant_with_sum(x)[:2], qw, ws, wo)):.3f} ms'
        print(line, flush=True)
print('FAILED' if bad else 'ok'); sys.exit(bool(bad))
