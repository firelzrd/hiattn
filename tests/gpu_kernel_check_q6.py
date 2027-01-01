"""glimmer_q6 kernels on a GPU: against a fp64 product, and their speed next to Q8 and INT4."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'overlay'))
import torch
from glimmer_q4 import kernels, kernels6 as k6, kernels8 as k8
g = torch.Generator('cuda').manual_seed(1); bad = 0; R = lambda a, b, s, t: torch.randint(a, b, s, dtype=t, device='cuda', generator=g)
for N, K in ((9984 * 2, 6656), (6656, 9984), (2300, 6656), (2304, 6656), (6656, 2048), (101024, 6656)):
    c = R(0, 64, (N, K), torch.uint8); lo, hi = k6.pack(c); s = R(-128, 128, (N, K // 16), torch.int8)
    u = (torch.rand(N, K // 256, device='cuda', generator=g) * 1e-4 + 1e-5).half()
    n = slice(0, min(N, 4096)); w = k6.ref_weight(lo[n], hi[n], s[n], u[n])
    assert torch.equal(w, (c[n].float() - 32) * (s[n].float() * u[n].float().repeat_interleave(16, 1)).repeat_interleave(16, 1)); del c
    W = k6.tiles(lo, hi, s, u); del lo, hi, s, u
    q = R(-127, 128, (N, K), torch.int8); q8s = (torch.rand(N, K // 32, device='cuda', generator=g) * 1e-3 + 1e-4).half()
    qw = R(0, 256, (N, K // 2), torch.uint8); ws = torch.rand(K // 256, N, device='cuda').half() * 1e-2; wo = ws * 0 - 7.5
    for M in (1, 16, 32, 64, 200, 600, 2048, 8192):
        if N > 50000 and M > 64: continue
        x = torch.randn(M, K, device='cuda', generator=g).bfloat16(); y = k6.gemm_q6(x, W, N)
        r = x.double() @ w.double().T; e = float((y[:, n].double() - r).abs().max() / r.abs().max()); bad += not e <= (6e-3 if M < k6.TWO_STEP_M else 8e-3)      # the BLAS rounds sums in between to bf16, too: up to 2 units of the last place, 6.2e-3 seen
        def t(f):
            for _ in range(3): f()
            torch.cuda.synchronize(); a = time.perf_counter()
            for _ in range(20): f()
            torch.cuda.synchronize(); return (time.perf_counter() - a) * 50
        line = f'N {N} K {K} M {M}: error {e:.1e}, Q6 {t(lambda: k6.gemm_q6(x, W, N)):.3f} ms, Q8 {t(lambda: k8.gemm_q8(x, q, q8s)):.3f} ms, INT4 a16 {t(lambda: kernels.gemm_a16(x, qw, ws, wo)):.3f} ms'
        if M <= 200 and '--sweep' in sys.argv:
            def cfg(c): os.environ['GLIMMER_Q6_CFG'] = c; v = t(lambda: k6.gemm_q6(x, W, N)); del os.environ['GLIMMER_Q6_CFG']; return v
            line += f' | one row of tiles for all {t(lambda: k6.gemm_q6(x, W[:1].expand(W.shape), N)):.3f} | ' + ', '.join(f'{c} {cfg(c):.3f}' for c in ('1,1', '1,2', '1,4', '2,1', '2,2'))
        if 32 <= M <= 600:
            old = k6.TWO_STEP_M; k6.TWO_STEP_M = 1 if M < old else 1 << 30; line += f' | the other way {t(lambda: k6.gemm_q6(x, W, N)):.3f}'; k6.TWO_STEP_M = old
        print(line, flush=True)
print('FAILED' if bad else 'ok'); sys.exit(bool(bad))
