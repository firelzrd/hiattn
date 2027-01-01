# The decisions (hia_ladder.py) and the copies of a worker (hia_planes.py, carry) together: what the kernels would read of every block of the
# text is what it held, in 8 bits, in 4 bits, or its summaries. No GPU, no vLLM.
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import hia, hia_planes as P
from hia_ladder import *
torch.manual_seed(0); bs, L, V = 448, 2, 12
def block():
    x = torch.randn(1, bs, 2, 128) * (torch.rand(1, 1, 2, 128) * 3 + 0.2); s = x.abs().amax(-1) / 127; b = torch.zeros(1, bs, 2, 132, dtype=torch.int8)
    b[..., :128] = (x / s[..., None]).round().to(torch.int8); b[..., 128:] = s[..., None].contiguous().view(torch.int8); return b.view(-1).view(torch.uint8)
for mode in sys.argv[1:] or MODES:
    M, N = dict(quality=(14, 34), speed=(5, 39)).get(mode, (5, 26))      # it drops lower bits only of what is in RAM as a whole, so the RAM has to be larger than what the VRAM needs for its lower halves
    R = np.random.RandomState(1); d = Ladder(V + M, V, L, 40, mode, 2); mem = torch.randint(0, 255, (L, V + M, 4 * P.PLANE), dtype=torch.uint8); tab = torch.full((L, 40, 4), -1, dtype=torch.int32); d.give(range(V, V + M)); plain = list(range(V)); want = {}; seen = {8: 0, 4: 0, 0: 0}; two = 0
    def step():                                           # before anything is written
        c, news = d.copies(), d.news()
        for l in range(L): P.carry(mem[l], bs, c[l], tab[l], news[l], hia.summaries)
    for n in range(N):
        if not plain: d.make(0, 4); plain += d.back(0); step()
        b = plain.pop(0)
        for l in range(L): mem[l, b, : bs * 264] = block()     # vLLM writes a block. Then, before the next step:
        x = d.close(b, 0, n, n, 2 ** R.randint(0, 6, L) // 2); want[x] = mem[:, b].clone()
        if n > 8 and n % 3 == 1: d.make(0, 12)                          # moves in the same step
        if n == 20: d.make(1, 4); assert d.back(1)[0] >= V
        step()
        for b in plain: mem[:, b] = 255                       # vLLM uses it for something else
        assert np.array_equal(tab.numpy(), d.at)
        for x, was in want.items():
            for l in range(L):
                a = tab[l, x]; gone = bool(a[0] < 0); f = P.split(was[l][None, : bs * 264].view(torch.int8))[0]; flat = mem[l].view(-1, P.PLANE); e = P.mark_at(bs)
                assert torch.equal(P.marks_at(P.wide(mem[l]), a[None], bs)[0], f[P.K_HI, e:e + bs]), "the marks"
                if gone:
                    seen[0] += 1; K, W = P.halfs(was[l][None, : bs * 264].view(torch.int8).view(1, bs, 2, 132)); m = hia.summaries(K, W); g = P.unpack(P.summary(P.wide(mem[l]), a[None]), bs); two += int((tab[l, :, P.K_HI] == a[P.K_HI]).sum() == 2)
                    r = [y[:, 132 * i:132 * i + 128].float() * y[:, 132 * i + 128:132 * i + 132].contiguous().view(torch.float32) for y in (g[3], m[3]) for i in (0, 1)]
                    assert all(p.shape == q.shape and p.dtype == q.dtype for p, q in zip(g, m)) and max((r[0] - r[2]).norm() / r[2].norm(), (r[1] - r[3]).norm() / r[3].norm()) < 0.12, "the means"; assert (g[2].exp().sum(1) - 64).abs().max() < 0.01; continue
                for k in range(4): assert a[k] < 0 or torch.equal(flat[int(a[k])], f[k]), (mode, n, x, "wrong bytes")
                g = P.whole(P.wide(mem[l]), a[None], bs); h = was[l][: bs * 264].view(torch.int8).view(1, bs, 2, 132); u, v = (y[..., :128].float() * y[..., 128:].contiguous().view(torch.float32) for y in (g, h))
                for kind, low in ((1, 1), (0, 3)): e_ = ((u - v)[:, :, kind].norm() / v[:, :, kind].norm()).item(); full = bool(a[low] >= 0); seen[8 if full else 4] += 1; assert e_ < (0.012 if full else 0.1), (mode, e_)
    print(mode, "8 bits, 4 bits, only means:", *seen.values(), "of those in shared places:", two, d.done); assert min(seen.values()) > 0 and two
print("carry ok")
