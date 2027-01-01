# The four planes of a block (overlay/hia/hia_planes.py): sizes, and what is lost with and without the lower 4 bits. No GPU, no vLLM.
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import hia, hia_planes as P
torch.manual_seed(1); n, bs = 3, 448
x = torch.randn(n, bs, 2, 128) * (torch.rand(1, 1, 2, 128) * 4 + 0.2) + torch.randn(1, 1, 2, 128)      # dimensions differ in size and centre, as in real caches
s = x.abs().amax(-1) / 127; b = torch.zeros(n, bs, 2, 132, dtype=torch.int8); b[..., :128] = (x / s[..., None]).round().to(torch.int8); b[..., 128:] = s[..., None].contiguous().view(torch.int8)
want = b[..., :128].float() * s[..., None]; f = P.split(b.view(n, -1)); assert f.shape == (n, 4, P.PLANE) and 4 * P.PLANE == 131072
used = 448 * 64 + 7 * 128 * 4 + 448; assert used <= P.PLANE and not f[:, P.K_HI, used:].any() and not f[:, [P.V_LO, P.K_LO], 448 * 64:].any()
for kind, hi, low in ((1, P.V_HI, P.V_LO), (0, P.K_HI, P.K_LO)):
    w = want[:, :, kind]; e8, e4, e0 = ((y - w).norm() / w.norm() for y in (P.join(f[:, hi], f[:, low], bs), P.join(f[:, hi], None, bs), w * 0 + w.mean(1, keepdim=True)))
    own = ((x[:, :, kind] - w).norm() / w.norm()).item(); print("%s: 8 bits %.4f, 4 bits %.4f of the numbers; the cache's own rounding %.4f" % ("values" if kind else "keys", e8, e4, own)); assert e8 < 0.006 and 8 * e8 < e4 < 0.1
    g = f.clone(); g[:, [i for i in range(4) if i not in (hi, low)]] = 0; assert torch.equal(P.join(g[:, hi], g[:, low], bs), P.join(f[:, hi], f[:, low], bs)), "values and keys depend on each other"
c = b.clone(); c[1, 5, 0, 128:] = torch.tensor([0.5]).view(torch.int8); assert (P.split(c.view(n, -1))[:, P.K_HI, used - 448:used] != f[:, P.K_HI, used - 448:used]).sum() == 1, "a mark"
# summaries in half a place: what is lost by writing them shorter, against the exact numbers and against the 8 bits that they had before
real = lambda q: q[:, :128].float() * q[:, 128:].contiguous().view(torch.float32)
for what, spread in (("keys at random", 0.0), ("alike keys", 3.0)):
    n = 40; h = n * 7; K = torch.randn(h, 64, 128) + spread * torch.randn(h, 5, 128).gather(1, torch.randint(5, (h, 64, 1)).expand(-1, -1, 128)) + torch.randn(128); V = torch.randn(h, 64, 128) + torch.randn(128); K, V = K * 0.3, V * 20
    a = hia.summaries(K, V); m = torch.randint(0, 255, (n, bs), dtype=torch.uint8); p = P.pack(*a, m); g = P.unpack(p, bs); assert p.shape == (n, P.HALF) and 8 * P.HALF == 4 * P.PLANE and sum(P.parts(bs)) == 16044
    assert all(x.shape == y.shape and x.dtype == y.dtype for x, y in zip(a, g)); assert torch.equal(a[0], g[0]) and torch.equal(a[2].exp().round(), g[2].exp().round()) and torch.equal(a[2] == -torch.inf, g[2] == -torch.inf) and torch.equal(a[3][:, 132:], g[3][:, 132:])
    e = lambda x, y: ((x - y).norm(dim=-1) / y.norm(dim=-1)).max().item(); km = K.mean(1); new, was, scale = e(real(g[3][:, :132]), km), e(real(a[3][:, :132]), km), ((g[1] - a[1]).abs() / a[1]).max().item()
    print("%s, summaries: mean of the keys, largest error of a chunk %.4f (%.4f before), scales %.5f" % (what, new, was, scale)); assert new < 0.012 and scale < 0.0005
    for half in (0, 1):
        place = torch.full((2 * n, P.PLANE // 16), 0, dtype=torch.complex128); flat = place.view(torch.uint8).view(-1, P.HALF); flat[2 * torch.arange(n) + half] = p; at = torch.stack([torch.full((n,), -1), torch.full((n,), -1 - half), torch.arange(n), torch.full((n,), -1)], 1)
        assert torch.equal(P.summary(place, at), p) and torch.equal(P.marks_at(place, at, bs), m), "the other half"
print("split ok")
