# Blocks in planes of 4 bits (overlay/hia/hia_planes.py) are read by the kernels where the planes are. That must give exactly what the
# same blocks give after hia_planes.whole() has put them together. A random cache; "RAM" is only a block number here. Run as gpu_hia_ram.py.
import os, torch
os.environ.update(VLLM_HIA_PP_MIN="4096", VLLM_HIA_PP_READ="48,128", VLLM_HIA_TG="4096,64,256,8", VLLM_HIA_TG_SLOTS="2", VLLM_HIA_TG_LAYERS="1", VLLM_HIA_RAM_POOL="96", VLLM_HIA_RAM_NEAR="0")
from vllm.v1.attention.ops import hia, hia_gen
from vllm.v1.core import hia_planes as H, hia_ram
from vllm.vllm_flash_attn import flash_attn_varlen_func as flash
torch.set_grad_enabled(False); torch.manual_seed(0); d = "cuda:0"; bs, N, F, cells, T = 448, 500, 200, 60000, 1000
N = 700; mem = torch.zeros(N * 131072, dtype=torch.int8, device=d); raw = mem.as_strided((N, bs, 2, 132), (131072, 264, 132, 1)); f = mem.view(torch.float32).as_strided((N, bs, 2, 33), (32768, 66, 33, 1)); flat = mem.view(N, 131072)
topics = torch.randn(200, 128, device=d); k, v = raw[:, :, :1], raw[:, :, 1:]; ks, vs = f[:, :, :1, 32], f[:, :, 1:, 32]
def write(blocks):
    n = len(blocks) * bs; K = topics[torch.randint(200, (n // 16,), device=d)].repeat_interleave(16, 0) + 0.5 * torch.randn(n, 128, device=d); V = torch.randn(n, 128, device=d)
    for i, x in enumerate((K, V)): c, s = hia.int8(x); raw[blocks, :, i, :128] = c.view(-1, bs, 128); f[blocks, :, i, 32] = s.view(-1, bs)
nb = cells // bs; text = torch.cat([torch.arange(1, 40), torch.arange(F, F + nb + 1 - 39)]).to(d)[torch.randperm(nb + 1, device=d)]; write(text)
PL = 300; H.places[k.data_ptr()] = at = torch.full((PL, 4), -1, dtype=torch.int32, device=d); H.all_places = at[None]; H.layer[k.data_ptr()] = 0
def shorten(which, keep="random"):
    """These blocks of the text are split into planes, each in a place of its own; some have lost lower bits. Returns the text with them, and leaves in the blocks what whole() makes of them."""
    ids = text[which].long(); n = len(ids); f = H.split(flat[ids, : bs * H.CELL]); to = (F + 150) * 4 + torch.randperm(4 * n, device=d).view(n, 4)
    flat.view(-1, H.PLANE)[to.view(-1)] = f.view(-1, H.PLANE).view(torch.int8); lost = torch.randint(4, (n,), device=d)
    if keep == "all": lost[:] = 0
    to[lost >= 1, H.V_LO] = -1; to[lost >= 2, H.K_LO] = -1; at[:] = -1; e = torch.randperm(PL, device=d)[:n]; at[e] = to.int()
    flat[ids, : bs * H.CELL] = H.whole(hia.planes(k), to, bs).view(n, -1); t = text.clone(); t[which] = N + e.int().to(t.dtype); return t
q = (topics[torch.randint(200, (T, 16), device=d)] * 0.6 + torch.randn(T, 16, 128, device=d)).to(torch.bfloat16)
table = text.int()[None].clone(); hia_gen.reset(torch.device(d), 1); hia_gen.layer(k, v, ks, vs, table, None, 0.1); L = next(iter(hia_gen._layers.values()))
def run(ids, whole, rows, clear):
    hia_ram.first, hia_ram.whole = F, whole; table[0] = ids.int()
    if clear: hia._index.clear(); hia._pools.clear(); L.index[0] = L.whole[0] = None
    out = torch.zeros_like(q[:rows]); hia.prompt(q[:rows], hia.Cache(k, v, ks, vs, table[0]), out, cells, 0.1, flash); hia_gen.keep(k, q[:rows], 0); L.sel.zero_(); L.bias.zero_(); a = hia_gen.choose(L, cells)
    return out, L.sel[0].clone(), L.bias[0].clone(), a
def same(a, b): return [bool((x == y).all()) if torch.is_tensor(x) else x == y for x, y in zip(a, b)]
far = (text[:nb] >= F).nonzero()[:, 0]
for name, which, pool in (("some", far[::3], 96), ("all in RAM", far, 96), ("a small pool", far, 24)):
    hia_ram.POOL = pool; t = shorten(which)
    a = run(text, 0, T, True); assert a[0].isfinite().all() and a[0].abs().sum() > 0 and a[1].any()
    b = run(t, N, T, True); print(name, len(which), "blocks:", same(a, b), "bytes that differ: %d of %d" % ((a[1] != b[1]).sum(), a[1].numel())); assert all(same(a, b)), name
    c = run(t, N, T, False); assert all(same(a, c)), name + ", the index kept"
    write(text)
near = torch.arange(1, nb + 2, device=d); write(near); x = run(near, 0, T, True); assert all(same(x, run(near, N, T, True)) + same(x, run(near, N, T, False))), "nothing in RAM"; write(text)
# a block keeps its mark when it loses its lower bits: the index stays, and copies in the pool are not mixed up
hia_ram.whole = N; c = hia.Cache(k, v, ks, vs, text.int()); m = hia.marks(c, text); t = shorten(far); assert (hia.marks(c, t) == m).all() and (m != 0).any(1).all()
# what is pruned (never what the prompt is still writing, the last T cells): the same as if all planes were there and the kernels were told not to open these blocks. Its other places hold something else
hia_ram.first, hia_ram.whole = F, N; write(text); t = shorten(far[::2], "all"); some = t[far[::2]].long() - N; old_ = some[far[::2] < (cells - T) // bs]; gone = old_[torch.randperm(len(old_), device=d)[: len(some) // 3]]; mask = torch.zeros(nb, dtype=torch.bool, device=d); mask[far[::2][(some[:, None] == gone).any(1)]] = True
real, up = (hia.pruned, hia.openable), hia.Index.update; told = lambda c, n: mask[:n]
def update(self, c, n):
    hia.pruned = real[0]; r = up(self, c, n); self.gone = mask[: n // bs]; hia.pruned = told
    w = (mask[: n // bs].nonzero() * 7 + torch.arange(7, device=d)).view(-1); x = H.pack(self.sub[w], self.scl[w], self.cnt[w], self.mean[w], torch.zeros(len(w) // 7, bs, dtype=torch.uint8, device=d)); self.sub[w], self.scl[w], self.cnt[w], self.mean[w] = H.unpack(x, bs); return r      # sums up what is there, as short as it is kept
hia.Index.update = update; hia.pruned, hia.openable = told, lambda c, n: int((~mask[:n]).sum()) * 7; hia_ram.scores = hia_ram.Scores(N, 1, torch.device(d)); a = run(t, N, T, True); n1 = hia_ram.scores.t.clone(); (hia.pruned, hia.openable), hia.Index.update = real, up; hia_ram.scores.t.zero_()
new = at.clone(); new[gone, :H.K_HI] = -1; new[gone, H.K_LO] = -1; old = at[gone].long(); two = gone[1::2]; new[two, H.K_HI] = new[gone[::2][: len(two)], H.K_HI]; new[two, H.V_LO] = -2      # two share a place
todo = torch.stack([-1 - gone, 2 * new[gone, H.K_HI].long() - 1 - new[gone, H.V_LO]], 1); H.carry(flat.view(torch.uint8), bs, ([], todo), at, (gone, new[gone]), hia.summaries)
flat.view(-1, H.PLANE)[torch.tensor(sorted(set(old.view(-1).tolist()) - set(new[gone, H.K_HI].tolist())), device=d)] = 77; assert (hia.pruned(hia.Cache(k, v, ks, vs, t.int()), nb) == mask).all() and mask.sum() == len(gone)
b = run(t, N, T, True); print("pruned", len(gone), "of", nb, "blocks:", same(a, b), "chunks counted:", int(n1.sum()), int(hia_ram.scores.t.sum())); assert all(same(a, b)) and hia_ram.scores.t.equal(n1) and not n1[0, N + gone].any(); assert all(same(a, run(t, N, T, False))), "the index kept"; hia_ram.scores = None; write(text); t = shorten(far)
# both ways to fill the pool, at every place of a block
hia_ram.POOL = 96; hia_ram.first = F; hia._pools.clear(); p = hia.Pool(k, F, 96); c = hia.Cache(k, v, ks, vs, t.int()); all = hia.pages(k, 64 * H.CELL); step1 = k.stride(0) // p.unit
for hold in (False, True):
    for x in torch.randperm(nb * 7, device=d).split(300):
        m = p.load(c, x, hold=hold); at = m.table[x].long(); at = at // step1 * 7 + at % step1 // (64 * H.CELL // p.unit); src = text[x // 7].long() * 7 + x % 7
        g, w = (all[y // 7, y % 7].view(torch.int64) for y in (at, src)); assert (g == w).all(), hold
        if hold: p.release()
print("ok")
