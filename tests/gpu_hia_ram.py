# HIA with the pool for blocks in RAM (overlay/hia/hia.py, Pool) must give exactly what direct reads give, also after blocks were written
# again. A random cache; "RAM" is only a block number here. Run inside the image with overlay/hia mounted and VLLM_GATTN_LIB set.
import os, types, torch
os.environ.update(VLLM_HIA_PP_MIN="4096", VLLM_HIA_PP_READ="48,128", VLLM_HIA_TG="4096,64,256,8", VLLM_HIA_TG_SLOTS="2", VLLM_HIA_TG_LAYERS="1", VLLM_HIA_RAM_POOL="96", VLLM_HIA_RAM_NEAR="0")
from vllm.v1.attention.ops import gattn, hia, hia_gen
from vllm.v1.core import hia_ram
from vllm.vllm_flash_attn import flash_attn_varlen_func as flash
torch.set_grad_enabled(False); torch.manual_seed(0); d = "cuda:0"; bs, N, cells, T = 448, 400, 60000, 1000
room = torch.zeros(N * 131072, dtype=torch.int8, device=d)      # as in vLLM: 448 cells of 264 bytes, and room up to the next block
raw = room.as_strided((N, bs, 2, 132), (131072, 264, 132, 1)); f = room.view(torch.float32).as_strided((N, bs, 2, 33), (32768, 66, 33, 1))
topics = torch.randn(200, 128, device=d)
def write(blocks):                                         # keys in runs about the same thing, so that the choices differ between the rows
    n = len(blocks) * bs; K = topics[torch.randint(200, (n // 16,), device=d)].repeat_interleave(16, 0) + 0.5 * torch.randn(n, 128, device=d); V = torch.randn(n, 128, device=d)
    for i, x in enumerate((K, V)):
        c, s = hia.int8(x); raw[blocks, :, i, :128] = c.view(-1, bs, 128); f[blocks, :, i, 32] = s.view(-1, bs)
k, v = raw[:, :, :1], raw[:, :, 1:]; ks, vs = f[:, :, :1, 32], f[:, :, 1:, 32]
free = torch.cat([torch.arange(1, 104), torch.arange(200, N)]).to(d); order = free[torch.randperm(len(free), device=d)[: cells // bs + 1]];     # 104 to 199: the pool
table = order.int()[None]; write(order)
q = (topics[torch.randint(200, (T, 16), device=d)] * 0.6 + torch.randn(T, 16, 128, device=d)).to(torch.bfloat16)
hia_gen.reset(torch.device(d), 1); hia_gen.layer(k, v, ks, vs, table, None, 0.1); L = next(iter(hia_gen._layers.values()))
def run(first, n, rows, clear=True):
    hia_ram.first = first
    if clear: hia._index.clear(); L.index[0] = L.whole[0] = None
    out = torch.zeros_like(q[:rows]); hia.prompt(q[:rows], hia.Cache(k, v, ks, vs, table[0]), out, n, 0.1, flash); hia_gen.keep(k, q[:rows], 0); L.sel.zero_(); L.bias.zero_()
    a = hia_gen.choose(L, n); return out, L.sel[0].clone(), L.bias[0].clone(), a
def same(a, b): return [bool((x == y).all()) if torch.is_tensor(x) else x == y for x, y in zip(a, b)]
def check(name, n, rows, clear=True):
    hia_ram.first = 0; assert all(same(run(0, n, rows, clear), run(0, n, rows, clear))), "two direct runs differ"
    a = run(0, n, rows, clear); assert a[0].isfinite().all() and a[0].abs().sum() > 0 and a[1].any()
    b = run(200, n, rows, clear); p = next(iter(hia._pools.values())); s = same(a, b); print(name, s, "last load: %d chunks from RAM, pool in use %d of %d" % (p.reads, (p.owner >= 0).sum(), p.n)); assert all(s), name
    o = p.owner[p.owner >= 0]; assert len(o.unique()) == len(o) and (p.where[o] == (p.owner >= 0).nonzero()[:, 0]).all() and p.held == 0
check("first", cells, T); check("again", cells, T); check("few rows", cells, 20); check("shorter", cells - 9000, T)
write(order[:60]); check("blocks written again", cells, T); write(order[100:]); check("the newest blocks written again", cells, T, clear=False)
table[0] = table[0][torch.randperm(table.shape[1], device=d)]; check("another order, the index kept", cells, T, clear=False)
hia_ram.POOL = 8; hia._pools.clear(); check("a pool that is too small", cells, T)
# a step with rows of a generation, a prompt, and two more generations: the same as each by itself
hia_ram.first = 200; hia_ram.POOL = 96; hia._pools.clear(); hia._index.clear(); L.saved.clear(); impl = types.SimpleNamespace(sliding_window=(-1, -1), num_heads=16, num_kv_heads=1, head_size=128, sinks=None, alibi_slopes=None, logits_soft_cap=0, chunk_lookback=-1)
tabs = torch.stack([table[0], table[0].roll(3), table[0].roll(7), table[0].roll(11)]); size, lens = [6, 900, 5, 16], [30000, cells, 50000, 20000]; at = [0]
for x in size: at.append(at[-1] + x)
hia_gen.parts = [(at[i], at[i + 1], lens[i], i == 1, "r%d" % i) for i in range(4)]; qs = q[: at[-1]]; out = torch.zeros_like(qs); starts, ln = torch.tensor(at, dtype=torch.int32, device=d), torch.tensor(lens, dtype=torch.int32, device=d)
assert gattn.mixed(impl, qs, k, v, out, ks, vs, tabs, starts, ln, 0.1); assert L.saved == {0, 1, 2, 3}, L.saved
for s in (0, 1): n = size[s]; assert (L.q[s][: min(n, 16)] == (qs[at[s]: at[s + 1]].flip(0) if s else qs[: n])[:16]).all(), "queries of sequence %d" % s
for s in range(4):
    a, b = at[s], at[s + 1]; one = torch.zeros_like(qs[a:b]); z = torch.tensor([0, b - a], dtype=torch.int32, device=d)
    if s == 1: hia._index.clear(); hia_gen.parts = None; gattn.prompt(qs[a:b], k, v, one, ks, vs, tabs[s: s + 1], z, lens[s], 0.1, 0)
    else: gattn.run(qs[a:b], k, v, one, ks, vs, tabs[s: s + 1], z, ln[s: s + 1], 0.1, 0)
    e = ((one.float() - out[a:b].float()).norm() / one.float().norm()).item(); print("sequence %d of a mixed step: difference %.1e" % (s, e)); assert e < 5e-3
# short conversations: whole blocks in RAM are read from copies, which must not be seen in any value
hia_ram.first = 200; hia_ram.POOL, hia_ram.NEAR = 96, 60; whole = 60; base = torch.stack([table[0][:whole + 1], table[0][20: 21 + whole]]); far = (base[:, :whole] >= 200).sum(1).tolist(); near = hia_gen.Near(200, 104, 60)
lens2 = torch.tensor([whole * bs + 100, whole * bs + 30], dtype=torch.int32, device=d); st = torch.tensor([0, 16, 32], dtype=torch.int32, device=d); L.k = k
def full(t): out = torch.zeros_like(q[:32]); gattn.run(q[:32], k, v, out, ks, vs, t, st, lens2, 0.1, 0); return out
def step(rows): t = base.clone(); near.step([L], t, rows); return t
hia_ram.first = 0; hia_gen.ON = False; want = full(base); assert want.isfinite().all() and want.abs().sum() > 0
for name, rows in (("part of the blocks", [(0, "a", 30), (1, "b", 20)]), ("grown", [(0, "a", whole), (1, "b", 40)]), ("one block less for a moment", [(0, "a", whole - 1), (1, "b", 40)]), ("begun anew", [(0, "a", 10), (1, "c", whole)]), ("one ended", [(1, "c", whole)])):
    t = step(rows); got = full(t); mine = [x for _, m in near.of.values() for x in m]; moved = (t != base).sum().item()
    print("short, %s: same %s, %d blocks read from copies, %d of them free" % (name, bool((got == want).all()), moved, len(near.free))); assert (got == want).all() and moved > 0
    assert sorted(mine + near.free) == list(range(104, 164)) and set(near.of) == {r for _, r, _ in rows} and all(104 <= x < 164 for x in t[t != base].tolist())
old = base[1, :whole][base[1, :whole] >= 200][:5].long(); step([]); write(old); want = full(base); assert (full(step([(1, "d", whole)])) == want).all(), "blocks written for another request"
# the pool goes on with what is not lent, and gets everything back
hia_ram.NEAR = 0; near.step([L], base.clone(), []); assert not hia._lent and len(near.free) == 60; hia._pools.clear(); hia_ram.first = 200; hia_gen.ON = True
def pools(lent): p = next(iter(hia._pools.values())); s = p.slots(range(104, 200)); f = (p.used[s] == 1 << 61).view(-1, p.per); assert p.lent == lent * p.per == f.sum() and (p.owner[s].view(-1, p.per)[f] == -1).all(), (p.lent, lent)
hia._index.clear(); check("pool, nothing lent", cells, T); pools(0)
step([(0, "a", 30), (1, "b", 20)]); n = len(hia._lent); assert n > 0; pools(n); check("pool, %d blocks lent" % n, cells, T, clear=False); pools(n)
hia._pools.clear(); check("a new pool, %d blocks lent" % n, cells, T); pools(n)
step([(1, "b", 20)]); pools(len(hia._lent)); step([]); pools(0); check("pool, all given back", cells, T, clear=False); pools(0)
# a pool that must drop chunks all the time: each view holds the bytes of its chunks, whichever way they were loaded
hia_ram.POOL = 24; p = hia.Pool(k, 200, 24); c = hia.Cache(k, v, ks, vs, table[0]); n = len(table[0]) * p.per; all = hia.pages(k, 64 * hia.CELL).view(torch.float64).view(torch.int64); step1 = k.stride(0) // p.unit; reads = []
for i in range(300):
    x = torch.randperm(n, device=d)[: int(torch.randint(1, 160, (1,)))] if i % 3 else torch.arange(i, i + 90, device=d); hold = i % 7 == 5; m = p.load(c, x, hold=hold); reads.append(int(p.reads)); assert m is not None, i
    at = m.table[x].long(); at = at // step1 * 7 + at % step1 // (64 * hia.CELL // p.unit); src = table[0][x // 7].long() * 7 + x % 7
    assert (at < 1400).all() and (all[at // 7, at % 7] == all[src // 7, src % 7]).all(), i
    o = p.owner[p.owner >= 0]; assert len(o.unique()) == len(o) == (p.where >= 0).sum() and (p.where[o] == (p.owner >= 0).nonzero()[:, 0]).all(), i
    if hold: p.release()
print("small pool: %d to %d chunks from RAM per load" % (min(reads), max(reads))); assert min(reads) < 20 < max(reads)
print("ok")
