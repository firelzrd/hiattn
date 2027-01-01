# What is left of a pruned block (overlay/hia/hia_planes.py) is used like that of any other, and its chunks are never opened, by prompts (hia.py) or
# by generation (hia_gen.py). The real code around the kernels, whose results are made up here. No GPU, no vLLM.
import os, sys, types, torch
os.environ.update(VLLM_HIA_PP_MIN="4096", VLLM_HIA_PP_READ="16,64", VLLM_HIA_TG="4096,60,128,8", VLLM_HIA_TG_SLOTS="1", VLLM_HIA_RAM="1", VLLM_HIA_RAM_POOL="4", VLLM_HIA_SCORES="/tmp/hia_scores_%d" % os.getpid()); os.environ.pop("VLLM_HIA_RAM_MODE", None)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"); sys.path.insert(0, D)
import hia, hia_planes as P, hia_ram
for m in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.attention", "vllm.v1.attention.ops"): sys.modules.setdefault(m, types.ModuleType(m)).__path__ = []
for m, x in (("core", dict(hia_planes=P, hia_ram=hia_ram)), ("attention.ops", dict(hia=hia))):
    for k, v in x.items(): setattr(sys.modules["vllm.v1." + m], k, v); sys.modules["vllm.v1.%s.%s" % (m, k)] = v
import hia_gen
torch.manual_seed(0); torch.set_grad_enabled(False); bs, N, E, T, C = 448, 30, 40, 20, 64; V_HI, V_LO, K_HI, K_LO = range(4); d = torch.device("cpu")
def layer():
    mem = torch.zeros(N, 4 * P.PLANE, dtype=torch.uint8); x = torch.randn(N, bs, 2, 128); s = x.abs().amax(-1) / 127; c = mem.view(torch.int8).as_strided((N, bs, 2, 132), (4 * P.PLANE, 264, 132, 1)); f = mem.view(torch.float32).as_strided((N, bs, 2, 33), (P.PLANE, 66, 33, 1))
    c[..., :128] = (x / s[..., None]).round().to(torch.int8); f[..., 32] = s; return mem, c[:, :, :1], c[:, :, 1:], f[:, :, :1, 32], f[:, :, 1:, 32]
L = [layer() for _ in range(2)]; P.all_places = torch.full((2, E, 4), -1, dtype=torch.int32); hia_ram.whole, hia_ram.first = N, 0
for i, (_, k, *_) in enumerate(L): P.places[k.data_ptr()] = P.all_places[i]; P.layer[k.data_ptr()] = i
cache = lambda i, table: hia.Cache(*L[i][1:], table)
table = torch.randperm(N)[:T].int(); thin = torch.arange(2, T - 2); names = torch.randperm(E)[: len(thin)]; text = table.clone(); text[thin] = (N + names).int(); cells = T * bs
assert hia.pruned(cache(0, table), T) is None and hia.openable(cache(0, table), T) == T * 7
def index(i, t): x = hia.Index(); x.update(cache(i, t), cells); return x
def parts(x): return x.sub[: T * 7], x.scl[: T * 7], x.cnt[: T * 7], x.mean[: T * 7]
gone = [[], []]; before = []
for i in (0, 1):                                           # into planes, where they are; then some lose all but their summaries, others in each layer
    b = table[thin].long(); at = 4 * b[:, None] + torch.arange(4); P.carry(L[i][0], bs, (torch.stack([-1 - at.view(-1), at.view(-1)], 1), []), P.all_places[i], (names, at.int()))
    x = index(i, text); before.append((x, [y.clone() for y in parts(x)])); g = gone[i] = torch.randperm(len(thin))[: 5 + 3 * i].sort()[0]; own = at[g].clone(); at[g, V_HI] = at[g, V_LO] = at[g, K_LO] = -1; two = g[1::2]; at[two, K_HI] = at[g[::2][: len(two)], K_HI]; at[two, V_LO] = -2      # two share a place
    P.carry(L[i][0], bs, ([], torch.stack([-1 - names[g], 2 * at[g, K_HI] - 1 - at[g, V_LO]], 1)), P.all_places[i], (names, at.int()), hia.summaries); L[i][0].view(-1, P.PLANE)[torch.tensor(sorted(set(own.view(-1).tolist()) - set(at[g, K_HI].tolist())))] = 255      # others use those places
for i in (0, 1):
    p = hia.pruned(cache(i, text), T); assert p.nonzero()[:, 0].equal(thin[gone[i]]) and hia.openable(cache(i, text), T) == (T - 8) * 7
    x, was = before[i]; new = parts(index(i, text)); real = lambda m, k: m[:, k:k + 128].float() * m[:, k + 128:k + 132].contiguous().view(torch.float32)
    assert torch.equal(new[0], was[0]) and torch.allclose(new[1], was[1], rtol=6e-4) and torch.allclose(new[2], was[2]) and torch.equal(new[3][:, 132:], was[3][:, 132:]) and (real(new[3], 0) - real(was[3], 0)).norm() < 0.02 * real(was[3], 0).norm(), "a new index is not what it was before pruning"
    sig = x.sig.clone(); x.update(cache(i, text), cells); assert all(torch.equal(a, b) for a, b in zip(parts(x), was)) and x.sig.equal(sig), "an index that stayed has changed"
scores = hia_ram.Scores(N, 2, d); hia_ram.scores = scores; assert scores.t.shape[1] >= N + E
bad = lambda i: (N + names[gone[i]]).long()
def check(i, what, O):
    t = scores.t[i]; assert not t[bad(i)].any(), what + " opened a pruned block"; assert not scores.t[1 - i].any(), "counted for another layer"; assert t.sum() == O, (what, int(t.sum()), O)
    scores.t.zero_()
# generation. The kernels: the mass of chunks is largest where nothing may be opened
G = hia_gen; G.reset(d, 1); mass = [torch.rand(T * 7) + 9 * (hia.pruned(cache(i, text), T).repeat_interleave(7)) for i in (0, 1)]; now = [0]; hia.pool = lambda *a, **k: None; hia_ram.whole = N
def call(name, *a):
    if name == "g_choose_open": hia._scratch("gen_mass", 7 * T, torch.float32, d)[: 7 * T] = mass[now[0]]
G._call = call; real = hia_ram.whole
class Pool:                                                # stands for the copies of what is in RAM
    def seen(self, *a): pass
    def load(self, *a, **k): return types.SimpleNamespace(table=text, bs=bs, at=(0, 0, 0, 0))
hia.pool = lambda *a, **k: Pool(); known = {}
for i in (0, 1):
    now[0] = i; _, k, v, ks, vs = L[i]; l = types.SimpleNamespace(k=k, v=v, ks=ks, vs=vs, table=text[None], index=[None], whole=[None], q=torch.zeros(1, 16, 16, 128), scale=1.0, ids=None, room=G.ROOM, w=torch.zeros(256), sel=torch.zeros(1, 1), bias=torch.zeros(1, 1)); l.q = torch.zeros(1, 256, 128)
    rows = G.choose(l, cells, known=known); n = scores.t[i].sum(); check(i, "generation", min(G.OPEN, (T - 8) * 7)); last = rows if i == 0 else last; assert rows == last, "the layers of a choice have tables of the same size"
G.OPEN = 1000; known = {}; now[0] = 1; G.choose(l, cells, known=known); check(1, "generation that wants more than there is", (T - 8) * 7); hia.OPEN, asked = 16, []
# prompts
def scan(qs, keys, bias, lists, per, grp, scales=None): x = torch.rand(qs.shape[0], 256, lists.shape[1] * per // grp); asked.append(lists); return x + (9 * hia.pruned(cache(1, text), T).repeat_interleave(7 * per // grp) if lists.shape[1] * per // grp == T * 7 * (per // grp) and len(asked) % 2 == 1 and x.shape[2] == 7 * T * (per // grp) else 0)
hia.scan = scan; x = index(1, text); ids = torch.arange(T * 7, dtype=torch.int32)
hia.choose(torch.randn(2, hia.P, 16, 128, dtype=torch.bfloat16), cache(1, text), x, ids, cells, cells, 0.1)
t = scores.t[1]; assert t.any() and t.max() == 1 and not t[bad(1)].any() and not scores.t[0].any(), "a prompt opened a pruned block, or did not count once"
for _ in range(3): hia.choose(torch.randn(2, hia.P, 16, 128, dtype=torch.bfloat16), cache(1, text), x, ids, cells, cells, 0.1)
assert t.max() == 1, "prompts count once"
# when a chunk was opened last, by layer; what no one opened, when it was written
s = hia_ram.Scores(N, 2, d); go = lambda k: [s.step((), (), ()) for _ in range(k)]; go(5); s.step((), [3, 4], ()); go(4); s.add(0, torch.tensor([3, 3])); go(3); s.read(1, torch.tensor([4])); s.step([(3, N + 7)], (), [(4, 9)])
assert s.last[:, 3].tolist() == [10, 5] and s.last[:, 4].tolist() == [5, 13] and s.t[:, 3].tolist() == [2, 0], (s.last[:, 3:5], s.t[:, 3:5]); assert s.last[:, N + 7].tolist() == [10, 5] and s.last[:, 9].tolist() == [5, 13], "it stays with what a block holds"
s.fresh(torch.tensor([3])); assert s.last[0, 3] == s.at and not s.t[:, 3].any()
s = hia_ram.Scores(N, 2); w = hia_ram.Scores(N, 2, d); w.add(1, torch.tensor([5])); [w.step((), [6], ()) for _ in range(40)]; assert s.seen[0, 1, 5] == 1 and s.seen[1, :, 6].min() > 10, "the scheduler reads both"
# one memory for CPU and GPU: uma by itself, unless a mode is asked for
real = torch.cuda.get_device_properties
for one, asked, want in ((1, "", "uma"), (0, "", "quality"), (1, "speed", "speed"), (0, "uma", "uma")):
    torch.cuda.get_device_properties = lambda dev, one=one: types.SimpleNamespace(is_integrated=one); hia_ram.MODE = asked; hia_ram.tell(d); assert hia_ram.mode() == want, (one, asked)
torch.cuda.get_device_properties = real; os.remove(hia_ram.Scores.PATH + ".uma"); assert hia_ram.mode() == "uma"; hia_ram.MODE = ""; assert hia_ram.mode() == "quality"; os.remove(hia_ram.Scores.PATH)
print("pruned ok")
