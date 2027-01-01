# When memory is short long conversations are kept in planes of 4 bits, that move to RAM, are dropped, or leave their summaries (overlay/hia/hia_ram.py,
# hia_ladder.py). vLLM's own manager as in test_hia_order_cpu.py, and a memory in which every place holds a number that belongs to its text: does each
# request get the right blocks, whatever was moved, dropped, made whole or given away before? Needs the vLLM of the image, no GPU.
# Arguments: parts (0: one after the other; 1, 2: several at once, copies done at once or two steps late; 3: with little RAM, all of it in the middle of steps; 4: what the others meet seldom; 5: files; 6: of a length between).
import os, random, sys, time
PART = sys.argv[1] if len(sys.argv) > 1 else "0123456"; sys.argv[1:] = ["-"]
os.environ.update(VLLM_HIA_PP_MIN="61440", VLLM_HIA_PP_READ="384,2048", VLLM_HIA_SCORES="/tmp/hia_scores_%d" % os.getpid())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_hia_order_cpu as T
import numpy as np, torch, vllm.v1.worker.utils as W
from types import SimpleNamespace as N
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy as Copy
from vllm.v1.request import Request
H = T.H; B = T.B; n = 3234; L = 13; V_HI, V_LO, K_HI, K_LO = range(4)
assert H.LONG == 53248, H.LONG                         # what HIA can read, though generation is faster with it only from 61,440
def copy(caches, _, pairs):
    if pairs: a = [tuple(x) for x in pairs]; caches[0][:, [d for _, d in a]] = caches[0][:, [s for s, _ in a]].clone()
W.copy_kv_cache_blocks_inplace = copy
class Server:
    def __init__(self, short, late=0):
        H.SHORT4 = short; self.m = m = T.manager(2); m.get_computed_blocks = H.lookup(type(m).get_computed_blocks).__get__(m); self.q = q = m.block_pool.free_block_queue; self.vram = q.vram; self.mem = torch.zeros(L, n, 4, 2, dtype=torch.long); self.given = []; self.held = []; self.late = late; self.count = m.coordinator.hia_units
        H.whole = n if short else 0; H.halved.clear(); H.scores = H.Scores(n, L, torch.device("cpu")) if short else None; self.at = torch.full((L, H.entries(n), 4), -1); self.tab = {}; self.on = {}; self.todo = []; self.several = False; self.read = [0, 0, 0]
        give = m.block_pool.get_new_blocks
        def f(k): r = give(k); self.given += [b.block_id for b in r]; return r
        m.block_pool.get_new_blocks = f
        def work(o):
            for l in range(L):
                flat = self.mem[l].view(-1, 2); half = self.mem[l].view(-1); c, sums = (torch.as_tensor(y) for y in o["copies"][l]); src, to = c.unbind(1); x = flat[torch.where(src < 0, -1 - src, src)].clone(); a, b = sums.unbind(1); y = half[a.clamp(min=0)].clone(); i = (a < 0).nonzero()[:, 0]
                k = self.at[l, -1 - a[i], K_HI]; assert (k >= 0).all() and (self.at[l, -1 - a[i], V_HI] >= 0).all(), "to be pruned, but the workers do not have it"; assert (flat[k] % 4 == K_HI).all() and (flat[k] > 0).all(); y[i] = -flat[k, 0]; flat[to] = x; half[b] = y      # minus: summaries
                e, p = o["news"][l]; self.at[l, torch.as_tensor(e)] = torch.as_tensor(p).long()
        def again(pairs):
            for e, d in pairs:
                a = self.at[:, e - n]; assert (a[:, [V_HI, K_HI]] >= 0).all(), "only summaries are left of what is to be whole"; v = self.mem[..., 0].reshape(L, -1).gather(1, a[:, [K_HI]]) // 4; self.mem[:, d] = (v * 4 + torch.arange(4))[..., None]
        def rename(rid, g, i, x): assert rid in self.tab, "the runner does not know this request"; self.tab[rid][g][i] = x; return True
        def update(out): self.mem[:, out.new_block_ids_to_zero] = 0; copy([self.mem], n, out.kv_cache_block_copies)
        self.run = H.saved(update, lambda: [self.mem], lambda: n, work, again, rename)
    def step(self):
        """What the scheduler sends after it has given out blocks, and the runner does with it; the blocks of copies are free `late` steps later."""
        q = self.q; pairs, held = self.m.take_kv_cache_block_copies(); pairs = [Copy(*x) for x in pairs]; held = list(held)
        more = q.copies(pairs); pairs += [Copy(a.block_id, b.block_id) for a, b in more]; held += [b for _, b in more]
        if self.late < 0: self.m.block_pool.free_blocks(held)      # as vLLM does without steps in flight: before the workers hear of the copies
        self.run(N(new_block_ids_to_zero=sorted(set(self.given)), kv_cache_block_copies=pairs, hia=q.orders() if q.lad is not None else None)); self.given = []; self.held.append(held if self.late >= 0 else [])
        if q.lad is not None and random.random() < 0.05: q.lad.check(); assert (self.at.numpy() == q.lad.at).all(), "the workers look elsewhere"
        if H.scores is not None: q.scores.seen[:] = H.scores.all.numpy()      # what the workers write now and then
        while len(self.held) > max(self.late, 0): self.m.block_pool.free_blocks(self.held.pop(0))
        for rid in self.on:                                # new blocks are sent as they come
            t = self.tab.setdefault(rid, [[] for _ in range(5)]); now = [[b.block_id for b in m.req_to_blocks.get(rid, ())] for m in self.m.coordinator.single_type_managers]
            for g in range(5): t[g] += now[g][len(t[g]):]
            assert t[3] == now[3], "the runner has other blocks than the scheduler"
        assert {r for r, t in self.tab.items() if max(t[3], default=0) >= n and r in self.on} <= self.q.live, "in planes, but not read by HIA"
    def tag(self, r, i, size=B): return int.from_bytes(bytes(r.block_hashes[(i + 1) * size // T.D - 1])[:6], "little") + 1
    def start(self, tokens):
        r = Request("s%d" % random.getrandbits(60), list(tokens), SamplingParams(max_tokens=999), None, block_hasher=T.hasher); m = self.m; self.todo or H.before(self.q, True); blocks, hit, r.shared_prefix_boundary = m.get_computed_blocks(r); at = hit
        while at < len(tokens):
            k = min(T.CHUNK, len(tokens) - at); new = at == hit
            if not new:
                if any(x[0] is r for x in self.todo): self.flush()      # one piece per request and step
                if not self.todo: H.before(self.q, True)
            got = H.ask(self.q, r, lambda: m.allocate_slots(r, k, hit if new else 0, blocks if new else None, num_lookahead_tokens=15))
            if got is None: self.flush(); assert False, "no room"
            self.on[r.request_id] = r; at += k; r.num_computed_tokens = at; self.todo.append((r, hit if new else at - k, at))
            if not self.several or random.random() < 0.5: self.flush()      # else the next request gets its blocks in the same step
            yield r, hit
        self.flush(); self.check(r); yield r, hit
    def flush(self):                                       # the step runs
        self.step(); todo, self.todo = self.todo, []
        for x in todo: self.write(*x)
    def write(self, r, a, z):
        for j, x in enumerate(self.m.coordinator.single_type_managers):
            for i, b in enumerate(x.req_to_blocks[r.request_id][:z // x.block_size]):
                if not b.is_null and i >= a // x.block_size:
                    assert b.block_id < n, "writes into planes"; self.mem[:, b.block_id] = ((self.tag(r, i, x.block_size) * 8 + j) * 4 + torch.arange(4))[:, None]
                    if H.scores is not None and j == 3: H.scores.t[:, b.block_id] = self.reads(r, i); H.scores.last[:, b.block_id] = self.opened(r, i)
    def reads(self, r, i): x = self.tag(r, i); return torch.tensor([(x >> l) % 1000 >> (x >> l + 9) % 10 for l in range(L)], dtype=torch.int32)      # as if opened so often, differently by layer
    def opened(self, r, i): return self.reads(r, i) * 7 + 1 << 5      # and then
    def check(self, r):
        for j, x in enumerate(self.m.coordinator.single_type_managers):
            blocks = x.req_to_blocks[r.request_id][:r.num_computed_tokens // x.block_size]; plain = [(i, b.block_id) for i, b in enumerate(blocks) if not b.is_null and b.block_id < n]; thin = [(i, b.block_id - n) for i, b in enumerate(blocks) if b.block_id >= n]
            if plain: v = torch.tensor([(self.tag(r, i, x.block_size) * 8 + j) * 4 for i, _ in plain]); assert (self.mem[:, [b for _, b in plain]] == (v[None, :, None] + torch.arange(4))[..., None]).all(), "a block of group %d holds something else" % j
            if H.scores is not None and j == 3 and blocks:
                for i, b in random.sample(list(enumerate(blocks)), min(9, len(blocks))): assert (H.scores.t[:, b.block_id] == self.reads(r, i)).all() and (H.scores.last[:, b.block_id] == self.opened(r, i)).all(), "the count of reads was left behind"
            if not thin: continue
            assert j == 3 and r.request_id in self.q.live and len(self.q.live) <= H.SLOTS and r.num_computed_tokens >= H.LONG and max(i for i, _ in thin) < r.num_computed_tokens // B, "nobody can read these planes"
            a = self.at[:, [x for _, x in thin]]; v = torch.tensor([(self.tag(r, i) * 8 + j) * 4 for i, _ in thin])[None, :, None] + torch.arange(4); m = self.mem.view(L, -1, 2)[torch.arange(L)[:, None, None], a.clamp(min=0)]; gone = a[..., V_HI] < 0; mine = m[..., K_HI, :].gather(2, (-1 - a[..., V_LO:V_LO + 1]).clamp(0, 1))[..., 0]
            assert ((m == v[..., None]).all(3) | (a < 0))[~gone].all() and (a[~gone][:, [V_HI, K_HI]] >= 0).all(), "a plane holds something else"; assert (mine == -v[..., K_HI].expand(L, -1))[gone].all(), "summaries of something else"
            self.read[0] += int((~gone & (a[..., V_LO] >= 0)).sum()); self.read[1] += int((~gone & (a[..., V_LO] < 0)).sum()); self.read[2] += int(gone.sum())
            assert not gone[:, [i == 0 for i, _ in thin]].any(), "the first block was pruned"
    def end(self, r): self.flush(); self.check(r); self.leave(r)
    def leave(self, r): self.flush(); r.status = 6; self.on.pop(r.request_id, None); self.tab.pop(r.request_id, None); self.m.free(r)
    def whole(self):
        while self.held: self.m.block_pool.free_blocks(self.held.pop(0))
        q = self.q; assert not q.live and not q.runs, (q.live, q.runs); assert self.m.reset_prefix_cache() and not q.when and not q.kept and not q.idle; ids = [b.block_id for b in q.get_all_free_blocks()]; assert len(ids) == len(set(ids)) == n - H.POOL - 1, "%d blocks are free" % len(ids)
def one(s, tokens):
    for r, hit in s.start(tokens): pass
    s.end(r); return hit
def rounds(short, chats, length, k=3):
    random.seed(5); t = time.time(); s = Server(short); talk = [T.text(length + 448 * i) for i in range(chats)]; again = 0
    for j in range(k):
        for i in range(chats): hit = one(s, talk[i]); again += (j > 0) * max(len(talk[i]) - 900 - hit, 0); talk[i] += T.text(700)
    d = s.q.lad and dict(s.q.lad.done); s.whole(); print("%2d chats of %d, %s: %7d tokens read again in %d rounds, %s %s; items read with 8 bits, 4 bits, only summaries: %s, %.0f s" % (chats, length, "planes, " + H.MODE if short else "as before", again, k - 1, s.count, d or "", s.read, time.time() - t), flush=True); return again, s
if "6" in PART:                                            # long enough for HIA to read, though full attention is a little faster at this length: they are kept too
    a, s = rounds(64, 18, 56000); assert a <= 18 * B * 2 and not s.count["killed"] and s.count["planes"], "conversations were lost"; b, _ = rounds(0, 18, 56000); assert b > 500000, "no gain"      # 20 are too many: with 4 bits one takes about 110 blocks, 47 of them windows that never shrink
if "0" in PART:                                            # one after the other
    a, s = rounds(64, 1, 80000); assert not s.count["planes"] and a < 2 * B, "changed although there is room"
    for chats, some in ((8, 1), (12, 1), (16, 1)):         # RAM and VRAM hold 7 whole ones
        a, s = rounds(64, chats, 130000); assert not some or a <= chats * B * 2 and not s.count["killed"], "conversations were lost"; assert s.count["planes"]
    assert s.read[2] or H.MODE == "uma", "nothing was pruned"; b, _ = rounds(0, 12, 130000); assert b > 1000000, "no gain"
def mix(seed, late, steps, rough=False):                   # several at once, with common beginnings, some given up in the middle. rough: more than there are slots, with little RAM; every second time nothing is made free before a step
    random.seed(seed); t = time.time(); s = Server(random.choice((32, 64, 200)), late); s.several = True; s.q.rest = 1 << 40 if rough and seed % 2 else 0; common = [T.text(k) for k in (30000, 90000)]; talk = [random.choice(common) + T.text(random.randrange(3000, 120000)) for _ in range(18)]; on = {}; full = 0
    if rough:                                              # much less RAM
        s.q.wide = s.q.still = True; less = [b for _ in range(5) for b in s.m.block_pool.get_new_blocks(280)]; s.q.wide = s.q.still = False
    for _ in range(steps):
        if len(on) < (6 if rough else 3):
            i = random.choice([i for i in range(18) if i not in on])
            if rough and random.random() < 0.3: talk[i] = random.choice(talk)[:random.choice((45000, 80000))] + T.text(2000)      # goes on from somewhere in the middle
            on[i] = [s.start(talk[i]), None]
        i = random.choice(list(on)); g = on[i]
        try: g[1], hit = next(g[0]); done = False
        except StopIteration: done = True
        except AssertionError as e:
            if str(e) != "no room": raise
            full += 1; done = None
        if done is None or (g[1] is not None and not done and random.random() < 0.02):
            r = g[1]; del on[i]
            if r is not None: s.leave(r)
            H.before(s.q, True); s.step()
        elif done: s.end(g[1]); del on[i]; talk[i] = talk[i] + T.text(random.randrange(100, 3000)) if len(talk[i]) < 230000 else random.choice(common) + T.text(5000)
    for g in on.values():
        if g[1] is not None: s.leave(g[1])
    s.step(); rough and s.m.block_pool.free_blocks(less); s.whole(); print("mix %d, blocks free %d steps late: ok, %d times no room, %s, items read with 8 bits, 4 bits, only summaries: %s, %.0f s" % (seed, late, full, s.count, s.read, time.time() - t), flush=True); return s
for p, late in (("0", -1), ("1", 0), ("2", 2)):
    if p in PART: x = [mix(k, late, 400) for k in range(3)]; assert sum(s.count["planes"] for s in x) and (sum(s.count["whole"] for s in x) or H.MODE != "quality"), "nothing went into planes or became whole"
if "3" in PART: x = [mix(10 + k, k % 3, 600, True) for k in (range(3) if "a" in PART else range(3, 6) if "b" in PART else range(6))]; assert sum(s.count["planes"] for s in x) and sum(s.read[2] for s in x), "nothing was pruned"
if "4" in PART:                                            # what the others meet seldom
    random.seed(3)
    def prune(s):                                          # what is long goes into planes and loses all but its summaries
        while s.q.lad.wholes(0, 1000) or s.q.lad.wholes(1, 1000): s.q.dry = [False, False]
        s.step(); d = s.q.lad; d.keep = 9
        for l in range(L): d.prune(l, 1 << 30)
        s.step(); assert d.pruned.sum() > 100 * L
    def pruned(k):                                         # so many conversations that have blocks with only their summaries left
        s = Server(64); t = [T.text(70000 + 448 * i) for i in range(k)]
        for x in t: one(s, x)
        s.q.rest = 1 << 40; prune(s); return s, t
    s = Server(64); base = T.text(45000); t = [base + T.text(45000) for _ in range(3)]; hits = [one(s, x) for x in t]; assert hits[2] > 40000, hits; assert one(s, base + T.text(2000)) > 40000
    g = s.start(t[0] + T.text(20000)); r, hit = next(g); r, _ = next(g); H.before(s.q, True); s.q.rest = 1 << 40; assert hit > 80000; prune(s)      # it runs
    for r, _ in g: pass
    s.end(r); assert one(s, base + T.text(2000)) > 40000, "what short conversations share was pruned"; assert one(s, t[0] + T.text(20500)) > 80000 and s.read[2]; s.whole(); print("a short beginning that several share stays")
    s, t = pruned(6); on = [s.start(x + T.text(9000)) for x in t]; first = []
    for i, g in enumerate(on):
        try: first.append(next(g)[0]); assert i < H.SLOTS, "more requests read planes than there are slots"
        except AssertionError as e: assert i >= H.SLOTS and str(e) == "no room", e
    for g in on[: H.SLOTS]:
        for r, hit in g: pass
        assert hit > 69000; s.end(r)
    for x in t[H.SLOTS:]: assert one(s, x + T.text(9000)) > 69000
    s.whole(); print("more requests than slots: they wait")
if "5" in PART:                                            # files (hia_keep.py): only whole blocks are written, and nothing is read into places that planes have not left yet
    import hia_keep as K, tempfile, logging
    import vllm.v1.core; vllm.v1.core.hia_ram = sys.modules["vllm.v1.core.hia_ram"] = H
    random.seed(4); s = Server(64); files = {}; K.DIR = tempfile.mkdtemp(); K.weights, K.block_bytes = (lambda c: "w"), (lambda c: 1); log = logging.getLogger("keep")
    def rpc(f, args):
        if f is K.write: files[args[0]] = s.mem[:, args[1]].clone(), s.q.scores.seen[:, :, args[1]].copy(); assert max(args[1]) < n
        elif f is K.read: x = files[args[0]]; s.mem[:, args[2]] = x[0][:, args[1]]; H.scores.all[:, :, args[2]] = torch.as_tensor(x[1][:, :, args[1]])
        else: assert f is H.now; f(None, *args)
        return [""]
    core = N(scheduler=N(kv_cache_manager=s.m, block_size=B), model_executor=N(collective_rpc=rpc), vllm_config=N(parallel_config=N(world_size=1)))
    def split():
        s.q.dry = [False, False]
        while s.q.lad.wholes(0, 1000) or s.q.lad.wholes(1, 1000): s.q.dry = [False, False]
        s.step()
    base = T.text(90000)      # shared, so that it stays in planes while a request has whole blocks of the same
    for _ in range(3): one(s, base + T.text(9000))
    split(); first = Request.__init__
    def init(self, *x, **k): first(self, *x, **k); self.hia_save = "a"
    Request.__init__ = init; a = base + T.text(3000); g = s.start(a)
    for r, hit in g: pass
    Request.__init__ = first; s.check(r); assert not s.q.live and (hit > 80000 and s.count["whole"] > 150 or H.MODE == "uma"), (hit, s.count); split(); K.save(core, r, log); s.leave(r); assert files, "not saved"      # uma has pruned them by now, so they are read again
    assert s.m.reset_prefix_cache(); s.step(); talk = [T.text(130000) for _ in range(11)]
    for x in talk: one(s, x)
    s.q.scores.seen[:] = H.scores.all.numpy(); s.q.wide = s.q.still = True; less = s.m.block_pool.get_new_blocks(s.q.unused(0) + s.q.unused(1) - 60); s.q.wide = s.q.still = False; s.step(); was = dict(s.q.lad.done), s.count["killed"]
    K.load(core, "a", log); s.given = []; s.step(); assert was != (s.q.lad.done, s.count["killed"]), "nothing had to move: tests nothing"; s.m.block_pool.free_blocks(less)
    x = one(s, a + T.text(500)); assert x > 89000, "not loaded"; hits = [one(s, x + T.text(300)) for x in talk[2:]]; assert min(hits) > 129000 and s.read[0] + s.read[1], hits; print("files: ok", s.count)
os.path.exists(H.Scores.PATH) and os.remove(H.Scores.PATH); print("short ok")
