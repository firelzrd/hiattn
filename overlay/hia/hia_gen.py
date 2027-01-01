# HIA for generation, layers with global attention. Every EVERY steps of a request, outside the captured graph, each layer
# chooses from the queries of the last step: the clusters of 8 cells to read exactly, and the means of all chunks of 64 cells for the
# rest. They are copied into a table of the request, one of SLOTS per layer. The kernels in the graph read that table and all cells after
# the last whole block. Requests without a table read everything.
import ctypes as CT, os, numpy as np, torch
from vllm.v1.attention.ops import hia
from vllm.v1.core import hia_ram
class SelArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("k", "v", "ks", "vs", "table", "mean", "left", "open", "read", "mass", "z", "w", "ctl")] + [("O", CT.c_int)] + \
               [(n, CT.c_void_p) for n in ("sel", "bias")] + [(n, CT.c_longlong) for n in ("kb", "kslot", "sb", "sslot")] + [(n, CT.c_int) for n in ("bs", "chunks", "R", "rows")]
_lib = None
def _call(name, *a):
    global _lib
    if _lib is None:
        _lib = CT.CDLL(os.environ["VLLM_GATTN_LIB"]); P = CT.c_void_p
        _lib.g_choose_open.argtypes = [P] * 4; _lib.g_choose_read.argtypes = [P] * 3; _lib.g_choose_put.argtypes = [P, CT.c_int, P]
    assert getattr(_lib, name)(*a, torch.cuda.current_stream().cuda_stream) == 0
# cells from which it is used (0: never), chunks opened, clusters read, steps between choices
MIN, OPEN, READ, EVERY = (int(x) for x in os.environ.get("VLLM_HIA_TG", "0,768,4096,8").split(","))
ROOM = max(READ, int(os.environ.get("VLLM_HIA_TG_MAX", "0")))     # the most clusters there is room for; fixed here: CTL may lower READ before the tables are made
CTL = os.environ.get("VLLM_HIA_TG_CTL")                   # for studies: a file "MIN OPEN READ EVERY" that replaces these while the server runs
SLOTS = int(os.environ.get("VLLM_HIA_TG_SLOTS", "4"))      # requests that have tables at a time; each takes 10 MB per layer and GPU
PLACES = max(SLOTS, 16)                                   # the first requests of a step, whose queries are kept: any of them may have a slot
FIRST = os.environ.get("VLLM_HIA_TG_FIRST", "1") != "0"    # choose for the first step already, from the queries of the prompt
C = 64
ON = MIN > 0 or CTL is not None
_ctl = 0
def control():
    global _ctl, MIN, OPEN, READ, EVERY
    t = os.stat(CTL).st_mtime_ns if os.path.exists(CTL) else 0
    if t and t != _ctl: _ctl = t; MIN, OPEN, READ, EVERY = (int(x) for x in open(CTL).read().split())
class Layer: pass
class Slot:                                               # a request that has tables
    def __init__(self, i): self.i, self.req, self.used = i, None, 0; self.clear()
    def clear(self): self.age = self.rows = self.lo = 0; self.ready = False
_layers, _pool, _slots = {}, [], []                       # by the layer's cache; buffers made before any graph
_ctl_dev, _last, _rows, _now, _on = None, [], [], 0, False           # shared by all layers; requests of the step before in their order, their rows; steps; in use
_graph, parts = True, None                                # the step before was a captured graph; of a step in pieces: (first row, end, cells, prompt?, request) of each sequence
def reset(device, count=int(os.environ.get("VLLM_HIA_TG_LAYERS", "13")), cells=262144):
    """Before a KV cache is made: forget the layers of the one before. Memory must not come from the pool of a captured graph."""
    global _ctl_dev, _last, _on, _near
    _near = None; hia._lent.clear(); _layers.clear(); _slots[:] = [Slot(i) for i in range(SLOTS)]; _last, _on = [], False
    if ON and _ctl_dev is None: _ctl_dev = torch.zeros(PLACES, 4, dtype=torch.int32, device=device)
    while ON and len(_pool) < count:
        L = Layer(); L.room = ROOM; n = L.n = (cells + C - 1) // C + L.room * 8 + 32
        L.ctl = _ctl_dev; L.sel = torch.zeros(SLOTS, n, 264, dtype=torch.int8, device=device); L.bias = torch.zeros(SLOTS, n, device=device)
        L.q = torch.zeros(PLACES, 16, 16, 128, dtype=torch.bfloat16, device=device); L.w = (0.7 ** torch.arange(16, device=device)).repeat_interleave(16); _pool.append(L)
    for L in _pool: L.whole, L.index, L.ids, L.table, L.saved = [None] * SLOTS, [None] * SLOTS, None, None, set()
def layer(k, v, ks, vs, table, lens, scale):              # the pointers for the kernels: called when a graph is captured, or in a step without one
    if not ON or not _pool: return None
    L = _layers.get(k.data_ptr())
    if L is None:
        if len(_layers) == len(_pool): return None
        L = _layers[k.data_ptr()] = _pool[len(_layers)]
    # the graphs read one block table; keep its view with the most sequences. A step without a graph may see fewer, or another table
    if L.table is None or (torch.cuda.is_current_stream_capturing() and (table.data_ptr() != L.table.data_ptr() or len(table) > len(L.table))): L.table = table
    L.k, L.v, L.ks, L.vs, L.scale = k, v, ks, vs, scale
    return L.ctl.data_ptr(), L.sel.data_ptr(), L.bias.data_ptr(), L.q.data_ptr(), PLACES, L.n
class Near:
    """For a KV cache partly in RAM (hia_ram.py): a request below MIN reads all of its cells in every step. Its whole blocks in RAM are
    copied once, to blocks lent by the pool for long ones (hia.py, Pool), and the block table of the step points there. What is written
    goes to the block itself. Blocks for which there is no room are read from RAM."""
    def __init__(self, first, start, n): self.first, self.free, self.of = first, list(range(start + n - 1, start - 1, -1)), {}
    def drop(self, req):
        mine = self.of.pop(req)[1]; self.free += mine; hia._lent.difference_update(mine)
        for p in hia._pools.values(): p.back(mine)
    def step(self, layers, tables, rows):                 # rows: (place in the step, request, blocks written for good)
        live = {req: n for _, req, n in rows}
        for req in [r for r, (ids, _) in self.of.items() if live.get(r, -9) < len(ids) - 1]: self.drop(req)      # ended, or begun anew
        for s, req, n in rows:
            ids, mine = self.of.get(req, (None, []))
            if ids is None or len(ids) < n:
                new = tables[s, len(ids) if ids is not None else 0: n].clone(); far = (new >= self.first).nonzero()[:, 0][: len(self.free)]
                if len(far):
                    to = [self.free.pop() for _ in range(len(far))]; mine = mine + to; hia._lent.update(to)
                    for p in hia._pools.values(): p.lend(to)
                    to = torch.tensor(to, device=new.device); src = new[far].long()
                    for L in layers:
                        m = hia.pages(L.k, L.k.shape[1] * hia.CELL)[:, 0]
                        for a, b in zip(src.split(32), to.split(32)): m[b] = m[a]
                    new[far] = to.int()
                ids = new if ids is None else torch.cat([ids, new]); self.of[req] = ids, mine
            if mine: tables[s, :len(ids)] = ids
_near = None
def near(batch, ids, at, least):
    global _near
    if not hia_ram.first or not hia_ram.NEAR or not _layers: return
    if _near is None: _near = Near(hia_ram.first, hia_ram.first - hia_ram.POOL, hia_ram.NEAR)
    ends = [int(batch.seq_lens_cpu_upper_bound[s]) for s in range(len(ids))]; layers = list(_layers.values())      # up to two steps of 16 rows may be on their way
    _near.step(layers, layers[0].table, [(s, req, max(ends[s] - int(at[s + 1] - at[s]) - 48, 0) // layers[0].k.shape[1]) for s, req in enumerate(ids) if ends[s] < least and req not in hia_ram.halved and s < len(layers[0].table)])
def off():
    """For a step that runs without the captured graph: everything is read. The tables stay, the queries it leaves are not used."""
    global _on, _last
    if _on: _ctl_dev.zero_(); _on = False
    _last = []
def long(states, reqs):
    """The requests of a step that generate from so much text that they need a slot. The slots go to the first rows of a step, so
    these come before the short ones (model_runner.py); else a few short requests that came earlier leave them to read everything."""
    if not ON or MIN <= 0: return frozenset()
    least = max(MIN, OPEN * C + 4096); at = states.req_id_to_index
    return frozenset(r for r, n in reqs.items() if r in hia_ram.halved or int(states.num_computed_tokens_np[at[r]]) + n >= least)
def ends(state):
    """Does a step have the end of a prompt, of 16 tokens or fewer, whose text has blocks in planes? It must run without a captured graph (model_runner.py): there
    it would read what the queries of another text have chosen. Attention reads it as a prompt, which chooses by its own (gattn.py, unread)."""
    return ON and state is not None and any(p and n <= 16 and r in hia_ram.halved for r, n, p in zip(state.req_ids, state.num_scheduled_tokens, state.is_prefilling_np))
def slot_of(req, here, thin=frozenset()):
    """The slot of a request; else one that is free or whose request has not run for longest. One of `thin` may take it from any other."""
    for S in _slots:
        if S.req == req: return S
    free = [S for S in _slots if S.req not in here] or [S for S in _slots if req in thin and S.req not in thin]
    if not free: return None
    S = min(free, key=lambda S: S.used); S.req = req; S.clear()
    for L in _layers.values(): L.whole[S.i] = None        # another text
    return S
def before_step(runner, batch, dummy, graph=True):
    """Before a step runs, as a captured graph or in pieces (then `parts` tells attention what the rows of the step are). A request is
    chosen for from the queries of its last step, or the last ones of its prompt; one without a choice reads everything."""
    global _last, _rows, _now, _on, _graph, parts
    parts = None
    if not dummy:
        ids, at = list(batch.req_ids), batch.query_start_loc_np; prompt = batch.is_prefilling_np.copy()
        if batch.prefill_runs_as_decode_np is not None: prompt &= ~batch.prefill_runs_as_decode_np | np.array([r in hia_ram.halved for r in ids], bool)
        if not graph and int(at[len(ids)]) == batch.num_tokens:      # also with full attention: vLLM's kernel takes minutes for such a step
            parts = [(int(at[s]), int(at[s + 1]), int(batch.num_computed_tokens_np[s] + at[s + 1] - at[s]), bool(prompt[s]), req) for s, req in enumerate(ids)]
    if not ON: return
    if CTL: control()
    if dummy or MIN <= 0: return off()
    least = max(MIN, OPEN * C + 4096); near(batch, ids, at, least)
    here = set(ids); _now += 1; rows = [[0] * 4 for _ in range(PLACES)]; todo = []; thin = hia_ram.halved
    seen = {req: (i, n if _graph else 16) for i, (req, n) in enumerate(zip(_last[:PLACES], _rows)) if _graph or all(i in L.saved for L in _layers.values())}        # their queries are there
    if not FIRST and not _graph: seen = {}
    for L in _layers.values(): L.saved.clear()
    for s, req in sorted(enumerate(ids[:PLACES]), key=lambda x: x[1] not in thin):
        # what has blocks in planes (hia_ram.py) can never be read whole: it gets a slot before the others, once its prompt is read
        if req in thin:
            if prompt[s]: assert not graph or at[s + 1] - at[s] > 16, "the end of a prompt in a graph"; continue
        elif prompt[s] or int(batch.seq_lens_cpu_upper_bound[s]) < least: continue
        S = slot_of(req, here, thin)
        if S is None: assert req not in thin, "no slot for a request with blocks in planes"; continue
        S.used = _now
        if (not S.ready or S.age >= EVERY) and req in seen or not S.ready and req in thin: todo.append((s, S))
        S.age += 1
    if todo:
        n = runner.req_states.num_computed_tokens.gpu[torch.as_tensor([int(batch.idx_mapping[s]) for s, _ in todo], device=_ctl_dev.device)].tolist()   # waits for the step before
        for (s, S), cells in zip(todo, n):
            known = {}
            for L in _layers.values(): S.rows, S.lo = choose(L, cells, s, S.i, *seen.get(S.req, (s, 16)), S.req, known)
            S.ready, S.age = True, 1 if S.req in seen else EVERY      # by queries of something else: again as soon as its own are there
    for s, req in enumerate(ids[:PLACES]):
        S = next((S for S in _slots if S.req == req and S.ready), None)
        if S is not None and not prompt[s]: rows[s] = [1, S.rows, S.lo, S.i]
    if _on or any(r[0] for r in rows): _ctl_dev.copy_(torch.tensor(rows, dtype=torch.int32))
    _on = any(r[0] for r in rows); _last, _graph, _rows = ids, graph, [int(at[s + 1] - at[s]) for s in range(len(ids))]
def keep(k, q, s):                                         # the last queries of a piece of a prompt, the newest first, as if a step had left them
    L = _layers.get(k.data_ptr())
    if L is not None and s < PLACES: n = q.shape[0]; L.q[s] = q[(n - 1 - torch.arange(16, device=q.device)).clamp(min=0)]; L.saved.add(s)
def count(k, table, chunks, per):
    """How often a block was opened decides what gives way first when memory is short (hia_ram.py, Scores)."""
    if hia_ram.scores is not None: from vllm.v1.core import hia_planes; hia_ram.scores.add(hia_planes.layer[k.data_ptr()], table[chunks // per].long())
def choose(L, cells, seq=0, slot=0, was=0, fresh=16, req=None, known=None):
    """For the sequence `seq` of the batch, that was the `was`-th in the last step, from the queries kept of it, of which the first `fresh`
    are of that step (those after them, of an older one, are not used); `cells` are written for good. `known`: a dict for the layers of one
    choice, which have the same blocks, so that the GPU is asked about them once. Returns the rows of its table and the first cell after them."""
    if L.index[slot] is None: L.index[slot] = hia._index.pop((L.k.data_ptr(), req), None) or hia.Index()       # what its prompt has summed up
    ix = L.index[slot]; table = L.table[seq]; d = L.k.device; bs = L.k.shape[1]; nb = cells // bs
    text = hia.Cache(L.k, L.v, L.ks, L.vs, table)
    known = {} if known is None else known; key = table.data_ptr(), nb
    if L.whole[slot] == nb and key not in known: known[key] = torch.equal(ix.table, table[:nb]), hia.pool(text, nb) is not None
    if L.whole[slot] != nb or not known[key][0]: ix.update(text, cells); L.whole[slot] = nb
    if nb not in known: known[nb] = hia.openable(text, nb)      # the same for all layers, whose tables have the same size
    gone = hia.pruned(text, nb)                           # again at each choice: a block keeps its number when it is pruned
    nc = nb * bs // C; lo = nc * C; O = min(OPEN, nc, known[nb]); R = min(READ, L.room, O * 8); tail = (cells - lo) // 8 * 8; S = hia.S
    t = hia._scratch("gen", 256 * max(nc, O * 8, 64), torch.float32, d); m = hia._scratch("gen_mass", max(nc, O * 8), torch.float32, d); q = L.q[was]; q = q if fresh >= 16 else q[torch.arange(16, device=d) % fresh]; qs = (q.reshape(256, 128).float() * L.scale).half()
    k, ks, v, vs, tab = L.k, L.ks, L.v, L.vs, table; at = (k.stride(0), k.stride(1), ks.stride(0), ks.stride(1), bs)
    if L.ids is None or len(L.ids) < nc + 16: L.ids = torch.arange(nc + 1024, dtype=torch.int32, device=d); L.z = torch.empty(256, device=d); L.left = torch.empty(nc + 1024, device=d); L.junk = torch.zeros(4, dtype=torch.int32, device=d)
    A = SelArgs(k.data_ptr(), v.data_ptr(), ks.data_ptr(), vs.data_ptr(), tab.data_ptr(), ix.mean.data_ptr(), L.left.data_ptr(), None, None, m.data_ptr(), L.z.data_ptr(), L.w.data_ptr(), L.junk.data_ptr(), O,
                L.sel[slot].data_ptr(), L.bias[slot].data_ptr(), *at, nc, R, (nc + R * 8 + 31) // 32 * 32)
    def cache(ids, n, only): return hia.ScanArgs(qs.data_ptr(), None, None, ids, t.data_ptr(), 1, 1, n, C, 8, 0, k.data_ptr(), ks.data_ptr(), tab.data_ptr(), *at, only)
    M = hia.ScanArgs(qs.data_ptr(), None, ix.cnt.data_ptr(), L.ids.data_ptr(), t.data_ptr(), 1, 1, nc, S, S, 0, ix.sub.data_ptr(), ix.scl.data_ptr(), None, 0, 128, 0, 1)
    # the tail is scanned after the means have been summed up in z, but their logits are needed again: it gets its own room
    T = cache(L.ids.data_ptr() + 4 * nc, (tail + C - 1) // C, tail); T.out = hia._scratch("gen_tail", 256 * bs // 8, torch.float32, d).data_ptr()
    _call("g_choose_open", CT.byref(M), CT.byref(T) if tail else None, CT.byref(A))
    if gone is not None: m[:nc][gone.repeat_interleave(bs // C)] = -1
    op = m[:nc].topk(O, sorted=False).indices; count(k, table, op, bs // C); oi = op.int(); A.open = op.data_ptr(); p = hia.pool(text, nb, known[key][1] if key in known else None); near = p and p.load(text, op); assert near or p is None or not hia_ram.whole, "VLLM_HIA_RAM_POOL is too small"; I = cache(oi.data_ptr(), O, 0)
    if near:                                              # chunks in RAM are read from their copies in VRAM
        A.table = I.table = near.table.data_ptr(); A.bs = I.bs = near.bs
        for x in (A, I): x.kb, x.kslot, x.sb, x.sslot = near.at
    _call("g_choose_read", CT.byref(I), CT.byref(A))
    rd = m[:O * 8].topk(R, sorted=False).indices; A.read = rd.data_ptr(); _call("g_choose_put", CT.byref(A), lo)
    return (nc + R * 8 + 31) // 32 * 32, lo
