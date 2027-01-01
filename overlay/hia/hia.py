# HIA for the prompts of layers with global attention: a piece of 128 rows reads the means of all chunks of 64 cells, the
# clusters of 8 cells that weigh most for 16 of its rows, and every cell since the last complete chunk before the batch.
# Only these are read from the int8 cache. The rows are gathered in bf16 for FlashAttention. A mean stands for its unread cells: their number enters as a bias, through
# dimensions that the queries and keys get on top of their 128.
import ctypes as CT, math, os, torch
class ScanArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("q", "keys", "bias", "list", "out")] + [(n, CT.c_int) for n in ("pieces", "lists", "n", "per", "grp", "is_bf")] + \
               [(n, CT.c_void_p) for n in ("k", "ks", "table")] + [(n, CT.c_longlong) for n in ("kb", "kslot", "sb", "sslot")] + [(n, CT.c_int) for n in ("bs", "only")]
class RowArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("k", "v", "ks", "vs", "table")] + [(n, CT.c_longlong) for n in ("kb", "kslot", "sb", "sslot")] + \
               [(n, CT.c_void_p) for n in ("mean", "bias", "clusters", "at", "ko", "vo")] + [(n, CT.c_int) for n in ("pieces", "chunks", "R", "lo", "total", "bs")]
class FetchArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("chunks", "table", "where", "owner", "used", "out", "list", "count", "mem")] + [(n, CT.c_longlong) for n in ("stride", "clock")] + \
               [(n, CT.c_int) for n in ("O", "n", "per", "first", "start", "step0", "step1", "blocks", "half")] + [("place", CT.c_void_p)]
_lib = None
def _call(name, a):
    global _lib
    if _lib is None:
        _lib = CT.CDLL(os.environ["VLLM_GATTN_LIB"])
        for f in (_lib.g_scan_run, _lib.g_rows_run, _lib.g_pool_fetch, _lib.g_pool_fill): f.argtypes = [CT.c_void_p, CT.c_void_p]
    assert getattr(_lib, name)(CT.byref(a), torch.cuda.current_stream().cuda_stream) == 0
MIN = int(os.environ.get("VLLM_HIA_PP_MIN", "0"))         # cells from which prompts use it; 0: never
OPEN, READ = (int(x) for x in os.environ.get("VLLM_HIA_PP_READ", "640,2048").split(","))   # chunks opened, clusters read
CTL = os.environ.get("VLLM_HIA_CTL")                      # for studies: a file "MIN OPEN READ" that replaces these while the server runs
_ctl = 0
def control():
    global _ctl, MIN, OPEN, READ
    t = os.stat(CTL).st_mtime_ns if os.path.exists(CTL) else 0
    if t and t != _ctl: _ctl = t; MIN, OPEN, READ = (int(x) for x in open(CTL).read().split())
C, S, P, ROWS, WIDE = 64, 16, 128, 16, 160
_index = {}                                               # by the layer's cache and the request whose prompt is read
_buf = {}
def _scratch(name, n, dtype, device):
    b = _buf.get(name)
    if b is None or b.numel() < n:
        _buf.pop(name, None); b = _buf[name] = torch.empty(n * 5 // 4, dtype=dtype, device=device)
    return b[:n]
def int8(x):                                              # rows of 128 as int8, and their scales
    x = x.float(); s = x.abs().amax(-1).clamp(min=1e-20) / 127
    return (x / s[..., None]).round().to(torch.int8), s
def summaries(K, V, rounds=6):                            # [chunks, C, 128] -> S means of alike keys, their scales and log sizes; the means of all
    n = K.shape[0]; K = K.float(); m = K.view(n, S, C // S, 128).mean(2)
    for _ in range(rounds):
        a = (torch.baddbmm(m.square().sum(-1)[:, None], K, m.transpose(1, 2), beta=1, alpha=-2)).argmin(-1)
        o = torch.zeros(n, C, S, device=K.device).scatter_(2, a[..., None], 1); c = o.sum(1)
        m = torch.where(c[..., None] > 0, torch.bmm(o.transpose(1, 2), K) / c.clamp(min=1)[..., None], m)
    row = torch.empty(n, 264, dtype=torch.int8, device=K.device); f = row.view(torch.float32)      # a row as in the tables of hia_gen.py
    row[:, :128], f[:, 32] = int8(K.mean(1)); row[:, 132:260], f[:, 65] = int8(V.float().mean(1))
    return *int8(m), c.log(), row
class Cache:
    """The paged int8 cache of a layer with one KV head, as one sequence sees it."""
    def __init__(self, k, v, ks, vs, table):              # [blocks, bs, 1, 128 and more] and their scales; the blocks of the sequence
        self.k, self.v, self.ks, self.vs, self.table = k, v, ks, vs, table; self.bs = k.shape[1]
        self.at = (k.stride(0), k.stride(1), ks.stride(0), ks.stride(1)); self.ptr = [x.data_ptr() for x in (k, v, ks, vs)]
    def blocks(self, b):                                  # whole blocks of the text, keys and values in bf16; a cell is 128 codes and its scale
        ids = self.table[b].long(); i = short(ids); p = pages(self.k, self.bs * CELL)[ids if i is None else ids.where(ids < _ram().whole, 0), 0]
        if i is not None: H = _planes(); p[i] = H.whole(planes(self.k), H.places[self.k.data_ptr()][ids[i] - _ram().whole], self.bs).view(len(i), -1).view(torch.complex128)
        c = p.view(torch.int8).view(-1, 2, CELL // 2); s = p.view(torch.float32).view(-1, 2, CELL // 8)[..., 32:]
        return (c[..., :128].float() * s).to(torch.bfloat16).unbind(1)
    def keys(self, lo, hi):                               # the keys of cells [lo, hi), a few
        b = torch.arange(lo // self.bs, (hi + self.bs - 1) // self.bs, device=self.k.device); K, _ = self.blocks(b); a = lo // self.bs * self.bs
        return K[lo - a: hi - a]
def _ram():
    from vllm.v1.core import hia_ram
    return hia_ram
def _planes():
    from vllm.v1.core import hia_planes
    return hia_planes
def pruned(cache, blocks):
    """Which of these first blocks of the text have only their summaries left in this layer; None: no block is in planes. Their chunks must not be opened."""
    t = cache.table[:blocks].long(); i = short(t)
    if i is None: return None
    out = torch.zeros(blocks, dtype=torch.bool, device=t.device); H = _planes(); out[i] = H.places[cache.k.data_ptr()][t[i] - _ram().whole, H.V_HI] < 0; return out
def openable(cache, blocks):
    """How many chunks of them every layer can open."""
    t = cache.table[:blocks].long(); i = short(t); n = cache.bs // C
    if i is None: return blocks * n
    H = _planes(); return (blocks - int((H.all_places[:, t[i] - _ram().whole, H.V_HI] < 0).sum(1).max())) * n
def short(ids):                                           # which of these blocks are in planes; None: none
    if not _ram().whole: return None
    i = (ids >= _ram().whole).nonzero()[:, 0]; return i if len(i) else None
def planes(k):                                            # a layer's cache as places for planes
    from vllm.v1.core import hia_planes as H
    m = k.shape[0] * k.stride(0); assert k.stride(0) == 4 * H.PLANE; return k.as_strided((m // 16, 16), (16, 1), k.storage_offset()).view(torch.complex128).view(-1, H.PLANE // 16)
def marks(cache, ids):
    """8 bits per cell of blocks, from the scales of the keys: they tell whether a block holds what it held, and stay when it is split into planes."""
    H = _planes(); ids = ids.long(); i = short(ids); m = H.marks(cache.ks[ids if i is None else ids.where(ids < _ram().whole, 0), :, 0])
    if i is not None: m[i] = H.marks_at(planes(cache.k), H.places[cache.k.data_ptr()][ids[i] - _ram().whole], cache.bs)
    return m
CELL = 264                                                # bytes of a cell in the cache: the 128 codes of its key, the scale, the same for its value
def pages(k, n):                                          # the memory of a layer, [blocks, pieces of n bytes, n / 16], read 16 bytes at a time
    assert k.stride(1) == CELL and k.stride(0) % 16 == n % 16 == 0                                # there may be room between the blocks
    return k.as_strided((k.shape[0], k.shape[1] * CELL // n, n), (k.stride(0), n, 1), k.storage_offset()).view(torch.complex128)
class Pool:
    """For a KV cache partly in RAM (hia_ram.py): chunks of blocks in RAM that were read lately, in the last blocks of the VRAM, which
    the scheduler does not give out. A layer has its own. The kernels see blocks of one chunk, whose numbers count units of bytes from the cache's start."""
    def __init__(self, k, first, blocks):                 # the first block in RAM; blocks for the pool before it
        H = _planes(); d = k.device; self.bs = k.shape[1]; w = _ram().whole; self.blocks, self.half = w or 1 << 30, H.PLANE; self.place = H.places.get(k.data_ptr()); all = w + len(self.place) if w else k.shape[0]; self.per = self.bs // C; self.k, self.first, self.n = k, first, blocks * self.per; self.clock = self.held = self.lent = 0; self.count = None
        self.where = torch.full((all * self.per,), -1, dtype=torch.long, device=d); self.owner = torch.full((self.n,), -1, dtype=torch.long, device=d); self.used = torch.zeros(self.n, dtype=torch.long, device=d)
        self.sig = torch.zeros(all - first, dtype=torch.long, device=d); self.mix = torch.randint(1, 1 << 62, (self.bs,), device=d, generator=torch.Generator(d).manual_seed(1)); self.start = (first - blocks) * self.per; self.unit = math.gcd(k.stride(0), C * CELL); self.step = (k.stride(0) // self.unit, C * CELL // self.unit)
    def drop(self, c):                                    # chunks of the cache
        s = self.where[c]; s = s[s >= 0]; self.where[self.owner[s]] = -1; self.owner[s] = -1; self.used[s] = 0
    def seen(self, table, now):                           # the marks of whole blocks: what was written since then is forgotten
        i = (table >= self.first).nonzero()[:, 0]; b = table[i] - self.first; x = (now[i].long() * self.mix).sum(1); new = x != self.sig[b]; b = b[new]
        self.sig[b] = x[new]; self.drop(((b + self.first)[:, None] * self.per + torch.arange(self.per, device=b.device)).view(-1))
    def load(self, cache, chunks, hold=False):
        """Different chunks of the text, for the kernels; None: too many. hold: they are read again, and stay until release()."""
        self.clock += 1
        if not hold and len(chunks) + self.held <= self.n - self.lent: return self.fetch(cache, chunks)
        c = cache.table[chunks // self.per].long() * self.per + chunks % self.per
        far = c[c >= self.first * self.per]
        if len(far) + self.held > self.n - self.lent: return None
        if hold: self.drop(far); self.held = len(far)
        w = self.where[far]; self.used[w[w >= 0]] = self.clock; miss = far[w < 0]; self.reads = len(miss)
        if len(miss):
            to = self.used.topk(len(miss), largest=False).indices; old = self.owner[to]; self.where[old[old >= 0]] = -1; self.where[miss] = to; self.owner[to] = miss; self.used[to] = self.clock
            self.call("g_pool_fill", None, cache, None, torch.cat([to, miss]).int(), torch.full((), len(miss), dtype=torch.int32, device=to.device), len(miss))
        if hold: self.used[self.where[far]] = 1 << 60
        c = torch.where(c >= self.first * self.per, self.start + self.where[c], c); t = self.view(cache); t.table[chunks] = (c // self.per * self.step[0] + c % self.per * self.step[1]).int()
        return t
    def fetch(self, cache, chunks):
        """As load, where there is room for all of them: by one kernel, as dozens of small ones per layer keep the CPU busier than the GPU."""
        t = self.view(cache); n = len(chunks); chunks = chunks.long().contiguous(); w = _scratch("fetch", 2 * n, torch.int32, chunks.device)
        if self.count is None: self.count = torch.zeros((), dtype=torch.int32, device=chunks.device)
        self.reads = self.count; self.call("g_pool_fetch", chunks, cache, t, w, self.count, n); return t
    def call(self, name, chunks, cache, to, list, count, n):
        k = self.k; at = lambda x: None if x is None else x.data_ptr()
        _call(name, FetchArgs(at(chunks), cache.table.data_ptr(), self.where.data_ptr(), self.owner.data_ptr(), self.used.data_ptr(), at(to and to.table), list.data_ptr(), count.data_ptr(),
              k.data_ptr(), k.stride(0), self.clock, n, self.n, self.per, self.first, self.start, *self.step, self.blocks, self.half, at(self.place)))
    def view(self, cache):                                # the cache as chunks; its table says where each is
        t = getattr(cache, "near", None)
        if t is None: t = cache.near = torch.zeros(len(cache.table) * self.per, dtype=torch.int32, device=cache.table.device)
        n = Cache.__new__(Cache); n.k, n.table, n.bs, n.ptr, n.at = cache.k, t, C, cache.ptr, (self.unit, CELL, self.unit // 4, CELL // 4); return n
    def slots(self, blocks): return (torch.tensor(sorted(blocks), dtype=torch.long, device=self.used.device)[:, None] * self.per - self.start + torch.arange(self.per, device=self.used.device)).view(-1)
    def lend(self, blocks):                               # what they hold is forgotten, and they are not taken until back()
        if blocks: s = self.slots(blocks); o = self.owner[s]; self.where[o[o >= 0]] = -1; self.owner[s] = -1; self.used[s] = 1 << 61; self.lent += len(s)
    def back(self, blocks):
        if blocks: s = self.slots(blocks); self.used[s] = 0; self.lent -= len(s)
    def release(self):
        s = (self.used == 1 << 60).nonzero()[:, 0]; self.where[self.owner[s]] = -1; self.owner[s] = -1; self.used[s] = 0; self.held = 0
_pools, _lent = {}, set()                              # blocks lent to short conversations (hia_gen.py, Near)
def pool(cache, blocks, far=None):                        # of a layer; None: all of these blocks of the text are in VRAM (far: whether some are not, if known)
    from vllm.v1.core import hia_ram
    if not hia_ram.first or not hia_ram.POOL or not (bool((cache.table[:blocks] >= hia_ram.first).any()) if far is None else far): return None
    p = _pools.get(cache.k.data_ptr())
    if p is None: p = _pools[cache.k.data_ptr()] = Pool(cache.k, hia_ram.first, hia_ram.POOL); p.lend(_lent)
    return p
class Index:
    """The means of the whole blocks of the sequence that a layer reads now, in the order of the text. A block is summed up again
    when the marks of its keys are not those it had: another sequence costs a few ms per layer, and nothing has to be told of writes."""
    def __init__(self): self.n = 0; self.gone = None
    def grow(self, blocks, bs, device):
        size = (blocks + 127) // 128 * 128; per = bs // C; n = self.n
        f, i = torch.float32, torch.int8
        for k, shape, t in (("sig", (size, bs), torch.uint8), ("sub", (size * per, S, 128), i), ("scl", (size * per, S), f), ("cnt", (size * per, S), f), ("mean", (size * per, 264), i)):
            new = torch.empty(shape, dtype=t, device=device); old = self.__dict__.pop(k, None)     # one at a time: the old and the new take room together
            if old is not None: new[: len(old)] = old
            if k == "sig": new[n:] = 0
            setattr(self, k, new); del old
        self.n = size
    def update(self, cache, cells):                       # the blocks that are whole within the first `cells` cells; returns their chunks
        bs = cache.bs; per = bs // C; nb = cells // bs; d = cache.k.device
        if nb > self.n: self.grow(nb, bs, d)
        now = marks(cache, cache.table[:nb]); self.table = cache.table[:nb].clone(); p = pool(cache, nb)
        if p is not None: p.seen(self.table.long(), now)
        new = (now != self.sig[:nb]).any(1).nonzero()[:, 0]
        gone = self.gone = pruned(cache, nb)               # their summaries were kept (hia_planes.py)
        if gone is not None and len(new):
            H = _planes(); g = gone[new]
            for b in new[g].split(128):
                at = (b[:, None] * per + torch.arange(per, device=d)).view(-1)
                if len(b): self.sub[at], self.scl[at], self.cnt[at], self.mean[at] = H.unpack(H.summary(planes(cache.k), H.places[cache.k.data_ptr()][cache.table[b].long() - _ram().whole]), bs)
            self.sig[new[g]] = now[new[g]]; new = new[~g]
        for b in new.split(128):
            K, V = cache.blocks(b); at = (b[:, None] * per + torch.arange(per, device=b.device)).view(-1)
            self.sub[at], self.scl[at], self.cnt[at], self.mean[at] = summaries(K.view(-1, C, 128), V.view(-1, C, 128))
        self.sig[new] = now[new]
        return nb * per
def usable(cells, rows, window, kv_heads, thin=False):   # thin: with blocks in planes, that only HIA can read
    if CTL: control()
    return MIN > 0 and not window and kv_heads == 1 and (thin or cells - rows >= max(MIN, OPEN * C))
def scan(qs, keys, bias, lists, per, grp, scales=None):   # keys: int8 with their scales, or a Cache
    """Log-sum-exp of the logits per group of grp keys: [pieces, 256, chunks of a list * per / grp]."""
    G, n = qs.shape[0], lists.shape[1]; out = _scratch("scan%d" % grp, G * 256 * n * per // grp, torch.float32, qs.device).view(G, 256, -1)
    at = (keys.data_ptr(), scales.data_ptr(), None, 0, 128, 0, 1, 0, 0) if scales is not None else (keys.ptr[0], keys.ptr[2], keys.table.data_ptr(), *keys.at, keys.bs, 0)
    _call("g_scan_run", ScanArgs(qs.data_ptr(), None, bias.data_ptr() if bias is not None else None, lists.data_ptr(), out.data_ptr(), G, lists.shape[0], n, per, grp, 0, *at))
    return out
def choose(q, cache, ix, ids, lo, end0, scale, near=None):
    """q [pieces, P, 16, 128]; the clusters that each piece reads, [pieces, READ], and the cache to read them from."""
    G = q.shape[0]; pick = torch.linspace(0, P - 1, ROWS, device=q.device).round().long()
    qs = (q[:, pick].reshape(G, 256, 128).float() * scale).half().contiguous()
    s = scan(qs, ix.sub, ix.cnt, ids[None], S, S, ix.scl); z = torch.logsumexp(s, -1, keepdim=True)
    if end0 > lo: z = torch.logaddexp(z, torch.logsumexp((qs @ cache.keys(lo, end0).to(torch.float16).T).float(), -1, keepdim=True))
    s = s.sub_(z).exp_().sum(1); most = len(ids)
    if ix.gone is not None: g = ix.gone.repeat_interleave(cache.bs // C); s[:, g] = -1; most -= int(g.sum())
    op = s.topk(min(OPEN, most), sorted=False).indices                               # [G, OPEN], chunks in the order of the text
    direct = cache
    if near is not None:
        far = near.load(cache, op.unique())
        if far is None and _ram().whole: return None      # blocks in planes can only be read through the pool
        cache = far or cache
    t = _ram().scores                                     # what prompts read counts too, once (hia_ram.py)
    if t is not None: t.read(_planes().layer[direct.k.data_ptr()], direct.table[op.unique() // (direct.bs // C)].long())
    w = scan(qs, cache, None, op.int(), C, 8)
    m = w.sub_(torch.logaddexp(z, torch.logsumexp(w, -1, keepdim=True))).exp_().sum(1)
    t = m.topk(min(READ, m.shape[1]), sorted=False).indices
    return op.gather(1, t // (C // 8)) * (C // 8) + t % (C // 8), cache
def borrow(cache):                                        # the index of an earlier request whose text began in the same way, or a new one
    from vllm.v1.attention.ops import hia_gen
    L = hia_gen._layers.get(cache.k.data_ptr()); have = [(i, x) for i, x in enumerate(L.index) if x is not None and x.n and hia_gen._slots[i].req not in hia_gen._last] if L is not None else []
    if not have: return Index()
    n = min(64, len(cache.table)); now = marks(cache, cache.table[:n])
    same = [int((now[: min(n, x.n)] == x.sig[:n]).all(1).sum()) for _, x in have]; m = max(range(len(have)), key=same.__getitem__)
    if same[m] < min(n, 16): return Index()
    L.index[have[m][0]] = L.whole[have[m][0]] = None; return have[m][1]
def prompt(q, cache, out, cells, scale, flash, group=8, req=None):
    """q, out [T, 16, 128]; the last T of the `cells` cells are those of q."""
    T, d = q.shape[0], q.device; base = cells - T; key = (cache.k.data_ptr(), req)
    if key not in _index:
        _index[key] = borrow(cache); old = [k for k in _index if k[0] == key[0]]
        for k in old[:-2]: del _index[k]                  # of prompts that were not finished
    ix = _index[key]
    nc = ix.update(cache, base); lo = nc * C; ids = torch.arange(nc, dtype=torch.int32, device=d)
    pieces = (T + P - 1) // P; near = pool(cache, (cells + cache.bs - 1) // cache.bs); direct = cache
    if near is not None and near.load(cache, torch.arange(nc, (cells + C - 1) // C, device=d), hold=True) is None: near = None
    g = 0
    while g < pieces:
        G = min(group, pieces - g); a, b = g * P, min((g + G) * P, T); Q = q[a:b]
        qq = Q if b - a == G * P else torch.cat([Q, Q[-1:].expand(G * P - (b - a), -1, -1)])
        got = choose(qq.reshape(G, P, 16, 128), direct, ix, ids, lo, base, scale, near)
        if got is None: assert group > 1, "VLLM_HIA_RAM_POOL is too small"; group //= 2; continue
        cl, cache = got; R = cl.shape[1]; g += G
        left = torch.full((G, nc), float(C), device=d).scatter_add_(1, cl // (C // 8), torch.full((1, 1), -8.0, device=d).expand(cl.shape))
        # log of the unread cells, spread over the added dimensions; a chunk read whole drops out
        bias = torch.where(left > 0, left.clamp(min=1).log(), -60.0) / (scale * (WIDE - 128))
        lq = [min(P, b - a - i * P) for i in range(G)]; lens = [nc + R * 8 + a + base + (i * P + lq[i]) - lo for i in range(G)]; total = sum(lens)
        cu = torch.tensor([[0] + lq, [0] + lens], dtype=torch.int32).cumsum(1).to(torch.int32).to(d, non_blocking=True)
        kk = _scratch("k", total * WIDE, torch.bfloat16, d).view(total, 1, WIDE); vv = _scratch("v", total * WIDE, torch.bfloat16, d).view(total, 1, WIDE); at = cu[1].contiguous()
        _call("g_rows_run", RowArgs(*cache.ptr, cache.table.data_ptr(), *cache.at, ix.mean.data_ptr(), bias.data_ptr(), cl.data_ptr(), at.data_ptr(), kk.data_ptr(), vv.data_ptr(), G, nc, R, lo, total, cache.bs))
        w = torch.nn.functional.pad(Q, (0, WIDE - 128), value=1.0)
        out[a:b] = flash(q=w, k=kk, v=vv, cu_seqlens_q=cu[0], max_seqlen_q=P, cu_seqlens_k=at, max_seqlen_k=max(lens), softmax_scale=scale, causal=True, window_size=[-1, -1], softcap=0.0, fa_version=2)[..., :128]
    if near is not None: near.release()
