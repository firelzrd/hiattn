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
_lib = None
def _call(name, a):
    global _lib
    if _lib is None:
        _lib = CT.CDLL(os.environ["VLLM_GATTN_LIB"])
        for f in (_lib.g_scan_run, _lib.g_rows_run): f.argtypes = [CT.c_void_p, CT.c_void_p]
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
        p = pages(self.k, self.bs * CELL)[self.table[b].long(), 0]; c = p.view(torch.int8).view(-1, 2, CELL // 2); s = p.view(torch.float32).view(-1, 2, CELL // 8)[..., 32:]
        return (c[..., :128].float() * s).to(torch.bfloat16).unbind(1)
    def keys(self, lo, hi):                               # the keys of cells [lo, hi), a few
        b = torch.arange(lo // self.bs, (hi + self.bs - 1) // self.bs, device=self.k.device); K, _ = self.blocks(b); a = lo // self.bs * self.bs
        return K[lo - a: hi - a]
CELL = 264                                                # bytes of a cell in the cache: the 128 codes of its key, the scale, the same for its value
def pages(k, n):                                          # the memory of a layer, [blocks, pieces of n bytes, n / 16], read 16 bytes at a time
    assert k.stride(1) == CELL and k.stride(0) % 16 == n % 16 == 0                                # there may be room between the blocks
    return k.as_strided((k.shape[0], k.shape[1] * CELL // n, n), (k.stride(0), n, 1), k.storage_offset()).view(torch.complex128)
class Pool:
    """For a KV cache partly in RAM (hia_ram.py): chunks of blocks in RAM that were read lately, in the last blocks of the VRAM, which
    the scheduler does not give out. A layer has its own. The kernels see blocks of one chunk, whose numbers count units of bytes from the cache's start."""
    def __init__(self, k, first, blocks):                 # the first block in RAM; blocks for the pool before it
        d = k.device; self.bs = k.shape[1]; self.per = self.bs // C; self.k, self.first, self.n = k, first, blocks * self.per; self.clock = self.held = self.lent = 0
        self.where = torch.full((k.shape[0] * self.per,), -1, dtype=torch.long, device=d); self.owner = torch.full((self.n,), -1, dtype=torch.long, device=d); self.used = torch.zeros(self.n, dtype=torch.long, device=d)
        self.sig = torch.full((k.shape[0] - first, self.bs), float("nan"), device=d); self.start = (first - blocks) * self.per; self.mem = pages(k, C * CELL); self.unit = math.gcd(k.stride(0), C * CELL); self.step = (k.stride(0) // self.unit, C * CELL // self.unit)
    def drop(self, c):                                    # chunks of the cache
        s = self.where[c]; s = s[s >= 0]; self.where[self.owner[s]] = -1; self.owner[s] = -1; self.used[s] = 0
    def seen(self, table, now):                           # the key scales of whole blocks: what was written since then is forgotten
        i = (table >= self.first).nonzero()[:, 0]; b = table[i] - self.first; new = (now[i] != self.sig[b]).any(1); b = b[new]
        self.sig[b] = now[i][new]; self.drop(((b + self.first)[:, None] * self.per + torch.arange(self.per, device=b.device)).view(-1))
    def load(self, cache, chunks, hold=False):
        """Different chunks of the text, for the kernels; None: too many. hold: they are read again, and stay until release()."""
        self.clock += 1; c = cache.table[chunks // self.per].long() * self.per + chunks % self.per; far = c[c >= self.first * self.per]
        if len(far) + self.held > self.n - self.lent: return None
        if hold: self.drop(far); self.held = len(far)
        w = self.where[far]; self.used[w[w >= 0]] = self.clock; miss = far[w < 0]; self.reads = len(miss)
        if len(miss):
            to = self.used.topk(len(miss), largest=False).indices; old = self.owner[to]; self.where[old[old >= 0]] = -1; self.where[miss] = to; self.owner[to] = miss; self.used[to] = self.clock
            to = to + self.start; self.mem[to // self.per, to % self.per] = self.mem[miss // self.per, miss % self.per]
        if hold: self.used[self.where[far]] = 1 << 60
        t = getattr(cache, "near", None)
        if t is None: t = cache.near = torch.zeros(len(cache.table) * self.per, dtype=torch.int32, device=c.device)
        c = torch.where(c >= self.first * self.per, self.start + self.where[c], c); t[chunks] = (c // self.per * self.step[0] + c % self.per * self.step[1]).int()
        n = Cache.__new__(Cache); n.k, n.table, n.bs, n.ptr, n.at = cache.k, t, C, cache.ptr, (self.unit, CELL, self.unit // 4, CELL // 4); return n
    def slots(self, blocks): return (torch.tensor(sorted(blocks), dtype=torch.long, device=self.used.device)[:, None] * self.per - self.start + torch.arange(self.per, device=self.used.device)).view(-1)
    def lend(self, blocks):                               # what they hold is forgotten, and they are not taken until back()
        if blocks: s = self.slots(blocks); o = self.owner[s]; self.where[o[o >= 0]] = -1; self.owner[s] = -1; self.used[s] = 1 << 61; self.lent += len(s)
    def back(self, blocks):
        if blocks: s = self.slots(blocks); self.used[s] = 0; self.lent -= len(s)
    def release(self):
        s = (self.used == 1 << 60).nonzero()[:, 0]; self.where[self.owner[s]] = -1; self.owner[s] = -1; self.used[s] = 0; self.held = 0
_pools, _lent = {}, set()                              # blocks lent to short conversations (hia_gen.py, Near)
def pool(cache, blocks):                                  # of a layer; None: all of these blocks of the text are in VRAM
    from vllm.v1.core import hia_ram
    if not hia_ram.first or not hia_ram.POOL or not bool((cache.table[:blocks] >= hia_ram.first).any()): return None
    p = _pools.get(cache.k.data_ptr())
    if p is None: p = _pools[cache.k.data_ptr()] = Pool(cache.k, hia_ram.first, hia_ram.POOL); p.lend(_lent)
    return p
class Index:
    """The means of the whole blocks of the sequence that a layer reads now, in the order of the text. A block is summed up again
    when its key scales are not those it had: another sequence costs a few ms per layer, and nothing has to be told of writes."""
    def __init__(self): self.n = 0
    def grow(self, blocks, bs, device):
        size = (blocks + 127) // 128 * 128; per = bs // C; n = self.n
        f, i = torch.float32, torch.int8
        for k, shape, t in (("sig", (size, bs), f), ("sub", (size * per, S, 128), i), ("scl", (size * per, S), f), ("cnt", (size * per, S), f), ("mean", (size * per, 264), i)):
            new = torch.empty(shape, dtype=t, device=device); old = self.__dict__.pop(k, None)     # one at a time: the old and the new take room together
            if old is not None: new[: len(old)] = old
            if k == "sig": new[n:] = float("nan")
            setattr(self, k, new); del old
        self.n = size
    def update(self, cache, cells):                       # the blocks that are whole within the first `cells` cells; returns their chunks
        bs = cache.bs; per = bs // C; nb = cells // bs; d = cache.k.device
        if nb > self.n: self.grow(nb, bs, d)
        now = cache.ks[cache.table[:nb].long(), :, 0].float(); self.table = cache.table[:nb].clone(); p = pool(cache, nb)
        if p is not None: p.seen(self.table.long(), now)
        new = (now != self.sig[:nb]).any(1).nonzero()[:, 0]
        for b in new.split(128):
            K, V = cache.blocks(b); at = (b[:, None] * per + torch.arange(per, device=b.device)).view(-1)
            self.sub[at], self.scl[at], self.cnt[at], self.mean[at] = summaries(K.view(-1, C, 128), V.view(-1, C, 128))
        self.sig[new] = now[new]
        return nb * per
def usable(cells, rows, window, kv_heads):
    if CTL: control()
    return MIN > 0 and not window and kv_heads == 1 and cells - rows >= max(MIN, OPEN * C)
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
    op = s.sub_(z).exp_().sum(1).topk(min(OPEN, len(ids)), sorted=False).indices                               # [G, OPEN], chunks in the order of the text
    if near is not None: cache = near.load(cache, op.unique()) or cache
    w = scan(qs, cache, None, op.int(), C, 8)
    m = w.sub_(torch.logaddexp(z, torch.logsumexp(w, -1, keepdim=True))).exp_().sum(1)
    t = m.topk(min(READ, m.shape[1]), sorted=False).indices
    return op.gather(1, t // (C // 8)) * (C // 8) + t % (C // 8), cache
def borrow(cache):                                        # the index of an earlier request whose text began in the same way, or a new one
    from vllm.v1.attention.ops import hia_gen
    L = hia_gen._layers.get(cache.k.data_ptr()); have = [(i, x) for i, x in enumerate(L.index) if x is not None and x.n and hia_gen._slots[i].req not in hia_gen._last] if L is not None else []
    if not have: return Index()
    n = min(64, len(cache.table)); now = cache.ks[cache.table[:n].long(), :, 0].float()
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
    for g in range(0, pieces, group):
        G = min(group, pieces - g); a, b = g * P, min((g + G) * P, T); Q = q[a:b]
        qq = Q if b - a == G * P else torch.cat([Q, Q[-1:].expand(G * P - (b - a), -1, -1)])
        cl, cache = choose(qq.reshape(G, P, 16, 128), direct, ix, ids, lo, base, scale, near); R = cl.shape[1]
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
