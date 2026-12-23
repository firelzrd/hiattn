# HIA for the prompts of layers with global attention: a piece of 128 rows reads the means of all chunks of 64 cells, the
# clusters of 8 cells that weigh most for 16 of its rows, and every cell since the last complete chunk before the batch.
# The rows read are gathered for FlashAttention. A mean stands for its unread cells: their number enters as a bias, through
# dimensions that the queries and keys get on top of their 128.
import ctypes as CT, os, torch
class ScanArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("q", "keys", "bias", "list", "out")] + [(n, CT.c_int) for n in ("pieces", "lists", "n", "per", "grp", "is_bf")] + \
               [(n, CT.c_void_p) for n in ("k", "ks", "table")] + [(n, CT.c_longlong) for n in ("kb", "kslot", "sb", "sslot")] + [(n, CT.c_int) for n in ("bs", "only")]
class RowArgs(CT.Structure):
    _fields_ = [(n, CT.c_void_p) for n in ("K", "V", "mean", "bias", "clusters", "at", "ko", "vo")] + [(n, CT.c_int) for n in ("pieces", "chunks", "R", "lo", "total")]
_lib = None
def _call(name, a):
    global _lib
    if _lib is None:
        _lib = CT.CDLL(os.environ["VLLM_GATTN_LIB"])
        for f in (_lib.g_scan_run, _lib.g_rows_run): f.argtypes = [CT.c_void_p, CT.c_void_p]
    assert getattr(_lib, name)(CT.byref(a), torch.cuda.current_stream().cuda_stream) == 0
MIN = int(os.environ.get("VLLM_HIA_PP_MIN", "0"))         # cells from which prompts use it; 0: never
OPEN, READ = (int(x) for x in os.environ.get("VLLM_HIA_PP_READ", "384,1024").split(","))   # chunks opened, clusters read
CTL = os.environ.get("VLLM_HIA_CTL")                      # for studies: a file "MIN OPEN READ" that replaces these while the server runs
_ctl = 0
def control():
    global _ctl, MIN, OPEN, READ
    t = os.stat(CTL).st_mtime_ns if os.path.exists(CTL) else 0
    if t and t != _ctl: _ctl = t; MIN, OPEN, READ = (int(x) for x in open(CTL).read().split())
C, S, P, ROWS, WIDE = 64, 16, 128, 16, 160
_index = {}                                               # by the layer's cache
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
    def update(self, table, ks, K, V, cells):             # the blocks that are whole within the first `cells` cells; returns their chunks
        bs = ks.shape[1]; per = bs // C; nb = cells // bs
        if nb > self.n: self.grow(nb, bs, K.device)
        now = ks[table[:nb].long()].float(); new = (now != self.sig[:nb]).any(1).nonzero()[:, 0]
        for b in new.split(256):
            cell = (b[:, None] * bs + torch.arange(bs, device=b.device)).view(-1); at = (b[:, None] * per + torch.arange(per, device=b.device)).view(-1)
            self.sub[at], self.scl[at], self.cnt[at], self.mean[at] = summaries(K[cell].view(-1, C, 128), V[cell].view(-1, C, 128))
        self.sig[new] = now[new]
        return nb * per
def usable(cells, rows, window, kv_heads):
    if CTL: control()
    return MIN > 0 and not window and kv_heads == 1 and cells - rows >= max(MIN, OPEN * C)
def scan(qs, keys, bias, lists, per, grp, scales=None):   # keys in bf16, or int8 with their scales
    """Log-sum-exp of the logits per group of grp keys: [pieces, 256, chunks of a list * per / grp]."""
    G, n = qs.shape[0], lists.shape[1]; out = _scratch("scan%d" % grp, G * 256 * n * per // grp, torch.float32, qs.device).view(G, 256, -1)
    _call("g_scan_run", ScanArgs(qs.data_ptr(), keys.data_ptr(), bias.data_ptr() if bias is not None else None, lists.data_ptr(), out.data_ptr(), G, lists.shape[0], n, per, grp, 1,
                                    *(() if scales is None else (keys.data_ptr(), scales.data_ptr(), None, 0, 128, 0, 1))))
    return out
def choose(q, K, ix, ids, lo, end0, scale):
    """q [pieces, P, 16, 128]; the clusters that each piece reads, [pieces, READ]."""
    G = q.shape[0]; pick = torch.linspace(0, P - 1, ROWS, device=q.device).round().long()
    qs = (q[:, pick].reshape(G, 256, 128).float() * scale).half().contiguous()
    s = scan(qs, ix.sub, ix.cnt, ids[None], S, S, ix.scl); z = torch.logsumexp(s, -1, keepdim=True)
    if end0 > lo: z = torch.logaddexp(z, torch.logsumexp((qs @ K[lo:end0].to(torch.float16).T).float(), -1, keepdim=True))
    op = s.sub_(z).exp_().sum(1).topk(min(OPEN, len(ids)), sorted=False).indices                               # [G, OPEN], chunks in the order of the text
    w = scan(qs, K, None, op.int(), C, 8)
    m = w.sub_(torch.logaddexp(z, torch.logsumexp(w, -1, keepdim=True))).exp_().sum(1)
    t = m.topk(min(READ, m.shape[1]), sorted=False).indices
    return op.gather(1, t // (C // 8)) * (C // 8) + t % (C // 8)
def prompt(q, K, V, out, table, k_scales, cells, scale, key, flash, group=8):
    """q, out [T, 16, 128]; K, V [cells, 128] in bf16; k_scales [blocks, bs]."""
    T, d = q.shape[0], q.device; base = cells - T; ix = _index.setdefault(key, Index())
    nc = ix.update(table, k_scales, K, V, base); lo = nc * C; ids = torch.arange(nc, dtype=torch.int32, device=d)
    pieces = (T + P - 1) // P
    for g in range(0, pieces, group):
        G = min(group, pieces - g); a, b = g * P, min((g + G) * P, T); Q = q[a:b]
        qq = Q if b - a == G * P else torch.cat([Q, Q[-1:].expand(G * P - (b - a), -1, -1)])
        cl = choose(qq.reshape(G, P, 16, 128), K, ix, ids, lo, base, scale); R = cl.shape[1]
        left = torch.full((G, nc), float(C), device=d).scatter_add_(1, cl // (C // 8), torch.full((1, 1), -8.0, device=d).expand(cl.shape))
        # log of the unread cells, spread over the added dimensions; a chunk read whole drops out
        bias = torch.where(left > 0, left.clamp(min=1).log(), -60.0) / (scale * (WIDE - 128))
        lq = [min(P, b - a - i * P) for i in range(G)]; lens = [nc + R * 8 + a + base + (i * P + lq[i]) - lo for i in range(G)]; total = sum(lens)
        cu = torch.tensor([[0] + lq, [0] + lens], dtype=torch.int32).cumsum(1).to(torch.int32).to(d, non_blocking=True)
        kk = _scratch("k", total * WIDE, torch.bfloat16, d).view(total, 1, WIDE); vv = _scratch("v", total * WIDE, torch.bfloat16, d).view(total, 1, WIDE); at = cu[1].contiguous()
        _call("g_rows_run", RowArgs(K.data_ptr(), V.data_ptr(), ix.mean.data_ptr(), bias.data_ptr(), cl.data_ptr(), at.data_ptr(), kk.data_ptr(), vv.data_ptr(), G, nc, R, lo, total))
        w = torch.nn.functional.pad(Q, (0, WIDE - 128), value=1.0)
        out[a:b] = flash(q=w, k=kk, v=vv, cu_seqlens_q=cu[0], max_seqlen_q=P, cu_seqlens_k=at, max_seqlen_k=max(lens), softmax_scale=scale, causal=True, window_size=[-1, -1], softcap=0.0, fa_version=2)[..., :128]
