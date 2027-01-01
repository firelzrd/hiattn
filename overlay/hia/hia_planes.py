# The KV cache of layers with global attention in planes, for when the VRAM, and then the RAM, are short (docs/HIA.md): one layer of a block has
# four, each in a place of its own: the upper and lower 4 bits of the values and of the keys. A code of 8 bits has the smallest value and the
# step of its chunk of 64 cells and dimension, as rounding to one scale per cell loses twice as much with 4 bits; its upper half alone is the
# code with 4 bits. Four planes fit in a block. Which plane goes where: hia_ladder.py. The kernels read them where they are (gattn.cu, g_fill).
import numpy as np, torch
C, D, CELL, S = 64, 128, 264, 16                          # cells of a chunk; dimensions; bytes of a cell in the cache: 128 codes, their scale, of its key and its value; means of a chunk (hia.py)
V_HI, V_LO, K_HI, K_LO = range(4)
PLANE = 32768                                             # bytes of a plane's place. A place is a number: 4 * block + 0 to 3
HALF = PLANE // 2                                         # of a place, for the summaries of a pruned block: 16,044 bytes
places = {}                                               # in a worker, by the address of a layer's cache: [blocks in planes, 4] int32, where each plane is; -1: dropped. Without V_HI only the summaries are left, in the place at K_HI, its first half if V_LO is -1, its second if -2
layer = {}                                                # and the number of the layer
all_places = None                                         # the same places, [layers, blocks in planes, 4]
def mark_at(bs): return bs // C * (C * D // 2 + 4 * D)    # where the marks are in a plane at K_HI
def cells(block):                                         # [n, bs * 264] int8 -> codes and scales [n, bs, 2, 128], [n, bs, 2]
    x = block.view(len(block), -1, 2, CELL // 2); return x[..., :D], x[..., D:].contiguous().view(torch.float32)[..., 0]
def marks(s):                                             # a byte per cell from the scales of the keys, to tell one text from another
    x = s.contiguous().view(torch.int32); return ((x ^ x >> 8 ^ x >> 16) & 255).to(torch.uint8)
def split(block):
    """[n, bs * 264] int8, blocks as they are in the cache -> [n, 4, PLANE] uint8."""
    q, s = cells(block); n, bs = s.shape[:2]; h = bs // C; out = torch.zeros(n, 4, PLANE, dtype=torch.uint8, device=block.device); x = (q.float() * s[..., None]).view(n, h, C, 2, D)
    lo = x.amin(2).half(); step = ((x.amax(2) - lo.float()) / 255).half(); a, b = lo.float()[:, :, None], step.float()[:, :, None]
    c = torch.where(b > 0, (x - a) / b, 0.0).round().clamp(0, 255).to(torch.uint8); m = h * C * D // 2
    for kind, hi, low in ((1, V_HI, V_LO), (0, K_HI, K_LO)):
        y = c[:, :, :, kind]; u, l = y >> 4, y & 15
        out[:, hi, :m] = (u[..., ::2] | u[..., 1::2] << 4).reshape(n, m); out[:, low, :m] = (l[..., ::2] | l[..., 1::2] << 4).reshape(n, m)
        p = torch.stack([lo[:, :, kind], step[:, :, kind]], 2).reshape(n, -1).contiguous().view(torch.uint8); out[:, hi, m:m + p.shape[1]] = p
    e = mark_at(bs); out[:, K_HI, e:e + bs] = marks(s[..., 0]); return out
def join(hi, low, bs):
    """Planes of the values or of the keys, [n, PLANE] -> [n, bs, D] float. Without the lower one (None) a number is the middle of what it may have been."""
    n, h = len(hi), bs // C; m = h * C * D // 2; open_ = lambda p: torch.stack([p[:, :m] & 15, p[:, :m] >> 4], -1).view(n, h, C, D).float()
    p = hi[:, m:m + h * 4 * D].contiguous().view(torch.float16).float().view(n, h, 2, 1, D)
    return ((open_(hi) * 16 + (7.5 if low is None else open_(low))) * p[:, :, 1] + p[:, :, 0]).view(n, bs, D)
def planes(mem, at):                                      # mem: a layer's cache in planes, [n, PLANE / 16] complex128
    return mem[at.long()].view(torch.uint8)
def whole(mem, at, bs):
    """Blocks in planes, their places [n, 4], as int8 with one scale per cell: [n, bs, 2, 132]."""
    out = torch.empty(len(at), bs, 2, CELL // 2, dtype=torch.int8, device=at.device)
    for kind, hi, low in ((1, V_HI, V_LO), (0, K_HI, K_LO)):
        a, has = planes(mem, at[:, hi]), at[:, low] >= 0; x = join(a, None, bs); i = has.nonzero()[:, 0]
        if len(i): x[i] = join(a[i], planes(mem, at[i, low]), bs)
        s = x.abs().amax(-1).clamp(min=1e-20) / 127; out[:, :, kind, :D] = (x / s[..., None]).round().to(torch.int8); out[:, :, kind, D:] = s[..., None].contiguous().view(torch.int8)
    return out
# The summaries of a pruned block, in half a place: per chunk the means of alike keys as int8, the largest number of each in half precision, how many keys
# each stands for, and the mean of all values with its scale (hia.py, summaries), then the marks. The mean of all keys is made of the others again.
def parts(bs): h = bs // C; return [h * S * D, h * S * 2, h * S, h * CELL // 2, bs]
def int8(x): s = x.abs().amax(-1).clamp(min=1e-20) / 127; return (x / s[..., None]).round().to(torch.int8), s
def pack(sub, scl, cnt, row, mark):                       # [n * h, ...], [n, bs] -> [n, HALF] uint8
    n, bs = mark.shape; b = lambda x: x.contiguous().view(torch.uint8).view(n, -1); x = torch.cat([b(sub), b((scl * 127).half()), b(cnt.exp().round().to(torch.uint8)), b(row[:, CELL // 2:]), mark], 1); assert x.shape[1] == sum(parts(bs)) <= HALF
    return torch.nn.functional.pad(x, (0, HALF - x.shape[1]))
def unpack(p, bs):                                        # -> sub, scl, cnt, row of its chunks
    n, h = len(p), bs // C; q = [x.contiguous() for x in p[:, : sum(parts(bs))].split(parts(bs), 1)]; sub = q[0].view(torch.int8).view(n * h, S, D); scl = q[1].view(torch.float16).view(n * h, S).float() / 127; c = q[2].view(n * h, S).float()
    k, s = int8((sub.float() * (scl * c)[..., None]).sum(1) / C); return sub, scl, c.log(), torch.cat([k, s[:, None].contiguous().view(torch.int8), q[3].view(torch.int8).view(n * h, CELL // 2)], 1)
def summary(mem, at): return planes(mem, at[:, K_HI]).view(-1, 2, HALF)[torch.arange(len(at), device=at.device), (-1 - at[:, V_LO].long()).clamp(0, 1)]      # of pruned blocks, their places [n, 4]
def marks_at(mem, at, bs):                                # the marks of blocks in planes, pruned or not
    e = torch.where(at[:, V_HI] < 0, (-1 - at[:, V_LO].long()).clamp(0, 1) * HALF + sum(parts(bs)[:4]), mark_at(bs)); return planes(mem, at[:, K_HI]).gather(1, e[:, None] + torch.arange(bs, device=at.device))
def wide(mem): return mem.reshape(-1, 16).view(torch.complex128).view(-1, PLANE // 16)      # [blocks, 4 * PLANE] uint8 -> as planes() wants it
def halfs(c):                                             # cells [n, bs, 2, 132] -> keys and values [n * h, C, D] in bf16, as hia.py gives them to summaries()
    s = c[..., D:].contiguous().view(torch.float32); return (x.reshape(-1, C, D) for x in (c[..., :D].float() * s).to(torch.bfloat16).unbind(2))
def carry(mem, bs, todo, table=None, news=None, means=None, ram=1 << 40):
    """One layer in a worker, before all else in a step. mem: its part of the cache, [blocks, 4 * PLANE] uint8. todo: planes and summaries, both [n, 2] (from, to), as
    Ladder.copies() gives them: everything is read before the first is written. news: (blocks of the text, their places [n, 4]) for the table that the kernels read.
    means: hia.summaries, for blocks that are pruned. ram: the first block in RAM. In the order of the places in RAM, so that neighbours are one copy."""
    flat = mem.view(-1, PLANE); writes = []
    for t, size in zip(todo, (PLANE, HALF)):
        if not len(t): continue
        n = (t.cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).astype(np.int64); far = ram * 4 * PLANE // size; n = n[np.argsort(np.where(n[:, 1] >= far, n[:, 1], n[:, 0]), kind="stable")]; t = torch.as_tensor(n, device=mem.device); src = t[:, 0]; all = mem.view(-1, size); x = torch.empty(len(t), size, dtype=torch.uint8, device=mem.device); at = -1 - src
        old, new = ((src >= 0).nonzero()[:, 0], (src < 0).nonzero()[:, 0]); x[old] = all[src[old]]; writes.append((all, t[:, 1], x))
        if not len(new): continue
        if size == PLANE: u, i = (at[new] // 4).unique(return_inverse=True); f = torch.cat([split(mem[p, : bs * CELL].view(torch.int8)) for p in u.split(32)]); x[new] = f[i, at[new] % 4]; continue
        for i in new.split(32): p = table[at[i]]; K, V = halfs(whole(wide(mem), p, bs)); e = mark_at(bs); x[i] = pack(*means(K, V), flat[p[:, K_HI].long()][:, e:e + bs])
    for all, to, x in writes: all[to] = x
    if news is not None and len(news[0]): table[torch.as_tensor(news[0], device=table.device).long()] = torch.as_tensor(news[1], device=table.device).to(table.dtype)
def layers(runner):                                       # the caches of a worker, one per layer: groups share them
    c = runner.extensible_kv_cache; n = runner.kv_cache_config.num_blocks
    for i, stride in enumerate(c.segment_strides): assert stride == 4 * PLANE; yield c.buffer.segment_view(i)[: n * stride].view(n, stride)
def ready(runner, entries):
    """In a worker, once the cache has its size: the tables for blocks in planes."""
    global all_places
    m = list(layers(runner)); all_places = torch.full((len(m), entries, 4), -1, dtype=torch.int32, device=m[0].device); places.clear(); layer.clear()
    for i, x in enumerate(m): places[x.data_ptr()] = all_places[i]; layer[x.data_ptr()] = i
def work(runner, order):                                  # what the scheduler decided (hia_ram.py, orders)
    from vllm.v1.attention.ops import hia
    from vllm.v1.core import hia_ram
    bs = runner.kv_cache_config.kv_cache_groups[0].block_size; assert len(order["copies"]) == len(all_places)
    for i, x in enumerate(layers(runner)): carry(x, bs, order["copies"][i], all_places[i], order["news"][i], hia.summaries, hia_ram.first)
def join_blocks(runner, pairs):                           # (block in planes, block) that become whole again, after all other copies of the step
    bs = runner.kv_cache_config.kv_cache_groups[0].block_size; n = runner.kv_cache_config.num_blocks
    for i, x in enumerate(layers(runner)):
        for p in (pairs[j:j + 16] for j in range(0, len(pairs), 16)):
            a, b = torch.tensor([tuple(q) for q in p], device=x.device).unbind(1); x[b, : bs * CELL] = whole(wide(x), all_places[i][a - n], bs).view(len(p), -1).view(torch.uint8)
