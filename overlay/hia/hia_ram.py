# HIA with a part of the KV cache in RAM: VLLM_HIA_RAM=GiB per GPU (0: off). The blocks of the pool from a certain number on are backed
# by host memory, mapped into the same address range, so that the kernels read them where they are. Only the layers with global
# attention get these blocks, when the VRAM is used up except for KEEP blocks: the other layers read all of their cells in every step.
# install() is called by the plugin glimmer_q4 in every process of vLLM and changes a few of its functions.
import ctypes, itertools, math, os
RAM = int(float(os.environ.get("VLLM_HIA_RAM", "0")) * 2**30)
KEEP = int(os.environ.get("VLLM_HIA_RAM_KEEP", "320"))      # blocks of VRAM that layers with global attention leave to the others; a very large number: all of their cells are in RAM
LEAST = KEEP * 2 // 5                                     # the same for requests that read all of their cells in every step. With nothing left, the next step of any request had no room for its windows
POOL = int(os.environ.get("VLLM_HIA_RAM_POOL") or 128 + 128 * int(os.environ.get("VLLM_HIA_TG_SLOTS", "4")))   # blocks of VRAM for copies of what was read lately from RAM (hia.py, Pool); 0: none
SHORT = int(os.environ.get("VLLM_HIA_TG", "0").split(",")[0]) or 1 << 40      # generation reads all cells in every step below this many tokens (hia_gen.py)
NEAR = min(int(os.environ.get("VLLM_HIA_RAM_NEAR", "256")), POOL * 2 // 5)     # of these, the most that are lent for whole copies of what short conversations have in RAM (hia_gen.py, Near)
TURNS = int(os.environ.get("VLLM_HIA_PP_TURNS", "8"))      # steps for the others after 8,192 tokens of a prompt; 0: as vLLM
PARK = int(os.environ.get("VLLM_HIA_RAM_PARK", "128"))     # blocks of VRAM to keep unused: what waiting conversations have there moves to RAM; 0: it is lost when others need the place
_tg = (os.environ.get("VLLM_HIA_TG", "0") + ",0,0").split(","); _pp = [int(os.environ.get("VLLM_HIA_PP_MIN") or 0), int((os.environ.get("VLLM_HIA_PP_READ") or "640").split(",")[0])]
LONG = max(int(_tg[1]) * 64 + 4096, _pp[1] * 64) if int(_tg[0]) > 0 and _pp[0] > 0 and POOL > 0 else 1 << 40      # from so many tokens found in the cache on every step can use HIA. It does so for what is in planes, also where full attention would be a little faster: to read the text again costs far more
SLOTS = int(os.environ.get("VLLM_HIA_TG_SLOTS", "4"))      # requests that generate with HIA at a time (hia_gen.py)
SHORT4 = int(os.environ.get("VLLM_HIA_RAM_SHORT", "0"))     # above 0: long conversations are kept in planes of 4 bits when memory is short (hia_planes.py, hia_ladder.py); so many blocks of RAM are kept unused for them
MODE = os.environ.get("VLLM_HIA_RAM_MODE", "")            # "": uma if CPU and GPU share one memory, else quality (mode()).     # what gives way, each time what generation opened least first, values before keys. quality: lower halves go to RAM, then upper ones, then lower ones are dropped there;
assert MODE in ("", "quality", "balanced", "speed", "uma"), "VLLM_HIA_RAM_MODE: quality, balanced, speed or uma"      # balanced: lower to RAM, then upper in their place; speed: lower ones are dropped, then upper go to RAM; uma: dropped, nothing moves. Last of all only summaries stay
OPENS = int(_tg[1] or 0)                                  # chunks that a choice of generation opens
first = 0                                                 # in a worker: the first block in RAM
halved = set()                                            # in a worker: requests that have blocks in planes
whole = 0                                                 # in a worker: the number of blocks, from which on blocks in planes are numbered; 0: there are none
def tell(device):                                         # a worker, before there is a scheduler, which must not start CUDA itself
    import torch
    with open(Scores.PATH + ".uma", "w") as f: f.write(str(int(getattr(torch.cuda.get_device_properties(device), "is_integrated", 0))))
def mode():
    try: one = open(Scores.PATH + ".uma").read() == "1"
    except OSError: one = False
    return MODE or ("uma" if one else "quality")
entries = lambda blocks: 3 * blocks                       # so many numbers for them
_host = False
def wrap(owner, name, make): setattr(owner, name, make(getattr(owner, name)))
class Queue:
    """The free blocks in two queues, VRAM and RAM, with the interface of FreeKVCacheBlockQueue."""
    def __init__(self, make, blocks, vram):
        self.vram, self.parts, self.wide = vram, (make([b for b in blocks if b.block_id < vram - POOL]), make([b for b in blocks if b.block_id >= vram])), False
        self.when, self.now, self.kept = {}, 0, 0           # by free block worth keeping: when it was freed; how many of them are in VRAM
        self.short = False                                  # the request asking now is one that reads all of its cells in every step
        self.left = 0                                       # what the other layers of the request asking now will take from the VRAM in this step
        self.need = 0                                       # and what its layers with global attention will take, from VRAM or RAM
        self.n, self.thin, self.lad = 1 << 60, None, None      # blocks from this number on are in planes: a number for each block of the text, wherever its planes are; those nobody uses; where they are (hia_ladder.py)
        self.live, self.asis, self.asks = set(), set(), None      # running requests that have such blocks, which only HIA can read; with the one asking now; that one
        self.passed = frozenset()                           # blocks to give away before all others that are in the prefix cache
    def of(self, b): return self.thin if b.block_id >= self.n else self.parts[b.block_id >= self.vram]
    def idles(self, ram):
        if self.lad is None: return 0
        if self.known[0] != self.lad.version: self.known = self.lad.version, self.unused_planes(0), self.unused_planes(1)
        return self.known[1 + ram]
    known = -1, 0, 0      # blocks to be had by giving up those in planes that nobody uses
    @property
    def idle(self): return self.idles(0) + self.idles(1)
    def unused(self, ram): return self.parts[1].num_free_blocks - (len(self.when) - self.kept - (self.thin.num_free_blocks if self.thin else 0)) if ram else self.parts[0].num_free_blocks - self.kept      # free blocks that hold nothing worth keeping
    @property
    def num_free_blocks(self): return sum(p.num_free_blocks for p in self.parts) + self.idle
    def popleft_n(self, n):
        v, r = self.parts
        if not self.wide:
            if n > v.num_free_blocks and self.lad is not None: self.reclaim(0, n - v.num_free_blocks)
            if n > v.num_free_blocks: raise ValueError("no VRAM left for %d blocks of the KV cache" % n)
            return self.spare(v, n)
        return [self.widest(v, r) for _ in range(n)]
    def widest(self, v, r):
        """A block for global attention: from VRAM while blocks there hold nothing worth keeping (KEEP of them are left to the others, or LEAST if every step reads this one), else what was left longest ago."""
        if self.lad is not None and self.unused(0) <= max(LEAST if self.short else KEEP, self.left) and self.unused(1) <= 0:
            if not self.reclaim(1, 8) and not r.num_free_blocks and v.num_free_blocks <= self.left: self.reclaim(0, 1)
        a, b = v._cached_head, r.fake_free_list_head.next_free_block
        if not r.num_free_blocks or v.num_free_blocks - self.kept > max(LEAST if self.short else KEEP, self.left): return self.spare(v, 1)[0]
        if a is None or v.num_free_blocks <= max(KEEP, self.left) or self.when.get(b.block_id, 0) <= self.when.get(a.block_id, 0): return self.gone(r.popleft())
        v.remove(a); return self.gone(a)
    def spare(self, v, n):
        """n blocks of VRAM: those that hold nothing worth keeping, wherever they are in the queue, before those of waiting conversations."""
        out = []; b = v.fake_free_list_head.next_free_block; m = min(n, v.num_free_blocks - self.kept) if self.kept else 0
        while len(out) < m and b is not v.fake_free_list_tail:
            if not self.when.get(b.block_id, 0): out.append(b)
            b = b.next_free_block
        for x in out: v.remove(x)
        return out + [self.gone(x) for x in v.popleft_n(n - len(out))]
    def gone(self, b):
        if self.when.pop(b.block_id, 0) and b.block_id < self.vram: self.kept -= 1
        return b
    def popleft(self): return self.popleft_n(1)[0]
    def remove(self, b): self.of(b).remove(b); self.gone(b)
    def append(self, b): self.append_n([b])
    def _split(self, name, blocks):
        if self.thin is not None and any(b.block_id >= self.n for b in blocks): self.put([b for b in blocks if b.block_id >= self.n], name == "append_n"); blocks = [b for b in blocks if b.block_id < self.n]
        for i, p in enumerate(self.parts): getattr(p, name)([b for b in blocks if (b.block_id >= self.vram) == bool(i)])
    def prepend_n(self, blocks): self._split("prepend_n", blocks)
    def append_n(self, blocks):
        self.now += 1; last = [b for b in blocks if b.block_id not in self.passed]; self._split("insert_before_cached", [b for b in blocks if b.block_id in self.passed]); self._split("append_n", last)
        self.when.update((b.block_id, self.now) for b in last); self.kept += sum(b.block_id < self.vram for b in last)
    def insert_before_cached(self, blocks): self._split("insert_before_cached", blocks)
    def reset_cached_head(self): self.when.clear(); self.kept = 0; [p.reset_cached_head() for p in self.parts]
    def get_all_free_blocks(self): return [b for p in self.parts for b in p.get_all_free_blocks()]
    def iter_blocks_after(self, cursor):
        for i, p in enumerate(self.parts):
            if cursor is None: yield from p.iter_blocks_after(None)
            elif self.of(cursor) is p: yield from p.iter_blocks_after(cursor); cursor = None
def is_wide(group):                                         # the target's layers with global attention: int8 per token and head
    mode = [getattr(getattr(x, "kv_quant_mode", None), "name", "") for x in group.kv_cache_specs.values()]
    return group.manager_config.manager_cls.__name__ == "FullAttentionManager" and set(mode) == {"INT8_PER_TOKEN_HEAD"}
def block_bytes(cfg):                                       # of all layers, as ExtensibleKVCache.bytes_per_block: groups share the regions
    return sum({t.offset + i * t.layer_stride: t.block_stride for t in cfg.kv_cache_tensors for i in range(len(t.layers))}.values())
def split(co, log):
    """The coordinator of the scheduler: two queues, and a count of free blocks for each kind of layer."""
    cfg, pool = co.kv_cache_config, co.block_pool; n = cfg.num_blocks; ram = RAM // block_bytes(cfg); vram = n - ram
    wide = [i for i, g in enumerate(cfg.kv_cache_groups) if is_wide(g)]
    log.info("HIA: %d blocks of the KV cache in VRAM, %d in RAM; groups %s", vram, ram, [(len(g.kv_cache_specs), g.manager_config.manager_cls.__name__, i in wide) for i, g in enumerate(cfg.kv_cache_groups)])
    assert wide, "VLLM_HIA_RAM: no layers with global attention in int8"
    least = POOL + max(min(KEEP, 320), 64)                  # with fewer a long prompt would wait for ever
    assert vram >= least, "HIA_RAM: only %d blocks of the KV cache fit in VRAM, at least %d are needed: raise UTIL, or set HIA_RAM=0" % (vram, least)
    old = pool.free_block_queue; q = pool.free_block_queue = Queue(type(old), old.get_all_free_blocks(), vram); pool.num_gpu_blocks -= POOL; need = {}
    def alloc(f):
        def g(*a, **k):
            q.wide = True
            try: return f(*a, **k)
            finally: q.wide = False
        return g
    def count(i, f):
        def g(*a, **k): need[i] = f(*a, **k); return need[i]
        return g
    for i in wide:
        m = co.single_type_managers[i]
        for name in ("allocate_new_blocks", "allocate_external_computed_blocks"): setattr(m, name, alloc(getattr(m, name)))
        for name in ("get_num_blocks_to_allocate",): setattr(m, name, count(i, getattr(m, name)))
    whole = co.get_num_blocks_to_allocate
    def total(*a, **k):
        need.clear(); t = whole(*a, **k); hits = k.get("new_computed_blocks") or (a[2] if len(a) > 2 else ()); g = sum(need.values()); v, r = (p.num_free_blocks for p in q.parts); w = t - g; v += q.idles(0); r += q.idles(1)
        rid = k.get("request_id") or a[0]
        if any(hits) and q.thin is not None: q.asis = q.live | ({rid} if q.fits(rid, k.get("num_local_computed_tokens") or 0) else set())
        thin = [b for blocks in hits for b in blocks if b.block_id >= q.n]
        if thin:                                            # they stop being unused: what they have is not to be had any more
            idle = [b.block_id - q.n for b in thin if b.ref_cnt == 0]; v -= q.idles(0) - q.unused_planes(0, idle); r -= q.idles(1) - q.unused_planes(1, idle)
            if rid in q.asis: t -= len(idle)                # no new blocks for them
            elif q.pruned(thin): return pool.num_gpu_blocks + 1      # they can only be read by HIA, whose slots are all in use: the request waits
            else: g += len(thin); t += len(thin) - len(idle); q.lad.hold[[b.block_id - q.n for b in thin]] = True      # each needs a whole block now, and is not pruned before
        for i, blocks in enumerate(hits):                   # blocks found in the cache leave the queues they are in
            free = [b for b in blocks if b.ref_cnt == 0 and not b.is_null and b.block_id < q.n]; x = sum(b.block_id < vram for b in free); v -= x; r -= len(free) - x
            if i in need: g -= len(free)
            else: w -= len(free)
        q.left, q.need = max(w, 0), max(g, 0)
        return t if w <= v and g <= max(v - max(w, 0) - KEEP, 0) + r else pool.num_gpu_blocks + 1
    co.get_num_blocks_to_allocate = total
def order(co):
    """What a request leaves behind its sliding windows can only serve a prompt that branches off there, but as the last blocks to be
    freed they pushed out what the next turn of every other conversation needs: one long prompt, and all of them were read again from
    the start. Now they go first, except for the windows before the places where prompts are known to go on: where the request itself
    went on from the cache, where it left a prefix shared with others, and the end of its prompt."""
    q, ends = co.block_pool.free_block_queue, {}            # by request: these places, in tokens
    def note(rid, i, n): ends.setdefault(rid, [0, 0, 0])[i] = n
    def hit(f):
        def g(request_id, new_computed_blocks, num_local_computed_tokens, *a, **k): note(request_id, 0, num_local_computed_tokens); return f(request_id, new_computed_blocks, num_local_computed_tokens, *a, **k)
        return g
    def cache(f):
        def g(request, *a, **k): note(request.request_id, 1, request.shared_prefix_boundary); return f(request, *a, **k)
        return g
    def skip(f):                                            # comes before a request gets blocks
        def g(request_id, n, num_prompt_tokens=None): note(request_id, 2, num_prompt_tokens or 0); q.short = (num_prompt_tokens or 0) < SHORT; return f(request_id, n, num_prompt_tokens)
        return g
    def free(f):
        def g(request, *a, **k):
            try: return f(request, *a, **k)
            finally: ends.pop(request.request_id, None)
        return g
    step = co.scheduler_block_size                          # a conversation can be taken up again after so many tokens or a multiple; blocks of the drafter have fewer
    def places(m, f):                                       # windows get a hash only before places that vLLM is told of
        def g(request, n, *a, replay_boundaries=(), **k): return f(request, n, *a, replay_boundaries=[*replay_boundaries, *rungs(request.num_prompt_tokens, step)[: 1 if hasattr(m, "tail_tokens") else None]], **k)
        return g
    def remove(m, f):
        size = m.block_size; need = -(-m.num_retained_tokens // size) + step // size
        def g(request_id, first, last):
            blocks = m.req_to_blocks.get(request_id, ()); last = min(last, len(blocks))
            if last <= first or blocks[last - 1].is_null: return f(request_id, first, last)
            keep = [(n // size - need, n // size + 1) for n in ends.get(request_id, ()) if n] + [(n // size - need, n // size + 1) for n in rungs(ends.get(request_id, (0, 0, 0))[2], step)[: 1 if hasattr(m, "tail_tokens") else None]]
            q.passed = {blocks[i].block_id for i in range(first, last) if not blocks[i].is_null and not any(a <= i < b for a, b in keep)}
            try: return f(request_id, first, last)
            finally: q.passed = frozenset()
        return g
    co.allocate_new_computed_blocks = hit(co.allocate_new_computed_blocks); co.cache_blocks = cache(co.cache_blocks); co.remove_skipped_blocks = skip(co.remove_skipped_blocks); co.free = free(co.free); co.pop_blocks_for_free = free(co.pop_blocks_for_free)
    for m in co.single_type_managers:
        if hasattr(m, "num_retained_tokens"): m._remove_blocks_in_range = remove(m, m._remove_blocks_in_range); m.cache_blocks = places(m, m.cache_blocks)
        if hasattr(m, "tail_tokens"): m.tail_tokens += step      # the drafter keeps only its window before the end of a step: and one block of the others more, as its last words may be changed
# Places to go back to: windows that are kept, so that a reply can be made anew, or an earlier message changed, without reading the whole text again. Whoever goes back d
# tokens reads at most about (base - 1) * d + SLACK blocks more than what comes after the change. Chosen by calculation for conversations of 90k to 1M tokens: finer bases
# need more memory for little time. The end of a prompt costs 47 to 57 blocks, 32 or more of them the drafter's, a place inside one 15.
ENDS, INNER = 1.5, 2                                      # base for the ends of prompts, where nearly everyone goes back to, and for places inside long ones
HOLD, SLACK = 4, 4                                        # the last ends of a conversation, always kept; blocks
SHARE, MOST = 0.25, 5                                     # of all blocks, the most that these places hold; how many times more is read again before old text is pruned instead
def rungs(prompt, size):
    """Where a prompt can be found again, in tokens, besides its end: 1, 2, 4, 8 ... blocks before it."""
    e = prompt // size; k, out = 1, []
    while e - k > 8: out.append((e - k) * size); k = max(int(k * INNER), k + 1)
    return out
def spare(ends, inner, end, size, hold=HOLD):
    """What the places of a conversation of `end` tokens are worth, without those that are always kept: (what is read again without one, by someone who goes back to just
    before the next, by the distance and by what the base allows; place), the least first. One place per power of the base, by distance, would leave gaps when places grow older."""
    ends = sorted(set(ends)); out = []; every = sorted({*ends, *inner}); inner = set(inner) - set(ends)
    for p, base, ok in (ends, ENDS, set(ends[:len(ends) - hold] if len(ends) > hold else ())), (every, INNER, inner):
        out += [((p[i + 1] - (p[i - 1] if i else 0) - SLACK * size) / max(abs(end - p[i + 1]), 1) / (base - 1), x) for i, x in enumerate(p[:-1]) if x in ok]
    return sorted(out)
def thin(ends, inner, end, size):
    """Those of them that are kept."""
    ends, inner = set(ends), set(inner)
    while (x := spare(ends, inner, end, size)) and x[0][0] <= 1: ends.discard(x[0][1]); inner.discard(x[0][1])
    return ends | inner
class Unit:
    """The blocks that a finished request left in the prefix cache, with their hashes, and the end of its prompt."""
    __slots__ = ("blocks", "end", "when", "rid", "shared", "talk", "mark")
    def __init__(self, end, when, rid, shared=False, talk=0, mark=False): self.blocks, self.end, self.when, self.rid, self.shared, self.talk, self.mark = {}, end, when, rid, shared, talk, mark
def units(co):
    """A conversation goes on from one place only, and needs all layers there: without its windows, 20 blocks, its global layers are worth
    nothing, and the other way round. So what a request leaves is one unit. When the conversation goes on, what is left of its last unit
    is given away first; many short turns of one conversation pushed out the windows of the others. When a unit loses a block, the rest
    goes too. And a block that others need in VRAM is not lost: what it holds moves to RAM.
    Among whole conversations the one left longest ago goes first: seconds to read it again per block are the same for all."""
    from vllm.v1.core.kv_cache_utils import get_group_id
    try: from vllm.v1.core import hia_rules
    except ImportError: import hia_rules
    pool, q, ms = co.block_pool, co.block_pool.free_block_queue, co.single_type_managers; size = ms[0].block_size; owner, slid, fresh, home, lost = {}, {}, {}, set(), []
    narrow = {i for i, g in enumerate(co.kv_cache_config.kv_cache_groups) if not is_wide(g)}
    co.hia_units = count = dict(replaced=0, killed=0, parked=0, back=0, planes=0, whole=0, marks=0)
    common = {}                                            # by hash: blocks of a short beginning that several share, and the unit of its windows. While those are there, short conversations read these blocks: they stay whole
    spot, talks, runs, number = {}, {}, {}, itertools.count(1)                          # by block: its place in the text; by request: the number of its conversation; running requests
    def drop(u):
        for i, (b, h) in u.blocks.items():
            if owner.get(i) is not u: continue
            del owner[i]
            if b.ref_cnt or b.block_hash != h or b.prev_free_block is None: continue
            if b.block_id >= q.n: q.lose(b); continue
            q.take(b); q.passed = {i}; q.append_n([b]); q.passed = frozenset()
        u.blocks = {}
    def own(u, blocks):
        for b in blocks:
            if b.is_null or b.block_hash is None: continue
            o = owner.get(b.block_id)
            if o is not None and o.shared: o.when = u.when; continue
            if o is not None: o.blocks.pop(b.block_id, None)
            u.blocks[b.block_id] = (b, b.block_hash); owner[b.block_id] = u
    def hit(f):
        def g(*a, **k):
            r = f(*a, **k); rid = k.get("request_id") or a[0]; n = k.get("num_local_computed_tokens") or 0; seen = set(); last = set()
            for m in ms:                                      # who left the last blocks found? The first ones may be from others with the same beginning
                b = m.req_to_blocks.get(rid, ())[n // m.block_size - 1:n // m.block_size] if n else (); last |= {owner[x.block_id].rid for x in b if x.block_id in owner}
            for m in ms:
                for b in m.req_to_blocks.get(rid, ()):
                    u = None if b.is_null else owner.get(b.block_id)
                    if u is not None and not u.shared: seen.add(u); del owner[b.block_id]; u.blocks.pop(b.block_id, None)
            rest[rid] = [u for u in seen if u.mark]          # it reads some blocks of these places; free() puts them together with the others again
            on = [u for u in seen if u.rid in last and n + 2 * size > u.end]      # the same conversation goes on
            fresh[rid] = all(u.mark for u in on); talks[rid] = on[0].talk if on else next(number)
            for u in on:
                if u.mark: continue                         # below
                count["replaced"] += 1; e = u.end // size; old = [b for b, h in u.blocks.values() if place.get(b.block_id, (0, 0))[1] == h and e - WIDTH - 1 <= place[b.block_id][0] < e and b.block_hash == h]
                if old: own(w := Unit(u.end, u.when, u.rid, False, u.talk, 2), old); marks.append(w); best.clear(); fresh_marks.append(w)      # someone may still go back to where it began
                drop(u)
            return r
        return g
    def where(m, i): return ((i + 1) * m.block_size - 1) // size      # places in the text are counted in blocks of the target
    def slide(m, f):
        def g(rid, a, z):
            blocks = m.req_to_blocks.get(rid, ()); x = [(where(m, i), b) for i, b in enumerate(blocks[a:min(z, len(blocks))], a) if not b.is_null and b.block_hash is not None]; r = f(rid, a, z)
            place.update((b.block_id, (i, b.block_hash)) for i, b in x)      # where in the text
            t = runs.get(rid); at = [n // size for n in rungs(t.num_prompt_tokens, size)] if t is not None and rid in talks and not hasattr(m, "tail_tokens") else []
            last = [n // size for n in (t.num_prompt_tokens, getattr(t, "shared_prefix_boundary", 0) or 0)] if at else []
            for i, b in x:
                e = min((e for e in at if e - WIDTH <= i < e), default=None)
                if e is None or b.ref_cnt or b.block_id in owner or any(n - WIDTH - 1 <= i < n for n in last): slid.setdefault(rid, []).append((i, b)); continue
                if (rid, e) not in new_places or new_places[rid, e] not in marks: new_places[rid, e] = u = Unit(e * size, q.now, rid, False, talks[rid], 1); marks.append(u)
                u = new_places[rid, e]; own(u, [b]); reach[u.talk] = t.num_prompt_tokens; best.clear()
                if u not in fresh_marks: fresh_marks.append(u)
            return r
        return g
    plain_windows = {i for i in narrow if not hasattr(ms[i], "tail_tokens")}; WIDTH = max((-(-ms[i].num_retained_tokens // size) for i in plain_windows), default=0)      # the drafter needs its own only near the end of a prompt. The end of a prompt keeps one block more: its last words may be changed
    marks, fresh_marks, place, rest, reach, stops, new_places = [], [], {}, {}, {}, {}, {}                                              # units of windows alone, the oldest first: places where a conversation can be taken up again, though it has gone on since
    def mark(request, talk, early, held):
        """What the windows of a request left behind: before its last few blocks, where its prompt began anew, and rarer further back (rungs, thin). Someone who changes an
        earlier message, or wants another reply, goes back there; with one block missing the whole text is read again. They hold until memory is short and
        nothing that comes before them can shrink (hia_rules.py). held: (place in the text, block) of the windows that stay with the conversation itself; places may share them."""
        reach.pop(talk, None); reach[talk] = request.num_prompt_tokens
        if len(reach) > 4096: stops.pop(t := next(iter(reach)), None); del reach[t]
        stops.setdefault(talk, set()).add(request.num_prompt_tokens // size); mine = [u for u in marks if u.talk == talk]; at = {}; since = {}
        for u in mine:                                      # neighbours have blocks in common: all places of the conversation are laid out anew
            since.setdefault(u.end // size, u.when)
            for b, h in u.blocks.values():
                if b.block_hash == h and place.get(b.block_id, (0, 0))[1] == h: at.setdefault(place[b.block_id][0], {}).setdefault(get_group_id(h), []).append(b)
        for i, b in early:
            if b.block_hash is not None: at.setdefault(i, {}).setdefault(get_group_id(b.block_hash), []).append(b)
        have = {i: set(x) for i, x in at.items()}
        for i, b in held:
            if b.block_hash is not None: have.setdefault(i, set()).add(get_group_id(b.block_hash))
        full = {i for i, x in have.items() if plain_windows <= x}; good = {i + 1 for i in full if all(k in full for k in range(max(i + 1 - WIDTH, 0), i + 1))}
        ends = good & stops[talk]; ends |= {e for e in (u.end // size for u in mine if u.mark == 2) if e in good}; inner = {e for e in good if e + 1 not in good or e in since} - ends
        keep = thin([e * size for e in ends], [e * size for e in inner], reach[talk], size); junk = Unit(0, 0, rid_of(request)); marks[:] = [u for u in marks if u.talk != talk]
        for e in sorted(keep):
            own(u := Unit(e, since.get(e // size, q.now), rid_of(request), False, talk, 2 if e // size in ends else 1), [b for i in range(max(e // size - WIDTH - (e // size in ends), 0), e // size) for g in (narrow if e // size in ends else plain_windows) for b in at.get(i, {}).pop(g, ())]); marks.append(u); fresh_marks.append(u)
        own(junk, [b for x in at.values() for y in x.values() for b in y]); drop(junk); marks.sort(key=lambda u: u.when)
        n = sum(len(u.blocks) for u in marks) - int(pool.num_gpu_blocks * SHARE)      # with many conversations and little memory they would push out the conversations themselves
        best.clear()
        while n > 0 and marks: n -= max(release(cheapest()[1]), 1); count["marks"] += 1
    def release(u):
        """A place is given up, but not the blocks that the next one of the conversation needs too. Returns how many hold nothing any more."""
        best.clear(); marks.remove(u)
        for v in marks:
            if v.talk == u.talk and u.end < v.end <= u.end + WIDTH * size: own(v, [b for b, h in list(u.blocks.values()) if v.end // size - WIDTH - (v.mark > 1) <= place.get(b.block_id, (-1, 0))[0]])
        n = sum(owner.get(i) is u for i in u.blocks); drop(u); return n
    def rid_of(request): return request.request_id
    best = []                                               # what cheapest() found, until the places change
    def cheapest():
        """The next place to give up, of any conversation, and its cost: by the measure of spare(), as if the bases grew. The last ends of each conversation come after all others.
        Costs are compared in powers of two; among equals the conversation left longest ago gives first."""
        if best or not marks: return best[0] if best else (0, None)
        by = {}; x = None; order = {t: i for i, t in enumerate(reach)}
        for u in marks:
            if u.mark < 3: by.setdefault(u.talk, ({}, {}))[u.mark == 1].setdefault(u.end, u)
        for hold in HOLD, 0:
            for t, (e, i) in by.items():
                y = spare(e, i, reach.get(t, 0), size, hold)
                if not y: continue
                key = math.frexp(max(y[0][0], 1))[1], order.get(t, -1)
                if x is None or key < x[0]: x = key, y[0][0], e.get(y[0][1]) or i[y[0][1]]
            if x: x = x[1] if hold else 1 << 60, x[2]; break
        best.append(x or (1 << 60, min(marks, key=lambda u: (u.when, u.end)))); return best[0]
    def has_places():
        c, u = cheapest(); return u is not None and c <= MOST, u is not None and c > MOST      # for hia_rules.py: near, far
    def drop_place(n, near):
        """Places are given up until n blocks more hold nothing. near: only those that cost little."""
        got = 0; some = False
        while got < n and has_places()[not near]: got += release(cheapest()[1]); count["marks"] += 1; some = True
        return some
    def lighten():
        """Before a step, if nothing can shrink (no planes): places to go back to are given up while VRAM and RAM together have less unused than the next steps may take, so that no conversation is lost for them."""
        lack = lambda: KEEP + 40 - sum(max(q.unused(ram), 0) for ram in (0, 1))
        for near in (True, False):
            if marks and lack() > 0: drop_place(lack(), near)
    q.lighten = lighten
    def free(free_):
        def g(request, *a, **k):
            rid = request.request_id; home.discard(rid); q.live.discard(rid); q.asis.discard(rid); runs.pop(rid, None); talk = talks.pop(rid, None) or next(number); spot.update((b.block_id, i) for j, m in enumerate(ms) if j not in narrow for i, b in enumerate(m.req_to_blocks.get(rid, ()))); early = slid.pop(rid, []) + [(place[b.block_id][0], b) for u in rest.pop(rid, ()) for b, h in u.blocks.values() if b.block_hash == h and b.block_id in place]; last = [b for g, m in enumerate(ms) if g not in narrow for b in m.req_to_blocks.get(rid, ())]; j = request.shared_prefix_boundary if fresh.pop(rid, True) else 0
            late = [(where(ms[g], i), b) for g in narrow for i, b in enumerate(ms[g].req_to_blocks.get(rid, ())) if not b.is_null and b.block_hash is not None]; place.update((b.block_id, (i, b.block_hash)) for i, b in late)
            r = free_(request, *a, **k)
            if j and request.num_prompt_tokens - j > 2 * size:        # windows at the end of a beginning shared by several: kept for the next of them
                own(w := Unit(j, q.now, rid, True), [b for i, b in early if b.block_hash is not None and j // size - WIDTH - 1 <= i < j // size]); late += [(i, b) for i, b in early if j // size - WIDTH - 1 <= i < j // size]; early = [(i, b) for i, b in early if not j // size - WIDTH - 1 <= i < j // size]
                if j < LONG: common.update((b.block_hash, w) for b in last if b.block_hash is not None and get_group_id(b.block_hash) not in narrow and spot.get(b.block_id, j) < j // size)
            e = request.num_prompt_tokens // size; f = max((i for i, _ in early + late), default=0) - WIDTH       # after a long reply its windows are not the last ones, but there the next turn goes on
            core = lambda i: e - WIDTH <= i < e or i > f
            zone = lambda i: core(i) or i in (e - WIDTH - 1, f)
            early += late; end = [b for i, b in early if core(i)]; extra = [b for i, b in early if zone(i) and not core(i)]      # what the request still had may be a place inside its prompt, too
            for x in [x for x in new_places if x[0] == rid]: del new_places[x]
            mark(request, talk, [(i, b) for i, b in early if not zone(i)], [(i, b) for i, b in early if zone(i)])
            if extra: own(u := Unit(request.num_prompt_tokens, q.now, rid, False, talk, 3), extra); marks.append(u); fresh_marks.append(u)      # the block more, for changed last words, is no part of the conversation itself
            own(Unit(request.num_prompt_tokens, q.now, rid, False, talk), end + last); return r
        return g
    def gone(f):
        def g(b):
            u = owner.pop(b.block_id, None)
            if u is not None:
                u.blocks.pop(b.block_id, None)
                if not move(b, u): lost.append(u)
            return f(b)
        return g
    def pop(f):
        def g(n):
            r = f(n)
            while lost:
                u = lost.pop(); count["killed"] += bool(u.blocks); drop(u)
            return r
        return g
    def kind(u): return "place" if u.mark else "talk"
    def door(u, asked, margin=True):
        """The next place in RAM, as hia_rules.py sees it, for a block of u."""
        r = q.parts[1]; d = r.fake_free_list_head.next_free_block; w = owner.get(d.block_id); some = r.num_free_blocks > 0; empty = some and not q.when.get(d.block_id, 0)
        return hia_rules.Door(empty, margin, asked, "" if not some else "other" if w is None else kind(w), w is None or w.when < u.when)
    def move(b, u):
        """A block in VRAM is given to someone else: what it holds goes to RAM in the same step, before the block is cleared (saved) and written.
        Not if the RAM is needed by the request that asks, or holds only what was left later."""
        r = q.parts[1]
        if not PARK or q.still or b.block_id >= q.vram or b.block_hash is None or r.num_free_blocks <= q.need: return False
        d = r.fake_free_list_head.next_free_block
        if hia_rules.enter(hia_rules.NOW, kind(u), door(u, True)) not in ("use", "replace"): return False
        r.popleft(); q.gone(d); pool._maybe_evict_cached_block(d); d.ref_cnt = 1; pool.move_block_hashes(b, d); spot[d.block_id] = spot.get(b.block_id, 0)
        u.blocks[d.block_id] = (d, d.block_hash); owner[d.block_id] = u; q.moves.append((b, d)); count["parked"] += 1; place[d.block_id] = place.get(b.block_id, (0, 0)); return True
    def park():
        """Before a step: blocks of the conversations left longest ago move to RAM, a few at a time, so that VRAM is unused when windows
        return (back). Windows first, but global layers are read in RAM as long as the next turn lasts."""
        v, r = q.parts; b = v._cached_head; stow(); todo, wide, asked = [], [], False; n = min(PARK - v.num_free_blocks + q.kept, 96)
        while b is not None and b is not v.fake_free_list_tail and len(todo) < n:
            u = owner.get(b.block_id)
            if u is not None and b.block_hash is not None and not (q.lad is not None and long(u) and get_group_id(b.block_hash) not in narrow): (todo if get_group_id(b.block_hash) in narrow else wide).append((b, u))
            b = b.next_free_block
        todo += wide[:n - len(todo)]
        for i, (b, u) in enumerate(todo):
            x = hia_rules.enter(hia_rules.AHEAD, kind(u), door(u, asked))
            if x == "ask": seats(len(todo) - i); asked = True; x = hia_rules.enter(hia_rules.AHEAD, kind(u), door(u, True))
            if x == "stay" or not away(b, u): break
    def seats(n):
        """Room in RAM for n blocks, by the rules (hia_rules.py): what is worth less shrinks or goes before a whole conversation does."""
        n -= max(q.unused(1), 0)
        if n > 0 and q.lad is not None: n -= shrink(1, n)
        elif n > 0: drop_place(n, True); drop_place(n - max(q.unused(1), 0), False)
    def away(b, u):                                         # a block that nobody uses goes to the next place in RAM
        r = q.parts[1]; d = r.fake_free_list_head.next_free_block
        if owner.get(b.block_id) is not u: return False
        q.wide = True; r.popleft(); q.gone(d); q.wide = False; pool._maybe_evict_cached_block(d); d.ref_cnt = 1
        while lost: count["killed"] += bool(lost[-1].blocks) and not lost[-1].mark; drop(lost.pop())
        if owner.get(b.block_id) is not u: d.ref_cnt = 0; r.append_n([d]); return False
        q.take(b); b.ref_cnt = 1; pool.move_block_hashes(b, d); del owner[b.block_id]; u.blocks.pop(b.block_id); u.blocks[d.block_id] = (d, d.block_hash); owner[d.block_id] = u
        ms[0]._pending_cow_copies.append((b, d)); count["parked"] += 1; spot[d.block_id] = spot.get(b.block_id, 0); place[d.block_id] = place.get(b.block_id, (0, 0)); return True
    def stow():
        """Places to go back to (mark) are read by nobody until someone does: they go to RAM at once, while VRAM is still to be had, as long as RAM is unused."""
        n = min(96, q.parts[0].num_free_blocks - KEEP)       # nobody can have them until the copies are done, two steps later: a prompt takes 204 blocks in a step
        for u in [u for u in fresh_marks if u.blocks]:
            for b, _ in list(u.blocks.values()):
                if b.block_id >= q.vram or b.ref_cnt or b.prev_free_block is None: continue
                d = door(u, False, n > 0)
                if hia_rules.enter(hia_rules.EARLY, "place", d) != "use" or not away(b, u):
                    if not d.empty: fresh_marks.clear()     # RAM is full: they stay where they are; else the rest follows in the next step
                    return
                n -= 1
        fresh_marks.clear()
    def copies(pairs):
        """The moves of this step, and the blocks to hold until they are done. All copies of a step run at once: a block that was to be moved
        and then became the target of another copy is not moved."""
        target = {x[1] for x in pairs}; out = []
        for b, d in q.moves:
            if b.block_id not in target: out.append((b, d)); continue
            u = owner.pop(d.block_id, None); pool._maybe_evict_cached_block(d); pool.free_blocks([d])
            if u is not None: u.blocks.pop(d.block_id, None); drop(u)
        q.moves.clear(); return out
    def back(f):
        def g(request_id, *a, **k):
            """A conversation goes on: its windows return to VRAM, because every step reads all of them. Blocks in planes become whole, unless
            HIA reads them (fits). Once, before the runner gets the
            numbers of its blocks; not those whose copy to RAM runs in this very step, nor for a place that holds something."""
            r = f(request_id, *a, **k)
            if request_id not in fresh or request_id in home: return r
            home.add(request_id); v = q.parts[0]
            if request_id in q.asis and any(b.block_id >= q.n for m in ms for b in m.req_to_blocks.get(request_id, ())): q.live.add(request_id)
            for j, m in enumerate(ms):                      # what is in planes becomes whole blocks, the only ones that full attention reads
                for i, b in enumerate(m.req_to_blocks.get(request_id, ())) if j not in narrow and q.thin is not None and request_id not in q.asis else ():
                    if b.block_id < q.n: continue
                    q.lad.hold[b.block_id - q.n] = True; leaving.add(b.block_id)
                    q.wide = True
                    try: d, = pool.get_new_blocks(1)
                    finally: q.wide = False
                    if b.ref_cnt == 1 and b.block_hash is not None: pool.move_block_hashes(b, d)
                    m._apply_cow(request_id, i, b, d); count["whole"] += 1
            busy = {d.block_id for m in ms for _, d in m._pending_cow_copies} | {d.block_id for _, d in q.moves}
            todo = [(m, i, b) for j, m in enumerate(ms) if j in narrow for i, b in enumerate(m.req_to_blocks.get(request_id, ())) if not b.is_null and b.block_id >= q.vram and b.block_id not in busy]
            for m, i, b in todo[:max(v.num_free_blocks - q.kept, 0)]:
                d, = pool.get_new_blocks(1)
                if b.ref_cnt == 1 and b.block_hash is not None and b.block_id not in owner: pool.move_block_hashes(b, d)
                m._apply_cow(request_id, i, b, d); count["back"] += 1
            return r
        return g
    def take(b):
        q.of(b).remove(b); plain(b)
        if b.block_id >= q.n: x = b.block_id - q.n; busy[x] = True; q.lad.version += 1
    plain = q.gone; q.take = q.remove = take; q.gone = gone(q.gone); q.popleft_n = pop(q.popleft_n); q.moves, q.copies, q.park, q.still, q.stowing = [], copies, park, False, lambda: bool(fresh_marks)
    q.adopt = lambda rid, end, blocks: own(Unit(end, q.now, rid, False, next(number)), blocks)      # hia_keep.py: blocks that were read from files
    # Blocks in planes: number `n + x` is a block of the text for good, while its planes move (hia_ladder.py). They have hashes and are found like others.
    long = lambda u: u.end >= LONG and not u.shared
    def fits(rid, found, pruned=False):
        """Can this request read blocks in planes? Only HIA does so: from a certain length on, one of SLOTS at a time, and rather not for the last few tokens of a
        prompt, which are read like those of a generation, by a choice made for something else. What is saved to files must be whole."""
        r = q.asks; return r is not None and r.request_id == rid and found >= LONG and (pruned or r.num_tokens - found > 16) and not getattr(r, "hia_save", None) and len(q.live - {rid}) < SLOTS
    q.fits = fits
    def pruned(blocks): return bool(blocks) and bool(q.lad.pruned[:, [b.block_id - q.n for b in blocks]].any())
    def unused_planes(ram, but=()):
        """Whole blocks to be had in this memory, in every layer, if what nobody uses is given up (except `but`)."""
        d = q.lad; e = d.live & ~busy; e[list(but)] = False; a = d.at[:, e]; edge = 4 * d.vram; here = lambda a: (a >= edge) if ram else (a >= 0) & (a < edge)
        m = d.mate[:, e]; two = (m >= 0) & here(a[..., K_HI]); shared = np.where(e[m], 1, 2) * two      # two pruned ones share a place, which is to be had if nobody uses either
        return int((d.free[ram].sum(1) + here(a).sum((1, 2)) - shared.sum(1) // 2).min()) // 4
    leaving, left = set(), []                               # blocks in planes that this step makes whole again; those of them that nobody needs any more
    def empty(b):
        if b.block_id in leaving: left.append(b); return    # vLLM gives them up before the step runs, but its workers are yet to read them: their planes go after orders()
        x = b.block_id - q.n; busy[x] = False; b.ref_cnt = 0; q.lad.end(x)      # nobody needs it (not in a queue)
    def put(blocks, keep):
        for b in blocks:
            if keep and b.block_hash is not None: x = b.block_id - q.n; q.thin.append(b); busy[x] = False; q.lad.version += 1
            else: pool._maybe_evict_cached_block(b); empty(b)
    def lose(b): take(b); pool._maybe_evict_cached_block(b); empty(b)
    def home_again(ram, k=1 << 30):
        """Up to k blocks that planes do not need any more are free blocks again. Used at once if need be: the runner moves planes before all else (saved)."""
        got = [pool.blocks[b] for b in q.lad.back(ram, min(k, q.lad.spare(ram) // 4))]
        for x in got: x.ref_cnt = 0
        q.parts[ram].prepend_n(got); return len(got)
    def shrink(ram, k):
        """k blocks of VRAM or RAM through the steps of MODE, or as many as there are."""
        try: q.lad.make(ram, 4 * k)
        except hia_ladder.Full: pass
        return home_again(ram, k)
    def reclaim(ram, k):
        """The same, but then the last step of hia_rules.py: what was left longest ago is given up as a whole."""
        got = shrink(ram, k)
        while got < k and q.thin.num_free_blocks:
            t = q.thin.fake_free_list_head.next_free_block; u = owner.get(t.block_id)
            if u is None: lose(t)
            else: count["killed"] += 1; drop(u)
            got += home_again(ram, k - got)
        return got
    def more(k):                                            # the ladder asks for blocks of RAM
        r = q.parts[1]; b = r.fake_free_list_head.next_free_block; got = []; k = min(k, q.unused(1) - max(q.need, 0))
        while len(got) < k and b is not r.fake_free_list_tail:
            if not q.when.get(b.block_id, 0): got.append(b)
            b = b.next_free_block
        for b in got: r.remove(b); q.gone(b); pool._maybe_evict_cached_block(b); b.ref_cnt = 1
        q.lad.give([b.block_id for b in got])
        while lost: drop(lost.pop())
    def close(b, talk, users):
        """A whole block of a long conversation goes into planes. users: (manager, its number, request, place in the text) of the running requests that have it."""
        x = q.lad.close(b.block_id, talk, spot.get(b.block_id, 0), *seen()[::-1, :, b.block_id]); d = pool.blocks[q.n + x]; t = q.when.get(b.block_id, 0); u = owner.pop(b.block_id, None)
        if b.ref_cnt == 0: q.of(b).remove(b); plain(b)
        pool.move_block_hashes(b, d); d.ref_cnt, b.ref_cnt = b.ref_cnt, 1; busy[x] = bool(users); q.lad.version += 1
        if not users: q.thin.append(d); q.when[d.block_id] = t
        for m, g, rid, i in users: m.req_to_blocks[rid][i] = d; q.swaps.append((rid, g, i, d.block_id)); q.live.add(rid)
        if u is not None: u.blocks.pop(b.block_id, None); u.blocks[d.block_id] = (d, d.block_hash); owner[d.block_id] = u
        q.closed.append((b.block_id, d.block_id)); count["planes"] += 1
    def seen(): return q.scores.seen                       # [2, layers, blocks]: times opened, and when last
    def candidates(ram):
        """Whole blocks of long conversations in this memory that could go into planes: of those that wait, and those that run and are far enough from their end that
        no step reads them but through HIA. As (block, conversation, users)."""
        for h in [h for h, w in common.items() if not w.blocks]: del common[h]
        here = lambda b: (b.block_id >= q.vram) == bool(ram) and b.block_id < q.n and not b.is_null and b.block_hash is not None and b.block_hash not in common; out = []; users = {}; ok = set()
        b = q.parts[ram]._cached_head
        while b is not None and b is not q.parts[ram].fake_free_list_tail:
            u = owner.get(b.block_id)
            if u is not None and here(b) and long(u) and get_group_id(b.block_hash) not in narrow: out.append((b, u.talk, ()))
            b = b.next_free_block
        room = SLOTS - len(q.live)
        for rid, r in runs.items():
            if q.sent.get(rid, 0) < LONG + 2 * size or getattr(r, "hia_save", None) or r.is_finished(): continue
            if rid not in q.live:
                if room <= 0: continue
                room -= 1
            ok.add(rid)
        for g, m in enumerate(ms):
            for rid in runs if g not in narrow else ():
                for i, b in enumerate(m.req_to_blocks.get(rid, ())[: max(q.sent[rid] // size - 2, 0) if rid in ok else None]):
                    if here(b): users.setdefault(b.block_id, []).append((m, g, rid, i))
        for i, us in users.items():
            b = pool.blocks[i]
            if len(us) == b.ref_cnt and all(rid in ok for _, _, rid, _ in us): spot[i] = us[0][3]; out.append((b, talks.setdefault(us[0][2], next(number)), us))
        return out
    def wholes(ram, n):
        """The ladder has no lower halves left there: more whole blocks go into planes, so that nothing is pruned or given up before."""
        c = () if q.dry[ram] else pick(ram, max(n, 32))
        if not c: q.dry[ram] = True                        # until the next step
        return bool(c)
    def pick(ram, n):                                      # those opened least first
        c = candidates(ram)
        if not c: return c
        s, t = np.asarray(seen()[:, :, [x[0].block_id for x in c]]); c = [c[i] for i in np.lexsort((t.max(0), np.where(s > 0, np.frexp(s)[1], 0).sum(0)))[:n]]
        for x in c: close(*x)
        return c
    def convert(ram, k):
        """Before k blocks are made free: enough whole blocks go into planes, those opened least first, that the ladder has what comes first to choose from."""
        n = min(-(-(8 * k - q.lad.lows(ram)) // 2), 128)
        if n > 0: pick(ram, n)
    def tighten():
        """Before a step, when little is unused: long conversations shrink, so that what the step gives out is there. RAM first, as planes, windows and short conversations go there."""
        d = q.lad; q.need = q.left = 0; q.dry = [False, False]; q.sent = {rid: r.num_computed_tokens for rid, r in runs.items()}      # what the workers know: not the requests that begin in this step, nor what it adds to others
        for ram in (0, 1): home_again(ram)
        if q.rest > 0: q.rest -= 1; return
        new = seen()[:, :, q.n:]; np.maximum(d.seen, new[0], out=d.seen); np.maximum(d.last, new[1], out=d.last); n = KEEP + 40 - q.unused(0)
        if n > 0 and not d.live.any() and not candidates(0) and not candidates(1): n = 0
        n = min(n + 16, 160) if n > 0 else 0; k = SHORT4 + min(max(PARK - q.unused(0), 0), 96) + (n if d.mode != "uma" else 0) - q.unused(1); got = 0
        if n and k > 0: convert(1, min(k, 160)); got += shrink(1, min(k, 160))
        if n > 0: convert(0, n); got += shrink(0, n)
        if n and not got: q.rest = 16                       # nothing to be had: not at every step
    def orders():
        try: return tell_workers()
        finally:
            leaving.clear()
            while left: empty(left.pop())
    def tell_workers():
        """What the workers do before the next step, once: planes to move, where they are then, blocks of running requests that have another number now."""
        d = q.lad
        if d.version == q.known_by and not q.closed: return None
        q.known_by = d.version; c, news = d.copies(), d.news()
        if not q.closed and not any(len(x) for y in c for x in y) and not any(len(e) for e, _ in news): return None
        r = dict(copies=c, news=news, closed=list(q.closed), swaps=list(q.swaps)); q.closed.clear(); q.swaps.clear(); return r
    def forget(f):
        def g():
            for b in list(q.thin.get_all_free_blocks()): lose(b)
            for ram in (0, 1): home_again(ram)
            f(); spot.clear()
        return g
    q.runs, q.pruned, q.closed, q.swaps = runs, pruned, [], []
    if SHORT4 > 0:
        import copy, numpy as np; K_HI = 2
        try: from vllm.v1.core import hia_ladder
        except ImportError: import hia_ladder
        q.n = len(pool.blocks); E = entries(q.n); layers = [len(g.kv_cache_specs) for i, g in enumerate(co.kv_cache_config.kv_cache_groups) if i not in narrow][0]; busy = np.zeros(E, bool); q.rest = q.known_by = 0; q.sent = {}; q.dry = [False, False]
        q.scores = Scores(q.n, layers); q.thin = type(q.parts[1])([]); q.lad = hia_ladder.Ladder(q.n, q.vram, layers, E, mode(), -(-5 * OPENS // (4 * (size // 64))), more, wholes, has_places, drop_place)
        q.put, q.lose, q.reclaim, q.unused_planes, q.tighten, q.orders, q.reset_cached_head = put, lose, reclaim, unused_planes, tighten, orders, forget(q.reset_cached_head)
        for i in range(E): b = copy.copy(pool.blocks[q.vram]); b.block_id = q.n + i; b.ref_cnt = 0; b.block_hash = b.block_hash_num_tokens = b.prev_free_block = b.next_free_block = None; pool.blocks.append(b)
        assert pool.cached_block_hash_to_block._blocks is pool.blocks
    for m in ms:
        if hasattr(m, "num_retained_tokens"): m._remove_blocks_in_range = slide(m, m._remove_blocks_in_range)
    co.allocate_new_computed_blocks = hit(co.allocate_new_computed_blocks); co.free = free(co.free); co.pop_blocks_for_free = free(co.pop_blocks_for_free)
    if PARK > 0: co.allocate_new_blocks = back(co.allocate_new_blocks)
class Scores:
    """How often generation opened the chunks of each block, per layer, counted by the first GPU's worker and read by the scheduler from a small file. The
    counts go with what a block holds. By number of the block, those in planes after the others. A few steps old when they are read. Beside each count the
    step when a chunk of the block was opened last, or when the block was given out, if none was yet."""
    PATH = os.environ.get("VLLM_HIA_SCORES", "/tmp/hia_scores")      # of this container
    def __init__(self, blocks, layers, device=None):
        import numpy as np
        self.shape = 2, layers, blocks + entries(blocks); self.t, self.at, self.way = None, 0, None
        if device is None: self.seen = np.memmap(self.PATH, np.int32, "w+", shape=self.shape); return
        import torch
        self.all = torch.zeros(self.shape, dtype=torch.int32, device=device); self.t, self.last = self.all; self.host = torch.zeros(self.shape, dtype=torch.int32, pin_memory=device.type == "cuda"); self.seen = None
    def add(self, layer, blocks): self.t[layer].index_add_(0, blocks, self.t.new_ones(1).expand(len(blocks))); self.last[layer, blocks] = self.at
    def read(self, layer, blocks): t = self.t[layer]; t[blocks] = t[blocks].clamp(min=1); self.last[layer, blocks] = self.at      # by a prompt: that counts once, however often
    def fresh(self, blocks): self.t[:, blocks] = 0; self.last[:, blocks] = self.at
    def step(self, closed, zero, pairs):
        """In the worker, once per step: new blocks start at 0, copies take the count along, in the order of saved()."""
        import numpy as np, torch
        t = self.all; d = t.device; n = t.shape[2] // 4; pairs = [tuple(x) for x in pairs]
        if closed: a = torch.tensor(closed, device=d); t[..., a[:, 1]] = t[..., a[:, 0]]
        for i, p in enumerate(([x for x in pairs if x[0] < n], [x for x in pairs if x[0] >= n])):
            if p: a = torch.tensor(p, device=d); old = t[..., a[:, 0]]
            if i == 0 and zero: self.fresh(torch.tensor(zero, device=d))
            if p: t[..., a[:, 1]] = old
        self.at += 1
        if self.way is not None and self.way.query():
            if self.seen is None and os.path.exists(self.PATH) and os.path.getsize(self.PATH) == 4 * t.numel(): self.seen = np.memmap(self.PATH, np.int32, "r+", shape=self.shape)
            if self.seen is not None: self.seen[:] = self.host.numpy()
            self.way = None
        if self.way is None and self.at % 16 == 0: self.host.copy_(t, non_blocking=True); self.way = torch.cuda.Event() if d.type == "cuda" else type("E", (), dict(query=lambda s: True, record=lambda s: 0))(); self.way.record()
scores = None                                             # in the worker that counts
def turns(S):
    """While a long prompt is read, 8,192 tokens at a time, every other request got one step per piece, which takes seconds. After a
    piece now come TURNS steps without prompts, fewer after a smaller one, if there is anything to generate. And while other requests
    wait or are read too, one prompt gets at most 3/4 of a step: a short message had to wait for the end of the long prompt."""
    def make(f):
        def g(self, throttle_prefills=False):
            left = getattr(self, "hia_turns", 0)
            c = self.scheduler_config; more = self.get_request_counts()[1] + sum(r.is_prefill_chunk for r in self.running) > 1
            if not hasattr(self, "hia_cap"): self.hia_cap = c.long_prefill_token_threshold
            c.long_prefill_token_threshold = self.hia_cap or (c.max_num_batched_tokens * 3 // 4 if more else 0)
            if left > 0:
                self.hia_turns = left - 1; bound, self.prefill_capacity_bound = self.prefill_capacity_bound, False
                try: out = f(self, True)
                finally: self.prefill_capacity_bound = bound
            else: out = f(self, throttle_prefills)
            most = max(out.num_scheduled_tokens.values(), default=0)      # a request that generates has 16
            if most >= 256: self.hia_turns = -(-TURNS * out.total_num_scheduled_tokens // c.max_num_batched_tokens)
            return out
        return g
    wrap(S, "schedule", make)
def lookup(f):
    """What has only its summaries left can be read by HIA alone. For a request that finds too little for that it is not in the cache."""
    def g(self, request, *a, **k):
        q = self.block_pool.free_block_queue; r = f(self, request, *a, **k)
        if getattr(q, "lad", None) is None or r[1] >= LONG and not getattr(request, "hia_save", None) or not q.pruned([b for x in r[0].blocks for b in x if b.block_id >= q.n]): return r
        pool = self.block_pool; find = pool.get_cached_block
        def whole(b):                                       # another copy of the same text, if this one is pruned
            if b.block_id < q.n or not q.pruned([b]): return b
            return next((c for c in map(pool.blocks.__getitem__, pool.cached_block_hash_to_block._dup_ids.get(b.block_hash, ())) if c.block_id < q.n or not q.pruned([c])), None)
        def strict(*a, **k): x = find(*a, **k); x = x and [whole(b) for b in x]; return None if x and None in x else x
        pool.get_cached_block = strict
        try: return f(self, request, *a, **k)
        finally: del pool.get_cached_block
    return g
def saved(f, caches, num_blocks, work=None, whole_again=None, rename=None):
    """The runner fills blocks that were given out with zeros, then runs the copies of the step. What a block held must be in RAM before that.
    Planes move before all else (work); blocks in planes become whole blocks after all else (whole_again)."""
    from vllm.v1.worker import utils
    global act
    def act(o):
        work(o)
        for x in o["swaps"]:
            if rename(*x): halved.add(x[0])
        if scores is not None: scores.step(o["closed"], (), ())
    def g(out):
        o = getattr(out, "hia", None); n = num_blocks()
        halved.difference_update(getattr(out, "finished_req_ids", None) or (), getattr(out, "preempted_req_ids", None) or ())
        if whole:
            for r in getattr(out, "scheduled_new_reqs", None) or (): (halved.add if any(max(b, default=0) >= whole for b in r.block_ids) else halved.discard)(r.req_id)
        if o: act(o)
        pairs = out.kv_cache_block_copies or []; zero = set(out.new_block_ids_to_zero or ())
        if scores is not None: scores.step((), sorted(zero), pairs)
        late = [x for x in pairs if x.src_block_id >= n]; rest = [x for x in pairs if x.src_block_id < n]; early = [x for x in rest if x.src_block_id in zero]
        if not late and not early: return f(out)
        utils.copy_kv_cache_blocks_inplace(caches(), n, early); out.kv_cache_block_copies = [x for x in rest if x.src_block_id not in zero] or None
        try: r = f(out)
        finally: out.kv_cache_block_copies = pairs
        if late: whole_again([(x.src_block_id, x.dst_block_id) for x in late])
        return r
    return g
act = None                                                # in a worker: does what orders() says
def now(worker, o): act(o)                                # by a call of its own instead of the next step's (hia_keep.py)
def renamer(runner):
    def rename(rid, group, place, block):                   # a block of a running request has another number from now on
        i = runner.req_states.req_id_to_index.get(rid)
        if i is not None: runner.block_tables.block_tables[group].stage_write(i, place, [block])
        return i is not None
    return rename
def ask(q, request, f):
    """A request asks for blocks. If it gets them it runs from now on."""
    q.asks = request; r = f()
    if r is not None and hasattr(q, "runs"): q.runs[request.request_id] = request
    return r
def before(q, some):                                        # a step
    if some and q.lad is not None: q.tighten()
    elif some and hasattr(q, "lighten"): q.lighten()
    if some and PARK > 0 and hasattr(q, "park") and (q.unused(0) < PARK or q.stowing()): q.park()
def install():
    if RAM <= 0: return
    from vllm.logger import init_logger
    from vllm.utils import vmm_driver
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.worker import extensible_kv_cache as X, gpu_worker
    from vllm.v1.core import hia_planes
    log = init_logger("vllm.hia_ram")
    if getattr(X, "_hia_ram", False): return
    X._hia_ram = True
    def create(f):
        def g(self, size, device_index, export_handle_types=0):
            if not _host: return f(self, size, device_index, export_handle_types)
            p = self._make_alloc_prop(device_index, 0); p.location.type, p.location.id = 3, 0; p.requestedHandleTypes = 0; p.allocFlags.gpuDirectRDMACapable = 0    # CU_MEM_LOCATION_TYPE_HOST_NUMA
            h = vmm_driver.MemHandle(); self._check(self._fns["create"](ctypes.byref(h), size, ctypes.byref(p), 0)); return h.value
        return g
    wrap(vmm_driver.CudaVmmDriver, "create", create)
    def commit(f):
        def g(self, num_blocks, defragment=False, shrink=False):
            global _host
            v = getattr(self, "hia_vram", None)
            if v is None or num_blocks <= v: return f(self, num_blocks, defragment=defragment, shrink=shrink)
            f(self, v, defragment=defragment, shrink=shrink); _host = True
            try: f(self, num_blocks)
            finally: _host = False
        return g
    wrap(X.ExtensibleKVCache, "commit", commit)
    def measure(f):
        def g(kv_cache, *a, **k): return min(f(kv_cache, *a, **k) + RAM // kv_cache.bytes_per_block, kv_cache.capacity_blocks)
        return g
    def extend(f):
        def g(runner, config, num_blocks):
            global first, whole, scores
            first = runner.extensible_kv_cache.hia_vram = num_blocks - RAM // runner.extensible_kv_cache.bytes_per_block
            runner.update_requests = saved(runner.update_requests, lambda: [*runner.kv_caches, *runner.replayssm_block_copy_tensors], lambda: runner.kv_cache_config.num_blocks, lambda o: hia_planes.work(runner, o), lambda p: hia_planes.join_blocks(runner, p), renamer(runner))
            r = f(runner, config, num_blocks); whole = num_blocks if SHORT4 > 0 and first < num_blocks else 0
            if whole:
                if runner.device.index == 0: tell(runner.device)
                hia_planes.ready(runner, entries(num_blocks))
                if runner.device.index == 0: scores = Scores(num_blocks, len(hia_planes.all_places), runner.device)
            return r
        return g
    for name, make in (("measure_kv_cache_blocks", measure), ("extend_kv_cache", extend)):
        new = make(getattr(X, name))
        for m in (X, gpu_worker):
            if hasattr(m, name): setattr(m, name, new)
    wrap(gpu_worker.Worker, "determine_available_memory", lambda f: lambda self, *a, **k: f(self, *a, **k) + RAM)
    def init(f):
        def g(self, *a, **k): f(self, *a, **k); split(self, log); order(self); units(self)
        return g
    wrap(kv_cache_coordinator.KVCacheCoordinator, "__init__", init)
    from vllm.v1.core.sched.scheduler import Scheduler
    if TURNS > 0: turns(Scheduler)
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    def take(f):
        def g(self):
            pairs, held = f(self); q = self.block_pool.free_block_queue
            if not getattr(q, "moves", None): return pairs, held
            more = q.copies(pairs); return pairs + [KVCacheBlockCopy(b.block_id, d.block_id) for b, d in more], held + [d for _, d in more]
        return g
    wrap(KVCacheManager, "take_kv_cache_block_copies", take)
    def asks(f):
        def g(self, request, *a, **k): return ask(self.block_pool.free_block_queue, request, lambda: f(self, request, *a, **k))
        return g
    wrap(KVCacheManager, "allocate_slots", asks); wrap(KVCacheManager, "get_computed_blocks", lookup)
    def schedule(f):
        def g(self, *a, **k):
            q = self.kv_cache_manager.block_pool.free_block_queue
            before(q, self.running or self.waiting); out = f(self, *a, **k)
            if q.lad is not None and out.total_num_scheduled_tokens: out.hia = q.orders()      # without tokens there is no step that would do it
            return out
        return g
    wrap(Scheduler, "schedule", schedule)
