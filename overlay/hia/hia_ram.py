# HIA with a part of the KV cache in RAM: VLLM_HIA_RAM=GiB per GPU (0: off). The blocks of the pool from a certain number on are backed
# by host memory, mapped into the same address range, so that the kernels read them where they are. Only the layers with global
# attention get these blocks, when the VRAM is used up except for KEEP blocks: the other layers read all of their cells in every step.
# install() is called by the plugin glimmer_q4 in every process of vLLM and changes a few of its functions.
import ctypes, os
RAM = int(float(os.environ.get("VLLM_HIA_RAM", "0")) * 2**30)
KEEP = int(os.environ.get("VLLM_HIA_RAM_KEEP", "320"))      # blocks of VRAM that layers with global attention leave to the others; a very large number: all of their cells are in RAM
LEAST = KEEP * 2 // 5                                     # the same for requests that read all of their cells in every step. With nothing left, the next step of any request had no room for its windows
POOL = int(os.environ.get("VLLM_HIA_RAM_POOL") or 128 + 128 * int(os.environ.get("VLLM_HIA_TG_SLOTS", "4")))   # blocks of VRAM for copies of what was read lately from RAM (hia.py, Pool); 0: none
SHORT = int(os.environ.get("VLLM_HIA_TG", "0").split(",")[0]) or 1 << 40      # generation reads all cells in every step below this many tokens (hia_gen.py)
NEAR = min(int(os.environ.get("VLLM_HIA_RAM_NEAR", "256")), POOL * 2 // 5)     # of these, the most that are lent for whole copies of what short conversations have in RAM (hia_gen.py, Near)
TURNS = int(os.environ.get("VLLM_HIA_PP_TURNS", "8"))      # steps for the others after 8,192 tokens of a prompt; 0: as vLLM
PARK = int(os.environ.get("VLLM_HIA_RAM_PARK", "128"))     # blocks of VRAM to keep unused: what waiting conversations have there moves to RAM; 0: it is lost when others need the place
first = 0                                                 # in a worker: the first block in RAM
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
        self.passed = frozenset()                           # blocks to give away before all others that are in the prefix cache
    def of(self, b): return self.parts[b.block_id >= self.vram]
    @property
    def num_free_blocks(self): return sum(p.num_free_blocks for p in self.parts)
    def popleft_n(self, n):
        v, r = self.parts
        if not self.wide:
            if n > v.num_free_blocks: raise ValueError("no VRAM left for %d blocks of the KV cache" % n)
            return [self.gone(b) for b in v.popleft_n(n)]
        return [self.widest(v, r) for _ in range(n)]
    def widest(self, v, r):
        """A block for global attention: from VRAM while blocks there hold nothing worth keeping (KEEP of them are left to the others, or LEAST if every step reads this one), else what was left longest ago."""
        a, b = v._cached_head, r.fake_free_list_head.next_free_block
        if not r.num_free_blocks or v.num_free_blocks - self.kept > max(LEAST if self.short else KEEP, self.left): return self.gone(v.popleft())
        if a is None or v.num_free_blocks <= max(KEEP, self.left) or self.when.get(b.block_id, 0) <= self.when.get(a.block_id, 0): return self.gone(r.popleft())
        v.remove(a); return self.gone(a)
    def gone(self, b):
        if self.when.pop(b.block_id, 0) and b.block_id < self.vram: self.kept -= 1
        return b
    def popleft(self): return self.popleft_n(1)[0]
    def remove(self, b): self.of(b).remove(b); self.gone(b)
    def append(self, b): self.append_n([b])
    def _split(self, name, blocks):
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
    assert wide and vram > 64 + POOL, "VLLM_HIA_RAM: no layers with global attention in int8, or too little VRAM"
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
        need.clear(); t = whole(*a, **k); hits = k.get("new_computed_blocks") or (a[2] if len(a) > 2 else ()); g = sum(need.values()); v, r = (p.num_free_blocks for p in q.parts); w = t - g
        for i, blocks in enumerate(hits):                   # blocks found in the cache leave the queues they are in
            free = [b for b in blocks if b.ref_cnt == 0 and not b.is_null]; x = sum(b.block_id < vram for b in free); v -= x; r -= len(free) - x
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
    def remove(m, f):
        size = m.block_size; need = -(-m.num_retained_tokens // size) + 1
        def g(request_id, first, last):
            blocks = m.req_to_blocks.get(request_id, ()); last = min(last, len(blocks))
            if last <= first or blocks[last - 1].is_null: return f(request_id, first, last)
            keep = [(n // size - need, n // size + 1) for n in ends.get(request_id, ()) if n]
            q.passed = {blocks[i].block_id for i in range(first, last) if not blocks[i].is_null and not any(a <= i < b for a, b in keep)}
            try: return f(request_id, first, last)
            finally: q.passed = frozenset()
        return g
    co.allocate_new_computed_blocks = hit(co.allocate_new_computed_blocks); co.cache_blocks = cache(co.cache_blocks); co.remove_skipped_blocks = skip(co.remove_skipped_blocks); co.free = free(co.free); co.pop_blocks_for_free = free(co.pop_blocks_for_free)
    for m in co.single_type_managers:
        if hasattr(m, "num_retained_tokens"): m._remove_blocks_in_range = remove(m, m._remove_blocks_in_range)
class Unit:
    """The blocks that a finished request left in the prefix cache, with their hashes, and the end of its prompt."""
    __slots__ = ("blocks", "end", "when", "rid", "shared")
    def __init__(self, end, when, rid, shared=False): self.blocks, self.end, self.when, self.rid, self.shared = {}, end, when, rid, shared
def units(co):
    """A conversation goes on from one place only, and needs all layers there: without its windows, 20 blocks, its global layers are worth
    nothing, and the other way round. So what a request leaves is one unit. When the conversation goes on, what is left of its last unit
    is given away first; many short turns of one conversation pushed out the windows of the others. When a unit loses a block, the rest
    goes too. And a block that others need in VRAM is not lost: what it holds moves to RAM.
    Among whole conversations the one left longest ago goes first: seconds to read it again per block are the same for all."""
    from vllm.v1.core.kv_cache_utils import get_group_id
    pool, q, ms = co.block_pool, co.block_pool.free_block_queue, co.single_type_managers; size = ms[0].block_size; owner, slid, fresh, home, lost = {}, {}, {}, set(), []
    narrow = {i for i, g in enumerate(co.kv_cache_config.kv_cache_groups) if not is_wide(g)}
    co.hia_units = count = dict(replaced=0, killed=0, parked=0, back=0)
    def drop(u):
        for i, (b, h) in u.blocks.items():
            if owner.get(i) is not u: continue
            del owner[i]
            if b.ref_cnt or b.block_hash != h or b.prev_free_block is None: continue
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
                b = m.req_to_blocks.get(rid, ())[n // size - 1:n // size] if n else (); last |= {owner[x.block_id].rid for x in b if x.block_id in owner}
            for m in ms:
                for b in m.req_to_blocks.get(rid, ()):
                    u = None if b.is_null else owner.get(b.block_id)
                    if u is not None and not u.shared: seen.add(u); del owner[b.block_id]; u.blocks.pop(b.block_id, None)
            on = [u for u in seen if u.rid in last and n + 2 * size > u.end]      # the same conversation goes on
            fresh[rid] = not on
            for u in on: count["replaced"] += 1; drop(u)
            return r
        return g
    def slide(m, f):
        def g(rid, a, z):
            blocks = m.req_to_blocks.get(rid, ()); x = [b for b in blocks[a:min(z, len(blocks))] if not b.is_null and b.block_hash is not None]; r = f(rid, a, z)
            if x: slid.setdefault(rid, []).extend(x)
            return r
        return g
    def free(f):
        def g(request, *a, **k):
            rid = request.request_id; home.discard(rid); early = slid.pop(rid, []); last = [b for m in ms for b in m.req_to_blocks.get(rid, ())]; j = request.shared_prefix_boundary if fresh.pop(rid, True) else 0
            r = f(request, *a, **k)
            if j and request.num_prompt_tokens - j > 2 * size:        # windows at the end of a beginning shared by several: kept for the next of them
                early = [b for b in early if b.block_hash is not None]; own(Unit(j, q.now, rid, True), early)
            else: own(Unit(request.num_prompt_tokens, q.now, rid), early)
            own(Unit(request.num_prompt_tokens, q.now, rid), last); return r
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
    def move(b, u):
        """A block in VRAM is given to someone else: what it holds goes to RAM in the same step, before the block is cleared (saved) and written.
        Not if the RAM is needed by the request that asks, or holds only what was left later."""
        r = q.parts[1]
        if not PARK or b.block_id >= q.vram or b.block_hash is None or r.num_free_blocks <= q.need: return False
        d = r.fake_free_list_head.next_free_block; w = owner.get(d.block_id)
        if w is not None and w.when >= u.when: return False
        r.popleft(); q.gone(d); pool._maybe_evict_cached_block(d); d.ref_cnt = 1; pool.move_block_hashes(b, d)
        u.blocks[d.block_id] = (d, d.block_hash); owner[d.block_id] = u; q.moves.append((b, d)); count["parked"] += 1; return True
    def park():
        """Before a step: blocks of the conversations left longest ago move to RAM, a few at a time, so that VRAM is unused when windows
        return (back). Windows first, but global layers are read in RAM as long as the next turn lasts."""
        v, r = q.parts; b = v._cached_head; todo, wide = [], []; n = min(PARK - v.num_free_blocks + q.kept, 96)
        while b is not None and b is not v.fake_free_list_tail and len(todo) < n:
            u = owner.get(b.block_id)
            if u is not None and b.block_hash is not None: (todo if get_group_id(b.block_hash) in narrow else wide).append((b, u))
            b = b.next_free_block
        todo += wide[:n - len(todo)]
        for b, u in todo:
            d = r.fake_free_list_head.next_free_block; w = owner.get(d.block_id)
            if not r.num_free_blocks or owner.get(b.block_id) is not u or (w is not None and w.when >= u.when): break      # RAM holds only what is worth more
            q.wide = True; r.popleft(); q.gone(d); q.wide = False; pool._maybe_evict_cached_block(d); d.ref_cnt = 1
            while lost: drop(lost.pop())
            if owner.get(b.block_id) is not u: d.ref_cnt = 0; r.append_n([d]); break
            q.take(b); b.ref_cnt = 1; pool.move_block_hashes(b, d); del owner[b.block_id]; u.blocks.pop(b.block_id); u.blocks[d.block_id] = (d, d.block_hash); owner[d.block_id] = u
            ms[0]._pending_cow_copies.append((b, d)); count["parked"] += 1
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
            """A conversation goes on: its windows return to VRAM, because every step reads all of them. Once, before the runner gets the
            numbers of its blocks; not those whose copy to RAM runs in this very step, nor for a place that holds something."""
            r = f(request_id, *a, **k)
            if request_id not in fresh or request_id in home: return r
            home.add(request_id); v = q.parts[0]; busy = {d.block_id for m in ms for _, d in m._pending_cow_copies} | {d.block_id for _, d in q.moves}
            todo = [(m, i, b) for j, m in enumerate(ms) if j in narrow for i, b in enumerate(m.req_to_blocks.get(request_id, ())) if not b.is_null and b.block_id >= q.vram and b.block_id not in busy]
            for m, i, b in todo[:max(v.num_free_blocks - q.kept, 0)]:
                d, = pool.get_new_blocks(1)
                if b.ref_cnt == 1 and b.block_hash is not None and b.block_id not in owner: pool.move_block_hashes(b, d)
                m._apply_cow(request_id, i, b, d); count["back"] += 1
            return r
        return g
    def take(b): q.of(b).remove(b); plain(b)
    plain = q.gone; q.take = q.remove = take; q.gone = gone(q.gone); q.popleft_n = pop(q.popleft_n); q.moves, q.copies, q.park = [], copies, park
    for m in ms:
        if hasattr(m, "num_retained_tokens"): m._remove_blocks_in_range = slide(m, m._remove_blocks_in_range)
    co.allocate_new_computed_blocks = hit(co.allocate_new_computed_blocks); co.free = free(co.free); co.pop_blocks_for_free = free(co.pop_blocks_for_free)
    if PARK > 0: co.allocate_new_blocks = back(co.allocate_new_blocks)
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
def saved(f, caches, num_blocks):
    """The runner fills blocks that were given out with zeros, then runs the copies of the step. What a block held must be in RAM before that."""
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace
    def g(out):
        zero = set(out.new_block_ids_to_zero or ()); pairs = out.kv_cache_block_copies or []; early = [x for x in pairs if x.src_block_id in zero]
        if not early: return f(out)
        copy_kv_cache_blocks_inplace(caches(), num_blocks(), early); out.kv_cache_block_copies = [x for x in pairs if x.src_block_id not in zero] or None
        try: return f(out)
        finally: out.kv_cache_block_copies = pairs
    return g
def install():
    if RAM <= 0: return
    from vllm.logger import init_logger
    from vllm.utils import vmm_driver
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.worker import extensible_kv_cache as X, gpu_worker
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
            global first
            first = runner.extensible_kv_cache.hia_vram = num_blocks - RAM // runner.extensible_kv_cache.bytes_per_block
            runner.update_requests = saved(runner.update_requests, lambda: [*runner.kv_caches, *runner.replayssm_block_copy_tensors], lambda: runner.kv_cache_config.num_blocks); return f(runner, config, num_blocks)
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
    if PARK > 0:
        def schedule(f):
            def g(self, *a, **k):
                q = self.kv_cache_manager.block_pool.free_block_queue
                if hasattr(q, "park") and (self.running or self.waiting) and q.parts[0].num_free_blocks - q.kept < PARK: q.park()
                return f(self, *a, **k)
            return g
        wrap(Scheduler, "schedule", schedule)
