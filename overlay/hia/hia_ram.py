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
        q.left = max(w, 0)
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
            first = runner.extensible_kv_cache.hia_vram = num_blocks - RAM // runner.extensible_kv_cache.bytes_per_block; return f(runner, config, num_blocks)
        return g
    for name, make in (("measure_kv_cache_blocks", measure), ("extend_kv_cache", extend)):
        new = make(getattr(X, name))
        for m in (X, gpu_worker):
            if hasattr(m, name): setattr(m, name, new)
    wrap(gpu_worker.Worker, "determine_available_memory", lambda f: lambda self, *a, **k: f(self, *a, **k) + RAM)
    def init(f):
        def g(self, *a, **k): f(self, *a, **k); split(self, log); order(self)
        return g
    wrap(kv_cache_coordinator.KVCacheCoordinator, "__init__", init)
    if TURNS > 0:
        from vllm.v1.core.sched.scheduler import Scheduler
        turns(Scheduler)
