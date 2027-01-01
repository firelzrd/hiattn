# The KV cache of a prompt in files, only for requests that ask for it: "vllm_xargs": {"kv_save": "NAME"} writes what the prompt left when
# the request ends, {"kv_load": "NAME"} puts it back into the prefix cache before the request is scheduled, where the usual search finds
# it. Nothing is held between: no buffer, no thread. install() is called by the plugin glimmer_q4 in every process of vLLM.
import itertools, hashlib, json, os, re, shutil, sys, time
DIR = os.environ.get("VLLM_HIA_KEEP", "")                  # where the files are; empty: requests cannot save or load
CHUNK = 64                                                 # blocks copied at once
SPARE = 2 << 30                                            # bytes of the disk that are left free
def name(request, key):
    """The name that a request gives, or None. Only plain names: no path leads out of DIR."""
    x = (getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}).get(key)
    if x is None: return None
    if not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", x): raise ValueError("%s: letters, digits and _ . - only, 100 at most" % key)
    return x
def cut(at, n, prompt, bs, past=20):
    """Of the n tokens of a prompt that a step would read from `at`: all, or fewer, so that one step ends `past` tokens after its last whole block."""
    end = (prompt - 1 - past) // bs * bs + past
    return end - at if at < end < at + n else n
def steps(S):
    """A prompt can be found again up to a whole block of 448, if all windows before that block were kept. The drafter has only what it needs
    at the end of a step. So for a prompt to be saved the last step but one ends there, and the few tokens after it are read by a step of
    their own."""
    def make(f):
        def g(self, *a, **k):
            f(self, *a, **k); assert not self.need_mamba_block_aligned_split; self.need_mamba_block_aligned_split = True      # vLLM's place for a rule on the length of a step
        return g
    S.__init__ = make(S.__init__)
    def split(self, request, n, local=0, external=0):
        if not getattr(request, "hia_save", None): return n
        at = request.num_computed_tokens + local + external if local or external else request.num_computed_tokens
        # Of the windows only those before known boundaries are kept, and there is room for one. Known from the first step on: the drafter's
        # window, 2,048 tokens, may begin in the step before the one that gets there.
        last = (request.num_prompt_tokens - 1) // self.block_size * self.block_size
        if at < last: request.shared_prefix_boundary = last
        return cut(at, n, request.num_prompt_tokens, self.block_size) if n > self.num_spec_tokens + 1 else n
    S._mamba_block_aligned_split = split
# In the workers: whole blocks, layer by layer
def _layers(worker):
    c = worker.model_runner.extensible_kv_cache
    for i, stride in enumerate(c.segment_strides): v = c.buffer.segment_view(i); n = len(v) // stride; yield v[:n * stride].view(n, stride)
def write(worker, path, ids):
    import torch
    path = "%s.%d" % (path, worker.rank); tmp = path + ".tmp"
    try:
        with torch.inference_mode(), open(tmp, "wb") as f:
            for v in _layers(worker):
                for i in range(0, len(ids), CHUNK): f.write(v[torch.tensor(ids[i:i + CHUNK], device=v.device)].cpu().numpy().data)
        os.replace(tmp, path); os.chmod(path, 0o666); return ""
    except Exception as e:
        if os.path.exists(tmp): os.remove(tmp)
        return repr(e)
def read(worker, path, at, ids):
    """Blocks number `at` of the file to the blocks `ids` of the cache."""
    import numpy as np, torch
    try:
        with torch.inference_mode():
            x = np.memmap("%s.%d" % (path, worker.rank), np.uint8, "r"); done = 0; v = list(_layers(worker)); n = len(x) // sum(l.shape[1] for l in v)
            for l in v:
                y = x[done:done + n * l.shape[1]].reshape(n, -1); done += y.size
                for i in range(0, len(ids), CHUNK): l[torch.tensor(ids[i:i + CHUNK], device=l.device)] = torch.from_numpy(y[at[i:i + CHUNK]]).to(l.device)
            assert done == len(x), "length of the file"
            r = sys.modules.get("vllm.v1.core.hia_ram")
            if r is not None and getattr(r, "scores", None) is not None: r.scores.fresh(torch.tensor(ids, device=r.scores.t.device))      # what the blocks held before was counted
        torch.cuda.synchronize(); return ""
    except Exception as e: return repr(e)
# In the engine
def weights(config):
    """The files fit only the weights they were made with: names, sizes and beginnings of the files of both models."""
    h = hashlib.sha256(); spec = getattr(config, "speculative_config", None)
    for d in (config.model_config.model, getattr(spec, "model", None)):
        for f in sorted(os.listdir(d)) if d and os.path.isdir(d) else ():
            if f == "config.json" or f.endswith(".safetensors"):
                with open(os.path.join(d, f), "rb") as x: h.update(("%s %d " % (f, os.path.getsize(x.name))).encode() + x.read(1 << 16))
    return h.hexdigest()
def block_bytes(core):                                     # of one block on one GPU, all layers
    return sum({t.offset + i * t.layer_stride: t.block_stride for t in core.scheduler.kv_cache_manager.coordinator.kv_cache_config.kv_cache_tensors for i in range(len(t.layers))}.values())
def save(core, request, log):
    s, t, path = core.scheduler, time.time(), os.path.join(DIR, request.hia_save); co = s.kv_cache_manager.coordinator; pool = co.block_pool
    last = (request.num_prompt_tokens - 1) // s.block_size * s.block_size
    groups, found, _ = co.find_longest_cache_hit(request.block_hashes, last)
    less, near, _ = co.find_longest_cache_hit(request.block_hashes, last - s.block_size) if last > s.block_size else (groups, 0, 0)      # the last words may be changed before it is read again
    if near == last - s.block_size: groups = [[a if not a.is_null else b for a, b in itertools.zip_longest(g, h, fillvalue=pool.null_block)] for g, h in zip(groups, less)]
    blocks = [b for g in groups for b in g if not b.is_null and b.block_hash is not None]; ids = [b.block_id for b in blocks]; n = getattr(pool.free_block_queue, "n", 1 << 60)
    if max(ids, default=0) >= n:                           # in planes (hia_ram.py): the request has whole ones of its own in their places
        own = {b.block_id: m.req_to_blocks[request.request_id][i].block_id for g, m in zip(groups, co.single_type_managers) for i, b in enumerate(g) if b.block_id >= n}; ids = [own.get(i, i) for i in ids]
    if not found or not blocks: return log.warning("HIA: %s not saved, nothing of %d tokens is in the cache", request.hia_save, request.num_prompt_tokens)
    size = len(blocks) * block_bytes(core) * core.vllm_config.parallel_config.world_size
    if shutil.disk_usage(DIR).free < size + SPARE: return log.warning("HIA: %s not saved, it needs %.1f GB and the disk is nearly full", request.hia_save, size / 1e9)
    if os.path.exists(path + ".json"): os.remove(path + ".json")            # without it the other files are not read
    bad = [x for x in core.model_executor.collective_rpc(write, args=(path, ids)) if x]
    if bad: return log.warning("HIA: %s not saved: %s", request.hia_save, bad)
    names = [[bytes(h).hex() for h in (b.block_hash, *pool.cached_block_hashes_by_block.get(b.block_id, ()))] for b in blocks]
    with open(path + ".tmp", "w") as f: json.dump(dict(weights=weights(core.vllm_config), bytes=block_bytes(core), tokens=found, blocks=names, sizes=[b.block_hash_num_tokens for b in blocks]), f)
    os.replace(path + ".tmp", path + ".json"); os.chmod(path + ".json", 0o666)
    log.info("HIA: saved %s: %d of %d tokens, %d blocks, %.2f GB, %.1f s", request.hia_save, found, request.num_prompt_tokens, len(blocks), size / 1e9, time.time() - t)
def load(core, what, log):
    t, path = time.time(), os.path.join(DIR, what); co = core.scheduler.kv_cache_manager.coordinator; pool = co.block_pool; q = pool.free_block_queue
    if not os.path.exists(path + ".json"): return log.warning("HIA: no saved KV cache %s", what)
    with open(path + ".json") as f: x = json.load(f)
    if x["weights"] != weights(core.vllm_config) or x["bytes"] != block_bytes(core): return log.warning("HIA: %s was saved with other weights or settings", what)
    names = [[bytes.fromhex(h) for h in b] for b in x["blocks"]]; have = [pool.cached_block_hash_to_block.get_one_block(b[0]) for b in names]
    here = [b for b in have if b is not None]; at = [i for i, b in enumerate(have) if b is None]
    if not at: return log.info("HIA: %s is in the cache already", what)
    pool.touch(here)                                       # so that they are not given away for the others
    try:
        if len(at) + 64 > pool.get_num_free_blocks(): return log.warning("HIA: no room to load %s, %d blocks", what, len(at))
        # From VRAM while blocks there hold nothing, else from RAM, as for global attention: the windows return to VRAM when the prompt goes on
        q.wide = q.still = True
        try: new = pool.get_new_blocks(len(at))
        finally: q.wide = q.still = False
        o = q.orders() if getattr(q, "lad", None) is not None else None
        if o:                                              # planes leave these blocks before anything is written there
            from vllm.v1.core import hia_ram
            core.model_executor.collective_rpc(hia_ram.now, args=(o,))
        bad = [e for e in core.model_executor.collective_rpc(read, args=(path, at, [b.block_id for b in new])) if e]
        if not bad:
            for i, b in zip(at, new):
                for h in names[i]: pool._insert_block_hash(h, b, x["sizes"][i])
        pool.free_blocks(new)
        if bad: return log.warning("HIA: %s not loaded: %s", what, bad)
        if hasattr(q, "adopt"): q.adopt(what, x["tokens"], new)
    finally: pool.free_blocks(here)
    log.info("HIA: loaded %s: %d tokens, %d blocks (%d were in the cache), %.1f s", what, x["tokens"], len(new), len(here), time.time() - t)
def install():
    if not DIR: return
    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    log = init_logger("vllm.hia_keep")
    if getattr(Scheduler, "_hia_keep", False): return
    Scheduler._hia_keep = True; steps(Scheduler)
    def add(f):
        def g(self, request, *a, **k):
            try:                                           # a request is answered whether or not its files are any good
                self.scheduler.hia_core = self             # not in __init__: that runs already when plugins are loaded
                request.hia_save = name(request, "kv_save"); what = name(request, "kv_load")
                if what: load(self, what, log)
            except Exception: log.exception("HIA: KV cache not loaded")
            return f(self, request, *a, **k)
        return g
    def free(f):
        def g(self, request, *a, **k):
            try:
                if getattr(request, "hia_save", None) and request.num_computed_tokens >= request.num_prompt_tokens: save(self.hia_core, request, log)
            except Exception: log.exception("HIA: KV cache not saved")
            return f(self, request, *a, **k)
        return g
    EngineCore.add_request, Scheduler._free_request = add(EngineCore.add_request), free(Scheduler._free_request)
