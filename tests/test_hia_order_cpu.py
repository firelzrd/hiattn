# Which conversations stay in the KV cache when a long prompt comes in between (overlay/hia/hia_ram.py, order). vLLM's own manager of
# the cache, with the blocks of a server on two 24 GB cards, is asked for memory as the scheduler does. Needs the vLLM of the image, no GPU.
import os, random, sys, torch
os.environ.update(VLLM_HIA_RAM="3", VLLM_HIA_RAM_KEEP="320", VLLM_HIA_RAM_POOL="640", VLLM_HIA_TG="61440,768,4096,8")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import hia_ram as H
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.sampling_params import SamplingParams
from vllm.v1.core import kv_cache_coordinator as C, kv_cache_utils as U, single_type_kv_cache_manager as M
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor, KVQuantMode
from vllm.v1.request import Request
from vllm.utils.hashing import sha256
# B: tokens in a block; D: in one of the drafter, whose cells are larger, and in a hash
B, D, CHUNK = 448, 64, 8192; U.init_none_hash(sha256); hasher = U.get_request_block_hasher(D, sha256); first = C.KVCacheCoordinator.__init__
H_pop = H.Queue.popleft_n
def old_pop(self, n):                                      # before: VRAM first, whatever it held
    v, r = self.parts
    if not self.wide: return [self.gone(b) for b in v.popleft_n(n)]
    a = min(n, max(v.num_free_blocks - H.KEEP, 0)); b = min(n - a, r.num_free_blocks); return [self.gone(x) for x in v.popleft_n(n - b) + r.popleft_n(b)]
class Log: info = staticmethod(lambda *a: None)
def manager(fixed):
    def init(self, *a, **k):
        first(self, *a, **k); H.split(self, Log)
        if fixed: H.order(self)
        if fixed == 2: H.units(self)
    C.KVCacheCoordinator.__init__ = init; H.Queue.popleft_n = H_pop if fixed else old_pop
    spec = lambda mode: AttentionSpec(block_size=D if mode is KVQuantMode.NONE else B, num_kv_heads=1, head_size=128, dtype=torch.int8, kv_quant_mode=mode); int8 = KVQuantMode.INT8_PER_TOKEN_HEAD
    window = M.ManagerConfig(M.SlidingWindowManager, M.SlidingWindowManager.Params(sliding_window=2048)); draft = M.ManagerConfig(M.DFlashSlidingWindowManager, M.DFlashSlidingWindowManager.Params(sliding_window=2048, num_speculative_tokens=15, max_in_flight_steps=2, num_lookahead_tokens=15))
    kinds = [window] * 3 + [M.ManagerConfig(M.FullAttentionManager, M.FullAttentionManager.Params()), draft]
    groups = [KVCacheGroup({"%d.%d" % (g, i): spec(int8 if g < 4 else KVQuantMode.NONE) for i in range(13 if g < 4 else 5)}, c, B if g < 4 else D) for g, c in enumerate(kinds)]
    return KVCacheManager(KVCacheConfig(3234, [KVCacheTensor(3234 * 13 * 131072, ["x%d" % i for i in range(13)], 131072 * 3234, 131072)], groups, prefix_cache_retention_interval=0), 524288, B, D, max_in_flight_tokens=2 * CHUNK)
def tend(m):
    """What the scheduler does before a step: blocks move to RAM when little VRAM is unused."""
    q = m.block_pool.free_block_queue
    if hasattr(q, "park"): H.before(q, True)
def copies(m):
    """And after it has given out blocks: all copies of the step run at once, in no order, and then their blocks are free again."""
    q = m.block_pool.free_block_queue; pairs, held = m.take_kv_cache_block_copies(); more = q.copies(pairs) if hasattr(q, "copies") else []; pairs = pairs + [KVCacheBlockCopy(a.block_id, b.block_id) for a, b in more]; held = held + [b for _, b in more]; assert all((a < q.vram) != (b < q.vram) for a, b in pairs) and len({b for _, b in pairs}) == len(pairs) and not {a for a, _ in pairs} & {b for _, b in pairs}; m.block_pool.free_blocks(held); return sum(b >= q.vram for _, b in pairs)
count = moved = stuck = behind = waited = 0                         # behind: tokens of steps still under way; their windows are not free yet
def turn(m, tokens, answer):
    """One request: prompt in chunks, then steps of 4 tokens with 15 drafts. How many tokens of the prompt were found in the cache?"""
    global count, moved, stuck, waited
    count += 1; r = Request("r%d" % count, list(tokens), SamplingParams(max_tokens=answer + 64), None, block_hasher=hasher)
    blocks, hit, r.shared_prefix_boundary = m.get_computed_blocks(r); at = hit
    while at < len(tokens):
        tend(m); n = min(CHUNK, len(tokens) - at); new = at == hit; r.num_in_flight_tokens = min(behind, at - hit)
        for wait in range(4):                               # as the scheduler does: a request that gets no blocks is asked again in the next step
            if H.ask(m.block_pool.free_block_queue, r, lambda: m.allocate_slots(r, n, hit if new else 0, blocks if new else None, num_lookahead_tokens=15)) is not None: break
            assert wait < 3, "no room"
            waited += 1; copies(m); tend(m)
        moved += copies(m); at += n; r.num_computed_tokens = at
    r.num_in_flight_tokens = 0
    stuck = sum(not b.is_null and b.block_id >= 1344 for j, x in enumerate(m.coordinator.single_type_managers) if j != 3 for b in x.req_to_blocks[r.request_id])      # blocks of windows in RAM: every step reads them
    for i in range(answer // 4):
        r.append_output_token_ids([random.randrange(1000, 100000) for _ in range(4)]); assert m.allocate_slots(r, 4, num_lookahead_tokens=15) is not None; r.num_computed_tokens += 4
    global slow
    slow = B * sum(b.block_id >= 1344 for b in m.coordinator.single_type_managers[3].req_to_blocks[r.request_id]) if len(tokens) < 61440 else 0      # tokens in RAM, of which every step reads a copy in VRAM if there is room
    out = list(r.all_token_ids); r.status = 6; m.free(r); return hit, out
def text(n): return [random.randrange(1000, 100000) for _ in range(n)]
def whole(m):
    free = m.block_pool.free_block_queue; ids = [b.block_id for b in free.get_all_free_blocks()]; assert len(ids) == len(set(ids)) == free.num_free_blocks == 3234 - 640 - 1, "blocks lost"
    assert free.kept == sum(b.block_id < free.vram and b.block_id in free.when for b in free.get_all_free_blocks()) and all(b.ref_cnt == 0 for b in free.get_all_free_blocks())
def play(fixed, chats, length, system, long, rounds=6, answer=600):
    """Conversations that take turns, the reasoning (400 tokens) left out of the next prompt; from the third round on a new long prompt in
    every round. Tokens read again although an earlier turn had them, per turn after the long prompts."""
    random.seed(1); m = manager(fixed); s = text(system); talk = [s + text(length + 3000 * i) for i in range(chats)]; again = []; ram = []; seen = [0] * chats
    for k in range(rounds):
        for i in range(chats):
            hit, out = turn(m, talk[i], answer)
            if k > 2: again.append(max(seen[i] - hit, 0))
            ram.append(slow); seen[i] = len(talk[i]); talk[i] = talk[i] + out[len(talk[i]) + 400:] + text(1500)
        if k >= 2 and long: turn(m, text(long), answer)
    free = m.block_pool.free_block_queue; ids = [b.block_id for b in free.get_all_free_blocks()]; assert len(ids) == len(set(ids)) == free.num_free_blocks == 3234 - 640 - 1, "blocks lost"
    assert free.kept == sum(b.block_id < free.vram and b.block_id in free.when for b in free.get_all_free_blocks()) and len(free.when) <= len(ids)
    assert m.reset_prefix_cache() and not free.when and not free.kept
    return sum(again) / len(again), max(again), sum(ram) / len(ram)
bad = 0; PART = sys.argv[1] if len(sys.argv) > 1 else "0123456789"      # some of the cases only, to run them side by side
for i, (name, a) in enumerate((("2 chats of 30k, a prompt of 100k", (2, 30000, 10000, 100000)), ("2 chats of 30k, 200k", (2, 30000, 10000, 200000)), ("4 chats of 30k, 200k", (4, 30000, 10000, 200000)),
                ("3 chats of 60k, 300k", (3, 60000, 10000, 300000)), ("4 chats of 30k, nothing long", (4, 30000, 10000, 0)), ("8 chats of 20k, nothing long", (8, 20000, 10000, 0)))):
    if str(i) not in PART: continue
    old, new = play(False, *a), play(2, *a); print("%-32s read again per turn: %6.0f before, %5.0f now (most: %d, %d); in RAM and needed in every step: %5.0f before, %5.0f now" % (name, old[0], new[0], old[1], new[1], old[2], new[2])); bad += new[0] > 2 * B or (a[0] < 8 and new[2] * a[0] > H.NEAR * B)       # what is in RAM must fit into the copies (hia_gen.py, Near)
# a prefix shared by conversations that begin one after the other, with long prompts in between: found from the third on at the latest
for fixed in (False, 2) if "6" in PART else ():
    random.seed(2); m = manager(fixed); s = text(20000); hits = []
    for i in range(6): hits.append(turn(m, s + text(8000), 200)[0]); turn(m, text(150000), 200)
    print("shared prefix of 20000, found:", hits, "now" if fixed else "before")
# agents: a conversation waits while three others with the same beginning take 20 turns each, twice; then its next turn
waits = {}
for fixed in (1, 2) if "7" in PART else ():
    random.seed(3); m = manager(fixed); moved = 0; s = text(24000); parent = s + text(90000); hit, out = turn(m, parent, 300); waits[fixed] = []
    for _ in range(2):
        agents = [s + text(500) for _ in range(3)]
        for k in range(20):
            for i in range(3): hit, out = turn(m, agents[i], 200); agents[i] = out + text(1800)
        n = len(parent); parent = parent + text(700); hit, out = turn(m, parent, 300); waits[fixed].append(n - hit); assert not stuck, "%d blocks of the windows are read from RAM" % stuck
    whole(m); print("a conversation of 114k after 60 turns of agents, tokens read again:", waits[fixed], "%d blocks moved to RAM" % moved, "now" if fixed == 2 else "before")
# new prompts take the VRAM in steps of 204 blocks, and what is moved ahead is free only two steps later: seen on a server with its RAM empty
if "8" in PART:
    random.seed(4); m = manager(2); used = m.block_pool.get_new_blocks(144); first_one = text(70000); turn(m, first_one, 40); free = m.block_pool.free_block_queue
    while free.parts[0].num_free_blocks - free.kept > 150: turn(m, text(900), 40)      # so little unused VRAM that moving ahead begins too late
    behind = 2 * CHUNK; late = []; done = copies
    def copies(m):                                         # noqa: the runner is two steps behind
        q = m.block_pool.free_block_queue; free, held = m.block_pool.free_blocks, []; m.block_pool.free_blocks = held.extend; n = done(m); m.block_pool.free_blocks = free; late.append(held)
        if len(late) > 2: free(late.pop(0))
        return n
    for _ in range(4):
        s = text(24400)
        for _ in range(10): s += text(1500); turn(m, s, 40)
    copies = done; [m.block_pool.free_blocks(x) for x in late]; hit, _ = turn(m, first_one + text(600), 40); m.block_pool.free_blocks(used); whole(m)
    print("a conversation of 70k after 40 turns of four others, tokens read again:", 70000 - hit, "steps waited:", waited); assert 70000 - hit < 2 * B
# what a block held is copied before the runner clears the block for its next owner, other copies after it
if "9" in PART:
    from types import SimpleNamespace as N
    import vllm.v1.worker.utils as W
    def copy(caches, n, pairs):                            # vLLM's needs a GPU
        for c in caches: c[[x.dst_block_id for x in pairs]] = c[[x.src_block_id for x in pairs]]
    W.copy_kv_cache_blocks_inplace = copy
    cache = torch.arange(1, 9).view(8, 1).repeat(1, 16).to(torch.int8)
    def update(out):
        cache[out.new_block_ids_to_zero] = 0
        if out.kv_cache_block_copies: copy([cache], 8, out.kv_cache_block_copies)
    out = N(new_block_ids_to_zero=[1, 2], kv_cache_block_copies=[KVCacheBlockCopy(1, 6), KVCacheBlockCopy(5, 2)]); both = out.kv_cache_block_copies
    getattr(H, "saved", lambda f, *a: f)(update, lambda: [cache], lambda: 8)(out); print("blocks after a step:", cache[:, 0].tolist()); assert cache[:, 0].tolist() == [1, 0, 6, 4, 5, 6, 2, 8] and out.kv_cache_block_copies is both
assert not waits or min(waits[1]) > 100000 and max(waits[2]) < 2 * B
assert not bad and ("6" not in PART or min(hits[2:]) >= 20000 - 2 * B); print("order ok")
