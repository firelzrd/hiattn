# Which conversations stay in the KV cache when a long prompt comes in between (overlay/hia/hia_ram.py, order). vLLM's own manager of
# the cache, with the blocks of a server on two 24 GB cards, is asked for memory as the scheduler does. Needs the vLLM of the image, no GPU.
import os, random, sys, torch
os.environ.update(VLLM_HIA_RAM="3", VLLM_HIA_RAM_KEEP="320", VLLM_HIA_RAM_POOL="640", VLLM_HIA_TG="61440,768,4096,8")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import hia_ram as H
from vllm.sampling_params import SamplingParams
from vllm.v1.core import kv_cache_coordinator as C, kv_cache_utils as U, single_type_kv_cache_manager as M
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor, KVQuantMode
from vllm.v1.request import Request
from vllm.utils.hashing import sha256
B, CHUNK = 448, 8192; U.init_none_hash(sha256); hasher = U.get_request_block_hasher(B, sha256); first = C.KVCacheCoordinator.__init__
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
    C.KVCacheCoordinator.__init__ = init; H.Queue.popleft_n = H_pop if fixed else old_pop
    spec = lambda mode: AttentionSpec(block_size=B, num_kv_heads=1, head_size=128, dtype=torch.int8, kv_quant_mode=mode); int8 = KVQuantMode.INT8_PER_TOKEN_HEAD
    window = M.ManagerConfig(M.SlidingWindowManager, M.SlidingWindowManager.Params(sliding_window=2048)); draft = M.ManagerConfig(M.DFlashSlidingWindowManager, M.DFlashSlidingWindowManager.Params(sliding_window=2048, num_speculative_tokens=15, max_in_flight_steps=2, num_lookahead_tokens=15))
    kinds = [window] * 3 + [M.ManagerConfig(M.FullAttentionManager, M.FullAttentionManager.Params()), draft]
    groups = [KVCacheGroup({"%d.%d" % (g, i): spec(int8 if g < 4 else KVQuantMode.NONE) for i in range(13 if g < 4 else 5)}, c, B) for g, c in enumerate(kinds)]
    return KVCacheManager(KVCacheConfig(3234, [KVCacheTensor(3234 * 13 * 131072, ["x%d" % i for i in range(13)], 131072 * 3234, 131072)], groups), 524288, B, B, max_in_flight_tokens=2 * CHUNK)
count = 0
def turn(m, tokens, answer):
    """One request: prompt in chunks, then steps of 4 tokens with 15 drafts. How many tokens of the prompt were found in the cache?"""
    global count
    count += 1; r = Request("r%d" % count, list(tokens), SamplingParams(max_tokens=answer + 64), None, block_hasher=hasher)
    blocks, hit, r.shared_prefix_boundary = m.get_computed_blocks(r); at = hit
    while at < len(tokens):
        n = min(CHUNK, len(tokens) - at); new = at == hit
        assert m.allocate_slots(r, n, hit if new else 0, blocks if new else None, num_lookahead_tokens=15) is not None, "no room"
        at += n; r.num_computed_tokens = at
    for i in range(answer // 4):
        r.append_output_token_ids([random.randrange(1000, 100000) for _ in range(4)]); assert m.allocate_slots(r, 4, num_lookahead_tokens=15) is not None; r.num_computed_tokens += 4
    global slow
    slow = B * sum(b.block_id >= 1344 for b in m.coordinator.single_type_managers[3].req_to_blocks[r.request_id]) if len(tokens) < 61440 else 0      # tokens in RAM, of which every step reads a copy in VRAM if there is room
    out = list(r.all_token_ids); r.status = 6; m.free(r); return hit, out
def text(n): return [random.randrange(1000, 100000) for _ in range(n)]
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
bad = 0; PART = sys.argv[1] if len(sys.argv) > 1 else "0123456"      # some of the cases only, to run them side by side
for i, (name, a) in enumerate((("2 chats of 30k, a prompt of 100k", (2, 30000, 10000, 100000)), ("2 chats of 30k, 200k", (2, 30000, 10000, 200000)), ("4 chats of 30k, 200k", (4, 30000, 10000, 200000)),
                ("3 chats of 60k, 300k", (3, 60000, 10000, 300000)), ("4 chats of 30k, nothing long", (4, 30000, 10000, 0)), ("8 chats of 20k, nothing long", (8, 20000, 10000, 0)))):
    if str(i) not in PART: continue
    old, new = play(False, *a), play(True, *a); print("%-32s read again per turn: %6.0f before, %5.0f now (most: %d, %d); in RAM and needed in every step: %5.0f before, %5.0f now" % (name, old[0], new[0], old[1], new[1], old[2], new[2])); bad += new[0] > 2 * B or (a[0] < 8 and new[2] * a[0] > H.NEAR * B)       # what is in RAM must fit into the copies (hia_gen.py, Near)
# a prefix shared by conversations that begin one after the other, with long prompts in between: found from the third on at the latest
for fixed in (False, True) if "6" in PART else ():
    random.seed(2); m = manager(fixed); s = text(20000); hits = []
    for i in range(6): hits.append(turn(m, s + text(8000), 200)[0]); turn(m, text(150000), 200)
    print("shared prefix of 20000, found:", hits, "now" if fixed else "before")
assert not bad and ("6" not in PART or min(hits[2:]) >= 20000 - 2 * B); print("order ok")
