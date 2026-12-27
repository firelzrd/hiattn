# The two queues of free KV cache blocks (overlay/hia/hia_ram.py) against a simple model. Needs the vLLM of the image, no GPU.
import os, random, sys
os.environ["VLLM_HIA_RAM"] = "1"; os.environ["VLLM_HIA_RAM_KEEP"] = "10"; os.environ["VLLM_HIA_RAM_POOL"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import hia_ram as H
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue as F, KVCacheBlock as B
bl = [B(i) for i in range(200)]; q = H.Queue(F, bl[1:], 60); free = set(range(1, 200)); used = []
random.seed(1)
for step in range(20000):
    if random.random() < .5:
        q.wide = random.random() < .7; q.short = random.random() < .5; q.left = random.randint(0, 10); v = sum(i < 60 for i in free); r = len(free) - v; n = random.randint(0, 12)
        if n > (max(v - 10, 0) + r if q.wide else v): continue
        got = q.popleft_n(n); ids = [b.block_id for b in got]; assert len(ids) == n and set(ids) <= free
        if not q.wide: assert all(i < 60 for i in ids)
        elif any(i >= 60 for i in ids): assert v - sum(i < 60 for i in ids) - q.kept <= 10       # RAM only when VRAM has few blocks without use
        if q.wide: assert v - sum(i < 60 for i in ids) >= min(v, max(4, q.left) if q.short else 10), "no VRAM left for the other layers"
        free -= set(ids); used += got
    elif used:
        random.shuffle(used); k = random.randint(1, min(12, len(used))); back, used = used[:k], used[k:]
        getattr(q, random.choice(["append_n", "prepend_n", "insert_before_cached"]))(back); free |= {b.block_id for b in back}
    if free and random.random() < .1:
        b = bl[random.choice(sorted(free))]; q.remove(b); free.discard(b.block_id); used.append(b)
    assert q.num_free_blocks == len(free)
    assert q.kept == sum(i < 60 for i in q.when) and set(q.when) <= free
    if step % 500 == 0: assert {b.block_id for b in q.iter_blocks_after(None)} == free == {b.block_id for b in q.get_all_free_blocks()}
print("queue ok")
