# The steps when memory runs short (overlay/hia/hia_ladder.py) against the design, item by item. Needs numpy only.
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
from hia_ladder import *
rung = lambda s: np.where(s > 0, np.floor(np.log2(np.maximum(s, 1))).astype(int) + 1, 0)
def new(mode, vram=20, ram=6, talks=1, n=20, keep=4, seed=0, layers=3):
    R = np.random.RandomState(seed); d = Ladder(vram + ram, vram, layers, 200, mode, keep); d.give(range(vram, vram + ram)); left = list(range(vram))
    for t in range(talks):
        for p in range(n): d.close(left.pop(0), t, p, t, 2 ** R.randint(0, 9, layers) // 2)
    d.give(left); d.hold[:] = False; d.check(); return d
def tiers(d, l):                                          # 0 VRAM, 1 RAM, 2 dropped, of the items in use
    a = d.at[l][d.live]; return np.where(a < 0, 2, (a >= 4 * d.vram).astype(int))
def run(mode, **k):
    d = new(mode, **k); log = [[tiers(d, l) for l in range(d.L)]]
    try:
        while True: d.make(0, d.spare(0) + 1); d.check(); log.append([tiers(d, l) for l in range(d.L)])
    except Full: pass
    return d, log
for mode in MODES:
    for seed in range(4):
        d, log = run(mode, seed=seed); s = d.seen[:, d.live]; full = 0
        for a, b in zip(log, log[1:]):
            for l in range(d.L):
                x, y = a[l], b[l]; r = rung(s[l]); pr = (y[:, [V_HI, V_LO, K_LO]] == 2).all(1)
                assert (y >= x).all(), "a plane came back by itself"; assert (y[pr][:, K_HI] < 2).all(), "summaries were lost"
                hi_ram = (y[:, [V_HI, K_HI]] == 1) & ~pr[:, None]; assert not (hi_ram & (y[:, [V_LO, K_LO]] == 0)).any(), "an upper half left before its lower one"
                if mode == "quality": assert not ((y[:, [V_HI, K_HI]] == 0) & (y[:, [V_LO, K_LO]] == 2) & ~pr[:, None]).any(), "what is in VRAM lost precision"
                if mode == "balanced":
                    assert not (hi_ram & (y[:, [V_LO, K_LO]] != 2)).any() and not ((y[:, [V_HI, K_HI]] == 0) & (y[:, [V_LO, K_LO]] == 2) & ~pr[:, None]).any(), "an upper half takes the place of its lower one"
                    if pr.any() and not (x[:, V_HI] == 2).any(): assert not ((x[:, [V_HI, K_HI]] == 0) & (x[:, [V_LO, K_LO]] == 1)).any(), "pruned while there was a lower half to replace"
                if mode in ("speed", "uma"): assert not (y[:, [V_LO, K_LO]] == 1).any()
                if mode == "uma": assert not (y == 1).any(), "nothing moves"
                if mode in ("quality", "speed") and (y[:, [V_HI, K_HI]] == 1).any() and not pr.any(): assert not (y[:, [V_LO, K_LO]] == 0).any(), "upper halves moved while lower ones were in VRAM"
                # lowest first, keys one power later: whatever left VRAM in this step had no better rank than what stayed
                for lo in ([V_LO, K_LO], [V_HI, K_HI]):
                    v = np.stack([r, r + 1], 1); gone = (x[:, lo] == 0) & (y[:, lo] != 0) & ~pr[:, None]; stay = (y[:, lo] == 0) & ~pr[:, None]
                    if gone.any() and stay.any(): assert v[gone].max() <= v[stay].min(), (mode, "order")
                new_pr = pr & (x[:, V_HI] != 2)
                if new_pr.any(): full += 1; assert (~pr).sum() >= d.keep and not pr[0]; ok = ~pr; ok[0] = False; assert (~pr).sum() == d.keep or r[new_pr].max() <= r[ok].min(), "pruned the wrong one"
        assert full and d.done["pruned"], mode
        if mode == "quality" and not seed: print("quality, layer 0, items in order of being opened: planes in VRAM / RAM / dropped, step by step"); [print("  ", *("%d/%d/%d" % tuple((a[0] == i).sum() for i in range(3)) for a in log[::8]))]
d, _ = run("quality", vram=30, talks=3, n=10, keep=12); assert not d.pruned.any(), "short conversations are read whole"
d, _ = run("quality", ram=20); assert not d.pruned.any(), "pruned though everything fits in RAM"
d = new("quality", ram=10, n=20); d.make(0, 40); assert d.done["low_to_ram"] and not d.done["low_dropped"] and not d.done["pruned"], "RAM holds the lower halves of what is in VRAM"
for x in np.flatnonzero(d.live)[:7]: d.end(x)
d.check()
# among equals the one opened longest ago goes first, in each layer by itself, whatever was left or written when
d = Ladder(12, 8, 2, 50, "quality", 4); d.give(range(8, 12)); L0 = [5, 1, 7, 3, 8, 2, 6, 4]
for p in range(8): d.close(p, 0, p, [L0[p], 9 - L0[p]], 4)
d.hold[:] = False; d.make(0, 3); d.check()
for l, key in ((0, lambda p: L0[p]), (1, lambda p: 9 - L0[p])): assert {int(d.pos[x]) for x in np.flatnonzero(d.at[l, :, V_LO] >= 32)} == set(sorted(range(8), key=key)[:3]), "not the one opened longest ago"
# two pruned items share a place: an eighth of what they had. Those whose partners end are put together again, at no loss
d = Ladder(24, 24, 1, 80, "uma", 2)
for p in range(24): d.close(p, 0, p, 0, 0)
d.hold[:] = False; d.prune(0, 1 << 20); d.check(); e = np.flatnonzero(d.pruned[0]); assert len(e) == 22 and len(set(d.at[0, e, K_HI])) == 11
for x in e[::4].tolist(): d.end(x); d.check()
e = np.flatnonzero(d.pruned[0]); lost = d.done["low_dropped"]; n = len(set(d.at[0, e, K_HI])); d.make(0, d.spare(0) + 1); d.check(); assert n > (len(e) + 1) // 2 and len(set(d.at[0, e, K_HI])) == (len(e) + 1) // 2 and d.done["low_dropped"] == lost, "halves were left empty"
# what is in the places: any order of steps, copies run now and then, each plane must hold what it held; a block that was given back is not touched
moved = 0; shared = [0]
for seed in range(100):
    R = np.random.RandomState(seed); V, M, L = 14, 6, 2; mode = MODES[seed % 4]; mem = np.zeros((L, 4 * (V + M), 2), np.int64); plain = set(range(V + M)) - {V, V + 1}; want = {}; n = 0; old = {}
    def more(k):
        for b in [b for b in sorted(plain) if b >= V][:min(k, R.randint(3))]: plain.discard(b); d.give([b])
    d = Ladder(V + M, V, L, 60, mode, 3, more); d.give([V, V + 1])
    def runs():
        global moved
        c = d.copies(); moved += sum(len(y) for x in c for y in x); got = [(l, b, mem[l, a].copy() if a >= 0 else old[-1 - a][l]) for l, p in enumerate(c) for a, b in p[0].tolist()]; sums = [(l, b, mem[l, a >> 1, a & 1] if a >= 0 else 7000 + want[-1 - a]) for l, p in enumerate(c) for a, b in p[1].tolist()]
        for l, b, x in got: assert b >> 2 not in plain, "a block in use is written"; mem[l, b] = x
        for l, b, x in sums: assert b >> 3 not in plain, "a block in use is written"; mem[l, b >> 1, b & 1] = x
        for x, i in want.items():
            for l in range(L):
                if d.pruned[l, x]: shared[0] += d.mate[l, x] >= 0; assert mem[l, d.at[l, x, K_HI], -1 - d.at[l, x, V_LO]] == 7000 + i, "not the summaries"; continue
                for k in range(4): assert d.at[l, x, k] < 0 or (mem[l, d.at[l, x, k]] == 100 * i + 10 * k + l).all(), (mode, seed, "wrong plane")
        old.clear()
    for step in range(160):
        w = R.randint(6)
        try:
            p = [b for b in plain if 4 * b not in old]      # used at most once between two runs, as those that vLLM has written
            if w < 2 and d.live.sum() < 50 and p:
                n += 1; b = p[R.randint(len(p))]; plain.discard(b); old.update((4 * b + k, 100 * n + 10 * k + np.arange(L)) for k in range(4)); x = d.close(b, n % 3, n // 3, n, 2 ** R.randint(0, 9, L) // 2); want[x] = n
            elif w == 2 and want: x = list(want)[R.randint(len(want))]; d.end(x); del want[x]
            elif w in (3, 4): ram = R.randint(2); k = R.randint(1, 4); d.make(ram, 4 * k); g = d.back(ram, k); assert len(set(g)) == k and not plain & set(g); plain.update(g)
            else: runs()
        except Full: pass
        d.check()
    runs()
assert moved > 1000 and shared[0] > 1000, shared; print("ladder ok, %d planes moved" % moved)
