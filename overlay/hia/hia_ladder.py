# Which planes of the KV cache (hia_planes.py) are in VRAM, which in RAM, which are dropped (docs/HIA.md). Only the decisions, no GPU, no vLLM.
# An item is one layer of a block of the text. It has four planes: the upper and lower 4 bits of its values and of its keys. The memory of a block
# belongs to its layers in equal parts, so each layer ranks its own items: by how often generation opened them, in powers of two, and among equals
# the one opened longest ago goes first, or written, if never opened. Keys count as opened one power more often than values: they follow later.
# A pruned item has no upper half of the values (that is how the workers know). Its summaries take half a place, so that two items of a layer share
# one: at[K_HI] is the place, at[V_LO] is -1 or -2 for its first or second half. Items that share a place move together.
import numpy as np
try: from .hia_rules import State, next_step
except ImportError: from hia_rules import State, next_step
V_HI, V_LO, K_HI, K_LO = range(4)
MODES = ("quality", "balanced", "speed", "uma")
class Full(Exception): pass                               # nothing is left that may go
class Ladder:
    def __init__(self, blocks, vram, layers, entries, mode="quality", keep=138, more=None, wholes=None, places=None, drop_place=None):
        """Blocks from number `vram` on are RAM. entries: most blocks of text in planes. keep: items of a conversation and layer that are never pruned.
        more(n): asks for n more blocks of RAM, that come through give() if there are any to spare.
        wholes(ram, n): asks for up to n more blocks through close(), of those that are still whole there; False: there are none. Asked before anything goes
        that comes later in the order than their lower halves."""
        # places(): are there places to go back to (hia_ram.py) whose loss costs little, and others? drop_place(n, near): gives some up, n blocks of RAM or fewer
        assert mode in MODES; self.places, self.drop_place, self.dry = places, drop_place, [False, False]; self.n, self.vram, self.L, self.E, self.mode, self.keep, self.more, self.wholes = blocks, vram, layers, entries, mode, keep, more, wholes or (lambda ram, n: False)
        self.at = np.full((layers, entries, 4), -1, np.int32)          # the place of each plane: 4 * block + 0 to 3; -1: dropped
        self.told = self.at.copy()                         # as the workers know it
        self.free = [np.zeros((layers, blocks * 4), bool) for _ in "vr"]      # places that are given to planes and empty, in VRAM and RAM
        self.live = np.zeros(entries, bool); self.pruned = np.zeros((layers, entries), bool); self.next = self.version = 0      # version: counts the changes of places
        self.hold = np.zeros(entries, bool)                # not to be pruned before the next copies(): the workers do not have it yet, or something else is to read it
        self.seen = np.zeros((layers, entries), np.int64); self.last = np.zeros((layers, entries), np.int64)      # times opened; the step when it was opened last, or written; from the workers
        self.talk = np.full(entries, -1, np.int64); self.pos = np.zeros(entries, np.int64)              # its conversation; its place in the text
        self.mate = np.full((layers, entries), -1, np.int64)            # the pruned item that shares its place
        self.half = [{} for _ in range(layers)]            # like todo, for summaries: by 2 * place + half
        self.todo = [{} for _ in range(layers)]; self.done = dict(low_to_ram=0, high_to_ram=0, low_dropped=0, pruned=0)         # by place: what has to be written there, see copies(); planes so far
    # places
    def give(self, blocks):                               # to be used for planes
        self.version += 1
        for b in blocks: self.free[b >= self.vram][:, 4 * b: 4 * b + 4] = True
    def spare(self, ram): return int(self.free[ram].sum(1).min())
    def take(self, l, ram, n): self.version += 1; i = np.flatnonzero(self.free[ram][l])[:n]; assert len(i) == n; self.free[ram][l, i] = False; return i
    def leave(self, l, places):
        p = places[places >= 0]; self.version += 1
        t, h = self.todo[l], self.half[l]
        for x in p.tolist() if t or h else ():             # nothing is written to a place that is free again
            t.pop(x, None)
            if h: h.pop(2 * x, None); h.pop(2 * x + 1, None)
        for ram in (0, 1): self.free[ram][l, p[(p >= 4 * self.vram) == bool(ram)]] = True
    def move(self, l, src, to):                           # planes, as pairs of places. The first place counts if one moves twice before copies()
        t, h = self.todo[l], self.half[l]; s, to = src.tolist(), to.tolist(); old = [t.get(a, a) for a in s]; new = {2 * b + i: h[2 * a + i] for a, b in zip(s, to) for i in (0, 1) if 2 * a + i in h} if h else {}
        self.leave(l, src); t.update(zip(to, old)); h.update(new)
    def copies(self):
        """What the runner has to do before all else in the next step, by layer: planes and summaries, both [n, 2], from and to. All are read before the first is written, planes first.
        Planes, from: a place; or -1 - (4 * block + plane), a plane of a block that is whole (close). Summaries, from: 2 * place + half; or -1 - x, those of the item x."""
        f = lambda t, over={}: np.array([(a, b) for b, a in t.items() if a != b or over.get(b >> 1, b >> 1) != b >> 1], np.int64).reshape(-1, 2)      # summaries that stay in a place that a plane is written over are written again
        r = [(f(t), f(h, t)) for t, h in zip(self.todo, self.half)]; self.todo = [{} for _ in r]; self.half = [{} for _ in r]; self.hold[:] = False; return r
    def news(self):
        """Places that changed since the last call, for the table in the workers: by layer (blocks of the text, their places)."""
        r = []
        for l in range(self.L): e = np.flatnonzero((self.at[l] != self.told[l]).any(1)); r.append((e, self.at[l, e].copy()))
        self.told[:] = self.at; return r
    def relocate(self, l, e, k, to):                      # planes of items; summaries take those that share their place along
        self.move(l, self.at[l, e, k], to); self.at[l, e, k] = to; m = self.mate[l, e]; w = (k == K_HI) & (m >= 0); self.at[l, m[w], K_HI] = to[w]
    def second(self, l): m = self.mate[l]; return (m >= 0) & (m < np.arange(self.E))      # of two that share a place, the one that does not speak for it
    def back(self, ram, k=1):
        """k blocks of VRAM or RAM that held planes are empty and no longer used for them: their numbers. What was in them moves next to others. Needs make(ram, 4 * k)."""
        if k <= 0: return []
        lo, hi = (4 * self.vram, 4 * self.n) if ram else (0, 4 * self.vram); held = np.zeros((self.L, hi // 4), np.int64); mine = []
        for l in range(self.L): a = self.at[l].copy(); a[self.second(l), K_HI] = -1; mine.append(a); held[l] = np.bincount(a[(a >= lo) & (a < hi)] >> 2, minlength=hi // 4)
        own = held + self.free[ram][:, :hi].reshape(self.L, -1, 4).sum(2) == 4; assert (own == own[0]).all(); b = np.flatnonzero(own[0])
        if len(b) < k or self.spare(ram) < 4 * k: raise Full
        b = b[np.argsort(held.sum(0)[b], kind="stable")[:k]]; go = np.zeros(self.n + 1, bool); go[b] = True; self.version += 1; places = (4 * b[:, None] + np.arange(4)).ravel()      # the last one of go: for -1
        for l in range(self.L):
            self.free[ram][l, places] = False
            if held[l, b].any(): e, x = np.nonzero(go[np.maximum(mine[l], -1) >> 2]); self.relocate(l, e, x, self.take(l, ram, len(e))); self.free[ram][l, places] = False
        return b.tolist()
    # order
    def rank(self, l, e, key):
        seen = self.seen[l, e]; rung = np.where(seen > 0, np.floor(np.log2(np.maximum(seen, 1))).astype(np.int64) + 1, 0) + key
        return np.lexsort((self.pos[e], self.last[l, e], rung))
    def lowest(self, l, kinds, ok, n):
        """The n planes of these kinds that go first, as (entries, kinds). ok: where each may be chosen, [entries, 4]."""
        e, k = np.nonzero(ok[:, kinds]); k = np.asarray(kinds)[k]
        if K_HI in kinds and len(e): i = ~((k == K_HI) & self.second(l)[e]); e, k = e[i], k[i]
        if not len(e): return e, k
        i = self.rank(l, e, (k >= K_HI).astype(np.int64))[:n]; return e[i], k[i]
    # steps
    def shift(self, l, e, k):                             # planes to RAM, where there is room for them
        self.relocate(l, e, k, self.take(l, 1, len(e)))
    def lose(self, l, e, k): self.leave(l, self.at[l, e, k]); self.at[l, e, k] = -1
    def in_vram(self, l): a = self.at[l]; return (a >= 0) & (a < 4 * self.vram)
    def lows(self, ram):                                  # lower halves that may move or go next in this memory, in the layer that has the fewest
        a = self.at; v = (a >= 0) & (a < 4 * self.vram); r = a >= 4 * self.vram
        return int((v[..., 1::2] if not ram else r[..., 1::2] & r[..., ::2]).sum((1, 2)).min())
    def make(self, ram, n):
        """At least n empty places in every layer, in VRAM (ram=0) or RAM."""
        full = False; self.dry = [False, False]
        for l in range(self.L):
            while (short := n - int(self.free[ram][l].sum())) > 0:
                if not self.step(l, int(ram), short): full = True; break
        if full: raise Full
    def step(self, l, short, n):
        """One step of hia_rules.py in layer l. False: nothing is left."""
        if self.pair(l, short): return True
        a = self.at[l]; there = a >= 4 * self.vram; here = (a >= 0) & ~there; lows, highs = [V_LO, K_LO], [V_HI, K_HI]
        if not short and self.mode != "uma" and not (self.mode == "speed" and here[:, lows].any()) and int(self.free[1][l].sum()) < n and self.more is not None: self.more(-(-(n - int(self.free[1][l].sum())) // 4))
        room = int(self.free[1][l].sum()); old = bool(len(self.prunable(l)[0])); near, far = self.places() if self.places else (False, False)
        s = State(short, room > 0, tuple(not d for d in self.dry), (bool(here[:, lows].any()), bool((there[:, lows] & there[:, highs]).any())), bool(here[:, highs].any()), bool((here[:, highs] & there[:, lows]).any()), (old and bool(here.any()), old), (False, near), (False, far), (False, False))
        x = next_step(self.mode, s)
        if x is None: return False
        ram = short or isinstance(x, tuple); x = x[1] if isinstance(x, tuple) else x
        if x == "split": self.dry[ram] = not self.wholes(int(ram), -(-n // 2))
        elif x == "drop_low":
            ok = there if ram else here
            if ram: ok = np.zeros_like(there); ok[:, lows] = there[:, lows] & there[:, highs]
            e, k = self.lowest(l, lows, ok, n); self.lose(l, e, k); self.done["low_dropped"] += len(e)
        elif x == "high_for_low":                           # it takes the place of its own lower half
            ok = np.zeros_like(here); ok[:, highs] = here[:, highs] & there[:, lows]; e, k = self.lowest(l, highs, ok, n); self.lose(l, e, k + 1); self.shift(l, e, k); self.done["low_dropped"] += len(e); self.done["high_to_ram"] += len(e)
        elif x == "low_to_ram": e, k = self.lowest(l, lows, here, min(n, room)); self.shift(l, e, k); self.done["low_to_ram"] += len(e)
        elif x == "high_to_ram":
            e, k = self.lowest(l, highs, here, min(n, room)); self.shift(l, e, k); self.done["high_to_ram"] += len(e)
        elif x == "prune": return self.prune(l, n)
        else:                                               # a place to go back to: whole blocks of RAM, for all layers
            if not self.drop_place(-(-n // 4), x == "drop_near"): return False
            if self.more is not None: self.more(-(-n // 4))
        return True
    def prunable(self, l):
        """Items that may become their summaries, their conversations, and how many each of these can lose. The first block of a text stays, and so many of a conversation that the kernels
        can open what they want."""
        e = np.flatnonzero(self.live & ~self.pruned[l])
        if not len(e): return e, e, e
        _, at, left = np.unique(self.talk[e], return_inverse=True, return_counts=True); left = left - self.keep; ok = (self.pos[e] > 0) & ~self.hold[e] & (left[at] > 0); return e[ok], at[ok], left
    def prune(self, l, n):
        """The items opened least become their summaries, in the free half of a place that has some already, or in the place of the upper half of their keys."""
        e, at, left = self.prunable(l); got = 0; alone = [self.alone(l, r).tolist() for r in (0, 1)]
        for i in self.rank(l, e, 0):
            if got >= n: break
            if left[at[i]] <= 0: continue
            x = int(e[i]); left[at[i]] -= 1; a = self.at[l, x]; got += int((a >= 0).sum()) - 1; p = int(a[K_HI]); r = p >= 4 * self.vram; self.pruned[l, x] = True; self.done["pruned"] += 1
            if alone[r]: y = alone[r].pop(); self.leave(l, a); got += 1; a[:] = -1; self.half[l][self.join(l, x, y)] = -1 - x
            else: self.leave(l, a[[V_HI, V_LO, K_LO]]); a[[V_HI, V_LO, K_LO]] = -1; self.todo[l].pop(p, None); self.half[l][2 * p] = -1 - x; alone[r].append(x)
        return got > 0
    def alone(self, l, ram): e = np.flatnonzero(self.pruned[l] & (self.mate[l] < 0)); return e[(self.at[l, e, K_HI] >= 4 * self.vram) == bool(ram)]      # pruned items with a free half beside them
    def join(self, l, x, y):                              # x shares the place of y from now on: 2 * place + half
        g = 2 + int(self.at[l, y, V_LO]); self.at[l, x, K_HI], self.at[l, x, V_LO] = self.at[l, y, K_HI], -1 - g; self.mate[l, x], self.mate[l, y] = y, x; return 2 * int(self.at[l, y, K_HI]) + g
    def pair(self, l, ram):
        """Items whose partners have ended are put together, which costs nothing. False: there are no two."""
        e = self.alone(l, ram); e = e[: len(e) // 2 * 2].reshape(-1, 2).tolist(); t, h = self.todo[l], self.half[l]
        for x, y in e:
            p = int(self.at[l, x, K_HI]); g = -1 - int(self.at[l, x, V_LO]); s = h.get(2 * p + g, 2 * t.get(p, p) + g); self.leave(l, self.at[l, x, [K_HI]]); h[self.join(l, x, y)] = s
        return bool(e)
    # blocks of text
    def close(self, block, talk, pos, last, seen):
        """A whole block goes into planes where it is, and belongs to them from now on: the number of the text's block."""
        x = self.next + np.flatnonzero(~self.live[self.next:])[:1]; x = int(x[0]) if len(x) else int(np.flatnonzero(~self.live)[0]); self.next = (x + 1) % self.E      # a number rests after use: counts of the workers are a few steps old
        self.live[x] = self.hold[x] = True; self.pruned[:, x] = False; self.mate[:, x] = -1; self.talk[x], self.pos[x] = talk, pos; self.seen[:, x], self.last[:, x] = seen, last; self.at[:, x] = 4 * block + np.arange(4)
        for t in self.todo: t.update((4 * block + i, -1 - (4 * block + i)) for i in range(4))
        return x
    def end(self, x):                                     # nobody needs this block of text
        for l in range(self.L):
            m = self.mate[l, x]
            if m < 0: self.leave(l, self.at[l, x]); continue
            self.half[l].pop(2 * int(self.at[l, x, K_HI]) - 1 - int(self.at[l, x, V_LO]), None); self.mate[l, m] = -1; self.version += 1      # the other one stays there
        self.at[:, x] = -1; self.live[x] = False; self.pruned[:, x] = False; self.mate[:, x] = -1
    def check(self):
        for l in range(self.L):
            a = self.at[l].copy(); two = np.flatnonzero(self.second(l)); m = self.mate[l, two]; assert (self.mate[l, m] == two).all() and self.pruned[l, two].all() and self.pruned[l, m].all() and (a[two, K_HI] == a[m, K_HI]).all() and (a[two, V_LO] + a[m, V_LO] == -3).all(), "two halves of a place"; a[two, K_HI] = -1
            p = a[a >= 0]; assert len(p) == len(np.unique(p)), "two planes in one place"
            f = np.flatnonzero(self.free[0][l] | self.free[1][l]); assert not np.intersect1d(p, f).size, "a place in use is free"
            a = self.at[l]; pr = self.pruned[l]; assert (a[self.live & ~pr][:, [V_HI, K_HI]] >= 0).all(), "an upper half is gone"; assert (a[pr][:, K_HI] >= 0).all() and (a[pr][:, [V_HI, V_LO, K_LO]] < 0).all(), "only the summaries of a pruned item are left"
