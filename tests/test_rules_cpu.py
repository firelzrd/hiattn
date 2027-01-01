# Every state of overlay/hia/hia_rules.py in every mode: what must hold whatever happens. Needs nothing but Python.
import itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../overlay/hia")); import hia_rules as R
two = list(itertools.product((False, True), repeat=2)); n = 0; bad = {}
def need(ok, what, mode, s, x):
    if not ok: bad.setdefault((mode, what), (s, x))
for mode in ("quality", "balanced", "speed", "uma"):
    for short, room, (high, pair) in itertools.product((R.VRAM, R.RAM), (False, True), ((False, False), (True, False), (True, True))):
        for whole, low, old, near, far, talks in itertools.product(two, repeat=6):
            s = R.State(short, room, whole, low, high, pair, old, near, far, talks); x = R.next_step(mode, s); n += 1; via = isinstance(x, tuple); step = x[1] if via else x; m = R.RAM if via else short
            if step is None: need(not any(v[short] for v in (whole, old, near, far, talks)), "gives up though there is something", mode, s, x); continue
            moves, lost, what = R.STEPS[step]; have = getattr(s, what)
            need(have if isinstance(have, bool) else have[m], "takes what is not in the memory that is short", mode, s, x)
            need(not moves or room, "moves to RAM without room", mode, s, x)
            need(not via or not room and (high or low[0]), "empties RAM for nothing", mode, s, x)
            need(mode != "uma" or not (moves or via), "moves in one memory", mode, s, x)
            need(mode not in ("quality", "balanced") or step != "drop_low" or m == R.RAM, "what is in VRAM loses precision", mode, s, x)      # RAM that is short never presses on VRAM
            need(mode != "quality" or not lost or m == R.RAM or not (room and (low[0] or high)), "lost though it could move", mode, s, x)
            if step in R.LAST:
                need(not whole[m] and not (low[m] and (m == R.RAM or mode in ("speed", "uma"))), "a lower half is still there", mode, s, x)
                need(not any(getattr(s, R.STEPS[t][2])[m] for t in R.LAST[: R.LAST.index(step)]), "something smaller is still there", mode, s, x)
for how, what, (empty, margin, asked, older), holds in itertools.product((R.EARLY, R.AHEAD, R.NOW), ("talk", "place"), itertools.product((False, True), repeat=4), ("", "talk", "place", "other")):
    if empty and holds: continue
    d = R.Door(empty, margin, asked, holds, older); x = R.enter(how, what, d); n += 1
    need(x in ("use", "ask", "replace", "stay"), "no answer", how, d, x)
    need((x == "use") <= empty, "takes what is not empty", how, d, x)
    need(not empty or how == R.EARLY or x == "use", "lost though there is room", how, d, x)
    need(how != R.EARLY or x == ("use" if empty and margin else "stay"), "what has time costs others something", how, d, x)
    need(x != "replace" or older and holds and not (what == "place" and holds == "talk"), "gives up what is worth more", how, d, x)
    need(x != "replace" or how == R.NOW or asked, "replaced before what is worth less was asked for", how, d, x)
    need(x != "ask" or how == R.AHEAD and not asked, "asks at the wrong time", how, d, x)
print(n, "states")
for (mode, what), (s, x) in bad.items(): print("BAD", mode, "|", what, "|", x, "|", s)
assert not bad; print("rules ok")
