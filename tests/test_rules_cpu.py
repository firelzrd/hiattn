# Every state of overlay/hia/hia_rules.py: what must hold whatever happens. Needs nothing but Python.
import itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../overlay/hia")); import hia_rules as R
n = 0; bad = {}
def need(ok, what, how, d, x):
    if not ok: bad.setdefault((how, what), (d, x))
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
