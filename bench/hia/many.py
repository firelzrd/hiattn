# many.py PORT BOOK CTL TOKENS "min,open,read,every;..." [COUNTS]: requests about the same long text at once: 20 hidden codes, each request in
# its own order, then essays of 400 tokens. argv[7] = apart: every request has a text and codes of its own, so that a mix-up shows. Total speed, time per step (engine steps are shared), codes right.
import json, sys, time, random, threading, urllib.request
U = "http://127.0.0.1:" + sys.argv[1]; M = "muse-glimmer-1.5-30b"; book = open(sys.argv[2], errors="replace").read(); N = int(sys.argv[4]); COUNTS = [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "1,2,4").split(",")]
def post(path, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=1800))
def count(t): return post("/tokenize", dict(model=M, messages=[dict(role="user", content=t)]))["count"]
def ask(text, n, out, i):
    r = post("/v1/chat/completions", dict(model=M, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, reasoning_effort="low")); u = r["usage"]
    out[i] = dict(out=r["choices"][0]["message"].get("content") or "", end=time.time(), tokens=u["completion_tokens"], cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"), prompt=u["prompt_tokens"])
def drafts():
    t = urllib.request.urlopen(U + "/metrics").read().decode(); return [sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:spec_decode_%s_total" % k)) for k in ("num_drafts", "num_accepted_tokens")]
cities = "Lisbon Oslo Cairo Lima Quito Hanoi Dakar Perth Turin Kyoto Bergen Malaga Tunis Bogota Leeds Porto Riga Tbilisi Accra Osaka".split()
APART = sys.argv[7:] == ["apart"]; top = max(COUNTS); size = int((N - 900) * 4)
for _ in range(4): size = int(size * (N - 900) / count(book[:size]))
if APART and len(book) < top * size: sys.exit("the book is too short for %d texts of %d tokens" % (top, N))
def make(k):                                              # text k with its codes
    R = random.Random(77 + k); codes = {c: R.randint(100000, 999999) for c in cities}; order = cities[:]; R.shuffle(order); body = book[k * size:(k + 1) * size]; s = ""; last = 0
    for i, c in enumerate(order):
        a = int(len(body) * (i + 0.5) / 20); b = body.find("\n", a); a = b if 0 <= b - a < 3000 else a; s += body[last:a] + "\nThe access code for %s is %d.\n" % (c, codes[c]); last = a
    return s + body[last:], codes
made = [make(k) for k in range(top if APART else 1)]; made = made if APART else made * top; lists = []
for i in range(top):
    o = cities[:]; random.Random(500 + i).shuffle(o); lists.append(made[i][0] + "\n\nWrite the access codes given in the text above for these cities, in this order, one line each as 'City: code', nothing else: " + ", ".join(o) + ".")
prose = [made[i][0] + "\n\nIgnore the text above. Write a long essay about %s." % a for i, a in enumerate(("how a small harbour town changes over a hundred years", "the history of the pencil", "why people keep gardens", "a winter journey by train", "the work of a lighthouse keeper", "how bread is made", "an old library", "the life of a river")[:top])]
open(sys.argv[3], "w").write("0 1 1 1")
# A kept KV cache is found again only if the prompt ends just past a multiple of 448 tokens (see speed.py)
o = {}; ask("smoke", 1, o, 0); extra = o[0]["prompt"] - count("smoke")
def fit(q):
    body, end = q.rsplit("\n\n", 1)
    for _ in range(12):
        over = (count(body + "\n\n" + end) + extra) % 448
        if 2 <= over <= 40: break
        body += " a" * ((20 - over) % 448)
    return body + "\n\n" + end
lists, prose = [fit(q) for q in lists], [fit(q) for q in prose]
for q in lists + prose: ask(q, 1, {}, 0)
o = {}; ask(lists[0], 1, o, 0)
if o[0]["prompt"] - (o[0]["cached"] or 0) > 2000: sys.exit("the kept KV cache is not found: %s" % o[0])
for st in sys.argv[5].split(";"):
    open(sys.argv[3], "w").write(st.replace(",", " ")); time.sleep(0.2)
    for c in COUNTS:
        for name, qs, m in (("codes", lists, 1500), ("prose", prose, 400)):
            out = {}; T = [threading.Thread(target=ask, args=(q, m, out, i)) for i, q in enumerate(qs[:c])]; a = drafts(); t0 = time.time()
            for t in T: t.start()
            for t in T: t.join()
            time.sleep(0.4); b = drafts(); span = max(r["end"] for r in out.values()) - t0; tok = sum(r["tokens"] for r in out.values()); d = b[0] - a[0]
            right = " codes %d/%d" % (sum(("%s: %d" % (x, v)) in r["out"].replace("*", "").replace(",", "") for i, r in out.items() for x, v in made[i][1].items()), 20 * c) if name == "codes" else ""
            print("%-15s x%d %s prompt %s: %d tokens %.2f s = %.1f t/s, %.1f ms per step%s, accepted %.2f, uncached %d" % (st, c, name, "/".join(str(out[i]["prompt"]) for i in sorted(out)), tok, span, tok / span, 1000 * span * c / d, right, (b[1] - a[1]) / d, max(r["prompt"] - (r["cached"] or 0) for r in out.values())), flush=True)
