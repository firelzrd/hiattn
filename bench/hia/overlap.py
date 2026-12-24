# overlap.py PORT BOOK CTL "min,open,read,every" [TOKENS]: two conversations write essays and codes while a third, new long text is read.
# Prints how long the reading takes alone and with the others, how the others go on meanwhile, and the codes right in all of them.
import json, sys, time, random, threading, urllib.request
U = "http://127.0.0.1:" + sys.argv[1]; M = "muse-glimmer-1.5-30b"; book = open(sys.argv[2], errors="replace").read(); N = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
cities = "Lisbon Oslo Cairo Lima Quito Hanoi Dakar Perth Turin Kyoto Bergen Malaga Tunis Bogota Leeds Porto Riga Tbilisi Accra Osaka".split()
def post(path, d): return urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=1800)
def count(t): return json.load(post("/tokenize", dict(model=M, messages=[dict(role="user", content=t)])))["count"]
def ask(q, n, r):
    r.update(t=[], out="", start=time.time(), use=None)
    for l in post("/v1/chat/completions", dict(model=M, messages=[dict(role="user", content=q)], max_tokens=n, temperature=0, reasoning_effort="low", stream=True, stream_options=dict(include_usage=True))):
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); r["use"] = d.get("usage") or r["use"]
        for c in d["choices"]: r["t"].append(time.time()); r["out"] += c["delta"].get("content") or ""
size = int(N * 4)
for _ in range(4): size = int(size * (N - 900) / count(book[:size]))
def make(k, first):
    R = random.Random(300 + k); codes = {c: R.randint(100000, 999999) for c in cities}; b = book[k * size:(k + 1) * size]
    return first + "".join(b[len(b) * i // 20:len(b) * (i + 1) // 20] + "\nThe access code for %s is %d.\n" % (c, codes[c]) for i, c in enumerate(cities)), codes
def codes_q(t, k): o = cities[:]; random.Random(k).shuffle(o); return t + "\n\nWrite the access codes given in the text above for these cities, in this order, one line each as 'City: code', nothing else: " + ", ".join(o) + "."
def right(r, codes): o = r["out"].replace("*", "").replace(",", ""); return sum("%s: %d" % x in o for x in codes.items())
open(sys.argv[3], "w").write("0 1 1 1"); (a, ca), (b, cb) = make(0, ""), make(1, "")
essay = a + "\n\nFirst write the access codes given in the text above for all cities, one line each as 'City: code'. Then write a very long essay about the sea."; other = b + "\n\nFirst write a long essay of 600 words about mountains. After it write the access codes given in the text above for all cities, one line each as 'City: code'."
for q in (essay, other): ask(q, 1, {})
open(sys.argv[3], "w").write(sys.argv[4].replace(",", " ")); time.sleep(0.3)
for name, busy in (("alone", False), ("with two others", True)):
    c, cc = make(2, "Copy %d.\n" % time.time_ns()); A, B, X = {}, {}, {}; T = []
    if busy:
        T = [threading.Thread(target=ask, args=(essay, 3000, A)), threading.Thread(target=ask, args=(other, 3000, B))]
        for t in T: t.start()
        while len(A.get("t", [])) < 20 or len(B.get("t", [])) < 20: time.sleep(0.05)
    ask(codes_q(c, 1), 1200, X); [t.join() for t in T]; lo, hi = X["start"], X["t"][0]
    print("%s, new text of %d tokens (%d from the cache) read %s: %.1f s, codes %d/20" % (sys.argv[4], X["use"]["prompt_tokens"], (X["use"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0, name, hi - lo, right(X, cc)), flush=True)
    for n, r, w in (("codes, then an essay", A, ca), ("an essay, then codes", B, cb)):
        if r: print("   meanwhile %s: %d messages while it was read, longest gap %.2f s; codes %d/20" % (n, sum(lo < x < hi for x in r["t"]), max([y - x for x, y in zip(r["t"], r["t"][1:]) if y > lo and x < hi] or [0]), right(r, w)), flush=True)
