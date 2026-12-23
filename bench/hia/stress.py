# stress.py PORT BOOK CTL "min,open,read,every" [TOKENS] [ROUNDS] [TEXTS]: requests about different texts that start at random times, with
# 2 to 40 tokens that are not in the kept KV cache; 5 of the 20 codes of its text each. A mix-up or a crash shows.
import json, sys, time, random, threading, urllib.request
U = "http://127.0.0.1:" + sys.argv[1]; M = "muse-glimmer-1.5-30b"; book = open(sys.argv[2], errors="replace").read()
N, ROUNDS, TEXTS = (int(x) for x in (sys.argv[5:] + ["66000", "12", "5"][len(sys.argv) - 5:]))
def post(path, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=900))
def count(t): return post("/tokenize", dict(model=M, messages=[dict(role="user", content=t)]))["count"]
def ask(q, n): r = post("/v1/chat/completions", dict(model=M, messages=[dict(role="user", content=q)], max_tokens=n, temperature=0, reasoning_effort="low")); return r["choices"][0]["message"].get("content") or "", r["usage"]
cities = "Lisbon Oslo Cairo Lima Quito Hanoi Dakar Perth Turin Kyoto Bergen Malaga Tunis Bogota Leeds Porto Riga Tbilisi Accra Osaka".split()
R = random.Random(5); extra = ask("smoke", 1)[1]["prompt_tokens"] - count("smoke"); size = int(N * 4); jobs = []
for _ in range(4): size = int(size * (N - 900) / count(book[:size]))
for k in range(TEXTS):
    codes = {c: R.randint(100000, 999999) for c in cities}; b = book[k * size:(k + 1) * size]; s = "".join(b[len(b) * i // 20:len(b) * (i + 1) // 20] + "\nThe access code for %s is %d.\n" % (c, codes[c]) for i, c in enumerate(cities))
    for tail in (3, 9, 15, 30):
        pick = R.sample(cities, 5); end = "\n\nWrite the access codes given in the text above for these cities, in this order, one line each as 'City: code', nothing else: " + ", ".join(pick) + ".%s" % ("" if tail % 2 else " Then write a long essay about gardens."); t = s
        for _ in range(12):
            over = (count(t + end) + extra) % 448
            if 2 <= over <= 40 and abs(over - tail) <= 4: break
            t += " a" * ((tail - over) % 448)
        jobs.append((t + end, {c: codes[c] for c in pick}))
open(sys.argv[3], "w").write("0 1 1 1")
for q, _ in jobs: ask(q, 1)
owner = {}                                                # code -> its text and city
for k, (q, want) in enumerate(jobs): owner.update({v: "text %d %s" % (k // 4, c) for c, v in want.items()})
lock = threading.Lock()
def run(q, want, wait, S):
    time.sleep(wait)
    try: o, u = ask(q, 300)
    except Exception as e:
        with lock: S["failed"] += 1
        return
    o = o.replace("*", "").replace(",", "")
    with lock:
        S["total"] += len(want); S["tokens"] += u["completion_tokens"]; S["again"] += u["prompt_tokens"] - ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 448
        for c, v in want.items():
            if "%s: %d" % (c, v) in o: S["right"] += 1
            else: at = o.find(c); print("  wrong: %s of %s, answer %r" % (c, owner[v], o[at:at + 30] if at >= 0 else o[:160]), "| all:", [owner.get(int(x), x) for x in __import__("re").findall(r"\b\d{6}\b", o)], flush=True)
for st in sys.argv[4].split(";"):
    open(sys.argv[3], "w").write(st.replace(",", " ")); time.sleep(0.2); R = random.Random(9); S = dict(right=0, total=0, failed=0, again=0, tokens=0); t0 = time.time()
    for r in range(ROUNDS):
        T = [threading.Thread(target=run, args=(*j, R.random() * 1.5, S)) for j in R.sample(jobs, R.randint(2, 7))]
        for t in T: t.start()
        for t in T: t.join()
        if S["failed"]: break
    print("%-16s stress: codes %d/%d, failed requests %d, read again %d, rounds %d, %d tokens in %.0f s" % (st, S["right"], S["total"], S["failed"], S["again"], r + 1, S["tokens"], time.time() - t0), flush=True)
