# long.py PORT BOOK TGCTL PPCTL LENS ["min,open,read,every"]: very long prompts, each read twice (full attention, then HIA under another first
# line). All tasks stand in the common part and a short last line picks one, so that a text is read only once. On the KV cache of the full
# read: generation with full attention, then with HIA; on that of the HIA read: with HIA.
import json, sys, time, random, re, urllib.request
U = "http://127.0.0.1:" + sys.argv[1]; M = "muse-glimmer-1.5-30b"; book = open(sys.argv[2], errors="replace").read(); TG = sys.argv[6] if len(sys.argv) > 6 else "61440,768,4096,8"
def put(f, s): open(f, "w").write(s.replace(",", " ")); time.sleep(0.2)
def post(path, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=600))
def count(t): return post("/tokenize", dict(model=M, messages=[dict(role="user", content=t)]))["count"]
def spec():
    t = urllib.request.urlopen(U + "/metrics").read().decode(); return [sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:spec_decode_%s_total" % k)) for k in ("num_drafts", "num_accepted_tokens")]
def ask(text, n):
    d = dict(model=M, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, reasoning_effort="low", stream=True, stream_options=dict(include_usage=True)); a = spec(); t0 = time.time(); first = last = None; u = {}; out = ""
    for l in urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=7200):
        if not l.startswith(b"data: {"): continue
        e = json.loads(l[6:]); u = e.get("usage") or u
        if "error" in e: raise RuntimeError(str(e)[:300])
        for c in e.get("choices", []):
            x = c["delta"]; s = x.get("content") or x.get("reasoning") or x.get("reasoning_content")
            if s: last = time.time(); first = first or last; out += x.get("content") or ""
    time.sleep(0.5); b = spec()
    return dict(out=out, ttft=(first or time.time()) - t0, dt=(last or 0) - (first or 0), steps=b[0] - a[0], acc=b[1] - a[1], prompt=u["prompt_tokens"], tokens=u["completion_tokens"], cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
cities = "Lisbon Oslo Cairo Lima Quito Hanoi Dakar Perth Turin Kyoto Bergen Malaga Tunis Bogota Leeds Porto Riga Tbilisi Accra Osaka".split(); flat = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
tasks = ["Write the access codes given in the text above for these cities, in this order, one line each as 'City: code', nothing else: %s." % ", ".join(random.Random(500 + i).sample(cities, 20)) for i in range(3)]
tasks += ["Ignore the text above. Write a complete Python module with a binary search tree class (insert, delete, find, in-order iteration, height) and unit tests. Only code.",
          "Ignore the text above. Write a long essay about how a small harbour town changes over a hundred years."]
tasks += ["Quote ten sentences %s the text above word for word, one per line, each in double quotes, nothing else." % a for a in ("from different parts of", "from the second half of", "from the middle of", "with numbers in them from")]
kinds = ["codes"] * 3 + ["code", "prose"] + ["quote"] * 4; limit = dict(codes=1500, code=400, prose=400, quote=2000)
menu = "\n\nThese are the tasks.\n" + "\n".join("Task %d: %s" % (i + 1, t) for i, t in enumerate(tasks)); pick = "\n\nDo only task %d."
put(sys.argv[3], "0 1 1 1"); put(sys.argv[4], "0 1 1"); extra = ask("smoke", 4)["prompt"] - count("smoke"); log = open("long.jsonl", "a"); run = "%x" % int(time.time())
for N in [int(x) for x in sys.argv[5].split(",")]:
    size = int((N - 1500) * 4)
    for _ in range(5): size = int(size * (N - 1500) / count(book[:size]))
    assert size < len(book), "the book is too short"
    R = random.Random(77); codes = {c: R.randint(100000, 999999) for c in cities}; order = cities[:]; R.shuffle(order); body = book[:size]; s = ""; last = 0
    for i, c in enumerate(order):
        a = int(size * (i + 0.5) / 20); b = body.find("\n", a); a = b if 0 <= b - a < 3000 else a; s += body[last:a] + "\nThe access code for %s is %d.\n" % (c, codes[c]); last = a
    s += body[last:]; whole = flat(s)
    def fit(head):                        # ends 20 to 40 tokens after a multiple of 448 (see speed.py), so that the last line is all that is read
        t = head + s
        for _ in range(12):
            over = (count(t + menu + pick % 1) + extra) % 448
            if 20 <= over <= 40: return t + menu
            t += " a" * ((30 - over) % 448)
        raise SystemExit("no fitting length")
    for read, pp, arms in (("full", "0 1 1", (("full", "0 1 1 1"), ("HIA", TG))), ("HIA", "24576 384 1024", (("HIA", TG),))):
        text = fit("Copy %s %s.\n" % (run, read)); put(sys.argv[4], pp); put(sys.argv[3], "0 1 1 1"); r = ask(text + pick % 1, 1)
        print("%d tokens, read with %s: %.1f s = %.0f t/s (cached %d)" % (r["prompt"], read, r["ttft"], (r["prompt"] - r["cached"]) / r["ttft"], r["cached"]), flush=True)
        for arm, ctl in arms:
            put(sys.argv[3], ctl); S = {}
            for i, k in enumerate(kinds):
                r = ask(text + pick % (i + 1), limit[k]); r.update(n=N, read=read, arm=arm, task=i, kind=k)
                if r["prompt"] - r["cached"] > 2000: sys.exit("the KV cache was not found: %d of %d" % (r["cached"], r["prompt"]))
                if k == "codes": o = r["out"].replace("*", "").replace(",", ""); r["right"], r["of"] = sum("%s: %d" % x in o for x in codes.items()), 20
                if k == "quote": f = [flat(x) for x in re.findall(r'["\u201c]([^"\u201c\u201d]{20,})["\u201d]', r["out"])]; r["right"], r["of"] = sum(x in whole for x in f), len(f)
                log.write(json.dumps(r) + "\n"); log.flush(); S.setdefault(k, []).append(r)
            t = lambda k, f: sum(r[f] for r in S[k])
            print("  read %s, generate %s: " % (read, arm) + " | ".join("%s%s %.1f ms/step %.1f t/s acc %.2f" % (k, " %d/%d" % (t(k, "right"), t(k, "of")) if k in ("codes", "quote") else "", 1000 * t(k, "dt") / t(k, "steps"), t(k, "tokens") / t(k, "dt"), t(k, "acc") / t(k, "steps")) for k in S) + " | first token %.2f s" % (sum(r["ttft"] for v in S.values() for r in v) / len(kinds)), flush=True)
