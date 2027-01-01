# Are the replies what the sampler may give? usage: replies.py PORT [MODEL]
# Asks with the sampling a user gets (no seed, the model's defaults), one at a time and four at once, also while a text is read and beside
# requests with a grammar. Then the server reads every reply again: a token that is not among the `top_k` likeliest cannot have been
# sampled, so the text that the server saw while writing was not the text it returned. Counts and codes do not show this. Prints the first replies too.
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U = "http://127.0.0.1:%s" % sys.argv[1]; K = 64
def post(path, d=None):
    r = urllib.request.Request(U + path, json.dumps(d).encode() if d else None, {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=600))
M = sys.argv[2] if len(sys.argv) > 2 else post("/v1/models")["data"][0]["id"]
def ask(q, wait=0, **k):
    time.sleep(wait); r = post("/v1/chat/completions", dict(model=M, messages=[dict(role="user", content=q)], max_tokens=400, top_k=K, return_token_ids=True, **k)); c = r["choices"][0]
    return r["prompt_token_ids"], c["token_ids"], c["message"].get("content") or c["message"].get("reasoning") or ""
def impossible(prompt, ids, _):
    x = prompt + ids; d = post("/v1/completions", dict(model=M, prompt=x, max_tokens=1, temperature=0, prompt_logprobs=1))["choices"][0]["prompt_logprobs"]
    return sum(d[i][str(x[i])]["rank"] > K for i in range(len(prompt), len(x)))
Q = ["こんにちは。自己紹介を短くしてください。", "味噌汁の作り方を手順で教えて。", "Write quicksort in Python and explain it.", "Explain why the sky is blue in three sentences."]
more = [(q, {}) for q in Q * 3] + [("Give a JSON object with the keys name and age of an invented person.", dict(response_format=dict(type="json_object")))] * 2
more += [("river stone morning letter " * 5000 + "\nWrite a short essay about the four seasons.", {})] * 2; random.Random(3).shuffle(more); bad = total = 0
with ThreadPoolExecutor(4) as pool: sets = [("one at a time", [ask(q) for q in Q]), ("four at once", list(pool.map(lambda x: ask(x[1][0], x[0] % 4 * .4, **x[1][1]), enumerate(more))))]
for name, rs in sets:
    n = [impossible(*r) for r in rs]; bad += sum(n); total += sum(len(r[1]) for r in rs); print("%s: impossible tokens %s of %s" % (name, n, [len(r[1]) for r in rs]))
for _, _, text in sets[0][1]: print("---\n" + text[:300])
print("ok" if not bad else "FAILED: %d of %d tokens" % (bad, total)); sys.exit(bad > 0)
