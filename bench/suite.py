#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prompt suite for Muse Glimmer 1.5 30B on vLLM (OpenAI API, streaming).

One request at a time. Per request: time to first token (any reasoning, content or
tool-call token), completion throughput (all completion tokens incl. reasoning, divided
by first-to-last token time), reasoning tokens, draft acceptance (from the server's
/metrics spec-decode counters, so it includes any other traffic on the server during
the request), and a pass/fail check of the answer.

  python3 -I bench/suite.py --url http://localhost:8021 --out results/suite.json
  python3 -I bench/suite.py --only code,sql        # a subset of categories

Stdlib only. Code answers are run in a subprocess with a timeout; SQL answers are run
against an in-memory SQLite database and compared with a reference query.
"""
import argparse
import base64
import json
import os
import random
import re
import sqlite3
import statistics
import string
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8021")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--assets", default=os.path.join(HERE, "..", "assets"))
P.add_argument("--only", default="")
P.add_argument("--long", default="8000,32000,100000", help="long-context prompt sizes in tokens (approx)")
P.add_argument("--out", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Meta's recommended sampling


# ------------------------------------------------------------------ client
def metrics():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("vllm:"):
                    k, v = line.rsplit(" ", 1)
                    k = k.split("{")[0]
                    out[k] = out.get(k, 0.0) + float(v)
    except Exception:
        pass
    return out


def chat(body, timeout=1800):
    body = dict(model=A.model, stream=True, stream_options={"include_usage": True}, **SAMPLING, **body)
    rec = {"ttft": None, "t_content": None, "t_last": None, "content": "", "reasoning": "", "tool_calls": {},
           "finish": None, "usage": {}, "error": None}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ch = json.loads(payload)
                if ch.get("usage"):
                    rec["usage"] = ch["usage"]
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    now = time.time() - t0
                    rs = d.get("reasoning_content") or d.get("reasoning")
                    got = False
                    if rs:
                        rec["reasoning"] += rs
                        got = True
                    if d.get("content"):
                        rec["content"] += d["content"]
                        rec["t_content"] = rec["t_content"] or now
                        got = True
                    for tc in d.get("tool_calls") or []:
                        got = True
                        slot = rec["tool_calls"].setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                    if got:
                        rec["ttft"] = rec["ttft"] or now
                        rec["t_last"] = now
                    if c.get("finish_reason"):
                        rec["finish"] = c["finish_reason"]
    except urllib.error.HTTPError as e:
        rec["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
    except Exception as e:  # noqa
        rec["error"] = repr(e)[:300]
    rec["wall"] = time.time() - t0
    rec["tool_calls"] = [rec["tool_calls"][k] for k in sorted(rec["tool_calls"])]
    return rec


def nonce():
    return "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(10))


def U(text):
    return [{"role": "user", "content": text}]


def img(path):
    ext = "png" if path.endswith(".png") else "jpeg"
    with open(os.path.join(A.assets, path), "rb") as f:
        return {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()}}


# ------------------------------------------------------------------ checks
def code_block(text, lang="python"):
    m = re.findall(r"```(?:" + lang + r")?[^\n]*\n(.*?)```", text, re.S | re.I)
    return max(m, key=len) if m else text


def run_python(src, tests):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        with open(p, "w") as f:
            f.write(src + "\n\n" + tests + "\nprint('ALL_OK')\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        ok = "ALL_OK" in r.stdout
        return ok, ("" if ok else (r.stderr or r.stdout)[-300:])


def answer_num(text):
    m = re.findall(r"ANSWER:\s*\**\s*([0-9:.,-]+)", text)
    return m[-1].strip().rstrip(".").replace(",", "") if m else None


def words(text):
    return len(re.findall(r"[A-Za-z0-9']+", text))


def json_of(text):
    t = text.strip()
    if t.startswith("```"):
        t = code_block(t, "json")
    return json.loads(t)


SQL_SCHEMA = """CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), order_date TEXT, total REAL);
CREATE TABLE order_items (order_id INTEGER REFERENCES orders(id), product TEXT, qty INTEGER, price REAL);"""


def sql_db():
    db = sqlite3.connect(":memory:")
    db.executescript(SQL_SCHEMA)
    rnd = random.Random(7)
    cities = ["Atlanta", "Decatur", "Savannah", "Macon"]
    names = ["Ann", "Bob", "Cara", "Dev", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jo", "Kim", "Lu"]
    for i, n in enumerate(names, 1):
        db.execute("INSERT INTO customers VALUES (?,?,?)", (i, n, cities[i % 4]))
    oid = 0
    prods = [("cable", 9.99), ("charger", 34.5), ("mouse", 24.0), ("keyboard", 79.0), ("monitor", 219.0)]
    for cid in range(1, 11):  # customers 11 and 12 have no orders
        for _ in range(rnd.randint(1, 5)):
            oid += 1
            date = f"{rnd.choice([2025, 2026])}-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}"
            items = [(rnd.choice(prods), rnd.randint(1, 3)) for _ in range(rnd.randint(1, 3))]
            total = round(sum(p[1] * q for p, q in items), 2)
            db.execute("INSERT INTO orders VALUES (?,?,?,?)", (oid, cid, date, total))
            for p, q in items:
                db.execute("INSERT INTO order_items VALUES (?,?,?,?)", (oid, p[0], q, p[1]))
    return db


def norm_rows(rows, ordered):
    out = [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]
    return out if ordered else sorted(out, key=repr)


def sql_check(ref, ordered):
    def chk(r):
        q = code_block(r["content"], "sql").strip().rstrip(";")
        db = sql_db()
        try:
            got = db.execute(q).fetchall()
        except Exception as e:  # noqa
            return False, f"invalid SQL: {e}"
        want = db.execute(ref).fetchall()
        ok = norm_rows(got, ordered) == norm_rows(want, ordered)
        return ok, "valid SQL, result matches" if ok else f"valid SQL, wrong result ({len(got)} vs {len(want)} rows)"
    return chk


def tool_check(expect):
    def chk(r):
        calls = []
        for c in r["tool_calls"]:
            try:
                calls.append((c["name"], json.loads(c["arguments"] or "{}")))
            except Exception:
                return False, "arguments not JSON"
        ok = expect(calls)
        return ok, json.dumps(calls)[:200]
    return chk


# ------------------------------------------------------------------ prompts
def cases():
    C = []
    low, med = {"reasoning_effort": "low", "max_tokens": 2048}, {"reasoning_effort": "medium", "max_tokens": 4096}

    # code
    C.append(("code", "merge_intervals", {**low, "messages": U(
        "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs, merges "
        "overlapping or touching intervals, and returns the merged list sorted by start. Code only.")},
        lambda r: run_python(code_block(r["content"]),
                             "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
                             "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
                             "assert merge_intervals([]) == []\n"
                             "assert merge_intervals([[5,7],[1,2]]) == [[1,2],[5,7]]")))
    C.append(("code", "lru_cache", {**low, "messages": U(
        "Write a Python class LRUCache(capacity) with get(key) (returns -1 if missing) and put(key, value), O(1) "
        "operations using OrderedDict. Code only, no tests.")},
        lambda r: run_python(code_block(r["content"]),
                             "c = LRUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
                             "c.put(3, 3); assert c.get(2) == -1; c.put(4, 4)\n"
                             "assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4")))
    C.append(("code", "roman_to_int", {**low, "messages": U(
        "Write a Python function roman_to_int(s) that converts a Roman numeral string to an integer. Code only.")},
        lambda r: run_python(code_block(r["content"]),
                             "assert roman_to_int('III') == 3 and roman_to_int('LVIII') == 58\n"
                             "assert roman_to_int('MCMXCIV') == 1994 and roman_to_int('XLIX') == 49")))

    # prose
    C.append(("prose", "tcp_350w", {**low, "messages": U(
        "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about "
        "350 words for a junior engineer.")},
        lambda r: (250 <= words(r["content"]) <= 480, f"{words(r['content'])} words")))
    C.append(("prose", "product_150w", {**low, "messages": U(
        "Write a 150-word product description for a hot-swappable mechanical keyboard aimed at programmers.")},
        lambda r: (100 <= words(r["content"]) <= 210, f"{words(r['content'])} words")))
    C.append(("prose", "three_bullets", {**low, "messages": U(
        "Explain the difference between RAM and VRAM as exactly 3 bullet points starting with '- '. "
        "No intro, no outro.")},
        lambda r: (len([l for l in r["content"].strip().splitlines() if l.strip()]) == 3 and
                   all(l.strip().startswith("- ") for l in r["content"].strip().splitlines() if l.strip()),
                   "3 bullets only" if r["content"] else "empty")))

    # math
    C.append(("math", "count_3_or_5", {**low, "messages": U(
        "How many integers from 1 to 1000 inclusive are divisible by 3 or 5 but not by 15? "
        "End with ANSWER: <n>.")}, lambda r: (answer_num(r["content"]) == "401", f"ANSWER {answer_num(r['content'])}")))
    C.append(("math", "train_arrival", {**low, "messages": U(
        "A train leaves at 09:40 and travels 315 km at a constant 84 km/h. At what time does it arrive? "
        "End with ANSWER: HH:MM (24-hour).")},
        lambda r: (answer_num(r["content"]) == "13:25", f"ANSWER {answer_num(r['content'])}")))
    C.append(("math", "count_6_15_35 (medium)", {**med, "messages": U(
        "How many integers from 1 to 5000 inclusive are divisible by 6 or by 15 or by 35, but not by 10? "
        "Show your reasoning briefly, end with ANSWER: <n>.")},
        lambda r: (answer_num(r["content"]) == "881", f"ANSWER {answer_num(r['content'])}")))

    # JSON
    order = ("Order #A-7731 was placed by Jordan Ellis (jordan.ellis@example.com) on 2026-12-02. Items: 2x USB-C "
             "cable at $9.99 each, 1x 65W charger at $34.50. Ship to Savannah, GA. Customer asked for gift wrap.")
    schema = {"type": "object", "properties": {
        "order_id": {"type": "string"}, "customer": {"type": "string"}, "email": {"type": "string"},
        "date": {"type": "string"}, "gift_wrap": {"type": "boolean"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "qty": {"type": "integer"}, "unit_price": {"type": "number"}},
            "required": ["name", "qty", "unit_price"]}}},
        "required": ["order_id", "customer", "email", "date", "gift_wrap", "items"]}

    def j_order(r):
        o = json_of(r["content"])
        ok = ("A-7731" in o["order_id"] and o["gift_wrap"] is True and len(o["items"]) == 2 and
              sorted(i["qty"] for i in o["items"]) == [1, 2] and
              sorted(round(i["unit_price"], 2) for i in o["items"]) == [9.99, 34.5])
        return ok, "parses, values right" if ok else "parses, values wrong"
    C.append(("json", "json_schema order", {**low, "messages": U("Extract the order details.\n\n" + order),
              "response_format": {"type": "json_schema", "json_schema": {"name": "order", "strict": True,
                                                                         "schema": schema}}}, j_order))

    def j_person(r):
        o = json_of(r["content"])
        ok = o.get("name") == "Maria Lopez" and o.get("age") == 34
        return ok, "parses, values right" if ok else f"parses: {o}"
    C.append(("json", "json_object person", {**low, "messages": U(
        "Extract the person as JSON with keys name (string) and age (integer): 'Maria Lopez turned 34 last week.'"),
        "response_format": {"type": "json_object"}}, j_person))

    def j_planets(r):
        o = json_of(r["content"])
        names = [x.get("name") for x in o]
        ok = names == ["Jupiter", "Saturn", "Uranus"] and all(isinstance(x.get("radius_km"), (int, float)) for x in o)
        return ok, f"parses: {names}"
    C.append(("json", "prompt-only JSON array", {**low, "messages": U(
        "Reply with ONLY a JSON array (no code fences, no prose) of the 3 largest planets in the solar system by "
        "radius, largest first, each as {\"name\": string, \"radius_km\": number}.")}, j_planets))

    # narrative
    C.append(("narrative", "story_300w", {**low, "messages": U(
        "Write a 300-word short story about a lighthouse keeper who finds a radio that receives messages from "
        "tomorrow. Put a title on the first line.")},
        lambda r: (200 <= words(r["content"]) <= 450, f"{words(r['content'])} words")))
    C.append(("narrative", "continue_200w", {**low, "messages": U(
        "Continue this story in about 200 words, in the same voice: 'The last train out of the city had no "
        "driver, and nobody on board seemed to mind.'")},
        lambda r: (120 <= words(r["content"]) <= 320, f"{words(r['content'])} words")))
    C.append(("narrative", "poem_4_lines", {**low, "messages": U(
        "Write a 4-line rhyming poem about a graphics card. Only the poem.")},
        lambda r: (len([l for l in r["content"].strip().splitlines() if l.strip()]) == 4,
                   f"{len([l for l in r['content'].strip().splitlines() if l.strip()])} lines")))

    # SQL
    sq = ("SQLite database schema:\n" + SQL_SCHEMA + "\n\n{q}\nReturn only the SQL query in a ```sql block.")
    C.append(("sql", "revenue_by_city", {**low, "messages": U(sq.format(
        q="Write a query that returns each city and its total order revenue (sum of orders.total), highest first. "
          "Columns: city, revenue."))},
        sql_check("SELECT c.city, SUM(o.total) r FROM customers c JOIN orders o ON o.customer_id=c.id "
                  "GROUP BY c.city ORDER BY r DESC", ordered=True)))
    C.append(("sql", "repeat_buyers_2026", {**low, "messages": U(sq.format(
        q="Write a query that returns the names of customers who placed more than 2 orders dated in 2026 "
          "(order_date is 'YYYY-MM-DD' text). Column: name."))},
        sql_check("SELECT c.name FROM customers c JOIN orders o ON o.customer_id=c.id WHERE o.order_date LIKE "
                  "'2026-%' GROUP BY c.id HAVING COUNT(*) > 2", ordered=False)))
    C.append(("sql", "top_product_units", {**low, "messages": U(sq.format(
        q="Write a query that returns each product and the total units sold (sum of qty) across all orders, "
          "ordered by units descending then product name ascending. Columns: product, units."))},
        sql_check("SELECT product, SUM(qty) u FROM order_items GROUP BY product ORDER BY u DESC, product ASC",
                  ordered=True)))

    # tool calls
    def fn(name, desc, props, req):
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": props, "required": req}}}
    weather = fn("get_weather", "Get the current weather for a city.",
                 {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"])
    tools = [weather,
             fn("calculator", "Evaluate an arithmetic expression exactly.", {"expression": {"type": "string"}},
                ["expression"]),
             fn("search_web", "Search the web.", {"query": {"type": "string"}}, ["query"]),
             fn("send_email", "Send an email.", {"to": {"type": "string"}, "subject": {"type": "string"},
                "body": {"type": "string"}}, ["to", "subject", "body"]),
             fn("get_time", "Get the current time in a timezone.", {"tz": {"type": "string"}}, ["tz"])]
    C.append(("tool", "single get_weather", {**low, "tools": [weather], "messages": U(
        "What's the weather in Atlanta right now, in fahrenheit?")},
        tool_check(lambda c: len(c) == 1 and c[0][0] == "get_weather" and "atlanta" in c[0][1].get("city", "").lower()
                   and c[0][1].get("unit") == "f")))
    C.append(("tool", "pick calculator of 5", {**low, "tools": tools, "messages": U(
        "What is 48213 * 977? Use a tool to be exact.")},
        tool_check(lambda c: len(c) >= 1 and c[0][0] == "calculator" and "48213" in c[0][1].get("expression", ""))))
    C.append(("tool", "parallel 3 cities", {**low, "tools": tools, "messages": U(
        "Get the current weather in Atlanta, Chicago and Miami.")},
        tool_check(lambda c: sorted(x[1].get("city", "").split(",")[0].strip().lower() for x in c
                                    if x[0] == "get_weather") == ["atlanta", "chicago", "miami"])))

    # vision
    C.append(("image", "count shapes", {**low, "messages": [{"role": "user", "content": [img("shapes.png"), {
        "type": "text", "text": "Count the shapes. Reply exactly: red circles=N, blue squares=N, green triangles=N"}]}]},
        lambda r: ("red circles=7, blue squares=4, green triangles=2" in r["content"], r["content"][:80])))

    def v_receipt(r):
        o = json_of(r["content"])
        ok = abs(float(o.get("total", 0)) - 203.09) < 0.005 and "48213" in str(o.get("invoice")) and len(o.get("items", [])) == 4
        return ok, f"total {o.get('total')}, {len(o.get('items', []))} items"
    C.append(("image", "receipt to JSON", {**low, "response_format": {"type": "json_object"}, "messages": [
        {"role": "user", "content": [img("receipt.png"), {"type": "text", "text":
            "Read this receipt. Return JSON with keys store, invoice, date, items (name, qty, price), subtotal, tax, "
            "total, due_date."}]}]}, v_receipt))
    C.append(("image", "receipt math check", {**low, "messages": [{"role": "user", "content": [img("receipt.png"), {
        "type": "text", "text": "Check the math on this receipt: do the line items (qty x price) add up to the "
        "subtotal, and is the tax 7% of it? Short answer with the numbers."}]}]},
        lambda r: ("189.8" in r["content"] and "13.29" in r["content"], "subtotal + tax numbers present")))
    return C


def long_cases():
    """Needle in filler text, unique nonce first so no cached prefix is reused. Then one follow-up on the
    largest document with a different question (same prefix: shows the prefix-cache time to first token)."""
    out = []
    wordsl = ["system", "cache", "river", "packet", "lantern", "orbit", "ledger", "copper", "signal", "harbor",
              "matrix", "glacier", "thread", "beacon", "vector", "meadow", "kernel", "summit", "parcel", "quartz"]
    sizes = [int(s) for s in A.long.split(",") if s]
    for n in sizes:
        rnd = random.Random(n + int(time.time()))
        code, room = f"{rnd.randint(100000, 999999)}", rnd.choice(["Juniper", "Falcon", "Cobalt", "Willow"])
        body = [rnd.choice(wordsl) for _ in range(int(n * 0.98))]
        body.insert(len(body) // 3, f". The vault code is {code}. ")
        body.insert(2 * len(body) // 3, f". The meeting room is {room}. ")
        doc = f"[doc {nonce()}] " + " ".join(body)
        q1 = doc + "\n\nWhat is the vault code mentioned in the text above? Reply with just the code."
        out.append(("long_ctx", f"{n // 1000}K fresh", {"reasoning_effort": "low", "max_tokens": 2048,
                    "messages": U(q1)}, (lambda c: lambda r: (c in r["content"], r["content"][:40]))(code)))
        if n == max(sizes):
            q2 = doc + "\n\nWhat is the meeting room mentioned in the text above? Reply with just the name."
            out.append(("long_ctx", f"{n // 1000}K follow-up (cached prefix)", {"reasoning_effort": "low",
                        "max_tokens": 2048, "messages": U(q2)},
                        (lambda w: lambda r: (w.lower() in r["content"].lower(), r["content"][:40]))(room)))
    return out


def main():
    only = set(A.only.split(",")) if A.only else None
    todo = [c for c in cases() + long_cases() if not only or c[0] in only]
    rows = []
    print(f"# suite url={BASE} {time.strftime('%Y-%m-%d %H:%M:%S')} n={len(todo)}", flush=True)
    for cat, name, body, check in todo:
        m0 = metrics()
        r = chat(body)
        m1 = metrics()
        u = r["usage"] or {}
        comp = u.get("completion_tokens", 0)
        reas = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        dec_t = (r["t_last"] - r["ttft"]) if r["ttft"] and r["t_last"] else 0
        dd = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
        da = (m1.get("vllm:spec_decode_num_accepted_tokens_total", 0)
              - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0))
        gen_all = m1.get("vllm:generation_tokens_total", 0) - m0.get("vllm:generation_tokens_total", 0)
        try:
            ok, note = check(r) if not r["error"] else (False, r["error"])
        except Exception as e:  # noqa
            ok, note = False, f"check error: {e!r}"[:200]
        if r["finish"] == "length":
            ok, note = False, f"cut off at max_tokens ({comp} tokens, {reas} of them reasoning)"
        row = {"category": cat, "name": name, "effort": body.get("reasoning_effort"), "ok": bool(ok), "note": note,
               "ttft_s": round(r["ttft"], 3) if r["ttft"] else None, "wall_s": round(r["wall"], 2),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": comp, "reasoning_tokens": reas,
               "throughput_tps": round((comp - 1) / dec_t, 1) if dec_t > 0.05 and comp > 1 else None,
               "prefill_tps": round(u.get("prompt_tokens", 0) / r["ttft"], 1) if r["ttft"] else None,
               "draft_accept_pct": round(100 * da / dd, 1) if dd else None,
               "cached_prompt_tokens": round(m1.get("vllm:prefix_cache_hits_total", 0)
                                             - m0.get("vllm:prefix_cache_hits_total", 0)),
               "other_traffic_gen_tokens": max(0, round(gen_all - comp)),
               "running_before": m0.get("vllm:num_requests_running"),
               "finish": r["finish"], "error": r["error"], "content": r["content"][:1500],
               "tool_calls": r["tool_calls"]}
        rows.append(row)
        print(f"{'PASS' if ok else 'FAIL'} {cat:9s} {name:34s} ttft {row['ttft_s']}s  {row['throughput_tps']} tok/s  "
              f"reason {reas}  comp {comp}  acc {row['draft_accept_pct']}%  cached {row['cached_prompt_tokens']}  "
              f"bg {row['other_traffic_gen_tokens']}  | {note}", flush=True)
    summ = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        rs = [r for r in rows if r["category"] == cat]
        med = lambda k: (round(statistics.median([r[k] for r in rs if r[k] is not None]), 2)
                         if any(r[k] is not None for r in rs) else None)
        summ[cat] = {"n": len(rs), "pass": sum(r["ok"] for r in rs), "ttft_median_s": med("ttft_s"),
                     "throughput_median_tps": med("throughput_tps"), "reasoning_median": med("reasoning_tokens"),
                     "completion_median": med("completion_tokens"), "draft_accept_median_pct": med("draft_accept_pct")}
    print(json.dumps(summ, indent=1))
    if A.out:
        with open(A.out, "w") as f:
            json.dump({"url": BASE, "time": time.time(), "sampling": SAMPLING, "rows": rows, "summary": summ}, f,
                      indent=1)


if __name__ == "__main__":
    main()
