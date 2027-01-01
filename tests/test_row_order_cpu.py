# The order of the requests in a step (overlay/hia/model_runner.py): only the first rows can use HIA, so requests with a long text come
# before short ones that came earlier, and requests that read a prompt stay last. The two functions are taken from the files: no vLLM, no GPU.
import ast, os, random, types
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia")
def take(file, name, **g):
    f = next(x for x in ast.parse(open(os.path.join(D, file)).read()).body if isinstance(x, ast.FunctionDef) and x.name == name)
    exec(compile(ast.Module([f], []), file, "exec"), g); return g[name]
halved = set()                                            # requests with blocks in planes
order = take("model_runner.py", "sort_batch_req_ids"); long = take("hia_gen.py", "long", ON=True, MIN=61440, OPEN=768, C=64, hia_ram=types.SimpleNamespace(halved=halved))
lens = {"s%d" % i: 900 for i in range(8)} | {"L%d" % i: 260000 for i in range(4)} | {"p": 90000}
states = types.SimpleNamespace(req_id_to_index={r: i for i, r in enumerate(lens)}, num_computed_tokens_np=list(lens.values()))
R = random.Random(1)
for drafts in (0, 3, 7, 15):
    for _ in range(200):
        reqs = [r for r in lens if r != "p"]; R.shuffle(reqs); num = {r: 1 + drafts for r in reqs}; d = {r: [0] * drafts for r in reqs if drafts}
        if drafts: r = R.choice(reqs); num[r] = drafts; d[r] = d[r][1:]          # near its end: one draft fewer
        num = {"p": 8192} | num
        got = order(num, d, 1 + drafts, long(states, num))
        assert sorted(got) == sorted(num) and got[-1] == "p" and {r[0] for r in got[:4]} == {"L"}, got
        same = [r for r in got[:4] if num[r] == 1 + drafts]; assert same == [r for r in reqs if r in same]           # else as they came
        assert order(num, d, 1 + drafts) != got or [r for r in reqs if r[0] == "L"] == reqs[:4]
assert [r[0] for r in order({r: 16 for r in lens if r != "p"}, {r: [0] * 15 for r in lens}, 16)][:4] == ["s"] * 4   # without it
halved.add("s5"); num = {r: 16 for r in lens if r != "p"}; assert "s5" in order(num, {r: [0] * 15 for r in lens}, 16, long(states, num))[:5]      # only HIA can read it, however short it is
print("ok")
