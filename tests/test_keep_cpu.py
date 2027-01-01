# hia_keep.py without vLLM: the steps that read a prompt to be saved, the names, and the files. Needs torch and numpy.
import importlib.util, os, pathlib, sys, tempfile, types
spec = importlib.util.spec_from_file_location("hia_keep", pathlib.Path(__file__).parent.parent / "overlay/hia/hia_keep.py"); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K); BS = 448
for step in (640, 2048, 8192, 57344):
    for prompt in range(450, 20000, 7):
        at, ends = 0, []
        while at < prompt:
            n = K.cut(at, min(step, prompt - at), prompt, BS); assert 0 < n <= step; at += n; ends.append(at)
        assert at == prompt and len(ends) <= -(-prompt // step) + 1
        whole = (prompt - 21) // BS * BS
        assert whole + 20 in ends or whole == 0, (step, prompt, ends)
class S:
    block_size, num_spec_tokens = BS, 15
    def __init__(self): self.need_mamba_block_aligned_split = False
K.steps(S); s = S(); assert s.need_mamba_block_aligned_split
def run(prompt, step, save):
    r = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=prompt, shared_prefix_boundary=0, hia_save=save); seen = []
    while r.num_computed_tokens < prompt: n = s._mamba_block_aligned_split(r, min(step, prompt - r.num_computed_tokens)); seen.append((r.num_computed_tokens, n, r.shared_prefix_boundary)); r.num_computed_tokens += n
    return seen
for tail in (1, 10, 60, 200, 330, 440):
    x = run(BS * 60 + tail, 8192, "a"); assert any(at < BS * 60 <= at + n and b == BS * 60 for at, n, b in x), (tail, x)
    assert all(b == BS * 60 for at, n, b in x)            # in every step: windows of a step that did not know it were lost
    assert run(BS * 60 + tail, 8192, None) == [(a, min(8192, BS * 60 + tail - a), 0) for a in range(0, BS * 60 + tail, 8192)]      # others are read as ever
ask = lambda x: types.SimpleNamespace(sampling_params=types.SimpleNamespace(extra_args=x))
assert K.name(ask(None), "kv_save") is None and K.name(ask({"kv_save": "book-1.a"}), "kv_save") == "book-1.a"
for bad in ("../x", "a/b", ".hidden", "", "a\n", "x" * 101, 5):
    try: K.name(ask({"kv_save": bad}), "kv_save")
    except ValueError: continue
    raise AssertionError(bad)
import torch
def worker(n, rank=1):
    g = torch.Generator().manual_seed(n); parts = [torch.randint(0, 256, (n * w + 3,), dtype=torch.uint8, generator=g) for w in (64, 32, 64)]
    c = types.SimpleNamespace(segment_strides=[64, 32, 64], buffer=types.SimpleNamespace(segment_view=lambda i: parts[i])); return types.SimpleNamespace(rank=rank, model_runner=types.SimpleNamespace(extensible_kv_cache=c)), parts
torch.cuda.synchronize = lambda: None; told = []; sys.modules["vllm.v1.core.hia_ram"] = types.SimpleNamespace(scores=types.SimpleNamespace(t=torch.zeros(1), fresh=told.append))
with tempfile.TemporaryDirectory() as d:
    a, x = worker(300); b, y = worker(400); old = [t.clone() for t in y]; ids = torch.randperm(300)[:150].tolist(); p = os.path.join(d, "t")
    assert K.write(a, p, ids) == "" and os.listdir(d) == ["t.1"]
    at = list(range(0, 150, 2)); to = torch.randperm(400)[:len(at)].tolist(); assert K.read(b, p, at, to) == ""; assert sorted(torch.cat(told).tolist()) == sorted(to), "counts of what was there before"
    for u, v, w, n in zip(x, y, old, (64, 32, 64)):
        for i, j in zip(at, to): assert torch.equal(v[j * n:(j + 1) * n], u[ids[i] * n:(ids[i] + 1) * n])
        rest = [j for j in range(400) if j not in to]; assert torch.equal(v[:400 * n].view(400, n)[rest], w[:400 * n].view(400, n)[rest]) and torch.equal(v[400 * n:], w[400 * n:])
    assert K.read(types.SimpleNamespace(rank=0, model_runner=b.model_runner), p, at, to) != ""      # the file of the other GPU is missing: said, not raised
print("ok")
