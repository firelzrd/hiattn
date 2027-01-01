# The end of a prompt, 16 tokens or fewer, of a text with blocks in planes (overlay/hia/gattn.py, unread): it must be read as a prompt. As a
# step of generation it would read what the queries of another text choose. The function is taken from the file: no vLLM, no GPU.
import ast, os, sys, types
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"); src = open(os.path.join(D, "gattn.py")).read()
gen = types.ModuleType("hia_gen"); gen.hia_ram = types.SimpleNamespace(halved={"thin"}); gen.parts = None
for n in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"): sys.modules[n] = types.ModuleType(n)
sys.modules["vllm.v1.attention.ops"].hia_gen = gen
g = {}; exec(compile(ast.Module([x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "unread"], []), "gattn.py", "exec"), g); unread = g["unread"]
wide, window = types.SimpleNamespace(sliding_window=(-1, -1)), types.SimpleNamespace(sliding_window=(2047, 0))
def at(*rows): gen.parts = [(0, n, 61388, prompt, req) for n, prompt, req in rows]; return unread(wide)
assert not unread(wide), "a step with a graph has no parts"
assert at((12, True, "thin")) and not unread(window)
assert at((16, False, "other"), (12, True, "thin"))
assert not at((12, True, "other")), "with all of its cells the short way is right"
assert not at((16, False, "thin")), "generation has queries of its own"
s = open(os.path.join(D, "triton_attn.py")).read(); a = s.index("gattn.usable(self"); assert "not gattn.unread(self)" in s[a: s.index("gattn.run(", a)], "nobody asks"
print("ok")
