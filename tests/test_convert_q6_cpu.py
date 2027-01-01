# Q6_K blocks through convert_q8.py: the same weights as the gguf package reads, for all codes, scales and the order of Q and K rows.
import pathlib, types
import numpy as np, gguf
root = pathlib.Path(__file__).parent.parent; src = (root / "convert_q8.py").read_text()
ns = {}; exec(compile(src[:src.rindex("main()")], "convert_q8.py", "exec"), ns)
R = np.random.default_rng(1); N, K = 256, 1024; raw = R.integers(0, 256, (N, K // 256, 210), dtype=np.uint8)
raw[..., 208:] = (R.random((N, K // 256, 1)) * 1e-3).astype(np.float16).view(np.uint8)
want = gguf.quants.dequantize(raw.reshape(N, -1), gguf.GGMLQuantizationType.Q6_K).reshape(N, K)
for name in ("blk.0.ffn_up.weight", "blk.0.attn_q.weight"):
    d = ns["q6"](types.SimpleNamespace(name=name, shape=(K, N), data=raw.reshape(N, -1)))
    w = want if "ffn" in name else want.reshape(N // 128, 64, 2, K).transpose(0, 2, 1, 3).reshape(N, K)
    assert [d[k].shape for k in ("weight_lo", "weight_hi", "weight_scale", "weight_unit")] == [(N, K // 2), (N, K // 4), (N, K // 16), (N, K // 256)]
    assert np.array_equal(ns["values"](d, np.arange(N)), w), name
print("ok")
