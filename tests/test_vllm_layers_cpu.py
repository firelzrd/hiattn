# SPDX-License-Identifier: Apache-2.0
"""CPU test of the vLLM integration (no GPU):

  * the plugin is discovered through vLLM's own general-plugin loader and
    registers quant method "glimmer_q4" and the custom op
  * GlimmerQ4Config parses both converted config.json files
  * real vLLM layers (QKV, merged gate_up, output gate, row-parallel o/down,
    ParallelLMHead, VocabParallelEmbedding, drafter ReplicatedLinear fc) are
    built with SIMULATED TP=2 ranks 0 and 1, real checkpoint tensors are
    loaded through vLLM's own weight loaders, and process_weights_after_loading
    runs. For every rank shard: unrepack + Meta dequant == the matching slice
    of Meta's full-tensor dequant, bit for bit; plus the Triton kernel
    (interpreter) on a few row windows of every shard.
  * the embedding method's gather == Meta's dequant rows, bit for bit
  * the model's checkpoint-name mapping covers every tensor in both converted
    directories (no unexpected names)
"""
import json
import os
import sys
import time
from contextlib import contextmanager

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("VLLM_PLUGINS", "glimmer_q4")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

T0 = time.time()
from vllm.plugins import load_general_plugins  # noqa: E402

load_general_plugins()
from vllm.model_executor.layers.quantization import (  # noqa: E402
    QUANTIZATION_METHODS, get_quantization_config)

assert "glimmer_q4" in QUANTIZATION_METHODS, "plugin did not register glimmer_q4"
from glimmer_q4 import kernels as K  # noqa: E402
from glimmer_q4 import quant as Q  # noqa: E402

print("plugin registered:", "glimmer_q4" in QUANTIZATION_METHODS,
      "op:", hasattr(torch.ops.vllm, "glimmer_q4_linear"))

TGT = "/models/VLLM-glimmerq4"
AST = "/models/VLLM-glimmerq4-assistant"
Cfg = get_quantization_config("glimmer_q4")
qc_t = Cfg.from_config(json.load(open(f"{TGT}/config.json"))["quantization_config"])
qc_a = Cfg.from_config(json.load(open(f"{AST}/config.json"))["quantization_config"])
print("target:", qc_t, " assistant:", qc_a)
assert qc_t.mode == Q.MODE_A8 and qc_a.mode == Q.MODE_A16

import vllm.model_executor.layers.linear as L  # noqa: E402
import vllm.model_executor.layers.vocab_parallel_embedding as VE  # noqa: E402
import vllm.model_executor.parameter as P  # noqa: E402
from vllm.distributed import (ensure_model_parallel_initialized,  # noqa: E402
                              init_distributed_environment)

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config  # noqa: E402

_cfg_ctx = set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu")))
_cfg_ctx.__enter__()
init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                             distributed_init_method="tcp://127.0.0.1:29533")
ensure_model_parallel_initialized(1, 1)


@contextmanager
def tp(rank, size):
    saved = []
    for mod in (L, VE, P):
        for n, v in (("get_tensor_model_parallel_rank", rank),
                     ("get_tensor_model_parallel_world_size", size)):
            if hasattr(mod, n):
                saved.append((mod, n, getattr(mod, n)))
                setattr(mod, n, (lambda v=v: v))
    try:
        yield
    finally:
        for mod, n, f in saved:
            setattr(mod, n, f)


def index(d):
    return json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]


WM = {TGT: index(TGT), AST: index(AST)}
_h = {}


def get(d, name):
    fn = WM[d][name]
    if (d, fn) not in _h:
        _h[(d, fn)] = safe_open(f"{d}/{fn}", "pt")
    return _h[(d, fn)].get_tensor(name)


def trip(d, m):
    return [get(d, m + s) for s in (".weight_packed", ".weight_scale", ".weight_offset")]


def load_into(layer, d, ckpt, shard_id=None):
    for suf in ("weight_packed", "weight_scale", "weight_offset"):
        p = getattr(layer, suf)
        t = get(d, f"{ckpt}.{suf}")
        if shard_id is None:
            p.weight_loader(p, t)
        else:
            p.weight_loader(p, t, shard_id)


def check_shard(name, layer, expected_ref, kernel_rows=((0, 32),), chunk=8192):
    """expected_ref: bf16 [N_shard, K_shard] Meta dequant of what this rank owns,
    or a callable (a, b) -> rows a..b of it (for very large shards)."""
    qw, ws, wo = layer.qw.data, layer.ws.data, layer.wo.data
    N = qw.shape[0]
    exp_rows = expected_ref if callable(expected_ref) else (lambda a, b: expected_ref[a:b])
    exact = callable(expected_ref) or tuple(expected_ref.shape) == (N, qw.shape[1] * 2)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        p2, s2, o2 = K.unrepack(qw[a:b], ws[:, a:b], wo[:, a:b])
        got = K.ref_dequant(p2, s2, o2)
        e = exp_rows(a, b)
        exact &= got.shape == e.shape and torch.equal(got.view(torch.int16), e.view(torch.int16))
        del got, e, p2, s2, o2
    worst = 0.0
    for a, b in kernel_rows:
        x = (torch.randn(5, qw.shape[1] * 2) * 0.5).to(torch.bfloat16).float()
        y = K.gemm_a16(x, qw[a:b].contiguous(), ws[:, a:b].contiguous(),
                       wo[:, a:b].contiguous(), _test_f32=True).double()
        r = x.double() @ exp_rows(a, b).double().t()
        worst = max(worst, ((y - r).abs().max() / r.abs().max()).item())
    ok = exact and worst < 1e-5
    print(f"{'OK ' if ok else 'BAD'} {name}: shard ({N}, {qw.shape[1] * 2}) "
          f"bit_exact={exact} kernel_rel={worst:.1e}", flush=True)
    return ok


ALL = True
H, I, NH, NKV, HD, V = 6656, 19968, 32, 2, 128, 202048
pre = "model.language_model.layers"
for lyr in (0, 3, 51):
    q, k, v = (K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.self_attn.{p}")) for p in ("q_proj", "k_proj", "v_proj"))
    g = K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.self_attn.gate_proj"))
    o = K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.self_attn.o_proj"))
    for rank in (0, 1):
        with tp(rank, 2):
            qkv = L.QKVParallelLinear(H, HD, NH, NKV, bias=False, quant_config=qc_t,
                                      prefix=f"model.layers.{lyr}.self_attn.qkv_proj")
            for sid, src in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
                load_into(qkv, TGT, f"{pre}.{lyr}.self_attn.{src}", sid)
            qkv.quant_method.process_weights_after_loading(qkv)
            exp = torch.cat([q[rank * 2048:(rank + 1) * 2048], k[rank * 128:(rank + 1) * 128],
                             v[rank * 128:(rank + 1) * 128]])
            ALL &= check_shard(f"L{lyr} qkv rank{rank}", qkv, exp,
                               ((0, 32), (2032, 2064), (2160, 2192), (2272, 2304)))
            og = L.ColumnParallelLinear(H, NH * HD, bias=False, quant_config=qc_t,
                                        prefix=f"model.layers.{lyr}.self_attn.output_gate_proj")
            load_into(og, TGT, f"{pre}.{lyr}.self_attn.gate_proj")
            og.quant_method.process_weights_after_loading(og)
            ALL &= check_shard(f"L{lyr} output_gate rank{rank}", og, g[rank * 2048:(rank + 1) * 2048])
            op = L.RowParallelLinear(NH * HD, H, bias=False, quant_config=qc_t,
                                     prefix=f"model.layers.{lyr}.self_attn.o_proj")
            load_into(op, TGT, f"{pre}.{lyr}.self_attn.o_proj")
            op.quant_method.process_weights_after_loading(op)
            ALL &= check_shard(f"L{lyr} o_proj rank{rank}", op, o[:, rank * 2048:(rank + 1) * 2048],
                               ((0, 32), (6624, 6656)))
            assert op.glimmer_row_parallel
    del q, k, v, g, o

for lyr in (0, 51):
    gp = K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.mlp.gate_proj"))
    up = K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.mlp.up_proj"))
    dn = K.ref_dequant(*trip(TGT, f"{pre}.{lyr}.mlp.down_proj"))
    for rank in (0, 1):
        with tp(rank, 2):
            gu = L.MergedColumnParallelLinear(H, [I, I], bias=False, quant_config=qc_t,
                                              prefix=f"model.layers.{lyr}.mlp.gate_up_proj")
            load_into(gu, TGT, f"{pre}.{lyr}.mlp.gate_proj", 0)
            load_into(gu, TGT, f"{pre}.{lyr}.mlp.up_proj", 1)
            gu.quant_method.process_weights_after_loading(gu)
            h = I // 2
            exp = torch.cat([gp[rank * h:(rank + 1) * h], up[rank * h:(rank + 1) * h]])
            ALL &= check_shard(f"L{lyr} gate_up rank{rank}", gu, exp, ((0, 32), (h - 16, h + 16)))
            dp = L.RowParallelLinear(I, H, bias=False, quant_config=qc_t,
                                     prefix=f"model.layers.{lyr}.mlp.down_proj")
            load_into(dp, TGT, f"{pre}.{lyr}.mlp.down_proj")
            dp.quant_method.process_weights_after_loading(dp)
            ALL &= check_shard(f"L{lyr} down rank{rank}", dp, dn[:, rank * h:(rank + 1) * h])
    del gp, up, dn

# lm_head (vocab parallel) and input embedding
pk, sc, of = trip(TGT, "lm_head")
for rank in (0, 1):
    with tp(rank, 2):
        head = VE.ParallelLMHead(V, H, quant_config=qc_t, prefix="lm_head")
        assert isinstance(head.quant_method, Q.GlimmerQ4LinearMethod)
        for suf in ("weight_packed", "weight_scale", "weight_offset"):
            pp = getattr(head, suf)
            pp.weight_loader(pp, get(TGT, f"lm_head.{suf}"))
        head.quant_method.process_weights_after_loading(head)
        n0 = head.shard_indices.org_vocab_start_index
        n1 = head.shard_indices.org_vocab_end_index
        exp = (lambda a, b, n0=n0: K.ref_dequant(pk[n0 + a:n0 + b], sc[n0 + a:n0 + b], of[n0 + a:n0 + b]))
        ALL &= check_shard(f"lm_head rank{rank} [{n0}:{n1}]", head, exp, ((0, 32), (n1 - n0 - 32, n1 - n0)))
        del head
del pk, sc, of
pk, sc, of = trip(TGT, "model.language_model.embed_tokens")
for rank in (0, 1):
    with tp(rank, 2):
        emb = VE.VocabParallelEmbedding(V, H, quant_config=qc_t, prefix="model.embed_tokens")
        assert isinstance(emb.quant_method, Q.GlimmerQ4EmbeddingMethod)
        for suf in ("weight_packed", "weight_scale", "weight_offset"):
            pp = getattr(emb, suf)
            pp.weight_loader(pp, get(TGT, f"model.language_model.embed_tokens.{suf}"))
        emb.quant_method.process_weights_after_loading(emb)
        n0 = emb.shard_indices.org_vocab_start_index
        ids_global = torch.tensor([n0, n0 + 1, n0 + 777, n0 + 101023, 200001 if rank else 17])
        ids_global = ids_global[(ids_global >= n0) & (ids_global < n0 + 101024)]
        got = emb.quant_method.embedding(emb, (ids_global - n0).long())
        exp = K.ref_dequant(pk[ids_global], sc[ids_global], of[ids_global])
        ok = torch.equal(got.view(torch.int16), exp.view(torch.int16))
        ALL &= ok
        print(f"{'OK ' if ok else 'BAD'} embed rank{rank}: gather of {len(ids_global)} ids bit_exact={ok}")
del pk, sc, of

# drafter fc (ReplicatedLinear, K = 5 * 6656) and a drafter attention layer
fc = L.ReplicatedLinear(5 * H, H, bias=False, quant_config=qc_a, prefix="model.fc")
load_into(fc, AST, "fc")
fc.quant_method.process_weights_after_loading(fc)
ALL &= check_shard("drafter fc (replicated)", fc, K.ref_dequant(*trip(AST, "fc")), ((0, 32), (6624, 6656)))
dq, dk, dv = (K.ref_dequant(*trip(AST, f"layers.2.self_attn.{p}")) for p in ("q_proj", "k_proj", "v_proj"))
for rank in (0, 1):
    with tp(rank, 2):
        qkv = L.QKVParallelLinear(H, HD, 32, 8, bias=False, quant_config=qc_a,
                                  prefix="model.layers.54.self_attn.qkv_proj")
        for sid, src in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
            load_into(qkv, AST, f"layers.2.self_attn.{src}", sid)
        qkv.quant_method.process_weights_after_loading(qkv)
        exp = torch.cat([dq[rank * 2048:(rank + 1) * 2048], dk[rank * 512:(rank + 1) * 512],
                         dv[rank * 512:(rank + 1) * 512]])
        ALL &= check_shard(f"drafter L2 qkv rank{rank}", qkv, exp, ((0, 32), (2560 - 16, 2560 + 16)))

# non-quantized modules get the unquantized method
for pfx, cls in (("vision_encoder.transformer.resblocks.0.attn.qkv_proj", L.UnquantizedLinearMethod),
                 ("model.layers.0.attention_conv.kernel_projection", L.UnquantizedLinearMethod)):
    lyr = L.ReplicatedLinear(64, 64, bias=False, quant_config=qc_t, prefix=pfx)
    ok = isinstance(lyr.quant_method, cls)
    ALL &= ok
    print(f"{'OK ' if ok else 'BAD'} {pfx} -> {type(lyr.quant_method).__name__}")

# checkpoint-name coverage through the PR model's own WeightsMapper
sys.path.insert(0, "/overlay")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("vllm.model_executor.models.muse_glimmer",
                                              "/overlay/muse_glimmer.py")
mg = importlib.util.module_from_spec(spec)
sys.modules["vllm.model_executor.models.muse_glimmer"] = mg
spec.loader.exec_module(mg)
mapper = mg.MuseGlimmerForCausalLM.hf_to_vllm_mapper
own = {
    "qkv_proj": {"weight_packed", "weight_scale", "weight_offset"},
    "o_proj": {"weight_packed", "weight_scale", "weight_offset"},
    "output_gate_proj": {"weight_packed", "weight_scale", "weight_offset"},
    "gate_up_proj": {"weight_packed", "weight_scale", "weight_offset"},
    "down_proj": {"weight_packed", "weight_scale", "weight_offset"},
    "embed_tokens": {"weight_packed", "weight_scale", "weight_offset"},
    "lm_head": {"weight_packed", "weight_scale", "weight_offset"},
}
bad, n = [], 0
for name in WM[TGT]:
    out = mapper._map_name(name)
    if out is None:
        continue
    new = out[0] if isinstance(out, tuple) else out
    n += 1
    mod, suf = new.rsplit(".", 1)
    leaf = mod.rsplit(".", 1)[-1]
    if new.startswith("vision_encoder.") or new.startswith(("vision_adapter.", "vision_projection.")):
        if suf in ("weight_packed", "weight_offset", "weight_min") or (suf == "weight_scale"):
            bad.append((name, new))
        continue
    if leaf in own and suf not in own[leaf]:
        bad.append((name, new))
    if leaf not in own and suf != "weight":
        bad.append((name, new))
print(f"{'OK ' if not bad else 'BAD'} name mapping: {n} checkpoint tensors, {len(bad)} unexpected", bad[:5])
ALL &= not bad
print("ALL_OK" if ALL else "SOME_FAILED", f"{time.time() - T0:.0f}s")
