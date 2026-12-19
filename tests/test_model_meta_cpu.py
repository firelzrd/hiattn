# SPDX-License-Identifier: Apache-2.0
"""Instantiate the full MuseGlimmerForCausalLM (target) and the DFlash drafter
on the meta device with the glimmer_q4 config, TP=1, on CPU. Checks that
every Linear/Embedding gets the intended quant method and that every
checkpoint tensor name lands on a real parameter (via the model's own
load_weights name logic, with a recording stub loader)."""
import collections
import json
import os
import re

import torch
from vllm.plugins import load_general_plugins

load_general_plugins()
from vllm.config import (DeviceConfig, LoadConfig, ModelConfig, VllmConfig,  # noqa: E402
                         set_current_vllm_config)
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment  # noqa: E402

mc = ModelConfig(model="/models/model", max_model_len=262144, limit_mm_per_prompt={"image": 4, "video": 0})
vc = VllmConfig(model_config=mc, device_config=DeviceConfig(device="cpu"), load_config=LoadConfig())
ctx = set_current_vllm_config(vc)
ctx.__enter__()
init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                             distributed_init_method="tcp://127.0.0.1:29534")
ensure_model_parallel_initialized(1, 1)
from vllm.model_executor.model_loader.utils import get_model_architecture  # noqa: E402

# no GPU: hand every attention layer the Triton backend class (construction only)
import sys  # noqa: E402

import vllm.v1.attention.selector as _sel  # noqa: E402
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend  # noqa: E402


def _fake_backend(*a, **k):
    return TritonAttentionBackend


_sel.get_attn_backend = _fake_backend
for _name, _mod in list(sys.modules.items()):
    if _name.startswith("vllm") and getattr(_mod, "get_attn_backend", None) is not None:
        try:
            _mod.get_attn_backend = _fake_backend
        except Exception:
            pass

cls, arch = get_model_architecture(mc)
print("class", cls.__name__, arch)
torch.set_default_dtype(torch.bfloat16)
with torch.device("meta"):
    model = cls(vllm_config=vc, prefix="")
methods = collections.Counter()
for n, m in model.named_modules():
    qm = getattr(m, "quant_method", None)
    if qm is not None:
        methods[(type(m).__name__, type(qm).__name__)] += 1
for k, v in sorted(methods.items()):
    print(f"  {k[0]:28s} -> {k[1]:28s} x{v}")
params = dict(model.named_parameters())
print("params", len(params))
WM = json.load(open("/models/model/model.safetensors.index.json"))["weight_map"]
print("checkpoint tensors", len(WM))
from safetensors import safe_open  # noqa: E402

DT = {"U8": torch.uint8, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
      "I8": torch.int8, "I32": torch.int32, "I64": torch.int64}
by_file = collections.defaultdict(list)
for n, f in WM.items():
    by_file[f].append(n)


def meta_weights():
    for f, names in by_file.items():
        with safe_open(f"/models/model/{f}", "pt") as fh:
            for n in names:
                sl = fh.get_slice(n)
                yield n, torch.empty(sl.get_shape(), dtype=DT[sl.get_dtype()], device="meta")


loaded = model.load_weights(meta_weights())
missing = sorted(set(params) - set(loaded or ()))
print("loaded params", len(loaded or ()), "missing", len(missing), missing[:12])
ok = not missing
print("META_INIT_OK" if ok else "META_LOAD_MISSING")

# ---- drafter: built and loaded (real weights, CPU) by vLLM's own DFlash loader
from vllm.config import ParallelConfig, SpeculativeConfig, replace  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model  # noqa: E402

sc = SpeculativeConfig(method="dflash", model="/models/assistant", num_speculative_tokens=15,
                       target_model_config=mc, target_parallel_config=ParallelConfig(tensor_parallel_size=1))
vc2 = replace(vc, speculative_config=sc)
with set_current_vllm_config(vc2):
    dm = load_dflash_model(model, vc2)
dmeth = collections.Counter()
for n, m in dm.named_modules():
    qm = getattr(m, "quant_method", None)
    if qm is not None:
        dmeth[(n.split(".")[-1] if "layers" in n else n, type(qm).__name__)] += 1
for k, v in sorted(dmeth.items()):
    print(f"  drafter {k[0]:28s} -> {k[1]:28s} x{v}")
shared_head = dm.lm_head is model.lm_head
shared_emb = dm.model.embed_tokens is model.get_language_model().model.embed_tokens \
    if hasattr(model.get_language_model(), "model") else dm.model.embed_tokens is model.get_language_model().embed_tokens
fc = dm.model.fc if hasattr(dm.model, "fc") else None
print("drafter lm_head shared:", shared_head, "embed shared:", shared_emb,
      "fc repacked:", fc is not None and hasattr(fc, "qw") and tuple(fc.qw.shape),
      "emb scale", getattr(dm.model, "input_embedding_scale", None))
dc = dm.config.dflash_config
print("dflash_config:", {k: dc.get(k) for k in ("selector_rank", "selector_top_k", "output_multiplier",
                                                "final_logit_softcapping", "input_embedding_scale", "block_size")})
print("DRAFT_OK" if shared_head and shared_emb and fc is not None and hasattr(fc, "qw") else "DRAFT_BAD")
