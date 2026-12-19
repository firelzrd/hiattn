# SPDX-License-Identifier: Apache-2.0
"""vLLM quantization method "glimmer_q4": Meta's fractional_q4 checkpoints
(Muse Glimmer 1.5 INT4 and its DFlash-2 INT4 assistant) served exactly.

The checkpoint bytes are loaded as they are (uint8 codes, fp16 scale, fp16
fractional offset, group 256). At load time each linear is permuted once
into the kernel layout (bit permutation, no arithmetic). Kernels: see
kernels.py.

Activation mode per model (config "activation", env GLIMMER_Q4_ACT wins):
  a16   W4A16: bf16 activations, weights rebuilt bit-exactly as W_ref.
  a8    trained recipe: per-token INT8 activations (Meta's formula) for
        every quantized linear and lm_head, int8 tensor cores.
  auto  a8 when the batch has >= GLIMMER_Q4_A8_MIN_M tokens (prefill),
        a16 below (decode / spec verify), default min 128.
Row-parallel layers (o_proj, down_proj) see only their K shard under TP;
with GLIMMER_Q4_GLOBAL_AMAX=1 (default) the per-token amax is all-gathered
so the INT8 scale is the trained full-row scale.
"""

import os
import re
from typing import Any

import torch
from torch.nn import Parameter

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import set_weight_attrs

from . import kernels

logger = init_logger(__name__)

GROUP = 256
MODE_A16, MODE_A8, MODE_AUTO = 0, 1, 2
_MODES = {"a16": MODE_A16, "bf16": MODE_A16, "a8": MODE_A8,
          "int8_dynamic_per_token": MODE_A8, "auto": MODE_AUTO}

# Linear modules that are quantized in Meta's checkpoints (target + drafter),
# by their vLLM (post-mapping) module names.
_QUANT_LINEAR = re.compile(
    r"(?:^|\.)(?:qkv_proj|o_proj|output_gate_proj|gate_up_proj|down_proj|fc)$")


# --------------------------------------------------------------------------
# custom op (opaque to torch.compile; picks the kernel at run time)
# --------------------------------------------------------------------------


def _glimmer_q4_linear(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor,
                       wo: torch.Tensor, amax: torch.Tensor | None, mode: int,
                       a8_min_m: int) -> torch.Tensor:
    if mode == MODE_A8 or (mode == MODE_AUTO and x.shape[0] >= a8_min_m):
        xq, sa, asum = kernels.act_quant_with_sum(x, amax)
        return kernels.gemm_a8(xq, sa, qw, ws, wo, asum=asum)
    return kernels.gemm_a16(x, qw, ws, wo)


def _glimmer_q4_linear_fake(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor,
                            wo: torch.Tensor, amax: torch.Tensor | None, mode: int,
                            a8_min_m: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], qw.shape[0]), dtype=torch.bfloat16)


def _register_op():
    if hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "glimmer_q4_linear"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="glimmer_q4_linear",
        op_func=_glimmer_q4_linear,
        mutates_args=[],
        fake_impl=_glimmer_q4_linear_fake,
    )


_register_op()


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------


@register_quantization_config("glimmer_q4")
class GlimmerQ4Config(QuantizationConfig):
    def __init__(self, group_size: int = GROUP, activation: str = "a8") -> None:
        super().__init__()
        if group_size != GROUP:
            raise ValueError(f"glimmer_q4 supports group_size {GROUP} only")
        self.group_size = group_size
        act = os.environ.get("GLIMMER_Q4_ACT_OVERRIDE_ALL") or activation
        self.activation = act
        self.mode = _MODES[act]
        self.a8_min_m = int(os.environ.get("GLIMMER_Q4_A8_MIN_M", "128"))
        self.global_amax = os.environ.get("GLIMMER_Q4_GLOBAL_AMAX", "1") == "1"

    def __repr__(self) -> str:
        return (f"GlimmerQ4Config(group_size={self.group_size}, "
                f"activation={self.activation}, a8_min_m={self.a8_min_m}, "
                f"global_amax={self.global_amax})")

    def get_name(self) -> str:
        return "glimmer_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GlimmerQ4Config":
        act = config.get("activation", "a8")
        # the target model may override its own mode with GLIMMER_Q4_ACT; the
        # drafter (trained W4A16) keeps "a16" unless *_OVERRIDE_ALL is set
        if act != "a16" and os.environ.get("GLIMMER_Q4_ACT"):
            act = os.environ["GLIMMER_Q4_ACT"]
        return cls(group_size=int(config.get("group_size", GROUP)), activation=act)

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> QuantizeMethodBase | None:
        if "vision" in prefix:
            # vision tower is stored dequantized (bf16) by convert.py
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if isinstance(layer, ParallelLMHead):
            return GlimmerQ4LinearMethod(self, vocab=True)
        if isinstance(layer, VocabParallelEmbedding):
            return GlimmerQ4EmbeddingMethod(self)
        if isinstance(layer, LinearBase):
            if _QUANT_LINEAR.search(prefix):
                return GlimmerQ4LinearMethod(self)
            return UnquantizedLinearMethod()
        return None


# --------------------------------------------------------------------------
# linear (and lm_head)
# --------------------------------------------------------------------------


def _vocab_params(layer, rows, cols, extra):
    names = []
    for name, shape, dtype in (("weight_packed", (rows, cols // 2), torch.uint8),
                               ("weight_scale", (rows, cols // GROUP), torch.float16),
                               ("weight_offset", (rows, cols // GROUP), torch.float16)):
        p = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        set_weight_attrs(p, {"output_dim": 0, "input_dim": 1, **extra})
        layer.register_parameter(name, p)
        names.append(name)
    return names


@register_weight_loader_v2_supported_method
class GlimmerQ4LinearMethod(LinearMethodBase):
    def __init__(self, qc: GlimmerQ4Config, vocab: bool = False) -> None:
        self.qc = qc
        self.vocab = vocab

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        K = input_size_per_partition
        N = sum(output_partition_sizes)
        if K % GROUP:
            raise ValueError(f"glimmer_q4: K shard {K} is not a multiple of {GROUP}")
        layer.glimmer_n = N
        layer.glimmer_k = K
        if self.vocab:
            _vocab_params(layer, N, K, extra_weight_attrs)
            return
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter("weight_packed", PackedvLLMParameter(
            data=torch.empty(N, K // 2, dtype=torch.uint8), input_dim=1, output_dim=0,
            packed_dim=1, packed_factor=2, weight_loader=weight_loader))
        for name in ("weight_scale", "weight_offset"):
            layer.register_parameter(name, GroupQuantScaleParameter(
                data=torch.empty(N, K // GROUP, dtype=torch.float16), input_dim=1,
                output_dim=0, weight_loader=weight_loader))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        with torch.no_grad():
            qw, ws, wo = kernels.repack(layer.weight_packed.data, layer.weight_scale.data,
                                        layer.weight_offset.data)
        for name in ("weight_packed", "weight_scale", "weight_offset"):
            delattr(layer, name)
        layer.register_parameter("qw", Parameter(qw, requires_grad=False))
        layer.register_parameter("ws", Parameter(ws, requires_grad=False))
        layer.register_parameter("wo", Parameter(wo, requires_grad=False))
        layer.glimmer_row_parallel = (isinstance(layer, RowParallelLinear)
                                      and getattr(layer, "tp_size", 1) > 1)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        mode = self.qc.mode
        amax = None
        if (mode != MODE_A16 and self.qc.global_amax
                and getattr(layer, "glimmer_row_parallel", False)):
            from vllm.distributed import tensor_model_parallel_all_gather
            # gather on dim 0 (contiguous, matches the op's fake impl under torch.compile;
            # dim=-1 returned a transposed view and tripped the stride guard at boot)
            amax = x2.abs().amax(dim=-1).float().unsqueeze(0)
            amax = tensor_model_parallel_all_gather(amax, dim=0).amax(dim=0)
        out = torch.ops.vllm.glimmer_q4_linear(x2, layer.qw, layer.ws, layer.wo, amax,
                                               mode, self.qc.a8_min_m)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])

    # ParallelLMHead / embedding API compatibility
    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("glimmer_q4: lm_head is not an input embedding")


# --------------------------------------------------------------------------
# input embedding: exact gather + dequant (Meta's formula), no repack
# --------------------------------------------------------------------------


class GlimmerQ4EmbeddingMethod(QuantizeMethodBase):
    def __init__(self, qc: GlimmerQ4Config) -> None:
        self.qc = qc

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        H = input_size_per_partition
        V = sum(output_partition_sizes)
        if H % GROUP:
            raise ValueError(f"glimmer_q4: hidden {H} is not a multiple of {GROUP}")
        _vocab_params(layer, V, H, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("glimmer_q4: embedding layer used as a linear")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        p = layer.weight_packed[input_]
        s = layer.weight_scale[input_].float()
        o = layer.weight_offset[input_].float()
        lead = input_.shape
        H = p.shape[-1] * 2
        q = torch.stack([p & 0x0F, p >> 4], dim=-1).reshape(*lead, H // GROUP, GROUP)
        w = (q.float() + o[..., None]) * s[..., None]
        return w.reshape(*lead, H).to(torch.bfloat16)
