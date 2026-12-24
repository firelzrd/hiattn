# SPDX-License-Identifier: Apache-2.0
"""vLLM quantization method "glimmer_q8": the codes and scales of a Q8_0 GGUF,
converted by convert_q8.py. Layer names and loading as in quant.py."""

from typing import Any

import torch
from torch.nn import Parameter

from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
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
from vllm.model_executor.parameter import GroupQuantScaleParameter, ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs

from . import kernels8
from .quant import _QUANT_LINEAR

GROUP = kernels8.GS


def _linear(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return kernels8.gemm_q8(x, q, s)


def _linear_fake(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.bfloat16)


def _register_op():
    if hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "glimmer_q8_linear"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(op_name="glimmer_q8_linear", op_func=_linear,
                              mutates_args=[], fake_impl=_linear_fake)


_register_op()


@register_quantization_config("glimmer_q8")
class GlimmerQ8Config(QuantizationConfig):
    def __init__(self, group_size: int = GROUP) -> None:
        super().__init__()
        if group_size != GROUP:
            raise ValueError(f"glimmer_q8 supports group_size {GROUP} only")
        self.group_size = group_size

    def __repr__(self) -> str:
        return f"GlimmerQ8Config(group_size={self.group_size})"

    def get_name(self) -> str:
        return "glimmer_q8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GlimmerQ8Config":
        return cls(group_size=int(config.get("group_size", GROUP)))

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> QuantizeMethodBase | None:
        if "vision" in prefix:
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if isinstance(layer, ParallelLMHead):
            return GlimmerQ8LinearMethod(vocab=True)
        if isinstance(layer, VocabParallelEmbedding):
            return GlimmerQ8EmbeddingMethod()
        if isinstance(layer, LinearBase):
            if _QUANT_LINEAR.search(prefix):
                return GlimmerQ8LinearMethod()
            return UnquantizedLinearMethod()
        return None


def _vocab_params(layer, rows, cols, extra):
    for name, shape, dtype in (("weight_q", (rows, cols), torch.int8),
                               ("weight_scale", (rows, cols // GROUP), torch.float16)):
        p = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        set_weight_attrs(p, {"output_dim": 0, "input_dim": 1, **extra})
        layer.register_parameter(name, p)


@register_weight_loader_v2_supported_method
class GlimmerQ8LinearMethod(LinearMethodBase):
    def __init__(self, vocab: bool = False) -> None:
        self.vocab = vocab

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        K = input_size_per_partition
        N = sum(output_partition_sizes)
        if K % 64:
            raise ValueError(f"glimmer_q8: K shard {K} is not a multiple of 64")
        if self.vocab:
            _vocab_params(layer, N, K, extra_weight_attrs)
            return
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter("weight_q", ModelWeightParameter(
            data=torch.empty(N, K, dtype=torch.int8), input_dim=1, output_dim=0,
            weight_loader=weight_loader))
        layer.register_parameter("weight_scale", GroupQuantScaleParameter(
            data=torch.empty(N, K // GROUP, dtype=torch.float16), input_dim=1,
            output_dim=0, weight_loader=weight_loader))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        out = torch.ops.vllm.glimmer_q8_linear(x2, layer.weight_q, layer.weight_scale)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("glimmer_q8: lm_head is not an input embedding")


class GlimmerQ8EmbeddingMethod(QuantizeMethodBase):
    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        _vocab_params(layer, sum(output_partition_sizes), input_size_per_partition,
                      extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("glimmer_q8: embedding layer used as a linear")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        q = layer.weight_q[input_]
        s = layer.weight_scale[input_].float()
        w = q.reshape(*input_.shape, -1, GROUP).float() * s[..., None]
        return w.reshape(q.shape).to(torch.bfloat16)
