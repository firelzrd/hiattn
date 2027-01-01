# SPDX-License-Identifier: Apache-2.0
"""vLLM quantization method "glimmer_q6": the codes and scales of a Q6_K GGUF,
converted by convert_q8.py. As quant8.py, with the tensors of kernels6.py."""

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

from . import kernels6
from .quant import _QUANT_LINEAR

GROUP = 256
# name, columns of the weight per element, type
PARTS = (("weight_lo", 2, torch.uint8), ("weight_hi", 4, torch.uint8),
         ("weight_scale", 16, torch.int8), ("weight_unit", 256, torch.float16))


def _parts(layer) -> list[torch.Tensor]:
    return [getattr(layer, name) for name, _, _ in PARTS]


def _linear(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    return kernels6.gemm_q6(x, w, n)


def _linear_fake(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], n), dtype=torch.bfloat16)


def _register_op():
    if hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "glimmer_q6_linear"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(op_name="glimmer_q6_linear", op_func=_linear,
                              mutates_args=[], fake_impl=_linear_fake)


_register_op()


@register_quantization_config("glimmer_q6")
class GlimmerQ6Config(QuantizationConfig):
    def __init__(self, group_size: int = GROUP) -> None:
        super().__init__()
        if group_size != GROUP:
            raise ValueError(f"glimmer_q6 supports group_size {GROUP} only")
        self.group_size = group_size

    def __repr__(self) -> str:
        return f"GlimmerQ6Config(group_size={self.group_size})"

    def get_name(self) -> str:
        return "glimmer_q6"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GlimmerQ6Config":
        return cls(group_size=int(config.get("group_size", GROUP)))

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> QuantizeMethodBase | None:
        if "vision" in prefix:
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if isinstance(layer, ParallelLMHead):
            return GlimmerQ6LinearMethod(vocab=True)
        if isinstance(layer, VocabParallelEmbedding):
            return GlimmerQ6EmbeddingMethod()
        if isinstance(layer, LinearBase):
            if _QUANT_LINEAR.search(prefix):
                return GlimmerQ6LinearMethod()
            return UnquantizedLinearMethod()
        return None


def _vocab_params(layer, rows, cols, extra):
    for name, per, dtype in PARTS:
        p = Parameter(torch.empty((rows, cols // per), dtype=dtype), requires_grad=False)
        set_weight_attrs(p, {"output_dim": 0, "input_dim": 1, **extra})
        layer.register_parameter(name, p)


@register_weight_loader_v2_supported_method
class GlimmerQ6LinearMethod(LinearMethodBase):
    def __init__(self, vocab: bool = False) -> None:
        self.vocab = vocab

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        K = input_size_per_partition
        N = sum(output_partition_sizes)
        if K % GROUP:
            raise ValueError(f"glimmer_q6: K shard {K} is not a multiple of {GROUP}")
        if self.vocab:
            _vocab_params(layer, N, K, extra_weight_attrs)
            return
        weight_loader = extra_weight_attrs["weight_loader"]
        for name, per, dtype in PARTS:
            kind = GroupQuantScaleParameter if "scale" in name or "unit" in name else ModelWeightParameter
            layer.register_parameter(name, kind(
                data=torch.empty(N, K // per, dtype=dtype), input_dim=1, output_dim=0,
                weight_loader=weight_loader))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = kernels6.tiles(*(p.data for p in _parts(layer)))
        layer.weight_rows = layer.weight_lo.shape[0]
        for name, _, _ in PARTS:
            delattr(layer, name)
        layer.register_parameter("weight_tiles", Parameter(w, requires_grad=False))

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        out = torch.ops.vllm.glimmer_q6_linear(x2, layer.weight_tiles, layer.weight_rows)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("glimmer_q6: lm_head is not an input embedding")


class GlimmerQ6EmbeddingMethod(QuantizeMethodBase):
    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs) -> None:
        _vocab_params(layer, sum(output_partition_sizes), input_size_per_partition,
                      extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("glimmer_q6: embedding layer used as a linear")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return kernels6.ref_weight(*(p[input_] for p in _parts(layer))).to(torch.bfloat16)
