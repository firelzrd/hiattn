# SPDX-License-Identifier: Apache-2.0
"""CPU config-level checks with the real vLLM code and the converted dirs:
ModelConfig (arch -> overlay class, quantization glimmer_q4 via plugin,
max_model_len 262144, sliding window, sampling defaults), the drafter's
SpeculativeConfig, the chat template (tools + reasoning_effort) and the
muse tool/reasoning parsers."""
import json
import os
import traceback

from vllm.plugins import load_general_plugins

load_general_plugins()
ok = True


def step(name, fn):
    global ok
    try:
        r = fn()
        print(f"OK  {name}: {r}")
        return r
    except Exception as e:  # noqa
        ok = False
        print(f"BAD {name}: {e!r}")
        traceback.print_exc(limit=3)


from vllm.config import ModelConfig, ParallelConfig  # noqa: E402

mc = step("ModelConfig target", lambda: ModelConfig(
    model="/models/model", max_model_len=262144, served_model_name="muse-glimmer-1.5-30b",
    limit_mm_per_prompt={"image": 4, "video": 0}, generation_config="auto"))
if mc is not None:
    step("quantization", lambda: mc.quantization)
    step("architectures/class", lambda: (mc.architectures, mc._model_info.architecture
                                          if hasattr(mc, "_model_info") else None))
    step("dtype / max_model_len", lambda: (mc.dtype, mc.max_model_len))
    step("multimodal", lambda: mc.is_multimodal_model)
    step("sampling defaults", lambda: mc.get_diff_sampling_param())
    step("sliding window / layer types", lambda: (
        getattr(mc.hf_text_config, "sliding_window", None),
        sum(1 for t in getattr(mc.hf_text_config, "layer_types", []) if "sliding" in t),
        sum(1 for t in getattr(mc.hf_text_config, "layer_types", []) if "sliding" not in t)))

    from vllm.config import SpeculativeConfig  # noqa: E402
    sc = step("SpeculativeConfig dflash drafter", lambda: SpeculativeConfig(
        method="dflash", model="/models/assistant", num_speculative_tokens=15,
        target_model_config=mc, target_parallel_config=ParallelConfig(tensor_parallel_size=2)))
    if sc is not None:
        step("drafter arch / quant", lambda: (sc.draft_model_config.architectures,
                                              sc.draft_model_config.quantization))

from transformers import AutoTokenizer  # noqa: E402

tok = step("tokenizer", lambda: AutoTokenizer.from_pretrained("/models/model"))
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "w",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
if tok is not None:
    s = step("template tools + reasoning_effort=low", lambda: (lambda t: (
        "Reasoning strength: 8." in t, "get_weather" in t, len(t)))(tok.apply_chat_template(
            [{"role": "user", "content": "hi"}], tools=[WEATHER], add_generation_prompt=True,
            tokenize=False, reasoning_effort="low")))
    from vllm.reasoning import ReasoningParserManager  # noqa: E402
    from vllm.tool_parsers import ToolParserManager  # noqa: E402
    step("reasoning parser muse", lambda: type(ReasoningParserManager.get_reasoning_parser("muse")(tok)).__name__)
    step("tool parser muse", lambda: type(ToolParserManager.get_tool_parser("muse")(tok)).__name__)
print("ALL_OK" if ok else "SOME_FAILED")
