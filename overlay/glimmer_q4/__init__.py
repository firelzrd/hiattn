# SPDX-License-Identifier: Apache-2.0
"""glimmer_q4: exact serving of Meta's fractional_q4 checkpoints in vLLM.

Loaded by vLLM's general-plugin hook (entry point in
glimmer_q4-0.1.dist-info/entry_points.txt) in every vLLM process.
"""

import os

_done = False


def register() -> None:
    global _done
    if _done:
        return
    from . import quant  # noqa: F401  (registers "glimmer_q4" + custom op)
    from . import quant6  # noqa: F401  (registers "glimmer_q6")
    from . import quant8  # noqa: F401  (registers "glimmer_q8")

    # overlay/hia/hia_ram.py
    if float(os.environ.get("VLLM_HIA_RAM", "0")) > 0:
        from vllm.v1.core import hia_ram

        hia_ram.install()
    # overlay/hia/hia_keep.py
    if os.environ.get("VLLM_HIA_KEEP"):
        from vllm.v1.core import hia_keep

        hia_keep.install()
    _done = True
