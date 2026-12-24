# SPDX-License-Identifier: Apache-2.0
"""glimmer_q4: exact serving of Meta's fractional_q4 checkpoints in vLLM.

Loaded by vLLM's general-plugin hook (entry point in
glimmer_q4-0.1.dist-info/entry_points.txt) in every vLLM process.
"""

_done = False


def register() -> None:
    global _done
    if _done:
        return
    from . import quant  # noqa: F401  (registers "glimmer_q4" + custom op)
    from . import quant8  # noqa: F401  (registers "glimmer_q8")

    _done = True
