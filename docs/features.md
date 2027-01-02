# What each edition has

HIA is one design, and each engine has a part of it. State of January 2, 2027, read from the code and the guides of the branches.

**yes**: in the branch and usable with its documented settings. **part**: see the note. **no**: not there. **-**: does not apply.
**EZInfer**: in the engine of that name in [EZInfer](https://github.com/firelzrd/EZInfer), not in the branch here. Its engines have the same HIA as the branch they are built on, unless a note says otherwise.

| Part of the design | llama.cpp, NVIDIA | llama.cpp, AMD | QEngine | vLLM | Gufo |
|---|---|---|---|---|---|
| **Reading** | | | | | |
| Short contexts use full attention | yes | yes | yes | yes | yes |
| Generation reads chosen cells exactly, summaries stand in for the rest | yes | yes | yes | yes | yes |
| The same for prompts | yes | yes | yes | yes | yes |
| Start length measured at startup | yes | yes | yes | yes | yes |
| On by default | yes | yes | yes | yes | yes |
| Several conversations with HIA at once | no (1) | no (1) | yes | yes | yes |
| **When VRAM runs short** | | | | | |
| Older cells move to RAM | yes | no | yes | yes | - (2) |
| Cells split into upper and lower 4 bits, moved step by step | yes; by itself in [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/llama.cpp) (11, 14) | no | no (3) | yes (4) | - (13) |
| **When RAM runs short too** | | | | | |
| Lower 4 bits dropped | yes | no | no | yes (4) | - (13) |
| Only summaries kept (pruning) | yes | no | no | yes (5) | yes (12) |
| Moved to an SSD | no | no | no | no | no |
| **Sideload** | | | | | |
| A kept KV cache is loaded from disk, not read again | part (6) | part (6) | part (7) | yes (8) | part (9) |
| **Tested with** | | | | | |
| Models | Qwen2.5-7B and 14B, Nanbeige4.3-3B, Inkling-2-Mini, Qwen4 (10) | Qwen2.5-7B | Inkling-2-Mini | Muse-Glimmer-1.5-30B, INT4, Q8 and Q6_K | Muse-Glimmer-1.5-30B, INT4 |
| Trees of drafts | no | no | no | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/vllm) | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/gufo) |
| Experts of MoE models in RAM and VRAM, swapped if neither holds all | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/llama.cpp) | no | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/qengine) (15) | no | no |
| Copies over the links of all GPUs (bunsui) | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/llama.cpp) | - | no | [EZInfer](https://github.com/firelzrd/EZInfer/tree/engine/vllm) | - |

1. A cache with several sequences uses full attention.
2. Tested on a GPU that shares its memory with the CPU, so there is no other memory to move cells to.
3. The originals in RAM keep their bits. The copies of chosen cells in VRAM have 4 bits, or 16 with `HIATTN_POOL_BITS=16`.
4. Only when memory runs out; until then whole blocks move as they are, with 8 bits. `HIA_RAM_MODE` sets the order of the steps, `HIA_RAM_SHORT=0` turns them off.
5. After that, and with `HIA_RAM_SHORT=0` at once, the conversations used longest ago are dropped, and their text is read again when it is needed.
6. `llama-server` saves and restores a slot with `--slot-save-path`. The index is built again after the restore.
7. QEngine has a prompt cache on disk, `--disk-cache`. It was not checked together with HIA.
8. A request saves the KV cache of its prompt under a name (`kv_save`), and a later one loads it (`kv_load`), also after a restart. Nothing is saved without a name.
   192,000 tokens load in 1.9 s; reading them takes over 80 s (measured).
9. Gufo keeps prompts on disk with `--cache-disk`. The guide of HIA does not describe it.
10. Qwen4 has sparse attention of its own and uses only the part that moves cells to RAM.
11. In `hia-llama` with `HIATTN_PLANES=1`. [EZInfer's llama.cpp](https://github.com/firelzrd/EZInfer/tree/engine/llama.cpp) does it when the KV cache may not fit in VRAM.
12. Only on integrated GPUs, or with `MUSE_GLIMMER_KV_BUDGET`.
13. Gufo keeps the cells with 4 bits from the start, the rounding the model was trained with, so there is no lower half to move or to drop. Pruning is the first step (12).
14. Once split, the cells are read with their upper 4 bits only, also while the lower ones are in RAM. All lower halves are dropped at once when RAM runs short, which does not change replies.
15. On one GPU, for Agnes-3.1-Flash and Qwen4-35B-A3B; measured with Agnes-3.1-Flash. The CPU computes part of the experts that are not in VRAM. It is not used when QEngine keeps experts on disk (its disk tier).
