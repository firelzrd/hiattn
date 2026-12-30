# What each edition has

HIA is one design, and each engine has a part of it. State of December 31, 2026, read from the code and the guides of the branches.

**yes**: in the branch and usable with its documented settings. **part**: see the note. **no**: not there. **-**: does not apply.
The `-plus` branches have the same HIA as the branch they are built on, unless a note says otherwise.

| Part of the design | llama.cpp, NVIDIA | llama.cpp, AMD | QEngine | vLLM | Gufo |
|---|---|---|---|---|---|
| **Reading** | | | | | |
| Short contexts use full attention | yes | yes | yes | yes | yes |
| Generation reads chosen cells exactly, summaries stand in for the rest | yes | yes | yes | yes | yes |
| The same for prompts | yes | yes | yes | yes | yes |
| Start length measured at startup | yes | yes | yes | `hia-vllm-plus` (1) | no (1) |
| Several conversations with HIA at once | no (2) | no (2) | yes | yes | yes |
| **When VRAM runs short** | | | | | |
| Older cells move to RAM | yes | no | yes | yes | - (3) |
| Cells split into upper and lower 4 bits, moved step by step | yes | no | no (4) | no (5) | no |
| **When RAM runs short too** | | | | | |
| Lower 4 bits dropped | yes | no | no | no (6) | no |
| Only summaries kept (pruning) | yes | no | no | no (6) | no |
| Moved to an SSD | no | no | no | no | no |
| **Sideload** | | | | | |
| A kept KV cache is loaded from disk, not read again | part (7) | part (7) | part (8) | `hia-vllm-plus` (9) | part (10) |
| **Tested with** | | | | | |
| Models | Qwen2.5-7B and 14B, Nanbeige4.3-3B, Inkling-2-Mini, Qwen4 (11) | Qwen2.5-7B | Inkling-2-Mini | Muse-Glimmer-1.5-30B, INT4 and Q8, and Q6_K in `hia-vllm-plus` | Muse-Glimmer-1.5-30B, INT4 |
| Trees of drafts | no | no | no | `hia-vllm-plus` | `hia-gufo-plus` |

1. Elsewhere, in `hia-vllm` and in Gufo, fixed lengths, measured on the machine of the author. They can be changed with settings.
2. A cache with several sequences uses full attention.
3. Tested on a GPU that shares its memory with the CPU, so there is no other memory to move cells to.
4. The originals in RAM keep their bits. The copies of chosen cells in VRAM have 4 bits, or 16 with `HIATTN_POOL_BITS=16`.
5. Whole blocks move as they are, with 8 bits, so nothing is lost.
6. Blocks used longest ago are dropped, and their text is read again when it is needed.
7. `llama-server` saves and restores a slot with `--slot-save-path`. The index is built again after the restore.
8. QEngine has a prompt cache on disk, `--disk-cache`. It was not checked together with HIA.
9. A request saves the KV cache of its prompt under a name (`kv_save`), and a later one loads it (`kv_load`), also after a restart. Nothing is saved without a name.
   192,000 tokens load in 1.9 s; reading them takes over 80 s (measured). `hia-vllm` works with vLLM's `OffloadingConnector` (tier `fs`), without a setting in `start.sh`.
10. Gufo keeps prompts on disk with `--cache-disk`. The guide of HIA does not describe it.
11. Qwen4 has sparse attention of its own and uses only the part that moves cells to RAM.
