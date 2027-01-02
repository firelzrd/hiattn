# Agnes-3.1-Flash (agnes): agent notes

Thin model dir. The engine code is the Flash-Next family base `src/models/qfn/`, compiled with `-DQE_Q35` (the Qwen4
branches) and `-DQE_AGNES`. Read `src/models/qfn/AGENTS.md` and `src/models/qwen4/AGENTS.md` first; this file holds only
what differs. Runs on one 24 GB card or two cards.

## Layout

| File | Holds |
|---|---|
| `config.h` | Qwen4-35B-A3B's dims with 48 layers, and the repeated block (`LOOP_L0`, `LOOP_LEN`, `LOOP_N`) |

## What differs from Qwen4

- 48 layers, 40 distinct: layers 16-19, 20-23 and 24-27 carry the same weights (one block applied three times; each
  pass has its own K / V and DeltaNet state). `Worker::find_twins` (`load_weights.cuh`) compares the tensors at load and
  keeps one copy of what is equal, so a fine-tune that changed one pass still loads right. `twin_of(li)`: the layer whose
  expert groups li uses; every budget counts such a group once. `FLASH_TWIN=0`: a copy per layer, same output.
- `flash_pp::kExpertLayers` (`exchange_pp_plan.h`): 40, for the plans made before the load.
- Qwen4's DFlash2 drafter reads other layers here (`dfq::tapl()`, `drafter_dfl.cuh`): Qwen4's layer l > 20 is layer l + 8.
  With Qwen4's own layer numbers it is slower than the MTP head. `FLASH_DFLASH_TAPS=a,b,c,d,e` (test) picks others.
- Reasoning efforts: `AGNES_RULES` (`server/features/think_budget.py`).

## Build

`cmake --build build --target flash_run_agnes qflash_agnes` (not in `all`).

## Checks before a PR

- `tests/test_reasoning_effort.py`, `tests/test_qformats.py` (`agnes_family`, `experts_rtn_files`).
- `FLASH_TWIN=0` and `1` give the same teacher-forced rows (`FLASH_TF`, `FLASH_TF_OUT`).
- A change in `src/models/qfn/` changes all three models: check them all.
