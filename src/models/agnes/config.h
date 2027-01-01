// Agnes-3.1-Flash model dims (QE_AGNES builds: flash_run_agnes, qflash_agnes; they also define QE_Q35). The same
// architecture and widths as Qwen4-35B-A3B with 48 layers in place of 40: every QE_Q35 branch of src/models/qfn/ holds.
constexpr int H = 2048, HC = 4, RW = HC * H, LAYERS = 48, NE = 256, TOPK = 8, INTER = 512;
constexpr int VOCAB = 248320, NQ = 16, NKV = 2, HD = 256, ROT = 64;
constexpr int LNK = 16, LNV = 32, DK = 128, DV = 128;
// Layers LOOP_L0 .. LOOP_L0 + LOOP_LEN x LOOP_N - 1 are one block of LOOP_LEN layers applied LOOP_N times: the checkpoint
// repeats its weights, the engine keeps one copy of the expert groups (Worker::find_twins). K / V and states are per pass.
constexpr int LOOP_L0 = 16, LOOP_LEN = 4, LOOP_N = 3;
