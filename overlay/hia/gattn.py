# Attention of the few rows of a decode or verify step, split over the whole GPU (kernels in gattn.cu, built as libgattn.so).
import ctypes as C, os, torch
class Args(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ("q", "out", "k", "v", "ks", "vs", "table", "starts", "lens", "part")] + \
               [(n, C.c_longlong) for n in ("kb", "kslot", "khead", "sb", "sslot", "shead", "tstride")] + \
               [(n, C.c_int) for n in ("q_row", "q_head", "o_row", "o_head", "rows", "kv_heads", "segs", "bs", "seqs", "window")] + [("scale", C.c_float)] + \
               [(n, C.c_void_p) for n in ("ctl", "sel", "sel_bias", "q_save")] + [(n, C.c_int) for n in ("slots", "room")]
def load(path):
    L = C.CDLL(path); L.g_part_floats.restype = C.c_longlong; L.g_attention.argtypes = [C.POINTER(Args), C.c_void_p]; L.g_expand.argtypes = [C.POINTER(Args), C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]; return L
def _args(q, k, v, out, ks, vs, table, starts, lens, scale, part, segs, window=0, hia=None):
    return Args(q.data_ptr(), out.data_ptr(), k.data_ptr(), v.data_ptr(), ks.data_ptr(), vs.data_ptr(), table.data_ptr(), starts.data_ptr(), lens.data_ptr(), part.data_ptr(),
             k.stride(0), k.stride(1), k.stride(2), ks.stride(0), ks.stride(1), ks.stride(2), table.stride(0),
             q.stride(0), q.stride(1), out.stride(0), out.stride(1), q.shape[0], k.shape[2], segs, k.shape[1], lens.shape[0], window, scale, *(hia or (None,) * 4 + (0, 0)))
def attention(L, *a, **kw):
    assert L.g_attention(C.byref(_args(*a, **kw)), torch.cuda.current_stream().cuda_stream) == 0
def expand(L, q, k, v, ks, vs, table, ko, vo, lo, n):
    """Cells [lo, lo + n) of the first sequence as bf16 [n, kv heads, 128] in ko and vo."""
    a = _args(q, k, v, q, ks, vs, table, table, table[:1, 0], 1.0, ks, 1)
    assert L.g_expand(C.byref(a), ko.data_ptr(), vo.data_ptr(), lo, n, torch.cuda.current_stream().cuda_stream) == 0

MAX_ROWS = 256
_lib, _part = None, {}
def segments(rows, seqs, device):        # one block of g_partial per SM: more of them slow each other down; at most 2560 row segments (43 MB)
    groups = (rows + 7) // 8 + seqs - 1
    return max(10, min(torch.cuda.get_device_properties(device).multi_processor_count // groups, 2560 // rows))
def usable(impl, rows, max_query_len, causal):
    """INT8 per token and head, 16 query heads per KV head, heads of 128, plain causal or windowed attention."""
    return (rows <= MAX_ROWS and max_query_len <= 16 and causal is True and impl.num_heads == 16 * impl.num_kv_heads and impl.head_size == 128
            and impl.sinks is None and impl.alibi_slopes is None and not impl.logits_soft_cap and impl.chunk_lookback < 0)
def run(q, k, v, out, ks, vs, table, starts, lens, scale, window):
    global _lib
    if _lib is None:
        _lib = load(os.environ["VLLM_GATTN_LIB"])
    n = 2560 * k.shape[2]
    part = _part.get(n)
    if part is None:                     # one scratch for all layers: they run one after the other
        part = _part[n] = torch.empty(_lib.g_part_floats(n, 1, 1), dtype=torch.float32, device=q.device)
    segs = segments(q.shape[0], lens.shape[0], q.device)
    hia = None
    if window:
        segs = min(segs, 10)
    elif k.shape[2] == 1:
        from vllm.v1.attention.ops import hia_gen
        hia = hia_gen.layer(k, v, ks, vs, table, lens, scale)
    attention(_lib, q, k, v, out, ks, vs, table, starts, lens, scale, part, segs, window, hia)

_wide = None
DUMP = os.environ.get("VLLM_GATTN_DUMP")      # "DIR:CELLS": the first pieces of a prompt that see at least CELLS cells, for studies
_dumped = 0
def dump(q, ko, vo, n, scale):
    global _dumped
    d, least = DUMP.rsplit(":", 1)
    if n < int(least) or _dumped >= 13:
        return
    r = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    torch.save(dict(q=q.cpu(), k=ko.cpu(), v=vo.cpu(), scale=scale), f"{d}/r{r}_g{_dumped}.pt")
    _dumped += 1
def prompt_usable(impl, rows, seqs, causal):
    return seqs == 1 and rows > 64 and causal is True and impl.head_size == 128 and impl.sinks is None and impl.alibi_slopes is None and not impl.logits_soft_cap and impl.chunk_lookback < 0
def wide(n, H, device):                  # room for n cells in bf16, in steps of 32k cells; one buffer for all layers
    global _wide
    if _wide is None or _wide.shape[1] < n * H * 128:
        _wide = None; torch.cuda.empty_cache()      # or every size it had stays reserved
        _wide = torch.empty(2, (n + 32767) // 32768 * 32768 * H * 128, dtype=torch.bfloat16, device=device)
    return (_wide[i, : n * H * 128].view(n, H, 128) for i in (0, 1))
def cells(L, n, seq=0):                  # the first n keys and values of a sequence, a layer of hia_gen
    ko, vo = wide(n, 1, L.k.device); expand(_lib, L.k, L.k, L.v, L.ks, L.vs, L.table[seq:], ko, vo, 0, n); return ko[:, 0], vo[:, 0]
def prompt(q, k, v, out, ks, vs, table, starts, cells, scale, window):
    """A piece of one prompt: the keys and values it sees are expanded to bf16 and read by FlashAttention."""
    global _lib
    from vllm.v1.attention.ops import hia
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    if _lib is None:
        _lib = load(os.environ["VLLM_GATTN_LIB"])
    T, H = q.shape[0], k.shape[2]
    lo = max(0, cells - T + 1 - window) if window else 0
    n = cells - lo
    ko, vo = wide(n, H, q.device)
    expand(_lib, q, k, v, ks, vs, table, ko, vo, lo, n)
    if DUMP and not window and T >= 2048:
        dump(q, ko, vo, n, scale)
    if hia.usable(n, T, window, H):
        return hia.prompt(q, ko[:, 0], vo[:, 0], out, table[0], ks[:, :, 0], n, scale, k.data_ptr(), flash_attn_varlen_func)
    flash_attn_varlen_func(q=q, k=ko, v=vo, out=out, cu_seqlens_q=starts, max_seqlen_q=T, cu_seqlens_k=torch.tensor([0, n], dtype=torch.int32).to(q.device, non_blocking=True),
                           max_seqlen_k=n, softmax_scale=scale, causal=True, window_size=[window - 1, 0] if window else [-1, -1], softcap=0.0, fa_version=2)
