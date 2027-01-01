#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B: turn a Q8_0 or Q6_K GGUF into a checkpoint for the vLLM methods "glimmer_q8" and "glimmer_q6".

The codes and scales are copied, never quantized again:
  Q8_0: weight_q int8 [N, K], weight_scale fp16 [N, K/32], W = q * scale
  Q6_K: weight_lo, weight_hi, weight_scale, weight_unit as in overlay/glimmer_q4/kernels6.py
Q/K rows go back to the order of the Hugging Face weights, layer norms lose the 1 that GGUF adds.
Vision tower, tokenizer and configs come from the converted INT4 checkpoint (hard links where possible).

  python3 convert_q8.py GGUF INT4_DIR OUT_DIR          write and check
  python3 convert_q8.py GGUF INT4_DIR --check          only compare the weights with INT4
"""
import json, os, re, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from gguf import GGUFReader
from safetensors import safe_open
from safetensors.torch import save_file

P = 'model.language_model.'
MAP = {'attn_gate': 'self_attn.gate_proj', 'attn_k': 'self_attn.k_proj', 'attn_q': 'self_attn.q_proj', 'attn_v': 'self_attn.v_proj',
       'attn_output': 'self_attn.o_proj', 'ffn_down': 'mlp.down_proj', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj',
       'attn_norm': 'input_layernorm', 'post_attention_norm': 'post_attention_layernorm',
       'ffn_norm': 'pre_feedforward_layernorm', 'post_ffw_norm': 'post_feedforward_layernorm'}
HD = 128  # head size

def norm(t):
    a = torch.from_numpy(np.asarray(t.data).reshape(-1).copy())
    return a if t.name == 'output_norm.weight' else a - 1

def name(n):
    n = n.removesuffix('.weight')
    if n == 'output': return 'lm_head'
    if n == 'token_embd': return P + 'embed_tokens'
    if n == 'output_norm': return P + 'norm'
    _, i, k = n.split('.')
    return f'{P}layers.{i}.{MAP[k]}' if k in MAP else None

def rows(t, per, size):  # [N, blocks, bytes of a block], rows of Q and K in the order of Hugging Face
    K, N = int(t.shape[0]), int(t.shape[1])
    b = np.asarray(t.data).reshape(N, K // per, size)
    if t.name.endswith(('attn_q.weight', 'attn_k.weight')):  # rows 0, 64, 1, 65, ... of each head
        b = b.reshape(N // HD, HD // 2, 2, K // per, size).transpose(0, 2, 1, 3, 4).reshape(N, K // per, size)
    return b, N, K

def q8(t):
    b, N, K = rows(t, 32, 34)
    return {'weight_q': b[..., 2:].reshape(N, K).view(np.int8), 'weight_scale': b[..., :2].copy().view(np.float16).reshape(N, K // 32)}

def codes6(b):  # of blocks of 210 bytes: 128 with the low 4 bits, 64 with the high 2 bits, 16 scales, one fp16
    lo = b[..., :128].reshape(*b.shape[:-1], 2, 2, 32); hi = b[..., 128:192].reshape(*b.shape[:-1], 2, 1, 32)
    lo = np.concatenate([lo & 15, lo >> 4], -2)
    return (lo | (hi >> np.array([0, 2, 4, 6], np.uint8)[:, None] & 3) << 4).reshape(*b.shape[:-1], 256)

def q6(t):
    b, N, K = rows(t, 256, 210); q = codes6(b).reshape(N, K); l = q & 15; h = q >> 4
    return {'weight_lo': l[:, ::2] | l[:, 1::2] << 4, 'weight_hi': h[:, ::4] | h[:, 1::4] << 2 | h[:, 2::4] << 4 | h[:, 3::4] << 6,
            'weight_scale': b[..., 192:208].reshape(N, K // 16).view(np.int8), 'weight_unit': b[..., 208:].copy().view(np.float16).reshape(N, K // 256)}

def values(d, r):  # rows r of the weight in fp32
    d = {k: v[r] for k, v in d.items()}; f = lambda k, n: np.repeat(d[k].astype(np.float32), n, 1)
    if 'weight_q' in d: return d['weight_q'].astype(np.float32) * f('weight_scale', 32)
    q = np.stack([d['weight_lo'] & 15, d['weight_lo'] >> 4], -1).reshape(len(r), -1)
    h = np.stack([d['weight_hi'] >> i & 3 for i in (0, 2, 4, 6)], -1).reshape(len(r), -1)
    return ((q | h << 4).astype(np.float32) - 32) * f('weight_scale', 16) * f('weight_unit', 256)

READ = {'Q8_0': q8, 'Q6_K': q6}

def main():
    src, i4 = sys.argv[1:3]; out = None if sys.argv[3] == '--check' else sys.argv[3]
    T = GGUFReader(src).tensors; idx = json.load(open(f'{i4}/model.safetensors.index.json'))['weight_map']
    kinds = {t.tensor_type.name for t in T if t.tensor_type.name != 'F32' and name(t.name)}; assert len(kinds) == 1 and kinds <= set(READ), f'weights of {kinds}'; kind = kinds.pop()
    files = {f: safe_open(f'{i4}/{f}', 'pt') for f in set(idx.values())}
    get = lambda n: files[idx[n]].get_tensor(n)
    def compare(t):
        n = name(t.name)
        if n is None: return t.name, 'no counterpart', float(np.abs(np.asarray(t.data) - 1).max())
        if t.tensor_type.name == 'F32':
            a, b = norm(t), get(n + '.weight').float(); return n, 'norm', float((a - b).abs().max())
        r = np.linspace(0, int(t.shape[1]) - 1, 48).astype(int); w = torch.from_numpy(values(READ[t.tensor_type.name](t), r))
        p, sc, o = (get(f'{n}.weight_{x}')[r] for x in ('packed', 'scale', 'offset'))
        c = torch.stack([p & 15, p >> 4], -1).reshape(len(r), -1, 256).float()
        v = ((c + o.float()[..., None]) * sc.float()[..., None]).reshape(len(r), -1)
        return n, 'corr', float(torch.nn.functional.cosine_similarity(w, v, dim=1).min())
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(compare, T))
    co = [r for r in R if r[1] == 'corr']; no = [r for r in R if r[1] == 'norm']
    print(f'{len(co)} matrices, lowest row cosine with INT4 {min(co, key=lambda r: r[2])}; median {np.median([r[2] for r in co]):.4f}')
    print(f'{len(no)} norms, largest difference {max(no, key=lambda r: r[2])}')
    print('without counterpart:', {r[0].split(".")[-2] for r in R if r[1] == 'no counterpart'}, 'max |x-1|', max([r[2] for r in R if r[1] == 'no counterpart'], default=None), f'{time.time() - t0:.0f} s')
    have = {r[0] for r in co + no}; want = {re.sub(r'\.weight(_\w+)?$', '', k) for k in idx if 'vision' not in k and (k.startswith(P) or k.startswith('lm_head'))}
    print('names missing in GGUF:', sorted(want - have)[:5], 'extra:', sorted(have - want)[:5]); assert want == have
    assert min(r[2] for r in co) > 0.8 and max(r[2] for r in no) < 0.1, 'the weights do not match the INT4 checkpoint'
    if out is None: return
    os.makedirs(out, exist_ok=False); wm = {k: f for k, f in idx.items() if re.sub(r'\.weight(_\w+)?$', '', k) not in have}
    keep = set(wm.values()); part, size, shards = {}, 0, []
    for f in os.listdir(i4):
        if f in keep: os.link(f'{i4}/{f}', f'{out}/{f}')
        elif not f.endswith('.safetensors') and f not in ('model.safetensors.index.json', 'config.json', 'CONVERT_REPORT.json', 'packed_quant_config.json', 'qat_quantization_spec.json', 'README.md'): shutil.copy(f'{i4}/{f}', out)
    def flush():
        nonlocal part, size
        f = f'model-{kind[:2].lower()}-{len(shards) + 1:05d}.safetensors'; save_file(part, f'{out}/{f}', metadata={'format': 'pt'})
        for k in part: wm[k] = f
        shards.append(f); part, size = {}, 0
    for t in T:
        n = name(t.name)
        if n is None: continue
        if t.tensor_type.name == 'F32': d = {n + '.weight': norm(t).to(get(n + '.weight').dtype)}
        else: d = {f'{n}.{k}': torch.from_numpy(v.copy()) for k, v in READ[kind](t).items()}
        part.update(d); size += sum(x.nbytes for x in d.values())
        if size > 5e9: flush()
    flush(); c = json.load(open(f'{i4}/config.json'))
    def fix(o):
        if isinstance(o, dict):
            if o.get('quant_method') == 'glimmer_q4': o.clear(); o.update(quant_method='glimmer_' + kind[:2].lower(), group_size={'Q8_0': 32, 'Q6_K': 256}[kind], note=f'codes and scales of a {kind} GGUF, unchanged; vision tower of the INT4 checkpoint in bf16')
            else: [fix(v) for v in o.values()]
    fix(c); json.dump(c, open(f'{out}/config.json', 'w'), indent=2)
    json.dump({'metadata': {}, 'weight_map': wm}, open(f'{out}/model.safetensors.index.json', 'w'))
    print('written', len(shards), 'shards,', f'{time.time() - t0:.0f} s')
main()
