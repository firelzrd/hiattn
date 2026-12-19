#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming, low-RAM converter: Meta Muse Glimmer 1.5 INT4 (fractional_q4)
-> vLLM "glimmer_q4" layout. Exact by construction:

  language model + lm_head + embeddings (418 modules) and the DFlash-2
  assistant (36 modules): Meta's shard files are HARD-LINKED unchanged
  (same bytes, zero extra disk). vLLM's glimmer_q4 method reads them as is.

  vision encoder (PTQ int4_affine gs32 + int8_symmetric gs32): dequantized
  once to bf16 with Meta's own formulas (packed_quant_config.json), written
  to one new shard. The vision tower then runs as plain bf16 in vLLM.

  config.json: quantization_config -> {"quant_method": "glimmer_q4", ...}.

One tensor in RAM at a time (vision tensors are small); output shard is
written with a two-pass streaming safetensors writer.

Usage (inside the vLLM image, CPU only):
  python3 convert.py --src /models/INT4 --dst /models/VLLM-glimmerq4 --activation a8
  python3 convert.py --assistant --src /models/INT4-assistant --dst /models/VLLM-glimmerq4-assistant --activation a16
  python3 convert.py ... --validate-only
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import torch
from safetensors import safe_open

DTYPE_STR = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32",
             torch.int8: "I8", torch.uint8: "U8", torch.int32: "I32", torch.int64: "I64"}
STR_DTYPE = {v: k for k, v in DTYPE_STR.items()}

SMALL_FILES_SKIP = {"model.safetensors.index.json", "config.json"}


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


# ---------------------------------------------------------------- formulas
# Verbatim from packed_quant_config.json (Meta).

def deq_fractional_q4(p, s, o):
    N, Kh = p.shape
    K = Kh * 2
    q = torch.stack([p & 0x0F, p >> 4], -1).reshape(N, K)
    return ((q.float().view(N, K // 256, 256) + o.float()[..., None])
            * s.float()[..., None]).view(N, K).to(torch.bfloat16)


def deq_int4_affine(p, s, m):
    N, Kh = p.shape
    K = Kh * 2
    q = torch.stack([p & 0x0F, p >> 4], -1).reshape(N, K)
    return (q.float().view(N, K // 32, 32) * s.float()[..., None]
            + m.float()[..., None]).view(N, K).to(torch.bfloat16)


def deq_int8_sym(w, s):
    N, K = w.shape
    return (w.float().view(N, K // 32, 32) * s.float()[..., None]).view(N, K).to(torch.bfloat16)


# ------------------------------------------------------ streaming writer

class StreamingSafetensorsWriter:
    """Two-pass writer: declare all tensors (name, dtype, shape), then write
    their bytes in the same order. Never holds more than one tensor."""

    def __init__(self, path):
        self.path = path
        self.specs = []  # (name, dtype, shape, nbytes)

    def declare(self, name, dtype, shape):
        n = 1
        for d in shape:
            n *= d
        self.specs.append((name, dtype, list(shape), n * torch.empty((), dtype=dtype).element_size()))

    def open(self):
        header = {"__metadata__": {"format": "pt", "producer": "glimmer-vllm-3090/convert.py"}}
        off = 0
        for name, dtype, shape, nb in self.specs:
            header[name] = {"dtype": DTYPE_STR[dtype], "shape": shape, "data_offsets": [off, off + nb]}
            off += nb
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        self.f = open(self.path + ".tmp", "wb")
        self.f.write(struct.pack("<Q", len(hb)))
        self.f.write(hb)
        self.i = 0
        self.total = off

    def write(self, name, t):
        sname, dtype, shape, nb = self.specs[self.i]
        assert name == sname and t.dtype == dtype and list(t.shape) == shape, (name, sname)
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        assert len(b) == nb
        self.f.write(b)
        self.i += 1

    def close(self):
        assert self.i == len(self.specs)
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        os.replace(self.path + ".tmp", self.path)


# ------------------------------------------------------------- planning

def vision_plan(names):
    """Return output plan for vision tensors in the shard:
    list of (out_name, kind, source_names)."""
    names = set(names)
    plan, used = [], set()
    for n in sorted(names):
        if not n.startswith("model.vision_tower."):
            continue
        if n.endswith(".weight_packed") and n[:-len("_packed")] + "_min" in names:
            base = n[:-len(".weight_packed")]
            src = [n, base + ".weight_scale", base + ".weight_min"]
            plan.append((base + ".weight", "int4_affine", src))
            used.update(src)
    for n in sorted(names):
        if n.startswith("model.vision_tower.") and n.endswith(".weight") and n not in used:
            base = n[:-len(".weight")]
            if base + ".weight_scale" in names and base + ".weight_min" not in names \
                    and base + ".weight_packed" not in names:
                src = [n, base + ".weight_scale"]
                plan.append((base + ".weight", "int8_sym", src))
                used.update(src)
    return plan, used


def convert_target(src, dst, activation):
    os.makedirs(dst, exist_ok=True)
    idx = json.load(open(f"{src}/model.safetensors.index.json"))
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    new_wm = {}
    vision_shard_out = "model-vision-bf16.safetensors"
    report = {"hardlinked": [], "vision_out": None}
    for sh in shards:
        names = [k for k, v in wm.items() if v == sh]
        if any(k.startswith("model.vision_tower.") for k in names):
            # rewrite this shard: vision quantized tensors -> bf16, rest copied
            plan, used = vision_plan(names)
            w = StreamingSafetensorsWriter(f"{dst}/{vision_shard_out}")
            with safe_open(f"{src}/{sh}", "pt") as f:
                order = []
                for out_name, kind, srcs in plan:
                    shp = f.get_slice(srcs[0]).get_shape()
                    if kind == "int4_affine":
                        shp = [shp[0], shp[1] * 2]
                    order.append((out_name, kind, srcs, shp, torch.bfloat16))
                for n in sorted(names):
                    if n in used:
                        continue
                    sl = f.get_slice(n)
                    order.append((n, "copy", [n], sl.get_shape(), STR_DTYPE[sl.get_dtype()]))
                for out_name, kind, srcs, shp, dt in order:
                    w.declare(out_name, dt, shp)
                    new_wm[out_name] = vision_shard_out
                w.open()
                t0 = time.time()
                for i, (out_name, kind, srcs, shp, dt) in enumerate(order):
                    if kind == "int4_affine":
                        t = deq_int4_affine(f.get_tensor(srcs[0]), f.get_tensor(srcs[1]),
                                            f.get_tensor(srcs[2]))
                    elif kind == "int8_sym":
                        t = deq_int8_sym(f.get_tensor(srcs[0]), f.get_tensor(srcs[1]))
                    else:
                        t = f.get_tensor(srcs[0])
                    w.write(out_name, t)
                    del t
                w.close()
            report["vision_out"] = {"file": vision_shard_out,
                                    "int4_affine": sum(1 for o in order if o[1] == "int4_affine"),
                                    "int8_sym": sum(1 for o in order if o[1] == "int8_sym"),
                                    "copied": sum(1 for o in order if o[1] == "copy"),
                                    "bytes": w.total, "seconds": round(time.time() - t0, 1)}
        else:
            link(f"{src}/{sh}", f"{dst}/{sh}")
            report["hardlinked"].append(sh)
            for k in names:
                new_wm[k] = sh
    total = sum(os.path.getsize(f"{dst}/{s}") - header_len(f"{dst}/{s}") for s in set(new_wm.values()))
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_wm.items()))},
              open(f"{dst}/model.safetensors.index.json", "w"), indent=2)
    write_config(src, dst, activation)
    copy_small(src, dst)
    return report


def convert_assistant(src, dst, activation):
    os.makedirs(dst, exist_ok=True)
    report = {"hardlinked": []}
    for fn in os.listdir(src):
        if fn.endswith(".safetensors"):
            link(f"{src}/{fn}", f"{dst}/{fn}")
            report["hardlinked"].append(fn)
    if os.path.exists(f"{src}/model.safetensors.index.json"):
        shutil.copy2(f"{src}/model.safetensors.index.json", f"{dst}/model.safetensors.index.json")
    write_config(src, dst, activation)
    copy_small(src, dst)
    return report


def header_len(path):
    with open(path, "rb") as f:
        return 8 + struct.unpack("<Q", f.read(8))[0]


def link(a, b):
    if os.path.exists(b):
        if os.stat(a).st_ino == os.stat(b).st_ino:
            return
        os.unlink(b)
    os.link(a, b)


def write_config(src, dst, activation):
    cfg = json.load(open(f"{src}/config.json"))
    old = cfg.get("quantization_config", {})
    cfg["quantization_config"] = {
        "quant_method": "glimmer_q4",
        "group_size": 256,
        "activation": activation,
        "source_quant_method": old.get("quant_method"),
        "note": "Meta fractional_q4 shards used unchanged (hard links); vision dequantized "
                "to bf16 with Meta's formulas. See glimmer-vllm-3090/README.md.",
    }
    json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)


def copy_small(src, dst):
    for fn in os.listdir(src):
        if fn.endswith(".safetensors") or fn in SMALL_FILES_SKIP:
            continue
        p = f"{src}/{fn}"
        if os.path.isfile(p):
            shutil.copy2(p, f"{dst}/{fn}")


# ------------------------------------------------------------- validation

def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def validate(src, dst, is_assistant):
    sys.path.insert(0, "/overlay")
    from glimmer_q4 import kernels as K

    def wmap(d):
        p = f"{d}/model.safetensors.index.json"
        return json.load(open(p))["weight_map"] if os.path.exists(p) else None

    swm, dwm = wmap(src), wmap(dst)

    def fileof(wm, name):
        return wm[name] if wm else "model.safetensors"

    res = {"lm_modules": 0, "lm_max_abs_diff": 0.0, "lm_bytes_identical": True,
           "repack_roundtrip_ok": True, "vision_modules": 0, "vision_max_abs_diff": 0.0,
           "vision_bit_identical": True, "unquantized_identical": True, "by_type": {}}
    names = list(swm.keys()) if swm else None
    if names is None:
        with safe_open(f"{src}/model.safetensors", "pt") as f:
            names = list(f.keys())
    mods = sorted({n[:-len(".weight_packed")] for n in names
                   if n.endswith(".weight_packed") and not n.startswith("model.vision_tower.")})
    handles = {}

    def h(d, fn):
        key = (d, fn)
        if key not in handles:
            handles[key] = safe_open(f"{d}/{fn}", "pt")
        return handles[key]

    sufs = (".weight_packed", ".weight_scale", ".weight_offset")

    def rows(d, wm, name, a, b):
        return h(d, fileof(wm, name)).get_slice(name)[a:b]

    for m in mods:
        N = h(src, fileof(swm, m + ".weight_packed")).get_slice(m + ".weight_packed").get_shape()[0]
        sel = sorted({(0, min(N, 256)), (max(0, N // 2 - 128), min(N, N // 2 + 128)),
                      (max(0, N - 256), N)})
        typ = m.split(".")[-1]
        for a, b in sel:
            ps, ss, os_ = (rows(src, swm, m + s, a, b) for s in sufs)
            pd, sd, od = (rows(dst, dwm, m + s, a, b) for s in sufs)
            same = torch.equal(ps, pd) and torch.equal(ss, sd) and torch.equal(os_, od)
            res["lm_bytes_identical"] &= same
            # what vLLM will run: the runtime repack, read back
            qw, ws, wo = K.repack(pd, sd, od)
            p2, s2, o2 = K.unrepack(qw, ws, wo)
            rt = torch.equal(p2, ps) and torch.equal(s2, ss) and torch.equal(o2, os_)
            res["repack_roundtrip_ok"] &= rt
            wr = deq_fractional_q4(ps, ss, os_)
            wc = deq_fractional_q4(p2, s2, o2)
            d = (wr.float() - wc.float()).abs().max().item()
            res["lm_max_abs_diff"] = max(res["lm_max_abs_diff"], d)
            bt = res["by_type"].setdefault(typ, {"modules": 0, "max_abs_diff": 0.0})
            bt["max_abs_diff"] = max(bt["max_abs_diff"], d)
        res["by_type"][typ]["modules"] += 1
        res["lm_modules"] += 1

    if not is_assistant:
        plan, used = vision_plan(names)
        vfile = "model-vision-bf16.safetensors"
        fd = h(dst, vfile)
        for out_name, kind, srcs in plan:
            fs = h(src, fileof(swm, srcs[0]))
            if kind == "int4_affine":
                ref = deq_int4_affine(*(fs.get_tensor(s) for s in srcs))
            else:
                ref = deq_int8_sym(*(fs.get_tensor(s) for s in srcs))
            got = fd.get_tensor(out_name)
            d = (ref.float() - got.float()).abs().max().item()
            res["vision_max_abs_diff"] = max(res["vision_max_abs_diff"], d)
            res["vision_bit_identical"] &= torch.equal(ref.view(torch.int16), got.view(torch.int16))
            res["vision_modules"] += 1
        # every other vision-shard tensor copied unchanged
        for n in names:
            if n.startswith(("model.vision", "model.vision_adapter", "model.vision_projection")) \
                    and n not in used:
                a = h(src, fileof(swm, n)).get_tensor(n)
                b = fd.get_tensor(n)
                res["unquantized_identical"] &= (a.dtype == b.dtype and torch.equal(a, b))
        # every LM tensor name present in the new index, pointing at a hard link
        for n in names:
            if not n.startswith("model.vision") and dwm.get(n) != swm.get(n):
                res["unquantized_identical"] = False
        res["inodes_shared"] = all(
            os.stat(f"{src}/{s}").st_ino == os.stat(f"{dst}/{s}").st_ino
            for s in set(swm.values()) if os.path.exists(f"{dst}/{s}"))
    res["peak_rss_mb"] = rss_mb()
    res["ok"] = (res["lm_bytes_identical"] and res["repack_roundtrip_ok"]
                 and res["lm_max_abs_diff"] == 0.0 and res["vision_max_abs_diff"] == 0.0
                 and res["vision_bit_identical"] and res["unquantized_identical"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--activation", default="a8", choices=["a8", "a16", "auto"])
    ap.add_argument("--assistant", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()
    out = {}
    t0 = time.time()
    if not a.validate_only:
        out["convert"] = (convert_assistant if a.assistant else convert_target)(a.src, a.dst, a.activation)
        out["convert_seconds"] = round(time.time() - t0, 1)
    out["validate"] = validate(a.src, a.dst, a.assistant)
    out["total_seconds"] = round(time.time() - t0, 1)
    out["peak_rss_mb"] = rss_mb()
    if not a.validate_only:
        json.dump(out, open(f"{a.dst}/CONVERT_REPORT.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["validate"]["ok"] else 1)


if __name__ == "__main__":
    main()
