# Runs in place of `vllm serve` (the entry point of the container): a MIN given as "auto" in VLLM_HIA_TG or VLLM_HIA_PP_MIN is measured
# first, on the first GPU, in a process of its own; then vllm serve starts with the numbers, so that the scheduler and all workers have
# the same. One layer of random cells is timed at two lengths with full attention and with HIA. Both are taken as lines in the length;
# HIA is used from where they cross. The result is kept in CACHE for this GPU, these kernels and these settings.
import hashlib, json, os, subprocess, sys, time
CACHE = os.environ.get("VLLM_HIA_CALIBRATION", "/root/.cache/hia-calibration.json")      # "": measure at every start
FALLBACK = {"tg": 61440, "pp": 57344}                     # if it cannot be measured
STEP, TOP = 1024, 1 << 20
CALM = 1.15                                               # a measurement is kept if the middle run took at most so many times as long as the fastest
def cross(n0, n1, full, hia, least):
    """The length from which HIA is faster, from the times of both at the lengths n0 and n1; 0: never (up to TOP)."""
    f, h = (full[1] - full[0]) / (n1 - n0), (hia[1] - hia[0]) / (n1 - n0); gain = f - h; behind = hia[0] - full[0]      # at n0
    if gain <= 0: return least if behind <= 0 and hia[1] <= full[1] else 0
    n = max(n0 + behind / gain, least); n = int(-(-n // STEP) * STEP)
    return n if n <= TOP else 0
def measure():
    import torch
    from vllm.v1.attention.ops import gattn, hia, hia_gen
    from vllm.vllm_flash_attn import flash_attn_varlen_func as flash
    torch.set_grad_enabled(False); torch.manual_seed(0); d = torch.device("cuda:0"); bs, N, T, scale = 448, 512, 8192, 128 ** -0.5
    # N blocks laid out as in vLLM; a longer text goes through them again and again, which costs the same to read
    room = torch.randint(-127, 128, (N * 131072,), dtype=torch.int8, device=d); raw = room.as_strided((N, bs, 2, 132), (131072, 264, 132, 1)); f = room.view(torch.float32).as_strided((N, bs, 2, 33), (32768, 66, 33, 1))
    f[..., 32] = 0.01 + 0.001 * torch.rand(N, bs, 2, device=d); k, v, ks, vs = raw[:, :, :1], raw[:, :, 1:], f[:, :, :1, 32], f[:, :, 1:, 32]
    at = dict(tg=(65536, 196608), pp=(65536 + T, 196608)); top = max(n for x in at.values() for n in x)
    table = (torch.arange(top // bs + 2, device=d) % N).int()[None]; q = torch.randn(T, 16, 128, device=d).to(torch.bfloat16)
    calm = []
    def clock(run, before=lambda: None, times=9):         # other programs only make it slower: the fastest run counts. calm: how much slower the middle one was
        t = []
        for _ in range(times + 1): before(); torch.cuda.synchronize(); a = time.perf_counter(); run(); torch.cuda.synchronize(); t.append(time.perf_counter() - a)
        t = sorted(t[1:]); calm.append(t[times // 2] / t[0]); return t[0] * 1000
    out, r = torch.zeros_like(q), {"tg": ([], []), "pp": ([], [])}
    hia_gen.reset(d, 1, top + 4096); hia_gen.layer(k, v, ks, vs, table, None, scale); L = next(iter(hia_gen._layers.values())); starts = torch.tensor([0, 16], dtype=torch.int32, device=d); L.q.copy_(q[: 16 * hia_gen.SLOTS].view(hia_gen.SLOTS, 16, 16, 128))
    for n in at["tg"]:                                    # a step of 16 rows; the choice serves EVERY steps
        lens = torch.tensor([n], dtype=torch.int32, device=d); step = lambda: gattn.run(q[:16], k, v, out[:16], ks, vs, table, starts, lens, scale, 0)
        hia_gen._ctl_dev.zero_(); r["tg"][0].append(clock(step)); hia_gen.choose(L, n); pick = clock(lambda: hia_gen.choose(L, n)); rows, lo = hia_gen.choose(L, n)
        hia_gen._ctl_dev[0] = torch.tensor([1, rows, lo, 0], dtype=torch.int32, device=d); r["tg"][1].append(clock(step) + pick / hia_gen.EVERY)
    hia_gen._ctl_dev.zero_(); starts = torch.tensor([0, T], dtype=torch.int32, device=d); least = hia.MIN
    for n in at["pp"]:                                    # a piece of T tokens; the summaries of the T cells before it are made as well
        read = lambda: gattn.prompt(q, k, v, out, ks, vs, table, starts, n, scale, 0)
        hia.MIN = 0; r["pp"][0].append(clock(read)); hia.MIN = 1; hia._index.clear(); read(); ix = next(iter(hia._index.values())); nb = (n - T) // bs
        def new(): ix.sig[nb - T // bs: nb] = 0
        r["pp"][1].append(clock(read, new))
    hia.MIN = least; low = dict(tg=hia_gen.OPEN * hia_gen.C + 4096, pp=hia.OPEN * hia.C); at["pp"] = tuple(n - T for n in at["pp"])       # hia.usable counts the cells before the piece
    return {**{x: dict(at=at[x], full=r[x][0], hia=r[x][1], min=cross(*at[x], *r[x], low[x])) for x in r}, "calm": max(calm)}
def settings(env, found):
    """The settings with "auto" replaced by what was found."""
    tg = env.get("VLLM_HIA_TG", "").split(",")
    if tg[0] == "auto": env["VLLM_HIA_TG"] = ",".join([str(found["tg"]["min"])] + tg[1:])
    if env.get("VLLM_HIA_PP_MIN") == "auto": env["VLLM_HIA_PP_MIN"] = str(found["pp"]["min"])
    return env
def key():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,power.limit,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout
    h = hashlib.sha256((gpu + "".join(os.environ.get(x, "") + ";" for x in ("VLLM_HIA_TG", "VLLM_HIA_PP_READ"))).encode())
    for p in (os.environ["VLLM_GATTN_LIB"], __file__): h.update(open(p, "rb").read())
    return h.hexdigest()[:16]
def find():
    kept, k = {}, key()
    try: kept = json.load(open(CACHE)) if CACHE else {}
    except (OSError, ValueError): pass
    if k in kept: return kept[k], "kept from an earlier start"
    tg = os.environ["VLLM_HIA_TG"].split(","); env = {**os.environ, "VLLM_HIA_TG": ",".join(["1"] + tg[1:]), "VLLM_HIA_PP_MIN": "1", "VLLM_HIA_TG_SLOTS": "1", "VLLM_HIA_RAM": "0"}
    a = time.time(); p = subprocess.run([sys.executable, os.path.abspath(__file__), "--measure"], env=env, capture_output=True, text=True, timeout=180); got = [x for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not got: raise RuntimeError(p.stderr[-600:])
    kept[k] = json.loads(got[-1]); calm = kept[k].get("calm", 1) <= CALM
    if CACHE and calm:
        with open(CACHE + ".new", "w") as f: json.dump(kept, f)
        os.replace(CACHE + ".new", CACHE)
    return kept[k], "measured in %.0f s%s" % (time.time() - a, "" if calm else "; other programs disturbed it, so it will be measured again at the next start")
def main():
    if "auto" in (os.environ.get("VLLM_HIA_TG", "").split(",")[0], os.environ.get("VLLM_HIA_PP_MIN")):
        try: found, how = find()
        except Exception as e: found, how = {x: dict(min=n) for x, n in FALLBACK.items()}, "NOT measured, fixed numbers: %s" % e
        for x, what in (("tg", "generation"), ("pp", "prompts")):
            c = found[x]; print("HIA calibration: %s %s (%s)%s" % (what, "from %d tokens" % c["min"] if c["min"] else "never", how, "".join("; %d tokens: full %.2f ms, HIA %.2f ms per layer" % y for y in zip(c["at"], c["full"], c["hia"])) if "at" in c else ""), flush=True)
        settings(os.environ, found)
    os.execvp("vllm", ["vllm", "serve"] + sys.argv[1:])
if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]: print(json.dumps(measure()))
    else: main()
