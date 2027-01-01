// Inkling engine: indexed attention of the full layers (on by default, INK_HIA=0: off), host side: the index of each full
// application, when its chunks are forgotten, the sizes of a step, the launches.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after drafter.inc; not a standalone header.
    // On from INK_HIA_MIN cells (not given: measured, Engine::hia_calibrate); INK_HIA=0: off, attention over all keys. HIATTN_OPEN / HIATTN_READ: chunks opened and clusters read by a
    // step of one row; k rows choose together and take k^INK_HIA_OPENX and k^INK_HIA_READX times as many (from the measured
    // overlap of the rows' own choices: 1.65 and 2.27 at 4 rows, 2.08 and 3.34 at 8)
    static bool hia_want() {
        static const bool on = [] {
            const char* e = getenv("INK_HIA");
            return !e || !*e || atoi(e) != 0;
        }();
        return on;
    }
    static constexpr int HIA_GRAN = 4096;         // a step's launch sizes (graph key) change every so many cells
    static constexpr int HIA_NEAR = REL + VR;     // cells read exactly at the end: all that have a relative bias, for every row
    int hia_min = std::max(4096, getenv("INK_HIA_MIN") ? atoi(getenv("INK_HIA_MIN")) : 32768);
    bool hia_on = false;
    // the slots share one index: a slot's chunks stand from ceil(base / HA_CHUNK) on (only whole chunks are in the index, so
    // the parts of two slots never meet), and every slot has its own state
    std::vector<int> hia_ix, hia_dix;             // [slot] chunks that can be in the index, the drafter's
    ha_layer hia_view(const ha_layer& I, int sl) const {
        ha_layer v = I;
        const size_t o = (sbase[sl] + HA_CHUNK - 1) / HA_CHUNK;
        v.sk += o * 128;
        v.sv += o * 128;
        v.sub += o * ha_subs() * 136;
        v.state += sl;
        for (int k = 0; k < 2; k++)
            if (v.map[k]) v.map[k] += o * (HA_CHUNK / ha_pool_item(k));
        return v;
    }
    // the runs of rows of a step (one per slot): b = the bucket, 0: attention over all keys
    struct HiaSeg {
        int sl, r0, G, p, b;
    };
    std::vector<HiaSeg> hia_seg;
    bool hia_any = false, hia_all = false;
    bool hia_of_row[MROW] = {};
    bool hia_full_app(int a) const { return L[a < NL ? a : LOOP0 + (a - NL) % (LOOP1 - LOOP0)].full; }
    int hia_slot[NAPP];                           // application -> its index, -1: a sliding layer
    std::vector<ha_layer> hia_L;
    int hia_nfull = 0;
    ha_layer hia_D;                               // the drafter's global layer
    ha_space hia_W[PFK_MAX];                      // work space: [0] decode steps, [j] prefill sub-chunk j (its own stream)
    int hia_wmax = 0, hia_pmax = 0, cap_hia = 0;
    float *hia_w = nullptr, *hia_part = nullptr;
    float2* hia_meta = nullptr;
    static std::mutex& hia_mx() {                 // the shared tables of core.cuh: the ranks are threads
        static std::mutex m;
        return m;
    }
    static HiaSizes hia_sizes(int G) {
        static const double ox = getenv("INK_HIA_OPENX") ? atof(getenv("INK_HIA_OPENX")) : 0.36;
        static const double rx = getenv("INK_HIA_READX") ? atof(getenv("INK_HIA_READX")) : 0.58;
        static const int read1 = getenv("HIATTN_READ") ? atoi(getenv("HIATTN_READ")) : 512;
        static const auto given = [] {
            std::array<int, 4> r;
            const char* e = getenv("HIATTN_READ_GROUPS");
            if (!e || sscanf(e, "%d,%d,%d,%d", &r[0], &r[1], &r[2], &r[3]) != 4) r.fill(read1);
            return r;
        }();
        HiaSizes z;
        for (int i = 0; i < 4; i++) {
            z.open[i] = std::min(HA_OPEN_ROOM, (int)(ha_open_of(i) * pow(G, ox) + 0.5));
            z.read[i] = std::min(z.open[i] * (HA_CHUNK / HA_CLUSTER), (int)(given[i] * pow(G, rx) + 0.5));
        }
        return z;
    }
    size_t hia_fixed_bytes() const {              // the work space; K / V in RAM: the pool and the fewest pages
        return (size_t)0.25e9 + (hia_ram_want() ? hia_spare_bytes() + hia_edges() * HIA_PGB : 0);
    }
    // what hia_alloc will take, for the choice of the prefill chunk before it
    size_t hia_later_bytes() const {
        if (!hia_want()) return 0;
        const size_t chunks = POOL / HA_CHUNK + 1, per = (hia_ram ? 0 : ha_subs() * 136) + 512;
        return (size_t)0.25e9 + (hia_nfull_() + (dr_on ? 1 : 0)) * nkvA() * chunks * per +
               (hia_ram ? (hia_nfull_() + 1) * nkvA() * chunks * (1 + HA_CHUNK / HA_CLUSTER) * 4 : 0);
    }
    // ---- K / V of the full applications partly in RAM (INK_HIA_RAM; not given: when the contexts asked for do not fit in
    // VRAM). Every head's rows are one range of addresses as before, in pages of HIA_PGR rows. When the VRAM for them
    // (INK_HIA_VRAM MiB; default: what the rest leaves) is used up, the pages that are likely to be read least move to RAM
    // (pg_worth; without reads so far: values first, the oldest first), and a page in RAM that is read more changes places.
    // Chosen chunks and clusters that are in RAM are copied into a pool in VRAM (INK_HIA_POOL MiB; as they are, or
    // in 4 bits with HIATTN_POOL_BITS=4) and read there. The pool is made when more than HIA_FEW pages have moved (those are read
    // from RAM directly): nothing changes as long as VRAM holds all.
    // The summaries of chunks, the drafter's global layer and the slots' rings (lazy) take their VRAM from the same pages,
    // as rows are used; they never go to RAM.
    // Slots may share a page; a page is freed when no slot reaches into it.
    static constexpr int HIA_PGR = 8192, HIA_KEEP = 4;
    static constexpr size_t HIA_PGB = (size_t)HIA_PGR * HD * 2;
    static_assert(HIA_PGB == (size_t)2 << 20);
    bool hia_ram_on = false;                      // hia_ram_choose
    bool hia_ram_want() const { return hia_ram_on; }
    int hia_pool_mb_() const {
        static const int n = getenv("INK_HIA_POOL") ? std::max(64, atoi(getenv("INK_HIA_POOL"))) : 0;
        return n ? n : nkvA() < NKV ? 2048 : 1024;
    }
    // INK_HIA_RAM: 0 never, 1 always, not given: when the rows asked for do not fit in VRAM and RAM can hold some
    bool hia_ram_short() {
        static const int mode = getenv("INK_HIA_RAM") && *getenv("INK_HIA_RAM") ? atoi(getenv("INK_HIA_RAM")) != 0 : -1;
        hia_ram_on = false;
        if (!mode || !hia_want() || !ha_ranks_sub() || !nkvA() || (tpc && tpc->per_dev[dev] > 1) || !qe_vmm::supported(dev)) return false;
        if (mode == 1) return true;
        const size_t ring_b = (size_t)(NAPP - 8) * 2 * NKV * RING * HD * 2 + (size_t)NAPP * 6 * (KVD + H) * 4;
        const size_t want = o.pool > 0 ? o.pool : (size_t)S * o.max_ctx;
        const size_t need = fixed_bytes(dr_on) + batch_row_bytes() + srv_graph_room() + (size_t)0.7e9 + (S - 1) * ring_b + want * ctx_tok_bytes(dr_on);
        return need > dev_free_() && hia_host_rows() >= 4 * HIA_PGR;
    }
    size_t hia_least_bytes() const { return (size_t)2 * (HIA_KEEP + 1) * hia_grp_bytes(); }
    size_t hia_spare_bytes() const { return ((size_t)hia_pool_mb_() << 20) + hia_least_bytes(); }   // what a pool too long for VRAM must leave
    // VRAM per row besides K / V: taken from the pages as rows are used / allocated at the load
    size_t hia_aux_row() const {
        return (hia_nfull_() + (dr_on ? 1 : 0)) * nkvA() * ha_subs() * 136 / HA_CHUNK + (dr_on ? (size_t)2 * NKV * HD : 0);
    }
    size_t hia_load_row() const {
        return (hia_nfull_() + (dr_on ? 1 : 0)) * nkvA() * (512 + 4 * (1 + HA_CHUNK / HA_CLUSTER)) / HA_CHUNK + 1 + (dr_on ? (size_t)2 * NKV * 4 : 0);
    }
    size_t hia_nfull_() const {
        size_t n = 0;
        for (int a = 0; a < NAPP; a++) n += hia_full_app(a);
        return n;
    }
    size_t hia_grp_bytes() const { return hia_nfull_() * nkvA() * HIA_PGB; }   // one page of K or V in every full application and head
    bool hia_ram = false;
    size_t hia_extra = 0;                         // fit_memory's estimate besides fixed_bytes
    std::vector<qe_vmm::Range> hia_rg[2];         // [K, V][full application]
    std::vector<unsigned long long> pg_vram, pg_host;   // free pages
    CUdeviceptr pg_side = 0;                      // where new pages in RAM are written before they take their place
    std::vector<char> pg_is[2];                   // [K, V][page]: 0 not mapped, 1 in VRAM, 2 in RAM
    std::vector<char> pg_kept;                    // [page] holds rows copied for a slot that is bound to them later
    std::vector<int> hia_ext;                     // [slot] its first rows that are mapped
    std::vector<long long> hia_ran;               // [slot] the step it last ran in
    long long hia_now = 0;
    cudaEvent_t hia_pev = nullptr;                // the last use of the pool by a prompt's stream
    size_t pg_nv = 0, pg_nh = 0;                  // pages that exist in VRAM and in RAM
    size_t pg_aux = 0, pg_ring = 0;               // of those in VRAM: for hia_aux, for the slots' rings
    size_t pg_pool = 0;                           // pages the pool has taken
    int pg_nram = 0;                              // entries of pg_is in RAM
    bool hia_opened = false;                      // K / V have been in RAM: the pool is made (or there is no room for it)
    // ranges whose pages are mapped as rows are used: [head][rows] of `chunk` bytes per HA_CHUNK rows
    struct HiaAux {
        qe_vmm::Range R;
        size_t stride, chunk;                     // bytes of a head, of HA_CHUNK rows
        int heads;
        std::vector<int> users;                   // [chunk] pages of rows that need it
    };
    std::vector<HiaAux> hia_aux;
    std::vector<char> aux_has;                    // [page] hia_aux covers its rows
    // the depth up to which nothing is in RAM: attention over all keys is hopeless past it
    int hia_vram_rows() const {
        if (!hia_ram) return INT_MAX;
        const size_t per = 2 * hia_grp_bytes() + HIA_PGR * hia_aux_row();
        return std::max(0, (int)((pg_nv - pg_ring) * HIA_PGB / per) * HIA_PGR - std::max(ch, (int)MROW) - REL);
    }
    // rows whose K / V and index VRAM holds with nb ring sets (-1: those of now), if the pool gives its VRAM back
    // less a page for every slot, which is used in part
    int hia_vram_fit(int nb) const {
        if (!hia_ram) return POOL;
        const size_t ring = nb < 0 || !lazy ? pg_ring : nb * lz_ringb / HIA_PGB, have = pg_nv + pg_pool;
        const size_t per = 2 * hia_grp_bytes() + HIA_PGR * hia_aux_row(), edge = hia_edges();
        return have > ring + edge ? (int)std::min<size_t>(POOL, (size_t)std::max<long long>(0, (long long)((have - ring - edge) * HIA_PGB / per) + HIA_FEW / 2 - std::max(1, nb < 0 ? lz_nback() : nb)) * HIA_PGR) : 0;
    }
    // rows whose index VRAM holds with nb ring sets, next to the pool and the fewest pages of K / V
    int hia_index_fit(int nb) const {
        const size_t gone = nb * lz_ringb + hia_spare_bytes() + hia_edges() * HIA_PGB, have = (pg_nv + pg_pool) * HIA_PGB;
        return have > gone ? (int)std::min<size_t>(POOL, (have - gone) / hia_aux_row() / HIA_PGR * HIA_PGR) : 0;
    }
    size_t hia_edges() const { return ((hia_nfull_() + 1) * nkvA() + 2 * NKV) * 2; }   // pages of the index that are used in part
    size_t pg_kv() const { return pg_nv - pg_aux - pg_ring; }   // pages in VRAM that K / V can have
    // the steps' reads of a page, halved every HIA_WIN steps; a prompt counts as one read
    static constexpr int HIA_WIN = 32, HIA_FEW = 4;
    std::vector<float> pg_heat[2];                // [K, V][page]
    unsigned *pg_reads = nullptr, *pg_hreads = nullptr;   // counted since the last look [K, V][page]: on the device, its copy
    int pg_steps = 0, pg_since = 0;               // steps since then, since the last trade
    int hia_nrows = 0;                            // rows of the step or chunk about to run (0: not known)
    bool pg_prompt = true;                        // what runs is a prompt
    long long pg_swaps = 0;
    // what the page saves while it is in VRAM: rows per window that need not come from RAM
    double pg_worth(int k, int r) const { return (double)pg_heat[k][r] * ha_pool_item(k); }
    size_t pg_at(int h, int r) const { return (size_t)h * (POOL / HIA_PGR) + r; }
    void pg_map(CUdeviceptr at, unsigned long long h) {
        CUmemAccessDesc x = {};
        x.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
        x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ICHECK(cuMemMap(at, HIA_PGB, 0, (CUmemGenericAllocationHandle)h, 0) == CUDA_SUCCESS && cuMemSetAccess(at, HIA_PGB, &x, 1) == CUDA_SUCCESS, "K / V page");
    }
    unsigned long long pg_new(bool host) {
        CUmemAllocationProp p = {};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location = {host ? CU_MEM_LOCATION_TYPE_HOST_NUMA : CU_MEM_LOCATION_TYPE_DEVICE, host ? 0 : dev};
        CUmemGenericAllocationHandle h = 0;
        ICHECK(cuMemCreate(&h, HIA_PGB, &p, 0) == CUDA_SUCCESS, "INK_HIA_RAM: no %s for a page of K / V", host ? "RAM" : "VRAM");
        (host ? pg_nh : pg_nv)++;
        return (unsigned long long)h;
    }
    // what the maps of the pool say of a slot's cells [from, slim): -2 where the cache is in VRAM, -1 where a part of the item
    // is in RAM (copies in the pool are forgotten)
    void hia_home(int sl, int k, int from) {
        const int item = ha_pool_item(k), b = sbase[sl], end = slim[sl] / HA_CHUNK * HA_CHUNK, o = (b + HA_CHUNK - 1) / HA_CHUNK * (HA_CHUNK / item);
        for (int x = from / HA_CHUNK * HA_CHUNK, y; x < end; x = y) {
            const bool ram = pg_is[k][(b + x) / HIA_PGR] == 2;
            for (y = x; y < end && (pg_is[k][(b + y) / HIA_PGR] == 2) == ram;) y = std::min(end, ((b + y) / HIA_PGR + 1) * HIA_PGR - b);
            const int i0 = ram ? x / item : (x + item - 1) / item, i1 = ram ? (y + item - 1) / item : y / item;
            if (i0 < i1)
                for (auto& I : hia_L) k_hia_home<<<32, 256, 0, st>>>(I.map[k] + o, (int)(I.capacity / item), I.H, i0, i1, ram ? -1 : -2);
        }
    }
    // the same for the cells of page r, after it has moved
    void hia_home_page(int k, int r) {
        const int item = ha_pool_item(k);
        for (int s = 0; s < S && hia_on; s++) {
            const int b = sbase[s], end = slim[s] / HA_CHUNK * HA_CHUNK, x = std::max(0, r * HIA_PGR - b), y = std::min(end, (r + 1) * HIA_PGR - b);
            if (x >= y) continue;
            const bool ram = pg_is[k][r] == 2;
            // an item on the edge of a page in VRAM keeps its -1: its other part may be in RAM
            const int i0 = ram ? x / item : (x + item - 1) / item, i1 = ram ? (y + item - 1) / item : y / item;
            const int o = (b + HA_CHUNK - 1) / HA_CHUNK * (HA_CHUNK / item);
            if (i0 < i1)
                for (auto& I : hia_L) k_hia_home<<<32, 256, 0, st>>>(I.map[k] + o, (int)(I.capacity / item), I.H, i0, i1, ram ? -1 : -2);
        }
    }
    size_t pg_group() const { return hia_rg[0].size() * nkvA(); }   // pages of one place: every full application and head
    // page r of K or V (every full application and head) to RAM or back; nothing may be running
    void pg_move(int k, int r, bool host) {
        auto &from = host ? pg_vram : pg_host, &to = host ? pg_host : pg_vram;   // where the old and the new pages are kept
        const int H = nkvA(), n = (int)pg_group();
        std::vector<unsigned long long> fresh(n);
        for (int i = 0; i < n; i++) {
            if (to.empty()) {
                ICHECK(host, "K / V pages in VRAM");
                fresh[i] = pg_new(true);
            } else fresh[i] = to.back(), to.pop_back();
            pg_map(pg_side + i * HIA_PGB, fresh[i]);
            CU(cudaMemcpyAsync((void*)(pg_side + i * HIA_PGB), hia_rg[k][i / H].base + pg_at(i % H, r) * HIA_PGB, HIA_PGB, cudaMemcpyDeviceToDevice, st));
        }
        CU(cudaStreamSynchronize(st));
        for (int i = 0; i < n; i++) {
            auto& R = hia_rg[k][i / H];
            const size_t c = pg_at(i % H, r);
            const CUdeviceptr at = (CUdeviceptr)(uintptr_t)R.base + c * HIA_PGB;
            ICHECK(cuMemUnmap(at, HIA_PGB) == CUDA_SUCCESS && cuMemUnmap(pg_side + i * HIA_PGB, HIA_PGB) == CUDA_SUCCESS, "K / V page");
            from.push_back(R.ch[c]);
            pg_map(at, R.ch[c] = fresh[i]);
        }
        pg_is[k][r] = host ? 2 : 1;
        pg_nram += host ? 1 : -1;
        hia_home_page(k, r);
    }
    void pg_free(int r) {
        for (int k = 0; k < 2; k++) {
            if (!pg_is[k][r]) continue;
            for (auto& R : hia_rg[k])
                for (int h = 0; h < nkvA(); h++) {
                    const size_t c = pg_at(h, r);
                    ICHECK(cuMemUnmap((CUdeviceptr)(uintptr_t)R.base + c * HIA_PGB, HIA_PGB) == CUDA_SUCCESS, "K / V page");
                    (pg_is[k][r] == 2 ? pg_host : pg_vram).push_back(R.ch[c]);
                    R.ch[c] = 0;
                }
            const bool ram = pg_is[k][r] == 2;
            pg_is[k][r] = 0;
            pg_heat[k][r] = 0;
            pg_nram -= ram;
            if (ram) hia_home_page(k, r);
        }
        pg_kept[r] = false;
        aux_free(r);
    }
    int pg_end(int sl) const { return hia_ext[sl] ? (sbase[sl] + hia_ext[sl] - 1) / HIA_PGR : -1; }   // the last page of a slot
    // the counted reads go into the pages' heat (nothing may be running)
    void pg_look(bool prompt) {
        if (!pg_reads) return;
        const int n = POOL / HIA_PGR;
        const float keep = exp2f(-(float)pg_steps / HIA_WIN);
        CU(cudaMemcpy(pg_hreads, pg_reads, 2 * n * sizeof(unsigned), cudaMemcpyDeviceToHost));
        CU(cudaMemsetAsync(pg_reads, 0, 2 * n * sizeof(unsigned), st));
        for (int i = 0; i < 2 * n; i++) {
            float& x = pg_heat[i / n][i % n];
            x = prompt ? std::max(x, pg_hreads[i] ? 1.f : 0.f) : x * keep + pg_hreads[i];
        }
        pg_steps = 0;
    }
    // a step or a part of a prompt is about to run: their reads are counted apart
    void hia_tick(bool prompt, int rows) {
        hia_nrows = std::max(rows, (int)MROW);
        if (!hia_pool) return;
        if (prompt != pg_prompt && (pg_prompt || pg_steps)) {
            CU(cudaDeviceSynchronize());
            pg_look(pg_prompt);
        }
        pg_prompt = prompt;
        if (!prompt) pg_steps++, pg_since++;
    }
    // pages of slot sl in RAM that are read more than pages in VRAM change places with them, if that saves more transfer
    // in the next windows than it costs
    void pg_trade(int sl) {
        for (int t = 0; t < 2; t++) {
            int in[2] = {-1, -1}, out[2] = {-1, -1};
            double most = 0, least = 1e30;
            for (int k = 1; k >= 0; k--)
                for (int s = 0; s < S; s++)
                    for (int r = sbase[s] / HIA_PGR; hia_ext[s] && r <= pg_end(s) - HIA_KEEP; r++) {
                        const double w = pg_worth(k, r);
                        if (pg_is[k][r] == 2 && s == sl && w > most) most = w, in[0] = k, in[1] = r;
                        if (pg_is[k][r] == 1 && w < least) least = w, out[0] = k, out[1] = r;
                    }
            // rows x 256 bytes, 4 windows, about half of the reads from RAM miss the pool; a trade moves two pages; nearly equal pages stay
            if (in[1] < 0 || out[1] < 0 || most < 1.25 * least || (most - least) * 256 * 4 / 2 < 2. * pg_group() * HIA_PGB) return;
            pg_move(out[0], out[1], true);
            pg_move(in[0], in[1], false);
            pg_swaps++;
            static const bool tell = getenv("INK_PROF") != nullptr;
            if (tell) fprintf(stderr, "[ink] trade %lld: %c page %d (%.0f rows read) to RAM, %c page %d (%.0f) back\n", pg_swaps, "KV"[out[0]], out[1], least, "KV"[in[0]], in[1], most);
        }
    }
    // one page more of VRAM: of the slots that have not run for long, else of any: the page that is worth least (values before
    // keys, the oldest first; equal: of the slot that holds most of the VRAM); the last HIA_KEEP pages of a slot and the
    // pages next to `at` stay as long as there are others
    void pg_evict(int at) {
        if (!hia_opened && pg_nram >= HIA_FEW) {
            hia_open(at);
            if (pg_vram.size() >= pg_group()) return;
        }
        pg_out(at);
    }
    // more than a few pages move: the pool takes its VRAM from the pages
    void hia_open(int at) {
        hia_opened = true;
        const size_t least = hia_least_bytes() / HIA_PGB, have = pg_kv(), room = have > least ? (have - least) * HIA_PGB >> 20 : 0, more = 32;   // more: MiB besides the copies
        int mb = (int)std::min<size_t>(hia_pool_mb_(), room > more ? room - more : 0);
        graphs_flush();                           // they read K / V without the pool
        if (mb < 64) return;                      // chosen rows are read from RAM directly
        const size_t n = (((size_t)mb + more) << 20) / HIA_PGB;
        while (pg_vram.size() < n) pg_out(at);
        size_t gone = 0;
        for (; gone < n && !pg_vram.empty(); gone++, pg_nv--) {
            cuMemRelease((CUmemGenericAllocationHandle)pg_vram.back());
            pg_vram.pop_back();
        }
        dev_bytes -= gone * HIA_PGB;
        pg_pool = gone;
        {
            std::lock_guard<std::mutex> lk(hia_mx());
            for (; !hia_pool && mb >= 64; mb = hia_pool ? mb : mb / 2) {   // VRAM in pieces: a smaller one
                ha_pool_mb() = mb;
                ha_pools().erase(dev);
                hia_pool = ha_pool_for(dev, false, false);
            }
        }
        if (hia_pool) {
            dev_bytes += (size_t)mb << 20;
            const size_t n = POOL / HIA_PGR;
            if (cudaMalloc(&pg_reads, 2 * n * sizeof(unsigned)) != cudaSuccess) pg_reads = nullptr, cudaGetLastError();   // by age only
            else {
                CU(cudaMemset(pg_reads, 0, 2 * n * sizeof(unsigned)));
                CU(cudaHostAlloc((void**)&pg_hreads, 2 * n * sizeof(unsigned), 0));
                hia_pool->reads[0] = pg_reads;
                hia_pool->reads[1] = pg_reads + n;
            }
        }
        fprintf(stderr, "[ink] K / V go to RAM from now on: %.2f GB of them stay in VRAM, %s\n", pg_kv() * HIA_PGB / 1e9,
                hia_pool ? "the rows read from RAM are kept in a pool" : "no VRAM for a pool");
    }
    // nothing is in RAM any more: the pool gives its VRAM back
    void hia_close() {
        CU(cudaDeviceSynchronize());
        graphs_flush();
        if (hia_pool) {
            dev_bytes -= (size_t)ha_pool_mb() << 20;
            std::lock_guard<std::mutex> lk(hia_mx());
            ha_pool_free(*hia_pool);
            ha_pools().erase(dev);
            hia_pool = nullptr;
        }
        cudaFree(pg_reads);
        if (pg_hreads) cudaFreeHost(pg_hreads);
        pg_reads = pg_hreads = nullptr;
        pg_steps = pg_since = 0;
        pg_prompt = true;
        for (; pg_pool; pg_pool--) {
            CUmemAllocationProp p = {};
            p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            p.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, HIA_PGB, &p, 0) != CUDA_SUCCESS) break;   // somebody else has it now
            pg_vram.push_back((unsigned long long)h);
            pg_nv++;
            dev_bytes += HIA_PGB;
        }
        pg_pool = 0;
        hia_opened = false;
        fprintf(stderr, "[ink] K / V are all in VRAM again\n");
    }
    void pg_out(int at) {
        int best_k = 0, best_r = -1, most = 0;
        bool best_old = false;
        double best_w = 0;
        for (int s = -1; s < S; s++) {                // -1: rows that no slot has now (copied ahead of a bind)
            if (s >= 0 && !hia_ext[s]) continue;
            const int r0 = s < 0 ? 0 : sbase[s] / HIA_PGR, r1 = s < 0 ? (int)pg_kept.size() : pg_end(s) - HIA_KEEP + 1;
            int n = 0, vk = 0, vr = -1;
            double w = 1e30;
            for (int k = 1; k >= 0; k--)
                for (int r = r0; r < r1; r++) {
                    if ((r > at - HIA_KEEP && r <= at) || (s < 0 && !pg_kept[r]) || pg_is[k][r] != 1) continue;
                    n++;
                    const double x = pg_heat[k][r] <= 1 ? 0 : pg_worth(k, r);     // read by no step
                    if (x < w) w = x, vk = k, vr = r;
                }
            const bool old = s >= 0 && hia_now - hia_ran[s] > 256;
            if (vr < 0 || (best_r >= 0 && (old != best_old ? best_old : w != best_w ? w > best_w : n <= most))) continue;
            best_k = vk;
            best_r = vr;
            best_old = old;
            best_w = w;
            most = n;
        }
        for (int d = 0; best_r < 0 && d < (int)pg_kept.size(); d++)   // only last pages are left: one far from `at`
            for (int r : {d, (int)pg_kept.size() - 1 - d})
                for (int k = 1; k >= 0 && best_r < 0; k--)
                    if (pg_is[k][r] == 1 && !(r > at - HIA_KEEP && r <= at)) best_r = r, best_k = k;
        ICHECK(best_r >= 0, "INK_HIA_RAM: too little VRAM for K / V");
        pg_move(best_k, best_r, true);
    }
    // n pages of VRAM for something else than K / V
    void pg_take(size_t n, int at) {
        while (pg_vram.size() < n) pg_evict(at);
    }
    void aux_add(size_t bytes, size_t stride, size_t chunk, int heads, char*& base) {
        HiaAux x{{}, stride, chunk, heads, {}};
        ICHECK(x.R.reserve(dev, bytes, HIA_PGB, "inkling index"), "VMM reserve of %zu bytes failed", bytes);
        base = x.R.base;
        x.users.assign(x.R.ch.size(), 0);
        hia_aux.push_back(std::move(x));
    }
    // f(range, chunk) for page r's rows (and the chunks a slot's index may be shifted by) in every range of hia_aux
    template <class F>
    void aux_each(int r, F&& f) {
        for (auto& x : hia_aux)
            for (int h = 0; h < x.heads; h++) {
                const size_t a = h * x.stride + (size_t)r * (HIA_PGR / HA_CHUNK) * x.chunk;
                const size_t b = std::min((h + 1) * x.stride, a + (HIA_PGR / HA_CHUNK + 2) * x.chunk);
                for (size_t c = a / HIA_PGB; c * HIA_PGB < b; c++) f(x, c);
            }
    }
    void aux_map(int r) {
        if (aux_has[r]) return;
        aux_has[r] = true;
        aux_each(r, [&](HiaAux& x, size_t c) {
            if (x.users[c]++) return;
            pg_take(1, r);
            x.R.ch[c] = pg_vram.back();
            pg_vram.pop_back();
            pg_aux++;
            pg_map((CUdeviceptr)(uintptr_t)x.R.base + c * HIA_PGB, x.R.ch[c]);
            CU(cudaMemsetAsync(x.R.base + c * HIA_PGB, 0, HIA_PGB, st));
        });
    }
    void aux_free(int r) {                        // nothing may be running
        if (!aux_has[r]) return;
        aux_has[r] = false;
        aux_each(r, [&](HiaAux& x, size_t c) {
            if (--x.users[c]) return;
            ICHECK(cuMemUnmap((CUdeviceptr)(uintptr_t)x.R.base + c * HIA_PGB, HIA_PGB) == CUDA_SUCCESS, "index page");
            pg_vram.push_back(x.R.ch[c]);
            x.R.ch[c] = 0;
            pg_aux--;
        });
    }
    // a slot's rings (lazy ring sets) from the same pages
    bool hia_ring_map(int sl) {
        const size_t pc = lz_piece / lz_gran, n = lzR.size() * pc;
        if (pg_kv() < n + hia_least_bytes() / HIA_PGB) return false;
        pg_take(n, -HIA_PGR);
        for (auto& R : lzR)
            for (size_t c = sl * pc; c < (sl + 1) * pc; c++) {
                R.ch[c] = pg_vram.back();
                pg_vram.pop_back();
                pg_ring++;
                pg_map((CUdeviceptr)(uintptr_t)R.base + c * HIA_PGB, R.ch[c]);
                CU(cudaMemsetAsync(R.base + c * HIA_PGB, 0, HIA_PGB, st));
            }
        return true;
    }
    void hia_ring_unmap(int sl) {
        const size_t pc = lz_piece / lz_gran;
        for (auto& R : lzR)
            for (size_t c = sl * pc; c < (sl + 1) * pc; c++) {
                if (!R.ch[c]) continue;
                ICHECK(cuMemUnmap((CUdeviceptr)(uintptr_t)R.base + c * HIA_PGB, HIA_PGB) == CUDA_SUCCESS, "ring page");
                pg_vram.push_back(R.ch[c]);
                R.ch[c] = 0;
                pg_ring--;
            }
    }
    // the rows that VRAM, the pages in RAM and `spare` more bytes of RAM can hold
    int hia_rows_room(size_t spare) const {
        if (!hia_ram) return POOL;
        const size_t vram = pg_kv(), index = (size_t)(POOL - hia_aux_rows()) * hia_aux_row() / HIA_PGB;   // the index still grows
        const size_t here = (vram > index ? vram - index : 0) + pg_nh;
        const size_t rows = here * HIA_PGR / (2 * pg_group()) + spare / (hia_nfull_() * 2 * HD * 2 * NKV);
        return (int)std::min<size_t>(rows, POOL);
    }
    int hia_aux_rows() const { return (int)std::count(aux_has.begin(), aux_has.end(), 1) * HIA_PGR; }
    // rows [from, to) of the pool are mapped
    void pg_rows(int from, int to) {
        bool idle = false;
        for (int r = from / HIA_PGR; r * HIA_PGR < std::min(to, POOL); r++) {
            if (aux_has[r]) continue;
            if (!idle) CU(cudaDeviceSynchronize());
            idle = true;
            aux_map(r);
        }
        for (int r = from / HIA_PGR; r * HIA_PGR < std::min(to, POOL); r++)
            for (int k = 0; k < 2; k++) {
                if (pg_is[k][r]) continue;
                if (!idle) CU(cudaDeviceSynchronize());
                idle = true;
                const size_t n = pg_group();
                if (pg_vram.size() < n) pg_evict(r);
                for (size_t i = 0; i < n; i++) {
                    auto& R = hia_rg[k][i / nkvA()];
                    const size_t c = pg_at((int)(i % nkvA()), r);
                    R.ch[c] = pg_vram.back();
                    pg_vram.pop_back();
                    pg_map((CUdeviceptr)(uintptr_t)R.base + c * HIA_PGB, R.ch[c]);
                    CU(cudaMemsetAsync(R.base + c * HIA_PGB, 0, HIA_PGB, st));
                }
                pg_is[k][r] = 1;
            }
    }
    // pages [r0, r1) that no slot and no copy needs are free again
    void pg_release(int r0, int r1) {
        bool idle = false;
        for (int r = r0; r < r1; r++) {
            bool used = pg_kept[r] || !(pg_is[0][r] || pg_is[1][r]);
            for (int s = 0; s < S && !used; s++) used = hia_ext[s] && r >= sbase[s] / HIA_PGR && r <= pg_end(s);
            if (used) continue;
            if (!idle) CU(cudaDeviceSynchronize());
            idle = true;
            pg_free(r);
        }
        for (; pg_host.size() > 4 * pg_group(); pg_nh--) {   // RAM for others
            cuMemRelease((CUmemGenericAllocationHandle)pg_host.back());
            pg_host.pop_back();
        }
    }
    void hia_ensure(int sl, int rows) {
        rows = std::min(rows, slim[sl]);
        if (rows <= hia_ext[sl]) return;
        pg_rows(sbase[sl] + hia_ext[sl], sbase[sl] + rows);
        hia_ext[sl] = rows;
    }
    // the slot's next rows are written from p on: pages well past it are free again, the last ones before it come back to VRAM
    void hia_retreat(int sl, int p) {
        const int room = (hia_nrows ? hia_nrows : ch) + REL;
        if (hia_ext[sl] <= p + room + 3 * HIA_PGR) return;
        const int last = pg_end(sl), g = (sbase[sl] + p) / HIA_PGR;
        hia_ext[sl] = p + 1;
        pg_release(g + 1, last + 1);
        CU(cudaDeviceSynchronize());
        for (int r = g; r > g - HIA_KEEP && r >= sbase[sl] / HIA_PGR; r--)
            for (int k = 0; k < 2; k++)
                if (pg_is[k][r] == 2 && pg_vram.size() >= 3 * pg_group()) pg_move(k, r, false);   // leaves room for the next page of both
    }
    // the slot's rows are not needed any more
    void hia_leave(int sl) {
        if (!hia_ram || !hia_on || !hia_ext[sl]) return;
        const int r0 = sbase[sl] / HIA_PGR, r1 = pg_end(sl) + 1;
        hia_ext[sl] = 0;
        pg_release(r0, r1);
    }
    // a slot has got another interval (its rows are copied already) or another limit
    void hia_rebind(int sl, int base0, int lim0, int p) {
        if (!hia_ram || !hia_on) return;
        const int r0 = base0 / HIA_PGR, r1 = hia_ext[sl] ? (base0 + hia_ext[sl] - 1) / HIA_PGR + 1 : r0;
        const bool moved = sbase[sl] != base0;
        if (moved || !slim[sl]) {
            hia_ext[sl] = 0;
            hia_ensure(sl, p);
        } else {
            hia_ext[sl] = std::min(hia_ext[sl], slim[sl]);
            hia_ensure(sl, p);
        }
        for (int r = sbase[sl] / HIA_PGR; r <= pg_end(sl); r++) pg_kept[r] = false;
        pg_release(r0, r1);
        if (moved || slim[sl] > lim0)
            for (int k = 0; k < 2; k++) hia_home(sl, k, moved ? 0 : lim0);
    }
    // rows about to be read by a copy: an unmapped page is an error here, not a crash in the driver
    void hia_check(int src, int n) const {
        for (int r = src / HIA_PGR; hia_ram && n > 0 && r <= (src + n - 1) / HIA_PGR; r++)
            ICHECK(pg_is[0][r] && pg_is[1][r], "K / V rows [%d, %d): page %d is gone", src, src + n, r);
    }
    // rows of the pool about to be written by a copy: they stay mapped until the slot they are for is bound
    void hia_copy_to(int dst, int n) {
        if (!hia_ram || n <= 0) return;
        pg_rows(dst, dst + n);
        for (int r = dst / HIA_PGR; r <= (dst + n - 1) / HIA_PGR; r++) pg_kept[r] = true;
    }
    // the rows whose K / V the free RAM can hold (read once: the same for every rank); 8 GB stay free
    int hia_host_rows() const {
        static const int most = [this] {
            const long long per = (long long)hia_nfull_() * 2 * HD * 2 * NKV;   // every rank's heads
            long long kb = 0;
            if (FILE* f = fopen("/proc/meminfo", "r")) {
                char line[256];
                while (fgets(line, sizeof line, f))
                    if (sscanf(line, "MemAvailable: %lld", &kb) == 1) break;
                fclose(f);
            }
            return (int)std::min<long long>(INT_MAX / 2, std::max(0ll, kb * 1024 - ((long long)8 << 30)) / per / HIA_PGR * HIA_PGR);
        }();
        return most;
    }
    // the most rows the pool can have with K / V in RAM: the kernels' int index, and what RAM and VRAM hold together
    int hia_ram_rows() const {
        const long long index = INT_MAX / (NKV * HD) - 1, vram = dev_free_() / (2 * HD * 2 * hia_nfull_() * nkvA()) / 2;
        return (int)(std::min(index, hia_host_rows() + vram) / HIA_PGR * HIA_PGR);
    }
    // the ranges of the full applications' K / V, before the rest of the state
    void hia_ram_alloc() {
        hia_ram = true;
        for (auto& x : pg_is) x.assign(POOL / HIA_PGR, 0);
        for (auto& x : pg_heat) x.assign(POOL / HIA_PGR, 0.f);
        pg_kept.assign(POOL / HIA_PGR, false);
        hia_ext.assign(S, 0);
        hia_ran.assign(S, 0);
        aux_has.assign(POOL / HIA_PGR, 0);
        const size_t g = hia_grp_bytes(), least = hia_least_bytes(), kv = (size_t)2 * (POOL / HIA_PGR) * g;
        // the index and the drafter's layer: whole pages in every head's range
        const size_t aux = (size_t)POOL * hia_aux_row() + hia_edges() * HIA_PGB;
        const size_t rings = lazy ? lz_ringb * (o.pool_auto > 0 ? 1 : S) : 0, all = lazy ? lz_ringb * S : 0;
        // (the drafter's weights, 0.61 GB of fixed_bytes, are on the card already)
        const size_t need = fixed_bytes(dr_on) - hia_fixed_bytes() + (size_t)0.25e9 - (dr_on ? (size_t)0.61e9 : 0) + hia_extra + (size_t)POOL * hia_load_row(), fr = dev_free_();
        size_t b = fr > need ? fr - need : 0;
        if (const char* e = getenv("INK_HIA_VRAM")) b = ((size_t)atoi(e) << 20) + aux;
        b = std::min(kv + aux + all, std::max(least + aux, b) + rings) / HIA_PGB * HIA_PGB;
        for (size_t i = 0; i < b / HIA_PGB; i++) pg_vram.push_back(pg_new(false));
        dev_bytes += b;
        CU((cudaError_t)cuMemAddressReserve(&pg_side, g, HIA_PGB, 0, 0));
        CU(cudaEventCreateWithFlags(&hia_pev, cudaEventDisableTiming));
        std::lock_guard<std::mutex> lk(hia_mx());
        ha_pool_mb() = hia_pool_mb_();            // > 0: ha_init makes the maps
        if (!getenv("HIATTN_POOL_BITS")) ha_pool_bits() = 16;   // the same replies as with all K / V in VRAM
        fprintf(stderr, "[ink] K / V, index and drafter of %d rows share %.2f GB of VRAM; about the first %d rows fit, more go to RAM\n", POOL, b / 1e9,
                std::min(POOL, hia_vram_rows()));
    }
    void hia_rows_pool(ha_rows& K, ha_rows& Vr, const ha_layer& I, const ha_pool* P, int sl) const {
        if (!P) return;
        K.first = Vr.first = sbase[sl];
        ha_pool_attach(K, *P, 0, I.map[0], I.capacity);
        ha_pool_attach(Vr, *P, 1, I.map[1], I.capacity);
    }
    ha_pool* hia_pool = nullptr;
    std::vector<char> hia_inram;                  // [slot] some of its K / V are in RAM: the index from the least depth on
    void hia_look() {
        for (int s = 0; s < S; s++) {
            hia_inram[s] = false;
            for (int k = 0; k < 2; k++)
                for (int r = sbase[s] / HIA_PGR; r <= pg_end(s) && !hia_inram[s]; r++) hia_inram[s] = pg_is[k][r] == 2;
        }
    }
    int hia_from(int sl) const { return hia_min != INT_MAX && hia_inram[sl] ? 4096 : std::max(hia_min, 4096); }
    int hia_bucket(int sl, int p, int G) const { return hia_on && G <= VR && p + G >= hia_from(sl) ? (p + G + HIA_GRAN - 1) / HIA_GRAN : 0; }
    // the cells from p on are about to be written: the index keeps the chunks before them
    // keep: K / V past p stay as they are (moved rows), only the index forgets
    void hia_touch(int sl, int p, bool keep = false) {
        if (!hia_on) return;
        if (hia_ram && !keep) {
            hia_ran[sl] = ++hia_now;
            hia_retreat(sl, p);
            if (hia_opened && !pg_nram) hia_close();
        }
        const int c = p / HA_CHUNK;
        if (c < hia_ix[sl]) {
            hia_ix[sl] = c;
            for (auto& I : hia_L) ha_drop<<<1, 32, 0, st>>>(I.state + sl, c, nullptr, nullptr, I.H, 0);
            for (int k = 0; hia_ram && k < 2; k++) hia_home(sl, k, c * HA_CHUNK);
        }
        if (c < hia_dix[sl]) {
            hia_dix[sl] = c;
            ha_drop<<<1, 32, 0, st>>>(hia_D.state + sl, c, nullptr, nullptr, hia_D.H, 0);
        }
        if (hia_ram && !keep) {
            if (hia_pool && pg_since >= HIA_WIN && !pg_prompt) {
                CU(cudaDeviceSynchronize());
                pg_look(false);
                pg_trade(sl);
                pg_since = 0;
            }
            hia_ensure(sl, p + (hia_nrows ? hia_nrows : std::max(ch, (int)MROW)) + REL);
            hia_look();
        }
    }
    // rows [dst, dst + n) of the pool are about to be written from outside a step
    void hia_touch_rows(int dst, int n) {
        if (!hia_on || n <= 0) return;
        for (int s = 0; s < S; s++)
            if (dst + n > sbase[s] && dst < sbase[s] + std::max(hia_ix[s], hia_dix[s]) * HA_CHUNK) hia_touch(s, std::max(0, dst - sbase[s]), true);
    }
    // a step of G rows of a slot from position p is about to run: its bucket (part of the graph keys)
    int hia_step(int sl, int p, int G) {
        const int b = hia_bucket(sl, p, G);
        if (b) hia_ix[sl] = std::max(hia_ix[sl], (p + G - HIA_NEAR) / HA_CHUNK);
        return b;
    }
    // the same for a row step (the row table is filled)
    void hia_rows_step(int k) {
        hia_seg.clear();
        hia_any = false;
        hia_all = true;
        for (int j = 0; hia_on && j < nseg_h; j++) {
            const int r0 = HRT[RT_FIRST + j], G = (j + 1 < nseg_h ? HRT[RT_FIRST + j + 1] : k) - r0, sl = HRT[RT_SLOT + r0];
            const int b = hia_step(sl, rpos_h[r0], G);
            hia_seg.push_back({sl, r0, G, rpos_h[r0], b});
            hia_any |= b > 0;
            hia_all &= b > 0;
            for (int i = 0; i < G; i++) hia_of_row[r0 + i] = b > 0;
        }
        if (!hia_any) std::fill(hia_of_row, hia_of_row + MROW, false);
    }
    void hia_alloc() {
        if (!hia_want() || !nkvA()) return;
        if (tpc && tpc->per_dev[dev] > 1) {
            fprintf(stderr, "[ink] indexed attention (HIA) is not used: it needs one rank per card\n");
            return;
        }
        const size_t before = dev_free_();
        int n = 0;
        for (int a = 0; a < NAPP; a++) hia_slot[a] = L[a < NL ? a : LOOP0 + (a - NL) % (LOOP1 - LOOP0)].full ? n++ : -1;
        hia_L.resize(n);
        hia_nfull = n;
        std::lock_guard<std::mutex> lk(hia_mx());
        for (auto& x : hia_L) ICHECK(ha_init(x, nkvA(), POOL, false, !hia_ram), "INK_HIA: no memory for the index");
        if (dr_on && dsko(1) == SKO_G) ICHECK(ha_init(hia_D, nkvA(), POOL + DB, false, !hia_ram), "INK_HIA: no memory for the drafter's index");
        auto paged = [&](ha_layer& x) {
            const size_t per = (size_t)ha_subs() * 136;
            aux_add(x.H * x.cap[0] * per, x.cap[0] * per, per, x.H, x.sub);
        };
        for (auto& x : hia_L)
            if (hia_ram) paged(x);
        if (hia_ram && hia_D.state) paged(hia_D);
        hia_inram.assign(S, false);
        hia_ix.assign(S, 0);
        hia_dix.assign(S, 0);
        if (S > 1) {
            auto states = [&](ha_layer& x) {
                ICHECK(x.sub, "INK_HIA: several slots need HIATTN_SUBS");
                CU(cudaFree(x.state));
                CU(cudaMalloc(&x.state, S * sizeof(ha_state)));
                CU(cudaMemset(x.state, 0, S * sizeof(ha_state)));
            };
            for (auto& x : hia_L) states(x);
            if (hia_D.state) states(hia_D);
        }
        int om = 0, rm = 0;
        const long long most = (long long)(POOL + DB + 255) / 256 * 256;
        for (int G = 1; G <= VR + 1; G++) {
            const HiaSizes z = G <= VR ? hia_sizes(G) : hia_dsizes();
            for (int i = 0; i < 4; i++) {
                const ha_lay& B = ha_bound(most, 1, z.read[i], true, HIA_NEAR, z.open[i]);
                hia_wmax = std::max(hia_wmax, (B.N + 15) / 16 * 16);
                hia_pmax = std::max(hia_pmax, B.parts);
                om = std::max(om, z.open[i]);
                rm = std::max(rm, z.read[i]);
            }
        }
        const HiaSizes zp = hia_psizes();
        hia_nm = (ha_bound(most, 1, zp.read[0], true, REL + HIA_PIECE, zp.open[0]).N + 31) / 16 * 16;
        hia_space_make(hia_W[0], std::max(om, zp.open[0]), std::max(rm, zp.read[0]), std::max(VR, HIA_PQ) * GQ, std::max(hia_wmax, hia_nm));
        if (pfx && hia_pmin != INT_MAX) {
            for (int j = 1; pf2 && j < pfk; j++) hia_space_make(hia_W[j], zp.open[0], zp.read[0], HIA_PQ * GQ, hia_nm);
            const size_t np = ch / HIA_PIECE + PFK_MAX + 1, ns = np * nkvA() * hia_nm;
            hia_play = (ha_lay*)dmalloc(np * sizeof(ha_lay), &dev_bytes);
            hia_prow = (int*)dmalloc(ns * 4, &dev_bytes);
            hia_pbias = (float*)dmalloc(ns * 4, &dev_bytes);
            CU(cudaFuncSetAttribute(pf::k_hia_pattn<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::PA_SMEM));
            CU(cudaFuncSetAttribute(pf::k_hia_pattn<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::PA_SMEM));
        }
        ICHECK(hia_pmax <= HIA_PARTS, "INK_HIA: a list of %d rows", hia_wmax);
        const size_t qv = (size_t)nkvA() * VR * GQ;
        hia_w = (float*)dmalloc(qv * hia_wmax * 4, &dev_bytes);
        hia_part = (float*)dmalloc(qv * hia_pmax * HD * 4, &dev_bytes);
        hia_meta = (float2*)dmalloc(qv * hia_pmax * 8, &dev_bytes);
        hia_on = true;
        if (hia_ram) {
            for (int k = 0; k < 2; k++)
                for (auto& I : hia_L) k_hia_home<<<32, 256, 0, st>>>(I.map[k], (int)(I.capacity / ha_pool_item(k)), I.H, 0, (int)(I.capacity / ha_pool_item(k)), -2);
            hia_ensure(cur, std::max(ch, (int)MROW) + REL);
        }
        if (!tps || sh.rank == 0)
            fprintf(stderr, "[ink] indexed attention (HIA) is on in %d full applications (%.2f GB): in long contexts the replies are close to those of "
                            "full attention, not identical; INK_HIA=0 turns it off\n", n, (before - dev_free_()) / 1e9);
    }
    static size_t dev_free_() {
        size_t f = 0, t = 0;
        CU(cudaMemGetInfo(&f, &t));
        return f;
    }
    // work space for up to `open` chunks opened, `read` clusters read and qv query vectors per KV head
    void hia_space_make(ha_space& W, int open, int read, int qv, int nmax) {
        const size_t HK = nkvA(), per = HA_CHUNK / HA_CLUSTER;
        W.kmax = std::max(open * (int)per, read);
        W.xmax = std::max(W.kmax, (int)((POOL + DB) / HA_CHUNK + 16) / 16 * 16);
        W.nmax = nmax;
        W.lays = (ha_lay*)dmalloc(4 * MROW * sizeof(ha_lay), &dev_bytes);
        W.lists = (int*)dmalloc((HA_MAXL + 1) * HK * W.kmax * 4, &dev_bytes);
        W.logits = (float*)dmalloc(HK * W.xmax * qv * 4, &dev_bytes);
        W.mass = (float*)dmalloc(HK * W.xmax * 4, &dev_bytes);
        W.rows = (int*)dmalloc(HK * nmax * 4, &dev_bytes);
        W.bias = (float*)dmalloc(HK * nmax * 4, &dev_bytes);
        W.listed = (float*)dmalloc(HK * nmax * 4, &dev_bytes);
        W.stats = (float2*)dmalloc(HK * qv * HA_PARTS * 8, &dev_bytes);
        W.gbins = (int*)dmalloc(HK * HA_BINS * 4, &dev_bytes);
        W.end = nullptr;
        W.w = W.part = W.qr = nullptr;
        W.meta = nullptr;
    }
    // once per step, after the positions are on the device
    void hia_plan(int T) {
        if (!hia_on) return;
        if (vR) {
            for (size_t z = 0; z < hia_seg.size(); z++) {
                const HiaSeg& g = hia_seg[z];
                if (g.b) k_hia_plan<<<1, 32, 0, st>>>(DRT + g.r0, g.G, hia_W[0].lays + 4 * z, hia_sizes(g.G), HIA_NEAR);
            }
        } else if (T == 1 && hia_step(cur, pos, T)) k_hia_plan<<<1, 32, 0, st>>>(dpos, T, hia_W[0].lays, hia_sizes(T), HIA_NEAR);
    }
    ha_rows hia_rows(const void* base, size_t row, size_t cap, const half* sum, const ha_layer& I) const {
        return {(const char*)base + (size_t)kv0A() * cap * row, row, cap * row, sum, I.total, I.capacity, false, 0};
    }
    // the index of one application brought up to date, the choice of G rows, attention over it
    void hia_run(const ha_layer& I, const ha_rows& K, const ha_rows& Vr, ha_pool* Pl, int li, int b, int G, int near, int read, int open, A_hia A) {
        const int HK = nkvA();
        const long long room = (I.capacity + 255) / 256 * 256;
        const ha_lay* B;
        {
            std::lock_guard<std::mutex> lk(hia_mx());
            B = &ha_bound(std::min((long long)b * HIA_GRAN, room), 1, read, true, near, open);
        }
        const ha_lay* lay = hia_W[0].lays + li;
        ha_prof prof(st);
        ha_build<<<64, HA_BLOCK, 0, st>>>(K, Vr, ha_tree_of(I), I.state, lay, HK, ha_fake{}, Pl ? Pl->state : nullptr);
        prof.lap("index");
        ha3::ha_choose_all(st, hia_W[0], I, K, Vr, Pl, lay, *B, 1, {A.Q + (size_t)kv0A() * GQ * HD, QD, G}, 2, 1.f / sqrtf((float)HD), HK, prof);
        A.K = K;
        A.V = Vr;
        A.lay = lay;
        A.rows = hia_W[0].rows;
        A.bias = hia_W[0].bias;
        A.w = hia_w;
        A.part = hia_part;
        A.meta = hia_meta;
        A.G = G;
        A.kv0 = kv0A();
        A.nmax = hia_W[0].nmax;
        A.wmax = hia_wmax;
        k_hia_logits<<<dim3((B->N + 127) / 128, HK), 256, 0, st>>>(A);
        prof.lap("logits");
        k_hia_weighted<<<dim3(HK, B->parts), 256, 0, st>>>(A);
        prof.lap("weighted");
        k_hia_join<<<dim3(HK * GQ, G), 128, 0, st>>>(A);
        prof.lap("join");
        CU(cudaGetLastError());
    }
    // rows g of a step, li = their place in the step (one step may hold several slots); s: the application's state of slot 0
    void hia_attn_seg(const Layer& y, const AppState& s, int a, const HiaSeg& g, int li, const int* posp) {
        const ha_layer I = hia_view(hia_L[hia_slot[a]], g.sl);
        const int grp = hia_slot[a] * 4 / hia_nfull;
        const HiaSizes z = hia_sizes(g.G);
        const size_t r = g.r0, ko = (size_t)sbase[g.sl] * HD;
        ha_rows K = hia_rows(s.K + ko, HD * 2, s.cap, I.sk, I), Vr = hia_rows(s.V + ko, HD * 2, s.cap, I.sv, I);
        K.bf16 = Vr.bf16 = true;
        A_hia A{Qf + r * QD, Rf + r * NQ * DREL, y.projT, Sf + r * NQ, P + r * y.NP, AO + r * QD, posp + r};
        A.ldp = y.NP;
        hia_rows_pool(K, Vr, I, hia_pool, g.sl);
        hia_run(I, K, Vr, hia_pool, 4 * li + grp, g.b, g.G, HIA_NEAR, z.read[grp], z.open[grp], A);
    }
    void hia_attn(const Layer& y, int a) {
        ICHECK(hia_slot[a] >= 0, "INK_HIA: application %d", a);
        if (!vR) return hia_attn_seg(y, A0[a], a, {cur, 0, 1, pos, hia_bucket(cur, pos, 1)}, 0, dpos);
        for (size_t z = 0; z < hia_seg.size(); z++)
            if (hia_seg[z].b) hia_attn_seg(y, A0[a], a, hia_seg[z], (int)z, DRT);
    }
    // the drafter's global layer: the DB rows of the block see all keys up to the block's end
    std::vector<HiaSeg> hia_dseg;                 // the sequences of the drafter block being launched (r0 = the number)
    bool hia_dany = false;
    int cap_hia_d = 0;
    static HiaSizes hia_dsizes() {
        static const int read = getenv("INK_HIA_DREAD") ? atoi(getenv("INK_HIA_DREAD")) : 1024;
        static const int open = std::min(HA_OPEN_ROOM, getenv("INK_HIA_DOPEN") ? atoi(getenv("INK_HIA_DOPEN")) : 384);
        return {{read, read, read, read}, {open, open, open, open}};
    }
    int hia_dstep(int sl, int p, int z = 0) {     // as hia_step, for sequence z of a drafter block, at anchor p
        const int b = hia_D.state ? hia_bucket(sl, p, DB) : 0;
        if (!z) hia_dseg.clear(), hia_dany = false;
        hia_dseg.push_back({sl, z, DB, p, b});
        hia_dany |= b > 0;
        if (b) hia_dix[sl] = std::max(hia_dix[sl], (p + DB) / HA_CHUNK - 1);
        return b;
    }
    // da, ns, h0, nh, nk: the launch over all keys, used for the sequences without the index
    void hia_dattn(const A_dattn& da, int ns, int h0, int nh, int nk) {
        const HiaSizes z = hia_dsizes();
        for (const HiaSeg& g : hia_dseg) {
            const size_t i = g.r0, o = sbase[g.sl];
            if (!g.b) {
                A_dattn x = da;
                x.Q += i * DB * QD;
                x.anchor += i;
                if (x.dsl) x.dsl += i;
                k_dattnL<<<dim3(nk, ns, DB / 4), 128, 0, st>>>(x);
                k_dcomb<<<dim3(nh, DB), 128, 0, st>>>(DPM, DPL, DPA, ns, DAO + i * DB * QD, h0);
                continue;
            }
            const ha_layer I = hia_view(hia_D, g.sl);
            k_hia_plan<<<1, 32, 0, st>>>(dan + i, DB, hia_W[0].lays, z, 0);
            ha_rows K = hia_rows(DK[1] + o * HD, HD, dcap[1], I.sk, I), Vr = hia_rows(DV[1] + o * HD, HD, dcap[1], I.sv, I);
            K.scale_stride = Vr.scale_stride = dcap[1];
            K.scale = DKS[1] + (size_t)kv0A() * dcap[1] + o;
            Vr.scale = DVS[1] + (size_t)kv0A() * dcap[1] + o;
            A_hia A{DQ + i * DB * QD, nullptr, nullptr, nullptr, nullptr, DAO + i * DB * QD, dan + i};
            hia_run(I, K, Vr, nullptr, 0, g.b, DB, 0, z.read[0], z.open[0], A);
        }
    }
    // prompts: from INK_HIA_PPMIN cells on (INK_HIA_PP=0: never), INK_HIA_PPREAD clusters per piece
    static constexpr int HIA_PQ = 16;             // rows of a piece that choose
    int hia_pmin = getenv("INK_HIA_PP") && !atoi(getenv("INK_HIA_PP")) ? INT_MAX
                         : std::max(QF_GMAX, getenv("INK_HIA_PPMIN") ? atoi(getenv("INK_HIA_PPMIN")) : 49152);
    int hia_nm = 0;                               // entries of a piece's list at most
    ha_lay* hia_play = nullptr;
    int* hia_prow = nullptr;
    float* hia_pbias = nullptr;
    static HiaSizes hia_psizes() {
        static const int open = ha_open_of(0), read = std::min(open * (HA_CHUNK / HA_CLUSTER), getenv("INK_HIA_PPREAD") ? atoi(getenv("INK_HIA_PPREAD")) : 2048);
        return {{read, read, read, read}, {open, open, open, open}};
    }
    // T rows of a prompt (a sub-chunk) from position pos, their K / V already in the cache; false: attention over all keys
    bool hia_pattn(const Layer& y, const AppState& s, int l, int T) {
        const int a = (int)(&s - A);
        if (!hia_on || !y.full || pos < std::max(hia_pmin != INT_MAX && hia_inram[cur] ? 0 : hia_pmin, (int)QF_GMAX) || !hia_play || pcmp) return false;
        ICHECK(a >= 0 && a < NAPP && hia_slot[a] >= 0 && !pqfuse(y, T), "INK_HIA: prefill");
        const ha_layer I = hia_view(hia_L[hia_slot[a]], cur);
        const int HK = nkvA(), k0 = kv0A(), j = std::max(pf_half, 0), np = (T + HIA_PIECE - 1) / HIA_PIECE;
        const size_t i0 = (pf_r0 + HIA_PIECE - 1) / HIA_PIECE + j;   // the sub-chunks' lists lie one after the other
        const HiaSizes z = hia_psizes();
        ha_rows K = hia_rows(s.K, HD * 2, s.cap, I.sk, I), Vr = hia_rows(s.V, HD * 2, s.cap, I.sv, I);
        K.bf16 = Vr.bf16 = true;
        hia_rows_pool(K, Vr, I, hia_pool, cur);
        if (hia_pool) CU(cudaStreamWaitEvent(st, hia_pev, 0));   // one sub-chunk at a time uses the pool
        std::vector<ha_lay> B(np);
        for (int i = 0; i < np; i++) {
            const int m = std::min(T - i * HIA_PIECE, HIA_PIECE);
            ha_layout(pos + i * HIA_PIECE + m, 1, z.read[0], true, REL + m, z.open[0], B[i]);
            ha_set<<<1, 1, 0, st>>>(hia_play + i0 + i, B[i]);
        }
        hia_ix[cur] = std::max(hia_ix[cur], B[np - 1].older);
        ha_prof prof(st);
        ha_build<<<64, HA_BLOCK, 0, st>>>(K, Vr, ha_tree_of(I), I.state, hia_play + i0 + np - 1, HK, ha_fake{}, nullptr);
        prof.lap("p index");
        ha_space W = hia_W[j];
        W.nmax = hia_nm;
        for (int i = 0; i < np; i++) {
            const int m = std::min(T - i * HIA_PIECE, HIA_PIECE), stride = (m + HIA_PQ - 1) / HIA_PQ, first = (m - 1) % stride, G = (m - 1) / stride + 1;
            if (hia_pool) ha_pool_next<<<1, 1, 0, st>>>(hia_pool->state);
            W.rows = hia_prow + (i0 + i) * HK * hia_nm;
            W.bias = hia_pbias + (i0 + i) * HK * hia_nm;
            ha3::ha_choose_all(st, W, I, K, Vr, hia_pool, hia_play + i0 + i, B[i], 1,
                               {Qf + (size_t)(i * HIA_PIECE + first) * QD + (size_t)k0 * GQ * HD, (long long)stride * QD, G}, 2, 1.f / sqrtf((float)HD), HK, prof);
        }
        const A_hia_pf h{Qf, Rf, Sf, P, pcP(T, y) ? y.NPr : y.NP, pProjT[l], k0, HK, pos, T, AO, K, Vr, hia_play + i0,
                         hia_prow + i0 * HK * hia_nm, hia_pbias + i0 * HK * hia_nm, hia_nm, pcP(T, y) ? y.dg : 0};
        (hia_ram ? pf::k_hia_pattn<true> : pf::k_hia_pattn<false>)<<<dim3((T + 63) / 64, HK), 384, pf::PA_SMEM, st>>>(h);
        prof.lap("p attend");
        if (hia_pool) CU(cudaEventRecord(hia_pev, st));
        CU(cudaGetLastError());
        return true;
    }
