// The two paths of indexed attention in llama.cpp, for the HA_Q of the namespace this file is included in (see hiattn.cu).

static bool ha_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int n = q->ne[1], H = k->ne[2];
    const long long n_kv = k->ne[1];
    if (!ggml_cuda_hiattn_prompt_applies(k) || q->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        !ggml_is_contiguous(dst) || mask->ne[1] < n) {
        return false;
    }
    float scale;
    memcpy(&scale, (const float *) dst->op_params, sizeof(float));
    ha_layer * Lp = ha_layer_for(ctx.device, k, n_kv, H);
    if (!Lp) return false;
    ha_layer & L = *Lp;
    cudaStream_t st = ctx.stream();
    ha_space & S = ha_space_for(ctx.device, H, L.capacity);
    static bool told = false;
    if (!told && !ha_measuring) {
        fprintf(stderr, "hiattn: prompts indexed from %lld cells\n", ha_now->pp_min());
        told = true;
    }

    // the cells the first and the last query see, once per ubatch (at its first, lowest layer): the queries must be
    // consecutive cells of one sequence
    struct ha_seen { int layer = 1 << 30, turn = -1; const void * mask = nullptr; long long n_kv = 0; int n = 0, ends[2] = {0, 0}; };
    static std::map<int, ha_seen> seen;
    ha_seen & E = seen[ctx.device];
    const int at_layer = ha_layer_of(k);
    if (at_layer < 0 || at_layer <= E.layer || E.turn != ha_turns || mask->data != E.mask || n_kv != E.n_kv || n != E.n) {
        CUDA_CHECK(cudaMemsetAsync(S.end, 0, 2 * sizeof(int), st));
        for (int e = 0; e < 2; e++)
            ha_end<<<ha_blocks(n_kv, HA_BLOCK), HA_BLOCK, 0, st>>>((const half *)((const char *) mask->data + (e ? n - 1 : 0) * mask->nb[1]),
                                                                   (int) n_kv, S.end + e);
        CUDA_CHECK(cudaMemcpyAsync(E.ends, S.end, sizeof(E.ends), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        E.mask = mask->data;
        E.turn = ha_turns;
        E.n_kv = n_kv;
        E.n = n;
    }
    E.layer = at_layer;
    S.mask = nullptr;                           // the next generated token asks for its end again
    const int ends[2] = {E.ends[0], E.ends[1]};
    if (ends[1] - ends[0] != n - 1 || ends[0] < 1) return false;
    const int cell0 = ends[0] - 1;              // the cell of query 0

    const int group = ha_group_of(k);
    const int kread = ha_pp_kread_of(group);
    static const int queries = std::max(1, std::min(HA_GMAX, getenv("HIATTN_PP_QUERIES") ? atoi(getenv("HIATTN_PP_QUERIES")) : HA_GMAX));
    ha_rows K = {(const char *) k->data, k->nb[1], k->nb[2], L.sk, L.total, L.capacity, k->type == GGML_TYPE_Q8_0, ha_rot_of(q)};
    ha_rows V = {(const char *) v->data, v->nb[1], v->nb[2], L.sv, L.total, L.capacity, v->type == GGML_TYPE_Q8_0, 0};
    ha_pool * P = L.map[0] && H <= HA_POOL_HMAX ? ha_pool_for(ctx.device, K.q8, V.q8) : nullptr;
    if (P) {
        ha_pool_attach(K, *P, 0, L.map[0], L.capacity);
        ha_pool_attach(V, *P, 1, L.map[1], L.capacity);
    }
    L.planes.attach(K, 0);
    L.planes.attach(V, 1);
    ha_attach_folded(K, k->data);
    const ha_tree T = ha_tree_of(L);
    ha_lay * lay = S.lays + 63;                 // not a layer's: the next generated token makes its own layouts
    S.layer = 1 << 30;
    ha_prof prof(st);

    // scratch for the chosen rows and their mask, grown as needed
    struct ha_scratch { void * p = nullptr; size_t size = 0; };
    static std::map<int, ha_scratch> scratches;
    ha_scratch & R = scratches[ctx.device];

    // near for the first query of a piece as well, which is up to a chunk before its end
    const int near = std::max({dst->src[6] ? (int) dst->src[6]->ne[0] - 1 : 0, ggml_get_op_params_i32(dst, 6), ha_near_min()});
    bool built = false;
    for (int t0 = 0; t0 < n;) {
        const int c = cell0 + t0, m = std::min(n - t0, HA_CHUNK - c % HA_CHUNK), end = c + m;
        const int older = c / HA_CHUNK - 1;
        float * out = (float *) dst->data + (long long) t0 * dst->nb[2] / sizeof(float);
        ha_lay B;
        ha_layout(end, older > 0 ? ha_levels_used(L, older) : 1, kread, ha_one_rest(), near > 0 ? near + HA_CHUNK : 0, ha_open_of(group), B);
        if (end < ha_now->pp_min() || older <= 0 || B.older <= 0) {
            // full attention for this piece
            ha_restore(k->data, st);
            ha_unfold_from(k->data, 0, st);
            K.folded = 0;
            ggml_tensor qv = ha_tensor(q->type, (char *) q->data + t0 * q->nb[1], {q->ne[0], m, q->ne[2], 1}, {q->nb[0], q->nb[1], q->nb[2], q->nb[3]});
            ggml_tensor kv = *k, vv = *v;
            ggml_tensor mv = ha_tensor(GGML_TYPE_F16, (char *) mask->data + t0 * mask->nb[1], {mask->ne[0], m, 1, 1},
                                       {mask->nb[0], mask->nb[1], mask->nb[1] * m, mask->nb[1] * m});
            ggml_tensor ov = ha_tensor(GGML_TYPE_F32, out, {dst->ne[0], dst->ne[1], m, 1}, {dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[2] * m});
            // the piece's rows of the bias and its index
            const ggml_tensor * b = dst->src[6], * bi = dst->src[7];
            ggml_tensor bv, iv;
            if (b) {
                bv = ha_tensor(b->type, (char *) b->data + t0 * b->nb[2], {b->ne[0], b->ne[1], m, 1}, {b->nb[0], b->nb[1], b->nb[2], b->nb[2] * m});
                iv = ha_tensor(bi->type, (char *) bi->data + t0 * bi->nb[1], {bi->ne[0], m, 1, 1}, {bi->nb[0], bi->nb[1], bi->nb[1] * m, bi->nb[1] * m});
            }
            ha_flash(ctx, dst, &qv, &kv, &vv, &mv, &ov, dst->src[4], b ? &bv : nullptr, b ? &iv : nullptr);
            t0 += m;
            continue;
        }
        const int used = ha_levels_used(L, older);
        if (!built) {
            // all chunks the ubatch needs at once, up to those of its last piece: one at a time leaves most of the GPU idle. A
            // piece still sees only the chunks of its own layout, and the summaries of a chunk depend on its cells alone
            const int last = cell0 + n - 1, before = last / HA_CHUNK - 1;
            ha_lay A;
            ha_layout(last + 1, before > 0 ? ha_levels_used(L, before) : 1, kread, ha_one_rest(), near > 0 ? near + HA_CHUNK : 0, ha_open_of(group), A);
            ha_set<<<1, 1, 0, st>>>(lay, A.older > B.older ? A : B);
            ha_build_launch(st, K, V, T, L.state, lay, H, P ? P->state : nullptr);
        }
        ha_set<<<1, 1, 0, st>>>(lay, B);
        if (built && P) ha_build_launch(st, K, V, T, L.state, lay, H, P->state);     // builds nothing, but the pool counts the pieces
        built = true;
        prof.lap("index");

        // evenly spaced tokens of the piece, with its last one: a question can be short, and its last tokens look things up
        const int stride = (m + queries - 1) / queries, first = (m - 1) % stride, G = (m - 1) / stride + 1;
        const ha_queries Q = {(const float *)((const char *) q->data + (t0 + first) * q->nb[1]), (long long)(stride * q->nb[1] / sizeof(float)), G};
        ha_choose_all(st, S, L, K, V, P, lay, B, used, Q, ha_rest_mode(), scale, H, prof);
        if (getenv("HIATTN_DUMP_PP")) {   // the clusters the prompt reads, for the offload study
            static FILE * f = fopen(getenv("HIATTN_DUMP_PP"), "wb");
            ha_lay hl;
            CUDA_CHECK(cudaMemcpyAsync(&hl, lay, sizeof(hl), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<int> ids((size_t) H * S.kmax), chunks((size_t) H * S.kmax);
            CUDA_CHECK(cudaMemcpyAsync(ids.data(), S.lists + (long long) HA_C * H * S.kmax, ids.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(chunks.data(), S.lists, chunks.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            const int head[7] = {at_layer, H, hl.read, hl.lo_cell, hl.par[HA_C], 2, end};
            fwrite(head, sizeof(int), 7, f);
            for (int h = 0; h < H; h++) fwrite(ids.data() + (size_t) h * S.kmax, sizeof(int), hl.read, f);
            for (int h = 0; h < H; h++) fwrite(chunks.data() + (size_t) h * S.kmax, sizeof(int), hl.par[HA_C], f);
            fflush(f);
        }

        // the chosen rows, their mask, flash attention, and the result into place; with a bias or sinks each query head
        // has its own mask, and the sinks take one more row
        const ggml_tensor * eb = dst->src[6], * sk = dst->src[4];
        const bool per_q = eb || sk;
        const int Lr = (B.N + (sk ? 1 : 0) + 255) / 256 * 256;
        const size_t rows_bytes = (size_t) H * Lr * 128 * sizeof(half), mask_bytes = (size_t) H * (per_q ? HA_Q : 1) * m * Lr * sizeof(half);
        const size_t out_bytes = (size_t) H * m * HA_Q * 128 * sizeof(float), need = 2 * rows_bytes + mask_bytes + out_bytes;
        if (R.size < need) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaFree(R.p);
            CUDA_CHECK(cudaMalloc(&R.p, need));
            R.size = need;
        }
        half * kp = (half *) R.p, * vp = (half *)((char *) R.p + rows_bytes), * mp = (half *)((char *) R.p + 2 * rows_bytes);
        float * op = (float *)((char *) R.p + 2 * rows_bytes + mask_bytes);
        ha_gather<<<ha_blocks((long long) H * Lr * 16, HA_BLOCK), HA_BLOCK, 0, st>>>(K, V, S.rows, S.bias, lay, kp, vp, H, S.nmax, Lr);
        if (per_q) {
            ha_ebias E = ha_ebias_of(dst);
            if (eb) {
                E.table += t0 * eb->nb[2] / sizeof(float);
                E.idx += t0 * dst->src[7]->nb[1] / sizeof(int);
            }
            ha_gather_mask_q<<<ha_blocks((long long) H * HA_Q * m * Lr / 8, HA_BLOCK), HA_BLOCK, 0, st>>>(S.rows, S.bias, lay, mp, H, HA_Q,
                S.nmax, Lr, m, c, L.capacity, E, eb ? eb->nb[2] / sizeof(float) : 0, eb ? dst->src[7]->nb[1] / sizeof(int) : 0,
                sk ? (const float *) sk->data : nullptr);
        } else {
            ha_gather_mask<<<ha_blocks((long long) H * m * Lr / 8, HA_BLOCK), HA_BLOCK, 0, st>>>(S.bias, lay, mp, H, S.nmax, Lr, m, c);
        }
        prof.lap("gather");
        ggml_tensor qv = ha_tensor(q->type, (char *) q->data + t0 * q->nb[1], {128, m, HA_Q, H}, {q->nb[0], q->nb[1], q->nb[2], HA_Q * q->nb[2]});
        const size_t rs = 128 * sizeof(half);
        ggml_tensor kv = ha_tensor(GGML_TYPE_F16, kp, {128, Lr, 1, H}, {sizeof(half), rs, rs * Lr, rs * Lr});
        ggml_tensor vv = ha_tensor(GGML_TYPE_F16, vp, {128, Lr, 1, H}, {sizeof(half), rs, rs * Lr, rs * Lr});
        const int mq = per_q ? HA_Q : 1;
        ggml_tensor mv = ha_tensor(GGML_TYPE_F16, mp, {Lr, m, mq, H}, {sizeof(half), Lr * sizeof(half), Lr * sizeof(half) * m, Lr * sizeof(half) * m * mq});
        ggml_tensor ov = ha_tensor(GGML_TYPE_F32, op, {128, HA_Q, m, H}, {sizeof(float), 128 * sizeof(float), 128 * HA_Q * sizeof(float),
                                                                          128 * HA_Q * sizeof(float) * m});
        ha_flash(ctx, dst, &qv, &kv, &vv, &mv, &ov);
        ha_put<<<ha_blocks((long long) H * m * HA_Q * 128, HA_BLOCK), HA_BLOCK, 0, st>>>(op, out, H, m);
        prof.lap("attend");
        t0 += m;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static bool ha_token(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const long long min_cells = ha_now->gen_min();
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float scale;
    memcpy(&scale, (const float *) dst->op_params, sizeof(float));
    const int H = k->ne[2];
    const long long n_kv = k->ne[1];
    cudaStream_t st = ctx.stream();
    static bool told = false;
    if (!told && !ha_measuring) {
        fprintf(stderr, "hiattn: indexed attention in use from %lld cells\n", min_cells);
        told = true;
    }

    // Nothing here depends on the end of the context, which only the device knows: the launches are the same for every
    // token of a cache view (n_kv cells), so that CUDA graphs can replay them.
    ha_layer * Lp = ha_layer_for(ctx.device, k, n_kv, H);
    if (!Lp) return false;
    ha_layer & L = *Lp;
    ha_rows K = {(const char *) k->data, k->nb[1], k->nb[2], L.sk, L.total, L.capacity, k->type == GGML_TYPE_Q8_0, ha_rot_of(q)};
    ha_rows V = {(const char *) v->data, v->nb[1], v->nb[2], L.sv, L.total, L.capacity, v->type == GGML_TYPE_Q8_0, 0};
    ha_pool * P = L.map[0] && H <= HA_POOL_HMAX ? ha_pool_for(ctx.device, K.q8, V.q8) : nullptr;
    if (P) {
        ha_pool_attach(K, *P, 0, L.map[0], L.capacity);
        ha_pool_attach(V, *P, 1, L.map[1], L.capacity);
    }
    L.planes.attach(K, 0);
    L.planes.attach(V, 1);
    ha_attach_folded(K, k->data);

    // the layouts depend on the group of the layer only: one slot per group, the last for an unknown layer
    const int at_layer = ha_layer_of(k), group = ha_group_of(k);
    const int slot = group >= 0 ? group : 4;
    const int kread = ha_kread_of(group);
    if (getenv("HIATTN_PROF")) {
        static unsigned long long seen = 0;
        if (at_layer >= 0 && at_layer < 64 && !(seen >> at_layer & 1)) {
            seen |= 1ull << at_layer;
            fprintf(stderr, "hiattn: layer %d reads %d clusters\n", at_layer, kread);
        }
    }

    // levels: up to the first that fits the budget at the longest end of this view (one more than needed is harmless:
    // its nodes are all opened)
    const int used = ha_levels_used(L, (n_kv - 1) / HA_CHUNK - 1);
    // read exactly: the cells the bias tells apart, and the cells the op asks for (ggml_flash_attn_ext_set_near)
    const int near = std::max({dst->src[6] ? (int) dst->src[6]->ne[0] - 1 : 0, ggml_get_op_params_i32(dst, 6), ha_near_min()});
    const ha_lay & B = ha_bound(n_kv, used, kread, ha_one_rest(), near, ha_open_of(group));
    ha_space & S = ha_space_for(ctx.device, H, L.capacity);
    const ha_lay * lay = S.lays + slot;

    ha_prof prof(st);
    // the end of the context and the layouts of all layers, once per graph (at its first, lowest layer)
    if (at_layer < 0 || at_layer <= S.layer || mask->data != S.mask || n_kv != S.n_kv) {
        ha_kreads kr;
        for (int i = 0; i < 64; i++) {
            const int of = i < 4 ? i : -1;
            kr.k[i] = ha_kread_of(of);
            kr.open[i] = ha_open_of(of);
        }
        CUDA_CHECK(cudaMemsetAsync(S.end, 0, sizeof(int), st));
        ha_end<<<ha_blocks(n_kv, HA_BLOCK), HA_BLOCK, 0, st>>>((const half *) mask->data, (int) n_kv, S.end);
        ha_plan<<<1, 64, 0, st>>>(S.end, S.lays, used, kr, ha_one_rest(), near);
        S.mask = mask->data;
        S.n_kv = n_kv;
    }
    S.layer = at_layer;
    prof.lap("end");

    ha_build_launch(st, K, V, ha_tree_of(L), L.state, lay, H, P ? P->state : nullptr);
    prof.lap("index");

    const float * qd = (const float *) q->data;
    ha_choose_all(st, S, L, K, V, P, lay, B, used, {qd, 0, 1}, ha_rest_mode(), scale, H, prof);
    ha_row_logits<<<ha_blocks((long long) H * ((B.N + 15) / 16), HA_BLOCK / 32), HA_BLOCK, 0, st>>>(qd, K, S.rows, S.bias, S.w, H, lay,
                                                                                                    S.nmax, scale, ha_ebias_of(dst));
    prof.lap("rowdots");
    if (getenv("HIATTN_DUMP")) {   // the clusters read and their attention, for the offload study (needs HIATTN_NOGRAPH=1)
        static FILE * f = fopen(getenv("HIATTN_DUMP"), "wb");
        ha_lay hl;
        CUDA_CHECK(cudaMemcpyAsync(&hl, lay, sizeof(hl), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        // per head: the clusters read (values), the chunks opened (keys scanned), then each read cluster's share of the
        // attention (softmax mass of its rows, averaged over the head's queries)
        std::vector<int> ids((size_t) H * S.kmax), chunks((size_t) H * S.kmax);
        std::vector<float> lg((size_t) H * HA_Q * S.nmax);
        CUDA_CHECK(cudaMemcpyAsync(ids.data(), S.lists + (long long) HA_C * H * S.kmax, ids.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(chunks.data(), S.lists, chunks.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(lg.data(), S.w, lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        const int head[6] = {at_layer, H, hl.read, hl.lo_cell, hl.par[HA_C], 1};
        fwrite(head, sizeof(int), 6, f);
        for (int h = 0; h < H; h++) fwrite(ids.data() + (size_t) h * S.kmax, sizeof(int), hl.read, f);
        for (int h = 0; h < H; h++) fwrite(chunks.data() + (size_t) h * S.kmax, sizeof(int), hl.par[HA_C], f);
        std::vector<float> mass(hl.read);
        for (int h = 0; h < H; h++) {
            std::fill(mass.begin(), mass.end(), 0.0f);
            for (int a = 0; a < HA_Q; a++) {
                const float * l = lg.data() + (size_t) (h * HA_Q + a) * S.nmax;
                float m = -INFINITY;
                for (int x = 0; x < hl.N; x++) m = std::max(m, l[x]);
                double z = 0;
                for (int x = 0; x < hl.N; x++) z += l[x] > HA_OUT ? std::exp(l[x] - m) : 0;
                for (int y = 0; y < hl.read * HA_CLUSTER; y++) {
                    const float v = l[hl.tokens_at + y];
                    if (v > HA_OUT) mass[y / HA_CLUSTER] += (float) (std::exp(v - m) / z / HA_Q);
                }
            }
            fwrite(mass.data(), sizeof(float), hl.read, f);
        }
        fflush(f);
    }
    GGML_ASSERT(B.parts <= 1024);
    const auto weighted = ha_plain(V) ? ha_weighted<true> : ha_weighted<false>;
    weighted<<<dim3(H, B.parts), HA_BLOCK, 0, st>>>(V, S.rows, S.w, S.part, S.meta, lay, S.nmax, 128);
    ha_join<<<H * HA_Q, 128, 0, st>>>(S.part, S.meta, (float *) dst->data, lay, dst->src[4] ? (const float *) dst->src[4]->data : nullptr);
    prof.lap("weighted");
    CUDA_CHECK(cudaGetLastError());
    return true;
}

