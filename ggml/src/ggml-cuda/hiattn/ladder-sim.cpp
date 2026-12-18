// Replays HIATTN_DUMP / HIATTN_DUMP_PP traces through ha_ladder (ladder.h) with pseudo capacities, and reports the
// fetches, pauses, writes to the SSD and the attention on items that are coarse or pruned.
// usage: ladder-sim DUMP [vram= ram= ssd= (MB)] [low= ram_low= ssd_low=] [gap=] [uma=1] [pp=PP_DUMP] [fmt=6]
//        [pcie=25 ssdbw=3 (GB/s)] [lat=80 (us)] [lag=1 (key_lag)] [back= (lower_back)] [writes= (MB to the SSD at most)] [check=1]
#include "ladder.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>

using namespace ha_ladder;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s DUMP [key=value ...]\n", argv[0]); return 1; }
    std::unordered_map<std::string, std::string> a;
    for (int i = 2; i < argc; i++) { const char * e = strchr(argv[i], '='); if (e) a[std::string(argv[i], e - argv[i])] = e + 1; }
    auto num = [&](const char * k, double d) { return a.count(k) ? atof(a[k].c_str()) : d; };
    const double MB = 1e6;
    const double cap[3] = {num("vram", 24000) * MB, num("ram", 1e6) * MB, num("ssd", 1e7) * MB}, other[3] = {0, 0, 0};
    const double pcie = num("pcie", 25) * 1e9, ssdbw = num("ssdbw", 3) * 1e9, lat = num("lat", 80) * 1e-6;
    config C;
    C.low[0] = num("low", 160) * MB;
    C.low[1] = num("ram_low", C.low[0] / MB) * MB;
    C.low[2] = num("ssd_low", C.low[0] / MB) * MB;
    C.gap = num("gap", 0.08);
    C.uma = num("uma", 0) > 0;
    C.key_lag = (int) num("lag", 1);
    C.lower_back = (int) num("back", 0);
    C.ssd_writes = num("writes", 1e24) * MB;
    const bool check = num("check", 0) > 0;
    const int words = (int) num("fmt", 6);

    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    struct Rec { int layer, H, read, lo, chunks; std::vector<int> ids, ch; std::vector<float> w; };
    std::vector<Rec> recs;
    int hd[6] = {0, 0, 0, 0, 0, 0};
    while (fread(hd, sizeof(int), words, f) == (size_t) words) {
        Rec r{hd[0], hd[1], hd[2], hd[3], hd[4], {}, {}, {}};
        r.ids.resize((size_t) r.H * r.read);
        r.ch.resize((size_t) r.H * r.chunks);
        if (fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size() || fread(r.ch.data(), 4, r.ch.size(), f) != r.ch.size()) break;
        if (words == 6 && hd[5]) {
            r.w.resize((size_t) r.H * r.read);
            if (fread(r.w.data(), 4, r.w.size(), f) != r.w.size()) break;
        }
        recs.push_back(std::move(r));
    }
    fclose(f);
    // the indexed layers in order: a hybrid model has gaps (Inkling-2: 5, 11, 17, ...)
    std::map<int, int> rank;
    for (auto & r : recs) rank[r.layer] = 0;
    int L = 0;
    for (auto & it : rank) it.second = L++;
    for (auto & r : recs) r.layer = rank[r.layer];
    const int T = (int) recs.size() / L, H = recs[0].H, older = recs[0].lo / 128;
    const int maxchunk = older + T / 128 + 2;
    // cluster u of layer l, head h: key item 2c, value item 2c + 1
    auto cl = [&](int l, int h, long long u) { return ((size_t) l * H + h) * maxchunk * 16 + u; };

    ladder D(C);
    D.reserve(2 * cl(L, 0, 0));
    for (int c = 0; c < older; c++)
        for (int l = 0; l < L; l++)
            for (int h = 0; h < H; h++)
                for (int u = 0; u < 16; u++) {
                    const size_t x = cl(l, h, (long long) c * 16 + u);
                    D.add(2 * x, -older + c);
                    D.add(2 * x + 1, -older + c);
                }

    if (a.count("pp")) {
        FILE * g = fopen(a["pp"].c_str(), "rb");
        if (!g) { perror("pp"); return 1; }
        int ph[7];
        while (fread(ph, sizeof(int), 7, g) == 7) {
            const int Hh = ph[1], rd = ph[2], nch = ph[4], when = -older + ph[6] / 128;
            std::vector<int> ids((size_t) Hh * rd), ch((size_t) Hh * nch);
            if (fread(ids.data(), 4, ids.size(), g) != ids.size() || fread(ch.data(), 4, ch.size(), g) != ch.size()) break;
            if (!rank.count(ph[0])) continue;
            const int l = rank[ph[0]];
            for (int h = 0; h < Hh; h++) {
                for (int i = 0; i < rd; i++) {
                    const size_t x = cl(l, h, ids[(size_t) h * rd + i]);
                    if (D.at(2 * x + 1).live) D.read(2 * x + 1, when, true);
                }
                for (int i = 0; i < nch; i++)
                    for (int u = 0; u < 16; u++) {
                        const size_t x = cl(l, h, (long long) ch[(size_t) h * nch + i] * 16 + u);
                        if (D.at(2 * x).live) D.read(2 * x, when, true);
                    }
            }
        }
        fclose(g);
    }

    std::vector<action> acts;
    double s_ram = 0, s_ssd = 0, s_stall = 0, s_event = 0, pause_sum = 0, pause_max = 0;
    double mass[2] = {0, 0}, coarse[2] = {0, 0}, dropped[2] = {0, 0}, gone[2] = {0, 0};   // keys: by count, values: by attention
    double moved[5] = {0, 0, 0, 0, 0}, first_writes = 0;
    int counted = 0, pauses = 0;
    std::vector<double> per_token;
    for (int t = -1; t < T; t++) {
        D.plan(cap, other, acts);
        if (check && !D.consistent()) { fprintf(stderr, "the books are wrong at token %d\n", t); return 1; }
        double ev = 0;
        for (const action & x : acts) {
            const double b = x.what == MOVE_LOWER || x.what == DROP_LOWER ? D.lower(x.id) : D.upper(x.id);
            if (x.what == MOVE_LOWER || (x.what == MOVE_UPPER && x.to == RAM)) ev += b / pcie;
            if (x.written) ev += b / ssdbw;
            if (t >= 0) moved[x.what] += b;
        }
        if (t < 0) { first_writes = D.written(); continue; }
        if (!acts.empty()) { pause_sum += ev; pause_max = std::max(pause_max, ev); pauses++; }
        double fr = 0, fs = 0, ops = 0;
        for (int l = 0; l < L; l++) {
            const Rec & r = recs[(size_t) t * L + l];
            for (int h = 0; h < H; h++) {
                auto access = [&](size_t id, double w) {
                    const int v = id & 1;
                    const found was = D.read(id, t);
                    const bool back = was.lower == RAM && D.at(id).lower == VRAM;
                    if (t >= 8) {
                        mass[v] += w;
                        if (was.upper == GONE) gone[v] += w;
                        else if (was.lower == GONE) dropped[v] += w;
                        else if (was.lower == RAM && !back) coarse[v] += w;
                    }
                    if (was.upper == GONE) return;
                    if (was.upper == RAM) fr += D.upper(id);
                    if (was.upper == SSD) { fs += D.upper(id); ops++; }
                    if (back) fr += D.lower(id);
                };
                for (int i = 0; i < r.chunks; i++)
                    for (int u = 0; u < 16; u++) access(2 * cl(l, h, (long long) r.ch[(size_t) h * r.chunks + i] * 16 + u), 1);
                for (int i = 0; i < r.read; i++) {
                    const size_t at = (size_t) h * r.read + i;
                    access(2 * cl(l, h, r.ids[at]) + 1, r.w.empty() ? 1.0 / r.read : r.w[at]);
                }
            }
        }
        const double stall = (fr + (C.uma ? 0 : fs)) / pcie + fs / ssdbw + ops * lat / 32;
        if (t >= 8) { counted++; s_ram += fr; s_ssd += fs; s_stall += stall; s_event += ev; }
        per_token.push_back((stall + ev) * 1e3);
    }
    std::vector<double> sorted(per_token.begin() + std::min<size_t>(8, per_token.size()), per_token.end());
    std::sort(sorted.begin(), sorted.end());
    const double p99 = sorted.empty() ? 0 : sorted[(size_t) (0.99 * (sorted.size() - 1))];
    printf("  events VRAM %d RAM %d SSD %d (max stage %d %d %d); pauses %d, %.1f ms mean, %.1f ms max\n", D.events(0), D.events(1),
           D.events(2), D.max_stage(0), D.max_stage(1), D.max_stage(2), pauses, pauses ? pause_sum / pauses * 1e3 : 0.0, pause_max * 1e3);
    printf("  while decoding: lower planes to RAM %.0f MB, dropped %.0f MB, upper planes moved down %.0f MB, pruned %.0f MB; written to the SSD %.0f MB, before that %.0f MB\n",
           moved[MOVE_LOWER] / MB, moved[DROP_LOWER] / MB, moved[MOVE_UPPER] / MB, moved[PRUNE] / MB, (D.written() - first_writes) / MB, first_writes / MB);
    printf("vram %5.0f ram %6.0f ssd %6.0f lag %d back %d | fetch RAM %6.2f SSD %6.2f MB/token, stall %5.2f + events %5.2f ms/token, p99 %5.1f ms\n",
           cap[0] / MB, cap[1] / MB, cap[2] / MB, C.key_lag, C.lower_back, s_ram / counted / MB, s_ssd / counted / MB, s_stall / counted * 1e3,
           s_event / counted * 1e3, p99);
    for (int v = 1; v >= 0; v--)
        printf("  %s read: upper plane only %5.1f%% (lower in RAM), %5.1f%% (lower dropped), pruned %5.2f%%\n",
               v ? "values by attention," : "keys by count,       ", 100 * coarse[v] / mass[v], 100 * dropped[v] / mass[v], 100 * gone[v] / mass[v]);
    return 0;
}
