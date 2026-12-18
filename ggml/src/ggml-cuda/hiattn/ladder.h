// What indexed attention keeps where when memory runs short: plain C++, shared by engines and the trace simulator.
//
// Items are the keys or the values of one cluster (of one layer and head); key item 2c and value item 2c + 1 belong to
// cluster c. An item is 8 bits per number in two planes: the upper 4 bits with the scales, which are enough for a coarser
// read, and the lower 4 bits. A plane is in VRAM, in RAM, on SSD (upper only) or gone. Without its upper planes a cluster
// is pruned: its summary stands in for it.
// Rung (LRFU): 0 = never read, else 1 + floor(log2(reads)); reads of a prompt count as one read at most.
// Each store has its own event: when its free space (min(real, pseudo cap) - used by all) is below its low mark at a
// token boundary, its ladder runs until free space is low + gap * cap again. The two steps of an item in each store:
//   VRAM: lower plane to RAM, upper plane to RAM (one memory, uma: the steps of RAM instead)
//   RAM:  lower plane dropped, upper plane to SSD
//   SSD:  pruned, keys and values together (one step)
// Rungs are counted over what the store holds, empty ones skipped; at stage s the k-th held rung from the coldest has
// depth s - k. Steps are due at depths 1 and 3, those of keys key_lag later. The stage goes up when nothing is left to do
// and down at a boundary with room to spare.
// Closed clusters never change, so an upper plane is written to the SSD once: its copy there stays when it is read back.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace ha_ladder {

enum tier : uint8_t { VRAM, RAM, SSD, GONE };
enum op : uint8_t {
    MOVE_LOWER,     // to RAM
    DROP_LOWER,
    MOVE_UPPER,     // to RAM or SSD; written: the SSD has no copy yet
    DROP_COPY,      // the SSD's copy of an upper plane that is also in VRAM or RAM
    PRUNE,          // everything of both items of the cluster
};

struct config {
    double upper_bytes[2] = {8 * 72.0, 8 * 72.0};       // of a key item, of a value item
    double lower_bytes[2] = {8 * 64.0, 8 * 64.0};
    double low[3] = {160e6, 160e6, 160e6};              // event when free space is below
    double gap = 0.08;                                  // an event frees up to low + gap * cap
    double ssd_writes = 1e30;                           // bytes that may be written to the SSD in all; then it is pruned instead
    int key_lag = 1;                                    // how much deeper the stage must be for keys than for values
    bool uma = false;                                   // one memory: no RAM tier
    int lower_back = 0;                                 // a read brings the lower plane back from RAM: 0 never, 1 always, 2 if
                                                        // the item is now on a rung that keeps its lower plane in VRAM
};

struct item {
    uint8_t upper = VRAM, lower = VRAM, on_ssd = 0, live = 0;
    uint32_t reads = 0;
    int32_t last = 0;
};

// one thing for the engine to do, in order
struct action {
    uint32_t id;
    uint8_t what, from, to, written;
};

// what a read found: where the planes were. The engine waits for an upper plane on the SSD: what is there is read seldom, so
// to go on without it would be as if it were pruned
struct found { uint8_t upper, lower; };

class ladder {
public:
    explicit ladder(const config & c) : C(c) {}

    void reserve(size_t n) { if (it.size() < n) it.resize(n); }
    size_t size() const { return it.size(); }
    const item & at(size_t id) const { return it[id]; }
    double used(int k) const { return used_[k]; }
    double written() const { return written_; }
    int events(int k) const { return events_[k]; }
    int max_stage(int k) const { return max_stage_[k]; }
    double upper(size_t id) const { return C.upper_bytes[id & 1]; }
    double lower(size_t id) const { return C.lower_bytes[id & 1]; }

    // a new item, all of it in VRAM
    void add(size_t id, int t) {
        reserve(id + 1);
        item & x = it[id];
        if (x.live) return;
        x = item();
        x.live = 1;
        x.last = t;
        used_[VRAM] += upper(id) + lower(id);
    }

    // a read at token t (prompt: at most one read counts). The planes it takes are in VRAM afterwards in the books here
    found read(size_t id, int t, bool prompt = false) {
        item & x = it[id];
        if (!x.live) add(id, t);
        const found was = {x.upper, x.lower};
        if (prompt) {
            x.reads = std::max<uint32_t>(x.reads, 1);
            x.last = std::max(x.last, t);
            return was;
        }
        x.reads++;
        x.last = t;
        if (x.upper == GONE) return was;
        if (x.upper == RAM) used_[RAM] -= upper(id);
        if (x.upper != VRAM) { x.upper = VRAM; used_[VRAM] += upper(id); }
        if (returns(id)) { used_[RAM] -= lower(id); x.lower = VRAM; used_[VRAM] += lower(id); }
        return was;
    }

    // whether a read of the item now brings its lower plane back to VRAM
    bool returns(size_t id) const {
        const item & x = it[id];
        if (x.lower != RAM || C.uma || C.lower_back == 0) return false;
        return C.lower_back == 1 || stage[VRAM] - dense_[rung(x)] - (id & 1 ? 0 : C.key_lag) < 1;
    }

    // at a token boundary: cap[k] = min(real, pseudo) capacity, other[k] = bytes used by everything else
    void plan(const double cap[3], const double other[3], std::vector<action> & out) {
        out.clear();
        for (int k = VRAM; k <= SSD; k++) {
            if (C.uma && k == RAM) continue;
            const double target = C.low[k] + C.gap * cap[k];
            auto free_of = [&]() { return cap[k] - other[k] - used_[k]; };
            if (used_[k] <= 0) continue;
            if (free_of() >= C.low[k]) {
                if (stage[k] > 0 && free_of() > target) stage[k]--;
                continue;
            }
            events_[k]++;
            int dense[64];
            {
                bool held[64] = {false};
                for (size_t i = 0; i < it.size(); i++) if (holds(it[i], k)) held[rung(it[i])] = true;
                for (int r = 0, n = 0; r < 64; r++) { dense[r] = n; n += held[r]; }
                if (k == VRAM) std::copy(dense, dense + 64, dense_);
            }
            // for writes to the SSD; without room there an upper plane is pruned
            const double ssd_room = cap[SSD] - other[SSD] - C.low[SSD];
            while (free_of() < target) {
                std::vector<std::pair<double, uint32_t>> c;
                for (size_t i = 0; i < it.size(); i++)
                    if (holds(it[i], k) && step(i, k, dense)) c.push_back({rung(it[i]) * 1e10 + it[i].last, (uint32_t) i});
                if (c.empty()) {
                    if (stage[k] >= 300) break;
                    stage[k]++;
                    max_stage_[k] = std::max(max_stage_[k], stage[k]);
                    continue;
                }
                std::sort(c.begin(), c.end());
                for (auto & p : c) {
                    if (free_of() >= target) break;
                    // again: the item may be pruned by now
                    if (holds(it[p.second], k)) apply(p.second, k, step(p.second, k, dense), ssd_room, out);
                }
            }
        }
    }

    static int rung(const item & x) {
        if (x.reads == 0) return 0;
        int r = 1;
        for (uint32_t n = x.reads; n > 1; n >>= 1) r++;
        return std::min(r, 63);
    }

    // whether the books agree with the items and no item is in an impossible state
    bool consistent() const {
        double u[3] = {0, 0, 0};
        for (size_t i = 0; i < it.size(); i++) {
            const item & x = it[i];
            if (!x.live) continue;
            if (x.upper <= RAM) u[x.upper] += upper(i);
            if (x.lower <= RAM) u[x.lower] += lower(i);
            if (x.on_ssd) u[SSD] += upper(i);
            if (x.lower == SSD || (x.upper == SSD && !x.on_ssd)) return false;
            if (x.lower != GONE && x.upper > x.lower) return false;                  // the lower plane leaves first
            const size_t o = i ^ 1u;
            if (x.upper == GONE && (x.on_ssd || (o < it.size() && it[o].live && it[o].upper != GONE))) return false;
        }
        for (int k = 0; k < 3; k++) if (std::fabs(u[k] - used_[k]) > 1) return false;
        return true;
    }

private:
    static bool holds(const item & x, int k) {
        return x.live && (x.upper == k || x.lower == k || (k == SSD && x.on_ssd));
    }

    // the next step of item i in store k if it is due: 1 for the lower plane, 2 for the upper one, 0 none
    int step(size_t i, int k, const int * dense) const {
        const item & x = it[i];
        const int d = stage[k] - dense[rung(x)] - (i & 1 || k == SSD ? 0 : C.key_lag);
        if (k == SSD) return d >= 1 ? 2 : 0;
        if (x.lower == k) return d >= 1 ? 1 : 0;
        return d >= 3 ? 2 : 0;
    }

    void prune(size_t i, int k, std::vector<action> & out) {
        for (const size_t j : {i, i ^ 1}) {
            if (j >= it.size() || !it[j].live) continue;
            item & x = it[j];
            if (x.upper <= RAM) used_[x.upper] -= upper(j);
            if (x.lower <= RAM) used_[x.lower] -= lower(j);
            if (x.on_ssd) used_[SSD] -= upper(j);
            x.upper = x.lower = GONE;
            x.on_ssd = 0;
        }
        out.push_back({(uint32_t) i, PRUNE, (uint8_t) k, GONE, 0});
    }

    void apply(size_t i, int k, int what, double ssd_room, std::vector<action> & out) {
        item & x = it[i];
        const bool to_ram = k == VRAM && !C.uma;
        if (what == 1) {
            used_[k] -= lower(i);
            x.lower = to_ram ? RAM : GONE;
            if (to_ram) used_[RAM] += lower(i);
            out.push_back({(uint32_t) i, (uint8_t)(to_ram ? MOVE_LOWER : DROP_LOWER), (uint8_t) k, x.lower, 0});
        } else if (what == 2 && k == SSD) {
            if (x.upper == SSD) return prune(i, k, out);
            used_[SSD] -= upper(i);
            x.on_ssd = 0;
            out.push_back({(uint32_t) i, DROP_COPY, SSD, GONE, 0});
        } else if (what == 2) {
            const bool write = !to_ram && !x.on_ssd;
            // the SSD's own event makes room there first, as long as it may be written to at all
            if (write && (ssd_room <= 0 || written_ + upper(i) > C.ssd_writes)) return prune(i, k, out);
            used_[k] -= upper(i);
            x.upper = to_ram ? RAM : SSD;
            if (to_ram) used_[RAM] += upper(i);
            if (write) { used_[SSD] += upper(i); written_ += upper(i); x.on_ssd = 1; }
            out.push_back({(uint32_t) i, MOVE_UPPER, (uint8_t) k, x.upper, (uint8_t) write});
        }
    }

    config C;
    std::vector<item> it;
    double used_[3] = {0, 0, 0}, written_ = 0;
    int dense_[64] = {0};                               // of the last event in VRAM
    int stage[3] = {0, 0, 0}, max_stage_[3] = {0, 0, 0}, events_[3] = {0, 0, 0};
};

} // namespace ha_ladder
