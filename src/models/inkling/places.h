// Places to go back to inside a conversation: the state (Engine::ring_save) at some of its tokens, in host RAM. A sequence
// cannot be cut back, so without one a changed message or another reply reads the whole text again. Which one goes when there
// are too many, or when RAM is short: the one that is missed the least. A place never costs a conversation (store_fit).
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace ink {

struct Place {
    int p = 0;   // the state after the first p tokens
    std::shared_ptr<const std::vector<unsigned char>> blob;
};
using Places = std::vector<Place>;   // ascending p

inline void places_cut(Places& v, int n) {   // the sequence keeps its first n tokens
    while (!v.empty() && v.back().p > n) v.pop_back();
}
// what is lost without the state at p (the next lower one at `before`, the next higher at `after`, -1: none) in a sequence of
// n tokens: the tokens read again, times how likely a prompt goes back there (about 1 / distance from the end)
inline double state_cost(int before, int p, int after, int n) {
    auto dist = [&](int x) { return 1.0 + std::max(0, n - x); };
    return (double)(p - before) * std::log(dist(p) / (after >= 0 ? dist(after) : 0.5));
}
inline double place_cost(const Places& v, int i, int n) {
    return state_cost(i ? v[i - 1].p : 0, v[i].p, i + 1 < (int)v.size() ? v[i + 1].p : n, n);
}
inline int places_least(const Places& v, int n) {   // -1: none
    int b = -1;
    for (int i = 0; i < (int)v.size(); i++)
        if (b < 0 || place_cost(v, i, n) < place_cost(v, b, n)) b = i;
    return b;
}
inline void places_add(Places& v, Place x, int n, int most) {
    if (x.p < 1 || !x.blob || x.blob->empty() || most < 1) return;
    const auto it = std::lower_bound(v.begin(), v.end(), x.p, [](const Place& a, int p) { return a.p < p; });
    if (it != v.end() && it->p == x.p) return;
    v.insert(it, std::move(x));
    while ((int)v.size() > most) v.erase(v.begin() + places_least(v, n));
}
// where a prompt of n tokens that is read from `from` on stops next after `at` to save its state, for a change near the end
// of a long message; 0: nowhere. A stop costs about as much as 1500 tokens, so a short text has one or none
inline int places_next(int from, int at, int n) {
    const bool lng = n - from >= 32768;
    for (int d : {65536, 8192, 4096, 1024})
        if (lng == (d != 4096) && n - d > at && n - d - from >= std::max(1024, d / 4)) return n - d;
    return 0;
}

}  // namespace ink
