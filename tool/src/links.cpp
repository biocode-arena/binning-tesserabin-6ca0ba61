// TesseraBin - read-pair linkage: normalisation, cluster merging, rescue assignment
#include "common.h"

#include <cmath>
#include <functional>

void build_links(Dataset &ds, const Params &P, const FlatMap &raw, LinkData &L) {
    L.n = ds.n;
    std::vector<int32_t> deg(ds.n, 0);
    for (size_t i = 0; i < raw.k.size(); i++) {
        uint64_t k = raw.k[i];
        if (!k) continue;
        if (raw.v[i] < (uint32_t)P.link_min_count) continue;
        int a = (int)(k >> 32), b = (int)(k & 0xffffffffu);
        if (a >= ds.n || b >= ds.n) continue;
        if (ds.len[a] < P.link_min_len || ds.len[b] < P.link_min_len) continue;
        deg[a]++;
        deg[b]++;
    }
    std::vector<std::tuple<int, int, float>> el;
    el.reserve(raw.sz);
    double lsum = std::log1p(P.link_saturate);
    for (size_t i = 0; i < raw.k.size(); i++) {
        uint64_t k = raw.k[i];
        if (!k) continue;
        if (raw.v[i] < (uint32_t)P.link_min_count) continue;
        int a = (int)(k >> 32), b = (int)(k & 0xffffffffu);
        double hub = std::max((double)std::max(deg[a], deg[b]), 1.0);
        double v = (double)raw.v[i] / (1.0 + P.hub_frac * hub);
        float wgt = (float)std::min(1.0, std::log1p(v) / lsum);
        if (wgt <= 0.02f) continue;
        el.emplace_back(a, b, wgt);
    }
    L.ptr.assign(ds.n + 1, 0);
    for (auto &t : el) {
        L.ptr[std::get<0>(t) + 1]++;
        L.ptr[std::get<1>(t) + 1]++;
    }
    for (int i = 0; i < ds.n; i++) L.ptr[i + 1] += L.ptr[i];
    L.tgt.assign(L.ptr[ds.n], 0);
    L.w.assign(L.ptr[ds.n], 0.f);
    {
        std::vector<int64_t> cur = L.ptr;
        for (auto &t : el) {
            int a = std::get<0>(t), b = std::get<1>(t);
            float wgt = std::get<2>(t);
            L.tgt[cur[a]] = b;
            L.w[cur[a]] = wgt;
            cur[a]++;
            L.tgt[cur[b]] = a;
            L.w[cur[b]] = wgt;
            cur[b]++;
        }
    }
    L.deg = deg;
    double tot = 0;
    for (size_t i = 0; i < L.w.size(); i++) tot += L.w[i];
    L.total = tot * 0.5;
    logmsg("links: %zu contig pairs, total weight %.0f", el.size(), L.total);
}

// accumulate link weight per cluster pair (weights scaled by 1000, integer)
void cluster_link_weights(const LinkData &L, const std::vector<int32_t> &lab, FlatMap &out) {
    out = FlatMap();
    if (L.empty()) return;
    for (int i = 0; i < L.n; i++) {
        int a = lab[i];
        if (a < 0) continue;
        for (int64_t e = L.ptr[i]; e < L.ptr[i + 1]; e++) {
            int b = lab[L.tgt[e]];
            if (b < 0 || b == a) continue;
            int x = std::min(a, b), y = std::max(a, b);
            out.insert_add((((uint64_t)(uint32_t)x) << 32) | (uint32_t)y,
                           (uint32_t)(1000.0 * L.w[e] + 0.5));
        }
    }
}

// per-contig votes for clusters, from linked contigs
void link_votes(const LinkData &L, const std::vector<int32_t> &lab,
                std::vector<int64_t> &row, std::vector<int32_t> &col, std::vector<float> &val) {
    row.assign(L.n + 1, 0);
    col.clear();
    val.clear();
    if (L.empty()) {
        return;
    }
    std::vector<std::unordered_map<int32_t, float>> tmp((size_t)L.n);
    for (int i = 0; i < L.n; i++) {
        for (int64_t e = L.ptr[i]; e < L.ptr[i + 1]; e++) {
            int b = lab[L.tgt[e]];
            if (b < 0) continue;
            tmp[(size_t)i][b] += L.w[e];
        }
    }
    for (int i = 0; i < L.n; i++) row[i + 1] = row[i] + (int64_t)tmp[(size_t)i].size();
    col.resize((size_t)row[L.n]);
    val.resize((size_t)row[L.n]);
    int64_t at = 0;
    for (int i = 0; i < L.n; i++)
        for (auto &kv : tmp[(size_t)i]) {
            col[at] = kv.first;
            val[at] = kv.second;
            at++;
        }
}

// attach unplaced contigs that are strongly linked to one bin; also drop contigs
// whose links point overwhelmingly elsewhere
int link_rescue(const LinkData &L, const Feat &F, const Dataset &ds, const Model &M,
                const Params &P, std::vector<int32_t> &lab, int nb) {
    if (L.empty()) return 0;
    std::vector<int64_t> row;
    std::vector<int32_t> col;
    std::vector<float> val;
    link_votes(L, lab, row, col, val);
    int rescued = 0;
    for (int i = 0; i < L.n; i++) {
        if (lab[i] >= 0) continue;
        if (ds.len[i] < P.link_rescue_minlen) continue;
        double best = 0, second = 0;
        int bb = -1;
        for (int64_t e = row[i]; e < row[i + 1]; e++) {
            if (col[e] >= nb) continue;
            double v = val[e];
            if (v > best) {
                second = best;
                best = v;
                bb = col[e];
            } else if (v > second)
                second = v;
        }
        if (bb < 0 || best < P.link_rescue_min || best < 2.5 * second) continue;
        // the contig must not contradict the bin's composition too badly
        const float *x = &F.X[(size_t)i * F.d];
        double acc = 0;
        for (int q = 0; q < F.dt; q++) {
            double t = x[q] - M.mu[(size_t)bb * F.d + q];
            acc += t * t;
        }
        double lim = M.thr[bb];
        if (lim > 0 && acc > lim * lim * P.link_rescue_tnf_slack) continue;
        lab[i] = bb;
        rescued++;
    }
    logmsg("    link rescue: %d contigs attached", rescued);
    return rescued;
}
