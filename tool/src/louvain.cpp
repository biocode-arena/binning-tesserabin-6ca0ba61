// TesseraBin - weighted Louvain modularity clustering
#include "common.h"

#include <unordered_map>

namespace {
struct LGraph {
    int n = 0;
    std::vector<int64_t> ptr;
    std::vector<int32_t> col;
    std::vector<float> w;
    std::vector<float> self;
    std::vector<double> k;
    double m2 = 1;  // sum of k
};

void finish(LGraph &g) {
    g.k.assign(g.n, 0.0);
    for (int i = 0; i < g.n; i++) {
        double s = 0;
        for (int64_t e = g.ptr[i]; e < g.ptr[i + 1]; e++) s += g.w[e];
        g.k[i] = s + g.self[i];
    }
    g.m2 = 0;
    for (int i = 0; i < g.n; i++) g.m2 += g.k[i];
    if (g.m2 <= 0) g.m2 = 1;
}

bool local_pass(const LGraph &g, double res, std::vector<int32_t> &com,
                std::vector<double> &sigma) {
    int n = g.n;
    bool moved = false;
    std::vector<double> sc(n, 0.0);
    std::vector<int32_t> mark(n, -1);
    std::vector<int32_t> clist;
    clist.reserve(32);
    for (int i = 0; i < n; i++) {
        int ci = com[i];
        double ki = g.k[i];
        sigma[ci] -= ki;
        clist.clear();
        int stamp = i + 1;
        for (int64_t e = g.ptr[i]; e < g.ptr[i + 1]; e++) {
            int cj = com[g.col[e]];
            if (mark[cj] != stamp) {
                mark[cj] = stamp;
                sc[cj] = 0.0;
                clist.push_back(cj);
            }
            sc[cj] += g.w[e];
        }
        double ref = -1e300;
        for (int32_t c : clist)
            if (c == ci) ref = sc[c] - res * ki * sigma[c] / g.m2;
        if (ref < -1e299) ref = -res * ki * sigma[ci] / g.m2;
        int best = ci;
        double bestG = ref;
        for (int32_t c : clist) {
            if (c == ci) continue;
            double gain = sc[c] - res * ki * sigma[c] / g.m2;
            if (gain > bestG + 1e-12) {
                bestG = gain;
                best = c;
            }
        }
        if (best != ci) {
            com[i] = best;
            sigma[best] += ki;
            moved = true;
        } else {
            sigma[ci] += ki;
        }
    }
    return moved;
}

void aggregate(const LGraph &g, const std::vector<int32_t> &com, int ncom, LGraph &ng) {
    std::vector<std::unordered_map<int32_t, float>> adj(ncom);
    std::vector<float> nself(ncom, 0.f);
    for (int i = 0; i < g.n; i++) {
        int u = com[i];
        double within = 0;
        for (int64_t e = g.ptr[i]; e < g.ptr[i + 1]; e++) {
            int v = com[g.col[e]];
            if (v == u)
                within += g.w[e];
            else
                adj[u][v] += (float)g.w[e];
        }
        nself[u] += (float)(within + g.self[i]);
    }
    std::vector<std::tuple<int, int, float>> el;
    for (int u = 0; u < ncom; u++) {
        for (auto &kv : adj[u]) {
            int v = kv.first;
            if (v > u) {
                float wv = (float)kv.second;
                auto it = adj[v].find(u);
                if (it != adj[v].end()) wv = 0.5f * (wv + it->second);
                el.push_back({u, v, wv});
            }
        }
    }
    ng.n = ncom;
    ng.self.assign(ncom, 0.f);
    for (int u = 0; u < ncom; u++) ng.self[u] = nself[u];
    ng.ptr.assign(ncom + 1, 0);
    for (auto &t : el) {
        ng.ptr[std::get<0>(t) + 1]++;
        ng.ptr[std::get<1>(t) + 1]++;
    }
    for (int i = 0; i < ncom; i++) ng.ptr[i + 1] += ng.ptr[i];
    ng.col.assign(ng.ptr[ncom], 0);
    ng.w.assign(ng.ptr[ncom], 0.f);
    std::vector<int64_t> cur = ng.ptr;
    for (auto &t : el) {
        int a = std::get<0>(t), b = std::get<1>(t);
        float wv = std::get<2>(t);
        ng.col[cur[a]] = b;
        ng.w[cur[a]] = wv;
        cur[a]++;
        ng.col[cur[b]] = a;
        ng.w[cur[b]] = wv;
        cur[b]++;
    }
    finish(ng);
}
}  // namespace

void louvain(int n, const std::vector<int32_t> &row, const std::vector<int32_t> &col,
             const std::vector<double> &w, double res, std::vector<int32_t> &com) {
    LGraph g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    for (size_t e = 0; e < col.size(); e++) {
        if (row[e] == col[e])
            continue;
        g.ptr[row[e] + 1]++;
    }
    for (int i = 0; i < n; i++) g.ptr[i + 1] += g.ptr[i];
    g.col.resize(col.size());
    g.w.resize(col.size());
    {
        std::vector<int64_t> cur = g.ptr;
        g.self.assign(n, 0.f);
        for (size_t e = 0; e < col.size(); e++) {
            int u = row[e];
            if (u == col[e]) {
                g.self[u] += (float)w[e];
                continue;
            }
            g.col[cur[u]] = col[e];
            g.w[cur[u]] = (float)w[e];
            cur[u]++;
        }
    }
    finish(g);

    std::vector<int32_t> nodeCom(n), lc(g.n);
    for (int i = 0; i < n; i++) nodeCom[i] = i;
    for (int lev = 0; lev < 30; lev++) {
        for (int i = 0; i < g.n; i++) lc[i] = i;
        std::vector<double> sigma(g.n, 0.0);
        for (int i = 0; i < g.n; i++) sigma[i] = g.k[i];
        bool moved = local_pass(g, res, lc, sigma);
        if (!moved) break;
        int mx = 0;
        for (int i = 0; i < g.n; i++) mx = std::max(mx, lc[i]);
        std::vector<int32_t> cid(mx + 1, -1);
        int ncom = 0;
        for (int i = 0; i < g.n; i++)
            if (cid[lc[i]] < 0) cid[lc[i]] = ncom++;
        for (int i = 0; i < g.n; i++) lc[i] = cid[lc[i]];
        for (int i = 0; i < n; i++) nodeCom[i] = lc[nodeCom[i]];
        if (ncom >= g.n) break;
        LGraph ng;
        aggregate(g, lc, ncom, ng);
        g = std::move(ng);
    }
    com = nodeCom;
}
