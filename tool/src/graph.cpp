// TesseraBin - kNN graph with block-wise self-tuning, outlier tolerant edge weights
#include "common.h"

#include <tuple>

static inline double euc(const float *a, const float *b, int n) {
    double s = 0;
    for (int q = 0; q < n; q++) {
        double e = (double)a[q] - b[q];
        s += e * e;
    }
    return std::sqrt(s);
}

void build_knn_graph(const Feat &F, const std::vector<int32_t> &seeds, const Params &P,
                     const FlatMap *lk, std::vector<int32_t> &row, std::vector<int32_t> &col,
                     std::vector<double> &w, std::vector<float> &ddist) {
    int m = (int)seeds.size();
    int d = F.d;
    int dt = F.dt;
    int k = std::min(P.knn_k, std::max(1, m - 1));
    std::vector<int32_t> nbr;
    std::vector<float> dsq;
    double t0 = now_s();
    knn_search(F, seeds, k, nbr, dsq);
    logmsg("knn (%d candidates) in %.1fs", k, now_s() - t0);

    std::vector<float> dT((size_t)m * k, 1e20f), dC((size_t)m * k, 1e20f);
    std::vector<char> nodep(m, 0);
    for (int i = 0; i < m; i++) nodep[i] = F.nodep[seeds[i]] ? 1 : 0;
    std::vector<float> st(m, 0.f), sc(m, 0.f);
#pragma omp parallel for schedule(static, 64)
    for (int i = 0; i < m; i++) {
        const float *xi = &F.X[(size_t)seeds[i] * d];
        std::vector<double> at, ac;
        at.reserve(k);
        ac.reserve(k);
        for (int t = 0; t < k; t++) {
            int j = nbr[(size_t)i * k + t];
            if (j < 0) continue;
            const float *xj = &F.X[(size_t)seeds[j] * d];
            double a = euc(xi, xj, dt);
            double de = rdist(F, xi, xj, P);
            double b = std::sqrt(std::max(0.0, de * de - a * a));
            dT[(size_t)i * k + t] = (float)a;
            dC[(size_t)i * k + t] = (float)b;
            at.push_back(a);
            if (!nodep[i] && !nodep[j]) ac.push_back(b);
        }
        if (at.empty()) {
            st[i] = (float)P.floor_t;
            sc[i] = (float)P.floor_c;
            continue;
        }
        size_t qp = (size_t)(P.scale_q * (double)at.size());
        if (qp >= at.size()) qp = at.size() - 1;
        std::nth_element(at.begin(), at.begin() + qp, at.end());
        st[i] = std::max((double)at[qp], P.floor_t);
        // a contig without depth information has no coverage scale of its own
        if (!nodep[i]) {
            qp = (size_t)(P.scale_q * (double)ac.size());
            if (qp >= ac.size()) qp = ac.size() - 1;
            std::nth_element(ac.begin(), ac.begin() + qp, ac.end());
            sc[i] = std::max((double)ac[qp], P.floor_c);
        } else {
            sc[i] = 1e30f;
        }
    }

    int ks = std::min(P.snn_k, k);
    std::vector<int32_t> snn((size_t)m * ks, -1);
#pragma omp parallel for schedule(static, 256)
    for (int i = 0; i < m; i++) {
        std::vector<int32_t> v;
        v.reserve(ks);
        for (int t = 0; t < ks; t++)
            if (nbr[(size_t)i * k + t] >= 0) v.push_back(nbr[(size_t)i * k + t]);
        std::sort(v.begin(), v.end());
        for (size_t q = 0; q < v.size(); q++) snn[(size_t)i * ks + q] = v[q];
    }

    std::vector<std::tuple<int, int, double, double>> el;
#pragma omp parallel
    {
        std::vector<std::tuple<int, int, double, double>> local;
        local.reserve((size_t)k * 32);
#pragma omp for schedule(static, 128)
        for (int i = 0; i < m; i++) {
            for (int t = 0; t < k; t++) {
                int j = nbr[(size_t)i * k + t];
                if (j < 0 || j < i) continue;
                double dtv = dT[(size_t)i * k + t];
                double dcv = dC[(size_t)i * k + t];
                for (int u = 0; u < k; u++) {
                    if (nbr[(size_t)j * k + u] == i) {
                        dtv = std::max(dtv, (double)dT[(size_t)j * k + u]);
                        dcv = std::max(dcv, (double)dC[(size_t)j * k + u]);
                        break;
                    }
                }
                double common = 0;
                const int32_t *A = &snn[(size_t)i * ks];
                const int32_t *B = &snn[(size_t)j * ks];
                for (int u = 0; u < ks && A[u] >= 0; u++)
                    for (int v = 0; v < ks && B[v] >= 0; v++)
                        if (A[u] == B[v]) {
                            common++;
                            break;
                        }
                double snnW = (common + 1.0) / (ks + 1.0);
                double stq = std::sqrt((double)st[i] * st[j]);
                double scq = std::sqrt((double)sc[i] * sc[j]);
                double base = std::exp(-dtv * dtv / (2.0 * stq * stq));
                if (scq < 1e29) base *= std::exp(-dcv * dcv / (2.0 * scq * scq));
                double wv = base * (P.snn_floor + (1.0 - P.snn_floor) * snnW);
                if (lk && lk->cap) {
                    uint32_t lc = lk->get(pairkey(i, j));
                    if (lc) {
                        double lw = std::min(1.0, (double)lc / 1000.0);
                        wv = 1.0 - (1.0 - wv) * (1.0 - P.link_bonus * lw);
                    }
                }
                if (wv > P.edge_min)
                    local.push_back({i, j, wv, std::sqrt(dtv * dtv + dcv * dcv)});
            }
        }
#pragma omp critical
        {
            for (auto &t : local) el.push_back(t);
        }
    }
    std::sort(el.begin(), el.end());
    row.clear();
    col.clear();
    w.clear();
    ddist.clear();
    row.reserve(el.size() * 2);
    col.reserve(el.size() * 2);
    w.reserve(el.size() * 2);
    ddist.reserve(el.size() * 2);
    for (size_t i = 0; i < el.size(); i++) {
        int a = std::get<0>(el[i]), b = std::get<1>(el[i]);
        double wv = std::get<2>(el[i]), dv = std::get<3>(el[i]);
        while (i + 1 < el.size() && std::get<0>(el[i + 1]) == a && std::get<1>(el[i + 1]) == b) {
            wv = std::max(wv, std::get<2>(el[i + 1]));
            dv = std::min(dv, std::get<3>(el[i + 1]));
            i++;
        }
        row.push_back(a);
        col.push_back(b);
        w.push_back(wv);
        ddist.push_back((float)dv);
        row.push_back(b);
        col.push_back(a);
        w.push_back(wv);
        ddist.push_back((float)dv);
    }
    logmsg("graph: %d nodes %zu undirected edges", m, row.size() / 2);
}
