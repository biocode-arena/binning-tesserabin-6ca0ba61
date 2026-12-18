// TesseraBin - model based refinement: centroid reassignment, BIC merge, BIC split
#include "common.h"

#include <functional>
#include <map>

namespace {

double median_inplace(std::vector<double> &v) {
    if (v.empty()) return 0.0;
    size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    return v[m];
}

inline double length_corr(int64_t len, const Params &P) {
    double L = std::max((double)len, 150.0);
    return std::sqrt(1.0 + P.noise_k * (2000.0 / L));
}

inline double gauss_cost(double n, double lsv) { return 0.5 * n * lsv; }

// pooled diagonal-Gaussian log-variance of two clusters
double pooled_lsv(const Model &M, int a, int b) {
    int d = M.d;
    double na = M.cnt[a], nb = M.cnt[b], nM = na + nb;
    if (nM <= 0) return 0;
    const float *ma = &M.mu[(size_t)a * d];
    const float *mb = &M.mu[(size_t)b * d];
    const float *va = &M.var[(size_t)a * d];
    const float *vb = &M.var[(size_t)b * d];
    double ls = 0;
    for (int q = 0; q < d; q++) {
        double mu = (na * ma[q] + nb * mb[q]) / nM;
        double var = (na * (va[q] + (ma[q] - mu) * (ma[q] - mu)) +
                      nb * (vb[q] + (mb[q] - mu) * (mb[q] - mu))) /
                     nM;
        ls += std::log(std::max(var, 1e-6));
    }
    return ls;
}

// ---- cell index over a set of row vectors, for candidate pruning ----
struct CellIndex {
    int nr = 0, d = 0, nc = 0;
    std::vector<float> cmu;         // nc*d
    std::vector<double> cn2;        // nc
    std::vector<int64_t> start;     // nc+1
    std::vector<int32_t> rows;      // row ids grouped by cell
    std::vector<int32_t> of;        // row -> cell
};

void build_cell_index(const float *X, int nr, int d, int nc_want, CellIndex &CI) {
    CI.nr = nr;
    CI.d = d;
    CI.nc = std::max(1, std::min(nr, nc_want));
    CI.of.assign(nr, 0);
    CI.cmu.assign((size_t)CI.nc * d, 0.f);
    CI.rows.resize(nr);
    if (CI.nc >= nr) {
        for (int i = 0; i < nr; i++) {
            CI.of[i] = i;
            CI.rows[i] = i;
            memcpy(&CI.cmu[(size_t)i * d], X + (size_t)i * d, sizeof(float) * d);
        }
        CI.start.resize(CI.nc + 1);
        for (int i = 0; i <= CI.nc; i++) CI.start[i] = std::min<int64_t>(i, nr);
    } else {
        for (int c = 0; c < CI.nc; c++)
            memcpy(&CI.cmu[(size_t)c * d], X + (size_t)((double)nr * c / CI.nc) * d, sizeof(float) * d);
        std::vector<float> Xt((size_t)d * CI.nc);
        for (int it = 0; it < 5; it++) {
            for (int c = 0; c < CI.nc; c++)
                for (int q = 0; q < d; q++) Xt[(size_t)q * CI.nc + c] = CI.cmu[(size_t)c * d + q];
            std::vector<int32_t> cntc(CI.nc, 0);
            std::vector<float> acc((size_t)CI.nc * d, 0.f);
            const int BR = 128;
            std::vector<float> S((size_t)BR * CI.nc);
            for (int r0 = 0; r0 < nr; r0 += BR) {
                int nrb = std::min(BR, nr - r0);
                memset(S.data(), 0, sizeof(float) * (size_t)nrb * CI.nc);
                score_tile(X + (size_t)r0 * d, Xt.data(), nrb, CI.nc, d, 2.f, S.data());
                for (int i = 0; i < nrb; i++) {
                    int r = r0 + i;
                    double bestv = 1e300;
                    int bestc = 0;
                    for (int c = 0; c < CI.nc; c++) {
                        // |x|^2 cancels when comparing cells only through -2 x.cm + |cm|^2
                        double v = -S[(size_t)i * CI.nc + c];
                        // add |cmu|^2
                        double s = 0;
                        for (int q = 0; q < d; q++) {
                            double e = CI.cmu[(size_t)c * d + q];
                            s += e * e;
                        }
                        v += s;
                        if (v < bestv) {
                            bestv = v;
                            bestc = c;
                        }
                    }
                    CI.of[r] = bestc;
                    cntc[bestc]++;
                    for (int q = 0; q < d; q++) acc[(size_t)bestc * d + q] += X[(size_t)r * d + q];
                }
            }
            for (int c = 0; c < CI.nc; c++) {
                if (!cntc[c]) continue;
                for (int q = 0; q < d; q++) CI.cmu[(size_t)c * d + q] = acc[(size_t)c * d + q] / cntc[c];
            }
        }
        std::vector<int64_t> cntv(CI.nc, 0);
        for (int i = 0; i < nr; i++) cntv[CI.of[i]]++;
        CI.start.assign(CI.nc + 1, 0);
        for (int c = 0; c < CI.nc; c++) CI.start[c + 1] = CI.start[c] + cntv[c];
        std::vector<int64_t> cur = CI.start;
        for (int i = 0; i < nr; i++) CI.rows[cur[CI.of[i]]++] = i;
    }
    CI.cn2.assign(CI.nc, 0.0);
    for (int c = 0; c < CI.nc; c++) {
        double s = 0;
        for (int q = 0; q < d; q++) {
            double v = CI.cmu[(size_t)c * d + q];
            s += v * v;
        }
        CI.cn2[c] = s;
    }
}

// cells nearest to query x, sorted ascending
void near_cells(const CellIndex &CI, const float *x, int probe, std::vector<int32_t> &out) {
    out.clear();
    std::vector<double> dv(CI.nc);
    double xn = 0;
    for (int q = 0; q < CI.d; q++) xn += (double)x[q] * x[q];
    for (int c = 0; c < CI.nc; c++)
        dv[c] = xn + CI.cn2[c] - 2.0 * dotp(x, &CI.cmu[(size_t)c * CI.d], CI.d);
    for (int c = 0; c < CI.nc; c++) {
        if ((int)out.size() < probe) {
            out.push_back(c);
            if ((int)out.size() == probe)
                std::sort(out.begin(), out.end(), [&](int a, int b) { return dv[a] < dv[b]; });
        } else if (dv[c] < dv[out.back()]) {
            int p = probe - 1;
            out[p] = c;
            while (p > 0 && dv[out[p]] < dv[out[p - 1]]) {
                std::swap(out[p], out[p - 1]);
                p--;
            }
        }
    }
}

}  // namespace

void fit_model(const Feat &F, const Dataset &ds, const std::vector<int32_t> &lab, int nb,
               const Params &P, Model &M) {
    int d = F.d;
    M.nb = nb;
    M.d = d;
    M.mu.assign((size_t)nb * d, 0.f);
    M.var.assign((size_t)nb * d, 1.f);
    M.lsv.assign(nb, 0.0);
    M.n2.assign(nb, 0.0);
    M.cnt.assign(nb, 0);
    M.bp.assign(nb, 0);
    M.mdist.assign(nb, 0.0);
    M.thr.assign(nb, P.accept_slack);
    std::vector<double> sum2((size_t)nb * d, 0.0);
    for (int i = 0; i < F.n; i++) {
        int l = lab[i];
        if (l < 0) continue;
        M.cnt[l]++;
        M.bp[l] += ds.len[i];
        const float *x = &F.X[(size_t)i * d];
        float *m = &M.mu[(size_t)l * d];
        double *s2 = &sum2[(size_t)l * d];
        for (int q = 0; q < d; q++) {
            m[q] += x[q];
            s2[q] += (double)x[q] * x[q];
        }
    }
    std::vector<double> gm(d, 0.0), gv(d, 0.0);
    int tot = 0;
    for (int i = 0; i < F.n; i++) {
        if (lab[i] < 0) continue;
        tot++;
        const float *x = &F.X[(size_t)i * d];
        for (int q = 0; q < d; q++) {
            gm[q] += x[q];
            gv[q] += (double)x[q] * x[q];
        }
    }
    for (int q = 0; q < d; q++) {
        double m = tot > 1 ? gm[q] / tot : 0.0;
        gv[q] = std::max((tot > 1 ? gv[q] / tot : 1.0) - m * m, 1e-8);
    }
    const double floorv = 1e-6;
#pragma omp parallel for schedule(static, 32)
    for (int b = 0; b < nb; b++) {
        int c = M.cnt[b];
        float *m = &M.mu[(size_t)b * d];
        double *s2 = &sum2[(size_t)b * d];
        float *v = &M.var[(size_t)b * d];
        double ls = 0.0;
        if (c == 0) {
            for (int q = 0; q < d; q++) {
                m[q] = 0.f;
                v[q] = (float)gv[q];
            }
            for (int q = 0; q < d; q++) ls += std::log((double)gv[q] + floorv);
            M.lsv[b] = ls;
            continue;
        }
        for (int q = 0; q < d; q++) {
            m[q] /= (float)c;
            double var = s2[q] / c - (double)m[q] * m[q];
            var = (c * var + P.var_prior * gv[q]) / (c + P.var_prior);
            // absolute abundance and dispersion vary within a genome (copy number,
            // mappability), so they get a much larger variance floor: they must not
            // by themselves declare two contig groups different genomes.
            double vf = P.var_floor;
            if (F.drel >= 0 && q >= F.dt + F.drel) vf = P.var_floor_extra;
            var = std::max(var, std::max(vf * gv[q], floorv));
            v[q] = (float)var;
            ls += std::log(var + floorv);
        }
        M.lsv[b] = ls;
        double nn = 0;
        for (int q = 0; q < d; q++) nn += (double)m[q] * m[q];
        M.n2[b] = nn;
    }
    std::vector<std::vector<double>> dists((size_t)nb);
    std::vector<std::vector<double>> distsC((size_t)nb);
    for (int i = 0; i < F.n; i++) {
        int l = lab[i];
        if (l < 0) continue;
        const float *x = &F.X[(size_t)i * d];
        const float *m = &M.mu[(size_t)l * d];
        dists[l].push_back(rdist(F, x, m, P));
        double acc = 0;
        for (int q = 0; q < F.dt; q++) {
            double e = x[q] - m[q];
            acc += e * e;
        }
        distsC[l].push_back(std::sqrt(acc));
    }
    M.thrC.assign(nb, 0.0);
    for (int b = 0; b < nb; b++) {
        if (dists[b].empty()) continue;
        double md = median_inplace(dists[b]);
        M.mdist[b] = md;
        M.thr[b] = md * P.accept_mult + P.accept_slack;
        double mdc = median_inplace(distsC[b]);
        M.thrC[b] = mdc * P.accept_mult + P.accept_slack * 0.5;
    }
}

int refine_assign(const Feat &F, const Dataset &ds, const Model &M, const Params &P,
                  std::vector<int32_t> &lab) {
    int n = F.n, d = F.d, nb = M.nb;
    if (nb == 0) return 0;
    CellIndex CI;
    build_cell_index(M.mu.data(), nb, d, P.n_cells, CI);
    int probe = std::min(CI.nc, P.probe_cells);
    std::vector<int32_t> nearc((size_t)n * probe, -1);
#pragma omp parallel
    {
        std::vector<int32_t> cs;
#pragma omp for schedule(static, 256)
        for (int i = 0; i < n; i++) {
            if (ds.len[i] < P.min_len_bin) continue;
            near_cells(CI, &F.X[(size_t)i * d], probe, cs);
            for (int t = 0; t < probe; t++) nearc[(size_t)i * probe + t] = t < (int)cs.size() ? cs[t] : -1;
        }
    }
    int moved = 0, assigned = 0;
#pragma omp parallel reduction(+ : moved) reduction(+ : assigned)
    {
        std::vector<char> seen(nb, 0);
        std::vector<int32_t> cand;
        cand.reserve(1024);
#pragma omp for schedule(static, 128)
        for (int i = 0; i < n; i++) {
            int old = lab[i];
            if (ds.len[i] < P.min_len_bin) {
                if (old >= 0) {
                    lab[i] = -1;
                    moved++;
                }
                continue;
            }
            const float *x = &F.X[(size_t)i * d];
            bool compOnly = P.nodep_assign && F.nodep[i];
            cand.clear();
            for (int t = 0; t < probe; t++) {
                int c = nearc[(size_t)i * probe + t];
                if (c < 0) continue;
                for (int64_t e = CI.start[c]; e < CI.start[c + 1]; e++) {
                    int b = CI.rows[e];
                    if (!seen[b]) {
                        seen[b] = 1;
                        cand.push_back(b);
                    }
                }
            }
            double bd1 = 1e300, bd2 = 1e300;
            int b1 = -1;
            for (int32_t b : cand) {
                seen[b] = 0;
                if (M.cnt[b] == 0) continue;
                double v;
                if (compOnly) {
                    const float *m = &M.mu[(size_t)b * d];
                    double acc = 0;
                    for (int q = 0; q < F.dt; q++) {
                        double e = x[q] - m[q];
                        acc += e * e;
                    }
                    v = std::sqrt(acc);
                } else {
                    v = rdist(F, x, &M.mu[(size_t)b * d], P);
                }
                if (v < bd1) {
                    bd2 = bd1;
                    bd1 = v;
                    b1 = b;
                } else if (v < bd2)
                    bd2 = v;
            }
            if (b1 < 0) {
                if (old >= 0) {
                    lab[i] = -1;
                    moved++;
                }
                continue;
            }
            double dcur = bd1;
            double lim = (compOnly ? M.thrC[b1] : M.thr[b1]) * length_corr(ds.len[i], P);
            bool ok = dcur <= lim;
            if (ok && bd2 < 1e299 && bd2 - dcur < P.margin) ok = false;
            if (!ok && old >= 0 && old < nb && M.cnt[old] > 0) {
                double vo;
                if (compOnly) {
                    const float *mo = &M.mu[(size_t)old * d];
                    double acc = 0;
                    for (int q = 0; q < F.dt; q++) {
                        double e = x[q] - mo[q];
                        acc += e * e;
                    }
                    vo = std::sqrt(acc);
                } else {
                    vo = rdist(F, x, &M.mu[(size_t)old * d], P);
                }
                if (vo <= (compOnly ? M.thrC[old] : M.thr[old]) * length_corr(ds.len[i], P)) {
                    ok = true;
                    b1 = old;
                }
            }
            int nw = ok ? b1 : -1;
            if (nw != old) moved++;
            lab[i] = nw;
            if (nw >= 0) assigned++;
        }
    }
    logmsg("    assign: %d moved, %d binned", moved, assigned);
    return moved;
}

namespace {
void add_candidate(const Feat &F, const Model &M, const Params &P, const FlatMap *lkW,
                   int b, int b2,
                   std::vector<std::pair<double, uint64_t>> &local) {
    int d = M.d;
    if (b == b2 || M.cnt[b] == 0 || M.cnt[b2] == 0) return;
    double acc = 0, wd = 0;
    const float *ma = &M.mu[(size_t)b * d], *mb = &M.mu[(size_t)b2 * d];
    const float *va = &M.var[(size_t)b * d], *vb = &M.var[(size_t)b2 * d];
    for (int q = 0; q < d; q++) {
        double t = (double)ma[q] - mb[q];
        acc += t * t;
        // scale-free separation: how large is the centroid gap in units of the
        // clusters' own spread, so a heterogeneous genome can still be re-joined
        // while two tight but distinct clusters stay apart
        wd += t * t / std::max(0.5 * ((double)va[q] + vb[q]), 1e-9);
    }
    double linkW = 0;
    if (lkW) {
        int x = std::min(b, b2), y = std::max(b, b2);
        uint32_t got = lkW->get((((uint64_t)(uint32_t)x) << 32) | (uint32_t)y);
        linkW = got / 1000.0;
    }
    // blockwise rule: depth profiles must agree closely (that is what separates
    // strains), while the composition gap may be wider, because one real genome's
    // contigs are the heterogeneous view
    bool near = acc <= P.merge_max_gap * P.merge_max_gap;
    if (!near && linkW < P.link_merge_min) return;
    double nM = (double)M.cnt[b] + M.cnt[b2];
    double lsM = pooled_lsv(M, b, b2);
    double sep = gauss_cost(M.cnt[b], M.lsv[b]) + gauss_cost(M.cnt[b2], M.lsv[b2]);
    double tog = gauss_cost(nM, lsM);
    double pen = P.bic_lambda * 0.5 * d * std::log(nM + 1.0);
    if (linkW >= P.link_merge_min) {
        double credit = P.link_credit * std::min(1.0, linkW / (2.0 * P.link_merge_min));
        pen -= credit * 0.5 * d * std::log(nM + 1.0);
    }
    double delta = tog - sep - pen;
    if (delta < 0) {
        uint64_t key = ((uint64_t)std::min(b, b2) << 32) | (uint32_t)std::max(b, b2);
        local.push_back({delta, key});
    }
}
}  // namespace

int refine_merge(const Feat &F, const Dataset &ds, Model &M, const Params &P,
                 const FlatMap *lkW, std::vector<int32_t> &lab, int &nb) {
    if (nb < 2) return 0;
    int d = M.d;
    CellIndex CI;
    build_cell_index(M.mu.data(), nb, d, P.merge_cells, CI);
    int probe = std::min(CI.nc, P.merge_probe);
    std::vector<std::pair<double, uint64_t>> cand;
#pragma omp parallel
    {
        std::vector<int32_t> cs;
        std::vector<std::pair<double, uint64_t>> local;
#pragma omp for schedule(static, 32)
        for (int b = 0; b < nb; b++) {
            if (M.cnt[b] == 0) continue;
            near_cells(CI, &M.mu[(size_t)b * d], probe, cs);
            for (int32_t c : cs)
                for (int64_t e = CI.start[c]; e < CI.start[c + 1]; e++) {
                    int b2 = CI.rows[e];
                    if (b2 <= b || M.cnt[b2] == 0) continue;
                    add_candidate(F, M, P, lkW, b, b2, local);
                }
        }
#pragma omp critical
        cand.insert(cand.end(), local.begin(), local.end());
    }
    // link-supported pairs are candidates even when their centroids are far apart
    if (lkW && lkW->cap) {
        for (size_t i = 0; i < lkW->k.size(); i++) {
            if (!lkW->k[i]) continue;
            double wv = lkW->v[i] / 1000.0;
            if (wv < P.link_merge_min) continue;
            int a = (int)(lkW->k[i] >> 32), b = (int)(lkW->k[i] & 0xffffffffu);
            if (a >= nb || b >= nb) continue;
            add_candidate(F, M, P, lkW, a, b, cand);
        }
    }
    std::sort(cand.begin(), cand.end());
    std::vector<int32_t> parent(nb);
    for (int i = 0; i < nb; i++) parent[i] = i;
    std::function<int(int)> find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    int merges = 0;
    for (auto &cv : cand) {
        int a = (int)(cv.second >> 32), b = (int)(cv.second & 0xffffffffu);
        int ra = find(a), rb = find(b);
        if (ra == rb) continue;
        parent[rb] = ra;
        merges++;
    }
    if (!merges) return 0;
    std::map<int, int> remap;
    std::vector<int32_t> newid(nb);
    for (int b = 0; b < nb; b++) {
        int r = find(b);
        auto it = remap.find(r);
        if (it == remap.end()) {
            int s = (int)remap.size();
            remap[r] = s;
            newid[b] = s;
        } else
            newid[b] = it->second;
    }
    int nnb = (int)remap.size();
    for (int i = 0; i < F.n; i++)
        if (lab[i] >= 0) lab[i] = newid[lab[i]];
    nb = nnb;
    fit_model(F, ds, lab, nb, P, M);
    logmsg("    merge: %d merges -> %d clusters", merges, nb);
    return merges;
}

int refine_split(const Feat &F, const Dataset &ds, Model &M, const Params &P,
                 std::vector<int32_t> &lab, int &nb) {
    if (nb == 0) return 0;
    int d = M.d;
    std::vector<int32_t> cntv(nb, 0);
    for (int i = 0; i < F.n; i++)
        if (lab[i] >= 0) cntv[lab[i]]++;
    std::vector<int32_t> start(nb + 1, 0);
    for (int b = 0; b < nb; b++) start[b + 1] = start[b] + cntv[b];
    std::vector<int32_t> items(start[nb]);
    std::vector<int32_t> cur = start;
    std::vector<int32_t> oldlab = lab;
    for (int i = 0; i < F.n; i++)
        if (oldlab[i] >= 0) items[cur[oldlab[i]]++] = i;

    std::vector<char> doSplit(nb, 0);
    std::vector<int8_t> half(F.n, 0);
    int splits = 0;
    std::vector<float> w;
    std::vector<int32_t> as;
    for (int b = 0; b < nb; b++) {
        int nc_ = cntv[b];
        if (nc_ < P.min_split_ctg) continue;
        const float *mb = &M.mu[(size_t)b * d];
        const float *vb = &M.var[(size_t)b * d];
        w.assign((size_t)nc_ * d, 0.f);
        for (int i = 0; i < nc_; i++) {
            const float *x = &F.X[(size_t)items[start[b] + i] * d];
            for (int q = 0; q < d; q++)
                w[(size_t)i * d + q] = (float)((x[q] - mb[q]) / std::sqrt((double)vb[q]));
        }
        // farthest point seeding
        int p0 = 0, p1 = 0;
        double bd = -1;
        for (int i = 1; i < nc_; i++) {
            double acc = 0;
            for (int q = 0; q < d; q++) {
                double e = w[(size_t)i * d + q] - w[q];
                acc += e * e;
            }
            if (acc > bd) {
                bd = acc;
                p1 = i;
            }
        }
        bd = -1;
        for (int i = 0; i < nc_; i++) {
            double acc = 0;
            for (int q = 0; q < d; q++) {
                double e = w[(size_t)i * d + q] - w[(size_t)p1 * d + q];
                acc += e * e;
            }
            if (acc > bd) {
                bd = acc;
                p0 = i;
            }
        }
        std::vector<float> c1(d), c2(d);
        for (int q = 0; q < d; q++) {
            c1[q] = w[(size_t)p0 * d + q];
            c2[q] = w[(size_t)p1 * d + q];
        }
        as.assign(nc_, 0);
        for (int it = 0; it < 12; it++) {
            std::fill(c1.begin(), c1.end(), 0.f);
            std::fill(c2.begin(), c2.end(), 0.f);
            int n1 = 0, n2 = 0;
            for (int i = 0; i < nc_; i++) {
                double a1 = 0, a2 = 0;
                for (int q = 0; q < d; q++) {
                    double e1 = w[(size_t)i * d + q] - c1[q];
                    double e2 = w[(size_t)i * d + q] - c2[q];
                    a1 += e1 * e1;
                    a2 += e2 * e2;
                }
                int t = a1 <= a2 ? 0 : 1;
                as[i] = t;
                if (t == 0) {
                    n1++;
                    for (int q = 0; q < d; q++) c1[q] += w[(size_t)i * d + q];
                } else {
                    n2++;
                    for (int q = 0; q < d; q++) c2[q] += w[(size_t)i * d + q];
                }
            }
            if (!n1 || !n2) break;
            for (int q = 0; q < d; q++) {
                c1[q] /= n1;
                c2[q] /= n2;
            }
        }
        int n1 = 0;
        for (int i = 0; i < nc_; i++) n1 += as[i] == 0;
        int n2 = nc_ - n1;
        if (n1 < 3 || n2 < 3) continue;
        // separation required in the composition + profile dims (a pure copy
        // number shift must not split a genome)
        double sepAll = 0, sepShape = 0;
        int dshape = F.dt + std::max(0, F.drel);
        for (int q = 0; q < d; q++) {
            double e = c1[q] - c2[q];
            sepAll += e * e;
            if (q < dshape) sepShape += e * e;
        }
        // Hotelling-style test: under one Gaussian the statistic averages d_shape
        double tstat = ((double)n1 * n2 / (double)(n1 + n2)) * sepShape;
        if (tstat < P.split_f * (double)std::max(1, dshape)) continue;
        // a real split needs a gap: the halves must be separated by more than their
        // own internal spread (contig clouds of one genome form a continuum)
        std::vector<double> rad;
        rad.reserve(nc_);
        for (int i = 0; i < nc_; i++) {
            double acc = 0;
            const float *cc = as[i] == 0 ? c1.data() : c2.data();
            for (int q = 0; q < d; q++) {
                double e = w[(size_t)i * d + q] - cc[q];
                acc += e * e;
            }
            rad.push_back(std::sqrt(acc));
        }
        size_t qi = (size_t)(0.9 * (rad.size() - 1));
        std::nth_element(rad.begin(), rad.begin() + qi, rad.end());
        double gap = std::sqrt(sepShape) / std::max(rad[qi], 1e-6);
        if (gap < P.split_gap) continue;
        // cost of one vs two diagonal Gaussians in the original space
        auto logcost = [&](int g) {
            std::vector<double> sm(d, 0.0);
            double nn = 0;
            for (int i = 0; i < nc_; i++) {
                if (as[i] != g) continue;
                const float *x = &F.X[(size_t)items[start[b] + i] * d];
                for (int q = 0; q < d; q++) sm[q] += x[q];
                nn += 1.0;
            }
            if (nn <= 1) return 1e30;
            std::vector<double> mu(d);
            for (int q = 0; q < d; q++) mu[q] = sm[q] / nn;
            std::fill(sm.begin(), sm.end(), 0.0);
            for (int i = 0; i < nc_; i++) {
                if (as[i] != g) continue;
                const float *x = &F.X[(size_t)items[start[b] + i] * d];
                for (int q = 0; q < d; q++) {
                    double e = x[q] - mu[q];
                    sm[q] += e * e;
                }
            }
            double ls = 0;
            for (int q = 0; q < d; q++) {
                double vv = sm[q] / nn;
                vv = (nn * vv + P.var_prior * M.var[(size_t)b * d + q]) / (nn + P.var_prior);
                vv = std::max(vv, std::max(P.var_floor * M.var[(size_t)b * d + q], 1e-6));
                ls += std::log(vv + 1e-6);
            }
            return gauss_cost(nn, ls);
        };
        double cs1 = logcost(0), cs2 = logcost(1);
        if (cs1 > 1e29 || cs2 > 1e29) continue;
        double cOne = gauss_cost(M.cnt[b], M.lsv[b]);
        double pen = P.split_lambda * 0.5 * d * std::log((double)nc_ + 1.0);
        if (cs1 + cs2 + pen < cOne) {
            doSplit[b] = 1;
            splits++;
            for (int i = 0; i < nc_; i++) half[items[start[b] + i]] = (int8_t)as[i];
        }
    }
    if (!splits) return 0;
    std::vector<int32_t> rid0(nb, -1), rid1(nb, -1);
    int nxt = 0;
    for (int b = 0; b < nb; b++)
        if (!doSplit[b]) rid0[b] = nxt++;
    for (int b = 0; b < nb; b++)
        if (doSplit[b]) {
            rid0[b] = nxt++;
            rid1[b] = nxt++;
        }
    for (int i = 0; i < F.n; i++) {
        int l = oldlab[i];
        if (l < 0) continue;
        lab[i] = doSplit[l] ? (half[i] ? rid1[l] : rid0[l]) : rid0[l];
    }
    nb = nxt;
    fit_model(F, ds, lab, nb, P, M);
    logmsg("    split: %d splits -> %d clusters", splits, nb);
    return splits;
}

// Purity trim: drop members that sit much further from their bin centre than the
// typical member of a well behaved bin.  Foreign contigs in a merged bin are the
// far ones, so this converts chimeric bins into clean (if slightly incomplete) ones.
int refine_trim(const Feat &F, const Dataset &ds, const Model &M, const Params &P,
                std::vector<int32_t> &lab) {
    if (P.trim_k <= 0) return 0;
    int n = F.n, d = F.d;
    std::vector<double> dsel(n, 0.0);
    std::vector<char> has(n, 0);
    // Mahalanobis (variance-aware) or robust Euclidean outlier scale
#pragma omp parallel for schedule(static, 512)
    for (int i = 0; i < n; i++) {
        int l = lab[i];
        if (l < 0 || M.cnt[l] < 2) continue;
        dsel[i] = rdist(F, &F.X[(size_t)i * d], &M.mu[(size_t)l * d], P);
        has[i] = 1;
    }
    std::vector<double> v;
    v.reserve(n / 2);
    for (int i = 0; i < n; i++)
        if (has[i]) v.push_back(dsel[i] / length_corr(ds.len[i], P));
    if (v.size() < 20) return 0;
    size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double g = v[m];
    int cut = 0;
#pragma omp parallel for reduction(+ : cut) schedule(static, 512)
    for (int i = 0; i < n; i++) {
        if (!has[i]) continue;
        double lim = P.trim_k * g * length_corr(ds.len[i], P);
        // bins with a genuinely wide spread keep their looser threshold
        int l = lab[i];
        if (lim > M.thr[l]) lim = M.thr[l];
        if (dsel[i] > lim) {
            lab[i] = -1;
            cut++;
        }
    }
    logmsg("    trim: %d members removed (global median distance %.3f)", cut, g);
    return cut;
}
