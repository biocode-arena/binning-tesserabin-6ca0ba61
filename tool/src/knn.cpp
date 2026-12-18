// TesseraBin - exact blocked k-nearest-neighbour search on the combined feature space
#include "common.h"

void knn_search_mat(const float *XM, int dfull, const std::vector<int32_t> &rows, int k,
                    std::vector<int32_t> &nbr, std::vector<float> &dsq);

void knn_search(const Feat &F, const std::vector<int32_t> &rows, int k,
                std::vector<int32_t> &nbr, std::vector<float> &dsq) {
    knn_search_mat(F.X.data(), F.d, rows, k, nbr, dsq);
}

void knn_search_mat(const float *XM, int d, const std::vector<int32_t> &rows, int k,
                    std::vector<int32_t> &nbr, std::vector<float> &dsq) {
    int m = (int)rows.size();
    nbr.assign((size_t)m * k, -1);
    dsq.assign((size_t)m * k, 1e30f);
    if (m == 0) return;
    if (k > m - 1) k = std::max(1, m - 1);

    std::vector<float> Xr((size_t)m * d);
#pragma omp parallel for schedule(static, 1024)
    for (int i = 0; i < m; i++)
        memcpy(&Xr[(size_t)i * d], &XM[(size_t)rows[i] * d], sizeof(float) * d);

    std::vector<float> Xt((size_t)d * m);
#pragma omp parallel for schedule(static, 256)
    for (int j = 0; j < m; j++)
        for (int q = 0; q < d; q++) Xt[(size_t)q * m + j] = Xr[(size_t)j * d + q];

    std::vector<float> nrm(m);
#pragma omp parallel for schedule(static, 1024)
    for (int i = 0; i < m; i++) nrm[i] = dotp(&Xr[(size_t)i * d], &Xr[(size_t)i * d], d);

    const int BR = 32, CT = 2048;
#pragma omp parallel
    {
        std::vector<float> tile((size_t)BR * CT), bv((size_t)d * CT);
#pragma omp for schedule(dynamic, 1)
        for (int r0 = 0; r0 < m; r0 += BR) {
            int nr = std::min(BR, m - r0);
            for (int c0 = 0; c0 < m; c0 += CT) {
                int nc = std::min(CT, m - c0);
                for (int q = 0; q < d; q++)
                    memcpy(bv.data() + (size_t)q * nc, Xt.data() + (size_t)q * m + c0,
                           sizeof(float) * nc);
                memset(tile.data(), 0, sizeof(float) * (size_t)nr * nc);
                score_tile(&Xr[(size_t)r0 * d], bv.data(), nr, nc, d, -2.f, tile.data());
                for (int i = 0; i < nr; i++) {
                    int gi = r0 + i;
                    const float *row = &tile[(size_t)i * nc];
                    int32_t *bn = &nbr[(size_t)gi * k];
                    float *bd = &dsq[(size_t)gi * k];
                    int have = 0;
                    float worst = 1e30f;
                    for (int t = 0; t < k; t++)
                        if (bn[t] >= 0) {
                            have++;
                            if (bd[t] > worst) worst = bd[t];
                        }
                    for (int j = 0; j < nc; j++) {
                        int gj = c0 + j;
                        if (gj == gi) continue;
                        float v = row[j] + nrm[gi] + nrm[gj];
                        if (have < k || v < worst) {
                            int pos = have < k ? have : k - 1;
                            while (pos > 0 && bd[pos - 1] > v) {
                                bd[pos] = bd[pos - 1];
                                bn[pos] = bn[pos - 1];
                                pos--;
                            }
                            bd[pos] = v;
                            bn[pos] = gj;
                            if (have < k) have++;
                            worst = bd[k - 1];
                        }
                    }
                }
            }
        }
    }
}
