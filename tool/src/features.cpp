// TesseraBin - feature construction: tetranucleotide PCA block + coverage block
#include "common.h"

#include <random>

static double robust_scale(std::vector<float> &v) {
    if (v.empty()) return 1.0;
    size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    return std::max((double)v[m], 1e-9);
}

void build_features(const Dataset &ds, const Params &P, Feat &F) {
    int n = ds.n;
    F.n = n;
    F.seed.assign(n, 0);
    F.nodep.assign(n, 0);
    F.level.assign(n, 0.f);
    F.gcfrac.assign(n, 0.f);

    // ---------- composition: global mean / sd of tetranucleotide frequencies
    std::vector<double> pm(TNF_DIM, 0.0), pm2(TNF_DIM, 0.0);
    double nused = 0;
    for (int i = 0; i < n; i++) {
        double tot = 0;
        for (int k = 0; k < TNF_DIM; k++) tot += ds.tnf[(size_t)i * TNF_DIM + k];
        F.gcfrac[i] = ds.len[i] > 0 ? (double)ds.gc[i] / (double)ds.len[i] : 0.0;
        if (tot < 20.0 || ds.len[i] < 800) continue;
        nused++;
        for (int k = 0; k < TNF_DIM; k++) {
            double p = ds.tnf[(size_t)i * TNF_DIM + k] / tot;
            pm[k] += p;
            pm2[k] += p * p;
        }
    }
    if (nused < 1) {
        nused = 1;
        for (int k = 0; k < TNF_DIM; k++) pm[k] = 1.0 / TNF_DIM;
    }
    std::vector<float> mean(TNF_DIM), sd(TNF_DIM);
    for (int k = 0; k < TNF_DIM; k++) {
        mean[k] = (float)(pm[k] / nused);
        double var = pm2[k] / nused - (double)mean[k] * mean[k];
        sd[k] = (float)std::sqrt(std::max(var, 1e-12));
    }

    // ---------- PCA of the standardized composition (on long contigs)
    std::vector<int32_t> pcaRows;
    pcaRows.reserve(60000);
    {
        std::vector<int32_t> elig;
        elig.reserve(n);
        for (int i = 0; i < n; i++)
            if (ds.len[i] >= std::max<double>(P.min_len_seed, 1500)) elig.push_back(i);
        size_t need = std::min<size_t>(elig.size(), 60000);
        if (elig.size() <= need)
            pcaRows = std::move(elig);
        else {
            std::mt19937 rng(12345);
            std::uniform_int_distribution<size_t> pick(0, elig.size() - 1);
            std::vector<char> used(elig.size(), 0);
            while (pcaRows.size() < need) {
                size_t j = pick(rng);
                if (!used[j]) {
                    used[j] = 1;
                    pcaRows.push_back(elig[j]);
                }
            }
        }
    }
    // standardized z (shrunk toward the mean) accumulated into covariance
    std::vector<float> zbuf(TNF_DIM);
    std::vector<float> cov((size_t)TNF_DIM * TNF_DIM, 0.0f);
    double shrink = P.shrink;
    for (int32_t i : pcaRows) {
        double tot = 0;
        for (int k = 0; k < TNF_DIM; k++) tot += ds.tnf[(size_t)i * TNF_DIM + k];
        double f = 1.0 / (tot + shrink);
        for (int k = 0; k < TNF_DIM; k++) {
            double p = (ds.tnf[(size_t)i * TNF_DIM + k] + shrink * mean[k]) * f;
            zbuf[k] = (float)((p - mean[k]) / sd[k]);
        }
        for (int a = 0; a < TNF_DIM; a++) {
            double za = zbuf[a];
            float *cr = &cov[(size_t)a * TNF_DIM];
            for (int b = a; b < TNF_DIM; b++) cr[b] += za * zbuf[b];
        }
    }
    for (int a = 0; a < TNF_DIM; a++)
        for (int b = a; b < TNF_DIM; b++) {
            double v = cov[(size_t)a * TNF_DIM + b] / std::max(1.0, (double)pcaRows.size());
            cov[(size_t)a * TNF_DIM + b] = v;
            cov[(size_t)b * TNF_DIM + a] = v;
        }
    std::vector<float> evec = std::move(cov);
    std::vector<float> ev;
    jacobi_eigen(evec, TNF_DIM, ev);
    // Adaptive dimensionality: the number of leading PCs that carry the wanted
    // share of the (standardised) composition covariance. Few genomes need few
    // dimensions; a 1000-genome co-assembly needs many. Noise dimensions beyond
    // that dilute every distance, so this is the main guard against over-fitting
    // the projection size to one dataset.
    int dt = P.pca_dim;
    if (P.pca_var > 0) {
        double tot = 0;
        for (int j = 0; j < TNF_DIM; j++) tot += ev[j];
        double cum = 0;
        int need = P.pca_min;
        for (int j = 0; j < TNF_DIM; j++) {
            cum += ev[TNF_DIM - 1 - j];
            if (cum >= P.pca_var * tot) {
                need = j + 1;
                break;
            }
            need = j + 1;
        }
        dt = std::max(P.pca_min, std::min({P.pca_max, need, TNF_DIM}));
    }
    dt = std::min(dt, TNF_DIM);
    F.dt = dt;
    std::vector<float> V((size_t)TNF_DIM * dt);  // columns = PCs
    for (int k = 0; k < TNF_DIM; k++)
        for (int j = 0; j < dt; j++) V[(size_t)k * dt + j] = evec[(size_t)k * TNF_DIM + (TNF_DIM - 1 - j)];
    // Wiener-style filtering: PCs whose variance does not exceed the noise plateau
    // of the spectrum are damped, so that adding dimensions cannot inject noise.
    std::vector<float> pw(dt, 1.f);
    {
        // k-mer sampling noise in standardised space, projected on each PC:
        // var(z_k) ~ p_k(1-p_k)/sd_k^2 per k-mer draw, so a contig of length L
        // carries E[1/L] times that.
        std::vector<double> nv(TNF_DIM);
        for (int k = 0; k < TNF_DIM; k++)
            nv[k] = (double)mean[k] * (1.0 - (double)mean[k]) / std::max((double)sd[k] * sd[k], 1e-12);
        double invL = 0;
        int cntL = 0;
        for (int i = 0; i < n; i += std::max(1, n / 20000)) {
            if (ds.len[i] < P.min_len_seed) continue;
            double tot = 0;
            for (int k = 0; k < TNF_DIM; k++) tot += ds.tnf[(size_t)i * TNF_DIM + k];
            if (tot > 50) {
                invL += 1.0 / tot;
                cntL++;
            }
        }
        invL = cntL ? invL / cntL : 0.0;
        std::vector<float> tail;
        for (int j = 0; j < TNF_DIM / 2; j++) tail.push_back(ev[j]);
        std::nth_element(tail.begin(), tail.begin() + tail.size() / 2, tail.end());
        double nuPlateau = std::max((double)tail[tail.size() / 2], 1e-9);
        for (int j = 0; j < dt; j++) {
            double lam = ev[TNF_DIM - 1 - j];
            if (P.pcfilt == 0) { pw[j] = 1.f; continue; }
            double nz = 0;
            for (int k = 0; k < TNF_DIM; k++) {
                double v = evec[(size_t)k * TNF_DIM + (TNF_DIM - 1 - j)];
                nz += v * v * nv[k];
            }
            nz = P.pcfilt >= 2 ? std::max(nz * invL * P.noise_gain, nuPlateau) : nuPlateau;
            double w2 = (lam - nz) / std::max(lam, 1e-12);
            pw[j] = (float)(w2 > 0 ? std::sqrt(w2) : 0.0);
        }
        if (getenv("TB_DBG")) {
            fprintf(stderr, "PC filter: plateau=%.4f weights:", nuPlateau);
            for (int j = 0; j < std::min(dt, 12); j++) fprintf(stderr, " %.2f", pw[j]);
            fprintf(stderr, " dt=%d w[%d]=%.2f last=%.3f nz=%d invL=%.6f\n", dt, dt - 1, pw[dt - 1],
                    pw[dt - 1],
                    (int)std::count_if(pw.begin(), pw.end(), [](float x) { return x > 0; }), invL);
        }
    }

    // ---------- raw feature matrices

    F.d = F.dt + F.dc;
    F.T.assign((size_t)n * F.dt, 0.f);
#pragma omp parallel for schedule(static, 256)
    for (int i = 0; i < n; i++) {
        double tot = 0;
        for (int k = 0; k < TNF_DIM; k++) tot += ds.tnf[(size_t)i * TNF_DIM + k];
        double f = 1.0 / (tot + shrink);
        float z[TNF_DIM];
        for (int k = 0; k < TNF_DIM; k++) {
            double p = (ds.tnf[(size_t)i * TNF_DIM + k] + shrink * mean[k]) * f;
            z[k] = (float)((p - mean[k]) / sd[k]);
        }
        float *out = &F.T[(size_t)i * F.dt];
        for (int j = 0; j < F.dt; j++) {
            double s = 0;
            for (int k = 0; k < TNF_DIM; k++) s += z[k] * V[(size_t)k * F.dt + j];
            out[j] = (float)(s * pw[j]);
        }
    }

    // ---------- coverage block
    int S = ds.nsamp;
    F.dc = 0;
    F.drel = S;
    std::vector<float> Ctmp;
    {
        int dc = S + 2;
        F.dc = dc;
        Ctmp.assign((size_t)n * dc, 0.f);
        const float flo = 0.03f;
#pragma omp parallel for schedule(static, 512)
        for (int i = 0; i < n; i++) {
            double lv = 0;
            int cnt = 0;
            double dsp = 0;
            int dcnt = 0;
            float *c = &Ctmp[(size_t)i * dc];
            for (int s = 0; s < S; s++) {
                float m = ds.dmean[(size_t)i * S + s];
                float v = ds.dvar[(size_t)i * S + s];
                double z = std::log2((double)m + flo);
                c[s] = (float)z;
                lv += z;
                cnt++;
                if (m > 0.05) {
                    dsp += std::log2(((double)v + 1e-6) / ((double)m + 1e-6));
                    dcnt++;
                }
            }
            lv = cnt ? lv / cnt : 0;
            dsp = dcnt ? dsp / dcnt : 0;
            bool allzero = true;
            for (int s = 0; s < S; s++)
                if (ds.dmean[(size_t)i * S + s] > 0.02) allzero = false;
            if (S == 0 || !ds.hasdep[i] || allzero) {
                F.nodep[i] = 1;
                for (int s = 0; s < dc; s++) c[s] = 0.f;
                F.level[i] = 0.f;
                continue;
            }
            for (int s = 0; s < S; s++) c[s] = (float)(c[s] - lv);
            c[dc - 2] = (float)lv;
            c[dc - 1] = (float)dsp;
            F.level[i] = (float)lv;
        }
        // robust scale per dim using seeds
        std::vector<double> mu(dc, 0.0), sdd(dc, 0.0);
        double cnt2 = 0;
        for (int i = 0; i < n; i++) {
            if (ds.len[i] < P.min_len_seed) continue;
            if (F.nodep[i]) continue;
            cnt2++;
            for (int j = 0; j < dc; j++) {
                double x = Ctmp[(size_t)i * dc + j];
                mu[j] += x;
                sdd[j] += x * x;
            }
        }
        if (cnt2 < 2) {
            cnt2 = 1;
        }
        if (getenv("TB_DBG")) {
            fprintf(stderr, "cnt2=%.0f dc=%d\n", cnt2, dc);
            for (int j = 0; j < dc; j++)
                fprintf(stderr, "  dim%d mu=%.4f sd=%.6f  raw[0]=%.4f raw[1]=%.4f\n", j, mu[j] / cnt2,
                        sqrt(std::max(sdd[j] / cnt2 - (mu[j] / cnt2) * (mu[j] / cnt2), 0.0)),
                        Ctmp[j], Ctmp[(size_t)1 * dc + j]);
        }
        std::vector<float> csd(dc, 1.f);
        for (int j = 0; j < dc; j++) {
            double m = mu[j] / cnt2;
            double v = sdd[j] / cnt2 - m * m;
            csd[j] = (float)std::sqrt(std::max(v, 1e-8));
            mu[j] = (float)m;
        }
        // scale the differential-profile dims so that a typical seed-seed profile
        // distance is 1.41; level and dispersion keep fixed standardised weights
        std::vector<float> devs;
        devs.reserve(20000);
        for (int i = 0; i < n; i += std::max(1, n / 20000)) {
            if (ds.len[i] < P.min_len_seed || F.nodep[i]) continue;
            double s = 0;
            for (int j = 0; j < S; j++) {
                double x = (Ctmp[(size_t)i * dc + j] - mu[j]) / csd[j];
                x = std::max(-5.0, std::min(5.0, x));
                s += x * x;
            }
            devs.push_back((float)std::sqrt(s));
        }
        double medn = S > 1 ? robust_scale(devs) : 1.0;
        // The depth block holds two kinds of quantity: S-1 independent
        // differential-profile dimensions, and the absolute abundance plus the
        // dispersion. Their relative weight is set by how many independent
        // pieces of depth information the input actually carries: with one
        // library the abundance level is all there is and gets the whole block,
        // with six libraries it is one of six contributions.
        float iscale = (float)(1.0 / std::max(medn, 1e-6) * 1.41421356);
        if (S <= 1) iscale = 1.0f;
        F.Cv.assign((size_t)n * dc, 0.f);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dc; j++) {
                double x = (Ctmp[(size_t)i * dc + j] - mu[j]) / csd[j];
                x = std::max(-5.0, std::min(5.0, x));
                if (j < S)
                    x *= iscale;
                else if (j == S)
                    x *= P.w_level;
                else
                    x *= P.w_disp;
                F.Cv[(size_t)i * dc + j] = (float)x;
            }
        }
    }

    // ---------- composition scale
    {
        std::vector<float> devs;
        devs.reserve(20000);
        for (int i = 0; i < n; i += std::max(1, n / 20000)) {
            if (ds.len[i] < P.min_len_seed) continue;
            devs.push_back(dotp(&F.T[(size_t)i * F.dt], &F.T[(size_t)i * F.dt], F.dt));
        }
        double medn = std::sqrt(robust_scale(devs));
        float iscale = (float)(1.0 / std::max(medn, 1e-6) * 1.41421356);
        F.tscale = iscale;
    }

    // ---------- combined matrix
    F.d = F.dt + F.dc;
    F.X.assign((size_t)n * F.d, 0.f);
    size_t nseed = 0;
#pragma omp parallel for schedule(static, 512) reduction(+ : nseed)
    for (int i = 0; i < n; i++) {
        float *x = &F.X[(size_t)i * F.d];
        for (int j = 0; j < F.dt; j++) x[j] = F.T[(size_t)i * F.dt + j] * F.tscale * P.w_tnf;
        for (int j = 0; j < F.dc; j++) x[F.dt + j] = F.Cv[(size_t)i * F.dc + j] * P.w_cov;
        bool ok = ds.len[i] >= P.min_len_seed && !(P.nodep_seed == 0 && F.nodep[i]);
        if (ok) {
            F.seed[i] = 1;
            nseed++;
        }
    }
    // the raw composition/coverage blocks are only needed to build X; releasing
    // them keeps the peak memory of a multi-gigabase co-assembly proportional to
    // X alone (the caller frees the tetranucleotide count table)
    std::vector<float>().swap(F.T);
    std::vector<float>().swap(F.Cv);
    logmsg("features: dt=%d dc=%d seeds=%zu/%d", F.dt, F.dc, nseed, n);
}

// Estimate, per feature dimension, how much of its variance is *shared* between
// feature-space neighbours (= genome-level signal) and how much is unshared
// (= within-genome variation and measurement noise).  Dims dominated by the
// latter are damped, so the composition/coverage balance adapts to the data:
// a repeat-rich eukaryotic co-assembly down-weights depth, a bacterial
// community with strain pairs keeps it.  Neighbours come from a preliminary kNN
// in the unweighted combination, which is enough to separate signal from noise.
