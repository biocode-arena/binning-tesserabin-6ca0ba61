// TesseraBin - utilities: timing, logging, linear algebra kernels
#include "common.h"

#include <cstdarg>
#include <immintrin.h>
#include <ctime>

double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

void logmsg(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[tessera %.1fs] ", now_s() - g_t0);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(ap);
}

double g_t0 = 0.0;

// ---------------------------------------------------------------- kernels
static bool g_has_avx2 = false;

void init_isa() {
#if defined(__x86_64__)
    __builtin_cpu_init();
    g_has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

__attribute__((target("avx2,fma"))) static void
tile_avx2(const float *A, const float *Bt, int nr, int nc, int d, float scale, float *C) {
    for (int k = 0; k < d; k++) {
        const float *bt = Bt + (size_t)k * nc;
        for (int r = 0; r < nr; r++) {
            float a = scale * A[(size_t)r * d + k];
            if (a == 0.f) continue;
            float *c = C + (size_t)r * nc;
            int j = 0;
            __m256 va = _mm256_set1_ps(a);
            for (; j + 16 <= nc; j += 16) {
                _mm256_storeu_ps(c + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bt + j),
                                                         _mm256_loadu_ps(c + j)));
                _mm256_storeu_ps(c + j + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(bt + j + 8),
                                                            _mm256_loadu_ps(c + j + 8)));
            }
            for (; j + 8 <= nc; j += 8)
                _mm256_storeu_ps(c + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bt + j),
                                                        _mm256_loadu_ps(c + j)));
            for (; j < nc; j++) c[j] += a * bt[j];
        }
    }
}

static void tile_base(const float *A, const float *Bt, int nr, int nc, int d, float scale,
                      float *C) {
    for (int k = 0; k < d; k++) {
        const float *bt = Bt + (size_t)k * nc;
        for (int r = 0; r < nr; r++) {
            float a = scale * A[(size_t)r * d + k];
            float *c = C + (size_t)r * nc;
            for (int j = 0; j < nc; j++) c[j] += a * bt[j];
        }
    }
}

// C[r][j] += scale * sum_k A[r][k] * Bt[k][j]
void score_tile(const float *A, const float *Bt, int nr, int nc, int d, float scale, float *C) {
    if (g_has_avx2)
        tile_avx2(A, Bt, nr, nc, d, scale, C);
    else
        tile_base(A, Bt, nr, nc, d, scale, C);
}

__attribute__((target("avx2,fma"))) static float dot_avx2(const float *a, const float *b, int d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(s0, s1);
    float out[8];
    _mm256_storeu_ps(out, s0);
    float r = 0;
    for (int i2 = 0; i2 < 8; i2++) r += out[i2];
    for (; i < d; i++) r += a[i] * b[i];
    return r;
}

float dotp(const float *a, const float *b, int d) {
    if (g_has_avx2) return dot_avx2(a, b, d);
    float r = 0;
    for (int i = 0; i < d; i++) r += a[i] * b[i];
    return r;
}

// ---------------------------------------------------------------- eigen
void jacobi_eigen(std::vector<float> &a, int n, std::vector<float> &w) {
    // a: symmetric n x n, overwritten by eigenvectors (columns)
    std::vector<float> v(n * n, 0.f);
    for (int i = 0; i < n; i++) v[(size_t)i * n + i] = 1.f;
    for (int sweep = 0; sweep < 80; sweep++) {
        double off = 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) off += std::fabs(a[(size_t)i * n + j]);
        if (off < 1e-9) break;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                float apq = a[(size_t)p * n + q];
                if (std::fabs(apq) < 1e-12) continue;
                float app = a[(size_t)p * n + p], aqq = a[(size_t)q * n + q];
                float theta = (aqq - app) / (2.f * apq);
                float t = (theta >= 0 ? 1.f : -1.f) / (std::fabs(theta) + std::sqrt(theta * theta + 1.f));
                float c = 1.f / std::sqrt(t * t + 1.f), s = t * c;
                a[(size_t)p * n + p] = app - t * apq;
                a[(size_t)q * n + q] = aqq + t * apq;
                a[(size_t)p * n + q] = 0.f;
                a[(size_t)q * n + p] = 0.f;
                for (int k = 0; k < n; k++) {
                    if (k != p && k != q) {
                        float akp = a[(size_t)k * n + p], akq = a[(size_t)k * n + q];
                        a[(size_t)k * n + p] = a[(size_t)p * n + k] = c * akp - s * akq;
                        a[(size_t)k * n + q] = a[(size_t)q * n + k] = s * akp + c * akq;
                    }
                    float vkp = v[(size_t)k * n + p], vkq = v[(size_t)k * n + q];
                    v[(size_t)k * n + p] = c * vkp - s * vkq;
                    v[(size_t)k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    std::vector<std::pair<float, int>> ev(n);
    for (int i = 0; i < n; i++) ev[i] = {a[(size_t)i * n + i], i};
    std::sort(ev.begin(), ev.end());
    w.resize(n);
    for (int i = 0; i < n; i++) {
        w[i] = ev[i].first;
        int src = ev[i].second;
        for (int k = 0; k < n; k++) a[(size_t)k * n + i] = v[(size_t)k * n + src];
    }
}

// robust distance between two points of the combined feature space:
// Euclidean over the composition block plus a capped (Huber) distance over the
// coverage block, so that a few deviating samples per contig are tolerated.
double rdist(const Feat &F, const float *xi, const float *xj, const Params &P) {
    int dt = F.dt, dc = F.dc;
    double acc = 0;
    for (int q = 0; q < dt; q++) {
        double e = (double)xi[q] - xj[q];
        acc += e * e;
    }
    double cap = P.cov_cap;
    for (int q = 0; q < dc; q++) {
        double e = std::fabs((double)xi[dt + q] - xj[dt + q]);
        if (e > cap) e = cap;
        acc += e * e;
    }
    return std::sqrt(acc);
}
