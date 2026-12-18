// TesseraBin - input: contigs (with tetranucleotide counts), depth table, BAM manifest
#include "common.h"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <unordered_map>

static uint8_t g_base2[256];
static uint8_t g_dense[256];  // canonical 4-mer code -> dense index 0..135
uint8_t g_ch4[256];
static bool g_tnf_init = false;


void tnf_tables_init() {
    if (g_tnf_init) return;
    for (int i = 0; i < 256; i++) g_base2[i] = 4;
    g_base2['A'] = g_base2['a'] = 0;
    g_base2['C'] = g_base2['c'] = 1;
    g_base2['G'] = g_base2['g'] = 2;
    g_base2['T'] = g_base2['t'] = 3;
    int nxt = 0;
    for (int code = 0; code < 256; code++) {
        int b0 = (code >> 6) & 3, b1 = (code >> 4) & 3, b2 = (code >> 2) & 3, b3 = code & 3;
        int rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0);
        int canon = std::min(code, rc);
        if (code == canon)
            g_dense[code] = (uint8_t)nxt++;
        else
            g_dense[code] = g_dense[canon];
    }
    for (int i = 0; i < 256; i++) g_ch4[i] = g_dense[i];
    g_tnf_init = true;
}

struct RecInfo {
    std::string name;
    int64_t len;
    int32_t gc;
    int32_t amb;
    int32_t basecnt[4];
};

struct ThreadRecs {
    std::vector<RecInfo> rec;
    std::vector<float> rows;  // rec.size() x TNF_DIM
};

// count tetranucleotides of one sequence (span without '>' line) into acc
static void count_seq(const char *p, size_t n, float *acc, int64_t &len, int32_t &gc,
                      int32_t &amb, int32_t *basecnt) {
    int code = 0, have = 0;
    for (size_t i = 0; i < n; i++) {
        char ch = p[i];
        if (ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') continue;
        uint8_t b = g_base2[(uint8_t)ch];
        len++;
        if (b == 4) {
            amb++;
            have = 0;
            code = 0;
            continue;
        }
        if (b == 1 || b == 2) gc++;
        if (b < 4) basecnt[b]++;
        code = ((code << 2) | b) & 0xFF;
        if (have < 4) {
            have++;
            if (have == 4) acc[g_dense[code]] += 1.f;
        } else {
            acc[g_dense[code]] += 1.f;
        }
    }
}

static void parse_range(const char *buf, size_t lo, size_t hi, size_t fsize, ThreadRecs &out) {
    size_t p = lo;
    while (p < hi && p < fsize) {
        if (buf[p] != '>') {  // stray line before the first record
            const char *f2 = (const char *)memchr(buf + p, '\n', fsize - p);
            p = f2 ? (size_t)(f2 - buf) + 1 : fsize;
            continue;
        }
        size_t hs = p + 1, e = hs;
        const char *h2 = (const char *)memchr(buf + hs, '\n', fsize - hs);
        e = h2 ? (size_t)(h2 - buf) : fsize;
        std::string nm(buf + hs, e - hs);
        size_t sp = nm.find_first_of(" \t\r");
        if (sp != std::string::npos) nm.resize(sp);
        size_t seq = (e < fsize) ? e + 1 : fsize;
        size_t q = seq;
        while (q < fsize && buf[q] != '>') {
            const char *f2 = (const char *)memchr(buf + q, '\n', fsize - q);
            if (!f2) {
                q = fsize;
                break;
            }
            q = (size_t)(f2 - buf) + 1;
            if (q < fsize && buf[q] == '>') break;
        }
        float acc[TNF_DIM];
        memset(acc, 0, sizeof(acc));
        int64_t len = 0;
        int32_t gc = 0, amb = 0, bc[4] = {0, 0, 0, 0};
        if (q > seq) count_seq(buf + seq, q - seq, acc, len, gc, amb, bc);
        RecInfo r;
        r.name = std::move(nm);
        r.len = len;
        r.gc = gc;
        r.amb = amb;
        for (int z = 0; z < 4; z++) r.basecnt[z] = bc[z];
        out.rec.push_back(std::move(r));
        size_t at = out.rows.size();
        out.rows.resize(at + TNF_DIM);
        memcpy(out.rows.data() + at, acc, sizeof(acc));
        p = q;
    }
}

void read_fasta(const std::string &path, Dataset &ds, const Params &P) {
    tnf_tables_init();
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(2);
    }
    struct stat st;
    fstat(fd, &st);
    size_t fsize = (size_t)st.st_size;
    char *buf = (char *)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (buf == MAP_FAILED) {
        fprintf(stderr, "mmap failed for %s\n", path.c_str());
        exit(2);
    }
    madvise(buf, fsize, MADV_WILLNEED);

    int T = P.threads;
    std::vector<size_t> bnd(T + 1, 0);
    bnd[T] = fsize;
    for (int t = 1; t < T; t++) {
        size_t want = (size_t)((double)fsize * t / T);
        if (want < 1) want = 1;
        size_t q = want;
        while (q + 1 < fsize && !(buf[q] == '\n' && buf[q + 1] == '>')) q++;
        bnd[t] = (q + 1 < fsize) ? q + 1 : fsize;
    }
    for (int t = 1; t < T; t++)
        if (bnd[t] < bnd[t - 1]) bnd[t] = bnd[t - 1];
    std::vector<ThreadRecs> tr(T);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < T; i++) {
        size_t hi = (i + 1 < T) ? bnd[i + 1] : fsize;
        parse_range(buf, bnd[i], hi, fsize, tr[i]);
    }
    size_t total = 0;
    for (int i = 0; i < T; i++) total += tr[i].rec.size();
    ds.n = (int)total;
    ds.name.resize(total);
    ds.len.resize(total);
    ds.gc.resize(total);
    ds.amb.resize(total);
    ds.bcnt.assign(total * 4, 0);
    ds.tnf.assign(total * (size_t)TNF_DIM, 0.f);
    ds.nameIdx.reserve(total * 2);
    size_t off = 0;
    for (int i = 0; i < T; i++) {
        size_t m = tr[i].rec.size();
        if (m) {
            memcpy(ds.tnf.data() + off * TNF_DIM, tr[i].rows.data(), m * TNF_DIM * sizeof(float));
            for (size_t j = 0; j < m; j++) {
                RecInfo &r = tr[i].rec[j];
                ds.nameIdx.emplace(r.name, (int)(off + j));
                ds.name[off + j] = std::move(r.name);
                ds.len[off + j] = r.len;
                ds.gc[off + j] = r.gc;
                ds.amb[off + j] = r.amb;
                for (int z = 0; z < 4; z++) ds.bcnt[(off + j) * 4 + z] = r.basecnt[z];
            }
        }
        off += m;
    }
    tr.clear();
    // name -> index map kept implicitly through file order for depth lookup
    munmap(buf, fsize);
    close(fd);
    int64_t tot = 0;
    for (auto L : ds.len) tot += L;
    logmsg("contigs: %d  bases: %lld  names indexed", ds.n, (long long)tot);
}

void read_bams(const std::string &path, Dataset &ds) {
    ds.sample_dir = ".";
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) ds.sample_dir = path.substr(0, slash);
    FILE *f = fopen(path.c_str(), "r");
    if (!f) return;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.empty()) continue;
        if (s != "-") ds.bam_paths.push_back(ds.sample_dir + "/" + s);
    }
    fclose(f);
}

// tab-separated fields; if the line has no tabs at all (a space-separated
// variant of the table) fall back to whitespace splitting
static void tokenize_tab(char *line, std::vector<char *> &out) {
    out.clear();
    if (!strchr(line, '	')) {
        char *save = nullptr;
        for (char *t = strtok_r(line, " \r\n", &save); t; t = strtok_r(nullptr, " \r\n", &save))
            out.push_back(t);
        if (out.size() > 1) return;
        out.clear();
    }
    char *p = line;
    while (true) {
        char *t = p;
        while (*p && *p != '\t' && *p != '\n' && *p != '\r') p++;
        bool end = (*p == '\0');
        if (*p) *p++ = 0;
        out.push_back(t);
        if (end) break;
    }
}

void read_depth(const std::string &path, Dataset &ds, const Params &P) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(2);
    }
    char *line = nullptr;
    size_t cap = 0;
    ssize_t len = getline(&line, &cap, f);
    if (len <= 0) {
        fprintf(stderr, "empty depth file\n");
        exit(2);
    }
    std::vector<char *> tok;
    tokenize_tab(line, tok);
    int cols = (int)tok.size();
    int nfloat = cols - 3;  // totalAvgDepth + mean/var pairs
    ds.nsamp = nfloat > 1 ? nfloat / 2 : 0;
    if (cols < 3) {
        fprintf(stderr, "unexpected depth header\n");
        exit(2);
    }
    ds.dmean.assign((size_t)ds.n * std::max(1, ds.nsamp), 0.f);
    ds.dvar.assign((size_t)ds.n * std::max(1, ds.nsamp), 0.f);
    ds.hasdep.assign(ds.n, 0);
    int matched = 0;
    std::vector<char *> row;
    while ((len = getline(&line, &cap, f)) > 0) {
        tokenize_tab(line, row);
        if ((int)row.size() < 3) continue;
        auto it = ds.nameIdx.find(row[0]);
        if (it == ds.nameIdx.end()) continue;
        int ci = it->second;
        ds.hasdep[ci] = 1;
        for (int s = 0; s < ds.nsamp; s++) {
            size_t fm = (size_t)(3 + 2 * s);
            size_t fv = fm + 1;
            float m = (fm < row.size()) ? strtof(row[fm], nullptr) : 0.f;
            float v = (fv < row.size()) ? strtof(row[fv], nullptr) : 0.f;
            ds.dmean[(size_t)ci * ds.nsamp + s] = m;
            ds.dvar[(size_t)ci * ds.nsamp + s] = v;
        }
        matched++;
    }
    free(line);
    fclose(f);
    logmsg("depth: %d contigs matched, %d samples", matched, ds.nsamp);
}
