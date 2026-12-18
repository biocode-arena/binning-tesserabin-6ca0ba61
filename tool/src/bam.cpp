// TesseraBin - BAM reading: inter-contig read-pair linkage
#include "common.h"
#include "bgzf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// ---------------- FlatMap (declared in common.h) ----------------
void FlatMap::rehash(size_t c) {
    std::vector<uint64_t> ok = std::move(k);
    std::vector<uint32_t> ov = std::move(v);
    k.assign(c, 0);
    v.assign(c, 0);
    cap = c;
    mask = c - 1;
    sz = 0;
    for (size_t i = 0; i < ok.size(); i++)
        if (ok[i]) insert_add(ok[i], ov[i]);
}
void FlatMap::reserve(size_t n) {
    size_t c = 1024;
    while (c < n * 2) c <<= 1;
    if (c > cap) rehash(c);
}
void FlatMap::insert_add(uint64_t key, uint32_t add) {
    if (cap == 0 || (sz + 1) * 2 > cap) rehash(cap ? cap * 2 : 1024);
    size_t h = (size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;
    while (k[h]) {
        if (k[h] == key) {
            v[h] += add;
            return;
        }
        h = (h + 1) & mask;
    }
    k[h] = key;
    v[h] = add;
    sz++;
}
uint32_t FlatMap::get(uint64_t key) const {
    if (!cap) return 0;
    size_t h = (size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;
    while (k[h]) {
        if (k[h] == key) return v[h];
        h = (h + 1) & mask;
    }
    return 0;
}
uint64_t pairkey(int a, int b) {
    return a < b ? (((uint64_t)(uint32_t)a << 32) | (uint32_t)b)
                 : (((uint64_t)(uint32_t)b << 32) | (uint32_t)a);
}

static inline void rd_i32(const uint8_t *p, int32_t &v) {
    v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                  ((uint32_t)p[3] << 24));
}
static inline void rd_u16(const uint8_t *p, uint16_t &v) { v = (uint16_t)(p[0] | (p[1] << 8)); }

static bool bgzf_block_at(int fd, int64_t off, int64_t &next) {
    uint8_t h[18];
    if (pread(fd, h, 18, off) != 18) return false;
    if (!(h[0] == 0x1f && h[1] == 0x8b && h[2] == 8 && (h[3] & 4))) return false;
    if ((h[10] | (h[11] << 8)) != 6) return false;
    if (!(h[12] == 'B' && h[13] == 'C')) return false;
    int bsize = h[16] | (h[17] << 8);
    if (bsize <= 0) return false;
    next = off + (int64_t)bsize + 1;
    return true;
}

static int64_t find_block_start(int fd, int64_t want, int64_t fsize) {
    std::vector<uint8_t> buf(1 << 20);
    int64_t p = want;
    while (p < fsize - 20) {
        size_t rd = (size_t)std::min<int64_t>((int64_t)buf.size(), fsize - p);
        ssize_t got = pread(fd, buf.data(), rd, p);
        if (got <= 0) return fsize;
        for (size_t i = 0; i + 18 < (size_t)got; i++) {
            if (!(buf[i] == 0x1f && buf[i + 1] == 0x8b && buf[i + 2] == 8 && (buf[i + 3] & 4)))
                continue;
            int64_t cand = p + (int64_t)i;
            int64_t q = cand;
            bool ok = true;
            int depth = 0;
            for (; depth < 4; depth++) {
                int64_t nx;
                if (!bgzf_block_at(fd, q, nx) || nx > fsize) {
                    ok = false;
                    break;
                }
                q = nx;
                if (q >= fsize - 1) break;
            }
            if (ok && depth >= 2) return cand;
        }
        p += got - 18;
    }
    return fsize;
}

static bool parse_header(Bgzf &bz, std::vector<std::string> &refs) {
    std::vector<uint8_t> acc;
    auto getbytes = [&](size_t n) -> bool {
        while (acc.size() < n) {
            if (!bz.nextBlock()) return false;
            size_t have = bz.avail();
            const uint8_t *p = bz.data();
            acc.insert(acc.end(), p, p + have);
            bz.consume(have);
        }
        return true;
    };
    if (!getbytes(4)) return false;
    if (memcmp(acc.data(), "BAM\1", 4) != 0) return false;
    acc.erase(acc.begin(), acc.begin() + 4);
    if (!getbytes(4)) return false;
    int32_t ltext;
    rd_i32(acc.data(), ltext);
    acc.erase(acc.begin(), acc.begin() + 4);
    if (ltext < 0 || ltext > (1 << 28)) return false;
    if (!getbytes((size_t)ltext + 4)) return false;
    acc.erase(acc.begin(), acc.begin() + ltext);
    int32_t nref;
    rd_i32(acc.data(), nref);
    acc.erase(acc.begin(), acc.begin() + 4);
    if (nref < 0 || nref > (1 << 28)) return false;
    refs.resize(nref);
    for (int i = 0; i < nref; i++) {
        if (!getbytes(4)) return false;
        int32_t ln;
        rd_i32(acc.data(), ln);
        acc.erase(acc.begin(), acc.begin() + 4);
        if (ln <= 0 || ln > (1 << 26)) return false;
        if (!getbytes((size_t)ln + 4)) return false;
        refs[i].assign((const char *)acc.data(), ln - 1);
        acc.erase(acc.begin(), acc.begin() + ln + 4);
    }
    return true;
}

namespace {
struct Task {
    int file;
    int64_t lo, hi;
};
}

static void scan_range(const std::string &path, int64_t lo, int64_t hi,
                       const std::vector<int32_t> &refmap, int minMapq, FlatMap &out) {
    Bgzf bz;
    if (!bz.open(path, lo)) return;
    int nref = (int)refmap.size();
    int nblk = 0, nrec = 0, nbad = 0;
    while (bz.pos < hi) {
        if (!bz.nextBlock()) { nbad++; break; }
        nblk++;
        size_t have = bz.avail();
        const uint8_t *p = bz.data();
        size_t i = 0;
        while (i + 4 <= have) {
            int32_t bsize;
            rd_i32(p + i, bsize);
            if (bsize < 32 || i + 4 + (size_t)bsize > have) break;  // malformed: stop block
            const uint8_t *r = p + i + 4;
            i += 4 + (size_t)bsize;
            nrec++;
            int32_t refID, pos, nrefid;
            uint16_t flag;
            uint8_t mapq;
            rd_i32(r, refID);
            rd_i32(r + 4, pos);
            mapq = r[9];
            rd_u16(r + 14, flag);
            rd_i32(r + 20, nrefid);
            if (flag & (0x4 | 0x8 | 0x100 | 0x200 | 0x400 | 0x800)) continue;
            if (refID < 0 || nrefid < 0 || refID == nrefid) continue;
            if (refID >= nref || nrefid >= nref) continue;
            if (mapq < minMapq) continue;
            int a = refmap[refID], b = refmap[nrefid];
            if (a < 0 || b < 0) continue;
            out.insert_add(pairkey(a, b), 1);
        }
    }
    bz.close();
    if (getenv("TB_DBG"))
        fprintf(stderr, "  chunk %s [%lld,%lld): blocks=%d records=%d bad=%d pairs=%zu err=%s\n",
                path.c_str(), (long long)lo, (long long)hi, nblk, nrec, nbad, out.sz,
                bz.err.c_str());
}

void collect_links(Dataset &ds, const Params &P, FlatMap &out) {
    double t0 = now_s();
    if (const char *lf = getenv("TB_LINKS")) {
        FILE *f = fopen(lf, "r");
        if (f) {
            char *ln = nullptr;
            size_t cap = 0;
            ssize_t r;
            while ((r = getline(&ln, &cap, f)) > 0) {
                char *a = ln, *b = nullptr;
                char *p1 = strchr(ln, '\t');
                if (!p1) continue;
                *p1++ = 0;
                char *p2 = strchr(p1, '\t');
                if (!p2) continue;
                *p2++ = 0;
                int cnt = atoi(p2);
                auto ia = ds.nameIdx.find(a), ib = ds.nameIdx.find(b = p1);
                if (ia == ds.nameIdx.end() || ib == ds.nameIdx.end()) continue;
                if (cnt < P.link_min_count) continue;
                out.insert_add(pairkey(ia->second, ib->second), (uint32_t)cnt);
            }
            free(ln);
            fclose(f);
            logmsg("links: read %zu pairs from %s", out.sz, lf);
            return;
        }
    }
    if (ds.bam_paths.empty()) {
        logmsg("links: no BAMs supplied");
        return;
    }
    std::vector<Task> tasks;
    std::vector<std::vector<int32_t>> refmap(ds.bam_paths.size());
    for (size_t fi = 0; fi < ds.bam_paths.size(); fi++) {
        const std::string &path = ds.bam_paths[fi];
        Bgzf bz;
        if (!bz.open(path)) {
            logmsg("links: cannot open %s", path.c_str());
            continue;
        }
        std::vector<std::string> refs;
        if (!parse_header(bz, refs)) {
            logmsg("links: cannot parse header of %s", path.c_str());
            bz.close();
            continue;
        }
        int64_t afterHeader = bz.pos;
        bz.close();
        refmap[fi].assign(refs.size(), -1);
        int matched = 0;
        for (size_t r = 0; r < refs.size(); r++) {
            auto it = ds.nameIdx.find(refs[r]);
            if (it != ds.nameIdx.end()) {
                refmap[fi][r] = it->second;
                matched++;
            }
        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st;
        fstat(fd, &st);
        int64_t fsize = st.st_size;
        int per = std::max(1, (int)std::min<int64_t>(64, (int64_t)P.threads * 3));
        std::vector<int64_t> bnd{afterHeader};
        for (int c = 1; c < per; c++) {
            int64_t want = afterHeader + (int64_t)((double)(fsize - afterHeader) * c / per);
            int64_t got = find_block_start(fd, want, fsize);
            if (got > bnd.back() && got < fsize) bnd.push_back(got);
        }
        ::close(fd);
        bnd.push_back(fsize);
        for (size_t c = 0; c + 1 < bnd.size(); c++) tasks.push_back({(int)fi, bnd[c], bnd[c + 1]});
        logmsg("links: %s refs=%d matched=%d chunks=%zu", path.c_str(), (int)refs.size(), matched,
               bnd.size() - 1);
    }
    std::vector<FlatMap> maps(tasks.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t t = 0; t < tasks.size(); t++)
        scan_range(ds.bam_paths[tasks[t].file], tasks[t].lo, tasks[t].hi, refmap[tasks[t].file],
                   P.link_min_mapq, maps[t]);
    size_t est = 0;
    for (auto &m : maps) est += m.sz;
    out.reserve(est + 1024);
    for (auto &m : maps)
        for (size_t i = 0; i < m.k.size(); i++)
            if (m.k[i]) out.insert_add(m.k[i], m.v[i]);
    logmsg("links: %zu distinct contig pairs from %zu bam chunks in %.1fs", out.sz, tasks.size(),
           now_s() - t0);
    if (const char *dd = getenv("TB_LINKDUMP")) {
        FILE *f = fopen(dd, "w");
        if (f) {
            std::vector<std::pair<uint64_t, uint32_t>> items;
            for (size_t i = 0; i < out.k.size(); i++)
                if (out.k[i]) items.push_back({out.k[i], out.v[i]});
            for (auto &it : items) {
                int a = (int)(it.first >> 32), b = (int)(it.first & 0xffffffffu);
                fprintf(f, "%s\t%s\t%u\n", ds.name[a].c_str(), ds.name[b].c_str(), it.second);
            }
            fclose(f);
        }
    }
}
