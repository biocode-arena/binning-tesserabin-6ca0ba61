// TesseraBin - BGZF reader + self-contained DEFLATE decoder
#include "bgzf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>

int g_inflate_dbg = 0;
static thread_local const char *g_tag = "";
static thread_local int g_aux = 0;
size_t g_outfail = 0;
size_t inflate_outfail();
size_t inflate_outfail() { return g_outfail; }
namespace {
struct Huff {
    int counts[16];
    uint16_t symbols[320];
    int maxlen = 0;
    // optional direct lookup table
    std::vector<uint16_t> lut;   // entry = sym | (len << 9); len 0 => needs slow path
    int lutBits = 0;
};

struct BitReader {
    const uint8_t *p;
    size_t n, i = 0;
    uint32_t buf = 0;
    int cnt = 0;
    bool bad = false;

    explicit BitReader(const uint8_t *src, size_t len) : p(src), n(len) {}
    inline uint32_t need(int k) {
        // trailing padding bits of a DEFLATE stream read as zero
        while (cnt < k) {
            if (i >= n) {
                buf |= 0u << cnt;
                cnt += 8;
                continue;
            }
            buf |= (uint32_t)p[i++] << cnt;
            cnt += 8;
        }
        return buf;
    }
    inline uint32_t get(int k) {
        uint32_t v = need(k) & ((1u << k) - 1u);
        buf >>= k;
        cnt -= k;
        return v;
    }
    inline void drop(int k) {
        buf >>= k;
        cnt -= k;
    }
};

void build(Huff &h, const uint8_t *len, int nn) {
    for (int i = 0; i < 16; i++) h.counts[i] = 0;
    for (int i = 0; i < nn; i++) h.counts[len[i]]++;
    h.counts[0] = 0;
    int maxl = 0;
    for (int i = 15; i >= 1; i--)
        if (h.counts[i]) {
            maxl = i;
            break;
        }
    h.maxlen = maxl;
    uint16_t offs[16];
    offs[1] = 0;
    for (int i = 1; i < 15; i++) offs[i + 1] = offs[i] + h.counts[i];
    for (int i = 0; i < nn; i++)
        if (len[i]) h.symbols[offs[len[i]]++] = (uint16_t)i;
    h.lut.clear();
    h.lutBits = 0;
    if (maxl > 0 && maxl <= 12) {
        int bits = maxl;
        h.lutBits = bits;
        h.lut.assign(1u << bits, 0);
        int code = 0, index = 0;
        for (int l = 1; l <= bits; l++) {
            for (int c = 0; c < h.counts[l]; c++) {
                int sym = h.symbols[index++];
                // reverse code l bits into the low bits
                uint32_t rc = 0;
                int t = code;
                for (int b = 0; b < l; b++) {
                    rc = (rc << 1) | (t & 1);
                    t >>= 1;
                }
                uint16_t entry = (uint16_t)(sym | (l << 9));
                for (int hi = 0; hi < (1 << (bits - l)); hi++) h.lut[rc | (hi << l)] = entry;
                code++;
            }
            code <<= 1;
        }
    }
}

inline int decode(BitReader &br, Huff &h) {
    if (h.lutBits) {
        uint32_t v = br.need(h.lutBits);
        if (br.bad) return -1;
        uint16_t e = h.lut[v & ((1u << h.lutBits) - 1)];
        if (e) {
            br.drop(e >> 9);
            return e & 511;
        }
        return -2;  // table said 0 (invalid short code) -> error
    }
    // canonical bit-by-bit
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        code |= (int)br.get(1);
        if (br.bad) return -1;
        int count = h.counts[len];
        if (code - first < count) return h.symbols[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
        code |= 0;
    }
    return -1;
}

static const int kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
static const uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10,  11,  13,  15,  17,
                                      19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
                                      131, 163, 195, 227, 258};
static const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                                      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t kDistBase[30] = {1,    2,    3,    4,    5,    7,     9,     13,
                                       17,   25,   33,   49,   65,   97,    129,   193,
                                       257,  385,  513,  769,  1025, 1537,  2049,  3073,
                                       4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t kDistExtra[30] = {0, 0, 0,  0,  1,  1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,
                                       7, 7, 8,  8,  9,  9,  10, 10, 11, 11, 12, 12, 13, 13};
}  // namespace

size_t inflate_raw(const uint8_t *src, size_t n, uint8_t *dst, size_t dcap) {

    BitReader br(src, n);
    size_t out = 0;
    int last = 0;
    static uint8_t fixedLit[288], fixedDist[30];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 144; i++) fixedLit[i] = 8;
        for (int i = 144; i < 256; i++) fixedLit[i] = 9;
        for (int i = 256; i < 280; i++) fixedLit[i] = 7;
        for (int i = 280; i < 288; i++) fixedLit[i] = 8;
        for (int i = 0; i < 30; i++) fixedDist[i] = 5;
        init = true;
    }
    Huff hl, hd;
    bool haveDyn = false;
    while (!last) {
        last = (int)br.get(1);
        int type = (int)br.get(2);
        if (g_inflate_dbg) fprintf(stderr, "  block last=%d type=%d at out=%zu bits_left=%d\n", last, type, out, br.cnt);
        if (type == 0) {
            br.drop(br.cnt % 8);
            auto pull = [&](uint8_t *d, size_t want) -> bool {
                size_t have = (size_t)(br.cnt / 8);
                size_t use = std::min(have, want);
                for (size_t t = 0; t < use; t++) d[t] = (uint8_t)(br.buf >> (8 * t));
                br.drop((int)use * 8);
                if (use < want) {
                    size_t need = want - use;
                    if (br.i + need > br.n) return false;
                    memcpy(d + use, br.p + br.i, need);
                    br.i += need;
                }
                return true;
            };
            uint8_t lb[4];
            if (!pull(lb, 4)) { g_tag = "stored-hdr"; return (size_t)-1; }
            uint16_t l = (uint16_t)(lb[0] | (lb[1] << 8));
            if (out + l > dcap) { g_tag = "stored-len"; return (size_t)-1; }
            if (!pull(dst + out, l)) { g_tag = "stored-data"; return (size_t)-1; }
            out += l;
            continue;
        }
        if (type == 1) {
            build(hl, fixedLit, 288);
            build(hd, fixedDist, 30);
            haveDyn = false;
        } else if (type == 2) {
            int hlit = (int)br.get(5) + 257;
            int hdist = (int)br.get(5) + 1;
            int hclen = (int)br.get(4) + 4;
            if (hlit > 288 || hdist > 30) { g_tag="dyn-bounds"; return (size_t)-1; }
            uint8_t clens[19] = {0};
            for (int i = 0; i < hclen; i++) clens[kOrder[i]] = (uint8_t)br.get(3);
            Huff hc;
            build(hc, clens, 19);
            uint8_t lens[288 + 30];
            memset(lens, 0, sizeof(lens));
            int i = 0;
            while (i < hlit + hdist) {
                int s = decode(br, hc);
                if (s < 0) { g_tag = "codelen"; return (size_t)-1; }
                if (s < 16) {
                    lens[i++] = (uint8_t)s;
                } else if (s == 16) {
                    if (i == 0) { g_tag = "codelen16"; return (size_t)-1; }
                    uint8_t prev = lens[i - 1];
                    int rep = 3 + (int)br.get(2);
                    while (rep-- && i < hlit + hdist) lens[i++] = prev;
                } else if (s == 17) {
                    int rep = 3 + (int)br.get(3);
                    while (rep-- && i < hlit + hdist) lens[i++] = 0;
                } else {
                    int rep = 11 + (int)br.get(7);
                    while (rep-- && i < hlit + hdist) lens[i++] = 0;
                }
            }
            build(hl, lens, hlit);
            build(hd, lens + hlit, hdist);
            haveDyn = true;
        } else {
            return (size_t)-1;
        }
        (void)haveDyn;
        for (;;) {
            int sym = decode(br, hl);
            if (sym < 0) { g_tag = "litlen"; g_aux = sym; g_outfail = out; return (size_t)-1; }
            if (sym < 256) {
                if (out >= dcap) { g_tag = "litout"; return (size_t)-1; }
                dst[out++] = (uint8_t)sym;
            } else if (sym == 256) {
                break;
            } else {
                sym -= 257;
                if (sym >= 29) { g_tag = "lengthsym"; return (size_t)-1; }
                uint32_t len = kLenBase[sym] + br.get(kLenExtra[sym]);
                int ds = decode(br, hd);
                if (ds < 0 || ds >= 30) { g_tag = "distsym"; g_outfail = out; return (size_t)-1; }
                uint32_t dist = kDistBase[ds] + br.get(kDistExtra[ds]);
                if (dist > out || out + len > dcap) { g_tag = "copyrange"; return (size_t)-1; }
                const uint8_t *s = dst + out - dist;
                uint8_t *d = dst + out;
                if (len <= dist) {
                    memcpy(d, s, len);
                } else {
                    // overlapping copy: ascending byte loop (LZ77 semantics)
                    for (uint32_t k = 0; k < len; k++) d[k] = d[(ptrdiff_t)k - (ptrdiff_t)dist];
                }
                out += len;
            }
        }
    }
    return out;
}

bool Bgzf::open(const std::string &path, int64_t start) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct stat st;
    fstat(fd, &st);
    fsize = st.st_size;
    pos = start;
    outPos = outLen = 0;
    comp.resize(1 << 17);
    out.resize(1 << 17);
    return true;
}

void Bgzf::close() {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

bool Bgzf::nextBlock() {
    outPos = outLen = 0;
    if (pos >= fsize) return false;
    uint8_t hdr[12];
    ssize_t r = pread(fd, hdr, 12, pos);
    if (r != 12) return false;
    if (!(hdr[0] == 0x1f && hdr[1] == 0x8b)) {
        err = "not gzip at block start";
        return false;
    }
    int xlen = hdr[10] | (hdr[11] << 8);
    size_t hsize = 12 + (size_t)xlen;
    std::vector<uint8_t> ex(hsize);
    memcpy(ex.data(), hdr, 12);
    if (xlen && pread(fd, ex.data() + 12, xlen, pos + 12) != xlen) return false;
    int bsize = (int)ex[hsize - 2] + 256 * (int)ex[hsize - 1];  // total block size - 1
    if (bsize <= 0) return false;
    size_t dlen = (size_t)bsize + 1 - hsize - 8;
    comp.resize(dlen);
    if (pread(fd, comp.data(), dlen, pos + hsize) != (ssize_t)dlen) return false;
    uint8_t tail[8];
    if (pread(fd, tail, 8, pos + hsize + dlen) != 8) return false;
    int bsize_used = bsize;
    size_t isize = (size_t)tail[4] | ((size_t)tail[5] << 8) | ((size_t)tail[6] << 16) |
                   ((size_t)tail[7] << 24);
    pos += (size_t)bsize + 1;
    if (isize == 0) {
        eofMarker = true;
        return false;
    }
    out.resize(isize ? isize : 1);
    size_t got = inflate_raw(comp.data(), dlen, out.data(), isize);
    if (got == (size_t)-1 && inflate_outfail() == isize) got = isize;  // complete output, trailing bits only
    if (got == (size_t)-1) {
        err = "inflate failed";
        if (getenv("TB_DBG")) fprintf(stderr, "  inflate fail %s aux=%d at block off=%lld dlen=%zu isize=%zu out=%zu\n",
                                     g_tag ? g_tag : "?", g_aux, (long long)(pos - bsize_used - 1), dlen, isize, got);
        return false;
    }
    outLen = got;
    return got > 0;
}

bool Bgzf::ensure(size_t n) {
    if (avail() >= n) return true;
    if (!nextBlock()) return false;
    return avail() >= n;
}

bool Bgzf::read(void *dst, size_t n) {
    size_t off = 0;
    while (off < n) {
        if (!avail() && !nextBlock()) return false;
        size_t take = std::min(n - off, avail());
        memcpy((uint8_t *)dst + off, data(), take);
        consume(take);
        off += take;
    }
    return true;
}
