// TesseraBin - minimal BGZF (gzip member) stream reader with a self-contained
// DEFLATE decoder.  Used to walk BAM files for read-pair linkage.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

struct Bgzf {
    // file handle state
    int fd = -1;
    int64_t pos = 0;         // current file offset (start of the next block)
    int64_t fsize = 0;
    std::vector<uint8_t> comp;   // compressed block payload
    std::vector<uint8_t> out;    // decompressed block
    size_t outPos = 0, outLen = 0;
    bool eofMarker = false;
    std::string err;

    bool open(const std::string &path, int64_t start = 0);
    void close();
    // read the next block; returns false at end of stream
    bool nextBlock();
    // raw byte access
    bool ensure(size_t n);   // make sure at least n bytes are buffered
    const uint8_t *data() const { return out.data() + outPos; }
    size_t avail() const { return outLen - outPos; }
    void consume(size_t n) { outPos += n; }
    bool isOpen() const { return fd >= 0; }

    // helpers
    bool read(void *dst, size_t n);
    int64_t curOffset() const { return pos - (int64_t)(outLen - outPos); }
};

// decompress one raw DEFLATE stream (src[0..n)) into dst (capacity *dcap).
// returns the number of bytes written or (size_t)-1 on error.
size_t inflate_raw(const uint8_t *src, size_t n, uint8_t *dst, size_t dcap);
