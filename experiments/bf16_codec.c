// Lossless little-endian BF16 page codec. No conversion to floating point.
// The caller supplies separate, non-overlapping input and output buffers.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline unsigned exponent(uint16_t x) { return (x >> 7) & 255; }

static inline uint8_t payload(uint16_t x) {
    return (uint8_t)((x & 127) | ((x >> 8) & 128));
}

// Pick the consecutive 16 exponents with the largest combined frequency.
static unsigned window(const uint16_t *src, size_t n) {
    size_t hist[256] = {0}, count = 0, best = 0;
    unsigned base = 0;
    for (size_t i = 0; i < n; ++i)
        ++hist[exponent(src[i])];
    for (unsigned i = 0; i < 256; ++i) {
        count += hist[i];
        if (i >= 16) count -= hist[i - 16];
        if (i >= 15 && count > best) {
            best = count;
            base = i - 15;
        }
    }
    return base;
}

// Store one byte of sign and mantissa per value, then two exponent
// offsets per byte. An exceptional exponent gets a 24-bit position
// and its original 8-bit exponent. Use raw bytes if that would be smaller.
size_t bf_pack(const uint16_t *restrict src, size_t n,
               uint8_t *restrict dst, size_t capacity) {
    if (!n || n > (1u << 24) || n % 2 || capacity < 1 + 2*n)
        return 0;
    const unsigned base = window(src, n);
    dst[0] = (uint8_t)base;
    uint8_t *low = dst + 1, *offset = low + n;
    size_t at = 1 + n + n/2;
    for (size_t i = 0; i < n/2; ++i) {
        const size_t j = i + n/2;
        low[i] = payload(src[i]);
        low[j] = payload(src[j]);
        unsigned a = exponent(src[i]) - base;
        unsigned b = exponent(src[j]) - base;
        offset[i] = (uint8_t)((a & 15) | ((b & 15) << 4));
        if ((a | b) > 15) {
            for (size_t pos = i; pos < n; pos += n/2) {
                unsigned exp = exponent(src[pos]);
                if (exp - base <= 15) continue;
                if (at + 4 >= 1 + n*2) {
                    dst[0] = 255;
                    memcpy(low, src, n*2);
                    return 1 + n*2;
                }
                uint32_t patch = ((uint32_t)pos << 8) | exp;
                memcpy(dst + at, &patch, sizeof patch);
                at += sizeof patch;
            }
        }
    }
    return at;
}

static inline uint16_t combine(uint8_t x, unsigned exp) {
    return (uint16_t)((x & 127) | ((x & 128) << 8) | (exp << 7));
}

int bf_unpack(const uint8_t *restrict src, size_t bytes,
              uint16_t *restrict dst, size_t n) {
    if (!n || n > (1u << 24) || n % 2 || !bytes || bytes > 1 + 2*n)
        return 0;
    unsigned base = src[0];
    if (base == 255 && bytes == 1 + 2*n) {
        memcpy(dst, src + 1, n*2);
        return 1;
    }
    const size_t at = 1 + n + n/2;
    if (base > 240 || bytes < at || (bytes - at) % 4) return 0;
    const uint8_t *low = src + 1, *offset = low + n;
    for (size_t i = 0; i < n/2; ++i) {
        unsigned t = offset[i];
        dst[i] = combine(low[i], base + (t & 15));
        dst[i+n/2] = combine(low[i+n/2], base + (t >> 4));
    }
    for (size_t i = at; i < bytes; i += 4) {
        uint32_t patch;
        memcpy(&patch, src + i, sizeof patch);
        const size_t pos = patch >> 8;
        if (pos >= n) return 0;
        dst[pos] = combine(low[pos], patch & 255);
    }
    return 1;
}
