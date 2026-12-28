// Synchronous gathers into caller-owned, contiguous MLX buffers on macOS.
// Each job writes distinct output rows. An incomplete read invalidates the job.
#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

enum { PARTS = 9, QUADRANT = 2048, GROUP = 16, WORKERS = 16 };

typedef struct {
    size_t count, workers;
    const uint32_t *ids, *slots;
    const int *fds;
    const off_t *offsets;
    const size_t *widths;
    uint8_t *const *out;
    uint8_t *const *cached;
    atomic_int error;
} Job;

static int perform(Job *j, void (*work)(void *, size_t)) {
    if (!j->workers || j->workers > WORKERS) return EINVAL;
    if (j->workers == 1) work(j, 0);
    else dispatch_apply_f(j->workers, dispatch_get_global_queue(
        QOS_CLASS_USER_INITIATED, 0), j, work);
    return atomic_load(&j->error);
}

// Up to sixteen consecutive 8 KiB blocks can be served by one preadv.
// Each has K0, K1, V0, V1. Scatter these directly to their final positions.
static void blocks(void *context, size_t id) {
    Job *j = context;
    struct iovec dst[4 * GROUP];
    size_t begin = j->count * id / j->workers;
    const size_t end = j->count * (id + 1) / j->workers;
    while (begin < end) {
        size_t i = begin;
        int n = 0;
        do {
            size_t slot = j->slots ? j->slots[i] : i;
            for (int h = 0; h < 4; ++h)
                dst[n++] = (struct iovec){j->out[h] + slot * QUADRANT, QUADRANT};
            i++;
        } while (i < end && i - begin < GROUP && j->ids[i] == j->ids[i-1] + 1);
        off_t pos = (off_t)j->ids[begin] * 4 * QUADRANT;
        ssize_t got;
        do { got = preadv(j->fds[0], dst, n, pos); } while (got < 0 && errno == EINTR);
        if (got != n * QUADRANT) {
            atomic_store(&j->error, got < 0 ? errno : EIO);
            return;
        }
        begin = i;
    }
}

int kv_rows(int fd, size_t count, const uint32_t *ids, const uint32_t *slots,
            size_t available, uint8_t *data, size_t tokens, size_t workers) {
    if (fd < 0 || !data || !ids || count > available || count > tokens / 4 ||
        available > 262144 || tokens > 1048576) return EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (ids[i] >= available || (slots && slots[i] >= tokens / 4)) return ERANGE;
    }
    uint8_t *out[4];
    for (int i = 0; i < 4; i++) out[i] = data + i * tokens * (QUADRANT / 4);
    Job j = {.count=count, .workers=workers, .ids=ids, .slots=slots,
             .fds=&fd, .out=out, .error=0};
    return perform(&j, blocks);
}

// Three quantized projections x (weights, scales, biases) per expert.
static void experts(void *context, size_t id) {
    Job *j = context;
    // A short miss list leaves readers idle. Split each expert into three
    // independent projections, keeping weights and quantization data together.
    size_t groups = j->workers >= 12 && j->count < j->workers && !j->cached ? 3 : 1;
    size_t parts = PARTS / groups;
    for (size_t job = id; job < j->count * groups; job += j->workers) {
        size_t i = job / groups;
        size_t first = (job % groups) * parts;
        size_t slot = j->slots ? j->slots[i] : i;
        for (size_t k = first; k < first + parts; k++) {
            size_t width = j->widths[k];
            uint8_t *ptr = j->out[k] + slot * width;
            if (j->cached) {
                memcpy(ptr, j->cached[k] + width * j->ids[i], width);
                continue;
            }
            off_t offset = j->offsets[k] + (off_t)(j->ids[i] * width);
            ssize_t got;
            do { got = pread(j->fds[k], ptr, width, offset); } while (got < 0 && errno == EINTR);
            if (got != (ssize_t)width) {
                atomic_store(&j->error, got < 0 ? errno : EIO);
                return;
            }
        }
    }
}

int expert_rows(const int *fds, const off_t *starts, const uint32_t *ids,
                const uint32_t *slots, size_t count, const size_t *widths,
                uint8_t *const *out, size_t capacity, size_t workers) {
    if (!fds || !starts || !ids || !widths || !out || count > capacity ||
        capacity > 256) return EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (ids[i] >= 256 || (slots && slots[i] >= capacity)) return ERANGE;
    }
    for (size_t i = 0; i < PARTS; i++) {
        if (!out[i] || fds[i] < 0 || !widths[i] || widths[i] > 2097152 ||
            starts[i] < 0 || starts[i] > INT64_MAX - 256LL * 2097152) return EINVAL;
    }
    Job j = {.count=count, .workers=workers, .ids=ids, .slots=slots,
             .fds=fds, .offsets=starts, .widths=widths, .out=out, .error=0};
    return perform(&j, experts);
}

// Copy complete original expert rows between distinct, synchronized panels.
// The caller checks layouts, disjoint backing memory and unique output slots.
int copy_rows(uint8_t *const *from, uint8_t *const *to, const size_t *widths,
              const uint32_t *ids, const uint32_t *slots, size_t count,
              size_t available, size_t capacity, size_t workers) {
    if (!from || !to || !widths || !ids || !slots || !count ||
        count > available || count > capacity || available > 256 || capacity > 256)
        return EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (ids[i] >= available || slots[i] >= capacity) return ERANGE;
    }
    for (size_t k = 0; k < PARTS; k++) {
        if (!from[k] || !to[k] || !widths[k] || widths[k] > 2097152) return EINVAL;
    }
    Job j = {.count=count, .workers=workers, .ids=ids, .slots=slots,
             .cached=from, .widths=widths, .out=to, .error=0};
    return perform(&j, experts);
}

// Each row contributes at most 512 complete blocks and one partial block.
// Caller allocates rows * 513 descriptors and rows * rows * 513 * 64 mask bytes.
int joint_layout(const uint32_t *ids, size_t rows, size_t end,
                 int64_t *blocks, int64_t *pos, uint8_t *mask, uint32_t *sizes) {
    if (rows < 2 || rows > 8 || end < 4096 + rows || end > 1048576) return EINVAL;
    uint64_t seen[8][4096];
    size_t words = (end + 255) / 256;
    size_t start = end - rows;
    for (size_t r = 0; r < rows; ++r) {
        memset(seen[r], 0, words * sizeof(uint64_t));
        size_t limit = start + r + 1;
        for (size_t j = 0; j < 512; ++j) {
            uint32_t b = ids[512*r+j];
            if (b >= limit/4) return ERANGE;
            uint64_t bit = UINT64_C(1) << (b%64);
            if (seen[r][b/64] & bit) return EINVAL;
            seen[r][b/64] |= bit;
        }
        if (limit%4) seen[r][limit/256] |= UINT64_C(1) << ((limit/4)%64);
    }
    size_t counters[16] = {0}, count = 0, tokens = 0, length = 4096;
    uint8_t flags[8*513];
    for (size_t w = 0; w < words; ++w) {
        uint64_t bits = 0;
        for (size_t r = 0; r < rows; ++r) bits |= seen[r][w];
        for (; bits; bits &= bits-1) {
            unsigned shift = __builtin_ctzll(bits);
            size_t id = 64*w+shift, lane = id%16;
            uint8_t flag = 0;
            for (size_t r = 0; r < rows; ++r)
                flag |= ((seen[r][w] >> shift) & 1) << r;
            blocks[count] = id;
            flags[count++] = flag;
            size_t dest = 64*counters[lane]++ + 4*lane;
            if (64*counters[lane] > length) length = 64*counters[lane];
            for (size_t j = 0; j < 4 && id*4+j < end; ++j)
                pos[tokens++] = dest+j;
        }
    }
    memset(mask, 0, rows * length);
    for (size_t t = 0; t < tokens; ++t) {
        size_t source = 4*blocks[t/4] + t%4;
        for (size_t r = 0; r < rows; ++r)
            mask[r*length + pos[t]] = ((flags[t/4] >> r) & 1) && source < start+r+1;
    }
    sizes[0] = count;
    sizes[1] = tokens;
    sizes[2] = length;
    return 0;
}

// Per-file, append-only KV history. The caller owns zero-initialized metadata
// and a separate slab of original 8 KiB blocks. Slot zero denotes no entry.
// Pin every hit before evicting anything, then issue misses concurrently.
enum { MAX_BLOCKS = 262144, PASS_BLOCKS = 8 * 513, SLOTS = 8192 };
typedef struct {
    uint32_t size, front, back;
    uint32_t at[MAX_BLOCKS];
    uint32_t older[SLOTS+1], newer[SLOTS+1], key[SLOTS+1];
} BlockIndex;

size_t block_index_bytes(void) { return sizeof(BlockIndex); }

static void detach(BlockIndex *p, uint32_t a) {
    uint32_t old = p->older[a], next = p->newer[a];
    if (old) p->newer[old] = next;
    else p->back = next;
    if (next) p->older[next] = old;
    else p->front = old;
}

static void touch(BlockIndex *p, uint32_t a) {
    p->older[a] = p->front;
    p->newer[a] = 0;
    if (p->front) p->newer[p->front] = a;
    else p->back = a;
    p->front = a;
}

typedef struct {
    size_t count, workers, tokens;
    const uint32_t *ids, *dest;
    uint32_t slot[PASS_BLOCKS];
    uint8_t missing[PASS_BLOCKS];
    uint8_t *slab, *out;
    int fd;
    atomic_int error;
} ReadSet;

static void cached_blocks(void *context, size_t id) {
    ReadSet *r = context;
    for (size_t i = id; i < r->count; i += r->workers) {
        uint8_t *row = r->slab + (r->slot[i]-1) * (4 * QUADRANT);
        if (r->missing[i]) {
            ssize_t got;
            off_t pos = (off_t)r->ids[i] * (4 * QUADRANT);
            do { got = pread(r->fd, row, 4 * QUADRANT, pos); } while (got < 0 && errno == EINTR);
            if (got != 4 * QUADRANT) {
                atomic_store(&r->error, got < 0 ? errno : EIO);
                return;
            }
        }
        for (int h = 0; h < 4; h++) {
            size_t dest = h * (r->tokens / 4) + r->dest[i];
            memcpy(r->out + dest * QUADRANT, row + h * QUADRANT, QUADRANT);
        }
    }
}

int reuse_kv(BlockIndex *p, uint8_t *slab, size_t capacity, int fd, size_t count,
             const uint32_t *ids, const uint32_t *dest, size_t available,
             uint8_t *out, size_t tokens, size_t workers, size_t *hits) {
    if (!p || !slab || !capacity || capacity > SLOTS || fd < 0 ||
        count > PASS_BLOCKS || count > capacity || count > available ||
        !ids || !dest || available > MAX_BLOCKS || !out || tokens > 1048576 ||
        tokens % 4 || count > tokens/4 || !workers || workers > WORKERS ||
        !hits || p->size > capacity) return EINVAL;
    ReadSet r = {.fd=fd, .slab=slab, .out=out, .ids=ids, .dest=dest,
                 .count=count, .workers=workers, .tokens=tokens};
    *hits = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t k = ids[i];
        if (k >= available || dest[i] >= tokens/4 || (i && k <= ids[i-1])) return ERANGE;
        uint32_t a = r.slot[i] = p->at[k];
        if (a) {
            detach(p, a);
            touch(p, a);
            (*hits)++;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (r.slot[i]) continue;
        uint32_t a;
        if (p->size < capacity) {
            a = ++p->size;
        } else {
            a = p->back;
            detach(p, a);
            p->at[p->key[a]] = 0;
        }
        touch(p, a);
        p->key[a] = ids[i];
        r.slot[i] = p->at[ids[i]] = a;
        r.missing[i] = 1;
    }
    if (workers == 1) cached_blocks(&r, 0);
    else dispatch_apply_f(workers, dispatch_get_global_queue(
        QOS_CLASS_USER_INITIATED, 0), &r, cached_blocks);
    return atomic_load(&r.error);
}
