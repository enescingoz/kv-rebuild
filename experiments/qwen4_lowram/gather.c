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
