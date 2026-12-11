#!/bin/sh
# Append after the ABI-15 bridge. Call once per PE present with a nonzero
# diagnostic snapshot, before either present path takes submit_lock.
set -e
cat <<'OBJC'
#if FG_BRIDGE_PRESENT && ABI >= 15
#include <stdarg.h>

enum fg_mv_number { fg_mv_uint, fg_mv_sint, fg_mv_unorm, fg_mv_snorm, fg_mv_float };
struct fg_mv_layout {
    const char *name;
    enum fg_mv_number kind;
    unsigned lanes, bytes;
};

// Uncompressed, identically sized little-endian lanes only. A scalar Uint
// sample might contain packed title data: report its bits without assigning
// those bits to velocity components. Combined depth/stencil needs a separate
// aspect extraction; do not copy or reinterpret it here.
static struct fg_mv_layout fg_mv_layout_for(MTLPixelFormat fmt)
{
#define FG_MV_CASE(F, K, N, B) case MTLPixelFormat##F: return (struct fg_mv_layout){#F, fg_mv_##K, N, B}
#define FG_MV_INT(F, N, B) FG_MV_CASE(F##Uint, uint, N, B); FG_MV_CASE(F##Sint, sint, N, B)
#define FG_MV_NORM(F, N, B) FG_MV_CASE(F##Unorm, unorm, N, B); FG_MV_CASE(F##Snorm, snorm, N, B)
#define FG_MV_8(F, N) FG_MV_INT(F, N, 1); FG_MV_NORM(F, N, 1)
#define FG_MV_16(F, N) FG_MV_INT(F, N, 2); FG_MV_NORM(F, N, 2); FG_MV_CASE(F##Float, float, N, 2)
#define FG_MV_32(F, N) FG_MV_INT(F, N, 4); FG_MV_CASE(F##Float, float, N, 4)
    switch (fmt) {
        FG_MV_8(R8, 1);    FG_MV_8(RG8, 2);    FG_MV_8(RGBA8, 4);
        FG_MV_16(R16, 1);  FG_MV_16(RG16, 2);  FG_MV_16(RGBA16, 4);
        FG_MV_32(R32, 1);  FG_MV_32(RG32, 2);  FG_MV_32(RGBA32, 4);
        FG_MV_CASE(Depth16Unorm, unorm, 1, 2);
        FG_MV_CASE(Depth32Float, float, 1, 4);
        default: return (struct fg_mv_layout){0};
    }
#undef FG_MV_32
#undef FG_MV_16
#undef FG_MV_8
#undef FG_MV_NORM
#undef FG_MV_INT
#undef FG_MV_CASE
}

static double fg_mv_value(struct fg_mv_layout l, uint32_t raw)
{
    if (l.kind == fg_mv_float) {
        if (l.bytes == 4) { float x; memcpy(&x, &raw, sizeof x); return x; }
        unsigned e = (raw >> 10) & 31u, m = raw & 1023u;
        double x = e == 31 ? (m ? NAN : INFINITY) : e ? ldexp(1. + m / 1024., (int)e - 15) : ldexp((double)m, -24);
        return raw & 0x8000u ? -x : x;
    }
    uint64_t range = UINT64_C(1) << (8 * l.bytes);
    int64_t signedValue = raw & (range >> 1) ? (int64_t)raw - (int64_t)range : (int64_t)raw;
    if (l.kind == fg_mv_sint) return (double)signedValue;
    if (l.kind == fg_mv_snorm) return fmax(-1., (double)signedValue / (double)((range >> 1) - 1));
    if (l.kind == fg_mv_unorm) return (double)raw / (double)(range - 1);
    return raw;
}

enum { fg_mv_side = 3, fg_mv_points = 9, fg_mv_pitch = 256, fg_mv_plane = fg_mv_points * fg_mv_pitch,
       fg_mv_slots = 3, fg_mv_period = 120 };
static id<MTLBuffer> fg_mv_readback[fg_mv_slots];
static _Atomic BOOL fg_mv_busy[fg_mv_slots], fg_mv_failed;
static _Atomic u64 fg_mv_first = UINT64_MAX;

static NSUInteger fg_mv_coordinate(NSUInteger size, unsigned index)
{
    return (size * (2 * index + 1)) / (2 * fg_mv_side);
}

static struct fg_mv_layout fg_mv_inspect(id<MTLTexture> t, const char *role, u64 frame)
{
    if (!t) return (struct fg_mv_layout){0};
    struct fg_mv_layout l = fg_mv_layout_for(t.pixelFormat);
    if (l.name && t.textureType == MTLTextureType2D && t.sampleCount == 1 && !t.framebufferOnly
        && t.storageMode != MTLStorageModeMemoryless && t.width && t.height)
        return l;
    FG_LOG("gamemv: frame %llu %s unavailable for readback, format %lu size %lux%lu type %lu samples %lu\n",
           frame, role, (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height,
           (unsigned long)t.textureType, (unsigned long)t.sampleCount);
    return (struct fg_mv_layout){0};
}

static void fg_mv_blit(id<MTLBlitCommandEncoder> enc, id<MTLTexture> t, id<MTLBuffer> out, NSUInteger base)
{
    for (unsigned i = 0; i < fg_mv_points; i++) {
        NSUInteger x = fg_mv_coordinate(t.width, i % fg_mv_side), y = fg_mv_coordinate(t.height, i / fg_mv_side);
        [enc copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(x, y, 0)
                 sourceSize:MTLSizeMake(1, 1, 1) toBuffer:out destinationOffset:base + i * fg_mv_pitch
                destinationBytesPerRow:fg_mv_pitch destinationBytesPerImage:0];
    }
}

static void fg_mv_append(char *line, size_t cap, size_t *used, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));
static void fg_mv_append(char *line, size_t cap, size_t *used, const char *fmt, ...)
{
    if (*used >= cap - 1) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line + *used, cap - *used, fmt, ap);
    va_end(ap);
    if (n > 0) *used += (size_t)n < cap - *used ? (size_t)n : cap - *used - 1;
}

static void fg_mv_report(const char *role, id<MTLTexture> t, struct fg_mv_layout l, const uint8_t *data,
                         u64 frame, unsigned phase, double host)
{
    char line[2304] = "";
    size_t used = 0;
    for (unsigned i = 0; i < fg_mv_points; i++) {
        NSUInteger x = fg_mv_coordinate(t.width, i % fg_mv_side), y = fg_mv_coordinate(t.height, i / fg_mv_side);
        fg_mv_append(line, sizeof line, &used, " (%lu,%lu)=", (unsigned long)x, (unsigned long)y);
        for (unsigned k = 0; k < l.lanes; k++) {
            uint32_t raw = 0;
            memcpy(&raw, data + i * fg_mv_pitch + k * l.bytes, l.bytes);
            fg_mv_append(line, sizeof line, &used, "%s%+.10g/0x%0*x", k ? "," : "",
                         fg_mv_value(l, raw), (int)(2 * l.bytes), raw);
        }
    }
    FG_LOG("gamemv: frame %llu triplet %llu index %u host %.6f %s %s(%lu) %lux%lu sample=value/raw%s\n",
           frame, frame - phase, phase, host, role, l.name, (unsigned long)t.pixelFormat,
           (unsigned long)t.width, (unsigned long)t.height, line);
}

static void fg_mv_probe(struct present_args *a)
{
    if ((!a->velocity && !a->depth) || atomic_load(&fg_mv_failed)) return;
    u64 frame = a->frame, first = atomic_load(&fg_mv_first);
    if (first == UINT64_MAX || frame < first) {
        atomic_compare_exchange_strong(&fg_mv_first, &first, frame);
        first = atomic_load(&fg_mv_first);
    }
    unsigned phase = (unsigned)((frame - first) % fg_mv_period);
    if (phase >= 3) return;
    double host = CACurrentMediaTime();
    id<MTLTexture> velocity = OBJ(a->velocity), depth = OBJ(a->depth);
    struct fg_mv_layout vl = fg_mv_inspect(velocity, "velocity", frame), dl = fg_mv_inspect(depth, "depth", frame);
    if (!vl.name && !dl.name) return;
    // Independent slots let three consecutive title frames submit even if
    // their earlier callbacks haven't run. A long stall drops a sample.
    unsigned slot = phase;
    if (atomic_exchange(&fg_mv_busy[slot], YES)) {
        FG_LOG("gamemv: frame %llu triplet %llu index %u skipped, readback busy\n", frame, frame - phase, phase);
        return;
    }
    if (!fg_mv_readback[slot])
        fg_mv_readback[slot] = [device newBufferWithLength:2 * fg_mv_plane options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = fg_mv_readback[slot];
    if (!out) {
        FG_LOG("gamemv: readback allocation failed at frame %llu\n", frame);
        atomic_store(&fg_mv_failed, YES);
        atomic_store(&fg_mv_busy[slot], NO);
        return;
    }
    pthread_mutex_lock(&submit_lock);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    if (!enc) {
        pthread_mutex_unlock(&submit_lock);
        FG_LOG("gamemv: missing blit encoder at frame %llu\n", frame);
        atomic_store(&fg_mv_busy[slot], NO);
        return;
    }
    cb.label = @"victory.framegen.gamemv.readback";
    [enc waitForFence:fence];
    for (int i = 0; i < rf_unjoined_n; i++) [enc waitForFence:rf_fence[rf_unjoined[i]]];
    if (vl.name) fg_mv_blit(enc, velocity, out, 0);
    if (dl.name) fg_mv_blit(enc, depth, out, fg_mv_plane);
    [enc updateFence:fence];
    [enc endEncoding];
    // The diagnostic join supersedes the prior untracked encoder's fence
    // history. The actual present still owns ab_present and all frame stats.
    rf_unjoined_n = 0; rf_last_kind = -1; rf_present_since = 1; rf_last_split = 0;
    if (vl.name) fg_use_snapshot(cb, velocity);
    if (dl.name) fg_use_snapshot(cb, depth);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError) {
            fg_account_gpu(done);
            if (!atomic_exchange(&fg_mv_failed, YES))
                FG_LOG("gamemv: disabled after GPU error at frame %llu: %s\n", frame, done.error.localizedDescription.UTF8String ?: "?");
        } else {
            // The block retains the snapshots and output until reading has
            // finished. No callback references the PE-owned argument struct.
            const uint8_t *bytes = out.contents;
            if (vl.name) fg_mv_report("velocity", velocity, vl, bytes, frame, phase, host);
            if (dl.name) fg_mv_report("depth", depth, dl, bytes + fg_mv_plane, frame, phase, host);
        }
        atomic_store(&fg_mv_busy[slot], NO);
    }];
    [cb commit];
    pthread_mutex_unlock(&submit_lock);
}
#endif
OBJC
