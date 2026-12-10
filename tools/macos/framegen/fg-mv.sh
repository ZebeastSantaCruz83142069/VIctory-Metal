#!/bin/sh
# FGGameMotion: use the title's motion vectors as FGFlow's fields.
# VICTORY_METAL_FRAMEGEN_MV=texels uses the known TAA2 resolve convention with
# GAMEMV=taa. MV=1 calibrates the units for other captures.
#
# Calibration compares 12 combinations of component signs and units (screen
# fraction, NDC or velocity texels) against zero motion. It locks after six
# wins with at least 75% of the votes. Eight consecutive informative pairs that
# lose to zero motion return calibration to the block-matching fallback.
set -e
. "$(dirname "$0")/fg-lib.sh"

fg_msl fgm_source <<'MSL'
#include <metal_stdlib>
using namespace metal;

struct fgm_args {
    float2 plane;   // the game plane's size, pixels
    float2 vsize;   // the velocity texture's size, texels
    float2 k;       // plane pixels per velocity unit (sign included), the locked hypothesis (fields only)
    float2 fsize;   // the flow fields' size, texels
    uint decode;    // 0: the value is the vector; 1: unorm, vector = value * 2 - 1
    uint stride;    // the flow fields' stride, plane pixels
};

constexpr sampler fgm_linear(coord::pixel, filter::linear, address::clamp_to_edge);

inline float2 fgm_finite(float2 v)
{
    return all((as_type<uint2>(v) & 0x7f800000u) != 0x7f800000u) ? v : float2(0);
}

// The title's motion at plane position `pos`, nearest texel (no blend of a silhouette's motion with what is behind).
inline float2 fgm_v(texture2d<float, access::read> vel, float2 pos, constant fgm_args &a)
{
    float2 t = clamp(floor(pos / a.plane * a.vsize), float2(0), a.vsize - 1);
    float2 raw = vel.read(uint2(t)).xy;
    return fgm_finite(a.decode == 1 ? raw * 2 - 1 : raw);
}

inline float fgm_luma(float4 c)
{
    float3 s = select(float3(0), saturate(c.rgb), (as_type<uint3>(c.rgb) & 0x7f800000u) != 0x7f800000u);
    return dot(s, float3(0.2126f, 0.7152f, 0.0722f));
}

// Hypothesis h < 12: unit h / 4 (0 screen fraction, 1 NDC, 2 velocity texels), x negated if h & 1, y if h & 2.
inline float2 fgm_k(uint h, constant fgm_args &a)
{
    float2 unit = h / 4 == 0 ? a.plane : h / 4 == 1 ? 0.5f * a.plane : a.plane / a.vsize;
    return float2((h & 1) ? -1.0f : 1.0f, (h & 2) ? -1.0f : 1.0f) * unit;
}

// 64 x 36 points, 64 a group: 13 summed errors (12 = no motion), then the
// displacement for each of the three unit scales so still pairs can be ignored.
kernel void fgm_test(texture2d<float> prev [[texture(0)]],
                     texture2d<float> curr [[texture(1)]],
                     texture2d<float, access::read> vel [[texture(2)]],
                     constant fgm_args &a [[buffer(0)]],
                     device float *partial [[buffer(1)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float sums[64][16];
    uint i = group * 64 + lane;
    float2 p = (float2(i % 64, i / 64) + 0.5f) / float2(64, 36) * a.plane;
    float lc = fgm_luma(curr.sample(fgm_linear, p));
    float2 v = fgm_v(vel, p, a);
    for (uint unit = 0; unit < 3; ++unit) sums[lane][13 + unit] = length(fgm_k(4 * unit, a) * v);
    for (uint h = 0; h < 13; h++) {
        float2 src = p;
        if (h < 12) {
            float2 b = fgm_k(h, a) * v;
            src = p + b;
        }
        bool inside = all(src >= 0.5f) && all(src <= a.plane - 0.5f);
        sums[lane][h] = inside ? min(abs(lc - fgm_luma(prev.sample(fgm_linear, src))), 0.2f) : 0.2f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 32; n; n >>= 1) {
        if (lane < n)
            for (uint h = 0; h < 16; h++) sums[lane][h] += sums[lane + n][h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 16) partial[group * 16 + lane] = sums[0][lane];
}

// FGFlow's fields from the title's motion (locked hypothesis k): backward (curr -> prev) at curr positions is
// k * v; forward (prev -> curr) at prev position y solves x + b(x) = y from two seeds (y and y - b(y)), keeping the
// one with the smaller round-trip residual; confidence falls with that residual.
kernel void fgm_fields(texture2d<float, access::read> vel [[texture(0)]],
                       texture2d<half, access::write> forward [[texture(1)]],
                       texture2d<half, access::write> backward [[texture(2)]],
                       texture2d<half, access::write> confidence [[texture(3)]],
                       constant fgm_args &a [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]])
{
    if (at.x >= uint(a.fsize.x) || at.y >= uint(a.fsize.y)) return;
    float2 y = (float2(at) + 0.5f) * float(a.stride);
    float2 b = a.k * fgm_v(vel, y, a);
    backward.write(half4(half2(clamp(b, -30000.0f, 30000.0f)), 0, 0), at);
    float2 best = 0;
    float residual = 1e9f;
    for (uint s = 0; s < 2; s++) {
        float2 x = s == 0 ? y : y - b;
        for (uint n = 0; n < 4; n++) x = y - a.k * fgm_v(vel, x, a);
        // Clamped velocity reads are useful during the solve, but a point
        // outside the visible image cannot supply a valid forward match.
        if (any(x < 0.5f) || any(x > a.plane - 0.5f)) continue;
        float2 bx = a.k * fgm_v(vel, x, a);
        float r = length(x + bx - y);
        if (r < residual) { residual = r; best = -bx; }
    }
    forward.write(half4(half2(clamp(best, -30000.0f, 30000.0f)), 0, 0), at);
    confidence.write(half4(half(1.0f - smoothstep(1.0f, 4.0f, residual))), at);
}
MSL

cat <<'OBJC'
typedef struct {
    float plane[2], vsize[2], k[2], fsize[2];
    uint32_t decode, stride;
} fgm_args;
_Static_assert(sizeof(fgm_args) == 40, "fgm_args must match the Metal parameter block");

enum { fgm_groups = 36, fgm_ring = 8, fgm_partial_values = 16, fgm_texels = 8 };

typedef enum { FGMOff, FGMCalibrate, FGMTaaTexels } FGMMode;

static FGMMode fgm_mode(void)
{
    static FGMMode mode;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("VICTORY_METAL_FRAMEGEN_MV");
        if (!e || !*e || !strcmp(e, "0")) return;
        if (!strcmp(e, "texels")) {
            const char *tap = getenv("VICTORY_METAL_FRAMEGEN_GAMEMV");
            if (tap && !strcmp(tap, "taa")) {
                mode = FGMTaaTexels;
                FG_LOG("mv: using TAA motion in texels (+x +y)\n");
            } else {
                FG_LOG("mv: texels mode expects the TAA capture (VICTORY_METAL_FRAMEGEN_GAMEMV=taa)\n");
            }
        } else {
            mode = FGMCalibrate;
            FG_LOG("mv: calibrating the title's motion-vector units\n");
        }
    });
    return mode;
}

static const char *fgm_name(int h)
{
    static const char *names[13] = {
        "screen +x +y", "screen -x +y", "screen +x -y", "screen -x -y",
        "ndc +x +y", "ndc -x +y", "ndc +x -y", "ndc -x -y",
        "texels +x +y", "texels -x +y", "texels +x -y", "texels -x -y", "none"};
    return h >= 0 && h < 13 ? names[h] : "?";
}

// 0: the texel is the vector (float, snorm); 1: unorm (value * 2 - 1); -1: not a format this part reads.
static int fgm_decode(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRG16Float: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA32Float: case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG8Snorm:
    case MTLPixelFormatRGBA8Snorm: case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRG11B10Float:
        return 0;
    case MTLPixelFormatRG16Unorm: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGB10A2Unorm:
        return 1;
    default:
        return -1;
    }
}

@interface FGGameMotion : NSObject
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device width:(NSUInteger)w height:(NSUInteger)h;
// Per pair: the hypothesis test, and once a hypothesis is locked, flow's forward, backward and confidence fields
// from `velocity` (curr's). YES when it wrote the fields (FGFlow's own estimate is then not needed for this pair).
- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
        velocity:(nullable id<MTLTexture>)velocity flow:(FGFlow *)flow;
@end

@implementation FGGameMotion {
    id<MTLComputePipelineState> _test, _fields;
    id<MTLBuffer> _partial[fgm_ring];
    NSUInteger _w, _h, _next;
    os_unfair_lock _lock;
    // _lock: votes per hypothesis, the locked one (-1 none), pairs in a row the lock did no better than no motion,
    // and the 5 s report's sums.
    unsigned _votes[12], _pairs, _still, _worse;
    int _locked;
    double _ratioSum, _reportAt;
    unsigned _ratioN, _fieldPairs, _flowPairs;
    BOOL _warnedFormat;
    BOOL _fixedTexels;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device width:(NSUInteger)w height:(NSUInteger)h
{
    if (!(self = [super init]) || !device || !w || !h) return nil;
    _fixedTexels = fgm_mode() == FGMTaaTexels;
    _w = w;
    _h = h;
    _locked = -1;
    _lock = OS_UNFAIR_LOCK_INIT;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:fgm_source options:nil error:&error];
    if (!lib) { FG_LOG("mv: kernels: %s\n", error.localizedDescription.UTF8String ?: "?"); return nil; }
    id<MTLFunction> f = [lib newFunctionWithName:@"fgm_fields"];
    _fields = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!_fixedTexels) {
        id<MTLFunction> t = [lib newFunctionWithName:@"fgm_test"];
        _test = t ? [device newComputePipelineStateWithFunction:t error:&error] : nil;
    }
    if (!_fields || (!_fixedTexels && (!_test || _test.maxTotalThreadsPerThreadgroup < 64))) {
        FG_LOG("mv: pipelines: %s\n", error.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    if (_fixedTexels) return self;
    for (int i = 0; i < fgm_ring; i++) {
        _partial[i] = [device newBufferWithLength:fgm_groups * fgm_partial_values * sizeof(float)
            options:MTLResourceStorageModeShared];
        if (!_partial[i]) return nil;
        _partial[i].label = @"framegen mv hypothesis test";
    }
    return self;
}

// Completion: one pair's test sums.
- (void)tally:(const float *)p
{
    double err[13] = {0}, reach[3] = {0};
    for (int g = 0; g < fgm_groups; g++) {
        const float *group = p + g * fgm_partial_values;
        for (int h = 0; h < 13; h++) err[h] += group[h];
        for (int unit = 0; unit < 3; unit++) reach[unit] += group[13 + unit];
    }
    int best = 0;
    for (int h = 1; h < 12; h++) if (err[h] < err[best]) best = h;
    double second = 1e30;
    for (int h = 0; h < 12; h++) if (h != best && err[h] < second) second = err[h];
    double none = fmax(err[12], 1e-9);
    os_unfair_lock_lock(&_lock);
    double mean_reach = reach[_locked >= 0 ? _locked / 4 : 0] / (fgm_groups * 64);
    _pairs++;
    // A pair with (almost) no motion or no change says nothing about units.
    if (mean_reach < 0.5 || err[12] < 1e-3 * fgm_groups * 64) _still++;
    else {
        if (err[best] < 0.9 * none && err[best] * 1.03 < second) _votes[best]++;
        if (_locked >= 0) {
            double r = err[_locked] / none;
            _ratioSum += r; _ratioN++;
            _worse = r >= 0.98 ? _worse + 1 : 0;
            if (_worse >= 8) {
                FG_LOG("mv: %s did no better than no motion in 8 pairs in a row (last ratio %.3f): back to block matching\n",
                       fgm_name(_locked), r);
                _locked = -1; _worse = 0;
                memset(_votes, 0, sizeof _votes);
            }
        } else {
            unsigned total = 0;
            for (int h = 0; h < 12; h++) total += _votes[h];
            if (_votes[best] >= 6 && _votes[best] * 4 >= total * 3) {
                _locked = best; _worse = 0;
                FG_LOG("mv: locked %s after %u pairs (votes %u of %u; this pair's error %.3f of no motion, next best %.3f)\n",
                       fgm_name(best), _pairs, _votes[best], total, err[best] / none, second / none);
            }
        }
    }
    double now = CACurrentMediaTime();
    if (now >= _reportAt) {
        if (_reportAt > 0) {
            char v[160]; int o = 0;
            for (int h = 0; h < 12 && o < (int)sizeof v - 8; h++) o += snprintf(v + o, sizeof v - o, "%s%u", h ? "," : "", _votes[h]);
            FG_LOG("mv: 5s: %s, pairs %u (still %u), votes [%s], lock error vs none %.3f over %u, fields from mv %u, from block matching %u\n",
                   _locked >= 0 ? fgm_name(_locked) : "not locked", _pairs, _still, v,
                   _ratioN ? _ratioSum / _ratioN : 0., _ratioN, _fieldPairs, _flowPairs);
        }
        _reportAt = now + 5.0;
        _ratioSum = 0; _ratioN = 0; _fieldPairs = 0; _flowPairs = 0;
    }
    os_unfair_lock_unlock(&_lock);
}

- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
        velocity:(nullable id<MTLTexture>)velocity flow:(FGFlow *)flow
{
    int decode = velocity ? fgm_decode(velocity.pixelFormat) : -1;
    if (velocity && decode < 0 && !_warnedFormat) {
        _warnedFormat = YES;
        FG_LOG("mv: velocity format %lu (%lux%lu) is not one this part reads; block matching only\n",
               (unsigned long)velocity.pixelFormat, (unsigned long)velocity.width, (unsigned long)velocity.height);
    }
    if (!cb || decode < 0 || (_fixedTexels && velocity.pixelFormat != MTLPixelFormatRG16Float) ||
        prev.width != _w || curr.width != _w || prev.height != _h || curr.height != _h ||
        !flow.forward || !flow.backward || !flow.confidence) {
        if (!_fixedTexels) {
            os_unfair_lock_lock(&_lock); _flowPairs++; os_unfair_lock_unlock(&_lock);
        }
        return NO;
    }
    fgm_args args = {
        {(float)_w, (float)_h}, {(float)velocity.width, (float)velocity.height}, {0, 0},
        {(float)flow.flowWidth, (float)flow.flowHeight}, (uint32_t)decode, (uint32_t)flow.flowScale};
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    e.label = @"framegen mv";
    id<MTLBuffer> partial = nil;
    int locked = fgm_texels;
    if (!_fixedTexels) {
        partial = _partial[_next++ % fgm_ring];
        [e setComputePipelineState:_test];
        [e setTexture:prev atIndex:0];
        [e setTexture:curr atIndex:1];
        [e setTexture:velocity atIndex:2];
        [e setBytes:&args length:sizeof args atIndex:0];
        [e setBuffer:partial offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(fgm_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        os_unfair_lock_lock(&_lock);
        locked = _locked;
        if (locked >= 0) _fieldPairs++; else _flowPairs++;
        os_unfair_lock_unlock(&_lock);
    }
    if (locked >= 0) {
        float unitx = locked / 4 == 0 ? (float)_w : locked / 4 == 1 ? 0.5f * _w : (float)_w / velocity.width;
        float unity = locked / 4 == 0 ? (float)_h : locked / 4 == 1 ? 0.5f * _h : (float)_h / velocity.height;
        args.k[0] = (locked & 1) ? -unitx : unitx;
        args.k[1] = (locked & 2) ? -unity : unity;
        [e setComputePipelineState:_fields];
        [e setTexture:velocity atIndex:0];
        [e setTexture:flow.forward atIndex:1];
        [e setTexture:flow.backward atIndex:2];
        [e setTexture:flow.confidence atIndex:3];
        [e setBytes:&args length:sizeof args atIndex:0];
        [e dispatchThreads:MTLSizeMake(flow.flowWidth, flow.flowHeight, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    }
    [e endEncoding];
    if (partial) {
        __weak FGGameMotion *weakSelf = self;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusCompleted) [weakSelf tally:(const float *)partial.contents];
        }];
    }
    atomic_store(&fg_mv_fields, locked >= 0);
    return locked >= 0;
}
@end
OBJC
