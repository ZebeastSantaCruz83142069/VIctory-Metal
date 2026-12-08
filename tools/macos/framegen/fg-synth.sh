#!/bin/sh
# Emit the scene-cut detector and bidirectional frame warper into the bridge.
set -e
. "$(dirname "$0")/fg-lib.sh"

fg_msl fgs_source <<'MSL'
#include <metal_stdlib>
using namespace metal;

struct fgs_args {
    float scale, cut, reach, t;
    uint has_confidence, debug, quality;
};

constexpr sampler fgs_linear(coord::pixel, filter::linear, address::clamp_to_edge);

inline float3 fgs_colour(float3 c)
{
    // Inspect the exponent bits even under fast-math. A bad source channel
    // must not introduce a NaN into the histogram, a sample coordinate or RGB.
    return select(float3(0), saturate(c), (as_type<uint3>(c) & 0x7f800000u) != 0x7f800000u);
}

inline float2 fgs_vector(float2 v)
{
    return all((as_type<uint2>(v) & 0x7f800000u) != 0x7f800000u) ? v : float2(0);
}

inline float fgs_conf(float c)
{
    return (as_type<uint>(c) & 0x7f800000u) != 0x7f800000u ? saturate(c) : 0.0f;
}

inline float2 fgs_motion(texture2d<float> field, float2 pos, float scale)
{
    return fgs_vector(field.sample(fgs_linear, pos / scale).xy);
}

inline float fgs_luma(float3 colour)
{
    return dot(colour, float3(0.2126f, 0.7152f, 0.0722f));
}

// One workgroup per image region. Each samples an independent 32x24 grid
// and computes two normalized 16-bin luma histograms without global atomics.
kernel void fgs_regions(texture2d<float, access::read> prev [[texture(0)]],
                        texture2d<float, access::read> curr [[texture(1)]],
                        texture2d<float> forward [[texture(2)]],
                        texture2d<float> backward [[texture(3)]],
                        texture2d<float> confidence [[texture(4)]],
                        constant fgs_args &a [[buffer(0)]],
                        device float *parts [[buffer(1)]],
                        uint region [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[32];
    threadgroup float4 sums[64];
    if (lane < 32) atomic_store_explicit(&hist[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 dimensions = float2(prev.get_width(), prev.get_height());
    uint2 r = uint2(region % 3, region / 3);
    float4 acc = 0;
    for (uint i = lane; i < 32 * 24; i += 64) {
        uint2 cell = r * uint2(32, 24) + uint2(i % 32, i / 32);
        uint2 pixel = min(uint2((float2(cell) + 0.5f) * dimensions / float2(96, 72)),
                          uint2(dimensions) - 1u);
        float2 p = float2(pixel) + 0.5f;
        float y0 = fgs_luma(fgs_colour(prev.read(pixel).rgb));
        float y1 = fgs_luma(fgs_colour(curr.read(pixel).rgb));
        atomic_fetch_add_explicit(&hist[min(uint(y0 * 16), 15u)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[16 + min(uint(y1 * 16), 15u)], 1u, memory_order_relaxed);
        float2 v = fgs_motion(forward, p, a.scale);
        float conf = a.has_confidence ? fgs_conf(confidence.sample(fgs_linear, p / a.scale).r)
                                      : 1.0f - smoothstep(1.0f, 5.0f, length(v + fgs_motion(backward, p + v, a.scale)));
        acc += float4(abs(y1 - y0), length(v), float(conf < 0.20f),
                      float(max(abs(v.x), abs(v.y)) >= a.reach));
    }
    sums[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 32; n; n >>= 1) {
        if (lane < n) sums[lane] += sums[lane + n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        float divergence = 0;
        for (uint i = 0; i < 16; i++) {
            float before = float(atomic_load_explicit(&hist[i], memory_order_relaxed));
            float after = float(atomic_load_explicit(&hist[i + 16], memory_order_relaxed));
            divergence += abs(before - after);
        }
        device float *row = parts + region * 5;
        for (uint i = 0; i < 4; i++) row[i] = sums[0][i] / (32 * 24);
        row[4] = divergence / (2 * 32 * 24);
    }
}

// Nine equal-area regions. The histogram requirement rejects a pan within
// one scene even when pixel-wise luma changes substantially. A cut must
// affect several regions to avoid classifying a moving foreground as a cut.
kernel void fgs_decide(device const float *parts [[buffer(1)]],
                       device float *stats [[buffer(2)]],
                       constant fgs_args &a [[buffer(0)]],
                       uint lane [[thread_index_in_threadgroup]])
{
    if (lane != 0) return;
    float4 mean = 0;
    float hist = 0;
    uint changed = 0;
    for (uint r = 0; r < 9; r++) {
        device const float *row = parts + r * 5;
        mean += float4(row[0], row[1], row[2], row[3]) / 9;
        hist += row[4] / 9;
        changed += uint(row[4] > 0.20f);
    }
    stats[0] = mean.x;   // mean absolute luma change
    stats[1] = float(mean.x > a.cut && hist > 0.20f && changed >= 4);
    stats[2] = mean.y;   // mean forward motion (full-resolution pixels)
    stats[3] = mean.z;   // failed matches
    stats[4] = float(mean.z > 0.80f || mean.w > 0.30f);
    stats[5] = hist;
    stats[6] = mean.w;   // fraction at or beyond the reliable search radius
    stats[7] = 0;
}

inline float fgs_difference(float3 x, float3 y)
{
    float3 d = abs(x - y);
    return max(d.x, max(d.y, d.z));
}

inline bool fgs_still(texture2d<float> prev, texture2d<float> curr, float2 p, float d)
{
    // Exact pixel matches include the one-pixel-wide edges of a static HUD.
    if (d == 0) return true;
    constexpr float limit = 2.0f / 255;
    if (d > limit) return false;
    // Each bilinear footprint samples a quadrant of the surrounding 3x3.
    // Only pixels close to static in the first place pay for this check.
    for (int y = -1; y <= 1; y += 2) {
        for (int x = -1; x <= 1; x += 2) {
            float2 q = p + 0.5f * float2(x, y);
            if (fgs_difference(fgs_colour(prev.sample(fgs_linear, q).rgb),
                               fgs_colour(curr.sample(fgs_linear, q).rgb)) > limit) return false;
        }
    }
    return true;
}

inline float2 fgs_inverse(texture2d<float> field, float2 p, float dt, float scale)
{
    float2 m = fgs_motion(field, p, scale);
    return fgs_motion(field, p - dt * m, scale);
}

inline bool fgs_inside(float2 p, float2 size)
{
    return all(p >= 0.5f) && all(p <= size - 0.5f);
}

// Large round-trip errors mark occluded points. Allow a little more error
// for fast motion, where an endpoint estimate is already several pixels wide.
inline float fgs_consistency(float2 a, float2 b)
{
    float tolerance = 1.5f + 0.04f * length(a);
    return 1.0f - smoothstep(tolerance, 3 * tolerance, length(a + b));
}

inline float4 fgs_catmull(float f)
{
    float f2 = f*f, f3 = f2*f;
    return float4(-0.5f*f + f2 - 0.5f*f3, 1 - 2.5f*f2 + 1.5f*f3,
                  0.5f*f + 2*f2 - 1.5f*f3, -0.5f*f2 + 0.5f*f3);
}

inline float3 fgs_warped_colour(texture2d<float> image, float2 source, uint quality)
{
    if (!quality) return fgs_colour(image.sample(fgs_linear, source).rgb);
    int2 last = int2(image.get_width(), image.get_height()) - 1;
    float2 xy = clamp(source - 0.5f, float2(0), float2(last));
    int2 base = int2(xy);
    float2 frac = xy - float2(base);
    if (all(frac == 0)) return fgs_colour(image.read(uint2(base)).rgb);
    // Cubic lobes can overshoot a bright silhouette. Bound the reconstruction
    // by the four texels enclosing the sample on each individual channel.
    float4 wx = fgs_catmull(frac.x), wy = fgs_catmull(frac.y);
    float3 lo = 1, hi = 0, rgb = 0;
    for (int y=0; y<4; y++) {
        float3 row = 0;
        for (int x=0; x<4; x++) {
            uint2 q = uint2(clamp(base + int2(x-1, y-1), int2(0), last));
            float3 v = fgs_colour(image.read(q).rgb);
            if ((x == 1 || x == 2) && (y == 1 || y == 2)) { lo = min(lo,v); hi = max(hi,v); }
            row += wx[x]*v;
        }
        rgb += wy[y]*row;
    }
    return clamp(rgb, lo, hi);
}

inline float3 fgs_flow_colour(float2 v)
{
    float hue = atan2(v.y, v.x) * (0.5f / M_PI_F);
    float3 wheel = saturate(abs(fract(hue + float3(0, 2.0f / 3, 1.0f / 3)) * 6 - 3) - 1);
    return wheel * saturate(length(v) / 32);
}

kernel void fgs_warp(texture2d<float> prev [[texture(0)]],
                     texture2d<float> curr [[texture(1)]],
                     texture2d<float> forward [[texture(2)]],
                     texture2d<float> backward [[texture(3)]],
                     texture2d<float> confidence [[texture(4)]],
                     texture2d<half, access::write> out [[texture(5)]],
                     constant fgs_args &a [[buffer(0)]],
                     device const float *stats [[buffer(2)]],
                     uint2 pixel [[thread_position_in_grid]])
{
    if (pixel.x >= out.get_width() || pixel.y >= out.get_height()) return;
    float2 p = float2(pixel) + 0.5f, size = float2(out.get_width(), out.get_height());
    float t = a.t;
    float3 c = fgs_colour(curr.read(pixel).rgb);
    float3 old = fgs_colour(prev.read(pixel).rgb);
    float3 result = t < 0.5f ? old : c;
    if (stats[1] > 0.5f || t == 0 || t == 1) {
        out.write(half4(half3(result), 1), pixel);
        return;
    }
    if (stats[4] > 0.5f) {
        // A whole-frame failure leaves the nearest genuine frame intact.
        if (a.debug != 2) { out.write(half4(half3(result), 1), pixel); return; }
    } else if (fgs_still(prev, curr, p, fgs_difference(old, c))) {
        result = c;
    } else {
        // Backward maps curr -> prev. For t > 1 its source is p + (t-1)*B.
        float2 b = fgs_inverse(backward, p, 1 - t, a.scale);
        float2 qc = p - (1 - t) * b;
        float2 prevFromCurr = qc + b;
        float cw = fgs_consistency(b, fgs_motion(forward, prevFromCurr, a.scale));
        float cc = a.has_confidence ? fgs_conf(confidence.sample(fgs_linear, prevFromCurr / a.scale).r) : 1.0f;
        float3 warpedC = all(b == 0) ? c : fgs_warped_colour(curr, qc, a.quality);
        cw *= float(fgs_inside(qc, size) && fgs_inside(prevFromCurr, size));
        if (t > 1) {
            // Nothing in these frames can fill a newly uncovered pixel.
            result = mix(c, warpedC, smoothstep(0.16f, 0.40f, cw * cc));
        } else {
            float2 f = fgs_inverse(forward, p, t, a.scale);
            float2 qp = p - t * f;
            float2 currFromPrev = qp + f;
            float pw = fgs_consistency(f, fgs_motion(backward, currFromPrev, a.scale));
            float pc = a.has_confidence ? fgs_conf(confidence.sample(fgs_linear, qp / a.scale).r) : 1.0f;
            float3 warpedP = all(f == 0) ? old : fgs_warped_colour(prev, qp, a.quality);
            pw *= float(fgs_inside(qp, size) && fgs_inside(currFromPrev, size));
            // Confidence is sampled bilinearly across tiles. Feather from an
            // unwarped real pixel to the warp only if either direction has a
            // reliable correspondence. With zero motion, retain the real pixel.
            float trust = smoothstep(0.16f, 0.40f, max(pw * pc, cw * cc));
            if (all(f == 0) && all(b == 0)) trust = 0;
            // Check each source against its own predicted opposite endpoint,
            // so only the mismatching side loses weight at an occlusion.
            float pd = fgs_difference(warpedP, fgs_colour(curr.sample(fgs_linear, currFromPrev).rgb));
            float cd = fgs_difference(warpedC, fgs_colour(prev.sample(fgs_linear, prevFromCurr).rgb));
            pw *= (1 - t) * (0.1f + 0.9f * pc) / (1 + 20 * pd);
            cw *= t * (0.1f + 0.9f * cc) / (1 + 20 * cd);
            if (pw + cw > 0.015f) result = mix(result, (pw * warpedP + cw * warpedC) / (pw + cw), trust);
        }
    }
    if (a.debug == 2) result = mix(result, fgs_flow_colour(fgs_motion(forward, p, a.scale)), 0.5f);
    out.write(half4(half3(result), 1), pixel);
}
MSL

cat <<'OBJC'
typedef struct {
    float scale, cut, reach, t;
    uint32_t has_confidence, debug, quality;
} fgs_args;
_Static_assert(sizeof(fgs_args) == 28, "fgs_args must match the Metal parameter block");

static id<MTLComputePipelineState> fgs_pipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString *name)
{
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> ps = fn ? [d newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!ps) FG_LOG("synth: pipeline %s: %s\n", name.UTF8String, error.localizedDescription.UTF8String ?: "function missing");
    return ps;
}

@implementation FGSynth {
    id<MTLDevice> _device;
    id<MTLComputePipelineState> _regions, _decide, _warp;
    id<MTLBuffer> _parts;
    id<MTLTexture> _prev, _curr, _forward, _backward, _confidence;
    NSUInteger _width, _height;
    fgs_args _args;
    float _reach;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)d width:(NSUInteger)w height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    if (!(self = [super init]) || !d || !w || !h || !s) return nil;
    _device = d;
    _width = w;
    _height = h;
    _args.cut = s->cut;
    _args.debug = (uint32_t)s->debug;
    _args.quality = (uint32_t)fg_env_int("VICTORY_METAL_FRAMEGEN_QUALITY", 0, 0, 1);
    // The first luma level covers two source pixels per axis. At each
    // coarser level the reliable per-axis search reach doubles.
    NSUInteger lw = (w + 1) / 2, lh = (h + 1) / 2;
    unsigned levels = 1;
    while (levels < 7 && lw > 8 && lh > 8) {
        lw = (lw + 1) / 2;
        lh = (lh + 1) / 2;
        levels++;
    }
    _args.reach = 0.95f * s->search * (1u << levels);
    _reach = _args.reach;

    NSError *error = nil;
    id<MTLLibrary> lib = [d newLibraryWithSource:fgs_source options:nil error:&error];
    if (!lib) {
        FG_LOG("synth: shader compilation: %s\n", error.localizedDescription.UTF8String);
        return nil;
    }
    _regions = fgs_pipeline(d, lib, @"fgs_regions");
    _decide = fgs_pipeline(d, lib, @"fgs_decide");
    _warp = fgs_pipeline(d, lib, @"fgs_warp");
    _parts = [d newBufferWithLength:9 * 5 * sizeof(float) options:MTLResourceStorageModePrivate];
    _parts.label = @"framegen synthesis regional histograms";
    if (!_regions || _regions.maxTotalThreadsPerThreadgroup < 64 || !_decide || !_warp || !_parts) return nil;
    return self;
}

- (void)reset
{
    _prev = nil;
    _curr = nil;
    _forward = nil;
    _backward = nil;
    _confidence = nil;
}

- (void)bindPair:(id<MTLComputeCommandEncoder>)enc
{
    [enc setTexture:_prev atIndex:0];
    [enc setTexture:_curr atIndex:1];
    [enc setTexture:_forward atIndex:2];
    [enc setTexture:_backward atIndex:3];
    // Without a confidence texture the kernels estimate validity from the
    // round trip. Bind a real texture even when the uniform disables sampling.
    [enc setTexture:_confidence ?: _forward atIndex:4];
    [enc setBytes:&_args length:sizeof(_args) atIndex:0];
}

- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr flow:(FGFlow *)flow
{
    [self reset];
    if (!cb || prev.width != _width || prev.height != _height || curr.width != _width || curr.height != _height ||
        !flow.forward || !flow.backward || !flow.flowScale) return NO;
    // Completion callbacks can inspect earlier pairs after newer pairs have
    // been encoded. A separate shared result travels with each command buffer.
    id<MTLBuffer> stats = [_device newBufferWithLength:8 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!stats) return NO;
    stats.label = @"framegen synthesis pair stats";
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return NO;
    _prev = prev;
    _curr = curr;
    _forward = flow.forward;
    _backward = flow.backward;
    _confidence = flow.confidence;
    _args.scale = (float)flow.flowScale;
    _args.reach = atomic_load(&fg_mv_fields) ? 1e9f : _reach;
    _args.has_confidence = _confidence != nil;
    enc.label = @"framegen region statistics";
    [enc setComputePipelineState:_regions];
    [self bindPair:enc];
    [enc setBuffer:_parts offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(9, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];

    enc = [cb computeCommandEncoder];
    if (!enc) {
        [self reset];
        return NO;
    }
    enc.label = @"framegen cut and motion fallback";
    [enc setComputePipelineState:_decide];
    [enc setBytes:&_args length:sizeof(_args) atIndex:0];
    [enc setBuffer:_parts offset:0 atIndex:1];
    [enc setBuffer:stats offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    _stats = stats;
    return YES;
}

- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)out
{
    if (!_prev || !cb || !(t >= 0 && t <= 2) || out.width != _width || out.height != _height ||
        out.pixelFormat != MTLPixelFormatRGBA16Float) return NO;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return NO;
    _args.t = t;
    enc.label = @"framegen warp";
    [enc setComputePipelineState:_warp];
    [self bindPair:enc];
    [enc setTexture:out atIndex:5];
    [enc setBuffer:_stats offset:0 atIndex:2];
    NSUInteger groupWidth = _warp.threadExecutionWidth;
    NSUInteger groupHeight = MIN((NSUInteger)8, _warp.maxTotalThreadsPerThreadgroup / groupWidth);
    [enc dispatchThreads:MTLSizeMake(_width, _height, 1) threadsPerThreadgroup:MTLSizeMake(groupWidth, groupHeight, 1)];
    [enc endEncoding];
    return YES;
}
@end
OBJC
