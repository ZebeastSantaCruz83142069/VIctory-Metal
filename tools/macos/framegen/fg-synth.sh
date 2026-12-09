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

# Depth-ordered warp (VICTORY_METAL_FRAMEGEN_DEPTH=1, 8 Dec). Compiled appended to fgs_source, whose helpers it uses,
# and only with the switch on, so a fault here cannot cost the flow warp.
fg_msl fgd_source <<'MSL'
struct fgd_args {
    float2 plane;   // the game plane (= the output), pixels
    float2 vsize;   // curr's velocity, texels: the splat grid has one cell per texel
    float2 k;       // plane pixels per velocity unit (curr -> prev, TAA texels +x +y)
    float2 dsize;   // curr's depth, texels
    float t;
    uint debug, quality, cells;
};

inline float2 fgd_motion(texture2d<float, access::read> vel, uint2 v, constant fgd_args &a)
{
    return a.k * fgs_vector(vel.read(v).xy);
}

inline uint2 fgd_texel(float2 pos, constant fgd_args &a)
{
    return uint2(clamp(floor(pos * a.vsize / a.plane), float2(0), a.vsize - 1));
}

// Larger is nearer; 0 marks an empty cell. 24-bit fixed point (no sign bit or -0 to get wrong).
inline uint fgd_key(depth2d<float, access::read> dep, uint2 v, constant fgd_args &a, uint reversed)
{
    uint2 d = uint2(min((float2(v) + 0.5f) * a.dsize / a.vsize, a.dsize - 1));
    float z = dep.read(d);
    bool finite = (as_type<uint>(z) & 0x7f800000u) != 0x7f800000u;
    float near = finite ? clamp(reversed ? z : 1.0f - z, 0.0f, 1.0f) : 0.0f;
    return uint(near * 16777215.0f) + 1u;
}

// Each curr texel's motion and depth key, read once per pair. VICTORY_METAL_FRAMEGEN_DEPTH=2 (FGD_DILATE) takes them from
// the nearest surface in the texel's 3x3 neighbourhood: the velocity is coarser than the plane, so the anti-aliased
// edge of a moving object sits partly in texels the velocity calls background, and without this that edge stays where
// curr has it, a thin outline of the object left behind on every generated frame.
kernel void fgd_dilate(texture2d<float, access::read> vel [[texture(0)]],
                       depth2d<float, access::read> dep [[texture(1)]],
                       device const uint *order [[buffer(2)]],
                       device float2 *motion [[buffer(4)]],
                       device uint *keys [[buffer(5)]],
                       constant fgd_args &a [[buffer(0)]],
                       uint2 v [[thread_position_in_grid]])
{
    uint w = uint(a.vsize.x), h = uint(a.vsize.y);
    if (v.x >= w || v.y >= h) return;
    uint bestKey = fgd_key(dep, v, a, order[0]);
    uint2 best = v;
#ifdef FGD_DILATE
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = int2(v) + int2(dx, dy);
            if ((dx == 0 && dy == 0) || q.x < 0 || q.y < 0 || q.x >= int(w) || q.y >= int(h)) continue;
            uint key = fgd_key(dep, uint2(q), a, order[0]);
            if (key > bestKey) {
                bestKey = key;
                best = uint2(q);
            }
        }
    }
#endif
    uint i = v.y * w + v.x;
    motion[i] = fgd_motion(vel, best, a);
    keys[i] = bestKey;
}

// One group of 256: which way the title's depth runs. Most of a scene is far, so under reversed Z (near = 1) most
// samples are below 0.5 and under conventional Z above it. Cleared samples (exactly 0 or 1) do not vote.
kernel void fgd_order(depth2d<float, access::read> dep [[texture(1)]],
                      device uint *order [[buffer(2)]],
                      constant fgd_args &a [[buffer(0)]],
                      uint lane [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint votes[2];
    if (lane < 2) atomic_store_explicit(&votes[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 d = uint2((float2(lane % 16, lane / 16) + 0.5f) / 16 * a.dsize);
    float z = dep.read(min(d, uint2(a.dsize) - 1u));
    if (z > 0.0f && z < 1.0f) atomic_fetch_add_explicit(&votes[z < 0.5f ? 0 : 1], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint low = atomic_load_explicit(&votes[0], memory_order_relaxed);
        uint high = atomic_load_explicit(&votes[1], memory_order_relaxed);
        order[0] = low >= high ? 1u : 0u;
        order[1] = low;
        order[2] = high;
    }
}

kernel void fgd_clear(device uint *grid [[buffer(1)]],
                      constant fgd_args &a [[buffer(0)]],
                      uint i [[thread_position_in_grid]])
{
    if (i < a.cells) grid[i] = 0;
}

// The grid cell where curr's texel v is at time t (curr -> prev is its motion), or -1 off the image.
inline int fgd_landing(device const float2 *motion, uint2 v, constant fgd_args &a)
{
    float2 x = (float2(v) + 0.5f) * a.plane / a.vsize;
    float2 y = x + (1.0f - a.t) * motion[v.y * uint(a.vsize.x) + v.x];
    float2 g = floor(y * a.vsize / a.plane);
    if (any(g < 0) || any(g >= a.vsize)) return -1;
    return int(g.y) * int(a.vsize.x) + int(g.x);
}

kernel void fgd_splat(device atomic_uint *grid [[buffer(1)]],
                      device const float2 *motion [[buffer(4)]],
                      device const uint *keys [[buffer(5)]],
                      constant fgd_args &a [[buffer(0)]],
                      uint2 v [[thread_position_in_grid]])
{
    if (v.x >= uint(a.vsize.x) || v.y >= uint(a.vsize.y)) return;
    int cell = fgd_landing(motion, v, a);
    if (cell >= 0) atomic_fetch_max_explicit(&grid[cell], keys[v.y * uint(a.vsize.x) + v.x], memory_order_relaxed);
}

// Each cell's winner records which curr texel it is (on a tie any of them: they are at one depth).
kernel void fgd_source_of(device const uint *grid [[buffer(1)]],
                          device uint *src [[buffer(3)]],
                          device const float2 *motion [[buffer(4)]],
                          device const uint *keys [[buffer(5)]],
                          constant fgd_args &a [[buffer(0)]],
                          uint2 v [[thread_position_in_grid]])
{
    if (v.x >= uint(a.vsize.x) || v.y >= uint(a.vsize.y)) return;
    uint i = v.y * uint(a.vsize.x) + v.x;
    int cell = fgd_landing(motion, v, a);
    if (cell >= 0 && grid[cell] == keys[i]) src[cell] = i;
}

#ifdef FGD_HOLD
// VICTORY_METAL_FRAMEGEN_HOLD: how much of this pair's time-t image curr uncovers too widely to fill. A hole cell counts
// when every cell within FGD_HOLD_REACH of it along the four axes is a hole as well: the splat's cracks and the thin
// slivers beside a silhouette in slow motion do not count, the wide strip a fast turn opens behind the character does.
// A hole that reaches the image's edge does not count either: what a turn brings in at the edge is open background,
// and prev has it.
kernel void fgd_holes(device const uint *grid [[buffer(1)]],
                      device atomic_uint *deep [[buffer(6)]],
                      constant fgd_args &a [[buffer(0)]],
                      uint2 v [[thread_position_in_grid]])
{
    int w = int(a.vsize.x), h = int(a.vsize.y);
    if (int(v.x) >= w || int(v.y) >= h || grid[v.y * uint(w) + v.x]) return;
    const int2 dirs[4] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1)};
    for (uint d = 0; d < 4; d++) {
        for (int r = 1; r <= FGD_HOLD_REACH; r++) {
            int2 q = int2(v) + dirs[d] * r;
            if (any(q < 0) || q.x >= w || q.y >= h) return;
            if (grid[uint(q.y) * uint(w) + uint(q.x)]) return;
        }
    }
    atomic_fetch_add_explicit(&deep[0], 1u, memory_order_relaxed);
}
#endif

inline float2 fgd_cell_motion(device const float2 *motion, device const uint *src, uint cell, constant fgd_args &a)
{
    // src is written for every cell whose key is set; the clamp keeps a stray index in the buffer anyway.
    return motion[min(src[cell], a.cells - 1u)];
}

inline float2 fgd_motion_at(device const float2 *motion, float2 pos, constant fgd_args &a)
{
    uint2 v = fgd_texel(pos, a);
    return motion[v.y * uint(a.vsize.x) + v.x];
}

#ifdef FGD_EDGE
// VICTORY_METAL_FRAMEGEN_DEPTH=3: where curr's colour is taken for a surface. The velocity is coarser than the plane,
// so next to a nearer surface that moves otherwise curr's pixel can be partly that surface (its anti-aliased edge):
// left there it is a thin outline of the moved object on every generated frame. Take the colour one texel further
// away from it instead.
inline float2 fgd_edge_source(device const float2 *motion, device const uint *keys, float2 from,
                              constant fgd_args &a)
{
    uint w = uint(a.vsize.x);
    int2 v = int2(fgd_texel(from, a)), limit = int2(a.vsize);
    uint i = uint(v.y) * w + uint(v.x);
    float self = float(keys[i]);
    float2 own = motion[i], away = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = v + int2(dx, dy);
            if ((dx == 0 && dy == 0) || any(q < 0) || any(q >= limit)) continue;
            uint j = uint(q.y) * w + uint(q.x);
            if (float(keys[j]) > 1.1f * self && length(motion[j] - own) > 1.0f) away -= float2(dx, dy);
        }
    }
    return all(away == 0) ? from : from + normalize(away) * (a.plane / a.vsize);
}
#endif

kernel void fgd_warp(texture2d<float> prev [[texture(0)]],
                     texture2d<float> curr [[texture(1)]],
                     texture2d<half, access::write> out [[texture(5)]],
                     constant fgd_args &a [[buffer(0)]],
                     device const uint *grid [[buffer(1)]],
                     device const float *stats [[buffer(2)]],
                     device const uint *src [[buffer(3)]],
                     device const float2 *motion [[buffer(4)]],
                     device const uint *keys [[buffer(5)]],
#ifdef FGD_HOLD
                     device const uint *deep [[buffer(6)]],
#endif
                     uint2 pixel [[thread_position_in_grid]])
{
    if (pixel.x >= out.get_width() || pixel.y >= out.get_height()) return;
#ifdef FGD_SPLIT_B
    // VICTORY_METAL_FRAMEGEN_SPLIT: this variant draws the right half over the main warp's frame, past a divider.
    if (pixel.x < out.get_width() / 2) return;
    if (pixel.x < out.get_width() / 2 + 2) {
        out.write(half4(1, 0, 1, 1), pixel);
        return;
    }
#endif
    float2 p = float2(pixel) + 0.5f, size = float2(out.get_width(), out.get_height());
    float t = a.t;
    float3 c = fgs_colour(curr.read(pixel).rgb);
    float3 old = fgs_colour(prev.read(pixel).rgb);
    float3 result = t < 0.5f ? old : c;
    if (stats[1] > 0.5f || stats[4] > 0.5f) {
        out.write(half4(half3(result), 1), pixel);
        return;
    }
#ifdef FGD_HOLD
    // VICTORY_METAL_FRAMEGEN_HOLD: this pair uncovers more than any fill can make up (fgd_holes): rather than invent it,
    // the generated frames show the nearer real frame, as on a cut. Counted once a pair, so its frames all agree.
    if (float(deep[0]) > FGD_HOLD * float(a.cells)) {
        out.write(half4(half3(result), 1), pixel);
        return;
    }
#endif
#ifndef FGD_STILL_MV
    if (fgs_still(prev, curr, p, fgs_difference(old, c))) {
        out.write(half4(half3(c), 1), pixel);
        return;
    }
#endif
    uint w = uint(a.vsize.x);
    int2 g = int2(fgd_texel(p, a)), limit = int2(a.vsize);
    // The nearest of curr's surfaces that are here at time t. A neighbouring cell's surface counts only where curr
    // really moves that way at the point the vector says it came from: that fills the splat's cracks without
    // growing a silhouette over what is behind it.
    uint bestKey = 0;
    float2 best = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = g + int2(dx, dy);
            if (any(q < 0) || any(q >= limit)) continue;
            uint cell = uint(q.y) * w + uint(q.x), key = grid[cell];
            if (key <= bestKey) continue;
            float2 b = fgd_cell_motion(motion, src, cell, a);
            float2 from = p - (1.0f - t) * b;
            if (!fgs_inside(from, size)) continue;
            if (length(fgd_motion_at(motion, from, a) - b) > 1.0f + 0.05f * length(b)) continue;
            bestKey = key;
            best = b;
        }
    }
    bool hole = bestKey == 0;
#ifdef FGD_STILL_MV
    // VICTORY_METAL_FRAMEGEN_HOLE=2 or 3: the still shortcut only where the surface found here does not move. A pixel
    // whose colour happens to match in prev and curr (a blown-out window, a black corner) is not still when the
    // title's velocity moves the surface over it: taking curr's pixel there left specks of the wrong surface beside
    // moving edges.
    if (!hole && length(best) < 0.5f && fgs_still(prev, curr, p, fgs_difference(old, c))) {
        out.write(half4(half3(c), 1), pixel);
        return;
    }
#endif
    if (hole) {
        // Nothing curr shows is here at time t, so curr hides it: it is behind, and prev has it.
#ifdef FGD_HOLE_LAYER
        // VICTORY_METAL_FRAMEGEN_HOLE=1 or 3: it moves like the surface right behind the one that uncovered it, not
        // like the farthest surface in sight. Under a turning, orbiting camera a window's view moves less than the
        // wall beside it, and taking its motion shifted whole strips of wall beside the character. Of the first hits
        // along eight directions the nearest is the occluder; the nearest of those clearly behind it is the layer it
        // uncovers, and the motion is the mean over the hits on that layer, nearer hits counting more.
        uint hitKey[8];
        float2 hitMotion[8];
        float hitWeight[8];
        int2 hitCell[8];
        uint hits = 0, nearKey = 0;
        for (uint d = 0; d < 8; d++) {
            float2 dir = float2(cos(float(d) * M_PI_F / 4), sin(float(d) * M_PI_F / 4));
            for (float r = 1; r <= 64; r *= 2) {
                int2 q = g + int2(round(dir * r));
                if (any(q < 0) || any(q >= limit)) break;
                uint cell = uint(q.y) * w + uint(q.x), key = grid[cell];
                if (!key) continue;
                hitKey[hits] = key;
                hitMotion[hits] = fgd_cell_motion(motion, src, cell, a);
                hitWeight[hits] = 1.0f / r;
                hitCell[hits] = q;
                hits++;
                nearKey = max(nearKey, key);
                break;
            }
        }
        uint layer = 0;
        for (uint i = 0; i < hits; i++)
            if (float(hitKey[i]) < 0.97f * float(nearKey) && hitKey[i] > layer) layer = hitKey[i];
        if (!layer) layer = nearKey;
        float2 sum = 0;
        float weight = 0;
        for (uint i = 0; i < hits; i++) {
            if (abs(float(hitKey[i]) - float(layer)) > 0.03f * float(layer)) continue;
            sum += hitWeight[i] * hitMotion[i];
            weight += hitWeight[i];
        }
        uint farKey = weight > 0.0f ? layer : ~0u;
        if (weight > 0.0f) best = sum / weight;
#ifdef FGD_HOLE_PICK
        // VICTORY_METAL_FRAMEGEN_HOLE=5 or 7: the uncovered surface comes from the frame that saw it. Prev at p + t * best
        // can still be the occluder (under an orbiting camera the background behind a head is hidden in both frames
        // near the silhouette): taking it there drew specks of hair and a pale copy of the head beside the character.
        // Curr at p - (1 - t) * best has it if its texel there is on the layer; prev has it unless the occluder, moved
        // back by its own motion, covers that point. Neither: the nearest hit on the layer is stretched over the hole.
        if (weight > 0.0f) {
            float2 occ = 0;
            float occWeight = 0;
            int nearest = -1;
            for (uint i = 0; i < hits; i++) {
                if (float(hitKey[i]) >= 0.97f * float(nearKey)) {
                    occ += hitWeight[i] * hitMotion[i];
                    occWeight += hitWeight[i];
                } else if (abs(float(hitKey[i]) - float(layer)) <= 0.03f * float(layer)
                           && (nearest < 0 || hitWeight[i] > hitWeight[nearest])) {
                    nearest = int(i);
                }
            }
            float2 cfrom = p - (1.0f - t) * best;
            bool currSees = false;
            if (fgs_inside(cfrom, size)) {
                uint2 cv = fgd_texel(cfrom, a);
                float ck = float(keys[cv.y * w + cv.x]);
                currSees = ck < 0.97f * float(nearKey) && abs(ck - float(layer)) <= 0.03f * float(layer);
            }
            float2 pfrom = p + t * best;
            bool prevSees = fgs_inside(pfrom, size);
            if (prevSees && occWeight > 0.0f) {
                float2 back = pfrom - occ / occWeight;
                if (fgs_inside(back, size)) {
                    uint2 bv = fgd_texel(back, a);
                    prevSees = float(keys[bv.y * w + bv.x]) < 0.97f * float(nearKey);
                }
            }
            if (currSees) {
                result = fgs_warped_colour(curr, cfrom, a.quality);
            } else if (prevSees) {
                result = fgs_warped_colour(prev, pfrom, a.quality);
            } else if (nearest >= 0) {
                float2 at = (float2(hitCell[nearest]) + 0.5f) * a.plane / a.vsize - (1.0f - t) * hitMotion[nearest];
                if (fgs_inside(at, size)) result = fgs_warped_colour(curr, at, a.quality);
            } else if (fgs_inside(pfrom, size)) {
                result = fgs_warped_colour(prev, pfrom, a.quality);
            }
            if (a.debug == 2) result = mix(result, float3(1, 0, 1), 0.5f);
            out.write(half4(half3(result), 1), pixel);
            return;
        }
#endif
#else
        // Its motion is the farthest surface met first along eight directions.
        uint farKey = ~0u;
        for (uint d = 0; d < 8; d++) {
            float2 dir = float2(cos(float(d) * M_PI_F / 4), sin(float(d) * M_PI_F / 4));
            for (float r = 1; r <= 64; r *= 2) {
                int2 q = g + int2(round(dir * r));
                if (any(q < 0) || any(q >= limit)) break;
                uint cell = uint(q.y) * w + uint(q.x), key = grid[cell];
                if (!key) continue;
                if (key < farKey) {
                    farKey = key;
                    best = fgd_cell_motion(motion, src, cell, a);
                }
                break;
            }
        }
#endif
        float2 from = p + t * best;
        if (farKey != ~0u && fgs_inside(from, size)) result = fgs_warped_colour(prev, from, a.quality);
    } else {
        float2 source = p - (1.0f - t) * best;
#ifdef FGD_EDGE
        source = fgd_edge_source(motion, keys, source, a);
#endif
        float3 wc = fgs_warped_colour(curr, source, a.quality);
        float2 from = p + t * best;
        float wp = 0;
        float3 pc = 0;
        if (fgs_inside(from, size)) {
            // Prev agrees only where the same surface was visible then; otherwise curr alone has it.
            pc = fgs_warped_colour(prev, from, a.quality);
#if defined(FGD_DILATE) || defined(FGD_EDGE)
            // Tighter: a partly agreeing prev pixel is mostly an anti-aliased edge of what has moved on.
            wp = (1.0f - t) * (1.0f - smoothstep(0.02f, 0.06f, fgs_difference(pc, wc)));
#else
            wp = (1.0f - t) * (1.0f - smoothstep(0.04f, 0.14f, fgs_difference(pc, wc)));
#endif
        }
        result = (wp * pc + t * wc) / (wp + t);
    }
    if (a.debug == 2) result = hole ? mix(result, float3(1, 0, 1), 0.5f) : mix(result, fgs_flow_colour(best), 0.5f);
    out.write(half4(half3(result), 1), pixel);
}
MSL

cat <<'OBJC'
typedef struct {
    float scale, cut, reach, t;
    uint32_t has_confidence, debug, quality;
} fgs_args;
_Static_assert(sizeof(fgs_args) == 28, "fgs_args must match the Metal parameter block");

typedef struct {
    float plane[2], vsize[2], k[2], dsize[2], t;
    uint32_t debug, quality, cells;
} fgd_args;
_Static_assert(sizeof(fgd_args) == 48, "fgd_args must match the Metal parameter block");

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
    // VICTORY_METAL_FRAMEGEN_DEPTH=1: the depth-ordered warp, this pair's TAA velocity and depth, and its grids.
    id<MTLComputePipelineState> _dOrder, _dDilate, _dClear, _dSplat, _dSource, _dWarp, _dWarpB;
    id<MTLBuffer> _grid, _src, _order, _motion, _keys;
    // VICTORY_METAL_FRAMEGEN_HOLD: the deep-hole count of this pair (counted at its first generated frame), and tallies.
    id<MTLComputePipelineState> _dHoles;
    id<MTLBuffer> _deep;
    BOOL _holesPending;
    double _hold;
    unsigned _holdPairs, _holdHeld, _holdBins[4];
    double _holdMax;
    BOOL _dilatePending;
    id<MTLTexture> _velocity, _depth;
    NSUInteger _gridW, _gridH;
    BOOL _orderPending;
    unsigned _depthPairs;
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
    int depthMode = fg_env_int("VICTORY_METAL_FRAMEGEN_DEPTH", 0, 0, 3);
    if (depthMode) {
        error = nil;
        NSString *dsrc = [fgs_source stringByAppendingString:fgd_source];
        if (depthMode == 2) dsrc = [@"#define FGD_DILATE 1\n" stringByAppendingString:dsrc];
        if (depthMode == 3) dsrc = [@"#define FGD_EDGE 1\n" stringByAppendingString:dsrc];
        // VICTORY_METAL_FRAMEGEN_HOLE (8 Dec, off by default): 1 fills uncovered background with the motion of the
        // layer right behind its occluder (not the farthest surface met); 2 takes the still shortcut only where the
        // surface found has no motion; 3 both.
        // 4 (with 1: 5 or 7, 8 Dec evening) takes the uncovered surface from the frame that saw it (FGD_HOLE_PICK).
        int holeMode = fg_env_int("VICTORY_METAL_FRAMEGEN_HOLE", 0, 0, 7);
        if (holeMode & 1) dsrc = [@"#define FGD_HOLE_LAYER 1\n" stringByAppendingString:dsrc];
        if (holeMode & 2) dsrc = [@"#define FGD_STILL_MV 1\n" stringByAppendingString:dsrc];
        if ((holeMode & 5) == 5) dsrc = [@"#define FGD_HOLE_PICK 1\n" stringByAppendingString:dsrc];
        if (holeMode)
            FG_LOG("synth: depth warp holes (VICTORY_METAL_FRAMEGEN_HOLE=%d):%s%s%s\n", holeMode,
                   holeMode & 1 ? " the layer behind the occluder moves them" : "",
                   holeMode & 2 ? "; still only where the surface does not move" : "",
                   (holeMode & 5) == 5 ? "; filled from the frame that saw the layer" : "");
        // VICTORY_METAL_FRAMEGEN_HOLD=<per mille>[,<reach>] (8 Dec evening, off by default): a pair whose wide holes
        // (every cell within <reach> along the axes a hole too, default 4) cover more than <per mille> of the cells
        // shows its nearer real frame instead of generated ones: fast turns step at the game's rate rather than
        // smear what neither frame shows. A large value only counts (the 5 s line), for calibration.
        const char *hold = getenv("VICTORY_METAL_FRAMEGEN_HOLD");
        double holdPermille = 0;
        int holdReach = 4;
        if (hold && sscanf(hold, "%lf,%d", &holdPermille, &holdReach) >= 1 && holdPermille > 0 && holdReach >= 1
            && holdReach <= 32) {
            _hold = holdPermille / 1000.0;
            dsrc = [[NSString stringWithFormat:@"#define FGD_HOLD ((float)(%.9g))\n#define FGD_HOLD_REACH %d\n", _hold, holdReach]
                stringByAppendingString:dsrc];
            FG_LOG("synth: hold (VICTORY_METAL_FRAMEGEN_HOLD=%s): a pair whose holes %d cells deep cover over %.3g %% of the "
                   "image shows its nearer real frame\n", hold, holdReach, 100.0 * _hold);
        }
        id<MTLLibrary> dlib = [d newLibraryWithSource:dsrc options:nil error:&error];
        if (!dlib) FG_LOG("synth: depth warp compilation: %s\n", error.localizedDescription.UTF8String ?: "?");
        _dOrder = dlib ? fgs_pipeline(d, dlib, @"fgd_order") : nil;
        _dDilate = dlib ? fgs_pipeline(d, dlib, @"fgd_dilate") : nil;
        _dClear = dlib ? fgs_pipeline(d, dlib, @"fgd_clear") : nil;
        _dSplat = dlib ? fgs_pipeline(d, dlib, @"fgd_splat") : nil;
        _dSource = dlib ? fgs_pipeline(d, dlib, @"fgd_source_of") : nil;
        _dWarp = dlib ? fgs_pipeline(d, dlib, @"fgd_warp") : nil;
        if (_hold > 0) {
            _dHoles = dlib ? fgs_pipeline(d, dlib, @"fgd_holes") : nil;
            if (!_dHoles) _dWarp = nil;
        }
        _order = [d newBufferWithLength:4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!_dOrder || _dOrder.maxTotalThreadsPerThreadgroup < 256 || !_dDilate || !_dClear || !_dSplat || !_dSource
            || !_dWarp || !_order) {
            _dWarp = nil;
            FG_LOG("synth: depth warp unavailable; every pair keeps the flow warp\n");
        } else {
            memset(_order.contents, 0, 4 * sizeof(uint32_t));
            FG_LOG("synth: depth warp on (VICTORY_METAL_FRAMEGEN_DEPTH=%d%s)\n", depthMode,
                   depthMode == 2 ? ": motion and depth from the nearest of 3x3" :
                   depthMode == 3 ? ": colour taken off the edges of nearer surfaces" : "");
            // VICTORY_METAL_FRAMEGEN_SPLIT=<depth>,<hole> (8 Dec, diagnostics, off by default): the right half of each
            // generated frame comes from a second warp built as that DEPTH (1 or 3) and HOLE (0-7), past a magenta
            // divider: the same pair, motion and splat, so two warps compare in one frame. The 3x3 dilation of
            // DEPTH=2 happens before the warp and cannot be split.
            const char *split = getenv("VICTORY_METAL_FRAMEGEN_SPLIT");
            int sd = 0, sh = 0;
            if (split && sscanf(split, "%d,%d", &sd, &sh) >= 1 && (sd == 1 || sd == 3) && sh >= 0 && sh <= 7 && depthMode != 2) {
                NSString *bsrc = [@"#define FGD_SPLIT_B 1\n" stringByAppendingString:[fgs_source stringByAppendingString:fgd_source]];
                if (sd == 3) bsrc = [@"#define FGD_EDGE 1\n" stringByAppendingString:bsrc];
                if (sh & 1) bsrc = [@"#define FGD_HOLE_LAYER 1\n" stringByAppendingString:bsrc];
                if (sh & 2) bsrc = [@"#define FGD_STILL_MV 1\n" stringByAppendingString:bsrc];
                if ((sh & 5) == 5) bsrc = [@"#define FGD_HOLE_PICK 1\n" stringByAppendingString:bsrc];
                if (_hold > 0)
                    bsrc = [[NSString stringWithFormat:@"#define FGD_HOLD ((float)(%.9g))\n#define FGD_HOLD_REACH %d\n", _hold, holdReach]
                        stringByAppendingString:bsrc];
                error = nil;
                id<MTLLibrary> blib = [d newLibraryWithSource:bsrc options:nil error:&error];
                _dWarpB = blib ? fgs_pipeline(d, blib, @"fgd_warp") : nil;
                FG_LOG("synth: split (VICTORY_METAL_FRAMEGEN_SPLIT=%s): right half DEPTH=%d HOLE=%d, left half DEPTH=%d HOLE=%d%s%s\n",
                       split, sd, sh, depthMode, holeMode, _dWarpB ? "" : "; unavailable: ",
                       _dWarpB ? "" : (error.localizedDescription.UTF8String ?: "?"));
            }
        }
    }
    return self;
}

- (BOOL)setVelocity:(id<MTLTexture>)velocity depth:(id<MTLTexture>)depth
{
    _velocity = nil;
    _depth = nil;
    if (!_dWarp || !_prev || !velocity || !depth || velocity.pixelFormat != MTLPixelFormatRG16Float
        || velocity.textureType != MTLTextureType2D || depth.textureType != MTLTextureType2D) return NO;
    MTLPixelFormat f = depth.pixelFormat;
    if (f != MTLPixelFormatDepth32Float_Stencil8 && f != MTLPixelFormatDepth32Float && f != MTLPixelFormatDepth16Unorm)
        return NO;
    if (velocity.width != _gridW || velocity.height != _gridH || !_grid || !_src || !_motion || !_keys) {
        NSUInteger cells = velocity.width * velocity.height;
        _grid = [_device newBufferWithLength:cells * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        _src = [_device newBufferWithLength:cells * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        _motion = [_device newBufferWithLength:cells * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
        _keys = [_device newBufferWithLength:cells * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        _grid.label = @"framegen depth splat";
        _src.label = @"framegen depth splat source";
        _motion.label = @"framegen depth warp motion";
        _keys.label = @"framegen depth warp keys";
        BOOL made = _grid && _src && _motion && _keys;
        _gridW = made ? velocity.width : 0;
        _gridH = made ? velocity.height : 0;
        if (!_gridW) return NO;
        FG_LOG("synth: depth warp grid %lux%lu for a %lux%lu plane, depth %lux%lu format %lu\n",
               (unsigned long)_gridW, (unsigned long)_gridH, (unsigned long)_width, (unsigned long)_height,
               (unsigned long)depth.width, (unsigned long)depth.height, (unsigned long)f);
    }
    if (_depthPairs++ % 300 == 1) {
        const uint32_t *o = _order.contents;
        FG_LOG("synth: depth order %s (samples below/above 0.5: %u/%u), pair %u\n",
               o[0] ? "reversed" : "conventional", o[1], o[2], _depthPairs);
    }
    if (_dHoles) {
        // The previous pair's count: its frames were encoded a game frame ago, so it is settled by now (a late one only
        // misplaces one pair in the tallies).
        if (_deep) {
            double f = (double)((const uint32_t *)_deep.contents)[0] / (double)(_gridW * _gridH);
            _holdPairs++;
            _holdHeld += f > _hold;
            _holdBins[f < 0.0001 ? 0 : f < 0.001 ? 1 : f < 0.01 ? 2 : 3]++;
            if (f > _holdMax) _holdMax = f;
            if (_holdPairs >= 50) {
                FG_LOG("synth: hold: %u of %u pairs held; deep holes <0.01 %% %u, <0.1 %% %u, <1 %% %u, more %u; max %.3f %%\n",
                       _holdHeld, _holdPairs, _holdBins[0], _holdBins[1], _holdBins[2], _holdBins[3], 100.0 * _holdMax);
                _holdPairs = _holdHeld = 0;
                memset(_holdBins, 0, sizeof _holdBins);
                _holdMax = 0;
            }
        }
        _deep = [_device newBufferWithLength:4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (_deep) {
            memset(_deep.contents, 0, 4 * sizeof(uint32_t));
            _deep.label = @"framegen deep holes";
        }
        _holesPending = _deep != nil;
        if (!_deep) return NO;
    }
    _velocity = velocity;
    _depth = depth;
    _orderPending = YES;
    _dilatePending = YES;
    return YES;
}

- (BOOL)encodeDepthFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)out
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return NO;
    enc.label = @"framegen depth-ordered warp";
    fgd_args a = {
        {(float)_width, (float)_height}, {(float)_gridW, (float)_gridH},
        {(float)_width / (float)_gridW, (float)_height / (float)_gridH},
        {(float)_depth.width, (float)_depth.height}, t, _args.debug, _args.quality, (uint32_t)(_gridW * _gridH)};
    [enc setBytes:&a length:sizeof a atIndex:0];
    [enc setTexture:_velocity atIndex:0];
    [enc setTexture:_depth atIndex:1];
    [enc setBuffer:_grid offset:0 atIndex:1];
    [enc setBuffer:_order offset:0 atIndex:2];
    [enc setBuffer:_src offset:0 atIndex:3];
    [enc setBuffer:_motion offset:0 atIndex:4];
    [enc setBuffer:_keys offset:0 atIndex:5];
    if (_orderPending) {
        [enc setComputePipelineState:_dOrder];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        _orderPending = NO;
    }
    MTLSize grid = MTLSizeMake(_gridW, _gridH, 1), group = MTLSizeMake(16, 16, 1);
    // Once a pair: every t of it splats the same motion and keys.
    if (_dilatePending) {
        [enc setComputePipelineState:_dDilate];
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
        _dilatePending = NO;
    }
    [enc setComputePipelineState:_dClear];
    [enc dispatchThreads:MTLSizeMake(_gridW * _gridH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:_dSplat];
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
    [enc setComputePipelineState:_dSource];
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
    if (_dHoles) {
        [enc setBuffer:_deep offset:0 atIndex:6];
        if (_holesPending) {
            [enc setComputePipelineState:_dHoles];
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
            _holesPending = NO;
        }
    }
    [enc setComputePipelineState:_dWarp];
    [enc setTexture:_prev atIndex:0];
    [enc setTexture:_curr atIndex:1];
    [enc setTexture:out atIndex:5];
    [enc setBuffer:_stats offset:0 atIndex:2];
    NSUInteger groupWidth = _dWarp.threadExecutionWidth;
    NSUInteger groupHeight = MIN((NSUInteger)8, _dWarp.maxTotalThreadsPerThreadgroup / groupWidth);
    [enc dispatchThreads:MTLSizeMake(_width, _height, 1) threadsPerThreadgroup:MTLSizeMake(groupWidth, groupHeight, 1)];
    if (_dWarpB) {
        NSUInteger bw = _dWarpB.threadExecutionWidth, bh = MIN((NSUInteger)8, _dWarpB.maxTotalThreadsPerThreadgroup / bw);
        [enc setComputePipelineState:_dWarpB];
        [enc dispatchThreads:MTLSizeMake(_width, _height, 1) threadsPerThreadgroup:MTLSizeMake(bw, bh, 1)];
    }
    [enc endEncoding];
    return YES;
}

- (void)reset
{
    _prev = nil;
    _curr = nil;
    _forward = nil;
    _backward = nil;
    _confidence = nil;
    _velocity = nil;
    _depth = nil;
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
    if (_velocity && _depth && t > 0 && t < 1) return [self encodeDepthFrameTo:cb t:t output:out];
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
