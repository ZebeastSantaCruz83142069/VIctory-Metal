#!/bin/sh
# Prints FGMetalFX (fg-api.sh): MetalFX's frame interpolator (MTLFXFrameInterpolator, macOS 26) fed with FGFlow's
# motion, behind VICTORY_METAL_FRAMEGEN_BACKEND=metalfx. Its own switches (read once, at init):
#   VICTORY_METAL_FRAMEGEN_MFX_DEPTH=flat (default) | motion   the depth MetalFX is given (there is none)
#   VICTORY_METAL_FRAMEGEN_MFX_KEEP=0 | 1 (default) | 2        still pixels put back (see fgx_compose)
. "$(dirname "$0")/fg-lib.sh"
cat <<'OBJC'
// ---- FGMetalFX: MetalFX's frame interpolator as the generated frames' backend. On the M1 Max (macOS 26.6, native
// and under Rosetta) MetalFX supports the device and makes interpolators for RGBA16Float, BGRA8Unorm, RGBA8Unorm
// and RGB10A2Unorm colour; it asks ShaderRead of colour, depth and motion, and RenderTarget (only) of its output.
//
// MetalFX makes the frame halfway between two (it takes no time), so supportsT: is YES for t = 0.5 only. Per pair
// (encodePair), one compute encoder:
//   - colour: the core's prev and curr as they are when they are RGBA16Float with ShaderRead (the interpolator's
//     colour format); else copied into a ring of two RGBA16Float textures of ours.
//   - FGSynth supplies the regional scene-cut and whole-frame fallback decisions for this pair.
//     A cut, unreliable motion, or a break in the pairs resets the interpolator's temporal history.
//   - motion: FGFlow's backward field (what is at curr pixel p is at p + backward in prev, in full-resolution
//     pixels, x right, y down) is MetalFX's convention as it is: "each pixel's motion vector points to the location
//     where that pixel is in the prevColorTexture"; an object that moves 10 pixels right and down has (-10, -10).
//     It is sampled bilinearly up to w x h (RG16Float), so MetalFX's input and output are both w x h and its
//     motionVectorScale is 1 (pixels).
//   - depth (R32Float, reversed Z, MetalFX's default): the game gives none, so a flat plane 20 units away, or
//     (VICTORY_METAL_FRAMEGEN_MFX_DEPTH=motion) nearer where the motion stands out from the frame's median motion.
// Per frame (encodeFrame): MetalFX (camera: 60 degrees, w / h, near 0.1, far 1000; deltaTime the game's frame
// interval) writes into a texture of ours, as the core's output lacks RenderTarget, and a kernel writes the core's
// output from it: the nearer real frame on a cut, a blend when motion is unreliable, or the interpolated picture.
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#import <MetalFX/MetalFX.h>
#include <dlfcn.h>
#define FGX_HAVE_SDK 1
#else
#define FGX_HAVE_SDK 0
#endif

#if FGX_HAVE_SDK
OBJC
fg_msl FGX_MSL <<'MSL'
#include <metal_stdlib>
using namespace metal;

#define FGX_N 256u

// fgx_args in fg-metalfx.sh.
struct fgx_args {
    uint w, h;          // the frames' size
    uint fw, fh;        // the flow field's size
    float fscale;       // the flow field's stride in full-resolution pixels
    float t;            // the generated frame's time: 0 prev, 1 curr
    float still;        // the largest channel change of a pixel that kept its colour
    float tau;          // keep 1: the largest difference from that colour of a MetalFX pixel that is put back
    uint keep;          // 0 MetalFX's pixels as they are; 1, 2 still pixels put back (fgx_compose)
    uint depth_mode;    // 0 a flat plane at depth_flat; 1 up to depth_near where the motion stands out
    uint debug;         // FGSettings.debug: 2 shows the motion as colour
    float depth_flat;   // reversed-Z depths: 1 at the near plane, 0 at the far one
    float depth_near;
};

// A history texture into one of ours: RGBA16Float, the interpolator's colour format.
kernel void fgx_convert(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant fgx_args &a [[buffer(0)]],
                        uint2 p [[thread_position_in_grid]])
{
    if (p.x >= a.w || p.y >= a.h) return;
    dst.write(src.read(p), p);
}

// Only the optional motion-derived depth uses this 16x16 sample of the field.
// Cut and reliability decisions come from FGSynth's regional statistics.
kernel void fgx_median(texture2d<float, access::read> flow [[texture(0)]],
                       device float *median [[buffer(1)]],
                       constant fgx_args &a [[buffer(0)]],
                       uint i [[thread_index_in_threadgroup]])
{
    threadgroup float2 mv[FGX_N];
    float2 at = (float2(float(i % 16u), float(i / 16u)) + 0.5f) * float2(float(a.fw), float(a.fh)) / 16.0f;
    float2 m = flow.read(min(uint2(at), uint2(a.fw - 1u, a.fh - 1u))).xy;
    if (!all(isfinite(m))) m = float2(0.0f);
    mv[i] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Break ties by index so exactly one lane supplies each component.
    uint rx = 0u, ry = 0u;
    for (uint j = 0u; j < FGX_N; j++) {
        float2 o = mv[j];
        rx += (o.x < m.x || (o.x == m.x && j < i)) ? 1u : 0u;
        ry += (o.y < m.y || (o.y == m.y && j < i)) ? 1u : 0u;
    }
    if (rx == FGX_N / 2u) median[0] = m.x;
    if (ry == FGX_N / 2u) median[1] = m.y;
}

// MetalFX's motion and depth, w x h. FGFlow's backward texel covers the pixels p with p / fscale on it, so pixel
// p's centre is at (p + 0.5) / fscale in the field's own pixels; its vectors are full-resolution pixels already.
kernel void fgx_motion(texture2d<float, access::sample> flow [[texture(0)]],
                       texture2d<float, access::write> motion [[texture(1)]],
                       texture2d<float, access::write> depth [[texture(2)]],
                       device const float *median [[buffer(1)]],
                       constant fgx_args &a [[buffer(0)]],
                       uint2 p [[thread_position_in_grid]])
{
    if (p.x >= a.w || p.y >= a.h) return;
    constexpr sampler lin(coord::pixel, filter::linear, address::clamp_to_edge);
    float2 m = flow.sample(lin, (float2(p) + 0.5f) / a.fscale).xy;
    if (!all(isfinite(m))) m = float2(0.0f);
    float2 most = float2(float(a.w), float(a.h));
    m = clamp(m, -most, most);
    motion.write(float4(m, 0.0f, 0.0f), p);
    float d = a.depth_flat;
    if (a.depth_mode == 1u) {
        // Nearer where the motion differs from the frame's median motion: a still camera's moving objects, a
        // following camera's subject, parallax while strafing. Linear in 1 / z between the two planes.
        float2 dom = float2(median[0], median[1]);
        float lo = 2.0f + 0.05f * length(dom);
        d = mix(a.depth_flat, a.depth_near, smoothstep(lo, 4.0f * lo, length(m - dom)));
    }
    depth.write(float4(d, 0.0f, 0.0f, 0.0f), p);
}

// The core's output from MetalFX's frame (`made`). On a scene cut, the nearer real frame. A pixel whose 3 x 3
// neighbourhood kept its colour from prev to curr (a HUD drawn into the plane, still scenery) is put back as it
// is in both: keep 2 always; keep 1 where MetalFX left it within tau of that, so that a fast object MetalFX moved
// over still ground (there in neither real frame) survives.
kernel void fgx_compose(texture2d<float, access::read> made [[texture(0)]],
                        texture2d<float, access::read> prev [[texture(1)]],
                        texture2d<float, access::read> curr [[texture(2)]],
                        texture2d<float, access::read> motion [[texture(3)]],
                        texture2d<float, access::write> out [[texture(4)]],
                        device const float *stats [[buffer(1)]],
                        constant fgx_args &a [[buffer(0)]],
                        uint2 p [[thread_position_in_grid]])
{
    if (p.x >= a.w || p.y >= a.h) return;
    float4 c = curr.read(p);
    c = float4(select(float3(0), c.rgb, isfinite(c.rgb)), 1);
    float4 old = prev.read(p);
    old = float4(select(float3(0), old.rgb, isfinite(old.rgb)), 1);
    if (stats[1] > 0.5f) {
        out.write(a.t < 0.5f ? old : c, p);
        return;
    }
    bool fallback = stats[4] > 0.5f;
    float4 r = fallback ? mix(old, c, a.t) : made.read(p);
    if (!all(isfinite(r))) r = mix(old, c, a.t);
    if (!fallback && a.keep != 0u && all(abs(old.rgb - c.rgb) <= a.still)) {
        bool still = true;
        int2 last = int2(int(a.w) - 1, int(a.h) - 1);
        for (int dy = -1; dy <= 1 && still; dy++) {
            for (int dx = -1; dx <= 1 && still; dx++) {
                uint2 q = uint2(clamp(int2(p) + int2(dx, dy), int2(0), last));
                float3 d = abs(curr.read(q).rgb - prev.read(q).rgb);
                still = max3(d.x, d.y, d.z) <= a.still;
            }
        }
        if (still) {
            float3 e = abs(r.rgb - c.rgb);
            if (a.keep == 2u || max3(e.x, e.y, e.z) <= a.tau) r = c;
        }
    }
    if (a.debug == 2u) {
        float2 m = motion.read(p).xy;
        r.rgb = mix(r.rgb, float3(0.5f + 0.5f * clamp(m / 32.0f, -1.0f, 1.0f), 0.5f), 0.5f);
    }
    r.a = 1;
    out.write(r, p);
}
MSL
cat <<'OBJC'

// The kernels' fgx_args.
typedef struct {
    uint32_t w, h, fw, fh;
    float fscale, t, still, tau;
    uint32_t keep, depth_mode, debug;
    float depth_flat, depth_near;
} fgx_args;
_Static_assert(sizeof(fgx_args) == 52, "fgx_args must match the Metal parameter block");

// The camera MetalFX is told about; the game gives none.
#define FGX_NEAR 0.1f
#define FGX_FAR 1000.0f
#define FGX_FOV 60.0f
// The flat depth plane's distance, and the nearest a motion-guessed depth gets.
#define FGX_Z_FLAT 20.0f
#define FGX_Z_NEAR 3.0f
// The fgx_median kernel's threads (FGX_N in the kernels).
#define FGX_MEDIAN_THREADS 256

// Reversed-Z depth (1 at the near plane, 0 at the far one) of view distance z.
static float fgx_depth_of(float z)
{
    return FGX_NEAR * (FGX_FAR - z) / (z * (FGX_FAR - FGX_NEAR));
}

// MTLFXFrameInterpolatorDescriptor, looked up at run time: Nil before macOS 26 or without MetalFX. Nothing here
// refers to a MetalFX symbol at link time, so the library loads and runs whether MetalFX is weak-linked, absent or
// not linked at all (then it is loaded here).
static Class fgx_descriptor_class(void)
{
    static Class c;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (@available(macOS 26.0, *)) {
            c = NSClassFromString(@"MTLFXFrameInterpolatorDescriptor");
            if (!c && dlopen("/System/Library/Frameworks/MetalFX.framework/MetalFX", RTLD_LAZY | RTLD_LOCAL))
                c = NSClassFromString(@"MTLFXFrameInterpolatorDescriptor");
            if (c && !([c respondsToSelector:@selector(supportsDevice:)] &&
                       [c instancesRespondToSelector:@selector(newFrameInterpolatorWithDevice:)]))
                c = Nil;
        }
    });
    return c;
}

// A private, hazard-tracked w x h texture: every texture handed between FGMetalFX and MetalFX is tracked, so Metal
// orders the kernels and MetalFX's passes by itself.
static id<MTLTexture> fgx_texture(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h,
                                  MTLTextureUsage usage)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = usage;
    d.hazardTrackingMode = MTLHazardTrackingModeTracked;
    return [device newTextureWithDescriptor:d];
}

static BOOL fgx_fits(id<MTLTexture> t, NSUInteger w, NSUInteger h)
{
    return t && t.width == w && t.height == h && t.textureType == MTLTextureType2D && t.sampleCount == 1;
}

static id<MTLComputePipelineState> fgx_pipeline(id<MTLLibrary> library, NSString *name)
{
    NSError *e = nil;
    id<MTLFunction> f = [library newFunctionWithName:name];
    id<MTLComputePipelineState> p = f ? [library.device newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p)
        FG_LOG("metalfx: kernel %s: %s\n", name.UTF8String,
               e ? (e.localizedDescription.UTF8String ?: "?") : "not in the library");
    return p;
}

@implementation FGMetalFX {
    NSUInteger _w, _h;
    id _fi;                                     // id<MTLFXFrameInterpolator> (macOS 26)
    MTLTextureUsage _colorUsage;                // what the interpolator needs of a colour texture
    id<MTLComputePipelineState> _convert, _medianKernel, _motionKernel, _compose;
    MTLSize _group;                             // threads per threadgroup of the w x h kernels
    id<MTLTexture> _motion, _depth, _made;      // the interpolator's motion, depth and output (all w x h)
    id<MTLTexture> _ring[2];                    // RGBA16Float copies of the history, when it is not that
    id<MTLBuffer> _median;                      // optional depth mode: private float[2]
    id<MTLBuffer> _pairStats;                   // FGSynth's shared float[8], unique to this pair
    id<MTLCommandBuffer> _pairWriter;           // ordered after the stats write, on the same queue
    BOOL _resetAfterPair;
    fgx_args _a;
    // The pair (encodePair) and the interpolator's history.
    id<MTLTexture> _prev, _curr;                // the colour the interpolator reads: the core's, or the ring's
    id<MTLTexture> _lastCurr;                   // the core's curr of the pair before
    int _ringCurr;                              // the ring slot holding the pair before's curr; -1 none
    uint64_t _pair, _madePair;                  // pairs seen; the pair the interpolator last made a frame of
    BOOL _havePair, _continues, _broken, _saidCopy;
    double _pairTime;                           // when the pair before arrived (host seconds)
    float _dt;                                  // the game frame interval the interpolator is told
}

+ (BOOL)supportedOn:(id<MTLDevice>)device
{
    if (!device) return NO;
    if (@available(macOS 26.0, *)) {
        Class c = fgx_descriptor_class();
        if (!c) return NO;
        @try {
            return [c supportsDevice:device];
        } @catch (NSException *x) {
            FG_LOG("metalfx: supportsDevice: raised %s\n", x.reason.UTF8String ?: "?");
        }
    }
    return NO;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    if (!(self = [super init])) return nil;
    if (!device || !s || w == 0 || h == 0 || w > 16384 || h > 16384) return nil;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            if (![FGMetalFX supportedOn:device]) {
                FG_LOG("metalfx: MetalFX has no frame interpolator for %s\n", device.name.UTF8String ?: "?");
                return nil;
            }
            _w = w;
            _h = h;
            _dt = 0.1f;
            _ringCurr = -1;
            const char *dm = getenv("VICTORY_METAL_FRAMEGEN_MFX_DEPTH");
            uint32_t depth_mode = dm && strcmp(dm, "motion") == 0 ? 1 : 0;
            uint32_t keep = (uint32_t)fg_env_int("VICTORY_METAL_FRAMEGEN_MFX_KEEP", 1, 0, 2);

            // RGBA16Float colour and output (the output format of the contract), R32Float depth (a kernel writes
            // it), RG16Float motion, all w x h, and no UI texture: the core composites the overlay plane after.
            MTLFXFrameInterpolatorDescriptor *d = [[fgx_descriptor_class() alloc] init];
            d.colorTextureFormat = MTLPixelFormatRGBA16Float;
            d.outputTextureFormat = MTLPixelFormatRGBA16Float;
            d.depthTextureFormat = MTLPixelFormatR32Float;
            d.motionTextureFormat = MTLPixelFormatRG16Float;
            d.inputWidth = w;
            d.inputHeight = h;
            d.outputWidth = w;
            d.outputHeight = h;
            double t0 = CACurrentMediaTime();
            id<MTLFXFrameInterpolator> fi = nil;
            @try {
                fi = [d newFrameInterpolatorWithDevice:device];
            } @catch (NSException *x) {
                FG_LOG("metalfx: newFrameInterpolatorWithDevice: raised %s\n", x.reason.UTF8String ?: "?");
            }
            double made_ms = (CACurrentMediaTime() - t0) * 1e3;
            if (!fi) {
                FG_LOG("metalfx: MetalFX made no frame interpolator for %lux%lu\n", (unsigned long)w,
                       (unsigned long)h);
                return nil;
            }
            _fi = fi;
            _colorUsage = fi.colorTextureUsage | MTLTextureUsageShaderRead;
            _motion = fgx_texture(device, MTLPixelFormatRG16Float, w, h,
                                  fi.motionTextureUsage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
            _depth = fgx_texture(device, MTLPixelFormatR32Float, w, h,
                                 fi.depthTextureUsage | MTLTextureUsageShaderWrite);
            // The object asks RenderTarget of its output (both architectures, macOS 26.6); ShaderWrite as well,
            // which a report on Apple's forums says it needs (thread 840795). Extra usage bits are allowed.
            _made = fgx_texture(device, MTLPixelFormatRGBA16Float, w, h,
                                fi.outputTextureUsage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite |
                                    MTLTextureUsageShaderRead);
            if (depth_mode)
                _median = [device newBufferWithLength:2 * sizeof(float)
                                              options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked];
            if (!_motion || !_depth || !_made || (depth_mode && !_median)) {
                FG_LOG("metalfx: no memory for %lux%lu\n", (unsigned long)w, (unsigned long)h);
                return nil;
            }

            MTLCompileOptions *o = [MTLCompileOptions new];
            o.mathMode = MTLMathModeSafe; // so that isfinite() stays a test
            NSError *e = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:FGX_MSL options:o error:&e];
            if (!library) {
                FG_LOG("metalfx: kernels: %s\n", e.localizedDescription.UTF8String ?: "?");
                return nil;
            }
            _convert = fgx_pipeline(library, @"fgx_convert");
            if (depth_mode) _medianKernel = fgx_pipeline(library, @"fgx_median");
            _motionKernel = fgx_pipeline(library, @"fgx_motion");
            _compose = fgx_pipeline(library, @"fgx_compose");
            if (!_convert || !_motionKernel || !_compose || (depth_mode && !_medianKernel)) return nil;
            if (depth_mode && _medianKernel.maxTotalThreadsPerThreadgroup < FGX_MEDIAN_THREADS) {
                FG_LOG("metalfx: fgx_median runs %lu threads per threadgroup, not %d\n",
                       (unsigned long)_medianKernel.maxTotalThreadsPerThreadgroup, FGX_MEDIAN_THREADS);
                return nil;
            }
            NSUInteger most = MIN(MIN(_convert.maxTotalThreadsPerThreadgroup,
                                      _motionKernel.maxTotalThreadsPerThreadgroup),
                                  _compose.maxTotalThreadsPerThreadgroup);
            _group = MTLSizeMake(32, most >= 256 ? 8 : MAX(most / 32, (NSUInteger)1), 1);

            _a = (fgx_args){
                .w = (uint32_t)w,
                .h = (uint32_t)h,
                .fscale = 1.0f,
                .t = 0.5f,
                .still = 2.0f / 255.0f,
                .tau = 0.125f,
                .keep = keep,
                .depth_mode = depth_mode,
                .debug = (uint32_t)s->debug,
                .depth_flat = fgx_depth_of(FGX_Z_FLAT),
                .depth_near = fgx_depth_of(FGX_Z_NEAR),
            };
            FG_LOG("metalfx: frame interpolator %lux%lu made in %.0f ms; t = 0.5 only, depth %s, keep %u\n",
                   (unsigned long)w, (unsigned long)h, made_ms, depth_mode ? "from motion" : "flat",
                   (unsigned)keep);
        }
        return self;
    }
    FG_LOG("metalfx: MetalFX frame interpolation needs macOS 26\n");
    return nil;
}

- (void)reset
{
    _havePair = _continues = NO;
    _pairWriter = nil;
    _pairStats = nil;
    _resetAfterPair = YES;
    _madePair = 0;
    _lastCurr = _prev = _curr = nil;
    _ringCurr = -1;
    _pairTime = 0;
    _dt = 0.1f;
}

- (BOOL)supportsT:(float)t
{
    return _fi && !_broken && fabsf(t - 0.5f) < 1e-3f;
}

- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
                flow:(FGFlow *)flow stats:(id<MTLBuffer>)stats
{
    _havePair = NO;
    // The interpolator's history: its prevColorTexture must hold what its colorTexture held at its last encode.
    // A pair follows the one before when its prev is that pair's curr (the core's history ring).
    BOOL continues = _lastCurr && prev == _lastCurr;
    int ringCurr = _ringCurr;
    _ringCurr = -1;
    double now = CACurrentMediaTime();
    if (continues && _pairTime > 0) {
        double dt = now - _pairTime;
        if (dt > 0.002 && dt < 1.0) _dt = (float)dt;
    }
    _pairTime = now;
    _lastCurr = curr;
    _pair++;
    if (!_fi || _broken || !cb || !flow || stats.length < 8 * sizeof(float) || stats.storageMode != MTLStorageModeShared) return NO;
    id<MTLTexture> back = flow.backward;
    NSUInteger fs = flow.flowScale;
    if (!back || fs == 0 || back.width == 0 || back.height == 0 || !(back.usage & MTLTextureUsageShaderRead) ||
        !fgx_fits(prev, _w, _h) || !fgx_fits(curr, _w, _h) || !(prev.usage & MTLTextureUsageShaderRead) ||
        !(curr.usage & MTLTextureUsageShaderRead))
        return NO;
    BOOL direct = prev.pixelFormat == MTLPixelFormatRGBA16Float && curr.pixelFormat == MTLPixelFormatRGBA16Float &&
                  (prev.usage & _colorUsage) == _colorUsage && (curr.usage & _colorUsage) == _colorUsage;
    if (!direct && !_ring[0]) {
        MTLTextureUsage u = _colorUsage | MTLTextureUsageShaderWrite;
        _ring[0] = fgx_texture(_made.device, MTLPixelFormatRGBA16Float, _w, _h, u);
        _ring[1] = fgx_texture(_made.device, MTLPixelFormatRGBA16Float, _w, _h, u);
        if (!_ring[0] || !_ring[1]) {
            _ring[0] = _ring[1] = nil;
            return NO;
        }
    }
    if (!direct && !_saidCopy) {
        _saidCopy = YES;
        FG_LOG("metalfx: the history is pixel format %lu, usage 0x%lx: copied to RGBA16Float for MetalFX\n",
               (unsigned long)curr.pixelFormat, (unsigned long)curr.usage);
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return NO;
    enc.label = @"framegen metalfx pair";
    fgx_args a = _a;
    a.fw = (uint32_t)back.width;
    a.fh = (uint32_t)back.height;
    a.fscale = (float)fs;
    [enc setBytes:&a length:sizeof a atIndex:0];
    MTLSize grid = MTLSizeMake(_w, _h, 1);
    if (direct) {
        _prev = prev;
        _curr = curr;
    } else {
        int k = ringCurr >= 0 ? ringCurr ^ 1 : 0;
        [enc setComputePipelineState:_convert];
        [enc setTexture:curr atIndex:0];
        [enc setTexture:_ring[k] atIndex:1];
        [enc dispatchThreads:grid threadsPerThreadgroup:_group];
        if (!continues || ringCurr < 0) {
            [enc setTexture:prev atIndex:0];
            [enc setTexture:_ring[k ^ 1] atIndex:1];
            [enc dispatchThreads:grid threadsPerThreadgroup:_group];
        }
        _prev = _ring[k ^ 1];
        _curr = _ring[k];
        _ringCurr = k;
    }
    if (_medianKernel) {
        [enc setBuffer:_median offset:0 atIndex:1];
        [enc setComputePipelineState:_medianKernel];
        [enc setTexture:back atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(FGX_MEDIAN_THREADS, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    } else {
        const float zero[2] = {0, 0};
        [enc setBytes:zero length:sizeof zero atIndex:1];
    }
    [enc setComputePipelineState:_motionKernel];
    [enc setTexture:back atIndex:0];
    [enc setTexture:_motion atIndex:1];
    [enc setTexture:_depth atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:_group];
    [enc endEncoding];
    // Only a finished writer makes an earlier pair's shared result CPU-readable.
    // Reset conservatively on an unfinished or failed pair; never wait for it.
    _resetAfterPair = YES;
    if (_pairWriter.status == MTLCommandBufferStatusCompleted && _pairStats) {
        const float *before = (const float *)_pairStats.contents;
        _resetAfterPair = before[1] > 0.5f || before[4] > 0.5f;
    }
    _pairStats = stats;
    _pairWriter = cb;
    _continues = continues;
    _havePair = YES;
    return YES;
}

- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)output
{
    if (!_havePair || ![self supportsT:t] || !cb || !fgx_fits(output, _w, _h) ||
        !(output.usage & MTLTextureUsageShaderWrite))
        return NO;
    if (@available(macOS 26.0, *)) {
        // Once per pair: a second frame of the same pair is composed again from `_made`, as a second encode
        // would take this pair's colour for the one before.
        if (_madePair != _pair) {
            id<MTLFXFrameInterpolator> fi = _fi;
            fi.colorTexture = _curr;
            fi.prevColorTexture = _prev;
            fi.depthTexture = _depth;
            fi.motionTexture = _motion;
            fi.outputTexture = _made;
            fi.uiTexture = nil;
            fi.fence = nil;
            fi.motionVectorScaleX = 1.0f;
            fi.motionVectorScaleY = 1.0f;
            fi.jitterOffsetX = 0.0f;
            fi.jitterOffsetY = 0.0f;
            fi.deltaTime = _dt;
            fi.nearPlane = FGX_NEAR;
            fi.farPlane = FGX_FAR;
            fi.fieldOfView = FGX_FOV;
            fi.aspectRatio = (float)_w / (float)_h;
            fi.depthReversed = YES;
            fi.uiTextureComposited = NO;
            fi.shouldResetHistory = !(_continues && _madePair != 0 && _madePair + 1 == _pair) || _resetAfterPair;
            BOOL encoded = YES;
            @try {
                [fi encodeToCommandBuffer:cb];
            } @catch (NSException *x) {
                FG_LOG("metalfx: encodeToCommandBuffer: raised %s; MetalFX is off from here\n",
                       x.reason.UTF8String ?: "?");
                _broken = YES;
                encoded = NO;
            }
            // Let go of the core's textures; the command buffer holds what it uses.
            fi.colorTexture = nil;
            fi.prevColorTexture = nil;
            if (!encoded) return NO;
            _madePair = _pair;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return NO;
        enc.label = @"framegen metalfx frame";
        fgx_args a = _a;
        a.t = t;
        [enc setComputePipelineState:_compose];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:_pairStats offset:0 atIndex:1];
        [enc setTexture:_made atIndex:0];
        [enc setTexture:_prev atIndex:1];
        [enc setTexture:_curr atIndex:2];
        [enc setTexture:_motion atIndex:3];
        [enc setTexture:output atIndex:4];
        [enc dispatchThreads:MTLSizeMake(_w, _h, 1) threadsPerThreadgroup:_group];
        [enc endEncoding];
        return YES;
    }
    return NO;
}
@end

#else // !FGX_HAVE_SDK: an SDK without MTLFXFrameInterpolator, so never supported.
@implementation FGMetalFX
+ (BOOL)supportedOn:(id<MTLDevice>)device
{
    (void)device;
    return NO;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    (void)device; (void)w; (void)h; (void)s;
    return nil;
}

- (void)reset {}

- (BOOL)supportsT:(float)t
{
    (void)t;
    return NO;
}

- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
                flow:(FGFlow *)flow stats:(id<MTLBuffer>)stats
{
    (void)cb; (void)prev; (void)curr; (void)flow; (void)stats;
    return NO;
}

- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)output
{
    (void)cb; (void)t; (void)output;
    return NO;
}
@end
#endif // FGX_HAVE_SDK
OBJC
