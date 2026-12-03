#!/bin/sh
# Live drop-and-regenerate diagnostic. Emitted after the production synthesizers.
set -e
. "$(dirname "$0")/fg-lib.sh"

fg_msl fgq_source <<'MSL'
#include <metal_stdlib>
using namespace metal;

// One 16x16 tile of independent samples; SSIM is over luma within this window.
struct fgq_tile {
    float error, repeatError, blendError, similarity, peak;
    uint count, peakAt;
};
struct fgq_summary {
    float psnr, repeatPSNR, blendPSNR, ssim, mse;
    uint worst[3], at[3];
    float peak[3];
};

inline float3 fgq_rgb(float3 c)
{
    return select(float3(0), saturate(c), (as_type<uint3>(c) & 0x7f800000u) != 0x7f800000u);
}

kernel void fgq_measure(texture2d<float, access::read> prev [[texture(0)]],
                        texture2d<float, access::read> truth [[texture(1)]],
                        texture2d<float, access::read> next [[texture(2)]],
                        texture2d<float, access::read> generated [[texture(3)]],
                        device uchar4 *images [[buffer(0)]],
                        device fgq_tile *tiles [[buffer(1)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 p [[thread_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float4 sums[256], moments[256], extras[256];
    threadgroup uint coords[256];
    uint w = truth.get_width(), h = truth.get_height(), area = w * h;
    uint pos = p.y * w + p.x;
    float4 a = 0, b = 0, c = float4(0,0,0,-1);
    if (p.x < w && p.y < h) {
        float3 left = fgq_rgb(prev.read(p).rgb), mid = fgq_rgb(truth.read(p).rgb);
        float3 right = fgq_rgb(next.read(p).rgb), made = fgq_rgb(generated.read(p).rgb);
        images[pos] = uchar4(uchar3(rint(left * 255)), 255);
        images[area + pos] = uchar4(uchar3(rint(mid * 255)), 255);
        images[2 * area + pos] = uchar4(uchar3(rint(right * 255)), 255);
        images[3 * area + pos] = uchar4(uchar3(rint(made * 255)), 255);
        float3 d = made - mid, r = left - mid, blend = (left + right) * 0.5f - mid;
        float3 y = float3(.2126f, .7152f, .0722f);
        float yt = dot(mid, y), yg = dot(made, y);
        a = float4(dot(d,d), dot(r,r), dot(blend,blend), 1);
        b = float4(yt, yg, yt*yt, yg*yg);
        c = float4(yt*yg, 0, 0, max3(abs(d.x), abs(d.y), abs(d.z)));
    }
    sums[lane] = a; moments[lane] = b; extras[lane] = c; coords[lane] = pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 128; n; n >>= 1) {
        if (lane < n) {
            sums[lane] += sums[lane+n]; moments[lane] += moments[lane+n];
            extras[lane].x += extras[lane+n].x;
            if (extras[lane+n].w > extras[lane].w) {
                extras[lane].w = extras[lane+n].w;
                coords[lane] = coords[lane+n];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane) return;
    float4 s = sums[0], m = moments[0] / s.w;
    float vt = max(0.f, m.z-m.x*m.x), vg = max(0.f, m.w-m.y*m.y);
    float cov = extras[0].x / s.w - m.x*m.y;
    float sim = ((2*m.x*m.y + .0001f)*(2*cov + .0009f)) /
                ((m.x*m.x + m.y*m.y + .0001f)*(vt + vg + .0009f));
    tiles[tg.y * ((w+15)/16) + tg.x] = {s.x, s.y, s.z, clamp(sim,-1.f,1.f) * s.w,
                                        extras[0].w, uint(s.w), coords[0]};
}

inline bool fgq_worse(device const fgq_tile *ts, uint i, uint j)
{
    if (i == UINT_MAX) return false;
    if (j == UINT_MAX) return true;
    if (ts[i].peak != ts[j].peak) return ts[i].peak > ts[j].peak;
    float diff = ts[i].error * ts[j].count - ts[j].error * ts[i].count;
    return diff > 0 || (diff == 0 && i < j);
}

inline uint3 fgq_insert(device const fgq_tile *ts, uint3 top, uint i)
{
    if (fgq_worse(ts, i, top.x)) return uint3(i, top.xy);
    if (fgq_worse(ts, i, top.y)) return uint3(top.x, i, top.y);
    if (fgq_worse(ts, i, top.z)) return uint3(top.xy, i);
    return top;
}

inline float fgq_db(float err)
{
    return err > 0 ? -10.f * log10(err) : INFINITY;
}

kernel void fgq_reduce(device const fgq_tile *tiles [[buffer(0)]],
                       device fgq_summary &s [[buffer(1)]],
                       constant uint2 &counts [[buffer(2)]],
                       uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float4 sums[64];
    threadgroup uint3 ranks[64];
    float4 acc = 0;
    uint3 best = uint3(UINT_MAX);
    for (uint i = lane; i < counts.x; i += 64) {
        fgq_tile tile = tiles[i];
        acc += float4(tile.error, tile.repeatError, tile.blendError, tile.similarity);
        best = fgq_insert(tiles, best, i);
    }
    sums[lane] = acc; ranks[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 32; n; n >>= 1) {
        if (lane < n) {
            sums[lane] += sums[lane+n];
            uint3 t = ranks[lane], x = ranks[lane+n];
            for (uint j=0; j<3; j++) t = fgq_insert(tiles, t, x[j]);
            ranks[lane] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane) return;
    float4 a = sums[0] / float(counts.y);
    s.mse = a.x / 3;
    s.psnr = fgq_db(s.mse); s.repeatPSNR = fgq_db(a.y/3); s.blendPSNR = fgq_db(a.z/3);
    s.ssim = a.w;
    for (uint j=0; j<3; j++) {
        uint r = ranks[0][j];
        s.worst[j] = r;
        s.at[j] = r == UINT_MAX ? 0 : tiles[r].peakAt;
        s.peak[j] = r == UINT_MAX ? 0 : tiles[r].peak;
    }
}
MSL

cat <<'OBJC'
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <unistd.h>
#include <stdbool.h>

typedef struct {
    float psnr, repeatPSNR, blendPSNR, ssim, mse;
    uint32_t worst[3], at[3];
    float peak[3];
} fgq_summary;
_Static_assert(sizeof(fgq_summary) == 56, "QA GPU summary layout");

static BOOL fgq_png(NSURL *url, const void *rgba, NSUInteger w, NSUInteger h)
{
    CGDataProviderRef data = CGDataProviderCreateWithData(NULL, rgba, w*h*4, NULL);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGImageRef image = data && cs ? CGImageCreate(w, h, 8, 32, w*4, cs,
        (CGBitmapInfo)kCGImageAlphaNoneSkipLast, data, NULL, false, kCGRenderingIntentDefault) : NULL;
    CGImageDestinationRef dst = image ? CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL) : NULL;
    BOOL ok = NO;
    if (dst) {
        CGImageDestinationAddImage(dst, image, NULL);
        ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    if (image) CGImageRelease(image);
    if (cs) CGColorSpaceRelease(cs);
    if (data) CGDataProviderRelease(data);
    return ok;
}

// One private run directory, one readback or write in progress across all
// sizes. Replace complete quartets as units. Eleven retained plus one staged
// quartet uses at most 48 PNGs, including during replacement.
static dispatch_queue_t fgq_writer;
static _Atomic bool fgq_busy;
static NSURL *fgq_dir;
static float fgq_errors[11];
static unsigned fgq_saved;

static void fgq_open(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        fgq_writer = dispatch_queue_create("victory.framegen.qa.write", DISPATCH_QUEUE_SERIAL);
        const char *e = getenv("VICTORY_METAL_FRAMEGEN_QA_DIR");
        NSString *path = e && *e ? [[NSFileManager defaultManager] stringWithFileSystemRepresentation:e length:strlen(e)] :
            [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/victory-macos/harness/agents/framegen/qa"];
        NSError *err = nil;
        BOOL ok = [[NSFileManager defaultManager] createDirectoryAtPath:path withIntermediateDirectories:YES
                                         attributes:@{NSFilePosixPermissions:@0700} error:&err];
        char *tmp = ok ? strdup([[path stringByAppendingPathComponent:@"run-XXXXXX"] fileSystemRepresentation]) : NULL;
        if (tmp && mkdtemp(tmp))
            fgq_dir = [NSURL fileURLWithFileSystemRepresentation:tmp isDirectory:YES relativeToURL:nil];
        free(tmp);
        if (fgq_dir) FG_LOG("qa: private PNG directory %s\n", fgq_dir.path.fileSystemRepresentation);
        else FG_LOG("qa: unable to create private PNG directory; metrics only (%s)\n",
                    err.localizedDescription.UTF8String ?: strerror(errno));
    });
}

static void fgq_store(id<MTLBuffer> pixels, NSUInteger w, NSUInteger h, uint64_t middle,
                      fgq_summary s, NSString *details)
{
    if (!fgq_dir) return;
    unsigned slot = fgq_saved;
    if (slot == 11) {
        slot = 0;
        for (unsigned i=1; i<11; i++) if (fgq_errors[i] < fgq_errors[slot]) slot = i;
        if (s.mse <= fgq_errors[slot]) return;
    }
    NSFileManager *fs = [NSFileManager defaultManager];
    NSURL *stage = [fgq_dir URLByAppendingPathComponent:@"writing" isDirectory:YES];
    NSURL *dest = [fgq_dir URLByAppendingPathComponent:[NSString stringWithFormat:@"sample-%02u", slot+1] isDirectory:YES];
    NSError *err = nil;
    BOOL ok = [fs createDirectoryAtURL:stage withIntermediateDirectories:NO attributes:nil error:&err];
    if (!ok) {
        FG_LOG("qa: cannot stage sample %llu: %s\n", (unsigned long long)middle, err.localizedDescription.UTF8String);
        return;
    }
    NSArray<NSString *> *names = @[@"prev.png", @"real.png", @"next.png", @"generated.png"];
    for (NSUInteger k=0; k<4 && ok; k++)
        ok = fgq_png([stage URLByAppendingPathComponent:names[k]], (const char *)pixels.contents + k*w*h*4, w, h);
    if (ok) ok = [details writeToURL:[stage URLByAppendingPathComponent:@"metrics.txt"] atomically:YES
                            encoding:NSUTF8StringEncoding error:&err];
    if (ok) {
        if (slot < fgq_saved) ok = renamex_np(stage.fileSystemRepresentation, dest.fileSystemRepresentation, RENAME_SWAP) == 0;
        else ok = rename(stage.fileSystemRepresentation, dest.fileSystemRepresentation) == 0;
    }
    // After a swap, stage holds our previous complete quartet.
    if (!ok || slot < fgq_saved) [fs removeItemAtURL:stage error:NULL];
    if (!ok) {
        FG_LOG("qa: unable to save sample %llu: %s\n", (unsigned long long)middle,
               err.localizedDescription.UTF8String ?: strerror(errno));
        return;
    }
    if (slot == fgq_saved) fgq_saved++;
    fgq_errors[slot] = s.mse;
    FG_LOG("qa: saved real frame %llu and its two neighbors plus midpoint to %s\n", (unsigned long long)middle,
           dest.path.fileSystemRepresentation);
}

@interface FGQuality : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)d width:(NSUInteger)w height:(NSUInteger)h settings:(const FGSettings *)s;
- (void)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
           frame:(uint64_t)frame reset:(BOOL)reset;
@end

@implementation FGQuality {
    FGFlow *_flow;
    FGSynth *_synth;
    FGMetalFX *_fx;
    id<MTLTexture> _older, _generated, _lastReal;
    id<MTLCommandBuffer> _olderWriter;
    id<MTLBuffer> _tiles, _summary, _images;
    id<MTLComputePipelineState> _measure, _reduce;
    NSUInteger _w, _h, _tx, _ty;
    uint64_t _lastFrame, _expectedFrame, _every;
    BOOL _warned;
}

- (instancetype)initWithDevice:(id<MTLDevice>)d width:(NSUInteger)w height:(NSUInteger)h settings:(const FGSettings *)s
{
    if (!(self = [super init]) || !s || !d || !w || !h || w > 16384 || h > 16384 ||
        !fg_env_int("VICTORY_METAL_FRAMEGEN_QA", 0, 0, 1)) return nil;
    _w = w; _h = h; _tx = (w+15)/16; _ty = (h+15)/16;
    _every = fg_env_int("VICTORY_METAL_FRAMEGEN_QA_EVERY", 60, 3, 1000000);
    FGSettings qa = *s;
    qa.debug = 0;
    _flow = [[FGFlow alloc] initWithDevice:d width:w height:h settings:&qa];
    _synth = [[FGSynth alloc] initWithDevice:d width:w height:h settings:&qa];
    if (qa.metalfx && [FGMetalFX supportedOn:d])
        _fx = [[FGMetalFX alloc] initWithDevice:d width:w height:h settings:&qa];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    _older = [d newTextureWithDescriptor:td]; _generated = [d newTextureWithDescriptor:td];
    if (w*h*16 > d.maxBufferLength) return nil;
    _images = [d newBufferWithLength:w*h*16 options:MTLResourceStorageModeShared];
    _summary = [d newBufferWithLength:sizeof(fgq_summary) options:MTLResourceStorageModeShared];
    _tiles = [d newBufferWithLength:_tx*_ty*28 options:MTLResourceStorageModePrivate];
    NSError *e = nil;
    id<MTLLibrary> lib = [d newLibraryWithSource:fgq_source options:nil error:&e];
    id<MTLFunction> measure = [lib newFunctionWithName:@"fgq_measure"], reduce = [lib newFunctionWithName:@"fgq_reduce"];
    if (measure) _measure = [d newComputePipelineStateWithFunction:measure error:&e];
    if (reduce) _reduce = [d newComputePipelineStateWithFunction:reduce error:&e];
    if (!_flow || !_synth || !_older || !_generated || !_images || !_summary || !_tiles ||
        _measure.maxTotalThreadsPerThreadgroup < 256 || _reduce.maxTotalThreadsPerThreadgroup < 64) {
        FG_LOG("qa: diagnostic initialization failed: %s\n", e.localizedDescription.UTF8String ?: "allocation or pipeline failed");
        return nil;
    }
    fgq_open();
    FG_LOG("qa: every %llu real frames, independent midpoint, backend %s; diagnostic timings\n", (unsigned long long)_every,
           _fx ? "metalfx" : "ours");
    return self;
}

- (void)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
           frame:(uint64_t)frame reset:(BOOL)reset
{
    // Establish both adjacencies using title frame numbers *and* genuine
    // history handles. Repeated presents and discontinuities cannot form a
    // labeled three-frame sample, even when a ring slot's address repeats.
    BOOL valid = cb && prev && curr && prev != curr && prev.width == _w && prev.height == _h &&
                 curr.width == _w && curr.height == _h && prev.pixelFormat == MTLPixelFormatRGBA16Float &&
                 curr.pixelFormat == MTLPixelFormatRGBA16Float;
    BOOL adjacent = valid && !reset && _lastReal == prev && frame > 0 && frame-1 == _lastFrame;
    _lastReal = valid ? curr : nil;
    _lastFrame = frame;
    if (!adjacent) { _olderWriter = nil; return; }
    if (frame % _every == 0) {
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        if (b) {
            b.label = @"QA retain older genuine frame";
            [b copyFromTexture:prev sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                    sourceSize:MTLSizeMake(_w,_h,1) toTexture:_older destinationSlice:0 destinationLevel:0
             destinationOrigin:MTLOriginMake(0,0,0)];
            [b endEncoding];
            _olderWriter = cb;
            _expectedFrame = frame+1;
        } else _olderWriter = nil;
        return;
    }
    id<MTLCommandBuffer> olderWriter = _olderWriter;
    _olderWriter = nil;
    if (!olderWriter || _expectedFrame != frame || atomic_exchange(&fgq_busy, true)) return;
    // Every sampled pair is a discontinuity for the diagnostic estimators.
    [_flow reset]; [_synth reset]; [_fx reset];
    BOOL ok = [_flow encodeTo:cb prev:_older curr:curr] && [_synth encodePairTo:cb prev:_older curr:curr flow:_flow];
    BOOL fx = ok && [_fx supportsT:0.5f] && [_fx encodePairTo:cb prev:_older curr:curr flow:_flow stats:_synth.stats] &&
              [_fx encodeFrameTo:cb t:0.5f output:_generated];
    ok = ok && (fx || [_synth encodeFrameTo:cb t:0.5f output:_generated]);
    id<MTLComputeCommandEncoder> enc = ok ? [cb computeCommandEncoder] : nil;
    if (enc) {
        enc.label = @"QA tile error and luma SSIM";
        [enc setComputePipelineState:_measure];
        [enc setTexture:_older atIndex:0]; [enc setTexture:prev atIndex:1];
        [enc setTexture:curr atIndex:2]; [enc setTexture:_generated atIndex:3];
        [enc setBuffer:_images offset:0 atIndex:0]; [enc setBuffer:_tiles offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(_tx,_ty,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [enc endEncoding];
        enc = [cb computeCommandEncoder];
    }
    if (!enc) {
        if (!_warned) { FG_LOG("qa: could not encode a complete diagnostic sample\n"); _warned = YES; }
        atomic_store(&fgq_busy, false);
        return;
    }
    enc.label = @"QA whole-frame reduction";
    [enc setComputePipelineState:_reduce];
    [enc setBuffer:_tiles offset:0 atIndex:0]; [enc setBuffer:_summary offset:0 atIndex:1];
    uint32_t counts[2] = {(uint32_t)(_tx*_ty), (uint32_t)(_w*_h)};
    [enc setBytes:counts length:sizeof counts atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [enc endEncoding];
    id<MTLBuffer> summary = _summary, images = _images, stats = _synth.stats;
    NSUInteger w = _w, h = _h, tx = _tx;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        // Both buffers were committed in order on the same queue. A failure
        // while retaining the first endpoint invalidates the whole triplet.
        if (done.status != MTLCommandBufferStatusCompleted || olderWriter.status != MTLCommandBufferStatusCompleted) {
            atomic_store(&fgq_busy, false); return;
        }
        dispatch_async(fgq_writer, ^{ @autoreleasepool {
            fgq_summary s = *(const fgq_summary *)summary.contents;
            const float *st = stats.contents;
            NSMutableString *line = [NSMutableString stringWithFormat:
                @"frame %llu %lux%lu backend %s cut %.0f fallback %.0f PSNR %.3f dB repeat %.3f blend %.3f SSIM %.5f",
                (unsigned long long)(frame-1), (unsigned long)w, (unsigned long)h, fx ? "metalfx" : "ours",
                st[1], st[4], s.psnr, s.repeatPSNR, s.blendPSNR, s.ssim];
            for (unsigned i=0; i<3 && s.worst[i] != UINT32_MAX; i++) {
                [line appendFormat:@" tile%u (%lu,%lu) peak %.5f at (%lu,%lu)", i+1,
                    (unsigned long)((s.worst[i]%tx)*16), (unsigned long)((s.worst[i]/tx)*16), s.peak[i],
                    (unsigned long)(s.at[i]%w), (unsigned long)(s.at[i]/w)];
            }
            FG_LOG("qa: %s\n", line.UTF8String);
            fgq_store(images, w, h, frame-1, s, [line stringByAppendingString:@"\n"]);
            atomic_store(&fgq_busy, false);
        }});
    }];
}
@end
OBJC
