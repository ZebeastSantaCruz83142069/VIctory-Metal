#!/bin/sh
# Bidirectional coarse-to-fine block matching on half-resolution gamma luma.
set -e
. "$(dirname "$0")/fg-lib.sh"
fg_msl fgf_source <<'MSL'
#include <metal_stdlib>
using namespace metal;

constexpr sampler fgf_linear(coord::pixel, address::clamp_to_edge, filter::linear);

inline int2 fgf_bound(int2 p, uint w, uint h)
{
    return clamp(p, int2(0), int2(w, h) - 1);
}

kernel void fgf_luma(texture2d<half> src [[texture(0)]],
                     texture2d<half, access::write> dst [[texture(1)]],
                     constant uint &first [[buffer(0)]], uint2 p [[thread_position_in_grid]])
{
    if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
    // A hardware bilinear sample averages four adjacent source pixels, with
    // the odd right/bottom pixel replicated when the input extent is odd.
    half3 rgb = src.sample(fgf_linear, float2(p * 2 + 1)).rgb;
    half y = first ? dot(rgb, half3(0.2126h, 0.7152h, 0.0722h)) : rgb.r;
    dst.write(half4(isfinite(y) ? saturate(y) : 0.0h), p);
}

inline half fgf_read(texture2d<half, access::read> t, int2 p)
{
    return t.read(uint2(fgf_bound(p, t.get_width(), t.get_height()))).r;
}

inline int2 fgf_vector(texture2d<half, access::read> field, int2 p)
{
    return int2(round(field.read(uint2(fgf_bound(p, field.get_width(), field.get_height()))).xy));
}

// Compare the same 4 x 4 subsampling of each 8 x 8 block. The preloaded
// reference has its mean removed; equivalently center each target patch.
inline float fgf_predictor_cost(threadgroup const half *ref, texture2d<half, access::read> dst,
                                int2 origin, int2 v)
{
    half4 rows[4];
    half4 sums = 0;
    for (int y = 0; y < 4; ++y) {
        half4 d;
        for (int x = 0; x < 4; ++x)
            d[x] = fgf_read(dst, origin + v + int2(2*x + 1, 2*y + 1)) - ref[(2*y+1)*8 + 2*x+1];
        rows[y] = d;
        sums += d;
    }
    half mean = dot(sums, half4(1.0h / 16));
    half4 ad = 0;
    for (int y = 0; y < 4; ++y) ad += abs(rows[y] - mean);
    return float(dot(ad, half4(1.0h / 16)));
}

// Cooperative search around the selected predictor. All candidates reuse
// the same reference and target tile. At the coarsest level the 8 x 8 SAD
// uses every pixel; subsequent levels score 16 regularly spaced samples.
template<bool dense>
inline float fgf_tile_cost(threadgroup const half *ref, threadgroup const half *tile, int offset)
{
    constexpr int step = dense ? 1 : 2;
    constexpr int rows = 8 / step;
    constexpr int cols = 8 / (4*step);
    constexpr half norm = dense ? 1.0h/64 : 1.0h/16;
    half4 deltas[rows * cols];
    half4 sums = 0;
    for (int y = 0; y < rows; ++y) {
        int row = y*step + step-1;
        for (int j = 0; j < cols; ++j) {
            half4 d;
            for (int k = 0; k < 4; ++k) {
                int x = (4*j+k)*step + step-1;
                d[k] = tile[offset + row*24 + x] - ref[row*8+x];
            }
            deltas[y*cols+j] = d;
            sums += d;
        }
    }
    half mean = dot(sums, half4(norm));
    half4 sad = 0;
    for (int j=0; j<rows*cols; ++j) sad += abs(deltas[j] - mean);
    return float(dot(sad, half4(norm)));
}

struct fgf_search_args { uint coarse, radius, pixel_scale, temporal, stride; };

kernel void fgf_match(texture2d<half, access::read> src [[texture(0)]],
                      texture2d<half, access::read> dst [[texture(1)]],
                      texture2d<half, access::read> parent [[texture(2)]],
                      texture2d<half, access::read> history [[texture(3)]],
                      texture2d<half, access::write> field [[texture(4)]],
                      constant fgf_search_args &args [[buffer(0)]],
                      uint2 block [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]])
{
    threadgroup half ref[8*8], tile[24*24];
    int2 origin = int2(block)*8;
    for (uint k = lane; k < 64; k += 32)
        ref[k] = fgf_read(src, origin + int2(k%8, k/8));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 base = 0;
    if (!args.coarse) {
        // The child's center lies between four coarser block centers.
        int2 near = int2(block/2);
        int2 side = 2*int2(block%2)-1;
        int2 candidate = 0;
        float cost = MAXFLOAT;
        if (lane < 4) {
            int2 at = near + side * int2(lane%2, lane/2);
            candidate = 2 * fgf_vector(parent, at);
        } else if (lane == 5 && args.temporal) {
            int2 at = ((origin+4)*int(args.pixel_scale))/int(args.stride);
            candidate = int2(round(float2(fgf_vector(history, at)) / float(args.pixel_scale)));
        }
        if (lane < 5 || (lane == 5 && args.temporal))
            cost = fgf_predictor_cost(ref, dst, origin, candidate)
                 + 0.00001f * length(float2(candidate));
        float best = simd_min(cost);
        uint winner = simd_min(cost == best ? lane : 32u);
        base = simd_broadcast(candidate, winner);
    }

    int r = args.coarse ? int(args.radius) : 2;
    int width = 8 + 2*r;
    for (int k = int(lane); k < width*width; k += 32) {
        int2 p(k%width, k/width);
        tile[p.y*24 + p.x] = fgf_read(dst, origin + base + p - r);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cost = MAXFLOAT;
    int2 chosen = 0;
    int span = 2*r+1;
    for (int i = int(lane); i < span*span; i += 32) {
        int2 q(i%span,i/span);
        int2 delta = q-r;
        float c = args.coarse ? fgf_tile_cost<true>(ref, tile, q.y*24+q.x)
                              : fgf_tile_cost<false>(ref, tile, q.y*24+q.x);
        c += 0.00004f * length(float2(delta));
        if (c < cost) { cost = c; chosen = base + delta; }
    }
    float best = simd_min(cost);
    uint winner = simd_min(cost == best ? lane : 32u);
    if (lane == winner) field.write(half4(half2(chosen), 0, 0), block);
}

kernel void fgf_median(texture2d<half, access::read> block [[texture(0)]],
                       texture2d<half, access::write> out [[texture(1)]],
                       uint2 p [[thread_position_in_grid]])
{
    if (p.x >= out.get_width() || p.y >= out.get_height()) return;
    half2 v[9];
    for (int k=0; k<9; ++k) {
        half2 a = block.read(uint2(fgf_bound(int2(p) + int2(k%3,k/3)-1,
                                             block.get_width(),block.get_height()))).xy;
        // Insertion sort each component on this small field (one element per 16 x 16 input pixels).
        for (int j=k; j>0; --j) {
            half2 b = v[j-1];
            v[j] = max(a,b);
            a = min(a,b);
        }
        v[0] = a;
    }
    out.write(half4(v[4],0,0),p);
}

// One regularized Lucas-Kanade update around the median vector. Each gather
// supplies a 2 x 2 patch. Four patch means, residuals and gradients give
// one least-squares fit at the output stride. Centering residuals and
// gradients removes a uniform luminance change, including at the borders.
inline float3 fgf_subpixel(texture2d<half> src, texture2d<half> dst, float2 p, float2 v)
{
    float4 gx, gy, residual, srcmean;
    for (int k=0; k<4; ++k) {
        float2 q = floor(p) + float2(2*(k%2)-1,2*(k/2)-1) + 1.0f;
        float4 a = float4(src.gather(fgf_linear,q));
        float4 b = float4(dst.gather(fgf_linear,q+v));
        // Gather component order is lower-left, lower-right, upper-right, upper-left.
        srcmean[k] = dot(a,float4(0.25f));
        residual[k] = dot(b-a,float4(0.25f));
        gx[k] = (b.y+b.z-b.x-b.w)*0.5f;
        gy[k] = (b.x+b.y-b.z-b.w)*0.5f;
    }
    float mean = dot(residual,float4(0.25f));
    residual -= mean;
    gx -= dot(gx,float4(0.25f));
    gy -= dot(gy,float4(0.25f));
    float xx = dot(gx,gx) + 0.0008f, xy = dot(gx,gy), yy = dot(gy,gy) + 0.0008f;
    float bx = -dot(gx,residual), by = -dot(gy,residual);
    float2 dv = clamp(float2(yy*bx-xy*by,xx*by-xy*bx)/(xx*yy-xy*xy), -0.75f, 0.75f);
    float contrast = dot(abs(srcmean-dot(srcmean,float4(0.25f))),float4(0.25f));
    float error = dot(abs(residual + gx*dv.x + gy*dv.y),float4(0.25f));
    float quality = (0.018f+contrast)/(0.018f+contrast+3*error) * (0.40f+0.60f*saturate(contrast/0.025f));
    return float3(2*(v+dv),quality);
}

kernel void fgf_refine(texture2d<half> prev [[texture(0)]], texture2d<half> curr [[texture(1)]],
                       texture2d<half, access::read> fb [[texture(2)]], texture2d<half, access::read> bb [[texture(3)]],
                       texture2d<half, access::write> f [[texture(4)]], texture2d<half, access::write> b [[texture(5)]],
                       texture2d<half, access::write> quality [[texture(6)]], constant uint &stride [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]])
{
    if (at.x >= f.get_width() || at.y >= f.get_height()) return;
    float2 p = (float2(at)+0.5f) * (0.5f*stride);
    uint2 block = min(uint2(p)/8, uint2(fb.get_width()-1, fb.get_height()-1));
    float3 fw = fgf_subpixel(prev,curr,p,float2(fb.read(block).xy));
    float3 bw = fgf_subpixel(curr,prev,p,float2(bb.read(block).xy));
    f.write(half4(half2(fw.xy),0,0),at);
    b.write(half4(half2(bw.xy),0,0),at);
    quality.write(half4(half(fw.z)),at);
}

kernel void fgf_consistency(texture2d<half, access::read> f [[texture(0)]], texture2d<half> b [[texture(1)]],
                            texture2d<half, access::read> quality [[texture(2)]],
                            texture2d<half, access::write> conf [[texture(3)]], constant uint &stride [[buffer(0)]],
                            uint2 at [[thread_position_in_grid]])
{
    if (at.x >= conf.get_width() || at.y >= conf.get_height()) return;
    float2 fw = float2(f.read(at).xy);
    float2 q = float2(at) + 0.5f + fw/float(stride);
    float2 bw = float2(b.sample(fgf_linear,q).xy);
    float agreement = saturate(1-length(fw+bw)/(3.0f+0.08f*length(fw)));
    if (any(q<0) || any(q>=float2(b.get_width(),b.get_height()))) agreement=0;
    conf.write(half4(half(agreement)*quality.read(at).r),at);
}
MSL
cat <<'OBJC'
enum { fgf_levels = 7 };
typedef struct { uint32_t coarse, radius, pixel_scale, temporal, stride; } fgf_search_args;

static id<MTLTexture> fgf_texture(id<MTLDevice> dev, MTLPixelFormat format, NSUInteger w, NSUInteger h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeTracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [dev newTextureWithDescriptor:d];
}

static id<MTLComputePipelineState> fgf_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p) FG_LOG("flow pipeline %s: %s\n", name.UTF8String, error.localizedDescription.UTF8String ?: "function missing");
    return p;
}

static void fgf_grid(id<MTLComputeCommandEncoder> e, id<MTLTexture> out)
{
    [e dispatchThreads:MTLSizeMake(out.width,out.height,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
}

@implementation FGFlow {
    NSUInteger _w, _h, _levels, _lastBank, _radius;
    id<MTLTexture> _lastCurr, _pyramid[2][fgf_levels], _block[2][fgf_levels], _median[2], _quality;
    id<MTLComputePipelineState> _luma, _match, _filter, _refine, _consistency;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device width:(NSUInteger)w height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    if (!(self = [super init]) || !w || !h || (s->flow_scale != 2 && s->flow_scale != 4)) return nil;
    _w = w; _h = h; _flowScale = (NSUInteger)s->flow_scale; _radius = (NSUInteger)MAX(1,MIN(8,s->search));
    _flowWidth = (w+_flowScale-1)/_flowScale;
    _flowHeight = (h+_flowScale-1)/_flowScale;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:fgf_source options:nil error:&error];
    if (!lib) { FG_LOG("flow kernels: %s\n", error.localizedDescription.UTF8String); return nil; }
    _luma = fgf_pipeline(device,lib,@"fgf_luma");
    _match = fgf_pipeline(device,lib,@"fgf_match");
    _filter = fgf_pipeline(device,lib,@"fgf_median");
    _refine = fgf_pipeline(device,lib,@"fgf_refine");
    _consistency = fgf_pipeline(device,lib,@"fgf_consistency");
    if (!_luma || !_match || !_filter || !_refine || !_consistency || _match.threadExecutionWidth != 32) return nil;
    NSUInteger lw = (w+1)/2, lh = (h+1)/2;
    for (NSUInteger i=0; i<fgf_levels; ++i) {
        for (NSUInteger d=0; d<2; ++d) {
            _pyramid[d][i] = fgf_texture(device,MTLPixelFormatR16Float,lw,lh);
            _block[d][i] = fgf_texture(device,MTLPixelFormatRG16Float,(lw+7)/8,(lh+7)/8);
            if (!_pyramid[d][i] || !_block[d][i]) return nil;
        }
        ++_levels;
        if (MIN(lw,lh) <= 8) break;
        lw = (lw+1)/2; lh = (lh+1)/2;
    }
    for (NSUInteger d=0; d<2; ++d) {
        _median[d] = fgf_texture(device,MTLPixelFormatRG16Float,_block[d][0].width,_block[d][0].height);
        if (!_median[d]) return nil;
    }
    _forward = fgf_texture(device,MTLPixelFormatRG16Float,_flowWidth,_flowHeight);
    _backward = fgf_texture(device,MTLPixelFormatRG16Float,_flowWidth,_flowHeight);
    _quality = fgf_texture(device,MTLPixelFormatR16Float,_flowWidth,_flowHeight);
    _confidence = fgf_texture(device,MTLPixelFormatR16Float,_flowWidth,_flowHeight);
    return (_forward && _backward && _quality && _confidence) ? self : nil;
}

- (void)reset { _lastCurr = nil; }

- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
{
    if (!cb || prev.width != _w || prev.height != _h || curr.width != _w || curr.height != _h) {
        [self reset];
        return NO;
    }
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) { [self reset]; return NO; }
    e.label = @"framegen optical flow";
    BOOL contiguous = _lastCurr && prev == _lastCurr;
    NSUInteger prevBank = _lastBank, currBank = 1-prevBank;
    [e setComputePipelineState:_luma];
    for (NSUInteger d=contiguous ? 1 : 0; d<2; ++d) {
        NSUInteger bank = d ? currBank : prevBank;
        id<MTLTexture> input = d ? curr : prev;
        for (NSUInteger i=0; i<_levels; ++i) {
            uint32_t first = (i==0);
            id<MTLTexture> output = _pyramid[bank][i];
            [e setTexture:input atIndex:0];
            [e setTexture:output atIndex:1];
            [e setBytes:&first length:sizeof(first) atIndex:0];
            fgf_grid(e,output);
            input = output;
        }
    }
    [e setComputePipelineState:_match];
    for (NSUInteger next=_levels; next>0; --next) {
        NSUInteger i = next-1;
        fgf_search_args args = {next==_levels,(uint32_t)_radius,2u << i,contiguous,(uint32_t)_flowScale};
        [e setBytes:&args length:sizeof(args) atIndex:0];
        for (NSUInteger d=0; d<2; ++d) {
            [e setTexture:_pyramid[d ? currBank : prevBank][i] atIndex:0];
            [e setTexture:_pyramid[d ? prevBank : currBank][i] atIndex:1];
            // A real texture is bound even for the coarsest, which never reads its parent.
            [e setTexture:args.coarse ? _median[d] : _block[d][i+1] atIndex:2];
            [e setTexture:d ? _backward : _forward atIndex:3];
            id<MTLTexture> out = _block[d][i];
            [e setTexture:out atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(out.width,out.height,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
    }
    [e setComputePipelineState:_filter];
    for (NSUInteger d=0; d<2; ++d) {
        [e setTexture:_block[d][0] atIndex:0];
        [e setTexture:_median[d] atIndex:1];
        fgf_grid(e,_median[d]);
    }
    [e setComputePipelineState:_refine];
    [e setTexture:_pyramid[prevBank][0] atIndex:0];
    [e setTexture:_pyramid[currBank][0] atIndex:1];
    [e setTexture:_median[0] atIndex:2];
    [e setTexture:_median[1] atIndex:3];
    [e setTexture:_forward atIndex:4];
    [e setTexture:_backward atIndex:5];
    [e setTexture:_quality atIndex:6];
    uint32_t stride = (uint32_t)_flowScale;
    [e setBytes:&stride length:sizeof(stride) atIndex:0];
    fgf_grid(e,_forward);
    [e setComputePipelineState:_consistency];
    [e setTexture:_forward atIndex:0];
    [e setTexture:_backward atIndex:1];
    [e setTexture:_quality atIndex:2];
    [e setTexture:_confidence atIndex:3];
    fgf_grid(e,_confidence);
    [e endEncoding];
    _lastBank = currBank;
    _lastCurr = curr;
    return YES;
}
@end
OBJC
