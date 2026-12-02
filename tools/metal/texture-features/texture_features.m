// Probe 7 of docs/metal/BINDING_SYNC.md §4, the Metal side (no MSC):
//
//   depth    Depth32Float with ShaderWrite (twin.rs: depth the title also
//            writes as a UAV). Can the texture be made, can a compute kernel
//            write it (depth2d / texture2d access::write), can a render pass
//            then use it as depth, and does an R32Float view of it exist?
//   atomics  64-bit texture atomics on RG32Uint (Apple9: ulong atomic_max /
//            atomic_min). Many threads hammer a few texels with random values;
//            the result is checked against the CPU.
//
// Build and run: tools/metal/texture-features/run.sh
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <sys/sysctl.h>
#include <stdlib.h>
#include <string.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static id<MTLLibrary> compile(NSString *src, NSString **error) {
    NSError *err = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib && error) {
        NSString *d = err.localizedDescription;
        NSRange r = [d rangeOfString:@"error: "];
        *error = r.location != NSNotFound ? [[d substringFromIndex:r.location + 7] componentsSeparatedByString:@"\n"][0] : d;
    }
    return lib;
}

static id<MTLComputePipelineState> pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!p) printf("      pipeline %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    return p;
}

static BOOL finish(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("      %s: command buffer failed: %s\n", what, cb.error.localizedDescription.UTF8String);
        return NO;
    }
    return YES;
}

// Reads a 32-bit-per-texel texture back into a shared buffer (blit).
static float *readback(id<MTLTexture> t, id<MTLBuffer> *keep) {
    NSUInteger w = t.width, h = t.height;
    id<MTLBuffer> b = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
              toBuffer:b destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4
               options:t.pixelFormat == MTLPixelFormatDepth32Float ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
    [e endEncoding];
    if (!finish(cb, "readback")) return NULL;
    *keep = b;
    return b.contents;
}

static uint32_t count_eq(const float *v, NSUInteger n, float x) {
    uint32_t c = 0;
    for (NSUInteger i = 0; i < n; i++) c += v[i] == x;
    return c;
}

// ---------------------------------------------------------------- depth
static void probe_depth(void) {
    printf("\n== depth: Depth32Float with ShaderWrite\n");
    const NSUInteger W = 256, H = 256, N = W * H;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                 width:W height:H mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> depth = [dev newTextureWithDescriptor:d];
    printf("   texture with ShaderRead|ShaderWrite|RenderTarget: %s\n", depth ? "made" : "nil");
    d.usage |= MTLTextureUsagePixelFormatView;
    id<MTLTexture> depth_v = [dev newTextureWithDescriptor:d];
    printf("   same + PixelFormatView: %s\n", depth_v ? "made" : "nil");
    if (!depth) return;

    // 1. Compute writes into the depth texture.
    NSString *e1 = nil, *e2 = nil;
    id<MTLLibrary> l1 = compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                                 "kernel void w(depth2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) {\n"
                                 "  t.write(0.25f, p);\n}\n", &e1);
    printf("   kernel with depth2d<float, access::write>: %s\n", l1 ? "compiles" : e1.UTF8String);
    id<MTLLibrary> l2 = compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                                 "kernel void w(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) {\n"
                                 "  t.write(float4(0.25f), p);\n}\n", &e2);
    printf("   kernel with texture2d<float, access::write>: %s\n", l2 ? "compiles" : e2.UTF8String);
    id<MTLLibrary> wl = l1 ? l1 : l2;
    if (wl) {
        id<MTLComputePipelineState> p = pso(wl, @"w");
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setTexture:depth atIndex:0];
        [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [e endEncoding];
        id<MTLBuffer> keep = nil;
        if (finish(cb, "compute write")) {
            float *v = readback(depth, &keep);
            if (v) printf("   compute write of 0.25 (%s): %u of %lu texels read back as 0.25\n", l1 ? "depth2d" : "texture2d",
                          count_eq(v, N, 0.25f), (unsigned long)N);
        }
    }

    // 2. Then a render pass uses it as depth: load, draw a full-screen
    //    triangle at z = 0.5 with depth test Less and write on. Texels at 0.25
    //    must stay (0.5 is not less), so the pass must have loaded the shader's values.
    NSString *er = nil;
    id<MTLLibrary> rl = compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                                 "vertex float4 v(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2); return float4(p * 2 - 1, 0.5, 1); }\n"
                                 "fragment void f() {}\n", &er);
    if (rl) {
        MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
        rp.vertexFunction = [rl newFunctionWithName:@"v"];
        rp.fragmentFunction = [rl newFunctionWithName:@"f"];
        rp.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        NSError *err = nil;
        id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
        MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
        dsd.depthCompareFunction = MTLCompareFunctionLess;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dsd];
        for (int pass = 0; pass < 2; pass++) {
            // pass 0: after the 0.25 compute write (expect 0.25 to stay);
            // pass 1: after a compute write of 0.75 (expect 0.5 to win).
            if (pass == 1 && wl) {
                id<MTLLibrary> l3 = compile(l1 ? @"#include <metal_stdlib>\nusing namespace metal;\n"
                                                  "kernel void w(depth2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(0.75f, p); }\n"
                                               : @"#include <metal_stdlib>\nusing namespace metal;\n"
                                                  "kernel void w(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(0.75f), p); }\n",
                                            NULL);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso(l3, @"w")];
                [e setTexture:depth atIndex:0];
                [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
                finish(cb, "compute write 0.75");
            }
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.depthAttachment.texture = depth;
            rpd.depthAttachment.loadAction = MTLLoadActionLoad;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;
            rpd.renderTargetWidth = W;
            rpd.renderTargetHeight = H;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            [re setRenderPipelineState:rps];
            [re setDepthStencilState:ds];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
            id<MTLBuffer> keep = nil;
            if (finish(cb, "depth pass")) {
                float *v = readback(depth, &keep);
                if (v) printf("   render pass (load, z=0.5, Less) after compute wrote %.2f: %u texels 0.25, %u at 0.5, %u at 0.75\n",
                              pass ? 0.75 : 0.25, count_eq(v, N, 0.25f), count_eq(v, N, 0.5f), count_eq(v, N, 0.75f));
            }
        }
    } else {
        printf("   render shaders: %s\n", er.UTF8String);
    }

    // 3. An R32Float view of the depth texture (for typed UAV access). Metal
    //    answers with a failed assertion that ends the process, so only on request.
    if (depth_v && !getenv("TRY_DEPTH_VIEW")) {
        printf("   R32Float view of Depth32Float: skipped (it aborts the process: \"Depth32Float not castable\"; TRY_DEPTH_VIEW=1 tries)\n");
    } else if (depth_v) {
        id<MTLTexture> view = nil;
        @try {
            view = [depth_v newTextureViewWithPixelFormat:MTLPixelFormatR32Float];
            printf("   R32Float view of Depth32Float: %s\n", view ? "made" : "nil");
        } @catch (NSException *x) {
            printf("   R32Float view of Depth32Float: exception %s\n", x.reason.UTF8String);
        }
    }
}

// ---------------------------------------------------------------- atomics
static void probe_atomics(void) {
    printf("\n== atomics: 64-bit atomic_max / atomic_min on RG32Uint\n");
    printf("   Apple9 family: %s, Metal 3: %s\n", [dev supportsFamily:MTLGPUFamilyApple9] ? "yes" : "no",
           [dev supportsFamily:MTLGPUFamilyMetal3] ? "yes" : "no");
    NSString *err = nil;
    id<MTLLibrary> lib = compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                                  "kernel void amax(texture2d<ulong, access::read_write> t [[texture(0)]], device const ulong *v [[buffer(0)]],\n"
                                  "                 constant uint &texels [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
                                  "  uint k = i % texels; t.atomic_max(uint2(k, 0), v[i]);\n}\n"
                                  "kernel void amin(texture2d<ulong, access::read_write> t [[texture(0)]], device const ulong *v [[buffer(0)]],\n"
                                  "                 constant uint &texels [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
                                  "  uint k = i % texels; t.atomic_min(uint2(k, 0), v[i]);\n}\n",
                                  &err);
    printf("   kernels with texture2d<ulong, access::read_write> atomic_max/atomic_min: %s\n", lib ? "compile" : err.UTF8String);
    if (!lib) return;
    const uint32_t TEXELS = 16, THREADS = 1 << 20;
    id<MTLBuffer> vals = [dev newBufferWithLength:THREADS * 8 options:MTLResourceStorageModeShared];
    uint64_t *v = vals.contents;
    srand48(7);
    uint64_t want_max[16] = {0}, want_min[16];
    for (int k = 0; k < 16; k++) want_min[k] = UINT64_MAX;
    for (uint32_t i = 0; i < THREADS; i++) {
        v[i] = ((uint64_t)mrand48() << 32) ^ (uint32_t)mrand48();
        uint32_t k = i % TEXELS;
        if (v[i] > want_max[k]) want_max[k] = v[i];
        if (v[i] < want_min[k]) want_min[k] = v[i];
    }
    for (int which = 0; which < 2; which++) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint
                                                                                     width:TEXELS height:1 mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic;
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        if (!t) { printf("   RG32Uint texture with ShaderAtomic: nil\n"); return; }
        uint64_t init[16];
        for (int k = 0; k < 16; k++) init[k] = which ? UINT64_MAX : 0;
        [t replaceRegion:MTLRegionMake2D(0, 0, TEXELS, 1) mipmapLevel:0 withBytes:init bytesPerRow:TEXELS * 8];
        id<MTLComputePipelineState> p = pso(lib, which ? @"amin" : @"amax");
        if (!p) return;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setTexture:t atIndex:0];
        [e setBuffer:vals offset:0 atIndex:0];
        uint32_t texels = TEXELS;
        [e setBytes:&texels length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(THREADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        if (!finish(cb, which ? "atomic_min" : "atomic_max")) continue;
        double gpu = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        uint64_t got[16];
        [t getBytes:got bytesPerRow:TEXELS * 8 fromRegion:MTLRegionMake2D(0, 0, TEXELS, 1) mipmapLevel:0];
        int ok = 0;
        for (int k = 0; k < 16; k++) ok += got[k] == (which ? want_min[k] : want_max[k]);
        printf("   %s over %u threads into %u texels: %d of %u texels match the CPU, %.2f ms GPU (e.g. %016llx)\n",
               which ? "atomic_min" : "atomic_max", THREADS, TEXELS, ok, TEXELS, gpu, (unsigned long long)got[0]);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        int translated = 0;
        size_t sz = sizeof translated;
        sysctlbyname("sysctl.proc_translated", &translated, &sz, NULL, 0);
        printf("texture_features on %s, %s\n", dev.name.UTF8String, translated ? "x86_64 under Rosetta" : "native arm64");
        BOOL all = argc < 2;
        if (all || !strcmp(argv[1], "depth")) probe_depth();
        if (all || !strcmp(argv[argc - 1], "atomics")) probe_atomics();
    }
    return 0;
}
