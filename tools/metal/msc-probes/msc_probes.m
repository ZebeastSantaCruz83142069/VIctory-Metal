// Probes 2 and 6 of docs/metal/BINDING_SYNC.md §4, through Metal Shader
// Converter in this process (the libmetalirconverter.dylib D3DMetal ships, the
// one the bridge dlopens; same settings as crates/victory-metal-host/src/msc.rs:
// Apple9, macOS 26, explicit root signature, entry victory_main).
//
//   typed  probe 2: typed buffers (Buffer<float4>, Buffer<float>, RWBuffer<uint>)
//          through the directly indexed heap, the heap entry being a
//          texture-buffer view over a NoCopy buffer, at aligned and unaligned
//          offsets (bit 63 = typed, bits 32-39 = misalignment in elements).
//   stages probe 6: root constants at b0 space0 twice, one visible to vertex
//          and one to pixel; where each lands in the top-level argument
//          buffer, and a draw showing each stage reads its own. Static samplers:
//          where the converter puts them.
//
//   fold   probe 2b: the emitter's own typed-gap DXIL (victory-shader's
//          Options::typed_gap, VICTORY_METAL_TYPED_FOLD=1, made by
//          `msc-smoke typed`) on texture buffer views folded the way the
//          Mac host folds them (the view starts at the aligned offset below
//          the title's view, its width is the gap plus the elements, the
//          shader adds the gap to every typed index and takes it off a typed
//          size query): reads, a size read as data, and typed stores.
//   mesh   probe 7: a mesh stage and a pixel stage from DXIL (DXC; the
//          threadgroup size comes from the converter's reflection, the way
//          the Mac host runs a mesh draw whose size the title left at 0).
//
// The HLSL in hlsl/ is compiled to DXIL by run.sh (D3DMetal's dxcompiler).
// Build and run: tools/metal/msc-probes/run.sh [typed] [fold] [mesh] [stages]
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>

typedef void *P;

// ---------------------------------------------------------------- MSC API
typedef struct {
    uint32_t kind, _pad;
    uint32_t u[4];  // constants: register, space, count; descriptor: register, space, flags
    uint32_t visibility, _pad2;
} RootParameter1;
typedef struct {
    uint32_t num_parameters;
    const RootParameter1 *parameters;
    uint32_t num_static_samplers;
    const uint32_t (*static_samplers)[13];
    uint32_t flags;
} RootSignatureDescriptor1;
typedef struct {
    uint32_t version;
    RootSignatureDescriptor1 desc;
} Versioned;
typedef struct {
    uint32_t type, space, slot, top_level_offset;
    uint64_t size;
    const char *name;
} ResourceLocation;
_Static_assert(sizeof(RootParameter1) == 32 && sizeof(Versioned) == 48, "layout");

static struct {
    P (*object_from_dxil)(const uint8_t *, size_t, uint32_t);
    void (*object_destroy)(P);
    P (*compiler_create)(void);
    void (*compiler_destroy)(P);
    void (*set_root_signature)(P, P);
    void (*set_gpu_family)(P, uint32_t);
    void (*set_deployment)(P, uint32_t, const char *);
    void (*set_entry)(P, const char *);
    void (*set_compat)(P, uint64_t);
    P (*compile)(P, const char *, P, P *);
    P (*root_signature)(const Versioned *, P *);
    void (*root_signature_destroy)(P);
    size_t (*root_resource_count)(P);
    void (*root_resource_locations)(P, ResourceLocation *);
    P (*metallib_create)(void);
    void (*metallib_destroy)(P);
    bool (*get_metallib)(P, uint32_t, P);
    size_t (*metallib_size)(P);
    size_t (*metallib_bytes)(P, uint8_t *);
    uint32_t (*error_code)(P);
    P (*reflection_create)(void);
    void (*reflection_destroy)(P);
    bool (*get_reflection)(P, uint32_t, P);
    bool (*copy_compute_info)(P, uint32_t, void *);
    bool (*release_compute_info)(void *);
    bool (*copy_mesh_info)(P, uint32_t, void *);
    bool (*release_mesh_info)(void *);
    bool (*copy_amplification_info)(P, uint32_t, void *);
    bool (*release_amplification_info)(void *);
    const char *(*reflection_json)(P);
    size_t (*reflection_resource_count)(P);
    void (*reflection_resource_locations)(P, ResourceLocation *);
} msc;

enum { STAGE_VERTEX = 1, STAGE_FRAGMENT = 2, STAGE_MESH = 5, STAGE_AMPLIFICATION = 6, STAGE_COMPUTE = 8 };
// IRVersionedCSInfo, IRVersionedMSInfo, IRVersionedASInfo (version 1), as metal_irconverter.h has them.
typedef struct { uint32_t version, tg_size[3]; } CSInfo;
typedef struct { uint32_t version, max_vertices, max_primitives, topology, max_payload_bytes, num_threads[3]; } MSInfo;
typedef struct { uint32_t version, num_threads[3], max_payload_bytes; } ASInfo;
// What the last convert() of a compute, mesh or amplification stage reflected: its threadgroup
// size (the converter's own, what a draw with size 0 runs), a mesh or amplification stage's
// payload size, a mesh stage's output maxima.
static struct { BOOL known; uint32_t threads[3], payload, max_vertices, max_primitives; } reflected;
enum { VIS_ALL = 0, VIS_VERTEX = 1, VIS_PIXEL = 5 };
enum { KIND_CONSTANTS = 1 };
enum { HEAP_DIRECT = 0x400 | 0x800 };  // CBV_SRV_UAV and SAMPLER heaps directly indexed

static void load_msc(void) {
    const char *path = getenv("MSC_LIB");
    void *h = dlopen(path ? path : "libmetalirconverter.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(1); }
#define SYM(field, name) do { *(void **)&msc.field = dlsym(h, name); if (!msc.field) { fprintf(stderr, "missing %s\n", name); exit(1); } } while (0)
    SYM(object_from_dxil, "IRObjectCreateFromDXIL");
    SYM(object_destroy, "IRObjectDestroy");
    SYM(compiler_create, "IRCompilerCreate");
    SYM(compiler_destroy, "IRCompilerDestroy");
    SYM(set_root_signature, "IRCompilerSetGlobalRootSignature");
    SYM(set_gpu_family, "IRCompilerSetMinimumGPUFamily");
    SYM(set_deployment, "IRCompilerSetMinimumDeploymentTarget");
    SYM(set_entry, "IRCompilerSetEntryPointName");
    SYM(set_compat, "IRCompilerSetCompatibilityFlags");
    SYM(compile, "IRCompilerAllocCompileAndLink");
    SYM(root_signature, "IRRootSignatureCreateFromDescriptor");
    SYM(root_signature_destroy, "IRRootSignatureDestroy");
    SYM(root_resource_count, "IRRootSignatureGetResourceCount");
    SYM(root_resource_locations, "IRRootSignatureGetResourceLocations");
    SYM(metallib_create, "IRMetalLibBinaryCreate");
    SYM(metallib_destroy, "IRMetalLibBinaryDestroy");
    SYM(get_metallib, "IRObjectGetMetalLibBinary");
    SYM(metallib_size, "IRMetalLibGetBytecodeSize");
    SYM(metallib_bytes, "IRMetalLibGetBytecode");
    SYM(error_code, "IRErrorGetCode");
    SYM(reflection_create, "IRShaderReflectionCreate");
    SYM(reflection_destroy, "IRShaderReflectionDestroy");
    SYM(get_reflection, "IRObjectGetReflection");
    SYM(copy_compute_info, "IRShaderReflectionCopyComputeInfo");
    SYM(release_compute_info, "IRShaderReflectionReleaseComputeInfo");
    SYM(copy_mesh_info, "IRShaderReflectionCopyMeshInfo");
    SYM(release_mesh_info, "IRShaderReflectionReleaseMeshInfo");
    SYM(copy_amplification_info, "IRShaderReflectionCopyAmplificationInfo");
    SYM(release_amplification_info, "IRShaderReflectionReleaseAmplificationInfo");
    SYM(reflection_json, "IRShaderReflectionCopyJSONString");
    SYM(reflection_resource_count, "IRShaderReflectionGetResourceCount");
    SYM(reflection_resource_locations, "IRShaderReflectionGetResourceLocations");
#undef SYM
}

static P make_root(const RootParameter1 *params, uint32_t n, const uint32_t (*samplers)[13], uint32_t ns, uint32_t flags) {
    Versioned v = {2, {n, params, ns, samplers, flags}};
    P err = NULL;
    P root = msc.root_signature(&v, &err);
    if (!root) printf("   root signature refused (error %u)\n", err ? msc.error_code(err) : 0);
    return root;
}

static void print_root_locations(P root) {
    size_t n = msc.root_resource_count(root);
    ResourceLocation *l = calloc(n, sizeof *l);
    msc.root_resource_locations(root, l);
    for (size_t i = 0; i < n; i++)
        printf("      root resource %zu: type %u, space %u, slot %u, top-level offset %u, size %llu%s%s\n", i, l[i].type,
               l[i].space, l[i].slot, l[i].top_level_offset, (unsigned long long)l[i].size, l[i].name ? ", " : "",
               l[i].name ? l[i].name : "");
    free(l);
}

static NSData *read_file(const char *dir, const char *name) {
    NSString *p = [NSString stringWithFormat:@"%s/%s", dir, name];
    NSData *d = [NSData dataWithContentsOfFile:p];
    if (!d) { fprintf(stderr, "missing %s\n", p.UTF8String); exit(1); }
    return d;
}

// DXIL to metallib with root signature `root`. Prints the reflection JSON if asked.
static NSData *convert(NSData *dxil, uint32_t stage, P root, BOOL show_reflection, ResourceLocation **locs, size_t *nlocs) {
    P input = msc.object_from_dxil(dxil.bytes, dxil.length, 0);
    P c = msc.compiler_create();
    if (root) msc.set_root_signature(c, root);
    msc.set_gpu_family(c, 1009);
    msc.set_deployment(c, 0, "26.0.0");
    msc.set_entry(c, "victory_main");
    if (getenv("MSC_COMPAT")) msc.set_compat(c, strtoull(getenv("MSC_COMPAT"), NULL, 0));
    P err = NULL;
    P out = msc.compile(c, NULL, input, &err);
    NSData *result = nil;
    if (!out) {
        printf("   conversion refused (error %u)\n", err ? msc.error_code(err) : 0);
    } else {
        P lib = msc.metallib_create();
        if (msc.get_metallib(out, stage, lib)) {
            NSMutableData *d = [NSMutableData dataWithLength:msc.metallib_size(lib)];
            msc.metallib_bytes(lib, d.mutableBytes);
            result = d;
        }
        msc.metallib_destroy(lib);
        P refl = msc.reflection_create();
        reflected.known = NO;
        if (msc.get_reflection(out, stage, refl)) {
            if (stage == STAGE_COMPUTE) {
                CSInfo c = {0};
                if (msc.copy_compute_info(refl, 1, &c)) {
                    reflected.known = YES; memcpy(reflected.threads, c.tg_size, 12);
                    msc.release_compute_info(&c);
                }
            } else if (stage == STAGE_MESH) {
                MSInfo m = {0};
                if (msc.copy_mesh_info(refl, 1, &m)) {
                    reflected.known = YES; memcpy(reflected.threads, m.num_threads, 12);
                    reflected.payload = m.max_payload_bytes; reflected.max_vertices = m.max_vertices; reflected.max_primitives = m.max_primitives;
                    msc.release_mesh_info(&m);
                }
            } else if (stage == STAGE_AMPLIFICATION) {
                ASInfo a = {0};
                if (msc.copy_amplification_info(refl, 1, &a)) {
                    reflected.known = YES; memcpy(reflected.threads, a.num_threads, 12);
                    reflected.payload = a.max_payload_bytes;
                    msc.release_amplification_info(&a);
                }
            }
            if (show_reflection) {
                const char *j = msc.reflection_json(refl);
                if (j) printf("%s\n", j);
            }
            if (locs) {
                *nlocs = msc.reflection_resource_count(refl);
                *locs = calloc(*nlocs ? *nlocs : 1, sizeof **locs);
                msc.reflection_resource_locations(refl, *locs);
            }
        }
        msc.reflection_destroy(refl);
        msc.object_destroy(out);
    }
    msc.compiler_destroy(c);
    msc.object_destroy(input);
    return result;
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static id<MTLFunction> function(NSData *metallib) {
    NSError *e = nil;
    dispatch_data_t dd = dispatch_data_create(metallib.bytes, metallib.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&e];
    if (!lib) { printf("   metallib refused: %s\n", e.localizedDescription.UTF8String); return nil; }
    return [lib newFunctionWithName:@"victory_main"];
}

// IRDescriptorTableEntry
typedef struct { uint64_t gpu_va, texture_view_id, metadata; } Entry;

static Entry raw_entry(id<MTLBuffer> b, NSUInteger offset, uint32_t bytes) {
    return (Entry){b.gpuAddress + offset, 0, bytes};
}

// ---------------------------------------------------------------- typed
typedef struct {
    const char *name, *file;
    MTLPixelFormat format;
    uint32_t bpe;     // bytes per element
    BOOL write;       // RWBuffer: the shader writes the typed view
} Typed;

static void probe_typed(const char *dxil_dir) {
    printf("\n== typed: typed buffers through texture-buffer views (probe 2)\n");
    RootParameter1 rp = {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_ALL, 0};
    P root = make_root(&rp, 1, NULL, 0, HEAP_DIRECT);
    if (!root) return;
    print_root_locations(root);
    Typed kinds[] = {
        {"Buffer<float4>", "typed_f4.dxil", MTLPixelFormatRGBA32Float, 16, NO},
        {"Buffer<float>", "typed_f1.dxil", MTLPixelFormatR32Float, 4, NO},
        {"RWBuffer<uint>", "rw_u1.dxil", MTLPixelFormatR32Uint, 4, YES},
    };
    const uint32_t N = 256;
    const size_t REGION = 1 << 20;
    uint8_t *mem = mmap(NULL, REGION, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    id<MTLBuffer> title = [dev newBufferWithBytesNoCopy:mem length:REGION
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                            deallocator:nil];
    id<MTLBuffer> out = [dev newBufferWithLength:N * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLBuffer> heap = [dev newBufferWithLength:64 * sizeof(Entry) options:MTLResourceStorageModeShared];
    id<MTLBuffer> samplers = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    for (int k = 0; k < 3; k++) {
        Typed t = kinds[k];
        NSData *lib = convert(read_file(dxil_dir, t.file), STAGE_COMPUTE, root, NO, NULL, NULL);
        id<MTLFunction> f = lib ? function(lib) : nil;
        if (!f) continue;
        NSError *e = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&e];
        NSUInteger align = [dev minimumTextureBufferAlignmentForPixelFormat:t.format];
        printf("   %s (%s, %u bytes an element): minimumTextureBufferAlignment %lu bytes\n", t.name,
               t.format == MTLPixelFormatRGBA32Float ? "RGBA32Float" : t.format == MTLPixelFormatR32Float ? "R32Float" : "R32Uint",
               t.bpe, (unsigned long)align);
        // Element offsets of the view's start into title memory; "control"
        // sets the misalignment field to 0 although the view starts early, to
        // show the field is what moves the reads.
        struct { uint32_t elems; BOOL control; } cases[] = {{0, NO}, {1, NO}, {3, NO}, {17, NO}, {64, NO}, {1, YES}, {3, YES}};
        for (size_t ci = 0; ci < sizeof cases / sizeof *cases; ci++) {
            uint32_t start = 4096 + cases[ci].elems * t.bpe;      // byte offset of element 0 in title memory
            NSUInteger base = start & ~(align - 1);               // the view starts here
            uint32_t mis = (uint32_t)((start - base) / t.bpe);    // elements between them
            if (mis > 255) { printf("      offset %u elements: misalignment %u > 255, can't encode\n", cases[ci].elems, mis); continue; }
            // Title data: element i (from `start`) holds recognisable values.
            for (uint32_t i = 0; i < (N + 8) * t.bpe / 4; i++) ((uint32_t *)(mem + base))[i] = 0xDEAD0000u + i;
            for (uint32_t i = 0; i < N; i++) {
                if (t.bpe == 16) for (int c = 0; c < 4; c++) ((float *)(mem + start))[i * 4 + c] = (float)(i * 4 + c) + 0.5f;
                else ((float *)(mem + start))[i] = (float)i + 0.25f;
            }
            memset(out.contents, 0xEE, N * 16);
            NSUInteger width = N + mis;
            NSUInteger row = (width * t.bpe + align - 1) & ~(align - 1);
            MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:t.format width:width
                                                                                    resourceOptions:title.resourceOptions
                                                                                              usage:MTLTextureUsageShaderRead | (t.write ? MTLTextureUsageShaderWrite : 0)];
            id<MTLTexture> view = [title newTextureWithDescriptor:td offset:base bytesPerRow:row];
            if (!view) { printf("      offset %u: texture-buffer view nil\n", cases[ci].elems); continue; }
            Entry *h = heap.contents;
            memset(h, 0, heap.length);
            uint32_t field = cases[ci].control ? 0 : mis;
            int fshift = getenv("FIELD_SHIFT") ? atoi(getenv("FIELD_SHIFT")) : 32;
            uint64_t fval = getenv("FIELD_BYTES") ? field * t.bpe : field;
            h[1] = (Entry){getenv("VA_BASE") ? title.gpuAddress + base : title.gpuAddress + start,
                           getenv("NO_VIEW_ID") ? 0 : view.gpuResourceID._impl,
                           (uint64_t)(N * t.bpe) | ((fval & 0xff) << fshift) | (getenv("NO_TYPED_BIT") ? 0 : (1ull << 63))};
            h[2] = raw_entry(out, 0, N * 16);
            uint32_t consts[4] = {1, t.write ? 1 : 2, N, 0};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:heap offset:0 atIndex:0];
            [enc setBuffer:samplers offset:0 atIndex:1];
            [enc setBytes:consts length:sizeof consts atIndex:2];
            [enc useResource:title usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:view usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:out usage:MTLResourceUsageWrite];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                printf("      offset %u: command buffer failed: %s\n", cases[ci].elems, cb.error.localizedDescription.UTF8String);
                continue;
            }
            uint32_t ok = 0, shifted = -1;
            if (t.write) {
                for (uint32_t i = 0; i < N; i++) ok += ((uint32_t *)(mem + start))[i] == i * 7 + 1;
                // Where did element 0 land, relative to `start`?
                for (int s = -8; s <= 8 && shifted == (uint32_t)-1; s++)
                    if (((uint32_t *)(mem + start))[s] == 1 && ((uint32_t *)(mem + start))[s + 1] == 8) shifted = (uint32_t)s;
            } else {
                const float *o = out.contents;
                for (uint32_t i = 0; i < N; i++) {
                    if (t.bpe == 16) { BOOL all = YES; for (int c = 0; c < 4; c++) all &= o[i * 4 + c] == (float)(i * 4 + c) + 0.5f; ok += all; }
                    else ok += o[i] == (float)i + 0.25f;
                }
            }
            if (getenv("DUMP") && !t.write) printf("      out[0..3] = %08x %08x %08x %08x, want %08x\n", ((uint32_t *)out.contents)[0], ((uint32_t *)out.contents)[1], ((uint32_t *)out.contents)[2], ((uint32_t *)out.contents)[3], *(uint32_t *)(mem + start));
            printf("      view at %+5ld bytes, start %u elements in, field %3u%s: %3u of %u elements right%s\n",
                   (long)base - 4096, cases[ci].elems, field, cases[ci].control ? " (control: field left 0)" : "", ok, N,
                   t.write && ok != N && shifted != (uint32_t)-1 ? [NSString stringWithFormat:@", writes landed %d elements off", (int)shifted].UTF8String : "");
        }
    }
    msc.root_signature_destroy(root);
    printf("   RGB32 (R32G32B32_FLOAT/UINT/SINT): Metal has no 96-bit pixel format, so no texture-buffer view can be made for it.\n");
}

// ---------------------------------------------------------------- fold
// One of `msc-smoke typed`'s programs: its group size and root parameters,
// from `<name>.desc` ("threads x y z", "param <kind> <name> <register> <space> <dwords>").
typedef struct { uint32_t kind, reg, space, dwords; char name[32]; } FoldParam;

static int read_desc(const char *dir, const char *name, uint32_t threads[3], FoldParam *params, int max) {
    NSString *p = [NSString stringWithFormat:@"%s/%s.desc", dir, name];
    NSString *text = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
    if (!text) { fprintf(stderr, "missing %s\n", p.UTF8String); exit(1); }
    int n = 0;
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        char kind[16], pname[32];
        unsigned r, sp, d;
        if (sscanf(line.UTF8String, "threads %u %u %u", &threads[0], &threads[1], &threads[2]) == 3) continue;
        if (sscanf(line.UTF8String, "param %15s %31s %u %u %u", kind, pname, &r, &sp, &d) == 5 && n < max) {
            FoldParam f = {!strcmp(kind, "constants") ? 1 : !strcmp(kind, "cbv") ? 2 : !strcmp(kind, "srv") ? 3 : 4, r, sp, d, {0}};
            strlcpy(f.name, pname, sizeof f.name);
            params[n++] = f;
        }
    }
    return n;
}

typedef enum { F_R32F, F_R32U, F_RG32F, F_RGBA32F, F_R16U, F_R8U } FoldKind;
typedef struct { const char *name; FoldKind kind; MTLPixelFormat format; uint32_t bpe; BOOL integer; } FoldFormat;

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Element `i` of the title's view: what it holds, and the four dwords a shader reading it gets
// (missing channels read 0, 0, 1; a float view's one is 1.0).
static void fold_fill(uint8_t *at, FoldKind k, uint32_t i) {
    switch (k) {
    case F_R32F: ((float *)at)[0] = i + 0.25f; break;
    case F_R32U: ((uint32_t *)at)[0] = 1000 + i; break;
    case F_RG32F: ((float *)at)[0] = i + 0.25f; ((float *)at)[1] = i + 0.75f; break;
    case F_RGBA32F: for (int c = 0; c < 4; c++) ((float *)at)[c] = i + 0.25f * c; break;
    case F_R16U: ((uint16_t *)at)[0] = 100 + i; break;
    case F_R8U: at[0] = 10 + i; break;
    }
}
static void fold_expect(FoldKind k, uint32_t i, uint32_t out[4]) {
    uint32_t one_f = fbits(1.0f);
    switch (k) {
    case F_R32F: out[0] = fbits(i + 0.25f); out[1] = 0; out[2] = 0; out[3] = one_f; break;
    case F_R32U: out[0] = 1000 + i; out[1] = 0; out[2] = 0; out[3] = 1; break;
    case F_RG32F: out[0] = fbits(i + 0.25f); out[1] = fbits(i + 0.75f); out[2] = 0; out[3] = one_f; break;
    case F_RGBA32F: for (int c = 0; c < 4; c++) out[c] = fbits(i + 0.25f * c); break;
    case F_R16U: out[0] = 100 + i; out[1] = 0; out[2] = 0; out[3] = 1; break;
    case F_R8U: out[0] = 10 + i; out[1] = 0; out[2] = 0; out[3] = 1; break;
    }
}

// The view-stride table's word of a typed view (victory-shader's emit::VIEW_*): the stride in
// bytes, the gap in elements above bit 22, VIEW_INTEGER (bit 31) for integer formats.
static uint32_t stride_word(const FoldFormat *f, uint32_t gap) {
    return f->bpe | (gap & 0xff) << 22 | (f->integer ? 1u << 31 : 0);
}

typedef struct {
    id<MTLComputePipelineState> pso;
    P root;
    uint32_t threads[3], user_data_offset, strides_offset, top_level_bytes;
} FoldProgram;

// Converts `<name>.dxil` under the root signature its `.desc` lists, and finds where the
// converter puts the user data (constants) and the view-stride table (the root SRV).
static BOOL fold_program(const char *dir, const char *name, FoldProgram *out) {
    FoldParam fp[8];
    int n = read_desc(dir, name, out->threads, fp, 8);
    RootParameter1 rp[8];
    for (int i = 0; i < n; i++) {
        BOOL constants = fp[i].kind == 1;
        rp[i] = (RootParameter1){fp[i].kind, 0, {fp[i].reg, fp[i].space, constants ? fp[i].dwords : 2 /* DATA_VOLATILE */, 0}, VIS_ALL, 0};
    }
    out->root = make_root(rp, n, NULL, 0, HEAP_DIRECT);
    if (!out->root) return NO;
    ResourceLocation *locs = NULL;
    size_t nl = 0;
    NSData *lib = convert(read_file(dir, [NSString stringWithFormat:@"%s.dxil", name].UTF8String), STAGE_COMPUTE, out->root, NO, &locs, &nl);
    if (!lib) return NO;
    id<MTLFunction> f = function(lib);
    NSError *e = nil;
    out->pso = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!out->pso) { printf("   %s: no pipeline%s%s\n", name, e ? ": " : "", e ? e.localizedDescription.UTF8String : ""); return NO; }
    // The root signature lists its entries in parameter order, as `msc-smoke` checks.
    size_t count = msc.root_resource_count(out->root);
    ResourceLocation *all = calloc(count, sizeof *all);
    msc.root_resource_locations(out->root, all);
    out->user_data_offset = out->strides_offset = 0;
    out->top_level_bytes = 0;
    for (size_t i = 0; i < count; i++) {
        if (all[i].type == 1) out->user_data_offset = all[i].top_level_offset;
        else if (all[i].type == 3) out->strides_offset = all[i].top_level_offset;
        uint32_t end = all[i].top_level_offset + (uint32_t)all[i].size;
        if (end > out->top_level_bytes) out->top_level_bytes = end;
    }
    printf("   %s: %d parameters, %zu entries in the top-level buffer (%u bytes); user data at %u, view strides at %u; threads %u\n", name, n, count,
           out->top_level_bytes, out->user_data_offset, out->strides_offset, out->threads[0]);
    free(all);
    free(locs);
    return YES;
}

// One dispatch of `p` over title memory `title` with the typed view `view` of it in heap slot 0
// (heap slot 1: the raw output `out`, for reads), `strides` the view-stride table; blocks.
static BOOL fold_run(FoldProgram *p, id<MTLBuffer> title, id<MTLTexture> view, id<MTLBuffer> heap, id<MTLBuffer> samplers,
                     id<MTLBuffer> top, id<MTLBuffer> strides, id<MTLBuffer> out) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p->pso];
    [enc setBuffer:heap offset:0 atIndex:0];
    [enc setBuffer:samplers offset:0 atIndex:1];
    [enc setBuffer:top offset:0 atIndex:2];
    [enc useResource:title usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [enc useResource:view usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [enc useResource:strides usage:MTLResourceUsageRead];
    if (out) [enc useResource:out usage:MTLResourceUsageWrite];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(p->threads[0], 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

static void probe_fold(const char *dxil_dir) {
    printf("\n== fold: the emitter's typed-gap DXIL through the converter, on folded texture buffer views (probe 2b)\n");
    FoldProgram read = {0}, write = {0};
    if (!fold_program(dxil_dir, "fold_read", &read) || !fold_program(dxil_dir, "fold_write", &write)) return;
    const uint32_t N = 32;  // the title's view: 32 elements, one for each thread
    const size_t REGION = 1 << 20;
    uint8_t *mem = mmap(NULL, REGION, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    id<MTLBuffer> title = [dev newBufferWithBytesNoCopy:mem length:REGION
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                            deallocator:nil];
    id<MTLBuffer> out = [dev newBufferWithLength:N * 32 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLBuffer> heap = [dev newBufferWithLength:64 * sizeof(Entry) options:MTLResourceStorageModeShared];
    id<MTLBuffer> samplers = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLBuffer> strides = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> top = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    FoldFormat formats[] = {
        {"R32Float", F_R32F, MTLPixelFormatR32Float, 4, NO},
        {"R32Uint", F_R32U, MTLPixelFormatR32Uint, 4, YES},
        {"RG32Float", F_RG32F, MTLPixelFormatRG32Float, 8, NO},
        {"RGBA32Float", F_RGBA32F, MTLPixelFormatRGBA32Float, 16, NO},
        {"R16Uint", F_R16U, MTLPixelFormatR16Uint, 2, YES},
        {"R8Uint", F_R8U, MTLPixelFormatR8Uint, 1, YES},
    };
    // Element offsets of the title's view from the 4 KiB mark: with 16-byte alignment they give
    // every gap an element size has (0 to 3 in 4-byte elements, to 15 in 1-byte ones).
    const uint32_t offsets[] = {0, 1, 2, 3, 5, 7, 13, 15, 17, 33};
    // 0: the shader adds the gap (what VICTORY_METAL_TYPED_FOLD=1 does); 1: the stride table
    // says gap 0 but the entry's metadata has the misalignment (does the converter honour it?).
    const char *modes[] = {"gap in the shader", "gap only in the entry's metadata (shader adds 0)"};
    int wrong_total = 0;
    for (int mode = 0; mode < 2; mode++) {
        printf("   -- reads, %s\n", modes[mode]);
        for (size_t fi = 0; fi < sizeof formats / sizeof *formats; fi++) {
            const FoldFormat *f = &formats[fi];
            NSUInteger align = [dev minimumTextureBufferAlignmentForPixelFormat:f->format];
            char line[512];
            int pos = snprintf(line, sizeof line, "      %-11s", f->name);
            for (size_t oi = 0; oi < sizeof offsets / sizeof *offsets; oi++) {
                uint32_t start = 4096 + offsets[oi] * f->bpe;
                NSUInteger base = start - start % align;
                uint32_t gap = (uint32_t)((start - base) / f->bpe);
                memset(mem + base, 0xEE, (N + 8) * f->bpe + (start - base));
                for (uint32_t i = 0; i < N; i++) fold_fill(mem + start + i * f->bpe, f->kind, i);
                memset(out.contents, 0xEE, N * 32);
                NSUInteger width = N + gap;
                MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f->format width:width
                                                                                        resourceOptions:MTLResourceStorageModeShared
                                                                                                  usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
                id<MTLTexture> view = [title newTextureWithDescriptor:td offset:base bytesPerRow:width * f->bpe];
                if (!view) { pos += snprintf(line + pos, sizeof line - pos, " +%u:nil", offsets[oi]); continue; }
                Entry *h = heap.contents;
                memset(h, 0, heap.length);
                // The entry as the PE side writes it (texel::entry with folding allowed).
                h[0] = (Entry){title.gpuAddress + start, view.gpuResourceID._impl, (uint64_t)(N * f->bpe) | (uint64_t)(gap & 0xff) << 32 | 1ull << 63};
                h[1] = raw_entry(out, 0, N * 32);
                memset(strides.contents, 0, strides.length);
                ((uint32_t *)strides.contents)[0] = stride_word(f, mode == 0 ? gap : 0);
                memset(top.contents, 0, top.length);
                *(uint32_t *)((uint8_t *)top.contents + read.user_data_offset) = 0;  // the table at the heap's start
                *(uint64_t *)((uint8_t *)top.contents + read.strides_offset) = strides.gpuAddress;
                if (!fold_run(&read, title, view, heap, samplers, top, strides, out)) { pos += snprintf(line + pos, sizeof line - pos, " +%u:FAILED", offsets[oi]); continue; }
                uint32_t ok = 0, sized = 0;
                const uint32_t *o = out.contents;
                for (uint32_t i = 0; i < N; i++) {
                    uint32_t want[4];
                    fold_expect(f->kind, i, want);
                    ok += !memcmp(o + i * 8, want, 16);
                    sized += o[i * 8 + 4] == N;
                }
                pos += snprintf(line + pos, sizeof line - pos, " g%u:%u/%u", gap, ok, sized);
                if (mode == 0) wrong_total += (ok != N) + (sized != N);
            }
            printf("%s\n", line);
        }
    }
    printf("   (g<gap in elements>:<threads reading the right element>/<threads reading the size N, not N + gap>, of %u)\n", N);

    // Typed stores through the view: element i gets (float(i), 0.5, 2.0, 4.0) in as many
    // channels as the format has.
    printf("   -- typed stores (RWBuffer), gap in the shader\n");
    FoldFormat writes[] = {formats[0], formats[1], formats[2], formats[3]};
    for (size_t fi = 0; fi < sizeof writes / sizeof *writes; fi++) {
        const FoldFormat *f = &writes[fi];
        NSUInteger align = [dev minimumTextureBufferAlignmentForPixelFormat:f->format];
        char line[512];
        int pos = snprintf(line, sizeof line, "      %-11s", f->name);
        for (size_t oi = 0; oi < sizeof offsets / sizeof *offsets; oi++) {
            uint32_t start = 4096 + offsets[oi] * f->bpe;
            NSUInteger base = start - start % align;
            uint32_t gap = (uint32_t)((start - base) / f->bpe);
            memset(mem + base, 0xEE, (N + 8) * f->bpe + (start - base));
            NSUInteger width = N + gap;
            MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f->format width:width
                                                                                    resourceOptions:MTLResourceStorageModeShared
                                                                                              usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
            id<MTLTexture> view = [title newTextureWithDescriptor:td offset:base bytesPerRow:width * f->bpe];
            if (!view) { pos += snprintf(line + pos, sizeof line - pos, " +%u:nil", offsets[oi]); continue; }
            Entry *h = heap.contents;
            memset(h, 0, heap.length);
            h[0] = (Entry){title.gpuAddress + start, view.gpuResourceID._impl, (uint64_t)(N * f->bpe) | (uint64_t)(gap & 0xff) << 32 | 1ull << 63};
            memset(strides.contents, 0, strides.length);
            ((uint32_t *)strides.contents)[0] = stride_word(f, gap);
            memset(top.contents, 0, top.length);
            *(uint64_t *)((uint8_t *)top.contents + write.strides_offset) = strides.gpuAddress;
            if (!fold_run(&write, title, view, heap, samplers, top, strides, nil)) { pos += snprintf(line + pos, sizeof line - pos, " +%u:FAILED", offsets[oi]); continue; }
            uint32_t channels = f->bpe / 4, ok = 0, stray = 0;
            const float data[4] = {0, 0.5f, 2.0f, 4.0f};
            for (uint32_t i = 0; i < N; i++) {
                BOOL right = YES;
                for (uint32_t c = 0; c < channels; c++) {
                    uint32_t want = c == 0 ? fbits((float)i) : fbits(data[c]);
                    right &= ((uint32_t *)(mem + start + i * f->bpe))[c] == want;
                }
                ok += right;
            }
            // Nothing before the title's view and nothing after it was written.
            for (uint32_t b = 0; b < start - base; b++) stray += mem[base + b] != 0xEE;
            for (uint32_t b = 0; b < 8 * f->bpe; b++) stray += mem[start + N * f->bpe + b] != 0xEE;
            pos += snprintf(line + pos, sizeof line - pos, " g%u:%u/%u", gap, ok, stray);
            wrong_total += (ok != N) + (stray != 0);
        }
        printf("%s\n", line);
    }
    printf("   (g<gap>:<elements right>/<stray bytes written outside the view>, of %u elements)\n", N);
    printf("   typed-gap results: %s\n", wrong_total == 0 ? "ALL RIGHT: reads, size and stores through folded views are the title's" : "WRONG RESULTS above");
    msc.root_signature_destroy(read.root);
    msc.root_signature_destroy(write.root);
}

// ---------------------------------------------------------------- mesh
// `groups` mesh threadgroups of `threads` threads of `pso` into `rt` (16 x 16, cleared to 9),
// read back into `px` (RGBA32Float).
static BOOL mesh_draw(id<MTLRenderPipelineState> pso, id<MTLTexture> rt, uint32_t groups, uint32_t threads, float px[16 * 16 * 4]) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    uint64_t top[4] = {0, 0, 0, 0};
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:pso];
    [re setMeshBytes:top length:sizeof top atIndex:2];
    [re setFragmentBytes:top length:sizeof top atIndex:2];
    [re drawMeshThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(threads, 1, 1)];
    [re endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return NO;
    [rt getBytes:px bytesPerRow:16 * 16 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
    return YES;
}

// A mesh stage and a pixel stage from DXC's DXIL, as the Mac host runs a native mesh draw whose
// size the title left at 0: the threadgroup size is what the converter's reflection says.
static void probe_mesh(const char *dxil_dir) {
    printf("\n== mesh: a DXC mesh stage (numthreads 64) and pixel stage through the converter, drawn with the reflected size (probe 7)\n");
    NSData *ms_dxil = read_file(dxil_dir, "ms_tri.dxil"), *ps_dxil = read_file(dxil_dir, "ps_color.dxil");
    // The root signature flags the game converts graphics stages with are 0xc01 (the host root
    // signature's: input layout allowed and both heaps directly indexed); 0xc00 is compute's.
    const uint32_t flag_sets[] = {HEAP_DIRECT | 1, HEAP_DIRECT};
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    float *px = malloc(16 * 16 * 16);
    const float cyan[4] = {0, 1, 1, 1}, clear[4] = {9, 9, 9, 9};
    for (size_t k = 0; k < sizeof flag_sets / sizeof *flag_sets; k++) {
        printf("   root signature flags %#x:\n", flag_sets[k]);
        P root = make_root(NULL, 0, NULL, 0, flag_sets[k]);
        if (!root) continue;
        NSData *ms = convert(ms_dxil, STAGE_MESH, root, NO, NULL, NULL);
        BOOL known = reflected.known;
        uint32_t threads[3] = {reflected.threads[0], reflected.threads[1], reflected.threads[2]};
        printf("      mesh stage: %s; reflection: %s numthreads (%u, %u, %u), at most %u vertices and %u primitives, payload %u bytes\n",
               ms ? "converted" : "refused", known ? "has" : "NONE:", threads[0], threads[1], threads[2], reflected.max_vertices, reflected.max_primitives, reflected.payload);
        NSData *ps = convert(ps_dxil, STAGE_FRAGMENT, root, NO, NULL, NULL);
        printf("      pixel stage: %s\n", ps ? "converted" : "refused");
        msc.root_signature_destroy(root);
        if (!ms || !ps || !known) continue;
        printf("      reflected numthreads %s the HLSL's 64\n", threads[0] == 64 && threads[1] == 1 && threads[2] == 1 ? "matches" : "DIFFERS FROM");
        MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
        d.meshFunction = function(ms);
        d.fragmentFunction = function(ps);
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        NSError *e = nil;
        id<MTLRenderPipelineState> pso = d.meshFunction && d.fragmentFunction ? [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e] : nil;
        if (!pso) { printf("      mesh pipeline: %s\n", e ? e.localizedDescription.UTF8String : "no function"); continue; }
        printf("      mesh pipeline made (maxTotalThreadsPerMeshThreadgroup %lu)\n", (unsigned long)d.maxTotalThreadsPerMeshThreadgroup);
        // (3, 12) lies in the lower left half (group 0's triangle), (12, 3) in the upper right (group 1's).
        const struct { uint32_t groups, threads; const char *what; } draws[] = {
            {1, threads[0], "1 group, reflected size"},
            {2, threads[0], "2 groups, reflected size"},
            {2, 32, "2 groups, 32 threads (control: below the shader's 64)"},
            {2, 128, "2 groups, 128 threads (control: above the shader's 64)"},
        };
        for (size_t i = 0; i < sizeof draws / sizeof *draws; i++) {
            if (!mesh_draw(pso, rt, draws[i].groups, draws[i].threads, px)) { printf("      %-55s command buffer FAILED\n", draws[i].what); continue; }
            const float *ll = px + (12 * 16 + 3) * 4, *ur = px + (3 * 16 + 12) * 4;
            BOOL ll_cyan = !memcmp(ll, cyan, 16), ur_cyan = !memcmp(ur, cyan, 16), ur_clear = !memcmp(ur, clear, 16);
            BOOL right = draws[i].groups == 1 ? ll_cyan && ur_clear : ll_cyan && ur_cyan;
            printf("      %-55s lower left %s, upper right %s -> %s\n", draws[i].what, ll_cyan ? "cyan" : "not cyan", ur_cyan ? "cyan" : ur_clear ? "clear" : "not cyan", right ? "as the shader draws it" : "DIFFERENT");
        }
    }
    free(px);
}

// ---------------------------------------------------------------- stages
static void probe_stages(const char *dxil_dir) {
    printf("\n== stages: root constants at b0 space0 for vertex and for pixel; static samplers (probe 6)\n");
    RootParameter1 rp[2] = {
        {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_VERTEX, 0},
        {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_PIXEL, 0},
    };
    P root = make_root(rp, 2, NULL, 0, HEAP_DIRECT);
    if (!root) return;
    printf("   root signature with b0 space0 twice (vertex, pixel): accepted\n");
    print_root_locations(root);
    ResourceLocation *vl = NULL, *pl = NULL;
    size_t nv = 0, np = 0;
    NSData *vs = convert(read_file(dxil_dir, "vs_b0.dxil"), STAGE_VERTEX, root, NO, &vl, &nv);
    NSData *ps = convert(read_file(dxil_dir, "ps_b0.dxil"), STAGE_FRAGMENT, root, NO, &pl, &np);
    for (size_t i = 0; i < nv; i++) printf("      vertex stage reflection lists: type %u space %u slot %u at top-level offset %u\n", vl[i].type, vl[i].space, vl[i].slot, vl[i].top_level_offset);
    for (size_t i = 0; i < np; i++) printf("      pixel stage reflection lists:  type %u space %u slot %u at top-level offset %u\n", pl[i].type, pl[i].space, pl[i].slot, pl[i].top_level_offset);
    if (vs && ps) {
        id<MTLFunction> vf = function(vs), pf = function(ps);
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vf;
        d.fragmentFunction = pf;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        NSError *e = nil;
        id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
        if (!rps) printf("   render pipeline: %s\n", e.localizedDescription.UTF8String);
        else {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
            // Top-level argument buffer: each parameter at the offset the root signature gave.
            float tl[16] = {0};
            size_t n = msc.root_resource_count(root);
            ResourceLocation *l = calloc(n, sizeof *l);
            msc.root_resource_locations(root, l);
            uint32_t off_v = n > 0 ? l[0].top_level_offset : 0, off_p = n > 1 ? l[1].top_level_offset : 16;
            free(l);
            float vv[4] = {0.25f, 0, 0, 0}, pv[4] = {0, 0.5f, 0, 1};
            memcpy((uint8_t *)tl + off_v, vv, 16);
            memcpy((uint8_t *)tl + off_p, pv, 16);
            uint32_t draw_args[16] = {3, 1, 0, 0};  // IRRuntimeDrawArgument: count, instances, first vertex, first instance
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:rps];
            [re setVertexBytes:tl length:sizeof tl atIndex:2];
            [re setFragmentBytes:tl length:sizeof tl atIndex:2];
            [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
            [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            float px[4];
            [rt getBytes:px bytesPerRow:16 * 4 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
            printf("   draw: vertex b0 = (0.25,0,0,0) at offset %u, pixel b0 = (0,0.5,0,1) at offset %u -> pixel (%.2f, %.2f, %.2f, %.2f), expected (0.25, 0.50, 0.00, 1.00)%s\n",
                   off_v, off_p, px[0], px[1], px[2], px[3], cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
        }
    }
    msc.root_signature_destroy(root);

    // Static samplers.
    uint32_t sampler[13] = {0x15 /* MIN_MAG_MIP_LINEAR */, 3, 3, 3 /* CLAMP */, 0, 1, 8 /* ALWAYS */, 0, 0, 0x7f7fffff /* FLT_MAX */, 0, 0, VIS_PIXEL};
    P root2 = make_root(NULL, 0, &sampler, 1, HEAP_DIRECT);
    if (root2) {
        printf("   root signature with a static sampler s0 space0 (pixel): accepted\n");
        print_root_locations(root2);
        ResourceLocation *sl = NULL;
        size_t ns = 0;
        NSData *sp = convert(read_file(dxil_dir, "ps_static_sampler.dxil"), STAGE_FRAGMENT, root2, getenv("SHOW_REFLECTION") != NULL, &sl, &ns);
        printf("   pixel stage with the static sampler: %s, %zu resource locations in its reflection\n", sp ? "converted" : "refused", ns);
        for (size_t i = 0; i < ns; i++) printf("      type %u space %u slot %u top-level offset %u\n", sl[i].type, sl[i].space, sl[i].slot, sl[i].top_level_offset);
        // Draw with it: a 2x2 texture whose red channel is 0 on the left and 1 on the
        // right, sampled at u = 0.375. Linear filtering (the static sampler) gives
        // 0.25, point filtering 0. The top-level argument buffer's one entry is a
        // pointer to a one-entry table holding the sampler.
        NSData *vs = convert(read_file(dxil_dir, "vs_uv.dxil"), STAGE_VERTEX, root2, NO, NULL, NULL);
        if (sp && vs) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = function(vs);
            d.fragmentFunction = function(sp);
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
            NSError *e = nil;
            id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:2 height:2 mipmapped:NO];
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
            float texels[16] = {0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1};
            [tex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:32];
            td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.supportArgumentBuffers = YES;
            id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
            id<MTLBuffer> heap = [dev newBufferWithLength:4 * sizeof(Entry) options:MTLResourceStorageModeShared];
            ((Entry *)heap.contents)[0] = (Entry){0, tex.gpuResourceID._impl, 0};
            const char *variants[] = {"sampler id in gpuVA", "sampler id in textureViewID", "no table (pointer 0)"};
            for (int v = 0; v < 3; v++) {
                id<MTLBuffer> table = [dev newBufferWithLength:sizeof(Entry) options:MTLResourceStorageModeShared];
                Entry *t = table.contents;
                *t = v == 0 ? (Entry){smp.gpuResourceID._impl, 0, 0} : (Entry){0, smp.gpuResourceID._impl, 0};
                uint64_t tl[2] = {v == 2 ? 0 : table.gpuAddress, 0};
                uint32_t draw_args[16] = {3, 1, 0, 0};
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = rt;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                [re setRenderPipelineState:rps];
                [re setFragmentBuffer:heap offset:0 atIndex:0];
                [re setFragmentBytes:tl length:sizeof tl atIndex:2];
                [re setVertexBytes:tl length:sizeof tl atIndex:2];
                [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
                [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
                [re useResource:tex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [re useResource:table usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [re endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                float px[4];
                [rt getBytes:px bytesPerRow:64 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
                printf("   draw with the static sampler, %s: red %.3f (linear 0.250, point 0.000)%s\n", variants[v], px[0],
                       cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
            }
        }
        msc.root_signature_destroy(root2);
    }
}

// Static sampler order: which table entry each register reads, when the root
// signature declares its static samplers out of register order and one is
// unused. Entry i gets a linear sampler and the others point samplers; the
// channel that reads 0.25 is the register that entry belongs to.
static void probe_sampler_order(const char *dxil_dir) {
    printf("\n== static sampler order: three static samplers declared s3, s5 (unused), s0; red reads s3, green s0\n");
    uint32_t smp[3][13] = {
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 3, 0, VIS_PIXEL},
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 5, 0, VIS_PIXEL},
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 0, 0, VIS_PIXEL},
    };
    P root = make_root(NULL, 0, smp, 3, HEAP_DIRECT);
    if (!root) { printf("   root signature refused\n"); return; }
    print_root_locations(root);
    ResourceLocation *sl = NULL;
    size_t ns = 0;
    NSData *sp = convert(read_file(dxil_dir, "ps_two_samplers.dxil"), STAGE_FRAGMENT, root, getenv("SHOW_REFLECTION") != NULL, &sl, &ns);
    NSData *vs = convert(read_file(dxil_dir, "vs_uv.dxil"), STAGE_VERTEX, root, NO, NULL, NULL);
    printf("   pixel stage: %s, %zu resource locations\n", sp ? "converted" : "refused", ns);
    for (size_t i = 0; i < ns; i++) printf("      type %u space %u slot %u top-level offset %u\n", sl[i].type, sl[i].space, sl[i].slot, sl[i].top_level_offset);
    if (!sp || !vs) { msc.root_signature_destroy(root); return; }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(vs);
    d.fragmentFunction = function(sp);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    NSError *e = nil;
    id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!rps) { printf("   render pipeline: %s\n", e.localizedDescription.UTF8String); msc.root_signature_destroy(root); return; }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:2 height:2 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    float texels[16] = {0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:32];
    td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    id<MTLSamplerState> states[2];
    for (int k = 0; k < 2; k++) {
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = k ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers = YES;
        states[k] = [dev newSamplerStateWithDescriptor:sd];
    }
    id<MTLBuffer> heap = [dev newBufferWithLength:4 * sizeof(Entry) options:MTLResourceStorageModeShared];
    ((Entry *)heap.contents)[0] = (Entry){0, tex.gpuResourceID._impl, 0};
    for (int lin = 0; lin < 3; lin++) {
        id<MTLBuffer> table = [dev newBufferWithLength:3 * sizeof(Entry) options:MTLResourceStorageModeShared];
        Entry *t = table.contents;
        for (int i = 0; i < 3; i++) t[i] = (Entry){states[i == lin].gpuResourceID._impl, 0, 0};
        uint64_t tl[2] = {table.gpuAddress, 0};
        uint32_t draw_args[16] = {3, 1, 0, 0};
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:rps];
        [re setFragmentBuffer:heap offset:0 atIndex:0];
        [re setFragmentBytes:tl length:sizeof tl atIndex:2];
        [re setVertexBytes:tl length:sizeof tl atIndex:2];
        [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
        [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
        [re useResource:tex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [re useResource:table usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        float px[4];
        [rt getBytes:px bytesPerRow:64 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
        printf("   linear sampler in table entry %d: s3 (red) %.3f, s0 (green) %.3f%s\n", lin, px[0], px[1],
               cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
    }
    msc.root_signature_destroy(root);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        load_msc();
        const char *dir = getenv("DXIL_DIR") ? getenv("DXIL_DIR") : ".";
        printf("msc_probes on %s, converter %s\n", dev.name.UTF8String, getenv("MSC_LIB") ? getenv("MSC_LIB") : "libmetalirconverter.dylib");
        BOOL all = argc < 2;
        for (int i = all ? 0 : 1; i < (all ? 1 : argc); i++) {
            if (all || !strcmp(argv[i], "typed")) probe_typed(dir);
            if (all || !strcmp(argv[i], "fold")) probe_fold(dir);
            if (all || !strcmp(argv[i], "mesh")) probe_mesh(dir);
            if (all || !strcmp(argv[i], "stages")) probe_stages(dir);
            if (all || !strcmp(argv[i], "samplers")) probe_sampler_order(dir);
        }
    }
    return 0;
}
