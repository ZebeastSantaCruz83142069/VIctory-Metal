#!/bin/sh
# Prints the frame generator's shared declarations: the contract between its
# parts (tools/macos/framegen/emit.sh). Every part and the bridge are one
# translation unit, so each part prefixes its file-scope names: fg_ (api,
# core), fgp_ (pace), fgf_ (flow), fgs_ (synth), fgx_ (MetalFX).
cat <<'OBJC'
// Frame generation for the Metal bridge's present (VICTORY_METAL_FRAMEGEN,
// default off). The game plane's last two frames give motion on the GPU
// (FGFlow); generated frames (FGSynth, or FGMetalFX) are shown between them
// (interpolation: about half a game frame of added latency) or after the
// newest (extrapolation: no added latency, more artifacts), so the window
// shows 2 to 4 frames per game frame. FGPace says when each is shown.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Every frame generator message starts so; the harness greps for it. The
// stats line (fg-core, VICTORY_METAL_FRAMEGEN_DEBUG >= 1, every 5 s) is:
// "victory_metal: framegen: 5s: game %.2f fps, shown %.2f fps, generated %u,
//  cuts %u, skipped %u, fg gpu %.2f ms/game frame, late %u"
#define FG_LOG(...) fprintf(stderr, "victory_metal: framegen: " __VA_ARGS__)

NS_ASSUME_NONNULL_BEGIN

typedef struct {
    int multiplier;   // VICTORY_METAL_FRAMEGEN: frames shown per game frame, 2..4; 0 = off (default; 1 is off too)
    int target_fps;   // FRAMEGEN=auto targets 30 or 40 shown fps, with x4 as the ceiling
    int extrapolate;  // VICTORY_METAL_FRAMEGEN_MODE=extrap: 1; =interp (default): 0
    int metalfx;      // VICTORY_METAL_FRAMEGEN_BACKEND=metalfx: 1 (MetalFX when supported, else ours); default 0
    int lead_ticks;   // optional compositor submission lead, in screen refreshes (1..4)
    int flow_scale;   // VICTORY_METAL_FRAMEGEN_FLOW_SCALE: the flow field's stride in pixels, 2 or 4 (default 2)
    int search;       // VICTORY_METAL_FRAMEGEN_SEARCH: coarsest level's search radius in its pixels, 1..8 (default 4)
    float cut;        // VICTORY_METAL_FRAMEGEN_CUT: mean luma change (0..1) taken as a scene cut (default 0.15)
    int debug;        // VICTORY_METAL_FRAMEGEN_DEBUG: 0 (default); 1 stats line every 5 s; 2 show the flow as
                      // colour in generated frames; 3 show generated frames only (real ones replaced by t = 0.5)
} FGSettings;

// 1 while FGGameMotion (fg-mv.sh) writes this pair's fields from the title's motion vectors: FGSynth then drops
// its search-reach fallback (block matching cannot reach far; the title's vectors can).
static _Atomic int fg_mv_fields;

static int fg_env_int(const char *name, int fallback, int lo, int hi)
{
    const char *e = getenv(name);
    if (!e || !*e) return fallback;
    int v = atoi(e);
    return v < lo ? lo : v > hi ? hi : v;
}

// The settings, read once from the environment.
static const FGSettings *fg_settings(void)
{
    static FGSettings s;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        s.multiplier = fg_env_int("VICTORY_METAL_FRAMEGEN", 0, 0, 4);
        if (s.multiplier < 2) s.multiplier = 0;
        const char *mode = getenv("VICTORY_METAL_FRAMEGEN");
        if (mode && strcmp(mode, "auto") == 0) {
            s.multiplier = 4;
            const char *target = getenv("VICTORY_METAL_FRAMEGEN_TARGET");
            s.target_fps = target && strcmp(target, "40") == 0 ? 40 : 30;
        }
        const char *m = getenv("VICTORY_METAL_FRAMEGEN_MODE");
        s.extrapolate = m && strcmp(m, "extrap") == 0;
        const char *b = getenv("VICTORY_METAL_FRAMEGEN_BACKEND");
        s.metalfx = b && strcmp(b, "metalfx") == 0;
        s.lead_ticks = fg_env_int("VICTORY_METAL_FRAMEGEN_LEAD_TICKS", 1, 1, 4);
        s.flow_scale = fg_env_int("VICTORY_METAL_FRAMEGEN_FLOW_SCALE", 2, 2, 4) >= 3 ? 4 : 2;
        s.search = fg_env_int("VICTORY_METAL_FRAMEGEN_SEARCH", 4, 1, 8);
        const char *c = getenv("VICTORY_METAL_FRAMEGEN_CUT");
        s.cut = c && *c ? (float)atof(c) : 0.15f;
        if (!(s.cut > 0.0f && s.cut <= 1.0f)) s.cut = 0.15f;
        s.debug = fg_env_int("VICTORY_METAL_FRAMEGEN_DEBUG", 0, 0, 3);
        if (s.multiplier)
            FG_LOG("on: x%d %s, backend %s, flow stride %d, search %d, cut %.3f, debug %d\n", s.multiplier,
                   s.extrapolate ? "extrapolation" : "interpolation", s.metalfx ? "metalfx" : "ours", s.flow_scale,
                   s.search, (double)s.cut, s.debug);
        if (s.target_fps) FG_LOG("auto: target %d shown fps, x4 ceiling\n", s.target_fps);
    });
    return &s;
}

// ---- FGPace (fg-pace.sh): when each frame is shown. Times are host seconds
// (CACurrentMediaTime()). Plain C, no Metal.
typedef struct {
    double refresh;     // the display's refresh period in seconds, 0 if unknown (fgp_init)
    double last_real;   // when the previous real frame arrived; 0 before the first
    double interval;    // the smoothed game frame interval in seconds; 0 until known
    double last_shown;  // the latest show time handed out
    uint64_t frames;    // real frames seen
    double priv[28];    // the part's own state (history of intervals and so on)
} FGPace;

static void fgp_init(FGPace *p, const FGSettings *s, double refresh);
// A real frame's plane arrived at `now`. Writes into when[0..n-1] the host
// time to show each of this frame's presents, in showing order, where 0 means
// at once: interpolation shows the generated frames t = 1/n .. (n-1)/n (between
// the previous real frame, t = 0, and this one, t = 1) and then this frame;
// extrapolation shows this frame and then t = 1 + 1/n .. 1 + (n-1)/n. Returns
// how many presents to make: s->multiplier normally; 1 (this frame alone, at
// once) for the first frame, after a hitch (no frame for over ~250 ms), or
// when generated frames could not be shown in time. `t[0..n-1]` gets each
// present's t (1 for the real frame).
static int fgp_frame(FGPace *p, double now, double when[4], float t[4]);

// All textures exchanged by parts are device-created with tracked hazards.
// The core snapshots the untracked title textures into tracked RGBA16Float
// history before calling any part. A discontinuity invalidates cached history.
static void fgp_presented(FGPace *p, double arrival, double target, double presented);

// ---- FGFlow (fg-flow.sh): motion between two frames.
@interface FGFlow : NSObject
- (void)reset;
// w x h: the size of the frames to compare (the game plane's size).
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s;
// Encodes the motion between `prev` and `curr` (w x h, any colour format a
// kernel reads as float4: the history copies of the game plane, gamma encoded
// SDR). When `prev` is the texture passed as `curr` the last time (the
// history ring), its pyramid may be reused. NO if nothing was encoded.
- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr;
// Fields of flowWidth x flowHeight = ceil(w / flowScale) x ceil(h / flowScale)
// texels, RG16Float, in FULL-RESOLUTION pixels, x right, y down: `forward`
// maps prev to curr (what is at prev pixel p is at p + forward[p / flowScale]
// in curr), `backward` maps curr to prev. `confidence` (R16Float, same size,
// 0..1, or nil) is low where a match failed (occlusion, disocclusion, no
// texture). Valid for every command buffer committed after the encode one
// on the same queue, until the next encode.
@property (nonatomic, readonly) NSUInteger flowWidth, flowHeight, flowScale;
@property (nonatomic, readonly, nullable) id<MTLTexture> forward, backward, confidence;
@end

// ---- FGSynth (fg-synth.sh): the generated frames.
@interface FGSynth : NSObject
- (void)reset;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s;
// Once per pair, after FGFlow's encode for the same pair, on the same queue:
// the pair's own work, including the scene-cut test, decided on the GPU (no
// CPU wait) and kept in `stats`.
- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb
                prev:(id<MTLTexture>)prev
                curr:(id<MTLTexture>)curr
                flow:(FGFlow *)flow;
// After encodePairTo, VICTORY_METAL_FRAMEGEN_DEPTH=1 only (8 Dec): curr's TAA velocity (RG16Float, texels, curr ->
// prev) and depth. Frames at 0 < t < 1 then splat curr's surfaces to time t and keep the nearest one per pixel
// (depth test), filling what curr hides from prev, instead of blending two inverted flows at an occlusion.
// NO when the switch is off or a texture is unusable: that pair keeps the flow warp.
- (BOOL)setVelocity:(nullable id<MTLTexture>)velocity depth:(nullable id<MTLTexture>)depth;
// The frame at time t (0 = prev, 1 = curr; t > 1 extrapolates past curr, up
// to 2) into `output` (w x h, MTLPixelFormatRGBA16Float, usage ShaderWrite
// and ShaderRead). On a scene cut it copies the nearer real frame (curr when
// extrapolating). Pixels that are the same in prev and curr (a HUD drawn into
// the plane, static scenery) must come out unchanged. Called once per
// generated frame (t = 1/3, 2/3 ...), after encodePair for the pair.
- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)output;
// float[8], storage shared, written by the GPU at encodePair; read it after
// the command buffer completed: [0] mean |luma change| 0..1, [1] 1 when the
// pair was taken as a scene cut, [2] mean motion in pixels, [3] share of
// pixels whose match failed, [4] whole-frame fallback. Retain this pair's
// buffer when reading it in a completion handler.
@property (nonatomic, readonly) id<MTLBuffer> stats;
@end

// ---- FGMetalFX (fg-metalfx.sh): MetalFX frame interpolation (macOS 26),
// fed with FGFlow's motion, behind VICTORY_METAL_FRAMEGEN_BACKEND=metalfx.
@interface FGMetalFX : NSObject
- (void)reset;
// YES when MTLFXFrameInterpolatorDescriptor supports the device (and macOS >= 26).
+ (BOOL)supportedOn:(id<MTLDevice>)device;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s;
// Same contract as FGSynth's. supportsT: the times it can make (MetalFX may
// only make t = 0.5); the core falls back to FGSynth for the others.
- (BOOL)supportsT:(float)t;
// Pass FGSynth.stats from encodePair for this exact pair, on the same queue.
- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb
                prev:(id<MTLTexture>)prev
                curr:(id<MTLTexture>)curr
                flow:(FGFlow *)flow
               stats:(id<MTLBuffer>)stats;
- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)output;
@end

NS_ASSUME_NONNULL_END
OBJC
