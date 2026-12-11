#!/bin/sh
# Printed after the bridge (which owns the title queue, fences and renderer).
set -e
. "$(dirname "$0")/fg-lib.sh"
echo '#ifdef FG_BRIDGE_PRESENT'
fg_msl fg_copy_source <<'MSL'
#include <metal_stdlib>
using namespace metal;
kernel void fg_copy(texture2d<half,access::read> src [[texture(0)]],
                    texture2d<half,access::write> dst [[texture(1)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (p.x < dst.get_width() && p.y < dst.get_height()) dst.write(src.read(p), p);
}
MSL
cat <<'OBJC'

// One slot owns everything a present can still sample. The title queue alone
// uses the previous history for generation, so its next write follows that
// read by normal tracked-resource ordering. Across queues, reserve the slot
// through presentation encoding and GPU completion as well.
@interface fg_slot : NSObject {
@public
    id<MTLTexture> history, overlay, output[3];
    int users;                              // protected by fg_lock
}
@end
@implementation fg_slot @end

@interface fg_context : NSObject {
@public
    NSUInteger w, h;
    fg_slot *slots[3], *previous;
    FGFlow *flow;
    FGSynth *synth;
    FGMetalFX *fx;
    FGQuality *qa;
    FGGameMotion *mv;
    CGSize drawableExtent;
    id<MTLComputePipelineState> copy;
    FGPace pace;
    double submitArrival, readyAt, readyInterval; // fg_lock
    _Atomic int ready, fault;
}
@end
@implementation fg_context @end

static _Atomic u64 fg_games, fg_shown, fg_generated, fg_cuts, fg_skipped, fg_gpu_ns, fg_late;
static _Atomic u64 fg_rejected_pairs, fg_repeats_shown, fg_unshown_real;
static void fg_missed_real(void) { atomic_fetch_add(&fg_unshown_real, 1); }
static _Atomic unsigned fg_hud_game, fg_hud_shown; // tenths of a frame per second
static _Atomic unsigned fg_warnings;
static _Atomic BOOL fg_killed;

enum { fg_warn_init, fg_warn_copy, fg_warn_full, fg_warn_pair, fg_warn_draw, fg_warn_gpu, fg_warn_fx };
static void fg_warn(unsigned kind, NSString *message)
{
    if (!(atomic_fetch_or(&fg_warnings, 1u << kind) & (1u << kind)))
        FG_LOG("%s\n", message.UTF8String);
}

@interface fg_group : NSObject {
@public
    fg_slot *slot;
    fg_context *context;
    id<MTLTexture> images[4], hud;
    int count, next, real;
    u64 serial, epoch;
    double when[4], arrival, entry, period;
    BOOL hitchOrCut, repeatsReal;
    unsigned outcomes; // one scheduling lease plus each worker-claimed item (fg_lock)
    BOOL showedReal, showedGenerated;
}
@end
@implementation fg_group @end

// Release a scheduling lease or a worker item. The last release knows
// exactly which images from this title submission reached the display.
static void fg_finish_locked(fg_group *g)
{
    if (--g->outcomes) return;
    if (!g->showedReal) fg_missed_real();
    else if (!g->showedGenerated) atomic_fetch_add(&fg_skipped, 1);
}

static pthread_mutex_t fg_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fg_wake = PTHREAD_COND_INITIALIZER;
static NSMutableArray<fg_group *> *fg_pending;
static dispatch_queue_t fg_init_queue;
static fg_context *fg_current;
static id<MTLCommandQueue> fg_display_queue;
static id<MTLSharedEvent> fg_gen_event, fg_render_event;
static u64 fg_sequence, fg_epoch, fg_latest_ready, fg_render_serial;
static int fg_in_flight;
static double fg_refresh, fg_submit_lead, fg_last_target, fg_ready_delay;

#import <AppKit/NSWindow.h>
#import <AppKit/NSView.h>
// Opt-in display observations. Dispatch AppKit reads to the main thread with
// at most one outstanding request. Never touch window ordering or the layer.
static BOOL fg_ld_enabled(void)
{
    static dispatch_once_t once;
    static BOOL enabled;
    dispatch_once(&once, ^{
        const char *v = getenv("VICTORY_METAL_FRAMEGEN_LAYER_DIAG");
        enabled = v && !strcmp(v, "1");
    });
    return enabled;
}

static _Atomic u64 fg_ld_armed, fg_ld_positive, fg_ld_zero;
static void fg_ld_window(double request)
{
    static _Atomic u64 lastSecond;
    static _Atomic BOOL pending;
    u64 second = (u64)request;
    if (atomic_load(&lastSecond) == second || atomic_exchange(&lastSecond, second) == second ||
        atomic_exchange(&pending, YES)) return;

    dispatch_async(dispatch_get_main_queue(), ^{ @autoreleasepool {
        // Follow the layer's AppKit attachment on the main thread. Wine's
        // opaque view handle can vary between driver versions.
        NSView *view = nil;
        for (CALayer *p = layer; p && !view; p = p.superlayer) {
            id delegate = p.delegate;
            if ([delegate isKindOfClass:NSClassFromString(@"NSView")]) view = delegate;
        }
        NSWindow *window = view.window;
        NSScreen *screen = window.screen;
        NSRect visible = view ? view.visibleRect : NSMakeRect(0, 0, 0, 0);
        NSRect frame = window ? window.frame : NSMakeRect(0, 0, 0, 0);
        NSNumber *screenNumber = screen.deviceDescription[@"NSScreenNumber"];
        unsigned levels = 0;
        BOOL hidden = NO;
        double opacity = 1.;
        for (CALayer *p = layer; p; p = p.superlayer) {
            levels++;
            hidden |= p.hidden;
            opacity *= p.opacity;
        }
        FG_LOG("layer window: t=%.6f request=%.6f window=%ld ordered=%d mini=%d occlusion=%lu partlyVisible=%d activeSpace=%d windowAlpha=%.3f"
               " screen=%ld maxHz=%ld frame=%.0f,%.0f,%.0f,%.0f viewHidden=%d viewVisible=%.0fx%.0f"
               " sameLayer=%d delegateIsView=%d layerDepth=%u layerHidden=%d layerOpacity=%.3f"
               " bounds=%.0fx%.0f scale=%.2f drawable=%.0fx%.0f sync=%d transaction=%d maxDrawables=%lu timeout=%d"
               " callbacksArmed=%llu positive=%llu zero=%llu\n",
               CACurrentMediaTime(), request, window ? (long)window.windowNumber : -1L,
               window.visible, window.miniaturized, (unsigned long)window.occlusionState,
               !!(window.occlusionState & NSWindowOcclusionStateVisible), window.onActiveSpace, window.alphaValue,
               screenNumber ? screenNumber.longValue : -1L, (long)screen.maximumFramesPerSecond,
               frame.origin.x, frame.origin.y, frame.size.width, frame.size.height,
               view.hiddenOrHasHiddenAncestor, visible.size.width, visible.size.height,
               view.layer == layer, (id)layer.delegate == view, levels, hidden, opacity, layer.bounds.size.width,
               layer.bounds.size.height, layer.contentsScale, layer.drawableSize.width, layer.drawableSize.height,
               layer.displaySyncEnabled, layer.presentsWithTransaction, (unsigned long)layer.maximumDrawableCount,
               layer.allowsNextDrawableTimeout, atomic_load(&fg_ld_armed), atomic_load(&fg_ld_positive), atomic_load(&fg_ld_zero));
        atomic_store(&pending, NO);
    }});
}

// Read detailed host times for two adjacent groups in every 64. For the
// ordinary/legacy queues, the group key is the PE present's frame number.
// ready is the FG publish time. atTime is zero for immediate presentation;
// scoreTarget is the independent target used by the late statistic.


static struct fg_ld_item fg_ld_begin(const char *route, u64 group, int item, BOOL real, double entry, double ready)
{
    struct fg_ld_item t = {.route=route, .group=group, .item=item, .real=real, .entry=entry, .ready=ready};
    t.sampled = group < 3 || (group & 63) < 2;
    if (t.sampled) t.acquire = CACurrentMediaTime();
    return t;
}

static void fg_ld_acquired(struct fg_ld_item *t, id<CAMetalDrawable> d)
{
    t->acquired = CACurrentMediaTime();
    t->drawable = (unsigned long)d.drawableID;
}

static void fg_ld_trace(const struct fg_ld_item *t, const char *outcome, double commit)
{
    FG_LOG("layer submit: route=%s group=%llu item=%d drawable=%lu real=%d outcome=%s entry=%.6f ready=%.6f"
           " acquire=%.6f acquired=%.6f commit=%.6f atTime=%.6f scoreTarget=%.6f\n", t->route, t->group, t->item,
           t->drawable, t->real, outcome, t->entry, t->ready, t->acquire, t->acquired, commit, t->atTime, t->scoreTarget);
}

static void fg_ld_arm(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable, struct fg_ld_item t)
{
    atomic_fetch_add(&fg_ld_armed, 1);
    // Logging callbacks capture only values. Delivery can be out of order.
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
        double at = shown.presentedTime;
        if (at > 0.) atomic_fetch_add(&fg_ld_positive, 1);
        else atomic_fetch_add(&fg_ld_zero, 1);
        if (t.sampled)
            FG_LOG("layer presented: route=%s group=%llu item=%d drawable=%lu presented=%.6f callback=%.6f\n",
                   t.route, t.group, t.item, t.drawable, at, CACurrentMediaTime());
    }];
    if (t.sampled) [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        FG_LOG("layer gpu: route=%s group=%llu item=%d drawable=%lu start=%.6f end=%.6f callback=%.6f status=%ld\n",
               t.route, t.group, t.item, t.drawable, done.GPUStartTime, done.GPUEndTime,
               CACurrentMediaTime(), (long)done.status);
    }];
}

static BOOL fg_measure_off(void)
{
    static dispatch_once_t once;
    static BOOL on;
    dispatch_once(&once, ^{ const char *v = getenv("VICTORY_METAL_FRAMEGEN_MEASURE_OFF"); on = v && !strcmp(v, "1"); });
    return on;
}

// Callback order across queues need not match display order. Swap the fixed
// sample windows under a short lock, then sort by hardware time on the single
// title-present thread. entry is set only for drawables showing a real image.
struct fg_sample { double at, plan, entry; BOOL hitchOrCut; };
enum { fg_time_cap = 2048 };
static os_unfair_lock fg_time_lock = OS_UNFAIR_LOCK_INIT;
static struct fg_sample fg_samples[2][fg_time_cap], fg_last_sample;
static unsigned fg_time_bank, fg_time_n, fg_time_lost, fg_time_dropped;
static double fg_last_entry;
static BOOL fg_entry_hitch;

static void fg_record_display(double at, double plan, double entry, BOOL hitchOrCut)
{
    if (at > 0.) atomic_fetch_add(&fg_shown, 1);
    const FGSettings *s = fg_settings();
    if (s->multiplier < 2 ? !fg_measure_off() : !s->debug) return;
    os_unfair_lock_lock(&fg_time_lock);
    if (!at) fg_time_dropped++;
    else if (fg_time_n < fg_time_cap)
        fg_samples[fg_time_bank][fg_time_n++] = (struct fg_sample){ at, plan, entry, hitchOrCut };
    else fg_time_lost++;
    os_unfair_lock_unlock(&fg_time_lock);
}

static int fg_compare_number(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static int fg_compare_sample(const void *left, const void *right)
{
    const struct fg_sample *a = left, *b = right;
    return (a->at > b->at) - (a->at < b->at);
}

struct fg_window {
    unsigned count, over50, steadyOver50, dropped, buckets, planOK, plans, reals, lost, stale;
    u64 steadyBuckets;
    unsigned steadyLong;
    double p50, p95, p99, max, delay50, delay95;
};

static double fg_percentile(const double *sorted, unsigned n, unsigned percentile)
{
    return n ? sorted[(percentile * n - 1) / 100] : 0.;
}

static struct fg_window fg_measure_window(void)
{
    struct fg_window w = {0};
    // Only fg_report accesses the detached bank, these arrays, and the last
    // sample. No allocation or sorting takes place on a drawable callback.
    static double gaps[fg_time_cap], delays[fg_time_cap];
    os_unfair_lock_lock(&fg_time_lock);
    struct fg_sample *samples = fg_samples[fg_time_bank];
    unsigned count = fg_time_n;
    w.lost = fg_time_lost;
    w.dropped = fg_time_dropped;
    fg_time_bank ^= 1;
    fg_time_n = fg_time_lost = fg_time_dropped = 0;
    os_unfair_lock_unlock(&fg_time_lock);
    qsort(samples, count, sizeof(*samples), fg_compare_sample);
    double refresh = fg_layer_refresh > 0. ? fg_layer_refresh : 1. / 120.;
    for (unsigned i = 0; i < count; i++) {
        struct fg_sample cur = samples[i], prev = fg_last_sample;
        if (cur.entry > 0. && cur.at >= cur.entry)
            delays[w.reals++] = 1000. * (cur.at - cur.entry);
        if (cur.at <= prev.at) { w.stale++; continue; }
        if (prev.at > 0.) {
            double gap = cur.at - prev.at;
            gaps[w.count++] = gap * 1000.;
            BOOL steady = !prev.hitchOrCut && !cur.hitchOrCut;
            if (steady) {
                long ticks = lround(gap / refresh);
                if (ticks < 64) w.steadyBuckets |= UINT64_C(1) << ticks;
                else w.steadyLong++;
            }
            if (gap > 0.050) { w.over50++; if (steady) w.steadyOver50++; }
            if (steady && cur.plan > 0. && prev.plan > 0.) {
                w.plans++;
                double plannedGap = cur.plan - prev.plan;
                if (plannedGap > 0. && fabs(gap - plannedGap) <= refresh + 1e-6) w.planOK++;
            }
        }
        fg_last_sample = cur;
    }
    if (w.lost) fg_last_sample = (struct fg_sample){0};
    qsort(gaps, w.count, sizeof(double), fg_compare_number);
    qsort(delays, w.reals, sizeof(double), fg_compare_number);
    long previousBucket = -1;
    for (unsigned i = 0; i < w.count; i++) {
        long ticks = lround(gaps[i] / (refresh * 1000.));
        if (ticks != previousBucket) { w.buckets++; previousBucket = ticks; }
    }
    w.p50 = fg_percentile(gaps, w.count, 50);
    w.p95 = fg_percentile(gaps, w.count, 95);
    w.p99 = fg_percentile(gaps, w.count, 99);
    w.max = fg_percentile(gaps, w.count, 100);
    w.delay50 = fg_percentile(delays, w.reals, 50);
    w.delay95 = fg_percentile(delays, w.reals, 95);
    return w;
}

static void fg_report(double entry)
{
    static double last, hud_last;
    static u64 base[10], hg, hs;
    fg_entry_hitch = fg_last_entry > 0. && entry - fg_last_entry > 0.25;
    fg_last_entry = entry;
    u64 games = atomic_fetch_add(&fg_games, 1) + 1;
    u64 shown = atomic_load(&fg_shown);
    if (!last) last = hud_last = entry;
    if (entry - hud_last >= 0.5) {
        atomic_store(&fg_hud_game, (unsigned)lround(10 * (games - hg) / (entry - hud_last)));
        atomic_store(&fg_hud_shown, (unsigned)lround(10 * (shown - hs) / (entry - hud_last)));
        hud_last = entry; hg = games; hs = shown;
    }
    BOOL off = fg_settings()->multiplier < 2;
    if ((off ? !fg_measure_off() : !fg_settings()->debug) || entry - last < 5) return;
    u64 v[] = {games, shown, atomic_load(&fg_generated), atomic_load(&fg_cuts),
               atomic_load(&fg_skipped), atomic_load(&fg_gpu_ns), atomic_load(&fg_late),
               atomic_load(&fg_rejected_pairs), atomic_load(&fg_repeats_shown), atomic_load(&fg_unshown_real)};
    u64 d[10];
    for (int i = 0; i < 10; i++) { d[i] = v[i] - base[i]; base[i] = v[i]; }
    struct fg_window w = fg_measure_window();
    FG_LOG("%s5s: game %.2f fps, shown %.2f fps, generated %u, cuts %u, skipped %u, fg gpu %.2f ms/game frame, late %u"
           ", intervals %u, p50 %.2f ms, p95 %.2f ms, p99 %.2f ms, max %.2f ms, over50 %u, steady over50 %u"
           ", dropped %u, buckets %u, plan %u/%u, real delay %u p50 %.2f ms p95 %.2f ms, overflow %u, stale %u, rejected pairs %llu, repeats shown %llu"
           ", displays %llu, steady buckets %llx, steady long %u, unshown real %llu\n",
           off ? "off " : "", d[0] / (entry - last), d[1] / (entry - last), (unsigned)d[2], (unsigned)d[3], (unsigned)d[4],
           d[0] ? d[5] / (1e6 * d[0]) : 0., (unsigned)d[6], w.count, w.p50, w.p95, w.p99, w.max, w.over50,
           w.steadyOver50, w.dropped, w.buckets, w.planOK, w.plans, w.reals, w.delay50, w.delay95, w.lost, w.stale, d[7], d[8], d[1], w.steadyBuckets, w.steadyLong, d[9]);
    last = entry;
}

static void fg_off_frame(double entry) { fg_report(entry); }

static void fg_off_drawable(id<CAMetalDrawable> drawable, double entry)
{
    BOOL hitch = fg_entry_hitch;
    [drawable addPresentedHandler:^(id<MTLDrawable> d) {
        // Ordinary present has no timed-display plan or scene-cut detector.
        fg_record_display(d.presentedTime, 0., entry, hitch);
        if (!d.presentedTime) fg_missed_real();
    }];
}

static void fg_drop_pending_locked(void)
{
    fg_epoch++;
    for (fg_group *g in fg_pending) {
        g->slot->users--;
        fg_finish_locked(g);
    }
    [fg_pending removeAllObjects];
    pthread_cond_signal(&fg_wake);
}

// VICTORY_METAL_FRAMEGEN_RECOVER=1 (8 Dec, off by default): an error macOS gives every submission of the process for a
// while after a fault elsewhere (code 4, "Ignored (for causing prior/excessive GPU errors)", e.g. after the title's own
// "render 1024x576" page faults) pauses frame generation for 2 s and then starts it again on a new context, instead of
// turning it off for the run. Any other error, or a ninth pause, still turns it off.
static _Atomic u64 fg_paused_until;
static _Atomic unsigned fg_pauses;
static _Atomic BOOL fg_recover_context;
static BOOL fg_recover_on(void)
{
    static int on = -1;
    if (on < 0) on = fg_env_int("VICTORY_METAL_FRAMEGEN_RECOVER", 0, 0, 1);
    return on == 1;
}

static void fg_account_gpu(id<MTLCommandBuffer> cb)
{
    if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0)
        atomic_fetch_add(&fg_gpu_ns, (u64)(1e9 * (cb.GPUEndTime - cb.GPUStartTime)));
    if (cb.status == MTLCommandBufferStatusError) {
        if (error_word) atomic_fetch_add(error_word, 1);
        // 4: MTLCommandBufferErrorAccessRevoked, refused for the process's earlier errors, not for this work.
        if (cb.error.code == 4 && fg_recover_on() && !atomic_load(&fg_killed) && atomic_load(&fg_pauses) < 8) {
            u64 now = now_ns();
            if (atomic_exchange(&fg_paused_until, now + 2000000000ull) < now) {
                unsigned n = atomic_fetch_add(&fg_pauses, 1) + 1;
                atomic_store(&fg_recover_context, YES);
                pthread_mutex_lock(&fg_lock);
                fg_drop_pending_locked();
                pthread_mutex_unlock(&fg_lock);
                FG_LOG("paused for 2 s after a GPU error in %s that came from the process's earlier errors (%s); pause %u of 8\n",
                       cb.label.UTF8String ?: "FG", cb.error.localizedDescription.UTF8String ?: "unknown", n);
            }
            return;
        }
        if (!atomic_exchange(&fg_killed, YES)) {
            pthread_mutex_lock(&fg_lock);
            fg_drop_pending_locked();
            pthread_mutex_unlock(&fg_lock);
            FG_LOG("disabled for this run after GPU error in %s: %s\n", cb.label.UTF8String ?: "FG",
                   cb.error.localizedDescription.UTF8String ?: "unknown");
        }
    }
}

static id<MTLTexture> fg_texture(NSUInteger w, NSUInteger h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeTracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device newTextureWithDescriptor:d];
}

static void fg_prepare(fg_context *c)
{
    if (atomic_load(&fg_killed)) return;
    const FGSettings *s = fg_settings();
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:fg_copy_source options:nil error:&e];
    id<MTLFunction> f = [lib newFunctionWithName:@"fg_copy"];
    c->copy = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
    c->flow = [[FGFlow alloc] initWithDevice:device width:c->w height:c->h settings:s];
    c->synth = [[FGSynth alloc] initWithDevice:device width:c->w height:c->h settings:s];
    if (!c->copy || !c->flow || !c->synth) {
        fg_warn(fg_warn_init, e.localizedDescription ?: @"could not initialize frame generation; using ordinary present");
        atomic_store(&c->fault, 1);
        return;
    }
    if (fgm_mode() != FGMOff) {
        c->mv = [[FGGameMotion alloc] initWithDevice:device width:c->w height:c->h];
        if (!c->mv) fg_warn(fg_warn_init, @"could not set up the title's motion vectors");
    }
    if (fg_env_int("VICTORY_METAL_FRAMEGEN_QA", 0, 0, 1))
        c->qa = [[FGQuality alloc] initWithDevice:device width:c->w height:c->h settings:s];
    if (s->metalfx) {
        if ([FGMetalFX supportedOn:device])
            c->fx = [[FGMetalFX alloc] initWithDevice:device width:c->w height:c->h settings:s];
        if (!c->fx) fg_warn(fg_warn_fx, @"MetalFX unavailable; using optical-flow synthesis");
        else FG_LOG("MetalFX ready at %lux%lu\n", (unsigned long)c->w, (unsigned long)c->h);
    }
    for (int i = 0; i < 3; i++) {
        c->slots[i] = [fg_slot new];
        c->slots[i]->history = fg_texture(c->w, c->h);
        if (!c->slots[i]->history) {
            fg_warn(fg_warn_init, @"unable to allocate history; using ordinary present");
            atomic_store(&c->fault, 1);
            return;
        }
    }
    atomic_store(&c->ready, 1);
}

static void fg_draw(id<MTLRenderCommandEncoder> enc, id<MTLTexture> picture, id<MTLTexture> overlay,
                    id<MTLTexture> target)
{
    [enc setRenderPipelineState:present_pipeline];
    [enc setFragmentTexture:picture atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (overlay && overlay_pipeline) {
        [enc setRenderPipelineState:overlay_pipeline];
        [enc setFragmentTexture:overlay atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (fps_overlay_enabled() && fps_hud_pipeline) {
        struct fps_hud_uniform hud;
        char buf[32];
        double game = atomic_load(&fg_hud_game) / 10.;
        int sep = snprintf(buf, sizeof(buf), "%.1f", game);
        snprintf(buf + sep, sizeof(buf) - sep, "/%.1f FPS", atomic_load(&fg_hud_shown) / 10.);
        format_fps_hud(&hud, target.width, target.height, buf, sep, game);
        [enc setRenderPipelineState:fps_hud_pipeline];
        [enc setVertexBytes:&hud length:sizeof(hud) atIndex:0];
        [enc setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
}

// The worker has borrowed a slot until its render CB finishes. nextDrawable
// and every wait for the display happen here, outside both bridge locks.
static void fg_display(fg_group *g, int i)
{
    struct fg_ld_item trace = {0};
    BOOL layerDiag = fg_ld_enabled();
    if (layerDiag) trace = fg_ld_begin("paced", g->serial, i, g->images[i] == g->slot->history, g->entry, g->arrival);
    id<CAMetalDrawable> d = [layer nextDrawable];
    if (trace.sampled) fg_ld_acquired(&trace, d);
    id<MTLCommandBuffer> cb = d ? [fg_display_queue commandBuffer] : nil;
    if (cb) [cb encodeWaitForEvent:fg_gen_event value:g->serial];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = d.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (enc) {
        fg_draw(enc, g->images[i], g->hud, d.texture);
        [enc endEncoding];
    }

    pthread_mutex_lock(&fg_lock);
    BOOL oldest = g->serial < fg_latest_ready;
    if (!enc || atomic_load(&fg_killed) || g->epoch != fg_epoch || (oldest && i != g->real)) {
        g->slot->users--;
        fg_finish_locked(g);
        pthread_mutex_unlock(&fg_lock);
        if (trace.sampled) fg_ld_trace(&trace, !d ? "no-drawable" : !enc ? "no-encoder" : "cancelled", 0.);
        if (!enc) fg_warn(fg_warn_draw, @"could not acquire a drawable or its render encoder");
        return;
    }
    double now = CACurrentMediaTime();
    double origin = oldest ? now : g->arrival;
    double target = g->when[i];
    if (g->period > 0.) {
        if (oldest) target = fmin(target, fgp_grid_ceil(now + fg_refresh, g->period));
        target = fgp_grid_ceil(fmax(target, fg_last_target + fg_refresh), g->period);
    } else {
        if (oldest) target = 0.;
        if (fg_last_target > now) target = fmax(target, fg_last_target + fg_refresh);
    }
    fg_last_target = fmax(target, now);
    double requested = target > 0. ? target : origin + fg_refresh;
    BOOL real = g->images[i] == g->slot->history;
    // The single display worker will commit this reservation even if a new
    // group supersedes it. A legacy fallback waits for its rendered serial.
    u64 rendered = ++fg_render_serial;
    fg_in_flight++;
    pthread_mutex_unlock(&fg_lock);
    __block BOOL accounted = NO;
    [d addPresentedHandler:^(id<MTLDrawable> result) {
        double at = result.presentedTime;
        pthread_mutex_lock(&fg_lock);
        fg_record_display(at, requested, real ? g->entry : 0., g->hitchOrCut);
        if (!accounted) {
            if (at > 0.) {
                if (real) g->showedReal = YES;
                else {
                    g->showedGenerated = YES;
                    if (g->repeatsReal) atomic_fetch_add(&fg_repeats_shown, 1);
                }
                if (g->epoch == fg_epoch) fgp_presented(&g->context->pace, origin, target, at);
            }
            if (at > requested + fg_refresh + 1e-6)
                atomic_fetch_add(&fg_late, 1);
            accounted = YES;
            fg_finish_locked(g);
            fg_in_flight--;
            pthread_cond_signal(&fg_wake);
        }
        pthread_mutex_unlock(&fg_lock);
    }];
    [cb encodeSignalEvent:fg_render_event value:rendered];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        fg_account_gpu(done);
        if (done.status == MTLCommandBufferStatusError && fg_render_event.signaledValue < rendered)
            fg_render_event.signaledValue = rendered;
        pthread_mutex_lock(&fg_lock);
        g->slot->users--;
        if (done.status == MTLCommandBufferStatusError) {
            atomic_store(&g->context->fault, 1);
            if (!accounted) { accounted = YES; fg_in_flight--; fg_finish_locked(g); }
        }
        pthread_cond_signal(&fg_wake);
        pthread_mutex_unlock(&fg_lock);
    }];
    if (layerDiag) {
        trace.atTime = target > now ? target : 0.;
        trace.scoreTarget = requested;
        fg_ld_arm(cb, d, trace);
    }
    if (target > now) [cb presentDrawable:d atTime:target]; else [cb presentDrawable:d];
    double commit = trace.sampled ? CACurrentMediaTime() : 0.;
    [cb commit];
    if (trace.sampled) fg_ld_trace(&trace, "submitted", commit);
}

static void *fg_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("victory.framegen.present");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    for (;;) @autoreleasepool {
        pthread_mutex_lock(&fg_lock);
        while (!fg_pending.count || fg_in_flight >= 2) pthread_cond_wait(&fg_wake, &fg_lock);
        fg_group *g = fg_pending.firstObject;
        int i = g->next;
        if (g->period > 0.) {
            // A superseded real frame can already own this tick. Keep every
            // subsequent target on the same cadence after its actual commit.
            g->when[i] = fgp_grid_ceil(fmax(g->when[i], fg_last_target + fg_refresh), g->period);
        }
        double delay = g->when[i] - fg_submit_lead - CACurrentMediaTime();
        if (delay > 0.) {
            // Recheck once per refresh so a new group's forced real present
            // preempts the old sleep. At steady state only the final short
            // sleep reaches this loop between frames.
            uint64_t ticks = (uint64_t)(fmin(delay, fg_refresh) * 1e9 * tb.denom / tb.numer);
            pthread_mutex_unlock(&fg_lock);
            mach_wait_until(mach_absolute_time() + ticks);
            continue;
        }
        g->slot->users++;
        g->outcomes++;
        if (++g->next == g->count) {
            [fg_pending removeObjectAtIndex:0];
            g->slot->users--; // exchange the pending lease for the render lease
            fg_finish_locked(g);
        }
        pthread_mutex_unlock(&fg_lock);
        fg_display(g, i);
    }
    return NULL;
}

static BOOL fg_start(void)
{
    static dispatch_once_t once;
    static BOOL success;
    dispatch_once(&once, ^{
        fg_display_queue = [device newCommandQueue];
        fg_display_queue.label = @"victory.framegen.present";
        fg_gen_event = [device newSharedEvent];
        fg_render_event = [device newSharedEvent];
        fg_pending = [NSMutableArray new];
        fg_init_queue = dispatch_queue_create("victory.framegen.init", DISPATCH_QUEUE_SERIAL);
        fg_refresh = fg_layer_refresh > 0 ? fg_layer_refresh : 1. / 120.;
        fg_submit_lead = fg_refresh * fg_settings()->lead_ticks;
        if (fg_settings()->lead_ticks > 1)
            FG_LOG("display submission lead: %d refreshes (%.2f ms)\n", fg_settings()->lead_ticks, 1000. * fg_submit_lead);
        pthread_t worker;
        if (fg_display_queue && fg_gen_event && fg_render_event && !pthread_create(&worker, NULL, fg_worker, NULL)) {
            pthread_detach(worker);
            success = YES;
        } else fg_warn(fg_warn_init, @"could not start paced presentation; using ordinary present");
    });
    return success;
}

// Discard unpublished generations and cancel the worker's pending items. Its
// final locked commit check prevents a borrowed drawable from jumping this
// fallback. A previously committed timed present can no longer be cancelled.
static void fg_cancel(void)
{
    pthread_mutex_lock(&fg_lock);
    fg_ready_delay = 0.;
    if (fg_current) fg_current->readyAt = fg_current->readyInterval = 0.;
    fg_drop_pending_locked();
    pthread_mutex_unlock(&fg_lock);
}

// Order a rare legacy fallback behind every older display CB. Its render
// event covers the GPU read; a noncancellable timed present also needs its
// place on the display timeline preserved.
static void fg_legacy_wait(id<MTLCommandBuffer> cb)
{
    pthread_mutex_lock(&fg_lock);
    u64 serial = fg_render_serial;
    pthread_mutex_unlock(&fg_lock);
    if (serial && fg_render_event.signaledValue < serial)
        [cb encodeWaitForEvent:fg_render_event value:serial];
}

static void fg_legacy_present(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable, double entry, struct fg_ld_item *trace)
{
    pthread_mutex_lock(&fg_lock);
    double now = CACurrentMediaTime();
    double target = fg_last_target > now ? fg_last_target + fg_refresh : now;
    double requested = target > now ? target : now + fg_refresh;
    BOOL hitch = fg_entry_hitch;
    if (trace->sampled) {
        trace->atTime = target > now ? target : 0.;
        trace->scoreTarget = requested;
    }
    fg_last_target = target;
    pthread_mutex_unlock(&fg_lock);
    [drawable addPresentedHandler:^(id<MTLDrawable> d) {
        fg_record_display(d.presentedTime, requested, entry, hitch);
        if (d.presentedTime > requested + fg_refresh + 1e-6) atomic_fetch_add(&fg_late, 1);
        if (d.presentedTime) atomic_fetch_add(&fg_skipped, 1);
        else fg_missed_real();
    }];
    if (target > now) [cb presentDrawable:drawable atTime:target];
    else [cb presentDrawable:drawable];
}

static void fg_copy_plane(id<MTLComputeCommandEncoder> enc, id<MTLTexture> src, id<MTLTexture> dst)
{
    [enc setTexture:src atIndex:0];
    [enc setTexture:dst atIndex:1];
    [enc dispatchThreads:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
}

// Publish only ready groups. A 90 ms title command buffer can be ahead of
// the generation pass. Starting a group's deadlines when generation finishes
// prevents that backlog from consuming every slot in its display schedule.
static void fg_publish(fg_group *g, id<MTLCommandBuffer> cb, id<MTLBuffer> stats, unsigned made)
{
    fg_account_gpu(cb);
    pthread_mutex_lock(&fg_lock);
    if (cb.status == MTLCommandBufferStatusError) atomic_store(&g->context->fault, 1);
    else {
        atomic_fetch_add(&fg_generated, made);
        if (stats) {
            const float *pair = (const float *)stats.contents;
            if (pair[1] > 0.5f) {
                g->hitchOrCut = YES;
                atomic_fetch_add(&fg_cuts, 1);
            }
            g->repeatsReal = pair[1] > 0.5f || pair[4] > 0.5f;
            if (g->repeatsReal) atomic_fetch_add(&fg_rejected_pairs, 1);
        }
    }
    if (atomic_load(&fg_killed) || atomic_load(&g->context->fault) || g->epoch != fg_epoch || g->serial <= fg_latest_ready) {
        g->slot->users--;
        fg_finish_locked(g);
        pthread_mutex_unlock(&fg_lock);
        return;
    }
    fg_latest_ready = g->serial;
    double ready = CACurrentMediaTime();
    for (NSInteger i = (NSInteger)fg_pending.count - 1; i >= 0; i--) {
        fg_group *old = fg_pending[i];
        if (old->real >= old->next && old->real < old->count) {
            old->next = old->real;
            old->count = old->real + 1;
            old->when[old->real] = old->period > 0.
                ? fmin(old->when[old->real], fgp_grid_ceil(ready + fg_refresh, old->period)) : 0.;
        } else {
            old->slot->users--;
            fg_finish_locked(old);
            [fg_pending removeObjectAtIndex:i];
        }
    }
    if (g->context->readyAt > 0.) g->context->readyInterval = ready - g->context->readyAt;
    g->context->readyAt = ready;
    fg_ready_delay = ready - g->arrival;
    if (g->period > 0.) {
        double start = fgp_grid_ceil(fmax(ready + fg_submit_lead, fg_last_target + fg_refresh), g->period);
        for (int i = 0; i < g->count; i++) g->when[i] = start + i * g->period;
    } else {
        for (int i = 0; i < g->count; i++) if (g->when[i]) g->when[i] += fg_ready_delay;
        if (fg_submit_lead > fg_refresh && g->count > 1) {
            // The first immediate slot nominally displayed a refresh after
            // readiness. Give the whole sequence the compositor lead while
            // preserving its planned intervals and the two-drawable limit.
            if (!g->when[0]) g->when[0] = ready + fg_refresh;
            double shift = fmax(0., ready + fg_submit_lead - g->when[0]);
            for (int i = 0; i < g->count; i++) g->when[i] += shift;
        }
    }
    g->arrival = ready;
    [fg_pending addObject:g]; // the original producer lease now belongs to the worker
    pthread_cond_signal(&fg_wake);
    pthread_mutex_unlock(&fg_lock);
}
OBJC
cat <<'OBJC'

static void fg_reset(fg_context *c)
{
    [c->flow reset];
    [c->synth reset];
    [c->fx reset];
}

static int fg_fallback(fg_context *c)
{
    if (c && c->previous) {
        c->previous = nil;
        fg_reset(c);
    }
    fg_cancel();
    return 0;
}

// Discard a speculative tail only after its real item has been claimed. A
// slot with just its pending lease has no active render/generation reader.
static fg_slot *fg_reserve_slot_locked(fg_context *c)
{
    for (int i = 0; i < 3; i++) {
        fg_slot *slot = c->slots[i];
        if (slot != c->previous && !slot->users) { slot->users++; return slot; }
    }
    for (NSUInteger i = 0; i < fg_pending.count; i++) {
        fg_group *old = fg_pending[i];
        if (old->context == c && old->next > old->real && old->slot->users == 1) {
            fg_slot *slot = old->slot;
            if (slot == c->previous) c->previous = nil;
            [fg_pending removeObjectAtIndex:i];
            fg_finish_locked(old);
            return slot; // transfer the pending GPU-resource lease to the producer
        }
    }
    // Sacrifice interpolation before sacrificing a real frame. The title
    // queue orders already-encoded reads of the old history before this write.
    if (c->previous && !c->previous->users) {
        fg_slot *slot = c->previous;
        c->previous = nil;
        slot->users++;
        return slot;
    }
    return nil;
}

// There is nowhere safe to snapshot this title frame. Leave all existing
// presentation leases intact, drop this frame explicitly, and invalidate its
// temporal chain. Only a pending relaxed fence join needs GPU work.
static void fg_drop_real(fg_context *c)
{
    c->previous = nil;
    fg_reset(c);
    fg_missed_real();
    pthread_mutex_lock(&submit_lock);
    if (rf_unjoined_n) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (enc) {
            cb.label = @"victory.framegen.drop.join";
            [enc waitForFence:fence];
            for (int i = 0; i < rf_unjoined_n; i++) [enc waitForFence:rf_fence[rf_unjoined[i]]];
            [enc updateFence:fence];
            [enc endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { fg_account_gpu(done); }];
            [cb commit];
            rf_unjoined_n = 0;
        }
    }
    // Keep the existing fence bookkeeping on encoder-creation failure: the
    // next full encoder must join it before any diagnostic A/B mode changes.
    if (!rf_unjoined_n) {
        rf_last_kind = -1; rf_present_since = 1; rf_last_split = 0;
        ab_present();
    }
    pthread_mutex_unlock(&submit_lock);
}

static void fg_empty_frame(double entry)
{
    fg_report(entry);
    if (fg_current) fg_fallback(fg_current);
}

static int fg_present(struct present_args *a, double arrival)
{
    const FGSettings *s = fg_settings();
    u64 start = now_ns();
    fg_report(arrival);
    if (atomic_load(&fg_killed) || now_ns() < atomic_load(&fg_paused_until) || !fg_start()) return 0;
    id<MTLTexture> plane = OBJ(a->texture), overlay = OBJ(a->overlay);
    fg_context *c = fg_current; // only the PE's serialized present call changes this pointer
    // VICTORY_METAL_FRAMEGEN_RECOVER: after a pause, a new context (the old one is marked faulted, its history stale).
    BOOL renew = atomic_exchange(&fg_recover_context, NO);
    if (renew) FG_LOG("resuming after the pause on a new context\n");
    if (!c || renew || c->w != plane.width || c->h != plane.height) {
        fg_cancel();
        c = [fg_context new];
        c->w = plane.width; c->h = plane.height;
        fgp_init(&c->pace, s, fg_refresh);
        fg_current = c;
        dispatch_async(fg_init_queue, ^{ @autoreleasepool { fg_prepare(c); } });
        return 0;
    }
    if (!atomic_load(&c->ready)) return 0;
    if (atomic_load(&c->fault) || !make_present_pipeline() ||
        (overlay && !overlay_pipeline)) return fg_fallback(c);

    CGSize size = a->refit ? fit_layer() : layer.drawableSize;
    if (c->drawableExtent.width > 0. && !CGSizeEqualToSize(size, c->drawableExtent)) {
        fg_fallback(c);
        pthread_mutex_lock(&fg_lock);
        fgp_init(&c->pace, s, fg_refresh);
        pthread_mutex_unlock(&fg_lock);
    }
    c->drawableExtent = size;
    double when[4];
    float ts[4];
    fg_slot *slot = nil;
    pthread_mutex_lock(&fg_lock);
    slot = fg_reserve_slot_locked(c);
    // Tentative times for unsubmitted slots must not delay the next group
    // after cancellation. Map the last actual submit back to the title clock.
    // The submit worker may get two title frames in a burst while the GPU
    // finishes them a full frame apart. Pace from the latest ready-to-ready
    // interval when available. The eventual completion supplies the phase.
    double submitGap = arrival - c->submitArrival;
    BOOL reset = !c->previous || submitGap > 0.25;
    double gap = !reset && c->readyInterval > 0. ? c->readyInterval : submitGap;
    double clock = c->pace.frames ? c->pace.last_real + gap : arrival;
    c->submitArrival = arrival;
    if (s->target_fps) {
        // Predict the generation completion on the same absolute grid used
        // by fg_publish. Learn the measured ready-to-ready gap independently
        // of a burst of early CPU submissions.
        clock = arrival + fg_ready_delay;
        c->pace.last_real = clock - gap;
        c->pace.last_shown = fg_last_target;
    } else {
        c->pace.last_shown = fg_last_target > 0. ? fg_last_target - (arrival + fg_ready_delay) + clock : 0.;
    }
    int n = fgp_frame(&c->pace, clock, when, ts);
    for (int i = 0; i < n; i++) if (when[i]) when[i] += arrival - clock;
    reset |= gap > 0.25;
    u64 epoch = fg_epoch;
    pthread_mutex_unlock(&fg_lock);
    if (!slot) {
        fg_warn(fg_warn_full, @"all three frame sets are in use; skipping this real frame");
        fg_drop_real(c);
        a->width = size.width; a->height = size.height;
        a->waited_ns = 0; a->cpu_ns = now_ns() - start; a->ok = 1;
        return 1;
    }

    id<MTLTexture> velocity = OBJ(a->velocity);
    BOOL fixedMotion = fgm_mode() == FGMTaaTexels;
    BOOL missingMotion = fixedMotion && (!c->mv || velocity.pixelFormat != MTLPixelFormatRG16Float);
    if (reset) fg_reset(c);
    BOOL debugPair = s->debug == 3 && c->previous && !reset && !missingMotion;
    if (reset || debugPair || missingMotion) {
        n = 1; when[0] = 0.; ts[0] = debugPair ? 0.5f : 1.f;
    }
    if (overlay && (slot->overlay.width != overlay.width || slot->overlay.height != overlay.height))
        slot->overlay = fg_texture(overlay.width, overlay.height);
    int outputs = debugPair ? 1 : n - 1;
    // On an ungenerated pair the history textures may still rotate and be
    // overwritten. Texture identity alone no longer proves temporal continuity.
    if (!outputs && !reset) fg_reset(c);
    BOOL storage = !overlay || slot->overlay != nil;
    for (int i = 0; i < outputs && storage; i++) {
        if (!slot->output[i]) slot->output[i] = fg_texture(c->w, c->h);
        storage = slot->output[i] != nil;
    }
    if (!storage) {
        pthread_mutex_lock(&fg_lock); slot->users--; pthread_mutex_unlock(&fg_lock);
        fg_warn(fg_warn_copy, @"could not allocate a generated frame or overlay");
        return fg_fallback(c);
    }

    pthread_mutex_lock(&submit_lock);
    if (atomic_load(&fg_killed)) {
        pthread_mutex_unlock(&submit_lock);
        pthread_mutex_lock(&fg_lock); slot->users--; pthread_mutex_unlock(&fg_lock);
        return 0;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    cb.label = @"victory.framegen.generate";
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
        pthread_mutex_unlock(&submit_lock);
        pthread_mutex_lock(&fg_lock); slot->users--; pthread_mutex_unlock(&fg_lock);
        fg_warn(fg_warn_copy, @"could not encode the title plane copy");
        return fg_fallback(c);
    }
    [enc waitForFence:fence];
    for (int i = 0; i < rf_unjoined_n; i++) [enc waitForFence:rf_fence[rf_unjoined[i]]];
    [enc setComputePipelineState:c->copy];
    fg_copy_plane(enc, plane, slot->history);
    if (overlay) fg_copy_plane(enc, overlay, slot->overlay);
    [enc updateFence:fence];
    [enc endEncoding];
    rf_unjoined_n = 0; rf_last_kind = -1; rf_present_since = 1; rf_last_split = 0;
    ab_present();

    fg_group *g = [fg_group new];
    g->epoch = epoch; g->serial = ++fg_sequence; g->entry = g->arrival = arrival;
    g->hitchOrCut = fg_entry_hitch;
    g->period = s->target_fps && when[0] > 0. ? fgp_grid_period(&c->pace) : 0.;
    g->slot = slot; g->context = c; g->outcomes = 1; g->count = n; g->real = -1;
    g->hud = overlay ? slot->overlay : nil;
    id<MTLBuffer> stats = nil;
    unsigned made = 0;
    BOOL ok = YES;
    if (outputs) {
        id<MTLTexture> prev = c->previous->history, curr = slot->history;
        atomic_store(&fg_mv_fields, 0);
        if (c->mv) fg_use_snapshot(cb, velocity);
        ok = ([c->mv encodeTo:cb prev:prev curr:curr velocity:velocity flow:c->flow] ||
              (!fixedMotion && [c->flow encodeTo:cb prev:prev curr:curr])) &&
             [c->synth encodePairTo:cb prev:prev curr:curr flow:c->flow];
        if (ok) stats = c->synth.stats;
        // VICTORY_METAL_FRAMEGEN_DEPTH=1: the depth-ordered warp needs curr's velocity and depth in this buffer.
        if (ok && fixedMotion && a->depth && [c->synth setVelocity:velocity depth:OBJ(a->depth)])
            fg_use_snapshot(cb, OBJ(a->depth));
        BOOL fxReady = NO;
        for (int i = 0; i < n && ok; i++) {
            if (ts[i] == 1.f) continue;
            id<MTLTexture> dest = slot->output[made];
            BOOL fx = NO;
            if (s->debug != 2 && [c->fx supportsT:ts[i]]) {
                if (!fxReady) fxReady = [c->fx encodePairTo:cb prev:prev curr:curr flow:c->flow stats:stats];
                if (fxReady) fx = [c->fx encodeFrameTo:cb t:ts[i] output:dest];
                if (!fx) fg_warn(fg_warn_fx, @"MetalFX could not encode a supported phase; using optical-flow synthesis");
            }
            ok = fx || [c->synth encodeFrameTo:cb t:ts[i] output:dest];
            if (ok) { g->images[i] = dest; made++; }
        }
        if (!fxReady) [c->fx reset];
    }
    if (!ok) {
        // The fence update is already encoded. Commit it exactly once and
        // let the worker present the real copy; dropping the CB or falling
        // through to another title present would break fence order.
        fg_warn(fg_warn_pair, @"could not finish a generated pair; showing its real frame");
        fg_reset(c);
        g->period = 0.; g->count = 1; when[0] = 0.; ts[0] = 1.f;
    }
    for (int i = 0; i < g->count; i++) {
        g->when[i] = when[i];
        if (ts[i] == 1.f) { g->images[i] = slot->history; g->real = i; }
    }
    if (debugPair && ok) g->real = 0; // retain this diagnostic midpoint if superseded
    if (c->qa && c->previous)
        [c->qa encodeTo:cb prev:c->previous->history curr:slot->history frame:a->frame reset:reset || !ok];
    c->previous = slot;
    [cb encodeSignalEvent:fg_gen_event value:g->serial];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { fg_publish(g, done, stats, made); }];
    [cb commit];
    pthread_mutex_unlock(&submit_lock);

    a->width = size.width; a->height = size.height;
    a->waited_ns = 0; a->cpu_ns = now_ns() - start; a->ok = 1;
    return 1;
}
#endif // FG_BRIDGE_PRESENT
OBJC
