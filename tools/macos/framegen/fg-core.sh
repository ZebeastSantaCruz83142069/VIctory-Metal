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
    id<MTLComputePipelineState> copy;
    FGPace pace;
    double submitArrival, readyAt, readyInterval; // fg_lock
    _Atomic int ready, fault;
}
@end
@implementation fg_context @end

static _Atomic u64 fg_games, fg_shown, fg_generated, fg_cuts, fg_skipped, fg_gpu_ns, fg_late;
static _Atomic unsigned fg_hud_game, fg_hud_shown; // tenths of a frame per second
static _Atomic unsigned fg_warnings;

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
    double when[4], arrival;
    _Atomic int showedGenerated;
}
@end
@implementation fg_group
- (void)dealloc { if (!atomic_load(&showedGenerated)) atomic_fetch_add(&fg_skipped, 1); }
@end

static pthread_mutex_t fg_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fg_wake = PTHREAD_COND_INITIALIZER;
static NSMutableArray<fg_group *> *fg_pending;
static dispatch_queue_t fg_init_queue;
static fg_context *fg_current;
static id<MTLCommandQueue> fg_display_queue;
static id<MTLSharedEvent> fg_gen_event, fg_render_event;
static u64 fg_sequence, fg_epoch, fg_latest_ready, fg_render_serial;
static int fg_in_flight;
static double fg_refresh, fg_last_target, fg_ready_delay;

// Drawable callbacks from the two queues may arrive out of display order.
// Gather hardware timestamps, then sort the window before differencing.
enum { fg_time_cap = 2048 };
static os_unfair_lock fg_time_lock = OS_UNFAIR_LOCK_INIT;
static double fg_times[fg_time_cap], fg_prev_time;
static unsigned fg_time_n, fg_time_lost;

static void fg_note_shown(double at)
{
    atomic_fetch_add(&fg_shown, 1);
    if (!fg_settings()->debug) return;
    os_unfair_lock_lock(&fg_time_lock);
    if (fg_time_n < fg_time_cap) fg_times[fg_time_n++] = at;
    else fg_time_lost++;
    os_unfair_lock_unlock(&fg_time_lock);
}

static int fg_compare_time(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static void fg_report_gaps(void)
{
    double times[fg_time_cap];
    os_unfair_lock_lock(&fg_time_lock);
    unsigned n = fg_time_n, lost = fg_time_lost;
    memcpy(times, fg_times, n * sizeof(double));
    fg_time_n = fg_time_lost = 0;
    os_unfair_lock_unlock(&fg_time_lock);
    qsort(times, n, sizeof(double), fg_compare_time);
    unsigned gaps = 0, stale = 0;
    for (unsigned i = 0; i < n; i++) {
        double at = times[i];
        if (at <= fg_prev_time) { stale++; continue; }
        if (fg_prev_time > 0.) times[gaps++] = 1000. * (at - fg_prev_time);
        fg_prev_time = at;
    }
    qsort(times, gaps, sizeof(double), fg_compare_time);
    double p50 = gaps ? times[(gaps - 1) / 2] : 0.;
    double p95 = gaps ? times[(95 * gaps - 1) / 100] : 0.;
    double max = gaps ? times[gaps - 1] : 0.;
    FG_LOG("display gaps: n %u, p50 %.2f ms, p95 %.2f ms, max %.2f ms, overflow %u, stale %u\n",
           gaps, p50, p95, max, lost, stale);
}

// Called once per title present, even while warming the pipelines.
// Shown counts only Metal's nonzero presentedTime callbacks.
static void fg_report(double now)
{
    static double last, hud_last;
    static u64 base[7], hg, hs;
    u64 games = atomic_fetch_add(&fg_games, 1) + 1;
    u64 shown = atomic_load(&fg_shown);
    if (!last) last = hud_last = now;
    if (now - hud_last >= 0.5) {
        atomic_store(&fg_hud_game, (unsigned)lround(10 * (games - hg) / (now - hud_last)));
        atomic_store(&fg_hud_shown, (unsigned)lround(10 * (shown - hs) / (now - hud_last)));
        hud_last = now; hg = games; hs = shown;
    }
    if (!fg_settings()->debug || now - last < 5) return;
    u64 v[] = {games, shown, atomic_load(&fg_generated), atomic_load(&fg_cuts),
               atomic_load(&fg_skipped), atomic_load(&fg_gpu_ns), atomic_load(&fg_late)};
    u64 d[7];
    for (int i = 0; i < 7; i++) { d[i] = v[i] - base[i]; base[i] = v[i]; }
    FG_LOG("5s: game %.2f fps, shown %.2f fps, generated %u, cuts %u, skipped %u, fg gpu %.2f ms/game frame, late %u\n",
           d[0] / (now - last), d[1] / (now - last), (unsigned)d[2], (unsigned)d[3], (unsigned)d[4],
           d[0] ? d[5] / (1e6 * d[0]) : 0., (unsigned)d[6]);
    fg_report_gaps();
    last = now;
}

static void fg_account_gpu(id<MTLCommandBuffer> cb)
{
    if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0)
        atomic_fetch_add(&fg_gpu_ns, (u64)(1e9 * (cb.GPUEndTime - cb.GPUStartTime)));
    if (cb.status == MTLCommandBufferStatusError) {
        if (error_word) atomic_fetch_add(error_word, 1);
        fg_warn(fg_warn_gpu, cb.error.localizedDescription ?: @"frame generation GPU error");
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
    id<CAMetalDrawable> d = [layer nextDrawable];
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
    if (!enc || g->epoch != fg_epoch || (oldest && i != g->real)) {
        if (!enc) fg_warn(fg_warn_draw, @"could not acquire a drawable or its render encoder");
        g->slot->users--;
        pthread_mutex_unlock(&fg_lock);
        return;
    }
    double now = CACurrentMediaTime();
    double origin = oldest ? now : g->arrival;
    double target = oldest ? 0. : g->when[i];
    if (fg_last_target > now)
        target = fmax(target, fg_last_target + fg_refresh);
    fg_last_target = fmax(target, now);
    __block BOOL accounted = NO;
    [d addPresentedHandler:^(id<MTLDrawable> result) {
        double at = result.presentedTime;
        pthread_mutex_lock(&fg_lock);
        if (!accounted) {
            if (at > 0.) {
                fg_note_shown(at);
                if (g->images[i] != g->slot->history)
                    atomic_store(&g->showedGenerated, 1);
                fgp_presented(&g->context->pace, origin, target, at);
            }
            if (!at || at > (target > 0 ? target : origin + fg_refresh) + fg_refresh)
                atomic_fetch_add(&fg_late, 1);
            accounted = YES;
            fg_in_flight--;
            pthread_cond_signal(&fg_wake);
        }
        pthread_mutex_unlock(&fg_lock);
    }];
    u64 rendered = ++fg_render_serial;
    [cb encodeSignalEvent:fg_render_event value:rendered];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        fg_account_gpu(done);
        pthread_mutex_lock(&fg_lock);
        g->slot->users--;
        if (done.status == MTLCommandBufferStatusError) {
            atomic_store(&g->context->fault, 1);
            if (fg_render_event.signaledValue < rendered) fg_render_event.signaledValue = rendered;
            if (!accounted) { accounted = YES; fg_in_flight--; atomic_fetch_add(&fg_late, 1); }
        }
        pthread_cond_signal(&fg_wake);
        pthread_mutex_unlock(&fg_lock);
    }];
    fg_in_flight++;
    if (target > now) [cb presentDrawable:d atTime:target]; else [cb presentDrawable:d];
    [cb commit];
    pthread_mutex_unlock(&fg_lock);
}

static void *fg_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("victory.framegen.present");
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    for (;;) @autoreleasepool {
        pthread_mutex_lock(&fg_lock);
        while (!fg_pending.count || fg_in_flight >= 2) pthread_cond_wait(&fg_wake, &fg_lock);
        fg_group *g = fg_pending.firstObject;
        int i = g->next;
        double delay = g->when[i] - fg_refresh - CACurrentMediaTime();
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
        if (++g->next == g->count) {
            [fg_pending removeObjectAtIndex:0];
            g->slot->users--; // exchange the pending lease for the render lease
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
    fg_epoch++;
    fg_ready_delay = 0.;
    if (fg_current) fg_current->readyAt = fg_current->readyInterval = 0.;
    for (fg_group *g in fg_pending) g->slot->users--;
    [fg_pending removeAllObjects];
    pthread_cond_signal(&fg_wake);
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

static void fg_legacy_present(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable)
{
    [drawable addPresentedHandler:^(id<MTLDrawable> d) {
        if (d.presentedTime) fg_note_shown(d.presentedTime);
        else atomic_fetch_add(&fg_late, 1);
        atomic_fetch_add(&fg_skipped, 1);
    }];
    pthread_mutex_lock(&fg_lock);
    double now = CACurrentMediaTime();
    double target = fg_last_target > now ? fg_last_target + fg_refresh : now;
    fg_last_target = target;
    if (target > now) [cb presentDrawable:drawable atTime:target];
    else [cb presentDrawable:drawable];
    pthread_mutex_unlock(&fg_lock);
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
        if (stats && ((const float *)stats.contents)[1] > 0.5f) atomic_fetch_add(&fg_cuts, 1);
    }
    if (atomic_load(&g->context->fault) || g->epoch != fg_epoch || g->serial <= fg_latest_ready) {
        g->slot->users--;
        pthread_mutex_unlock(&fg_lock);
        return;
    }
    fg_latest_ready = g->serial;
    for (NSInteger i = (NSInteger)fg_pending.count - 1; i >= 0; i--) {
        fg_group *old = fg_pending[i];
        if (old->real >= old->next && old->real < old->count) {
            old->next = old->real;
            old->count = old->real + 1;
            old->when[old->real] = 0.;
        } else {
            old->slot->users--;
            [fg_pending removeObjectAtIndex:i];
        }
    }
    double ready = CACurrentMediaTime();
    if (g->context->readyAt > 0.) g->context->readyInterval = ready - g->context->readyAt;
    g->context->readyAt = ready;
    fg_ready_delay = ready - g->arrival;
    for (int i = 0; i < g->count; i++) if (g->when[i]) g->when[i] += fg_ready_delay;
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

static void fg_empty_frame(void)
{
    fg_report(CACurrentMediaTime());
    if (fg_current) fg_fallback(fg_current);
}

static int fg_present(struct present_args *a)
{
    const FGSettings *s = fg_settings();
    double arrival = CACurrentMediaTime();
    u64 start = now_ns();
    fg_report(arrival);
    if (!fg_start()) return 0;
    id<MTLTexture> plane = OBJ(a->texture), overlay = OBJ(a->overlay);
    fg_context *c = fg_current; // only the PE's serialized present call changes this pointer
    if (!c || c->w != plane.width || c->h != plane.height) {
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

    double when[4];
    float ts[4];
    fg_slot *slot = nil;
    pthread_mutex_lock(&fg_lock);
    for (int i = 0; i < 3; i++) {
        if (c->slots[i] != c->previous && c->slots[i]->users == 0) {
            slot = c->slots[i];
            slot->users++;
            break;
        }
    }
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
    c->pace.last_shown = fg_last_target > 0. ? fg_last_target - (arrival + fg_ready_delay) + clock : 0.;
    int n = fgp_frame(&c->pace, clock, when, ts);
    for (int i = 0; i < n; i++) if (when[i]) when[i] += arrival - clock;
    reset |= gap > 0.25;
    u64 epoch = fg_epoch;
    pthread_mutex_unlock(&fg_lock);
    if (!slot) {
        fg_warn(fg_warn_full, @"all three frame sets are in use; skipping generation");
        return fg_fallback(c);
    }

    if (reset) fg_reset(c);
    BOOL debugPair = s->debug == 3 && c->previous && !reset;
    if (reset || debugPair) {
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
    g->epoch = epoch; g->serial = ++fg_sequence; g->arrival = arrival;
    g->slot = slot; g->context = c; g->count = n; g->real = -1;
    g->hud = overlay ? slot->overlay : nil;
    id<MTLBuffer> stats = nil;
    unsigned made = 0;
    BOOL ok = YES;
    if (outputs) {
        id<MTLTexture> prev = c->previous->history, curr = slot->history;
        ok = [c->flow encodeTo:cb prev:prev curr:curr] &&
             [c->synth encodePairTo:cb prev:prev curr:curr flow:c->flow];
        if (ok) stats = c->synth.stats;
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
        g->count = 1; when[0] = 0.; ts[0] = 1.f;
    }
    for (int i = 0; i < g->count; i++) {
        g->when[i] = when[i];
        if (ts[i] == 1.f) { g->images[i] = slot->history; g->real = i; }
    }
    if (debugPair && ok) g->real = 0; // retain this diagnostic midpoint if superseded
    c->previous = slot;
    [cb encodeSignalEvent:fg_gen_event value:g->serial];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { fg_publish(g, done, stats, made); }];
    [cb commit];
    pthread_mutex_unlock(&submit_lock);

    CGSize size = a->refit ? fit_layer() : layer.drawableSize;
    a->width = size.width; a->height = size.height;
    a->waited_ns = 0; a->cpu_ns = now_ns() - start; a->ok = 1;
    return 1;
}
#endif // FG_BRIDGE_PRESENT
OBJC
