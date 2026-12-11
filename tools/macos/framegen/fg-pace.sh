#!/bin/sh
# Prints FGPace (fg-api.sh): when each frame is shown. Plain C: no Metal, no
# allocation, no clock of its own (every time comes from the caller), so it
# is deterministic and tested on the CPU alone.
cat <<'OBJC'
// ---- FGPace: when each of a game frame's presents is shown.
//
// The interval. The game's frame interval is the median of the last 8 real
// frame intervals, with a smoothed downward transition (p->interval). A gap over 250 ms is a hitch: that frame is
// shown alone and at once, and the gap feeds nothing. An interval over 2.5x
// the median feeds nothing either, unless it is the third such in a row: then
// the game's pace changed (a menu became gameplay) and those three replace the
// history. Intervals under 2 ms (a double present) feed nothing. A frame that
// comes in under 0.6x the median is paced by its own interval (the median
// trails a speedup by 4 frames).
//
// How many. A generated frame needs about 2 refreshes of its own: at 1 the
// at-once frame, a few ms late on the GPU, can land on the vsync the next one
// is due at, and frames held 1, 2, 1, 2 refreshes judder more than the game
// does at its own rate. So a game frame gets the largest n <= the multiplier
// with interval / n >= 2 refreshes (>= 2.2 to rise above the last n; with no
// known refresh, 1/60 s is assumed): at 120 Hz x4 up to 15 fps, x3 up to
// 20 fps, x2 up to 30 fps; menus at 60 fps get 1. A squeezed group (below)
// may lower n further, down to 1.
//
// When. A present made at `now` can't be on the glass before the next vsync,
// and the compositor usually takes another refresh: an at-once present is
// modelled as shown at e = now + lead (1 refresh; fgp_presented, below, can
// learn it), and the rest of its group are spaced from there, which keeps the
// gap after it even instead of short by that delay. Interpolation: the group's first frame (t = 1/n) is shown at
// e (when = 0: at once), the rest every interval/n after it, the real frame
// last; in the steady state each group then starts interval/n after the last
// one ended. If the frame came early (it would start less than interval/n
// after the previous group's last present, which may still be pending), the
// group is squeezed: its n frames and the next group's first, n + 1 gaps,
// share the time from that last present to e + interval, when the next game
// frame is due. Extrapolation: the real frame is shown at once (or 1 refresh
// after a still pending present) and its n - 1 generated frames, t = 1 + k/n,
// share the time from it to e + interval. With a known refresh every time is
// a whole number of refreshes after the group's anchor (e, or the previous
// group's last present when squeezed: the same grid, so the vsync each lands
// on keeps its spacing); presents are at least 1 refresh apart, never earlier
// than the last one handed out + 1 refresh, and never later than
// e + interval, so the next group is never stuck behind this one.
//
// p->last_shown is the modelled show time of the latest present (e for an
// at-once one). p->refresh may be changed between frames (the window moved
// to another display); it is read on every frame.
enum {
    fgp_i_hist = 0,     // priv[0..7]: the latest real-frame intervals (a ring)
    fgp_i_hist_n = 8,   // how many of them are filled
    fgp_i_hist_at = 9,  // the ring's next slot
    fgp_i_odd = 10,     // priv[10..12]: consecutive intervals over 2.5x the median
    fgp_i_odd_n = 13,   // how many in a row
    fgp_i_mult = 14,    // frames per game frame asked for (1: generation off)
    fgp_i_extrap = 15,  // 1 when extrapolating
    fgp_i_allowed = 16, // the n the last interval allowed (for the hysteresis)
    fgp_i_lead = 17,    // an at-once present's modelled delay, in refreshes
    fgp_i_once = 18,    // fgp_presented: at-once presents' delay, refreshes (average; -1 none yet)
    fgp_i_bad_time = 20, // seconds in a sustained low-rate period
    fgp_i_good_time = 21, // seconds above the recovery rate
    fgp_i_paused = 22,
    fgp_i_target = 23,   // requested fixed shown rate, zero for a fixed multiplier
    fgp_i_mean = 24,     // slowly changing game interval for the cadence forecast
    fgp_i_deviation = 25,// typical deviation in that interval
    fgp_i_menu = 26,     // speed band for disabling in a fast menu

    fgp_i_submit_ticks = 27, // configured compositor lead, in refreshes
    fgp_i_late = 19,    // fgp_presented: timed presents' lateness, refreshes (average; -1 none yet)
};

static void fgp_init(FGPace *p, const FGSettings *s, double refresh)
{
    memset(p, 0, sizeof *p);
    p->refresh = refresh >= 1.0 / 500 && refresh <= 1.0 / 20 ? refresh : 0;
    int m = s ? s->multiplier : 0;
    p->priv[fgp_i_mult] = m < 2 ? 1 : m > 4 ? 4 : m;
    p->priv[fgp_i_extrap] = s && s->extrapolate;
    p->priv[fgp_i_allowed] = p->priv[fgp_i_mult];
    p->priv[fgp_i_target] = s ? s->target_fps : 0;
    p->priv[fgp_i_submit_ticks] = s && s->lead_ticks > 1 ? fmin(s->lead_ticks, 4) : 1;
    p->priv[fgp_i_lead] = 1.0;
    p->priv[fgp_i_once] = p->priv[fgp_i_late] = -1;
}

static double fgp_median(const FGPace *p)
{
    int n = (int)p->priv[fgp_i_hist_n];
    double v[8];
    for (int i = 0; i < n; i++) {
        double x = p->priv[fgp_i_hist + i];
        int j = i;
        for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x;
    }
    return n <= 0 ? 0 : n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Feeds one real-frame interval to the estimate (see the top).
static void fgp_learn(FGPace *p, double dt)
{
    if (!(dt >= 0.002 && dt <= 0.25)) return;
    double *h = p->priv + fgp_i_hist;
    double med = fgp_median(p);
    if (med > 0 && dt > 2.5 * med) {
        int k = (int)p->priv[fgp_i_odd_n];
        p->priv[fgp_i_odd + k] = dt;
        if (++k < 3) {
            p->priv[fgp_i_odd_n] = k;
            return;
        }
        for (int i = 0; i < 3; i++) h[i] = p->priv[fgp_i_odd + i];
        p->priv[fgp_i_hist_n] = 3;
        p->priv[fgp_i_hist_at] = 3;
    } else {
        int at = (int)p->priv[fgp_i_hist_at];
        h[at] = dt;
        p->priv[fgp_i_hist_at] = (at + 1) % 8;
        if (p->priv[fgp_i_hist_n] < 8) p->priv[fgp_i_hist_n] += 1;
    }
    p->priv[fgp_i_odd_n] = 0;
    // After a speedup, already submitted frames still occupy display slots.
    // Ease the scheduling horizon down across arrivals as that queue drains.
    // The short-interval path below stops adding generated frames immediately.
    double sample = fgp_median(p);
    p->interval = fmax(sample, p->interval + 0.25 * (sample - p->interval));
}

// Fills x[0..n-1]: x[0] = first, then x[k] = base + steps(k) * step, on the
// grid base + j * r when `grid`, each at least r after the one before.
static void fgp_place(double *x, int n, double first, double base, double steps0, double step, double r, int grid)
{
    x[0] = first;
    for (int k = 1; k < n; k++) {
        double at = (steps0 + k) * step;
        double v = base + (grid ? floor(at / r + 0.5) * r : at);
        x[k] = v >= x[k - 1] + r - 1e-9 ? v : x[k - 1] + r;
    }
}

// At 120 Hz the two targets reserve one out of every four or three
// refreshes. The host-clock origin is constant across groups. A change in
// the number of generated frames never starts a new grid.
static double fgp_grid_period(const FGPace *p)
{
    double hz = p->priv[fgp_i_target];
    if (hz <= 0.) return 0.;
    double refresh = p->refresh > 0. ? p->refresh : 1. / 120.;
    return fmax(1., round(1. / (hz * refresh))) * refresh;
}

static double fgp_grid_ceil(double at, double step)
{
    return ceil(at / step - 1e-8) * step;
}

static int fgp_auto(FGPace *p, double now, double dt, int first, double when[4], float t[4])
{
    double step = fgp_grid_period(p);
    double refresh = p->refresh > 0. ? p->refresh : 1. / 120.;
    double *mean = &p->priv[fgp_i_mean], *dev = &p->priv[fgp_i_deviation];
    if (first || dt <= 0. || dt > 0.25) {
        *mean = *dev = 0.;
    } else if (*mean <= 0.) {
        *mean = dt;
    } else {
        // About two seconds settle a change in the expected arrival horizon.
        // Leave room for the measured jitter; an early newer group reclaims
        // unsubmitted slots. Never bank an unused slot as credit.
        double alpha = -expm1(-dt / 0.65);
        double delta = dt - *mean;
        *mean += alpha * delta;
        *dev += alpha * (fabs(delta) - *dev);
    }
    if (dt <= step + 1e-7) p->priv[fgp_i_menu] = 1.;
    if (*mean > 1.08 * step && dt > 1.08 * step) p->priv[fgp_i_menu] = 0.;
    if (first || dt <= 0. || dt > 0.25 || p->priv[fgp_i_paused] || p->priv[fgp_i_menu]) {
        when[0] = 0.;
        t[0] = 1.f;
        p->last_shown = now + refresh;
        return 1;
    }

    double lead = now + refresh * p->priv[fgp_i_submit_ticks];
    double start = fgp_grid_ceil(fmax(lead, p->last_shown + refresh), step);
    double horizon = lead + *mean + *dev;
    // A fractional ratio uses the alternating count of actual ticks in the
    // forecast window, e.g. two then three at 12 real / 30 shown. Bound look-
    // ahead by four slots even when a slow game cannot sustain the target.
    int n = (int)ceil((horizon - start) / step - 1e-7);
    int limit = (int)p->priv[fgp_i_mult];
    n = n < 1 ? 1 : n > limit ? limit : n;
    for (int k = 0; k < n; k++) {
        when[k] = start + k * step;
        t[k] = p->priv[fgp_i_extrap] ? 1.f + (float)k / n : (float)(k + 1) / n;
    }
    p->last_shown = when[n - 1];
    return n;
}

static int fgp_frame(FGPace *p, double now, double when[4], float t[4])
{
    const double min_gap = 2.0; // refreshes a generated frame needs
    const double rise = 1.1;    // ... times this to raise n above the last one
    int grid = p->refresh >= 1.0 / 500 && p->refresh <= 1.0 / 20;
    double r = grid ? p->refresh : 1.0 / 60;
    double last = p->last_shown;
    double e = now + p->priv[fgp_i_lead] * r;
    int first = p->frames == 0;
    double dt = now - p->last_real;
    p->frames++;
    p->last_real = now;
    if (!first) {
        fgp_learn(p, dt);
        if (dt >= 1.0 / 6.5) {
            p->priv[fgp_i_bad_time] += dt;
            p->priv[fgp_i_good_time] = 0;
        } else if (dt <= 1.0 / 7.0) {
            p->priv[fgp_i_good_time] += dt;
            p->priv[fgp_i_bad_time] = 0;
        } else {
            p->priv[fgp_i_bad_time] = p->priv[fgp_i_good_time] = 0;
        }
        if (p->priv[fgp_i_bad_time] >= 2.0) p->priv[fgp_i_paused] = 1;
        if (p->priv[fgp_i_good_time] >= 2.0) p->priv[fgp_i_paused] = 0;
    }
    if (p->priv[fgp_i_target] > 0.) return fgp_auto(p, now, dt, first, when, t);
    double iv = p->interval;
    int m = (int)p->priv[fgp_i_mult], n = 1;
    if (!first && !p->priv[fgp_i_paused] && dt <= 0.25 && iv > 0 && m > 1) {
        // 2 % below the threshold still keeps n (an exact 20 fps at 120 Hz is x3).
        int before = (int)p->priv[fgp_i_allowed];
        for (n = m; n > 1 && iv < min_gap * r * n * (n > before ? rise : 0.98); n--) {}
        p->priv[fgp_i_allowed] = n;
        // In under 0.6 of the median the game sped up (a menu opened; 7-12 fps
        // jitter stays above 0.7), or presented twice: the median lags 4
        // frames behind, so this frame is paced by its own interval. Else a
        // group squeezed into the stale interval runs far past the next frames.
        if (dt < 0.6 * iv) {
            iv = dt;
            while (n > 1 && iv < min_gap * r * n * 0.98) n--;
        }
    }

    // e, unless the last present is too close: then 1 refresh after it (on its grid).
    double soonest = e >= last + r ? e : last + r;
    double x[4];
    if (n > 1 && !p->priv[fgp_i_extrap]) {
        for (; n > 1; n--) {
            // The steady state is exactly on the edge (the frame is due at e), so
            // up to half a refresh early still starts at once.
            double gap = (e + iv - last) / (n + 1);
            if (last + gap <= e + 0.5 * r && soonest <= e) {
                fgp_place(x, n, e, e, 0, iv / n, r, grid);
                break;
            }
            if (gap >= min_gap * r) {
                double f = last + (grid ? floor(gap / r + 0.5) * r : gap);
                while (f < soonest - 1e-9) f = grid ? f + r : soonest;
                fgp_place(x, n, f, last, 1, gap, r, grid);
                break;
            }
        }
        for (int k = 0; k < n; k++) t[k] = k + 1 < n ? (float)(k + 1) / (float)n : 1.0f;
    } else if (n > 1) {
        for (; n > 1; n--) {
            double step = (e + iv - soonest) / n;
            if (soonest <= e || step >= min_gap * r) {
                fgp_place(x, n, soonest, soonest, 0, step, r, grid);
                break;
            }
        }
        for (int k = 0; k < n; k++) t[k] = 1.0f + (float)k / (float)n;
    }
    if (n <= 1) {
        n = 1;
        x[0] = first ? e : soonest;
        t[0] = 1.0f;
    }

    // The group's first goes at once when it is due by e and 1 refresh after the
    // last present even counted from now: otherwise at its time.
    for (int k = 0; k < n; k++) when[k] = x[k];
    if (first || (x[0] <= e && now >= last + r)) when[0] = 0;
    p->last_shown = x[n - 1];
    return n;
}

// The display feedback for a present whose
// drawable was on the glass at `presented` (MTLDrawable.presentedTime; 0 when
// dropped). `now` is the arrival passed to the fgp_frame that asked for it,
// `when` what that call returned for it (0: at once). FGPace then learns the
// lead (see the top) as how much later an at-once present shows than a timed
// one is late: the gap after the at-once frame stays even whatever the
// display pipeline's real delay is. Call it on the thread that calls
// fgp_frame (queue a presented handler's values there).
static void fgp_presented(FGPace *p, double now, double when, double presented)
{
    double r = p->refresh;
    if (!(presented > 0 && r >= 1.0 / 500 && r <= 1.0 / 20)) return;
    double d = (presented - (when > 0 ? when : now)) / r;
    d = d < 0 ? 0 : d > 4 ? 4 : d;
    double *avg = p->priv + (when > 0 ? fgp_i_late : fgp_i_once);
    *avg = *avg < 0 ? d : 0.9 * *avg + 0.1 * d;
    if (p->priv[fgp_i_once] >= 0 && p->priv[fgp_i_late] >= 0) {
        double lead = p->priv[fgp_i_once] - p->priv[fgp_i_late];
        p->priv[fgp_i_lead] = lead < 0 ? 0 : lead > 3 ? 3 : lead;
    }
}
OBJC
