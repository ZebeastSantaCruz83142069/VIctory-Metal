#line 2 "framegen-test/framegen_test.m"
// framegen-test: an offline test of the frame generator's parts
// (tools/macos/framegen: FGFlow, FGSynth, FGMetalFX) on synthetic frame pairs
// with known motion, or on a real prev/mid/next triplet with a held-out middle frame.
// run.sh compiles it after `emit.sh head` as one translation unit: the contract
// (fg-api.sh) and the parts come first, and the #line above makes compiler
// messages name this file. README.md describes the cases, the checks and the
// output. It dispatches GPU work: run.sh refuses to run it while the game runs.
//
// Exit status: 0 every check passed; 1 a part is a stub (init returned nil) or
// a check failed; 2 bad arguments, no image read or no Metal device.
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <sys/stat.h>

#define FGT_W 1280
#define FGT_H 720
#define FGT_NT 4
// The generated frames' times: three between prev (t = 0) and curr (t = 1), one past curr.
static const double fgt_t[FGT_NT] = {1.0 / 3.0, 0.5, 2.0 / 3.0, 1.5};

// Who made a generated frame: FGSynth after FGFlow ("ours"), FGSynth fed the
// known motion ("oracle": the synthesis alone), FGMetalFX after FGFlow.
enum { FGT_OURS, FGT_ORACLE, FGT_MFX, FGT_NV };
static const char *const fgt_vname[FGT_NV] = {"ours", "oracle", "mfx"};

// The parts' settings (the bridge reads them from VICTORY_METAL_FRAMEGEN_*);
// options change them. The FGSynth instance that makes t > 1 has extrapolate 1,
// FGMetalFX's has metalfx 1. They are statics: a part may keep the pointer.
static FGSettings fgt_set = {.multiplier = 2, .extrapolate = 0, .metalfx = 0, .flow_scale = 2, .search = 4, .cut = 0.15f, .debug = 0};
static FGSettings fgt_set_e, fgt_set_x;

static struct {
    const char *out;  // where PNGs go; NULL: none
    int crop[4], has_crop;
    int png;          // 0 none; 1 the first image's RGBA8 run, t = 0.5 and 1.5; 2 everything
    int rgb10a2;      // 0 none; 1 the first image; 2 every image
    int reps;         // timing repetitions after 3 warm-ups; 0: no timing
    int oracle;       // also run FGSynth with the known motion
} fgt_opt = {.png = 1, .rgb10a2 = 1, .reps = 20, .oracle = 1};

typedef struct { MTLPixelFormat pf; const char *name, *tag; int bits; } FGTFormat;
static const FGTFormat fgt_formats[2] = {
    {MTLPixelFormatRGBA8Unorm, "RGBA8Unorm", "rgba8", 8},
    {MTLPixelFormatRGB10A2Unorm, "RGB10A2Unorm", "rgb10a2", 10},
};

typedef enum { FGT_PAN, FGT_PATCH, FGT_ZOOM, FGT_HUDPAN, FGT_CUT, FGT_STILL } FGTKind;
typedef struct {
    const char *name, *what;
    FGTKind kind;
    double mx, my;  // motion from prev to curr in pixels (pans, the patch)
    double zoom;    // scale change from prev to curr
} FGTCase;
static const FGTCase fgt_cases[] = {
    {"pan8", "global pan, 8 px left", FGT_PAN, -8, 0, 0},
    {"pan40", "global pan, 40 px left", FGT_PAN, -40, 0, 0},
    {"pan120", "global pan, 120 px left", FGT_PAN, -120, 0, 0},
    {"pan40diag", "global pan, 40 px right and down (32, 24)", FGT_PAN, 32, 24, 0},
    {"patch60", "200x150 patch moving 60 px right over a static background", FGT_PATCH, 60, 0, 0},
    {"zoom3", "3 % zoom in about the centre", FGT_ZOOM, 0, 0, 0.03},
    {"hud40", "static HUD, letterbox bars and subtitles over a 40 px pan", FGT_HUDPAN, -40, 0, 0},
    {"cut", "scene cut: two unrelated crops", FGT_CUT, 0, 0, 0},
    {"still", "still pair: identical frames", FGT_STILL, 0, 0, 0},
};
#define FGT_NC ((int)(sizeof fgt_cases / sizeof fgt_cases[0]))
// The patch: FGT_PW x FGT_PH at (FGT_PX0, FGT_PY0) in prev, moved by the case's
// motion times t (whole pixels at every t used: 60 x {1/3, 1/2, 2/3, 1, 3/2}).
enum { FGT_PW = 200, FGT_PH = 150, FGT_PX0 = 480, FGT_PY0 = 288 };

// ---------------------------------------------------------------- checks

typedef struct { int state, count; char key[32], text[400]; } FGTCheck;  // state 1 pass, 0 fail, -1 skip
static FGTCheck *fgt_checks;
static int fgt_nchecks, fgt_capchecks;

static FGTCheck *fgt_new_check(void)
{
    if (fgt_nchecks == fgt_capchecks) {
        fgt_capchecks = fgt_capchecks ? 2 * fgt_capchecks : 64;
        fgt_checks = realloc(fgt_checks, sizeof *fgt_checks * (size_t)fgt_capchecks);
    }
    FGTCheck *c = &fgt_checks[fgt_nchecks++];
    memset(c, 0, sizeof *c);
    c->count = 1;
    return c;
}

static void fgt_check(int state, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fgt_check(int state, const char *fmt, ...)
{
    FGTCheck *c = fgt_new_check();
    c->state = state;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->text, sizeof c->text, fmt, ap);
    va_end(ap);
}

// A failure met while running (an encode that returned NO, a GPU error...):
// printed at once, and one FAIL line per key with how often it happened.
static void fgt_problem(const char *key, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fgt_problem(const char *key, const char *fmt, ...)
{
    char text[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    printf("   ! %s\n", text);
    for (int i = 0; i < fgt_nchecks; i++)
        if (!strcmp(fgt_checks[i].key, key)) {
            fgt_checks[i].count++;
            return;
        }
    FGTCheck *c = fgt_new_check();
    snprintf(c->key, sizeof c->key, "%s", key);
    snprintf(c->text, sizeof c->text, "%s", text);
}

static int fgt_has_problem(const char *key)
{
    for (int i = 0; i < fgt_nchecks; i++)
        if (!strcmp(fgt_checks[i].key, key)) return 1;
    return 0;
}

static void fgt_cat(char *b, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void fgt_cat(char *b, size_t n, const char *fmt, ...)
{
    size_t l = strlen(b);
    if (l + 1 >= n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b + l, n - l, fmt, ap);
    va_end(ap);
}

// A dB value for tables: "-" not measured, "inf" identical.
static const char *fgt_db(char b[16], double v)
{
    if (isnan(v)) return "-";
    if (isinf(v)) return v > 0 ? "inf" : "-inf";
    snprintf(b, 16, "%.2f", v);
    return b;
}

// ---------------------------------------------------------------- images (CPU)

typedef struct { int w, h; float *p; } FGTImg;  // RGBA float, rows top down, alpha 1

static FGTImg fgt_img(int w, int h)
{
    FGTImg im = {w, h, calloc((size_t)w * (size_t)h * 4, sizeof(float))};
    if (!im.p) {
        fprintf(stderr, "framegen-test: out of memory\n");
        exit(2);
    }
    return im;
}
static void fgt_free(FGTImg *im) { free(im->p); im->p = NULL; }
static inline float *fgt_px(const FGTImg *im, int x, int y) { return im->p + ((size_t)y * (size_t)im->w + (size_t)x) * 4; }
static inline double fgt_luma(const float *p) { return 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]; }

// Rounds to what a plane of `bits` per channel holds.
static void fgt_quantize(FGTImg *im, int bits)
{
    float q = (float)((1 << bits) - 1);
    for (size_t i = 0, n = (size_t)im->w * im->h; i < n; i++)
        for (int k = 0; k < 3; k++) {
            float v = im->p[4 * i + k];
            im->p[4 * i + k] = rintf((v < 0 ? 0 : v > 1 ? 1 : v) * q) / q;
        }
}

// Mean |luma(a) - luma(b)| (Rec.709 weights on the coded values), 0..1.
static double fgt_mean_dy(const FGTImg *a, const FGTImg *b)
{
    double s = 0;
    size_t n = (size_t)a->w * a->h;
    for (size_t i = 0; i < n; i++) s += fabs(fgt_luma(a->p + 4 * i) - fgt_luma(b->p + 4 * i));
    return s / (double)n;
}

static inline int fgt_mirror(int i, int n)
{
    int p = 2 * n;
    i %= p;
    if (i < 0) i += p;
    return i < n ? i : p - 1 - i;
}

static double fgt_sinc(double x)
{
    if (fabs(x) < 1e-12) return 1;
    x *= M_PI;
    return sin(x) / x;
}

// Lanczos-3 taps at source position s (pixel centres on integers); exact at whole pixels.
typedef struct { int base; float w[6]; } FGTTaps;
static FGTTaps fgt_taps(double s)
{
    FGTTaps t;
    double r = floor(s + 0.5);
    memset(t.w, 0, sizeof t.w);
    if (fabs(s - r) < 1e-9) {
        t.base = (int)r - 2;
        t.w[2] = 1;
        return t;
    }
    double w[6], sum = 0;
    t.base = (int)floor(s) - 2;
    for (int k = 0; k < 6; k++) {
        double d = fabs(s - (t.base + k));
        w[k] = d < 3 ? fgt_sinc(d) * fgt_sinc(d / 3) : 0;
        sum += w[k];
    }
    for (int k = 0; k < 6; k++) t.w[k] = (float)(w[k] / sum);
    return t;
}

// dst(x, y) = src at (sx[x], sy[y]): Lanczos-3, separable, the source mirrored
// past its edges (the canvas the pans move over), clamped to 0..1.
static void fgt_resample(const FGTImg *src, FGTImg *dst, const double *sx, const double *sy)
{
    int W = dst->w, H = dst->h, r0 = INT_MAX, r1 = INT_MIN;
    FGTTaps *tx = malloc(sizeof *tx * (size_t)W), *ty = malloc(sizeof *ty * (size_t)H);
    for (int x = 0; x < W; x++) tx[x] = fgt_taps(sx[x]);
    for (int y = 0; y < H; y++) {
        ty[y] = fgt_taps(sy[y]);
        if (ty[y].base < r0) r0 = ty[y].base;
        if (ty[y].base + 5 > r1) r1 = ty[y].base + 5;
    }
    int nr = r1 - r0 + 1;
    float *tmp = malloc(sizeof(float) * 4 * (size_t)W * (size_t)nr);
    for (int r = 0; r < nr; r++) {
        const float *row = fgt_px(src, 0, fgt_mirror(r0 + r, src->h));
        float *o = tmp + (size_t)r * W * 4;
        for (int x = 0; x < W; x++) {
            float a[3] = {0, 0, 0};
            for (int k = 0; k < 6; k++) {
                float w = tx[x].w[k];
                if (w == 0) continue;
                const float *s = row + (size_t)fgt_mirror(tx[x].base + k, src->w) * 4;
                a[0] += w * s[0], a[1] += w * s[1], a[2] += w * s[2];
            }
            o[4 * x] = a[0], o[4 * x + 1] = a[1], o[4 * x + 2] = a[2], o[4 * x + 3] = 1;
        }
    }
    for (int y = 0; y < H; y++) {
        float *d = fgt_px(dst, 0, y);
        for (int x = 0; x < W; x++) {
            float a[3] = {0, 0, 0};
            for (int k = 0; k < 6; k++) {
                float w = ty[y].w[k];
                if (w == 0) continue;
                const float *s = tmp + ((size_t)(ty[y].base + k - r0) * W + x) * 4;
                a[0] += w * s[0], a[1] += w * s[1], a[2] += w * s[2];
            }
            for (int k = 0; k < 3; k++) d[4 * x + k] = a[k] < 0 ? 0 : a[k] > 1 ? 1 : a[k];
            d[4 * x + 3] = 1;
        }
    }
    free(tmp);
    free(tx);
    free(ty);
}

// Shrinks with a box filter: dst pixel x covers source [(x + ox) / s, (x + ox + 1) / s),
// so a 2x nearest-upscaled window capture of the plane gives the plane back exactly.
static void fgt_area(const FGTImg *src, FGTImg *dst, double s, double ox, double oy)
{
    FGTImg tmp = fgt_img(dst->w, src->h);
    for (int y = 0; y < src->h; y++)
        for (int x = 0; x < dst->w; x++) {
            double a = (x + ox) / s, b = (x + ox + 1) / s, acc[3] = {0, 0, 0};
            for (int j = (int)floor(a); j < (int)ceil(b); j++) {
                double w = fmin(b, j + 1.0) - fmax(a, (double)j);
                if (w <= 0) continue;
                const float *p = fgt_px(src, j < 0 ? 0 : j >= src->w ? src->w - 1 : j, y);
                for (int k = 0; k < 3; k++) acc[k] += w * p[k];
            }
            float *d = fgt_px(&tmp, x, y);
            for (int k = 0; k < 3; k++) d[k] = (float)(acc[k] / (b - a));
            d[3] = 1;
        }
    for (int y = 0; y < dst->h; y++) {
        double a = (y + oy) / s, b = (y + oy + 1) / s;
        for (int x = 0; x < dst->w; x++) {
            double acc[3] = {0, 0, 0};
            for (int j = (int)floor(a); j < (int)ceil(b); j++) {
                double w = fmin(b, j + 1.0) - fmax(a, (double)j);
                if (w <= 0) continue;
                const float *p = fgt_px(&tmp, x, j < 0 ? 0 : j >= tmp.h ? tmp.h - 1 : j);
                for (int k = 0; k < 3; k++) acc[k] += w * p[k];
            }
            float *d = fgt_px(dst, x, y);
            for (int k = 0; k < 3; k++) d[k] = (float)(acc[k] / (b - a));
            d[3] = 1;
        }
    }
    fgt_free(&tmp);
}

// Loads an image as the 1280x720 frame: the --crop rectangle first, then scaled
// to cover 1280x720 (box filter when shrinking, Lanczos when enlarging) and
// centre-cropped. The pixels are taken in the image's own colour space, as coded.
static int fgt_load(const char *path, FGTImg *out, char *desc, size_t descn)
{
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageSourceRef src = url ? CGImageSourceCreateWithURL(url, NULL) : NULL;
    CGImageRef im = src ? CGImageSourceCreateImageAtIndex(src, 0, NULL) : NULL;
    if (url) CFRelease(url);
    if (src) CFRelease(src);
    if (!im) {
        fprintf(stderr, "framegen-test: cannot read %s\n", path);
        return 0;
    }
    int iw = (int)CGImageGetWidth(im), ih = (int)CGImageGetHeight(im);
    int cx = 0, cy = 0, cw = iw, ch = ih;
    if (fgt_opt.has_crop) {
        cx = fgt_opt.crop[0], cy = fgt_opt.crop[1], cw = fgt_opt.crop[2], ch = fgt_opt.crop[3];
        if (cx < 0 || cy < 0 || cw < 16 || ch < 16 || cx + cw > iw || cy + ch > ih) {
            fprintf(stderr, "framegen-test: --crop %d,%d,%d,%d does not fit %s (%dx%d)\n", cx, cy, cw, ch, path, iw, ih);
            CGImageRelease(im);
            return 0;
        }
    }
    uint8_t *px = calloc((size_t)iw * (size_t)ih, 4);
    CGColorSpaceRef cs = CGImageGetColorSpace(im);
    CGContextRef ctx = NULL;
    if (cs && CGColorSpaceGetModel(cs) == kCGColorSpaceModelRGB)
        ctx = CGBitmapContextCreate(px, (size_t)iw, (size_t)ih, 8, (size_t)iw * 4, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    if (!ctx) {
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        ctx = CGBitmapContextCreate(px, (size_t)iw, (size_t)ih, 8, (size_t)iw * 4, srgb, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
        CGColorSpaceRelease(srgb);
    }
    if (!ctx) {
        fprintf(stderr, "framegen-test: cannot decode %s\n", path);
        CGImageRelease(im);
        free(px);
        return 0;
    }
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), im);
    CGContextRelease(ctx);
    CGImageRelease(im);
    FGTImg c = fgt_img(cw, ch);
    for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++) {
            const uint8_t *s = px + ((size_t)(cy + y) * (size_t)iw + (size_t)(cx + x)) * 4;
            float *d = fgt_px(&c, x, y);
            d[0] = s[0] / 255.0f, d[1] = s[1] / 255.0f, d[2] = s[2] / 255.0f, d[3] = 1;
        }
    free(px);
    desc[0] = 0;
    fgt_cat(desc, descn, "%dx%d", iw, ih);
    if (fgt_opt.has_crop) fgt_cat(desc, descn, ", crop %d,%d %dx%d", cx, cy, cw, ch);
    if (cw == FGT_W && ch == FGT_H) {
        *out = c;
        fgt_cat(desc, descn, ", used as is");
        return 1;
    }
    double s = fmax((double)FGT_W / cw, (double)FGT_H / ch), ox = (cw * s - FGT_W) / 2, oy = (ch * s - FGT_H) / 2;
    *out = fgt_img(FGT_W, FGT_H);
    if (s < 1) {
        fgt_area(&c, out, s, ox, oy);
    } else {
        static double sx[FGT_W], sy[FGT_H];
        for (int x = 0; x < FGT_W; x++) sx[x] = (x + ox + 0.5) / s - 0.5;
        for (int y = 0; y < FGT_H; y++) sy[y] = (y + oy + 0.5) / s - 0.5;
        fgt_resample(&c, out, sx, sy);
    }
    fgt_cat(desc, descn, ", scaled by %.4f%s to %dx%d", s, ox > 0.01 || oy > 0.01 ? " and centre-cropped" : "", FGT_W, FGT_H);
    fgt_free(&c);
    return 1;
}

// ---------------------------------------------------------------- the HUD (case hud40)

// FGT_W x FGT_H: 0 none, 1 white, 2 black, 3 grey. The overlay is drawn
// unchanged into every frame, so FGSynth must give those pixels back as they are.
static uint8_t *fgt_hud, *fgt_hud_near;  // near: dilated by 6 px (left out of the flow error)
static uint32_t fgt_seed;
static uint32_t fgt_rand(void) { return (fgt_seed = fgt_seed * 1664525u + 1013904223u) >> 8; }

static void fgt_fill(uint8_t *m, int x, int y, int w, int h, uint8_t v)
{
    for (int j = y < 0 ? 0 : y; j < y + h && j < FGT_H; j++)
        for (int i = x < 0 ? 0 : x; i < x + w && i < FGT_W; i++) m[(size_t)j * FGT_W + i] = v;
}

static void fgt_frame(uint8_t *m, int x, int y, int w, int h, int th)
{
    fgt_fill(m, x, y, w, th, 1);
    fgt_fill(m, x, y + h - th, w, th, 1);
    fgt_fill(m, x, y, th, h, 1);
    fgt_fill(m, x + w - th, y, th, h, 1);
}

// A text-like glyph in a 10x16 cell: two to four 2 px strokes of a segment display.
static void fgt_glyph(uint8_t *m, int x, int y)
{
    int n = 2 + (int)(fgt_rand() % 3);
    for (int i = 0; i < n; i++) switch (fgt_rand() % 10) {
        case 0: fgt_fill(m, x, y, 10, 2, 1); break;
        case 1: fgt_fill(m, x, y + 7, 10, 2, 1); break;
        case 2: fgt_fill(m, x, y + 14, 10, 2, 1); break;
        case 3: fgt_fill(m, x, y, 2, 8, 1); break;
        case 4: fgt_fill(m, x, y + 8, 2, 8, 1); break;
        case 5: fgt_fill(m, x + 8, y, 2, 8, 1); break;
        case 6: fgt_fill(m, x + 8, y + 8, 2, 8, 1); break;
        case 7: fgt_fill(m, x + 4, y, 2, 16, 1); break;
        case 8: for (int k = 0; k < 16; k++) fgt_fill(m, x + 8 - k * 8 / 15, y + k, 2, 1, 1); break;
        default: for (int k = 0; k < 16; k++) fgt_fill(m, x + k * 8 / 15, y + k, 2, 1, 1); break;
        }
}

static void fgt_text(uint8_t *m, int x, int y, int n)
{
    for (int i = 0; i < n; i++)
        if (fgt_rand() % 7) fgt_glyph(m, x + 14 * i, y);  // now and then a space
}

static void fgt_dilate(const uint8_t *in, uint8_t *out, int r)
{
    uint8_t *tmp = calloc((size_t)FGT_W * FGT_H, 1);
    for (int y = 0; y < FGT_H; y++)
        for (int x = 0; x < FGT_W; x++)
            if (in[(size_t)y * FGT_W + x])
                for (int d = -r; d <= r; d++)
                    if (x + d >= 0 && x + d < FGT_W) tmp[(size_t)y * FGT_W + x + d] = 1;
    for (int y = 0; y < FGT_H; y++)
        for (int x = 0; x < FGT_W; x++)
            if (tmp[(size_t)y * FGT_W + x])
                for (int d = -r; d <= r; d++)
                    if (y + d >= 0 && y + d < FGT_H) out[(size_t)(y + d) * FGT_W + x] = 1;
    free(tmp);
}

static void fgt_make_hud(void)
{
    uint8_t *m = calloc((size_t)FGT_W * FGT_H, 1);
    fgt_seed = 0x5eedu;
    fgt_frame(m, 40, 56, 240, 18, 2);  // top left: a health bar, 65 % white, the rest grey
    fgt_fill(m, 42, 58, 153, 14, 1);
    fgt_fill(m, 195, 58, 83, 14, 3);
    fgt_text(m, FGT_W - 40 - 7 * 14, 57, 7);  // top right: a score
    fgt_frame(m, 40, 516, 124, 124, 2);       // bottom left: a map with a cross and a marker
    fgt_fill(m, 101, 518, 1, 120, 1);
    fgt_fill(m, 42, 577, 120, 1, 1);
    fgt_fill(m, 98, 574, 7, 7, 1);
    fgt_text(m, FGT_W - 40 - 8 * 14, 586, 8);  // bottom right: ammo, two lines
    fgt_text(m, FGT_W - 40 - 5 * 14, 608, 5);
    fgt_text(m, FGT_W / 2 - 26 * 7, 614, 26);  // bottom centre: a two-line subtitle
    fgt_text(m, FGT_W / 2 - 18 * 7, 636, 18);
    uint8_t *c = malloc((size_t)FGT_W * FGT_H);  // a black 1 px edge around all of it
    memcpy(c, m, (size_t)FGT_W * FGT_H);
    for (int y = 0; y < FGT_H; y++)
        for (int x = 0; x < FGT_W; x++) {
            if (c[(size_t)y * FGT_W + x]) continue;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && xx < FGT_W && yy >= 0 && yy < FGT_H && c[(size_t)yy * FGT_W + xx] & 1) m[(size_t)y * FGT_W + x] = 2;
                }
        }
    free(c);
    fgt_fill(m, 0, 0, FGT_W, 40, 2);  // letterbox bars
    fgt_fill(m, 0, FGT_H - 40, FGT_W, 40, 2);
    fgt_hud = m;
    fgt_hud_near = calloc((size_t)FGT_W * FGT_H, 1);
    fgt_dilate(m, fgt_hud_near, 6);
}

static void fgt_draw_hud(FGTImg *im)
{
    for (size_t i = 0, n = (size_t)FGT_W * FGT_H; i < n; i++)
        if (fgt_hud[i]) {
            float v = fgt_hud[i] == 1 ? 1.0f : fgt_hud[i] == 2 ? 0.0f : 0.5f;
            im->p[4 * i] = im->p[4 * i + 1] = im->p[4 * i + 2] = v;
        }
}

// ---------------------------------------------------------------- the cases

typedef struct {
    char stem[96];
    FGTImg base;    // the 1280x720 frame
    int psx, psy;   // where the patch is cut from
    int qa, qb;     // the cut's quadrants (0 top left, 1 top right, 2 bottom left, 3 bottom right)
    FGTImg cut[2];  // the cut's prev and curr: those quadrants scaled 2x
} FGTScene;
static const char *const fgt_qname[4] = {"top left", "top right", "bottom left", "bottom right"};

static void fgt_scene(FGTScene *sc)
{
    // The patch comes from the most textured 200x150 block clear of its path.
    static const int xs[] = {40, 240, 440, 640, 840, 1040}, ys[] = {40, 285, 530};
    double best = -1;
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 3; b++) {
            int x0 = xs[a], y0 = ys[b];
            if (x0 < FGT_PX0 + 90 + FGT_PW + 8 && x0 + FGT_PW > FGT_PX0 - 8 && y0 < FGT_PY0 + FGT_PH + 8 && y0 + FGT_PH > FGT_PY0 - 8)
                continue;
            double g = 0;
            for (int y = y0; y < y0 + FGT_PH - 1; y++)
                for (int x = x0; x < x0 + FGT_PW - 1; x++) {
                    double l = fgt_luma(fgt_px(&sc->base, x, y));
                    g += fabs(fgt_luma(fgt_px(&sc->base, x + 1, y)) - l) + fabs(fgt_luma(fgt_px(&sc->base, x, y + 1)) - l);
                }
            if (g > best) best = g, sc->psx = x0, sc->psy = y0;
        }
    // The cut: the two quadrants whose luma differs most, each scaled 2x.
    best = -1;
    for (int a = 0; a < 4; a++)
        for (int b = a + 1; b < 4; b++) {
            double s = 0;
            for (int y = 0; y < FGT_H / 2; y++)
                for (int x = 0; x < FGT_W / 2; x++)
                    s += fabs(fgt_luma(fgt_px(&sc->base, (a & 1) * FGT_W / 2 + x, (a >> 1) * FGT_H / 2 + y)) -
                              fgt_luma(fgt_px(&sc->base, (b & 1) * FGT_W / 2 + x, (b >> 1) * FGT_H / 2 + y)));
            if (s > best) best = s, sc->qa = a, sc->qb = b;
        }
    static double sx[FGT_W], sy[FGT_H];
    for (int i = 0; i < 2; i++) {
        int q = i ? sc->qb : sc->qa;
        for (int x = 0; x < FGT_W; x++) sx[x] = (q & 1) * FGT_W / 2 + (x + 0.5) / 2 - 0.5;
        for (int y = 0; y < FGT_H; y++) sy[y] = (q >> 1) * FGT_H / 2 + (y + 0.5) / 2 - 0.5;
        sc->cut[i] = fgt_img(FGT_W, FGT_H);
        fgt_resample(&sc->base, &sc->cut[i], sx, sy);
    }
}

// The case's frame at time t: 0 is prev, 1 curr, others the ground truth (the
// same motion, continued past curr for t > 1). Not yet quantized.
static void fgt_render(const FGTCase *c, const FGTScene *sc, double t, FGTImg *out)
{
    static double sx[FGT_W], sy[FGT_H];
    size_t bytes = (size_t)FGT_W * FGT_H * 4 * sizeof(float);
    switch (c->kind) {
    case FGT_PAN:
    case FGT_HUDPAN:
        // A window over the mirrored canvas, moving against the motion; over
        // t = 0..1.5 it stays centred on the image (+0.75 to -0.75 of the motion).
        for (int x = 0; x < FGT_W; x++) sx[x] = x + c->mx * (0.75 - t);
        for (int y = 0; y < FGT_H; y++) sy[y] = y + c->my * (0.75 - t);
        fgt_resample(&sc->base, out, sx, sy);
        if (c->kind == FGT_HUDPAN) fgt_draw_hud(out);
        break;
    case FGT_PATCH: {
        memcpy(out->p, sc->base.p, bytes);
        int px = FGT_PX0 + (int)lround(t * c->mx), py = FGT_PY0 + (int)lround(t * c->my);
        for (int y = 0; y < FGT_PH; y++)
            memcpy(fgt_px(out, px, py + y), fgt_px(&sc->base, sc->psx, sc->psy + y), FGT_PW * 4 * sizeof(float));
        break;
    }
    case FGT_ZOOM: {
        double s = 1 + c->zoom * t, cx = (FGT_W - 1) / 2.0, cy = (FGT_H - 1) / 2.0;
        for (int x = 0; x < FGT_W; x++) sx[x] = cx + (x - cx) / s;
        for (int y = 0; y < FGT_H; y++) sy[y] = cy + (y - cy) / s;
        fgt_resample(&sc->base, out, sx, sy);
        break;
    }
    case FGT_CUT: memcpy(out->p, sc->cut[t <= 0.5 ? 0 : 1].p, bytes); break;  // the nearer real frame
    case FGT_STILL: memcpy(out->p, sc->base.p, bytes); break;
    }
}

static int fgt_in_patch(const FGTCase *c, double t, int x, int y)
{
    int px = FGT_PX0 + (int)lround(t * c->mx), py = FGT_PY0 + (int)lround(t * c->my);
    return x >= px && x < px + FGT_PW && y >= py && y < py + FGT_PH;
}

// The known motion of the flow block whose footprint is [x0, x0 + s) x [y0,
// y0 + s): forward (dir 0, at prev positions) or backward (dir 1, at curr
// positions), in pixels. Returns the block's class: 0 left out (occluded, at a
// motion edge, near the HUD, a cut), 1 background, 2 the moving patch.
static int fgt_truth(const FGTCase *c, int dir, int x0, int y0, int s, float *fx, float *fy)
{
    double sg = dir ? -1 : 1;
    *fx = *fy = 0;
    switch (c->kind) {
    case FGT_HUDPAN:
        for (int y = y0; y < y0 + s && y < FGT_H; y++)
            for (int x = x0; x < x0 + s && x < FGT_W; x++)
                if (fgt_hud_near[(size_t)y * FGT_W + x]) return 0;
        // fall through
    case FGT_PAN:
        *fx = (float)(sg * c->mx), *fy = (float)(sg * c->my);
        return 1;
    case FGT_PATCH: {
        int r[2][4], any[2], in[2];
        for (int i = 0; i < 2; i++) {
            r[i][0] = FGT_PX0 + i * (int)c->mx, r[i][1] = FGT_PY0 + i * (int)c->my, r[i][2] = FGT_PW, r[i][3] = FGT_PH;
            any[i] = x0 < r[i][0] + r[i][2] && x0 + s > r[i][0] && y0 < r[i][1] + r[i][3] && y0 + s > r[i][1];
            in[i] = x0 >= r[i][0] && x0 + s <= r[i][0] + r[i][2] && y0 >= r[i][1] && y0 + s <= r[i][1] + r[i][3];
        }
        if (in[dir]) {
            *fx = (float)(sg * c->mx), *fy = (float)(sg * c->my);
            return 2;
        }
        return any[0] || any[1] ? 0 : 1;
    }
    case FGT_ZOOM: {
        double cx = (FGT_W - 1) / 2.0, cy = (FGT_H - 1) / 2.0, k = dir ? 1 / (1 + c->zoom) - 1 : c->zoom;
        *fx = (float)((x0 + (s - 1) / 2.0 - cx) * k), *fy = (float)((y0 + (s - 1) / 2.0 - cy) * k);
        return 1;
    }
    case FGT_CUT: return 0;
    case FGT_STILL: return 1;
    }
    return 0;
}

// Border margins of the flow error: 16 px plus the largest motion on that axis
// (content that leaves the frame has no match).
static void fgt_margins(const FGTCase *c, int *mx, int *my)
{
    double ax = 0, ay = 0;
    if (c->kind == FGT_PAN || c->kind == FGT_HUDPAN) ax = fabs(c->mx), ay = fabs(c->my);
    if (c->kind == FGT_ZOOM) ax = c->zoom * FGT_W / 2, ay = c->zoom * FGT_H / 2;
    *mx = 16 + (int)ceil(ax), *my = 16 + (int)ceil(ay);
}

// ---------------------------------------------------------------- GPU

// FGFlow fed the known motion instead of measuring it, so FGSynth can be judged alone.
@interface FGTOracleFlow : FGFlow
- (instancetype)initOracleWithDevice:(id<MTLDevice>)device width:(NSUInteger)w height:(NSUInteger)h scale:(NSUInteger)s;
@end

@implementation FGTOracleFlow {
    id<MTLTexture> _ofw, _obw, _ocf;
    NSUInteger _ow, _oh, _os;
}
- (instancetype)initOracleWithDevice:(id<MTLDevice>)device width:(NSUInteger)w height:(NSUInteger)h scale:(NSUInteger)s
{
    if (!(self = [super init])) return nil;
    _os = s, _ow = (w + s - 1) / s, _oh = (h + s - 1) / s;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:_ow height:_oh mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    _ofw = [device newTextureWithDescriptor:d];
    _obw = [device newTextureWithDescriptor:d];
    d.pixelFormat = MTLPixelFormatR16Float;
    _ocf = [device newTextureWithDescriptor:d];
    return _ofw && _obw && _ocf ? self : nil;
}
- (NSUInteger)flowWidth { return _ow; }
- (NSUInteger)flowHeight { return _oh; }
- (NSUInteger)flowScale { return _os; }
- (id<MTLTexture>)forward { return _ofw; }
- (id<MTLTexture>)backward { return _obw; }
- (id<MTLTexture>)confidence { return _ocf; }
- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
{
    (void)cb, (void)prev, (void)curr;
    return YES;
}
@end

static id<MTLDevice> fgt_dev;
static id<MTLCommandQueue> fgt_queue;
static FGFlow *fgt_flow;
static FGSynth *fgt_si, *fgt_se;  // interpolating (t < 1) and extrapolating (t > 1)
static FGMetalFX *fgt_mfx;
static BOOL fgt_mfx_supported;
static FGTOracleFlow *fgt_oracle;
static id<MTLTexture> fgt_outtex[FGT_NV][FGT_NT];  // generated frames, RGBA16Float
static id<MTLBuffer> fgt_nan;                      // RGBA16Float NaNs: every output is filled with it first
static NSMutableArray *fgt_kept;

// FGFlow may keep the pyramid of the texture it last had as curr, to reuse it
// when that texture comes back as prev (the history ring). A texture freed here
// could come back at the same address with other content, so the last few are kept.
static void fgt_keep(id<MTLTexture> t)
{
    if (t) [fgt_kept addObject:t];
    while (fgt_kept.count > 6) [fgt_kept removeObjectAtIndex:0];
}

static int fgt_wait(id<MTLCommandBuffer> cb, const char *what)
{
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return 1;
    fgt_problem("gpu-error", "a command buffer failed (%s): %s", what, cb.error ? cb.error.localizedDescription.UTF8String : "no error given");
    return 0;
}

static NSUInteger fgt_bpr(NSUInteger w, NSUInteger bpp) { return (w * bpp + 255) & ~(NSUInteger)255; }

// A private, read-only texture like the plane's history copies, holding `im`.
static id<MTLTexture> fgt_upload(const FGTImg *im, const FGTFormat *f)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f->pf width:(NSUInteger)im->w height:(NSUInteger)im->h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [fgt_dev newTextureWithDescriptor:d];
    NSUInteger bpr = (NSUInteger)im->w * 4;
    id<MTLBuffer> b = [fgt_dev newBufferWithLength:bpr * (NSUInteger)im->h options:MTLResourceStorageModeShared];
    if (!t || !b.contents) {
        fgt_problem("upload", "cannot allocate plane texture or upload buffer");
        return nil;
    }
    uint8_t *p8 = b.contents;
    uint32_t *p32 = b.contents;
    for (size_t i = 0, n = (size_t)im->w * im->h; i < n; i++) {
        const float *s = im->p + 4 * i;
        if (f->bits == 8) {
            for (int k = 0; k < 3; k++) p8[4 * i + k] = (uint8_t)lrintf(s[k] * 255);
            p8[4 * i + 3] = 255;
        } else {
            p32[i] = (uint32_t)lrintf(s[0] * 1023) | (uint32_t)lrintf(s[1] * 1023) << 10 | (uint32_t)lrintf(s[2] * 1023) << 20 | 3u << 30;
        }
    }
    id<MTLCommandBuffer> cb = [fgt_queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bpr * (NSUInteger)im->h
           sourceSize:MTLSizeMake((NSUInteger)im->w, (NSUInteger)im->h, 1) toTexture:t destinationSlice:0 destinationLevel:0
    destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e endEncoding];
    [cb commit];
    fgt_wait(cb, "upload");
    return t;
}

static id<MTLBuffer> fgt_read(id<MTLBlitCommandEncoder> e, id<MTLTexture> t, NSUInteger bpp)
{
    NSUInteger bpr = fgt_bpr(t.width, bpp);
    id<MTLBuffer> b = [fgt_dev newBufferWithLength:bpr * t.height options:MTLResourceStorageModeShared];
    if (!b || !e) {
        fgt_problem("readback", "cannot allocate readback buffer or blit encoder");
        return nil;
    }
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(t.width, t.height, 1)
              toBuffer:b destinationOffset:0 destinationBytesPerRow:bpr destinationBytesPerImage:bpr * t.height];
    return b;
}

// A generated frame read back, clamped to 0..1; *bad counts pixels that were
// not finite (left at the NaN fill: not written).
static FGTImg fgt_from_half(id<MTLBuffer> b, int *bad)
{
    FGTImg im = fgt_img(FGT_W, FGT_H);
    NSUInteger bpr = fgt_bpr(FGT_W, 8);
    *bad = 0;
    for (int y = 0; y < FGT_H; y++) {
        const __fp16 *s = (const __fp16 *)((const char *)b.contents + (size_t)y * bpr);
        float *d = fgt_px(&im, 0, y);
        for (int x = 0; x < FGT_W; x++) {
            int nf = 0;
            for (int k = 0; k < 3; k++) {
                float v = s[4 * x + k];
                if (!isfinite(v)) nf = 1, v = 0;
                d[4 * x + k] = v < 0 ? 0 : v > 1 ? 1 : v;
            }
            d[4 * x + 3] = 1;
            *bad += nf;
        }
    }
    return im;
}

// Do FGFlow's fields match fg-api.sh (RG16Float, ceil(w / s) x ceil(h / s), s = flow_scale)?
static int fgt_flow_contract(void)
{
    NSUInteger s = (NSUInteger)fgt_set.flow_scale, fw = (FGT_W + s - 1) / s, fh = (FGT_H + s - 1) / s;
    char why[200] = "";
    id<MTLTexture> f = fgt_flow.forward, b = fgt_flow.backward, c = fgt_flow.confidence;
    if (fgt_flow.flowScale != s) snprintf(why, sizeof why, "flowScale %lu, flow_scale %lu", (unsigned long)fgt_flow.flowScale, (unsigned long)s);
    else if (fgt_flow.flowWidth != fw || fgt_flow.flowHeight != fh)
        snprintf(why, sizeof why, "flowWidth x flowHeight %lux%lu, not %lux%lu", (unsigned long)fgt_flow.flowWidth, (unsigned long)fgt_flow.flowHeight, (unsigned long)fw, (unsigned long)fh);
    else if (!f || !b) snprintf(why, sizeof why, "forward or backward is nil after an encode");
    else if (f.pixelFormat != MTLPixelFormatRG16Float || b.pixelFormat != MTLPixelFormatRG16Float) snprintf(why, sizeof why, "forward or backward is not RG16Float");
    else if (f.width != fw || f.height != fh || b.width != fw || b.height != fh) snprintf(why, sizeof why, "forward or backward is not %lux%lu", (unsigned long)fw, (unsigned long)fh);
    else if (c && (c.pixelFormat != MTLPixelFormatR16Float || c.width != fw || c.height != fh)) snprintf(why, sizeof why, "confidence is not R16Float %lux%lu", (unsigned long)fw, (unsigned long)fh);
    if (!why[0]) return 1;
    fgt_problem("flow-contract", "FGFlow's fields break the contract: %s", why);
    return 0;
}

// Fills the oracle with the case's motion at each block's centre pixel;
// confidence 0 where the patch covers or uncovers, and everywhere on a cut.
static void fgt_fill_oracle(const FGTCase *c)
{
    NSUInteger fw = fgt_oracle.flowWidth, fh = fgt_oracle.flowHeight;
    int s = (int)fgt_oracle.flowScale;
    __fp16 *f = malloc(fw * fh * 2 * sizeof(__fp16)), *b = malloc(fw * fh * 2 * sizeof(__fp16)), *cf = malloc(fw * fh * sizeof(__fp16));
    double cx = (FGT_W - 1) / 2.0, cy = (FGT_H - 1) / 2.0;
    for (int j = 0; j < (int)fh; j++)
        for (int i = 0; i < (int)fw; i++) {
            int px = i * s + s / 2, py = j * s + s / 2;
            if (px >= FGT_W) px = FGT_W - 1;
            if (py >= FGT_H) py = FGT_H - 1;
            double fx = 0, fy = 0, bx = 0, by = 0, conf = 1;
            switch (c->kind) {
            case FGT_HUDPAN:
                if (fgt_hud[(size_t)py * FGT_W + px]) break;
                // fall through
            case FGT_PAN: fx = c->mx, fy = c->my, bx = -c->mx, by = -c->my; break;
            case FGT_PATCH: {
                int in0 = fgt_in_patch(c, 0, px, py), in1 = fgt_in_patch(c, 1, px, py);
                if (in0) fx = c->mx, fy = c->my;
                if (in1) bx = -c->mx, by = -c->my;
                if (in0 != in1) conf = 0;
                break;
            }
            case FGT_ZOOM: {
                double x = i * s + (s - 1) / 2.0 - cx, y = j * s + (s - 1) / 2.0 - cy, k = 1 / (1 + c->zoom) - 1;
                fx = x * c->zoom, fy = y * c->zoom, bx = x * k, by = y * k;
                break;
            }
            case FGT_CUT: conf = 0; break;
            case FGT_STILL: break;
            }
            size_t o = (size_t)j * fw + (size_t)i;
            f[2 * o] = (__fp16)fx, f[2 * o + 1] = (__fp16)fy, b[2 * o] = (__fp16)bx, b[2 * o + 1] = (__fp16)by, cf[o] = (__fp16)conf;
        }
    MTLRegion r = MTLRegionMake2D(0, 0, fw, fh);
    [fgt_oracle.forward replaceRegion:r mipmapLevel:0 withBytes:f bytesPerRow:fw * 4];
    [fgt_oracle.backward replaceRegion:r mipmapLevel:0 withBytes:b bytesPerRow:fw * 4];
    [fgt_oracle.confidence replaceRegion:r mipmapLevel:0 withBytes:cf bytesPerRow:fw * 2];
    free(f);
    free(b);
    free(cf);
}

// Encodes into cb: the NaN fill of the outputs, both FGSynth instances' pair
// work with `flow` and their frames (t < 1 from the interpolating one, t > 1
// from the extrapolating one), FGMetalFX's when `xout`, and a copy of each
// frame into a new shared buffer (out, xout; by t).
static void fgt_encode_frames(id<MTLCommandBuffer> cb, FGFlow *flow, id<MTLTexture> tp, id<MTLTexture> tc, int v,
                              __strong id<MTLBuffer> *out, __strong id<MTLBuffer> *xout, int first, int end, const char *what)
{
    int x = xout && fgt_mfx;
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    for (int k = first; k < end; k++)
        for (int j = 0; j < 1 + x; j++) {
            id<MTLTexture> t = fgt_outtex[j ? FGT_MFX : v][k];
            [e copyFromBuffer:fgt_nan sourceOffset:0 sourceBytesPerRow:FGT_W * 8 sourceBytesPerImage:FGT_W * FGT_H * 8
                   sourceSize:MTLSizeMake(FGT_W, FGT_H, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    [e endEncoding];
    BOOL pair[2] = {NO, NO};
    for (int i = 0; i < 2; i++) {
        FGSynth *s = i ? fgt_se : fgt_si;
        if (!s) continue;
        pair[i] = [s encodePairTo:cb prev:tp curr:tc flow:flow];
        if (!pair[i]) fgt_problem("synth-pair", "FGSynth encodePairTo returned NO (%s, %s instance)", what, i ? "extrapolating" : "interpolating");
    }
    for (int k = first; k < end; k++) {
        int ex = fgt_t[k] > 1;
        FGSynth *s = ex ? fgt_se : fgt_si;
        if (!s || !pair[ex]) continue;
        if (![s encodeFrameTo:cb t:(float)fgt_t[k] output:fgt_outtex[v][k]]) {
            fgt_problem("synth-frame", "FGSynth encodeFrameTo returned NO (%s, t=%.3f)", what, fgt_t[k]);
            continue;
        }
        id<MTLBlitCommandEncoder> r = [cb blitCommandEncoder];
        out[k] = fgt_read(r, fgt_outtex[v][k], 8);
        [r endEncoding];
    }
    if (!x) return;
    id<MTLBuffer> stats = pair[0] ? fgt_si.stats : pair[1] ? fgt_se.stats : nil;
    if (!stats || ![fgt_mfx encodePairTo:cb prev:tp curr:tc flow:flow stats:stats]) {
        fgt_problem("mfx-pair", "FGMetalFX encodePairTo returned NO (%s)", what);
        return;
    }
    for (int k = first; k < end; k++) {
        if (![fgt_mfx supportsT:(float)fgt_t[k]]) continue;
        if (![fgt_mfx encodeFrameTo:cb t:(float)fgt_t[k] output:fgt_outtex[FGT_MFX][k]]) {
            fgt_problem("mfx-frame", "FGMetalFX encodeFrameTo returned NO (%s, t=%.3f)", what, fgt_t[k]);
            continue;
        }
        id<MTLBlitCommandEncoder> r = [cb blitCommandEncoder];
        xout[k] = fgt_read(r, fgt_outtex[FGT_MFX][k], 8);
        [r endEncoding];
    }
}

static int fgt_read_stats(FGSynth *s, float st[8])
{
    id<MTLBuffer> b = s ? s.stats : nil;
    if (!s) return 0;
    if (!b || b.length < 8 * sizeof(float) || !b.contents) {
        fgt_problem("synth-stats", "FGSynth's stats is nil, shorter than float[8] or not shared");
        return 0;
    }
    memcpy(st, b.contents, 8 * sizeof(float));
    return 1;
}

// ---------------------------------------------------------------- metrics

// PSNR (dB, peak 1) of a against b over RGB, where mask is nonzero (NULL: all);
// *maxd gets the largest absolute difference.
static double fgt_psnr(const FGTImg *a, const FGTImg *b, const uint8_t *mask, double *maxd)
{
    double s = 0, mx = 0;
    size_t n = 0;
    for (size_t i = 0, np = (size_t)a->w * a->h; i < np; i++) {
        if (mask && !mask[i]) continue;
        for (int k = 0; k < 3; k++) {
            double d = fabs((double)a->p[4 * i + k] - b->p[4 * i + k]);
            s += d * d;
            if (d > mx) mx = d;
        }
        n += 3;
    }
    if (maxd) *maxd = mx;
    return !n ? NAN : s == 0 ? INFINITY : 10 * log10((double)n / s);
}

// Mean SSIM of the Rec.709 luma over 8x8 windows at every position.
static double fgt_ssim(const FGTImg *a, const FGTImg *b)
{
    int W = a->w, H = a->h, R = 8;
    size_t n = (size_t)(W + 1) * (H + 1);
    double *sums[5];
    for (int k = 0; k < 5; k++) sums[k] = calloc(n, sizeof(double));
    for (int y = 0; y < H; y++) {
        double r[5] = {0, 0, 0, 0, 0};
        for (int x = 0; x < W; x++) {
            double u = fgt_luma(fgt_px(a, x, y)), v = fgt_luma(fgt_px(b, x, y)), q[5] = {u, v, u * u, v * v, u * v};
            size_t o = (size_t)(y + 1) * (W + 1) + x + 1;
            for (int k = 0; k < 5; k++) r[k] += q[k], sums[k][o] = sums[k][o - (W + 1)] + r[k];
        }
    }
    const double C1 = 1e-4, C2 = 9e-4, area = R * R;
    double sum = 0;
    long cnt = 0;
    for (int y = 0; y + R <= H; y++)
        for (int x = 0; x + R <= W; x++) {
            size_t p00 = (size_t)y * (W + 1) + x, p01 = p00 + R, p10 = p00 + (size_t)R * (W + 1), p11 = p10 + R;
            double m[5];
            for (int k = 0; k < 5; k++) m[k] = (sums[k][p11] - sums[k][p01] - sums[k][p10] + sums[k][p00]) / area;
            double va = m[2] - m[0] * m[0], vb = m[3] - m[1] * m[1], cv = m[4] - m[0] * m[1];
            sum += (2 * m[0] * m[1] + C1) * (2 * cv + C2) / ((m[0] * m[0] + m[1] * m[1] + C1) * (va + vb + C2));
            cnt++;
        }
    for (int k = 0; k < 5; k++) free(sums[k]);
    return cnt ? sum / cnt : NAN;
}

typedef struct { double mean, p95; long n; } FGTStat;
static int fgt_fcmp(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}
static FGTStat fgt_stat(float *v, long n)
{
    FGTStat s = {NAN, NAN, n};
    if (n <= 0) return s;
    double sum = 0;
    for (long i = 0; i < n; i++) sum += v[i];
    qsort(v, (size_t)n, sizeof *v, fgt_fcmp);
    s.mean = sum / n;
    s.p95 = v[(long)floor(0.95 * (n - 1))];
    return s;
}

// End-point error of a field read back (RG16Float) against the known motion,
// over blocks clear of the borders: all, the moving patch, the background.
static void fgt_flow_error(const FGTCase *c, id<MTLBuffer> b, int fw, int fh, int s, int dir, FGTStat *all, FGTStat *obj, FGTStat *bg)
{
    size_t n = (size_t)fw * fh;
    float *va = malloc(n * sizeof(float)), *vo = malloc(n * sizeof(float)), *vb = malloc(n * sizeof(float));
    long na = 0, no = 0, nb = 0, bad = 0;
    int mx, my;
    fgt_margins(c, &mx, &my);
    NSUInteger bpr = fgt_bpr((NSUInteger)fw, 4);
    for (int j = 0; j < fh; j++) {
        const __fp16 *row = (const __fp16 *)((const char *)b.contents + (size_t)j * bpr);
        for (int i = 0; i < fw; i++) {
            int x0 = i * s, y0 = j * s;
            if (x0 < mx || y0 < my || x0 + s > FGT_W - mx || y0 + s > FGT_H - my) continue;
            float tx, ty, ex = row[2 * i], ey = row[2 * i + 1], e = 1e4f;
            int cls = fgt_truth(c, dir, x0, y0, s, &tx, &ty);
            if (!cls) continue;
            if (isfinite(ex) && isfinite(ey)) e = hypotf(ex - tx, ey - ty);
            else bad++;
            va[na++] = e;
            if (cls == 2) vo[no++] = e;
            else vb[nb++] = e;
        }
    }
    if (bad) fgt_problem("flow-nonfinite", "FGFlow's %s field has %ld blocks that are not finite (%s)", dir ? "backward" : "forward", bad, c->name);
    *all = fgt_stat(va, na), *obj = fgt_stat(vo, no), *bg = fgt_stat(vb, nb);
    free(va);
    free(vo);
    free(vb);
}

// ---------------------------------------------------------------- PNGs

static void fgt_write_png(const char *name, const uint8_t *rgba, int w, int h)
{
    char path[1200];
    snprintf(path, sizeof path, "%s/%s", fgt_opt.out, name);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, rgba, (size_t)w * h * 4, NULL);
    CGImageRef im = CGImageCreate((size_t)w, (size_t)h, 8, 32, (size_t)w * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast, dp, NULL, false, kCGRenderingIntentDefault);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageDestinationRef d = url ? CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL) : NULL;
    bool ok = false;
    if (d && im) {
        CGImageDestinationAddImage(d, im, NULL);
        ok = CGImageDestinationFinalize(d);
    }
    if (!ok) fgt_problem("write-png", "cannot write %s", path);
    if (d) CFRelease(d);
    if (url) CFRelease(url);
    if (im) CGImageRelease(im);
    CGDataProviderRelease(dp);
    CGColorSpaceRelease(cs);
}

// Writes a, or |a - b| x 4 when b is given.
static void fgt_png_img(const char *name, const FGTImg *a, const FGTImg *b)
{
    uint8_t *px = malloc((size_t)a->w * a->h * 4);
    for (size_t i = 0, n = (size_t)a->w * a->h; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            float v = b ? 4 * fabsf(a->p[4 * i + k] - b->p[4 * i + k]) : a->p[4 * i + k];
            px[4 * i + k] = (uint8_t)lrintf((v < 0 ? 0 : v > 1 ? 1 : v) * 255);
        }
        px[4 * i + 3] = 255;
    }
    fgt_write_png(name, px, a->w, a->h);
    free(px);
}

// A flow field as colour: hue the direction (right red, down yellow-green,
// left cyan, up violet), saturation the speed (full at `range` px), white still.
// A confidence field (two channels 0) as grey.
static void fgt_png_field(const char *name, id<MTLBuffer> b, int fw, int fh, int channels, double range)
{
    uint8_t *px = malloc((size_t)fw * fh * 4);
    NSUInteger bpr = fgt_bpr((NSUInteger)fw, (NSUInteger)channels * 2);
    for (int j = 0; j < fh; j++) {
        const __fp16 *row = (const __fp16 *)((const char *)b.contents + (size_t)j * bpr);
        for (int i = 0; i < fw; i++) {
            uint8_t *o = px + ((size_t)j * fw + i) * 4;
            o[3] = 255;
            if (channels == 1) {
                float v = row[i];
                o[0] = o[1] = o[2] = isfinite(v) ? (uint8_t)lrintf((v < 0 ? 0 : v > 1 ? 1 : v) * 255) : 0;
                continue;
            }
            float fx = row[2 * i], fy = row[2 * i + 1];
            if (!isfinite(fx) || !isfinite(fy)) {
                o[0] = o[1] = o[2] = 0;
                continue;
            }
            double h = atan2(fy, fx) / (2 * M_PI), sat = fmin(1, hypot(fx, fy) / range), r, g, bl;
            h -= floor(h);
            double hi = floor(h * 6), f = h * 6 - hi, p = 1 - sat, q = 1 - f * sat, t = 1 - (1 - f) * sat;
            switch ((int)hi % 6) {
            case 0: r = 1, g = t, bl = p; break;
            case 1: r = q, g = 1, bl = p; break;
            case 2: r = p, g = 1, bl = t; break;
            case 3: r = p, g = q, bl = 1; break;
            case 4: r = t, g = p, bl = 1; break;
            default: r = 1, g = p, bl = q; break;
            }
            o[0] = (uint8_t)lrint(r * 255), o[1] = (uint8_t)lrint(g * 255), o[2] = (uint8_t)lrint(bl * 255);
        }
    }
    fgt_write_png(name, px, fw, fh);
    free(px);
}

// ---------------------------------------------------------------- one case

typedef struct {
    double psnr[FGT_NV][FGT_NT], ssim[FGT_NV][FGT_NT], hud[FGT_NV][FGT_NT], hudmax[FGT_NV][FGT_NT], maxd[FGT_NV][FGT_NT];
    double rep[FGT_NT], blend[FGT_NT];  // baselines: repeat the last real frame (prev; curr past t = 1), 50/50 blend
    FGTStat fwd, bwd, obj, bg;          // flow error (obj, bg: forward, the patch case)
    float st[8], ste[8];                // FGSynth stats, interpolating and extrapolating instances
    int have_st, have_ste, have_flow, st_oracle;
    double cpu_dy;                      // mean |luma change| prev to curr, measured here
} FGTResult;

typedef struct { char label[128]; FGTResult R[FGT_NC]; } FGTRun;
static FGTRun *fgt_runs;
static int fgt_nruns;

static void fgt_run_case(const FGTScene *sc, const FGTCase *c, const FGTFormat *f, int pngs, FGTResult *R)
{
    memset(R, 0, sizeof *R);
    for (int v = 0; v < FGT_NV; v++)
        for (int k = 0; k < FGT_NT; k++) R->psnr[v][k] = R->ssim[v][k] = R->hud[v][k] = R->hudmax[v][k] = R->maxd[v][k] = NAN;
    R->fwd = R->bwd = R->obj = R->bg = (FGTStat){NAN, NAN, 0};
    FGTImg prev = fgt_img(FGT_W, FGT_H), curr = fgt_img(FGT_W, FGT_H), truth[FGT_NT];
    fgt_render(c, sc, 0, &prev);
    fgt_render(c, sc, 1, &curr);
    fgt_quantize(&prev, f->bits);
    fgt_quantize(&curr, f->bits);
    for (int k = 0; k < FGT_NT; k++) {
        truth[k] = fgt_img(FGT_W, FGT_H);
        fgt_render(c, sc, fgt_t[k], &truth[k]);
        fgt_quantize(&truth[k], f->bits);
    }
    R->cpu_dy = fgt_mean_dy(&prev, &curr);
    id<MTLTexture> tp = fgt_upload(&prev, f), tc = fgt_upload(&curr, f);
    __strong id<MTLBuffer> out[FGT_NV][FGT_NT];
    id<MTLBuffer> rf = nil, rb = nil, rc = nil;
    char what[160];
    snprintf(what, sizeof what, "%s %s %s", sc->stem, f->tag, c->name);

    if (fgt_flow) {  // ours: FGFlow, then FGSynth and FGMetalFX in a later command buffer
        id<MTLCommandBuffer> cb1 = [fgt_queue commandBuffer];
        cb1.label = @"framegen-test flow";
        BOOL ok = [fgt_flow encodeTo:cb1 prev:tp curr:tc];
        [cb1 commit];
        fgt_keep(tp);
        fgt_keep(tc);
        if (!ok) fgt_problem("flow-encode", "FGFlow encodeTo returned NO (%s)", what);
        id<MTLCommandBuffer> cb2 = [fgt_queue commandBuffer];
        cb2.label = @"framegen-test frames";
        if (ok && fgt_flow_contract()) {
            id<MTLBlitCommandEncoder> e = [cb2 blitCommandEncoder];
            rf = fgt_read(e, fgt_flow.forward, 4);
            rb = fgt_read(e, fgt_flow.backward, 4);
            if (fgt_flow.confidence) rc = fgt_read(e, fgt_flow.confidence, 2);
            [e endEncoding];
        }
        if (ok) fgt_encode_frames(cb2, fgt_flow, tp, tc, FGT_OURS, out[FGT_OURS], out[FGT_MFX], 0, FGT_NT, what);
        [cb2 commit];
        int g1 = fgt_wait(cb1, what), g2 = fgt_wait(cb2, what);
        if (g1 && g2 && ok) {
            R->have_flow = rf != nil;
            R->have_st = fgt_read_stats(fgt_si, R->st);
            R->have_ste = fgt_read_stats(fgt_se, R->ste);
        } else {
            rf = rb = rc = nil;
            for (int k = 0; k < FGT_NT; k++) out[FGT_OURS][k] = out[FGT_MFX][k] = nil;
        }
    }
    // FGSynth with the known motion; FGMetalFX too while FGFlow is a stub.
    if ((fgt_si || fgt_se || (!fgt_flow && fgt_mfx)) && fgt_oracle && (fgt_opt.oracle || !fgt_flow)) {
        fgt_fill_oracle(c);
        id<MTLCommandBuffer> cb3 = [fgt_queue commandBuffer];
        cb3.label = @"framegen-test oracle";
        fgt_encode_frames(cb3, fgt_oracle, tp, tc, FGT_ORACLE, out[FGT_ORACLE], fgt_flow ? NULL : out[FGT_MFX], 0, FGT_NT, what);
        [cb3 commit];
        if (fgt_wait(cb3, what)) {
            if (!R->have_st && !R->have_ste) {
                R->have_st = fgt_read_stats(fgt_si, R->st);
                R->have_ste = fgt_read_stats(fgt_se, R->ste);
                R->st_oracle = 1;
            }
        } else {
            for (int k = 0; k < FGT_NT; k++) out[FGT_ORACLE][k] = nil;
        }
    }

    char name[300];
    if (pngs) {
        snprintf(name, sizeof name, "%s-%s-%s-prev.png", sc->stem, f->tag, c->name);
        fgt_png_img(name, &prev, NULL);
        snprintf(name, sizeof name, "%s-%s-%s-curr.png", sc->stem, f->tag, c->name);
        fgt_png_img(name, &curr, NULL);
        double range = c->kind == FGT_ZOOM ? 1.25 * c->zoom * hypot(FGT_W, FGT_H) / 2 : c->kind == FGT_CUT || c->kind == FGT_STILL ? 8 : 1.25 * hypot(c->mx, c->my);
        if (rf) {
            snprintf(name, sizeof name, "%s-%s-%s-flow.png", sc->stem, f->tag, c->name);
            fgt_png_field(name, rf, (int)fgt_flow.flowWidth, (int)fgt_flow.flowHeight, 2, range);
        }
        if (rc) {
            snprintf(name, sizeof name, "%s-%s-%s-confidence.png", sc->stem, f->tag, c->name);
            fgt_png_field(name, rc, (int)fgt_flow.flowWidth, (int)fgt_flow.flowHeight, 1, 1);
        }
    }
    if (R->have_flow && c->kind != FGT_CUT) {
        int s = (int)fgt_flow.flowScale, fw = (int)fgt_flow.flowWidth, fh = (int)fgt_flow.flowHeight;
        FGTStat o2, b2;
        fgt_flow_error(c, rf, fw, fh, s, 0, &R->fwd, &R->obj, &R->bg);
        fgt_flow_error(c, rb, fw, fh, s, 1, &R->bwd, &o2, &b2);
    }

    FGTImg blend = fgt_img(FGT_W, FGT_H);
    for (size_t i = 0, n = (size_t)FGT_W * FGT_H * 4; i < n; i++) blend.p[i] = 0.5f * (prev.p[i] + curr.p[i]);
    double q = (1 << f->bits) - 1;
    for (int k = 0; k < FGT_NT; k++) {
        R->rep[k] = fgt_psnr(fgt_t[k] < 1 ? &prev : &curr, &truth[k], NULL, NULL);
        R->blend[k] = fgt_psnr(&blend, &truth[k], NULL, NULL);
        if (pngs == 2 || (pngs && k == 1)) {
            snprintf(name, sizeof name, "%s-%s-%s-t%.2f-truth.png", sc->stem, f->tag, c->name, fgt_t[k]);
            fgt_png_img(name, &truth[k], NULL);
        }
        for (int v = 0; v < FGT_NV; v++) {
            if (!out[v][k]) continue;
            int bad;
            double md, md2;
            FGTImg g = fgt_from_half(out[v][k], &bad);
            if (bad) fgt_problem("not-written", "%d pixels of a generated frame were not written or not finite (%s, %s, t=%.3f)", bad, what, fgt_vname[v], fgt_t[k]);
            const FGTImg *ref = &truth[k];
            R->psnr[v][k] = fgt_psnr(&g, ref, NULL, &md);
            if (c->kind == FGT_CUT && fgt_t[k] == 0.5) {  // halfway across a cut, either real frame is the nearer
                double p2 = fgt_psnr(&g, &curr, NULL, &md2);
                if (p2 > R->psnr[v][k]) R->psnr[v][k] = p2, md = md2, ref = &curr;
            }
            R->maxd[v][k] = md * q;
            R->ssim[v][k] = fgt_ssim(&g, ref);
            if (c->kind == FGT_HUDPAN) {
                R->hud[v][k] = fgt_psnr(&g, ref, fgt_hud, &md2);
                R->hudmax[v][k] = md2 * q;
            }
            if (pngs == 2 || (pngs && v != FGT_ORACLE && (k == 1 || k == 3))) {
                snprintf(name, sizeof name, "%s-%s-%s-t%.2f-%s.png", sc->stem, f->tag, c->name, fgt_t[k], fgt_vname[v]);
                fgt_png_img(name, &g, NULL);
                snprintf(name, sizeof name, "%s-%s-%s-t%.2f-%s-diff4.png", sc->stem, f->tag, c->name, fgt_t[k], fgt_vname[v]);
                fgt_png_img(name, &g, ref);
            }
            fgt_free(&g);
        }
    }
    fgt_free(&blend);
    fgt_free(&prev);
    fgt_free(&curr);
    for (int k = 0; k < FGT_NT; k++) fgt_free(&truth[k]);
}

static void fgt_print_case(const FGTCase *c, const FGTResult *R)
{
    printf("\n -- %s: %s\n    mean |dY| prev to curr %.4f (measured here)", c->name, c->what, R->cpu_dy);
    if (R->have_st)
        printf("; FGSynth stats%s [0] %.4f [1] %g [2] %.3f [3] %.4f [4..7] %g %g %g %g", R->st_oracle ? " (known motion)" : "", R->st[0], R->st[1],
               R->st[2], R->st[3], R->st[4], R->st[5], R->st[6], R->st[7]);
    if (R->have_ste) printf("; extrapolating [1] %g", R->ste[1]);
    printf("\n");
    if (R->have_flow && c->kind != FGT_CUT) {
        printf("    flow error px: forward mean %.3f p95 %.3f, backward mean %.3f p95 %.3f (%ld blocks)", R->fwd.mean, R->fwd.p95, R->bwd.mean,
               R->bwd.p95, R->fwd.n);
        if (c->kind == FGT_PATCH)
            printf("; forward on the patch mean %.3f p95 %.3f (%ld), background mean %.3f p95 %.3f (%ld)", R->obj.mean, R->obj.p95, R->obj.n,
                   R->bg.mean, R->bg.p95, R->bg.n);
        printf("\n");
    }
    printf("    t       ours   ssim  oracle     mfx  repeat   blend%s\n",
           c->kind == FGT_HUDPAN ? "   hud dB (worst pixel, codes)" : c->kind == FGT_STILL || c->kind == FGT_CUT ? "   largest difference (codes)" : "");
    for (int k = 0; k < FGT_NT; k++) {
        char b[6][16], ss[16] = "-", extra[200] = "";
        if (!isnan(R->ssim[FGT_OURS][k])) snprintf(ss, sizeof ss, "%.4f", R->ssim[FGT_OURS][k]);
        for (int v = 0; v < FGT_NV; v++) {
            char h[16];
            if (c->kind == FGT_HUDPAN && !isnan(R->hud[v][k])) fgt_cat(extra, sizeof extra, "   %s %s (%.0f)", fgt_vname[v], fgt_db(h, R->hud[v][k]), R->hudmax[v][k]);
            if ((c->kind == FGT_STILL || c->kind == FGT_CUT) && !isnan(R->maxd[v][k])) fgt_cat(extra, sizeof extra, "   %s %.1f", fgt_vname[v], R->maxd[v][k]);
        }
        printf("    %.3f %7s %6s %7s %7s %7s %7s%s\n", fgt_t[k], fgt_db(b[0], R->psnr[FGT_OURS][k]), ss, fgt_db(b[1], R->psnr[FGT_ORACLE][k]),
               fgt_db(b[2], R->psnr[FGT_MFX][k]), fgt_db(b[3], R->rep[k]), fgt_db(b[4], R->blend[k]), extra);
    }
}

// ---------------------------------------------------------------- checks of one image and format

static int fgt_case_index(const char *name)
{
    for (int i = 0; i < FGT_NC; i++)
        if (!strcmp(fgt_cases[i].name, name)) return i;
    return 0;
}

// The worst of a variant over cases and t: the pans' margin over the better
// baseline, the HUD's PSNR, the still pair's largest difference, the cut's PSNR
// against the nearer real frame. n: how many frames each saw.
typedef struct { double margin, hud, hudmax, still, cut; int nm, nh, ns, nc, missing; char where[200]; } FGTWorst;
static FGTWorst fgt_worst(const FGTRun *run, int v)
{
    FGTWorst w = {INFINITY, INFINITY, 0, -1, INFINITY, 0, 0, 0, 0, 0, ""};
    for (int ci = 0; ci < FGT_NC; ci++) {
        const FGTCase *c = &fgt_cases[ci];
        const FGTResult *R = &run->R[ci];
        for (int k = 0; k < FGT_NT; k++) {
            double g = R->psnr[v][k];
            if (isnan(g)) {
                if (c->kind == FGT_PAN && v != FGT_MFX) w.missing++;  // FGMetalFX makes some t only
                continue;
            }
            if (c->kind == FGT_PAN) {
                double base = fmax(R->rep[k], R->blend[k]), m = g - base;
                if (!w.nm++ || m < w.margin) {
                    char b[16];
                    w.margin = m;
                    snprintf(w.where, sizeof w.where, "%s t=%.3f: %s dB against %s %.2f", c->name, fgt_t[k], fgt_db(b, g), R->rep[k] >= R->blend[k] ? "repeat" : "blend", base);
                }
            }
            if (c->kind == FGT_HUDPAN) {
                w.nh++;
                w.hud = fmin(w.hud, R->hud[v][k]);
                w.hudmax = fmax(w.hudmax, R->hudmax[v][k]);
            }
            if (c->kind == FGT_STILL) w.ns++, w.still = fmax(w.still, R->maxd[v][k]);
            if (c->kind == FGT_CUT) w.nc++, w.cut = fmin(w.cut, g);
        }
    }
    return w;
}

static void fgt_judge(const FGTRun *run)
{
    const char *L = run->label;
    const FGTResult *cut = &run->R[fgt_case_index("cut")];
    int clear = cut->cpu_dy >= fgt_set.cut;
    for (int pass = 0; pass < 2; pass++) {
        int v = pass ? FGT_MFX : fgt_flow ? FGT_OURS : FGT_ORACLE;
        if (pass && !fgt_mfx) continue;
        if (!pass && !fgt_si && !fgt_se) continue;  // FGSynth is a stub: that check has failed already
        const char *who = v == FGT_MFX ? (fgt_flow ? "FGMetalFX" : "FGMetalFX (known motion: FGFlow is a stub)")
                          : v == FGT_ORACLE ? "FGSynth (known motion: FGFlow is a stub)" : "FGSynth";
        FGTWorst w = fgt_worst(run, v);
        char b[16];
        if (!w.nm && !w.nh && !w.ns && !w.nc) {
            fgt_check(-1, "%s: %s made no frames; its frame checks are skipped", L, who);
            continue;
        }
        if (w.nm || w.missing)
            fgt_check(w.nm && w.margin > 0 && !w.missing, "%s: %s beats repeating the frame and the 50/50 blend in PSNR on the pans at every t (worst margin %+.2f dB, %s)%s",
                      L, who, w.margin, w.where, w.missing ? "; some pan frames are missing" : "");
        if (w.nh)
            fgt_check(w.hud > 40, "%s: %s keeps the static HUD, letterbox and subtitle pixels (hud40): PSNR over them above 40 dB at every t (worst %s dB, worst pixel %.0f codes)",
                      L, who, fgt_db(b, w.hud), w.hudmax);
        if (w.ns) fgt_check(w.still < 0.5, "%s: %s gives the still pair back exactly at every t (largest difference %.2f codes)", L, who, w.still);
        if (w.nc && clear)
            fgt_check(w.cut > 40, "%s: on the scene cut %s copies the nearer real frame (PSNR against it above 40 dB at every t; worst %s dB)", L, who, fgt_db(b, w.cut));
    }
    if (!cut->have_st && !cut->have_ste) return;  // no FGSynth stats: FGSynth is a stub or its stats failed
    if (!clear)
        fgt_check(-1, "%s: the cut pair's mean |dY| %.3f is below the cut setting %.3f, so cut detection is not checked: use an image with more contrast", L,
                  cut->cpu_dy, fgt_set.cut);
    else
        fgt_check((!cut->have_st || cut->st[1] > 0.5f) && (!cut->have_ste || cut->ste[1] > 0.5f),
                  "%s: the scene cut is detected: stats[1] %g interpolating, %g extrapolating (stats[0] %.4f, %.4f measured here)", L,
                  cut->have_st ? cut->st[1] : NAN, cut->have_ste ? cut->ste[1] : NAN, cut->st[0], cut->cpu_dy);
    char which[300] = "";
    for (int ci = 0; ci < FGT_NC; ci++) {
        const FGTResult *R = &run->R[ci];
        if (R == cut) continue;
        if ((R->have_st && R->st[1] > 0.5f) || (R->have_ste && R->ste[1] > 0.5f))
            fgt_cat(which, sizeof which, " %s (stats[0] %.3f)", fgt_cases[ci].name, R->st[0]);
    }
    fgt_check(!which[0], "%s: no other case is taken as a scene cut%s%s", L, which[0] ? ":" : "", which);
}

static void fgt_summary(void)
{
    printf("\n== summary. margin: generated PSNR minus the better baseline's, worst over the pans and t (dB). hud: worst PSNR over the static\n"
           "   pixels (dB). still: largest difference (codes). cut: stats[1] interpolating/extrapolating; false: other cases taken as cuts.\n"
           "   EPE: mean forward flow error (px).\n");
    printf("%-34s %-7s %8s %8s %6s %5s %5s  %s\n", "image and format", "frames", "margin", "hud", "still", "cut", "false", "EPE pan8 pan40 pan120 diag zoom | patch, background");
    for (int r = 0; r < fgt_nruns; r++) {
        const FGTRun *run = &fgt_runs[r];
        for (int pass = 0; pass < 2; pass++) {
            int v = pass ? FGT_MFX : fgt_flow ? FGT_OURS : FGT_ORACLE;
            if (pass && !fgt_mfx) continue;
            FGTWorst w = fgt_worst(run, v);
            char m[16] = "-", h[16], s[16] = "-", cf[16] = "-", nf[8] = "-", epe[160] = "";
            if (w.nm) snprintf(m, sizeof m, "%+.2f", w.margin);
            if (w.ns) snprintf(s, sizeof s, "%.1f", w.still);
            if (!pass) {
                const FGTResult *cu = &run->R[fgt_case_index("cut")];
                int nfalse = 0, nst = 0;
                if (cu->have_st || cu->have_ste) snprintf(cf, sizeof cf, "%g/%g", cu->have_st ? cu->st[1] : NAN, cu->have_ste ? cu->ste[1] : NAN);
                for (int ci = 0; ci < FGT_NC; ci++) {
                    const FGTResult *R = &run->R[ci];
                    if (R == cu || !(R->have_st || R->have_ste)) continue;
                    nst++;
                    nfalse += (R->have_st && R->st[1] > 0.5f) || (R->have_ste && R->ste[1] > 0.5f);
                }
                if (nst) snprintf(nf, sizeof nf, "%d", nfalse);
                static const char *const epe_cases[] = {"pan8", "pan40", "pan120", "pan40diag", "zoom3"};
                for (int i = 0; i < 5; i++) {
                    const FGTResult *R = &run->R[fgt_case_index(epe_cases[i])];
                    fgt_cat(epe, sizeof epe, isnan(R->fwd.mean) ? " -" : " %.2f", R->fwd.mean);
                }
                const FGTResult *P = &run->R[fgt_case_index("patch60")];
                fgt_cat(epe, sizeof epe, isnan(P->obj.mean) ? " | -" : " | %.2f", P->obj.mean);
                fgt_cat(epe, sizeof epe, isnan(P->bg.mean) ? ", -" : ", %.2f", P->bg.mean);
            }
            printf("%-34s %-7s %8s %8s %6s %5s %5s %s\n", pass ? "" : run->label, fgt_vname[v], m, w.nh ? fgt_db(h, w.hud) : "-", s, cf, nf, epe);
        }
    }
}

// ---------------------------------------------------------------- GPU time

static int fgt_dcmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Each stage in a command buffer of its own, waited for: GPUEndTime -
// GPUStartTime, 3 warm-ups, then min / median / max of fgt_opt.reps. The pan40
// frames alternate as prev and curr, as the history ring hands them over.
static void fgt_timing(const FGTScene *sc)
{
    const FGTCase *c = &fgt_cases[fgt_case_index("pan40")];
    FGTImg a = fgt_img(FGT_W, FGT_H), b = fgt_img(FGT_W, FGT_H);
    fgt_render(c, sc, 0, &a);
    fgt_render(c, sc, 1, &b);
    fgt_quantize(&a, 8);
    fgt_quantize(&b, 8);
    id<MTLTexture> A = fgt_upload(&a, &fgt_formats[0]), B = fgt_upload(&b, &fgt_formats[0]);
    fgt_free(&a);
    fgt_free(&b);
    FGFlow *fl = fgt_flow ? fgt_flow : fgt_oracle;
    if (!fgt_flow && fgt_oracle) fgt_fill_oracle(c);
    enum { S_FLOW, S_PI, S_FI, S_PE, S_FE, S_PX, S_FX, S_ALL, S_N };
    static const char *const names[S_N] = {"FGFlow encode", "FGSynth pair, interpolating", "FGSynth frame t=0.5", "FGSynth pair, extrapolating",
                                           "FGSynth frame t=1.5", "FGMetalFX pair", "FGMetalFX frame t=0.5", "FGFlow + FGSynth pair + frame t=0.5, one buffer"};
    int reps = fgt_opt.reps, total = 3 + reps, n[S_N] = {0};
    double *ms[S_N];
    for (int s = 0; s < S_N; s++) ms[s] = calloc((size_t)reps, sizeof(double));
    BOOL x = fgt_mfx && [fgt_mfx supportsT:0.5f];
    for (int r = 0; r < total && fl; r++) {
        id<MTLTexture> p = r & 1 ? B : A, q = r & 1 ? A : B;
        id<MTLBuffer> pairStats = nil;
        for (int s = S_FLOW; s < S_ALL; s++) {
            id<MTLCommandBuffer> cb = [fgt_queue commandBuffer];
            BOOL ok = NO;
            switch (s) {
            case S_FLOW: ok = fgt_flow && [fgt_flow encodeTo:cb prev:p curr:q]; break;
            case S_PI: ok = fgt_si && [fgt_si encodePairTo:cb prev:p curr:q flow:fl]; break;
            case S_FI: ok = fgt_si && [fgt_si encodeFrameTo:cb t:0.5f output:fgt_outtex[FGT_OURS][1]]; break;
            case S_PE: ok = fgt_se && [fgt_se encodePairTo:cb prev:p curr:q flow:fl]; break;
            case S_FE: ok = fgt_se && [fgt_se encodeFrameTo:cb t:1.5f output:fgt_outtex[FGT_OURS][3]]; break;
            case S_PX: ok = x && pairStats && [fgt_mfx encodePairTo:cb prev:p curr:q flow:fl stats:pairStats]; break;
            case S_FX: ok = x && [fgt_mfx encodeFrameTo:cb t:0.5f output:fgt_outtex[FGT_MFX][1]]; break;
            }
            [cb commit];
            if (fgt_wait(cb, names[s]) && ok) {
                if (s == S_PI) pairStats = fgt_si.stats;
                if (r >= 3) ms[s][n[s]++] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            }
        }
        fgt_keep(q);
    }
    for (int r = 0; r < total && fgt_flow && fgt_si; r++) {
        id<MTLTexture> p = r & 1 ? B : A, q = r & 1 ? A : B;
        id<MTLCommandBuffer> cb = [fgt_queue commandBuffer];
        BOOL ok = [fgt_flow encodeTo:cb prev:p curr:q] && [fgt_si encodePairTo:cb prev:p curr:q flow:fgt_flow] &&
                  [fgt_si encodeFrameTo:cb t:0.5f output:fgt_outtex[FGT_OURS][1]];
        [cb commit];
        if (fgt_wait(cb, names[S_ALL]) && ok && r >= 3) ms[S_ALL][n[S_ALL]++] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        fgt_keep(q);
    }
    printf("\n== GPU time, ms: 1280x720 RGBA8Unorm, the pan40 frames as a history ring; each stage in a command buffer of its own,\n"
           "   waited for (GPUEndTime - GPUStartTime); 3 warm-ups, then %d repetitions%s\n", reps,
           fgt_flow ? "" : "; FGSynth and FGMetalFX ran with the known motion (FGFlow is a stub)");
    printf("   %-50s %8s %8s %8s\n", "stage", "min", "median", "max");
    for (int s = 0; s < S_N; s++) {
        if (!n[s]) {
            printf("   %-50s %8s %8s %8s\n", names[s], "-", "-", "-");
            continue;
        }
        qsort(ms[s], (size_t)n[s], sizeof(double), fgt_dcmp);
        double med = n[s] & 1 ? ms[s][n[s] / 2] : (ms[s][n[s] / 2 - 1] + ms[s][n[s] / 2]) / 2;
        printf("   %-50s %8.3f %8.3f %8.3f\n", names[s], ms[s][0], med, ms[s][n[s] - 1]);
    }
    for (int s = 0; s < S_N; s++) free(ms[s]);
}

// The triplet predicts the held-out real frame from its immediate neighbors.
// Score all three images on the same full RGB domain, including disocclusions.
typedef struct { int x, y; double peak, mean, repeat, blend; } FGTTileError;

static void fgt_triplet_tiles(const FGTImg *g, const FGTImg *mid, const FGTImg *prev, const FGTImg *blend)
{
    enum { side = 16, count = 5 };
    FGTTileError worst[count] = {0};
    int used = 0;
    for (int y = 0; y < mid->h; y += side) {
        for (int x = 0; x < mid->w; x += side) {
            FGTTileError tile = {.x = x, .y = y};
            int samples = 0;
            for (int j = y; j < MIN(y + side, mid->h); j++) {
                for (int i = x; i < MIN(x + side, mid->w); i++) {
                    const float *pred = fgt_px(g, i, j), *truth = fgt_px(mid, i, j);
                    const float *rep = fgt_px(prev, i, j), *mix = fgt_px(blend, i, j);
                    for (int k = 0; k < 3; k++) {
                        double error = 255.0 * fabs(pred[k] - truth[k]);
                        tile.peak = fmax(tile.peak, error);
                        tile.mean += error;
                        tile.repeat = fmax(tile.repeat, 255.0 * fabs(rep[k] - truth[k]));
                        tile.blend = fmax(tile.blend, 255.0 * fabs(mix[k] - truth[k]));
                        samples++;
                    }
                }
            }
            tile.mean /= samples;
            int rank = 0;
            while (rank < used && (worst[rank].peak > tile.peak ||
                   (worst[rank].peak == tile.peak && worst[rank].mean >= tile.mean))) rank++;
            if (rank == count) continue;
            if (used < count) used++;
            for (int k = used - 1; k > rank; k--) worst[k] = worst[k - 1];
            worst[rank] = tile;
        }
    }
    puts("  largest 16x16 tile errors, top-left (x,y), absolute RGB in 8-bit codes");
    for (int k = 0; k < used; k++) {
        FGTTileError t = worst[k];
        printf("    (%4d,%3d) generated max %6.2f mean %6.2f, repeat max %6.2f, blend max %6.2f\n",
               t.x, t.y, t.peak, t.mean, t.repeat, t.blend);
    }
}

static void fgt_triplet_score(const char *name, const FGTImg *im, const FGTImg *mid)
{
    char b[16];
    double peak;
    double psnr = fgt_psnr(im, mid, NULL, &peak);
    printf("  %-12s PSNR %s dB, luma SSIM %.5f, max RGB error %.2f codes\n",
           name, fgt_db(b, psnr), fgt_ssim(im, mid), peak * 255.0);
}

static int fgt_triplet(const char *const paths[3])
{
    FGTImg frames[3] = {0}, blend = {0};
    const char *const roles[] = {"prev", "mid", "next"};
    int status = 0;
    for (int i = 0; i < 3; i++) {
        char desc[256];
        if (!fgt_load(paths[i], &frames[i], desc, sizeof desc)) { status = 2; break; }
        fgt_quantize(&frames[i], 8);
        printf("triplet %s: %s (%s)\n", roles[i], paths[i], desc);
    }
    if (!status) {
        FGTImg *prev = &frames[0], *mid = &frames[1], *next = &frames[2];
        // The measured middle frame stays on the CPU; only endpoints enter the generator.
        id<MTLTexture> a = fgt_upload(prev, &fgt_formats[0]), b = fgt_upload(next, &fgt_formats[0]);
        id<MTLCommandBuffer> cb = [fgt_queue commandBuffer];
        cb.label = @"framegen-test real triplet";
        __strong id<MTLBuffer> out[FGT_NT] = {nil}, fx[FGT_NT] = {nil};
        BOOL ok = a && b && !fgt_has_problem("gpu-error") && [fgt_flow encodeTo:cb prev:a curr:b] && fgt_flow_contract();
        if (ok) fgt_encode_frames(cb, fgt_flow, a, b, FGT_OURS, out, fx, 1, 2, "real triplet");
        [cb commit];
        ok = fgt_wait(cb, "real triplet") && ok;
        if (!ok || !out[1] || (fgt_mfx && !fx[1])) status = 1;
        if (ok && out[1]) {
            blend = fgt_img(mid->w, mid->h);
            for (size_t i = 0; i < (size_t)mid->w * mid->h * 4; i++)
                blend.p[i] = (prev->p[i] + next->p[i]) * 0.5f;
            printf("triplet t=0.5, %dx%d RGBA8 endpoints, reference = real middle\n", mid->w, mid->h);
            fgt_triplet_score("repeat-prev", prev, mid);
            fgt_triplet_score("blend-50/50", &blend, mid);
            for (int v = 0; v < (fgt_mfx ? 2 : 1); v++) {
                id<MTLBuffer> buf = v ? fx[1] : out[1];
                if (!buf) continue;
                int bad;
                FGTImg im = fgt_from_half(buf, &bad);
                if (bad) {
                    fprintf(stderr, "triplet %s: %d unwritten or nonfinite pixels\n", v ? "metalfx" : "ours", bad);
                    status = 1;
                } else {
                    const char *who = v ? "metalfx" : "ours";
                    fgt_triplet_score(who, &im, mid);
                    fgt_triplet_tiles(&im, mid, prev, &blend);
                    if (fgt_opt.out && fgt_opt.png) {
                        char name[64];
                        snprintf(name, sizeof name, "triplet-%s.png", who);
                        fgt_png_img(name, &im, NULL);
                        snprintf(name, sizeof name, "triplet-%s-diff4.png", who);
                        fgt_png_img(name, &im, mid);
                    }
                }
                fgt_free(&im);
            }
            float stats[8];
            if (fgt_read_stats(fgt_si, stats))
                printf("triplet pair: mean |dY| %.4f, cut %.0f, motion %.2f px, failed matches %.3f, fallback %.0f\n",
                       stats[0], stats[1], stats[2], stats[3], stats[4]);
        }
    }
    for (int i = 0; i < fgt_nchecks; i++) if (!fgt_checks[i].state && !status) status = 1;
    for (int i = 0; i < 3; i++) fgt_free(&frames[i]);
    fgt_free(&blend);
    printf("framegen-test triplet: %s\n", status ? "FAILED" : "measured");
    return status;
}

// ---------------------------------------------------------------- main

static void fgt_usage(FILE *f)
{
    fprintf(f, "usage: framegen-test [options] IMAGE...\n"
               "       framegen-test [options] --triplet PREV MID NEXT\n"
               "                         compare real MID with a t=0.5 prediction from PREV and NEXT\n"
               "  --out DIR              write PNGs into DIR (default: none)\n"
               "  --crop X,Y,W,H         take this rectangle of every image first; a 2560x1496 window\n"
               "                         capture of the 1280x720 plane: 0,56,2560,1440\n"
               "  --png some|all|none    some (default): the first image's RGBA8 run, t = 0.5 and 1.5\n"
               "  --rgb10a2 first|all|none  which images also run in RGB10A2Unorm (default first)\n"
               "  --multiplier N --flow-scale 2|4 --search N --cut X --debug N\n"
               "                         FGSettings (default 2, 2, 4, 0.15, 0)\n"
               "  --reps N               timing repetitions after 3 warm-ups (default 20; 0: no timing)\n"
               "  --no-oracle            skip FGSynth with the known motion (it still runs if FGFlow is a stub)\n");
}

static const char *fgt_arg(int argc, const char **argv, int *i)
{
    if (*i + 1 >= argc) {
        fprintf(stderr, "framegen-test: %s needs a value\n", argv[*i]);
        exit(2);
    }
    return argv[++*i];
}

static int fgt_int(const char *s, const char *what, int lo, int hi)
{
    char *end;
    long v = strtol(s, &end, 10);
    if (*end || v < lo || v > hi) {
        fprintf(stderr, "framegen-test: %s %s: want %d..%d\n", what, s, lo, hi);
        exit(2);
    }
    return (int)v;
}

int main(int argc, const char **argv)
{
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        const char **images = calloc((size_t)argc, sizeof *images);
        int nimages = 0;
        const char *triplet[3] = {NULL};
        for (int i = 1; i < argc; i++) {
            const char *a = argv[i];
            if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
                fgt_usage(stdout);
                return 0;
            } else if (!strcmp(a, "--triplet")) {
                if (triplet[0] || i + 3 >= argc) {
                    fprintf(stderr, "framegen-test: --triplet takes one PREV MID NEXT group\n");
                    return 2;
                }
                for (int j = 0; j < 3; j++) triplet[j] = argv[++i];
            } else if (!strcmp(a, "--out")) {
                fgt_opt.out = fgt_arg(argc, argv, &i);
            } else if (!strcmp(a, "--crop")) {
                const char *v = fgt_arg(argc, argv, &i);
                if (sscanf(v, "%d,%d,%d,%d", &fgt_opt.crop[0], &fgt_opt.crop[1], &fgt_opt.crop[2], &fgt_opt.crop[3]) != 4) {
                    fprintf(stderr, "framegen-test: --crop %s: want X,Y,W,H\n", v);
                    return 2;
                }
                fgt_opt.has_crop = 1;
            } else if (!strcmp(a, "--png") || !strcmp(a, "--rgb10a2")) {
                const char *v = fgt_arg(argc, argv, &i);
                int png = !strcmp(a, "--png"), m = !strcmp(v, "none") ? 0 : !strcmp(v, png ? "some" : "first") ? 1 : !strcmp(v, "all") ? 2 : -1;
                if (m < 0) {
                    fprintf(stderr, "framegen-test: %s %s: want %s\n", a, v, png ? "some, all or none" : "first, all or none");
                    return 2;
                }
                *(png ? &fgt_opt.png : &fgt_opt.rgb10a2) = m;
            } else if (!strcmp(a, "--multiplier")) {
                fgt_set.multiplier = fgt_int(fgt_arg(argc, argv, &i), a, 2, 4);
            } else if (!strcmp(a, "--flow-scale")) {
                fgt_set.flow_scale = fgt_int(fgt_arg(argc, argv, &i), a, 2, 4);
                if (fgt_set.flow_scale == 3) {
                    fprintf(stderr, "framegen-test: --flow-scale is 2 or 4\n");
                    return 2;
                }
            } else if (!strcmp(a, "--search")) {
                fgt_set.search = fgt_int(fgt_arg(argc, argv, &i), a, 1, 8);
            } else if (!strcmp(a, "--cut")) {
                const char *v = fgt_arg(argc, argv, &i);
                fgt_set.cut = (float)atof(v);
                if (!(fgt_set.cut > 0 && fgt_set.cut <= 1)) {
                    fprintf(stderr, "framegen-test: --cut %s: want more than 0, at most 1\n", v);
                    return 2;
                }
            } else if (!strcmp(a, "--debug")) {
                fgt_set.debug = fgt_int(fgt_arg(argc, argv, &i), a, 0, 3);
            } else if (!strcmp(a, "--reps")) {
                fgt_opt.reps = fgt_int(fgt_arg(argc, argv, &i), a, 0, 10000);
            } else if (!strcmp(a, "--no-oracle")) {
                fgt_opt.oracle = 0;
            } else if (a[0] == '-' && a[1]) {
                fprintf(stderr, "framegen-test: unknown option %s\n", a);
                fgt_usage(stderr);
                return 2;
            } else {
                images[nimages++] = a;
            }
        }
        if ((!nimages && !triplet[0]) || (nimages && triplet[0])) {
            fgt_usage(stderr);
            return 2;
        }
        if (fgt_opt.out && mkdir(fgt_opt.out, 0755) && errno != EEXIST) {
            fprintf(stderr, "framegen-test: cannot make %s: %s\n", fgt_opt.out, strerror(errno));
            return 2;
        }
        fgt_dev = MTLCreateSystemDefaultDevice();
        if (!fgt_dev) {
            fprintf(stderr, "framegen-test: no Metal device\n");
            return 2;
        }
        fgt_queue = [fgt_dev newCommandQueue];
        fgt_kept = [NSMutableArray array];
        const char *fam = [fgt_dev supportsFamily:MTLGPUFamilyApple9] ? "Apple9"
                          : [fgt_dev supportsFamily:MTLGPUFamilyApple8] ? "Apple8"
                          : [fgt_dev supportsFamily:MTLGPUFamilyApple7] ? "Apple7"
                                                                        : "before Apple7";
        printf("framegen-test: %s (%s), %s\n", fgt_dev.name.UTF8String, fam, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        printf("settings: multiplier %d, flow_scale %d, search %d, cut %.3f, debug %d (t > 1 from an instance with extrapolate 1)\n",
               fgt_set.multiplier, fgt_set.flow_scale, fgt_set.search, fgt_set.cut, fgt_set.debug);

        fgt_set_e = fgt_set, fgt_set_e.extrapolate = 1;
        fgt_set_x = fgt_set, fgt_set_x.metalfx = 1;
        fgt_flow = [[FGFlow alloc] initWithDevice:fgt_dev width:FGT_W height:FGT_H settings:&fgt_set];
        fgt_si = [[FGSynth alloc] initWithDevice:fgt_dev width:FGT_W height:FGT_H settings:&fgt_set];
        if (!triplet[0]) fgt_se = [[FGSynth alloc] initWithDevice:fgt_dev width:FGT_W height:FGT_H settings:&fgt_set_e];
        fgt_mfx_supported = [FGMetalFX supportedOn:fgt_dev];
        if (fgt_mfx_supported) fgt_mfx = [[FGMetalFX alloc] initWithDevice:fgt_dev width:FGT_W height:FGT_H settings:&fgt_set_x];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:FGT_W height:FGT_H mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        for (int v = 0; v < FGT_NV; v++) {
            for (int k = 0; k < FGT_NT; k++) {
                if (triplet[0] && (k != 1 || v == FGT_ORACLE || (v == FGT_MFX && !fgt_mfx))) continue;
                fgt_outtex[v][k] = [fgt_dev newTextureWithDescriptor:d];
                if (!fgt_outtex[v][k]) { fprintf(stderr, "framegen-test: cannot allocate output texture\n"); return 1; }
            }
        }
        fgt_nan = [fgt_dev newBufferWithLength:FGT_W * FGT_H * 8 options:MTLResourceStorageModeShared];
        uint16_t *nan = fgt_nan.contents;
        if (!nan) { fprintf(stderr, "framegen-test: cannot allocate output sentinel\n"); return 1; }
        for (size_t i = 0; i < (size_t)FGT_W * FGT_H * 4; i++) nan[i] = 0x7e00;
        if (triplet[0]) {
            if (!fgt_queue || !fgt_flow || !fgt_si || (fgt_mfx_supported && !fgt_mfx)) {
                fprintf(stderr, "framegen-test: could not initialize triplet generator\n");
                return 1;
            }
            return fgt_triplet(triplet);
        }
        fgt_oracle = [[FGTOracleFlow alloc] initOracleWithDevice:fgt_dev width:FGT_W height:FGT_H scale:(NSUInteger)fgt_set.flow_scale];
        fgt_check(fgt_flow != nil, "FGFlow is made%s", fgt_flow ? "" : ": init returned nil (a stub)");
        fgt_check(fgt_si && fgt_se, "FGSynth is made, interpolating and extrapolating%s", fgt_si && fgt_se ? "" : ": init returned nil (a stub)");
        if (fgt_mfx_supported) fgt_check(fgt_mfx != nil, "FGMetalFX is made (supportedOn: says YES)%s", fgt_mfx ? "" : ": init returned nil (a stub)");
        else fgt_check(-1, "FGMetalFX: supportedOn: says NO, so it is not tested");
        printf("parts: FGFlow %s, FGSynth %s, FGMetalFX %s\n", fgt_flow ? "made" : "STUB (init returned nil)",
               fgt_si && fgt_se ? "made" : "STUB (init returned nil)", !fgt_mfx_supported ? "not supported" : fgt_mfx ? "made" : "STUB (init returned nil)");

        fgt_make_hud();

        int loaded = 0;
        for (int i = 0; i < nimages; i++) {
            FGTScene sc;
            char desc[256];
            memset(&sc, 0, sizeof sc);
            if (!fgt_load(images[i], &sc.base, desc, sizeof desc)) {
                fgt_check(0, "%s could be read", images[i]);
                continue;
            }
            const char *bn = strrchr(images[i], '/');
            snprintf(sc.stem, sizeof sc.stem, "%s", bn ? bn + 1 : images[i]);
            char *dot = strrchr(sc.stem, '.');
            if (dot && dot != sc.stem) *dot = 0;
            for (char *p = sc.stem; *p; p++)
                if (!(isalnum((unsigned char)*p) || *p == '-' || *p == '_' || *p == '.')) *p = '_';
            fgt_scene(&sc);
            printf("\n== %s: %s\n   the patch is cut from (%d, %d); the cut goes from the %s quadrant to the %s one (each scaled 2x)\n",
                   images[i], desc, sc.psx, sc.psy, fgt_qname[sc.qa], fgt_qname[sc.qb]);
            for (int fi = 0; fi < 2; fi++) {
                if (fi && !(fgt_opt.rgb10a2 == 2 || (fgt_opt.rgb10a2 == 1 && !loaded))) continue;
                const FGTFormat *f = &fgt_formats[fi];
                fgt_runs = realloc(fgt_runs, sizeof *fgt_runs * (size_t)(fgt_nruns + 1));
                FGTRun *run = &fgt_runs[fgt_nruns++];
                snprintf(run->label, sizeof run->label, "%s %s", sc.stem, f->tag);
                int pngs = !fgt_opt.out ? 0 : fgt_opt.png == 2 ? 2 : fgt_opt.png == 1 && !loaded && !fi ? 1 : 0;
                printf("\n== %s, %s (PSNR in dB against the ground truth; ssim of ours)%s\n", sc.stem, f->name,
                       fgt_flow ? "" : "\n   FGFlow is a stub: the oracle and mfx columns ran with the known motion");
                for (int ci = 0; ci < FGT_NC; ci++) {
                    fgt_run_case(&sc, &fgt_cases[ci], f, pngs, &run->R[ci]);
                    fgt_print_case(&fgt_cases[ci], &run->R[ci]);
                }
                fgt_judge(run);
            }
            if (!loaded && fgt_opt.reps > 0) fgt_timing(&sc);
            loaded++;
            fgt_free(&sc.base);
            fgt_free(&sc.cut[0]);
            fgt_free(&sc.cut[1]);
        }
        if (!loaded) {
            fprintf(stderr, "framegen-test: no image could be read\n");
            return 2;
        }
        if (fgt_flow && !fgt_has_problem("flow-contract") && !fgt_has_problem("flow-encode"))
            fgt_check(1, "FGFlow's fields match the contract (RG16Float, %dx%d at stride %d)", (FGT_W + fgt_set.flow_scale - 1) / fgt_set.flow_scale,
                      (FGT_H + fgt_set.flow_scale - 1) / fgt_set.flow_scale, fgt_set.flow_scale);
        fgt_summary();
        int fails = 0, skips = 0;
        printf("\n== checks\n");
        for (int i = 0; i < fgt_nchecks; i++) {
            const FGTCheck *c = &fgt_checks[i];
            fails += c->state == 0, skips += c->state < 0;
            printf("%s  %s", c->state > 0 ? "PASS" : c->state < 0 ? "SKIP" : "FAIL", c->text);
            if (c->count > 1) printf(" (%d times)", c->count);
            printf("\n");
        }
        printf("\nframegen-test: %s: %d checks, %d passed, %d failed, %d skipped%s%s\n", fails ? "FAIL" : "PASS", fgt_nchecks,
               fgt_nchecks - fails - skips, fails, skips, fgt_opt.out ? "; PNGs in " : "", fgt_opt.out ? fgt_opt.out : "");
        return fails ? 1 : 0;
    }
}
