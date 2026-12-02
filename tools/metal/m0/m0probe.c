/* M0 probe, PE side. Runs under Wine with m0metal.dylib injected; see run.sh.
 *   m0probe.exe <box file, Windows path>
 * Tests newBufferWithBytesNoCopy over Wine memory the way VIctory maps title memory:
 * MEM_PRIVATE (VirtualAlloc) and MEM_MAPPED (section views over placeholders, two views
 * of one section). Checks CPU->GPU and GPU->CPU coherence and measures costs. */
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include "m0.h"

typedef PVOID (WINAPI *VirtualAlloc2_t)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void *, ULONG);
typedef PVOID (WINAPI *MapViewOfFile3_t)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void *, ULONG);
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x40000
#define MEM_REPLACE_PLACEHOLDER 0x4000
#define MEM_PRESERVE_PLACEHOLDER 0x2
#endif

static struct m0_box *box;
static LARGE_INTEGER freq;
static int failures;

static double us_since(LARGE_INTEGER a) { LARGE_INTEGER b; QueryPerformanceCounter(&b); return (b.QuadPart - a.QuadPart) * 1e6 / freq.QuadPart; }

static int call(uint32_t op) {
    box->op = op;
    MemoryBarrier();
    uint32_t r = box->req + 1;
    box->req = r;
    DWORD start = GetTickCount();
    while (box->ack != r) {
        YieldProcessor();
        if (GetTickCount() - start > 20000) { printf("  TIMEOUT waiting for the Mac side (op %u)\n", op); ExitProcess(3); }
    }
    MemoryBarrier();
    return box->result;
}

static void fill(uint32_t *p, size_t words, uint32_t seed) { for (size_t i = 0; i < words; i++) p[i] = m0_pattern((uint32_t)i, seed); }
static size_t check(const uint32_t *p, size_t words, uint32_t seed) {
    size_t bad = 0;
    for (size_t i = 0; i < words; i++) if (p[i] != m0_pattern((uint32_t)i, seed) * 3u + 1u) bad++;
    return bad;
}

/* Wraps mem (len bytes), then: CPU fill -> GPU check+write -> CPU check, twice (the second
 * time with the buffer already made, as title memory changes under a live buffer).
 * other: a second view of the same memory to fill and check through (NULL = mem). */
static void case_(const char *name, void *mem, void *other, size_t len) {
    uint32_t *w = other ? other : mem;
    size_t words = len / 4;
    printf("%-44s %8zu KiB: ", name, len / 1024);
    box->addr = (uint64_t)mem; box->len = len;
    if (call(M0_MAKE) < 0) { printf("MAKE FAILED: %s\n", box->msg); failures++; return; }
    uint32_t id = box->id; double make_us = box->ns / 1e3;
    int ok = 1; double run_us = 0, total_us = 0;
    for (int round = 0; round < 2; round++) {
        uint32_t seed = 0x1234567u + round * 0x9e3779b9u;
        fill(w, words, seed);
        LARGE_INTEGER t; QueryPerformanceCounter(&t);
        box->id = id; box->len = 0; box->seed = seed;
        if (call(M0_RUN) < 0) { printf("RUN FAILED: %s ", box->msg); ok = 0; break; }
        total_us = us_since(t); run_us = box->ns / 1e3;
        size_t cpu_bad = check(w, words, seed);
        if (box->bad || cpu_bad) { printf("[round %d: GPU saw %llu stale words, CPU saw %zu unwritten] ", round, (unsigned long long)box->bad, cpu_bad); ok = 0; }
    }
    box->id = id; call(M0_FREE);
    printf("%s  make %.1f us, run %.1f us (round trip %.1f us)\n", ok ? "COHERENT" : "INCOHERENT", make_us, run_us, total_us);
    if (!ok) failures++;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: m0probe.exe <box file>\n"); return 2; }
    QueryPerformanceFrequency(&freq);
    box = VirtualAlloc(NULL, 65536, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    box->token = M0_TOKEN;
    FILE *f = fopen(argv[1], "w");
    if (!f) { printf("cannot write %s\n", argv[1]); return 2; }
    fprintf(f, "%llx %llx\n", (unsigned long long)(uintptr_t)box, (unsigned long long)M0_TOKEN);
    fclose(f);
    printf("box at %p, waiting for m0metal.dylib...\n", (void *)box);
    DWORD start = GetTickCount();
    box->op = M0_PING; box->req = 1;
    while (box->ack != 1) { Sleep(10); if (GetTickCount() - start > 15000) { printf("FAIL: no Mac side answered (dylib not loaded?)\n"); return 3; } }
    printf("Mac side answered after %lu ms\n\n", GetTickCount() - start);

    /* 1. Mailbox round trip. */
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    for (int i = 0; i < 10000; i++) call(M0_PING);
    printf("mailbox round trip: %.2f us (10000 pings)\n\n", us_since(t) / 10000);

    HMODULE kb = GetModuleHandleA("kernelbase.dll");
    VirtualAlloc2_t VA2 = (VirtualAlloc2_t)GetProcAddress(kb, "VirtualAlloc2");
    MapViewOfFile3_t MV3 = (MapViewOfFile3_t)GetProcAddress(kb, "MapViewOfFile3");

    /* 2. MEM_PRIVATE, as VIctory's private title memory. */
    size_t big = 256u << 20;
    char *priv = VirtualAlloc(NULL, big, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    size_t sizes[] = { 64u << 10, 1u << 20, 16u << 20, 64u << 20, 256u << 20 };
    for (int i = 0; i < 5; i++) case_("private (VirtualAlloc)", priv, NULL, sizes[i]);
    case_("private, 4 KiB-aligned subrange", priv + 4096, NULL, 64u << 10);
    case_("private, 16 KiB-aligned subrange", priv + 16384, NULL, 64u << 10);
    /* Guard pages: VIctory write-protects title memory to see CPU writes. */
    {
        box->addr = (uint64_t)priv; box->len = 1u << 20;
        if (call(M0_MAKE) == 0) {
            uint32_t id = box->id, seed = 0xabcdef;
            fill((uint32_t *)priv, (1u << 20) / 4, seed);
            DWORD old; VirtualProtect(priv, 1u << 20, PAGE_READONLY, &old);
            box->id = id; box->len = 0; box->seed = seed;
            int r = call(M0_RUN);
            VirtualProtect(priv, 1u << 20, PAGE_READWRITE, &old);
            size_t cpu_bad = check((uint32_t *)priv, (1u << 20) / 4, seed);
            printf("%-44s %8u KiB: %s (GPU stale %llu, CPU unwritten %zu)%s%s\n", "private, PAGE_READONLY (guard) during GPU write", 1024,
                   r == 0 && !box->bad && !cpu_bad ? "COHERENT" : "INCOHERENT", (unsigned long long)box->bad, cpu_bad, r ? " " : "", r ? box->msg : "");
            if (r || box->bad || cpu_bad) failures++;
            box->id = id; call(M0_FREE);
        }
    }
    printf("\n");

    /* 3. MEM_MAPPED: a section (SEC_COMMIT on Wine, as xmem), mapped twice over placeholders,
     *    as the title's physical pages are. */
    if (!VA2 || !MV3) { printf("FAIL: VirtualAlloc2/MapViewOfFile3 missing\n"); return 1; }
    size_t sec = 64u << 20;
    HANDLE s = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT, 0, (DWORD)sec, NULL);
    char *ph = VA2(GetCurrentProcess(), NULL, 2 * sec, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, NULL, 0);
    if (!s || !ph) { printf("FAIL: section %p placeholder %p (%lu)\n", s, ph, GetLastError()); return 1; }
    VirtualFree(ph, sec, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
    char *v1 = MV3(s, GetCurrentProcess(), ph, 0, sec, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, NULL, 0);
    char *v2 = MV3(s, GetCurrentProcess(), ph + sec, 0, sec, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, NULL, 0);
    char *v3 = MapViewOfFile(s, FILE_MAP_WRITE, 0, 0, sec);
    printf("section views: v1 %p, v2 %p (placeholders), v3 %p (MapViewOfFile)\n", v1, v2, v3);
    if (!v1 || !v2) { printf("FAIL: MapViewOfFile3 (%lu)\n", GetLastError()); return 1; }
    case_("mapped view 1 (MapViewOfFile3)", v1, NULL, 64u << 10);
    case_("mapped view 1 (MapViewOfFile3)", v1, NULL, sec);
    case_("mapped view, CPU through the other view", v1, v2, sec);
    case_("mapped view 2, CPU through view 1", v2, v1, 16u << 20);
    if (v3) case_("plain MapViewOfFile view", v3, NULL, 16u << 20);
    case_("mapped, 64 KiB-offset subrange", v1 + 65536, NULL, 1u << 20);

    printf("\n%s: %d failing case(s)\n", failures ? "M0 FAIL" : "M0 PASS", failures);
    return failures ? 1 : 0;
}
