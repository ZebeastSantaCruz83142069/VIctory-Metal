#!/usr/bin/env python3
"""Which passes differ between a flashing burst's dark frames and its lit ones, from a run with
VICTORY_METAL_FRAME_LEVELS=2 VICTORY_PROGRAM_NAMES=1:
    tools/macos/frame-pipes.py <log> [<from unix s> <to unix s>]
A burst's dark frame: one whose bloom is under half the median of the 31 frames around it, with a frame beside it that
has its bloom (those are its lit frames). Per pipeline (or blit target, or a pipeline's instances), the mean count on
the dark frames and on the lit ones."""
import os, re, sys, collections
log = sys.argv[1]; tag = os.path.basename(log)
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0; hi = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 62
mean, white, counts, name, prog = {}, {}, collections.defaultdict(dict), {}, {}
for l in open(log, errors="replace"):
    m = re.search(r"frame levels t=(\d+) n=\d+ from=(\d+) m=([\d,]+) w=([\d,]+)", l)
    if m:
        if lo <= int(m.group(1)) <= hi:
            f0 = int(m.group(2))
            for j, (a, b) in enumerate(zip(m.group(3).split(','), m.group(4).split(','))): mean[f0 + j] = int(a) / 10; white[f0 + j] = int(b)
        continue
    m = re.search(r"frame pipes from=(\d+) (0x[0-9a-f]+)=([\d,]+)", l)
    if m:
        f0 = int(m.group(1))
        for j, c in enumerate(m.group(3).split(',')): counts[m.group(2)][f0 + j] = int(c)
        continue
    m = re.search(r'program first seen stage="?(\w+)"? hash="?(\w+)"? program=(\S+)', l)
    if m: prog[m.group(2)] = m.group(3); continue
    m = re.search(r"metal: (compute|render) pipeline made handle=(0x[0-9a-f]+) shaders=\[(.*?)\]", l)
    if m: name[m.group(2)] = m.group(1)[0] + ':' + m.group(3)
fr = sorted(mean)
def med(v): s = sorted(v); return s[len(s) // 2]
low, high = set(), set()
for k, f in enumerate(fr):
    win = [white[g] for g in fr[max(0, k - 15):k + 16]]
    mw = med(win)
    if mw >= 20 and white[f] < mw / 2:
        nb = [g for g in (f - 1, f + 1) if g in white and white[g] >= mw / 2]
        if nb: low.add(f); high.update(nb)
print(f"{tag}: {len(fr)} frames measured, burst frames: {len(low)} without bloom, {len(high)} beside them with bloom")
if not low: sys.exit()
TAGS = {1: 'buffer copy to', 2: 'fill of', 3: 'upload to', 4: 'texture copy to', 5: 'download from', 6: 'UAV clear of', 7: 'instances/groups of'}
def label(h):
    t = int(h, 16) & 7
    if t == 7: return f"{TAGS[t]} " + label(hex(int(h, 16) & ~7))
    if t: return f"{TAGS[t]} {hex(int(h, 16) & ~7)}"
    n = name.get(h, '?')
    return re.sub(r'(compute|vertex|pixel|geometry|mesh) ([0-9a-f]{16})', lambda m: f"{m.group(1)} {prog.get(m.group(2), m.group(2))}", n)
rows = []
for h, by in counts.items():
    a = sum(by.get(f, 0) for f in low) / len(low); b = sum(by.get(f, 0) for f in high) / len(high)
    if abs(a - b) >= 0.5: rows.append((b - a, a, b, h))
rows.sort(key=lambda r: -abs(r[0]))
print("  per frame: without bloom / with bloom   pipeline")
for diff, a, b, h in rows[:40]: print(f"  {a:7.2f} / {b:7.2f}   {h} {label(h)[:150]}")
print(f"  ({len(rows)} pipelines differ by half a call a frame or more; {len(counts)} pipelines vary at all)")
