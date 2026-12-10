#!/usr/bin/env python3
"""Counts flashes in a run's log from the game's own frames (VICTORY_METAL_FRAME_LEVELS=1):
    tools/macos/frame-levels.py <log> [<from unix s> <to unix s>] [-v]
Per frame the bridge logs the mean grey level and the pixels at 250+ (a lamp's bloom) of the presented picture. Each is
held against the median of the 31 frames around it:
  no-bloom: bloom under half its median (where the median is 20+);   dark: mean 10 %+ under its median;
  bright: 10 %+ over;   black: mean under 6 % of the whole window's median.
A flash is a run of such frames ('-v' prints one letter a frame: n, d, b, K, or '.'). 'Jumps' are frames whose mean is
10 %+ off the frame before. The counts are those of the night entry's screen videos (flash.py), from frames instead."""
import re, sys
def med(v): s = sorted(v); return s[len(s) // 2]
args = [a for a in sys.argv[1:] if not a.startswith('-')]
log = args[0]; lo = int(args[1]) if len(args) > 1 else 0; hi = int(args[2]) if len(args) > 2 else 1 << 62
means, whites = [], []
for l in open(log, errors="replace"):
    m = re.search(r"frame levels t=(\d+) n=\d+ (?:from=\d+ )?m=([\d,]+) w=([\d,]+)", l)
    if m and lo <= int(m.group(1)) <= hi:
        means += [int(x) / 10 for x in m.group(2).split(',')]; whites += [int(x) for x in m.group(3).split(',')]
n = len(means)
if not n: sys.exit(print("no frame levels in the window"))
all_med = med(means); kinds = []
for i in range(n):
    a, b = max(0, i - 15), min(n, i + 16)
    mm, mw = med(means[a:b]), med(whites[a:b])
    if means[i] < max(2.0, all_med * 0.06): k = 'K'
    elif mw >= 20 and whites[i] < mw / 2: k = 'n'
    elif means[i] < mm * 0.9: k = 'd'
    elif means[i] > mm * 1.1: k = 'b'
    else: k = '.'
    kinds.append(k)
flashes = sum(1 for i in range(n) if kinds[i] != '.' and (i == 0 or kinds[i - 1] == '.'))
jumps = sum(1 for i in range(1, n) if means[i - 1] > 0 and abs(means[i] - means[i - 1]) / means[i - 1] >= 0.10)
c = kinds.count
print(f"{n} frames; level median {all_med:.1f}, bloom median {med(whites)}; flashes {flashes} ({flashes * 1000 / n:.0f} per 1000 frames); "
      f"frames no-bloom {c('n')}, dark {c('d')}, bright {c('b')}, black {c('K')}; jumps of 10 %+ {jumps}")
if '-v' in sys.argv: print(''.join(kinds))
