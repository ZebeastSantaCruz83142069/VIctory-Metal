#!/bin/sh
# Scores the 5 s windows of a bench log: min, p5, p10, median, mean and the share of windows at 20, 25 and 30 fps.
#   tools/macos/score-bench.sh bench-logs/<tag>.log        (DETAIL=1 also prints every window)
set -eu
LC_ALL=C; export LC_ALL
for log in "$@"; do
  sed 's/\x1b\[[0-9;]*m//g' "$log" | grep 'metal frame summary' | sed -n 's/.* fps=\([0-9.]*\).*frame_ms=\([0-9.]*\).*gpu_ms=\([0-9.]*\).*/\1 \2 \3/p' |
  LC_ALL=C awk -v name="$(basename "$log")" -v detail="${DETAIL:-}" '
    { f[NR] = $1; fm[NR] = $2; g[NR] = $3; sum += $1 }
    END {
      n = NR; if (!n) { print name ": no data"; exit }
      for (i = 1; i <= n; i++) s[i] = f[i]
      for (i = 2; i <= n; i++) { v = s[i]; j = i - 1; while (j > 0 && s[j] > v) { s[j + 1] = s[j]; j-- } s[j + 1] = v }
      for (i = 1; i <= n; i++) { if (f[i] >= 20) a++; if (f[i] >= 25) b++; if (f[i] >= 30) c++ }
      med = (n % 2) ? s[(n + 1) / 2] : (s[n / 2] + s[n / 2 + 1]) / 2
      printf "%s: n=%d min=%.1f p5=%.1f p10=%.1f med=%.1f mean=%.1f >=20:%.0f%% >=25:%.0f%% >=30:%.0f%%\n", name, n, s[1], s[int(n * .05) + 1], s[int(n * .1) + 1], med, sum / n, 100 * a / n, 100 * b / n, 100 * c / n
      if (detail) for (i = 1; i <= n; i++) printf "%d s  %.2f fps  frame %.1f ms  gpu %.1f ms\n", i * 5, f[i], fm[i], g[i]
    }'
done
