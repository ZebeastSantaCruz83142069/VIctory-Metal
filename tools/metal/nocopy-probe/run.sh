#!/bin/bash
# Builds and runs the NoCopy probes. Usage: tools/metal/nocopy-probe/run.sh [align] [remap] [poll]
# NOCOPY_ARCH=arm64 builds the native form instead of x86_64 (Rosetta, as victory.exe's dylib runs).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ARCH=${NOCOPY_ARCH:-x86_64}
OUT="$HERE/../../../target/nocopy_probe-$ARCH"
mkdir -p "$(dirname "$OUT")"
if pgrep -qf game_scarlett; then echo "the game is running; run this when it isn't" >&2; exit 1; fi
clang -arch "$ARCH" -O2 -fobjc-arc -framework Metal -framework Foundation -framework QuartzCore -o "$OUT" "$HERE/nocopy_probe.m"
exec "$OUT" "$@"
