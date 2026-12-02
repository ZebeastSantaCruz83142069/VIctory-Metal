#!/bin/bash
# Builds and runs the texture features probe. Usage: tools/metal/texture-features/run.sh [depth] [atomics]
# PROBE_ARCH=arm64 builds the native form instead of x86_64 (Rosetta, as the bridge dylib runs).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ARCH=${PROBE_ARCH:-x86_64}
OUT="$HERE/../../../target/texture_features-$ARCH"
mkdir -p "$(dirname "$OUT")"
if pgrep -qf game_scarlett; then echo "the game is running; run this when it isn't" >&2; exit 1; fi
clang -arch "$ARCH" -O2 -fobjc-arc -mmacosx-version-min=15.0 -framework Metal -framework Foundation -o "$OUT" "$HERE/texture_features.m"
exec "$OUT" "$@"
