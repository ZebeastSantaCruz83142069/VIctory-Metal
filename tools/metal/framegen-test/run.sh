#!/bin/sh
# Builds the frame generation test (framegen_test.m after `emit.sh head`: the
# parts in tools/macos/framegen) and runs it on IMAGE... (1280x720 frames, or
# window captures with --crop; see README.md). The run uses the GPU, so it
# refuses to start while the game runs; --build-only only compiles.
# Usage: tools/metal/framegen-test/run.sh [--build-only] [--out DIR] [tool options] IMAGE...
# Default DIR: a new temporary folder. The build and the PNGs go into DIR.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build_only=0
out=
while [ $# -gt 0 ]; do
    case $1 in
    --build-only) build_only=1; shift ;;
    --out) [ $# -ge 2 ] || { echo "run.sh: --out needs a folder" >&2; exit 2; }; out=$2; shift 2 ;;
    *) break ;;
    esac
done
[ -n "$out" ] || out=$(mktemp -d "${TMPDIR:-/tmp}/framegen-test.XXXXXX")
# Match executable names as well as arguments. Shells monitoring a run can
# legitimately contain both names and the launch flags in their command text.
game_active() {
    ps -axo ucomm=,args= | awk '
        ($1 == "RobloxPlayer" && /-protocolString/) ||
        ($1 ~ /^(victory-vm|victory|game_scarlett.*)\.exe$/) ||
        ($1 ~ /^(wine|wine64|wine64-preloader|wine-preloader)$/ && /game_scarlett/) { active = 1 }
        END { exit !active }'
}
if [ "$build_only" = 0 ] && game_active; then
    echo "run.sh: a game is active; leave the GPU test in the queue" >&2
    exit 1
fi
mkdir -p "$out"
sh "$here/../../macos/framegen/emit.sh" head > "$out/framegen_test_all.m"
cat "$here/framegen_test.m" >> "$out/framegen_test_all.m"
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -Wall -Wno-unused-function -x objective-c "$out/framegen_test_all.m" -framework Metal -framework Foundation -framework QuartzCore -framework ImageIO -framework CoreGraphics -framework UniformTypeIdentifiers -weak_framework MetalFX -o "$out/framegen-test"
echo "run.sh: built $out/framegen-test"
if [ "$build_only" = 1 ]; then exit 0; fi
if game_active; then echo "run.sh: the game is running; run this when it isn't" >&2; exit 1; fi
exec "$out/framegen-test" --out "$out" "$@"
