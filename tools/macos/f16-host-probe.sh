#!/bin/zsh
# Measures how D3DMetal converts f32 to f16 (`dx.op.legacyF32ToF16`) and so
# whether VICTORY_F16_HOST=1 (victory-shader `lower::host16`) gives the exact
# forms' results on this Mac: the GPU test
# emit::f16_host_tests::gpu::host_f16_forms_on_this_gpu, run under Wine. It
# needs no game and no game data, and opens no window.
# Usage: tools/macos/f16-host-probe.sh
# Run it in a build window: it refuses while ../notes/QUIET exists. It builds
# the Windows test binary first, then holds ../shared/game.lock (the lock
# ../shared/run-game.sh takes; it waits for a run that holds it) only while
# the test runs, about a minute. The table goes to standard output and to
# target/f16-host-probe/output.log.
# WINE names the wine binary (default ../shared/wine-cx, else the cache
# folder's), WINEPREFIX the prefix (default target/wineprefix-probe).
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TOP="$(dirname "$ROOT")"
if [[ -e "$TOP/notes/QUIET" ]]; then
    echo "f16-host-probe.sh: $TOP/notes/QUIET exists (a measured run); try in a build window" >&2
    exit 3
fi
# Homebrew's rustup is keg-only (see test-wine.sh).
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
if [[ -z "${WINE:-}" ]]; then
    for wine in "$TOP/shared/wine-cx/bin/wine" "$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"; do
        [[ -x "$wine" ]] && { WINE="$wine"; break; }
    done
fi
[[ -x "${WINE:-}" ]] || { echo "set WINE to a wine binary with D3DMetal" >&2; exit 1; }
TARGET=x86_64-pc-windows-gnullvm
OUT="$ROOT/target/f16-host-probe"
mkdir -p "$OUT"
# The test binary, from the line cargo prints for it (relative to the
# checkout, or absolute under CARGO_TARGET_DIR).
EXE="$(nice -n 10 cargo test -j 4 --no-run -p victory-shader --lib --target "$TARGET" 2>&1 |
    sed -n 's/^ *Executable unittests src\/lib.rs (\(.*\))$/\1/p')"
[[ "$EXE" == /* ]] || EXE="$ROOT/$EXE"
[[ -f "$EXE" ]] || { echo "the test binary did not build: cargo test --no-run -p victory-shader --lib --target $TARGET" >&2; exit 1; }
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-probe}"
export WINEDEBUG="${WINEDEBUG:--all}"
# No Mono or Gecko install prompts and no crash dialog (as test-wine.sh),
# and D3DMetal's D3D12 (as victory.sh).
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
# Not the launchers' defaults (as test-wine.sh), nor a switch the test sets
# itself per translation.
unset VICTORY_NULL_PAGE VICTORY_POINTER_PAGES VICTORY_F16_HOST
LOCK="$TOP/shared/game.lock"
zmodload zsh/system
if [[ -f "$LOCK" ]]; then
    if ! zsystem flock -t 0 -f FD "$LOCK" 2> /dev/null; then
        echo "f16-host-probe.sh: the lock of a title run is held ($(cat "$TOP/shared/game.owner" 2> /dev/null || echo "owner unknown")). Waiting for it..." >&2
        zsystem flock -f FD "$LOCK" || exit 2
    fi
    print -r -- "f16-host-probe (pid $$) since $(date "+%Y-%m-%d %H:%M:%S")" > "$TOP/shared/game.owner"
fi
rc=0
"$WINE" "$EXE" --ignored --exact emit::f16_host_tests::gpu::host_f16_forms_on_this_gpu \
    --test-threads=1 --nocapture > "$OUT/output.log" 2>&1 || rc=$?
[[ -n "${FD:-}" ]] && zsystem flock -u "$FD"
grep -v '^\(running\|test \|$\)' "$OUT/output.log" | head -120
echo "f16-host-probe.sh: exit $rc (0: D3DMetal's conversion is what the switch needs); log $OUT/output.log"
exit $rc
