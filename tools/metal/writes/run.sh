#!/bin/bash
# Builds victory-metal-host (x86_64 Mac dylib) and the bridge's write_values,
# copy_buffers, indirect, native_list, native_draws and render_pass tests (PE), and runs them under VIctory's Wine with the
# dylib injected, in a Wine prefix of its own (it never touches the game's).
# No metallib needed. Arguments name the tests to run (default: all);
# native_draws runs twice, the second time with VICTORY_METAL_TEXTURE_RESIDENCY=1.
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
OUT=${WRITES_OUT:-$ROOT/target/metal-writes}; mkdir -p "$OUT"
cargo build -q --release -p victory-metal-host --target x86_64-apple-darwin
TESTS=${*:-write_values copy_buffers indirect render_pass native_draws}
# native_list runs the smoke shader's DXIL, which tools/metal/msc-smoke's
# Mac-side tool makes.
SMOKE=$ROOT/target/msc-smoke/out
case " $TESTS " in *" native_list "*)
    [ -f "$SMOKE/smoke.dxil" ] || CARGO_TARGET_DIR="$ROOT/target/msc-smoke" cargo run -q --release --manifest-path tools/metal/msc-smoke/Cargo.toml -- "$SMOKE" >/dev/null
esac
for t in $TESTS; do
    cargo build -q --release -p victory-metal-proto --example "$t" --target x86_64-pc-windows-gnullvm
done
TD=$(cargo metadata --format-version 1 --no-deps | /usr/bin/plutil -extract target_directory raw -o - -)
HOST="$TD/x86_64-apple-darwin/release/libvictory_metal_host.dylib"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"
fi
export WINEPREFIX=${WINEPREFIX:-$ROOT/target/wineprefix-metal-tests}
export WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
status=0
for t in $TESTS; do
    export VICTORY_METAL_BOX="$OUT/box.txt"; rm -f "$OUT"/box.*
    ARGS=()
    [ "$t" = native_list ] && ARGS=("Z:${SMOKE//\//\\}\\smoke.dxil")
    /usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$TD/x86_64-pc-windows-gnullvm/release/examples/$t.exe" ${ARGS[@]+"${ARGS[@]}"} || status=1
    # native_draws again with the Mac side's texture residency set on
    # (VICTORY_METAL_TEXTURE_RESIDENCY=1): the textures its bindless case reads
    # are then resident through one MTLResidencySet on the native queue.
    if [ "$t" = native_draws ]; then
        rm -f "$OUT"/box.*
        VICTORY_METAL_TEXTURE_RESIDENCY=1 /usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$TD/x86_64-pc-windows-gnullvm/release/examples/$t.exe" || status=1
    fi
done
exit $status
