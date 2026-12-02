#!/bin/bash
# The first end-to-end shader through Metal Shader Converter: builds the Mac-side tool
# (victory-shader DXIL -> metal-shaderconverter -> metallib, reflection, smoke.desc), the
# bridge's host dylib and the PE test, then runs the test under VIctory's Wine with the
# dylib injected (as tools/metal/bridge/run.sh). Refuses to run while the game runs.
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH="$HOME/.cargo/bin:$PATH"
if pgrep -fl "victory.exe|GTA" >/dev/null; then
    echo "the game (or victory.exe) is running; not starting Wine" >&2
    pgrep -fl "victory.exe|GTA" >&2
    exit 3
fi
OUT=${MSC_SMOKE_OUT:-$ROOT/target/msc-smoke/out}; mkdir -p "$OUT"
CARGO_TARGET_DIR="$ROOT/target/msc-smoke" cargo run -q --release --manifest-path tools/metal/msc-smoke/Cargo.toml -- "$OUT"
cargo build -q --release -p victory-metal-host --target x86_64-apple-darwin
cargo build -q --release -p victory-metal-proto --example msc_smoke --target x86_64-pc-windows-gnullvm
TD=$(cargo metadata --format-version 1 --no-deps | /usr/bin/plutil -extract target_directory raw -o - -)
HOST="$TD/x86_64-apple-darwin/release/libvictory_metal_host.dylib"
EXE="$TD/x86_64-pc-windows-gnullvm/release/examples/msc_smoke.exe"
WINE=${WINE:-$HOME/VIctory-macOS/target/wine-cx/bin/wine}
export WINEPREFIX=${WINEPREFIX:-$HOME/VIctory-macOS/target/wineprefix-play}
export WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
export VICTORY_METAL_BOX="$OUT/box.txt"; rm -f "$OUT"/box.*
W="Z:${OUT//\//\\}"
/usr/bin/caffeinate -dim /usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$EXE" "$W\\smoke.metallib" "$W\\smoke.desc"
