#!/bin/bash
# A native mesh draw of real DXIL under Wine (tools/metal/msc-smoke/examples/native_mesh.rs): DXC's
# mesh and pixel stages (tools/metal/msc-probes/hlsl, compiled with D3DMetal's DXC) and
# victory-shader's own one-triangle mesh program, converted by Metal Shader Converter on the Mac
# side and drawn from native lists whose mesh dispatches carry sizes 0, as the game records them.
# Builds victory-metal-host (x86_64 Mac dylib) and the PE example, and runs it under VIctory's Wine
# with the dylib injected, in a Wine prefix of its own (it never touches the game's).
# Needs WINE (CrossOver's wine, with D3DMetal) or the default Wine of tools/metal/writes/run.sh.
# Refuses to run while the game runs.
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
if pgrep -fl "victory.exe|GTA" >/dev/null; then
    echo "the game (or victory.exe) is running; not starting Wine" >&2
    exit 3
fi
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"
fi
OUT=${MESH_OUT:-$ROOT/target/native-mesh}; mkdir -p "$OUT"
# DXC through the dxc-d3dmetal helper (tools/macos/dxc-d3dmetal.sh builds it) over D3DMetal's library.
DXC=${VICTORY_HELPER_DXC:-$ROOT/target/dxc-d3dmetal}
[ -x "$DXC" ] || sh "$ROOT/tools/macos/dxc-d3dmetal.sh" "$DXC"
export DXC_LIB=${DXC_LIB:-$(dirname "$WINE")/../lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib}
HLSL=tools/metal/msc-probes/hlsl
"$DXC" -T ms_6_5 -E main -Fo "$OUT/ms.dxil" "$HLSL/ms_tri.hlsl"
"$DXC" -T ps_6_6 -E main -Fo "$OUT/ps.dxil" "$HLSL/ps_color.hlsl"
"$DXC" -T ps_6_6 -E main -Fo "$OUT/ps_flat.dxil" "$HLSL/ps_flat.hlsl"
# The emitter's mesh program: a victory-shader test writes it.
VICTORY_DXIL_OUT="$OUT" cargo test -q -p victory-shader --lib writes_the_emitters_mesh_program >/dev/null
cargo build -q --release -p victory-metal-host --target x86_64-apple-darwin
CARGO_TARGET_DIR="$ROOT/target/msc-smoke" cargo build -q --release --manifest-path tools/metal/msc-smoke/Cargo.toml --example native_mesh --target x86_64-pc-windows-gnullvm
TD=$(cargo metadata --format-version 1 --no-deps | /usr/bin/plutil -extract target_directory raw -o - -)
HOST="$TD/x86_64-apple-darwin/release/libvictory_metal_host.dylib"
EXE="$ROOT/target/msc-smoke/x86_64-pc-windows-gnullvm/release/examples/native_mesh.exe"
export WINEPREFIX=${WINEPREFIX:-$ROOT/target/wineprefix-metal-tests}
export WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
export VICTORY_METAL_BOX="$OUT/box.txt"; rm -f "$OUT"/box.*
W="Z:${OUT//\//\\}"
exec /usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$EXE" "$W\\ms.dxil" "$W\\ps.dxil" "$W\\emitted_ms.dxil" "$W\\ps_flat.dxil"
