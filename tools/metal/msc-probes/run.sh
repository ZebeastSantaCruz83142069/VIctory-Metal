#!/bin/bash
# Probes 2, 2b, 6 and 7 through the Metal Shader Converter.
# Usage: tools/metal/msc-probes/run.sh [typed] [fold] [mesh] [stages] [samplers]   (default: all)
# The converter: MSC_LIB, else the one D3DMetal ships (next to WINE's), else
# /usr/local/lib/libmetalirconverter.dylib. typed, stages, samplers and mesh compile their HLSL
# with D3DMetal's DXC: they need WINE (CrossOver's wine) or DXC_LIB, and VICTORY_HELPER_DXC
# (dxc-d3dmetal; tools/macos/dxc-d3dmetal.sh builds it). fold needs neither: its DXIL is
# victory-shader's own (tools/metal/msc-smoke, `typed`), so it needs cargo.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT="$ROOT/target/msc-probes"
mkdir -p "$OUT"
if pgrep -qf game_scarlett; then echo "the game is running; run this when it isn't" >&2; exit 1; fi
RES="$(dirname "${WINE:-/nonexistent/bin/wine}")/../lib/external/D3DMetal.framework/Versions/A/Resources"
if [ -z "${MSC_LIB:-}" ]; then
    if [ -f "$RES/libmetalirconverter.dylib" ]; then MSC_LIB="$RES/libmetalirconverter.dylib"
    else MSC_LIB=/usr/local/lib/libmetalirconverter.dylib; fi
fi
export MSC_LIB
PROBES=("$@")
[ ${#PROBES[@]} -gt 0 ] || PROBES=(typed fold stages samplers mesh)
HLSL=0
for p in "${PROBES[@]}"; do [ "$p" = fold ] || HLSL=1; done
if [ $HLSL = 1 ]; then
    export DXC_LIB="${DXC_LIB:-$RES/libdxcompiler.dylib}"
    DXC="${VICTORY_HELPER_DXC:?set VICTORY_HELPER_DXC to the dxc-d3dmetal helper}"
    for f in "$HERE"/hlsl/*.hlsl; do
        n=$(basename "$f" .hlsl)
        case $n in vs_*) p=vs_6_6;; ps_*) p=ps_6_6;; ms_*) p=ms_6_5;; as_*) p=as_6_5;; *) p=cs_6_6;; esac
        "$DXC" -T $p -E main -Fo "$OUT/$n.dxil" "$f"
    done
fi
case " ${PROBES[*]} " in *" fold "*)
    export PATH="$HOME/.cargo/bin:$PATH"
    CARGO_TARGET_DIR="$ROOT/target/msc-smoke" cargo run -q --release --manifest-path "$ROOT/tools/metal/msc-smoke/Cargo.toml" -- typed "$OUT" >/dev/null
esac
clang -arch x86_64 -O2 -fobjc-arc -framework Metal -framework Foundation -o "$OUT/msc_probes" "$HERE/msc_probes.m"
DXIL_DIR="$OUT" exec "$OUT/msc_probes" "${PROBES[@]}"
