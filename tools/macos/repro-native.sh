#!/bin/bash
# Starts the game on the native Metal backend with exactly the settings the published numbers were measured with
# (docs/REPRODUCE.md). It is the launcher used on the M5 Pro 24 GB, with no paths of anyone's machine in it.
#   tools/macos/repro-native.sh /path/to/game_scarlett_master.exe [more victory arguments]
# Any VICTORY_* switch you set before running this wins over the values below (play-main-mac.sh sets the rest).
set -u
[ -n "${1:-}" ] || { echo "usage: $0 <the game's executable> [victory arguments]" >&2; exit 2; }
exe="$1"; shift
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
BRIDGE_DIR="${BRIDGE_DIR:-metal}"                       # a folder under target/ made by tools/macos/metal-bridge.sh
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
d VICTORY_GPU metal
d VICTORY_OUTPUT 1280x720
d VICTORY_METAL_DLL "Z:$(echo "$REPO" | tr '/' '\\')\\target\\$BRIDGE_DIR\\x86_64-windows\\victory_metal.dll"
export WINEDLLPATH="$REPO/target/$BRIDGE_DIR:${WINEDLLPATH:-}"
d VICTORY_MSC_LIB "$REPO/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
d VICTORY_NATIVE_CLEAR_LOOPS 1
d VICTORY_NATIVE_SSE4A 1
d VICTORY_METAL_MEMLOG 1
# Memory: 24 GB Macs get a 10.8 GB Metal budget and the 2 finest mips of big textures left out; play-main-mac.sh derives
# the budget for other sizes (45 % of the memory). The step limit is empty (the game's own 1/15 s limit applies).
d VICTORY_TIME_STEP_MAX ""
d VICTORY_METAL_TEX_MIP_DROP 2
cd "$REPO" || exit 1
exec bash tools/macos/play-main-mac.sh "$exe" --console series-s "$@"
