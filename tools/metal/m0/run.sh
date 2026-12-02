#!/bin/bash
# Builds and runs the M0 probe under VIctory's Wine with our Metal dylib injected.
set -eu
cd "$(dirname "$0")"
OUT=${M0_OUT:-$PWD/out}; mkdir -p "$OUT"
clang -arch x86_64 -O2 -fobjc-arc -dynamiclib -framework Metal -framework Foundation -o "$OUT/m0metal.dylib" m0metal.m
x86_64-w64-mingw32-gcc -O2 -o "$OUT/m0probe.exe" m0probe.c
WINE=${WINE:-$HOME/VIctory-macOS/target/wine-cx/bin/wine}
export WINEPREFIX=${WINEPREFIX:-$HOME/VIctory-macOS/target/wineprefix-play}
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
BOX="$OUT/box.txt"; rm -f "$BOX" "$BOX.claimed"
export VICTORY_M0_BOX="$BOX"
DYLD_INSERT_LIBRARIES="$OUT/m0metal.dylib" "$WINE" "$OUT/m0probe.exe" "Z:${BOX//\//\\}"
