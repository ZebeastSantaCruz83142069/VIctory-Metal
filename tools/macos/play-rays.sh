#!/bin/sh
# Starts the title with its own lighting on the Mac GPU's ray-tracing hardware (tools/macos/rays.sh), which is the
# launcher's default: this is tools/macos/repro-native.sh with RAYS=1 made sure of.
# Usage: tools/macos/play-rays.sh <the title's executable> [more victory arguments]
# RAYS_PLUS=1 takes every replacement in shaders/replace, not only the tracing ones (see rays.sh).
# Through repro-native.sh: it chooses the native Metal backend and names the bridge (VICTORY_GPU, VICTORY_METAL_DLL,
# WINEDLLPATH), without which no Metal structure is built, and then calls play-main-mac.sh, which reads rays.sh.
RAYS=1 exec "$(dirname "$0")/repro-native.sh" "$@"
