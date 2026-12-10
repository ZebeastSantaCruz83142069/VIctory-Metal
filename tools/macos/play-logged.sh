#!/bin/bash
# Plays as tools/macos/repro-native.sh does, with the run's log kept as <tag>.log in the checkout's git-ignored
# bench-logs folder, and every frame longer than 100 ms noted in it (VICTORY_METAL_HITCH_MS), so a run that stutters
# can be read afterwards.
#   VICTORY_GAME_EXE='Z:\path\to\title.exe' tools/macos/play-logged.sh <tag> [VICTORY_X=value ...]
# VICTORY_GAME_EXE is the full path of the title's executable (a Z:\ path or a macOS path); it may also be given as
# a VICTORY_GAME_EXE=... argument. Quit the title to end the log.
set -u
tag="${1:?a name for the log, e.g. city1}"; shift
for kv in "$@"; do export "$kv"; done
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
exe="${VICTORY_GAME_EXE:-}"
[ -n "$exe" ] || { echo "usage: VICTORY_GAME_EXE=<full path of the title's executable> $0 <tag> [VICTORY_X=value ...]" >&2; exit 2; }
: "${VICTORY_METAL_HITCH_MS:=100}"; export VICTORY_METAL_HITCH_MS
mkdir -p "$REPO/bench-logs"
echo "log: $REPO/bench-logs/$tag.log"
# Rays (tools/macos/rays.sh, with replacement shaders you supply) follow the launcher's default; RAYS=1 goes through
# tools/macos/play-rays.sh. RAYS=compute (tools/macos/rays-compute.sh: the title's own ray programs alone, no
# replacement shaders) and RAYS=0 pass through to the launcher.
launcher="$REPO/tools/macos/repro-native.sh"
[ "${RAYS:-}" = 1 ] && launcher="$REPO/tools/macos/play-rays.sh"
exec "$launcher" "$exe" > "$REPO/bench-logs/$tag.log" 2>&1
