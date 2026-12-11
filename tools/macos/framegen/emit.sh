#!/bin/sh
# Prints the frame generator's Objective-C for the bridge's single translation
# unit (tools/macos/metal-bridge.sh compiles `emit.sh head`, the bridge's own
# source and `emit.sh tail` as one file):
#   emit.sh head   the declarations (fg-api.sh) and the parts that need only
#                  Metal: FGPace, FGFlow, FGSynth, FGGameMotion, FGMetalFX, FGQuality
#   emit.sh tail   fg-core.sh: the present hook. It comes after the bridge's
#                  source because it uses the bridge's statics.
# tools/metal/framegen-test compiles `emit.sh head` with its own main.
# Each part gets a #line so compiler messages name the part (line numbers
# count from the part's printed text, not from its .sh file).
set -e
d="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
head) parts="fg-api fg-pace fg-flow fg-synth fg-mv fg-metalfx fg-qa" ;;
tail) parts="fg-core fg-gamemv" ;;
*) echo "usage: $0 head|tail" >&2; exit 2 ;;
esac
for p in $parts; do
    printf '#line 1 "framegen/%s.sh"\n' "$p"
    sh "$d/$p.sh"
done
