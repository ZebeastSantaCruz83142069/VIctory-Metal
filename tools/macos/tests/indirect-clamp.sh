#!/bin/sh
# Compile the production kernels on the local Metal device and check their outputs.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/victory-indirect-clamp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# Read the same MSL and job ABI that the bridge compiles.
awk '
  /^static const char \*CLAMP_SOURCE =/ { source = 1 }
  source { print; if (/";$/) { source = 0; got_source = 1 } }
  /^struct clamp_job \{/ { job = 1 }
  job { print; if (/^_Static_assert/) { job = 0; got_job = 1 } }
  END { if (!got_source || !got_job) exit 1 }
' "$here/../metal-bridge.sh" > "$tmp/clamp.h"

xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0 \
  -framework Foundation -framework Metal -I"$tmp" \
  "$here/indirect-clamp.m" -o "$tmp/indirect-clamp"
if [ "${1:-}" != "--build-only" ]; then "$tmp/indirect-clamp"; fi
