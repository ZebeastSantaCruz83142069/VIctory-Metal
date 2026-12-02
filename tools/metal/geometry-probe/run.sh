#!/bin/bash
# Usage: tools/metal/geometry-probe/run.sh <vertex shader container (DXBC)>...
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PATH="$HOME/.cargo/bin:$PATH"
CARGO_TARGET_DIR="$ROOT/target/geometry-probe" cargo run -q --release --manifest-path "$ROOT/tools/metal/geometry-probe/Cargo.toml" -- "$@"
