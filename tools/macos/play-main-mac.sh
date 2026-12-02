#!/bin/sh
# Starts the game with the settings main-mac is measured with (see README.md).
# Usage: tools/macos/play-main-mac.sh <the game's executable> [more victory arguments]
# Any switch you set yourself before running this wins over the defaults below.
[ -n "$1" ] || { echo "usage: $0 <the game's executable>" >&2; exit 2; }
exe="$1"; shift
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
d VICTORY_PATCH_MASKED all;        d VICTORY_FAULT_TRACKING 1
d VICTORY_HALVES_LOCAL 1;          d VICTORY_HALVES_SHARED_LDS 1
d VICTORY_HALVES_EXCHANGE 1;       d VICTORY_HALVES_WALK 1
d VICTORY_GUARD_LOOKUP 1;          d VICTORY_AMBIENT estimate
d VICTORY_MAPDATA_BUDGET 40;       d VICTORY_COPY_ORDER split
d VICTORY_BATCH_CLAMPS 1;          d VICTORY_UAV_SIZE_LEVEL0 07f451a14b13fecb
d VICTORY_TEXTURE_BACK 256x256f41,256x256f16,64x64f16,128x128f36
d VICTORY_HEAP_LOCKS 1;            d VICTORY_HEAP_SYNC_THREADS 4
d VICTORY_ASYNC_SUBMIT 1;          d VICTORY_ASYNC_PREWARM 1
d VICTORY_ASYNC_HEAP_SYNC 1;       d VICTORY_ASYNC_SIGNALS 1
d VICTORY_ASYNC_SETTLE_ALL 1;      d VICTORY_ALIAS_BUFFERS 1
d VICTORY_CENSUS_FAST 1;           d VICTORY_CENSUS_BATCH 1
d VICTORY_SHADER_OPT 64;           d VICTORY_AMBIENT_FLOOR 0.1
d VICTORY_PLACED_TWIN 1;           d VICTORY_AMBIENT_REFLECT_FLOOR 0.15
d VICTORY_SKIP_PIPELINES '';      d VICTORY_HALVES_WHOLE_WAVE 1
d VICTORY_ALPHA_LIGHT 0;          d VICTORY_RAY_SKIP activate,shadow
d VICTORY_HALVES_WHOLE_WAVE_LDS 03e3e26783a5799b,fd8393c7f4e0e3da,7168dd781ca7efb9,d2b169b82f67ec5b,edb8e66237fc38e6,049459e0c78e0d50,11276d0c8bbe180a
d VICTORY_NULL_PAGE 1
d VICTORY_METAL_BC_CASTS 1
d VICTORY_NO_DEPTH_WRITE edc1cad8ffb79bc9
d VICTORY_DSTORAGE_ORDER 1
d VICTORY_AMBIENT_SKY 0.36,0.01,0.4
d VICTORY_HEAP_SYNC_FAST 1;       d VICTORY_EXPOSURE_REALTIME 1
# Constant buffer views and placed views are named whole in their records, with no table lock: with six game
# threads creating views the table's lock cost about 40 ms a frame in the boat scene (M5 Pro 24 GB: 91.6 -> 45.9 ms).
d VICTORY_VIEW_INLINE all
d VICTORY_HALVES_LDS_ROUNDS 1;     d VICTORY_PLACED_AT_ONCE keep
d VICTORY_INPUT_LATCH 1;           d VICTORY_INPUT_REFOCUS 1
d VICTORY_INPUT_WATCH 1;           d VICTORY_STICK_DEADZONE 0.15
d VICTORY_TIME_STEP_MAX 0.25;     d VICTORY_DESCRIPTOR_AS_DATA 1
d VICTORY_PAD_REARM 1;            d VICTORY_PAD_RUMBLE 0
d VICTORY_SLOT_STEPS batch;       d VICTORY_QUAD_SWAP 1
d VICTORY_VETTED_PAGES 1;         d VICTORY_WATCH_RUNS 1
# Presses Enter on the first screens (20, 30 and 40 s in). Set VICTORY_KEYS= to turn it off.
d VICTORY_KEYS 20:Enter,30:Enter,40:Enter
# Series S profile (--console series-s): show the world's plane, with the subtitles drawn over it.
case " $* " in *series-s*) d VICTORY_PRESENT_PLANE 0; d VICTORY_PRESENT_COMPOSITE 1;; esac
# Faster, lower resolution: VICTORY_OUTPUT=1920x1080
# Native Metal (VICTORY_GPU=metal) on Macs with 32 GB or less: empty Metal heaps go back once the device holds
# more than 45% of the Mac's memory, and memory is logged every 5 s. On 24 GB or less the 2 finest mip levels
# of large sampled textures are left out (the world's textures otherwise fill the GPU working set).
if [ "${VICTORY_GPU:-}" = metal ]; then
  mem=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  if [ "$mem" -gt 0 ] && [ "$mem" -le 34359738368 ]; then
    d VICTORY_METAL_BUDGET_GB "$(awk -v m="$mem" 'BEGIN{printf "%.1f", m/1073741824*0.45}')"
    d VICTORY_METAL_MEMLOG 1
    [ "$mem" -gt 25769803776 ] || d VICTORY_METAL_TEX_MIP_DROP 2
  fi
  # Runs of 256 or more compute dispatches go to a concurrent encoder (the lowest 5 s windows of a run rose from about 10 to 16 fps on a 24 GB M5 Pro); 0 turns it off.
  d VICTORY_METAL_CONCURRENT_RUN 256
fi
# Slow state (docs/SLOW-RUNS.md "Optional: the wire limit"): raising the limit needs root, so only a hint,
# and only on Macs with 48 GB or more (the only size measured).
[ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 51539607552 ] ||
  [ "$(sysctl -n vm.global_user_wire_limit 2>/dev/null || echo 0)" -ge 68719476736 ] ||
  echo "play-main-mac.sh: runs may slow down partway; see docs/SLOW-RUNS.md \"Optional: the wire limit\" (needs sudo)" >&2
exec "$(dirname "$0")/victory.sh" run --execute "$exe" "$@"
