#!/bin/sh
# Starts the title with the launcher's default settings (see README.md).
# Usage: tools/macos/play-main-mac.sh <the title's executable> [more victory arguments]
# Any switch you set yourself before running this wins over the defaults below.
[ -n "$1" ] || { echo "usage: $0 <the game's executable>" >&2; exit 2; }
exe="$1"; shift
# A macOS path (/Users/...) becomes the Z: drive path Wine gives the same file.
case "$exe" in /*) exe="Z:$(printf '%s' "$exe" | tr '/' '\\')" ;; esac
# The BCPack tables file (VICTORY_BCPACK_TABLES, docs/tuning.md) the same way.
case "${VICTORY_BCPACK_TABLES:-}" in /*) VICTORY_BCPACK_TABLES="Z:$(printf '%s' "$VICTORY_BCPACK_TABLES" | tr '/' '\\')"; export VICTORY_BCPACK_TABLES ;; esac
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
# The title's own lighting on the Mac GPU's ray-tracing hardware (tools/macos/rays.sh): the stand-ins below
# (VICTORY_AMBIENT, VICTORY_ALPHA_LIGHT, VICTORY_RAY_SKIP) left out, global illumination at medium, the upscaler at
# balanced. Native Metal backend only (VICTORY_GPU=metal). Read first, so that its settings win over the stand-ins'.
# RAYS=0 turns it off: the stand-ins, GI and the upscaler as settings.ini has them.
# The rays need tracing replacement shaders (shaders/replace/README.md), which VIctory does not ship: with none in
# shaders/replace and no VICTORY_SHADER_REPLACE_DIR, RAYS defaults to 0 and the title runs on its translated shaders.
# RAYS=compute is ray-traced lighting with no replacement shaders (tools/macos/rays-compute.sh): the console's builder
# and the title's own ray programs run as translated compute, with no Metal ray queries.
rays_default=0
if ls "$(dirname "$0")/../../shaders/replace/"*.compute.views > /dev/null 2>&1 || [ -n "${VICTORY_SHADER_REPLACE_DIR:-}" ]; then
  rays_default=1
fi
if [ "${VICTORY_GPU:-}" = metal ]; then
  case "${RAYS:-$rays_default}" in
    0) ;;
    compute) . "$(dirname "$0")/rays-compute.sh" ;;
    *)
      [ "$rays_default" = 1 ] || echo "play-main-mac.sh: RAYS=1 without replacement shaders: tracing programs will be dropped" >&2
      . "$(dirname "$0")/rays.sh" ;;
  esac
fi
d VICTORY_PATCH_MASKED all;        d VICTORY_FAULT_TRACKING 1
d VICTORY_HALVES_LOCAL 1;          d VICTORY_HALVES_SHARED_LDS 1
d VICTORY_HALVES_EXCHANGE 1;       d VICTORY_HALVES_WALK 1
d VICTORY_GUARD_LOOKUP 1;          d VICTORY_AMBIENT estimate
d VICTORY_MAPDATA_BUDGET 40;       d VICTORY_COPY_ORDER split
d VICTORY_BATCH_CLAMPS 1
# The switches that name the title's shader programs (VICTORY_UAV_SIZE_LEVEL0, VICTORY_HALVES_WHOLE_WAVE_LDS,
# VICTORY_NO_DEPTH_WRITE, VICTORY_TEXTURE_BACK) take their defaults from the title profile's [shaders]
# (crates/victory-gpu/src/title_defaults.rs); one set here wins.
d VICTORY_HEAP_LOCKS 1;            d VICTORY_HEAP_SYNC_THREADS 4
d VICTORY_ASYNC_SUBMIT 1;          d VICTORY_ASYNC_PREWARM 1
d VICTORY_ASYNC_HEAP_SYNC 1;       d VICTORY_ASYNC_SIGNALS 1
d VICTORY_ASYNC_SETTLE_ALL 1;      d VICTORY_ALIAS_BUFFERS 1
d VICTORY_CENSUS_FAST 1;           d VICTORY_CENSUS_BATCH 1
d VICTORY_SHADER_OPT 64;           d VICTORY_AMBIENT_FLOOR 0.1
d VICTORY_PLACED_TWIN 1;           d VICTORY_AMBIENT_REFLECT_FLOOR 0.15
d VICTORY_SKIP_PIPELINES '';      d VICTORY_HALVES_WHOLE_WAVE 1
d VICTORY_ALPHA_LIGHT 0;          d VICTORY_RAY_SKIP activate,shadow
d VICTORY_NULL_PAGE 1
d VICTORY_METAL_BC_CASTS 1
d VICTORY_DSTORAGE_ORDER 1
d VICTORY_AMBIENT_SKY 0.36,0.01,0.4
d VICTORY_HEAP_SYNC_FAST 1;       d VICTORY_EXPOSURE_REALTIME 1
# Constant buffer views and placed views are named whole in their records, with no table lock (the lock cost about
# 40 ms a frame with six threads creating views: 91.6 -> 45.9 ms on an M5 Pro 24 GB).
d VICTORY_VIEW_INLINE all
d VICTORY_HALVES_LDS_ROUNDS 1;     d VICTORY_PLACED_AT_ONCE keep
d VICTORY_INPUT_LATCH 1;           d VICTORY_INPUT_REFOCUS 1
# PC keyboard and mouse controls: click the window to capture the mouse for the camera, left / right click are the
# triggers, F8 or Option+Esc gives the cursor back. The settings menu's Controls page (F10) sets the mouse speed.
# VICTORY_KEYMAP=legacy turns the PC layout off.
d VICTORY_KEYMAP pc
d VICTORY_INPUT_WATCH 1;           d VICTORY_STICK_DEADZONE 0.15
d VICTORY_TIME_STEP_MAX 0.25;     d VICTORY_DESCRIPTOR_AS_DATA 1
d VICTORY_PAD_REARM 1;            d VICTORY_PAD_RUMBLE 0
d VICTORY_SLOT_STEPS batch;       d VICTORY_QUAD_SWAP 1
d VICTORY_VETTED_PAGES 1;         d VICTORY_WATCH_RUNS 1
# Presses Enter on the first screens (20, 30 and 40 s in). Set VICTORY_KEYS= to turn it off.
d VICTORY_KEYS 20:Enter,30:Enter,40:Enter
# Series S profile (--console series-s): show the world's plane, with the subtitles drawn over it.
case " $* " in *series-s*) d VICTORY_PRESENT_PLANE 0; d VICTORY_PRESENT_COMPOSITE 1;; esac
# Native Metal (VICTORY_GPU=metal). On Macs with 32 GB or less: empty Metal heaps go back once the device holds more
# than 45% of the Mac's memory, and memory is logged every 5 s.
if [ "${VICTORY_GPU:-}" = metal ]; then
  # Off unless set: VICTORY_METAL_NATIVE_SAMPLES=1 leaves compute shaders' biased samples to Apple's converter (the
  # rewrite as gradient samples, VICTORY_BIAS_AS_GRADIENTS, is for D3DMetal, and its DerivFineX/Y are wrong where compute
  # threads are not quads and across a cube's faces) and the bridge keeps the converter's sample-NaN-to-zero flag on
  # Apple 10. This is a launcher default rather than a change in crates/victory-gpu/src/shader_cache.rs, whose source is
  # part of the translation cache's key. VICTORY_BIAS_AS_GRADIENTS=1 still overrides.
  [ "${VICTORY_METAL_NATIVE_SAMPLES:-}" = 1 ] && d VICTORY_BIAS_AS_GRADIENTS 0
  mem=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  if [ "$mem" -gt 0 ] && [ "$mem" -le 34359738368 ]; then
    d VICTORY_METAL_BUDGET_GB "$(awk -v m="$mem" 'BEGIN{printf "%.1f", m/1073741824*0.45}')"
    d VICTORY_METAL_MEMLOG 1
    # No mip level is left out. With the two finest levels left out, characters' skin showed coloured noise where the
    # title copies skin parts into textures missing those levels. It fits in memory with VICTORY_MIPS_ON_CARD,
    # VICTORY_METAL_ALIAS_SHARE and VICTORY_PAGER_ARENA (11.6 GiB on the device). 2 puts the old setting back.
    d VICTORY_METAL_TEX_MIP_DROP 0
  fi
  # Runs of 128 or more compute dispatches go to a concurrent encoder (lowest 5 s windows from about 10 to 16 fps on a
  # 24 GB M5 Pro; 128 beat 256 by 0.5 fps, 512 was worse). 0 turns it off.
  d VICTORY_METAL_CONCURRENT_RUN 128
  # App Nap off for the title's process alone (a process activity in the Metal bridge): runs that App Nap caught fell
  # from 25.7 fps to 18-23 fps. 0 turns it off.
  d VICTORY_METAL_NO_APP_NAP 1
  # Typed-view shadows packed into 4 MiB slabs instead of a 64 KiB buffer each: unpacked they grew about 50 MiB a minute
  # until command buffers ran out of memory at ~40 minutes; packed, the buffer heaps stay flat. 0 turns it off.
  d VICTORY_METAL_SHADOW_SLABS 1
  # Those shadows are copied again from title memory before each submission, so the title's per-frame typed data does
  # not freeze (vehicles' headlamps flashed every other frame without it). "spans" copies them with one read for each
  # run of shadows lying close together instead of one system call a shadow: in scenes with more than 10,000 shadows
  # the copy a shadow at a time took 65 of an 85 ms frame on the render thread (10-12 fps); with spans the frame stays
  # GPU-bound (47 ms, 20-21 fps on a 24 GB M5 Pro). 1 copies a shadow at a time, 0 turns it off.
  d VICTORY_METAL_SHADOW_REFRESH spans
  # Distant trees and buildings no longer pop in and out: the meshlet cull 4fb41636's indirect dispatch read a stale group
  # count when the passes that fill it were in the same command buffer, so the command buffer is committed in front of it
  # (VICTORY_DRAIN_BEFORE=<hash prefixes>[:cut], empty turns it off). ":cut" commits without waiting for the GPU (waiting
  # cost three quarters of the frame rate). And the depth pyramid build 2dc60219 reads its 3x3 taps as minimum gathers
  # of 2x2 texels, so an occluder no longer hides objects behind thin gaps (VICTORY_CONSERVATIVE_HIZ, 0 turns it off).
  d VICTORY_DRAIN_BEFORE 4fb41636:cut
  d VICTORY_CONSERVATIVE_HIZ 1
  # New allocations go on a pending list instead of waiting on the residency lock a commit holds, and commits run on a
  # background thread (city: 13.7 / 12.1 -> 15.0 fps mean, lock waits from ~500 ms in 5 s to 0). 0 turns them off.
  d VICTORY_METAL_RESIDENCY_QUEUE 1
  d VICTORY_METAL_ASYNC_RESIDENCY 1
  # The residency set is not attached to the queue but made resident after each commit. Attached, once the set passes
  # half its wired limit the driver unwires and rewires 8 to 12 GiB at submissions, 100 to 240 ms with the GPU idle
  # (frames over 100 ms from 140 to 18, 21.3 -> 25.2 fps; 0.4 to 1.7 GiB more stays wired). 0 turns it off.
  d VICTORY_METAL_RESIDENCY_DETACH 1
  # Title commits of 64 MiB or more are wrapped as 32 MiB steps made resident only once used, so memory the title
  # commits and never writes is not wired (wired memory 15.9 -> 14.3 GiB, far fewer memory-pressure warnings). 0 turns it off.
  d VICTORY_METAL_LAZY_RESIDENCY 1
  # Compute dispatches overlap until a direct dispatch changes the pipeline or the title's own barrier, and a single
  # uncounted indirect dispatch runs from the title's arguments with no clamp ahead of it (5 ms less GPU time a frame).
  # 0 turns each off; VICTORY_METAL_SERIAL_COMPUTE=1 is the old order (`pipeline` showed wrong exposure, 0 a white screen).
  # With it VICTORY_METAL_CONCURRENT_RUN has nothing to do.
  d VICTORY_METAL_SERIAL_COMPUTE direct
  d VICTORY_METAL_DIRECT_INDIRECT_COMPUTE 1
  # Picture fixes: a mesh record of (n, 0, 0) runs as (n, 1, 1), integer targets are cleared as D3D clears them, the
  # depth plane is copied between D32_FLOAT_S8X24 and D32_FLOAT, a refused wrap is tried again, and a pipeline Apple's
  # compiler service dropped is made once more.
  d VICTORY_METAL_MESH_N00 1
  d VICTORY_METAL_INT_CLEARS 1
  d VICTORY_METAL_DEPTH_PLANE_COPY 1
  d VICTORY_METAL_WRAP_RETRY 1
  d VICTORY_METAL_COMPILE_RETRY 1
  # EXEC of a wave64 program run as two halves is balloted where it is written. The shader cache keys on it: the first
  # sessions with it translate every program again.
  d VICTORY_HALVES_EXEC_BALLOT 1
  # Stalls: a use waits 12 to 100 ms for a new pipeline and is then left out for the frame instead of holding it up to
  # half a second; held GPU work is tested every millisecond; AMD-only instructions are rewritten at their first trap;
  # a DirectStorage read that needs no staging starts ahead of one that waits for it.
  d VICTORY_LIVE_BUDGET 1
  d VICTORY_METAL_HELD_POLL 1
  d VICTORY_REWRITE_TRAPS 1
  d VICTORY_DSTORAGE_UNSTAGED 1
  # Write faults: a write to a 4 KiB page of a guarded block that no tracker's bytes lie on opens that page alone, and a
  # texture's tracker covers only the levels uploaded (238 -> 96 write faults a frame). A texture that stays coarse or
  # stale would be these: 0 to rule out.
  d VICTORY_WATCH_SUBPAGES 1
  d VICTORY_METAL_TRACK_LEVELS 1
  # Eight recording threads for the title's render phases instead of five (turns the title's async compute off): about
  # 1 fps more with the camera swinging, far fewer windows under 20 fps.
  d VICTORY_SUBRENDER_WORKERS 8
  # A render target the title did not make for unordered access gets no shader write ahead of need, which lets an Apple
  # GPU compress it losslessly. 0 turns it off.
  d VICTORY_METAL_RT_COMPRESS 1
  # Apple's MetalFX temporal scaler in place of the title's FidelityFX upscaler. It needs Wine's loader signed, which
  # victory.sh does; unsigned it falls back to MetalFX spatial. 0 gives the title's own upscaler back; spatial and
  # bilinear are the others.
  d VICTORY_FIDELITYFX_METALFX temporal
  # MetalFX frame interpolation: a frame made between every two the title presents, from the temporal upscale's depth and
  # motion vectors (macOS 26 or later; needs VICTORY_FIDELITYFX_METALFX=temporal). A fast pan shows streaks at the edge of
  # made frames, and the real frame is shown half a frame later. 0 turns it off.
  d VICTORY_METALFX_FG 1
  # A wrap that overlaps no other is added without the lock that every heap slot built on a recording thread reads
  # (recording threads stood 7 ms of a 49 ms frame on it; 2 to 4 ms shorter frames at like load). 0 turns it off.
  d VICTORY_METAL_WRAP_FAST 1
  # The settings menu over the title (F10, or a pad's View and Menu buttons together), saved as settings.ini beside the
  # saves: MetalFX upscaler, frame generation, window scaling, frame-rate counter and the title's own graphics settings,
  # changed while it runs. With nothing set in the file it changes nothing. 0 turns it off.
  d VICTORY_SETTINGS_MENU 1
  # A render target the title gave up at its frame reset is released once nothing has looked it up for 300 frames, no
  # texture of its size stands at its memory and nothing else holds it. Without it targets from before a reset (a
  # settings change that "resets") stay beside the new ones: render-target heaps 1.76 -> 3.1 GiB at each reset. 0 turns it off.
  d VICTORY_METAL_TARGET_EVICT 1
  # Frame interpolation gets mended motion vectors (placeholder vectors filled from the nearest-depth neighbour, moving
  # edges widened by a pixel) and the title's own camera (near 0.15, far 10000, 38 degrees) in place of a fixed 0.1,
  # 1000 and 60. "FG motion clean-up" in the settings menu toggles it in play. 0 turns it off. With it comes a fixed
  # exposure of 1.0 for the temporal scaler; VICTORY_METALFX_AUTO_EXPOSURE=1 is the old behaviour.
  d VICTORY_METALFX_FG_CLEAN 1
  # A block of title memory is guarded and opened under the lock of its 4 MiB stripe instead of one guard lock held across
  # calls into Wine (guard-lock waits 43.4 -> 10.7 ms a frame, 20.6 -> 22.0 fps). It changes every path that protects
  # title memory: a stale texture, a freeze or a crash in a write would be this, 0 to rule out.
  d VICTORY_WATCH_STRIPES 1
  # The window is drawn at the display's own pixels (two a point on a Retina display) instead of macOS doubling a
  # drawable of one pixel a point. Black screens with it were reported on one Mac: 0 turns it off.
  d VICTORY_METAL_RETINA 1
  # Left off: VICTORY_WATCH_TAKE_MANY, VICTORY_WATCH_BATCHES, VICTORY_METAL_UNMAP_BATCH and VICTORY_METAL_PUMP_WRAP_CACHE
  # (no frame rate gained, three times the write faults) and VICTORY_WATCH_READ_AHEAD (it opened no block ahead).
  # A copy that names a mip level VICTORY_METAL_TEX_MIP_DROP left out goes on with the texture made again whole, where the
  # copy itself was dropped before (skin in coloured noise). 0 turns it off.
  d VICTORY_METAL_MIP_COPY_WHOLE 1
  # The title's mip streaming replaced: a streamed texture's levels live on the GPU only, at the levels streamed in
  # (about 1 fps more, device peak 13.5 GiB against 14.7 to 15.0, 1.0 GiB less wired). 0 turns it off.
  d VICTORY_MIPS_ON_CARD 1
  # The alias pool's render targets share GPU memory where the title has them share pages (1.0 GiB less at the device's
  # peak, a reset takes 0.3 to 0.4 GiB where it took 1.3). Skin in coloured noise was seen in some runs with it and not
  # explained: 0 turns it off.
  d VICTORY_METAL_ALIAS_SHARE 1
  # The title's stream pool (3,977 MiB wired whole as a Series S) is never made; its pager hands out an arena that
  # becomes memory in 32 MiB steps and gives empty steps back (wired 13.2 -> 11.1 GiB, about 1.5 fps more). It needs
  # VICTORY_MIPS_ON_CARD=1 and residency asked for again every 250 ms (VICTORY_METAL_RESIDENCY_KEEP; without it macOS
  # dropped 3 GiB of the residency set for seconds, the picture black meanwhile). VICTORY_PAGER_ARENA=0 turns it off.
  d VICTORY_PAGER_ARENA 1
  d VICTORY_METAL_RESIDENCY_KEEP 250
  # Texture and sampler view entries kept by view index, so a slot given a view made before skips the view table, the
  # texture lookup and the sampler map (about 1 fps more). 0 turns it off.
  d VICTORY_METAL_VIEW_CACHE 1
  # Placed texture views kept by record, their shards swept again only after they grow, and texture pages last seen all
  # zero compared with zeros before they are hashed (level with the baseline, the picture the same). 0 turns each off.
  d VICTORY_METAL_PLACED_CACHE 1
  d VICTORY_METAL_AMORTIZE_VIEW_PRUNE 1
  d VICTORY_METAL_CLEAN_VERIFY 1
  # Left off: VICTORY_METAL_VIEWED_SCAN and VICTORY_METAL_LATE_ENTRIES (with the view cache together, coloured blocks over
  # skin in one run); VICTORY_APU_ASYNC, VICTORY_DSP_ASYNC, VICTORY_DSP_RAMP, VICTORY_AUDIO_PRIORITY and
  # VICTORY_PROCESS_PRIORITY (together 1 to 2 fps slower).
  # Left off: VICTORY_BCPACK_FAST (under Rosetta 1.2 to 1.3 times faster for 256 KiB of output or more, 8 to 10 % slower
  # for smaller BC7 and BC6H textures).
fi
# Slow state (docs/SLOW-RUNS.md "Optional: the wire limit"): raising the limit needs root, so only a hint,
# and only on Macs with 48 GB or more (the only size measured).
[ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 51539607552 ] ||
  [ "$(sysctl -n vm.global_user_wire_limit 2>/dev/null || echo 0)" -ge 68719476736 ] ||
  echo "play-main-mac.sh: runs may slow down partway; see docs/SLOW-RUNS.md \"Optional: the wire limit\" (needs sudo)" >&2
exec "$(dirname "$0")/victory.sh" run --execute "$exe" "$@"
