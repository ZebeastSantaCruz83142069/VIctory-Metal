# Ray-traced lighting on the Mac GPU's ray-tracing hardware, for replacement shaders you supply
# (shaders/replace/README.md). Not run by itself: play-main-mac.sh reads it first, on the native Metal backend
# (VICTORY_GPU=metal, as repro-native.sh and play-logged.sh start it), when replacements are present, unless RAYS=0.
# It uses play-main-mac.sh's d() and arguments. Any switch set before the launcher wins.
d VICTORY_METAL_RT only
d VICTORY_METAL_RT_FREE 1
d VICTORY_METAL_RT_REFIT 1
d VICTORY_METAL_RT_COPY 1
d VICTORY_METAL_RT_COMPACT 1
d VICTORY_METAL_RT_ORDERED 1
d VICTORY_METAL_RT_POSITIONS_MB 256
# The replacements taken: every program with a tracing replacement in shaders/replace (each <hash>.compute.views),
# or, with RAYS_PLUS=1, every replacement there. VICTORY_SHADER_REPLACE=<hash>[,<hash>...] set before the launcher
# names them yourself (needed with VICTORY_SHADER_REPLACE_DIR).
replace_dir="$(dirname "$0")/../../shaders/replace"
if [ "${RAYS_PLUS:-}" = 1 ]; then
  picked=$(ls "$replace_dir"/*.hlsl 2>/dev/null | sed 's|.*/||; s|\..*||' | sort -u | paste -sd, -)
else
  picked=$(ls "$replace_dir"/*.compute.views 2>/dev/null | sed 's|.*/||; s|\..*||' | paste -sd, -)
fi
[ -n "$picked" ] && d VICTORY_SHADER_REPLACE "$picked"
# With the console's structure builder not called, tracing counts as held back, so the launcher's VICTORY_RAY_SKIP
# (default activate,shadow) would leave out the screen probes' ray choice in every frame; 0 runs it. And the two
# stand-ins for rays that never hit are off: VICTORY_AMBIENT (an even fill light) and VICTORY_ALPHA_LIGHT (clears the
# fog and glass light volume). VICTORY_AMBIENT=estimate VICTORY_ALPHA_LIGHT=0 put the launcher's back.
d VICTORY_RAY_SKIP 0
d VICTORY_AMBIENT ''
d VICTORY_ALPHA_LIGHT ''
