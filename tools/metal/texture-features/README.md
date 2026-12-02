# Texture features probe

BINDING_SYNC.md §4 probe 7, the Metal side. It checks `Depth32Float` with ShaderWrite (compute writes, then a depth pass, and an `R32Float` view) and 64-bit `atomic_max`/`atomic_min` on `RG32Uint`. Results are in BINDING_SYNC.md §7.

```bash
tools/metal/texture-features/run.sh [depth] [atomics]
MTL_DEBUG_LAYER=1 tools/metal/texture-features/run.sh depth   # shows the depth write is not legal
TRY_DEPTH_VIEW=1 tools/metal/texture-features/run.sh depth    # tries the R32Float view (Metal aborts)
```
