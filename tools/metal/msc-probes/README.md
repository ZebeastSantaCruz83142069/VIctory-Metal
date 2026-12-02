# MSC probes (typed buffers, typed gap, mesh, per-stage b0, static samplers)

BINDING_SYNC.md §4 probes 2 and 6; probes 2b (`fold`) and 7 (`mesh`) are described below. Results of 2 and 6 are in BINDING_SYNC.md §8.

HLSL in `hlsl/` is compiled with D3DMetal's dxcompiler (through the `dxc-d3dmetal` helper), converted with the `libmetalirconverter.dylib` D3DMetal ships (no separate Metal Shader Converter install needed; `/usr/local/lib/libmetalirconverter.dylib` is the fallback), and run on the GPU.

```bash
WINE=<crossover wine> VICTORY_HELPER_DXC=<dxc-d3dmetal> tools/metal/msc-probes/run.sh [typed] [fold] [mesh] [stages] [samplers]
SHOW_REFLECTION=1 ...      # prints the static-sampler shader's reflection JSON
DUMP=1 ... typed           # prints the first words the typed reads returned
tools/metal/msc-probes/run.sh fold    # needs neither WINE nor DXC: only cargo and a converter
```

- `fold` (probe 2b): the emitter's own typed-gap DXIL (`victory_shader::emit::Options::typed_gap`, `VICTORY_METAL_TYPED_FOLD=1`), made by `tools/metal/msc-smoke typed`, through the converter and on the GPU, on texture buffer views folded the way `identity::make_buffer_view` folds them (the view starts at the aligned offset below the title's view, its width is the gap plus the elements). It reads typed elements and a typed view's size as data, and writes typed elements, in 1-, 2-, 4-, 8- and 16-byte formats at ten offsets each; a second pass leaves the gap out of the shader and only in the entry's metadata (the converter's misalignment field) to show whether the converter honours it.
- `mesh` (probe 7): a DXC mesh stage (`numthreads(64)`) and pixel stage, converted with the root signature flags the game uses for graphics (0xc01) and compute's (0xc00), the mesh stage's reflection (`IRShaderReflectionCopyMeshInfo`) read, a mesh pipeline made and drawn with the reflected threadgroup size and, as controls, with 32 and 128 threads.

Knobs used to rule out other encodings of the typed-buffer misalignment: `FIELD_SHIFT`, `FIELD_BYTES`, `NO_VIEW_ID`, `NO_TYPED_BIT`, `VA_BASE`, `MSC_COMPAT`.
