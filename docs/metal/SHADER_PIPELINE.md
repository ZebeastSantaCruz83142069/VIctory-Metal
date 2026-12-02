# Shader pipeline

## Today
`victory-shader`: gfx10 decode → `ir` (SSA) → `structure` (EXEC removed, per-lane booleans) → `range` → `resource` (descriptors traced to root parameters) → `emit::lower` (IR to `dx.op` LLVM 3.7 bitcode) → `emit::shader`/`container` (DXIL SM 6.6, `ResourceDescriptorHeap[]`, static samplers). D3DMetal compiles the DXIL. Wave64 programs run in two 32-lane halves (`host_wave32`, `halves_*`).

Reusable for Metal as is: gfx10, ir, structure, range, resource, native, io, and the `HostShader` binding contract (`emit/mod.rs`). DXIL-specific (about 16k lines): `emit/lower.rs`, `bitcode.rs`, `shader.rs`, `container.rs`, `validator.rs`.

## Route 1: Apple Metal Shader Converter (MSC)
Our DXIL into MSC (`libmetalirconverter`, metallib). No new emitter. Native-Victory does this. Their lessons:
- MSC refuses `WaveSize(64)`: every console wave is split into two 32-lane host waves; divergent cross-lane code is refused, and refused shaders skip their draws (their dark world).
- Unverified for us: whether MSC accepts our hand-written bitcode, mesh shaders and 64-bit heap atomics. Needs a probe (MSC must be installed: developer.apple.com/metal/shader-converter).

### Measured (28 Nov 2026, MSC 4.0.3 = 4.0 beta 3)
**Input:** the cache `wineprefix-play/.../victory/cache/shaders/8d6494359482a4da` holds 51,970 entries: 51,540 DXIL (30,725 unique) and 430 untranslated.

**Default target:** 29,535 accepted, 1,190 refused. All refusals are `dx.op.textureLoad.i32` with globally coherent textures: our locked 64-bit image atomics, marked with 0x4000 in `emit/lower.rs:9377`.

**With `--deployment-os=macOS --minimum-os-build-version=26.0.0 --minimum-gpu-family=Apple9`:**
- 30,725 of 30,725 accepted, 9,494 of them mesh shaders.
- Per shader, including tool start-up: 45 ms mean, 30 ms median, 0.84 s at most.
- Output metallib: 64.7 KB mean.
- Warnings: forward progress on the 1,190 lock shaders, and culldistance dropped on 8 shaders.

**Feature use:**

| Feature | Shaders |
|---|---|
| ResourceDescriptorHeap | 30,612 |
| SamplerDescriptorHeap | 15,157 |
| Wave ops (waveReadLaneFirst 21,583, quadReadLaneAt 9,362, ballot 3,977, …) | 25,197 |
| int64 | 10,258 |

**Not in the GTA VI set**, tested with programs from the emitter's own tests:
- WaveSize(64): refused ("Must be 32").
- Native `atomicBinOp.i64`: refused at every target.
- The same programs pass on the wave32 path, and with locks.

**Not tested yet:**
- running the converted shaders on the GPU;
- our explicit root signature layout;
- whether divergent wave ops behave correctly.

## Route 2: a direct MSL or AIR emitter
A second `lower` beside DXIL. Would let shaders take raw title pointers (retiring `memory.rs`'s page table) and use Metal's 32-wide SIMD groups directly. Much larger; only after Route 1 shows its limits.

## Pipeline caching
`shader_cache.rs` keys on the container and the translator build; the D3D12 pipeline library becomes an `MTLBinaryArchive`. Pipelines keep being built off the title's threads (`pipeline/make.rs`).
