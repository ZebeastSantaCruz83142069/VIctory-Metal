# Migration plan

The old backend (D3D12 over D3DMetal) stays working throughout, and is switchable. Each milestone is:

1. compiled;
2. tested (Wine test suites by module);
3. checked for correctness (the picture in the prison cell and the opening);
4. benchmarked with the scripted prison-cell run (`bench-revisions.sh`: frame, pacing, opening).

Regressions are recorded in PROGRESS.md. Nothing is committed without the owner's signal.

## M0: feasibility probe (passed 28 Nov 2026; option W chosen, see DECISIONS D5)

The question: can our own Metal code run inside the Wine process and share title memory with the GPU?

1. **An x86_64 dylib inside the Wine process.**
   - It is loaded with `DYLD_INSERT_LIBRARIES`; our Wine build is unsigned.
   - Its constructor starts a thread that serves a mailbox in shared memory. The PE side writes requests there and waits, so no Win64/SysV call crosses.
2. **NoCopy over title memory.**
   - From the PE side: one `VirtualAlloc` region (MEM_PRIVATE) and one `MapViewOfFile3` view of a section (MEM_MAPPED, as xmem's physical pages).
   - From the dylib: `newBufferWithBytesNoCopy` (page aligned; Shared storage), a compute kernel that reads and writes the memory, and a check that each side sees the other's writes.
3. **Cost.** A mailbox round trip, and NoCopy creation time for 64 KiB to 256 MiB.

**Pass:** all of it works with coherent results. Then option W is open.
**Fail** (no load, NoCopy refused, or incoherent): option N, with a native host as Native-Victory does.

## M1: the bridge
- `victory.exe` (PE) talks to our x86_64 Mac dylib through a command ring in shared memory, with a doorbell. There is no per-call ABI crossing; the M0 mailbox round trip is 0.2 µs.
- Title ranges become NoCopy `MTLBuffer`s, cached per title allocation.
- Completion is a fence value the dylib writes into shared memory, so the PE side waits without Wine calls.
- `VICTORY_METAL=1` loads the dylib (`victory.sh`). Off by default.

## M2 revised (28 Nov 2026, after the submission census)
GTA VI submits no compute-only work: 22,468 submissions mix draws and dispatches, about 148 dispatches each.

Native compute alone would need ordering at every switch between D3DMetal's queue and ours. Through the CPU that costs more than it saves.

So:
- (a) Probe whether our dylib can reach D3DMetal's fences as `MTLSharedEvent`s (`D3D12_FENCE_FLAG_SHARED`). If it can, single dispatches can go native, ordered on the GPU.
- (b) Otherwise, M3 comes first: whole submissions natively, render path included (MSC for vertex, pixel and mesh shaders, render passes, textures). The compute path built so far (bridge, registry, heap entries, DXIL pipelines) is part of it.

## M2: native compute path

Compute lists with buffer-only bindings: `MTLComputePipelineState` from Metal Shader Converter (our DXIL SM 6.6 → metallib), argument buffer for the descriptor heap, NoCopy title memory, `MTLSharedEvent` fences.

## M3: render passes, textures, descriptors

- Render passes from the title's target state.
- Textures with detile on the GPU.
- Console descriptors translated to Metal argument entries.

## M4: present, residency, parity in the cell

- Present via `CAMetalLayer`.
- Residency on 24 GB (a lesson from Native-Victory: `useResource` per pass is too slow, and residency sets cause OOM below 32 GB).
- Parity in the prison cell.

## M5: remove what NoCopy makes unnecessary

The buffer side of `shadow.rs` and `watch.rs`, plus `alias*.rs` and `tiled.rs`. Only after parity.
