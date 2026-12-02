# Native Metal backend: architecture

Status: design, nothing implemented yet. Base: `merge-main-mac` (halfwave50 `main-mac` with the cherrypicker-ottco stack).

## Today: the title's GPU work under Wine and D3DMetal

1. **Entry.** The title calls D3D12.X vtables. The command lists keep their put pointer and limits at zero, so every packet arrives as a call (`victory-gpu/src/lib.rs`, `list.rs`).
2. **Recording.** `list.rs` records straight onto a host `ID3D12GraphicsCommandList` (`host.rs:HostList`).
   - `draw.rs:State` holds the draw state. `prepare` and `bind` set the host PSO, root signature and user data, and refresh host copies.
   - Title GPU copies on title memory become CPU steps (`host.rs:Step`: Copy, Move, Fill, Refresh, GpuWrite, Texture, Heap, Memory).
3. **Submit.** `queue.rs:execute` cuts lists at waits and holds them (`hold.rs`). Then `Host::execute_title` (`host/unwaited.rs`) calls `Host::run` (`host.rs`), which does, in order:
   1. evict;
   2. sync the descriptor heaps;
   3. upload heap textures;
   4. run each list's CPU steps into a `Batch`;
   5. refresh the shadows;
   6. `ExecuteCommandLists`, Signal, wait;
   7. finish: copy-back and bottom-of-pipe writes.

   With `VICTORY_ASYNC_SUBMIT` the finish is deferred. With `VICTORY_FLIGHTS` the next submission is prepared while one runs; at most one is on the GPU.
4. **Present.** `queue.rs:present` → `Host::present`: composite, `CopyResource` into the swap chain, `Present(0)`.
5. **Shaders.** `victory-shader` runs the stages gfx10 decode → `ir` (SSA) → `structure` → `range` → `resource` → `emit::lower`. The DXIL emitter (DXIL SM 6.6, about 16k lines) produces what D3DMetal compiles to Metal. Results are cached in `shader_cache.rs` and the pipeline library.

## Why this is slow on a 24 GB M5 Pro

Measured in the prison cell. The GPU is busy about 25 % of the time. The title's thread spends about 186 of 196 ms a frame inside our calls.

The root cause is that **D3DMetal refuses `OpenExistingHeapFromAddress*`** (`inplace_probe.rs`), so the host GPU cannot read title memory. Everything below follows from that:

| Cost (ms/frame) | Code | Needed only because of D3DMetal inside Wine? |
|---|---|---|
| Refresh copies, 72–80 (about 4,800 `take_split` calls) | `Batch::flush` → `Shadow::update` → `watch::Tracked::take_split` → `copy_mapped` | Yes |
| Guard faults, about 25 (about 1,000 a frame) | `watch.rs:on_write` | Mostly (textures and heaps would remain) |
| VirtualProtect, about 12 (about 3,000 calls) | `watch.rs:protect_noting` | Mostly |
| Copy-back, about 28 (48 MB) | `Host::finish` → `Shadow::copy_back*` | Yes |
| Heap sync, 13–27 | `descriptor::sync_heaps` | Partly (translating the descriptors would remain) |

About 87 % of the change checks and about 96 % of the copied bytes are on the title's physical-page views (`MapViewOfFile3`, MEM_MAPPED; `victory-hle/src/modules/xmem.rs`).

What we tried for zero-copy inside D3DMetal:
- `ALIAS_BUFFERS` (`mach_vm_remap` onto D3DMetal's buffers). It covers private memory only and saves 17 ms of copies.
- `PHYSICAL_TILES` (#653, reserved buffers on section heaps). It wires about 7.5 GB, too much for 24 GB.

## Target: a native Metal backend with title memory shared with the GPU

- On Apple Silicon a `MTLBuffer` made with `newBufferWithBytesNoCopy` over title memory is the same memory, with no copy.
- With buffers shared, these become unnecessary: the buffer side of `shadow.rs` (refresh, snapshots, copy-back), buffer tracking in `watch.rs`, `alias*.rs`, `tiled.rs`, `widened.rs`, most of `memory.rs`, and the one-flight limit.
- What remains:
  - textures (console tiling: detile, best moved to a compute pass reading the shared buffer);
  - translating console descriptors into Metal argument entries;
  - `twin.rs` (depth written through UAVs).

## Backend seam

The cut goes below `list.rs`, `draw.rs` and `hold.rs`, at `HostList` plus `Host`, as a `Backend` trait of about 50–60 operations:

1. **Memory:** `buffer_for(title range)`. D3D12 returns a shadow; Metal returns a NoCopy view plus an offset.
2. **Textures:** create, upload, detile.
3. **Descriptors:** write a slot from a decoded view; samplers.
4. **Pipelines:** `make(HostShader, state)` plus an archive (`MTLBinaryArchive` instead of the D3D12 pipeline library).
5. **Encoder:**
   - barriers or hazards;
   - render passes (Metal opens and closes passes; D3D12 binds targets per draw);
   - root arguments;
   - draw, dispatch, indirect (ICB or compute-generated);
   - mesh, copy, clear.
6. **Submit:** submit → ticket, poll, wait (`MTLSharedEvent`).
7. **Present:** a `CAMetalLayer` drawable.

These stay as they are:
- title-object emulation, `hold.rs`/`queue.rs`, `draw::State`;
- pipeline stream parsing;
- `victory-shader` up to `resource`;
- `shader_cache`.

## Process model (open: see MIGRATION_PLAN M0)

VIctory is an x86_64 PE under Wine and Rosetta. Metal can only be called from the Mac side of the process.

- **Option W, staying in Wine.** Our own x86_64 dylib (Objective-C/Metal) runs in the Wine process. The PE side talks to it through shared memory, with no ABI crossing per call. Title memory stays Wine's; NoCopy has to accept Wine's views.
- **Option N, a native host.** No Wine: our own loader, TEB/gs, SEH over signals, and HLE over POSIX. Native-Victory-macOS (LakshanSivakumar, GPL-3.0, now private upstream) does this; its pools are Mach memory entries plus NoCopy.

M0 decides between W and N.
