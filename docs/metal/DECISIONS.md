# Decisions

## D1: the target is the memory model, not a different translator (28 Nov 2026)
Measured: about 150–170 ms of a 186 ms frame is keeping title memory coherent with D3DMetal's GPU copies, because D3DMetal can't wrap existing memory. The GPU is busy 25 %. A native backend is worth building only with title memory shared with the GPU (`newBufferWithBytesNoCopy`); a native backend that still copies would not move the cell much. Shader work is not where the time goes in the cell.

## D2: keep the D3D12/D3DMetal backend until parity
The native backend lives behind a switch and a backend seam at `HostList`/`Host`; nothing of the old path is removed before the prison cell renders the same picture natively at least as fast.

## D3: first prove the process model (M0) before writing the backend
Option W (our Metal dylib inside the Wine process, mailbox in shared memory) vs option N (native host, as Native-Victory-macOS). Unverified risks: loading our dylib under Wine/Rosetta, and `newBufferWithBytesNoCopy` over Wine's file-mapping views (96 % of the copied bytes). M0 answers both.

## D5: option W, the native backend lives inside the Wine process (28 Nov 2026)
M0 showed it is possible:
- our dylib loads and runs Metal under Wine and Rosetta;
- NoCopy buffers over Wine's private memory and over its section views (including aliased views) are coherent both ways;
- making a buffer costs 11–48 µs;
- a mailbox round trip costs 0.2 µs.

This keeps Wine's loader, SEH, threads and HLE, which work today, and removes only what costs time: D3DMetal's copy model. A native host (option N) stays possible later if Wine itself shows up in profiles after M2.

## D6: one Metal buffer per title mapping; MSC only translates (28 Nov 2026)
- Partially overlapping NoCopy buffers lose updates inside one command buffer, whatever barrier is used (bridge test). So every title mapping gets one buffer (the VirtualAlloc region, or the section view), and every binding is that buffer plus an offset. Metal then tracks hazards on one object.
- D3D12 UAV and aliasing barriers in the title's stream become `memoryBarrierWithScope` inside the encoder. Waits across queues and from the CPU become command buffer boundaries plus the shared fence.
- Metal Shader Converter is a translation component (DXIL → metallib plus reflection), not a D3D12 layer. Binding, barriers, residency and submission are ours.

## D7: one canonical buffer per physical section (28 Nov 2026)
The title sees its physical pages through many section views at different offsets. Measured:
- buffers over views that overlap only partly lose updates inside one command buffer, whatever barrier is used;
- one buffer at overlapping offsets is exact.

So the backend maps every section once itself (a canonical view) and makes one NoCopy buffer over it. xmem knows each title view's offset into its section, so every title address resolves to (canonical buffer, section offset).

Measured with 4 and 8 GiB sections:
- the buffer is **not** wired: resident memory unchanged;
- making it costs about 0.5 ms;
- the first use costs 0.1–0.5 s once, and later uses about 0.2–0.6 ms.

This avoids what made #653 run out of memory on 24 GB.

### D7, corrected (28 Nov 2026, Stefa008's residency benchmark, docs/metal/RESIDENCY_16GB.md, 16 GB M4)
- "Not wired" was measured as process RSS, and holds only until the GPU first uses a buffer. After that, the NoCopy section buffers are **wired: +7.0–7.3 GB for 6.99 GB**.
- Unlike #653's heaps, the driver's wiring is reclaimable. Under memory pressure the kernel unwires idle buffers, and the next use wires them again: 100–140 ms for 7 GB, a hitch.
- An `MTLResidencySet` for the canonical section buffers makes first use 5 ms instead of 1 s and avoids the re-wiring, but keeps the 7 GB wired.
- Plan for M4: one residency set with the section buffers only. Textures and other allocations stay out of it, so the kernel can reclaim them. The budget for the rest is `recommendedMaxWorkingSetSize` minus the sections: about 5.7 GB on 16 GB.
- To verify inside the Wine process, with real section views.

## D8: shaders through MSC with target macOS 26 and Apple9, on our wave32 path (28 Nov 2026)
- 30,725 of 30,725 unique GTA VI shaders from the cache convert: 14,135 pixel, 9,494 mesh, 4,874 compute, 2,222 vertex.
- They need `--deployment-os=macOS --minimum-os-build-version=26.0.0 --minimum-gpu-family=Apple9`.
- Without the target, 1,190 shaders with our locked 64-bit image atomics are refused (globally coherent textures need macOS 15 or later).
- MSC refuses WaveSize(64) and native 64-bit atomics, so the backend keeps the narrow-waves and atomic-locks translation that Wine mode uses.
- Warnings to follow up:
  - the 1,190 lock shaders get "forward progress" warnings, a real hazard for spin locks on Apple GPUs;
  - 8 shaders lose SV_CullDistance.

## D9: private memory gets a buffer per commit, made again on recommit (28 Nov 2026)
Measured:
- NoCopy over reserved-only pages is refused;
- a buffer keeps the pages it was made over after Wine decommits and commits the range again.

So each read-write commit of whole pages (`XMemVirtualAlloc`) gets its own buffer, and a commit overlapping earlier regions replaces their buffers, with a command buffer boundary in between (D6). The title's own decommits go through the host unseen, but every recommit passes through `xmem`.

## D10: interleave with D3DMetal on the GPU through its Metal 4 queue and events (28 Nov 2026)
GTA VI mixes draws and dispatches in every submission, so native dispatches have to be ordered against D3DMetal's work in between.

The spy shows D3DMetal commits on Metal 4 queues and signals Metal events after each commit (2 per commit, 13 events in all). So:
- **native after D3D:** the native command buffer waits for D3DMetal's latest signal on that queue;
- **D3D after native:** our dylib calls `waitForEvent:value:` on D3DMetal's queue, with our event, before the title's next `ExecuteCommandLists` commits there. The PE side waits for the ring's acknowledgement first: a round trip of 20–200 µs.

This depends on D3DMetal internals (the queue class, signals inside `ExecuteCommandLists`), so it is checked at start-up and falls back to the D3D12 path.

## D11: textures are declared in use per pass, not made resident for good (30 Nov 2026)
A shader reaches a texture only by the `gpuResourceID` in a heap entry, which Metal does not follow, so each texture a native draw or dispatch reads must be in use on its encoder (`useResource`). The title has thousands of textures, mostly not read by a given pass, and D3DMetal owns them, so a residency set holding all of them (or `Resident` for every one, as the section buffers have it) would make the kernel keep what a frame does not touch (see the plan in RESIDENCY_16GB.md: textures stay out of the residency set).

So the PE side finds the bridge texture of each slot a bind reads (the mirror keeps it per slot) and the list names them: `Cmd::UseTextures` (ring VERSION 17) before the dispatch that reads them, and once a pass for draws (usage lasts until the encoder ends; a texture read, then written by another draw of the pass, is named again for writing). The cost is a record and a `useResource` call per distinct texture per pass: not measured yet. A render pass's targets need none: the attachment itself makes them resident.

## D4: shaders through Metal Shader Converter first
Our DXIL SM 6.6 feeds MSC without a new emitter. A direct MSL/AIR emitter only if MSC's wave64 refusals (Native-Victory's dark world) block the cell.

## D12: textures a shader reaches by indexing the heap stay resident through one queue-attached set, behind a switch (30 Nov 2026)
D11 declares the textures a table names, per pass. A bindless shader (75 % of the binds in the prison cell, COMPATIBILITY.md) reads textures no table names, so nothing can be declared for it per pass. Declaring every texture the heap holds on every encoder was measured (BINDING_SYNC.md, section 10) and rejected: 4,096 textures cost 2.6 ms to finish a render pass, 16,384 cost 33 ms; the prison cell's set held 4,315 textures and views (2,200 MiB of textures) and the game runs about 90 passes a frame.

So `VICTORY_METAL_TEXTURE_RESIDENCY=1` (Mac side, read by the PE side only for the census line; off by default) puts the textures the bridge keeps into one `MTLResidencySet` attached to the native queue (`victory-metal-host/src/residency.rs`):
- a texture joins when the identity probe keeps it, when a texture view is made for the PE side, or when `MakeTexture` makes one; it leaves on `ForgetTexture`; texture buffer views stay out (they live in their buffer's memory, which `Resident` handles);
- the changes are committed before each command buffer and in idle moments (changes older than 100 ms), so a command buffer finds a small batch;
- no ring op: the Mac side decides alone (VERSION stays 17);
- `UseTextures` stays as it is: per pass it is a few `useResource` calls, and with the set it is a second declaration of the same texture.

What it costs, as D11 and RESIDENCY_16GB.md say a set does: the textures it holds are wired (they are D3DMetal's allocations, so no new memory, but the kernel cannot take them back under pressure). That is why it is a switch and not the default. Not decided: whether the game's frame time or memory pressure on 16 GB allows it as a default (it needs a native frame to judge, and none is drawn natively yet).
