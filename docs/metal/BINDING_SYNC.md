# Native Metal backend: binding, synchronization, aliasing

Status: design study (28 Nov 2026). Nothing in it is implemented. Base: `merge-main-mac`.
Sources: our code (paths relative to `crates/`), MSC 4.0 beta 3 (`/opt/metal-shaderconverter/docs/UserManual.md`, "UM:line"; `/usr/local/include/metal_irconverter*/`), and the macOS 27 SDK Metal headers (`MTL*.h`).

Tags: **[V]** means verified in our code, MSC docs or headers. **[A]** means an assumption that needs a probe. Which of our DXIL shaders MSC accepts is another agent's job and is not covered here.

---

## 1. Resource binding

### 1.1 What our DXIL asks for (the binding contract)

| Our binding (emit/mod.rs:9-248; constants emit/shader.rs:10-100) | D3D12 today (victory-gpu/src/pipeline/host.rs:565-690, root signature :1039-1083) | Set per draw today (victory-gpu/src/draw.rs:753-1075) |
|---|---|---|
| User data: 32-bit root constants `b0 space0`, one parameter per stage, size `user_data_dwords()` (emit/mod.rs:432) | `32BIT_CONSTANTS`, visibility = stage (host.rs:582-595) | `values[]` built from table offsets, root-view heap indices and offsets, constants (draw.rs:888-963), then `Set*Root32BitConstants` (draw.rs:964-970) |
| Root CBVs `b<i> space1`, raw root SRVs/UAVs `t/u<i> space1`, the `VIEW_STRIDES` table `t255 space1` | Root descriptors, `DATA_VOLATILE` (host.rs:596-626) | GPU VA of the host copy (draw.rs:973-1017; stride table :976-998) |
| Title-memory page table `t0 space2`, page bitmap `u0 space2`, view addresses `t1 space2` | Root SRV/UAV (host.rs:628-647) | draw.rs:1020-1072 |
| Write marks `t2`/`u1 space2` (`VIEW_MARKS`/`VIEW_WRITES`), one pair per pipeline | Root SRV/UAV, visibility ALL (host.rs:668-689) | draw.rs:796-826 |
| Static (immediate) samplers `s<n> space0` | `D3D12_STATIC_SAMPLER_DESC` (host.rs:648-665) | none |
| All views through `ResourceDescriptorHeap[]` and samplers through `SamplerDescriptorHeap[]`, clamped to `HEAP_VIEWS` = 2^21 and `HEAP_SAMPLERS` = 2048 | Flags `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED` (host.rs:1058-1060) | `SetDescriptorHeaps` (draw.rs:1199-1229) |

Tables are not root parameters on the host: a title table becomes a user-data dword holding the byte offset of its first descriptor (index × 32), and the shader indexes the heap itself (emit/mod.rs:11-18, draw.rs:584-616). **[V]**

### 1.2 How this maps onto MSC

| Our piece | MSC mechanism | Notes |
|---|---|---|
| Whole root signature | Build an `IRVersionedRootSignatureDescriptor` (1.1) with the same parameters as host.rs:565-690, using `IRRootSignatureCreateFromDescriptor`, then `IRCompilerSetGlobalRootSignature` (metal_irconverter.h:405, :561) **[V]** | Explicit layout is needed: unbounded/bindless use needs a root signature (UM:1163-1175) **[V]** |
| Directly indexed heaps | Flags `IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed` (0x400) and `SamplerHeapDirectlyIndexed` (0x800) (ir_root_signature_flags.h:35-36) **[V]**. At run time, bind the resource heap at buffer index `kIRDescriptorHeapBindPoint` = 0 and the sampler heap at `kIRSamplerHeapBindPoint` = 1 (UM:1177-1185; runtime.h:734-735) **[V]** | Each heap is a plain `MTLBuffer` of `IRDescriptorTableEntry` = 3 × u64 (runtime.h:106-111) **[V]** |
| User-data root constants | Inline in the top-level argument buffer (AB) at buffer index `kIRArgumentBufferBindPoint` = 2, 4-byte aligned (UM:124-141) **[V]** | 1 KiB+ of constants per stage still fits in `setBytes` (4 KiB limit, UM:214-228) **[V]** |
| Root CBV/SRV/UAV (spaces 1 and 2) | Root arguments: a u64 `gpuAddress` in the top-level AB, 8-byte aligned (UM:131-139) **[V]** | No bounds checks. Our emitter already routes title root SRV/UAV through bounded heap views (`ROOT_SRV_VIEW`, emit/mod.rs:35-49). Only our own tables use real root views **[V]** |
| Offsets in the top-level AB | `IRRootSignatureGetResourceLocations` returns `topLevelOffset` (metal_irconverter.h:1346-1383) **[V]** | Computed once per pipeline and stored next to `Stage` (pipeline/host.rs:353-367) |
| Static samplers | `IRStaticSamplerDescriptor` in the root signature (metal_irconverter.h:206-221; fields match D3D12) **[V]**. We assume MSC compiles them in as constexpr samplers **[A]** | Our `StaticSampler` → D3D12 conversion (host.rs:648-665) maps one to one |
| Register spaces 0/1/2 | Kept: the root signature declares them as they are **[V]** | none |
| Per-stage visibility | `IRRootParameter.ShaderVisibility` (metal_irconverter.h:180) **[V]** | Recommended: **one root signature and one top-level AB per stage**, bound with `setVertexBuffer`/`setFragmentBuffer`/`setMeshBuffer`/`setObjectBuffer` at index 2. Our `b0 space0` repeats per stage, and draw.rs already binds per stage (draw.rs:868). This avoids depending on how MSC resolves a register that is visible in several stages **[A: untested]** |

### 1.3 What the backend writes per draw or dispatch

1. **Top-level AB per stage**, from a per-submission bump allocator (UM:200-212) **[V]**: the `values[]` dwords at the constants offset, then one u64 per root argument (copy GPU VA, stride table, view-address table, page table, bitmap, marks). This is exactly the data draw.rs:888-1072 computes today; only the sink changes, from `Set*Root*` to a memcpy into the AB.
2. **Heaps**: `setXBuffer(resourceHeapAB, 0)` and `setXBuffer(samplerHeapAB, 1)`, only when the bound title heap changes (today `bind_heaps`, draw.rs:1199). **[V]**
3. **Draw parameters**: `IRRuntimeDrawPrimitives`/`DrawIndexedPrimitives` set indices 4 and 5 (`kIRArgumentBufferDrawArgumentsBindPoint`, `…UniformsBindPoint`) (runtime.h:901-990) **[V]**. Pixel shaders with ROVs also need a nil u64 at index 5 (UM:857-869). We emit ROVs (emit/shader.rs:114) **[V]**.
4. **Residency**: `useResource(s)` or a residency set for every NoCopy buffer and texture that heap entries reach (UM:232-234) **[V]**. Shaders index the heap freely (`HostShader::heap`, emit/mod.rs:415-421), so the set is "everything the heap names" (the `crate::bindless` `Viewed` set, descriptor/host.rs:320) **[V]**. MIGRATION_PLAN M4 records that Native-Victory saw `useResource` per pass as too slow and residency sets causing OOM below 32 GB. Whether that also applies to NoCopy buffers over memory Wine already has is **[A]** and needs a probe in M2.

### 1.4 Heap entries: where they come from today

The title's descriptor slots never hold console T#/V#/S# bits. They hold our record: a tag, an index into `VIEWS` and a generation (descriptor.rs:776-835, :924-1000) **[V]**. Views arrive as D3D12.X calls:

- `create_cbv`, `create_srv`, `create_uav`, `create_placed_srv`/`create_placed_uav` (device 0x230/0x238);
- `create_sampler`, and `create_sampler_x` for console sampler words (descriptor.rs:1165-1253).

Bytes copied by the title are picked up in `sync_heaps` (descriptor.rs:239, :276). The host slot is made in `descriptor/host.rs::make` (:2516-2665) **[V]**. The console-shaped words that shaders read as data come from the view-address table (`address_words`/`image_words`, descriptor/host.rs:1988, :2072) **[V]**.

The native backend keeps all of this and replaces `make`'s `Create*View` calls with writes of a 24-byte `IRDescriptorTableEntry` at the same index into a Shared-storage heap AB. Index order stays the title's (emit/mod.rs:19-21). Sizes: 2^21 × 24 B = 48 MiB for views and 2048 × 24 B = 48 KiB for samplers. **[V arithmetic]**

| View kind (descriptor/host.rs) | Entry (runtime.h:834-893) | Gap and fix |
|---|---|---|
| Raw (`R32_TYPELESS`+RAW) and structured buffer, CBV-as-raw (:2521-2540) | `gpuVA` = NoCopy buffer `gpuAddress` + (title VA − buffer base) + first element × element size; `metadata` = byte length (low 32 bits); `textureViewID` = 0 **[V format]** | Today `crate::shadow::for_view` (descriptor/host.rs:2214) finds the host copy. It becomes a lookup of title VA → (NoCopy buffer, offset). A view is limited to 4 GiB (32-bit length) **[V]**. Whether `gpuAddress` of a NoCopy buffer equals its CPU address is **[A]** (M0 can print it). If it does, the page table (`MEMORY_SPACE t0`) could later become identity, but it works unchanged as heap indices. |
| Typed buffer (our `buffer_load/store_format_*` path: four 32-bit channels, emit/mod.rs:60-69) | MSC reads typed buffers through a **texture-buffer view**: `textureViewID` = an `MTLTextureTypeTextureBuffer` made with `newTextureWithDescriptor:offset:bytesPerRow:` on the NoCopy buffer; bit 63 set; bits 32-39 = the start's misalignment in elements (`kIRTexViewMask` = 0xff, runtime.h:756-758; the manual says "2 bytes", UM:181, the header masks 8 bits) **[V]** | **Now built, off by default** (`VICTORY_METAL_TYPED=1`, PROGRESS.md): the texture buffer view, with the gap folded into the width. The shader's index add and `GetDimensions` subtract for views with a gap are made by our emitter from the view-stride table (`VICTORY_METAL_TYPED_FOLD=1`, PROGRESS.md). Earlier note: every typed view needs an `MTLTexture` object. Create the view at the offset rounded down to `minimumTextureBufferAlignmentForPixelFormat` (MTLDevice.h:899-902) and put the remainder in elements into the metadata. Cache by (buffer, aligned offset, format, count). The 8-bit field limits the remainder to 255 elements **[V]**, enough for 16-byte alignment with RGBA32 (0 or 1 element). |
| `R32G32B32` SRV (`three_channel_srv` and `widened`, descriptor/host.rs:1895-1933, :2248-2264; widened.rs) | macOS 27 adds `MTLPixelFormatRGB32Uint/Sint/Float`, texture-buffer only and not shader-writable (MTLPixelFormat.h:180-208) **[V]** | Most of the widened copy (widened.rs) can go for SRVs if MSC's typed load of a 3-channel view reads them correctly **[A: probe]**. **Measured 30 Nov 2026 (M4, macOS 27.2.1): the device aborts on a texture buffer descriptor with these formats (`invalid pixelFormat (120)`), so not usable here.** UAV writes of RGB32 have no format either, but our shaders write typed UAVs as four channels or raw anyway (emit/mod.rs:60-69) **[V]**. |
| Texture SRV/UAV (:2541-2622) | `textureViewID` = `gpuResourceID` of an `MTLTexture`; `metadata` = minLOD clamp (runtime.h:867-877) **[V]** | **Gap**: textures must be `MTLTexture` objects (no raw memory). There is one per texture memory (`HostTexture`, resource.rs:874-902). Format reinterpretation uses `newTextureViewWithPixelFormat` with `MTLTextureUsagePixelFormatView` (the `castable` list, resource.rs:883). Texture type: MSC 3+ wants plain 2D for `Texture2D` (UM:236-268). Since MSC 3 non-array types are the default, so array/non-array mismatches between a view and the shader need a view of the right type **[V]**. MinLOD clamp needs `IRCompatibilityFlagTextureMinLODClamp` (metal_irconverter.h:195) **[V]**. |
| Placed views of title memory (`View::Placed`, :2652-2665; `placed_texture` :2726) | Buffers: as raw/structured. Textures: see §3 | Placed textures need a backing `MTLTexture` and a detile (§3) |
| Depth texture UAV (`crate::twin`, descriptor/host.rs:2600-2604) | Whether Metal allows ShaderWrite usage on `Depth32Float` is **[A]** | If it does, twin.rs's copies can go. If not, keep the twin. |
| Samplers (`View::Sampler`, `ConsoleSampler`, :2624-2641; `crate::sampler::console`) | `IRDescriptorTableSetSampler`: `gpuVA` = sampler `gpuResourceID`, `metadata` = LOD bias as f32 bits (runtime.h:879-893) **[V]** | `MTLSamplerDescriptor.supportArgumentBuffers = YES` is required (UM:277-283) **[V]**. LOD bias needs `IRCompatibilityFlagSamplerLODBias` **[V flag exists, metal_irconverter.h:196]**. Cache sampler states by descriptor; Metal limits sampler states per device (**[A]**: ~2048). |
| UAV counters | `View::Unordered(_, _counter, _)`: the counter is ignored today (descriptor/host.rs:2577). Our emitter emits no counter ops (no `BufferUpdateCounter` in victory-shader) **[V]** | Nothing needed. If a counter is ever needed, use `IRRuntimeCreateAppendBufferView` (runtime.h:308-322; it uses texture atomics, UM:1151-1161). |
| 64-bit atomics | Ours: SM 6.6 typed 64-bit atomics on `R32G32_UINT` heap textures (emit/mod.rs:116-123; SFI0 bits checked at pipeline/host.rs:540-560), or the lock emulation with only 32-bit buffer atomics (`Options::atomic_locks`, emit/mod.rs:191-221) **[V]**. MSC: "64-bit atomics: Limited" (UM:509) **[V]** | Which form MSC accepts is the other agent's probe. Binding-wise: an RG32Uint texture needs `MTLTextureUsageShaderAtomic` **[A]**. Buffer 64-bit atomics have no heap view type in our contract. The lock path needs only `u1 space2` (`VIEW_WRITES`, `VIEW_WRITES_BYTES` long and zeroed). |
| Null slots (`null_for`/`null_buffer_view`, descriptor/host.rs:2747-2895; `NULL_BUFFER_VIEW` = 2^21−2) | An all-zero entry. With MSC, gpuVA 0 and length 0 is what out-of-range reads see **[A]** | Bounds checks need `IRCompatibilityFlagBoundsCheck` (cost: UM:908-916) **[V]**. Today D3D12 null views read 0. Without the flag an index past a buffer is undefined, so turn it on at least for heap-indexing shaders until measured. |

Other MSC gaps that touch binding **[V, UM:486-518]**:
- `SV_StencilRef` is not supported, and we set `STENCIL_REF` (emit/shader.rs:108).
- `GetAttributeAtVertex` is not supported. We already avoid it with `vertex_delta_gs` (emit/mod.rs:90-94).
- Geometry shaders (`rectangle_gs`, `vertex_delta_gs`) run only through MSC's mesh-based emulation pipelines (`IRRuntimeNewGeometryEmulationPipeline`, runtime.h:574). Those take their own draw helpers and bind points.

---

## 2. Synchronization

### 2.1 What we do today

| Title operation | Our handling | Code |
|---|---|---|
| Transition barrier (textures) | A host transition from the state the list tracks; whole resource; split-barrier begin halves dropped | list.rs:663-708 |
| Barrier naming a buffer | Becomes one global UAV barrier (buffers have no host resource) | list.rs:757-781 |
| UAV barrier, aliasing barrier | Passed on to host resources (kinds 2 and 1) | list.rs:686-706 |
| Enhanced barriers (`barrier_groups`) | Always one global UAV barrier | list.rs:1941-1966 |
| Pipeline sync (top/bottom of pipe) | Nothing (it only ends a run of indirect clamps) | list.rs:1429-1437 |
| Title queues (graphics + compute) | FIFOs in `hold.rs`, serialized onto **one** host queue and **one** host fence | hold.rs:1-15; host.rs:369-373 |
| Queue Signal / Wait on a title fence | The CPU moves the fence value once the work before it has run; a Wait holds the queue | queue.rs:533-580; fence.rs:120-147 |
| `Wait32/64BitValueX` (memory waits) | The list is cut there; the CPU checks the value before running the segment | list.rs:327-345; hold.rs:20-60 |
| Bottom-of-pipe writes (`Write32/64BitValueBottomOfPipeX`, timestamps) | Deferred. The CPU writes them in `Host::finish` after the copy-back | list.rs:1972-2000; host.rs:1553-1555, :2389-2395 |
| Completion | `ExecuteCommandLists` + `Signal` + `SetEventOnCompletion` + wait (or, with `VICTORY_ASYNC_SUBMIT`/`VICTORY_FLIGHTS`, finished later, at most one in flight) | host.rs:2219-2245; host/unwaited.rs:1-50, :659-735 |

### 2.2 Why tracked hazards are the wrong default

- Metal tracks hazards **per resource object**, not per memory **[A, standard Metal semantics]**. Two NoCopy buffers over the same Wine pages (section views, `MapViewOfFile3` aliases, PROGRESS.md M0) are separate objects, so tracking would not order them.
- Everything we read goes through the heap AB. Tracking covers resources made known through `useResource:usage:`, so every draw would have to declare every heap-reachable resource with read/write usage. MSC notes that this forces false serialization (UM:936-946) **[V]**.
- Heaps default to untracked (MTLHeap.h:78-80) **[V]**. Device resources default to tracked (MTLTexture.h:212-214) **[V]**, and `MTLResourceHazardTrackingModeUntracked` is a resource option (MTLResource.h:181-183) **[V]**.

**Recommendation: everything untracked (NoCopy buffers, textures, heap ABs, bump allocators), with explicit barriers derived from the barrier calls we already intercept.**

### 2.3 Mapping

| D3D12 event (where) | Metal (Metal 3 encoders) |
|---|---|
| Global UAV barrier, or a buffer barrier (list.rs:757-781, :1941) | Compute: `memoryBarrierWithScope:(Buffers\|Textures)` (MTLComputeCommandEncoder.h:316-320) on a `MTLDispatchTypeConcurrent` encoder. Render: `memoryBarrierWithScope:afterStages:Fragment\|Vertex(\|Mesh) beforeStages:Vertex\|…` (MTLRenderCommandEncoder.h:1033-1037) **[V API]** |
| Transition RT/DSV → SRV/UAV | Ends the render pass (a new encoder), then a fence (below) **[V Metal model]**. The render-pass boundaries come from our target-state changes. |
| Transition SRV → RT, COPY_* | Encoder boundary + fence. No layout change: Metal has no layouts (compression is the driver's) **[A]** |
| Aliasing barrier (kind 1) | Buffers: none needed beyond the UAV-style barrier (same memory). Textures: as a transition (fence). |
| Encoder → encoder (render ↔ compute ↔ blit) with untracked resources | **One `MTLFence` chained**: `updateFence` at each encoder's end, `waitForFence` (render: `beforeStages:Vertex`) at the next one's start (MTLRenderCommandEncoder.h:798-811) **[V API]**. This serializes encoders the way D3D12 on one queue with our barriers does. Relax it later to "fence only where a barrier was recorded between them" **[A: correctness relies on the title's barriers being complete]** |
| Our own CPU steps (`Step::Copy/Move/Fill`, host.rs) | Disappear for buffers (NoCopy, CPU-coherent). Copies the title records on the GPU become blit/compute in the stream, ordered by the fence chain. |
| Title queue Signal | Encode `encodeSignalEvent:` on one `MTLSharedEvent` with the host submission number (MTLCommandBuffer.h:412-416) **[V]**. The title fence value is set when the event (or a `addCompletedHandler`) reaches it. Per M1, the dylib writes it into the shared-memory fence word, so the PE side polls without Wine calls. |
| Queue Wait on a title fence, memory waits | Kept on the CPU in `hold.rs`. With all title queues on one `MTLCommandQueue` in FIFO order, a head whose value is produced by a bottom-of-pipe write **already encoded earlier** can be committed at once: GPU order guarantees it (generalizes `unwaited::pending_value`, queue.rs:204-208). Waits on CPU-written values stay CPU-side. **[V current logic; A that GPU-side ordering holds for every case hold.rs sees]** |
| Bottom-of-pipe value writes | Now **written by the GPU** into title memory: a tiny compute dispatch (or `fillBuffer` for byte patterns) storing the value through the NoCopy buffer, after the list's work (fence or barrier). The title sees it exactly when the console would, with no `finish` on its path. This removes the "idle thread" case (host/unwaited.rs:36-40) **[A: CPU sees GPU stores to Shared memory without a completion handler; M0 measured coherence after completion only]**. GPU timestamps: `sampleTimestamps`/counter sample buffers, or keep a CPU write in the completion handler for flag 1/2 writes (list.rs:1978-1987). |
| Copy-back of shader writes (host.rs:2391-2440), write marks, `missed` withholding | Gone for NoCopy buffers: the GPU writes title memory directly. The write-mark machinery (`VIEW_MARKS`/`VIEW_WRITES`) can be turned off (`Options::view_marks`); `memory::withholding` loses its meaning **[V design; A on title side effects]** |
| Completion, device-removed checks | The command buffer's `status`/`error` in the completion handler (`Host::finish` keeps its checks for textures and texback.rs) |

Metal 4 (`MTL4CommandEncoder barrierAfterQueueStages:` / `barrierAfterStages:` / fences, MTL4CommandEncoder.h:70-148; MSC has `IRRuntime4*` helpers, runtime.h:600-680) **[V]** is always untracked and maps D3D12 barriers more directly. It also makes residency sets mandatory (**[A]**), which is the OOM risk in MIGRATION_PLAN M4. Recommendation: Metal 3 encoders for M2/M3, Metal 4 as an experiment once residency is understood.

### 2.4 Costs (estimates, to measure in M2)

| Item | Cost | Note |
|---|---|---|
| Fence chain per encoder | A few µs of GPU idle per boundary **[A]** | Render passes are already the D3D12 boundaries |
| `memoryBarrierWithScope` in a render encoder | Drains the stages after/before; on TBDR it can split tiles **[A]** | Our global-UAV mapping is coarse (a title buffer barrier becomes a global one, list.rs:766). Same as today. |
| Concurrent compute encoder vs serial | Serial is free to use but serializes every dispatch. Concurrent + barriers matches D3D12. | Start serial (correct by construction), switch to concurrent after validation |
| Tracked alternative | CPU per `useResource` per encoder, false dependencies, and still wrong for aliases | Rejected |

---

## 3. Memory aliasing

### 3.1 What the title does, and where we handle it

| Source of aliasing | Code |
|---|---|
| Physical pages mapped into several views (`XMemMapPhysicalPages`, `MapViewOfFile3`) | `victory-hle/src/modules/xmem.rs`; `tiled.rs` (reserved buffers over heap tiles, `VICTORY_PHYSICAL_TILES`); `physical_runs.rs` (counting) |
| Title buffers remapped onto D3DMetal buffers | `alias.rs` (`mach_vm_remap`), `alias_plan.rs` (decommit/recommit breaks aliases) |
| Placed resources on title heaps | `resource.rs:2744` (`create_placed`); heap = title memory (resource.rs:1-5) |
| Several textures of one memory | `HostTexture` one per memory key (resource.rs:874-902); `alias_source`/`written_twin` (same start and shape only, resource.rs:2347-2365, :2620-2640) |
| Placed views of memory without a resource | `View::Placed` (descriptor.rs:798-801; descriptor/host.rs:2652, `placed_texture` :2726) |
| Textures written by the GPU and read by the CPU | `texback.rs` |
| Texture memory written by the CPU | `texture.rs` (detile on change, :1327-1380) |
| Depth also written as UAV | `twin.rs` |

### 3.2 What Metal allows

| Case | Metal | Status |
|---|---|---|
| **Measured later (bridge test, 28 Nov 2026), overriding the row below for GPU writes** | Correct: buffers over the *same* range, buffers over two full views of one section, one buffer bound at overlapping offsets. **Wrong** inside one command buffer: *partially* overlapping buffer objects, including two section views at different offsets. 250–295k of 2M words lose updates, with tracked or untracked resources, with `memoryBarrierWithScope`, with a concurrent encoder plus a barrier, and with a new encoder. Only a command buffer boundary fixes it. Rule: one canonical buffer per section (and per private region); every title address maps to (canonical buffer, offset). See DECISIONS D7. | **[V bridge_smoke]** |
| Buffers over overlapping pages | `newBufferWithBytesNoCopy` over MEM_PRIVATE, MEM_MAPPED, two views of one section, and aliased views; coherent both ways; 11-48 µs per buffer | **[V M0, PROGRESS.md]** The required page alignment of pointer and length under Rosetta (4 KiB vs 16 KiB) is **[A]**: M0's "subranges at 4/16/64 KiB" needs restating as base alignment. |
| Texture over buffer memory | `newTextureWithDescriptor:offset:bytesPerRow:`: "a 2D texture or texture buffer that shares storage with this buffer" (MTLBuffer.h:63-66) **[V]**. Linear only. Offset and `bytesPerRow` aligned to `minimumLinearTextureAlignmentForPixelFormat` (MTLDevice.h:893-896) **[V API; exact rules A]**. One mip, no arrays/3D/compression **[A, the standard restrictions]** | Usable for layout 1 (linear) title textures (resource.rs:137) and linear staging (texture.rs:2588). Not usable for console swizzles (`0x100 \| mode`) |
| Heap over existing memory | `MTLHeap` cannot wrap existing memory: no NoCopy initializer in MTLHeap.h **[V by absence]**. Placement heaps alias their own memory only (MTLHeap.h:240-249) **[V]** | Title heaps stay plain title memory with NoCopy buffers; placed buffers are offsets |
| Textures sharing memory | Placement-heap textures alias implicitly (MTLHeap.h:243-245) **[V]**. They are useful for our own transient textures, not for title memory |  |

### 3.3 Recommended scheme

1. **One NoCopy `MTLBuffer` per title mapping**: a `VirtualAlloc` region, or one per `MapViewOfFile3` view, registered by title VA. It replaces `crate::shadow::find` (shadow.rs:2344) and `for_view`. A view is (buffer, offset). Overlaps happen only where the title maps the same pages twice. These are ordered by the untracked barrier scheme of §2, never by tracking.
2. **Invalidate on unmap or decommit**: a NoCopy buffer probably keeps the pages it was created over **[A]**. After Wine replaces the pages at a VA (the `alias_plan.rs` case, `VirtualFree`/decommit, xmem unmaps, `CopyPageMappingsBatchX` queue.rs:1004), drop and recreate the buffer, and rewrite the heap entries pointing into it (the generation scheme, descriptor.rs:804-835, already finds them). Probe: map, wrap, unmap and remap a different section at the same VA, then check what the GPU reads.
3. **`tiled.rs`, `alias.rs`, `alias_plan.rs` (as remap), `physical_runs.rs`, the buffer side of `shadow.rs` and `watch.rs`, `widened.rs` (if RGB32 formats work)** become unnecessary. This matches ARCHITECTURE.md and MIGRATION_PLAN M5.
4. **Textures in console tiled layouts** stay private `MTLTexture`s plus a **GPU detile** compute pass reading the NoCopy buffer. The `texture.rs` change detection moves from CPU copies to dispatches. GPU-written textures that the CPU or other-format views read need a **retile** into title memory (texback.rs path, now on the GPU), or a shared `MTLTexture` with format views (`newTextureViewWithPixelFormat`) for same-memory, same-shape cases (`alias_source`, `written_twin`).
5. **Linear textures**: zero-copy through the buffer-backed texture when the alignment rules hold, else as in point 4.
6. **Own transient textures** (twins, widened copies if still needed, staging): a placement `MTLHeap` (Private, untracked) to save allocation time (cf. placement.rs).

---

## 4. Open probes (in order)

1. NoCopy `gpuAddress` == CPU VA? Required alignment under Rosetta? (M0 extension)
2. A typed buffer through MSC: a texture-buffer view at an unaligned offset with metadata bits 32-39; RGB32 texture buffers.
3. An unmapped and remapped VA under a live NoCopy buffer (§3.3 point 2).
4. GPU-written bottom-of-pipe value seen by a polling CPU before the command buffer completes.
5. Residency: `useResources` vs `MTLResidencySet` over ~thousands of NoCopy buffers on 24 GB.
6. Per-stage root signature with a repeated `b0 space0`; static samplers come out as constexpr.
7. `Depth32Float` with ShaderWrite (twin.rs); `RG32Uint` 64-bit texture atomics through MSC.

---

## 5. Measured: first end-to-end shader (28 Nov 2026)

This was our emitter's DXIL, converted by MSC 4.0b3 and run on the M5 Pro GPU through the bridge (VERSION 2) inside Wine. Result: **MSC SMOKE PASS** on two runs. **[V measured]**

- Mac side: `tools/metal/msc-smoke` (standalone crate). It emits a GFX10 wave32 compute program (64 threads) with victory-shader. The program reads a raw SRV at table +1, writes `out[i] = 3*in[i] + i` through a raw UAV at table +2, and the table comes from user data 0. Options: `view_marks`, `host_wave32`, `narrow_waves`, i.e. the Wine-mode write marks (shader_cache.rs:483-518). The crate writes the root signature victory-gpu would make as MSC JSON, runs `metal-shaderconverter --deployment-os=macOS --minimum-os-build-version=26.0.0 --minimum-gpu-family=Apple9`, and writes `smoke.metallib`, `smoke.reflection.json` and `smoke.desc`.
- PE side: `crates/victory-metal-proto/examples/msc_smoke.rs`. A 4 MiB `VirtualAlloc` region is wrapped by **one canonical NoCopy buffer**. In it sit the resource heap, the sampler heap, the top-level argument buffer, the mark table, the 1 MiB write bitmap, and the input and output data. The buffer is made Resident and bound three times, at offsets, at indices 0, 1 and 2.
- Run with `tools/metal/msc-smoke/run.sh`; it refuses to start while the game runs.

| Case | Result |
|---|---|
| Table offset 0 (SRV slot 1, UAV slot 2) | 0 of 64 words wrong, nothing written past the view, mark bit [5] only; 1537 / 1907 µs (first dispatch, pipeline warm-up included) |
| Table offset 64 (SRV slot 3, UAV slot 4) | 0 of 64 wrong, nothing past, bit [5]; 547 / 570 µs (dispatch + commit + wait round trip) |

What had to match:
1. **Root signature = victory-gpu's, in its order.** Here that is 32-bit constants `b0 space0` (4 dwords), then `VIEW_MARKS` `t2 space2` (SRV) and `VIEW_WRITES` `u1 space2` (UAV), both root descriptors. MSC's reflection (`TopLevelArgumentBuffer[].EltOffset`) gave **0, 16, 24**, 32 bytes total. That is exactly the documented rule: constants first, 4-byte aligned; then 8 bytes per root view, 8-byte aligned. The tool asserts this.
2. **Heap entries:** `IRDescriptorTableEntry {gpuVA, 0, metadata = byte length}` for raw views, at the title's slot index. The shader's heap index is (table byte offset + range offset) / 32; case 1 confirms the ×32 unit.
3. **Bind points:** heap at buffer index 0, sampler heap at 1, top-level at 2 (`kIR*BindPoint`, runtime.h:732-735). The sampler heap is bound even though nothing reads it.
4. **Write marks work unchanged:** the mark table holds two dwords per heap index (base bit, phase), and `VIEW_MARK_NONE` = `u32::MAX` elsewhere. Exactly the expected bit was set.
5. **Entry point** is `main`, and the threadgroup size comes from the reflection's `state.tg_size` = [64, 1, 1] (the console's). Dispatch uses that size.

Gotchas:
- **MSC 4.0b3 segfaults (SIGSEGV, rc 139)** on root-signature JSON `"Flags": "A | B"` and on a quoted number. A JSON **list of flag names**, or a bare number (3072), works.
- The directly-indexed flags **did not change the output**: the metallib and reflection were byte-identical with flags None, 3072 or the list. MSC compiles heap access in whenever the DXIL uses `createHandleFromHeap`. We still pass them, to match D3D12.
- **`gpuAddress` != CPU address** for a NoCopy buffer: CPU 0x1110000, GPU 0x10000098000. This answers §4 probe 1. Every GPU address the PE side writes (heap entries, root views) needs the reply-delivered base plus an offset, so the title-memory page table cannot become an identity map.
- Offsets 0x1000 and 0x2000 into the canonical buffer worked for the argument buffers (8-byte alignment is what MSC asks for).

Not covered yet: typed buffers (texture-buffer views), textures, samplers, bounds checks (not compiled in here), heap-indexing shaders, graphics stages.

---

## 6. Measured: NoCopy alignment, remap, early reads (28 Nov 2026, M4 16 GB, macOS 27.2)

`tools/metal/nocopy-probe` (Objective-C, kernels compiled at run time). Run as x86_64 under Rosetta, the form the bridge dylib runs as, and as arm64 for comparison. **[V measured]**

**Probe 1, alignment.** `newBufferWithBytesNoCopy` took every pointer offset (0, 4, 8, 12, 16, 32 KiB) and length (4, 8, 12, 16, 20, 64 KiB) tried. That held for anonymous memory and for a MAP_SHARED file mapping, under Rosetta (`vm_page_size` 4096, kernel page 16384) and natively (16384). The GPU read the CPU's pattern and the CPU saw the GPU's writes in every cell. So 4 KiB is enough: a canonical buffer can start at any Wine page, with no rounding to 16 KiB.

**Probe 3, remap under a live buffer.** A NoCopy buffer keeps the physical pages it was created over:

| Case | CPU at the VA after | GPU through the old buffer | GPU write through the old buffer lands in |
|---|---|---|---|
| Section B `MAP_FIXED` over section A | B | **A** (stale) | file A, not visible at the VA |
| `munmap` A, then map B at the same VA | B | **A** (stale) | file A |
| Anonymous: decommit (`MAP_FIXED` PROT_NONE) + recommit, refilled | new data | **old data** | the old pages, not visible at the VA |
| Anonymous: `MADV_FREE_REUSABLE` + `MADV_FREE_REUSE`, refilled | new data | new data | the VA |

A buffer made after the remap sees the new pages. There was no error, crash or GPU fault: the old buffer just goes silently stale. §3.3 point 2 is confirmed: drop and recreate the buffer (and rewrite the heap entries into it) on every unmap, remap or decommit that Wine turns into a new mapping. An madvise-style decommit that keeps the mapping is safe.

**Probe 4, early bottom-of-pipe reads.** A one-thread GPU store into Shared or NoCopy memory is followed by ~40 ms of GPU work. A CPU polls the word. The CPU saw the value before the command buffer completed in **64 of 64** runs:

| Where the store is | GPU start after commit | CPU sees it (avg, from commit) | Command buffer done |
|---|---:|---:|---:|
| Same dispatch as the long work | 0.15–0.2 ms | 5–10 ms | 37–39 ms |
| Own dispatch, then the long one (same encoder) | 0.2 ms | 5–9 ms | 37–39 ms |
| Own encoder, then the long one | 0.2 ms | 2–7 ms | 37–39 ms |
| Own command buffer, then the long one | 0.2 ms | **0.25 ms** | 37–39 ms |

These are Rosetta numbers; arm64 is the same within noise. A GPU-written bottom-of-pipe value is visible to a polling CPU without a completion handler. Inside a running command buffer it arrives a few ms late, though (a cache writeback, not ordering). When the title waits on the value, ending the command buffer right after the store makes it visible in ~0.25 ms.

---

## 7. Measured: residency for bindless reads, Depth32Float writes, 64-bit texture atomics (28 Nov 2026, M4 16 GB)

§4 probes 5 and 7, Metal side only (the MSC half of 7 is still open). Runs were x86_64 under Rosetta and arm64, with the same results. **[V measured]**

**Probe 5** (`tools/metal/bindless-residency`). N NoCopy buffers of 256 KiB over anonymous memory, each reached only through its `gpuAddress` in a table, the way MSC's heap reaches title memory. One dispatch a frame reads two words and writes one in every buffer. 30 frames; Rosetta numbers:

| N | Residency | One-off | Encode per frame | Frame (commit + wait) | Wrong reads / lost writes |
|---:|---|---:|---:|---:|---|
| 1,024 | none | | 0.002 ms | 0.43 ms | **all** (reads 0, writes gone) |
| 1,024 | `useResources` each encoder | | 0.08 ms | 0.75 ms | 0 |
| 1,024 | one `MTLResidencySet` on the queue | 6 ms | 0.002 ms | 0.33 ms | 0 |
| 8,192 | none | | 0.002 ms | 0.66 ms | **all** |
| 8,192 | `useResources` | | 0.70 ms | 3.80 ms | 0 |
| 8,192 | `MTLResidencySet` | 56 ms | 0.002 ms | 0.40 ms | 0 |

- A NoCopy buffer reached only by address is **not resident**. Reads return 0 and writes vanish, with no error, no fault and a "completed" command buffer. So every canonical buffer has to be made resident, or the native path renders garbage silently.
- `useResources` grows with N on the CPU and on the commit: 3.8 ms a frame at 8k buffers, per encoder. A residency set costs ~7 µs per buffer once, then nothing per frame.
- Recommendation: one `MTLResidencySet` per queue holding every canonical buffer, updated when the registry adds or drops one. The incremental add-and-commit cost isn't measured yet.

**Probe 7, Metal side** (`tools/metal/texture-features`).

- `Depth32Float` takes `ShaderRead | ShaderWrite | RenderTarget` (and `PixelFormatView`) at creation.
- `depth2d<float, access::write>` doesn't exist: MSL allows only `sample` and `read` on depth textures.
- A `texture2d<float, access::write>` bound to the depth texture writes correctly without the validation layer. A later render pass (load, depth test Less) then sees those values. With `MTL_DEBUG_LAYER=1` it is rejected: "Non-writeable texture format MTLPixelFormatDepth32Float … with write access enabled". That's undefined behaviour, not something to build on.
- An `R32Float` view of `Depth32Float` is a failed assertion that ends the process ("Depth32Float not castable").
- So twin.rs's scheme stays: a separate `R32Float` texture for the UAV side, copied to depth by a pass whose fragment writes `[[depth(any)]]` (or through a buffer with two blits).
- 64-bit texture atomics work on Apple9. `texture2d<ulong, access::read_write>` on `RG32Uint` with `ShaderAtomic` usage supports `atomic_max` and `atomic_min`. 1M threads into 16 texels gave the CPU's result for 16 of 16 texels, both ways, in 0.5 ms of GPU time.

---

## 8. Measured: typed buffers, per-stage b0, static samplers through MSC (28 Nov 2026, M4 16 GB)

§4 probes 2 and 6. Tool: `tools/metal/msc-probes`. HLSL goes through D3DMetal's `libdxcompiler` to DXIL, then through D3DMetal's own `libmetalirconverter.dylib` (GPTK 4.0b3, x86_64, the copy the bridge dlopens in-game) to a metallib, then runs on the GPU. MSC settings are the same as `msc.rs`: Apple9, macOS 26, explicit root signature, heaps directly indexed. **[V measured]**

**Probe 2: typed buffers.** Heap entry = `{gpuVA, textureViewID = texture-buffer view's gpuResourceID, metadata = bytes | misalignment << 32 | 1 << 63}`, the view made on a NoCopy buffer at the offset rounded down to `minimumTextureBufferAlignmentForPixelFormat`.

| View | Alignment (Metal) | Start aligned | Start 1, 3 or 17 elements past the aligned offset |
|---|---|---|---|
| `Buffer<float4>`, RGBA32Float | 16 bytes | 256/256 right | always aligned (16-byte elements) |
| `Buffer<float>`, R32Float | 16 bytes | 256/256 right | **0/256**: reads start at the view's first element |
| `RWBuffer<uint>`, R32Uint | 16 bytes | 256/256 right | **0/256**: writes land `misalignment` elements early |

- **This MSC ignores the misalignment field.** The shader reads `view[i]`, whatever bits 32–39 hold. The same happened with the field at bits 40, 48 or 56, in bytes instead of elements, without the typed bit, with `gpuVA` at the view's base, and with each of compatibility flags bits 0–11. With `textureViewID` = 0 nothing reads, so the view is the only path.
- So a typed view whose start isn't a multiple of 16 bytes can't be expressed through the heap as the manual describes. On Apple GPUs that only hits 1-, 2- and 4-byte element formats. Options:
  - our emitter adds the misalignment to the element index itself (it already rewrites typed access: `buffer_load/store_format_*`); for example, the mark table could carry it;
  - or a shifted shadow copy for those views;
  - or keep these views on the raw path.
- RGB32 (`R32G32B32_*`): Metal has no 96-bit pixel format, so there's no texture-buffer view at all. These stay raw (`widened.rs` or the emitter).

**Probe 2b: the emitter's typed-gap DXIL through the converter** (30 Nov 2026, M5 Pro, macOS 27.2.1, `tools/metal/msc-probes/run.sh fold`, standalone MSC 4.0.3). The option of the first bullet above, made: `victory-shader`'s `Options::typed_gap` (`VICTORY_METAL_TYPED_FOLD=1`) adds the view's gap (from the view-stride table, bits 22-29) to every typed index and takes it off a typed size read. `tools/metal/msc-smoke typed` emits two GFX10 programs with it (a typed read plus the V#'s record count read as data, and a typed store); the probe converts them with the host root signature and runs them on texture buffer views folded the way `identity::make_buffer_view` folds them (view at the aligned offset below the title's, width = gap + elements, entry `{gpuVA, viewID, bytes | gap << 32 | typed bit}`). **[V measured]**

- **Reads:** 32 of 32 threads read the title's element, with the gap in the shader, in R32Float, R32Uint, RG32Float, RGBA32Float, R16Uint and R8Uint, at ten start offsets each (gaps 0-3 in 4-byte, 0-7 in 2-byte and 0-15 in 1-byte elements).
- **Size read as data** (`GetDimensions` of a typed view, the V#'s dword 2): 32 of 32 threads read N, the title's element count, not N + gap. So the converter's size query counts the folded width and the emitter's subtract is right.
- **Stores** (`RWBuffer`, R32Float, R32Uint, RG32Float, RGBA32Float, ten offsets): every element lands in the title's view and no byte outside it is written.
- **Control, the converter does not honour the metadata field:** with the shader adding gap 0 and only the entry's metadata holding the misalignment (what `VICTORY_METAL_TYPED_FOLD` off gives), every folded view reads 0 of 32 elements right and the size reads N + gap. Only gap 0 views work. This confirms the first bullet above for the emitter's DXIL, not just for HLSL typed shaders and a Metal kernel.
- Tests: `emit::typed_buffer_tests::a_typed_size_query_takes_the_gap_off` and `only_a_typed_size_query_subtracts_the_gap` (the subtract exists only after a typed size query, and no other translation changes); `emit::msc_tests::the_converter_takes_the_typed_gap_programs` (the converter accepts them).

**Probe 6: root signature.**
- Two 32-bit-constant parameters both at `b0 space0`, one with Vertex visibility and one with Pixel, are **accepted**. The top-level AB gets them at offsets **0 and 16**, in parameter order. A draw with vertex b0 = (0.25, 0, 0, 0) and pixel b0 = (0, 0.5, 0, 1), with the vertex value passed through and added in the pixel stage, gave exactly (0.25, 0.5, 0, 1). So **each stage reads its own parameter** from one shared top-level AB bound at index 2 for both stages.
- **Static samplers are not constexpr.** A root signature with one static sampler (and no parameters) gets one 8-byte `"Type":"Table"` entry at top-level offset 0. The shader samples through a pointer to a one-entry table, and that entry has to hold an `MTLSamplerState`'s `gpuResourceID` **in `gpuVA`**.
  - Sampler id in `gpuVA`: linear filtering, red 0.250, correct.
  - Sampler id in `textureViewID`, or a null pointer: red 0.000, silently wrong.
  - So the native path has to make an `MTLSamplerState` (with `supportArgumentBuffers`) for each distinct static sampler, keep a small table per root signature, and write its address into the top-level AB.
  - **Table order** (`run.sh samplers`): three static samplers declared s3, s5, s0, with s5 unused by the shader. The table is in **declaration order**, 24-byte entries: s3 reads entry 0 and s0 reads entry 2, and entry 1 stays reserved for the unused s5. It's the same when s5 is visible only to the vertex stage. So one table per root signature works for every stage: entry *i* is the root signature's static sampler *i*, whatever its register, visibility or use.

---

## 9. Measured: NoCopy over write-watched private pages (28 Nov 2026, M4 16 GB)

The open item from PROGRESS.md: Metal refuses NoCopy for private regions whose pages are read-only (VIctory's write watches). Measured with `tools/metal/nocopy-probe` (`run.sh watch`), x86_64 under Rosetta, where Wine's 4 KiB protections exist. Natively the 4 KiB `mprotect`s don't apply on 16 KiB pages, so only the Rosetta numbers count. 256 KiB region; the watch makes pages 2 and later read-only. **[V measured]**

| Way | NoCopy | GPU reads | GPU writes seen at the title VA | CPU write to a watched page |
|---|---|---|---|---|
| Made over the watched pages | **refused** (as in N25) | | | |
| Made while RW, watch applied after | made | 65536/65536 | 65536/65536 | faults (watch intact) |
| `mach_vm_remap` alias taken *after* the watch, made RW | **refused** | | | |
| `mach_vm_remap` alias taken *before* the watch (all RW), buffer made later | made | 65536/65536 | 65536/65536 | faults (watch intact) |
| Memory entry (`mach_make_memory_entry_64`) of the watched range, mapped RW | entry or map refused | | | |

- Metal checks protections only when it creates the buffer. After that, read-only title pages don't stop GPU reads or writes.
- An alias taken after the watch inherits the 4 KiB-split map entries (the alias's first entry is 4 KiB long even after `mach_vm_protect` RW). Metal refuses that. When the watch boundary is 16 KiB-aligned, the late alias works.
- An alias taken **while the region is still all RW** stays one RW entry whatever the title's protections do later. A buffer can be made over it at any time: no unprotect window, no race, and the title's watch still catches CPU writes. GPU writes through the alias land in the same pages (seen at the title VA), and title writes after a watch fired are seen by the GPU.
- Cost: `mach_vm_remap` of a 563 MB region (0x23300000, the largest refused one) takes 0.01 ms, and NoCopy over the alias 0.02–0.04 ms.
- Recommendation: when a private region is registered (or first committed), and before VIctory arms its watches, take a `mach_vm_remap` (copy = false, `VM_INHERIT_SHARE`) RW alias on the Mac side and make the canonical buffer over the alias. Two caveats:
  - The §6 rule still applies: on decommit or remap, drop the alias and the buffer together.
  - Watches never see GPU writes, by nature, so anything that depends on them for GPU-written pages needs its own signal (the same as today's copy-back).
- If the alias can't be taken early, "make the buffer while RW" works too. The writes the title makes in that window then have to be counted as dirty, for example by marking the whole region written after the creation.

---

## 10. Measured: residency for the textures a heap reaches by index (30 Nov 2026, M5 Pro 24 GB)

The open item of section 7 and of the census (COMPATIBILITY.md): 75 % of binds are of shaders that index the descriptor heap themselves, so the textures they read are named by no table and `Cmd::UseTextures` cannot declare them. What makes such textures resident without a cost on every pass? Measured by `victory-metal-host`'s `residency::tests::cost_of_residency_per_pass` (an ignored test, `cargo test -p victory-metal-host --release --target x86_64-apple-darwin -- --ignored --nocapture cost_of_residency_per_pass`; x86_64 under Rosetta, as the dylib runs; real GPU, Apple M5 Pro, macOS 27.2.1). N private 4x4 RGBA8 textures filled by a blit, a heap of N 24-byte entries naming them, a pass is an empty render pass (the render columns) or one dispatch of 64 threads each reading one texture through its entry (the compute columns), 64 passes to a command buffer. Times are per pass.

| Textures | Way | Encode, compute | Encode, render | Commit and finish, render | One pass a command buffer | Set: build, then +64 and commit |
|---:|---|---:|---:|---:|---:|---|
| 1,024 | nothing | 0.4 us | 4.9 us | 10 us | 173 us | |
| 1,024 | `useResources` of all, each pass | 8.6 us | 22.5 us | 322 us | 257 us | |
| 1,024 | queue-attached set | 0.5 us | 5.8 us | 12 us | 166 us | 0.2 ms, 0.01 ms |
| 4,096 | nothing | 0.4 us | 5.1 us | 10 us | 163 us | |
| 4,096 | `useResources` of all, each pass | 42 us | 123 us | **2,632 us** | 587 us | |
| 4,096 | queue-attached set | 0.5 us | 4.8 us | 13 us | 174 us | 0.8 ms, 0.01 ms |
| 16,384 | nothing | 0.6 us | 5.8 us | 11 us | 167 us | |
| 16,384 | `useResources` of all, each pass | 671 us | 517 us | **32,711 us** | 2,405 us | |
| 16,384 | queue-attached set | 0.7 us | 5.9 us | 13 us | 221 us | 3.7 ms, 0.02 ms |

- **Declaring everything on every pass is not an option.** 16,384 textures cost half a millisecond to encode and 33 ms to commit and finish per render pass. Already 4,096 textures cost 2.6 ms a pass, and 4,315 is what the game's set held (C3c, below): the census sees about 90 render passes a frame in the prison cell (N17), so declaring them all every pass would cost a quarter of a second a frame.
- **A residency set costs nothing per pass.** `MTLResidencySet` of the textures, added to the queue once (`addResidencySet`): no encode cost, no commit cost above the empty pass; one pass to a command buffer is 3 us per 1,000 textures dearer (221 against 167 us at 16,384). Building it for 16,384 textures takes 3.7 ms, and 64 more added (with a commit) 0.02 ms: texture churn costs next to nothing. The set's own memory is 4 MiB at 16,384 textures.
- **All reads were right in every way, including nothing declared.** Plain private textures made by `newTexture`, and textures placed in a heap, read correctly through their entries' `gpuResourceID` with no declaration, no set, and with a set holding the heap instead of the textures (tests `placed_textures_are_read_through_heap_entries`, `a_view_is_read_through_its_base_or_by_itself`; Metal API validation on). So on this Mac the declaration is the documented rule (the section 7 probe 5 showed it fails for NoCopy buffers, which are not device allocations), not something a read shows when it is missing. A set that holds a texture view or its base reads right both ways.
- **The price of a set is wired memory** (RESIDENCY_16GB.md: a set keeps what it holds wired and the kernel cannot take it back under pressure). For textures that is the textures the bridge keeps (the Mac side logs their bytes with the set), not new allocations: D3DMetal made them. D11 chose per-pass declaration for the textures a table names because a pass reads few of them; for a bindless pass the textures it reads are unknown, so there is nothing to declare per pass. The set is therefore a separate, default-off choice (`VICTORY_METAL_TEXTURE_RESIDENCY=1`, DECISIONS.md D12), not a change to D11.
- **In the game** (C3c, COMPATIBILITY.md; nothing drawn natively): the set held 4,315 allocations at the end of a 9.5-minute run: 2,500 textures of their own (2,200 MiB) and 1,815 views (3,465 MiB as the set counts them); 24,363 added, 20,048 removed, 10,768 commits in 84.8 ms in all, so keeping the set up to date cost 8 us a commit. What it costs a native frame, and the wired memory it adds on a 24 GB Mac (up to the 2.2 GiB of textures; RESIDENCY_16GB.md measured the wiring for buffers only), is not measured.
