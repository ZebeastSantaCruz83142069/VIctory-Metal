# Progress

## 28 Nov 2026
- Audits done (read-only): our GPU pipeline and backend seam, Native-Victory-macOS, our Wine dependency. Findings in ARCHITECTURE.md, DECISIONS.md.
- Environment: Xcode license accepted, Metal toolchain installed. Metal Shader Converter not installed yet.
- **M0 passed** (`tools/metal/m0/`, `run.sh`). Our x86_64 Metal dylib is injected into the Wine process (`DYLD_INSERT_LIBRARIES`) and served through a mailbox in shared memory.
  - Round trip: 0.20 µs.
  - `newBufferWithBytesNoCopy` works over MEM_PRIVATE (64 KiB–256 MiB) and over MEM_MAPPED memory: placeholder views, two views of one section, and plain `MapViewOfFile`.
  - Subranges at 4, 16 and 64 KiB offsets work.
  - Coherent in both directions, also across aliased views. Making a buffer takes 11–48 µs, whatever the size.
  - GPU writes land in PAGE_READONLY memory without a fault.
- Metal Shader Converter 4.0 beta 3 installed (by the owner). The probe of our DXIL through it is running.

- **M1 bridge works** (`crates/victory-metal-proto`, `crates/victory-metal-host`, `tools/metal/bridge/run.sh`).
  - The command ring has unit tests (4, including wraparound across threads); clippy is clean.
  - The end-to-end test under Wine passes: coherence over private memory and section views; dispatch, commit and fences.
- **Aliasing result (owner's M2 question 3).**
  - Correct:
    - several buffers over the same range;
    - buffers over two views of one section;
    - one buffer with overlapping offsets.
  - Wrong: *partially overlapping* buffer objects within one command buffer. Lost updates: 250–295k of 2M words. No barrier form helps (`memoryBarrierWithScope`, a concurrent encoder plus a barrier, a new encoder). Only a command buffer boundary does.
  - Rule (DECISIONS D6): one Metal buffer per title mapping, bindings as offsets.

- **MSC probe done** (DECISIONS D8): all 30,725 unique GTA VI shaders convert on target macOS 26 and Apple9.
- **Binding/sync study done** (BINDING_SYNC.md): explicit root signature, a 24-byte table entry per heap slot, typed buffers as texture views, GPU-side bottom-of-pipe writes.
- **Section views at different offsets also race** → canonical buffer per section (DECISIONS D7). Measured with 4 and 8 GiB: not wired, the first use costs 0.1–0.5 s once.
- `VICTORY_METAL=1` in `tools/macos/victory.sh`: builds and injects the dylib through `/usr/bin/env`, since `caffeinate` (SIP) drops `DYLD_*`. victory-gpu connects after the D3D12 device (`native_metal.rs`); nothing is routed yet. The release build is clean.

- **Bridge v2:**
  - MakeBuffer returns the GPU address into PE memory.
  - `Resident` (`useResource` on every encoder).
  - The default barrier is `memoryBarrierWithScope`.
  - Verified: a kernel reaches its data only through a GPU address in an argument buffer, as MSC's heap entries do.
- **Address registry** (`victory_metal_proto::registry`, 4 tests) and the glue in victory-gpu (`native_metal.rs`):
  - with `VICTORY_METAL=1`, each physical section gets one canonical NoCopy buffer over xmem's own whole view (`Section::whole`), kept resident;
  - the title's views come in through the existing `physical_mapped`/`physical_unmapped` hooks;
  - `resolve(addr, len)` → (canonical buffer, offset, GPU address).
  - Hooks in `xmem.rs`: after a section is made, and before it drops.
  - The bridge connects on the first memory hook, before the device exists.
  - Private (VirtualAlloc) title memory is not covered yet.
- **In the game** (prison-cell bench, same build):
  - `VICTORY_METAL=1` connects to the dylib, and the title's three physical sections get canonical buffers: 710 MB, 185 MB and 6.09 GB.
  - With the bridge: 183 ms/frame (5.46 fps). Without: 193 ms/frame (5.19 fps). Within noise; the bridge run even translated 3,265 shaders live.
  - The D3D12 path is unaffected.

- **First end-to-end shader works** (`tools/metal/msc-smoke`, `examples/msc_smoke.rs`; BINDING_SYNC.md §5):
  - a GFX10 wave32 compute program goes through our emitter (Wine-mode options, real root signature with view marks) → MSC (macOS 26, Apple9) → bridge → M5 Pro GPU;
  - 0 of 64 words wrong, in 2 table offsets, 2 runs; 547–570 µs dispatch plus commit plus wait;
  - top-level argument buffer layout as MSC reflects it: constants first, then 8 bytes per root view;
  - heap entry `{gpuVA, 0, byte length}`; slot = (table offset + range offset) / 32;
  - write marks work unchanged;
  - gotchas: MSC segfaults on `"A | B"` flag strings in the root signature JSON; a NoCopy buffer's GPU address ≠ its CPU address.
- **Private memory measured:**
  - NoCopy over reserved-only pages is refused;
  - after decommit and recommit, a live buffer keeps the old pages (262,144 of 262,144 words stale), while a buffer made again is coherent.
  - → The registry gets private regions per commit, and a commit replaces the overlapping regions (DECISIONS D9). Commit hook in `XMemVirtualAlloc`, release in `XMemFreeDefault`; 6 registry tests.
- **Descriptor census** (`native_metal::census`, in `make_marked`, so every path counts).
  - Prison cell: 59.3 million slots made (about 250,000 a second).
  - Breakdown:
    - **70.8 % raw or structured buffers that resolve in the registry**, so they could be native now;
    - 3.4 % buffers outside it;
    - 6.1 % typed buffers;
    - 8.8 % textures;
    - 10.8 % other (a resource with neither buffer bytes nor a texture copy).
  - 95 % of buffer views resolve.
  - Cost: none measurable (190 vs 193 ms).
  - Private regions in the game: 8 regions, 4.5 GB, beside 7.1 GB of physical sections.

- **Submission census** (N5): 7,479 empty, **0 compute only**, 2,448 draws only, 22,468 both (3,319,351 dispatches, about 148 per submission).
  - Routing whole compute-only submissions natively is not possible in GTA VI.
  - Routing single dispatches needs GPU-side ordering against D3DMetal's queue.
- **DXIL → pipeline inside the dylib** (`victory-metal-host/src/msc.rs`, `libmetalirconverter` via `dlopen`, macOS 26 and Apple9, entry `victory_main`; ring command `MakeComputeDxil`, VERSION 3):
  - the smoke test passes with DXIL instead of a prebuilt metallib;
  - 4 conversion threads keep the ring free;
  - a dispatch on a pipeline still converting waits for it.
- victory-gpu sends every compute pipeline it makes (same DXIL, same root signature) to the native side.
  - **Game run N6: 1,192 of 1,192 compute pipelines made natively, 0 refused.**
  - Frame time unchanged: 188 ms.
- **Probe (a) passes** (`VICTORY_METAL_SPY=1`, `victory-metal-host/src/spy.rs`; runs N7 and N8).
  - D3DMetal commits through **Metal 4 queues** (`AGXG17XFamilyCommandQueue_mtlnext`):
    - about 8,700 commits of one command buffer each;
    - about 17,400 `signalEvent:value:` (2 per commit) and about 2,160 `waitForEvent:value:`;
    - 13 distinct events.
  - Legacy command buffers: only 5–9 in the whole run.
  - D3DMetal's fences are Metal events on Metal 4 queues, and our dylib sees both the queue objects and the events. So the native queue can wait for D3DMetal's last signal (`encodeWaitForEvent`), and D3DMetal's queue can be made to wait for ours (`waitForEvent:` on its queue before its next commit). That is GPU-side ordering without CPU stalls, and makes M2 (a) possible.

- **D3D12 ↔ native interop, measured** (`examples/d3d_interop.rs`, `tools/metal/interop/run.sh`). This is a real D3D12 queue under D3DMetal; our buffers are NoCopy views of its mapped upload and readback buffers.
  - **B, native write, `BeforeD3D`, then D3D12 copy:** exact, 16.7M words. Without ordering, every word is wrong. D3DMetal's queue really does wait for our event.
  - **A, D3D12 copy (held 30 ms behind a gate), `AfterD3D`, then native +1:**
    - 24 of 30 runs wrong, but only in the first roughly 1.2M words (about 5 MB);
    - with a long dispatch in between, 0 of 20 wrong;
    - without ordering, every word is wrong.
    - So the GPU ordering holds, but data D3DMetal writes into its mapped readback memory arrives after the signal, from the start of the buffer (it looks like a CPU copy after completion; not proven).
  - Consequence: order on the GPU (D10), but exchange data only through title memory the backend shares itself, never through D3DMetal's mapped heaps or its shadows.
  - Native dispatches pay off where their inputs and outputs live in title memory and the D3D12 work in the same submission does not depend on them. Otherwise whole submissions natively (M3).

- **All GTA VI pipeline stages are made natively in the game (runs N9 and N10):**

  | Stage | Made | Refused |
  |---|---:|---:|
  | Compute | 1,197 | 0 |
  | Vertex | 656 | 0 |
  | Pixel | 1,500 | 0 |
  | Mesh | 1,101 | 0 |

  - Same DXIL and root signatures as the D3D12 path, converted in the dylib (ring command with an `IRShaderStage`; graphics stages become Metal functions, so far only counted).
  - Frame time per 1,000 draws unchanged (43.1 vs 42.7 ms).
  - The interop A test with D3D12 default buffers was dropped: D3DMetal's results reach title memory only through VIctory's CPU copy-back, so inside one submission native work never sees fresh D3D results. Mixed submissions therefore go native whole (M3).

- **Render pipeline states in the dylib** (`victory-metal-host/src/render.rs`, ring command `MakeRender`, VERSION 5).
  - Formats, blend, depth, samples and topology go from D3D12 to Metal; mesh pipelines use `MTLMeshRenderPipelineDescriptor`.
  - Prison cell (N12): **1,269 of 1,759 made**. Not made yet:
    - 328 need a geometry shader (MSC's emulation);
    - 93 refused by Metal: dual-source blend states whose pixel shader does not write the second output (D3D12 tolerates it);
    - 69 have an input layout (they need a stage-in function).
  - A target that does not blend keeps Metal's default factors.
  - Dual-source blend with a pixel shader that writes no second output: retried with the plain source factors.
    - N16: **1,363 of 1,759 made, 0 refused by Metal.**
    - Left: 327 need a geometry shader, 69 an input layout.
- **Loading time regression, found by the owner and fixed.**
  - The native pipeline copies made loading slow: 7:09 to the cell in N11 against 2:06 without the bridge.
  - Causes:
    - the Mac thread waited for conversions, so the ring filled and the title's pipeline thread waited on it;
    - 4 converter threads competed with the title for CPU.
  - Fixes:
    - native copies are left out when the ring is full (`try_push`; the title never waits);
    - render pipelines are parked until their stages are converted;
    - 2 converter threads at background QoS.
  - N12 still loaded in 3:19. So the copies are off by default now, and `VICTORY_METAL_PIPELINES=1` turns them on (census only).
  - The descriptor census is opt-in too (`VICTORY_METAL_CENSUS=1`; it takes the registry's lock for every slot).
  - The ring thread backs off from 50 µs to 1 ms when idle, instead of spinning.
  - Load to the cell, today's runs:

    | Run | Load |
    |---|---:|
    | N14, without the bridge | 3:23 |
    | N15, `VICTORY_METAL=1` | 2:00 |
    | N13 | 3:05 |
    | N12 | 3:19 |

    Loading varies by more than a minute between identical runs. Only N11 (7:09) was a real regression, and it is fixed.

- **First community contribution (PR #1, Stefa008):** residency benchmark on a 16 GB M4 (`tools/metal/residency/`, `docs/metal/RESIDENCY_16GB.md`).
  - It corrects D7: the section buffers are wired after first use.
  - It shows the residency-set remedy (see DECISIONS, D7 corrected).

- **Xbox Series S mode (`VICTORY_SERIES_S=1`): the black screen after the loading screen is fixed by Stefa008's PR #4 (overlay composite on by default for a Series S).** On Series S the picture is plane 1 under a 1080p overlay with the HUD; without the composite the window showed the overlay alone. The runs below were made before that fix.
  - Variants tried; none showed a picture after the loading screen:

    | Run | Setting | Frame | Picture |
    |---|---|---:|---|
    | N18 | Series S, ray skip, output 1080p, render scale 0.5 | 174 ms | black after loading |
    | N19 | + title's own upscaler untouched (`VICTORY_UPSCALER_PATCH=0`) | 248 ms | black after loading |
    | N20 | plane 0 shown (`VICTORY_PRESENT_PLANE=0`) | not finished | nothing, not even the loading screen |
    | N21 | ray skip off | not finished | black after loading |

  - What the logs show: the draws run (1,000–2,700 a frame, normal GPU time), and Series S has two presented planes: a 1920×1080 overlay (plane 0, empty) and the 3840×2160 picture (plane 1, which is shown).
  - So the world is rendered but arrives black in plane 1. Not found yet: the title's own upscaler on Series S (type 6) is the next suspect.
  - Series X stays the default.

- **Bind census (N22, Series X, ray skip on, prison cell, 178 ms, 5.61 fps):** how many draws and dispatches use a host pipeline whose native copy was made.

  | | Made | Refused | No copy |
  |---|---:|---:|---:|
  | Draws | 3,973,509 (76 %) | 1,231,093 (24 %) | 0 |
  | Dispatches | 4,324,066 (99.8 %) | 8,823 | 0 |

  - Compute is covered. The 24 % of draws need what workstreams A and B build (327 geometry-shader pipelines, 70 input layouts), plus the one with an unknown format.
  - The two worktrees (`native/stagein`, `native/geometry`) and `native/textures` hold unfinished agent work; the weekly limit stopped them. They continue after 1 Dec.

- **Input layouts through MSC stage-in functions** (ring VERSION 6, builds on the `native/stagein` agent's protocol work).
  - The vertex stage is converted with a separate stage-in function, synthesized from the pipeline's input layout (`IRMetalLibSynthesizeStageInFunction`) and linked to the render pipeline (`setVertexLinkedFunctions`).
  - The PE side sends the layout with offsets worked out.
  - **N23 (prison cell, 179 ms): 0 pipelines refused for an input layout (before: 70).** 1,437 of 1,765 render pipelines are made (81 %); draws with a native pipeline 91 % (4.54M of 4.99M).
  - 246 pipelines or stages were left out because the 8 MiB ring was full (thousands of shaders sent at once). The ring is 64 MiB now.
- **Geometry shaders, emulated through mesh pipelines** (ring VERSION 7; `tools/metal/geometry-probe` is the Mac-native probe).
  - MSC converts `rectangle_gs` as a mesh function and the vertex stage as an object function (`main.dxil_irconverter_object_shader`), with function constants from the reflection: `tessellationEnabled = false` and `vertex_shader_output_size_fc` = the vertex stage's output size.
  - The pipeline is `setObjectFunction` + `setMeshFunction` + fragment, with the stage-in function linked to the object stage (`setObjectLinkedFunctions`).
  - **N24 (prison cell, 182 ms): 1,764 of 1,765 render pipelines made, 0 refused by Metal, 0 left out of the ring.** The one left was a missing format: DXGI 67 (`R9G9B9E5`), now mapped along with 19 more render target formats.
  - Draws with a native pipeline: 91 % (4.43M of 4.85M); the missing share was that one pipeline.
  - Not done yet for geometry pipelines: the draw itself (`IRRuntimeDrawPrimitivesGeometryEmulation` with the `IRRuntimeGeometryPipelineConfig` from the reflection: vertex output size, `max_input_primitives_per_mesh_threadgroup` 32, payload 16,256 bytes).


- **fps: ray skip is the default in `play-24gb.sh`** (`VICTORY_RAY_SKIP=0` turns it off).
  - Prison cell: 193 ms without the bridge or ray skip (N14), 186 ms with the bridge (N15), 178 ms with both (N22, p50 174 ms): about 8 % more fps.
  - The cost is the ray-traced reflection and probe passes, which are left out.
- **Why GPU copies in place of the refresh memcpy don't pay (assessed, not built):** after each copy the CPU reads the shadow again (`Tracked::refreshed`, snapshots for the copy-back diff), and there are about 4,800 copies a frame. Waiting for the GPU after each costs more than the memcpy. The large win needs whole submissions native: no refresh, guards or copy-back at all.

- **Mirror descriptor heap** (`native_metal::mirror`, `VICTORY_METAL_MIRROR=1`): one MSC table entry per view slot in shared memory, filled from `set_stride` (every slot made or cleared). The heap's memory is a registered region, so the GPU address is known.
- **Bug found and fixed on the way: a refused NoCopy buffer poisoned every later wait.** The Mac side's first failure stayed in the ring header, and `Client::wait` gave up on any error. Now only a failure that comes *during* the wait ends it. This also hid the mirror (no buffer) in N25.
- **Why NoCopy is refused for 4 private regions** (0x23300000, 0x25400000, 0x1400000, 0x10000 bytes): from the second page on they are read-only (protection `0x1`, maximum `0x7`). These are VIctory's write watches (`VICTORY_FAULT_TRACKING`), and Metal refuses read-only pages. Open: release the pages for the creation only, and restore them exactly (a race for writes in that window).
- **A mistake of mine, recorded:** I read `info[2]` (inheritance) of `vm_region_submap_info_64` as the protection (it is `info[0]`) and "restored" every segment to read-only after the creation. The title then faulted in a loop and hung for 8 minutes (run N26, stopped by hand). Removed.
- **Textures, hybrid path (probe, `VICTORY_METAL_SPY=1`):** D3DMetal makes every texture with `newTextureWithDescriptor:` on the Metal device, on several threads, never through heaps or buffers (RGBA16F 960×540, RG11B10 and so on). Native draws can use these `MTLTexture`s directly if each is matched to its title resource. Candidates: PE-side key window around the creation, or the texture's label if D3DMetal sets one from `SetName`.

## Native Metal: ring protocol VERSION 17 (30 Nov 2026)

`victory_metal_proto::VERSION` is 17. VERSION 15 moved the render pass commands up to make room for `ForgetTexture`; the two sides must agree on the number, or the Mac side refuses the ring.

| Op | Number | What it does |
|---|---:|---|
| `ForgetTexture` | 21 | The Mac side lets go of the `MTLTexture` kept for a title texture or texture view (`VICTORY_METAL_TEXTURES=1`) |
| `MakeTexture` | 22 | A 2D private texture, as target and shader resource (for tests until title textures have native identity) |
| `ReadTexture` | 23 | Copies a texture's first mip into a buffer after the work before it |
| `MakeRenderSource` | 24 | A render pipeline from Metal source (tests) |
| `BeginPass`, `EndPass` | 25, 26 | Open a render pass on colour and depth targets with the pass plan's load and store actions; end it |
| `RenderState` | 27 | Pipeline, depth-stencil state, rasterizer settings, viewport, scissor, stencil reference, blend colour before a draw |
| `Draw`, `DrawIndirect`, `DrawIndexed`, `DrawIndexedIndirect` | 28 to 31 | Draws with Metal Shader Converter's draw arguments |
| `DrawMesh`, `DrawMeshIndirect` | 32, 33 | Mesh draws |
| `MakeTextureView` | 34 | A view of a bridge texture in its own pixel format, type, mips and slices, for views of part of a texture; its `gpuResourceID` (0 if Metal refused) goes to a reply word in PE memory, and `ForgetTexture` lets go of it |
| `MakeBufferView` | 35 | A texture buffer view of a bridge buffer in a texel format (`VICTORY_METAL_TYPED=1`); answers the `gpuResourceID` and the alignment gap; VERSION 16 |
| `UseTextures` | 36 | Declares bridge textures (title textures, their views, `MakeTexture`'s) in use by the open render pass or compute encoder with `useResource` (Read, or Read and Write): shaders reach a texture only by the `gpuResourceID` in a heap entry; 8 bytes each (id, usage); VERSION 17 |

VERSION 16 added op 35 (`MakeBufferView`) after 34, VERSION 17 op 36 (`UseTextures`) after 35, so nothing moved. Ops 0 to 20 are unchanged (see `Op` in `crates/victory-metal-proto/src/lib.rs`). Render passes are described in [RENDER_PATH.md](RENDER_PATH.md).

- **`MakeBuffer` carries a `lift` flag** (bit 0 of its second word; old Mac sides ignore it, so VERSION stays 15). With `VICTORY_METAL_LIFT=1` (off by default) the PE side waits for the buffer of a fresh private commit and the Mac side lifts Wine's write watch for a moment to make the NoCopy buffer, then puts every entry's protection back (`victory-metal-host/src/lift.rs`). The reply word holds `LIFT_WAITING`, then `LIFT_TAKEN`, so a late answer cannot lift once the title has the range.
- **`VICTORY_METAL_CACHE`** (Mac side, off when unset): a disk cache of Metal Shader Converter's results (`victory-metal-host/src/cache.rs`). `1` uses `~/Library/Caches/victory-metal/msc`, any other value is the folder. A key is the BLAKE3 hash of the converter library, this crate's conversion settings, and the job's stage, flags, root signature, input layout and DXIL. The folder holds metallibs made from the game's shaders, so it stays outside the repository; it has no size bound (about 250 to 350 MB after two sessions) and may be deleted when the game is not running. Entries of another file format are swept once a run.
- **Shadow compare** (`VICTORY_METAL_SHADOW=1` with `VICTORY_METAL_NATIVE_EXEC=1`, off by default): one waited submission in `VICTORY_METAL_SHADOW_EVERY` (200) whose lists are whole runs natively from the same memory as D3D12 and is compared byte for byte. Native lists now hold the title's buffer copies (`CopyBuffers`) and bottom-of-pipe value writes (`WriteValues`).

- **Typed buffers as texture buffer views** (`VICTORY_METAL_TYPED=1`, off by default; ring VERSION 16, `Cmd::MakeBufferView`, `victory_metal_proto::texel`).
  - Mac side (`identity::make_buffer_view`): an `MTLTextureTypeTextureBuffer` view of the bridge buffer in the view's format, at the offset rounded down to `minimumTextureBufferAlignmentForPixelFormat`, with the gap folded into the width in elements (as dx12-metal does); answers the `gpuResourceID` and the gap. Kept as a bridge texture, gone with its buffer.
  - PE side (`textures::ask_buffer_view`, `mirror::entry`): the typed entry becomes `{gpuVA, textureViewID, bytes | gap << 32 | typed bit}`, asked once per distinct (buffer, offset, format, elements). `Mirror::written` counts it as done.
  - **Batched asks.** The ask is pushed without waiting and the slot is written unfinished (the gap is known from the offset, `texel::gap`). The first read of the heap (`Mirror::native_buffer`, `Mirror::written`) calls `Mirror::settle`: one commit and one wait covers every ask pushed since (the ring is ordered), then each slot not rewritten meanwhile gets its entry. One round trip per heap read instead of one per distinct view; the census line counts them (last number). A timeout refuses the pending asks once.
  - **The gap in the shader** (`VICTORY_METAL_TYPED_FOLD=1` with `VICTORY_METAL_TYPED=1`, `emit::Options::typed_gap`, shader cache keyed): this MSC ignores the metadata gap (BINDING_SYNC section 8), and the shaders are our own emitter's DXIL, so the add is made where the DXIL is made, not on DXIL bytes or MSL. The view-stride table already has a dword per heap slot that typed accesses read; bits 22-29 now hold the gap (stride is 22 bits, the integer/signed kind bits are unchanged). `Lower::view_gap` reads it for the handle's heap index, `Lower::gapped` adds it to the element index of every typed `bufferLoad` and `bufferStore` (the write marks still count from the title's view), and a typed `getDimensions` (a typed descriptor's size read as data) takes it off. Only the native copy of the table (`VICTORY_METAL_ARGS`) carries gaps (`Mirror::write` returns the entry's gap, `HostHeap::write_stride`); the host's own table has 0, so the same DXIL runs on D3D12 unchanged. Typed accesses whose handle's heap index is not known at translation get no add. Without the switch the translation is as before.
  - Not covered: slots made by the quick and fast sync paths (`descriptor/host/quick.rs`, `sync_fast.rs`) write the host stride word with gap 0 and do not touch the mirror at all (as before this work), so with them a mirror entry's gap and the native table can disagree; to be revisited when native execution reads them.
  - **RGB32 is not feasible here** (measured 30 Nov 2026, M4, macOS 27.2.1, x86_64 and arm64 test binaries): a texture buffer descriptor with `MTLPixelFormatRGB32Uint` (120, the header says macOS 27) aborts in `validateWithDevice` with `invalid pixelFormat (120)`, and `minimumTextureBufferAlignmentForPixelFormat` asserts too, so the formats are not in `texel::format` (those views stay raw, `widened.rs`). Probably a newer GPU family; to try again where one is available, with a device-family check before asking, since Metal aborts the process instead of returning nil.
  - Tested: texel tables, fold and gap arithmetic, the record round trip and the ask-then-commit order (proto, host); the emitter's translation with and without `typed_gap` (`typed_buffer_tests`) and the cache key; on a real device (x86_64-apple-darwin) aligned and folded views read the elements they name, a compute shader adding the gap to its indices and taking it off the size reads the title view's elements (and without the add reads `gap` early) in 4-, 2- and 1-byte formats at 13 offsets each, and every format in the table, RG11B10 and RGB9E5 included, gets a texture buffer. No Wine test and no in-game run yet.
  - **Through the converter** (30 Nov 2026, `tools/metal/msc-probes/run.sh fold`, BINDING_SYNC section 8, probe 2b): the emitter's own typed-gap DXIL (`tools/metal/msc-smoke typed`) converted and run on folded texture buffer views, 1- to 16-byte formats at ten offsets each: reads, the size read as data (N, not N + gap) and typed UAV stores through the view are all the title's elements, no stray writes; with the gap only in the entry's metadata every folded view reads wrong, so the converter ignores the field and the shader's add is what makes folded views work. Unit tests: `a_typed_size_query_takes_the_gap_off`, `only_a_typed_size_query_subtracts_the_gap`, `emit::msc_tests`.
  - Still open: a run through the Wine path with real heap entries (`MakeBufferView`) and a game-made typed shader, views of placed typed buffers' lifetime on the PE side.

## Backlog (by priority)
1. M3: render pipeline states from the converted stages (formats, blend, depth from `pipeline::host`), then textures (native `MTLTexture`s, detile on the GPU), render passes, and whole submissions natively behind a switch.
2. Private title memory in the registry: commit and decommit pieces, and NoCopy only over committed pages.
3. M2: route the title's compute dispatches with buffer-only bindings to the bridge, behind a switch.
2. M1 rest: `VICTORY_METAL=1` in victory.sh and play scripts; a registry from title mapping to buffer in victory-gpu (one buffer per VirtualAlloc region or section view).
3. M2: the native compute path.

## Technical debt
- The game-side code does not route title work to the native queue yet; everything native is measured beside the D3D12 path (`VICTORY_METAL=1`).
- The spy hooks (`spy.rs`) swap methods on Apple's GPU classes. They are D3DMetal and macOS specific, so they are checked at start-up (D10).
- victory-gpu and victory-hle are not rustfmt-clean in general (2,012 places before this work). The new crates and `native_metal.rs` are formatted.

## 30 Nov 2026 (native-submissions)
- **Native draw lists, encode and validate** (RENDER_PATH.md, "Native draw lists"): `native::records` takes targets, clears and draws and cuts the render passes; the game records them behind `VICTORY_METAL_NATIVE_DRAWS=1|census` (off by default, nothing pushed); Wine test `native_draws` (9 cases, pixels) passes on an M5 Pro.
- **Native mesh draws** (RENDER_PATH.md, item 2 of what still stops a list): mesh and amplification threadgroup sizes from the converter's reflection, kept per mesh pipeline on the Mac side; `DispatchMesh` and single indirect mesh dispatches recorded as native draws. Unit tests pass; the `native_draws` mesh cases ran in Wine on 30 Nov (all 11 cases pass), and `native_mesh` (RENDER_PATH.md item 2) ran DXC's and the emitter's real DXIL mesh pipelines with sizes 0.
- **Fixed on the Mac side:** draws bound heap, sampler and top-level buffers to the vertex stage only, and render encoders never made resident buffers resident. Test: `render_pass` case 15 (a pixel stage reading a resident buffer through the top-level buffer).
- **Fixed in the recorder:** an indirect dispatch that was not one record (`max > 1` or a count buffer) left no op in a list that still counted as whole; it now stops the list (`INDIRECT`).
- **Blockers found for whole draw lists, in order of size:** mesh threadgroup sizes on the Mac side, texture and sampler slots per bind (#29), render targets without a bridge texture. Not run on real game lists yet (no game in this session).

## 30 Nov 2026 (native-draw-textures)
- **Native draw lists can sample textures** (RENDER_PATH.md, "Textures in lists"; behind `VICTORY_METAL_NATIVE_DRAWS=1`, off by default; nothing pushed to the GPU by the game yet, and no game list has run).
  - The `TEXTURES` blocker is a per-bind check of the slots a draw or dispatch reads (`State::native_texture_slots`) against the heap mirrors: a texture slot with a bridge texture identity is fine, anything unmapped still refuses, each reason counted (`native Metal texture binds (per-bind check)`).
  - Sampler heaps are mirrored (`{sampler gpuResourceID, 0, LOD bias}`, entries made through the static-sampler path), and placed textures get a mirror entry once their host texture is made.
  - `Cmd::UseTextures` (op 36, VERSION 17): the encoder names the textures a draw reads in use for the pass (once a pass) or a dispatch (each), the Mac side makes them resident on the render or compute encoder. `ListOp::Heaps` binds the heaps' mirrors at the converter's bind points: the game-side encode bound none before.
  - Render targets and depth views of one mip or slice are attached through texture views (`target_view`, `RtvRecord::subresources`); layered, multisampled and 3D targets are refused with counted reasons.
  - Mac side: `BeginPass` finds title textures and views (it only knew the bridge's own textures before) and `MakeTextureView` can view them.
  - Tests: encoder tests (host), `pass::tests` on a real device (sampling through an argument buffer after `UseTextures`; mip and slice views as render targets), Wine `native_draws` cases 12 and 13 (a pixel stage samples a texture an earlier pass drew), game-crate unit tests.
  - **Not done / not verified:** no game list has run with textures (no DXIL draw has run on the Mac side, the Wine tests use Metal source); `useResource` cost per pass unmeasured; the title's own D3D12-written textures need the whole-submission ordering rules (step 2); bindless texture reads are not declared; whether D3DMetal's textures need `PixelFormatView` or other usage for the views is untested on real titles' textures (the render pass test uses a texture made with it).


## 30 Nov 2026 (native-format-reads, Agent A2)
- **`format reads` per bind** (`VICTORY_METAL_TYPED=1` with the recorder; counted only, off without the switch). New `native_format_reads.rs` (entry classes, reasons, counters, census line, host tests), `State::native_format_slots` in `draw.rs`, `Mirror::entry_words` and `HostHeap::native_entry` (the mirror entry of a slot), `census::is_typed`. A bind of a shader with format accesses keeps the reason only if a typed view in a table it names has no texture buffer view, a typed view has no buffer in the registry, or the table or heap cannot be found (each counted). RENDER_PATH.md item 7.
- **`immediate writes`: why they differ from the writes census.** Recorder: an *answered* Mac-side buffer; census: registry presence. New `native_write_dests.rs` and `native_metal::write_destination` classify each value write at record time by memory (section view, private region, span, outside the registry) and by the buffer's reply word (answered, not answered or refused, lift handshake, none kept); the first unusable write of each run is logged with a `VirtualQuery` description. `value_writes` leaves out writes with no answered buffer, and the census says both counts. RENDER_PATH.md item 8.
- **`VICTORY_METAL_CPU_WRITES=1`** (off by default): a value write with no usable buffer stays the CPU store after the list's fence and no longer stops the list.
- **Measured (one short run, D1, S3b, 18 cell lines; COMPATIBILITY.md "Re-measured 30 Nov 2026 (A2)"):** `format reads` stops 0.01 % of draws and 0.12 % of dispatches (was 87.8 % and 77.4 %), 14.7 % of submissions (was 80.4 %); draws with no per-bind blocker 53.2 % (was 5.5 %), dispatches 65.0 % (was 19.2 %); 99.92 % of the format-reading binds cleared, 74 % of them of bindless shaders (upper bound); all 43,938 value writes into private regions found no answered buffer (Metal refused five regions over Wine's write watch), 21,789 more went to memory outside the registry; no frame-time cost seen (251 ms against 253 ms). Zero submissions whole in the window (2 of 18,779 in the run).
- **Tests:** `native_format_reads` (host and Wine), `native_write_dests` (host), `draw::tests::the_format_check_reads_buffer_tables_and_names_what_stops_a_bind` (Wine); `cargo test --workspace` on the second commit passed; the `VirtualQuery` and `VICTORY_METAL_CPU_WRITES` commits (and the doc commit) were only compile-checked (`cargo check --workspace`-style for the Windows target, host tests not re-run), and no Wine test of `native_write_dests` was run.
- **Not run / open:** `VICTORY_METAL_LIFT=1` and `VICTORY_METAL_CPU_WRITES=1` in the game (no effect measured); a 66-line census with the per-bind format check; what the outside-registry destinations are (the `VirtualQuery` log line has not run); typed views are not declared in use in the native pass (the PE side keeps no bridge id for a texture buffer view) and whether they need `useResource` is unmeasured; a Wine test with real mirror entries for `native_format_slots` (only its error paths are tested); `VICTORY_METAL_TYPED_FOLD` (11 views) not run.
## 30 Nov 2026 (native-bindless-textures)
- **Why a slot is "outside the bound heaps"** (COMPATIBILITY.md, "Why a slot is outside the bound heaps"): the per-bind texture check moved to `draw/native_slots.rs` and counts eleven causes (`native Metal texture binds by cause` in the census). One game census (C3c, 3.9 M texture binds): every failing slot of the 84.6 % of binds stopped that way, 11.9 M of them, was a sampler whose root is not a table (the immediate samplers a root signature fixes), and a table in another heap, a slot past its heap's end, a table made afresh, no heap bound, no host heap and an unset root parameter were all 0. The check now leaves immediate samplers to the static sampler table (`14864934`). Not re-measured; the unit test is written and not run.
- **Residency for textures a heap reaches by index** (`VICTORY_METAL_TEXTURE_RESIDENCY=1`, Mac side, off by default, no ring op, VERSION stays 17; DECISIONS.md D12, BINDING_SYNC.md section 10): `victory-metal-host/src/residency.rs` keeps the textures the bridge holds (identity textures, texture views, `MakeTexture`'s) in one `MTLResidencySet` attached to the native queue; committed before each command buffer and in idle moments. Measured in a host test on a real GPU (M5 Pro): declaring every texture on every pass costs 2.6 ms a render pass at 4,096 textures and 33 ms at 16,384, the set nothing per pass (3.7 ms to build for 16,384, 0.02 ms for 64 more). In the game (C3c) it held 4,315 allocations, 2,200 MiB of textures, and its upkeep took 84.8 ms in 9.5 minutes.
- Tests: `residency::tests` (4 on a real device: reads through heap entries with the set and with per-pass declaration, a view through its base or alone, heap-placed textures, the bridge's keep and forget; a measurement, ignored by default), Wine `native_draws` cases 14 to 16 (a texture picked by a heap index read at run time, declared nowhere; `run.sh` runs it a second time with the set on; both passed on an M5 Pro, before the idle-moment commit was added; not re-run since), `draw::native_slots::tests` (written, not run: they run under Wine).
- **Not measured / open:** a native frame's cost with the set (nothing is drawn natively); wired memory the set adds on 24 and 16 GB Macs; the served share of texture binds after the immediate-sampler fix; the 11 % of texture slots with no native entry (view refused, another format) that will stop binds with several textures; the same set for the canonical buffers (`Resident` is a per-encoder `useResource` of each: `render_resident` per pass, the same O(n) cost; BINDING_SYNC.md section 7 probe 5 recommended a set); a bindless bind is not a blocker whether or not the set is on (with the set off its textures are undeclared).
