# Compatibility

## Environment (checked 28 Nov 2026)
- Mac mini M5 Pro, 16-core GPU, Metal 4 ("Metal Support: Metal 4"), macOS 27.2.1.
- Xcode 27.2 (27B52), license accepted; Metal toolchain installed (`xcrun metal`: Apple metal 32023.922, `air64-apple-darwin27.2.0`).
- Metal Shader Converter: not installed (needs an Apple ID download).
- CrossOver 26.3 Wine, built from source here (`~/VIctory-macOS/target/wine-cx`), unsigned (so `DYLD_INSERT_LIBRARIES` can load a dylib). Rosetta 2 runs the x86_64 process.

## Known D3DMetal behaviour the current backend works around
`OpenExistingHeapFromAddress*` refused; `WriteBufferImmediate` writes nothing; timestamps read 0; R32G32B32 views read as R32G32 (`widened.rs`); fence events can go missing (#50; 0.1–0.2 a frame now); null tile mappings ignored.

## Known Metal Shader Converter limits (from Native-Victory)
`WaveSize(64)` refused; divergent cross-lane code refused; mesh output limit 32 KiB; crashes on some world pipelines on macOS 15.

## Rosetta limits that stay without Wine
Masked and cross-page stores that fault cannot be resumed (`masked.rs` patching stays); `clzero`, `clwb` and SSE4a are emulated by exception (`crash.rs`).

## Native compatibility metrics

Measured 30 Nov 2026 on `78a1c25a` (the `integration` head; no code changed for the measurement). This section says how much of the title's work the native Metal path could take today according to VIctory's own counters, and what blocks the rest.

**What this is not.** Every number here is a count taken beside the D3D12 path: no frame has been drawn natively, nothing the game records is pushed to the GPU, and no native result has been compared with D3D12 (`VICTORY_METAL_SHADOW` was not run). "Ready" below means "the counters found no blocker", never "runs and draws correctly". Descriptor compatibility (can a descriptor slot be written into the native table?) and submission compatibility (could a whole submission be encoded?) are different questions, and neither is game execution.

### Classes and the counters they stand on

| Class | Meaning | Slot level (`census of descriptor slots made`, `mirror ...` lines) | Submission, bind and view level (`recorder` lines) |
|---|---|---|---|
| NATIVE_READY | Needs nothing the tree does not do already, with the switches on | `buffers resolved`: a raw, structured or constant buffer view whose bytes resolve in the registry; its entry is `{gpuVA, 0, length}` | A submission with no reason bit (`could run natively whole`); a bind with a native pipeline made and no per-bind reason |
| NATIVE_WITH_ADAPTATION | Works through a layer that exists but sits behind a switch or has only run in encode tests | `typed buffers` (texture buffer view, `VICTORY_METAL_TYPED`, gap fold `_TYPED_FOLD`); `textures` that got a native entry (bridge texture or texture view, `mirror texture views`); samplers (static sampler entries) | A texture bind served by the per-bind check (`served natively`, residency by `UseTextures`); a render target or depth view attached through a bridge texture or mip/slice view |
| TRANSLATION_REQUIRED | Only works through VIctory's own copy and translation path today (the D3D12 path stays) | `buffers outside the registry`; `textures` with no native entry (`another format`, `view refused`) | Pipeline with no native copy (`pipeline`); title copies or root arguments the native side cannot take (`title copies`, `root arguments`, `host values in constants`) |
| UNSUPPORTED | A limit of Metal or the converter recorded in this repository | Not separable in the census: RGB32 typed formats are inside `typed buffers` and not counted apart | `rasterizer states: refused ... conservative`; `graphics pipelines with the depth bounds test`; mesh outputs over 32 KiB (a log warning); partial clears and rectangles (`render state`) |
| UNKNOWN | The counters cannot say | `other` (a resource with neither buffer bytes nor a texture copy) | A blocker whose cause is not split: `immediate writes`, the part of `render targets` that no view counter explains |

A submission is as bad as its worst reason, and the census keeps only per-reason counts ("in" the submission, and "alone" stopping it), not combinations. So only NATIVE_READY is exact at submission level; the other classes are given per reason, bind or slot.

### Setup

| | |
|---|---|
| Commit | `78a1c25a` (`integration`), built from source; shader cache key `fab84ba97782440f` (warm-up: 25,985 shaders translated, pipeline library found; no shader translated live in any run) |
| Machine | Mac mini (Mac17,16), Apple M5 Pro, 24 GB, macOS 27.2.1; CrossOver Wine 11.0 + D3DMetal 4.0 beta 3, prefix `wineprefix-play` |
| Scene | Prison cell, a fresh game start per run, camera still. "Cell" = from the first frame line with 3000 draws or more to the 66th such line (66 lines, 7.2 to 7.5 minutes), 4,300-4,800 draws a frame |
| Game settings | `play-24gb.sh` (Series X profile, 1920x1080 at render scale 0.5, GPU budget 4500 MB, aliasing off) |
| Switch set S1 | `VICTORY_METAL=1 VICTORY_METAL_CENSUS=1` |
| Switch set S2 | S1 + `_ARGS=1 _MIRROR=1 _TEXTURES=1 _TYPED=1 _RECORD=1 _PIPELINES=1` and `_CACHE=1` (the converter's disk cache: it shortens loading, it changes no counter). The first S2 run (C2a) had a cold converter cache and is not used for pipeline counts |
| Switch set S3a / S3b | S2 + `_NATIVE_EXEC=1 _NATIVE_DRAWS=census` / `=1`. In `census` texture and sampler descriptors never stop a list (encoder coverage only); in `1` each texture bind is checked slot by slot |
| Not on | `_TYPED_FOLD`, `_LIFT`, `_SHADOW`, `_SUBMIT` |
| Runs | P0 (no native switch), C1 (S1), C2a and C2b (S2), C3a (S3a), C3b (S3b): one measured run per set, two for S2. All six ended without a crash and with the right, lit picture (cropped window shots outside git) |
| Counting | Counters are cumulative since process start, loading included. "Cell" values are the last census line minus the last line before the cell, to the 5 s print interval of the census lines. Slots and binds are almost all made in the cell (the cell part is 99 % of the slot total); submissions are not: about 2,800 loading-time submissions with little work are "whole", so the recorder's run total (6.2 % in C3b) says more about loading than about the scene. Cell values are the ones to use |

### Descriptor slots (cell) against the 28 Nov baseline

| Kind of slot made | 28 Nov (N4, 59.3 M slots) | C1 (91.1 M) | C2b (78.4 M) | C3a (74.3 M) | C3b (72.9 M) |
|---|---:|---:|---:|---:|---:|
| Raw/structured/constant buffer, resolved in the registry | 70.8 % | 65.0 % | 64.9 % | 65.1 % | 66.3 % |
| Buffer outside the registry | 3.4 % | 2.5 % | 2.3 % | 2.3 % | 2.3 % |
| Typed buffer | 6.1 % | 13.7 % | 14.1 % | 13.9 % | 13.5 % |
| Texture | 8.8 % | 8.7 % | 8.7 % | 8.6 % | 8.5 % |
| Other (neither buffer bytes nor a texture copy) | 10.8 % | 10.1 % | 10.0 % | 10.2 % | 9.5 % |
| Samplers, buffers in their own default view | not counted apart | 54 in all, 0 | same | same | same |
| Buffer views that resolve (resolved / resolved + outside) | 95 % | 96.3 % | 96.6 % | 96.5 % | 96.7 % |

- The four runs agree within 1.4 points per kind, so one run is enough for the shares.
- The 28 Nov figure is not comparable for raw/structured against typed: commit `b75d1ed1` (#19) fixed the census and the mirror reading an SRV's stride from the wrong word, which had counted every non-empty buffer SRV as raw or structured. The shift (raw/structured -5.8, outside -0.9, other -0.8 points; typed +7.6) is consistent with that fix; it was not run on the old code to prove it.
- Descriptor-level reading: 65-66 % of slots could be written natively as they are (NATIVE_READY), not 70.8 %.

### Slots by class (C3b cell, 72.9 M slots)

| Class | Share | How it is read |
|---|---:|---|
| NATIVE_READY | 66.3 % | buffers resolved |
| NATIVE_WITH_ADAPTATION | 21.1 % | typed buffers 13.5 % (run totals: 9,858,079 of 9,861,033 typed slots, 99.97 %, got an entry with a buffer address; the texture buffer views asked of the Mac side: 9,640 asked, 9,640 served, 0 refused, 11 left alone because they need the fold) + textures with a native entry 7.6 % (run totals: 83.4 % bridge texture, 5.7 % texture view of a mip or slice) |
| TRANSLATION_REQUIRED | 3.2 % | buffers outside the registry 2.3 % + textures with no native entry 0.9 % (run totals: 4.8 % another format, 6.1 % view refused by Metal; no bridge texture, mip, slice, swizzle or dimension reason occurred) |
| UNSUPPORTED | not measured | RGB32 typed slots are inside the typed share |
| UNKNOWN | 9.5 % | other; the mirror writes 8.1 M entries as zero for "none" views (null descriptors) in C2b, against 7.9 M "other" slots, so most of it is probably null descriptors, but the census cannot tell |

### Whole submissions (cell)

| | C2b: recorder only | C3a: draws `census` | C3b: draws `1` |
|---|---:|---:|---:|
| Submissions with work | 47,511 | 42,147 | 41,197 |
| **Whole, no blocker (NATIVE_READY)** | **67 (0.14 %)** | **4,561 (10.8 %)** | **124 (0.30 %)** |
| Draws + dispatches in the whole ones | 244 of 6.83 M (0.004 %) | 30,126 of 6.33 M (0.48 %) | 460 of 5.89 M (0.008 %) |

Reasons, as share of submissions "in" (and "alone" stopping):

| Reason | C2b | C3a | C3b |
|---|---:|---:|---:|
| pipeline | 0.01 % (0) | 0.00 % (0) | 0.02 % (0) |
| render targets | 49.0 % (0) | 14.3 % (0) | 14.3 % (0) |
| textures | 85.8 % (2.1 %) | not checked in `census` | 78.6 % (1.7 %) |
| indirect, UAV clears | 0 | 0 | 0 |
| title copies | 7.1 % (0.01 %) | 0 (see note) | 7.1 % (0.05 %) |
| immediate writes | 60.6 % (10.8 %) | 53.5 % (5.3 %) | 60.4 % (10.7 %) |
| root arguments | 3.6 % (0) | 0 (see note) | 3.6 % (0) |
| VIctory's own passes | 7.1 % (0) | 7.1 % (0) | 7.2 % (0) |
| format reads | 80.1 % (0) | 80.3 % (**32.2 %**) | 80.4 % (0.01 %) |
| render state | not evaluated | 30.2 % (0) | 34.2 % (0) |

- In C2b (recorder alone) any stage reading textures stops a list, and any target stops a draw list, so `textures` and `render targets` there are the old blunt blockers, and `render state` is not evaluated. C3b is the most complete configuration.
- C3a read 0 for `title copies` and `root arguments`: its census of title copies found every range resolvable (run totals: 0 of 17,455 submissions with copies unresolved, against 3,377 in C2b and 2,949 in C3b). The code of those two counters does not depend on `NATIVE_DRAWS`, so this is run-to-run state of the registry, not the mode; it is unexplained and happened in one run of four. C3a's 10.8 % is therefore an upper bound, and is the share that would be whole if every texture bind resolved.
- "Alone" is what solving that reason alone would free now. In C3b no reason is alone for more than 10.7 % because the reasons overlap. With textures not stopping (C3a), `format reads` alone stop 32.2 % of the cell's submissions.
- Mix of the cell's submissions (C1): 54,010 with work and 5,857 empty; 85.1 % have draws and dispatches (about 122 dispatches each), 14.8 % draws only, 18 (0.03 %) compute only (C2b: 92, 0.19 %). Native whole-submission execution therefore means draws, as on 28 Nov (0 compute only then).

### Binds, pipelines and arguments (cell unless noted)

| | C2b | C3a | C3b |
|---|---:|---:|---:|
| Draws with no per-bind blocker | 0 of 6.91 M | 832,136 of 6.65 M (12.5 %) | 353,799 of 6.43 M (5.5 %) |
| Dispatches with no per-bind blocker | 976,762 of 6.55 M (14.9 %) | 1,366,262 of 6.06 M (22.5 %) | 1,085,290 of 5.65 M (19.2 %) |
| Draws stopped by `format reads` / by `textures` | 87.2 % / 49.2 % | 87.5 % / - | 87.8 % / 44.4 % |
| Dispatches stopped by `format reads` / by `textures` | 77.2 % / 41.3 % | 77.5 % / - | 77.4 % / 36.1 % |

- **Pipelines are not a blocker.** C3b run: draws with a native pipeline made 6,536,128 of 6,536,167 (99.9994 %), dispatches 5,730,978 of 5,730,978; 1,078 compute and 1,266 render pipelines sent, all made, 0 refused (stages: 498 vertex, 1,055 pixel, 768 mesh, 0 amplification, since the host refuses the title's amplification shaders). Cold converter cache (C2a): 176 cell submissions and 55,104 draw binds in the run still lacked a pipeline.
- **Arguments:** 12,298,221 binds with a native pipeline, 12,296,763 with a whole top-level argument buffer (99.988 %); the 1,497 that are not need a host value in constants; 1.1 GB of argument buffers written in the run.
- **Texture binds** (C3b cell, `NATIVE_DRAWS=1`): 5,627,635 binds read textures or samplers (46.6 % of 12.09 M binds); 730,214 (13.0 %) are served natively (1,550,462 textures declared in use); refused: **a slot outside the bound heaps 4,766,484 (84.7 %)**, a texture slot with no native texture 130,937 (2.3 %), a heap with no mirror 0, a sampler slot with no native sampler 0. In addition **9,070,881 binds (75.1 % of all binds) are of shaders that index the heap themselves**: their textures are not named by any table and are not declared resident, so a "served" bind can still read a texture the native encoder never made resident. Served is an upper bound.
- **Render target and depth views** (C3b run, 560,434 checked): 541,386 attached as the whole bridge texture, 19,048 as a texture view of one mip or slice, 0 refused for any reason (no bridge texture, layers, samples, volume, other dimension, view refused). C3a: 580,090 and 24,227, 0 refused. The `render targets` reason still stops 14.3 % of submissions, so its cause is a target set the view counters do not see (a draw with only unordered views, which `native_targets` refuses, or a handle without a record): not measured.
- **Typed views asked / served / refused:** C3b 9,640 / 9,640 / 0 (11 left alone for the fold; 6,414 round trips); C3a 9,166 / 9,166 / 0 (11; 6,127); C2b 9,814 / 0 / 0 (nothing read the mirror, so no round trip settled the asks). `format reads` does not look at these: `Translated::format` is a static flag of the shader (`pipeline.rs`, comment: "the mirror does not give the typed view's texture"), and it is not lifted when `VICTORY_METAL_TYPED` serves the views. (Changed after this census: with `VICTORY_METAL_TYPED=1` the reason is worked out per bind, see "Re-measured 30 Nov 2026 (A2)" below.)
- **Rasterizer and render state:** 16 pipelines refused for conservative rasterization, 2 with a depth bounds test (the host has none; bounds are ignored), 1 mesh pipeline over Metal's 32 KiB output limit (log warning); 76,660 draws of a refused rasterizer state, in 6,551 of 73,550 lists with draws (C3b run).
- **Value writes and copies (S2 and up):** the "value writes" census finds 41,186 of 42,568 submissions with writes all storable by registry presence (96.8 %, C3b run), yet the recorder's `immediate writes` reason stops 60.4 % of the cell's submissions. The recorder uses `resolve_buffer`, which also needs the Mac side to have answered the buffer's GPU address; the census uses the registry only. So the destination of those writes is in the registry but has no answered Mac-side buffer. Which memory it is, is not measured.

### Why a slot is outside the bound heaps (C3c, 30 Nov 2026)

One more run of the C3b switch set plus `VICTORY_METAL_TEXTURE_RESIDENCY=1`, on `native-bindless-textures` (built from `integration` b062d7a0 plus the counters of `draw/native_slots.rs`; same shader cache key). The game window was closed from outside after 57 of 66 cell frames (the run's last frames are a heavier scene, 7,100 draws a frame), so these are run totals up to that point, loading included, and its frame time is not compared with C3b's. The census splits the old block `a slot outside the bound heaps` into eleven causes, counted per stopped bind (its first failing slot) and per failing slot:

| | Run total |
|---|---:|
| Binds reading textures or samplers | 3,911,825 |
| Served natively | 512,298 (13.1 %; C3b 13.0 %) |
| Stopped: a slot outside the bound heaps | 3,309,406 (84.6 %; C3b 84.7 %) |
| Stopped: a texture slot with no native texture | 90,121 (2.3 %) |
| Failing slots of stopped binds, root parameter not a table | 11,947,021, **every one a sampler** |
| Failing slots, texture without a native texture | 4,353,408 (no sampler) |
| Slots past their heap's end (any distance), a table in a heap the list did not bind, a table in no registered heap, no heap bound, a sampler table made afresh, a heap without a host heap or a mirror, a root parameter the title did not set | **0** each |
| Stopped binds that are also bindless | 2,705,867 of the 3,309,406 (81.8 %) |
| Stages with tables made afresh in dynamic slots | 0 |
| Binds of shaders that index the heap themselves | 6,355,628 |

- **The cause is a sampler that is not in a heap.** The block counted every used-resource entry whose root is not a table as a slot outside the bound heaps. Those entries are `RootType::ImmediateSampler` ("a sampler the root signature fixes": its words are in the shader's code, `victory-shader/src/native.rs`): they are no slot of any heap, and the pipeline's static sampler table (`args::sampler_table`, in the top-level arguments; the arguments census says it is whole for 99.988 % of binds) serves them. The counters show only "root parameter not a table, all samplers"; that these are the immediate samplers is an inference from the code (the FSPX parser knows only table, root-descriptor and immediate roots; the XDAT used-resource list accepts any root type), not counted by root type: the next census should count them by root type.
- So it was not the bound heap differing from the mirrored one, not dynamic indices, not unbounded ranges, and not the range arithmetic: every such counter is 0 in 3.9 M binds.
- **Fixed** in `14864934` (the check leaves immediate samplers out, counted as `immediate samplers left to the static sampler table`). **Not re-measured:** what share of binds is served natively once they no longer stop. It is at most 97.7 % (the 2.3 % with a texture slot that has no native texture stay stopped, and the 4.35 M failing texture slots of stopped binds say that more binds than the 90,121 counted first fail there too); the mirror's own counts say 11 % of the texture slots made have no native entry (view refused by Metal, another format), which would stop binds with several textures. A new census after the fix is the way to know.
- **Bindless:** 6.36 M binds index the heap themselves (more than the binds that read textures through tables: many read buffers through it). Of the stages the check ran on (a bind has several), 135,241 served and 2,765,705 stopped were bindless. With the residency set the Mac side logs 4,315 allocations at the end (2,500 textures of their own, 2,200 MiB, and 1,815 views; 3,465 MiB as the set counts them), 24,363 added, 20,048 removed, 10,768 commits taking 84.8 ms in all (8 us a commit) in a run of 9.5 minutes. Nothing was drawn, so no native pass has read a texture through the set; the cost per pass is measured in a host test only (BINDING_SYNC.md section 10).

### Top 3 blockers by share of submissions (C3b cell, 41,197 submissions with work)

| | Reason | In | Alone | What it is |
|---|---|---:|---:|---|
| 1 | `format reads` | 80.4 % | 0.01 % (32.2 % in C3a, textures unchecked) | Static per-shader flag for any stage that reads or writes a buffer with a format; not lifted by the served typed views |
| 2 | `textures` | 78.6 % | 1.7 % | 84.7 % of texture binds refused as a slot outside the bound heaps: immediate samplers, which are no heap slots at all (see "Why a slot is outside the bound heaps" below; fixed in the check, not re-measured); 75 % of binds index the heap themselves |
| 3 | `immediate writes` | 60.4 % | 10.7 % | Destination without an answered Mac-side buffer |

Next are `render state` (34.2 %), `render targets` (14.3 %), `title copies` (7.1 %), VIctory's own passes (7.2 %) and `root arguments` (3.6 %); `pipeline` is 0.02 %. Order by "alone" instead and `immediate writes` leads (10.7 %), then `textures` (1.7 %).

*Update, 30 Nov 2026 (A2, one short run, see below):* `format reads` is a per-bind check now and stops 14.7 % of the submissions of the 18-line window (0.01 % of draws and 0.12 % of dispatches; it was 80.4 % of submissions, 87.8 % of draws); `immediate writes` is the destination of every write in a private region Metal refused (43,938 writes, none answered) or outside the registry (21,789).

### Frame time of these runs (prison cell, medians of 30 frame lines, spread of one setting about 6 ms)

| Run | Switches | ms/frame | fps | Preparing | GPU | Copy back | Draws | ms per 1,000 draws |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | none | 191 | 5.24 | 82 | 60 | 29 | 4,417 | 43.4 |
| C1 | S1 | 198 | 5.06 | 86 | 62 | 29 | 4,466 | 44.3 |
| C2a | S2 (cold converter cache) | 230 | 4.34 | 89 | 66 | 26 | 4,372 | 52.8 |
| C2b | S2 | 237 | 4.22 | 91 | 67 | 27 | 4,458 | 52.8 |
| C3a | S3a | 234 | 4.27 | 90 | 67 | 27 | 4,476 | 52.4 |
| C3b | S3b | 253 | 3.95 | 93 | 71 | 27 | 4,780 | 52.8 |

The census alone costs about 7 ms (inside the spread). S2 costs 39-46 ms (+20-24 %) and the per-bind texture check another 17 ms; which of the six switches of S2 costs it was not measured. Nothing runs natively in any of them.

### Re-measured 30 Nov 2026 (A2, `native-format-reads`): `format reads` per bind, `immediate writes` destinations

**One short diagnostic run, not the 66-line census.** Run D1: the C3b switch set (S3b) on `7ade42d9` (with `dad3f51a` below it; the shader cache key `fab84ba97782440f` was the same, so nothing was translated live), prison cell, fresh start, the cell window of **18 frame lines** (6 settling, 12 measured for the frame time; the census runs have 66), 5.5 minutes in all, picture not looked at (cropped window shot outside git). `VICTORY_METAL_LIFT`, `VICTORY_METAL_CPU_WRITES` and `VICTORY_METAL_TYPED_FOLD` were **off**: the switches of the last two commits (`27061e48`, `6d86070b`) and the lift have **not been run in the game**. Cell values are the last census line minus the last line before the cell, as above. Per-bind rates compare with C3b; the submission shares do **not** compare directly (the first 18 lines of the cell against 66: 751 submissions a line against 624, and `immediate writes` is in 89.8 % of them against 60.4 %; the same code decides it in both, so the difference is the window, not explained further).

| Per bind (cell) | C3b | D1 |
|---|---:|---:|
| Draws with no per-bind blocker | 5.5 % (353,799 of 6.43 M) | **53.2 %** (890,705 of 1,673,710) |
| Dispatches with no per-bind blocker | 19.2 % | **65.0 %** (1,131,981 of 1,742,337) |
| Draws stopped by `format reads` | 87.8 % | **0.01 %** (147) |
| Dispatches stopped by `format reads` | 77.4 % | **0.12 %** (2,138) |
| Draws / dispatches stopped by `textures` | 44.4 % / 36.1 % | 46.8 % / 35.0 % |

`format reads` per bind (`native Metal format-read binds`, cell): 2,786,173 binds of shaders with format accesses, **2,783,888 cleared (99.92 %)** with 4,444,640 typed views served in them; stopped: 922 by a typed view with no texture buffer view (the 11 views left alone for needing a fold: `VICTORY_METAL_TYPED_FOLD` was off), 1,363 by a typed view of memory with no buffer in the registry, 0 by a table outside the bound heaps, a root table not set or a heap with no mirror. **2,065,431 of the cleared binds (74 %) are of shaders that index the heap themselves**: the typed views they reach by a computed index are named by no table and are not checked, so the cleared share is an upper bound in the way the served share of the texture check is. The check also assumes every typed view in a table the shader names is read with a format (the translator does not say which of its buffers its format accesses read) and does not declare the typed views in use in the native pass (see "Open" in PROGRESS.md). Typed views asked / served / refused in the run: 6,358 / 6,358 / 0 (11 for the fold; 3,592 round trips).

Submissions in the cell (13,520 with work; **0 whole**, 2 of 18,779 in the run), in / alone: `format reads` **14.7 % / 0.01 %** (C3b 80.4 % / 0.01 %), `textures` 78.8 % / 6.5 %, `immediate writes` 89.8 % / 13.1 %, `render state` 33.6 % / 0, `render targets` 14.2 %, `title copies` 7.1 %, own passes 7.2 %, `root arguments` 3.6 %. `format reads` is no longer the blocker that stops most lists; with it gone `textures` (78.8 %) and `immediate writes` hold the lists, and the 14.7 % of these submissions that `format reads` still stops hold the 2,285 binds whose typed views are not served or have no buffer.

**Why `immediate writes` differs from the writes census.** The recorder asks for a Mac-side buffer that the Mac side has *answered*; the census once counted registry presence. In D1 (run totals, 65,727 value writes seen at record time): **43,938 went to private regions and none of those had an answered buffer** (0 answered, 0 section views, 0 spans), and 21,789 (33 %) went to memory outside the registry. Metal refused NoCopy over five private regions at the start (the Mac side's stderr: 0x49400000 bytes at 0x145a00000, 0x23300000 at 0x100400000, 0x25400000 at 0x18ee00000, 0x1400000 at 0x123700000 and 0x10000 at 0x127500000, each "mapped in N parts, but the second page has protection 0x1, maximum 0x7": Wine's write watch, BINDING_SYNC section 9), and the first unusable writes are at 0x127500008 and 0x149b7fae8, inside two of them. So the census's 96.8 % (D1: 97.1 %, 16,619 of 17,111 submissions with writes) was registry presence, and **0 of 17,111** have an answered buffer over every write. The outside-registry writes are at low 32-bit addresses (0x2610000, 0x2640000, 0x2670000, 0x26a0000: 64 KiB apart); what memory they are was not asked of Windows in this run (the log line that does, `27061e48`, was not run). The census now says both (`native Metal census of value writes`), `value_writes` no longer hands the Mac side writes to a buffer it does not have (it failed the ring with "value write to unknown buffer"), and the destinations are a census line (`native Metal immediate writes at record time`) with the first unusable write of each run logged.

What is fixable, and not yet tried in the game: `VICTORY_METAL_LIFT=1` (the Mac side lifts the write watch for the creation of the buffer, `lift.rs`; untested on these regions) for the private regions (67 % of the writes), and `VICTORY_METAL_CPU_WRITES=1` (a write with no usable buffer stays the CPU store after the list's fence instead of stopping the list: nothing native can see the difference for memory it cannot read or write) for the rest. Neither has a measured effect.

Frame time of D1: 251 ms median over the 12 measured lines (range 241-351 ms), against 253 ms for C3b (spread of one setting about 6 ms, one short run): the per-bind format check costs nothing visible.

### Not measured

- Execution: nothing drawn natively, no shadow compare, no native frame time.
- Other scenes (the boat, the opening, the yard) and other Macs; one scene on one 24 GB M5 Pro.
- Combinations of reasons per submission; (the destination memory of `immediate writes`: measured in D1, below, for registered memory; the memory outside the registry is not described yet); the cause of the 14.3 % `render targets` stops; the share of RGB32 typed slots; textures a bindless shader reaches; the cause of "a slot outside the bound heaps"; the cost of `useResource` per pass; the effect of `VICTORY_METAL_TYPED_FOLD`, `VICTORY_METAL_LIFT` and `VICTORY_METAL_CPU_WRITES` (none run in the game); a 66-line census with the per-bind format check; whether the served typed views need `useResource` in a native pass.
- Combinations of reasons per submission; the destination memory of `immediate writes`; the cause of the 14.3 % `render targets` stops; the share of RGB32 typed slots; what a bindless read finds in a native frame (nothing is drawn natively; the residency set's cost per pass is measured in a host test only, BINDING_SYNC.md section 10); the effect of `VICTORY_METAL_TYPED_FOLD` and `VICTORY_METAL_LIFT`.
- Repeat runs for S1, S3a and S3b (one each); C3a's title copy and root argument counters are not reproduced.
