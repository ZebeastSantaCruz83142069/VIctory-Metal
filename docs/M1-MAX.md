# Native Metal on an M1 Max

What it takes to run the native Metal backend (`VICTORY_GPU=metal`) on an Apple M1 Max, and what it measures there.
Everything here was measured on one MacBook Pro M1 Max (Apple 7 GPU, 32 cores), 64 GB, macOS 26.6.2, in the prison
cell at the start of a save, warm shader cache, unless a line says otherwise.

## Three fixes the M1 needs (on branch `m1max`)

| Problem on the M1 | Cause | Fix |
|---|---|---|
| The title aborted at start: `rosetta error: unexpectedly need to EmulateForward on a synchronous exception` with VEX-coded instruction bytes | `victory.sh` exported `ROSETTA_ADVERTISE_AVX=1`. On macOS 26 Rosetta cannot forward a fault of an AVX instruction on a fault-tracked page (`VICTORY_FAULT_TRACKING`) | AVX is advertised from macOS 27 on, or when `ROSETTA_ADVERTISE_AVX` is already set |
| Every frame black (the world and the interface's text alike) at about 12 fps with the GPU busy, 0 GPU errors | The converter's compatibility flags added LOD bias (8), sample NaN to zero (32) and D3DMetal's 0x100 below Apple 10. The backend had only been measured on Apple 10, where they are off | Apple 7 and 8 use `0x697` (the three left out). `VICTORY_METAL_MSC_COMPAT=<flags>` overrides it; flags other than the first builds' join the IR cache key |
| Every start converted and compiled every pipeline again | The bridge kept its IR cache and binary archive only when `VICTORY_METAL_CACHE` or `VICTORY_CACHE_DIR` named a Mac folder; the launchers set neither and victory.exe's default cache dir is a Windows path | Falls back to `~/Library/Caches/victory-metal` |

## Measured

| Run | Picture | fps (median of 5 s windows after 150 s) | Frame | GPU |
|---|---|---|---|---|
| Series S, 1280x720, first flags | black | 12.4 | 81 ms | 82 ms |
| Series X, 1280x720, first flags | black | 12.4 | 80 ms | 83 ms |
| Series X, 1280x720, `0x697` (title's own 2/3 scale: 853x480) | right | 8.9 (steady) | 113 ms | 113 ms |
| Series X, `0x697`, `VICTORY_RENDER_SCALE=0.8` (1024x576) | right | 7.8 | 128 ms | 122 ms |
| Same, 70 minutes of play (prison, boat mission, driving), 5 s windows | right | 6.9 median, 5.2 p10, 2.1 worst | | 140 ms median |

For comparison, the VIctory-macOS line's own Metal route on the same Mac, same cell, same 1024x576 render: 7 fps
(137-145 ms). In the 70-minute session the GPU was 99 % busy throughout; the boat mission and driving ran 5.7 to 6.4
fps (140 to 170 ms of GPU a frame, 10 to 35 ms of uploads a frame while the world streamed in), with one GPU address
fault (one command buffer, no crash) and the interface drawn about three times too large (see below).

The frame is GPU-bound in every run. The black runs were faster because the broken sampling skipped work, so their
numbers do not count.

## Where the GPU time goes (2 December, afternoon)

Cell gameplay with movement, Series X, 1024x576 render, measured with `VICTORY_METAL_GPU_TIMES` (encoder
timestamps; `=2` gives each dispatch an encoder of its own and sums GPU time per compute pipeline;
`VICTORY_METAL_PIPE_NAMES=1` names the handles by shader). About 125-130 ms of GPU a frame:

| Work | ms a frame | Notes |
|---|---|---|
| Compute | 67-73 | 2,600-2,800 dispatches in about 220 encoders |
| PedStandardSkinning_8 | 24 | 293 dispatches of one group of 1,024 threads, run one after another |
| MatMulAligned, SmallMatMulAligned, SmallMatMul, VecMatMulAligned | about 48 | packed f16 math emulated through f32 (the native f16 port's target) |
| CS_MinMaxDilate5x5, ComputeImposterTransform | 8, 7 | |
| Render | 34-36 | 160 passes; 1024x576 passes 17-20 ms |
| Gaps between encoders | about 20-25 | every encoder waits for the one before on one fence |

`VICTORY_METAL_LABELS=1` logs each pipeline label and handle. With `VICTORY_METAL_PIPE_NAMES=1`, the handle identifies
the title shader hashes. The same translated shaders and converter settings keep the same label across runs. Enable
`MTL_SHADER_VALIDATION=1` and `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` to include those labels in validation reports.
Set `MTL_SHADER_VALIDATION_DEFAULT_STATE=none` and `MTL_SHADER_VALIDATION_ENABLE_PIPELINES` to a reported label to
instrument that pipeline on the next run.
[Metal Shader Validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage)

Per compute pipeline, two dispatches in a row almost never have a title barrier between them
(ComputeImposterTransform 599 such pairs a frame, CS_ZeroOperation 521, the skinning 398, VecMatMulAligned 214, all
without one). D3D12 lets those overlap; the serial compute encoders (the default) ran them one after another.

| Run (vmb5, same exe, same route) | fps, median of 5 s windows | fps over all frames | GPU | p95 / p99 frame |
|---|---|---|---|---|
| Serial compute (default) | 7.9 | 8.0 | 126 ms | 157 / 195 ms |
| `VICTORY_METAL_SERIAL_COMPUTE=0` (title barriers kept) | 10.0 | 10.4 | 97 ms | 135 / 182 ms |

No new defect was seen in the captures; on the M5 Pro the same switch made the game slower because the frame was
bound elsewhere (README). The M1 Max's frame is the GPU's.

## The pipeline archive works against the M1 (`VICTORY_METAL_ARCHIVE=0`)

Some runs spent their first minute of gameplay at about 1.6 fps with the GPU half idle: the frame waited for
pipelines. The bridge keeps the pipelines it compiles in an `MTLBinaryArchive` and saves it 8 seconds after any
pipeline missed it. On the M1 Max:

- A save fails as soon as the archive holds a pipeline without a fragment stage (`cannot pack .../applegpu_g13s:
  ... expecting 'fragment' stage in pipeline no. N`). Depth-only passes are such pipelines, and so are some that
  have a fragment function, so leaving fragment-less descriptors out (`VICTORY_METAL_ARCHIVE_SAFE=1`) did not stop
  the failures.
- After a failed save the archive object is empty. The next save that works writes only what came after the
  failure: 175 MB, then a failure, then 34 MB. Whichever run saved last decided how much of a 533 MB archive the
  next run found (1.5 MB at one point), so whether a run started warm looked random.
- Every save serializes the whole archive under its write lock, 0.6 to 11 seconds, and every pipeline creation
  takes the read lock. A run with misses made about 16 saves in its first minutes, so draws used up their half
  second of waiting each frame (`pipeline/make.rs`) and frames took about 600 ms.
- macOS's own shader cache compiles a pipeline it has seen before in 0.2 to 1.2 ms. With an almost empty archive and
  no saves after the first failure, all ~3,900 pipelines were made about 35 s after the start, before the world.

`VICTORY_METAL_ARCHIVE=0` leaves the archive out (no load, no lookups, no saves; the IR cache stays).

Every save also left a 100-350 MB `com.apple.gpuarchiver` staging folder in the Wine loader's cache folder, and runs
end by being killed, so nothing removed them: 25.7 GB in a day. The harness deletes them between games.

## Command buffers keep no references (`VICTORY_METAL_RETIRE_SCRATCH=1`)

Command buffers are made with unretained references, so a resource has to outlive the GPU work that uses it by other
means. Two scratch buffers of the bridge (the depth sync's and the rectangle expansion's) were replaced in place
when a bigger one was needed, which freed the old one while command buffers in flight still used it; the indirect
clamp's and the TLAB's rings dropped a new buffer outright when no slot was free. Two runs had GPU errors in the
opening cutscene's streaming burst (Invalid Resource on four command buffers and the present at once; one GPU
address fault), and the depth sync's scratch does grow there (`sync-depth scratch of 2.2 MB dropped while serial
6460 may use it`). With the switch such a buffer is kept until the GPU has finished the command buffer that was
being encoded; each one is logged either way.

## What an encoder boundary costs (harness `mtl/gapbench`, `mtl/argtest`)

Measured outside the game with a small native Metal program (one command buffer of 120 encoders, untracked resources
as in the bridge, GPU time from the command buffer's start and end, no counters):

| Boundary | Chained by one fence (the bridge default) | No fence | Waiting on the encoder two back |
|---|---|---|---|
| compute -> compute (100 us of work each) | 132 us a step | 101 us | 103 us |
| render -> render (119 us passes) | 171 us | 119 us | |
| compute <-> render, alternating | 149 us | 109 us | 120 us |

- Each fence wait drains the GPU and starts it again: about 30 us (compute), 39 us (compute and render) and 53 us
  (render after render). Unfenced encoders do not run concurrently either (alternating compute and render costs the
  sum of both); what a missing wait saves is the drain.
- A memory barrier inside one compute encoder costs about 7 us a step, so a barrier where an encoder ended before
  saves most of that boundary.
- On Apple 7 a buffer memory barrier inside a compute encoder orders an indirect dispatch's argument fetch after the
  dispatch that wrote the arguments: 0 of 3,000 fetches stale with the barrier (serial and concurrent encoders), 2,954
  of 3,000 without it. `VICTORY_METAL_INDIRECT_BARRIER=1` keeps the compute encoder open after the batched clamp of
  indirect dispatches, with a barrier, where it was ended and begun again (about 114 compute boundaries a frame in the
  cell). Its first version left the encoder's binding cache as the title's while the clamp had bound its own pipeline
  and buffers: three of three runs took a GPU address fault as the world came up, two of them fatal. The cache is now
  reset after the clamp.
- A render encoder's `memoryBarrierWithScope:afterStages:vertex beforeStages:vertex` failed its command buffer
  (Internal Error 0x100) on this GPU.
- Opaque draws in one pass are shaded once (hidden surface removal), so a pass of many full-screen draws costs one.

**Measured in the game** (`VICTORY_METAL_AB=10`: the bridge turns the switch off and on every 10 s at a present,
on a still camera; each "on" phase is compared with the "off" phases beside it, which agree within about 0.5 %,
where separate runs of one setting differ by up to 10 %):

| Switch | fps, on against off (paired) | GPU errors |
|---|---|---|
| `VICTORY_METAL_INDIRECT_BARRIER=1` | +1.75 % (+1.2..+1.9), +1.73 % (+0.6..+2.5) | 0 |
| `VICTORY_METAL_RELAX_FENCE=4` | +0.16 % (-0.2..+0.8) | 0 |
| `VICTORY_METAL_RELAX_FENCE=3` | +0.31 % (-5.6..+2.4) | 0 |
| `VICTORY_METAL_RELAX_FENCE=2` | -0.29 % (-5.1..+0.1) | 1 address fault |
| `VICTORY_METAL_CLAMP_AHEAD=1` | +0.07 % (-0.2..+0.6) | 0 |

The indirect barrier is in the player's set since 2 December (with `SERIAL_COMPUTE=0 RETIRE_SCRATCH=1 ARCHIVE=0`).

`VICTORY_METAL_RELAX_FENCE` drops waits D3D12 does not ask for (each encoder still updates its own fence of a ring of
32, and the next encoder that waits for all waits for those it skipped): `=1/2` a render pass after title compute
with no barrier since it began, `=3` also a render pass after a render pass with no barrier between and no attachment
in common, `=4` also title compute after a render pass with no barrier between (a barrier or bridge work ends that
compute encoder). In every mode a pass with a title barrier inside it, or one sharing an attachment with an encoder
it would skip, waits for everything.

## The converter and exact min/max (harness `mtl/realdil`, `mtl/msclab`)

The heaviest single compute dispatch in the cell, `CS_MinMaxDilate5x5` (441 texture reads and about 900 minimums and
maximums per thread, 32x32 groups of 8x8), costs 6.05 ms of GPU time a frame on its own (`VICTORY_METAL_GPU_TIMES=2`,
which now counts an encoder from the end of the one before it, since its start sample can come before its fence wait).

- The bridge's converted copy of it (its IR cache entry, a metallib) run natively with a made-up descriptor heap:
  4.66 ms a dispatch. The same reads and arithmetic written in Metal: 0.13 ms; with the translator's exact RDNA
  minimum and maximum (each operand's denormal flushed by its bits, -0 below +0): 0.22 ms. Reading the texture
  through a heap handle, as a 2D array, or with a 64-thread limit changes nothing natively.
- Through the converter itself (HLSL compiled by D3DMetal's DXC, converted with the bridge's settings): the plain
  dilate 0.14 ms; the same HLSL with the exact minimum and maximum 4.8 ms. Every variant that turns the floats into
  integer bits and back on the way (the flush alone 4.8 ms, the signed-zero fix-up alone 3.3 ms) is that slow; the
  converted copy's single 64-thread group takes about 400 us (the Metal one about 25 us) and only about two groups
  fit on a core. The GPU compiler handles the converter's output for this pattern badly, not the pattern itself.
- On the M1 Max the hardware's own float minimum keeps denormals and returns its second operand for +0 and -0, while
  its add, multiply, fused multiply-add and compares flush denormals (`mtl/den`), so the exact form is needed for
  bit-exact results.

## Why the converted shaders are slow: what the AGX code shows (2 December, night)

Disassembled with dougallj/applegpu (`28dd8046`; harness `mtl/agx`: each IR-cache entry's metallib compiled into a
binary archive for this GPU, the code extracted and disassembled; `agxcensus.sh` over every entry a run loaded,
`hotspill.py` joins a `VICTORY_METAL_GPU_TIMES=2` run's ranking with it through the bridge's IR keys):

- **Spills.** In the slow min/max chains the GPU compiler hoists every texture read above the arithmetic, runs out
  of registers (r123) and spills each result: a read, a wait, a stack store, about 3,000 extra loads and stores in
  the dilate. A branch the compiler cannot rule out, after each batch of reads, whose taken side stores the running
  results, stops it (msclab: 4.8 ms to 0.17 ms for a multiply-min chain, 0.49 ms for the exact form); fences, fences
  inside such a branch, and reading in batches do not. `VICTORY_READ_BLOCKS=N` puts that branch into translated
  compute programs (below).
- **The census** of the 2,698 converted programs a cell run loads: 891 compute and 46 vertex programs compile with
  `metal-compile-tool` (fragment programs need a render pipeline and abort it). 468 compute programs have stack
  operations, ~300 of them very large (30-50k AGX instructions, ~1,000 reads). Most of the hot ones do not spill.
- **The hot compute programs are mostly translation overhead.** Gameplay-only exclusive times
  (`vm-gputimes.py --from-marker`), with their instruction mix:

| Program | Exclusive a frame | Dispatches | AGX instructions | Float / integer, select, move | What the integer work is |
|---|---|---|---|---|---|
| `512416d975ace48b` (skinning) | 20.7 ms | 200 x 103 us | 24,015 | 30 % / 54 % | bounds checks of 1,093 buffer loads (two compare-selects each), 2,248 guarded legacy multiplies, one branch and load wait per bone |
| `f8425d3c03df62a0`, `0709e8356abd9082` (MatMul family) | 17.6, 14.3 ms | 46 x 383 us, 101 x 141 us | 7,549 | 5 % / 91 % | exact f32-to-f16 rounding in integer code around every f32 multiply-add |
| `7de0f9db96ddd295` | 4.9 ms | 155 x 32 us | 2,194 | 6 % / 82 % | the same f16 rounding; 90 memory barriers (each device-scope UAV fence at a group barrier is a run of 11) |

  With concurrent compute (`SERIAL_COMPUTE=0`) the low-occupancy MatMul dispatches overlap other work, which is why
  native f16 did not move fps.
- **A normal frame** (`VICTORY_METAL_GPU_TIMES=1`, still camera, ~11.7 fps): compute 35.8 ms in 79 encoders (3,498
  dispatches), render 25.5 ms in 127 passes (55.6 at 1024x576 = 18.3 ms), blit 0.9 ms, and 10-15 ms that the encoder
  timestamps put between compute encoders and the render passes after them. That last part is mesh-shader work, not
  an idle GPU (next section).

`VICTORY_LOOSE_MINMAX=1` (bf341594) measured +5 % on two still-camera pairs and 10.98 fps on the route. Switches made
from these findings, all off by default and keyed into the shader cache (`Options::shader_clean`):

- `VICTORY_READ_BLOCKS=N` (bits 18-23): in compute programs, before the first image, buffer or global read of a new
  batch after N reads, a branch on `groupId.x == 0xFFFFFFFF` (no dispatch reaches it) to a store, to the host's null
  raw UAV, of the XOR of the values written since the last boundary. Only where the program already takes views
  from the heap. Per dispatch at N = 16: the skinning 103 -> 88 us, `0a4eca09` -21 %, `5cf00dc3` +49 % (rare).
  On the 26 heaviest single dispatches at 1280x720 outdoors (9 December, per-program twins in one run,
  `VICTORY_METAL_GPU_TIMES=4`, ~1,900 frames): `CS_ShadowRenderTiledCascadesAlphaCB` 6,500 -> 6,390 us (-1.7 %),
  `CS_ShadowRenderTiledCascadesCB` 359 -> 519 us (+44 %), the other 19 measured within 2 %: about 0.07 ms a frame
  in all, so no program list was adopted.
- `VICTORY_LEGACY_FCMP=1` (bit 24): legacy multiplies test their operands for zero with float compares, which read
  denormals as zero on this GPU; the same bits as the exponent tests on the GPU for 225 edge-case operand pairs
  (`valu_tests`).
- `VICTORY_GROUP_FENCE=1` (bit 25): `s_barrier` (and a lone `s_waitcnt_vscnt`) in a program that writes UAVs fences
  them for the group rather than the device, where the program has no cross-group coherence (`device_sync`).

## Where the render time goes: mesh passes (3 December)

On Apple 7 a render pass's start-of-vertex timestamp comes after its object and mesh stages have run. Measured
outside the game (harness `mtl/gapbench/gapbench3-6.m`, stage-boundary counters as the bridge reads them, a ~100 us
compute encoder before each pass, one fence chain):

| Before the pass's start-of-vertex sample | Gap | Pass time |
|---|---|---|
| a vertex draw, any fence stage mask (`Vertex \| Fragment` or with `Object \| Mesh`) | 23-25 us | |
| compute writing 32 MB (private, shared or a bytesNoCopy wrap), indirect arguments it just wrote | 10-25 us | |
| one mesh draw, 1 group, no work | 75 us | 44 us |
| one mesh draw, 4,096 groups x 2,000 / 8,000 fma | 628 / 2,153 us | 131 / 134 us |
| 256 mesh draws of 1 group | 2.0 us a draw | 3.2 us a draw |
| 256 indirect mesh draws of 0 groups | 2.0 us a draw | 2.0 us a draw |

The command buffer's total shows no idle in those gaps: they are the mesh stage. In the game (`GPU_TIMES=1` now
splits passes by the draws they hold, vb28-gt1, per frame at ~10.8 fps):

| Passes | A frame | Draws | Pass time | Before them (compute -> pass) |
|---|---|---|---|---|
| with mesh draws | 33 | 553 | 22.7 ms | 12.6 ms (463 us each): their mesh stage |
| drawing nothing (clears) | 30 | 0 | 5.1 ms | 1.2 ms |
| vertex draws only | 57 | 218 | 3.8 ms | 0.5 ms |

So the frame is roughly compute 42 ms, mesh passes 35 ms (12.6 of it mesh stage), empty passes 6.5 ms, vertex passes
4 ms. The title's mesh programs (543 in a cell run, harness `mtl/agx/meshtool.m` compiles them for disassembly: AGX
code in `__TEXT,__mesh`) are small: 784 AGX instructions median, 3,280 at p90, 93 with some stack operations (median
65). `GPU_TIMES` also reports mesh-stage time by mesh pipeline (the gap before each mesh pass shared over its draws):
spread out, the largest ~1 ms a frame. Every ExecuteIndirect the title sends holds one record (7,884 mesh commands, 7,884
record slots in 5 s), so no empty slots are drawn.

All the empty passes clear. Leaving them out and handing their clears to the next pass that holds the same attachment
(tried as a switch, not kept) reached 216 of ~1,730 in 5 s: the rest are followed by compute (1,080) or by passes on
other targets (432), and the ones it could fold cost almost nothing. Encoder boundaries are not where the time is.

## What a draw, a dispatch and an encoder cost (6 December)

Measured outside the game on the M1 Max (harness `agents/claude/tools/meshbench4.m` and `dispbench.m`: 3,000 records
shaped like the title's cell frame, 45 % of them empty; the beach has ~7,000):

| One command | Cost on the GPU |
|---|---|
| indirect mesh draw (`drawMeshThreadgroups(indirectBuffer:)`), empty or not | 4.0 us; changing the argument offset, the pipeline or both adds nothing |
| the same draw with the group count known to the CPU | 2.05 us; a zero-group draw costs nothing |
| one merged draw of all the groups | 0.18 us a record |
| compute dispatch in a concurrent encoder | 0.07 us |
| dispatch in a serial encoder, or each followed by a barrier | 1.85-1.97 us (a barrier every 4th: 0.54 us, every 16th: 0.17 us) |
| indirect dispatch | 0.24 us |
| a new encoder (end, begin, fence) | 26 us |

Mesh pipelines are not supported in indirect command buffers, and one object threadgroup launches at most 1,024 mesh
groups, so there is no way to hand the title's draws to the GPU in one go. The title issues ~3,100 mesh
ExecuteIndirects a frame in the cell (~7,000 on the beach), each exactly one record, 45 % of them with zero groups, and
no two consecutive ones share state (the pipeline changes ~25 % of the time, the mesh root arguments differ in ~70 % by
2-8 words). `VICTORY_METAL_MESH_MERGE=1` (in the player set since 8 December) merges them anyway: for every mesh
pipeline the translator builds a twin pair (`emit/mesh_merge.rs`) whose mesh shader finds its record by a binary search
over the records' first-group numbers and reads that record's root words, and whose pixel shader reads the record
from a flat vertex output. The bridge plans runs of one-record draws that share a twin at each pass's clamp, writes
their records with a small kernel, and draws each run once. Twins are built off the pipeline workers
(`VICTORY_METAL_MESH_MERGE_WORKERS`, default 1, the player set uses 2) and cached on disk (`mm-v1`); a draw whose twin
is not ready yet draws as before. Outdoors it saves ~1,900 draws a frame (4,043 -> 2,142), render 29.1 -> 27.3 ms,
+5.25 % fps (median of 11 in-run pairs), with the same pictures. `VICTORY_METAL_MESH_MERGE=report` only counts
candidates. Fusing compute dispatches is still pointless: a dispatch costs 0.07 us when nothing orders them.

`VICTORY_RAY_SKIP=probes` (leaving out the screen-probe ray dispatches as well) measured -0.75 %: noise, not adopted.
`VICTORY_RAY_SKIP=...,probe_resolve` (leaving out `CS_ScreenProbes_TemporalResolve*`, 2.6 ms a dispatch at
1280x720, whose `LIGHT` the stand-in light overwrites) measured +0.75 % outdoors (-0.1..+1.1, 10 pairs) and +1.8 %
indoors (-8.5..+18, 11 pairs) in 9 December in-run A/Bs: it only applies in frames where the BVH builder is
held back. Not adopted until a picture pair (one capture on each side) shows nothing else reads its outputs.

**Shadow passes at half rate** (`VICTORY_METAL_PASS_SKIP=<WxH>/<n>[@<k>],...` or `shadows[/<n>[@<k>]]`, off by
default; `shadows/2` names the six sizes below and staggers their kept frames so that no frame is much heavier): depth-only render passes
(the shadow maps and atlas: 2048x8192, 1024x4096, 2048x2048, 1024x1024, 512x512, 768x768) are about half of all draws
and ~11 ms a frame of the cell's GPU time. With a rule such as `2048x8192/2`, a pass of that size with no colour target
is dropped (its draws and its depth clear) on every frame whose number is not a multiple of 2, so the shadow maps keep
the previous frame's content. `/4` draws one frame in four; no `/n` never draws them (an upper bound, shadows stay
as the last drawn frame left them). In-run A/B on the beach (still camera, n=9 phases each, no GPU errors): `/2` +9 %,
`/4` +19.1 % (range +1 to +37 %), never drawn +19.2 %: the six shadow sizes cost ~16 % of the beach frame and `/4`
recovers all of it; in the cell `/2` gave +12 % (noisy: the scene moves the frame time by +-30 % between phases). It trades correct moving shadows for speed: shadows
lag by a frame when anything moves. `VICTORY_AB=VICTORY_METAL_PASS_SKIP=<rules>:<seconds>` flips it inside a run.

## GPU address faults (3 December)

About one run in eight takes a GPU address fault in the cutscene's streaming burst, ~30-45 s after the world comes
up, on every build since 2 December. macOS restarts the GPU channel and goes on; a second fault within 25 submissions
makes it ignore the process for good (kernel log: `Deny submissions/ignore app[victory-vm.exe] with 2 GPURestarts in 25
submissions`), and the game shows its last frame from then on. After a single fault the same bad access seems to
repeat every frame on a slow path (1024x576 mesh passes at 400-540 ms, 0.3 fps). `VICTORY_METAL_ENCODER_STATUS=1`
named one: a 1024x576 render pass whose last pipelines were three mesh pipelines and a vertex pipeline all made ~30 s
before, as new content streamed in. Not the heap pruning (`VICTORY_METAL_RETIRE_HEAPS=1` runs fault as often). Every
run has the bridge refuse some title-memory wraps as the world comes up; the bridge now logs each one.

Update, 6 December: still ~5 % of runs (15 logs with a faulted encoder from vb32 to vb70, mostly 1024x576 passes, three
2048x8192), always at command buffer ~4,600-4,800, 10-15 s after the world, and on the beach as well as in the cell.
`PIPE_NAMES=1` named the pipelines of one (vb70-beach-gt4: two mesh pipelines alternating in the main 1024x576 pass);
the only other named fault (vb32-gt1) had four different ones, so it is not one bad shader: whatever draws when an
address is not mapped faults. Wraps refused and crossings are 0 in the faulting frame summary, so the refused-span
explanation does not cover it either.

Fault addresses (6 December): macOS writes `/Library/Logs/DiagnosticReports/gpuEvent-<process>-<time>.ips` for each
fault, with the address read (`"bif0_fault":{"is_read":true,...,"address":N}`). It keeps at most 25 reports of that
type (284) in the folder and drops new ones silently after that: the unified log says `Report of type '284' not saved
because the limit of 25 logs has been reached` (osanalyticshelper). Move the old ones out (the folder is writable by
the `_analyticsusers` group) before a fault hunt. `VICTORY_METAL_FAULT_MAP=1` (bridge) says where the address lies
among Metal's buffers, standalone textures and heaps (both answer a private `-gpuAddress`);
`VICTORY_METAL_FAULT_SCAN=1` (Rust, `metal/fault_scan.rs`) records every place `memory::translate` and
`translate_root_view` hand out and lists the ones at or below the address, with the title address the fault stands
for, then the wraps, spans and page-table pairs near it. The first fault mapped (vb71-fm02) read 6.7 MiB past the end
of a 64 KiB standalone wrap, in no buffer live or released. Either a GPU address handed out from that wrap was used
for far more bytes than the wrap holds, or a texture or heap held the address (the map looked only at buffers then).
In the kernel log a refused client-buffer wrap (`IOGPUResource::newResourceWithClientBuffer: fMemory is NULL`) came
1-16 s before both faults checked.

Which unit faults, and what it is not (6-7 December, harness `agents/claude/tools/faultlab.m`, one process per
case, report fields read from the `.ips`): every opening-burst report has requestor `0x?4` (4, 36, 52, 84, 100,
116: the low nibble is the unit, the high one the instance; `IAP` in Asahi's table in
`drivers/gpu/drm/asahi/regs.rs`), sideband 0x65, level 0, a read, `guilty_dm` 3, with the 3D slot busy (16 of 24) or
only the compute slot (7 of 24); the faulted encoder is always a render pass (1024x576 or 1024x4096). Known faults
for comparison: sampling a released 4096x4096 texture through its resource id faults as requestor 0 (`DCMP`),
sideband 0x41, level 1, `guilty_dm` 2. Nothing else the lab tried faults at all: device loads from a released or
unmapped buffer (24 GiB away) read without a fault, so shader data reads cannot be these faults; 128 render or
compute pipelines released right after the commit of the unretained command buffer that uses them; stack spilling
work while a bigger spiller starts on another queue; 36 back-to-back passes of growing geometry (up to 8 M
triangles, 15 float4 outputs a vertex); a stale texture resource id after its 16,384 textures were released and a
garbage one (resource ids are small table indices: 0x2, 0x3, ... 0x4001). With `FAULT_MAP` timing (vmb76) the address
lay, when the fault happened, in a 3.6-3.8 MiB hole between two live textures that nothing of ours ever held, about
0x2178xx bytes below the next texture up in each of three faults (the holes differ by 64 KiB), and a new texture
of ours was made in the hole 8-42 ms after the fault: a driver allocation, freed while a render pass still read it.

Completion order (7 December): on one queue (the bridge has one), a short compute-only or blit-only command buffer
committed after a long render one runs alongside it and can finish 30-60 ms before it; the shared event then already
reads the later serial while the earlier one still runs (`faultlab order`: 5 of 5 later command buffers in three of
four trials). Completed handlers still arrive in commit order. The bridge took `event.signaledValue >= serial` as
"serial done": the indirect-argument scratch and TLAB pools reused a slot on it (the next command buffer's clamp
kernel and argument copies overwrite arguments a running draw still reads), retired buffers and heaps were freed on
it, and `wait_serial`'s early path (`VICTORY_METAL_COMPLETION_EARLY`, on by default) moved the completion word, and
with it the title's fence payments, to it. The bridge now defaults to `VICTORY_METAL_DONE_ORDER=5`, the setting already
used by the M1 Max launcher. A ring of per-serial events lets it confirm completion in order as soon as the GPU finishes.
If Metal cannot allocate the ring, the bridge uses the completed handlers in order (`=1`). The diagnostic modes
`=0` and `=2` retain the old shared-event behavior for comparison.

## Texture garbage: recycled heap slots (5 December)

Purple and green faces, a purple towel with the cell wall's cinderblock normal map on it, a green or vivid blue cell
door, a green table and blue streaks on bunks came and went between runs of one build (cell, 4K output, 1024x576
scene, `VICTORY_METAL_ZERO_UNMAPPED=1`). A Metal texture taken from a texture heap keeps every byte of the texture that
held the slot before (M1 Max readback, harness `agents/codex`: 262144 of 262144 bytes; an allocation of its own reads
zeros). With `VICTORY_METAL_STANDALONE_TEXTURES=3`, every texture gets its own allocation:

| Run (vmb57/vmb58, 90 s of gameplay, a capture every 5-6 s) | Allocation | Gameplay captures with garbage | fps (median of 5 s windows) |
|---|---|---|---|
| vb57-cell-audit | heap slots | 5 of 15 (purple cloths, green door, green table, blue bunk) | 11.39 |
| vb58-cell-cs (`VICTORY_METAL_COPY_SUBS=1`) | heap slots | 3 of 15 (blue door, green-lit cellmate, speckled box) | 11.11 |
| vb57-cell-sa3 | standalone | 0 of 15 | 12.04 |
| vb57-cell-sa3fix (+ audit fix) | standalone | 0 of 15 | 11.32 |
| vb58-cell-fix (+ audit fix, `COPY_SUBS`) | standalone | 0 of 15 | 10.86 |

No GPU errors or page faults in any of them, and loads took as long. Two related defects, now switches:

- `VICTORY_METAL_TEXTURE_AUDIT=<MiB>[,fix]` compares clean tracked textures with title memory on a worker. It found
  1-8 textures a run whose memory changed where the write watch did not see it (512x512 BC7/BC5, views 8 KiB apart),
  and `fix` uploads them again. It also logs fed textures that the GPU takes over.
- A copy into a texture fed from title memory made the whole texture GPU-only for good (44 a cell run: 256x256 BC3/BC1
  with all 9 levels copied, the coarse levels 5-6 of a 2048x2048 BC3, a 5808x5808 BC1). Later title writes to it were
  never uploaded, whether the memory was reused for a texture of the same shape or held finer levels streamed in after
  the copy. `VICTORY_METAL_COPY_SUBS=1` makes only the copied subresource the GPU's. It records that memory's hash, so a
  later title write there uploads again.

## Black surfaces for one frame while walking (9 December)

Walking, a wall panel, a window, a strip at the screen's edge or a body went black for exactly one frame, then sharp.
`VICTORY_METAL_FRAME_DUMP=<dir>[,<width>]` (bridge, off by default) writes every shown frame small while `<dir>/on`
exists, so such frames can be counted (harness `dumpscore.py`: an 8x8 block darker than 18 between two frames brighter
than 40). Three causes in how a title texture reaches the GPU, each a switch, off by default:

- **Levels asked for later** (`VICTORY_METAL_EAGER_MIPS=all`): a texture is uploaded down to the finest level a view
  has asked for; the title views it coarse first and moves the view finer as the camera nears, and that level's first
  upload went in behind work that already read the new view. `all` uploads every level the title has written at the
  first upload. Late first uploads 17-64 a frame -> 0, 4-8 MB a frame more, no fps cost.
- **Eviction** (`VICTORY_METAL_EVICT=off|<total MB>[,<min age frames>[,<unused MB>]]`; unset 3072,30,256): above
  3 GB of title textures (a walk keeps 6.9 GB live), or above 256 MB that no heap slot names, every texture no slot
  named for 30 frames (3 s here) was dropped and made again from the title's memory when it came back into view.
  `VICTORY_METAL_EVICT_STATS=1` logs evicted and re-made counts every 300 frames. The unused limit was fixed at 256 MB,
  so a larger total alone did little: at 12288,600 an 11-minute play still dropped 54,775 textures (14 GB) and made
  7,361 of them again. The third value sets it; given a total, it defaults to half the total.
- **Measured (9 Dec evening, harness texq: the player set, outdoor seed, walking 4 minutes, every frame dumped):**
  player set 8.9 fps with 54-75 flagged one-frame dark flashes (10 of 16 checked by eye were real: hotel facades black or navy;
  8,000-13,000 textures evicted and ~4,000 made again every 300 frames). `VIEW_HOLD=1` + `EAGER_MIPS=all` alone still
  showed real facade flashes. With `EVICT=12288,900,2048` as well: 9.2 fps, and 2 of 14, 0 of 10 and 1 of 16 checked
  flags were real in three runs (the rest: camera inside a bush, passing leaves, motion), ~800 made again every 300 frames, about 3 GB more wired memory. Keeping every
  texture (`EVICT=24576,1800`) filled memory (free 0, 48.7 GB wired, 7 GB compressed) and the CPU's uploads grew
  (detile 19 ms a frame): fps fell to 4-7.
- **Two ordering gaps and one stale view** (`VICTORY_METAL_VIEW_HOLD_ORDER=1|count`, needs `VIEW_HOLD=1`;
  `VICTORY_METAL_VIEW_RECHECK=1|count`; both off by default): a slot written while a texture's upload is taken but not
  queued was not held, a held slot could be copied ahead of its upload, and a cached texture viewed again after its
  write watch was dropped waited a frame for its upload. First run with both on (vtx-146on-1, 4 minutes): per 300
  frames ~270-690 slots written in the first gap, ~160-350 held entries ahead of their upload, ~1,500-2,100 re-viewed
  textures with the tracker dropped; none of the 20 flagged frames checked by eye was a black surface. That run spent
  much of its time inside a car, so it is not a like-for-like comparison with the walking runs.
- **Diagnostics** (off by default): `VICTORY_METAL_SLOW_FRAME_MS=250` logs GPU, upload, present and pipeline-wait time
  for each slow frame; `VICTORY_PIPELINE_WAIT_MS` shortens the 500 ms a draw may wait for a new pipeline. In
  vtx-146on-1 the gameplay hitches (700 ms, five frames within a dozen) were all pipeline waits.
- **Lighting switches under test** (off by default): `VICTORY_AMBIENT_SKYTINT`, `VICTORY_AMBIENT_DOMESTATS`,
  `VICTORY_AMBIENT_STILL=1`, `VICTORY_METAL_SHADOWS`.
- **Entries written before the upload** (`VICTORY_METAL_VIEW_HOLD=1`, `count` only counts): heap slots are mirrored at
  each submission, at once, while the GPU still runs earlier submissions that read the same slots, and a texture's
  upload goes in after them. With the hold, a slot's new entry that names a texture still to upload (never uploaded,
  or a finer level asked for) keeps the old entry while GPU work is queued, and the new one is copied in by the GPU
  right after the submission's uploads; later writes to that slot follow its copy. A world load held ~3,300 such
  entries in 300 frames.
- **Pages unmapped under a texture still in view** (`VICTORY_METAL_KEEP_UNMAPPED=1`, `count` only counts): with
  `VICTORY_METAL_ZERO_UNMAPPED=1` (the player set) a page of a tracked texture that held uploaded bytes and is now
  unmapped hashes as unmapped, differs from its recorded hash, and its rows were uploaded as zeros. Walking outdoors,
  hotel facades and a walkway went black or navy in 64 KiB blocks for one frame (frame dumps, 4 minutes: 56 and 75
  flagged, nearly all real), consistent with the title moving a texture while its old entry is still in use. With the
  switch such a page is left out of the re-upload and the texture keeps what it showed; when the page is mapped
  again its bytes are hashed against the kept hash as usual. Every mode logs, every 300 frames, the pages and textures
  met and the frames they were in, to match a frame dump's flashes. **Measured: not the cause.** `count` on the same 4-minute walk (vtx-kuc-1,
  54 flagged flashes) met 0 such pages in every 300-frame window; the flashes follow eviction (next).

## How far the title runs ahead of the GPU (`VICTORY_METAL_PRESENT_AHEAD`, 9 December)

At about 10 frames a second each frame the title has queued ahead of the GPU is another 100 ms between a button and
the screen. `VICTORY_METAL_PRESENT_AHEAD=count` (off by default) logs, every 300 presents, how many of the title's
earlier frames the GPU still had to finish when it presented the next one (`... earlier frames unfinished at the
present 0: a, 1: b, 2: c, 3+: d`). `=<n>` (0 to 3) also holds the present until at most `n` earlier frames are left
(at most 250 ms a present, counted when it times out), so the title starts its next frame later, nearer the GPU.
While the GPU is the bottleneck it stays busy, and the frame rate should not change; `n` = 0 is the shortest
delay that still lets the title prepare a frame while the GPU draws the one before.

## Compute without the converter's bounds checks, and guarded writes (5-6 December)

`VICTORY_METAL_NOBOUNDS_AB=2` binds a twin of every title compute pipeline that was converted without the converter's
bounds checks (compatibility flag 1 cleared). `VICTORY_METAL_NOBOUNDS_SKIP` keeps the checks on six programs that
Metal's shader validation caught reading or writing outside their views. Measured on vmb61 and vmb63 (4K output,
1024x576 scene, warm, median of 5 s windows):

| Scene | Bounds checks | NOBOUNDS (6 kept) | GPU ms |
|---|---|---|---|
| Cell, in-run A/B (vb61-cell-nbab, 6 pairs) | 9.28 | 11.28 (+16.5 %) | 107.3 -> 87.3 |
| Cell, whole runs | 9.0-12.5 (vmb61 player runs) | 12.72, 13.27, 13.61 | ~95 -> 73-79 |
| Beach-house save (vb63-beach-ctl / -nb2b, same power) | 8.27 | 9.05 (+9 %) | 120.6 -> 112.4 |

Pictures were right in every run. But one of three held runs on the beach save ended in a title crash: three title
sites read garbage pointers at once (memory corruption), during the save's streaming burst. A pipeline without
bounds checks that writes past its heap view writes into the title memory beside the view. That memory is wrapped
as a few large `MTLBuffer`s, so such a write is inside a valid allocation, and Metal's shader validation cannot flag
it.

`VICTORY_GUARD_STORES=1` (translator: `emit::clean::GUARD_STORES`, `lower::Mac::guard_stores`, also a
`VICTORY_SHADER_AB` token) makes raw and structured buffer stores, sub-dword stores and atomics through heap views
run only where `getDimensions` puts them inside the view (last byte or element below the size, without wrapping).
That is what the console does with a write past a view's records. Root descriptors have no size on the host, and
typed views are native texture buffers, so those are left alone. With the switch off, translations are byte for byte
the same. With it on, every translation is keyed again (a cold first run). The 5 s report counts the guarded writes.
The intent is NOBOUNDS's fast reads with writes that cannot corrupt title memory.

`VICTORY_METAL_NOBOUNDS_SKIP` matches each pipeline's DXIL by its FNV-1a hash, and the guard changes the DXIL of
all six listed programs (each writes through a heap view). With the guard on, the six-hash list matched nothing, so
the first vmb64 runs dispatched every compute program without the converter's bounds checks. They were still clean:
warm beach runs at 9.09 and 8.28 fps (GPU 109 and 115 ms) and a warm cell run at 11.54 fps (GPU 86 ms), with no GPU
errors and no title exceptions. The list now also takes the title's shader hashes, as `VICTORY_METAL_PIPE_NAMES=1`
logs them, and those stay the same when a translation switch changes the DXIL. The Rust side matches them and passes
bit 32 of the compute call's `kind`, and the bridge then makes no twin. A list of FNVs alone works as before. The six
programs by title hash: `0c028454b58543f0`, `17af15c4015cb4b6`, `89d08e561897d4e5`, `55679a0547649d0b`,
`970c4fbb3b017c0e`, `02384a60fda6f2d0`.

What the guard costs, measured within one run (vb64-beach-gsab: `VICTORY_SHADER_AB=-GUARD_STORES`,
`VICTORY_AB=none:10`, both sides with NOBOUNDS and the six programs checked): 8.07 fps with the guard, 8.24 without
(median of 5 and 6 ten-second phases), +2.3 % paired, range -5.0 to +17.7 %. That is about 2 % at most, against
+9 to +16 % for NOBOUNDS. Separate runs that night fell from 9.1 to 8.2 fps on the beach as the battery sat at 7-11 %
on a 70 W charger, with no thermal warning, so only in-run comparisons count there.

## Native f16 with concurrent compute

With `VICTORY_METAL_SERIAL_COMPUTE=0` the facial blendshape network (the MatMul family) runs beside other work and
is no longer on the frame's critical path. `VICTORY_NATIVE_F16=1 VICTORY_F16_LEAN=1` on top measured 10.37 and 10.32
fps (10.76 and 10.79 over all frames) against 9.97 to 10.68 (10.44 to 11.17) without: no gain.

## The stand-in light: depth and shine (8 December, night)

Without a built BVH the title's rays find nothing, so on Metal `VICTORY_AMBIENT=estimate` replaces the screen probes'
indirect light with an estimate gathered from the surfaces on screen (`ambient_estimate.rs`, the bridge's `ambient_*`
kernels). Two things made it look unnatural in every scene: nothing got darker under cars, porches or furniture, or in
a room's corners (the only shade reached 0.6 m), and the reflection hold kept every reflection under half the light
around it and, with `VICTORY_AMBIENT_HOLD_CHROMA=3`, took its colour, so car paint, glass and water looked matte.
Two bridge switches, both off by default, address them:

| Switch | What it does |
|---|---|
| `VICTORY_AMBIENT_WIDE=<gain>[,<radius m>,<cover>]` | A second, wider shade in the raise (16 depth samples, more of them near the texel, out to `<radius>`, 2 m when left out), raised to the power `<gain>` (1), on the estimate, the floor and (by its square root) the sky term. `<cover>` (0.5; needs `VICTORY_AMBIENT_SKYVIS`): outdoors, a face that sees no sky (a porch's floor and back wall, the ground under a roof) keeps that much less of the estimate (half of it on a wall), which gathers the whole picture's light, sunlit street included. |
| `VICTORY_AMBIENT_SHINE=<gain>[,<top>]` | Needs `VICTORY_AMBIENT_SKYVIS`. Outdoors (its sky share), where a reflecting surface sees the sky (the same horizon search, from the depth the raise read last, which the bridge binds to the hold) and by its facing (1 up, 0.5 a wall), the reflection keeps `<gain>` of the title's own value, colour included, up to `<top>` (2) times the sky dome's mean, instead of the hold's cap. Indoors and under cover the hold is as before. |

`VICTORY_METAL_AB=<s>:light` turns only these two each phase (the bridge builds the stand-in's kernels with and
without them; with `VICTORY_AMBIENT_AIR=<multiple>` set, the off phases also skip the air's bound, the cap on the
veil the sky-lit probes put on a room's air), so a still camera gives pictures of the same scene with and without; each `ab phase` line now ends
with the phase's end on the wall clock (`ends <epoch s>`), to match screen captures to phases by their file times.

### Flicker

Captures three a second (the harness's `flashscan.sh`, scored per kind) showed four kinds: the whole picture drifting
for seconds after a camera cut or a look up or down; patches whose light jumped for a frame; bright specks; and frames
in which everything in shade went black (outdoors, the frame after a cut) or a face did (indoors). Two of the
stand-in's own causes:

- `ambient_keep` read 25 fixed points of each of its 64x36 cells, so a lamp, a glint or a sunlit edge was caught or
  missed as the camera moved, and the light gathered from that cell jumped; nothing smoothed it over time.
- The outdoors share (`VICTORY_AMBIENT_SKYVIS`) followed the sky's part of the picture with a 4 s fall, so looking
  down a street took the sky's light out of the shade within seconds and looking up brought it back.

| Switch | What it does |
|---|---|
| `VICTORY_AMBIENT_STEADY=<trail ms>[,<sky rise s>,<sky fall s>]` | Each cell is the mean of its whole area (at most 16x16 reads) and follows it with a time constant of `<trail ms>` (300); the outdoors share rises by `<sky rise s>` (1) and falls by `<sky fall s>` (20; 1 and 4 before). A cell with no light at all in a frame keeps what it had: the frame after a camera cut the title's radiance image can still be empty, and the light then fell to the floor's for that frame (everything in shade black). Off by default. |
| `VICTORY_AMBIENT_TRACE=1` | Diagnostics, off by default: counts the stand-in's passes between presents and logs each present without exactly one keeping and one raise, or whose raise had no depth, with the wall-clock time (`AMBIENT_TRACE present ...`), to set beside captures of black frames, and every 300 presents how many had each count. Counts from the first present with a keeping. In gameplay every present has one of each (vbhd-on-1: 300 of 300). With it the GPU also counts, in `ambient_keep`, the keepings whose radiance image was empty (64 probes over the whole image, all zero) and the cells that came up with no light; each present with an empty image or over half the cells empty is logged (`AMBIENT_TRACE empty: ...`), and the 300-present line carries the totals. |
| `VICTORY_AMBIENT_CUTHOLD=1` | Off by default (9 Dec). When the radiance image is empty (all 64 probes zero: the frame after a cut, by the black-shade theory) every cell keeps the last frame's light, so the shade does not fall to the floor's light for that frame. Only a whole empty image holds: a cell empty on its own (sky) still comes up empty. Checked on the GPU with a synthetic image (lit, empty, half empty); not yet in a game run. |

The STEADY A/B (three 90 s driving runs each way, captures three a second): no black-shade frame in either arm (the event is rare: about one in six runs), and with STEADY more dark pixels (7.2 % against 4.3 %, all six series) at the same frame rate, so it stays off. In gameplay every present had exactly one keeping and one raise (TRACE); the presents with none were a loading screen.

## The WinMac merge (10 December)

The native Metal work of [sahib453/WinMac](https://github.com/sahib453/WinMac) (GPL-3.0-or-later) is merged in
(see NOTICE). WinMac's own build, on its defaults on this Mac (Series S, MetalFX temporal 720p to 1080p), measured
7.8 fps with the GPU busy 133 ms a frame; its 30+ fps figures include frame generation.

Outdoors with a still camera (Series X, 1280x720 scene, 3840x2160 output, warm caches, back-to-back runs):

| Build | fps | GPU a frame |
|---|---|---|
| Before the merge | 10.85 | 91.4 ms |
| Merged, as first built | 9.58 | 103.9 ms |
| Merged, ambient stand-in on fast math again | 10.84 | 91.2 ms |
| Merged, fast math and the WinMac feature bundle | 9.75 | 101.8 ms |
| Merged, fast math and conservative depth-pyramid sampling alone | 10.18 | 94.0 ms |

The merge compiled the seven kernels of the ambient stand-in with exact math, so that their NaN checks survive.
That was the whole 13 ms: all 1,300 compute programs of the title convert to the same DXIL and AIR in both builds.
The checks now read the bits, which fast math keeps (`VICTORY_AMBIENT_SAFE_MATH=1`: exact math). Per-program times
from `VICTORY_METAL_GPU_TIMES=2` are not comparable between the two builds: the merged bridge gives each indirect
dispatch's program an encoder of its own.

The second pre-merge reference changed camera position during scoring, so the table uses the first
still-camera reference. All three fast-math runs had zero GPU errors, page faults and dropped texture copies.
Conservative depth-pyramid sampling showed no clear reduction in brief pop-in during these runs. The
solo switch and the bundle remain experimental.

On the merged build, Series S at 1280x720 render and 1920x1080 output measured 11.33 fps with the
title's upscaler and 11.68 fps with MetalFX temporal. Neither run reported GPU errors. Traffic differed
between the runs, including a vehicle that shaded much of the frame during the first one.

A separate regression test writes an indirect compute record with a bridge UAV clear. The original
merge ran 12 of the expected 13 threadgroups. The patched bridge runs all 13 in both direct modes.

The following tests alternate settings inside one run at 1280x720 on Series X. Each enabled phase
is compared with its neighbouring disabled phases.

| Setting | Median fps change | Range | Observation |
|---|---:|---:|---|
| `VICTORY_AMBIENT_REUSE=1`, with the same math mode on both sides | +0.88% | +0.76% to +2.02% | Camera position changed during the run. |
| Shared page-table lookups in `CS_IrradianceCache_ShadowTrace_WithFar` | +0.15% | -0.80% to +0.35% | Both shader variants ran throughout their respective phases. |
| `VICTORY_METAL_MESH_MERGE_DEPTH_SORT=1` | +1.32% | +0.66% to +1.93% | About 400 fewer depth draws per frame in the still view. |
| `VICTORY_METAL_REUSE_RENDER_ARGS=1`, repeat run | -0.02% | -0.34% to +0.56% | About 7,000 bindings reused per five seconds during enabled phases. The speedup in the first run did not repeat. |

## Benchmark (harness, not in this repository)

A run is scored from gameplay, not from its start: the cell save opens with an 80-second letterboxed cutscene that
draws the world. `VICTORY_KEYS=world-10:Enter,world+30:W:3,...` presses Enter only until the world comes up (10
frames in a row over 300 draws, logged as `VICTORY_KEYS world:`) and times the walk from there;
`VICTORY_FRAME_TIMES=1` adds every frame's time to the frame line for p95/p99. Run-to-run noise in the cell is about
one frame a second (people walk about); flipping a switch within one run did not cancel it.

## Fixed: the scene depth copy

The title copies its scene depth (R32G8X24 into R32, Depth32Float_Stencil8 into Depth32Float) every frame. The GPU
copy path refused copies between differing depth formats and dropped it (37,888 times in 70 minutes of play). It now
goes through a buffer (the depth read out with `DepthFromDepthStencil`): no copy is dropped in the cell.

## Interface size

At a 1280x720 output the button prompts, subtitles, money counters and minimap are laid out for 3840x2160 and drawn
about three times too large from the top left corner (`crates/victory-loader/src/resolution.rs`, "Interface size").
`VICTORY_UI_SIZE=1280x720` writes the title's largest display mode; it applies on the M1 Max
(`resolution: patched site=0x615c100 ... 1280x720`) but leaves the money counter the size it is without it (a mission
save, 2 December): it does not size the HUD. A render scale down to 0.2 (the title's own floor) is now accepted, so a
3840x2160 output can render 1024x576 (`VICTORY_RENDER_SCALE=0.2667`). The known-working alternative is a 3840x2160 output with a lower render scale (about 15 % slower on an M5).

## Comparing translation switches within a run (`VICTORY_SHADER_AB`)

Separate runs of one setting differ by up to 13 % in the cell, and `VICTORY_AB` refuses switches that change shader
translation. With `VICTORY_SHADER_AB=<changes>` (`crates/victory-gpu/src/shader_ab.rs`) every pipeline gets a twin
translated with those changes, and `VICTORY_AB=none:10` flips which one the lists record with every 10 s. `<changes>`
names switches such as `LEGACY_FCMP`, `-LOOSE_MINMAX`, `GLOBAL_RUNS` or `LEAN` (the seven translator switches of the lean set).
`crate::ab` was armed by the host's draw count, which the Metal route never moves, so `VICTORY_AB` had not flipped
there before; it is now armed by title draws.

Still camera, cell, M1 Max. The first runs (vmb37, vmb38) were void: the Metal route's list reset never took the
`VICTORY_AB` side, so every list recorded on side A and the twins never drew. From vmb40 the reset takes it, and
`VICTORY_SHADER_AB: pipeline lookups by side (5 s)` shows which side draws.

| Run | Side B against side A | Pairs | Result |
|---|---|---|---|
| `-LOOSE_MINMAX` (B: exact minimum and maximum; positive control) | median -5.93 % (-6.62..-5.65) | 9 | `VICTORY_LOOSE_MINMAX=1` is worth about 6 % |

Twins make every pipeline twice, so the first minute after the world is slower with the switch on.

## Notes for comparisons

- The output size sets the render size: at 1280x720 the title renders 853x480 (its own 2/3); `VICTORY_RENDER_SCALE=0.8`
  renders 1024x576. Compare builds at the same render size.
- Ray tracing is off in practice: the BVH builder is held back on this GPU (its 64-lane programs would run as 32-lane
  halves), and `VICTORY_RAY_SKIP` leaves out the passes that would trace against nothing.
- `VICTORY_F16_HOST=1` is not exact on the M1 either: the f32-to-f16 conversion rounds toward zero there (93,186 of
  190,480 rounding boundaries one step toward zero, through D3DMetal and through a native Metal route alike). The
  binary16 ALU itself is exact (fused multiply-add, product and sum: 0 of 1M operand triples wrong), which is what
  `VICTORY_NATIVE_F16=1` uses.
- The first start after a build or a flag change converts every pipeline: about 2 fps for several minutes. Start it
  once and close it before measuring.

## Frame-rate sweep, 10 December 2026 (M1 Max, 24 GPU cores, 720p, still camera, about 10.7 fps)

Judge only in-run A/B (`VICTORY_AB` or `VICTORY_METAL_AB`): identical settings differed by up to 15 % between runs,
largely because the game spawns different traffic.

- `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=1` (after WinMac): +2.0 %, no GPU errors; walking and 10-minute runs show the
  same one-frame dark rate as without it. In the player set. `VICTORY_METAL_AB=<s>:dic` flips it in-run.
- `VICTORY_METAL_PASS_SKIP=shadows/2`: +6.0 % with a still camera, but while walking the whole side of the car goes
  black for single frames. Rejected.
- Output size 1440p or 1080p instead of 4K: no gain.
- `VICTORY_RAY_SKIP` `irradiance` +1.4 %, `finalgather` +0.9 % (the car loses bounce light). `raybins,probes,primary`
  without those two: 1.5 fps (stale counts). All together +9 %, but a black screen when set from boot. None adopted.
- `VICTORY_AMBIENT_REUSE=2`: no gain.
- In play the GPU is at 1296 MHz and active the whole time at about 12 W and 46 GB/s: not clock, power or bandwidth
  limited. Per frame about 44 ms compute, 28 ms render and 15 ms mesh stage (which the encoder-gap statistics show as
  a gap before each mesh pass).
- One-frame headlight dropouts at dusk happen with or without the switches above. Open.

Correction to commit 525be130's message: minimum-gather sampling is not unused. `VICTORY_CONSERVATIVE_HIZ=1` turns it
on, for the one program that builds the first level of the occlusion depth pyramid.
