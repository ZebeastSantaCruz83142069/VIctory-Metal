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

## Native f16 with concurrent compute

With `VICTORY_METAL_SERIAL_COMPUTE=0` the facial blendshape network (the MatMul family) runs beside other work and
is no longer on the frame's critical path. `VICTORY_NATIVE_F16=1 VICTORY_F16_LEAN=1` on top measured 10.37 and 10.32
fps (10.76 and 10.79 over all frames) against 9.97 to 10.68 (10.44 to 11.17) without: no gain.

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
