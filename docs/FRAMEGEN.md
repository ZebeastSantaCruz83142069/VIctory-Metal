# Frame generation in the Metal bridge

Frame generation shows extra frames made on the GPU from the last two frames the title presented: between them
(interpolation) or after the newer one (extrapolation). It works on the display side only. The title continues rendering and reading input at its own rate. Generating extra images consumes GPU time. The
display implementation lives in the Metal bridge (`tools/macos/metal-bridge.sh` and `tools/macos/framegen/`). `VICTORY_METAL_FRAMEGEN` defaults to off. ABI 15 adds optional PE-side snapshots for motion diagnostics. The translator and cache keys are unchanged.

Status on 3 December 2026: implemented on branch `framegen`. The CPU schedule passes the native and Rosetta tests, including the menu transition and sustained low-rate fallback. GPU and gameplay measurements belong in the Measured section below.

## Design

For each real frame, at the bridge's `present()` of the title's frame:

1. **History copy.** On the GPU, the game plane the title presents (its 1280x720 output, gamma-encoded SDR) is copied
   into a ring of tracked RGBA16Float textures. The copy comes after the title's work on the plane (the present's fence)
   and before the title overwrites the plane with the next frame (the bridge's resources are untracked). The two
   newest copies are the pair, `prev` and `curr`. The core copies the current HUD overlay separately for display over each member of the group.
2. **Flow** (FGFlow). Block-matching optical flow runs between `prev` and `curr` at half resolution (a 640x360 field;
   `FLOW_SCALE=4` gives 320x180). It works coarse to fine over a pyramid, searching `SEARCH` pixels at the coarsest
   level. The output is a forward field (prev to curr), a backward field (curr to prev), both in full-resolution
   pixels, and a confidence field that is low where a match failed (occlusion, disocclusion, flat areas). Each
   frame's pyramid is kept for the next pair. The optional TAA motion path uses the title's per-pixel velocity
   to build the same fields.
3. **Scene cuts** (FGSynth, on the GPU). For each pair, the mean luma change between `prev` and `curr` is computed.
   A cut requires both mean change above `CUT` (0.15) and a change in the regional luminance histograms. The GPU decides this with no CPU wait and writes the result to a small
   stats buffer that is read after the command buffer completes. On a cut, each generated frame is a copy of the
   nearer real frame (`curr` when extrapolating), so the screen repeats a frame rather than morphing between two
   shots.
4. **Synthesis** (FGSynth). For each generated frame at time t (0 = `prev`, 1 = `curr`, t > 1 extrapolates), `prev`
   is warped forward by t and `curr` backward by 1 - t, and the two are blended by confidence into an RGBA16Float
   frame. Pixels that are equal in both frames come out unchanged: static scenery, letterbox bars, and anything drawn
   into the plane that does not move.
5. **Pacing** (FGPace). FGPace decides when each frame is shown, from the smoothed game frame interval and the
   display's refresh. Interpolation shows t = 1/n ... (n-1)/n and then the real frame. Extrapolation shows the real
   frame and then t = 1 + 1/n ... Every shown frame gets its own present pass and drawable, scheduled with
   `presentDrawable:atTime:`. A frame is shown alone (counted as skipped) when it is the first frame, when it follows
   a hitch (no frame for over about 250 ms), or when its generated frames could not be shown in time. Two seconds below 6.5 fps suspend generation. Two seconds above 7 fps restore it.
6. **Present** (core). Every shown frame, generated or real, goes through the bridge's present pass. That pass scales
   the frame to the drawable and composites the title's HUD overlay plane over it unwarped, so the HUD changes at game
   rate.

`VICTORY_METAL_FRAMEGEN_BACKEND=metalfx` uses MetalFX's frame interpolator (macOS 26), fed with FGFlow's motion. MetalFX
may make only t = 0.5; FGSynth makes the other times. A probe on this M1 Max made an interpolator with 1024x576 motion
and depth and 1280x720 colour. On an idle GPU it took 2.0-2.3 ms per interpolated frame, the same under Rosetta.

| Part | File | What it does |
|---|---|---|
| Declarations | `tools/macos/framegen/fg-api.sh` | `FGSettings` (the switches), the parts' interfaces, the `victory_metal: framegen:` log prefix |
| FGPace | `fg-pace.sh` | show times (plain C, no Metal) |
| FGFlow | `fg-flow.sh` | flow fields and confidence |
| FGGameMotion | `fg-mv.sh` | Flow fields from the title's motion vectors |
| FGSynth | `fg-synth.sh` | scene-cut test and generated frames |
| FGQuality | `fg-qa.sh` | Compares held-out real frames with predictions, saves the highest-error samples for private review |
| FGMetalFX | `fg-metalfx.sh` | MetalFX frame interpolation, when the device supports it |
| Core | `fg-core.sh` | the present hook: history ring, ordering on the queue, presents, the stats line |
| Emission | `emit.sh`, `fg-lib.sh` | print the parts into the bridge's single translation unit (`emit.sh head` before the bridge's source, `emit.sh tail` after it); each part's Metal Shading Language sits in a heredoc and is compiled at run time |
| Offline test | `tools/metal/framegen-test/` | compiles `emit.sh head` with its own `main`, and runs the parts on images outside the game |

## Switches

| Switch | Default | Values | What it does |
|---|---|---|---|
| `VICTORY_METAL_FRAMEGEN` | 0 (off) | 2, 3, 4, auto | Ceiling on frames shown per game frame. The auto scheduler uses up to four frames on the requested display cadence. 0 and 1 mean off; larger values are clamped to 4 |
| `VICTORY_METAL_FRAMEGEN_TARGET` | 30 | 30, 40 | Requested display rate for auto mode, rounded to a whole number of refreshes |
| `VICTORY_METAL_FRAMEGEN_LEAD_TICKS` | 1 | 1–4 | Refreshes of advance for the display worker to submit a drawable. Multi-item groups keep their spacing. The experiment requests the actual target with Metal and measures it against hardware timestamps. |
| `VICTORY_METAL_FRAMEGEN_QUALITY` | 0 | 0, 1 | Sample fractional motion with bilinear filtering (0) or bounded Catmull–Rom filtering (1). Both paths preserve static pixels |
| `VICTORY_METAL_FRAMEGEN_MEASURE_OFF` | 0 | 0, 1 | Enable display timestamps and real-frame latency measurement on the ordinary present path |
| `VICTORY_METAL_FRAMEGEN_QA` | 0 | 0, 1 | Diagnostic comparison of an interpolated midpoint with a held-out real game frame |
| `VICTORY_METAL_FRAMEGEN_MODE` | `interp` | `interp`, `extrap` | Interpolation (between the last two real frames; adds latency) or extrapolation (after the newest; no look-ahead) |
| `VICTORY_METAL_FRAMEGEN_BACKEND` | ours | `metalfx` | MetalFX frame interpolation where the device supports it, FGSynth otherwise |
| `VICTORY_METAL_FRAMEGEN_FLOW_SCALE` | 2 | 2, 4 | The flow field's stride in pixels (2 is half resolution; 3 and above mean 4) |
| `VICTORY_METAL_FRAMEGEN_SEARCH` | 4 | 1..8 | Search radius at the coarsest pyramid level, in that level's pixels |
| `VICTORY_METAL_FRAMEGEN_CUT` | 0.15 | (0, 1] | Minimum mean luma change for a cut, combined with regional histogram changes. Invalid values fall back to 0.15 |
| `VICTORY_METAL_FRAMEGEN_DEBUG` | 0 | 1, 2, 3 | 1: the stats line every 5 s. 2: also shows the flow as colour in generated frames. 3: also shows generated frames only (each real frame replaced by t = 0.5), for picture review; not for play, not for fps |

The bridge reads the switches once from the environment, the first time it needs them. Change them between runs, not
within one: `VICTORY_METAL_AB` cannot flip them. When frame generation is on, the bridge logs one line naming the
settings, for example `victory_metal: framegen: on: x2 interpolation, backend ours, flow stride 2, search 4, cut 0.150,
debug 1`. The player's launcher (harness, not in this repository) takes switches on its command line
(`play-vmetal.sh VICTORY_METAL_FRAMEGEN=2`) and from its play build's `switches` file. A value on the command line
overrides the file, so `VICTORY_METAL_FRAMEGEN=0` turns it off for one start.

The MetalFX midpoint accepts `VICTORY_METAL_FRAMEGEN_MFX_DEPTH=flat|motion` (default `flat`) and `VICTORY_METAL_FRAMEGEN_MFX_KEEP=0|1|2` (default `1`). The depth mode derives approximate foreground depth from relative motion. Keep mode 1 restores matching static pixels near the interpolator’s result, mode 2 always restores them, and mode 0 uses the interpolator’s result.

### Game motion (ABI 15)

`VICTORY_METAL_FRAMEGEN_GAMEMV=taa VICTORY_METAL_FRAMEGEN_MV=texels` uses the known TAA2 resolve shaders'
RG16Float velocity input. The vectors point from the current frame to the previous frame in velocity-texture pixels.
The bridge uses them from the first valid pair and shows a genuine frame when the input is missing or ambiguous.
Use a matched executable and bridge. `VICTORY_METAL_FRAMEGEN_MV=1` retains automatic calibration and its block-matching fallback.

`VICTORY_METAL_FRAMEGEN_GAMEMV=diag` enables texture snapshots following the title’s combine-velocity dispatch. The PE records the bound descriptor heap and resolves the submitted texture view. A missing or ambiguous input produces a zero handle. The native bridge reads a 3×3 grid on three successive frame IDs every 120 frames and records the Metal format, dimensions, decoded values and raw bits. The callback reads its private buffer after GPU completion. These values have no assigned motion convention until a still view and a known pan establish their units, sign and jitter. This diagnostic needs a matching PE executable and bridge.

## The stats line

With `VICTORY_METAL_FRAMEGEN_DEBUG=1` or higher, the bridge prints this line every 5 s (stderr, no timestamp):

```
victory_metal: framegen: 5s: game %.2f fps, shown %.2f fps, generated %u, cuts %u, skipped %u, fg gpu %.2f ms/game frame, late %u
```

| Field | Meaning |
|---|---|
| `game` | Real frames a second (the title's presents) |
| `shown` | Frames presented a second, real and generated |
| `generated` | Generated frames made in the 5 s |
| `cuts` | Pairs taken as scene cuts; their generated frames repeat a real frame |
| `skipped` | Real images displayed without an accompanying generated image |
| `fg gpu` | Sum of generation and display command-buffer GPU durations per real frame |
| `late` | Successful displays more than one refresh past target |

The first candidate, vmfg1, logs a separate `display gaps` line. The next candidate extends the same 5-second stats line with hardware display intervals (p50, p95, p99, max), intervals above 50 ms, drops, and the real frame’s time from bridge entry to display. A zero presentation timestamp counts as a dropped drawable. The steady counts exclude intervals adjoining a detected cut or an entry gap above 250 ms. The hexadecimal steady bucket mask represents interval lengths in refresh ticks 0 through 63. Longer intervals have a separate count. Rejected pairs, real-frame repeats confirmed on screen, and real submissions never displayed have separate counters. The scorer can combine counts and the bucket mask across windows. Its window-median percentiles describe a typical window.

With `VICTORY_METAL_FRAMEGEN_QA=1`, a separate estimator predicts every Nth genuine frame from its neighbors. `VICTORY_METAL_FRAMEGEN_QA_EVERY` defaults to 60. Logs report RGB PSNR, luma SSIM, and worst tile errors. `VICTORY_METAL_FRAMEGEN_QA_DIR` selects the private parent directory for up to eleven sets of four images. The offline tool accepts the corresponding independent inputs with `--triplet prev.png real.png next.png`. A two-gap prediction is a stress test for the motion estimator. Actual generated-frame captures and a playtest remain necessary.

## Costs (budget, not measured)

The game is GPU-bound: about 92 ms of GPU per frame in the cell, and about 140 ms in the user's 70-minute session. Any
GPU time frame generation takes comes out of the game's, so game fps drops slightly while shown fps rises. The budget
is about 1.5 ms of flow per real frame plus about 1 ms per generated frame, plus a small amount for one 1280x720 copy
and one more present pass per shown frame. The MetalFX backend costs more per frame: 2.0-2.3 ms per interpolated
frame, on top of the flow.

The table below is arithmetic from that budget, not a measurement:

| Setting | Frame generation's GPU per game frame | Game fps (cell, 92 ms) | Shown fps | Game fps (140 ms) | Shown fps |
|---|---|---|---|---|---|
| off | 0 | 10.9 | 10.9 | 7.1 | 7.1 |
| x2 | ~2.5 ms | ~10.6 (-3 %) | ~21 | ~7.0 | ~14 |
| x3 | ~3.5 ms | ~10.5 (-4 %) | ~31 | ~7.0 | ~21 |
| x4 | ~4.5 ms | ~10.4 (-5 %) | ~41 | ~6.9 | ~28 |

The gameplay acceptance criteria are at least 30 evenly paced shown fps and a game-rate p10 of at least 10 fps in every scene. The game-rate goal is a median of 15 fps.

Frame generation can also cost CPU time on the title's side. The PE side keeps at most one present in flight
(`crates/victory-gpu/src/metal/queue.rs`; every 30th present runs on the title's thread). Any time the bridge's
present spends waiting, for a drawable or for a show time, therefore holds the title up. That wait appears in the
frame line's `present_ms` and costs game fps beyond the GPU budget.

## Limits

- **Latency.** Interpolation can show an in-between frame only once the newer real frame exists. Every real frame
  therefore reaches the screen at least (n-1)/n of a game frame later, plus the time it takes to generate the first
  frame:

  | Multiplier | Added delay | At 10 fps | At 7 fps |
  |---|---|---|---|
  | x2 | half a game frame | about 50 ms | about 70 ms |
  | x3 | two thirds of a game frame | about 67 ms | about 95 ms |
  | x4 | three quarters of a game frame | about 75 ms | about 107 ms |

  This delay adds to the frame time itself. Input is read no more often, so aiming and driving feel the same or
  worse, never better. Extrapolation avoids the interpolation look-ahead. Its actual entry-to-display delay includes generation and presentation work.
- **The base is far too low.** Commercial frame generation is tuned for a base of about 40-60 fps. At 7-11 fps, real
  frames are 90-140 ms apart, so each generated frame bridges four to eight times as much motion and time. Each
  error also stays on screen longer: about 50 ms per generated frame at x2 and 10 fps.
- **Fast-moving edges.** A camera turn can move the picture by 100 pixels or more between two real frames at 10 fps.
  The flow's reach is limited (`SEARCH`, at the coarsest level), so it misses large motion, and those areas ghost
  (blend) or tear. Expect it at character silhouettes against bright windows, in hair, and on the cell's chain-link
  fence, whose fine repeating pattern invites false matches. Expect it also in particles, transparencies, reflections,
  shadows that move differently from the surface under them, and depth-of-field blur.
- **Disocclusions.** Background that a moving character uncovers exists in only one of the two frames. Interpolation
  has to guess which frame to take it from, and extrapolation has no data for it at all. The result is smears at the
  trailing edges of moving things.
- **Text and HUD.** The HUD overlay plane is composited unwarped over every shown frame. Text or markers drawn into the
  game plane itself (in-world signs and screens, world-space markers) warp and double like everything else when they
  move.
- **Lighting changes.** Flashes, flicker and auto-exposure steps change brightness in ways the flow cannot explain.
  They ghost, or count as a cut.
- **Scene cuts show a repeated frame.** This is by design: a morph between two shots looks worse. Cutscenes cut
  often. A cut between two shots of similar brightness can stay under `CUT` and morph for one frame, and a fast pan
  can go over `CUT` and repeat a frame.
- **Extrapolation** predicts motion from two frames. It overshoots at stops and turns, and it has nothing to show for
  what gets uncovered. It trades latency for more artifacts.
- **Uneven frame times.** Game frames on the walking route vary: p95 is about 45 % above the median. Generated frames
  are timed from the smoothed interval, so a slow frame keeps the last shown frame on screen longer, and a fast one
  makes generated frames late. After a hitch, a frame is shown alone.

## Measuring it honestly

Frame generation produces two numbers, and only one of them is speed.

- **Game fps** is the frames the title renders each second, and it is the rate used to judge game simulation and rendering performance.
  It comes from the PE side's `metal frame summary` lines (`Metal::present`, `crates/victory-gpu/src/metal/mod.rs`),
  which count one frame per title present. Generated presents happen inside the bridge and never reach those lines.
  The harness score is built from them: its `all (5 s windows)` median, `frames:` line and p95/p99. So with frame
  generation on, the score stays game fps. Only game fps goes in tables of results (`docs/M1-MAX.md`).
- **Shown fps** is the frames the display receives each second, real and generated. It appears only in the bridge's
  stats line. The harness scorer summarizes it in one extra line per run, `<label> framegen: shown median X fps (game
  median Y), ...`. Quote shown fps only next to game fps and the multiplier, for example "shown N fps at x2 from M game
  fps". Report the measured display cadence alongside the measured game rate.

A run with frame generation on is never reported as an fps gain. Its game fps is a cost measurement, and its shown fps
is a display rate. Runs with `DEBUG=3` are diagnostic: never quote their fps.

**Cost.** Compare game fps with a frame-generation-off run of the same build, on the same scene and route, with warm
caches. Separate runs of one setting differ by up to 13 % in the cell, and the budgeted cost (3-5 %) lies inside that
noise, so one off/on pair cannot show it. The direct measure is `fg gpu` (ms per game frame) in the stats line.
Two cross-checks:

- The frame line's GPU ms sums the title's command buffers only (the bridge's `gpu_word`; the present pass is not in
  it). With frame generation on, it should stay about where it was, while frame ms rises by about `fg gpu`.
- `present_ms` should not grow. If it does, the present is waiting and holds the title up.

To pull `present_ms` from a log:

```sh
sed 's/\x1b\[[0-9;]*m//g' LOG | grep -a 'metal frame summary' | grep -o 'present_ms=[0-9.]*'
```

**Validity.** The usual rules apply: warm caches, captures `world` and `MOVED`, and 0 GPU errors since the world.
A frame generation run also needs three more things:

- the `framegen: on:` line names the intended settings;
- the stats lines are there (`DEBUG` of 1 or more);
- the stats line's game median agrees with the score's `all` median within a few per cent. Its windows are timed
  in the bridge, not on the PE side, so they do not match exactly. A larger gap means the generator counts frames
  wrongly.

**Pictures.** A window capture shows whatever is on screen; at x2, about half of all captures are generated frames.
For review, use `DEBUG=3`, where every shown frame is generated at t = 0.5. Compare those captures with a
frame-generation-off run of the same build at the same route offsets. The base build has artifacts of its own that
frame generation did not cause:

- a horizontal dark bar "ladder" along character silhouettes against bright windows, in every build;
- occasional flat-coloured faces on the first cutscene frame.

**The FPS pill.** With frame generation active, the top-left FPS pill displays game/shown fps. It samples game presents and successful drawable callbacks. The scorer masks this area in captures. `VICTORY_METAL_FPS_OVERLAY=0` hides the pill.

**What to report** for each run:

- the tag, settings and multiplier;
- game fps (median of 5 s windows) next to the matching off run;
- shown fps, labelled as such;
- `fg gpu`, plus `skipped`, `late` and `cuts`;
- `present_ms`;
- GPU errors;
- the capture verdicts, and the picture review of the `DEBUG=3` frames.

## First session (vmfg1)

The first session uses a bridge-only build: the bridge from branch `framegen`, with `victory.exe` copied from vmb40,
so the shader caches stay warm. It runs with the launcher's settings (Series X, `VICTORY_METAL_MSC_COMPAT=0x697`,
`VICTORY_RENDER_SCALE=0.8`, `VICTORY_METAL_SERIAL_COMPUTE=0`, `VICTORY_METAL_RETIRE_SCRATCH=1`,
`VICTORY_METAL_ARCHIVE=0`, `VICTORY_METAL_INDIRECT_BARRIER=1`, `VICTORY_LOOSE_MINMAX=1`). Each game uses the cell save
and the walking route, scored over 150 s of gameplay, with a capture every 10 s (every 5 s for `DEBUG=3`). The exact
queue lines are in the harness, `agents/framegen/queue-lines.txt`.

| # | Run | What it answers |
|---|---|---|
| 1 | build vmfg1 | the bridge compiles with the parts in it |
| 2 | GPU tests `metal::` | the bridge still passes; these tests never present, so they do not run frame generation |
| 3 | `framegen-test` on one 1280x720 frame of the cell | the parts run natively, and how long they take, before a game uses them |
| 4 | `vfg1-off-a` | frame generation off: does the build change nothing against vmb40? Gives the game fps and captures to compare against |
| 5 | `vfg1-i2` | x2 interpolation: game fps against run 4, shown fps, `fg gpu`, `skipped`, `late` |
| 6 | `vfg1-i3` | x3 interpolation |
| 7 | `vfg1-e2` | x2 extrapolation |
| 8 | `vfg1-g2` | `DEBUG=3`: generated frames only, for picture review (no fps) |
| 9 | `vfg1-m2` | x2 interpolation with the MetalFX midpoint |
| 10 | `vfg1-off-b` | off again, closing the bracket: if runs 4 and 10 differ by more than the cost, separate runs cannot show the cost |

## Measured

The queue supplies real-game results for this table. The synthetic tool reports image metrics and GPU stage times separately.

| Run | Game fps (median of 5 s windows) | Shown fps (median, stats line) | `fg gpu` ms per game frame | GPU errors | Picture |
|---|---|---|---|---|---|
| `vfg1-off-a`, cell walking route, vmfg1 `8aa4463a` | 11.28 (p10 9.73) | unmeasured | off | 0 | World and movement confirmed. Horizontal bars visible on the sunlit shoulder |

The first off bracket recorded 1,595 game frames. Median frame time was 88.4 ms, p95 120.1 ms and p99 158.8 ms. One frame reached 268.4 ms. The median 5-second-window `present_ms` was 0.17 ms. The matching game executable and bridge passed all 55 Metal bridge tests.

The first x2 run on vmfg2 reached the walking route and captured three distinct world views. All 1,161 scored drawable callbacks returned zero. That run supplies no display interval or latency measurement. At gameplay +60 s, horizontal bands remained on the shoulder. The camera showed a different angle in the off capture. The run used bridge `9fa2d4e56ae8` from `9badbe6b` with the vmb40 executable.

The vmfg1 offline suite passed 22 of 24 checks across RGBA8 and RGB10A2. Custom synthesis passed the synthetic pan, HUD, still and cut cases in both formats. Image review found a seam near the frame edge on the 120 px pan and a tear at the moving patch’s leading edge. The forward flow error inside the moving patch reached 56.5 px at p95. Both MetalFX pan checks failed. Its first-pair midpoint matched the current endpoint across every RGB pixel of five motion cases. The captured 720p fixture took 0.284 ms median for optical flow, 0.433 ms for flow and one custom midpoint combined, and 2.251 ms for the MetalFX midpoint stage alone.
