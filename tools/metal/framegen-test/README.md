# Metal frame generation test

This native Apple Silicon test starts with a still image, applies known motion, and compares each generated 1280×720 frame with the image at the same instant. The input can stay private in the harness. For a 2560×1496 window capture of the game, pass `--crop 0,56,2560,1440` to exclude the title bar.

## Running it

For a compiler check during a playtest, use the harness's `check.sh 4` or run the following from the checkout.

```sh
nice -n 20 taskpolicy -b sh tools/metal/framegen-test/run.sh --build-only --out /tmp/framegen-test-build
```

For a GPU run, submit a `!` line to the benchmark queue between games. Use absolute paths for the checkout, output directory and input PNG. For example, with those paths substituted, the command following `!` is

```sh
sh /path/to/checkout/tools/metal/framegen-test/run.sh --out /path/to/run1 /path/to/fgtest-cell-1280x720.png
```

By default the first image runs in both RGBA8 and RGB10A2. The tool saves selected midpoint and extrapolated frames, then times the stages on the first image. Use `--png none` to skip PNG output, `--rgb10a2 all` for 10-bit coverage on further inputs, or `--reps 0` for quality checks alone. `--flow-scale`, `--search` and `--cut` override the corresponding bridge settings. The test runs on its own device queue and measures the algorithms independently of the game and display.

## Reading the output

- **Motion error (EPE)** is the Euclidean distance in full-resolution pixels between estimated and known motion. Smaller is better. Pans cover 8, 40 and 120 pixels and a diagonal. The moving patch has separate errors for foreground and background. A zoom exercises spatially varying motion.
- **Picture quality** compares synthesis with a repeated real frame and a 50/50 blend. A positive PSNR margin in dB beats both. The tool checks the third, midpoint, two-thirds and extrapolated positions. `ours` uses estimated flow. `oracle` supplies the known motion to the same warper to isolate synthesis errors. `mfx` is the MetalFX midpoint when supported.
- **Static content and cuts** have explicit checks for the HUD, subtitles and letterbox bars, exact reproduction of a still frame, taking the nearer real frame at a cut, and false cut detections. The final summary lists failures and skipped checks separately. Exit 0 indicates the checks passed, 1 indicates a failed check and 2 indicates an input or invocation error.
- **GPU time** reports min, median and max command-buffer time in milliseconds after three warm-ups. It also measures flow, pair analysis and midpoint synthesis together. Compare the individual stages with their budgets and use the game runs for display timing, scene-dependent cost and visible artifacts.

## Real-frame triplets

Use `--triplet PREV.png MID.png NEXT.png` in a queued GPU invocation. Supply three consecutive captures of the picture plane at approximately equal time intervals. The tool predicts the midpoint from the two endpoints, scores it against MID, and reports repeat and blend baselines on the same pixels. The five tiles with the largest errors for each generator are reported in image coordinates. With `--out DIR` the tool also saves the generated midpoint and a difference image unless `--png none` was selected. The game's QA diagnostic writes named triplets suitable for this comparison.
