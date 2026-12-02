# Status history

The Status section of the README as it stood on four dates, newest first. The wording and figures are quoted from the README's git history. Two changes only: the picture embeds were left out (the pictures are linked from [gallery.md](gallery.md)), and relative links were adjusted so that they work from this folder. The current status is in the [README](../README.md).

Read the figures with care:

- Unless the text says otherwise they were measured on the maintainers' MacBook Pro M4 Pro (48 GB) with the launcher settings of that day. The README now gives the prison-cell frame time of a Mac mini M5 Pro (24 GB) from [metal/COMPATIBILITY.md](metal/COMPATIBILITY.md), run with `tools/macos/play-24gb.sh` (1920x1080 output at render scale 0.5). Different Mac, different settings, different branch: the two sets of numbers are not comparable.
- "Series X profile" and "Series S profile" are the two console profiles the game can be told it runs on.
- Statements such as "fixed" or "not yet checked" are the claims of their day. This page does not re-verify them.
- The README title was "VIctory for macOS: Apple Silicon fixes" at the 27 November section and "Halfwave: VIctory for Apple Silicon Macs" from the 28 November section on; the port is now called ApplePickerVI.

## Status of 30 November 2026

README at the last commit before the rebuild (the `integration` line, fd89ff85). Measured on the M4 Pro, 48 GB.


**It works:**
- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.
- Screen reflections reach the picture: water reflects the sky, and the steel objects in the prison cell get light. The far reflection pass runs again, without the blocks it used to draw on water.
- The water simulation runs, so the boat's wake and spray show.
- Cutscenes are sharp up to the black bars; the blurred band along the bars is fixed.
- Night scenes have their coloured light (magenta, teal) and deep shadows again.
- The sunlit interview room at the start of the boat mission has deep shadows again, with the game's fog and light shafts kept.
- Controllers reach the game: Wine is built with SDL2. A contributor reports a wireless Xbox controller working; a DualShock 4 works here after one registry step (see [docs/macos.md](macos.md#controls)), and a tester reports a DualSense working with the same step.

**Speed:**

| Place | Series X profile | With 1920x1080 output | Series S profile, 1280x720 output |
|---|---|---|---|
| Prison checkpoint | 2.8–3.4 fps | 3.9 fps | 3.7–4.3 fps |
| Boat mission opening (cutscene on the boat) | 4.4–5.1 fps | 4.9 fps | 7.5 fps (one run) |
| Driving the boat (play, "Follow the plane") | | 2.0 fps (median of a 9-minute play run) | |

Prison numbers are for the still view once the camera has settled; the first minute runs at 2.3–2.8 fps. On the newest launcher settings, with the slot steps looked up in batches (since 29 November), the prison runs at 3.2–3.3 fps and the boat opening at 5.1 (2.8–3.0 and 4.8–4.9 before). The Series S profile halves the GPU's share of each frame: the game's opening runs at 4.2–4.3 fps there against 2.9 on Series X, and the prison at 3.7–4.3 against 2.8–3.0, so our own preparing work is now the larger part of the frame. The boat-opening numbers are for the cutscene that starts the mission, measured 30–90 s after the first world frame. Earlier figures of 4.7 fps (6.0 at 1920x1080) were the same cutscene. It had dropped to 4.1 fps with a wider flicker setting in the launcher; back on the narrower one it runs at 4.4–5.0 in the 28 November runs. Driving is the speed you get in play: about 2 fps. There Apple's Metal HUD shows the GPU busy for only 75–100 ms of a 500 ms frame, so most of the time goes to waiting, most likely between GPU submissions. The next speed work targets it. 3840x2160 output at render scale 0.5 (1080p inside) gives 3.2–3.4 fps in the prison. Replayed frames without the game show the GPU's own share on the Series X profile: 139 ms a frame in the prison and 159 ms at the boat, so that profile can't pass about 6–7 fps until the GPU work itself shrinks. That time is inside the translated shaders, not in our own extra passes or the upscale to 3840x2160.

**Not yet:**
- Playable speed. The goal is 15 fps on the Series X profile at the game's own setting (2560x1440 render, upscaled to 3840x2160), with the same picture; smaller render sizes come after that. The first step is about 6 fps, by running our CPU work and the GPU side by side instead of one after the other.
- Some runs fall into a slow state partway through: about a third of the runs at the prison and at the boat (25 of 84 on 28 November; about 2.2 fps in the prison's first minute). Each GPU submission then waits 3 to 4 times longer inside macOS's GPU submit call while the GPU itself is mostly idle. Slow runs show one sign: macOS takes several gigabytes of the game's GPU memory out of wired memory (3 to 13 GB, against under 1 GB in most fast runs). Kernel call stacks of a slow run show the GPU driver, inside the submit call, first freeing wired memory and then wiring what the submission needs; a fast run almost never does either. The driver's code shows when: if the memory a submission still needs wired is more than the room left under macOS's system-wide wiring limit, the driver first evicts other GPU memory, and in slow runs it runs out of memory it may evict (its kernel log says "FAILED To Free" 52 to 140 times in each slow run checked, never in a fast one). It is not general memory pressure: giving up 6.5 GB of the game's other memory didn't prevent it. None of the GPU memory settings tried so far prevents it: macOS's collector of wired GPU memory off (3 of 8 runs still slow), a fixed 30 GB floor (3 of 10), that floor without the driver's own adjustment (1 of 7), and a 40 GB limit on wired GPU memory (4 of 7). Raising macOS's system-wide wiring limit, `vm.global_user_wire_limit` (about 38 GiB on a 48 GB Mac), removed this slow state in our runs: 0 of 7 boat runs, against about 40% before (M4 Pro, 48 GB). The launcher doesn't change it because it needs your password; see [Optional: the wire limit](SLOW-RUNS.md#optional-the-wire-limit). A second, different slow state is macOS's App Nap: while the game's window is covered or not visible, macOS puts the game at low priority (3 of the same 7 runs). Turning App Nap off removed it in our test; see [Optional: App Nap](SLOW-RUNS.md#optional-app-nap).
- A rare crash: in about 1 run in 27 the game's own watchdog stops it, minutes into the world (1 in 64 with zero-copy buffers off). One lead: some GPU work reads game memory that isn't mapped yet, and with zero-copy buffers its wrong results land in game memory instead of being thrown away (about 20 MB a frame in the prison cell). Not proven. Since the launcher turned on the null page (`VICTORY_NULL_PAGE=1`), none of those writes land any more at the prison or the boat; `VICTORY_WITHHELD_COPIES=1` (off, no speed cost) stays as a net for other scenes. A second lead has a fix since 29 November, from VIctory for macOS ([#434](https://github.com/pragyaangaur/VIctory-macOS/pull/434)): work queued earlier now runs before a later wait in the same queue is checked, so the game can no longer wait forever at a barrier between two GPU queues, as 14 of our 21 crash logs show. Whether the crash is gone will take many more runs.
- In free roam some objects flicker black for one frame. The launcher fixes the main cause: a texture slot the game rewrites keeps its old texture until the new one is ready. It is not yet checked by eye in free roam. The launcher also keeps short button taps and lets the world run closer to real time; neither is tried in play yet.
- In one play run the controller stopped responding soon after driving began. The launcher now restarts a pad read that stops (`VICTORY_PAD_REARM=1`) and doesn't send the game's rumble to the pad, the likeliest cause; not tried with a pad yet.
- Ray tracing waits for more speed. The game's ray-tracing structures build on the Mac (`VICTORY_BVH_BUILDER=1`, off), and the builder alone kept 5.0 fps in one boat-cutscene run, but once the rays reach all their memory (`VICTORY_POINTER_PAGES=3`) the cutscene drops to about 1.1–1.3 fps.
- Distant trees and buildings appear 5 to 35 s late after a camera cut, so wide shots miss them. Until then the game shows its own low-detail models. It paces its streaming per frame, so at our frame rate it takes many seconds; it will shorten as the speed goes up.
- After some cuts in the game's opening the picture stays white for 11 to 13 s on the game's own timing; the console recovers in about 2 s. The game's exposure catches up by its own capped time step, which is slow at our frame rate. The launcher now lets the exposure step by real time (`VICTORY_EXPOSURE_REALTIME=1`) and allows a longer time step (`VICTORY_TIME_STEP_MAX=0.25`): with both, the white lasts 3 to 4 s and the shots around it look right. The rest is the game's own fade.
- At night, walls get less cyan light from nearby lamps than on the console. One black patch on water.
- At 1920x1080 output the game's interface is drawn twice too large.

Recent changes: [WHATS-NEW.md](../WHATS-NEW.md).


## Status of 29 November 2026

README at commit 2e0e49c7. Measured on the M4 Pro, 48 GB.

**It works:**
- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.
- Screen reflections reach the picture: water reflects the sky, and the steel objects in the prison cell get light. The far reflection pass runs again, without the blocks it used to draw on water.
- The water simulation runs, so the boat's wake and spray show.
- Cutscenes are sharp up to the black bars; the blurred band along the bars is fixed.
- Night scenes have their coloured light (magenta, teal) and deep shadows again.

**Speed:**

| Place | Series X profile | With 1920x1080 output | Series S profile, 1280x720 output |
|---|---|---|---|
| Prison checkpoint | 2.9–3.4 fps | 3.9 fps | |
| Boat mission opening (cutscene on the boat) | 4.4–5.0 fps | 4.9 fps | 7.5 fps (one run) |
| Driving the boat (play, "Follow the plane") | | 2.0 fps (median of a 9-minute play run) | |

Prison numbers are for the still view once the camera has settled; the first minute runs at 2.3–2.8 fps. On the newest launcher settings, with the far reflection pass back in, the prison runs at 2.9–3.0 fps (3.1–3.2 earlier on 28 November). The Series S profile halves the GPU's share of each frame: the game's opening runs at 4.2–4.3 fps there against 2.9 on Series X, so our own preparing work is now the larger part of the frame. The boat-opening numbers are for the cutscene that starts the mission, measured 30–90 s after the first world frame. Earlier figures of 4.7 fps (6.0 at 1920x1080) were the same cutscene. It had dropped to 4.1 fps with a wider flicker setting in the launcher; back on the narrower one it runs at 4.4–5.0 in the 28 November runs. Driving is the speed you get in play: about 2 fps. There Apple's Metal HUD shows the GPU busy for only 75–100 ms of a 500 ms frame, so most of the time goes to waiting, most likely between GPU submissions. The next speed work targets it. 3840x2160 output at render scale 0.5 (1080p inside) gives 3.2–3.4 fps in the prison. Replayed frames without the game show the GPU's own share on the Series X profile: 139 ms a frame in the prison and 159 ms at the boat, so that profile can't pass about 6–7 fps even with no CPU work; faster goals need a smaller render size.

**Not yet:**
- Playable speed. The next goal is 5 fps, then 10 fps at 1080p.
- Some runs fall into a slow state partway through: about a third of the runs at the prison and at the boat (25 of 84 on 28 November; about 2.2 fps in the prison's first minute). Each GPU submission then waits 3 to 4 times longer inside macOS's GPU submit call while the GPU itself is mostly idle. Slow runs show one sign: macOS takes several gigabytes of the game's GPU memory out of wired memory (3 to 13 GB, against under 1 GB in most fast runs). Kernel call stacks of a slow run show the GPU driver, inside the submit call, first freeing wired memory and then wiring what the submission needs; a fast run almost never does either. The driver's code shows when: if the memory a submission still needs wired is more than the room left under macOS's system-wide wiring limit, the driver first evicts other GPU memory, and in slow runs it runs out of memory it may evict (its kernel log says "FAILED To Free" 52 to 140 times in each slow run checked, never in a fast one). It is not general memory pressure: giving up 6.5 GB of the game's other memory didn't prevent it. None of the GPU memory settings tried so far prevents it: macOS's collector of wired GPU memory off (3 of 8 runs still slow), a fixed 30 GB floor (3 of 10), that floor without the driver's own adjustment (1 of 7), and a 40 GB limit on wired GPU memory (4 of 7). Raising macOS's system-wide wiring limit, `vm.global_user_wire_limit` (about 38 GiB on a 48 GB Mac), removed this slow state in our runs: 0 of 7 boat runs, against about 40% before (M4 Pro, 48 GB). The launcher doesn't change it because it needs your password; see [Optional: the wire limit](SLOW-RUNS.md#optional-the-wire-limit). A second, different slow state is macOS's App Nap: while the game's window is covered or not visible, macOS puts the game at low priority (3 of the same 7 runs). Turning App Nap off removed it in our test; see [Optional: App Nap](SLOW-RUNS.md#optional-app-nap).
- A rare crash: in about 1 run in 27 the game's own watchdog stops it, minutes into the world (1 in 64 with zero-copy buffers off). One lead: some GPU work reads game memory that isn't mapped yet, and with zero-copy buffers its wrong results land in game memory instead of being thrown away (about 20 MB a frame in the prison cell). Not proven. Since the launcher turned on the null page (`VICTORY_NULL_PAGE=1`), none of those writes land any more at the prison or the boat; `VICTORY_WITHHELD_COPIES=1` (off, no speed cost) stays as a net for other scenes. Whether the crash is gone will take many more runs.
- In free roam some objects flicker black for one frame. The launcher fixes the main cause: a texture slot the game rewrites keeps its old texture until the new one is ready. It is not yet checked by eye in free roam. The launcher also keeps short button taps and lets the world run closer to real time; neither is tried in play yet.
- In one play run the controller stopped responding soon after driving began. The launcher now restarts a pad read that stops (`VICTORY_PAD_REARM=1`) and doesn't send the game's rumble to the pad, the likeliest cause; not tried with a pad yet.
- Ray tracing waits for more speed. The game's ray-tracing structures build on the Mac (`VICTORY_BVH_BUILDER=1`, off), and the builder alone kept 5.0 fps in one boat-cutscene run, but once the rays reach all their memory (`VICTORY_POINTER_PAGES=3`) the cutscene drops to about 1.1–1.3 fps.
- Distant trees and buildings appear 5 to 35 s late after a camera cut, so wide shots miss them. Until then the game shows its own low-detail models. It paces its streaming per frame, so at our frame rate it takes many seconds; it will shorten as the speed goes up.
- After some cuts in the game's opening the picture stays white for 11 to 13 s; the console recovers in about 2 s. The game's exposure catches up by its own capped time step, which is slow at our frame rate; the launcher's `VICTORY_TIME_STEP_MAX=0.25` shortens it to 3 to 5 s.
- At night, walls get less cyan light from nearby lamps than on the console. One black patch on water.
- At 1920x1080 output the game's interface is drawn twice too large.

Recent changes: [WHATS-NEW.md](../WHATS-NEW.md).


## Status of 28 November 2026

README at commit 5493962b. Measured on the M4 Pro, 48 GB.

**It works:**
- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.
- Screen reflections reach the picture: water reflects the sky, and the steel objects in the prison cell get light.
- The water simulation runs, so the boat's wake and spray show.

**Speed:**

| Place | Series X profile | With 1920x1080 output |
|---|---|---|
| Prison checkpoint | 3.1–3.4 fps | 3.0 fps |
| Boat mission opening (cutscene on the boat) | 4.8–4.9 fps | 4.9 fps |
| Driving the boat (play, "Follow the plane") | | 2.0 fps (median of a 9-minute play run) |

Prison numbers are for the still view once the camera has settled; the first minute runs at 2.3–2.8 fps. The boat-opening numbers are for the cutscene that starts the mission, measured 30–90 s after the first world frame. Earlier figures of 4.7 fps (6.0 at 1920x1080) were the same cutscene. It had dropped to 4.1 fps with a wider flicker setting in the launcher; back on the narrower one it runs at 4.8–4.9 (three runs each). Driving is the speed you get in play: about 2 fps. There Apple's Metal HUD shows the GPU busy for only 75–100 ms of a 500 ms frame, so most of the time goes to waiting, most likely between GPU submissions. The next speed work targets it. The prison 1920x1080 number comes from an earlier run.

**Not yet:**
- Playable speed. The next goal is 5 fps, then 10 fps at 1080p.
- In free roam some objects flicker black for one frame. The launcher fixes the main cause: a texture slot the game rewrites keeps its old texture until the new one is ready. It is not yet checked by eye in free roam. The launcher also keeps short button taps and lets the world run closer to real time; neither is tried in play yet.
- In one play run the controller stopped responding soon after driving began. The launcher now restarts a pad read that stops (`VICTORY_PAD_REARM=1`) and doesn't send the game's rumble to the pad, the likeliest cause; not tried with a pad yet.
- One ray-traced reflection pass is still left out by default, because it drew rectangular blocks on water. Its fix is in, behind `VICTORY_HALVES_WHOLE_WAVE=1` (off by default): the programs that sort and count rays work across a 64-lane wave, and here each 32-lane half answered alone or raced the other. With the switch on and the pass back in (`VICTORY_SKIP_PIPELINES=` empty), the boat pictures show no blocks and the cutscene runs at 4.9–5.0 fps (two runs), the same as without. It is not a launcher default yet. The game's ray-tracing structures build on the Mac (`VICTORY_BVH_BUILDER=1`, off). The builder alone kept 5.0 fps in one boat run, but once the rays reach all their memory (`VICTORY_POINTER_PAGES=3`) the cutscene drops to about 1.1–1.3 fps, so ray tracing waits for more speed.
- Distant trees and buildings appear 5 to 35 s late after a camera cut, so wide shots miss them. The game streams them in too slowly here.
- Night streets and rooms look flatter than on the console, because our fill light's minimum level outweighs the lamps. The launcher now uses a lower minimum (0.1 instead of 0.3), which brings back part of the contrast. One black patch on water.
- At 1920x1080 output the game's interface is drawn twice too large.

Recent changes: [WHATS-NEW.md](../WHATS-NEW.md).


## Status of 27 November 2026

README at commit ee60b34b. Measured on the M4 Pro, 48 GB.

**It works:**
- The game loads the world and gives player control. Saved games load.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.

**Speed:**

| Place | Series X profile | With 1920x1080 output |
|---|---|---|
| Prison checkpoint | 2.4 fps | 2.8 fps |
| Boat | 4.3 fps | 5.6 fps |

**Not yet:**
- Playable speed. The next goal is 5 fps, then 10 fps at 1080p.
- Dark car interiors at night, and one black patch on water.

Recent changes: [WHATS-NEW.md](../WHATS-NEW.md).


More pictures, questions and results from other Macs: [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave/issues/1).


## Component table of 30 November 2026

The "How it works" table and the paragraphs under it, from the README at the same commit. The status marks in the last column were check marks and yellow circles; they are written as "done" and "partial" here. One statement is out of date on this branch: the ring protocol is at VERSION 17, the paragraph says 15. The speed row is the M4 Pro figure of that day.

| Part | What it does | Status |
|---|---|---|
| Loader | VIctory's PE loader maps the game's Xbox Series executable into a Windows x64 process under Wine, which runs on Apple Silicon through Rosetta 2 | done |
| Console runtime | VIctory's HLE layer stands in for the console's system libraries (`xgameruntime`, `d3d12_xs`) | done |
| GPU layer | Turns the console's D3D12 calls, descriptors and command lists into PC D3D12, which Apple's D3DMetal runs on Metal | done: world, sunlight, shadows, reflections · partial: ray tracing off by default |
| Shader recompiler | Recompiles the console GPU's RDNA 2 shaders to HLSL and DXIL; D3DMetal turns DXIL into Metal | done: all 69 shader checks pass on Metal |
| Textures | Detiles the console's tiled textures for the Mac GPU | done |
| Speed | | partial: 2 fps driving, 2.8–3.4 in the prison cell, up to 5.1 in cutscenes (7.5 on the Series S profile at 720p; M4 Pro); the goal is 15 fps on the Series X profile |

The experimental native Metal path (`VICTORY_METAL=1`, off by default; no Wine D3D12 in its way) talks to a helper dylib in the Wine process over a shared command ring, protocol VERSION 15. Its switches include `VICTORY_METAL_CACHE` (disk cache of converted shaders), `VICTORY_METAL_SHADOW` (compare with D3D12) and `VICTORY_METAL_LIFT` (NoCopy over write-watched memory). The design, the ring's commands (`ForgetTexture` 21, render passes 22 to 33, `MakeTextureView` 34) and the measurements are in [docs/metal/](metal/PROGRESS.md).

Tests: `cargo test --workspace` runs the loader, HLE and shader tests; [docs/macos.md](macos.md) has the results under Wine.
