# Mac efforts

Moved from the README on 30 November 2026. This is a snapshot of 29 November 2026 and was not re-checked for the move. Nothing here was verified by us: the statuses and speeds are what each project says about itself, and the speeds come from different Macs, profiles and scenes, so they are not comparable with each other. The ApplePickerVI row is the figure of 30 November on an M4 Pro, 48 GB (see [TESTED-ON.md](TESTED-ON.md)); the README has the current M5 Pro, 24 GB measurement.

Public GTA VI efforts for Apple Silicon that we know of. Each status is that project's own claim, taken from its README and issues; checked daily, last on 29 Nov 2026.

| Project | Approach | Status, as stated | Speed, as reported |
|---|---|---|---|
| [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS) | VIctory + Wine + D3DMetal | Player control in the prologue cell on several testers' Macs, from a 16 GB M1 Pro to an M5 Max; not playable yet | About 0.2 to 1 s a frame on most Macs; about 310 ms (3.2 fps) in the prison cell on an M4 Pro, 48 GB (Series X, 720p output, [#131](https://github.com/pragyaangaur/VIctory-macOS/issues/131)); about 6 fps on an M1 Max, 32 GB, with its memory switch set |
| [64bitMango/VIctory-macOS](https://github.com/64bitMango/VIctory-macOS) | VIctory + Wine + D3DMetal | A fork of VIctory for macOS with more speed work; not playable yet | About 201–209 ms a frame (4.8–5 fps) on an M5 Pro, Series S profile with the PC upscaler |
| [Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) | Native: no Wine, straight to Metal | Menus at 30 fps natively; the prologue runs into the world without crashing; the world reaches the window but far too dark, with broken geometry | About 1 fps in the world, 1 to 3 in its progress table (Mac not named) |
| [gta-vi-macos-first-scene](https://github.com/AEMONET-Dev/gta-vi-macos-first-scene) | VIctory + Wine + D3DMetal: renderer branches, experiment notes and frame-time data | The first scene shows recognisable people and streets (Series S profile) | Median 2.7 s between frames on an M5 Max, diagnostics on (snapshot of 25 Nov) |
| [MetVL](https://github.com/cloverfield11/MetVL) | Native: VIctory's loader under Rosetta 2, own Metal window | The game's code runs and presents frames; Direct3D 12 to Metal translation not started yet | None reported for the world |
| ApplePickerVI (this project) | VIctory + Wine + D3DMetal | Player control, lit world, saves load | About 2 fps driving, 2.8–3.4 fps in the prison cell and up to 5.1 in cutscenes on an M4 Pro, 48 GB (more in "Tested on") |

Know another one? Tell us in [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1).
