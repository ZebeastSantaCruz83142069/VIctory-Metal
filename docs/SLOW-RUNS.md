# Slow runs: the wire limit and App Nap

Some runs fall into a slow state partway through and stay slow (the README's Status section says how often). Two causes were found on the maintainers' MacBook Pro M4 Pro (48 GB) on 28 and 29 November 2026, and one macOS setting for each removed it in their tests: raising `vm.global_user_wire_limit` (0 of 7 boat runs slow, against about 40% before) and turning App Nap off (one launch so far). Neither is tested on other Macs, which is why the launcher changes neither. The evidence is in [WHATS-NEW.md](../WHATS-NEW.md) ("Slow state: two causes found") and the measuring rules are in [DEVELOPING.md](../DEVELOPING.md).

The sections below moved here from the README on 30 November 2026. The commands and cautions are unchanged.

## Optional: the wire limit

Only for Macs with 48 GB or more. Needs `sudo`. Lasts until you restart the Mac.

```sh
sysctl vm.global_user_wire_limit                      # note the current value first
sudo sysctl vm.global_user_wire_limit=68719476736     # 64 GiB, only if the value is lower
```

- Note the current value first. Raise it to 68719476736 (64 GiB) only if it is lower; if it's already 64 GiB or more (Macs with more memory), leave it as it is. Don't set it higher than 64 GiB. On a 64 GB Mac, 64 GiB is all of its memory: untested there, so leave it unless your runs slow down.
- To undo before a restart, set the value you noted.
- It raises the system-wide limit on memory that programs may lock in RAM. It doesn't change how much the game or the GPU uses (`iogpu.wired_limit_mb` stays as it is).
- On Macs with less than 48 GB it is untested, and we give no value. A limit near the Mac's memory lets programs lock almost all of it, and that can hang the Mac.

## Optional: App Nap

No `sudo`. It stays until you undo it and takes effect from the game's next launch.

```sh
defaults write -g NSAppSleepDisabled -bool YES     # App Nap off
defaults delete -g NSAppSleepDisabled              # undo
```

- It turns App Nap off for all your apps, not only the game, so apps in the background use a little more power.
- In our test the first launch after it never entered App Nap and had no low-priority samples. One launch so far.
- A fix inside our Wine, for the game alone, is planned.

## If runs slow down partway

Two signs tell the two causes apart. Run these right after a slow run. Type `/usr/bin/log` in full: in zsh, plain `log` is a different command.

```sh
# Wire limit: above 0 means the GPU driver evicted the game's memory
/usr/bin/log show --last 30m --predicate 'process == "kernel" AND eventMessage CONTAINS "FAILED To Free"' | grep -c "FAILED To Free"
# App Nap: above 0 means macOS throttled the game
/usr/bin/log show --last 30m --predicate 'process == "runningboardd" AND eventMessage CONTAINS "Set AppNap state" AND eventMessage CONTAINS "wine"' | grep -c "cpu:Y"
```
