# Clean-up to do once ex_3.0_3 has ended (the owner, 2026-12-21, W-270)

The aim: one branch (`main`), one folder (`~/gh/qlbot2`), references as tags, nothing left open (skill `sync`, Branches and worktrees).
Each step on the owner's word as he gives it for the whole list; a delete only once what it holds is proven to be somewhere else. This file
is deleted when every box is ticked.

Done on 12-21 (W-270): five stale worktree records pruned; seven clean worktrees removed (each commit on `main` or a tag); `build/ex303-splash`
deleted (merged); the two reference branches made tags (`ref-2835a32-maps`, `ref-3.0d-rr-stageb`); the drift check names worktrees.

## Tonight, before the push (each on the owner's word)

- [x] `WORKLOG.csv` W-259: a short public row; its detail is in the private server skill.
- [x] "tool" is an allowed worklog kind (W-262).
- [x] W-267 relabelled "decided".
- [x] `.claude/skills/run/SKILL.md` read against `tools/widget/status.py`: it holds.
- [x] `WORKLOG.csv` out of git, kept on this machine; what is already in the history stays there (the owner, 12-21).
- [x] The drift check and a scan for addresses, ids and passwords, then `git push origin main` (12-21, 27b3409). Never push `server-public`.

## Now that ex_3.0_3 has ended (12-22), nothing training (in this order)

1. [ ] **Merge `server-version` into `main`** (it holds all of `server-speed`). First copy `WORKLOG.csv` outside the folder: git ignores it
   now, the server branches still hold an old copy, and a merge or a checkout may put that one over it. Compare after; it stays out of git. Both sides changed `server/start.sh`:
   keep `main`'s `--cpuset-cpus 16-19` for a local server (W-278). Then time ex_3.0_3 on cores 16 to 19: it holds when p99 is under
   25 ms with rockets in the air (before the merge 30 to 36: `docs/runs/ex_3.0_3/server/SERVER.md`). The tests of both sides; `server/check_ways.py` names any
   map table missing.
2. [ ] **`server-public`'s six commits of 12-10** (W-S05 to W-S07) are in neither `main` nor `server-version` in the same form. Read each
   against `main` after step 1; bring in what is still missing, drop the rest, and show the owner the list before the branch goes.
3. [ ] **`private/` moves into this folder.** Copy it first to a backup outside the repository; move it from `~/gh/qlbot2-server-public/private/`
   to `~/gh/qlbot2/private/` (already in `.gitignore`: prove it with `git check-ignore`). Then change every reader of the old place:
   `tools/sync/pages.toml` (`private_root`), `tools/server/pull_game_logs.py`, `tools/sync/drift.py`, the private server skill,
   `.claude/skills/playtest-server/SKILL.md` (the live image's worktree), `STATE.md`'s server row, and any timer or job that names the old
   path (`systemctl --user list-timers`). The log pull and the board's jobs run once from the new place before the old copy goes.
4. [ ] **Close the server branches:** delete `server-version`, `server-speed`, `server-public`; remove their three worktrees; delete
   `server-version` on GitHub (a push, on the owner's word). The server's next image is built from `main`.
5. [ ] **A run trains from its own frozen copy of its commit** (`git archive` into its run folder at the start; resume and checks use it), so
   `main` is free to build on while a run trains: `tools/train30_start.sh`, the resume, the checks' processes; skill `run`, `sync` ("While a
   run trains") and `design-run` updated; tested with a short start.
6. [ ] **The pre-start's references in temporary folders** (`tools/run/prestart.py`: `git archive <commit>` in place of `git worktree add`,
   removed when it ends; `{tree:<commit>}` takes a tag too); the `run` skill's removal step and `sync`'s note taken out. Tested on
   ex_3.0_3's replays, which 3.1a's pre-start runs again (card 2.8).
7. [ ] **The start script refuses a run while `tools/sync/drift.py` finds a fault.**
8. [ ] **The purge list** for the owner (skill `sync`, full pass step 6): old containers and images, old start saves, finished run folders
   in `data/`, each with what it is, what proves it dead, and its size. Nothing deleted without his word for each.
9. [ ] **The full pass** (skill `sync`): the drift check names no branch and no worktree; `STATE.md` says the server is built from `main`.

Not here: 3.1a's own build (its card, 2.5 to 2.9) waits on its card.
