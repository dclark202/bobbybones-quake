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

## Now that ex_3.0_3 has ended (12-22), nothing training

- [x] **`server-version` merged into `main`** (bc4da69). His game is equal to the bit to `main`'s before it; both sides' tests pass; the server's checks pass
  with ex_3.0_3, 13.5 to 17.8 ms a frame on cores 16 to 19 (21 to 25 before).
- [x] **`server-public`'s six commits:** all on `main` through `server-version` (9e8e577, 20d4611). Left out: the advance of the random stream for the person's
  seat, which the seats' own dice replaced.
- [x] **`private/` is in this folder,** its readers changed; the log pull has run from here. The old copy goes with its worktree (below).
- [x] **A run trains from its own frozen copy** (`tools/run/frozen.py`): a start, three updates, a check and a resume tested.
- [x] **The pre-start's references in temporary folders.**
- [x] **The start script refuses a run while the drift check finds a fault.**
- [x] **The tests take their temporary files away** (they had left 11 GB in memory in three days).
- [ ] **The deletes below,** on the owner's word for the list.
- [ ] Then: the drift check without a fault, and this file deleted.
- [ ] Not looked at yet: tracked code that no run, test or server reaches any more (skill `sync`, full pass step 6).

## To delete (nothing of it deleted yet)

Backups made first, checksums compared: every branch and tag as one git bundle, `private/`, the worklog, all saves in `data/exploiters/`, and the three exploiters.

| # | What | Size | Why it is dead |
|---|---|---|---|
| 1 | Branches `server-version`, `server-speed`, `server-public`, their three folders; `server-version` on GitHub (a push) | 76 MB | All on `main` |
| 2 | 71 folders of tests and trials in `data/runs/` (3.0e to ex_3.0_3: `_accept_`, `_tiny_`, `_smoke`, `_stopped_`, `_before_`, `_frozentest`, and the test's code copy) | 57 GB | Short tests of runs that are over; no test or tool reads them |
| 3 | Copies of start folders: `start_30d_from_30c_backup`, `start_30f_tiny_w173`, `start_ex303_from_30d_before_W235`, `_W238`, `_W244`, and four of the six in `start_30e_from_30d_backup` | 7 GB | Replaced by the folders in use; a test reads the other two |
| 4 | 32 recordings of server check games in `data/server_checks/` (all but the two the tests read) | 4 GB | The checks they were made for have passed |
| 5 | In `/tmp`: 47 folders of old tests (11 GB) and the working files of two sessions of 12-19 (16 GB) | 27 GB | Finished work; it is held in memory |
| 6 | 43 stopped containers and 17 server images on this PC | under 5 GB | Kept: the live image, today's, and the two play tests' (ex_3.0_2, ex_3.0_3) |
| 7 | Old versions and proposals beside the private scripts, and a copy from before the 12-20 push | 1 MB | The scripts in use replaced them |

**Kept:** every real run's folder (3.0d to ex_3.0_3) with its saves, checks and records; the start folders in use; the people's games; the release files; the recordings the tests read.
