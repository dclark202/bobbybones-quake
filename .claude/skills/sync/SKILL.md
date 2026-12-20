---
name: sync
description: Keep the repository's pages, skills and history agreeing with each other and with the code. Small pass - after every decision, correction, rename or finished piece of work, in the same turn. Full pass - after a run ends, before a new card, before a run starts, or when the owner asks to sync, clean up or purge. Also use it whenever you are about to write something to memory.
---

# Sync

One home for each fact. **Live pages** say only what is true now; what is outdated is deleted, not annotated. **History** (finished cards,
`WORKLOG.csv` rows, `docs/runs/`) is never rewritten. `docs/HISTORY.md` joins the two: what was tried and what it taught.

| The fact | Its home |
|---|---|
| What runs, the best network, what is next | `STATE.md`, one page |
| A run's design, settings and result | Its card |
| An idea and what became of it | `docs/HISTORY.md` |
| How new parts are designed | `docs/design/PRINCIPLES.md` |
| How a job is done; a correction about doing it | The job's skill |
| A rule for every job | `CLAUDE.md`, only with the owner's approval of the exact words |
| Built differently from what was asked | `DEVIATIONS.md` |
| Open work, no run attached | `BACKLOG.md` |
| What was done when | `WORKLOG.csv`, a few sentences pointing to the home |

**Not memory.** Memory holds only who the owner is and where things are on this machine (private, and the repository is public): no decision,
no correction, no rule, no state. Anything else you are about to remember goes into the table above, now; a way of working that comes up more
than once becomes a skill or a part of one. The server's private details stay in the private `public-server` skill and `private/`.

## Small pass: the same turn as the change

1. Put the fact in its home. Replace what it overrides; do not add a line beside it.
2. Search for what else says the old thing: `grep -rn "<the old words>" CLAUDE.md STATE.md BACKLOG.md docs/design docs/HISTORY.md .claude`.
   Fix each live page, the running card included.
3. A correction from the owner: edit the skill that should have prevented it. No skill fits: the principle, or a rule put to him. The second time
   it happens, make it a test or a check in `tools/sync/drift.py`.
4. A `WORKLOG.csv` row: the next free id, a few sentences, his words quoted short, a status from `tools/sync/pages.toml`. Append with Python's
   csv writer.
5. `python tools/sync/drift.py`: no new fault.

A renamed thing: add the old name to `tools/sync/pages.toml` `[[renamed]]`, so that it cannot come back.

## Full pass

1. **The script:** `python tools/sync/drift.py`. Every FAULT is fixed; every LOOK is fixed or explained to the owner.
2. **Read each live page against the truth,** not for style: `STATE.md` against the running processes and the last check; `PRINCIPLES.md` and the
   history's statuses against the last results; the next card against the code; `BACKLOG.md` row by row (done, dropped, still wanted?).
3. **Read each skill against what it describes.** If it is right, set its `Checked:` line to now; if not, rewrite the wrong part first. Never
   set the line without reading. The two server skills count, the private one too.
4. **Branches:** each one merged or on the purge list (above).
5. **Skills against each other:** two that say different things about the same step is a fault. One keeps the step, the other points to it.
6. **The purge list.** Find what is finished with: code no run or test reaches, settings nothing reads, parts at zero, pages for work that is
   over, start saves' old copies, merged branches and worktrees. For each: what it is, why it is dead, what proves it, its size.
   - Every idea in it has its `docs/HISTORY.md` entry first.
   - The owner approves the list once. Tracked files then go with `git rm`, in a commit of their own. Files outside git need his word for that
     exact delete and a backup; a folder with links in it is never deleted recursively.
   - Code goes only while nothing trains, before the next run starts (never left for after it), and the tests of what remains run after it.
7. **Memory:** anything in it that is not about the owner or this machine goes to its home, and the note is removed (a dated copy of the folder first).
8. Commit, and tell the owner in a few lines: what was wrong, what is fixed, what waits for him.

**Conflicts go to the owner, not to the newest text.** When two decisions of his disagree, bring both with their dates, what each means in the
game or the work, and a recommendation.

## Branches

A branch is made to try something out, and goes back into `main` before it drifts: as soon as its work is proven (a server image live and
working, a build passing its tests), and at the latest at each full pass. `main` is the one truth: runs train from it and the server's image is
built from it. Long-lived branches drifted here: the server's branch reached 21 commits of its own and 57 behind `main`, so the live bots
played on maps `main` had corrected, and `main` lacked the server's fixes.

- `tools/sync/drift.py` makes a branch with its own work a fault once it is more than 20 commits behind `main` or a week old, and lists a branch
  with nothing `main` lacks as finished with. Reference trees for the replays (`ref...`) are left alone.
- To merge: `git merge` into `main` (never rebase), the tests of both sides run, a merge that touches `game/`, `teacher/`, `checks/`,
  `settings/` or `server/` waits until nothing trains.
- A finished branch and its worktree go on the purge list.

## While a run trains

Pages, skills and `tools/sync/` are safe to change. Do not touch `game/`, `teacher/`, `checks/`, `settings/`, `runtime/`, `tools/run/` or the run's own
folder: its checks start new processes from this checkout.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: tools/sync/drift.py, tools/sync/pages.toml
Checked: 2026-12-20 13:01
