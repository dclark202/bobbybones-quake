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
| What was done when | `WORKLOG.csv`, a few sentences pointing to the home. On this machine only: git ignores it (the owner, 12-21), so it is never added to a commit |

**Not memory.** Memory holds only who the owner is and where things are on this machine (private, and the repository is public): no decision,
no correction, no rule, no state. Anything else you are about to remember goes into the table above, now; a way of working that comes up more
than once becomes a skill or a part of one. The server's private details stay in the private `public-server` skill and `private/`.

## Small pass: the same turn as the change

1. Put the fact in its home. Replace what it overrides; do not add a line beside it.
2. Search for what else says the old thing: `grep -rn "<the old words>" CLAUDE.md STATE.md BACKLOG.md docs/design docs/HISTORY.md .claude`.
   Fix each live page, the running card included.
3. A correction from the owner: edit the skill that should have prevented it. No skill fits: the principle, or a rule put to him. The second time
   it happens, make it a test or a check in `tools/sync/drift.py`.
4. A `WORKLOG.csv` row: a few sentences, his words quoted short. Only through `python tools/sync/worklog.py add --kind ... --title ...
   --status ...` (and `set <id> --field ...` to change one): it takes the next free id under a lock, so two sessions writing at once cannot
   take the same number, and refuses a kind, a status or a length that `tools/sync/pages.toml` does not allow. Never write the file by hand.
   When the rules themselves look wrong (a fair kind missing from the list), that is a proposal to the owner, not a way round the tool.
5. `python tools/sync/drift.py`: no new fault.

A renamed thing: add the old name to `tools/sync/pages.toml` `[[renamed]]`, so that it cannot come back.

## Full pass

1. **The script:** `python tools/sync/drift.py`. Every FAULT is fixed (the mechanical ones as below); every LOOK is fixed or explained to the owner.
2. **Read each live page against the truth,** not for style: `STATE.md` against the running processes and the last check; `PRINCIPLES.md` and the
   history's statuses against the last results; the next card against the code; `BACKLOG.md` row by row (done, dropped, still wanted?).
3. **Read each skill against what it describes.** If it is right, set its `Checked:` line to now; if not, rewrite the wrong part first. Never
   set the line without reading. The two server skills count, the private one too.
4. **Branches and worktrees:** none but `main` and its folder, or each closed now (above).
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

## Mechanical faults: a light agent fixes them and proposes the prevention

The owner, 12-20: a Sonnet agent may correct mistakes like these, and proposes what in a skill would have stopped them. Mechanical means
the fix changes no meaning and decides nothing: a worklog row's kind, length or clashing id; a skill's `Checked:` line when nothing it
describes changed in substance; a file named on a live page that was renamed; an old name back on a live page.

- One `Agent` with `model: sonnet`, low effort, briefed with the drift lines and this section. It fixes, runs `drift.py` again, and returns,
  for each fault: what was wrong, what it changed, and **the skill or rule that would have prevented it, with the exact words proposed**.
- **It never touches a file another session is still working in:** one with changes not yet committed that this session did not make, or
  committed in the last 30 minutes by another session. It reports those and leaves them.
- **History keeps its meaning.** A worklog row over the limit is shortened by moving its detail to the card it names, nothing lost; a row is
  never reworded otherwise. Cards are not touched.
- The proposals go to the owner by the skill `ask-owner`. A skill changes only on his word; the second time the same fault comes back, it
  becomes a check in `drift.py` or a test (small pass, step 3).
- Anything that needs judging (a decision on a page, a conflict, a stale skill whose files really changed) is not mechanical: it stays with
  the session and the owner.

## Branches and worktrees: one branch, one folder, everything else closed when done

`main` is the one long-lived branch and `~/gh/qlbot2` the one folder (the owner, 12-21, W-270: "I don't like having all these random
worktrees laying around"). `main` is the one truth: runs train from it and the server's image is built from it. Long-lived branches drifted
here: the server's branch reached 21 commits of its own and 57 behind `main`, so the live bots played on maps `main` had corrected; and the
pre-start, the builds and old workers left eleven worktrees nobody closed.

- **No branch without the owner's word**, and only for something that may be thrown away (a server change tried live). Builds go on `main`.
  While a run trains from this folder, code it reads is not changed until it ends (below); a build that cannot wait is a branch, on his word.
- **Whatever opens a branch or a worktree names the step that closes it, and the job is not done until it is closed:** merged into `main`
  (never rebase) or dropped, the branch deleted, the worktree removed (`git worktree remove`), `git worktree prune`. A branch goes back as
  soon as its work is proven (a server image live and working, a build passing its tests).
- **A reference that is not on `main` is a tag** (`ref-...`), never a branch: it needs no folder and cannot drift.
- **The pre-start's reference copies** (`tools/run/prestart.py`, `../qlbot2_trees/<commit>`) are removed when the pre-start ends (skill
  `run`, step 4); they are made again from the commit at the next one. Until the pre-start uses temporary copies (`CLEANUP_TODO.md`).
- **Workers make no branch and no worktree** (`.claude/agents/opus-worker.md`); an agent is never started with worktree isolation.
- `tools/sync/drift.py`: a branch with its own work is a fault once it is more than 20 commits behind `main` or a week old, and a branch
  with nothing `main` lacks is a fault until deleted; an open one is a look. A worktree on no branch, one whose folder is gone, or one whose
  branch is finished is a fault; one on an open branch is a look.
- To merge: the tests of both sides run; a merge that touches `game/`, `teacher/`, `checks/`, `settings/` or `server/` waits until nothing trains.

## While a run trains

Pages, skills and `tools/sync/` are safe to change. Do not touch `game/`, `teacher/`, `checks/`, `settings/`, `runtime/`, `tools/run/` or the run's own
folder: its checks start new processes from this checkout.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: tools/sync/drift.py, tools/sync/pages.toml, tools/sync/worklog.py
Checked: 2026-12-21 16:17
