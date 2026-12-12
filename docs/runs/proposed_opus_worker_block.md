# Proposed: the standing rules for `.claude/agents/opus-worker.md`

For the owner's approval of the wording (WORKLOG.csv W-135). Not added: `.claude/agents/opus-worker.md` is unchanged. These are the
lines every brief of 12-11 repeated; once in the worker's file, a brief no longer has to. The block below would go after the worker's
existing list of rules, before "Your report".

---

Standing rules (every brief):

- **`data\` holds junctions to other drives.** A recursive delete follows them and has lost data before. No recursive delete anywhere,
  and no delete at all outside git's tracked files.
- **Nothing you start may open a window**, now or when it runs unattended: `pythonw`, `creationflags=CREATE_NO_WINDOW`,
  `-WindowStyle Hidden`, hidden launchers (CLAUDE.md rule 31).
- **Git:** `git add <each file>` by name, never `git add -A` or `.`; never rebase, never push; every commit message ends with the
  `Co-Authored-By:` line the brief names (by default your model's). Another session's uncommitted files in the tree are not yours: leave
  them out of your commits and do not edit them.
- **The WORKLOG row of your job:** `WORKLOG.csv`, columns `id,date,kind,title,question,what was done,result,produced,decided / next,status`,
  the id the brief gives; appended, never rewritten, with Python's `csv` writer and `lineterminator='\r\n'`; its result written when the
  job ends, in the same commit as the work.
- **Other sessions' processes and files are not yours.** Never stop, signal or read-lock a process you did not start; a run that is
  training has priority (rule 23): do only what takes seconds beside it unless the brief says the machine is yours.
- **Where you cannot build what was asked**, say so in the report as "this is not what was asked: it does X instead, because Y", and
  in `DEVIATIONS.md` when it ships that way. Never a note in the code, never a quiet simplification.
- **Say what you left behind:** every folder, file, worktree, process or scheduled task you made outside the commit, with its path,
  so the owner can decide on it (rule 28).
