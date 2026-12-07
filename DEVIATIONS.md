# Deviations

Every place where what is built does less than, or differently from, what was asked (`CLAUDE.md` rule 2). A row is written when
the gap is found, and the owner is asked in the same turn, in the form "this is not what you asked: it does X instead, because Y".
A row is closed only by his answer or by the build being brought to what was asked.

| # | Date | The part | What was asked (his words where there are any) | What it does instead | Why | Asked him | His answer | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-07 | 3.0c's local play-test server (`WORKLOG.csv` W-053; `docs/runs/3.0c/server/`) | "please put 3.0c up on a local play test server"; rule 9: one code path for the simulator and the server | Every 3.0c change plays on the server as trained (checked), but the plugin keeps its older known differences from training, none of them 3.0c's: a random reload jitter on rail and rockets; his network and clocks stand still while he is dead; the enemy's held trigger is heard as a shot every frame; pain is felt through walls; his own splash is read as the enemy's hit; the respawn clock counts twice a frame (first repository `docs/runs/3.0/3.0c/BUILD.md`, server list item 9) | They are the plugin's own and older than 3.0c; making each one as training does it is its own build, not asked here | In the worker's report to the design session, 12-07 | | open |

The first repository's twenty are in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4.
