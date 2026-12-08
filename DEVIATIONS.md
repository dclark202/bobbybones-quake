# Deviations

Every place where what is built does less than, or differently from, what was asked (`CLAUDE.md` rule 2). A row is written when
the gap is found, and the owner is asked in the same turn, in the form "this is not what you asked: it does X instead, because Y".
A row is closed only by his answer or by the build being brought to what was asked.

| # | Date | The part | What was asked (his words where there are any) | What it does instead | Why | Asked him | His answer | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-07 | 3.0c's local play-test server (`WORKLOG.csv` W-053; `docs/runs/3.0c/server/`) | "please put 3.0c up on a local play test server"; rule 9: one code path for the simulator and the server | Every 3.0c change plays on the server as trained (checked), but the plugin keeps its older known differences from training, none of them 3.0c's: a random reload jitter on rail and rockets; his network and clocks stand still while he is dead; the enemy's held trigger is heard as a shot every frame; pain is felt through walls; his own splash is read as the enemy's hit; the respawn clock counts twice a frame (first repository `docs/runs/3.0/3.0c/BUILD.md`, server list item 9) | They are the plugin's own and older than 3.0c; making each one as training does it is its own build, not asked here | In the worker's report to the design session, 12-07 | | open |
| 2 | 2026-12-07 | 3.0d's first test before the start (`docs/runs/3.0d/CARD.md`, "Before the start" 1; `WORKLOG.csv` W-059) | Rule 20: an "off = identical" replay; the card: "a replay equal to 3.0c's end action for action" | With every 3.0d change off, the odds of every output are shown equal to 3.0c's end frame for frame on a replay fed 3.0c's recorded actions, and the new draw's shares are shown equal to the odds; the drawn turn and pitch steps themselves are not the same as the old draw's | The one draw function turns a random number into a step through the cumulative odds, and the keys are drawn before the aim, so the same random stream gives different steps even with fresh dice. Keeping the old draw beside it for memory 0 would be a second code path (rule 9) | 12-07, in chat | "yes" (12-07): accepted as the test | closed |

The first repository's twenty are in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4.
