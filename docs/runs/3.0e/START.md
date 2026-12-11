# 3.0e: how to start and stop it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the main checkout on `main`, the one that
holds `data\` (the repository's root), in PowerShell. The card: `CARD.md` beside this file; the run's values: `run.toml`.

## The shell

Nothing to set. The game's data folder and its engine are the settings loader's defaults (`settings/__init__.py`): `data\game` and
`data\game\qsim.dll` at the repository's root. `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## Before the start

1. The start folder `data\runs\start_30e_from_30d` (made 12-11, W-119, W-123, W-126; made again only if 3.0d's end or the conversion
   changes):

       C:\Users\<you>\anaconda3\python.exe -m tests.e30.measure_targets_30e --frames 1500 --games 2 --out <targets.json>
       C:\Users\<you>\anaconda3\python.exe -m teacher.train.make_start_30e --rg-lift <targets.json>

   (card 17) His policy.pt's railgun target bias (pi.bias row 127) is lifted once, from 0.2097 to 2.1052 (+1.8955, standard error
   0.0434): on 3.0d's end's own target readings in ordinary games (7,466 readings, the ten maps) the railgun target's mean score before
   the pull was -3.5047 and the rocket launcher's -1.6092. The numbers and the whole measurement: `start_record.json` in the start folder.
   The control and the league files are not lifted.

   (card 18) His policy.pt's movement-and-aim part is version 2: it reads the weapon row of the weapon that will be in his hand
   (`game\weapon_rows.py`, its columns named in the save) through the aim's and the fire's hidden layers and their per-weapon final
   layers, every new weight zero, so his play at update 0 is the version-1 part's to the bit; opt.pt carries the six new weights at zero
   moments. The control and the league files keep their version-1 parts (they read no row). The start's last make (W-126) re-ran the
   railgun target's measurement from its record (`start_record.json`'s `measurement`), so the lift is the same number.

   It reads `data\runs\duel_gru_3_0d` (3.0d's end, its optimiser, its record, its league) and changes nothing there.
2. On the day of the start, in `docs\runs\3.0e\run.toml`, set `until` to the stop time, as `"YYYY-MM-DD HH:MM"` (local time). The file's
   placeholder is in the past, and the start script refuses a stop time less than an hour away, so the run cannot start without it.
   The run stops at 120 updates or at that time, whichever comes first.
3. The dry run (every check; nothing is copied or started):

       powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0e -DryRun

   Its log: `docs\runs\3.0e\start_dryrun.log`. It must end with `DRY RUN: every check passed`.

## The start

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0e

What it does: `teacher\train\start30.py` checks again and copies the start folder `data\runs\start_30e_from_30d` (policy.pt, opt.pt,
metrics.jsonl, snapshots\) into `data\runs\duel_gru_3_0e`, writes `checks.json` and `start.json` there; the trainer starts hidden on the
settings' cores (`trainer_cpu_mask`), its log `data\runs\duel_gru_3_0e\trainer.log`; then `tools\run\reaper.py` starts hidden (pythonw)
beside it, watching the trainer's process. When the trainer ends, the reaper gives the run's checks (the end check) up to 150 minutes
to finish and then stops anything left that names the run's folder (its log: `data\runs\duel_gru_3_0e\watch\reaper.log`).
The script's log: `docs\runs\3.0e\start.log`.

The start folder (made by `teacher\train\make_start_30e.py` from 3.0d's end): every save in it reads input list 30e (the run's one list:
list 30d with the eleven "weapon choice" inputs, `teacher\train\inputs_30e.py`). `policy.pt` is 3.0d's end converted, with 3.0e's player
block (the settings file's, the dice's memory 3.0d ended at); `control_30d_end.pt` and every league file in `snapshots\` are converted with
their own saved blocks (3.0d's end unmasked, its rocket inputs in hand only, the senses' box, the eleven new inputs at weight 0).

The run's values: the settings file `settings\train30.toml`, with `run.toml`'s `[settings]` (every value 3.0d ended at: the part on, its
cost 0.01, the dice's memory 127 ms, the item picker's whole pay, not held; the learning rate's warm-up again from the start save's minute;
the fixed opponents kept at run-updates 20 and 40, drawn in 40% of the league's rollouts once one is kept; the pull's floor 0.1, his own:
the control and the league play their own 0.01) and its two schedules (games
without lightning and plasma 50% held to run-update 60, then to none at 80; lightning's damage pay on the points he deals 0.25 held to
60, then to 1 at 80; owner 12-11: dealt only, 0.25; 120 updates in all, W-125). The
game's every other value and his per-player block: `settings\game.toml`. Each league file's seats play under its own saved block. The
trainer prints every value at its start, and each update's record holds `d30e`: the two scheduled values, whether the league's opponent
was a fixed one without lightning and plasma, and the weapon readouts of his seats by kind of round (card 18's two among them: per
weapon, `trigger_off_the_point` and `shots_on_crossing`; his target readings' lightning and railgun shares, `target_changes_a_minute`);
`d30` holds `move_aim_rms` (with the per-weapon layers' own adds, `aim_weapon`, `fire_weapon`) and `played_vs_learner_logp` (the whole
action's log-probability as the rollout stored it against the learner's, with the weights that played: it must be about 0).

## The stop

    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0e -DryRun     # what would be stopped
    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0e             # stops the trainer, its workers, its launcher

The reaper then ends the rest as above.

## Continuing a stopped run

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0e -Resume

As 3.0d's (`docs\runs\3.0d\START.md`, "Continuing a stopped run"): the trainer continues from the run folder's save at its run-update,
the schedules at that run-update's values; a fixed opponent already kept is not kept again (`snapshots\anchor_nolgpg_u<n>.pt`).

## The checks

Every 20 updates and at the end: 200 games on the ten maps against 3.0d's end (`data\runs\start_30e_from_30d\control_30d_end.pt`, label
`control_30d_end`), the one control, in the real game (the settings file's NO_LG_PG_P 0 and LG_DMG_PAY 1). Both sides play through the
checks' one player (`checks\torch_seats.py`), each side's seats under its own save's whole player block (his: masked, the rocket inputs
for an owned launcher, the senses' thin line; the control's: 3.0d's). Results: `data\runs\duel_gru_3_0e\checks\`; each check's summary
holds the weapon readouts of each side (`weapons_by_round`, the real game). 3.0d's own game cannot be played for card 9 (the instant
shots' thin line is one rule for every seat: `DEVIATIONS.md` 9).
