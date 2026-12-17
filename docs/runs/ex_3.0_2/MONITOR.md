# ex_3.0_2: what the monitoring session reads

For the session that says `monitor ex_3.0_2` (the skill `.claude/skills/monitor-run`). The run's numbers come only from
`python tools/run/readout.py --run ex_3.0_2 ...` (the run folder `data/runs/duel_gru_ex_3_0_2`, from `run.toml`); the alarms are
`tools.toml`'s `[[monitor.alarm]]` lines and its `wrong_if` lines, read by `tools/run/watch.py` and `tools/run/report.py`. This page says
which paths answer each line of the card's section 6 (readouts) and its "hand-set or assumed" table, and what is known before the start. It
never decides anything: a flag is the owner's to judge.

## The run in one paragraph

3.0d's end made 3.0g-nc-shaped, its weapon rows widened for the rail's flick inputs and the out-of-sight inputs (their readers at zero:
at update 0 he plays 3.0d's end), the lightning gun unpaid (its damage weighs 0, its pickup no order pay, the win judge counts it never
his; rockets' damage 1.25, rail's 1.75), trains 100 updates (or until its stop time) against 3.0d's end, frozen, in every match: he is
always the even seat. The aim label judges the rail by its flick and the pre-aim on the rail and rockets; the click label is in pay units
with its near zone; the click trigger's pull 0.001. Checks against 3.0d's end: 200 games at update 0 (the start, before any learning),
20, 40, 60, 80, 100; 100 at 5 and 10.

## The alarms (tools.toml)

| Alarm | Path | Level |
|---|---|---|
| A check under 40% (rule 18; the baseline at update 0 is expected low) | `summary.win_rate` | under 0.40 |
| A crash | the watcher's own events TRAINER_GONE and TRACEBACK (`trainer.log`) | any |
| kl (the card: under 0.05) | `kl` | over 0.05 |
| A 3.0g-nc alarm (the aim label, the click label, the memory caps) | `d30g.alarm_count` (names in `d30g.alarms`) | over 0 |
| The smooth curve's scale: the aim label's push on his memory capped on most minibatches | `d30g.mem.aim.capped_share` | over 0.5 |
| The click label's push on his memory capped on most minibatches | `d30g.click.mem.capped_share` | over 0.5 |
| The crossing horizon: A7 at "none" on most of its known frames (the enemy in his view) | `ex302.cols.a7_none_share` | over 0.5 |
| The new columns' scales: a fine column clipped on most of its known frames | `ex302.cols.fine_clipped_max` | over 0.5 |
| The pre-aim window: no pre-aim row in the update | `ex302.aim_rows.pre` | under 1 |
| The click trigger's pull: its add past the hold trigger's | `ex302.triggers.click_over_hold` | over 1 |

## The card's section 6 and its paths

| The card's line | Per update (metrics.jsonl) | Per check (`summary.seats.he.` ...) |
|---|---|---|
| Fired on frames where a ready rail shot would hit (35% -> 31%; rises) | `d30g.click.weapons.rg.fired_share_ready_hit` (beside `fire_better`, `hold_better`, `frames`) | (training only) |
| Rail in hand; rail shots a minute while held (both rise) | `d30rr.his.weapons.rg.{in_hand,shots_a_minute}` | `fights.weapons.rg.{in_hand,shots_a_minute}` |
| Rail damage beyond 768 units, share of his rail damage (about 5%; rises) | 1 - `d30rr.his.dealt_inside_768_share.rg` | 1 - `fights.dealt_inside_768_share.rg` |
| Flick error at the moment the rail can fire (falls) | `d30f.aim_err_before_ready.rg` (degrees, the cell he played, the frame before ready; pre-aim rows left out) | (training only) |
| Crosshair error at a fresh sighting, rail and rockets in hand (33 degrees rail; falls) | `preaim.err_mean.{rg,rl}`, `preaim.within15.{rg,rl}` | (training only) |
| Rockets fired while the enemy is out of sight, and their hit share; damage in the first 0.5 s after a sighting (rise) | `d30rr.his.rl_blind.{shots,shots_a_minute,hits,hit_share}`; `d30rr.his.sight_damage.{per_sighting,by_weapon}`, `d30rr.his.sightings` | `fights.rl_blind.*`, `fights.sight_damage.*` |
| The weights on the new columns (0; grow) | `ex302.new_cols.all` and by reader `ex302.new_cols.{side_rows,efp_w,read_keys,read_aim,read_hold,read_click,ch_w}` | (the save) |
| The lightning gun in hand and its share of his frags (falls) | `d30rr.his.weapons.lg.in_hand` | `fights.weapons.lg.in_hand`, `weapons.frag_share.lg` |
| Rockets, rail, plasma: in hand, damage a minute by range | `d30rr.his.weapons.{rl,rg,pg}.in_hand`, `d30rr.his.damage_dealt_a_minute.<band>.<weapon>` | the same under `fights.`, `weapons.frag_share.{rl,rg,pg}` |
| Fighting: contacts, his share of fights begun, mega and red shares (hold or rise) | `d30rr.his.{contacts,fights_begun_share,ahead_per_behind}`, `d30rr.his.{mega_share,red_share}` | `fights.{contacts,fights_begun_share}`, `{mega_share,red_share}` |
| His frag share against 3.0d (10.5% -> 24.5%; above ex_3.0_1's) | `vs_anchor_kill_share` | `summary.frag_share` |
| kl (under 0.05) | `kl` | |

Beside them: `ex302.aim_rows.{usual,flick,pre,pre_rg,pre_rl,per_minibatch_pre}` (the aim label's rows of the update by kind), the new
columns' `ex302.cols.{known,clipped_share}` by column, the triggers' sizes `ex302.triggers.{click_add_rms,hold_add_rms}`, the hold trigger's
fire add `d30.move_aim_rms.{fire,fire_weapon}` and its distance from the start `d30g.rows.fire_add` (the size cost's fix, W-219).

## The card's "hand-set or assumed" table: what shows each wrong

The alarms above read the ones a number answers. `tools.toml`'s `wrong_if` lines, read by the session at each check: his view pinned to
doorways while moving (no number: a play test); `hold_better` still far above `fire_better` in the near zone; the flick error before ready
not falling; rail damage rising while his frag share does not, or rockets crowding the rail out; one map far above the others; plasma in
the lightning gun's place.

## Known before the start

From the build's tests and the pre-start of 12-16 (`pre_start/20261216_2238`, W-221).

- The pre-start: every replay passed (13: the start; ex_3.0_1's end to the bit in the tree before, 1,500 frames; off = identical on
  bloodrun and toxicity, 2,000 frames each; the columns; the B columns' fill; the lessons; the pay; the run file; the click label; the
  aim label; the side tables; the network's names; the ban); the start script's dry run passed; two updates at full size; the save after
  them against 3.0d's end 117-83 (58.5%, frag share 51.5%; the 3.0g-nc-shaped starts' pre-starts before it 112-88 and 109-91). His
  frags 89% lightning gun, 7% rockets, 0.2% rail, as 3.0d's end's.
- **The out-of-sight columns (B1-B9) are unknown on every frame of the first two rollouts.** They read the brain's "where he next comes
  into a clear line" readout (teacher/ahead.py x30f), which 3.0d's end never learnt: 3.0g-nc's start made it a zero layer, so its
  direction is 0 and the columns are not known. The brain's truth loss teaches it from the first update (its loss 0.70 then 0.52 in the
  two updates; 3.0d-rr's 0.70, 0.48, 0.44 by its third); a rollout runs one update behind the learning, so the columns are first known in
  update 3's rollout. `ex302.cols.known` shows them. With ex_3.0_1's learnt readout in place (tests/ex302/test_bfill_ex302.py) they are
  known on 4,314 of the 4,318 seat-frames whose rule asks for them.
- The new columns' weights after two updates: `ex302.new_cols.all` 0.0095 then 0.047 (from 0).
- The rail's flick columns' clip at the start (`ex302.cols.clipped_share`): the fine left-right error 0.93, the fine up-down 0.66 to 0.71,
  the target's half width 0.65 to 0.68 and half height 0.89 (the card's / 2 degrees: a box nearer than about 600 to 800 units reads 1).
  So `ex302.cols.fine_clipped_max` is above its alarm's 0.5 from the first update: the alarm is on before any learning.
- A7 at "none" (no crossing within 1 s): 0.514 then 0.486 of its known frames (every frame the enemy's aim point is known, not only the
  rail in hand): the alarm's 0.5 is at the start's own level.
- The triggers (`ex302.triggers`, his click weapons' frames that can fire): the click trigger's add 0.0060 then 0.0076, the hold
  trigger's 0.0041 then 0.0024; their ratio 1.48 then 3.11, so the card's "click trigger past the hold trigger" alarm is on from the
  first update.
- The hold trigger's whole fire add under its size cost (W-219's fix): `d30.move_aim_rms.fire` 0.0052, 0.0052 (3.0d-rr's first two
  0.0051, 0.0053), `fire_weapon` 0.0013, 0.0026 (3.0d-rr 0.0009, 0.0024), `d30g.rows.fire_add` 0.011, 0.023 (3.0d-rr 0.010, 0.017).
- The aim label's rows a update: usual 150,131 then 45,563, flick 1,009 and 1,003, pre-aim 26,072 and 20,554 (rail 700 and 810, rockets
  25,372 and 19,744; 24.1 and 19.0 a minibatch). Its push on his memory never capped (`d30g.mem.aim.capped_share` 0).
- The click label on the rail: fired on 25% then 24% of the frames a ready shot would hit (`fired_share_ready_hit`); fire_better 0.55
  then 0.23, hold_better 0.08 then 0.20 (65 and 99 frames).
- Readouts at the start: the flick error before ready 21.6 then 17.2 degrees; the pre-aim error at a sighting, rail 24.2 then 27.8,
  rockets 42.9 then 38.5; rockets out of sight 0.31 and 0.29 a minute, 9% and 7% of them hit; damage in the half second after a
  sighting 6.0 then 8.4 points; the lightning gun in hand 0.42 then 0.69 of his time, rockets 0.19 and 0.16, the rail 0.006 and 0.004.
- kl 0.0005 then 0.0055. `d30g.alarms` "en_contact" (the enemy his target in contact under 0.1) at update 1 (0.080), off at update 2
  (0.126); 3.0d-rr ran at 0.01 to 0.02 there.
- Speed and memory (30 workers of 168 matches, 480 steps): 6,050 then 8,009 steps a second (3.0d-rr 6,676 and 8,956): update 2 took
  rollout 504 s and learning 251 s, overlapping, about 604 s an update; 100 updates about 17 hours. The graphics card: 14.70 of 16.38 GB
  at its peak (nvidia-smi every 5 s; 3.0d-rr 15.76), torch's own peak 12.45 GB allocated, 14.16 held. The host's memory full (63.0 GB
  used, up to 48.9 GB of swap; 18.9 GB of it in use before the trainer started).
