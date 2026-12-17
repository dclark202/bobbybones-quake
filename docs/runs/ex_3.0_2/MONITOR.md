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

(Filled from the build's tests and the pre-start, W-221.)
