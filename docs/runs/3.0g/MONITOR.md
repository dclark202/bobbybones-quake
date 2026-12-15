# 3.0g: what the monitoring session reads

For the session that says `monitor 3.0g` (the skill `.claude/skills/monitor-run`). The run's numbers come only from
`python tools/run/readout.py --run 3.0g ...`; the alarms are `tools.toml`'s `[[monitor.alarm]]` lines, read by `tools/run/watch.py`. This page
says which paths answer each line of the card's "What the monitoring session reads" and "What it should show", and what is known about
them before the start. It never decides anything: a flag is the owner's to judge.

## The run in one paragraph

3.0d's end, made 3.0g-shaped (`data/runs/start_30g_from_30d`), trains at most 40 updates, ending no later than 08:00 on 2026-12-14 (the
owner's test run, W-194). A third of each worker's matches are copy slots: at a sampled moment the real match is copied there, one output
is given on the copy's first frame (a main weapon, fire or not, a strafe key) and both players then play freely for 3 s (weapon), 1.5 s
(click fire) or 0.4 s (strafe). Copy frames are learnt as any frame. At the real match's frame of the moment the output's options move by
their values' advantage (the credit term). Checks against 3.0d's end: 100 games at updates 5 and 10, 200 at 20 and 40 (and at the end if
the clock stops it between).

## The card's lines and their paths

| The card's line | Path (update: metrics.jsonl; check: `summary. ...`) |
|---|---|
| Per kind: moments sampled, copies played | `d30g.copies.sampled.<kind>`, `d30g.copies.credited.<kind>`, `d30g.copies.ended.<kind>` |
| Share of copy slots idle | `d30g.copies.idle_share` (alarm over 0.25) |
| Mean values of the options | `d30g.options.<kind>.{real,copies}` (pay units) |
| The term's push against the usual pay's, capped share | `d30g.credit.<kind>.{push_ratio,ratio,capped_share,gated_share}`; how far the real option's chance moved in the update `d30g.credit.<kind>.real_moved.{mean,p90}` |
| (H2) How long he was kept on the given weapon, by weapon and owned or not | `d30g.copies.kept.<w>.{n,median,q75,median_s}` and `d30g.copies.kept.<w>.<owned or gift>.*` (frames from the given frame to the release; alarm: a weapon's median over 60 frames, 1.5 s: the card's fallback is `g30_weapon_keep` "up"); why released `d30g.copies.kept.<w>.released.{shot,up,sight,lost,end}`; shots of the given weapon in its copy `d30g.copies.kept.<w>.{shots_mean,fired_share}`; his own key would have left it on `d30g.copies.keep_frames.replaced` of `frames` kept frames |
| (H2) Weapon copies that left the given weapon within 1 s after its release | `d30g.copies.weapon_left_1s`, by a weapon he owned and a gift `d30g.copies.weapon_left_by.{owned,gift}` (no alarm: a switch after the first shot may be a combo) |
| (H2) Weapon moments by class; the options' values against the real one's by class | `d30g.copies.weapon_class.{before_contact,in_view_near,in_view_beyond}` (before contact about 0.40 of weapon moments); `d30g.options.weapon.by_class.<class>.{real,owned_less_real,gift_less_real,lg_less_real,rg_less_real,rl_less_real}` (the card: before-contact copies sitting below the real one as the in-view ones did shows the moments' rule wrong) |
| (H2) The credit term on the kept frames | `d30g.credit.weapon.kept.{rows,pushed,gated_share,push,applied}`, by weapon `d30g.credit.weapon.kept.by_weapon` |
| Weapon in hand by distance | update `d30g.weapons.in_hand_by_distance.{close,middle,far}`; check `summary.seats.he.weapons.in_hand_by_distance.<d>.<w>` |
| Owning each of the three loaded | `d30g.weapons.owning_loaded.{rl,rg,lg,all_three}`; check `summary.seats.he.weapons.owning_loaded.*` |
| Rail and rocket shots a minute owning them | `d30g.weapons.{rail_shots_a_minute_owning_rail,rocket_shots_a_minute_owning_rockets}` |
| Hit rates | `d30g.weapons.hit_rate.*`; check `summary.seats.he.hit_rates.{lg,rl,rg}` (alarm: lightning under 0.40 in a check) |
| Lightning ticks a second in view and reach; owning lightning with no cells | `d30g.weapons.lightning_ticks_a_second_in_reach`, `d30g.weapons.owning_lightning_dry` |
| Damage taken a second with the enemy's lightning on him | `d30g.weapons.damage_taken_a_second_enemy_lightning`; check `summary.seats.{he,opponent}.weapons.damage_taken_a_second_enemy_lightning` |
| The aim label: multiplier, budget hits (the running mean `move_turn`, `move_pitch`) | `d30g.aim.{scale,stop_turn,stop_pitch,minibatches,move_turn,move_pitch}` |
| (H1) The pushes on his memory, the aim label's and the credit terms' apart, before and after each cap | `d30g.mem.{aim,credit}.{before,after,capped_share}` |
| (H1) The critic's mark (the credit terms wait for it) | `d30g.critic.mark.passed_at` |
| (H1) The policy's frozen weapon key rows (0), its turn and pitch rows and the fire add from their start | `d30g.rows.{weapon_key,turn_pitch,fire_add}` |
| (H1) The head's gradient from a copy slot's frames (0) | `d30g.real_only.*.copy_slot`, `d30g.real_only.lever_events_copy_slot` |
| The item picker's target shares and its largest raw score | `d30f.weapons.target_of_readings.*`; `d30g.en_contact` (alarm under 0.10); the raw score: `pull.max` |
| (H3) Fetching: the price by weapon | `d30g.trip.price.<w>.{mean,median}` (the item picker's price input on his real alive frames lacking the weapon; the pickup review's mark for update 10: rl and rg over +0.05) |
| (H3) The weapon's worth W in the trip's pay | `d30g.trip.worth.<w>.{measure,gift_moments,gift_mean}` (the gift copies' measure, none before the critic's mark), `d30g.trip.worth.<w>.{W_lacking,W_at_pickup}` (W in the game), `d30g.trip.worth.fed` |
| (H3) The trip's pay a player-minute by weapon | `d30g.trip.pay_min.<w>.{toward,back,pickup}` (rises, falls, at the pickup: W less the potential held) |
| (H3) Pickups a player-minute of a weapon he lacked | `d30g.trip.pickups_min.<w>.{all,first,second,third}` by weapon and his order; all weapons by order `big_seq.pickups_per_player_min` (the card: third weapon at least 0.35 by update 10) |
| (H3) Pickups with the price high against low | `d30g.trip.by_price.<w>.{split,high,low,high_n,low_n}` (a minute of his frames lacking it, split at the price's median) |
| (H3) The pads' belief against the truth | `d30g.trip.pad_belief.<w>.{accuracy,believed_up,up,frames}` |
| (H3) His target's shares | `intent.share.{MH,RA,RL,RG,LG,EN}` |
| Record (not under 40%) | `summary.win_rate` (rule 18: flagged at once) |
| Lightning beyond its reach owning rail or rockets (3.0d's end 72%) | check `summary.seats.he.weapons.lightning_far_owning_rail_or_rockets` beside the opponent's |
| Rockets and rail share of frags (3.0d's end 7.2%, 0%) | check `summary.seats.he.weapons.frag_share.{rl,rg}` |
| Mega and red armour share holding (78%, 53%) | check `summary.seats.he.{mega_share,red_share}` beside the opponent's |

Every 3.0g alarm the trainer raises is named in `d30g.alarms` and counted in `d30g.alarm_count`; the trainer also prints a `FLAG (3.0g)`
line in `trainer.log` for each.

## Known before the start (W-195)

- **The learner reads what played.** The card run of G3 read 0.968 once; the cause was two copies started on one seat inside one tick
  window of the brain and the item picker (fixed in G4). After the fix on the card: 0.0144 and 0.0076 at most, 1 frame in 10,229 above
  0.01. The alarm `d30.played_vs_learner_logp.max_err` is set at 0.05 (3.0f's full size: 0.0009 to 0.0174 a update).
- **(H2) A weapon copy keeps its given weapon until its first shot** (`g30_weapon_keep` "shot"; the test run left it within 1 s in 93 to
  97% of owned copies, after 5 to 6 frames, and its copies measured two switch times of lost lightning). Nothing of it is in a real match, a
  check or the server (`tests/g30/test_keep_reach.py`). The small runs' numbers: `WORKLOG.csv` W-201.
- **"The enemy as his target in contact" was under 0.10 in every small run** (0.077 to 0.099) and at the pre-start's update 1 (its alarm
  on), 0.124 at update 2.
- **The pre-start's two updates at full size** (`pre_start/20261213_2135/`): weapon copies left within 1 s, owned 0.925 and 0.957, gifts
  0.338 and 0.653 (median frames kept owned 6, gifts 116 then 9); the credit term's push against the usual pay's weapon 0.060 and 0.071,
  fire 0.114 and 0.190, strafe 0.034 and 0.058, never capped, gated on under 0.4% of moments; the real option's chance moved by under 1%
  in an update (p90 1.0002 weapon, 1.007 strafe); the critic's short value explained 0.44 then 0.60; idle copy slots 16.9%, 12.5%.
- **The start check** (the save after the two updates against 3.0d's end, 200 games): 112-88, 56.0%, frag share 53.3%. His lightning hit
  rate 0.429 (3.0d's end 0.422), lightning far owning rail or rockets 0.726 (0.667), damage a second under the enemy's lightning 116.9
  (118.3), mega share 0.505 (0.442), all three owned loaded 0.078 (0.069).
- **The critic that sees the truth starts new**; its alarm (short value worse than a constant) may be on in the first updates.
- **A worker that meets a piece of the game's state the copy has no rule for lands no copy that frame** and says so
  (`FLAG (3.0g): worker <w> refused to copy` in `trainer.log`, `d30g.copies.refused`, the alarm `copies.refused`). The run goes on; the
  copies of that worker stop only on the frames that hold that state. Not seen in any run so far.

## What the session never does

Stop, resume or change the run; edit `run.toml`, the settings or the code. The stop at `until` or at 40 updates is the trainer's own; the
reaper ends the checks after it (up to 150 minutes for the end check) and then every process that names the run.
