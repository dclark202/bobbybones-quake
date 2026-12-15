# 3.0g: what the monitoring session reads

For the session that says `monitor 3.0g` (the skill `.claude/skills/monitor-run`). The run's numbers come only from
`python tools/run/readout.py --run 3.0g ...` (the run folder `data/runs/duel_gru_3_0g_b`, from `run.toml`); the alarms are `tools.toml`'s
`[[monitor.alarm]]` lines and its `wrong_if` lines, read by `tools/run/watch.py` and `tools/run/report.py`. This page says which paths answer
each line of the card's "What the monitoring session reads" and "What it should show", the three things to watch, and what is known about
them before the start. It never decides anything: a flag is the owner's to judge.

The test run of 12-13 (W-196) is a different folder, `data/runs/duel_gru_3_0g`: read it with `--folder data/runs/duel_gru_3_0g`, never as
this run.

## The run in one paragraph

3.0d's end, made 3.0g-shaped again (`data/runs/start_30g_b_from_30d`), trains 100 updates or until its stop time 12 hours after the start,
whichever comes first (the owner, W-198). A third of each worker's matches are copy slots: at a sampled moment the real match is copied
there, one output is given on the copy's first frame (a main weapon or fire or not; strafe copies are off for this run) and both players
then play on for 3 s (weapon) or 1.5 s (click fire). In a weapon copy the given weapon is kept until its first shot (`g30_weapon_keep`
"shot"). Copy frames are learnt as any frame by the hands; the head (his target, the item picker, the fight lever) learns on real matches
only. Once the critic that sees the truth explains 0.60 of the short return on held-out matches, the played options' scores move by their
values' advantage at the real match's frame (the credit term; weapon on the chooser only, fire on the click trigger only), and the gift copies
measure each main weapon's worth for the trip's pay. Checks against 3.0d's end: 100 games at updates 5 and 10, 200 at 20, 40, 60, 80, 100
(and at the end if the clock stops it between).

## Three things to watch

1. **The critic's mark.** `d30g.critic.held_after.explained` (its first number: the short return) and `d30g.critic.mark.passed_at` (the
   run-update it was passed at; null: not yet). Until it passes 0.60 there is no credit term, no worth lesson and no gift measure for the
   trip's pay (W is the pickup pay by order). The card: shown wrong if not passed by update 5 (an alarm at update 5). The test run's leaky
   hold-out read 0.44 then 0.60 at the pre-start; H1's whole-match hold-out read 0.00 to 0.04 in small runs; the pre-start's two full-size
   updates give the first honest full-size number (below).
2. **Lightning gifts' kept frames.** `d30g.copies.kept.lg.gift.median` and `d30g.copies.kept.lg.median` (frames from the given frame to the
   release; alarm over 60 frames, 1.5 s). H2's small run read lightning gifts kept 49 to 72 frames at the median (he does not fire a gun
   he was just handed with no cells to spare, or the enemy is out of reach). The card's fallback is `g30_weapon_keep = "up"` in
   `settings/train30.toml` (released once the weapon is up), read at the trainer's start: a change the owner decides, applied by a stop
   and a resume.
3. **The enemy as his target against the mega and red shares.** `intent.share.EN` (alarm over 0.08; the test run 0.055 at update 1 and 0.23
   at update 40) beside the checks' `summary.seats.he.mega_share` and `red_share` (alarms under 0.50 and 0.40) and
   `summary.seats.he.d30.fights_begun.ahead_over_behind` (alarm under 1.15). The test run's fall after update 24 was the head learning on
   copy frames (all fights): the enemy's share rose and the big items went to 3.0d's end. H1 took the head off copy frames; if the shares
   slide again, the diagnosis was incomplete (the card's last weakness). Also `d30g.en_contact` (the enemy as his target in contact; alarm
   under 0.10: it was under 0.10 in every small run).

## The card's lines and their paths

| The card's line | Path (update: metrics.jsonl; check: `summary. ...`) |
|---|---|
| Per kind: moments sampled, copies played | `d30g.copies.sampled.<kind>`, `d30g.copies.credited.<kind>`, `d30g.copies.ended.<kind>` |
| Share of copy slots idle | `d30g.copies.idle_share` (alarm over 0.25) |
| Mean values of the options | `d30g.options.<kind>.{real,copies}` (pay units) |
| The term's push against the usual pay's, capped share | `d30g.credit.<kind>.{push_ratio,ratio,capped_share,gated_share}`; how far the real option's chance moved in the update `d30g.credit.<kind>.real_moved.{mean,p90}` |
| (H2) How long he was kept on the given weapon, by weapon and owned or not | `d30g.copies.kept.<w>.{n,median,q75,median_s}` and `d30g.copies.kept.<w>.<owned or gift>.*` (the record's keys are `"lg.owned"` and the like; `tools/run/runfiles.py` get_path reads them by the dotted path since H4; frames from the given frame to the release; alarm: a weapon's median over 60 frames, 1.5 s: the card's fallback is `g30_weapon_keep` "up"); why released `d30g.copies.kept.<w>.released.{shot,up,sight,lost,end}`; shots of the given weapon in its copy `d30g.copies.kept.<w>.{shots_mean,fired_share}`; his own key would have left it on `d30g.copies.keep_frames.replaced` of `frames` kept frames |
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
| Mega and red armour share at least 0.50 and 0.40 at every check | check `summary.seats.he.{mega_share,red_share}` (alarms under 0.50, 0.40) |
| Contacts begun ahead for each begun behind at least 1.15 | check `summary.seats.he.d30.fights_begun.ahead_over_behind` (alarm under 1.15) |
| (the run review C) the item picker's enemy score; the hold trigger's fire add | `d30.en_item_picker` (mark: at most -2.35 at update 10); `d30.move_aim_rms.fire` (alarm over 0.05) |
| (the pickup review 6) trips reached, trips ending in his death | `intent.reached` (mark: at least 0.12 at update 10), `intent.died` (alarm over 0.035) |

Every 3.0g alarm the trainer raises is named in `d30g.alarms` and counted in `d30g.alarm_count`; the trainer also prints a `FLAG (3.0g)`
line in `trainer.log` for each.

## Known before the start

Start against 3.0d's end (200 games each): each seat under its own settings 101-99, the same settings on both seats 102-98. Pre-start 20261214_2356: replays, dry run and two full-size updates passed; the check after them 109-91. Two updates: 5,789 and 7,266 steps a second; host memory peak 63 GB used, 37 GB swap; the critic 0.509 then 0.605 (mark passed at update 2); kept frames median 21 to 28; credit push 0.025 (weapon), 0.108 (fire) of the usual pay's; the price 0. At the start his mega share 0.456 to 0.480, red share 0.376 to 0.382 and contacts ahead per behind 0.99 to 1.00 are under the alarm levels 0.50, 0.40 and 1.15 (levels from the test run while it led): read those three as a fall from their own peak. Started 2026-12-15 00:42:54 (W-206).

## Marks with no machine test

`tools.toml`'s `wrong_if` lines: the sums (the mega plus the red armour as his target; damage dealt plus taken), the compounds (third-weapon
pickups with the check's win rate or rail shots), the trends (the pulled parts' distance, target changes against trips reached), the rail
on every map with a rail pad, and two marks of the run review that have no readout: shots a minute with the rocket launcher or the railgun
in hand (`summary.seats.he.weapons.shots_a_minute.<w>` is over all his minutes), and the click-fire copies against the real play on the
moments he does not fire (`d30g.options.fire.{real,copies}` are over all fire moments).

## What the session never does

Stop, resume or change the run; edit `run.toml`, the settings or the code. The stop at `until` or at 100 updates is the trainer's own; the
reaper ends the checks after it (up to 150 minutes for the end check) and then every process that names the run.
