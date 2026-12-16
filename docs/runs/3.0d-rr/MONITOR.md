# 3.0d-rr: what the monitoring session reads

For the session that says `monitor 3.0d-rr` (the skill `.claude/skills/monitor-run`). The run's numbers come only from
`python tools/run/readout.py --run 3.0d-rr ...` (the run folder `data/runs/duel_gru_3_0d_rr`, from `run.toml`); the alarms are `tools.toml`'s
`[[monitor.alarm]]` lines and its `wrong_if` lines, read by `tools/run/watch.py` and `tools/run/report.py`. This page says which paths answer
each line of the card's section 4 ("how he loses") and its "hand-set or assumed" table, and what is known before the start. It never
decides anything: a flag is the owner's to judge. The run has no pass or fail (the card): the record's trend from the update-0 baseline
and the readouts are the result.

## The run in one paragraph

3.0d's end made 3.0g-nc-shaped, with the lightning gun banned for his seats (`NO_LG` in his save's block), trains 80 updates (or until its
stop time) against 3.0d's end, frozen, in every match: he is always the even seat, 3.0d's end the odd one with its lightning gun. The pay
is 3.0g-nc's; the aim label and the click label are on as in 3.0g-nc. Checks against 3.0d's end: 200 games at update 0 (the start, before
any learning: 3.0d's end with the ban), 20, 40, 60, 80; 100 at 5 and 10.

## The alarms (tools.toml)

| Alarm | Path | Level |
|---|---|---|
| A check under 40% (rule 18; the baseline at update 0 is expected low) | `summary.win_rate` | under 0.40 |
| A crash | the watcher's own events TRAINER_GONE and TRACEBACK (`trainer.log`) | any |
| kl (the card: 3.0d's 0.026 to 0.038) | `kl` | over 0.05 |
| The ban broken in training / in a check | `d30rr.his_owns_lg_frames` / `summary.seats.he.fights.owns_lightning_frames` | over 0 |
| A 3.0g-nc alarm (the aim label, the click label, the memory caps) | `d30g.alarm_count` (names in `d30g.alarms`) | over 0 |
| The aim label's push on his memory capped on most minibatches | `d30g.mem.aim.capped_share` | over 0.5 |
| The click label's push on his memory capped on most minibatches | `d30g.click.mem.capped_share` (stage B's path) | over 0.5 |

## The card's section 4 and its paths

Per check: `summary.seats.{he,opponent}.fights.<...>` (`game/fight_readouts.py` fight_record, the maps pooled; his seat beside 3.0d's
end's). Per update: `d30rr.{his,odd}.<...>` (`teacher/train/metrics_rr30.py`: his seats, even, beside the league's, odd), the same names.

| The card's line | Path (after `fights.` in a check, after `d30rr.{his,odd}.` in an update) |
|---|---|
| Frags by weapon | check: `summary.seats.<w>.weapons.frag_share.<weapon>` (the kept weapon readouts) |
| Deaths by the weapon that killed | `deaths_by_weapon` (counts), `deaths_by_weapon_share` |
| Damage dealt and taken by weapon and by distance (under 500, 500 to 768, beyond 768) | `damage_dealt_a_minute.<band>.<weapon>`, `damage_taken_a_minute.<band>.<weapon>` (points a minute alive; the distance between the two at the hit) |
| 3.0d's lightning: time held, hit rate, its damage's share inside 768 | the opponent's (`odd` in an update): `weapons.lg.in_hand`, `weapons.lg.hit_rate`, `dealt_inside_768_share.lg` |
| His rockets, rail and plasma: in hand, shots a minute, hits (direct and splash for rockets) | `weapons.{rl,rg,pg}.{in_hand,shots_a_minute,hit_rate}`; `weapons.{rl,pg,gl}.{direct_hits,splash_hits}`; `weapons.{rg,lg}.hits` |
| Mega and red shares | `mega_share`, `red_share` (of the two sides' pickups); a check also `summary.seats.<w>.{mega_share,red_share}` (the kept ones) |
| The LG pad's pickups by each (and by him, for denial) | `lg_taken.{pad,pad_banned,dropped,dropped_banned,pad_a_minute}` (pad_banned: he took the pad under the ban and got nothing) |
| Contacts begun ahead for each begun behind | `ahead_per_behind` (`contacts`, `contacts_ahead`, `contacts_behind`): a contact begins when the two first see or hear each other within 2 s, ahead or behind by the stack (health plus armor) at that frame |
| His stack at death | `deaths_in_contact`, `stack_at_death_contact_start` (mean), `stack_at_death_bands.{under_100,100_149,150_199,200_up}`: his stack at the start of the contact he died in |
| Who starts the fights (first damage) and at what distance | `fights_begun`, `fights_begun_share` (his share of the fights begun), `first_damage_distance` (mean, units), `first_damage_bands.<band>`: a fight begins at the first damage between the two after 3 s without any (or since either died) |
| (the ban) He never owns the gun | `owns_lightning`, `owns_lightning_frames`, `holds_lightning_frames` (his: 0); an update's `d30rr.his_owns_lg_frames` |
| (the league) His opponent every update | `d30rr.league_opponent` (`anchor_30d_end.pt`), `d30rr.league_matches` (5040) |

The kept readouts beside them: `vs_anchor_kill_share` (his share of the frags against the league's opponent in training), the weapon
readouts `summary.seats.<w>.weapons.*`, `d30g.*` (the aim and click labels: `d30g.aim.*`, `d30g.mem.*`, `d30g.click.*`).

## The card's "hand-set or assumed" table: what shows each wrong

`tools.toml`'s `wrong_if` lines, read by the session at each check: kl far above 3.0d's from update 1 (the alarm at 0.05); rail's hit rate
(`summary.seats.he.fights.weapons.rg.hit_rate`) falling from update 30 while the aim label's budget stops it early
(`d30g.aim.{stop_turn,stop_pitch}`); one map far above the others (`summary.by_map`: an exploit); plasma rising in LG's place
(`summary.seats.he.weapons.frag_share.pg`, `fights.weapons.pg.in_hand`); the baseline's record differing much between dice (then 400
games).

## Known before the start

- The ban (tests/rr/test_no_lg.py, 12-15): never his at 600 lives' starts a seat under the live draw (the machine gun and the gauntlet
  alone: no one spawns with it) and under the two loadouts that hold it (dead today: the other seats got it 600 of 600), at 5,000 recorded
  moments of campgrounds on two matches (the other seats owned it 8,196 times), on the pad (taken, nothing his, no pay), on a dropped one;
  his "owns" input, the weapon rows' "owned", the weapon-key mask and the weapon after his key all refuse it.
- Off = identical (tests/rr/test_identical_rr.py, 12-15, against stage B's game): with NO_LG false, 2,000 frames on bloodrun and on
  campgrounds equal to the bit (inputs, actions, pay, done, info, about 1.98 million attribute hashes a map); with NO_LG true on his side,
  his side owned the gun on 0 frames, 3.0d's end's side on 1,733 and 1,915 of 2,000.
- The seats alike (tests/rr/test_seats_alike.py, 12-15): 3.0d's end against itself, the first side always even, 200 games: the even
  seat's share of the frags 0.509 (95% 0.486 to 0.533; 2,892 to 2,787). By map 0.436 (campgrounds) to 0.623 (cure, 95% 0.513 to 0.732:
  the one map of ten whose range leaves out 0.5).
- The tiny run (12-15, `data/runs/duel_gru_3_0d_rr_tiny`, 3 workers of 24 matches, one update at 576 steps): `league: 72 of 72 matches`,
  `league anchors: 1 (in 100% of the rollouts)`, the baseline check started before the first rollout (u245); his seats' frames owning the
  gun 0 of 39,686 alive (`d30rr.his.owns_lightning_frames`), the pad taken under the ban 83 times and a dropped one 3 times; 3.0d's end
  held the gun 0.42 of its time.
- Frames per update (12-15, full size: 30 workers of 168 matches, the run's settings, before stage B's click label): 576 steps (the card's
  1.5 x 384) ran the graphics card out of memory in the first update's learning (`data/runs/duel_gru_3_0d_rr_mem/trainer.log`); 480 steps
  ran two updates (`data/runs/duel_gru_3_0d_rr_mem480`): the card's peak 15.76 of 16.38 GB, host memory full (63.2 GB used, up to 41.6
  GB of swap), 6,676 then 8,956 steps a second (the second: 540 s an update; rollout 451 s, learning 225 s, overlapping), kl -0.0014 then
  0.0086, the league's opponent anchor_30d_end.pt both updates, his frames owning the gun 0. `run.toml` holds 480 (2,419,200 learner
  frames an update, 0.83 of 3.0d's).
