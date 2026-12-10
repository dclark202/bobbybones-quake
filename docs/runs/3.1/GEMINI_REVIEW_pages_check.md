# Gemini's review of the 3.1 pages: its claims about the code, tested (W-110)

Each factual claim of `docs/runs/3.1/GEMINI_REVIEW_pages.md` about the code, checked against the code path read for it. Verdicts
only: TRUE, FALSE, PARTLY (part right, part wrong: the wrong part is named). No design judgement. Claims that are design
arithmetic or opinion are marked "not a code claim" and not judged.

**Versions read (2026-12-09).** The review was written at 19:50. `game/spot_facts.py` 18:18 (unchanged since). `game/events.py`
20:38 (untracked, so no older copy exists: line numbers in the review point at an older version; claims were judged on 20:38).
`game/item_rows.py` was rewritten while this check ran (other workers, W-108): read whole at its 20:08 version, then at 20:39
(header only changed) and 20:40 (the pickup now goes through `events.perceives`, `ItemRows.pickup`). Where the two versions
differ for a claim, both are given; line numbers "(20:08)" are that version's. `tests/tables/test_item_rows.py` and
`test_events.py` changed at 20:44 (line numbers below are 20:44's). The design pages were all re-saved at 20:39 (lines moved by
about one; some stale text the review cites is gone, see F-12). Two small CPU reads were run (scratchpad scripts, the pinned
interpreter): `item_rows.counts` and `map_rows` on the ten maps.

**Measured row counts (item_rows.map_rows, ten maps):** map rows 23 to 32 (toxicity 23, furiousheights 25, aerowalk 26,
battleforged 26, hektik 27, lostworld 28, sinister 28, campgrounds 29, bloodrun 32, cure 32), plus 4 dropped-weapon rows = 27 to 36.
Rows of a kind the teacher has a target for (mega, red, yellow, RL, RG, LG pads): 6 to 8 a map; the other map rows: 15 to 25.
Ammo-box rows: 5 to 12 a map. Two pads of one kind: RL on aerowalk, battleforged, cure, furiousheights, hektik, sinister,
toxicity; yellow on bloodrun, furiousheights, lostworld, sinister, toxicity; none on campgrounds.

## F-01

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| The teacher's goal output is 17 wide: none, MH, RA, RL, RG, LG, YA, YA2, EN, H1..H8 | TRUE | `teacher/policy_shape.py:4` (`ACTION_DIMS[10] = 17`); `game/game_base1_aim.py:42-43` | As stated. (`teacher/torch_policy.py:35` is a docstring table; the tuple lives in `policy_shape.py`.) |
| With HOLD_TARGETS false, H1..H8 are scored -10000 | TRUE | `settings/game.toml:127`; `teacher/torch_policy.py:306-309`; `teacher/policy_shape.py:9` | The eight holding places' logits are replaced by `HOLD_OUT = -1e4` |
| 9 teacher targets are live | TRUE | as above; `game/game_setup_arena.py:344` | 17 - 8 = 9; on a map without a kind its target leads nowhere (`intent_gi` -1) |
| Two pads of a kind: the target goes to the pad nearest the player that frame | PARTLY | `game/game_targets_route.py:159-162` | Re-chosen every call, but by the shortest way in seconds from his standing point (`T_[gs_][:, node].argmin(0)`), not straight distance |
| Two rocket launchers on Campgrounds | FALSE | measured (map_rows) | Campgrounds has one RL row. Hektik has two (TRUE) |
| A map has 33 to 54 grouped item + drop rows | FALSE | `game/item_rows.py` `map_rows` 109-130 (20:08), measured | 23 to 32 map rows + 4 drop rows = 27 to 36 |
| Only 8 or 9 rows match a live teacher target; 40 to 55 (about 42) rows are unmapped | FALSE | measured | 6 to 8 rows of a teacher kind; 15 to 25 other map rows, plus up to 4 drop rows |
| "all 9 to 24 ammo boxes" | FALSE | measured | 5 to 12 ammo rows a map. (The number 9 to 24 is the page's own: `TABLES.md:76`) |
| MELD.md 69-81: shares rescaled over the teacher's rows only; a row with no teacher target gets no share pull, and no hands pull when on top | TRUE (page text) | `docs/design/MELD.md:69, 79` | "the student's shares on those rows are rescaled to sum to one"; "Every other pad ... No: free from update 0 / No pull; pay alone" |
| HEAD.md speaks of "the teacher's 65 targets" | TRUE (page text) | `docs/design/HEAD.md:54, 78` | Both lines say 65; the code has 17 |
| An unmapped row is top on about 82% of frames at update 0 | not a code claim | - | Arithmetic on the row count above, which is wrong |

## F-02

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| spot_facts writes "no way" and "none on this map" as NaN | TRUE | `game/spot_facts.py:16, 391, 459-475` | NaN by design, also on live points |
| A point is live when reachable from a spawn | TRUE | `game/game_base3_route.py:58-81` | Points no spawn reaches are added to `dead` |
| Lost World: 1,178 / 1,178 live points NaN on fact 20 (no railgun); 11 live NaN on facts 16-19, 21, 23 | TRUE | `docs/runs/3.1/measure/spot_facts_build.log` (lostworld block) | 1178 of 1272 - 94 dead; 11 on each travel and spawn fact |
| Aerowalk: 641 / 652 live NaN on fact 17 | TRUE | same log, aerowalk block | 98.3% |
| Aerowalk: 1 live point NaN on facts 12, 16, 18-21, 23 | PARTLY | same log | 1 on 16, 18-21, 23; fact 12 (cover) has 3 |
| 9 of 10 maps (all but Campgrounds) have 1 to 12 live NaN on cover and travel / spawn | TRUE | same log | Cover 1 to 12; travel and spawn 1 to 11; Campgrounds 0 |
| `zone()` gives NaN for every zone on Lost World fact 20; almost every zone on Aerowalk fact 17 | TRUE / not counted | `game/spot_facts.py:555-561` | NaNs are dropped, an all-NaN zone stays NaN; on Aerowalk only zones holding one of the 11 points with a value get a number (zones not counted) |
| events.py fills every row with NaN and leaves unknown columns NaN on live rows; rel, rel_end NaN | TRUE | `game/events.py:144, 192, 377, 385-389` (20:38) | `r[:] = np.nan` then the row's own columns; places with NaN give NaN rel |
| item_rows leaves `way_s = 1e9` on live rows with `way_ok == 0` | TRUE | `game/item_rows.py:511-519` (20:08); `game/ways_between.py:27` | `NO_WAY = 1e9`; mask stays 1 on map rows. (The 641/652 is the spot facts' count; item rows use the same field, `WB.game_field`, not counted separately) |
| TABLES.md and BRAIN.md set no finite fill and validity flag | TRUE (page text) | `docs/design/TABLES.md`, `BRAIN.md` | No rule on NaN or sentinel values in either page |

## F-03

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| Only MH, RA, YA, GA and weapon pads make a pickup sound | TRUE | `game/game_step.py:240-241`; `server/seat.py:567-568` | Health, shards, bubbles, ammo: no `_hear`. A dropped weapon's pickup also sounds (`game/game_weapons.py:60`) |
| item_rows marks the exact pad of an unseen enemy pickup of a silent item, within earshot behind a wall: believed taken, age 0 | TRUE (pad and age); PARTLY ("exact") | 20:08: `game/item_rows.py:255-256, 292-305`; 20:40: `pickup`, `_perceive`, `_on_taken`, `game/events.py:114-123` | Every item, silent or not. 20:08: earshot is within `_evt_reach` (1,200; 1,000 while he fires the LG) of the item and the game's PVS rule. 20:40: `events.perceives`: within `_evt_reach` of the taker and `_hear1`. `know_at` = now (age 0). The believed time of a heard-only pickup is the true time less one normal draw of 0.75 s (`SM_ITEM_SD`), not exact |
| A shared sound (armor, weapon) still marks the exact pad in item_rows, while events.py writes the generic kind at the sound's place | TRUE | `game/events.py:85, 231-233` (20:38); item_rows as above | Events: `ITEM_ARMOR` / `ITEM_WEAPON`, weapon NaN, at `snd_pos`; item rows: the pad's own row. (The 3.0d game already does this for the route pads, `game/game_senses_hunt.py:138-149`, and its stack belief counts every heard health or armor pickup, silent ones included, `:427-433`) |
| item_rows has no reaction delay on heard pickups and heard returns | TRUE | 20:08 `:253-254, 264-267, 302-305`; 20:40 `_on_taken`, `_on_back` | Set on the pickup's / return's frame |
| events.py delays the enemy's perceptions by his reaction time (t_known = t + 0.100 s) | TRUE | `game/events.py:171-179, 201` (20:38); `tests/tables/test_events.py:178-180` | `_delay_s` from the game's own delay rows; 100 ms (`REACT_MS`) in the test |
| 50 health makes no sound (`_sound_kind` None), no meeting opens, yet an `ENEMY_TOOK` row (seen 0, item H50, place NaN) is written | TRUE | `game/events.py:126-132, 206-233` (20:38) | Written by design (docstring 209-211: "50 health, which makes no sound, the stack belief's rule"); no `_hear` call, so no meeting mark |
| "9 to 24 ammo boxes" | FALSE | measured | 5 to 12 ammo rows a map |
| On the real server minqlx does not expose unseen pad pickups; DEVIATIONS row 7 flags the route-only `_belief_update` as a server gap | FALSE | `server/seat.py:533-552, 562-569`; `DEVIATIONS.md:15` | The server reads every item's up state and return time each frame, calls `note_respawn`, and calls `note_take` for the player nearest within 120 units. Row 7 point (4) is that taker rule; it does not mention `_belief_update` |

## F-04

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| `read()` computes `ago` and the places turned to his current feet and yaw at read time | TRUE | `game/events.py:378-389` (20:38) | Every row's `ago`, `rel`, `rel_end` change with each call |
| A meeting's row is changed in place at its close (open, end place, seen_any, lasted, dealt, taken, weapon) | TRUE | `game/events.py:348-357` | As stated; the module calls it "the one later write" (55-56) |
| A meeting opened unseen keeps weapon NaN until it closes, 3 s after the last perception | TRUE | `game/events.py:334-335, 344-345, 355-356`; `settings/game.toml:56` | First sighting goes to `m_w`, written into the row only at the close; `MEET_GAP` 3.0 s |
| The close's columns appear with no reaction delay | TRUE | `game/events.py:348-357, 379` | The mask reads the opening's `t_known` only |
| A rollout is 384 frames (9.6 s) | TRUE | `settings/train30.toml` `steps = 384` | |
| TABLES.md 176-177 against BRAIN.md 38-39, 94 | not a code claim | - | |

## F-05

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| A dropped RL, LG or RG pays `BIG_PICK_SEQ = (0.10, 0.06, 0.05)`, zero-sum, booked to "drops" | TRUE | `game/game_weapons.py:65-75`; `settings/game.toml:28, 190`; `game/game_pay.py:314-317` | By order in a life, `SMALL_ZERO` on; into reward and `r_long` |
| fight22 puts "drops" in "other", in none of ITEMS, FIGHT, WIN | TRUE | `teacher/fight22.py:38-41, 49-50` | |
| "rail" is `RAIL_FAR_PAY = 0.2`, at `game_pay_combat.py:61-75` | PARTLY | `settings/game.toml:231`; `game/game_weapons.py:126-155`; `game/game_pay.py:194-196` | Value right; the code is `game_weapons._rail`, booked in `game_pay.py` (`game_pay_combat.py:61-75` is the pre-aim line check) |
| fight22 puts "rail" in ITEMS | TRUE | `teacher/fight22.py:38-39` | |
| "rail" is not in `r_long` and stays in the 0.999 value | TRUE | `game/game_weapons.py:150-152`; `teacher/train/ppo_prep30.py:96-101` | Rail adds to reward only; `b_rew` (all pay) feeds the 0.999 value. (The exclusion is made by the game, not at `ppo_prep30.py:108-111`) |
| `pol.v` predicts all pay at 0.999 | TRUE | `teacher/train/ppo_prep30.py:96-101`; `teacher/train/rollout30.py:178`; `settings/train30.toml:139` | `b_rew` = the frame's whole reward; half-life 17.3 s |
| LeverNet `Vb_[:, 0]` predicts 8-frame sums of the fight part at 0.9998^8 | TRUE | `teacher/train/aux_fight30.py:41-46`; `teacher/head2.py:47` | `pay[..., 1]` summed over 8 frames, gamma `H2L["gamma"]` ** 8 (0.9998 by head2's own text; the save's layout not opened); half-life 86.6 s |
| `head2.v` discounts WIN at 0.9998 | PARTLY | `teacher/train/rollout30.py:46-47`; `settings/train30.toml:50, 119`; `ppo_prep30.py:246-248` | `head2.v` learns items + 0 x fight + 1.0 x win at 0.9998: items and win together, not win alone |
| `pol.v2[..., 1]` (r_long at 0.9998) includes "drops" and excludes "rail" | TRUE | `ppo_prep30.py:106-114`; `game/game_weapons.py:70-74, 150-152` | |
| Hands lam 0.98; head2 lam 0.998 | TRUE | `settings/train30.toml:146, 61` | Look-ahead 1/(1 - gamma x lam): 47.7 frames (1.19 s) and 454.6 frames (11.4 s); the review's 1.25 s and 12.5 s are 1/(1 - lam) |
| The 0.9998 advantage is throttled so its RMS never exceeds `long_cap = 0.5` of the 0.999 one | PARTLY | `teacher/train/ppo_prep30.py:115-118`; `settings/train30.toml:149` | Cap 0.5 right; the measure is the mean absolute gap (mean abs of long minus short advantage / mean abs of the 0.999 advantage), not RMS |
| Half-lives: 0.999 is 17.3 s, 0.9998 is 86.6 s at 40 frames a second | TRUE | arithmetic | ln 2 / -ln(gamma) frames / 40 |

## F-06

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| `members_up` is the count believed up, 1 or 0 on a single item | TRUE | `game/item_rows.py:80, 421-422` (20:08) | |
| `worth` scales by members believed up for groups only; single items ignore the belief | TRUE | `game/item_rows.py:431-435` (20:08) | `amount = val x (n_up if len(ids) > 1 else 1)` |
| `drop_left` counts down the believed seconds left | TRUE | `game/item_rows.py:387-389, 469` (20:08) | |
| The tests never check `worth` on a believed-taken single item | TRUE | `tests/tables/test_item_rows.py:468-504` (20:44) | Every `worth` case has the item up |
| TABLES.md gives worth, "how many are there" and the dropped weapon's time left to All | TRUE (page text) | `docs/design/TABLES.md:90, 98, 99` | |

## F-07

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| LG_DEAF shrinks earshot from 1,200 to 420 units | FALSE | `game/game_senses_hearing.py:114-118, 120-127`; `settings/game.toml:45-48` | Event sounds: 1,200, or 1,000 (`LGD_FIRE_EVT`) while he fires the LG; footsteps 700 with the LG in hand, 500 firing it |
| The teacher's 90 s race readout learns from detached float16 states in a ring, gradient to the readout only | TRUE | `teacher/control.py:8-12, 89, 104` | |
| Rollouts are 384 frames (9.6 s) | TRUE | `settings/train30.toml` | |

## F-08

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| The teacher keeps the brain's answer in map coordinates and turns it to his facing every frame | TRUE | `teacher/btoken.py:3-7, 143-170` | |
| The teacher's brain runs tanh(Linear) on each frame, then mean and max over the 8 | TRUE | `teacher/belief.py:52-54, 77-82` | |
| "hit came from" sin and cos are signed, -1 to 1, 0 on frames with no hit | TRUE | `game/inputs_decl_own.py:359-360`; `SPEC.md:429-430` | A raw max over 8 frames then drops a negative one-frame value |
| `MAX_YAW_SPEED` 1,200 deg/s, 30 deg a frame | PARTLY | `SPEC.md:1611` | The value is `TURN_CAP = 30.0` a frame; no constant of that name |

## F-09

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| `WALK_NO_JUMP` lets the jump go wherever walk is drawn, before the finger locks, in the step and in `keys_will_play` | TRUE | `game/game_base2_keys.py:227, 239-246`; `game/game_keys.py:197-201`; `game/keys_will_play.py:61` | So of 54 drawn bodies 45 different ones can play (3 x 3 x 5) |
| A reversal plays one frame of "none" | TRUE | `game/game_keys.py:102-104` | |
| "even when all movement fingers are unlocked (hold >= 3)" | FALSE | `game/game_base1_const.py:190`; `game/game_keys.py:50-55` | A finger is ready at hold >= 4 frames (`FINGER_HOLD`), and a key token is needed |
| Crouch and walk share the little finger | TRUE | `game/game_keys.py:105-111` | |
| Fire locked 4 frames (`FIRE_HOLD`); the weapon key held 4 frames | TRUE | `settings/game.toml:111`; `game/game_keys.py:84-87, 112-117` | |
| Weapon key "none" and "the weapon in hand" play the same | TRUE | `game/game_keys.py:146-149` | |
| `KS_HEADS = (0, 1, 2, 5, 6, 7)` | TRUE | `teacher/torch_policy.py:121`; `game/game_base2_keys.py:261` | 3.0d's mask covers fire and the weapon key, every frame (`game/game_keys.py:133-165`) |
| `aim_add` reads z and the 11 played-key numbers, no weapon key | TRUE | `teacher/train/move_aim.py:6-9, 60` | |
| The 11 are "9 one-hot keys + walk + ground" | PARTLY | `game/keys_will_play.py:29, 68-77` | 9 one-hot keys + walk off / walk on; no ground |
| `fire_add` reads z, the 11, and the turn and pitch drawn | TRUE | `teacher/train/move_aim.py:8-9, 64` | |
| Zoom is set to 0 for every network seat | TRUE | `game/keys_will_play.py:62-63`; `teacher/torch_policy.py:304-305` | |

## F-10

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| A zone's "best" of hazard (fact 22) is its max | TRUE | `game/spot_facts.py:109-110, 554-561` | |
| BEST_MIN holds facts 12, 16-21, 23 | PARTLY | `game/spot_facts.py:109-110` | 16-21 and 23; fact 12 (cover) is not in it |
| "seen from" (fact 24) best is its max | TRUE | same | |
| The zone test branches on `SF.BEST_MIN` | TRUE | `tests/tables/test_spot_facts.py:129` | |
| Item sight: eye (+26) to `item_pos`, which sits 15 units off the floor | TRUE | `game/spot_facts.py:417-427`; `game/game_base1_const.py:138`; `game/game_setup_arena.py:209-217` | Dropped with a 15-unit box |
| ... requiring `frac >= 1 - 1e-4` | FALSE | `game/spot_facts.py:41, 426` | `CLEAR = 0.999` |
| ... out to 8,192, where the game's item sight stops at 1,500 and 24 units short | TRUE | `game/spot_facts.py:37, 426`; `game/game_inputs.py:65-72`; `game/item_rows.py:321-326` (20:08) | |
| `game_pay_items` lifts the item 16 units | TRUE | `game/game_pay_items.py:211` | |
| Player sight: 8,192 to origin + 4, where the game uses 4,000 to origin + 8 | TRUE | `game/spot_facts.py:37, 160, 174`; `game/game_senses.py:112-115`; `game/game_base1_aim.py:19-20` | The game's 4,000 is a literal; no `SIGHT_DIST` constant |
| `fall_drop` (256) ignores water and no-damage surfaces | TRUE | `game/spot_facts.py:199-212, 302-316, 330-352`; `BACKLOG.md:21` (B-16) | Box traces with `MASK_PLAYER` only |
| It also cuts off safe escape drops (fact 15) | FALSE | `game/spot_facts.py:345, 442-457` | `fall_drop` is read only by the hazard cells (fact 22); fact 15 and the ways do not read it |
| W-100 decided B-16 is fixed | TRUE | `WORKLOG.csv` W-100 | "fall damage honours water and cushioned surfaces" |

## F-11

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| `_in_lead` holds "the floor under the meeting point lies below it by" | TRUE | `game/inputs_groups.py:257`; `SPEC.md:2069` | |
| `_in_lead` holds the distance to the splash surface along the shot line | FALSE | `game/inputs_groups.py:248-262` | Its 6: turn error coarse and fine, pitch error coarse and fine, flight time, floor below |
| Lead is computed only while the enemy is seen | TRUE | `game/inputs_groups.py:191-193` | `shown = F.visible & ...` |
| The teacher's brain reads columns 0 to 683, the rocket-aim inputs 663 to 682 among them | TRUE | `teacher/train/inputs_30d.py:7-9`; `SPEC.md:2304-2323` | `N_BRAIN = 684` |
| Projectiles: 8 fixed slots, 6 the enemy's and 2 his own | TRUE | `SPEC.md:99-196` | |
| "dir" is live at 0.25 and reaches the hands through the brain's token | TRUE | `settings/train30.toml:114`; `teacher/btoken.py:20` | |
| "appear" (under 1, 1-3, 3-6, over 6 s) is a live lesson | TRUE | `teacher/ahead.py:10, 33-34, 57-58`; `settings/train30.toml:10` | `ahead = "default"`: appear 0.25 |
| con2, con5, idie5/10, hedie5/10 are the tracker's lessons | TRUE | `teacher/tracker.py:14-15`; `teacher/train/aux_track30.py:167` | The tracker learns every update (per-output weights not read) |
| The fight labels count only frames within `FIGHT_PRE` = 1.0 s of damage | TRUE | `game/game_base3_instr.py:274-283`; `settings/game.toml:273`; `game/game_truth.py:338-342` | (At line 338, not 392) |
| `TRACK_OWN` leaves out HMG and MG | TRUE | `game/game_base3_instr.py:213`; `game/game_truth.py:208` | rl, rg, lg, pg, gl, sg (gauntlet out too) |

## F-12 (code claims only)

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| The event list is 256 rows | TRUE | `game/events.py:73` (20:38) | |
| Item rows: 29 to 50 map rows + 4 = 33 to 54 | FALSE | measured | 23 to 32 + 4 = 27 to 36 |
| A FRAG row carries the killer's own place, a DEATH row the victim's | TRUE | `game/events.py:262-264` (20:38) | Each at the row owner's own place |

The page rows of F-12 were not judged: the pages were re-saved at 20:39, after the review. In them now: no "last 64 events" in
MELD.md or TABLES.md; Open #4 is marked closed (`MELD.md:299-300`); BRAIN.md gives item rows as "23 to 32 a map" (`:22`).

## F-13

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| Column 263 "zoomed in" is always 0 and 265 "zoom finger free" always 1 for a network seat | TRUE | `game/inputs_groups.py:42-44`; `game/game_setup.py:111`; `game/game_keys.py:119-123` | Zoom never acts; its hold is reset to 99 and only grows |
| Column 512 duplicates column 234 | FALSE | `SPEC.md:1858, 1875, 2153` | 512 is "damage he dealt the enemy since the enemy's spawn (second copy)", a copy of 217; 234 is "enemy firing now" |
| Columns 903 to 906 (enemy way) are read by neither network | PARTLY | `teacher/train/inputs_30d.py:5-6, 12`; `SPEC.md:2544-2547` | No first layer reads them, but they feed the trainer's guessing lesson and the rule fade; they are the believed place, not a way |

## F-14

| Claim | Verdict | File:line | What the code does |
|---|---|---|---|
| W-077: 3.0d's end beat 3.0c's end 171-29 (85.5%) | TRUE | `WORKLOG.csv` W-077 | Each seat under its own settings; 175-25 in 3.0c's game |
| 3.0c played with HOLD_TARGETS true, AIM_DICE_MEMORY_MS 0, ENEMY_WAY false | TRUE | `WORKLOG.csv` W-077 | |
| STATE: update 40 went 128-72; the end 172-28 | TRUE | `STATE.md:10` | |
| MELD.md:142 proposes a save from the middle of 3.0c's run | TRUE (page text) | `docs/design/MELD.md:142` | |

## Section 2's table

| Row | Verdict | Where judged |
|---|---|---|
| spot_facts NaN on live points (100% Lost World fact 20, 98.3% Aerowalk fact 17, 1 to 12 a map) | TRUE | F-02 (one detail PARTLY: Aerowalk cover 3, not 1) |
| `BEST_MIN` leaves hazard out: best = max | TRUE | F-10 |
| The zone test reads `SF.BEST_MIN` | TRUE | F-10 |
| Sight mismatch: item 15 u off the floor, 8,192 against 1,500 and 24 short; players 8,192 to +4 against 4,000 to +8 | TRUE, except "frac >= 1 - 1e-4" FALSE (0.999) | F-10 |
| `fall_drop` treats water and cushions as falls | TRUE | F-10 |
| item_rows: behind-wall per-pad belief for silent and shared-sound pickups, 0 ms delay | TRUE on pad, silent items, age 0 and delay; PARTLY on "exact": a heard-only pickup's time carries one 0.75 s draw | F-03 |
| `worth` group-only belief; no test of a believed-taken single item; `way_s` 1e9 on live rows | TRUE | F-02, F-06 |
| events: NaN in live rows; 50 health row with no sound; weapon written only at the close; close with no delay | TRUE | F-02, F-03, F-04 |

## Where the review is wrong about a page's own text

- `DEVIATIONS.md:15` (row 7): the review says it "already flags route-only `_belief_update` as a server gap". It does not;
  its point (4) reads "an item's taker is the player nearest it within 120 units when it goes down".
- The review's "9 to 24 ammo boxes" is the page's own number (`TABLES.md:76`: "The ammo boxes, 9 to 24 a map"), not the
  code's: the game makes 5 to 12 ammo rows a map.
- Line numbers in HANDS.md, BRAIN.md, HEAD.md moved by about one when the pages were re-saved at 20:39; the quoted text
  matches (HEAD.md "65 targets" at 54 and 78; HANDS.md 54 bodies at 43, "A locked finger" at 51, the teacher's aim and fire
  "worked out for the body and weapon the student played" at 66; MELD.md "27 odds with walk summed out" at 297).
