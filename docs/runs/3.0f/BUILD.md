# ANSWERS to the numbered questions below (the design session, 2026-12-12, W-165)

Each is a hand-set choice of the design session unless marked "owner"; each goes in the card's hand-set table with what would
show it wrong. The owner has been told of 3, 16 and 17 (W-165).

1. **Both.** Each signal's term is gated per output as PPO gates: where that output's own chance ratio against the played
   odds has already moved past 1 plus or minus the trainer's clip in the direction the signal pushes, the signal's gradient
   on that frame is zero. And the size of the signal's whole gradient is capped (2).
2. **The cap:** a signal's gradient norm on the scores of the outputs it trains, over the minibatch, is at most 3 times the
   norm of the usual pay's whole term on those same scores over the same minibatch; scaled down to the cap when above it.
   One number for every signal, hand-set.
3. **A signal's gradient reaches the new parts and the old part that makes that output's scores, and stops at his memory**
   (the memory is read detached by every counterfactual term). His memory, encoder and attention keep learning from the usual
   pay only. Reached, each with a pull toward where it started (not toward zero), weight as the click trigger's: the chooser,
   the triggers, the movement-and-aim part's heads and their rows, the side part's reading layers, and for the dodge the
   movement part's gate and motor layer (not the movement network itself). Why: the owner wants no risk of a signal blowing
   up, and the second review (G-02) names the shared memory as what a strong per-frame signal would corrupt. Shown wrong if
   the signals lead and play does not move: then the memory is the bottleneck and is opened next run.
4. **The alarm:** a signal's term is scaled down by the cap in more than half the minibatches of an update; or its push is
   under a hundredth of the usual pay's (it is not teaching).
5. **The old weapon scores' weights are held (no learning) while their share fades from 1 to 0 over updates 1 to 25.** At
   update 26 the rows are taken out of the network and out of his saves (rule 7); the weapon key's scores are the chooser's
   alone from then.
6. **The step is commanded on the first frame; the second and third frames command nothing.** Noise: the noise he drew on the
   first frame; none on the two after. "Where the enemy truly is then": his place at the third frame's first substep.
7. **0 or 1,** as for instant weapons: the settled view's line through the enemy's box placed at the true meeting point; for
   rockets also within 30 units of the floor point under it; a clear line from the eye.
8. **The dodge.** (a) A combination's cost is counted against the played one's; the scale is the chooser's (damage / 25).
   (b) His real yaw and pitch of those four frames. (c) The enemy's real shots are fixed; a hit on an alternative path costs
   its damage and applies no knockback. (d) As S2 measures: slots of their own if players do not touch in the movement code,
   else backup and restore; S2 reports the cost before S5 uses the label.
9. **From his belief:** the brain's predicted margin at the fight's end he lost, by the ledger's definition of a fight.
10. **No label** for a reading whose arrival lies past the rollout's end. The label's price is the same fading average fed by
    2a's truth.
11. **The weapon in his hand: the spread the game drew. Another weapon: the mean.**
12. **The enemy's box,** at the arc's landing.
13. **By the code's existing conventions:** the side part one layer of 64 per kind of row, pooled, to the memory's 256; the
    chooser's hidden width 64 (the aim head's); the every-frame part 128 wide at the part's learning rate; the new readouts
    at their neighbours' widths and lesson weights. The builder says each number in its report.
14. **Where he next appears and his place in half a second:** `teacher/ahead.py`, a new horizon and a direction output (its
    layout changes; S3's per-network layouts carry it). **The rest** ("shooting at me", "in view and turned toward him", the
    damage each way, the margin, "out of ammo"): the item picker's tracker (`teacher/tracker.py`), beside the health, armor
    and who-dies-first it already holds.
15. **In:** the count of the enemy's shots seen or heard by weapon within each brain tick, as a brain input (zero weight at the
    start).
16. **Accepted (owner's standing rule: no back compatibility; only 3.0c's and 3.0d's ends and later play here).** A 3.0e save
    no longer plays as it trained. The local 3.0e play-test image is already built and unaffected.
17. **W-083 binds the teacher's block too (owner 12-09: "this forces the head to decide and pass that decision to the
    hands").** The item columns (timers, the race, the route times the item picker lacks) go to the item picker and the fight
    lever only. The block the hands' parts and his memory read holds no item timer.

**S0 (the deletions) runs after S1 and S3 land,** not before: both are already building (started 17:35 from the design
session's briefs) and S0 touches the same settings and names.

---

# 3.0f: the build plan

**Status: written 12-12 (W-164) from the card (`docs/runs/3.0f/CARD.md`, decided; the owner's go to build) and the code as it is
on `main` at commit de0e2de9.** Each stage below is one Opus worker's job. A stage names the files it changes or adds, every array
or table it hands to another stage (its name, shape, type, who writes it, who reads it, where the learner keeps it), what must stay
equal to the bit and how that is shown, the tests of its names (rule 8), its "off = identical" proof (rule 20), what it deletes
(rule 7), and what "done" is. Nothing here starts a run, a check, a server or a job on the graphics card: the three tests of rule 20
and the 200-game start check are run only on the owner's word (S6).

Where the card is not precise enough to build, it is a numbered question just below; a stage that meets one stops at it and the
design session answers. Nothing in this file answers them.

## Questions for the design session

1. **"Its own clipped step" for a signal that is not a ratio** (card 2i, point 1). The weapon, fire-or-hold, aim, freelook and
   dodge signals are all-action terms (the expected answer under his odds), not a ratio of new to played odds as the usual pay is.
   What is clipped: (a) as PPO clips, each output's own chance ratio against the played odds, the signal's gradient set to zero
   where that ratio has already moved past 1 plus or minus the clip in the direction the signal pushes; (b) the size of the
   signal's gradient; (c) both? With the trainer's clip (`ctx.clip`) or a width of its own?
2. **The cap against the usual pay** (2i, point 2). Its values: none proposed for any signal. And what "the usual pay's push on the
   same output" is measured as: the gradient of the whole usual-pay term on those outputs' scores, or of its reduced share on the
   frames the signal leads (0.15 for the aim, 0.2 for the weapon); over the minibatch, or frame by frame?
3. **Which parts each signal's gradient may reach** (2i, point 3; 3f). Only the new parts (the chooser, the triggers, the
   movement-and-aim part's heads, the side part's reading layers), with his memory read detached; or also his memory (the encoder,
   the attention part, the GRU) and the hands' output rows (`pi`), which pay no size cost or decay today (Adam without decay,
   `teacher/train/setup_net30.py:202`; 3.0e's kept items 5 and 16 took the decay off the weapon-key and target rows)? The rule
   says every part a signal trains pays a cost or a decay. For the dodge the card has the gradient reach the movement part's gate,
   its motor layer and the movement network itself (card 2e): what do those pay? A decay toward zero would close the movement part
   by the decay alone, so it would be a pull toward where each started, as the click trigger's.
4. **Each signal's alarm line** (2i, point 4): none proposed.
5. **The old weapon scores' fade** (3a). Do their weights keep learning while their share fades from 1 to 0 (the brief of W-164:
   "faded out, not frozen"; Gemini's G-07: frozen and faded)? After update 25 they are rows at a share of zero, a part switched off
   and kept (rule 7): taken out of his saves at the run's end, or a `DEVIATIONS.md` row until the meld?
6. **The aim's three settled frames** (2c). What his hand is commanded on the second and third frames (the step held, or no
   command), and the noise on them (the noise drawn on the first frame only and none after; or Gemini's spread worked out
   analytically)? Is "where the enemy truly is then" his place at the third frame's first substep (when an instant shot from the
   settled view would leave)?
7. **The aim's "hit" for rockets and plasma** (2c). The settled view's line through the enemy's box placed at the true meeting
   point, and for rockets within 30 units of the floor point under it, with a clear line from the eye: a 0 or 1 as for the instant
   weapons? Or graded by the splash's fall-off?
8. **The dodge's details** (2e). (a) Its scale (none proposed), and whether a combination's cost is counted against the played
   one's. (b) His view over the four frames: his real yaw and pitch of those frames (known after them) or held as at the first.
   (c) The knockback of the enemy's real hits on the alternative paths: applied, or not. (d) How the alternatives are stepped: the
   game keeps one movement world a process with a fixed number of player slots (`game/qsim.py`: "One World per process"); the
   alternatives need either slots of their own (do players in the movement code touch each other?) or the world's backup and
   restore once per combination. Its cost is measured in S2 before anything is decided on it.
9. **The stack he was short by, as an input** (2g, 3e). The margin is the truth (the enemy's lethal stack at the fight's end). An
   input must be what he could know (rule 12): his belief of the enemy's stack at the fight's end (the tracker's health and armor),
   or the brain's predicted margin? "A fight he lost" by the ledger's definition (2h)?
10. **The weapon price's learning label** (2f). "The pad could have been reached before the enemy took it" needs the game's future
    up to his travel time, often past the rollout's end (384 frames, 9.6 s): a reading whose arrival lies past the end gets no
    label? And the price in the label: the same fading average as the input, fed by 2a's truth (finished 1.5 s late) in place of
    the every-frame part's estimates?
11. **The reload's spread in the counterfactual's readiness** (2a, 2b). The game draws a spread after every slow shot
    (`game/game_weapons.py:341-344`, `RELOAD_JITTER`). With no draw allowed, a counterfactual weapon's next ready frame uses: no
    spread, its mean, or for the weapon in his hand the spread the game actually drew?
12. **The grenade's crossing in 2a.** Its aim point is the arc's; no crossing box is defined (Gemini's G-10 named only the rocket's
    floor point). The rocket's 30 units? The enemy's box?
13. **Sizes nobody has set:** the side part (its layer over each kind of row; its output is added to the memory's input, 256), the
    chooser's hidden width, the every-frame part's width and learning rate, the new brain readouts' widths and lesson weights.
14. **Where the new brain readouts live** (card 4). The direction to where he next appears and his place in half a second: a new
    horizon and part of `teacher/ahead.py` (its layout changes) or a module of their own? "He is shooting at me", "in view and
    turned toward him", the damage each way, the margin, "out of ammo": in the brain's own readout (`teacher/track.py`, trained with
    the brain) or the item picker's tracker (`teacher/tracker.py`, `head2.trk`, its own optimizer, `aux_track30.py`)?
15. **Gemini's remainder of F-08:** a count of the enemy's shots seen or heard by weapon within each brain tick, as a brain input,
    so the brain's pooling of 8 frames does not drop rapid lightning and machine-gun shots from the ammo belief. Not in the card:
    in or out?
16. **3.0e's saves after the deletions.** With `ROCKET_INPUTS_OWNED` and `LG_PG_IN_GAME` deleted (to `RETIRED` in
    `game/settings_30c.py`), a 3.0e save plays with the rocket inputs in hand only and lightning in every game: not as it trained.
    Accepted (only 3.0d's end and later play here), or must 3.0e's saves stay playable as trained? (The 3.0e play-test server's
    image is built and not affected.)
17. **The item timers and the hands.** TABLES.md section 1 (W-083, W-110): "only the head and brain see the timers ... nor do the
    hands see an item column that counts or times a belief". The card (W-158, G-09) has every part read the whole situation block,
    which now holds the seven items' believed seconds until back, and the side part's output enters his memory (the hands'). Does
    W-083 bind the teacher's block in 3.0f (the item columns to the item picker and the fight lever only), or only the meld?

## How this plan writes an interface

- **An array the game makes** is an attribute of the game set by `observe()` (as `wrows`, `waim`, `tabsent` today), shipped by
  each worker through its shared-memory slot by name (`teacher/train/rollout30.py:27` `SHM_FIELDS`, `setup_layout30.py:118-125`,
  `worker30.py:116-120, 156-163`), gathered in seat order (`rollout30._gather`), and read by the checks and the server from the game
  itself. Shapes are per frame: `n` = the game's seats.
- **A label made after the fact** is kept by the game in a queue of open windows and, when finished, written into a per-frame
  array of finished labels with the age (frames ago) of the frame it belongs to; the trainer places it at that frame of the
  rollout. A label whose frame belongs to an earlier rollout is dropped (the card: the last 1.5 s of a rollout carries none).
- **What the learner keeps** is a tensor on the host of shape `[T, N, ...]` (T = 384 frames, N = his seats, 10,080 at 30 workers
  of 168 duels), made in `teacher/train/rollout_step30.py` (`init_rollout_state`, as `rs.b_wrow` at `:220`), handed to the learner
  in the rollout's result dict and read in `ppo_prep30.py` (as `u.B_WROW`, `:199`). Anything the network reads is stored exactly as
  read (half precision where the inputs are), so the learner's log-chances equal the played ones (the trainer's own check,
  `d30.played_vs_learner_logp`).
- **Tables are read by name.** Every table's columns are declared once (table, name, what it holds, unit, range, sense, who reads
  it), and a save records the tables' name and columns; a network refuses tables whose columns are not its own, by name (as
  `teacher/train/draw30.py:67-75` does for the weapon row today). The flat input list stays 3.0e's ("30e", 918 inputs). The tables'
  list is named "30f".
- **Every cell that can be unknown has a "known" flag beside a finite value** (`docs/design/TABLES.md` section 1). A test packs
  every table on the ten maps and finds every number finite.

## The stages at a glance

| Stage | What | Main files | Needs | Can run beside |
|---|---|---|---|---|
| S0 | Deletions (rule 7) | `game/lgpg.py`, `game/game_pay.py`, `game/game_weapons.py`, `game/game_inputs_belief.py`, `game/game_seats.py`, `game/settings_30c.py`, `settings/game.toml`, `settings/train30.toml`, `teacher/train/save30.py`, `pre_rollout30.py`, `worker30.py`, `setup_league30.py`, `metrics30.py`, `metrics_tail30.py`, tests | - | Nothing (it touches both sides) |
| S1 | `game/` tables | `game/weapon_rows.py`, new `game/enemy_rows.py`, new `game/situation.py`, `game/game_inputs_belief.py`, `game/game_senses_sight.py`, `game/game_senses.py`, `game/inputs_declared.py` (declarations), `game/game_weapons.py` (`fire_ready`) | S0 | S3 |
| S2 | `game/` counterfactual labels and brain truths | new `game/cf_weapon.py`, `game/cf_fire.py`, `game/cf_aim.py`, `game/cf_dodge.py`, `game/cf_price.py`, `game/ledger.py`; `game/game_step.py` (the hooks), `game/game_base3_instr.py` (truth columns) | S1 | S4 |
| S3 | `teacher/` loading | `teacher/policy_check.py`, `teacher/torch_policy.py` (layouts per network only), `teacher/policy_shape.py`, `teacher/train/save30.py` (tables' name), `teacher/train/move_aim.py` (version 3 accepted), `checks/torch_seats.py` (load) | S0 | S1 |
| S4 | `teacher/` network | new `teacher/side30f.py`, new `teacher/seat30f.py`, `teacher/torch_policy.py` (`step`), `teacher/train/move_aim.py` (version 3), `teacher/train/draw30.py`, `teacher/head2_torch.py`, `teacher/head2.py`, `teacher/fightnet.py`, `teacher/track.py`, `teacher/ahead.py` or a new module (question 14), `teacher/tracker.py` | S1 (column names), S3 | S2 |
| S5 | The learner | new `teacher/train/cf_loss30f.py`; `teacher/train/ppo_epoch30.py`, `ppo_loss30.py`, `ppo_prep30.py`, `rollout_step30.py`, `rollout30.py`, `worker30.py`, `setup_layout30.py`, `setup_heads30.py`, `setup_net30.py`, `settings30.py`, `aux_track30.py`, `aux_fight30.py`, `metrics_build30.py`, `metrics_tail30.py`; `settings/train30.toml` | S2, S4 | Nothing |
| S6 | Checks, server, start, run files, docs | `checks/torch_seats.py`, `checks/run.py`, `checks/d30_readouts.py`, `server/seat.py`; new `teacher/train/make_start_30f.py`; `docs/runs/3.0f/run.toml`, `tools.toml`, `START.md`, `CARD.md` (the monitoring section); `SPEC.md` (by `tools/spec_writer.py`), `DEVIATIONS.md` | S5 | Nothing |

S1 and S3 touch no file in common; nor do S2 and S4. Every other pair is in order. Each stage commits its own files with its own
`WORKLOG.csv` row, and runs only tests sized to minutes (rule 20's three tests and the start check wait for S6 and the owner).

## S0. The deletions (rule 7)

The card's "dropped from 3.0e" and the dead charges, deleted, not set to a neutral value. Every name below was found by search on
de0e2de9; the worker searches again before deleting and lists anything new in its row.

| What | Where (file: name or lines) |
|---|---|
| Games without lightning and plasma (3.0e card 1) | `game/lgpg.py`: the round's draw (`lgpg_round`, `lgpg_rng`, `no_lgpg_p`), `lgpg_off`, `lgpg_strip` and every reader; the weapon readouts keep the real game only (their "kind of round" dimension goes); `game/game_setup_arena.py:404-405`; `settings/game.toml` `NO_LG_PG_P` (:165); `settings/train30.toml` `no_lgpg_p` (:133); `teacher/train/pre_rollout30.py:61-63, 133`; `teacher/train/worker30.py:188`; `teacher/train/metrics_tail30.py:325`; `game/game_targets_route.py:206` (the lightning gun's route for a seat without it) |
| The per-player name `LG_PG_IN_GAME` | `game/game_seats.py:46, 166`; `game/duel_env_ffa.py:68`; `game/settings_30c.py:25` (moved to `RETIRED`, so an older save holding it is read and the name dropped); `settings/game.toml:130`; `teacher/train/save30.py:44, 48`; `game/inputs_weapon_choice.py:74` (the input "nearest lightning gun: exists" stays: it then says whether the map has one) |
| Lightning's damage pay cut (card 2) | `game/game_pay.py:171-175` (`lg_dmg_pay`, `lg_off`, `dealt_paid`: the damage pay is `dealt` again); `game/game_setup_arena.py:404`; `settings/game.toml` `LG_DMG_PAY` (:208); `settings/train30.toml` `lg_dmg_pay` (:134); the trainer's curriculum message's two values |
| The fixed opponents without lightning (card 3) | `teacher/train/setup_league30.py` (`keep_nolgpg_anchor`, the pool, the requirement at :180-181, the docstrings at :28-39, :74); `teacher/train/metrics30.py` (its use); `settings/train30.toml` `nolgpg_anchor_at`, `nolgpg_anchor_p` (:135-136) |
| The rocket inputs for an owned launcher (cards 6, 7 as built) | `ROCKET_INPUTS_OWNED`: `game/game_inputs_belief.py:9-15` (`rocket_ready` becomes "the launcher in his hand"), `game/game_seats.py`, `game/duel_env_ffa.py`, `game/inputs_declared.py`, `game/inputs_decl_world.py`, `game/inputs_groups.py`, `game/settings_30c.py` (to `RETIRED`), `settings/game.toml`, `teacher/train/save30.py:41, 48` |
| The rail target's lift (card 17) | `teacher/train/make_start_30e.py` (`rg_lift`, `--rg-lift`), `tests/e30/test_rg_lift.py`, `tests/e30/measure_targets_30e.py`'s lift output; `make_start_30e.py` itself is replaced by S6's `make_start_30f.py` (its conversion, `inputs_30e.start_from_30d` and `part_v2_from_v1`, is kept and reused) |
| The weapon-change charge (0.02 times 0) | `game/game_pay.py:42` and its `_ps("weapon_switch")`; `game/game_base1_const.py:141` `SWITCH_COST` (the stat `w_switch` stays: it counts switches) |
| The fire button's charge (0.003 times 0) | `game/game_weapons.py:346-351` and `_ps("fire_toggle")`; `fire_prev` (read by nothing else: `game/game_setup_arena.py:66, 89`, `game/game_weapons.py:322, 351`); `game/game_base1_const.py:251` `FIRE_TOGGLE_COST` |
| Their weight | `COST_FIRE_W`: `game/game_base1_weap.py:283-287`, `settings/game.toml:204` |
| Tests of the deleted names | `tests/e30/test_lgpg.py`; the deleted parts of `tests/e30/test_pay_30e.py`, `test_trainer_30e.py` (parts 1 to 3), `test_names_30e.py`, `test_inputs_30e.py`, `test_absent_mask.py`, `test_identical_30e.py` (it replays 3.0e's game: superseded by S1's replay), `tests/names/test_pay.py` (`COST_FIRE_W`), `tests/names/test_inputs_fight.py`, `tests/run_tools/test_card_reads.py` and `test_prestart.py` where they read 3.0e's schedules; `tools/spec_writer.py`'s entries |

**Must stay equal to the bit:** a game with 3.0d's end playing itself. 3.0d's game had none of these on (no rounds without lightning,
the pay at 1, the charges times 0, the rocket inputs in hand), so deleting them changes no number of its game.
**Proof:** the replay of `tests/e30/test_identical_30e.py`'s kind, rewritten as `tests/f30/test_identical_s0.py`: 3.0d's end
playing itself on two maps for 2,400 frames in this tree against the tree at de0e2de9 (checked out apart, as `tools/run/prestart.py`
does), every input group, action, pay, done flag and game attribute both have, equal. (The pay's split by term loses the two dead
terms; they are compared as absent.)
**Done:** every row of the table deleted, the search for each name empty outside `docs/runs/3.0e/` and the run records, the replay
passing, `tests/names` and the kept e30 tests passing, `SPEC.md` regenerated.

## S1. `game/`: the tables

What the card's section 1 asks of the game, in `TABLES.md` sections 4 and 5's form.

**Files.** `game/weapon_rows.py` (his rows for unowned weapons; "known" flags); a helper for the rocket's floor point by him, taken
out of `game/game_inputs_belief.py` (today made only for the seats `rocket_ready` allows, `:9-15`, and kept at `:98`, `:185`) into
a function both the rocket inputs and the rows call; new `game/enemy_rows.py` (the enemy's nine rows and the enemy block); new
`game/situation.py` (his own block and the items' small table, assembled in `observe()` after the groups); the fair records in
`game/game_senses_sight.py` and `game/game_senses.py`; `fire_ready` in `game/game_weapons.py`; every new column declared
(`game/inputs_declared.py` or a declaration file of the tables, with its reader).

**Interfaces** (all made by `observe()`, kept on the game, shipped by name):

| Name | Shape, type | Holds | Read by |
|---|---|---|---|
| `wrows` | `[n, 9, W_own]` float32 | His nine weapon rows: today's columns, now made for every weapon owned or not ("owned" one column); a "known" flag beside each cell that can be unknown | The side part (S4); the movement-and-aim part reads the row of the weapon that will be in his hand (as today) |
| `waim` | `[n, 9, len(AIM_RAW)]` float32 | The aim points' raw numbers, for every weapon (today: owned ones) | `draw30.after_turn_facts`; S2's counterfactuals |
| `erows` | `[n, 9, W_en]` float32 | The enemy's nine rows: the fixed columns (shared with `wrows`), then from his side: in the enemy's hand as last seen or heard and how old; his distance against its reach; its hit would kill him; the enemy reloading (on the row of the enemy's last shot's weapon, from `_in_enemy_shots`, `game/inputs_groups.py:172-175`); the enemy changing weapon (seen in view on this frame and the one before, the weapon differing, the same enemy life), with the switch time left. The brain's columns (believed owned, believed ammo) are filled by S4's seat runner | The side part |
| `eblk` | `[n, W_eb]` float32 | The enemy block: health, armor, total stack (as he believes them); believed distance; speed toward or away and across the view; seen now; seconds since **seen** (a clock of sight only); firing as seen or heard; height and which is higher; in the air; facing him | The side part |
| `oblk` | `[n, W_ob]` float32 | His own block: health, armor, stack; the four cover flags; the hand's state (`HandState.NAMES`' mv, hb, rev_wait, turn_dir, pad, pad_lift: 8); the slide (7); the chosen way's next step (3); the hitscan dodge facts (7); velocity and on the ground (4); the 16 close-wall rays; the 8 floor drops; the 16 lava or slime cells; the nearest enemy shell's seconds to pass and side; his ammo for the weapon in hand; the fire finger's time until free and fire held. Every one read from the game's own state as the flat group that holds it reads it (no second computation) | The side part |
| `iblk` | `[n, 7, W_it]` float32 | The seven route items (mega, red, rocket, rail, lightning, two yellow armors), a row each in `route_goal`'s order with a "this row exists" flag: travel time (`routes`), his believed seconds until it is back (his "taken how long ago" belief and the respawn time), known flags | The side part, read by the item picker and the fight lever (question 17) |
| `fire_ready` | `[n]` bool | A fire on this frame would leave with the weapon in his hand, by the game's own test (`game/game_weapons.py:324-328`: the reload lowered by a frame, then `<= 1e-4`, ammo, owned) | S4's draw (the click trigger), S5 (the fire mask) |
| `e_wpn_seen` (internal) | `[n]` int8, `[n]` float32 | The enemy's weapon as last seen in view, a shot seen or heard, or the hum within `HUM_RANGE` (`game/game_base2_pay.py:230`); its age; cleared at the enemy's death as he knows it | `erows`, `eblk` |
| `seen_only_t` (internal) | `[n]` float32 | Seconds since the enemy was **seen** (today's `seen2` is reset by hearing, `game/game_senses.py:131`) | `eblk` |

`weapon_rows.AFTER_COLUMNS` (the trigger's facts after the turn) gain one: the error after the turn as a share of the enemy box's
half width, left-right and up-down (continuous, beside the 0-or-1 "on the point after the turn"). The movement-and-aim part checks
the row's and the after-columns' names (`teacher/train/draw30.py:67-75`), so a version-2 part's names (3.0e's saves) no longer
match: question 16.

**Must stay equal to the bit:** every flat input group of list 30e, the actions, the pay, the game's state. The tables are new
arrays beside them; nothing in the flat groups reads them; no new random number is drawn (`_sm_note` already draws its facing
error, `game/game_senses_sight.py:200`; the new records draw nothing).
**Proof (off = identical):** `tests/f30/test_identical_s1.py`: 3.0d's end converted to list 30e playing itself, this tree against
S0's commit, two maps, 2,400 frames: every flat group, action, pay, done flag and shared attribute equal; the new arrays are this
tree's alone and listed.
**Name tests** (`tests/f30/test_tables.py`, minutes): for each column, a staged frame where its value is known by construction
(as `tests/names` stage frames today): an unowned rail's aim point equals the owned one's on the same frame; the floor helper's
point off-hand equals the rocket inputs' point with the launcher in hand; the enemy's row of his last shot's weapon reads the reload
`_in_enemy_shots` reads; "changing weapon" is 0 when the enemy reappears from behind a wall with another weapon and 1 when he
switches in view; `seen_only_t` does not reset on a heard footstep and does on sight; the enemy's weapon record does not change
while he is out of view and unheard (the game's every-frame record, `_sm_note`, does); "a hit would kill me" by `would_kill`;
`fire_ready` is true on exactly the frame the game's own trigger lets a shot leave (fired on that frame, a shot leaves; fired a frame
earlier, none); `iblk`'s believed seconds until back equal the respawn time less the belief's age; every cell finite on the ten
maps, unknown cells flagged.
**Cost:** the tables' share of `observe()`'s time on one worker, measured (a few minutes) and written in the row.
**Done:** the arrays made on every frame and shipped by the worker (S5 wires the trainer's side; S1 adds them to the worker's
reply and the shared-memory specs only if S5 is not yet built: it is not, so S1 leaves the trainer's files alone and S5 ships them),
the replay and the name tests passing, the cost written down.

## S2. `game/`: the counterfactual labels and the brain's new truths

Every label of the card's section 2, worked out from the game's truth, drawing no random number, finished after the fact.

**Files.** New `game/cf_weapon.py` (2a: the per-weapon windows, the virtual readiness, the crossings of the seen crosshair, the
instant traces, the shells that deal nothing flown by `game/game_weapons_proj.py`'s flight code with launches shared across the
open windows of a frame, the machine guns' spread worked out over the cone, the cap at the stack, the faster kill's edge, own
splash at 0.9; from `game/game_pay_combat.py` `_rw_frame`, whose true-box trigger, `:211-218`, is not kept); `game/cf_fire.py`
(2b); `game/cf_aim.py` (2c and 2d: the hand run three frames on a copy, `game_hand.HandState` and `hand_turn`, for every turn
and pitch bin; the hits on the joint grid; the appearance by a clear line in any direction); `game/cf_dodge.py` (2e: threat
frames, the playable combinations, four frames of movement, the real shots and shells of those frames against each path);
`game/cf_price.py` (2f's hindsight reachability and the truth-side price, question 10); `game/ledger.py` (2h, readout only);
the hooks in `game/game_step.py` (after the frame's shots and bursts are known); the brain's new truth columns in
`game/game_base3_instr.py`'s `AUX_COLS` (or the game's truth module).

**Interfaces** (finished labels, per frame, with the age of the frame they belong to; the learner's storage made by S5):

| Name | Shape, type, as the learner keeps it | Holds |
|---|---|---|
| `cfw` | `[T, N, 9]` float32, with `cfw_ok` `[T, N]` bool | 2a: what each weapon would have dealt in the 1.5 s from this frame (capped at the stack, the faster kill's edge, own splash at 0.9 subtracted). `ok`: the window finished inside the rollout |
| `cfh` | `[T, N, 9]` float16 | "A shot now would hit", per weapon (the every-frame part's second lesson): the instant trace now with his carried error; for a shell, its result |
| `cff` | `[T, N, 2]` float32, with `cff_ok` `[T, N]` bool | 2b for the weapon in his hand: (fire now, hold). `ok`: a click weapon's ready frame, or a beam's frame with the fire finger free |
| `cfa_hit` | `[T, N, 61, 35]` bits (packed, 268 bytes), with `cfa_ok` `[T, N]` bool | 2c: whether the settled view of each turn and pitch pair hits (the instant weapons' box; rockets and plasma, question 7) |
| `cfa_err` | `[T, N, 61]` and `[T, N, 35]` float16 | 2c: each turn bin's and each pitch bin's settled error to the target, degrees (the hand is separate by axis, so the pair's error is their length), for "closer is better" |
| `cfl` | `[T, N, 61]`, `[T, N, 35]` float16, `cfl_w` `[T, N]` float16, `cfl_turn` `[T, N]` bool | 2d: each bin's settled angle to the direction of the appearance; the frame's weight `exp(-t / 0.5 s)` (0: not judged); the turn judged (false when airborne over 330 units a second) |
| `cfd` | `[T, N, 27]` float16, with `cfd_ok` `[T, N]` bool | 2e: for each combination of drawn body-key values (3 x 3 x 3), the damage he would have taken over the four frames plus 0.9 x his own splash (combinations the finger rule plays alike carry the same cost); `ok`: a threat frame |
| `cfp` | `[T, N, 3]` float16, with `cfp_ok` `[T, N, 3]` bool | 2f at his target readings: the truth-side price of the rocket launcher, the railgun, the lightning gun; `ok`: that pad reachable before the enemy took it, in hindsight |
| Brain truths | new `AUX_COLS` | The enemy's nine weapons owned and his ammo for each; he is shooting at me; he has me in view within 15 degrees of his view line; damage each way in the 5 s after a contact; the margin at a fight's start; out of ammo for the weapon in hand; the direction to his next appearance (forward, left, up) and whether it comes within 2 s; his place in half a second |
| Ledger | the game's `stats`, booked at a fight's close | 2h's sums: margin, start gap, taken and dealt, the four parallel sums each divided by 60 |

Only judged frames carry the big aim arrays (about a fifth of frames have the enemy in view: 17.6% in 3.0d); S5 stores them for
those frames with an index, not for every frame.

**Must stay equal to the bit:** the game itself. No label draws from `self.rng` or any stream the game plays with; the ghost shells
and the alternative paths change no game state (the movement world's state is put back exactly, if the backup is used: question
8). **Proof:** S1's replay run again with the labels made: every flat group, action, pay and attribute equal; the labels are this
tree's alone.
**Name tests** (`tests/f30/test_cf_*.py`, staged frames, minutes): 2a's rail scores 80 (capped at the stack) on a staged frame
where the seen crosshair crosses a standing enemy with a clear line, 0 behind a wall; a kill at 0.05 s scores 30 x (1 - 0.05 / 1.5)
more than the same damage with no kill; a rocket on the floor within 30 units splashes and the label equals a real rocket fired
from the same view in a copy of the game, to the point; the machine gun's label equals the mean of a thousand real shots' damage
at the same aim within their spread; two windows open on the same frame count one shell launch once each; 2b's "hold" beats "fire
now" on a staged graze followed by a center crossing within the reload; a beam frame with the finger locked has `ok` false; a
missed lightning tick costs 0.30; 2c's settled error for a 60-degree step after three frames equals `hand_turn` run three times on a
copy; the grid's hits for a staged enemy at a known bearing are the cells whose settled view lands in the box; 2d's appearance is
found behind his back (a clear line, out of his cone) and its weight at 0.5 s is `exp(-1)`; the turn is not judged mid-air at 400
units a second; 2e: on a staged rail shot at his head, crouching scores 0 and standing 80; the four frames' paths equal the game's
own movement for the same keys; 2f: a rail pad taken by the enemy before his arrival has `ok` false; each brain truth on a staged
frame; the ledger's fight opens and closes by its definition and its margin uses `would_kill`'s rule.
**Cost:** each label's share of a worker's frame time, measured on one worker (a few minutes, on the owner's word as to when: the
machine's load is his to plan): the dodge and the aim grid are the two that matter. Written in the row and in the card's
weaknesses.
**Done:** every label made and tested, the replay passing, the costs written down.

## S3. `teacher/`: loading per network

**What.** Today the network's layouts are values of the module, one set per process (`teacher/torch_policy.py:140`), and a second
save with other layouts is refused (`teacher/policy_check.py:55-63`). 3.0f's network changes the item picker's layout (a side
input), the brain's readouts' layouts (track's weapons, the new readouts) and the movement-and-aim part (version 3), while the
control (3.0d's end) and every league file keep theirs. So the layouts become each network's own.

**Files.** `teacher/policy_check.py` (`layouts_of`, `set_layouts`, `ugm_for`, `load`, `load_net`): the layouts held by the network
(`net.lay`), not the module; `teacher/torch_policy.py`: every reader of `ATT`, `TRK_L`, `BEL_L`, `TRZ_L`, `AH_L`, `CTL_L`, `H2L`,
`RF_L`, `UNI`, `INPUTS_CK`, `UGM` (the module's names at `:140`) reads `self.lay` or is given it (`Policy.__init__`, `hx`, `uni_parts`,
`mid30_off` keeps its cache by layout); `teacher/train/save30.py`: `STATEMENTS` keeps "30d" and "30e"; a save of 3.0f records the
tables' name ("30f") and their columns by name; `teacher/train/move_aim.py`: `make` and `load` accept version 3 beside 1 and 2
(`:85`), its shape from the save's config (S4 builds the part itself); `teacher/policy_check.move_aim_version` reads 3;
`checks/torch_seats.py` `load` and `TorchSide` take the network's own layouts.

**Interfaces.** `net.lay`: dict of the layouts (`layouts_of(ck)`'s keys); `ck["tables"] = {"name": "30f", "columns": {table:
[names]}}` for a 3.0f save, absent before; `ck["move_aim"]["config"]["version"] = 3`.

**Must stay equal to the bit:** every save that plays today (3.0d's end and its league, list 30d or 30e) plays its frames exactly as
before. **Proof:** `tests/f30/test_layouts_per_net.py`: 3.0d's end and a league file with another layout loaded in one process,
each stepped on recorded frames: logits, memory and the movement part's add equal to the bit to each one loaded alone in this
tree's parent (S0's commit); and two saves with different item-picker layouts (one made by changing a copy's layout and filling the
new weights at zero) load side by side without the old refusal.
**Name tests:** a version-3 config is refused by a version-1 network and the reverse, as today's rule for version 2
(`teacher/policy_check.py:166-167`); a save naming tables other than "30f" is refused by name.
**Deleted:** the refusal of a second layout (`policy_check.py:59-63`) and the module-level layout names, once nothing reads them.
**Done:** the proof and the name tests passing; `tests/d30` and `tests/e30` kept tests passing.

## S4. `teacher/`: the network

**Files and parts.**
- New `teacher/side30f.py`:
  - **the side part:** reads `wrows`, `erows`, `eblk`, `oblk`, `iblk` and the teacher-side columns (the brain's beliefs, the
    every-frame part's answers, the prices, the stack he was short by), one shared layer over the rows of a kind (the nine of his
    weapons, the nine of the enemy's, the seven items), the blocks through layers of their own; its output `[n, 256]` is added to
    the memory's input (`ein_` in `Policy.step`, `teacher/torch_policy.py:473-476`) through a last layer at zero; and each reader
    has its own reading layer at zero: the chooser, the body keys, the aim, the click trigger, the hold trigger, the item picker,
    the fight lever (sizes: question 13);
  - **the chooser:** one network, shared over the nine weapons, reading his memory `z`, that weapon's row, the same weapon's enemy
    row and the side part's output for the chooser; one score per weapon; last layer at zero;
  - **the every-frame part:** reads the brain's state at its last tick (`belief.State`, detached), `wrows`, `eblk`; gives, per
    weapon, the expected damage of the next 1.5 s and "a shot now would hit"; trained on `cfw` and `cfh` (S5), its gradient cut
    from the brain.
- `teacher/train/move_aim.py`, **version 3** (`MoveAim(version=3)`): the keys head reads, beside `z`, the row of the weapon that
  will be in his hand and the side part's output for the keys (weights at zero); the aim reads the side part's output for the aim
  (at zero); the fire becomes **two triggers**: the hold trigger (version 2's fire, with its per-weapon layers for lightning, the
  machine guns and plasma) and the click trigger (a copy of the hands' fire rows of `pi` and of version 2's fire head and its
  per-weapon layers for rail, rockets, shotgun and grenades, the same operations in the same order, so its two scores equal the
  old to the bit at the start); the chooser lives in the part (the card: "inside the aim and fire part").
  `make_v3_from_v1(part_v1, pi)` makes it from 3.0d's version 1, every new weight zero and the click copies exact.
- `teacher/torch_policy.py` `Policy.step`: the side part's add to `ein_`; the weapon key's scores = the old layer's
  (`pi[107:117]`, plus the item picker's add as today) times the fade share `wfade` + the chooser's (its held weapon's score on
  "press nothing" and on the held weapon's key, its others on their keys), then the mask (`wkey_mask`) as today.
- `teacher/train/draw30.py` `frame`: the order of the card's 3b. After step 1 (every output drawn as today), with a version-3 part:
  the weapon that will be in his hand (`keys_will_play`, as today), then the keys' add re-read with that weapon's row and **the
  three body keys redrawn by the coupling** (`fire_couple`'s rule, generalised to an output of three values: keep the first draw
  where the new odds allow; a uniform per seat and output from `dice_gen` after today's numbers, so at zero weights no draw and no
  random number of today's order changes); then aim and the dice as today; then on a click weapon the click trigger's scores replace
  `lg[105:107]` (the old fire scores stay on the hold weapons), and on a click weapon's frame with `fire_ready` false the fire is
  forced off (its scores "never fire"; the draw then plays "hold" with chance 1, so the stored log-chance is 0); then fire drawn by
  the coupling as today.
- `teacher/head2_torch.py`, `teacher/head2.py`: a new input part "side" (its layout width in `H2L["widths"]`), read through a layer
  at zero; the inputs at the item picker's ticks stored (S5).
- `teacher/fightnet.py`: the lever's raw inputs gain the side part's output for the lever (a new part in its `parts`, weights at
  zero).
- `teacher/track.py`: the enemy's owned weapons widened from six to nine, with ammo; `teacher/tracker.py` and/or `teacher/ahead.py`
  (question 14): the new readouts of the card's section 4.
- New `teacher/seat30f.py`, **the one seat runner** (rule 9), called by the trainer's rollout (S5), the checks and the server (S6):
  per seat it keeps the price's fading average (added to on frames with the enemy in view from the every-frame part's estimates,
  faded every alive frame by `exp(-0.025 / 60)`, carried through deaths, reset at a game's start), the stack he was short by
  (question 9), and the every-frame part's last answers; it assembles the teacher-side columns of the block (the brain's beliefs
  from the brain's readouts at its tick; the every-frame answers; the prices; the stack) and the per-target pull floor (0.05 on the
  railgun target where his rail price is above zero, else the save's 0.01) for `head2_train.pull_vec` (which takes a floor
  tensor, `teacher/head2_train.py:25-26`; a `[n, 17]` one broadcasts as today's `[n, 1]`). Its calls: `start(n)`, `reset(seats)` at a
  game's start, `frame(game_arrays, brain_answers, alive, in_view) -> side_inputs`, `state()` for storage.

**Interfaces (teacher side, stored by S5):**

| Name | Shape, type | Written by | Read by |
|---|---|---|---|
| `tblk` | `[T, N, W_tb]` float16 | `seat30f.frame` (the brain's beliefs, the every-frame answers, the prices, the stack) | The side part (as played); the learner recomputes nothing of it |
| `efp` | `[T, N, 9, 2]` float16 | The every-frame part, as played | `tblk`; its own lesson (S5) |
| `price` | `[T, N, 9]` float16 | `seat30f` | `tblk`; the rail floor; readouts |
| `h2side` | `[J, N, W_h2]` float16, J = 48 ticks | `seat30f` at the item picker's ticks | The item picker's recomputation (`ppo_loss30.py:175`, `LPI_PX`) |
| `wfade` | one number a rollout | The trainer's schedule | The learner's recomputation of the weapon key's scores |
| `fire_kind` | `[T, N]` int8 | `draw30` (hold 0, click 1, from the weapon that played) | The learner (which trigger's scores) |
| `fire_mask` | `[T, N]` bool | `draw30` (false on a click weapon's frame forced off) | The learner's mask on output 5 (`head_masks`) |
| `body_u` | `[T, N, 3]` float64 (not stored: the coupling's uniforms are not read by the learner) | `draw30` | - |

**Must stay equal to the bit:** the start save (3.0d's end with a version-3 part, every new weight zero, the click an exact copy,
`wfade = 1`) gives every logit, memory, draw and random number of 3.0d's end on every frame, apart from the click trigger's
forced-off frames (the card's fourth difference). **Proof:** `tests/f30/test_part_v3_replay.py` (the pattern of
`tests/e30/test_part_v2_replay.py`): recorded frames, 3.0d's end against the start save, logits and draws compared; equal except on
frames with a click weapon in hand and `fire_ready` false, which are counted and listed; and the same with the forcing off by a
test-only switch shows them equal there too (the switch lives in the test, not the code: rule 7).
**Name tests** (`tests/f30/test_network_names.py`): the chooser's score for the held weapon lands on both "press nothing" and the
held key; a raised chooser score for the rail raises the rail key's odds only; at `wfade = 0` the old layer adds nothing; the click
trigger's scores replace the old on a rail frame and not on a lightning frame; a forced-off frame plays "hold" and stores 0; the
body keys redrawn by the coupling keep the first draw when the odds are equal (to the bit) and follow the new odds over 100,000
draws when they differ; the every-frame part's gradient does not reach the brain (`belief_track_loss`'s own check, extended); the
seat runner's price fades to `exp(-1)` of itself after a minute alive with no enemy in view and is reset at a game's start, and is
zero for a weapon he has with ammo or the map lacks; the rail floor is 0.05 only on the rail target and only where its price is
above zero.
**Done:** the parts built, the replay and the name tests passing, `make_v3_from_v1` tested.

## S5. The learner

**Files.** New `teacher/train/cf_loss30f.py` (every new signal's term, its clip, its cap, its readouts); `ppo_epoch30.py` (the
terms added; the weapon output's and the triggers' own clipped terms taken out of the joint ratio: `:75` sums every output's
log-chance, so the weapon key's log-chance leaves that sum and enters its own term; the 0.2 or 1.0 share of the usual pay on it);
`ppo_loss30.py` (the size costs and decays of the card's 3f: the aim's shared add centred at `0.001 x` its sum of squares in
place of `:204`'s mean over 96; the click trigger's pull to its start; the chooser's and the per-weapon layers' decays, the
per-weapon ones by each weapon's share of frames in hand in the rollout); `ppo_prep30.py` (the new stored arrays loaded; the
recomputation of the weapon key's and the triggers' scores in the draw's order); `rollout_step30.py`, `rollout30.py`, `worker30.py`,
`setup_layout30.py` (the game's new arrays in `SHM_FIELDS` and the shared-memory specs; the finished labels placed by age; the
teacher-side arrays stored; `head_masks` output 5 times `fire_mask`); `setup_heads30.py`, `setup_net30.py` (the new parts' optimiser
groups; the fade's schedule); `settings30.py` and `settings/train30.toml` (every new trainer value, named and explained, read from
the run's file where it is the run's); `aux_track30.py` (the new brain readouts' lessons; the every-frame part's lesson);
`aux_fight30.py` (the lever's new input); `metrics_build30.py`, `metrics_tail30.py` (the readouts).

**The terms** (each its own term, under the bounding rule; the clip's form is question 1, the caps question 2):

| Term | Frames | Form |
|---|---|---|
| Weapon (2a) | `cfw_ok` and the weapon finger free (`wkey_hold >= 4`, `game/game_keys.py:86`) | `-sum_w p(w) x cfw[w] / 25`, `p` the chance each owned weapon is played (the held one: "press nothing" plus its key); plus the usual pay at 0.2 where some `cfw > 0`, 1.0 elsewhere, on the weapon output's own clipped ratio |
| Fire or hold (2b) | `cff_ok` | Click: the chance of fire times (fire now - hold), raised; hold: the same over the finger's four frames; damage points (the miss price inside the label) |
| Aim (2c) | `cfa_ok` | For turn: `-sum_i p_turn(i) x sum_j q_pitch(j) x score(i, j)`, `q` the played pitch odds (max over j where that sum is under 0.001); the same for pitch; `score` = hit (one lightning hit's worth weighs 0.5) plus `-0.1 x min(err / 15, 1)` where nothing hits; the usual pay at 0.15 on these frames |
| Freelook (2d) | `cfl_w > 0` | `-0.15 x w x sum_i p(i) x exp(-angle_i^2 / (2 x 25^2))`, turn only where `cfl_turn`, pitch always |
| Dodge (2e) | `cfd_ok` and the body fingers' frames | `+ sum_c p(c) x cfd[c] x scale` (question 8), `p(c)` the product of the three outputs' chances of the combination's drawn values |
| Weapon price (2f) | his target readings with `cfp_ok` | `-0.25 x sum_k P_head2(k) x cfp[k] / 5` over k in rocket, rail, lightning targets |
| Every-frame part | every frame with `cfw_ok` | Squared error on `cfw`, cross-entropy on `cfh`; its gradient stays in the part |
| Brain readouts | as the brain's lessons today | On the new truth columns; the brain's isolation check (`ppo_loss30.py:94-147`) extended to them |

**Readouts from update 1** (into `metrics.jsonl`, names fixed here so S6 can write `tools.toml`):
`d30f.push.{weapon,fire,aim,freelook,dodge,price}.{signal,usual,capped_share}` (each signal's gradient size on its outputs' scores,
the usual pay's on the same, the share of minibatches the cap bound); `d30f.legs_add_threat.{body,all}` (the movement part's add on
threat frames: the body keys' nine scores and all 145, as `checks/d30_readouts.py:126-138` measures it); `d30f.aim_grad.{c2c,
freelook,ppo,size}` (Gemini's G-11 1); `d30f.speed_out_of_view` (G-11 2); `d30f.hit_rate.{rl,pg}`, `d30f.aim_err_before_ready.rg`
(G-11 3); `d30.en_share_contact` (exists; G-11 4); `d30f.every_frame.{err_by_weapon,rank_corr}`, `d30f.shots_on_crossing.{rg,rl,sg}`,
`d30f.trigger_off_the_point.{rg,rl,sg}` (G-11 5); `d30f.after_switch.{dealt,predicted,dealt_minus_taken}.{rl,rg,lg}` (the card's two
first-20-update numbers); `d30f.wfade`; the weapon readouts of 3.0e (`d30e.real game.*`) kept under `d30f`.

**Must stay equal to the bit:** with every new term's weight at 0 and `wfade` held at 1, an update gives what today's trainer gives
from the same rollout (the deleted terms aside). **Proof:** `tests/f30/test_learner_off.py`: one recorded rollout's minibatch, the
loss and every gradient against S0's trainer, equal; and the played-against-learner check (`d30.played_vs_learner_logp`) at 0 on a
two-update run of the small test size (not the full size: that is rule 20's, S6).
**Name tests** (`tests/f30/test_terms.py`): each term on a made-up batch moves only the outputs it names (the gradient on every
other output's scores is zero); the weapon output is not in the joint ratio (a change of its log-chance changes no other output's
ratio); the cap scales a signal's gradient to the stated multiple when it would exceed it and leaves it when not; the aim's
centred cost is zero for an add equal on every bin; the per-weapon decay shrinks the rail's layer in proportion to the rail's
frames in hand and not at all with none; the fire mask removes output 5 on forced-off frames; the dodge term lowers the chance of
the dearer combination; the price term moves only targets 3, 4 and 5.
**Deleted:** nothing beyond S0.
**Done:** the terms, storage and readouts built; the proofs and name tests passing; a two-update run at the small test size gives
every readout name above in `metrics.jsonl`.

## S6. Checks, server, start, run files, documents

**Files.**
- `checks/torch_seats.py`: `TorchSide.pre`/`post` call `seat30f` (`start` in `TorchSeats.start`, `reset` at a game's start), pass the
  game's new arrays to the step and to `draw30.frame`; the traced step (`TracedStep`, the server's) takes the side inputs; a
  version-1 save (3.0d's end) plays as today.
- `checks/run.py`: the per-player names a 3.0f save carries (none new in the game; the trainer's saves carry their block whole, so
  `seat_settings`'s fall-back to "off", `BACKLOG.md` B-11, is not met).
- `checks/d30_readouts.py`: the weapon readouts and the card's table's numbers by distance and by the enemy's weapon; the movement
  part's add on threat frames.
- `server/seat.py`: `ServerGame.new_game` resets the seat runner (`:257`); `frame` (`:282`, `observe()` at `:429-433`) runs it
  through `TorchSeats.frame` (no code of its own: rule 9).
- New `teacher/train/make_start_30f.py`: 3.0d's end (`data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`) converted to list 30e
  (`inputs_30e.start_from_30d`), its part made version 3 (`make_v3_from_v1`), the side part, chooser, every-frame part, the new
  input layers of the item picker and the lever, the brain's widened and new readouts, all new weights zero (the brain's new readout
  layers are trained from zero by their lessons), its tables named "30f", its block the settings file's with `AIM_DICE_MEMORY_MS`
  3.0d's (127 ms); `opt.pt` widened with zero moments for every new weight; 3.0d's `metrics.jsonl`; the control
  `control_30d_end.pt` (3.0d's end converted, its own block); 3.0d's league converted (`snapshots/`). Into
  `data/runs/start_30f_from_30d` (outside git); a file it would replace is first copied aside (the 3.0e maker's rule).
- `docs/runs/3.0f/run.toml`: `[run]` name `duel_gru_3_0f`, start `data/runs/start_30f_from_30d`, `updates = 100`, `until` a
  placeholder set at the start ("100 updates 12 hrs"); `[checks]` the control above, label `control_30d_end`, every 20 updates;
  `[settings]` 3.0d's end's values as 3.0e's file has them (move_aim, move_aim_cost, aim_dice_memory_ms 127, h2_cpay 1,
  `h2_choice_warm = 0`, lr_warm_start, `pull_floor = 0.01`), the weapon output's randomness 0.02 in `ent_heads`, and every value
  of the card's hand-set table; `[[schedule]]` the old weapon scores' share from 1 to 0 over run-updates 0 to 25.
- `docs/runs/3.0f/tools.toml`: `[[prestart.replay]]` naming S0's, S1's, S4's and S5's replays; `[readout]` the names S5 fixed;
  `[monitor]` and one `[[monitor.alarm]]` for each "shown wrong by" line of the card that gives a number, and for each value the
  design session sets for questions 2 and 4.
- `docs/runs/3.0f/START.md` (3.0e's pattern); the card's section "What the monitoring session reads".
- `SPEC.md` regenerated by `tools/spec_writer.py` (taught the tables and the new signals); `DEVIATIONS.md` rows for anything built
  less than asked (at least question 5's rows if kept, until answered).

**Proof:** `tests/f30/test_seat_runner.py`: the same recorded frames through the trainer's rollout step, the checks' `TorchSeats`
and the server's `ServerGame.frame` give the same side inputs, logits and draws to the bit (rule 9); `tests/f30/test_start_30f.py`
(the pattern of `tests/e30/test_start_30e.py`): the start save gives 3.0d's end's numbers on recorded frames apart from the forced-off
frames; `tests/f30/test_names_30f.py`: the save's block and tables read back by every reader.

**Then, on the owner's word only:** the start script's dry run (`tools/train30_start.ps1 -Run 3.0f -DryRun`); rule 20's three tests
through `tools/run/prestart.py --run 3.0f` (the "off = identical" replays named in `tools.toml`, the dry run, two updates at full
size) and its 200-game check of the save after those two updates against 3.0d's end: level, apart from the four named differences.
Each gets its `WORKLOG.csv` row when it starts and its result when it ends.
**Done:** every file above, the proofs passing, `SPEC.md` and `DEVIATIONS.md` current, `STATE.md` saying 3.0f is built and waiting
for the owner's word on the tests and the start.

## What stays to the bit, in one list

| Proof | Stage | Compares |
|---|---|---|
| `tests/f30/test_identical_s0.py` | S0 | 3.0d's end's game, this tree against de0e2de9 |
| `tests/f30/test_identical_s1.py` | S1, again in S2 | The same, against S0's commit, with the tables and labels made |
| `tests/f30/test_layouts_per_net.py` | S3 | Every save's frames loaded beside others, against loaded alone |
| `tests/f30/test_part_v3_replay.py` | S4 | The start save against 3.0d's end, except the forced-off frames |
| `tests/f30/test_learner_off.py` | S5 | One minibatch's loss and gradients with the new terms at 0 |
| `tests/f30/test_seat_runner.py` | S6 | The trainer, the checks and the server on the same frames |
| `tests/f30/test_start_30f.py` | S6 | The start folder's saves against their sources |
