# 3.0g: the build plan

The design is `CARD.md` beside this file; every decision in the owner's words is `WORKLOG.csv` W-184. This file is the
brief for the workers who build it (`CLAUDE.md` rule 24). A worker builds, tests and measures; it does not design and it does
not decide. Where the card cannot be built as written, the worker stops that part and reports "this is not what was asked:
it does X instead, because Y" to the design session; it never builds less and notes it in the code (rule 2).

## Rules for every stage

- Read `CLAUDE.md` and the card first. Read the code path before changing it.
- The machine is Linux (CachyOS). Python is `.venv`. Nothing unattended opens a window. A job at full size (30 workers, a
  200-game check, two updates at full size) is run only when the design session's brief for your stage says so, one at a
  time (the owner, 12-13: the design session runs the checks without waiting for his word). Otherwise small runs only (a few
  workers, a few updates). Say how long each took. Nobody but the owner starts the run itself.
- Never touch an existing run folder under `data/runs/`. New small runs go in their own folders named `duel_gru_3_0g_tiny_*`.
  Never delete anything outside git's tracked files.
- Git: explicit `git add <files>` of your own files only; never rebase; no push; commits end with the Co-Authored-By line.
  Uncommitted work of other sessions is in the tree (`BACKLOG.md`, `docs/design/*.md`, untracked files): leave it alone and
  never add it.
- `WORKLOG.csv`: one row per stage, written when the stage starts and filled when it ends, appended with Python's `csv`
  module (CRLF line ends, ten columns). Never rewrite the file from a slice of it: read every row, change yours, write every
  row back. The stage's commit carries its row.
- Rule 7: what the card drops is deleted with its tests, settings and readouts, not left at a neutral value.
- Rule 8: every new name gets a test of what it does.
- Rule 9: one code path for the trainer, the checks and the server (the one seat runner, `teacher/seat30f.py`).
- Words in everything the owner reads: a frame without a shot is "does not fire", never "hold". No coined names.
- New code and names are `g30` / `d30g` where 3.0f's were `f30` / `d30f`; parts kept from 3.0f keep their names.

## Stage G0: the deletions and the pilot's fixes

1. Delete (code, settings, tests, readouts, docs' mentions that state them as current):
   - the weapon label by replay and what only it feeds: `game/cf_weapon.py`'s label (`cfw`, `cfw_real`, the chain, the
     rockets' two aim points), the ledger built on it (`game/ledger.py`'s counterfactual rows, `d30f.ledger`), `d30f.after_switch`;
   - the fire label, both halves: `game/cf_fire.py`, `cff`, the learner's fire term;
   - the dodge label: `game/cf_dodge.py`, `cfd*`, the learner's `dodge_term`, its cost test. Keep the engine's
     `qsim_save_one` / `qsim_load_one` and their tests: stage G1 uses them;
   - the freelook label: `game/cf_freelook.py`, the learner's freelook part of the aim loop, `f30_freelook_bell`;
   - the price's shift of the item picker: the learner's price term, `cfp`, `C.price` as a label. Keep the price as the item
     picker's input (`teacher/fill30f.py` `price_input` and what feeds it); its feed changes in stage G3;
   - rockets and plasma in the aim label (`game/cf_aim.py` `AIM_W`, `_cf_aim_meet`, the floor box);
   - `RAIL_FLOOR` and `head2_train.target_floor`'s rail part;
   - `f30_share_weapon`, `f30_share_aim` (the usual pay at full share on every output);
   - `Level`'s per-minibatch matching for every label but the aim (its new rule is stage G3's).
   What `game/cf_common.py` keeps is what the aim label for instant weapons needs. Say in the report what was kept and why.
2. Fix:
   - the side part out of the main step limit, clipped on its own (`teacher/train/ppo_epoch30.py:47-52`);
   - decay on the aim part's shared layers (the part's output must not grow as it did: `d30.move_aim_rms.aim` 0.17 to 25.8);
     build it as `PRINCIPLES.md` 6.3 says (a pull toward where it started), with its readout.
3. Check in the code, and fix where true, three findings of the first review that were never checked
   (`docs/runs/3.0f/GEMINI_CODE_REVIEW.md` b.1 with f.3, f.1, f.2): the truth's line-of-sight gating the seat runner's
   "short" input; the enemy's weapon pickups known with no delay; the enemy's death clearing records with no delay and from
   anywhere. Each fix uses his own delayed senses. Report each as true or false with the lines.
4. Re-derive from `data/runs/duel_gru_3_0f/metrics.jsonl` (records 145 to 244 are 3.0d's 100 updates): the 90th percentile of
   the turn output's and the pitch output's move per update (`kl_heads[3]`, `kl_heads[4]`), the usual pay's push on his memory
   in 3.0f's updates 1 to 8 against the labels' (`d30f.memory`), `d30.move_aim_rms.aim` at 3.0d's end and 3.0f's end. Write
   them to `docs/runs/3.0g/measure/numbers.md` with the script. These set stage G3's budget and cap.
5. Tests: the suites that cover what was touched pass on Linux; a 3.0d save still plays to the bit ("off = identical"); a
   small trainer run (3 workers, 3 updates, from `data/runs/start_30f_from_30d`) runs through with the aim label alone.
6. Close 3.0f in the docs (rule 22): `STATE.md` (3.0f failed, the owner's word; 3.0g is next and being built), `DEVIATIONS.md`
   rows that 3.0f's deleted parts made void, `docs/design/` pages that describe a deleted label as current.

## Stage G1: one match copied inside the game, exactly

**Decided by the design session after the inventory** (`measure/STATE_INVENTORY.md`, sections 4 and 5): the game draws from
one stream for the whole game, in seat order, with draws whose count depends on play, and the seats' actions come from
torch's shared stream, which the learner's thread also draws from. No copy can be given its source's numbers by position.
So the dice are made per match first (G1a), then the copy (G1b).

### G1a: the dice belong to the match

1. **A draw is a pure function** of (the match's dice key, the match's own frame count, the draw's site, the seat's side in
   the match, the index within the draw). No stream, no state but the key and the frame count. Uniform and normal numbers
   of the same distributions as today; a vectorised integer hash in numpy (and the same function in torch for the seats'
   draws), not a generator object per match.
2. **Every match has a dice key**, made from the game's seed and the match's index at set-up, and a frame count; both are
   per-match state. A copy takes its source's key and frame count. So a copy draws, for the same frame, purpose and seat,
   the same number as its source, whatever either has played since.
3. **Every draw a match's play reads goes through it:** the game's `rng` and its other play streams (the inventory's list:
   `stag_rng`, `ct_rng`, `trend_rng`, `brain_rng`, `rng_mom`, `rng_keep`, `je_rng`, `item_rows.rng`, `dg_st["rng"]`, the
   movement network's `teacher.rng`), and the seats' draws in the one draw path the trainer, the checks and the server share
   (`teacher/train/draw30.py`: every output's draw by the number given, in place of `torch.multinomial` on the shared stream;
   the leans, the body's and the held draw's numbers). A choice among options is drawn as the largest of (score + a Gumbel
   number keyed to the seat, the output and the option), so a small change in his odds rarely changes the draw (Gemini's
   review of the card, 5.3); numbers drawn only on some frames today (the held draw's) are keyed the same way, so drawing
   them or not moves nothing else. A site is named by a string and numbered by a fixed hash of the name,
   so a new site moves no other. A site drawn several times in a frame for one seat (a spread per pellet) passes its own
   count. Set-up streams with fixed seeds stay as they are. Streams made and never drawn are deleted (`ahead_rng`, `ins_rng`).
4. **The learner's own draws** (`torch.randperm` and the learner-only generators) are not play and stay; after this stage
   the rollout thread draws nothing from torch's shared stream. Prove it (a run with the learner's seed changed plays the
   same games).
5. **Tests:** each distribution's mean, spread and independence across sites, seats and frames; a match's play does not
   depend on what the other matches of the game are (the same match key in a game of 3 matches and of 7 plays the same
   frames, to the bit); every "on = off identical" replay still passes (both sides now draw the new way); the suites pass.
6. **The play is the same game:** 3.0d's end against itself, a small check (the size the design session's brief gives), with
   hit rates by weapon, speed, damage a minute and the record beside the same numbers before this stage. Report them side by
   side. The numbers of a game are new; its odds must not be.

### G1b: the copy

1. A call on the batched game that copies the whole state of match `i` into match `j` of the same game, both seats: the
   game's arrays by seat and by match, the engine's player state (`qsim_save_one` / `qsim_load_one`; if the engine keeps more
   per player than that call saves, extend the call in `game/engine/sim_api.c` and rebuild by `game/engine/build.sh`, with
   the save-load proof test), shells in flight, items and their timers, the senses', the hand's, the brain's and the fingers'
   kept state, the aim label's kept state, and every other per-match thing the frame reads.
   `docs/runs/3.0g/measure/STATE_INVENTORY.md` lists them (written before this stage by a reader; check it, do not trust it).
2. The same dice: by G1a, copying the dice key and the frame count. Seat numbers kept inside state are renumbered to the
   slot's seats; the slot's own identity (its seats' partners, groups, settings blocks, which network plays each seat) is not
   copied: a copy lands only in a slot whose seats are played by the same networks under the same seat blocks, so copy slots
   are kept in each such group (self-play matches, league matches by opponent). Rings and frame lists are copied whole.
   The frame's reply to the trainer and what the trainer last wrote into the game move with the match (inventory 5.1, 5.2).
3. The seat side: both seats' network memories, the seat runner's state (`teacher/seat30f.py`), and the seats' action draws
   copied or made common the same way, in the trainer's rollout.
4. Proof (the card's "the copy is exact"): on each of the ten maps, from at least 20 moments in play, a copy given his real
   choices plays out as its source match for 240 frames: every action, pay, pay term, input group, network memory and game
   attribute of the match equal. Use the replay compare of `tests/replay/common.py`. A difference is a missed piece of
   state: find it, never loosen the compare.
5. The cost of one copy call and of stepping copy slots, measured.

## Stage G2: the moments and the copies in the rollout

1. Copy slots: a share of each worker's matches (`g30_copy_share`, one third) hold no game of their own. Free slots are not
   learnt from; do not step what need not be stepped.
2. Sampling, on any frame (no grid), for seats the learner plays, as the card's table: the three kinds of moment, their
   options, their lengths (`g30_len_weapon` 120, `g30_len_fire` 60, `g30_len_strafe` 40 frames), the copy frames' shares
   by kind (one half, one quarter, one quarter), at most one moment alive per real match, none in a rollout's last 40
   frames, a copy still running at the rollout's end ends there. Every eligibility test is the game's own rule (the weapon
   key's hold, `fire_ready`, the finger rules through `game/keys_will_play.py`): a given choice is always one the game plays.
3. The given choice: on the copy's first frame his draw of that one output is replaced by the option; every other output
   is drawn as usual with that choice known (the order of choices: weapon, body keys, turn and pitch, fire). From the next
   frame he is free. An unowned main weapon is put in his hands as its pad gives it (weapon and the pad's ammo) and is the
   weapon in hand; it stays his in that copy.
4. Storage for the learner: the copies' frames as ordinary frames of their slot, with: the frame's memory at the copy's
   start (so the learner recomputes the played scores to the bit, as `ppo_prep30.py`'s check demands); a mark on the given
   frame and its output; the copy's end marked as a cut valued by his value output, not as a death or a round's end.
   Per moment, at the real match's frame: the kind, the options played, each option's value (the pay over the copy's
   length plus the value output at its end, discounted as the trainer discounts; the real match's from its own frames).
5. Name tests (rule 8): the given weapon is in his hand after the switch time; the fire leaves or does not; the strafe key
   on that frame is the given one; an unowned weapon arrives with the pad's ammo; he is free from the next frame; a slot is
   freed at the copy's end; only lightning, rail and rockets are ever given; the real match's play is unchanged by being
   copied (to the bit, against a run with copies off).

## Stage G3: the learner

1. The credit term (card section 2) on the weapon key, the fire output (the click trigger's frames) and the strafe output,
   at the real match's frame of the moment: the options played, their chances renormalised over them, each moved by its
   chance times (its value less their average under those chances), scaled as the usual pay's advantage is in that
   minibatch; the clip gate and the cap of 3 as 3.0f's `_term`; no multiplier. The usual pay's term on that output left out
   on that frame and on each copy's given frame; every other output and frame ordinary.
2. The every-frame part's lesson: at a weapon moment, each main weapon's value less his best owned weapon's, from the copies
   (owned and unowned); nothing on other frames. Check every reader of the every-frame part's outputs and report what each
   now gets. The price input: that prediction's fading average, zero for an owned weapon, as built.
3. The aim label's bounds (card section 4): the multiplier measured over a whole update after one warm update, only falling;
   the budget on turn and on pitch at twice 3.0d's 90th percentile (stage G0's numbers), the label stopping on that output
   for the rest of the update; its push on his memory capped at half the usual pay's; the decay of G0.
4. Readouts under `d30g` as the card's "What the monitoring session reads", each with its alarm line.
5. Tests: the term's values against a hand computation on a made-up moment; a copy's frames train (their log-chances match
   the played ones); two updates of a small run with copies on; the "off = identical" replay.

## Stage G4: the run's files and the measurements

1. `teacher/train/make_start_30g.py` and the start folder `data/runs/start_30g_from_30d` (3.0d's end, 3.0g-shaped, the
   control beside it); `docs/runs/3.0g/run.toml`, `tools.toml`, `START.md`; `tools/run/prestart.py --run 3.0g` and the start
   and stop scripts working on Linux; `settings/train30.toml`'s `[g30]` table holding every hand-set value of the card.
2. The small run's measurements (the card's "Measured in a small run"): worker time per frame with copies on against off;
   the share of copy slots idle; for each kind, the spread of the options' values against the spread of repeat copies of one
   option (other dice), at the card's lengths. Written to `docs/runs/3.0g/measure/`.
3. The Linux tests owed since W-185 that are small: the test sweep, `tests.names` to its end with the 2 of 920 toxicity
   ranges explained against the Windows commit, the start script's dry run. Then the heavy ones, one at a time, through
   `tools/run/prestart.py --run 3.0g`: the two updates at full size (steps a second and memory read beside 3.0f's on
   Windows), the start check and the 200-game check. `START.md` records how long and how much memory each took.
4. `SPEC.md` written again by its tool; `DEVIATIONS.md`; `STATE.md`; `docs/guide/` and the run skill where 3.0g differs;
   a `MONITOR.md` for the monitoring session from the card's readouts.

## Report, at the end of each stage

What was built, with files; what each test showed, with its numbers; what was not done and why; every place the build does
other than the card; every finding along the way in one line. Numbers the design session will pass on must come with where
they were read.

## Changes after Gemini's review of the card (`GEMINI_CARD_REVIEW.md`), adopted by the design session 12-13

These replace the lines above where they differ. Items waiting on the owner (the old weapon scores' fade, a judge that sees
the truth for a copy's end, whether strafe and click-fire copies stay) are not here; the stages they touch are briefed when
he has answered.

- **G0, corrected in G3:** the aim part's pull was put on the shared layers at 10; the pilot's growth was in the per-weapon
  layers (`move_aim.wrow.aim_w`, `aim_b`: 0.13 to 71 and 0.015 to 8.4 in the saved weights, Gemini 10.2; `aim_weapon` 0.0069
  to 25.12 in the records, G0's report). One moderate pull toward the start on every layer that writes the aim scores, shared
  and per-weapon alike, and the size cost on the whole aim add. Its strength is hand-set, between 0.1 and 0.3; say what
  distance a steady push settles at.
- **G2:** a copy running at a rollout's end carries on into the next rollout; a moment whose copies cannot finish inside the
  rollout gets no credit term and its copies are play only. No blackout at a rollout's end. Shares of copy frames: weapon
  0.65, click fire up to 0.20, strafe up to 0.15; a free slot takes click fire if under its share, else strafe if under
  its, else weapon. Weapon moments where he owns two or more main weapons loaded are sampled three times as readily as the
  others. Each kind is switched by its own setting so a kind can be left out whole.
- **G2, the aim label inside it (`game/cf_aim.py`):** score against the box the real shot tests (`tbox`, `tduck`, stored at
  `:135` and unread; `:226` uses the place a substep later); the machine guns and the shotgun by their spread's hit chance on
  the box, not the centre ray.
- **G3, the credit term:** the options played always include what the real match played, whatever it was (the machine gun
  too); on the weapon key "press nothing" and "press the held weapon's key" are one option, their chances summed; each played
  option's score moves by its chance times (its value less the played options' average under his chances), with his real
  chances, not chances scaled up to sum to one; the given output is left out of the frame's joint ratio in the rollout's and
  the learner's log-chance alike, on the real match's frame and on each copy's given frame; the value outputs' lesson is left
  out on each copy's given frame; an option's value includes the long-horizon win value as the usual pay's advantage does.
  The credit terms' push on his memory is counted with the aim label's under the cap of half the usual pay's.
- **G3, the every-frame part:** its worth answer is for the three main weapons; the other six are marked not known. Its hit
  answer keeps its lesson from the aim label's grid.
- **G3, readouts added:** the share of frames he keeps his weapon; the chooser's scores' spread; `move_aim_rms.aim_weapon`;
  the enemy as his target in contact; played against learner log-chance on copy slots alone.
- **G4, the small run's test of each kind:** the paired test of W-162 (`tests/branch/analyse.py`): at 200 or more moments
  of a kind, the options played under four sets of common dice; the variance of the options' difference between moments
  against within a moment; signal against noise for one copy. Pass marks from the data: the between-moment share is above
  chance (the F test at 1%), and signal against noise is at least 16 divided by the kind's effective moments over five
  updates. Not "different options against repeat copies", which the card first said.
- **Plasma** has no aim label and no copies; it learns from the usual pay alone. Said in `DEVIATIONS.md`.

## The owner's answers to the review's points (W-192, 12-13 evening) and what G2 left for G3

- **The old weapon scores are not faded** (his words: "they stay separate and get added with regularization, that's
  standard"). `side.wfade`, its schedule and the "faded to 0" save path are deleted (rule 7). The weapon key's scores are
  the old ones plus the chooser's; the old ones are unfrozen and learn; the chooser's add carries a pull toward zero.
- **A critic that sees the truth values a copy at its end** (rule 11; his words: "this would be 'the critic' or something
  like it"). Training only: a part that reads the simulator's truth for both seats (stacks, places, speeds, weapons, ammo,
  reload clocks, the items' clocks, the long-horizon win value's truth inputs), learns the same short and long returns as
  his value outputs on every learnt frame, and gives the value at each copy's end and at the real option's end. It is not
  saved into what plays and the server never loads it.
- **The aim label** is called close, not exact, on the card (the design session words it).
- **From G2:** copy frames become ordinary learnt frames, each copy's memories restarted from the stored ones (his memory,
  the brain's state and its half-filled tick, the item picker's), so the learner's log-chance equals the played one on copy
  frames as on real ones; the gift reaches his inputs on the given frame, not a frame late (DEVIATIONS 23 closed); a copy
  lands with the step message and the game's state is walked once per message.
- **Strafe copies** (decided): compared at 0.4 s (`g30_len_strafe` 16 frames); a strafe moment is sampled with weight one
  less his largest chance among the three keys on that frame (undecided frames first), the weight carried into nothing else;
  left out of the run whole (`g30_strafe_on`) if G4's four-dice test shows no signal.
- **Click fire** (decided): at most 0.20 of the copy slots' frames, as built in G2; unused slots go to weapon copies.

## After G3's report (design session, 12-13 night): the credit term's size

G3's small run read the credit term at 0.0001 to 0.004 of the usual pay's push on the same output: a played option's score
moved by his chance of it times its advantage, and his chance of a weapon not in hand is about one in a thousand. The term is
right in direction and near zero in size exactly where he is most set in his ways. Built in G4: each played option's score
moves by its advantage itself (its value less the played options' average under his real chances), not times its chance;
divided by the minibatch's advantage spread as before; the gate on the real option's chance ratio (the PPO clip) and the cap
of 3 against the usual pay's push stay, and are now what bounds it; no multiplier. A gift takes part like an owned option.
This is the same lesson with the softmax's own flattening taken out (the natural-gradient form). Told to the owner the same
night. Weapon copies he leaves within 1 s (88% to 100% for an owned weapon with learning on) are put to him separately.

## The second build, after the test run (decided with the owner 12-14, W-198)

The test run (W-196), its diagnosis (W-197, `measure/diag_after_20.md`) and Gemini's two reviews (`GEMINI_RUN_REVIEW.md` section
"Owner-Agreed Decisions & Next-Run Build Specification", parts 1 to 5; `GEMINI_PICKUP_REVIEW.md`) are the brief. Both review files
are untracked and local. What follows is what the owner decided, and where it differs from those files this section wins.

**Settings.** Weapon copies and click-fire copies on; strafe copies off for this run (their code stays: the kind is a setting the
owner will open again in 3.1). Start from 3.0d's end, a start save made again. Learning rate and the aim budgets unchanged.

**H1, the faults found** (run review, parts 1, 3, 4, 5):
- The target output, the item picker (its policy and value) and the fight lever learn on real matches only; a copy's cut ends the
  item picker's trace, the look-ahead labels and the fight lever's windows as a round's end does; idle slots feed nothing.
- The credit term: an unowned weapon takes no part; played options' advantages centred over the live options; each option gated on
  its own chance ratio, both ways; a losing option's lesson fades below 1% chance; the weapon lesson reaches the chooser only and
  the fire lesson the click part only. **The old weapon rows of the policy are frozen entirely** (the owner, W-198 3): no term
  moves them; all weapon learning is the chooser's, under its pull.
- The aim label: the budget on the update's running mean, not one minibatch; the pull runs only while the label runs; the policy's
  turn and pitch rows and the fire add's layers anchored to the start; the one-axis fault in the level; the memory cap split
  between the aim label (0.5) and the credit terms (0.25), each read before and after the cap.
- The critic: projectiles in flight and dropped weapons in its truth; whole matches held out; it learns before it values on the
  first update; the credit terms wait until it explains 0.60 of the short return on the held-out matches.

**H2, weapon copies** (run review, part 2, with the owner's changes):
- In a weapon copy the given weapon is kept until its first shot. Release also when the enemy has been out of sight 0.5 s, **but
  only after he has seen the enemy once inside the copy** (W-198 1). The release point is a setting, `g30_weapon_keep`: "shot" (the
  run's) or "up" (the weapon is up). A readout of how long he was kept, by weapon and by owned / unowned. The owner: a copy is a
  special place; this is not a lock in rule 33's sense, and nothing of it exists in a real match, a check or the server.
- The weapon key is left out of the usual pay's ratio on the kept frames. A winning owned option's lesson is also spread over the
  kept frames (each a share), so he learns to stay through the switch, not only to press the key.
- Moments: about 40% before contact (he believes the enemy near and recent, not in view), and in-view moments weighted to beyond
  lightning's reach.
- An unowned weapon's copies feed the every-frame part's worth answer and the critic, and are experience; they are not in the
  credit term.

**H3, fetching the weapons he lacks** (pickup review, with the owner's changes):
- The item picker's facts gain, for rockets, rail and lightning: the pad is believed up, and seconds until it is back, from his
  own sight and hearing (the belief the game already keeps for the armors).
- The price: faded only on frames in a fight, moments where he owns no main weapon counted (against his real play), fed from the
  unowned-weapon copies. The decay on the item picker's layer that reads these facts is removed; so is the item picker's target
  layer from the pull list.
- The slow plan's floor 0.01 to 0.05.
- `BIG_PICK_SEQ = "0.12,0.16,0.20"`.
- The pickup pay of a main weapon he lacks is spread over the trip to its pad, as the judge already does for the mega and the red
  armor: each frame pays the change in (his chance to reach the pad first) x (the weapon's worth), and the pickup pays the rest, so
  the total a pickup pays is unchanged and going there and back pays nothing. The worth is the larger of the pickup pay by order
  and the running measure of what the unowned-weapon copies showed the weapon to be worth in a fight (never below the pickup pay,
  never counted twice). The simulator's truth is used in the pay only; his inputs stay his senses.
- Pickup copies are not built. Held for after update 20 if rail ownership on the side-room maps has not moved.
- Rule 7: the pays in the settings file at zero that nothing reads for a live purpose (`RAIL_PICK_PAY`, `STACK_PAY` and its parts,
  `ITEM_REWARD`) are deleted with their code, or reported if something live reads them.

**H4, the run's files and the pre-start.** A new run folder (the test run's `data/runs/duel_gru_3_0g` is kept untouched), the start
save made again, `run.toml`, `tools.toml` with the marks for update 10 from the pickup review's section 6 and the run review's
section C as alarms, `START.md`, `MONITOR.md`; a 200-game check of the start itself against 3.0d's end (each seat under its own
settings, and with the same settings on both seats: rule 21); the pre-start.

Every setting named in the reviews is a setting in `[g30]`, so a change the next day needs no rebuild (the owner, W-194).
