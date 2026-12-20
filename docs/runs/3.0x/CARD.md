# 3.0x: the next main line, with the exploiters in his league (the card)

**Status: a draft for the owner, 2026-12-18 (`WORKLOG.csv` W-225). Nothing decided; nothing built. The name is the owner's working
name; the weapons run the owner set as a condition of the meld (W-209, the draft `docs/runs/3.0h/CARD.md`) is this run.**

## The aim

A main line that **owns and uses the three weapons** (the lightning gun, rockets, rail) and beats 3.0d's end, trained by self-play
with the exploiters in his league so he meets a rail player and a rocket player as well as himself.

The owner, 12-18: "train a 3.0x model with the additional inputs and changes since 3.0d, with exploiters making up a 'decent' chunk of
the league"; "select what aspects of _2 and _3 to keep in the main line (rail inputs seem good, etc.)".

## The owner's plan after playing ex_3.0_2 (2026-12-19, `WORKLOG.csv` W-235)

He played the rail specialist (ex_3.0_2 at update 260, `!version rg` on the public server): "he's pretty difficult to beat. the aim is
really on point, the rail lessons definitely worked that time around." His goals for 3.0x, **before the meld**, in his words: "I believe
now he can learn these things in his current form."

1. **Rockets to the rail's level.** ex_3.0_3 (the rocket exploiter) is the step; what it shows works comes into 3.0x (section 1).
2. **The three weapons kept in use.** "even 50% of the usage kept between the three weapons versions (calling 3.0d a LG specialist)":
   3.0x should keep at least half of each specialist's use of its weapon. Measured against: 3.0d's end for the lightning gun, ex_3.0_2
   at update 260 for the rail (70.8% in hand, 93.8% of his frags at its end check), ex_3.0_3's end for rockets. The readout is each
   weapon's share in hand and of frags at every check, beside the three specialists' own numbers (Readouts).
3. **Avoid: stay out of contact.** "an 'avoid' option (to stay out of contact with the enemy, meaning the enemy should not see him AT
   ALL)". This sharpens section 5: the goal of avoid is that the enemy never has him in view, not only distance. Section 5's rule is
   to be redrawn to this (open).

"If we can get [these] we will have an incredible bot. This seems to be the plan to me, before the meld."

**To keep in mind, not a change yet:** "I think the reaction time is maybe a bit too low, I was basically just getting completely
denied the whole game because he shoots faster than I can react. Maybe that's not all bad, but it's definitely something to keep in
mind for 3.0x." The rail specialist plays with the decided eyes (react 100 ms, acquire 175 ms, aim_1.0); what to look at before 3.0x
is his time from the enemy entering his view to his rail shot, against the people's measured limits (rule 12), on the server's
recorded games (`data/public_server/`).

## What it is

| | |
|---|---|
| Learner | One network, self-play, from 3.0d's end made ex_3.0_2-shaped (the weapon rows 53 wide, every new reader at zero: update 0 plays 3.0d's end exactly), with ex_3.0_3's rocket columns if that run shows them used |
| League | His own recent snapshots; 3.0d's end; ex_3.0_1 (rockets, the lightning gun banned); ex_3.0_2 at update 260 (rail); ex_3.0_3 (rockets). Each plays under its own saved settings (rule 10) |
| Pay | Section 3: one weight for every weapon's damage (open, the owner's) |
| Checks | 200 games every 20 updates against 3.0d's end (the control, rule 21); 100 games each against ex_3.0_2 and ex_3.0_3 at the same checks |
| Length | Set at the go |

## 1. Kept from ex_3.0_2 and ex_3.0_3

| Kept | What it is | The evidence (ex_3.0_2, update 0 to 260) |
|---|---|---|
| The rail's flick inputs A1-A8 | Aim error to where the enemy will be when the rail can fire, his size in degrees, when he crosses the crosshair and for how long | The weights on the new columns 0 -> 9.94 (he reads them); flick error 18 -> 13.8 degrees |
| The out-of-sight inputs B1-B9 (rail, rockets) | Aim error to where the brain says he will appear, and the floor there for a rocket | Rail pre-aim error 37 -> 29 to 33 degrees |
| The flick lesson (rail) | The aim label scores his crosshair at the moment the rail can fire, misses on a smooth curve | Rail hit rate 54% -> 77% |
| The click lesson (rail, shotgun) | "Fire now or wait", judged by the later shot's damage less what he took waiting | Fired on ready-hit rail frames 27% -> 38% (33% at the end) |
| The pre-aim lesson (rail, rockets) | Out of sight, his crosshair scored by where the enemy came out | Rail as above; rockets 35 -> 43 degrees (worse, on few rocket frames): read again in ex_3.0_3 |
| The lightning gun out of the aim label | The label judges rail, machine guns, shotgun, gauntlet | 3.0g's collapse began with the label raising lightning accuracy (W-208); the lightning gun is 3.0d's strongest already |
| ex_3.0_3's rocket columns R1-R8, the rocket lesson and the rocket click | `docs/exploiters/ex_3.0_3.md` | Only if ex_3.0_3's readouts show them used and its rockets carrying |
| `DMG_W`, `UNOWNED_IN_PAY` as per-player settings | Each save carries its own pay by weapon | Needed so each exploiter plays under its own |

## 2. Fixes (each one a fault seen in a run)

| Fix | The fault | Seen in |
|---|---|---|
| **The chooser's scores bounded on its output**: centred over the nine weapons, `3 x tanh(score / 3)`, plus `0.01 x` their mean square in the size cost; `g30_chooser_pull` deleted | The pull held only the last layer's weights; the layers below grew and pushed the spread to 5.94 (rail 380 times another's odds) | ex_3.0_2 (spread 2.9 -> 5.94, last layer 1.12 throughout), 3.0g (0.14 -> 3.5) |
| **The click trigger's cost back to 0.01** (ex_3.0_2 set 0.001) | Its add grew 0.05 -> 0.77 against ex_3.0_1's 0.114 | ex_3.0_2 |
| **The aim label runs the whole update** (`_aim_budget` deleted, the label at half the usual pay's push) | The budget stops the label and its pulls mid-update and leaves PPO to move the aim unopposed for the rest | 3.0g (W-208, `docs/runs/3.0h/CARD.md` H1) |
| **The hold trigger's reading layer in its pull** (`move_aim.v3.read_hold.` added to `G30_FIRE_PULL_PFX`) | It grew to 3.12x outside every pull | 3.0g (`3.0h/CARD.md` H3) |
| **The holding places** (`HOLD_TARGETS`, false since 3.0d): either on or deleted | A switched-off part kept (rule 7) | settings/game.toml |
| Kept from W-218 to W-224, already in the code | Graphics memory in pieces (`expandable_segments`); the hold trigger's per-weapon layers in its size cost; the watcher's raised marks | 3.0d-rr, ex_3.0_1, ex_3.0_2 |

The chooser and the click are the same fault twice: a pull on a part's weights does not bound what the part adds to his choice. The
right form is a cost or a bound on the output, as the keys', the hold trigger's and the aim's adds already have (`ppo_loss30.f30_size_cost`).

## 3. The pay (open, the owner's)

| | Recommended | The owner's earlier thought (W-222) |
|---|---|---|
| Damage dealt, a point | **One weight for every weapon**: 1 (as 3.0d), or 0 for all with the judge carrying the fight | The lightning gun 0, the others 1 |
| Damage taken | 0.9 | 0.9 |
| What it changes | The weapon he uses is the one that wins; the league's rail and rocket players punish a lightning-only player in the games he loses | Lightning damage pays nothing: he moves off the lightning gun whether or not that wins |

The evidence: in ex_3.0_2 the weights by weapon pulled him off the lightning gun before he could win without it (69% at update 80 ->
17.5% at 160, the training's win part -0.07 to -0.32 a player-minute). An exploiter may trade games for a style; the main line has one
goal (rule 16). The lightning loop the owner wants broken (W-210) is answered here by the opponents, not the pay.

## 4. The league

**The draw by results.** Today the league's opponent is a uniform draw: an anchor with chance `anchor_p`, else one of his last eight
snapshots (`teacher/train/pre_rollout30.py` `league_draw`, `np.random.randint`). (`docs/research/BOTS.md` calls it "PFSP-style": the code
has no weighting.) New: each opponent drawn in proportion to `(1 - his win rate against it)^2` over its recent games, with a floor so none
drops to zero (AlphaStar's prioritised fictitious self-play). The "decent chunk" is then set by results: ex_3.0_2 beats 3.0d's end 58.5%,
so at the start it is drawn most; once he beats it, less.

| Value | Set to |
|---|---|
| League matches, share of his matches | 0.5 (as today: the other half self-play) |
| The pool | His last 8 snapshots, 3.0d's end, ex_3.0_1, ex_3.0_2 (update 260), ex_3.0_3 |
| The weight | `(1 - p)^2`, `p` his win rate against that opponent over its last 200 games, at least 0.05 |

**Exploiters go stale.** ex_3.0_2 and ex_3.0_3 exploit 3.0d's weak points. Partway through, a new exploiter trained against 3.0x as it is
then (AlphaStar's main exploiters are retrained against the current main agent). Not in this run's card; a decision at its checks.

## 5. A new place to go: avoid (the owner, 12-18)

The owner: "as a choice 'avoid' in addition to 'chase' in the item list where he chooses to go to a place where he believes the enemy
WON'T be. This would be the right decision to do when for instance he is low on stack and has no control of items."

Sharpened 12-19 (W-235): "to stay out of contact with the enemy, meaning the enemy should not see him AT ALL". The rule below (the goal
farthest in seconds) is to be redrawn so that avoid's way keeps him out of the enemy's believed view; its readout is the share of
frames on avoid in which the enemy sees him (the aim: zero).

Today his places (`INTENTS`, `game/game_base1_aim.py`) are "none", the big items (mega, red armor, the rockets, rail and lightning gun,
the yellow armors), "EN" (chase: his way leads to the route goal nearest, in seconds of way, to where he believes the enemy is), and the
eight holding places (off). New:

| | |
|---|---|
| "AV", avoid | His way leads to the route goal farthest, in seconds of way, from where he believes the enemy is (the same belief as "EN": the brain's answer within `BRAIN_KNOWN` seconds), among the goals he can reach before the enemy can |
| Reached | Never: it holds while chosen; the head reads again on its usual turns, as for every place |
| Pay | None of its own: it pays by what it brings (rule 14). No hold, no minimum time (rule 33) |
| Inputs he needs to choose it | His stack against the enemy's believed stack, the items' timers and who took them last (to check that each is an input today: "give him the fact explicitly", the owner 12-11) |
| A believed place older than the belief's limit | No avoid (as "EN") |
| Shown wrong if | He avoids with the larger stack or with items to take; or never avoids when the enemy's stack is 100 above his |

## Readouts

| Readout | Working |
|---|---|
| Record and frag share against 3.0d's end; against ex_3.0_2 and ex_3.0_3 | Above 3.0d's own against each |
| The lightning gun, rockets, rail: in hand, share of his frags, damage a minute, by range and by map | All three carry; none under 15% of his frags |
| Lostworld (no rail), campgrounds, cure | Not lost as ex_3.0_2 lost them |
| The chooser's spread, by range and by whether he owns a loaded rail | Large only where one weapon is plainly right |
| The league's draw weights and his win rate against each opponent | The exploiters drawn most while they win |
| Avoid: chosen share, by his stack against the enemy's; his deaths in the 10 s after | Chosen when behind; fewer deaths after than when behind and not avoiding |
| kl; the click add; the aim's layers against their start | Under the marks set at the go |

## Hand-set or assumed, and what shows each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| The chooser's bound and cost | 3, 0.01 | The spread at the bound on most frames, or the chooser's add near 0 |
| The click cost | 0.01 | Fired on ready-hit rail frames falls under 30% |
| The aim label's level over the whole update | 0.5 | Turn and pitch move more than 3.0d's per update (0.013 to 0.017) |
| The draw's weight | `(1 - p)^2`, floor 0.05 | One opponent drawn more than half the league's games for 20 updates while his record against it does not move |
| League share | 0.5 | His record against himself's snapshots falls (he forgets self-play) |
| Avoid's goal | The route goal farthest in seconds from the believed enemy | He is caught on the way (deaths while avoiding above his deaths when behind) |

## Weaknesses, unasked

- The exploiters are frozen: whatever he learns against them is learnt against 3.0d's weak points, not his own.
- Every change opens together (rule 5): if his weapons spread, the readouts say which part moved, not the run.
- The league's pool is wider than any run before (five fixed saves with three shapes of weapon row): memory and the start's load to be
  measured in the pre-start.
- Avoid leans on the brain's belief of the enemy's place; where the belief is wrong he runs into him.

## Research check

- `docs/research/BOTS.md`: AlphaStar's league (main agents, main exploiters, league exploiters; prioritised fictitious self-play;
  plain self-play failed through forgetting and cycles); FTW's matching centred on 50% as the alternative if the league gets lopsided.
- `docs/research/DUEL_STRATEGY.md` (avoid): control is owning the big items and the weapons, and it snowballs (1.2); out of control,
  "steal a big one when he makes a mistake"; behind, "avoid unnecessary deaths, use surprise" (section 2). No guide found describes
  where to go while out of control: avoid is the owner's idea, not a measured pro habit.

## What the monitoring session reads

Written when the card is decided (`docs/runs/README.md`).

## Before the start (rules 19, 20)

1. ex_3.0_3 run and read (its parts kept only if used).
2. Build: the fixes, the draw by results, avoid, the pay; the start save; the run's files.
3. Tests: every new name has one (rule 8); off = identical against 3.0d's end; the pre-start.
