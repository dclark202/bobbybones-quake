# Aim: what was measured, what others did, and the two candidate configs (aim_a, aim_b)

Written 2026-12-06 by the planning session of the first repository, on the owner's word ("Send the config from 2.4i to the new
repo qlbot2 as aim_a and the 'new' one as aim_b along with the test results. Make this a single markdown file for the
history/research, include the other bot research with it ... I want this out of the existing repo"). Everything here was done in
the first repository's scratch data; nothing of it is in that repository's git.

**The requirement, in the owner's words (12-06):** "he *does not need to aim exactly like me* ... What is a requirement is that
the aim style feels comparable to human aim so that the game play feels natural. That's all." And: "I'm fine with his aim being
'a little better than humans' but it should feel close to it." Hitscan should sit "somewhere between the LG dominant play from
before and the pitiful hitscan that the last two have produced". The projectile aim (rockets, plasma) under aim6 and aim7 was "the
best they've been".

**Where it stands:** aim_a (2.4i's aim) is the recommendation and the owner's choice to proceed with ("Let's do this"). aim_b (a
planned-movement hand) lost to it on the test rig. A learning test of both was still running when this was written; its result
goes in the last section and decides which one 3.0c uses (`docs/BRIEF_3.0c.md`).

The pro demos and the owner's own play are used here only for facts about what a human hand does. No number of theirs is a target
for him (rule on the pro demos).

---

## 1. How we got here

| Config | Run | Hand | Lightning hit rate, his seat | The owner's play test |
|---|---|---|---|---|
| aim4 | 2.2e | Inertia, then a smoother at 4 Hz that opens with speed; 23 yaw steps | 42% (checks, both seats) | Fine |
| aim5 | 2.4i | The same chain with 61 steps, faster eyes, less noise (section 5) | 37% (checks), 41% (server) | "pretty solid, the LG felt good" |
| aim6 | 3.0a | Two smoothing stages at 8 Hz on the turn command | 23.5% rising to 31.4% | "far too jittery" |
| aim7 | 3.0b | aim6 with the command averaged over 100 ms first | 11.6% rising to 17.3% | Not played; lightning shots a minute fell from 180 to 38 |

The same 2.2e network in the opponent's seat hit 21-23% under aim6 and 9-11% under aim7: the average halved hitscan for a network
that had not trained under it.

Proposals made and withdrawn on 12-06, each for a stated reason:

| Proposal | Why it was dropped |
|---|---|
| aim6 with the stages at 6 Hz, noise before the filter, a cost on changing the turn command | Still a filter on his output; the owner: "any cap, he's just going to slam the range right below" |
| Turn decisions read every 50 ms with a straight line between them, error growing with the change asked for | The rig: no stronger than aim7, punishes over-correction less; its strength dial moved results only 3-7 points |
| He chooses a change of speed (a push), not a speed | The rig: its best aimer changes view speed by 1.7-2.0 a frame typically, about four times a person |

## 2. What the measurements show

All at 40 frames a second, yaw, lightning gun firing with the enemy in view. "Change of view speed" is how much the view's movement
(degrees a frame) differs from the frame before.

**The view:**

| Who | Frames | Change of view speed, typical / large / extreme | View lags the enemy's motion by | Share of view speed explained by the enemy's motion | Typical aim error | Share of movement above 6 Hz |
|---|---|---|---|---|---|---|
| Owner, 11-21 | 1,428 | 0.40 / 1.36 / 2.62 | 175 ms | 0.51 | 3.4° | 7% |
| Owner, 12-05 | 333 | 0.45 / 1.33 / 3.26 | 100 ms | 0.56 | 2.4° | 5% |
| Pros, 24 demos | 18,161 | 0.47 / 1.89 / 4.84 | 125 ms | 0.26 | 3.8° | 20% |
| 2.4i on the server | 785 | 0.61 / 2.21 / 6.17 | 100 ms | 0.55 | 3.1° | 14% |
| 2.2e on the server | 4,881 | 0.93 / 4.11 / 7.96 | 75 ms | 0.38 | 3.0° | 37% |
| 3.0a on the server (aim6) | 1,630 | 3.43 / 19.45 / 23.7 | 25 ms | 0.07 | 4.1° | 86% |
| 3.0b in the simulator (aim7) | 8,984 | 2.75 / 8.48 / 13.0 | 50 ms | 0.07 | 8.4° | 18% |

- People reverse view direction 10-15 times a second while tracking, with tiny amplitude. Reversals and frequency do not separate a
  person from him; the size of the change of speed does.
- People's movements come in units: median 100-125 ms long; a unit's length grows slowly with its size (about 80 ms x size in
  degrees to the power 0.25) and its peak speed with size to the power 0.8.
- After the enemy reverses, people's error rises to about 4-5° at 100-150 ms and settles. 3.0b's error is about 8° throughout.

**His own turn choice (3.0b, 7,227 lightning frames, the network's own probabilities):**

| | Value |
|---|---|
| Most likely step is the fastest (30° a frame) | 34% of frames |
| Step played is the fastest | 24% |
| Spread of the turn distribution, median | 5.6° a frame |
| Step played equals the most likely step | 40% of frames |
| Distribution has weight on both left and right | 39% of frames |
| Direction flips a second: step played / most likely step / distribution's mean | 11.4 / 9.1 / 9.3 |
| Change of command per frame, median / 90th | 6.0° / 30° |

2.2e in its own game: fastest step most likely on 22% of frames, 13.5 flips a second, spread 3.9° a frame. Its heavy hand turned
that into a fairly smooth view.

Every path samples every output from its full distribution each frame: training (`sim/train_duel_rnn.py` 3599, 9007), the checks
(`sim/test_suite.py` 1224), the server (`plugins/netpass.py` 1175). The training bonus for a wide distribution is 0.00125 on turn
and on pitch (`--ent-coef 0.005`, weight 0.25 each).

**What he senses of his own hand:** his view angles in his inputs are this frame's true view, hand noise included; the enemy he
compares with is 100 ms old. The mouse-speed input shows the hand's noise-free output. (`sim/duel_env.py` `observe`, about lines
10675-10924.)

## 3. What the traces showed

Plots: `data/aim_research/plots/` (copied from the first repository's scratch folder).

- **The owner's aim is a string of smooth bumps.** Each movement is one rounded pulse of view speed, 150-300 ms long. While
  tracking, his view speed is a smooth curve that follows the enemy's motion and overshoots a little. His error swings slowly and is
  often outside the target; hits come in bursts.
- **2.4i looks like that.** Smooth, small ripples, error within about 6°.
- **3.0a and 3.0b saw back and forth across the enemy**, 10° or more each way: several times a second under aim6, about four times
  under aim7. The turn choice underneath is square full-speed pulses one to three frames long.

## 4. Why he does it

- **It is not a strategy.** Scripted aimers that sweep on purpose, or over-correct, lose to a calm aimer under aim6 and aim7 by 2-4
  points of time on target.
- **His randomness reproduces it.** A calm aimer given 5.6° a frame of random spread on its speed choice produces a view changing
  speed by 3.3-3.5 typical / 8.1-8.6 large under aim6, with time on target falling from 48-53% to 29-34%.
- **So:** his turn choice is wide, often two-sided, and drawn fresh 40 times a second, and a per-frame speed hand passes it to the
  view. A filter blurs it at the cost of lag. Under aim7 the calm aimer is human-smooth (0.3 / 1.1) and on target 37-40%; 3.0b
  matched the over-correcting aimer (23-24%, 2.6 / 12) instead. The hand allowed good aim; he did not learn it in 120 updates.

What this does not explain: why his distribution stays that wide. The rig has no learning in it.

## 5. The two configs

### aim_a: 2.4i's aim as it ended

Read from `data/sim_runs/duel_gru_2_4i/live.json`, `docs/runs/2.4/2.4i/aim2_env.cmd` and `train.cmd` in the first repository.
**2.4i's `train.cmd` carries its start values (10 Hz, no inertia); the live file's end values are what played and are what aim_a
means.**

| Part | Setting | First repository's name and value |
|---|---|---|
| What he chooses | A turn speed every 25 ms: 61 yaw steps, 35 pitch | `MOUSE_DENSE` 1 |
| Midpoint steps | Open, with their level bias restored | `TURN_MID_G` 1, `MID_BIAS_LEVEL` 1 |
| Inertia | The view keeps 75% of its speed each frame on commands over 1° a frame, 20% on smaller ones | `MOUSE_SMOOTH` 0.75, `MOUSE_SMOOTH_FINE` 0.2, `AIM2_SMOOTH_K` 1 |
| Top turn speed | 30° a frame (1,200° a second) | `TURN_CAP` 30 |
| Smoother | One stage at 4 Hz, plus 0.5 Hz for each degree a frame the view moves, only while view and command go the same way (4 Hz on a reversal) | `HAND_BAND` 1, `HB_FC` 4, `HB_BETA` 0.5, `HB_CODIR` 1 |
| aim6 and aim7 parts | Off | `HAND6` 0, `HAND7_AVG` 0 |
| Hand noise | Each frame, 5% of view speed + 0.015° | `MOTOR_NOISE` 0.05, `MOTOR_BASE` 0.015 |
| Enemy's position as seen | 75 ms old | `--react-ms 75` |
| Enemy's speed as seen | 125 ms old | `VEL_DELAY_MS` 125 |
| Noticing a new enemy | 125 ms | `--acquire-ms 125` |
| Noticing a projectile | 75 ms | `PROJ_NOTICE_MS` 75 |
| Sight error | 0.38 x the enemy's apparent half-width (capped at 5°), drifting over 0.15 s | `PERCEPT_SIGMA` 0.38, `AIM3_SIZE_A` 0, `AIM3_SIZE_B` 1.0, `PERCEPT_TAU` 0.15 |
| Off-centre and slip errors, speed and range errors | Off | `AIM2_C_ECC`, `AIM2_C_SLIP`, their caps 0; `VEL_WEBER` 0, `VEL_MIN` 0, `RANGE_WEBER` 0; `AIM2_FOCUS_SIG` 1.0 |
| Flinch when hit | 0.008 per damage point up to 0.5, fading over 0.25 s | `FLINCH_PER_DMG` 0.008, `FLINCH_MAX` 0.5, `FLINCH_TAU` 0.25 |
| Built-in hitscan lead | Off (2.4i dialled it out) | `AIM5_LEAD` 0; `AIM3_LEAD` 1 (projectiles) stays |
| Mouse pad | 600° | `PAD_DEG` 600 |

Carried over from 3.0 on the owner's separate decisions, not part of 2.4i: zoom off (`ZOOM_OFF` 1) and the weapon keys on a hold of
their own (`WKEY_FREE` 1).

Every value in this table is checked against 2.4i's live file by the session that builds 3.0c, before a card is written (rule on
the settings check). Where this table and the live file differ, the live file wins and the difference is reported.

### aim_b: planned movements

A different kind of hand, not a re-tune. From the intermittent-control model of human aimed movement (section 7).

| Part | Setting |
|---|---|
| What he chooses | An aim point (an offset from where his view is heading) and the speed to arrive with |
| How often | Every 50 ms (2 frames) |
| Planning time | 50 ms between the choice and the movement starting; the plan starts from where the view will then be by the plans already made |
| The movement | The path to the aim point that changes speed least (a cubic in position), arriving 100 ms after it starts (variant P2: the arrival time set by the hand from the movement's size, 80 ms x size^0.25, between 50 and 300 ms); replaced when the next plan starts |
| Hand noise | Each frame, 10% of the planned speed + 0.03° |
| His own view in his aim inputs | As it was one sight delay ago, plus the movement he planned since (he does not see hand noise sooner than his eyes do) |
| Eyes | 3.0b's: position and speed 100 ms old; sight error 0.64 x 0.49 x apparent half-width |
| Needs | Two new outputs per axis (aim offset, arrival speed); his turn outputs cannot express it. Aim is learned from scratch |

## 6. The tests

All on a test rig, not the simulator: one axis (yaw), 40 Hz, scripted aimers tracking real enemy movement cut from the pros' demos
(18,890 frames), the owner's sessions (1,807) and 3.0b's games (9,259). Each stretch starts on target. An aimer's few numbers are
tuned on half the stretches and reported on the other half, 5 noise seeds. The score is the share of frames on target, not damage.
Scripts and full tables: `data/aim_research/test/`.

### aim_a against aim_b (the comparison the owner asked for)

Cells: share of frames on target / change of view speed typical / large. Eyes A = 2.4i's, eyes B = 3.0b's. Pros' streams:

| Hand, eyes | Calm aimer | Random, small | Random, medium | Random as he is | Jumping to full speed 10% of the time | 25% of the time |
|---|---|---|---|---|---|---|
| aim_a, A | .385 / .44 / 1.49 | .363 / .52 / 1.60 | .332 / .66 / 1.87 | .281 / .97 / 2.54 | .264 / 1.18 / 3.86 | .178 / 2.50 / 5.37 |
| aim_a, B | .401 / .40 / 1.29 | .374 / .46 / 1.37 | .341 / .59 / 1.60 | .279 / .86 / 2.19 | .277 / .95 / 3.58 | .182 / 2.09 / 4.90 |
| aim_b, A | .327 / .51 / 1.68 | .326 / .53 / 1.71 | .319 / .69 / 2.02 | .295 / 1.17 / 3.28 | .293 / .79 / 5.78 | .246 / 1.84 / 8.83 |
| aim_b, B | .347 / .72 / 2.31 | .347 / .73 / 2.34 | .338 / .86 / 2.59 | .307 / 1.30 / 3.65 | .310 / 1.05 / 5.97 | .257 / 2.04 / 8.91 |
| aim_b P2, A | .329 / .57 / 1.64 | .327 / .59 / 1.66 | .317 / .68 / 1.90 | .287 / .96 / 2.67 | .283 / .77 / 3.75 | .231 / 1.23 / 5.34 |
| aim_b P2, B | .340 / .51 / 1.47 | .339 / .53 / 1.51 | .327 / .64 / 1.77 | .293 / .94 / 2.63 | .288 / .71 / 3.78 | .230 / 1.17 / 5.50 |

Randomness: for aim_a, 1.5 / 3 / 5.6° a frame added to the speed chosen; for aim_b, 0.5 / 2 / 5° added to the aim point (and noise
on the arrival speed). "Jumping": the choice replaced by full speed (aim_a) or by an aim point 30° off (aim_b), random side.

Calm aimer on the other sources (on target): owner's streams aim_a .404 / .439 (eyes A / B), aim_b .28-.31; 3.0b's streams aim_a
.406 / .431, aim_b .32-.36.

Other measures, calm aimer, pros' streams:

| | Lag | Share explained | Error 100 / 200 ms after the enemy reverses | Movement above 6 Hz |
|---|---|---|---|---|
| aim_a, eyes A | 150 ms | 0.51 | 4.6° / 3.1° | 3% |
| aim_a, eyes B | 125 ms | 0.55 | 5.0° / 3.2° | 3% |
| aim_b, eyes A | 200 ms | 0.62 | 5.3° / 5.2° | 12% |
| aim_b, eyes B | 175 ms | 0.48 | 6.3° / 4.8° | 22% |
| The owner, recorded | 175 ms | 0.51 | 3.6° / 5.0° | 7% |
| The pros, recorded | 125 ms | 0.26 | 4.7° / 4.0° | 20% |
| 2.4i on the server, recorded | 100 ms | 0.55 | 3.8° / 2.6° | 14% |

What it shows:

- **aim_a is stronger with a calm aimer** on every source by 6-13 points, and its view is inside what people's hands do.
- **aim_a recovers faster after a reversal** (about 3° off at 200 ms; aim_b 5-6°).
- **aim_b's one advantage is small**: it loses less time on target to a random aimer. Its view does not stay smoother, and with
  full-speed jumps it gets worse at the high end.
- **Neither looks human when he jumps to full speed a quarter of the time.** That habit has to go under any hand.
- **Sweeping gains nothing under either** (aim_a -2 to -4 points; aim_b within 1 point).

### Earlier rig results the comparison rests on

| Hand | Calm aimer on target (pros / owner / 3.0b's streams) | Its view, typical / large | Over-correcting aimer |
|---|---|---|---|
| aim6 | .48 / .55 / .53 | 1.0-1.3 / 3.0-4.3 | Ties the calm one: shaking is free |
| aim7 | .38 / .36 / .40 | 0.3-0.4 / 1.0-1.7 | .23: shaking costs half |
| aim_b, sight 100 ms, plan every 50 ms | .35 / .36 / .37 | 0.5-0.8 / 2.3-3.7 | Within 1.5 points |
| aim_b, sight 50 ms | .46 / .49 / .50 | | |
| aim_b, plan every 100 ms | .31 / .29 / .31 | | |

- aim_b's strength is set by the total delay (sight plus planning); its hand noise moves the result 0-4 points.
- aim_b's closest setting to the owner's recorded movement: view 0.34 / 1.63 (his 0.40 / 1.36), lag 200 ms (175), units 100 ms
  (125).
- The recorded views on the same stretches, for context: owner .33-.39 on target, pros .27-.28, 2.4i .41, 3.0b .19-.20.

### What the rig cannot show

One axis. No flicks: every stretch starts on target, which flatters every aimer (aim_b's closest-to-owner setting falls from .32
to .20-.22 counted from 300 ms in). The enemy's movement is replayed and does not react. The score is frames on target, not
lightning damage. It did not reproduce any incentive to sweep under the old hands, so it cannot say why he does. **Nothing here
shows what a network learns under either hand.**

## 7. Research: how human aim is built

| Finding | Source | What it means here |
|---|---|---|
| Intended movement is intermittent: a new plan about every 100 ms, each run without feedback as a smooth movement | Craik; Miall 1993; Gawthrop, Loram et al. 2011; Bye and Neilson's BUMP model | Human aim is plans, not a speed chosen 40 times a second |
| A reversal costs more than a continuation: 250 ms for a discrete move, 350 ms for a speed-controlled system, 550 ms for an acceleration-controlled one (13 ordinary subjects) | van de Kamp et al. 2013 | Unknown for experts |
| Error grows with the size and speed of a movement; that makes smooth bell-shaped movement the best policy | Harris and Wolpert 1998; Meyer et al. 1988 | The speed-accuracy trade-off lives in the hand, not in the pay |
| A learner trained under such noise with no effort term produced smooth, bell-shaped reaching and Fitts' law | Fischer et al. 2021 | Reaching, not tracking; no test without the noise |
| A learner on top of a fixed hand model reproduced people's mouse paths and click timing on moving targets. The hand plans the smoothest movement to where the target is expected to be, a new plan every 100 ms; noise is 20% of hand speed along the movement, 2% across. The learner chooses only how far ahead to aim and when to click | Do, Chang and Lee, CHI 2021 (read in full) | The model aim_b is built from. Its learner never controls the mouse path |
| People keep their own correction gain low around their delay; a high gain around a delay oscillates | McRuer's crossover model | An over-correcting aimer shakes |
| A cost on effort in the pay helps only if scaled well and costs performance | Seyde et al. 2021; Fleig et al. 2025 | He pays it whenever shaking wins |

Not answered by the literature: how well experts track a target that reverses unpredictably; the noise sizes for a mouse hand in
view degrees; whether size-dependent noise alone stops a learner shaking in tracking.

## 8. Research: what other shooter bots did

| Bot or agent | How aim is represented | Limits | Reported |
|---|---|---|---|
| Quake III bot (`ai_dmq3.c`, `ai_main.c`) | Ideal view angles from a noisy target point; the view turned toward them | Target point offset up to 20 units x (1 - accuracy), redrawn each think; accuracy cut for hitscan by distance and by 0.7 when the enemy reverses; turn = a factor of the angle difference, capped 240-1,800° a second; reaction 0-1 s; fires only inside a cone | Aim and reaction still beat most people |
| Unreal Tournament 2004 (`Bot.uc`) | One aim-error angle per shot | Smaller if the target stands still or moves steadily; larger just after sighting and larger again for instant-hit weapons; larger when just hurt or falling | The nearest to "hitscan tuned on its own" |
| Counter-Strike 1.6 (`cs_bot_weapon.cpp`) | Aim point = enemy + an offset that drifts toward a random goal | Goal redrawn every 0.25-1 s; accuracy improves over 2-5 s only while the bot's own view holds still; any view movement resets it; first-shot delays | Error cannot be averaged away |
| Counter-Strike: Global Offensive (`cs_bot_vision.cpp`) | The same, with a spring hand | View acceleration = stiffness x angle off - damping x speed, capped (3000 / 150 / 30 attacking); a big flick brings a big error that then shrinks; reaction time as a queue of past enemy states | Scripted, not learned |
| Xonotic bot (`aim.qc`) | Desired angle with an offset, then a lagged blend | Offset redrawn every 0.2-0.5 s; a stale copy of the aim updated every 0.5 s less 0.05 per skill point | |
| Halo 1 | Bursts that start beside the target and sweep onto it at a capped angular speed | | "No AI has perfect aim" |
| DeepMind's Quake III Capture the Flag agent | A few discrete view steps, 15 decisions a second, each repeated 4 frames; no filter | A 267 ms observation lag in training; hits discarded afterwards without retraining | 80% tag accuracy against people's 48%; still won at human accuracy |
| Pearce and Zhu, CS:GO by imitation | 19 x 13 uneven mouse bins, 16 decisions a second | None | Sampling gave "jerky, unnatural movement", so the most likely bin was taken; each move halved and applied twice to look less stilted |
| Riot, a Valorant-like 2v2 by imitation (2025) | 15 x 11 joint yaw-pitch bins, 16 decisions a second | None | Judged human 30% of the time |
| MLMove (Durst et al. 2024) | The learner outputs movement only; aim is a spring to the target every tick | | Shots-per-kill closest to pros |
| Bot Turing-test winners (UT^2, MirrorBot) | Scripted aim under an evolved controller | Accuracy lowered by fast movement and distance | Judges' tells: fires too soon after first sight; stays locked on while dodging; aim too good most of the time |

What recurs:

1. **The limit sits on what he perceives or on the movement he plans, never on raw mouse output.** Every shipped bot.
2. **Error tied to the target's change of direction** (Unreal, Quake III, Xonotic's lagged aim) is the hitscan-specific lever.
3. **Error tied to the bot's own view motion** (Counter-Strike) is the direct counter to shaking.
4. **Learners that had no aim trouble decided 15-16 times a second**, with nothing between the decision and the view to drive.
5. **No one reports a learner safely driving a spring or filter hand.** Ours is the only case found, and it failed.

From the cheat and anti-cheat work (what a believable trace needs): successive mouse steps correlate strongly in people (0.66
against 0.04 for a naive aimbot); less and slower pitch than yaw; occasional overshoot; no dead-stable lock once on target.

Not found: any published self-play duel bot for Quake Live or its relatives with an aim model; any source tuning a continuous-beam
weapon specifically.

## 9. Verdict so far

- **aim_a for 3.0c.** It is the only config the owner has played and found natural, its recorded view measures like a person's,
  it beats aim_b on the rig, and it needs nothing built.
- **aim_b is not ready and not better.** It is the better-grounded model of how people move, and it shrugs off a random aimer
  slightly better, but it is weaker, slower after a reversal, needs new outputs, and no network has learned it.
- **Open under any hand:** his wide, two-sided, per-frame turn choice. 2.4i's network did not have it to a degree that showed.
  Whether a network started from 2.2e's end loses it under aim_a is what 3.0c's first checks show.

## 10. The learning test (pending when this was written)

The same small learner (PPO, a 64-unit memory, paid only for lightning hits, actions sampled) trained from nothing under aim6's
hand, aim_a's hand and aim_b, on real and generated strafing targets. It checks itself first: under aim6 it should come out shaky
(as 3.0a did) and under aim_a smooth (as 2.4i did). If it does not, it cannot judge aim_b and says so.

Result: *not yet in.* It lands in the first repository's `data/sim_runs/scratch_aim8/learn/`; whoever reads it copies it to
`data/aim_research/learn/`, fills this section, and applies the rule in `docs/BRIEF_3.0c.md`.

## 11. Where the data is

| What | Where |
|---|---|
| Scripts, tables, results of the rig; the trace plots; the measurement tables | This repository, `data/aim_research/` (not in git): `test/`, `plots/`, `out_*.txt`, and the measuring scripts |
| The recordings they were made from (large) | First repository, `data/sim_runs/scratch_aim8/` and `data/sim_runs/scratch_jitter_30a/pro_streams.pkl` |
| 3.0b's run report | First repository, `docs/runs/3.0/3.0b/REPORT.md` |

## Sources

Motor control: [Gawthrop et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3043535) · [van de Kamp et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3536613) ·
[Loram et al. 2014](https://e-space.mmu.ac.uk/580113/) · [Susilaradeya et al. 2019](https://elifesciences.org/articles/40145.pdf) ·
[Harris and Wolpert 1998](https://www.doi.org/10.1038/29528) · [Bye and Neilson 2008](https://www.pubmed.gov/18774616/) ·
[Do, Chang, Lee 2021](https://dodoseung.github.io/paper/point_and_click_simulation_model.pdf) ·
[Park and Lee, click planning](https://cookingfoil.github.io/paper/paper_ICP.pdf) · [Fischer et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8280157) ·
[Fleig et al. 2025](https://arxiv.org/abs/2503.02571) · [Donovan et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9744923) ·
[Warburton et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10411933) · [Seyde et al. 2021](https://arxiv.org/abs/2111.02552) ·
[Mysore et al. 2021](https://arxiv.org/abs/2012.06644)

Bots and agents: [Quake III ai_dmq3.c](https://raw.githubusercontent.com/id-Software/Quake-III-Arena/master/code/game/ai_dmq3.c) ·
[UT2004 Bot.uc](https://raw.githubusercontent.com/Deaod/UT2004/master/UnrealGame/Bot.uc) ·
[CS 1.6 cs_bot_weapon.cpp](https://raw.githubusercontent.com/s1lentq/ReGameDLL_CS/master/regamedll/dlls/bot/cs_bot_weapon.cpp) ·
[CS:GO cs_bot_vision.cpp](https://raw.githubusercontent.com/perilouswithadollarsign/cstrike15_src/master/game/server/cstrike15/bot/cs_bot_vision.cpp) ·
[Xonotic aim.qc](https://raw.githubusercontent.com/xonotic/xonotic-data.pk3dir/master/qcsrc/server/bot/default/aim.qc) ·
[Halo actor_variant](https://c20.reclaimers.net/h1/tags/actor_variant/) · [FTW](https://arxiv.org/abs/1807.01281) ·
[Pearce and Zhu](https://arxiv.org/abs/2104.04258) · [Riot 2025](https://arxiv.org/html/2501.00078v1) ·
[MLMove](https://arxiv.org/html/2408.13934v1) · [UT^2 slides](https://nn.cs.utexas.edu/downloads/slides/schrum.cec2011ws.pdf) ·
[GAN-Aimbots](https://arxiv.org/abs/2205.07060) · [BotScreen](https://softsec.kaist.ac.kr/~sangkilc/papers/choi-usenix23.pdf) ·
[AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) · [OpenAI Five](https://cdn.openai.com/dota-2.pdf)

Read from source or paper on 12-06 except: the crossover model, minimum-jerk and Meyer's square-root law (from memory of the
literature); the Quake III thesis, Booth's GDC slides and MLMove's supplement (not read).
