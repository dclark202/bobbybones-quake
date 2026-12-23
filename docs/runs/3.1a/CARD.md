# 3.1a: the next main line, with the exploiters in his league (the card)

*Called 3.0x until 2026-12-20 (W-253); the owner's quoted words and older records keep that name.*

**Status: a draft; nothing is built for this run yet.** The name is the owner's working name. This is the weapons run he set as a condition
of the meld (W-209, the draft `docs/runs/3.0h/CARD.md`). The rows named are `WORKLOG.csv`'s; the draft began as W-225.

| Decided | Where | Row |
|---|---|---|
| Every fix since 3.0d; the new rail and rocket inputs and their lessons | 1, 2 | W-247 |
| The rows marked "Agreed" or "Decided" in 2.5 and 2.6; the test of 2.8 | 2 | W-248, W-268 |
| Plasma, shotgun and grenade inputs | 1.3 | W-252, W-253 |
| One wait rule for the rail and the rockets | 1.2 | W-269 |
| His own splash: "own splash risk" corrected, and "this rocket would kill you" told to the trigger; no change to the pay | 1.1 | W-283 |
| When to change weapon: the fact reader given a real say, two new facts a weapon, "a shot now would hit" taught for every weapon, a switch lesson for the rail | 1.4 | W-280 |
| Cover from plasma and explosions | 2.5 | W-268 |
| The new maps: the areas as drawn, the enemy's place in two steps, each target's exposure | 2.5 | W-273, W-275 |
| Machine gun damage pays 0; the far-rail bonus stays at 0.2; lightning pays less than 1 | 3 | W-251, W-272, W-269 |
| The rail and rocket exploiters at 20% of his games each until he beats each | 4 | W-269 |
| The three exploiters named: rail ex_3.0_2, rockets ex_3.0_3, lightning 3.0d's end; the shares of his games as they were | 4 | W-281 |
| Avoid: a learnt pointer over the places, a charge for being seen that never taxes the choice | 5 | W-274 |
| Two new beliefs: the enemy sees him; the enemy's health and armor apart | 5 | W-257 |
| The critic that sees the truth | 6 | W-263, W-264 |

| Still open | Where |
|---|---|
| Lightning's weight, 0.1 to 0.5, and whether it changes in the run: an experiment, parked by the owner | 3 |
| His time to notice: probably 175 to 200 ms, reaction 100 ms unchanged; not committed | The owner's plan |
| The size of avoid's charge and the pointer's starting weights | 5 |
| The specialists as aim teachers (their cost in graphics memory first); the switch lesson's second step, rockets | 1.4 |
| Two suggestions of the session's on weapons: his own weapon's hum, more starts with several weapons | 1.4 |
| A forecast of the enemy's area 8 s ahead | 2.5 |
| The rows of 2.5 and 2.6 with no mark; the critic that reads the dice | 2.5, 2.6, 6 |
| How the run is structured, one leg or two: a proposed approach below | "How it could be run" |
| The run's length | Set at the go |

## The aim

**What 3.1 is for (the owner, 2026-12-20, `WORKLOG.csv` W-254):** to prepare for the meld. The network stays the old stack with parts added
to it until 3.1 succeeds; then the meld (4.0) retrains it as one network. "Success means * multiple weapon usage * reasonable limitations on
aim * 'avoid' as a viable strategy." 3.1a is its first run; a run of 3.1 is read against these three at every check:

| The owner's words | Read as | Today |
|---|---|---|
| "multiple weapon usage" | Each of the three weapons' share in hand, of frags, and owned, beside the three specialists' own (goal 2 below). Judged by feel; no marks set (owner, 12-20) | Read at every check |
| "reasonable limitations on aim" | Time from the enemy entering his view to the shot, and his accuracy by weapon, against people's measured limits (rule 12) | The accuracy is read; the time is not measured yet |
| "'avoid' as a viable strategy" | How often he chooses it, how long the enemy does not see him, and whether he wins more from there (section 5) | Not built yet |

The middle column is the session's proposal, not the owner's word.

A main line that **owns and uses the three weapons** (the lightning gun, rockets, rail) and beats 3.0d's end, trained by self-play
with the exploiters in his league so he meets a rail player and a rocket player as well as himself.

The owner, 12-18: "train a 3.0x model with the additional inputs and changes since 3.0d, with exploiters making up a 'decent' chunk of
the league"; "select what aspects of _2 and _3 to keep in the main line (rail inputs seem good, etc.)".

## The owner's plan after playing ex_3.0_2 (2026-12-19, `WORKLOG.csv` W-242)

He played the rail specialist (ex_3.0_2 at update 260, `!version rg` on the public server): "he's pretty difficult to beat. the aim is
really on point, the rail lessons definitely worked that time around." His goals for 3.1a, **before the meld**, in his words: "I believe
now he can learn these things in his current form."

1. **Rockets to the rail's level.** ex_3.0_3 (the rocket exploiter) is the step; what it shows works comes into 3.1a (section 1).
2. **The three weapons kept in use.** "even 50% of the usage kept between the three weapons versions (calling 3.0d a LG specialist)":
   "half" was meant loosely: there are no set marks yet, it is judged by feel (owner, 12-20, W-256). Read beside: 3.0d's end for the lightning gun, ex_3.0_2
   at update 260 for the rail (70.8% in hand, 93.8% of his frags at its end check), ex_3.0_3's end for rockets. The readout is each
   weapon's share in hand and of frags at every check, beside the three specialists' own numbers (Readouts).
3. **Avoid: stay out of contact.** "an 'avoid' option (to stay out of contact with the enemy, meaning the enemy should not see him AT
   ALL)". This sharpens section 5: the goal of avoid is that the enemy never has him in view, not only distance. Section 5 is
   drawn to this.

"If we can get [these] we will have an incredible bot. This seems to be the plan to me, before the meld."

**To keep in mind, not a change yet:** "I think the reaction time is maybe a bit too low, I was basically just getting completely
denied the whole game because he shoots faster than I can react. Maybe that's not all bad, but it's definitely something to keep in
mind for 3.0x." The rail specialist plays with the decided eyes (react 100 ms, acquire 175 ms, aim_1.0); what to look at before 3.1a
is his time from the enemy entering his view to his rail shot, against the people's measured limits (rule 12), on the server's
recorded games (`data/public_server/`). 12-21 (W-269): one server tick (25 ms) more to notice, 175 to 200 ms, is what he would "probably
accept", "not committed yet"; the reaction to an enemy already in view stays 100 ms.

## How it could be run: a proposed approach, not decided (W-276)

The session's proposal; the owner 12-21: "I think it makes sense. Just add that as a proposed approach. We'll decide on it fully later." He is
fine with "several days if that's needed". Two legs, each from the best save of the one before:

| Step | What | Roughly |
|---|---|---|
| Build and check | The fixes and leg 1's parts; the pre-start | Before the start |
| **Leg 1, weapons (3.1a)** | From 3.0d's end: the two exploiters at 20% each, the weapons' inputs and lessons, cover, the truth critic. The brain learns the areas and places, and nothing reads them yet | 250 updates, 2 days |
| Decision | Does he use the three weapons and beat 3.0d's end? The owner's | |
| **Leg 2, strategy (3.1b)** | From leg 1's best save: each target's exposure and avoid switch on, on a brain that knows the maps by then | 300 to 400 updates, 3 days |
| Play test, then the meld | | |

*Why:* ex_3.0_2 and ex_3.0_3 changed one main thing and learnt it; 3.0f and 3.0g carried more at once and collapsed. *Not what was asked:* avoid
starts in the second leg, because it hides by the brain's guess of the enemy's area, which is random at first. *The other way:* one run of about
five days, the brain first trained on games 3.0d plays; simpler, and harder to learn from if it goes wrong.

*When to look:* updates 20 to 60, is anything broken; 100 to 150, are the weapons spreading (a dip is normal: ex_3.0_2 fell to 17.5% at 160 and
ended at 58.5%); 250, better or not. Every check's save is kept. The lengths are at ex_3.0_3's pace (12.3 minutes an update, 117 a day); the
new parts' cost is measured in the pre-start.

## What it is

| | |
|---|---|
| Learner | One network, self-play, from 3.0d's end made ex_3.0_3-shaped (the weapon rows 71 wide, every new reader at zero): update 0 plays 3.0d's end but for the corrected inputs (section 2.7) |
| League | His own recent snapshots; the three exploiters: rail ex_3.0_2, rockets ex_3.0_3, lightning 3.0d's end (section 4 has their files). The rail and the rocket exploiter 20% of his games each (section 4). They are meant to overuse their weapon, "so he always has a stream of LG/rocket/rail opponents" (the owner, 12-21). Not ex_3.0_1 (owner, 12-20, W-256). Each plays under its own saved settings |
| Pay | Section 3: machine gun 0, lightning below 1 (an experiment), every other weapon 1, the far-rail bonus 0.2 |
| Checks | 200 games every 20 updates against 3.0d's end (the control, rule 21); 100 games each against ex_3.0_2 and ex_3.0_3 at the same checks |
| Length | Set at the go |

## 1. The inputs and the training method he takes over

The owner, 12-20 (`WORKLOG.csv` W-247): "3.0x the next main line bot needs to have all the trainer and game bug fixes through 3.0h and then the
additional ones from the exploiters ... along with the new rockets and rail inputs and training methodology." Sections 1 and 2 are that list, checked
against the code on 12-20 (commit db427b3). ex_3.0_3's result (`docs/runs/ex_3.0_3/RESULT.md`) decides the rocket values in it, not whether its inputs and lessons come in.

In the **State** columns:
- **In**: in the code, acting for every player; nothing to do.
- **Set**: in the code, but off unless the run file and his start save say so (section 2.7 lists every such value).
- **Build**: not in the code yet.

### 1.1 New inputs (the weapon rows, `game/weapon_rows.py`; each with its own "known" flag)

| Inputs | What they tell him | From | State |
|---|---|---|---|
| **Rail, A1 to A4** | Aim error to where the enemy will be when the rail can fire (left-right and up-down, coarse and fine) | ex_3.0_2 | In, with his start's shape |
| **Rail, A5 and A6** | The enemy's size in degrees | ex_3.0_2 | In |
| **Rail, A7 and A8** | Seconds until the enemy crosses his still crosshair, and for how long | ex_3.0_2 | In |
| **Rail and rockets, B1 to B4** | Aim error to where the brain says a hidden enemy will next appear | ex_3.0_2 | In |
| **Rockets, B5 to B9** | Aim error to the floor there, and the rocket's flight time to it | ex_3.0_2 | In |
| **Rockets, R1 and R2** | How far from the enemy a rocket along his crosshair bursts, and the damage it deals | ex_3.0_3 | In |
| **Rockets, R4, R5, R8, R15, R16** | Where and when an enemy in the air lands, whether a rocket gets there in time, and a clear line to it | ex_3.0_3 | In |
| **Rockets, R9 to R13** | The direct hit in the air: the time margin, the box's size, a clear line, "my rocket threw him up" | ex_3.0_3 | In |
| **Rockets, R14** | How long the rocket has been ready | ex_3.0_3 | In |
| **Rockets, S1 to S5** | The splash spot: aim error to the best floor, wall, ledge or ceiling point, its worth, its flight time, and the worth of the spot under his crosshair; for an enemy seen or hidden | ex_3.0_3 | In |
| **The trigger, four rocket facts after the turn** | Burst distance, damage, own splash and spot worth along the view the shot really leaves on | ex_3.0_3 | In |

There is no R3, R6 or R7 (`docs/exploiters/ex_3.0_3.md` section 2). The rows are 71 columns wide. ex_3.0_2's weights on its new columns grew from 0 to 9.94, so he
reads them. **New here:** in ex_3.0_2 the rail's inputs A1 to A8 still read the old, wrong predictions (section 2.2); in ex_3.0_3 they are right but the rail has
no lesson. 3.1a is the first run with both.

**His own splash, so that he knows of it (decided by the owner 12-22, W-283).** "I'm really not too concerned about the self damage, it happens. Mostly I think we need the minimal
inputs/changes to make sure he *is aware* of the self damage as a possible issue." Two things, no change to the pay:

| Change | What it is | State |
|---|---|---|
| **"Own splash risk" corrected,** and the same fact after the turn | Today measured from his eye to the burst, against 120; the game measures from his body and halves it. It reads 0 for some bursts that hurt him (10% of ex_3.0_3's self-damage). To be: the points he would really take, by the game's own rule | Build |
| **New fact for the trigger: this rocket would kill you** | 1 when that damage is at least what his health and armor can take now; at 42 health and under only. No input says it today; ex_3.0_3 killed himself 1.1 times a game | Build |

Watched: his self-damage a rocket and self-kills a game (ex_3.0_3's end: 2.7 and 1.1).

### 1.2 The training method: where to aim, and when to fire

The owner calls it spatial and temporal gradient descent: "It works" (12-19). After the fact, the game works out what each choice he had would have done, and his
own odds are moved toward the better ones. It is training only: at play he sees nothing of it, nothing is dealt to him and nothing holds him (rules 14, 33).

| Lesson | How it works | Evidence | For 3.1a | State |
|---|---|---|---|---|
| **Where to aim** (61 x 35 turn and pitch steps) | Each step is scored by what a shot at that view would have hit | Lightning hits 43.5% to 57.5% in 3.0f's pilot | Rail, rockets, machine guns, shotgun, gauntlet. **The lightning gun stays out**: it is his strongest already | Set |
| **The rail's flick** | From 0.5 s before the rail can fire: scored where his crosshair is when the shot can go. A miss costs -0.1 x log(1 + error / 5 degrees) | Rail hits 54% to 77%; flick error 18 to 13.8 degrees | In | Set |
| **Rockets in view** | From 0.10 s before the rocket is ready: a rocket is flown along every step on the recorded game (enemy within 500 units, at most 0.6 s), worth its damage less 0.9 x his own splash. Every step that misses slopes toward the enemy | ex_3.0_3: damage a rocket 24 to 35 by update 160, then flat | In | Set |
| **Rockets at a hidden enemy** | The same for an enemy believed under 2.5 s ago. A miss slopes to the nearest step that hurts him, never into the wall. Its own level, so the many frames in view do not drown it | ex_3.0_3: better to update 160, then lost (13.5 to 9.2 a rocket) | Open | Set |
| **Pre-aim out of sight** (rail, rockets) | The last second before the enemy shows beyond 500 units: scored by where he came out | Rail 37 to 29-33 degrees; rockets 35 to 43 (worse, few frames) | In; read again in ex_3.0_3 | Set |
| **Fire now or wait, rail and shotgun** | On ready frames he did not fire, a hit on offer or his view within 4 degrees: the shot now against his next real shot within one reload, less 0.9 x the damage taken meanwhile | Fired on ready rail hits 27% to 38% (33% at the end) | In | Set |
| **Fire now or wait, rockets** | The same within 15 degrees, seen or hidden. Waiting is charged the rocket time lost, only where a rocket really followed (W-245). The damage taken is not charged | ex_3.0_3: fired at once 46% to 32%; at a hidden enemy he fired three times as often from 160 to 271 | In | Set |
| **The rocket trigger kept from becoming certain** | An entropy bonus on his fire choice while a rocket is ready (0.5 x 0.005) | ex_3.0_3: his chance to fire stayed at 0.18 to 0.2 | In | Set |
| **"A shot now would hit"** | The every-frame part learns it from the aim lesson, 0 or 1 | 3.0f on | In | In |

**How the lessons are bounded:** each lesson's push is matched to the usual pay's on the same outputs, at most 3 times it, and its push on his memory is at most half the
usual pay's, each lesson on its own.

**One wait rule for both (decided by the owner 12-21, W-269).** Until now the rail's wait lesson charged all the damage he took while waiting and the rockets' none. Firing now does not stop the enemy
shooting unless the shot kills him, so the rule for both: waiting is charged the damage he took after the moment the shot now would have killed (the enemy's
health and armor within the shot's damage), and nothing otherwise. Shown wrong if: fired on ready rail frames with a hit on offer falls under 30%.

### 1.3 Plasma, the shotgun and grenades: the same inputs (decided 12-20, W-252, W-253)

The owner: "We can also consider prefire and aim mechanisms for plasma and grenades for 3.0x." He had left them for after the rail's and rockets' inputs worked (W-219).

**Today** (200 games of ex_3.0_3's start, after two updates, against 3.0d's end; pre-start 20261220_0317):

| | Plasma | Grenades |
|---|---|---|
| In hand, his / 3.0d's end | 0.7% / 1.0% | 0.05% / 0.04% |
| Frags, his / 3.0d's end | 0.3% / 0.6% | Almost none |
| Shots that hit, his | 27% | 5 shots in 200 games: no number |
| Shots fired with the crosshair off the aim point, his | 70% | No number |
| Inputs | Aim error to the meeting point (corrected, 2.2), flight time, the floor there | Aim error of the arc (corrected), flight time |
| Missing | Anything for a hidden enemy; a shot's worth along the crosshair; every lesson | The same; where a grenade lies when its 2.5 s fuse ends |

Plasma can carry: without the lightning gun it rose from 5% to 13% of ex_3.0_1's frags, with no lesson at all.

**The weak point of both:** a lesson only teaches on frames with that weapon in his hand. At 0.7% of frames plasma has little to learn from, and at 0.05% grenades have nothing. The aim
lesson cannot make him pick them up; the pay and the weapon chooser must.

**Decided (the owner, 12-20, W-252):** plasma and grenades get the rockets' kind of input, the shotgun the rail's: "Not trained explicitly, but they have the same aim types as those weapons,
so should be 'allowed to aim as well' as them." This takes the place of the plasma lessons recommended in W-248. The shotgun keeps the aim and fire-now-or-wait lessons it has.

| Weapon | Its row is given | Left out, and why |
|---|---|---|
| **Shotgun** | Where the enemy will be when it can fire, his size, when he crosses the crosshair and for how long (A1 to A8); where he next appears (B1 to B4); the damage a shot along the crosshair deals now, by its spread | |
| **Plasma** | What a ball along the crosshair hits and its damage, also after the turn; the hit in the air; where he lands; a clear line; where he next appears | The splash spot and the floor point (15 damage within 20 units: it must all but hit him); how long it has been ready (reload 0.1 s) |
| **Grenades, the direct hit** | What the arc along the crosshair hits, a clear arc, the hit in the air, the arc to where he next appears | The rocket's splash spot: a grenade does not burst on the floor, it goes off after 2.5 s |

These fill cells that are 0 today, so they add no column. To build: each weapon's own flight, a per-player value (older saves keep their zeros), general names for the columns, tests, the frame's time.
**Shown wrong if:** plasma's hit rate stays near 27% and the shotgun's near 22% once each is used enough to judge.

**Decided (the owner, 12-20, W-253): the grenade trap's inputs, T1 to T3, and nothing more for now:** "just make the inputs so that it's plausible for 3.0x and then to fine tune it later if (the likely scenario) nothing happens with grenade usage." The need (W-252): "laying traps or pressuring spots with grenades is something he's completely blind to today"

| Part | What it is |
|---|---|
| **T1. The throw** | For three places, the mega's pad, the red armor's pad and where the enemy next appears: the aim error to the throw that goes off there (the game's own flight, its bounces in it), and what a throw along the crosshair now would be worth there |
| **T2. The time** | For the two pads: the seconds until the item is back, by his own belief, less the 2.5 s fuse (0: throw now). For where he appears: the brain's chance that he comes within 2 s |
| **T3. His own grenades out there** | The seconds until the next goes off, and how near it lies to himself, to the enemy's believed place and to the two pads. Today he knows his own grenades only while they are in his view, and never their fuse |

Measured (50,000 recorded moments, ten maps): a pro owns a loaded grenade launcher in 36% of them a seat and holds it in 2.4%; in 26% one of the two owns it while the mega or red is back in 1.5 to 10 s.
He already starts from these and still fires about 3 grenades an update: what is missing is using it, not having it. A hit 2.5 s after the throw credits the throw directly with 12% (0.979 a frame
over 100 frames); the rest must come through his value forecast, which cannot know of a grenade he does not see: hence T3.
No lesson (a recorded enemy cannot stand in for 2.5 s), no pay of its own (rule 14), no grenade pad as a target.
**Held for later (T4, practice):** a quarter of the recorded starts (about 6% of rounds) drawn from moments where a pro has the grenade launcher in his hand. The first thing to try if he still does not throw.
**Read, not a pass mark:** his grenades a minute while owning the launcher (about 3 an update today), and how often the enemy is near the place when one goes off against chance. No use of grenades does not fail the run.

### 1.4 When to change weapon (put on the card by the owner 12-21, W-280; the sizes are not set)

The owner: "a spot where he will be lacking in inputs is 'when to change weapon' ... We can start between just the main 3"; then "maybe some type of aim lesson for *if you
switched here this is what you could do* during a fight. It seems in line with what we have for the aim lessons on the specialists."

**How he chooses today.** On every frame each weapon he owns with ammo gets a score, and so does "keep this one". The score is the sum of two parts: the old scores, read from
his memory, and the **fact reader** (the code's "chooser", `teacher/side30f.py`), which reads that weapon's row, the enemy's row and "a shot now would hit". A switch costs 0.425 s
without a shot, after any reload left.

**The fault.** The gap between the main three weapons' scores:

| | The fact reader's | The two summed |
|---|---|---|
| ex_3.0_2, update 260: no bound, no cost | 6.06, grown in step with his move to the rail | not logged |
| ex_3.0_3, updates 1 to 271: bound 1.5, cost 0.01 | 0.00 to 0.12, 0.04 at the end; never at the bound | 8.9 to 4.7, 6.7 at the end |

In ex_3.0_3 the choice moved through his memory, and rockets are in hand 89, 90 and 85% of the time at close, middle and long range: it does not turn on the facts. New inputs
on the rows would go unread. The cost is the likely cause (it never came near the bound); that is not proven.

| Change | What it is |
|---|---|
| **The fact reader gets a real say** | Its bound 1.5 to about 4 either way, its cost 0 (`CHOOSER_BOUND`, `chooser_cost`), an alarm on its gap. Which of the two held it down is tested before the build |
| **New fact: seconds to finish him** | For rockets, rail and lightning: the time until it can fire, and the reloads between the hits the enemy's believed health and armor still need. The enemy at 30: one rail in 0.43 s against lightning's several hits |
| **New fact: still in the air when it can fire** | For the three: seconds until the enemy lands less seconds until the weapon can fire. Only the rocket's row has such facts today |
| **"A shot now would hit" taught for every weapon** | It learns only from the weapon in his hand and only from weapons the aim lesson judges, so never for the lightning gun, and a weapon he rarely holds is a guess. To teach: each instant weapon he owns, on every frame the enemy is in view, from his view as it is |

Each input through the skill `add-input`.

**The switch lesson: "if you had switched here".** Training only, scored after the fact from the game as it was played. Principle 7 allows a replay only where nothing can react inside
it, so it judges two kinds of moment and no other:

| Moment | Why the answer can be trusted |
|---|---|
| **The finisher:** one hit of the other weapon would kill (the enemy's true health and armor when he would have switched) | A hit ends the fight: no reload to pay for, nobody left to react |
| **The enemy in the air** until the other weapon can fire | Quake Live's duel has no air control: his path is set until he lands |

*First step, the rail only.* The rail is loaded on his back; an instant weapon that holds the view on the body (lightning, a machine gun) is in his hand; the rail could fire within 0.5 s.
- **Switched:** the rail fires on the first frame it can, along **the view he really had on that frame**. It hits or it does not; no perfect shot is assumed.
- **Stayed:** the damage his weapon really dealt from the switch on, less the damage he took after the moment the rail would have killed (the wait rule of 1.2, W-269).
- **A rail that misses** is worth nothing against what staying dealt, so the lesson teaches him to stay as well as to switch.
- **A rail that hits and does not kill** (in the air) is charged all his weapon really dealt until the rail could fire again.
- The enemy's path in the air is worked out again without the pushes of the lightning hits he would not have landed. On the ground it is left as recorded: an error, small in 0.43 s.
- It moves the fact reader only, not his memory, levelled and capped as the other lessons (1.2).

*Second step, rockets, and the rail after a rocket.* With rockets in play his real view does not say where the other shot would have gone (it is at the floor for one, on the body for
the other). It needs the aim teachers below to say it. Built once the first step's predictions hold. **So rocket to rail is not taught by the first step.**

*What is different from what failed.* 3.0f replayed whole fights with another weapon: 13-187. It assumed the rail fired on the exact crossing, left out reloads past its window and the enemy's
damage back, and promised 6.96 where a real switch to the rail dealt 3.41 (W-183). 3.0g's copies played on were too noisy, and lightning won every time. This judges one shot, along his own view, in
moments that end there; everything else about weapons stays with the pay and the truth critic (section 6).

**First, a count (no training; ex_3.0_3 has ended, so it can be done now):** how often these moments come in games of 3.0d's end and ex_3.0_2, and how often the rail would have hit. Under about one a minute of play the
lesson is too rare to carry a run, and the question goes back to the owner.

**The specialists as aim teachers (proposed, open).** While the rail is in his hand his aim and trigger are pulled toward ex_3.0_2's, with rockets toward ex_3.0_3's, the pull fading to zero on the clock, as the
meld does. Every failed attempt at his weapons pushed the choice while the weapon was worse in his hands (`docs/HISTORY.md`). Two more networks run beside his in training, and the graphics card is
nearly full: measured first.

**Left out:** what a weapon is worth from here, learnt from the specialists' games (the switch lesson does most of it more simply).

**Suggested by the session, not decided:**
- *His own weapon's hum.* The enemy hears a railgun or lightning gun in his hand within 500 units, always (`HUM_RANGE`). He is told the enemy's hum and not that his own weapon makes one: a fixed column on the row.
  It bears on avoid too: hiding with lightning in hand gives him away.
- *Starts with several weapons.* All three were loaded in 10% of ex_3.0_3's time and 26% of ex_3.0_2's, and a weapon he does not have cannot be changed to. A quarter of rounds start from recorded moments
  already: a share of those drawn where the players hold two or three. Counted first: how many do now.

## 2. Every fix since 3.0d

### 2.1 The maps (W-234, commit 115f30b; `BUGS.md` 1 to 5)

Before, the main route and the movement network each had their own graph of a map, and they disagreed. Now one walking graph is made per map (`game/map_graph.py`), its jump pads and
teleporters measured by a player run in the engine.

| Fix | What was wrong | After | State |
|---|---|---|---|
| **Jump pads in the movement network's graph** (BUG-1) | It had none. On campgrounds the railgun had no way from 95.7% of the map; battleforged's routes were wrong too | All 20 pads on the ten maps are in, with their measured flight (1.12 to 1.93 s) and landings; no way missing, none over 1 s longer than the main route's | In |
| **No way means zeros** (BUG-1) | A seat without a way got garbage steering whenever the other seat had one | Zeros, whatever the other seats have | In |
| **No ways over lava or slime** (BUG-2) | toxicity had 818 such links, lostworld 211 | None | In |
| **No pad links through walls** (BUG-3) | furiousheights led one point into a wall | Only points a player gets onto the pad from | In |
| **Every teleporter measured** (BUG-4) | aerowalk's teleporter from the mega hall to the yellow armor was missing | All in | In |
| **Looked up only at points in use** (BUG-5) | On four maps 0.7 to 1.3% of frames landed on an unreachable roof or ledge point | None | In |

Proof: a plain runner arrives on every way from every spawn to every item, 834 ways on each graph (`tests/d30/test_legs_graph.py`, `test_legs_batch.py`, `test_ways_walked.py`).
Aerowalk's red armor still has no way without a rocket jump (B-13). The route tables in `data/game/ways_between` were made again and go wherever the code goes.

### 2.2 What he is told of the enemy (W-235, W-238, W-244, W-245; `DEVIATIONS.md` 34 to 36)

**All of this is off by default.** It is on only for a player whose saved values say `PREDICTS_ENEMY_RIGHT` and `SEES_ENEMY_RIGHT`. 3.0d's and ex_3.0_2's ends keep the inputs they
trained with.

| Fix (`PREDICTS_ENEMY_RIGHT`) | What was wrong | State |
|---|---|---|
| Where a rocket, plasma ball or grenade meets him | No fall over his 100 ms delay, the shot's head start left out, the flight sum stopped early. Rocket at the aim point: 30.0 to 34.5 damage on the ground, 37.8 to 46.1 in the air | Set |
| The rocket's floor point | No carry over the delay; under an enemy on a ledge it lay on the floor far below (9.2 damage there, 27.7 at the right floor) | Set |
| The instant weapons' aim point, the rail when ready and its crossing | No gravity, floors or walls in the enemy's path | Set |
| The enemy's place in half a second, and the burst behind him | The same; splash went through walls | Set |
| The speed never newer than the sight | Once his focus was spent he read a speed one frame fresher than he could see | Set |
| An enemy lost in the air | Believed on a straight line: 107 units off at 0.3 to 0.6 s, now 44 | Set |
| Where the brain expects the enemy | Turned by a wrong angle on nearly every frame | Set |
| His own sight error | Missing from "crosshair on the aim point" and the wall point | Set |
| The known splash places (wall and lip points) | Blind to walls; now the splash spot's | Set |

| Fix (`SEES_ENEMY_RIGHT`) | What was wrong | State |
|---|---|---|
| The enemy forgotten at his death | He went on believing a dead enemy at his old place, on all 19,987 frames looked at | Set |
| No sightings while dead himself | He noted the enemy while dead | Set |
| The lightning on him | This frame's beam was judged by a sight 100 ms old | Set |
| A crouched enemy | Given a standing enemy's height | Set |
| The reach of the lightning gun and gauntlet | Measured to the enemy's middle, not his box | Set |

Right for every player who reads them: the rocket inputs R1 to S5 themselves (the hit along the crosshair read 0 on 32% of real direct hits, now 7.5%; clear lines wrong on up to 18% of
moments, now none; a lift in mid-air counts; no clock runs across a round's end). Tests: `tests/ex303/test_predicts_enemy.py`, `test_enemy_senses.py`, `test_rocket_along.py`, `test_splash_spot.py`.

### 2.3 The game, 3.0e to 3.0h

| Fix or change | What was wrong, or what it does | Run | State |
|---|---|---|---|
| A weapon key he cannot use is never drawn | Such a draw was thrown away and blocked a real switch; the entropy bonus paid him for it | 3.0e | In |
| A target that leads nowhere all round cannot be chosen | He chose items the map does not have | 3.0e | In |
| Instant shots and his senses trace a thin line | They traced a 2-unit box and caught edges | 3.0e | In |
| Own splash costs 0.9 a point, as an enemy hit | It cost 1.0: a surcharge on close rockets | 3.0e | In |
| Keys, then weapon, then turn and pitch, then fire | Aim and trigger now read the weapon that will be in his hand | 3.0e | In |
| The weapon rows, the side tables, the two triggers, the weapon chooser, the brain's new readouts | What each weapon needs to be aimed, fired and chosen | 3.0e, 3.0f | In |
| Eleven direct inputs (918 in all) | The enemy inside the lightning gun's 768 reach; his believed health and armor; the seconds until rockets, rail and lightning could each fire; "a rail would kill him", "a direct rocket would kill him"; his view's final turn on the frame before (two); "nearest lightning gun: exists" | 3.0e | In |
| Each network holds its own layout | The process took its first save's layout for every network, so two saves of different shapes could not play each other (W-165) | 3.0f | In (the league's copy of the learner: 2.5) |
| Each match has its own dice | One match's play changed what another drew | 3.0g | In |
| The fight's close and the enemy's weapon record from his own delayed senses | They read the truth, or with no delay | 3.0g | In |
| Whether the rocket, rail and lightning pads are up, as he believes it | The item picker could not tell | 3.0g | In |
| The pickup pay by order turned round: 0.12, 0.16, 0.20 | It paid the first weapon most | 3.0g | In |
| Pays and parts at zero deleted | Rule 7 | 3.0e to 3.0g | In |
| The engine reads its settings by name | From a process's fifth map on, traces passed through curved surfaces (B-17) | 4.0's work | In |
| Lost World's ways the same on every machine | A tie broke differently on the server | 3.0d, server | In |

### 2.4 The trainer

| Fix or change | What was wrong, or what it does | Run | State |
|---|---|---|---|
| No decay on the weapon-key and target rows | They were worn down against "keep the weapon" | 3.0e | In |
| The side part's gradient clipped on its own | It used up the main step's limit | 3.0g | In |
| The aim's layers, the turn and pitch rows and the hold trigger pulled toward their start | They drifted until his aim fell apart | 3.0g | In |
| A lesson's push on his memory capped, each on its own | In 3.0f the lessons pushed his memory up to 4.4 times as hard as the pay | 3.0f, 3.0g | In |
| A lesson on turn alone or pitch alone is levelled right | The level was read over both | 3.0g | In |
| The item picker's target layer out of the pull, its item facts out of the decay | It could not learn to fetch new weapons | 3.0g | In |
| The slow plan's floor 0.05 | At 0.01 it pushed a target he rarely picks down by up to 9.2 (the railgun's on every map) | 3.0g | Set |
| The old weapon rows learn again, entropy on the weapon key back to 0.5 | Both had been cut for lessons that are gone | 3.0g-nc | In |
| The hold trigger's whole add is in its size cost | Its per-weapon layers grew uncosted, 0.005 to 0.114 | ex_3.0_1 | In |
| The weapon chooser bounded on its output, 1.5 either way, cost 0.01 | The old pull held only its last layer; the gap between weapons grew to 5.94 | ex_3.0_3 | In, and wrong as set: it hardly speaks (1.4). Its new values: Build |
| Graphics memory taken in movable pieces | A run crashed on memory in fragments | 3.0d-rr | In |
| Which weapons each lesson judges is a setting | It needed a rebuild | ex_3.0_3 | In |
| A raised alarm mark fires again | The watcher stayed silent after a mark was raised | ex_3.0_2 | In |

### 2.5 To build for 3.1a

Known, and **not in the code**. ex_3.0_3 runs without them too.

| What | The fault | Recommended |
|---|---|---|
| **(Agreed)** **The aim lesson's budget deleted** (`_aim_budget`; 3.0h H1) | Once the aim has moved far enough in an update it stops the lesson and its pulls, and the usual pay moves the aim alone for the rest. 3.0g collapsed with it on. In ex_3.0_2 it stopped the lesson in 1 of 260 updates | Delete it. Keep the lesson's level at 1.0, which held for ex_3.0_2's 260 updates (the draft's 0.5 was set for 3.0g, with its copies) |
| **(Agreed)** **The hold trigger's reading layer in the hold trigger's pull** (3.0h H3) | It has only a pull 20 times weaker (0.01 against 0.2) and grew to 3.12 in 3.0g | Add `move_aim.v3.read_hold.` to `G30_FIRE_PULL_PFX` |
| **(Agreed)** **The click trigger bounded on its output** | Its add grew 0.05 to 0.77 in ex_3.0_2 at a cost of 0.001 | Cost 0.01 |
| **The older weapon scores have no bound** | Only the chooser is bounded; the two summed lay 8.9 apart at ex_3.0_3's start and 5.6 at update 182 | Left without one: the fact reader is given more say instead (1.4). Read `ex303.chooser.gap_summed` beside its own gap |
| **The holding places** (`HOLD_TARGETS`, off since 3.0d) | A part that is off (rule 7) | Delete them: avoid uses the map's places (section 5) |
| **(Decided, W-268)** **Pays still in the settings at zero** (`LG_QUIET_COST`, `RG_FAR_PRICE`, `PREAIM_PAY`) | Rule 7 | Delete them, once ex_3.0_3 has ended |
| **(Decided, W-268)** **The league holds saves of different shapes** | The trainer plays a league file in a copy of the learner, so ex_3.0_2 (53 columns) must be widened to 71 with the new weights at zero | Convert it, and prove it plays in the league as in its own checks, under its own saved values |
| **The draw by results; avoid; the pay** | Sections 3 to 5 | |
| **(Decided, W-257)** **Two new beliefs: the enemy sees him; the enemy's health and armor apart** | Section 5 | Build with avoid |
| **(Agreed)** **One test that every fix is on** | Section 2.8 | |
| **(Decided, W-268)** **He sees through plasma and explosions** | Below | In 3.1a, as below |
| **(Decided, W-273)** **The new maps' places** | He knows the map by 16 to 24 old zones, some spanning floors or rooms that cannot see each other, and nothing tells him what one place sees of another | The enemy's place, each target's exposure and avoid's hiding places, as below |
| **Not in 3.1a: a 3.2 run before the meld (the owner 12-20, W-265)** **Several ways to a target** | He has one way to each target, the shortest in seconds (`WAYS = False`, `game/game_base1_aim.py:153`: the old three-way choice was built on the pros' ways, against rule 4, and has no recorded result) | The owner: "another choice mechanism ... it should be in say a 3.2 run before we meld"; and "having him 'learn' what route to take and how to do it would be really impressive. Meaning, he comes up with the route". Designed for 3.2, not now |

**He sees through plasma and explosions (the owner, 12-20, W-261; in 3.1a, the owner 12-21, W-268).** The owner: "one problem with the
current rail exploiter's aim is that there's no way to 'blind' him. For people, when you get a trail of plasma balls shot at you it
makes for some amount of cover when you try to leave, because the opponent cannot see through them. Bobby is basically invincible to
this."

*Today, in the code.* Whether he sees the enemy is a point trace against the map alone (`_los`, `game/game_senses_sight.py:146`). His
sight error (`_sight_error`, `game/game_inputs.py:233`) grows with the enemy's size and speed in his view and with the flinch from damage
he takes (`FLINCH_PER_DMG`). Nothing between his eye and the enemy counts but walls: a plasma ball, a rocket or its explosion in the
line costs him nothing, and a plasma ball that misses him costs nothing at all. So a player leaving behind a plasma trail has no cover
from his rail. Fair senses (rule 4) say he should; it also gives him a reason to use plasma himself, which 3.1's second aim wants.

*A possible fix: cover on the line of sight.* Each frame, for each seat, the share of the enemy's body, as seen from his eye, that is
covered by what the game draws between them: the projectiles in flight (the simulator holds them, `rp`, `ra`, `rw`; the server's
plugin already sends them as `missiles`) and each explosion for as long as the game draws it (a short list, not kept today). Each is
a disc of the size the game draws it. The share feeds the sight error that is already there:
- the error grows with the share covered (a factor on the share);
- above a share he does not notice a new sighting: the enemy is not seen, his last known place is kept, and noticing starts again when
  the line clears.
One code path: the server computes it from the plugin's missiles. It acts on both players alike, so it also teaches him to leave
behind his own plasma.

*Measured before it is set:* the drawn size and life of a plasma ball, a rocket and each explosion from Quake Live's own game (not
assumed from Quake 3's); how much people's aim suffers through plasma, where recordings of people can show it (rule 4: they measure the
limit). Until then the factor and the share are hand-set (Hand-set table).

*Shown wrong if:* his rail's hit rate on an enemy behind a plasma trail does not fall below his rate on the same shots without it; or
fights with no projectile near change (the cover is computed where there is none).

*Cost:* a few projectiles against one line a seat each frame; the explosions' short list; the same on the server.

**The new maps' places (the owner, 12-21, W-273: "Makes sense, 1,2,3 should be in").** The places are `game/places.py`'s, 22 to 64 a map, with
the share of each seen from every other (`docs/design/TABLES.md` section 7). Three uses:
1. **Where the enemy is:** a new answer of the brain in two steps, which area, then which place within it, learnt from the simulator's truth.
   He reads the odds over the 5 to 10 areas; the odds over the places he does not read, they only make the exposure numbers of 2 and 3. The old zones' odds stay beside it, because 3.0d's hands and head learnt on them; they go at the meld.
2. **How exposed each target is:** for each item he can choose, how much of the way there and of the spot itself the enemy probably sees: the
   place odds times the seen-shares. From his own belief, never the truth. Used as the whole spread of odds, not the likeliest place.
3. **Hiding places for avoid** (section 5).

Each new input starts at zero weight (skill `add-input`). The ten maps' places are drawn on the route graphs as corrected 12-19: checked
12-21, every map's file is current. Not in 3.1a: the spot facts of his own place, and the map graph read row by row (the meld).

**The areas (drawn W-274; the owner 12-21 on the pictures, W-275: "I think these are fine").** The owner: "The granular ~50 places per map and then the top level summary
5-10 places per map (which merge the small cells). The brain predicts where he is as odds over the top level areas, my feeling is 50 might
be 'too many' for those odds to read meaningfully. The exact place is still predicted 1,2,4 out." Before the meld, so that the teacher knows
the new maps. The session added the second step (which place within the area): an area cannot tell a ledge that sees his doorway from the
floor below it that does not.

| Map | Areas | Places | | Map | Areas | Places |
|---|---|---|---|---|---|---|
| aerowalk | 8 | 22 | | furiousheights | 8 | 64 |
| battleforged | 10 | 41 | | hektik | 9 | 38 |
| bloodrun | 7 | 43 | | lostworld | 6 | 49 |
| campgrounds | 9 | 64 | | sinister | 9 | 51 |
| cure | 8 | 49 | | toxicity | 8 | 30 |

Pictures, the rule and each place's area: `docs/runs/3.1a/areas/` (`draw_areas.py`; the build moves the rule into `game/places.py`, with a test). One rule for every map:
places that touch on foot are joined, tightest in seconds of way first, while the area's mean way stays within 0.44 of the map's own; an area
under 5% of the map joins a neighbour. Shown to the owner and left as drawn: aerowalk's A (the lightning gun's floor, the red armor's ledge and the lane below
it are one area, 3.1 s from point to point against 1.4 s in the average area); toxicity's mega, its own pillar, joined to the grenades' side
(H) and not to the floor around it (F); lostworld's C and F, each about a quarter of the map.

*Shown wrong if:* the place odds, summed back into the old zones, are right less often than the old zones' own answer (ex_3.0_3 at update 169: 57%
at 5 to 10 s unseen, 52% past 10 s); or, low on stack, he picks exposed items as often as before.

*Open:* a forecast of the enemy's area 8 s ahead beside the exact place at 1, 2 and 4 s (the session's proposal; a stretch of
training is 9.6 s, so its lesson would have to reach into the next one).

### 2.6 Known faults left open

| What | Effect | Recommended |
|---|---|---|
| **(Agreed)** Falls into water, or onto surfaces that give no damage, hurt him in the simulator and not in the real game (B-16) | Five maps have such water (cure, furiousheights, hektik, sinister, toxicity), eight have such surfaces | Fix it in this build (rule 9) |
| The movement network stops before a few steps and corners on sinister, cure and toxicity (28 and 34 stops over 1.5 s in 480 minutes) | He stands still there | Needs its own retraining; not in this build |
| The movement network's "time to the goal" input says nothing (its scaling was set on broken values) | It follows the next points of the way only | With that retraining |
| The predicted enemy does not ride jump pads or teleporters, nor swim | Rare: a pad is in the rocket's path on 0.8% of moments | Leave |
| **(Agreed)** Grenades past 0.7 s of flight at an enemy on the ground deal less with the corrected point (19.6 to 12.7) | Grenades are rare | Fix it in this build: past 0.7 s aim by a share of the enemy's speed |
| The splash spot's told worth is too high (told 58, dealt 46; hidden told 19, dealt 12) | The network learns to discount it | Leave; read in ex_3.0_3 |
| **(Decided, W-268)** "The stack he was short by" is always 0 on the server (`DEVIATIONS.md` 19) | Training and server differ | Build it on the server before he plays there |
| **(Decided, W-268)** A life's start clears the wrong row of the damage book (B-18) | None in a duel: only 4.0's event list reads it | One line; fix it in this build |
| Fourteen of his own values, and his reaction times, are not applied seat by seat everywhere (B-9) | None while every save holds the same values; the league must be checked | Check the league's saves; build it if any differs |
| **(Decided, W-268)** Two of the hand's state numbers are not given to him; the aim error after the turn is in degrees, not in body widths (`DEVIATIONS.md` 12, 13) | Small | Fixed for 3.1a (the owner 12-21), each through the skill `add-input` |

### 2.7 The values his run file and start save must hold

These are **not** the defaults. Left out, the fix is silently off. The trainer refuses a start only where the save and the run file differ, not where both are wrong.

| Setting | Default | 3.1a |
|---|---|---|
| `predicts_enemy_right`, `sees_enemy_right` | false | **true** |
| `lesson_aim_weapons` | "rg, mg, sg, hmg, g" | **"rg, rl, mg, sg, hmg, g"** |
| `lesson_click_weapons` | "rg, sg" | **"rg, rl, sg"** |
| `lesson_preaim_weapons` | "rg, rl" | "rg, rl" |
| `lesson_hidden_rockets`, `lesson_hidden_level` | false, 1.0 | **true**, 1.0 |
| `rocket_fire_ent` | 0 | **0.5** |
| `pull_floor` | 0.01 | **0.05** |
| `f30_click_pull` | 0.01 | 0.01 (the exploiters ran 0.001) |
| `move_aim`; `aim_dice_memory_ms`; `h2_cpay`; `h2_choice_warm` | as before 3.0d | **true; 127; 1.0; 0** (3.0d's own end) |
| `dmg_w`, `unowned_in_pay`, `rail_far_pay` | every weapon 1, none, 0.2 | **`mg 0`** (decided, W-251); **`rail_far_pay` 0.2** (W-272); the rest section 3. The exploiters' pay must not come along with their start save |
| `league_share`, `anchor_p`, `steps` | 0.5, 0.24, 384 | Section 4; the steps by the memory the pre-start measures |

**His start:** made as ex_3.0_3's (`data/runs/start_ex303_from_30d`: 71 columns, the chooser's bound, four rocket facts after the turn, the new weights at zero), from 3.0d's end, with the values
above in his saved block. At update 0 he plays 3.0d's end but for the corrected inputs.

### 2.8 The proof before the start

1. One test reads this section: every **Set** value in the run file and in the start save, and every **In** fix by its own test. It fails if one is off.
2. Every replay in `docs/runs/ex_3.0_3/tools.toml` is in 3.1a's, the three map tests among them.
3. The trainer's first lines name the lessons' weapons and both corrections for his seats; they are read before the start is called good.

### 2.9 The server

| What | State on 12-20 |
|---|---|
| **The server and `main` are one code again** (merged 12-22): the server's fixes, and the corrected maps and inputs | Done. The live server still plays the old map graphs until a new image goes up, on the owner's word |
| The frame's time: the corrected inputs took a 16-seat game's input step from 8.3 to 9.8 ms; the splash spot costs 5 to 14% of a game step | Timed on one core, never beside the live server |

### 2.10 Tried and taken out; not to come back unasked

| What | Why it went |
|---|---|
| Replay lessons for which weapon, dodge, freelook and the price of a weapon (3.0f) | The recorded enemy never reacts to the swapped choice: 13-187 |
| Copies of the game and their credit term (3.0g) | The owner: too noisy to learn from. (The critic that sees the truth comes back in another role: section 6, W-263) |
| The trip pay (3.0g) | 27% of all pay by size, most of it for lightning trips |
| Rounds without the lightning gun; lightning damage paid 0.25 (3.0e) | His rockets fell back once the rounds faded out; every check under 40% |
| A ban on a weapon (ex_3.0_1) | It makes him worse at everything; no test of a style |
| The railgun's target raised by hand on campgrounds | By 8: he goes there more and wins no more (56-68 against 58-80 without). By 14: 10-38 (W-237) |

## 3. The pay (only lightning's weight is open)

| | Recommended | The owner's earlier thought (W-222) |
|---|---|---|
| **(Decided, W-251)** Machine gun damage dealt, a point | **0**. Its damage taken still costs 0.9; frags and the win judge pay as before; its aim lesson stays (it scores hits, not pay) | 12-20: "stop paying for mg damage" |
| **(Below 1 decided, W-269; its form an experiment, W-270)** Damage dealt, a point, every other weapon | **The lightning gun below 1, the others 1.** The owner 12-21: "a pay of say .5 or .8 on LG to discount it just slightly. It warrants an experiment for me"; then "possibly even go less than 0.5, 0.1 to start possibly. Fading back to 0.5 based on how it's going"; "it needs to be experimented with. Keeping it as an experiment, not a set decision." The evidence, read 12-21 (it corrects this row's first doubt): both exploiters ran with lightning at **0**, not a partial cut, so nothing between 0 and 1 has been tried since 3.0e's 0.25. ex_3.0_2 fell to 17.5% and ended at 58.5%, a rail player. ex_3.0_3 (rockets 1.5, still running) went from 88% of his frags by lightning to 7% in 160 updates; he won most on the way, at update 60 (162-38 against 3.0d's end, lightning 81% of his frags, rockets 15%), and 48% and 56% at updates 140 and 160 once rockets were nearly all he used. So a weight near 0 carries him past the mix to one weapon. The rocket inputs and lessons came in the same run: the wins are not the pay's alone. A weight changed by hand during the run cannot be told from what he learnt meanwhile. Read against: 3.0d's end, lightning 85% of his damage and 89% of his frags, rockets 11% and 7% (the ex_3.0_3 pre-start check); the league (section 4) pushes the same way, so the readouts cannot tell the two apart | The lightning gun 0, the others 1 |
| Damage taken | 0.9 | 0.9 |
| **(Decided 12-21, W-272)** The far-rail bonus (`RAIL_FAR_PAY`) | **0.2, as 3.0d**: a rail hit pays extra from 500 units, the full amount from 800, and costs the one hit the same. The run file must say it: ex_3.0_3's start save holds 0 | "I think far rail still on for 3.1a" (the owner, 12-21); taken off ex_3.0_3 |
| What it changes | The weapon he uses is the one that wins; the league's rail and rocket players punish a lightning-only player in the games he loses | Lightning damage pays nothing: he moves off the lightning gun whether or not that wins |

The machine gun in 3.0d's end (200 games, pre-start 20261220_0317): 13.2% in hand, 2.3% of his frags, 16 of 398 damage a minute, so 0.08 of pay a minute against
the lightning gun's 1.62. Its 0 pushes him off it toward a real weapon; it does not change lightning against rockets or rail.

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
| **(Decided, W-281)** The three exploiters | **Rail: ex_3.0_2** at update 260, `data/exploiters/ex_3.0_2/policy_u260.pt`. **Rockets: ex_3.0_3** at update 271, `data/exploiters/ex_3.0_3/policy.pt`. **Lightning: 3.0d's end**, `data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`. The owner 12-22, on 3.0d: "even though it's what we're trying to get him off of it, it is beneficial to have a specific exploiter for that weapon too. The ratio of the enemies in 3.1a shouldn't change though" |
| League matches, share of his matches | 0.5 (as today: the other half self-play) |
| **(Decided, W-269)** Their shares | ex_3.0_2 and ex_3.0_3 at 20% of all his games each, each until he wins more than half his games against it; then it joins the draw by results. 3.0d's end and his snapshots share the other 10%. The owner 12-21: "we need to get him off the LG or bust routine" |
| The pool | His last 8 snapshots, 3.0d's end, ex_3.0_2 (update 260), ex_3.0_3 |
| The weight | `(1 - p)^2`, `p` his win rate against that opponent over its last 200 games, at least 0.05 |

**Exploiters go stale.** ex_3.0_2 and ex_3.0_3 exploit 3.0d's weak points. Partway through, a new exploiter trained against 3.1a as it is
then (AlphaStar's main exploiters are retrained against the current main agent). Not in this run's card; a decision at its checks.

## 5. A new place to go: avoid (the owner, 12-18)

The owner: "as a choice 'avoid' in addition to 'chase' in the item list where he chooses to go to a place where he believes the enemy
WON'T be. This would be the right decision to do when for instance he is low on stack and has no control of items."

Sharpened 12-19 (W-242): "to stay out of contact with the enemy, meaning the enemy should not see him AT ALL". Its readout is the share of frames on avoid in which the enemy sees him (the aim: zero).

**Its form (agreed by the owner 12-21, "that seems right", W-274; the sizes are not set).** What he wants it to be
(12-20, W-266): "I'm low on hp or understacked or so far out of control I'll die instantly, so I need to stay hidden and pick up items when I
can steal them"; the place is "a specific point named, but that the point being named is learned. So that while he chooses avoid he's also
optimizing how to avoid."

At 40 health, the enemy probably around the red armor:
1. **He chooses "AV", avoid,** from the same list as the mega or "the enemy". Every target carries its exposure (2.5), so he can tell when
   no item is safe to take.
2. **A learnt pointer names a hiding place** among the map's places. It weighs each one's chance of being seen, there and on the way, its
   seconds from him and from the enemy, and the items near it. It starts as a hand-set rule, the place least likely to be seen, and learns
   on avoid frames only.
3. **He goes there, read again five times a second** as every target. No hold, no least time (rule 5).
4. **He steals:** an item's exposure falls as the enemy moves off, and he switches from avoid to it. Avoid is where he waits between steals.

| | |
|---|---|
| Pay | A small charge for each moment on avoid in which the enemy sees him (the simulator's truth). It teaches the pointer and his movement, never the choice of avoid itself: that would be a tax on avoiding. Whether avoiding was right is judged by what follows (deaths, items, frags, wins), with the truth critic (section 6). Hiding pays nothing |
| Not pay, a readout | How far off the enemy's brain is about where he is (the owner's idea): it depends on the other network and can be fooled |
| No belief of the enemy's place | The odds over the areas are always there (the enemy's usual areas when nothing is known), so avoid is always open |
| Shown wrong if | The enemy sees him as often on avoid as when he is low and does something else; he avoids with the larger stack; he hides and never steals |
| Talked about and left | A place named by a rule alone (he cannot learn which is best); every place a target of its own (the owner not sold); the goal farthest in seconds (far is not hidden); a pay on "the enemy" for sighting him (a bribe to fight) |

**Two new beliefs of the brain (decided by the owner 12-20, W-257; proposed 12-12 in W-155).** Each is a readout the brain learns from the
simulator's truth in training, and he reads the brain's estimate, never the truth (skill `add-input`):

| Belief | What it is | Why |
|---|---|---|
| **The enemy sees him** | Whether the enemy has him in view now, and whether the enemy is turned toward him while he does not see the enemy | Avoid's aim is that the enemy does not see him at all. Without it he cannot tell he is exposed: low on stack, going past a door the enemy watches, he should take the other way. Its readout on avoid frames is the run's measure of avoid |
| **The enemy's health and armor apart** | Two numbers in place of today's one stack | Armor takes two thirds of each hit: 100 health and no armor dies to a rail and a rocket, 50 and 50 may not. Which weapon finishes him, and whether to fight or leave, turn on it |

Both start at zero weight where they feed his choices. Shown wrong if: the brain's estimate of "the enemy sees him" is no better than chance on
held-out games; or the health-and-armor estimates are no better than today's single stack belief.

## 6. The critic that sees the truth (decided by the owner 12-20, W-263: "we should use the truth critic in 3.1")

**Why.** A choice of where to go is credited by what came after it less what was expected at the time. Today the expectation is his
own value outputs, which see only what he senses. When the outcome turns on something he could not see (the enemy stacked and
nearer the mega, unseen), the whole surprise is credited to his choice, in every moment that looked the same to him. W-162 measured
how much: from the same moments, the dice and the unseen moved the outcome of fight or leave far more than the choice did. The aim
lessons work because each aim step's answer is exact; strategy has no such answer (PRINCIPLES 7), so the noise is taken out of its
credit instead: an expectation that knows the truth.

**What it is.** The 3.0g critic (`teacher/train/critic30g.py`, `game/critic_truth.py`, removed in `58aae55`; to be brought back from
`58aae55^`): it reads the simulator's truth of both seats (places, stack, weapons and ammo, sight and aim either way, the races to the
mega and the red armor, the items' clocks, projectiles in flight, dropped weapons, the frag lead and time left), no belief of his. It
learns the same returns as his value outputs, on held-out matches it is judged, and it is used only once it explains 0.60 of the short
return there (it passed that mark in 3.0g). It lives only in training: never in his save, the checks, the league or the server.

**Its new role (decided by the owner 12-20, W-264).** The owner: "it should be the natural extension of the aim lessons (a sort of
'critic' in this design really) to the things which do not have as concrete of an outcome. That covers choices for weapon (at
different ranges), what item/target to chose, what route to take." In 3.0g it valued the copies' ends. Here it is the expectation
in his credit, in place of his own value outputs:

| Credit (the code) | What it teaches | The critic's output |
|---|---|---|
| The head's own (`u.ADV_H`, `teacher/train/ppo_prep30.py:365`; items, fights and the judge at 0.9998) | Where he goes | A new third output: the head's return |
| The hands' (`u.adv`, `_gae`: the short value at 0.999 and the long value's share) | Every other output: movement, the weapon key (which weapon at which range), when to leave; aim and fire have their lessons besides | The 3.0g critic's two: the short return and the long value's |

- **Each output switches on its own:** his own value stays the expectation for that credit until the critic, on matches it never
  trains on, explains at least 0.60 of the return and more than his own value explains there; then it switches for the rest of the
  run. No staged plan by hand.
- **It reads** the truth of both players and the items (as 3.0g) **and his head's slow memory** (256 numbers), so that two moments
  alike in truth are told apart by what he is about to do (as the meld's critic, `docs/design/CRITIC.md` section 2, W-096).
- **It lives in the run folder** (`critic.pt`), never in his save: the checks, the league, the server and a weights release never
  see it. The policy still reads only his senses; the average push on every choice is the same, only the noise on it falls.
- **In the build:** every other place that turns pay into credit is found in the code (the fight lever's lesson among them) and
  gets the same switch.
- **Open:** the critic that also reads the next seconds' dice (`game/game_dice.py`: every draw a pure function of the match, the
  frame and the site), after a check on W-162's branches of how much of the noise the dice explain.

**Readouts:** for each output, the share of the held-out return it explains, beside his own value's; the spread of the head's
credit with it against without; how well it forecasts game results, beside the judge's forecast (the evidence for dropping the
judge's pay in the next run; the judge stays in 3.1a's pay unless the owner takes it out). **Shown wrong if:** it explains little more than his own value does, or the head's advantages are no less spread.

## Readouts

| Readout | Working |
|---|---|
| Record and frag share against 3.0d's end; against ex_3.0_2 and ex_3.0_3 | Above 3.0d's own against each |
| The lightning gun, rockets, rail: in hand, share of his frags, damage a minute, by range and by map | All three carry; none under 15% of his frags |
| His frag share while he owns only the machine gun and gauntlet (new, W-251); the machine gun's share of his frags | Neither falls from the start's |
| Lostworld (no rail), campgrounds, cure | Not lost as ex_3.0_2 lost them |
| The chooser's spread, by range and by whether he owns a loaded rail | Large only where one weapon is plainly right |
| Weapon in hand by range: close, middle, far | Not flat across them |
| The switch lesson: moments a minute; what it promised against what his real switches dealt | Enough to learn from; the two alike |
| Lightning, then a rail or rocket that kills within 1 s; a rocket hit, then a rail or lightning hit within 1.5 s: each per 10 minutes | Rising; the first before the second |
| All three weapons loaded, share of his time; seconds a minute in view that a switch keeps him from firing | The first up; the second not above ex_3.0_3's |
| The league's draw weights and his win rate against each opponent | The exploiters drawn most while they win |
| Avoid: chosen share, by his stack against the enemy's; his deaths in the 10 s after | Chosen when behind; fewer deaths after than when behind and not avoiding |
| Avoid: the share of its frames in which the enemy sees him; items taken in the 10 s after it; the longest stay | Seen less than when low and not avoiding, falling toward zero; he steals; no camping |
| How far off the enemy's brain is about where he is, on avoid and off it | Farther off on avoid |
| The enemy's area and his place in it: right how often, by seconds unseen; summed into the old zones, beside the old zones' answer | No worse than the old zones' |
| The exposure of the items he picks, by his stack; and how often the enemy really saw him there, by the exposure told | Lower when he is low; seen more where the told number is higher |
| His rail and lightning hits with the enemy behind cover, against without; his plasma used while leaving a fight | Lower behind cover; plasma used to leave |
| kl; the click add; the aim's layers against their start | Under the marks set at the go |

## Hand-set or assumed, and what shows each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| The chooser's bound and cost | About 4 either way, 0 (1.4; ex_3.0_3's 1.5 and 0.01 left it near 0) | The spread at the bound on most frames, or under 0.5 at update 60 |
| The switch lesson's two limits (the rail ready within 0.5 s; its level) | 0.5 s; the level as the other lessons' | On his real switches it promises more than 1.5 times what they dealt |
| Machine gun damage's weight | 0 | His frag share while he owns only the machine gun falls, or he stops finishing hurt enemies with it |
| The lightning gun's damage weight | An experiment, 0.1 to 0.5 (W-270) | His win rate against 3.0d's end falls below the start's while his lightning share falls, or his lightning share does not move |
| The click cost | 0.01 | Fired on ready-hit rail frames falls under 30% |
| The aim lesson's level, with no budget | 1.0 (as ex_3.0_2) | Turn and pitch move more than ex_3.0_2's per update (0.022) |
| The draw's weight | `(1 - p)^2`, floor 0.05 | One opponent drawn more than half the league's games for 20 updates while his record against it does not move |
| League share | 0.5 | His record against himself's snapshots falls (he forgets self-play) |
| Cover from plasma and explosions (2.5): the drawn sizes, the error's factor, the share at which he does not notice | To be measured from Quake Live and from people | His rail hits through a plasma trail not below his hits without it |
| Avoid's first rule (the pointer's start) | The place least likely to be seen, there and on the way; its weights to be set | He is caught on the way (deaths while avoiding above his deaths when behind) |
| Avoid's charge for being seen | Small, to be set | He freezes in corners, or the share seen on avoid does not fall |
| The areas' two limits (2.5) | 0.44 of the map's mean way; 5% of its points | On a map, the enemy's area is right far less often than on the others |

## Weaknesses, unasked

- The exploiters are frozen: whatever he learns against them is learnt against 3.0d's weak points, not his own.
- Every change opens together (rule 5): if his weapons spread, the readouts say which part moved, not the run.
- Combos may stay out of reach: a rail can fire 1.23 s after a rocket, and a pop-up at 450 units a second upward lasts 1.13 s, so rocket to rail is mostly a shot as he lands; and the
  first step of the switch lesson does not teach it (1.4).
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

1. Done: ex_3.0_3 run and read (`docs/runs/ex_3.0_3/RESULT.md`). Its rocket inputs and its lessons in view hold; its lessons at a hidden enemy did not, and what to do about them is open.
2. The count and the fact reader's test (1.4). Build: 1.4, section 2.5, what the owner takes of 2.6, the draw by results, avoid, the pay; the start save; the run's files with section 2.7's values.
3. Tests: every new name has one (rule 8); section 2.8; with the corrections off, identical to 3.0d's end; the pre-start.
