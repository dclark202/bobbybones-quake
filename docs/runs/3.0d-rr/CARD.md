# 3.0d-rr: a rockets-and-rail player against 3.0d's end (the card)

**Status: decided with the owner 2026-12-15 (`WORKLOG.csv` W-213 to W-216). Being built (W-217); starts when its pre-start passes (the owner: "build, test/validate and then start").** A detour: "rr" is rockets and
rail. It answers one question with a measurement: can a player that cannot use the lightning gun beat 3.0d, and how does it lose.

## The aim, in the owner's words

- "Ok let's try to train a rocket+rail specialist against him, this will be a detour 3.0d-rr (rr=rockets+rail). That bot
  *shouldn't* cheat that's a bad plan. But he shouldn't be able to play LG."
- "Start from 3.0d. All code fixes from 3.0e onward, input changes, etc. NO counterfactuals. He cannot switch to LG."
- "Freeze 3.0d and spar this one against it for 80 updates. It will be informative for multiple reasons, if nothing else than it
  answers the question of whether this type of bot could beat 3.0d anyway. I think probably not, but it will tell us how he is
  losing."
- "Keep the aim 'gradient descent' approach for training aim" (said of 3.0g-nc; it holds here: decided 4).
- "The plan is to start the 3.0d-rr tonight, and let it run overnight."

## What it is

- **The learner:** 3.0d's end, made into 3.0g-nc's shape (`docs/runs/3.0g-nc/CARD.md`: every change since 3.0d but the copies),
  with the lightning gun banned for his seats.
- **The opponent:** 3.0d's end, frozen, in every match, playing under its own saved settings with the lightning gun.
- **The game:** the same game for both, fair: no extra ammo, no weapons at spawn beyond the usual machine gun and gauntlet, the
  usual pickups. He fetches rockets and rail as anyone does.
- **The pay:** the usual pay (3.0g-nc's), the trip pay deleted.
- **80 updates**, checks every 20 and before the first.

## The changes beyond 3.0g-nc

### 1. The ban: a banned weapon is never his

A per-player setting `NO_LG`, saved with his network (rule 10), so any later save of his keeps the ban in
every seat it plays. For a seat with the ban, the game never marks the weapon owned:
- not at a life's start (`game/game_setup.py` 177-188: the life loadout; he also never spawns holding it);
- not at a start from a recorded moment (`game/game_rounds_end.py` 98-103);
- not at a pickup (`game/game_step.py` 232-238): the pad is still taken and vanishes, the weapon is not his (decided 2).

Every reader of ownership then follows with no change of its own: his "owns" inputs and the weapon rows' "owned" column read 0, so
the weapon-key mask already refuses the key; the game's empty-gun switch never picks it; the weapon that will be in his hand never
is it; the win judge does not count it his; the pickup pay does not count it a weapon gained. One rule in three places, not a mask
in eleven.

**Per seat.** The setting sits with the per-seat settings (`SEAT_OWN`, `game/game_seats.py`), which the game applies seat by seat
(BACKLOG B-9 concerns only the names outside that list). The learner's seats play the run's value; 3.0d's seat plays its own save's
(no ban). Tested.

**The server.** Not needed for this run. If a 3.0d-rr save ever plays on a real server, its plugin must refuse the banned weapons.

### 2. Every match against 3.0d's end

- Today half of each worker's matches are self-play, fixed in the code (`teacher/train/setup_league30.py` 127-128). A setting for
  the share of league matches is added; this run sets it to 1. Self-play here would be no-LG against no-LG, which does not answer
  the question.
- The league holds one opponent, 3.0d's end, as an anchor drawn every time (`anchor_p` 1). His own saves are still taken every
  20 minutes (for later use) and never drawn.
- A fault found by the inventory: the opponent is drawn only when the snapshot list is not empty (`pre_rollout30.py:89`). With
  none at the start, his league seats would play a copy of himself under his own ban until the first save. The test becomes
  "snapshots or anchors".
- **Frames per update.** In a league match only his seat learns. Every match league, he learns from one seat a match, against
  1.5 today. The update keeps 3.0d's learner frames by playing 1.5 times the rollout steps; the pre-start measures the time an
  update then takes, and the stop time follows from it.
- He always sits in the even seat. The pre-start checks that the two seats of a match play alike (spawns, order of moves).

### 3. The aim label and the click label (decided 4; W-216)

Both on, as in 3.0g-nc. Rail is an instant weapon, so its aim is taught by the label; rockets are not (no label for projectiles).

### 4. Readouts: how he loses

Per check (200 games), for both players, beside the record:
- frags by weapon, and deaths by the weapon that killed;
- damage dealt and taken by weapon and by distance (under 500, 500 to 768, beyond 768);
- 3.0d's lightning: time held, hit rate, and the share of its damage done inside 768;
- his rockets, rail and plasma: in hand, shots a minute, hits (direct and splash for rockets);
- mega and red shares; the LG pad's pickups by each (and by him, for denial);
- contacts begun ahead for each begun behind; his stack at death;
- who starts the fights (first damage) and at what distance.

Per update: the same, from training, as the d30e readouts give them; any not built is added.

## The run

| | |
|---|---|
| Start | 3.0d's end made 3.0g-nc-shaped, with `NO_LG` in its player block |
| Opponent | 3.0d's end (`control_30d_end.pt`), frozen, every match |
| Length | 80 updates; stop time set at the start from the pre-start's measured update time |
| Checks | 200 games (20 a map) against 3.0d's end at update 0 (the baseline: 3.0d's end with the ban, untrained), 20, 40, 60, 80; 100 at updates 5 and 10 |
| Pass or fail | None. It is a measurement. The record's trend and the readouts are the result |
| After it | Whether it joins his pool, or a rail-only one follows, is the owner's word |

## Before the start (rules 19, 20)

1. The strip of 3.0g-nc (its own card), then these changes.
2. Tests: the ban never makes the weapon his at spawn, at a recorded start or at a pickup; the other seat unchanged with its own
   settings; the league draws 3.0d's end from the first update; the two seats play alike.
3. The off = identical replay; the start script's dry run; two updates at full size.
4. The baseline check (update 0): 3.0d's end with the ban against 3.0d's end, 200 games.
5. The start, on the owner's go.

## Decided (the owner, 2026-12-15, W-215)

"3.0d-rr is basically 3.0g-nc but with the LG removed."

1. **Plasma is not banned.** Only LG. The owner: "if he ends up only using plasma that is a signal for us and we should use it. We
   can always train another."
2. **He may take the LG pad.** It vanishes as for anyone, he gains nothing, and no pay counts it his (the game never marks it
   owned). Whatever denial is worth reaches him through 3.0d's side: an enemy without LG.
3. **The pickup pay by order** as 3.0g-nc's (0.12, 0.16, 0.20 for the first, second, third main weapon of a life); LG never
   counts for him.
4. **The aim label is on,** as in 3.0g-nc. The cost: this run does not tell whether 3.0g's unsteady updates (kl 0.05 to 0.09) came
   from the copies or from the label.

## What it should show

No wanted numbers: a measurement. What each outcome would mean:

| Outcome at update 80 | Reading |
|---|---|
| At or over 50% | A rockets-and-rail player can beat 3.0d; the readouts say how. A strong opponent for his pool |
| Rising, under 50% | It can compete; 80 updates were not enough. The trend says how far |
| Flat near the baseline | 3.0d's LG beats what rail and rockets learn here; the readouts say where (range, items, who starts fights) |

## Hand-set or assumed, and what would show each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| Plasma allowed | The owner's word | He turns to plasma in LG's place: a finding, and another rr can follow |
| Every match against 3.0d | League share 1 | His saves beat 3.0d by an exploit no person would use (one spot, one trick): the readouts by map and place show it |
| Learner frames an update | 0.83 of 3.0d's (480 steps; 576 ran the graphics card out of memory: `DEVIATIONS.md` 33) | kl far above 3.0d's 0.026 to 0.038 from update 1 |
| The click label's level on few frames (`f30_click_level_min_frames`) | 1 frame (the aim label's floor is 50; about 4 click frames a minibatch) | Its minibatch scale swings by more than its own size, or its capped share is high |
| The aim label's bounds | 3.0g-nc's | Rail hit rate falls from update 30 while the budget stops the label early |
| The baseline | 200 games at update 0 | The record at 0 differs much between dice: then 400 |

## Weaknesses, unasked

- **He starts as a lightning player.** 3.0d's end has LG's ranges, places and timing. With LG gone he fights at LG's range with the
  machine gun until he learns otherwise; 80 updates may show "not yet" rather than "cannot". The trend across checks separates the
  two.
- **The ban is a limit put on him.** Rule 14 forbids it for the main bot. This is a sparring partner and a measurement, outside
  the main line; the card says so.
- **A best response to one frozen player.** What beats 3.0d's end may not beat anything else, and may be an exploit. That is what an
  exploiter is for, but its wins measure 3.0d's holes, not rail and rockets in general.
- **The always-even seat.** If the two seats differ (spawn order, first move), his record carries it.
- **The evidence cuts both ways.** In 3.0e's no-LG games rockets reached 16% to 32% of his frags (W-139); W-143 measured rail at 3.2
  times LG's damage at 500 to 768 units and 5.2 times beyond 768. At range he may hold his own; inside 768 3.0d's LG is the
  question.

## Research check

- An exploiter trained only against a frozen main agent: AlphaStar's main exploiters (Vinyals et al., 2019), reset to the
  starting network and trained to beat the current main agent; here constrained to a weapon set, so its record is a lower bound on
  what rockets and rail can do against 3.0d in 80 updates.
- A best response to a fixed opponent as a measure of its weakness: PSRO (Lanctot et al., 2017).

## Departures from `PRINCIPLES.md` and the rules

- **Rule 14:** the ban is dealt to him. A detour run, never the main bot.
- **Rule 21:** "each seat under its own hand" holds by the per-seat settings; "in the start's own game" is the banned game, the
  only one this run plays.

## Record

`WORKLOG.csv` W-212 (the first scope, with cheats, dropped), W-213 (the owner's design), W-214 (this card).
