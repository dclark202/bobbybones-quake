# 3.0e: the card

**The aim.** He plays one weapon: 93.5% of 3.0d's frags are lightning, 4.0% rockets, 0.08% rail (3.0d's end comparison, each seat
under its own settings; read from `docs/runs/3.0d/end_compare/own_hands/check.json` by Gemini, `docs/design/UNHOLY_TRIO.md`, not
measured again). 3.0e brings out rockets and rail before the meld, so the meld's teacher is not a one-weapon player.

**Go:** owner 2026-12-11 ("Make it a card, build and start"), `WORKLOG.csv` W-115 to W-118. From 3.0d's end, 3.0c's network shape,
the trainer in `teacher/train/`. 80 updates.

## The changes (they open together)

| | Change | What it is for |
|---|---|---|
| 1 | **Games without lightning and plasma.** In half of his games the lightning gun and the plasma gun, their pads and their ammo do not exist for either seat (a start from a recorded moment has them taken from both players). The grenade launcher and the shotgun stay (the owner's words name lightning and plasma). Nothing is dealt: he spawns with the machine gun and gauntlet and fetches the rest. No drill flag: the absent pads read as a map without them does | He learns rail and rockets, and to fetch them, in whole games of his own choices |
| 2 | **Lightning's damage pay at 0.25, for lightning damage he deals only** (owner 12-11, W-121). Lightning damage taken costs what every enemy point costs. Frag pay and win pay are not touched | Lightning pays 6 damage every 50 ms, a steady stream of credit; rail pays 80 once in 1.5 s. At his hit rates lightning deals about 53 damage a second, rockets 40 to 45, rail about 24. The win judge also pays for each point of damage and is not cut (Gemini: about 0.007 a point beside the damage pay's 0.005; being measured), so 0.25 cuts lightning's credit on the frame by about a third, not three quarters. Dealt only: an even lightning trade loses pay for both, and dodging lightning keeps its full weight |
| 3 | **Fixed opponents that never take lightning or plasma.** His saves at updates 20 and 40 are kept as league opponents whose own saved setting says the two weapons do not exist for them. From update 20 on, 40% of the league's games in the real game are against one of them | Opponents that keep playing rail and rockets after 1 and 2 have faded. They do not punish lightning: they leave its pad free, so taking it against them is right (Gemini's review). The only part that stays to the end |
| 4 | **Weapon keys he cannot use are out of his choices**: a weapon he does not own, or owns with no ammo, is masked. In 3.0d a draw of one counted as a key press, restarted the weapon keys' 100 ms hold and was thrown away, and the entropy pay (0.5 on the weapon output) paid him to draw it | A real switch is no longer blocked by a ghost press |
| 5 | **The leftover decay on the weapon-key rows is off.** Every training step shrank the weapon-key rows of the hands' output layer (made for 1.5a's head weapon scores, which add 0 now); the biases, "keep" the largest, were not shrunk | Situational switching is no longer worn down against "keep" |
| 6 | **The rocket inputs are live whenever he owns a rocket launcher with ammo**, not only with it in hand (24 inputs: where a rocket along his view bursts, its splash on the enemy, the floor and wall points by the enemy, the splash places on an unseen enemy) | He sees a rocket shot before paying the 425 ms switch to look |
| 7 | **Three new inputs** (907 to 910): the enemy is inside lightning's 768 reach; the enemy's believed health; the enemy's believed armor. The game already works the last two out from his senses and throws them away | The reach is a sharp step he cannot read off a distance; a rail finish needs "the enemy is at 80 or less" |
| 8 | **His own splash costs what the enemy's hits cost** (a point of own splash 1.0 today, a point of the enemy's damage 0.9) | No surcharge on close rockets |
| 9 | **Instant shots are traced as a thin line** (W-105, built for 3.1, the same for every seat): rail, lightning and the machine guns as the real game traces them, not a 2-unit box | A rail past a ledge or a door edge goes through, as on the server |
| 10 | **His senses trace the same thin line** (W-105's per-player name, on for him as the settings file has it; added by the design session 12-11 when the build reached it): his sight of the enemy and the items, the rocket aim's burst point and the walls and floors by the enemy. 3.0d's end and the league's older saves keep the box | He sees along the line his shots take; with the box he would see a wall where his rail passes. A change to his inputs at update 0 |
| 11 | **Seconds until each of rockets, rail and lightning could fire if he chose it now** (3 inputs): in hand, its reload left; not in hand, the reload left on the weapon in hand plus the 425 ms switch | The cost of a switch, and the 1.9 s a fired rail locks him out, are given, not inferred from one cooldown number |
| 12 | **The rocket lead inputs are live whenever he owns a rocket launcher with ammo** (6 existing inputs: his view's distance from the lead point, the flight time, the floor under the meeting point) | Change 6 shows where a rocket would burst; this shows where to aim it |
| 13 | **"A rail would kill him" and "a direct rocket would kill him"** (2 inputs), from his belief of the enemy's stack: 80 or under, 100 or under | The finish is a step, as the reach is |
| 14 | **Where his view will be when the shot leaves** (2 inputs): the hand's final turn this frame, after its smoothing, if he is not given it today | A single rail shot needs the crosshair's real path; a beam averages it out |
| 15 | **The pull's floor 0.1** (was 0.01; each save plays its own floor in every seat): a target he rarely picks is pushed down at most pull_g x log(0.1), about -4.6, not -9.2 | The pull no longer spirals a rare target downward (the railgun target's pull averaged -8.1 on 3.0d's end) |
| 16 | **No decay on his target rows**: the learner's step no longer shrinks the hands' target rows nor the item picker's target scores (h2_l2 still decays the fight lever and the slow plan) | A target's score is not worn down every step |
| 17 | **The railgun target lifted once at the start**: its bias raised by 1.90 so its mean score before the pull equals the rocket launcher target's on 3.0d's end's own readings (-3.50 to -1.61; 7,466 readings, standard error 0.04) | Rail starts as a target he can choose; his own play moves it from there |

Changes 15 to 17: owner 12-11 ("yes, do that"; added by the worker, wording for the design session's review). Changes 11 to 14: owner 12-11 ("anything else that seems like a structural hindrance to using weapons beyond LG should just be given
explicitly"; "yep, do it"). One more with change 1 (owner 12-11, W-121): **"nearest lightning gun: exists"**, as rail's and plasma's
pads have it, 0 in a game without lightning (without it the absent pad reads as standing on the pad). The inputs go from 907 to 918.
Change 13 uses the game's armor rule (armor takes at most two thirds of a hit), not health plus armor.

## The clock

| Updates | Games without lightning and plasma | Lightning's damage pay | Opponents that never take them |
|---|---|---|---|
| 0 to 20 | 50% | 0.25 | none yet |
| 20 to 40 | 50% | 0.25 | update 20's save |
| 40 to 60 | fades 50% to none | fades 0.25 to 1 | updates 20's and 40's saves |
| 60 to 80 | none | 1 | the same |

Stages open on the clock (rule 18). Checks: 200 games every 20 updates against 3.0d's end, the real game, each seat under its own
saved settings (3.0d's end unmasked, its rocket inputs in hand only, the eleven new inputs unread).

## Hand-set or assumed, and what would show each wrong

| Part | Hand-set / assumed | Shown wrong by |
|---|---|---|
| 50% of games without the two weapons | Hand-set (owner) | Too little: under 1 rail shot a minute while owning rail in those games at update 20. Too much: under 40% against 3.0d in the real game at update 20 or 40 |
| 0.25 on lightning's damage dealt | Hand-set (owner); the credit sums above use Gemini's hit rates and its number for the win judge | In the real-game half at update 40 the lightning frag share is still over 90% |
| Hold to 40, fade to 60, 80 in all | Hand-set (owner) | At update 80 the shares are back at 3.0d's: the skills did not outlast the fade |
| 40% of real-game league games against the fixed opponents | Hand-set by the design session | At update 80 against 3.0d's end (where the lightning pad is contested) his weapon shares are 3.0d's: the fixed opponents kept nothing. His lightning share against them shows nothing, as they leave the pad free |
| The rail is learnable under this hand | Assumed. The view shakes 5.3 degrees a frame and the fire finger holds 100 ms; both hurt a single shot far more than a beam. The hand is not changed here | He owns rail in games without lightning and still fires under 1 a minute at update 40 |
| The absent pads read as a map without them | Assumed enough, with the lightning pad's "exists" input, for him to tell the two kinds of game apart | At update 20 he still chooses the target "lightning gun" in over 5% of his target readings in those games (the target leads nowhere there) |
| The eleven new inputs start at zero weight | Assumed harmless at the start. Play at update 0 is not 3.0d's all the same: the mask, the rocket and lead inputs live off-hand (30 trained columns), the thin-line shots and senses change it at once. The replay test only proves "everything off = 3.0d" | A 200-game check of the start save against 3.0d's end before the run (the owner's word needed), or the first check under 40% |
| The learning rate warms up again as at 3.0d's start | Carried from 3.0d's run file | |

**At the end, a success is:** in the real game against 3.0d's end, rocket frags over 10%, lightning in hand under 40% of the frames
with the enemy in view past 768 while he owns rail or rockets (67% in 3.0d), and no check under 40%.

## Weaknesses, unasked

- **Rail may still not come** (the hand, above). If so the run says it plainly by update 20, and the hand is the next thing.
- **Some return to lightning in the last 20 updates is correct.** Against copies that do not dodge, lightning wins most ranges.
- **The changes are built in the old stack and stay through 3.1.** 3.0e's end plays live inside `teacher/` beside the student for
  the whole meld, with its 918 inputs, its mask and its thin-line senses; they leave when `teacher/` does, after the meld.
- **Rail's pad is off his routes on Campgrounds and Battleforged** and his "railgun" target sits far down (Gemini's reading, not
  checked). The readouts give the rail target's share and rail owned per map, so a fetching fault is not read as an aim fault.
- **"3.0d's own game" no longer exists for change 9.** The thin-line shots are one rule for every seat with no switch kept (rule 7),
  so the checks play 3.0d's end under its own per-player settings but with the new shots. Rule 21's comparison in the start's own
  game is not possible for this one change (`DEVIATIONS.md`).
- **The grenade launcher and shotgun stay in the games without lightning.** He may lean on them instead of rail.
- **The fixed opponents are his own saves at updates 20 and 40**, not players trained to beat him.
- **Changes 1 and 2 end at their neutral value** (none, 1). Nothing switched off is kept (rule 7): both are deleted when the run ends.

## Research check

- **The game:** the 768 reach, the 425 ms switch on top of the reload, the rail's 1.5 s and the rocket's 0.8 s are the real game's
  (`docs/research/MECHANICS.md`). Real maps without a weapon exist (Lost World has no rail). Change 9 moves the simulator toward the
  real game.
- **Fair (rules 12 to 14):** every new input comes from his own senses or his own inventory; no recording is a target; nothing is
  dealt and no action is held. Change 1 changes the game, not his choice.
- **Earlier attempts:** 2.2e's rail drills (one weapon dealt, a drill flag, 10% of rounds: 35 to 40% in the drill, 0 to 1% rail in
  games) and 2.2b's dealt weapons (lost 59-101) trained a flagged side mode inside a game where lightning stayed best. 2.0a and 2.0c
  cut damage pay for every weapon alike: nothing changed between weapons. 2.2c and 3.0c paid for rail directly: rail in hand 0.3%.
  What is different here: whole games, his own choices, no flag, the pay change between weapons, and opponents that stay.
- **Other bots:** opponents with a different style in the league against a one-strategy collapse (AlphaStar's league,
  `docs/research/BOTS.md`); these are weaker than trained exploiters, which are 3.3's.
