# The hands (4.0)

**Status: revised 12-10 for W-113 and the review (W-110); for the owner's approval. Nothing here is built.** The review is
`docs/runs/4.0/GEMINI_REVIEW_pages.md`, the design session's answer `CLAUDE_REVIEW_pages_ref.md`, its code claims tested in
`GEMINI_REVIEW_pages_check.md`. The whole network is `STUDENT.md`; what it reads is `TABLES.md`; the decisions behind this page
are `WORKLOG.csv` W-042, W-056, W-058, W-082, W-083, W-096, W-110 (the review's points adopted), W-113 (the owner's six
answers), W-114 (his and the design session's answers on this page's proposed lines). A line marked **(proposed)** is this page's own and not yet decided.

## 1. Their job

The hands move, aim, pick the weapon and shoot, 40 times a second. They are one network with one memory: nothing is bolted
beside them and nothing pushes his keys from outside (W-056). They are the only part that rolls dice.

## 2. What they read

| Input | From | Every |
|---|---|---|
| The fast flat inputs: his body and movement, the walls, floor and sight rays, the hits, his keys and fingers, the sounds, the enemy's frame-by-frame aim inputs (crosshair error, apparent size, his velocity and facing, the slide and its split, the dodge inputs, his shots), the spot facts of his own standing point | `TABLES.md` sections 4, 7a, 8 | Frame |
| Item rows: kind, what it would add to him now by his own state (a group: by the members he sees there now, nothing while none is in view; decided W-114, replacing "as if all its members were there"), where, the route, seen up or seen gone | Section 3 | Frame |
| The enemy row: in view, the believed place, the route to it, the weapon in his hand (live while he sees him, decided W-114) | Section 4 | Frame |
| Weapon rows: owned, in hand, ready, ammo, reach, the enemy's distance against it, the aim point, and on the rocket's row the rocket's extras (decided W-114) | Section 5 | Frame |
| Projectile rows, each saying whose it is | Section 2 | Frame |
| The brain's summary of the enemy: its place and direction kept in map coordinates from the brain's tick and turned into his facing and feet every frame (W-110; `BRAIN.md` section 4) | `BRAIN.md` | Brain's tick; turned every frame |
| The head's scores, shares and signal | `HEAD.md` | Head's tick, held between |

They are not given the timers, the beliefs' ages, the brain's forecasts or the events (decided W-083): what those mean for
this second reaches them as the shares and the signal. **Nor any item column that counts or times a belief** (W-110, the
review's F-06): not the members of a group he believes up, not the worth by that belief, not a dropped weapon's time left or
whether he knows it. Today the item rows' worth of a group scales with the members believed up while a single item's ignores
the belief (`game/item_rows.py:461-463`), and `TABLES.md` gave those three columns to all; they go to the head and brain only.

## 3. Their shape

1. **The flat inputs** through two layers of 256.
2. **Their own look over the rows** (decided W-082: the hands weigh the rows themselves each frame). One attention look over the
   item rows and the enemy row whose start is the head's: the look's scores are the head's scores, each live row's held at a
   floor (decided W-113; not the log of a share, which is minus infinity on a masked row and far below the rest on a row near
   zero share), plus the hands' own learnt scores from the frame's inputs. So at the head's tick the hands start where the head
   points, and
   within the 200 ms until the next tick they can shift by themselves (an enemy steps into view). **No limit on that shift**
   (decided W-096). The weapon and projectile rows are read by a second look with no shares (nothing weighs them).
3. **The memory**, 512, fed by steps 1 and 2, the brain's summary and the signal.
4. **The outputs**, as one chain a frame. The signal also enters each output directly, beside the memory.

## 4. The chain: movement, aim and fire as one choice

| Step | Rolled | Choices | Reads |
|---|---|---|---|
| 1 | The weapon key | 10: none, or one of the 9 weapons | The memory, the signal |
| 2 | The body | 45: forward / none / back x left / none / right x (jump / none / crouch without walk, or none / crouch with walk) (decided W-113) | + the weapon key that will play |
| 2 | The mouse lift | 2 | + the weapon key that will play |
| 3 | Turn and pitch | 61 and 35, rolled side by side | + the body and the weapon key that will play |
| 4 | Fire | 2 | + the body and the weapon key that will play, the turn and pitch just rolled |

- **Weapon first, then the body** (decided for 3.0f W-149, for the meld W-160; the owner: "change the page, weapon first"): the
  body reads the row of the weapon that will be in his hand, since he moves differently by weapon.

- **45 bodies, not 54** (decided W-113): jump with walk never plays. Wherever the walk key is on, the game lets the jump go
  before the fingers act (`WALK_NO_JUMP`, `game/game_base2_keys.py:227, 239-246`; in the step, `game/game_keys.py:198-201`, and in
  `game/keys_will_play.py:61`), so the 9 combinations of jump with walk play as the same keys without the jump.
- **"What will play"** is the rolled choice after the fingers' locks (a key holds at least 100 ms: a finger is ready 4 frames
  after it acts, `FINGER_HOLD`, `game/game_base1_const.py:190`): the aim and fire read what his body and weapon key truly do
  this frame, not the roll (decided W-113).
- **Every rolled choice is scored over the choices that play the same** (decided W-113; replaces "a locked finger"): the body,
  the weapon key and fire are each scored, on every frame, as the sum of the chances of the choices that would play the same
  this frame, so he is not blamed or praised for a roll that could not matter. Choices that play alike are there on any frame,
  not only under a lock: a reversal of forward and back plays one frame of "none" (`game/game_keys.py:100-103`); crouch and
  walk share one finger, so walk cannot change on a frame crouch did (`:104-111`); fire cannot change for 4 frames after it
  did (`FIRE_HOLD` 4, `settings/game.toml:111`; `game_keys.py:112-117`); a weapon key cannot be pressed for 4 frames after a
  press and is then played as "none" (`:84-94`); the key of the weapon in his hand plays as "none" (`:84`, `:155-158`). The sets
  come from the game's own finger code: for the body, `game/keys_will_play.py` (one code path with the game: it runs
  `GameKeysPart._fingers` on a copy of the fingers); for the weapon key and fire, the game's locked-finger sets
  (`game/game_keys.py:132-169`, 3.0d's `KEY_SETS`). The body's set is worked out over the 45 bodies together, since its keys
  share fingers.
- **A frame's action is scored as the product of the steps.** Pay credits body, weapon, aim and fire together.
- **The order is one-way within a frame on purpose:** the slow thing (a key) is chosen first and the fast thing (the aim)
  adapts. The body answers the aim through the next frame's inputs, 25 ms later.
- **A weapon he does not own or has no ammo for** cannot be chosen: its key is masked. No weapon he owns is ever masked
  (W-042; the page first said "locked": the weapon key does hold for 4 frames after a press, a finger's hold like any other,
  scored as above; W-110). The gauntlet is always owned.
- **No key budget** (decided W-083): the left hand's stamina input and its limit are gone; the fingers' own locks stay.
- Turn 61 and pitch 35 keep the teacher's bins so the pull is exact (decided W-114: "yes"). They stay side by side for the same
  reason.
- **No zoom output** (decided W-114: "yes").

## 5. How they learn

- **By pay,** with the head, from one loss (`STUDENT.md` section 5).
- **The teacher's pull, in the meld,** on every output, fading last:
  - The teacher's 3 key outputs (3 x 3 x 3) and its walk output are multiplied out to a chance for each of its 54
    combinations; each combination's chance goes to the body that would play it (jump with walk to the same keys without the
    jump), which gives the 45 (W-113). Teacher and student are then compared over the sets of bodies that play alike this
    frame, as the scoring above; the weapon key and fire the same way.
  - The teacher's aim and fire odds are worked out for the body the student will play, on the student's frame (the weapon in
    hand is the seat's), so the pull never teaches an aim that belongs to another movement. What the teacher's
    movement-and-aim part reads (`teacher/train/move_aim.py:6-9, 60, 64`; W-110): its aim add reads its memory and the 11
    numbers of the keys that will play (forward, back or neither; left, right or neither; jump, crouch or neither; walk off or
    on: `game/keys_will_play.py:29, 68-77`), no weapon key; its fire add reads those and the turn and pitch the student
    rolled.
  - **The pull does not pass into the head** (decided W-113): in the pull's term the head's scores, shares and signal are cut
    from the gradient (`HEAD.md` section 5).
  - **On the enemy row, no pull on his movement while the enemy is in view** (decided W-083): how he moves in a fight is learnt
    from pay.
  - Turn and pitch fade first, with the head's shares; the rest of the hands last (the fade's order, decided W-113: the critic
    has no teacher pull).

## 6. Tests (rule 8)

- The chain: with all else equal, another played body changes the aim's odds; another played weapon key changes the aim's
  odds; another rolled turn changes the fire odds. The body's odds do not depend on this frame's aim roll. A weapon key rolled
  but not played (its 4-frame hold) leaves the aim's odds as "none" would (W-113).
- The 45 bodies cover the teacher's key combinations exactly: the teacher's 54 multiplied-out chances, each moved to the body
  that plays it, sum to one over the 45, and each teacher action maps to one body (W-113).
- Choices that play alike (W-113): the scored chance of the body, the weapon key and fire equals the sum over the choices that
  play the same, on scripted frames (a reversal, crouch and walk on one finger, fire and the weapon key in their holds, the key
  of the weapon in hand), and the sets equal the game's own (`keys_will_play`, `KEY_SETS`) on recorded frames.
- A masked weapon key has a chance of exactly zero; an owned weapon with ammo is never masked.
- The look starts from the head: with the hands' own scores zeroed and every live row's head score above the floor, its
  weights equal the head's shares (W-113).
- The hands' inputs hold none of the timers, forecasts or events, nor any item column that counts or times a belief (W-110):
  changing them, or an unseen item's believed time, with all else equal leaves the hands' outputs equal to the bit when the
  head's scores, shares and signal are held.
- Nothing learnt passes from the hands' pull into the head (W-113): its gradient on every head weight is zero.
- A group's worth as the hands read it (W-114) counts only the members he sees there now: with every member out of view it is
  nothing, whatever he believes of them.
- The signal's direct path: changing the signal with the memory held changes the outputs.

## 7. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| The chain's order | Fire is no better timed than the teacher's: the share of rail and rocket shots fired within one frame of the aim crossing the target |
| Body before aim | His whole slide against the enemy's part stays above 1 (3.0d: 1.36): he is not using his body to aim |
| The look's start from the head's scores, with a floor (W-113) | The hands' weights sit far from the shares most of the time: the head is a passenger |
| Memory 512 | Aim after a 180-degree turn is slower than the teacher's |

## 8. Read at every check

The share of fight time he moves sideways with the enemy; his whole slide against the enemy's part; the lightning's hit rate
standing against in the air; the turn's spread; agreement with the teacher per output while the pull lasts; the distance
between the hands' weights and the head's shares; shots and frags by weapon; how often a roll played the same as another choice (per output).

## 9. Open on this page

- The cost of the aim points for every owned weapon: measured when the game side is built (owed to the owner).
- How the hands read the map's graph (`TABLES.md` section 7): only the row of the place he stands in and its neighbours'
  (decided W-114, the owner 12-10: "map knowledge bit looks excellent, I approve"; this replaces W-083's "in 3.1 the hands read
  no place row").

**Closed (W-114):** zoom is not an output ("yes"; section 4).
