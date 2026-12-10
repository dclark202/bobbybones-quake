# The hands (3.1)

**Status: for the owner's approval. Nothing here is built. Reviewed by Gemini 12-09; the changes that follow from it wait
for the owner's word (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`).** The whole network is `STUDENT.md`; what it reads is `TABLES.md`;
the decisions behind this page are `WORKLOG.csv` W-042, W-056, W-058, W-082, W-083, W-096. A line marked **(proposed)** is
this page's own and not yet decided.

## 1. Their job

The hands move, aim, pick the weapon and shoot, 40 times a second. They are one network with one memory: nothing is bolted
beside them and nothing pushes his keys from outside (W-056). They are the only part that rolls dice.

## 2. What they read

| Input | From | Every |
|---|---|---|
| The fast flat inputs: his body and movement, the walls, floor and sight rays, the hits, his keys and fingers, the sounds, the enemy's frame-by-frame aim inputs (crosshair error, apparent size, his velocity and facing, the slide and its split, the dodge inputs, his shots), the rocket's extras, the spot facts of his own standing point | `TABLES.md` sections 4, 5, 7a, 8 | Frame |
| Item rows: kind, what it is worth, where, the route, seen up or gone, members | Section 3 | Frame |
| The enemy row: in view, the believed place, the route to it, his weapon | Section 4 | Frame |
| Weapon rows: owned, in hand, ready, ammo, reach, the enemy's distance against it, the aim point | Section 5 | Frame |
| Projectile rows | Section 2 | Frame |
| The brain's summary of the enemy | `BRAIN.md` | Brain's tick, held between |
| The head's shares and signal | `HEAD.md` | Head's tick, held between |

They are not given the timers, the beliefs' ages, the brain's forecasts or the events (decided W-083): what those mean for
this second reaches them as the shares and the signal.

## 3. Their shape

1. **The flat inputs** through two layers of 256.
2. **Their own look over the rows** (decided W-082: the hands weigh the rows themselves each frame). One attention look over the
   item rows and the enemy row whose starting weights are the head's shares: the look's scores are the log of the shares plus
   the hands' own learnt scores from the frame's inputs. So at the head's tick the hands start where the head points, and
   within the 200 ms until the next tick they can shift by themselves (an enemy steps into view). **No limit on that shift**
   (decided W-096). The weapon and projectile rows are read by a second look with no shares (nothing weighs them).
3. **The memory**, 512, fed by steps 1 and 2, the brain's summary and the signal.
4. **The outputs**, as one chain a frame. The signal also enters each output directly, beside the memory.

## 4. The chain: movement, aim and fire as one choice

| Step | Rolled | Choices | Reads |
|---|---|---|---|
| 1 | The body | 54: forward / none / back x left / none / right x jump / none / crouch x walk or not | The memory, the signal |
| 2 | The weapon key | 10: none, or one of the 9 weapons | + the body that will play |
| 2 | The mouse lift | 2 | + the body that will play |
| 3 | Turn and pitch | 61 and 35, rolled side by side | + the body that will play, the weapon key |
| 4 | Fire | 2 | + the body, the weapon key, the turn and pitch just rolled |

- **"The body that will play"** is the rolled body after the fingers' locks (a key holds at least 100 ms): the aim corrects for
  what his body truly does this frame.
- **A locked finger.** When a lock overrides part of the rolled body, the body's chance is scored as the sum over the
  combinations that would have played the same, so he is not blamed or praised for a roll that could not matter.
- **A frame's action is scored as the product of the steps.** Pay credits body, weapon, aim and fire together.
- **The order is one-way within a frame on purpose:** the slow thing (a key) is chosen first and the fast thing (the aim)
  adapts. The body answers the aim through the next frame's inputs, 25 ms later.
- **A weapon he does not own or has no ammo for** cannot be chosen: its key is masked. No weapon he owns is ever locked
  (W-042). The gauntlet is always owned.
- **No key budget** (decided W-083): the left hand's stamina input and its limit are gone; the fingers' own locks stay.
- Turn 61 and pitch 35 keep the teacher's bins so the pull is exact. **(proposed)** They stay side by side for the same reason.

## 5. How they learn

- **By pay,** with the head, from one loss (`STUDENT.md` section 5).
- **The teacher's pull, in the meld,** on every output, fading last:
  - The teacher's 3 key outputs (3 x 3 x 3) and its walk output are multiplied out to a chance for each of the 54 bodies.
  - The teacher's aim and fire odds are worked out for the body and weapon the student played, so the pull never teaches an aim
    that belongs to another movement.
  - **On the enemy row, no pull on his movement while the enemy is in view** (decided W-083): how he moves in a fight is learnt
    from pay.
  - Turn and pitch fade early, with the head's shares; the rest last.

## 6. Tests (rule 8)

- The chain: with all else equal, another played body changes the aim's odds; another weapon key changes the aim's odds;
  another rolled turn changes the fire odds. The body's odds do not depend on this frame's aim roll.
- The 54 bodies cover the teacher's key combinations exactly: the multiplied-out chances sum to one and each teacher action
  maps to one body.
- A locked finger: the scored chance equals the sum over the bodies that play the same, on scripted locks.
- A masked weapon key has a chance of exactly zero; an owned weapon with ammo is never masked.
- The look starts from the shares: with the hands' own scores zeroed, its weights equal the head's shares.
- The hands' inputs hold none of the timers, forecasts or events: changing them with all else equal leaves the hands' outputs
  equal when the shares and signal are held.
- The signal's direct path: changing the signal with the memory held changes the outputs.

## 7. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| The chain's order | Fire is no better timed than the teacher's: the share of rail and rocket shots fired within one frame of the aim crossing the target |
| Body before aim | His whole slide against the enemy's part stays above 1 (3.0d: 1.36): he is not using his body to aim |
| The look's start from the shares | The hands' weights sit far from the shares most of the time: the head is a passenger |
| Memory 512 | Aim after a 180-degree turn is slower than the teacher's |

## 8. Read at every check

The share of fight time he moves sideways with the enemy; his whole slide against the enemy's part; the lightning's hit rate
standing against in the air; the turn's spread; agreement with the teacher per output while the pull lasts; the distance
between the hands' weights and the head's shares; shots and frags by weapon; how often a locked finger overrode the roll.

## 9. Open on this page

- The cost of the aim points for every owned weapon: measured when the game side is built (owed to the owner).
- Whether zoom is an output. **(proposed: no; the teacher has none that is live: to be checked against `SPEC.md` before
  the build.)**
