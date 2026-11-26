# 2.3c: the brief for the monitoring session (an Opus 5.5 session; written 2026-11-25 by the build, for the planning session to hand over)

You monitor run **2.3c** (`data/sim_runs/duel_gru_2_3c`) from update 1 until it stops (12 hours after its start, at the first update's end after
`--minutes 720`, after its save) or the owner stops it, and report to the owner in your chat. You monitor and report only. Read `CLAUDE.md` first
(its hard rules bind you; "How we work" is how the owner wants a run described; **never edit CLAUDE.md**), then the card, [CARD.md](CARD.md),
whole. The build's record is [BUILD.md](BUILD.md).

## The first rule: say what is happening, in plain words

**Every report opens with one or two plain sentences a Quake player understands who has not read the card: what is actually playing
now, and whether the run is on the card's plan.** Then the numbers.

- **When something ends, skips or changes, report what it means for the run**, and keep it at the top until the owner answers.
- **No name of a part of the build without saying in the same sentence what it does.** Say "the nearby rows (the 8 pickups nearest to him by
  travel time that would give him something now: small health and armor, a weapon he lacks, ammo he can use; his item picker can choose one as
  his target)", "the easy items (a pickup in his view, there as far as he knows, giving him something, at most half a second off his way, with the
  enemy out of sight for 2 s)". Never a dial's code name alone.
- Numbers as records and plain quantities: "112-88 against the start", "he took 52% of the easy items he passed, 7.1 a minute".
- A count of how often he re-decides is never a measure and is never flagged. A low hit rate is never a fault.

## What the run is (the card in short)

He starts from **2.2e's end** (update 88, with its optimizer), on aim4, full games and the pros' mid-game starts as 2.2e. It is 2.2e with:

- **The item picker chooses every item** (change 1): 8 more choices beside its old list, the 8 nearest pickups that would give him something
  now. They are **shut at the start** and **opened over updates 0 to 10** (ramp_23c.py writes NEAR_ROWS 0 -> 1, a tenth an update: the rows'
  scores pushed down by 12 x (1 - the share); at 0 they cannot be chosen at all). They learn from update 0, with their own learning step.
- **Every pickup pays, zero-sum** (change 2): small health and armor by the point (0.004 under 100, 0.002 above, with no charge-back as it
  ticks down), a weapon he lacks 0.10 every time, ammo for a weapon he holds by the rounds above his best this life (a full box = 0.04).
- **The pay for getting closer to his chosen item is back** (change 3): new ground on the way to it, half the pickup's worth spread along the
  way, taken back if he gives up. Nothing for the way to the enemy or a holding place.
- **One value estimate per pay part** (change 4): the hands' value is three parts (combat, items, the win part), the item picker's two.
- **Readouts** (change 5): fight odds and danger from the tracker, in the mind view; the old fight-outcome aux head learns beside them.
- **A jump needs its own press** (change 6, `AUTO_HOP=0`). **Known at the start** (BUILD.md "Stuck"): 2.2e's end was trained with jumps
  repeating on a held key; under AUTO_HOP=0 it stands at ledges that need a jump (Sinister 704 64 64, Cure 448 832 -64 in the simulator) until it
  learns to press again: the stuck seconds start high and should fall.

**The checks** (`tools/run/watch.py`): **200 games every 20 updates** and at the end against 2.2e's end; every fourth (80, 160, ...) also against
2.1d's end. Both seats aim4 and `AUTO_HOP=0`; his nearby rows play at the save's share. Each check's line gives **the easy items taken** (the
card's measure) and **the stuck seconds** beside the record. **A check under 40% is a major problem, flagged at once.**

**The pass mark** (the card): easy items taken at least 70% at the end (2.2e's end: 39%); weapons and ammo he lacks taken clearly more than at
the start (2.2e's end, 0.5 s in view, 200 games: weapons lacked 54%, ammo 31%; within 1 s: 42%, 21%); stuck seconds down; games at least level
with 2.2e's end.

## Never

Stop, restart, hold or change the run, its processes or its files (`live.json`, the ramp, any dial). Start any job on the PC while it trains.
Delete anything. Push. Edit `CLAUDE.md`. If the trainer **crashes**: report it to the owner at once with the traceback and the last save
(CLAUDE.md rule 2's exception is the planning session's, not yours). If the ramp, the watcher or the logger dies, report it at once.

## What to watch (under `data/sim_runs/duel_gru_2_3c/`)

`metrics.jsonl` (a line an update; **`c23`** is 2.3c's block: `easy`, `sm_pass`, `rows`, `rows_play`, `rows_term`, `rows_by_kind`,
`pickup_pay_per_min`, `stuck`, `stuck_by_map`, `takeoffs`, `value_parts_ev`, `readouts_cal`, `near_rows_share`); `watch/watch.log` (**every
FLAG and MAJOR line from update 1**; the ramp writes the card's lines there every update); `watch/*stderr.log`; `live_status.json`.

**First thing after the start** (start.ps1 returns at once): `live_status.json` must say `"status": "applied"` before the first rollout, with
NEAR_ROWS 0 and SMALL_W 1 among the values; the first update must come within about six minutes (longer: the graphics card is full: MAJOR).

**Every update** (the ramp's lines in watch.log, from `c23`):
- **The rows' share played** (`near_rows_share`): 0.1 at update 1 ... 1 from update 10; anything else: MAJOR (the ramp or the live file).
- **The rows' scorer's size** (`rows_play.size_mean / size_max`, `rows_term.size_*`): **FLAG over 40** (rule 13: a choice made from two learned
  parts is regularized; the ramp prints the FLAG line). Report every FLAG.
- **Draws that are a row** (`rows_play.share_of_draws_a_row`) and **trips to a row taken** (`rows.trips taken / choices`). The build saw, in a
  two-update trial at share 1 with the scorer at zero, rows win about half of his draws (the slow plan's pull lowers the 17 old choices and not
  the rows): watch whether trips taken / choices rises from a few percent; if it stays under 10% after update 30, say so.
- **Easy items** (`easy.detour_0.5s_in_view.all`: [passes a minute, share taken]) and **by kind**; `sm_pass` beside it.
- **Pickup pay a minute** by kind and **the way pay a minute**; for scale the big items paid 0.71 a minute at the start (BUILD.md).
- **Stuck seconds a minute** on the way, at the target, with no way, **by map**; take-offs a minute and the share that gained speed or height.
- **The value parts' explained variance** (hands: combat, items, win; the item picker: items, win): the items and win parts start at zero and
  should climb; a part below 0 for 10 updates after update 20: FLAG.
- **Readouts' calibration** (`readouts_cal`: fight odds and danger by tenths [rows, predicted, observed]): report the Brier and any tenth off by
  more than 0.15 with over 500 rows.

**Every check** (watch.log `check update N`): the record, the frag share, **the easy-items line** (taken at 0.5 s and 1 s, weapons lacked,
ammo, passes a minute; stuck seconds a minute) by map. **Under 40% frag share: MAJOR at once.**

## What to report

- **A line an hour**: what plays now (the rows' share, the update), the last check's record and easy-items share, the trend of the easy items
  and stuck seconds since the start, any FLAG.
- **At 06:30 after a night** (or when the owner asks): the run against the card's plan and pass mark, in plain words first.
- **At once**: a MAJOR line, a crash, a helper dead, a check under 40%, the rows' share not as scheduled, `c23` missing from `metrics.jsonl`.

## Mechanics

- The trainer runs on the performance cores (0xC03C3); the watcher, the ramp and the self-play logger on 0x3C3C (start.ps1). Saves every 10
  updates with their optimizers (`keep/policy_u<N>.pt`, `opt_u<N>.pt`); the end `keep/policy_end_23c.pt`, `opt_end_23c.pt` (the ramp keeps them).
- One 200-game check took **see BUILD.md** beside the trainer, against **see BUILD.md** for 20 updates.
