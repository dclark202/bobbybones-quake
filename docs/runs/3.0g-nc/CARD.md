# 3.0g-nc: 3.0g without the copies (the card)

**Status: decided with the owner 2026-12-15 (`WORKLOG.csv` W-214 to W-216). Being built (W-217).** "nc" is "no copies": 3.0g with every
counterfactual taken out except the aim label. It is the base that 3.0d-rr (`docs/runs/3.0d-rr/CARD.md`) is built on, and the base
3.0h's lightning-loop work is later added to. The name is the design session's; the owner may rename it.

## The aim, in the owner's words

- "separate out the counterfactual play from 3.0g for 3.0h to test as well. Keep the aim 'gradient descent' approach for training
  aim, but remove the other weapon/item counterfactuals."
- "Counterfactuals seemed to be a nice idea but I think it's too noisy to reliably learn from. So let's strip them out of 3.0g for
  now, then build in all of the LG 'positive reinforcement cycle breaking' once we have more data on how well a trained
  rocket+rail specialist can ever work."
- Trip pay: "Trip pay out first of all" (W-210).

## How this list was made

An Opus worker read the code and settings at HEAD against 3.0d's start (commit `f2929fa`) and listed every change to what plays or
how it trains (W-214); the design session read the 3.0e, 3.0f and 3.0g cards and checked the claims the decisions below turn on
(the league's half, the chooser's gradient, the life loadout, the pickup) in the code. Where a doc and the code differ, the code is
written here.

## What 3.0g-nc keeps: every change since 3.0d that works without copies

### The game

| Change | What it does | Run |
|---|---|---|
| Thin-line shots and senses | Instant shots, and his sight, trace a thin line, not a 2-unit box; per seat (`SENSE_POINT`) | 3.0e (W-105) |
| A weapon key he cannot use is masked | A weapon he does not own, or owns with no ammo, cannot be drawn; read from his own inputs; one function for training, checks and server (`WEAPON_KEY_MASK`) | 3.0e, 4 |
| A target that leads nowhere for the round is masked | An item kind the map lacks, a holding place it lacks: scored "never" (`ABSENT_TARGET_MASK`); the item picker's own lesson masked too | 3.0e, 19 |
| Own splash costs 0.9 a point | As an enemy point costs (was 1.0) | 3.0e, 8 |
| The order in a frame | Body keys, weapon key, then turn and pitch, then fire; aim and trigger read the weapon that will be in his hand by the game's own rule | 3.0e, 18 |
| Each match's own dice | Every random draw of a match is its own; a match plays the same frames whatever plays beside it | 3.0g G1 |
| The fight's close from his delayed senses | Feeds "the stack he was short by" | 3.0f, 3.0g G0 |
| The enemy's weapon record from his senses only | What he saw, a shot seen or heard, a hum within 500 units; cleared at the enemy's death as he knows it | 3.0f, 3.0g G0 |
| His belief of the RL, RG and LG pads | "Believed up" and "seconds until back", from his own sight and hearing, as he has for the armours | 3.0g H3 |
| Pickup pay by order, inverted | First main weapon in a life 0.12, second 0.16, third 0.20 (3.0d: 0.10, 0.06, 0.05); once per weapon per life; the enemy loses as much. **Decision 3** | 3.0g H3 |
| Dead pays deleted | Item pay and its parts, rail pickup pay, stack pay, the fire and switch charges at zero, the LG pay cut, no-LG games, the target hold | 3.0e to 3.0g |

### His inputs and the network

| Change | What it does | Run |
|---|---|---|
| 918 inputs (list 30e) | The enemy inside LG's 768 reach; his believed health and armour; seconds until RL, RG and LG could each fire if chosen now; "a rail would kill him", "a direct rocket would kill him"; his view's final turn on the frame before; "nearest LG exists" | 3.0e, 7 to 14 |
| The weapon row | 33 columns for the weapon that will be in his hand (fixed: damage, reload, reach, splash...; live: ready in, ammo, distance against reach, error to the aim point, the aim point where the enemy would be now, the error after this frame's turn); aim and trigger read it, each with a final layer per weapon | 3.0e, 18 |
| The side tables | All nine of his weapon rows (unowned ones too), the enemy's nine rows (believed owned, ammo, his distance against each reach, would kill me, reloading, changing weapon), the enemy block, his own block (hand state, cover, dodge facts, walls, route times, pad timers), the brain's beliefs; read by a side part that adds to his memory and by each choosing part through layers that started at zero | 3.0f, 1 |
| Two triggers | Hold (LG, MG, PG) is 3.0d's fire score with its per-weapon add; click (RL, RG, SG, GL) is its own trigger, asked only on a frame the weapon can fire; the forced-off frames are out of the learner | 3.0f, 3c |
| The weapon chooser | One small network scores every weapon from its row and the tables and adds to the weapon key's scores. **Decision 1** | 3.0f, 3a |
| The every-frame part's "a shot now would hit" | Taught from the aim label | 3.0f, 3d |
| The item picker's new facts | Seven route times, the stack he was short by, who dies first, the margin, the pad belief | 3.0f, 3.0g H3 |
| Brain readouts | The enemy's weapons and ammo, he is shooting at me, he has me in view, the damage each way, the margin, his place in 0.5 s, where he next appears | 3.0f, 4 |

### The aim label (kept by the owner's word)

For the instant weapons (RG, LG, the machine guns, SG, gauntlet) the game works out, on every frame, which turn and pitch would
have put the shot in the real shot's box; the aim's turn and pitch outputs are moved toward those (a gradient on his own
outputs, not pay). Kept as 3.0g's second build left it:
- its push set to the usual pay's on the same outputs (`f30_level` 1.0), capped at 3 times (`f30_cap`);
- a budget: once turn or pitch has moved twice 3.0d's 90th percentile in an update (running mean over 64 minibatches), the label
  stops for the rest of that update;
- the aim layers pulled to their start only on steps the label ran (0.2); the policy's own turn and pitch rows and the hold
  trigger's fire add anchored to their start (0.2);
- its push on his memory at most half the usual pay's.

**What 3.0g showed of it** (W-208): training LG accuracy 0.53 to 0.65 by update 25; from update 40 the budget stopped it a quarter to
two thirds through every update, and LG accuracy fell to 0.46 (check LG hit 0.52 to 0.385). In 3.0g the copies' lesson ran beside
it (the chooser's spread 0.14 to 3.5 from update 30). This run separates the two.

### The click label (new, the owner 2026-12-15, W-216: "gradient descent in the time direction")

For rail and the shotgun, on a frame the weapon can fire (the click trigger is asked), the enemy alive and the line clear, **on
frames he held fire**:
- **fire now** is worth the damage the shot would have dealt: the game's own shot test on the real frame the shot would have left,
  along his real view (his aim is drawn before his trigger, so the real path holds the view a shot would have had);
- **hold** is worth what his own next shot of that weapon within one reload (rail 1.5 s, shotgun 1.0 s) really dealt, discounted by
  the trainer's gamma per frame; 0 if none came (he switched, died, or did not fire).

The click trigger's fire output moves toward the better, as the aim label moves turn and pitch (each value's score by its chance
times its value less the expected), with the aim label's level and cap and its own cap on his memory. Frames where he fired are not
labelled: their "hold" branch is never seen (after a shot he is reloading), and an estimate of it would be the best later crossing
3.0f's fire label used, which overstates holding. Rockets are left to the usual pay: the enemy reacts to a shell in flight, so the
real path is not the fired branch.

### The trainer

- No decay on the weapon-key and target rows (3.0e, 5 and 16).
- Size costs and pulls: the shared aim add 0.001 x its squares; the click trigger pulled to its start 0.01; reading layers pulled
  0.01; per-weapon layers decayed by the share of frames held; brain readouts decayed 0.01 (3.0f, 3f).
- The side part clipped on its own (0.5) (3.0g G0).
- The item picker's target layer out of the pull, its fact layer out of the decay; the slow plan's floor 0.05 (3.0g H3).
- The entropy bonus on the weapon output. **Decision 2.**
- Readouts: d30e weapon readouts, the aim label's readouts, checks per seat and in the same settings (rule 21), early checks at
  updates 5 and 10, the run ends itself at its stop time.

## What is taken out (rule 7: deleted, not switched off)

| Part | Why it goes | What its removal touches |
|---|---|---|
| Copies of the game (copy slots, moments, the given and kept weapon, gift copies, click-fire and strafe copies) | The owner: too noisy | `copies30g.py`, `moments30g.py`, `learn30g.py`, `copy30.py`, `match_copy.py`, `match_layout.py`, `match_walk.py`, the engine's save and load of one player, `draw30.Given`, `draw30.Keep`, the copy slot, the land hook; every `g30_copy_*`, `_weapon_*`, `_fire_on`, `_strafe_on`, `_len_*`, `_cap_*`, `_keep*`, `_pre_*` setting; `d30g.copies` and `.options` |
| The credit term | Learns only from copies | `credit30g.py`; `g30_credit_*`, `g30_mem_cap_credit`; `d30g.credit` |
| The truth-seeing critic | Values only copies' ends | `critic30g.py`, `critic_truth.py` (today worked out on every frame and thrown away); `g30_critic_*` |
| The worth answer and the weapon price | Their only teacher was the copies; both are exactly 0 in the start save and would stay there | The every-frame part's worth output, 9 situation columns, the item picker's 3 price inputs and the fight lever's 3; **the save's shape changes: the start save is made again** |
| The trip pay | The owner (W-210); it runs on every frame even with copies off | `_step_trip_pay`, `BIG_TRIP_CAP`, the `TRIP_*` settings, the pay term `big_trip`, `d30g.trip` |
| The policy's weapon rows frozen | Added only to stop the copies' lesson. **Decision 1** | `freeze_rows` and the Adam moments zeroed at the start |
| "Real matches only" for the head | With no copies every match is real; the guards are dead | The `done_or_cut` paths and the masks in `ppo_prep30`, `rollout30`, `aux_fight30`, `aux_track30` |
| The item picker's weapon add | Found by the inventory: `head2.wadd` is 0.0 in the start save (since before 3.0e), a third scorer of the weapon key that does nothing | `head2.wsc`, `head2.wadd` |

Kept but renamed: `COUNTERFACTUALS` now means only the aim label and the fight's close; it becomes `AIM_LABEL`.

## Decided (the owner, 2026-12-15, W-215: "nc-1 yes, nc-2 ok, nc-3 yes")

1. **The weapon key's scorers.** Today the old weapon rows are frozen and the chooser alone learns, pulled toward zero. The freeze
   was there to stop the copies' lesson; without copies it only keeps 3.0d's habits fixed and makes a 64-wide side network do all
   weapon learning under a pull. **Decided:** unfreeze the old rows; keep the chooser, learning from the usual pay beside
   them, under its pull toward zero (0.2): his words of W-192, "they stay separate and get added with regularization". The other
   consistent choice is to delete the chooser and keep the rows; that loses the weapon key's direct read of the tables.
2. **The weapon output's entropy bonus.** 3.0f cut it from 0.5 to 0.02 because the deleted labels scored every weapon on every
   frame. That reason is gone. **Decided:** back to 3.0d's 0.5. Since 3.0e the mask means it spreads his odds only over
   weapons he can switch to.
3. **The pickup pay by order.** 0.12, 0.16, 0.20 was decided together with the trip. Without the trip it pays at the pickup.
   **Decided:** keep it; it pays owning more of the three. Shown wrong if mega share falls under 0.50 or red under 0.40.

## The run

Not set. The owner's plan: 3.0d-rr runs first (tonight); this run follows from what it shows. Its length, its checks (rule 21:
200 games against 3.0d's end every 20 updates) and its stop time are set on his word. The build of the strip is shared with
3.0d-rr and comes first.

## What it should show (if run)

| In the checks against 3.0d's end | 3.0g (with copies) | Wanted |
|---|---|---|
| Record | 179-21 at 20, 167-33 at 40, 18-182 at 80 | No check under 40%; no fall after update 20 |
| LG hit | 0.52 at 20, 0.385 at the end | At least 0.48 from update 20, held |
| Where the aim label stops in an update | From update 40, a quarter to two thirds through | Past half on most updates |
| kl a update | 0.05 to 0.09 from update 1 (3.0d: 0.026 to 0.038) | 3.0d's range: then the copies were the cause |
| Mega and red share | 0.53 to 0.36 (mega) | At least 0.50 and 0.40 |

## Hand-set or assumed, and what would show each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| The aim label's level and cap | 1.0, 3.0 | Capped on most minibatches, or LG hit falls while the label runs |
| The aim budgets | Twice 3.0d's 90th-percentile move | It stops before half the update on most updates |
| The aim and fire anchors | 0.2 | A pulled part's distance from start grows all run |
| The chooser's pull | 0.2 | Its spread grows past 1.0 without rail or rockets in hand rising |
| Weapon entropy | 0.5 | The weapon key's entropy rises while every check's record falls |
| Pickup pay by order | 0.12, 0.16, 0.20 | Mega under 0.50 or red under 0.40 |
| The click label's window | One reload | Rail shots a minute rise while rail's hit rate falls |
| The click label on held frames only | Fired frames unlabelled | He fires as often off target as before while the label pushes toward fire |

## Weaknesses, unasked

- **Nothing in it breaks the lightning loop.** It is 3.0d with better inputs and the aim label. Without the copies the only push
  toward rail and rockets is the inverted pickup pay and the entropy bonus; 3.0e showed both inputs and opponents without LG fade.
  That is the owner's plan: the loop-breaking waits for 3.0d-rr's answer.
- **The aim label may break on its own.** If LG hit falls again from update 30 with no copies, the label's bounds are the fault,
  not the copies.
- **The start save changes shape** (the worth and price columns go): it is made again from 3.0d's end and must play as 3.0d's end
  plays (the pre-start's even check, as 3.0g's 101-99).
- **The strip is large.** Many files go. The off = identical replay and the two full-size updates are the proof it took nothing
  live with it.

## Research check

- The aim label is supervised learning on the simulator's truth for one output: the same family as the auxiliary tasks of UNREAL
  (Jaderberg et al., 2017), but on the policy's own output, which is why it needs its bounds.
- The copies were the "vine" of TRPO (Schulman et al., 2015). Their noise (W-208: options' values within 0.11 to 0.21 of each
  other, mostly from the switch time) is the variance the vine method is known for with few rollouts per branch.

## Record

`WORKLOG.csv` W-208 (3.0g's verdict), W-210 (trip pay out), W-213, W-214 (this card). 3.0g's card: `docs/runs/3.0g/CARD.md`.
