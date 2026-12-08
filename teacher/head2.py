"""v0.4.3: the strategy head (docs/v0.4.3/RUN_v0.4.3.md, "The strategy head"; the trainer's --head2). A small slow GRU
beside his hands that ticks with the brain (every 8 frames, 0.2 s), reads what the brain knows and what he has, and acts by
a plan into the hands' memory and a bias on the intention head's choice. Not sim/head.py (v0.4's earlier candidate, ~7 M
weights, a store read by attention, its inputs under the gradient); this one is ~0.65 M and reads only numbers.

What it reads (one vector u at each tick, all numbers: no gradient reaches anything it reads)
  brain  the brain's memory after its tick (sim/belief.py: 256)
  trk    the brain's readout of the enemy now (sim/track.py: 27; raw outputs, clipped to +-10)
  trz    the readout's second part (sim/track_z.py: 28: the zones, speed, direction)
  ahead  the readout of what comes next (sim/ahead.py: where he will be in 1/2/4 s, what he goes for, when he appears, the
         item race)
  ctrl   the slot for the "in control" readouts (B-280; sim/control.py, layout version 2: a ModuleDict `control` of readouts
         "belief" on the brain's state and "both" on the brain's state and the hands' memory). The layout's "ctrl_src" picks
         one ("belief" or "both"; the trainer's --head2-ctrl-src) or none ("none", the default: zeros, as before). What it
         reads: the readout's four chances minus 0.5 (sigmoid(logits) - 0.5: 0 for a readout whose last layer is at zero),
         its input rounded to half precision as the readouts learn it; worked out under no_grad: a number to the head, no
         gradient from the head reaches the readouts, the brain or the hands through it (the head's learning step re-reads
         the stored u in any case)
  obs    his own normalised inputs that say his stack, his item timers, score and clock (the columns of docs/INPUTS.csv named
         by OBS_SEL, kept in the layout as indices: health, armor, weapons owned and ammunition, the mega and red armor's
         place and sight, the clock and score, the round's time left, the seconds since he took each item, his intention)
  hands  the hands' fast memory after the tick's frame (512)
  Each part can be left out by the layout's "on" (zeros in its place); the vector is rounded to half precision before use,
  in the trainer (which stores it so) and in numpy alike.

What it is
  p = tanh(inp(u)); s = GRUCell(p, s) (size 256; the update gate started slow: "chrono" ticks, as sim/slowmem.py)
  plan = tanh(plan_out(s))  [64]                 bias = gate * target(s)  [the intention's choices]
  held from the frame after the tick to the next tick; zeros after a reset (the hands' own done flag: a game's or round's start
  or end; a death only in movement and jump runs, never in a game; corrected 2026-12-05) until
  the next tick. The hands' fast GRU reads x + gate * plan_in(plan) (x: the encoder and attention part's output); the bias is
  added to the intention head's logits. plan_in and target start at exactly zero: a network given the head answers
  exactly as it did. The gate (a buffer in the state dict, "head2.gate"; live in the trainer) scales both outputs: 0 is the
  network without the head whatever its weights.
  v = value(cat[s, hands' memory of the frame]) -> 1: the head's own two-minute value of all his pay (gamma 0.9998).
  The mix (b1.4a; a buffer, "head2.mix", 0 by default and for a save without it; live in the trainer): his target choice
  moves from the hands' to the head's own. With k = mix x valid (0 from a reset to the head's next tick: the hands' then),
  the intention's logits are (1 - k) x the hands' + k x target(s), the gate's bias added after. mix 0 is the network
  without it whatever its weights; mix 1 is the head's choice alone (when it has a state).
  The add (1.3b; a buffer, "head2.add", 0 by default and for a save without it): the head's own scores added to the hands'
  where it has a state: (1 - k) x the hands' + (k + add) x target(s) + the gate's bias. With target at zero (a new head) a
  network given add 1 answers exactly as it did; one set of logits, learnt by one lesson (the trainer's --head2-add).
  "chrono_lo" (1.3b, a new head): the update gate's time scales drawn evenly in log from chrono_lo to chrono ticks (absent:
  evenly from 1 to chrono, as before), so part of its memory can follow a fight.

How it learns (the trainer; the routing of its gradient)
  (1) its value: v against the returns of his whole pay at gamma = layout "gamma" (0.9998, about two minutes), on every
      learner frame; the gradient reaches v, the GRU and inp (the hands' memory it reads is a number).
  (2) its bias: a clipped policy-gradient term of its own on the intention head, on the frames the intention was read,
      with the head's own advantage (GAE at gamma 0.9998 from v) and the hands' logits held fixed; in the hands' loss the
      bias is a number (the hands' advantage never moves the head through it, the head's never moves the hands).
  (3) its plan: plan_in is a layer of the hands and learns from their loss; the gradient that would go on into the head
      through the plan is cut (times --head2-plan-grad, 0 by default): the plan is the head's state as the head's own
      lessons shape it, and the hands learn to read it.
  The head's sequence is re-run in the learning step from the stored u of the rollout's ticks and the state at its start
  (truncated there: 48 ticks, 9.6 s, of backpropagation through time; its state itself is carried across rollouts).

The keep choice (1.4c; 1.7a: the layout's "keep" 2, KEEP_F 7; 1.4c's "keep" 1 with three numbers is retired, never run): at
each keep reading of his target (five a second: the frame after the head's tick), keep it or re-decide (the simulator's keep
column, sim/duel_env.py). z = keep(cat[s, hands' memory (a number), f]) -> 1, the logit of re-deciding; f = keep_x(): his
target's age out of contact and arrival (s / 10, at most 2), contact (0 or 1), the held target's log-probability under the
present scores (clipped to -10, / 5; a number), arrived out of contact (0 or 1), the seconds since the arrival out of contact
(/ 10, at most 2), a sound heard and a hit taken with the enemy out of view (each exp(-seconds / KEEP_RECENT): 1 just now).
Its start (tools/keep_init.py): the lock made soft, the weights on s, the hands' memory and the last three numbers zero.
keep_g (a buffer, 0 for a save without it): the share of his seconds it decides (the coin at each lock-rule reading; the rest:
the lock rule). Learnt in the head's own term with the target (the trainer).

The weapon part (1.5a; the layout's "weapon", absent before; tools/weapon_init.py): the head informs his weapon choice. wsc(s)
-> one score per choice of the weapon key (no press and the nine weapons), held from tick to tick as the target's scores; wadd
(a buffer, 0 for a save without it) times it is added to the hands' weapon-key logits where the head has a state (the trainer,
the checks): one set of weapon-key scores, as the target's since 1.3b. Its own inputs: the part "wobs" at the end of u (the
columns of W_OBS: the weapon in his hand and whether he can fire, the enemy's weapon in view and since his last death, the hums
heard, the enemy in view and his last known place), read by a layer of their own, winp, added to inp's: tanh(inp(u before
wobs) + winp(wobs)). winp and wsc start at exactly zero: a network given the part answers exactly as it did.

The combat order (1.7, docs/runs/1.7/README.md and BUILD.md; the layout's "cmb", absent before; tools/order_init.py): a kind, then
a candidate by a pointer, then the way. At each keep reading (the frame after its tick) the head reads every candidate's numbers
(the simulator's order_feat: CMB_ROWS rows of CMB_F) and the situation's (ctx). The kind (CMB_KINDS: the target as chosen by the
hands and the head, cut off, spam, break off): ok_s(s) + ok_c(ctx), a kind with no valid candidate shut. The candidate: one scorer
for every candidate (AlphaStar's pointer), g(s, x) = op_v(tanh(op_s(s) + op_x(x))), softmax over the kind's valid candidates. The
same scorer on the 17 targets' rows and the three ways' rows: padd x those scores added to the head's target scores and to the
way's (S5: the hands' rows stay; the head's part). All held to the next keep reading. cmb_g (a buffer): the share of his readings
the order is asked at; padd (a buffer): the adds' share. Learnt in the head's own term with the target and the keep choice. At the
start ok_s, op_s and op_v are zero (the pointer's scores 0, the kind by its context's layer alone); tools/order_init.py fits ok_c,
op_x and op_v to the pros (BUILD.md part 9).
The fire push (1.7; the layout's "fire"): fsc(s) -> 2 scores held so, fadd (a buffer) x them added to the fire key's logits where the
head has a state; learnt by the hands' term on the head's state as a number (s detached). Both start at exactly zero effect.

Numpy only at the top level (the game server imports this file); torch inside the torch functions.

Copied for the teacher (qlbot2 teacher/); trimmed: every torch function, the layouts' making, the keep choice, the order, the instructions, the outlook, the slow halves, desc, np_clear and
np_due; in np_open the weapon, pointer and fire parts and the gate's own test (the add decides for both saves); in np_mix_in the no-mix
return; np_wv_params, np_wv, np_wadd, np_fadd, np_fight keep only their 'part absent' return; in mlp_of the Linear and absent forms; in
np_ctrl the 'none' return and the hands' columns (the readout reads the brain only); in np_feats the zero-filled and resized parts; in
np_tick the read-back's columns (no slowback part) and the plain inp form (the weapon part winp is in both)."""


if __package__:
    from .head2_np import *  # noqa: F401, F403
    from .head2_torch import *  # noqa: F401, F403
    from .head2_train import *  # noqa: F401, F403
else:
    from head2_np import *  # noqa: F401, F403
    from head2_torch import *  # noqa: F401, F403
    from head2_train import *  # noqa: F401, F403
