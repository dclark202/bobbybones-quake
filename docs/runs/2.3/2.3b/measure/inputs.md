# 2.3b, item 2: what the hands read of his own movement

Read 2026-11-24 from `sim/duel_env.py` (`observe()` lines 8877-9120, `_v14()` 11514-11521) and from the start's checkpoint
(`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`: its own `input_names`, 844 columns, list 22c, module `duel_env_ffa22c`)
loaded as the checks load it (`sim/test_suite.Policy`). Script: `inputs_check.py` in this folder. 2.3a's end has the same list.

**Answer: all three are there, and the hands' encoder reads every one of them.** The encoder reads the first 840 of 844 columns;
none of these is in the rule-fade group (4 columns, g 1) or the strategy group (29 columns, g 0).

| Asked | Input (group: name) | Column in the 22c list | Form | Encoder weight (norm; median column 1.51) |
|---|---|---|---|---|
| His own horizontal speed | his movement: his speed over the ground | 420 | hypot(vx, vy) / 400, clipped 0 to 3 | 3.81 (rank 151 of 840) |
| | self: velocity: forward, velocity: left | 0, 1 | velocity turned into his view's yaw, / 400, not clipped | 4.29 (102), 4.02 (123) |
| Direction of his velocity against his view yaw | his movement: the way he moves against his view: sin, cos | 421, 422 | sin and cos of (atan2(vy, vx) - yaw); both 0 under 50 u/s | 1.91 (386), 1.84 (394) |
| Ground contact | self: on the ground | 3 | the movement state's ground flag (state column 6), 0 or 1 | 5.02 (58) |
| Just landed | none by that name | | read from "on the ground" now with "velocity: up" (column 2, / 400, weight 7.55, rank 16) and the memory; "speed gained in the last 100 ms" (column 423: (speed now - speed 4 frames ago) / 100, clipped -1 to 1, weight 4.00) | |
| Also for hopping | own hands: jump / crouch held (257: 1 jump, -1 crouch); thumb (jump) free (262: 0 or 1) | | | 2.98 (278), 7.19 (22) |

**Scale, delay, noise.** All of these are taken from the true movement state of the current frame (`s = self.state`, `vel = s[:, 3:6]`,
`ground = s[:, 6]`, `yaw = self.yaw`): no delay, no noise (the perception delays and noise in `observe()` act on the enemy's
inputs only). Like every input they are then normalised by the network's running mean and variance, clipped to -10..10 and rounded to
half precision (`Policy.norm`, the trainer the same). Start means and spreads (raw units above): speed over the ground mean 0.81 sd 0.25;
velocity forward 0.47 / 0.54; on the ground 0.53 / 0.50; sin 0.02 / 0.58; cos 0.53 / 0.60.

**Not an input:** time since landing, a landing event, the height of the next floor under him in the air (the floor rays are
there but are not this). Under `LEGS=1` (on in 2.2e and 2.3a) the movement network ("his legs", `move_v17_look`) can take his
movement keys when his switch is on; that network reads its own inputs (`legs_prep`), not looked at here.
