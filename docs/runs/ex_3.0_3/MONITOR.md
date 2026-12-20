# ex_3.0_3: what the monitoring session reads

For the session that says `monitor ex_3.0_3` (the skill `.claude/skills/monitor-run`). The run's numbers come only from
`python tools/run/readout.py --run ex_3.0_3 ...` (the run folder `data/runs/duel_gru_ex_3_0_3`, from `run.toml`); the alarms are
`tools.toml`'s `[[monitor.alarm]]` lines and its `wrong_if` lines, read by `tools/run/watch.py` and `tools/run/report.py`. Which path answers
which line of the card: the card's own section "What the monitoring session reads" (`docs/exploiters/ex_3.0_3.md`). This page says what the
run is, which alarms read which line, and what is known before the start. It never decides anything: a flag is the owner's to judge.

## The run in one paragraph

3.0d's end in ex_3.0_2's shape, its rockets' row widened by 18 columns and its triggers by four facts after the turn (all read at zero: at
update 0 he plays 3.0d's end but for the inputs that say where the enemy is now or will be, which are made right for him, `PREDICTS_ENEMY_RIGHT` and `SEES_ENEMY_RIGHT`, W-238, W-244;
3.0d's end keeps its own), the weapon chooser bounded, trains 250 updates (or until its stop time) against 3.0d's end, frozen, in every
match: he is always the even seat. His pay: a rocket's damage weighs 1.5, the rail's 1, the lightning gun's 0 (its pickup pays nothing and
the win judge counts it never his), no far-rail bonus. The rockets have two lessons of their own, both worked out by flying a rocket he did not
fire on the recorded game (the enemy within 500 units, at most 0.6 s): where to aim, and whether to fire now or wait for the next real rocket. Both judge an enemy he has no clear line to as well (believed under 2.5 s ago), apart from those in view.
The rail's lessons are out. An entropy bonus keeps his trigger from becoming certain on frames his rocket is ready. Checks against 3.0d's
end: 200 games at update 0 (the start, before any learning) and every 20; 100 at 5 and 10.

## Reading the two lessons

- The aim lesson's rows (`ex303.aim.rows`) are frames with the rockets in hand, from 0.10 s before the rocket is ready, a clear line, the
  enemy within 500 units when the rocket leaves. They grow with his rocket time.
- The wait lesson's rows (`ex303.wait.rows`) are the frames his rocket could fire and he did not, by the card's rules of where, that the learner
  uses: `ex303.wait.not_fired` less `ex303.wait.cut` (the window still open at the rollout's end: not taught). `ex303.wait.fired` are the frames of
  the same kind he fired on. Its readouts `worth_now` and `worth_wait` are in his pay's units: a direct rocket on the enemy is 1.5, and the rocket time
  lost (`ex303.wait.time_lost`) is already taken off `worth_wait`.
- `ex303.ready_to_shot` counts only rockets fired with a clear line to the enemy; "at once" is within 0.05 s of the rocket being ready.
- `ex303.spot`: the splash spot he read against the line his rocket left on: `off` in degrees, `worth` what the spot was worth (points / 100), `shot` what his own line was by the
  same average, `took` the share of shots within 10 degrees. At the start he does not read the spot (its weights are zero).
- `ex303.hidden` is the two lessons and his real rockets with no clear line to an enemy believed under 2.5 s ago and within 500 units. `wait.fire_better` and
  `wait.wait_better` do not add to 1: on many hidden frames neither rocket does anything. `wait.wasted` are the rows where a rocket now would deal nothing: firing must be worth less
  than waiting there. On test play (random triggers, four maps) the hidden wait rows were 450 beside some 1,300 in view, firing now worth more on 26%, waiting on 40%, the wasted
  rows -0.107 for firing and 0.003 for waiting. In the two small updates of the build (W-244) no rocket followed on 71 and 79% of the hidden wait rows: he seldom fires at
  hidden enemies yet, so there waiting is worth 0 on most rows.
- `ex303.hidden.wait.time_lost.a_reload` is 0 while his rockets at hidden enemies are worth less than nothing (never charged below 0).
- `ex303.surface`: rockets that hurt him by splash, a minute, by what they burst on; `ledge` is a floor more than 24 units above or below his feet.
- `ex303.reload_used` can pass 1: a rocket fired just after he comes into view was reloaded before it.

## The alarms (tools.toml)

The levels the card gives only in words ("most", "nearly all", "goes to 1", "rows enough") are set by the build and marked so.

| Alarm | Path | Level | In the pre-start's two updates |
|---|---|---|---|
| A check under 40% (rule 18) | `summary.win_rate` | under 0.40 | 54.0% (108-92) |
| A crash | the watcher's own events TRAINER_GONE and TRACEBACK (`trainer.log`) | any | none |
| The rail paid as much as the rockets, from update 100 on | `ex303.pay.rail` against `ex303.pay.rocket`, at updates 100, 120 ... 240 | rail the larger | 0.02 against 0.88, 0.69 |
| The aim lesson credits more than real rockets deal at the same range | `ex303.aim.credited_over_real` | over 1.5 | 0.35, 0.39 |
| The aim lesson's push on his memory capped on most minibatches | `d30g.mem.aim.capped_share` | over 0.5 | 0, 0 |
| The fire-now-or-wait lesson's push capped on most minibatches | `d30g.click.mem.capped_share` | over 0.5 | 0, 0 |
| The wait lesson starved | `ex303.wait.rows` | under 500 (the build's) | 3,870, 3,103 |
| Most wait rows end with no rocket | `ex303.wait.none_came` | over 0.5 | 0.08, 0.06 |
| Waiting worth more on nearly all rows, or on nearly none | `ex303.wait.wait_better` | over 0.9, under 0.05 (the build's) | 0.42, 0.41 |
| His trigger certain on ready frames near the enemy | `ex303.wait.p_fire` | over 0.9 (the build's) | 0.21, 0.21 |
| He stops firing in view | `ex303.reload_used.in_view` | under 0.5 | 0.87, 0.91 |
| The chooser at its bound on most frames | `ex303.chooser.at_bound` | over 0.5 | 0, 0 |
| kl | `kl` | over 0.08 (ex_3.0_2's) | 0.0007, 0.0061 |
| The aim's shared layers far from their start | `d30g.aim_pull.rel` | over 2.5 (ex_3.0_2's) | 0.04, 0.07 |
| The enemy as his target in contact | `d30g.en_contact` | under 0.04 (ex_3.0_2's) | 0.080, 0.126 |

The hidden lessons and the splash spot have no alarm: their marks are `wrong_if` lines, for no run has shown their usual size. The trends and compounds are `tools.toml`'s `wrong_if` lines, read by the session at each check.

## Known before the start

From the build's tests and the pre-start of 12-19 (`pre_start/20261219_1334`, W-227). **That pre-start was played on the old maps (W-234 put the jump pads and the measured
teleporters into the movement network's ways), with the old inputs about the enemy (W-235, W-238, W-244) and without the splash spot and the hidden lessons (W-244): every number
below, speed and memory among them, is to be taken again from the next pre-start.**

- The pre-start: every test of `tools.toml` passed (16: the start plays 3.0d's end to the bit, 2,000 frames on two maps; off = identical on
  bloodrun and toxicity, 2,000 frames each; ex_3.0_2's end plays as in the tree before; the judged rocket, 531 real rockets with the same
  burst, damage and own splash; the columns; the network's parts; the wait lesson's rows; the pay; the run file; the kept parts' own tests);
  the start script's dry run passed; two updates at full size; the save after them against 3.0d's end 108-92 (54.0%, frag share 51.4%; maps
  from 8-12 to 14-6). His frags there 89% lightning gun, 7% rockets, 0.1% rail, as 3.0d's end's.
- Both rollouts are the start's own play (a rollout plays one update behind the learning), and ex_3.0_2's first two to the judged frame: the
  numbers below are 3.0d's end's habits with rockets, not yet anything learnt.
- **The wait lesson has rows from the first update**: 3,870 and 3,103 taught (of 4,398 and 3,388 frames his rocket could fire near the
  enemy and he did not; he fired on 1,227 and 918 others; 528 and 285 were left out because their window was still open at the rollout's end).
  Firing now is worth 0.400 and 0.427 on average, waiting 0.408 and 0.452 with the rocket time lost taken off; waiting is worth more on
  42% and 41% of them. No rocket followed on 8% and 6%. A whole reload waited costs 0.22 and 0.18.
- His chance to fire on those frames is 0.21 in the mean, and over 0.99 on 11% of them.
- The judged rocket on the frames he did fire against what that very rocket dealt: worth 0.563 against 0.565 and 0.579 against 0.584.
- The aim lesson's rocket rows: 16,615 and 11,405 (15.4 and 10.6 a minibatch). It credits the cell he played on ready frames without a rocket
  0.35 and 0.39 of what his real rockets deal at the same ranges: he fires when it is good.
- The start as a rocket player: in hand 18.5% then 15.7%, 2.7 and 2.2 rockets a minute, 22.2 and 21.5 damage a rocket, 43% and 41% of
  them hit; from ready to the shot a median of 0.05 s, 48% at once, a quarter over 1.2 s; his aim error the frame before ready 25 degrees;
  0.14 and 0.18 self-kills in ten minutes.
- The new columns' known frames and clipped shares (`ex303.cols`): the splash distance at the crosshair at its limit (240 units or more) on
  37% of known frames, how long the rocket has been ready at its limit (0.8 s or more) on 52% (the rocket in hand out of a fight), the air
  shot's margin 13%, every other under 5%. No aim-error column is stuck, as ex_3.0_2's fine ones were.
- The chooser's gap 0, then 0.004; the summed gap 8.8 and 8.6, all of it the older weapon-key scores: the bound does not touch it.
- The size of the weights on the new columns after two updates: `ex303.new_cols.all` 0.064 then 0.344, most of it the every-frame part's.
- `d30g.alarms` "en_contact" at update 1 (0.080), off at update 2 (0.126), as ex_3.0_2's.
- Speed: the two rollouts 494 and 527 s (ex_3.0_2's, the same play: 443 and 504), the learning 379 and 257 s beside them (355 and 251): an
  update is its rollout's length, so 5 to 11% longer. The rocket lessons' own share: 8.0 and 7.2 s of a worker's time in a rollout
  (`ex303.secs`), 1.5%; at rockets 70% in hand about 30 s, 5 to 6%. The rest is the new columns and the facts after the turn.
- The graphics card: 15,498 of 16,376 MiB at its peak (nvidia-smi, every 5 s; 1,421 of it the desktop's programs), torch's own peak 12.56 GB
  allocated, 14.43 held (ex_3.0_2's pre-start 12.45 and 14.16; its run up to 15.06 held). With the aim lesson's rocket
  rows made 200,000 an update (repeated; rockets 70% in hand would give 51,000 to 63,000 at these updates' rate), two updates at full size:
  15,658 MiB, 12.84 GB allocated, 14.58 held.
- The host's memory full (62.2 GB used, 32 GB of swap at its peak), as ex_3.0_2's.
