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
| A check under 40% (rule 18) | `summary.win_rate` | under 0.40 | 52.0% (104-96) |
| A crash | the watcher's own events TRAINER_GONE and TRACEBACK (`trainer.log`) | any | none |
| The rail paid as much as the rockets, from update 100 on | `ex303.pay.rail` against `ex303.pay.rocket`, at updates 100, 120 ... 240 | rail the larger | 0.01 against 0.88, 0.02 against 0.72 |
| The aim lesson credits more than real rockets deal at the same range | `ex303.aim.credited_over_real` | over 1.5 | 0.27, 0.32 |
| The aim lesson's push on his memory capped on most minibatches | `d30g.mem.aim.capped_share` | over 0.5 | 0, 0 |
| The fire-now-or-wait lesson's push capped on most minibatches | `d30g.click.mem.capped_share` | over 0.5 | 0, 0 |
| The wait lesson starved | `ex303.wait.rows` | under 500 (the build's) | 3,475, 2,884 |
| Most wait rows end with no rocket | `ex303.wait.none_came` | over 0.5 | 0.09, 0.04 |
| Waiting worth more on nearly all rows, or on nearly none | `ex303.wait.wait_better` | over 0.9, under 0.05 (the build's) | 0.44, 0.49 |
| His trigger certain on ready frames near the enemy | `ex303.wait.p_fire` | over 0.9 (the build's) | 0.22, 0.22 |
| He stops firing in view | `ex303.reload_used.in_view` | under 0.5 | 0.88, 0.92 |
| The chooser at its bound on most frames | `ex303.chooser.at_bound` | over 0.5 | 0, 0 |
| kl | `kl` | over 0.08 (ex_3.0_2's) | 0.0007, 0.0056 |
| The aim's shared layers far from their start | `d30g.aim_pull.rel` | over 2.5 (ex_3.0_2's) | 0.04, 0.07 |
| The enemy as his target in contact | `d30g.en_contact` | under 0.04 (ex_3.0_2's) | 0.080, 0.137 |

The hidden lessons and the splash spot have no alarm: their marks are `wrong_if` lines, for no run has shown their usual size. The trends and compounds are `tools.toml`'s `wrong_if` lines, read by the session at each check.

## Known before the start

From the pre-start on the final code, 12-20 (`pre_start/20261220_0317`, W-245). The one before it (`20261220_0120`) differs in one line of the wait lesson, and the
two updates' play is the same; `20261219_1334` was played on the old maps and inputs: not to be compared.

- **All of it passed:** every replay of `tools.toml`, the start script's dry run, two updates at full size, the save after them against 3.0d's end 104-96 (52.0%, frag
  share 52.1%; maps from 8-12 to 13-7). `20261220_0120`'s save: 114-86 (57.0%, 53.1%). Two checks of nearly the same player: 5 points apart is what 200 games scatter by. His
  frags there 89% lightning gun, 7% rockets, as 3.0d's end's.
- Both rollouts are the start's own play (a rollout plays one update behind the learning): the numbers below are 3.0d's end's habits with rockets, not yet anything learnt.
- **The wait lesson, in view:** 3,475 and 2,884 rows taught; he fired on 1,179 and 915 other frames. Firing now worth 0.360 and 0.398, waiting 0.433 and 0.499; waiting worth
  more on 44 and 49%. No rocket followed on 9 and 4%. A whole reload waited costs 0.22 and 0.19. His chance to fire there 0.22; over 0.99 on 13 and 12%.
- **The wait lesson, hidden:** 2,614 and 2,798 rows; firing worth more on 12 and 24%, waiting on 45 and 43%, the rest equal; no rocket followed on 52 and 55%; firing now would
  deal nothing on 83 and 79%. A reload's wait costs 0 and 0.046. (Before W-245's last fix waiting was charged where no rocket followed too: firing worth more on 60% in update 2.)
- The rows "cut" (`ex303.hidden.wait.cut` 1,665 and 936) are mostly the rollout's last 24 frames, not yet judged and so not yet sifted by "would hurt him or near the spot": a
  count, not a fault; none is taught.
- The judged rocket on the frames he did fire against what that very rocket dealt: worth 0.572 against 0.577, 0.609 against 0.609; hidden the same to the digit.
- The aim lesson's rocket rows: in view 15,454 and 11,362 (14.3 and 10.5 a minibatch), hidden 2,299 and 2,598 (2.1 and 2.4). It credits the cell he played on ready frames
  without a rocket 0.27 and 0.32 of what his real rockets deal at the same ranges.
- The start as a rocket player: 2.8 and 2.2 rockets a minute, 22.1 and 22.2 damage a rocket, 44 and 43% of them hit; from ready to the shot a median of 0.025 and 0.05 s, half at
  once; 0.08 and 0.13 self-kills in ten minutes. At a hidden enemy 110 and 99 rockets in the rollout, 2.5 and 8.2 damage each.
- The splash spot against his own line: in view the spot worth 0.65 and 0.64, his line 0.36 and 0.38, 8.9 and 9.0 degrees apart; hidden 0.33 and 0.37 against 0.05 and 0.07.
- What he pays and is paid: rockets 0.88 and 0.72, the rail 0.01 and 0.02. The chooser's gap 0 and 0.001, the summed gap 8.9 and 8.6 (the older scores). The size of the
  weights on the new columns 0.079 and 0.473, of them the splash spot's 0.043 and 0.332.
- `d30g.alarms` "en_contact" at update 1 (0.080), off at update 2 (0.137), as ex_3.0_2's.
- **Speed:** the rollouts 581 and 679 s (654 and 686 in `20261220_0120`; ex_3.0_2's first two 442 and 504), the learning 406 and 275 s beside them. An update is its rollout's
  length. The longer step (256 to 340 s of a worker's rollout against 187 to 232 in `20261219_1334`) has no one cause: the places of the enemy worked out right are read by many inputs.
  The splash spot's search is 5% of a game step, about 2% of an update; both lessons of the rockets 18 and 19 s of a rollout. ex_3.0_2's rollouts grew from 446 to about 510 s
  over its run: 250 updates here are 47 hours at the second rollout's pace, up to about 54 if they grow as its did.
- **The graphics card:** 15,444 of 16,376 MiB at its peak (nvidia-smi, every 5 s, about 860 of it the desktop's); torch's own peak 12.60 GB allocated, 14.78 held. Not taken again with
  the aim rows of a player with rockets 70% in hand (`20261219_1334`: 160 MiB more).
- The host's memory full: 63.1 GB used, 65 GB of 126 GB of swap at its peak.
