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

## 2026-12-22 07:00 MORNING (tools/run/report.py)

**Morning report 2026-12-22 07:00: ex_3.0_3 at update 229 of 300.**

Every check against control_30d_end:

| update | record | win | his frag share | his frag share rail/rockets/lightning | the opponent's rail/rockets/lightning |
|---|---|---|---|---|---|
| 0 | 97-103 | 48.5% | 50.3% | 0.1%/8.6%/87.8% | 0.1%/6.9%/89.1% |
| 5 | 46-54 | 46.0% | 48.9% | 0.1%/8.9%/87.8% | 0.2%/6.6%/89.6% |
| 10 | 66-34 | 66.0% | 57.9% | 0.1%/7.6%/89.5% | 0.3%/8.9%/87.4% |
| 20 | 133-67 | 66.5% | 56.0% | 0.2%/10.0%/86.7% | 0.2%/9.0%/87.3% |
| 40 | 147-53 | 73.5% | 61.2% | 0.1%/13.1%/82.9% | 0.1%/9.3%/86.5% |
| 60 | 162-38 | 81.0% | 64.4% | 0.3%/14.9%/80.7% | 0.0%/10.1%/86.1% |
| 80 | 149-51 | 74.5% | 61.3% | 0.2%/20.9%/73.4% | 0.1%/8.6%/88.3% |
| 100 | 146-54 | 73.0% | 60.4% | 0.2%/27.7%/67.5% | 0.1%/7.5%/89.3% |
| 120 | 133-67 | 66.5% | 57.9% | 0.2%/43.7%/51.9% | 0.0%/7.5%/89.2% |
| 140 | 97-103 | 48.5% | 51.9% | 0.0%/80.8%/15.2% | 0.1%/7.1%/89.6% |
| 160 | 113-87 | 56.5% | 52.0% | 0.1%/89.5%/6.6% | 0.1%/7.1%/88.7% |
| 180 | 114-86 | 57.0% | 53.3% | 0.0%/94.2%/2.5% | 0.1%/5.6%/90.9% |
| 200 | 130-70 | 65.0% | 56.2% | 0.0%/95.8%/1.6% | 0.2%/6.6%/89.7% |
| 220 | 120-80 | 60.0% | 55.2% | 0.1%/96.8%/0.9% | 0.2%/7.9%/88.5% |

His numbers across the checks:

|  | update 0 | update 5 | update 10 | update 20 | update 40 | update 60 | update 80 | update 100 | update 120 | update 140 | update 160 | update 180 | update 200 | update 220 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| summary.win_rate | 0.485 | 0.46 | 0.66 | 0.665 | 0.735 | 0.81 | 0.745 | 0.73 | 0.665 | 0.485 | 0.565 | 0.57 | 0.65 | 0.6 |
| summary.frag_share | 0.5033 | 0.4887 | 0.5788 | 0.5598 | 0.6122 | 0.6443 | 0.6126 | 0.6037 | 0.579 | 0.5192 | 0.5202 | 0.5334 | 0.5625 | 0.552 |
| he.frag_share.rl | 0.0859 | 0.0895 | 0.0763 | 0.0997 | 0.1314 | 0.1493 | 0.2093 | 0.2774 | 0.4367 | 0.8084 | 0.8952 | 0.9425 | 0.9575 | 0.9682 |
| he.frag_share.rg | 0.0011 | 0.0015 | 7.00e-04 | 0.0024 | 0.0015 | 0.0032 | 0.0025 | 0.0019 | 0.0016 | 4.00e-04 | 7.00e-04 | 4.00e-04 | 3.00e-04 | 6.00e-04 |
| he.frag_share.lg | 0.8785 | 0.8778 | 0.8952 | 0.8667 | 0.8287 | 0.8071 | 0.7341 | 0.6755 | 0.5191 | 0.1524 | 0.0658 | 0.0246 | 0.0158 | 0.0092 |
| he.frag_share.pg | 0.0061 | 0.0053 | 0.004 | 0.0034 | 0.0034 | 0.002 | 0.0044 | 0.0038 | 0.0032 | 0.007 | 0.0073 | 0.0051 | 0.0064 | 0.0031 |
| he.fights.rl.in_hand | 0.1528 | 0.1641 | 0.1637 | 0.1988 | 0.2337 | 0.2477 | 0.2943 | 0.3667 | 0.453 | 0.6727 | 0.7008 | 0.7639 | 0.7792 | 0.8046 |
| he.fights.rg.in_hand | 0.0031 | 0.0035 | 0.0028 | 0.0031 | 0.0018 | 0.004 | 0.0055 | 0.005 | 0.002 | 0.0015 | 0.0025 | 0.0027 | 0.0022 | 0.0016 |
| he.fights.lg.in_hand | 0.707 | 0.7009 | 0.7252 | 0.685 | 0.6544 | 0.6445 | 0.5747 | 0.5094 | 0.4292 | 0.2053 | 0.1613 | 0.1017 | 0.0826 | 0.0543 |
| he.fights.rl.shots_a_minute | 2.15 | 2.27 | 2.24 | 2.6 | 3.36 | 3.26 | 4.1 | 5.3 | 7.39 | 10.65 | 11.32 | 12.06 | 12.57 | 13.34 |
| he.fights.rl.hit_rate | 0.4523 | 0.439 | 0.4434 | 0.4761 | 0.4798 | 0.5108 | 0.5188 | 0.5341 | 0.553 | 0.5884 | 0.6002 | 0.5727 | 0.5643 | 0.5642 |
| he.fights.damage_dealt_a_minute.under_500.rl | 41.51 | 43.94 | 43.66 | 52.76 | 71.06 | 78.17 | 96.9 | 133.6 | 197.7 | 304.6 | 348.9 | 356.6 | 385.7 | 413.9 |
| he.mega_share | 0.4836 | 0.4645 | 0.5006 | 0.4518 | 0.541 | 0.539 | 0.5539 | 0.5203 | 0.5392 | 0.455 | 0.483 | 0.4062 | 0.4927 | 0.5133 |
| he.red_share | 0.378 | 0.3613 | 0.4267 | 0.4288 | 0.486 | 0.4896 | 0.5342 | 0.5189 | 0.476 | 0.4101 | 0.3853 | 0.3954 | 0.4298 | 0.3981 |
| he.fights.fights_begun_share | 0.4931 | 0.5133 | 0.5338 | 0.5095 | 0.5083 | 0.5119 | 0.4743 | 0.4427 | 0.4075 | 0.3124 | 0.2935 | 0.2941 | 0.2957 | 0.292 |

The key numbers across the updates:

|  | update 1 | update 5 | update 10 | update 20 | update 40 | update 60 | update 80 | update 100 | update 120 | update 140 | update 160 | update 180 | update 200 | update 220 | update 229 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs_anchor_kill_share | 0.47 | 0.501 | 0.514 | 0.559 | 0.593 | 0.592 | 0.576 | 0.605 | 0.582 | 0.534 | 0.514 | 0.518 | 0.542 | 0.531 | 0.545 |
| d30rr.his.weapons.rl.in_hand | 0.1849 | 0.1401 | 0.1614 | 0.1945 | 0.2479 | 0.2614 | 0.3324 | 0.3346 | 0.4294 | 0.6458 | 0.6827 | 0.7532 | 0.7838 | 0.8023 | 0.8211 |
| d30rr.his.weapons.rg.in_hand | 0.0063 | 0.0033 | 0.0045 | 0.0027 | 0.0032 | 0.0029 | 0.0052 | 0.0046 | 0.0024 | 0.002 | 0.0041 | 0.0026 | 0.0025 | 0.0016 | 0.0018 |
| d30rr.his.weapons.lg.in_hand | 0.4188 | 0.7238 | 0.7006 | 0.6852 | 0.6294 | 0.6278 | 0.5316 | 0.5361 | 0.4534 | 0.2285 | 0.1775 | 0.1061 | 0.0772 | 0.0551 | 0.0446 |
| d30f.weapons.frag_share.rl | 0.1284 | 0.0701 | 0.1127 | 0.1006 | 0.1263 | 0.1529 | 0.228 | 0.2543 | 0.4116 | 0.7775 | 0.8782 | 0.9377 | 0.9457 | 0.9639 | 0.9655 |
| d30f.weapons.frag_share.rg | 0.0013 | 7.00e-04 | 0.0027 | 0.0013 | 0.0013 | 0.0012 | 0.0012 | 0.0018 | 0 | 0.0014 | 7.00e-04 | 7.00e-04 | 0.0013 | 6.00e-04 | 0 |
| ex303.shots.damage | 22.06 | 22.73 | 24.27 | 25.42 | 24.45 | 28.25 | 28.21 | 30.32 | 31.91 | 34.35 | 35.57 | 35.8 | 35.06 | 34.09 | 33.36 |
| ex303.wait.rows | 3475 | 2551 | 3405 | 4180 | 5421 | 6642 | 8980 | 9055 | 13042 | 22345 | 23441 | 26049 | 25754 | 25068 | 22124 |
| ex303.wait.wait_better | 0.4354 | 0.5002 | 0.4869 | 0.4421 | 0.4538 | 0.4797 | 0.4845 | 0.4911 | 0.5212 | 0.5422 | 0.5568 | 0.5728 | 0.5709 | 0.5985 | 0.5753 |
| ex303.wait.p_fire | 0.2184 | 0.2285 | 0.215 | 0.207 | 0.1894 | 0.1808 | 0.1785 | 0.1917 | 0.199 | 0.1791 | 0.1818 | 0.1854 | 0.1899 | 0.1965 | 0.2052 |

What the watch reported:

| time | event | update | what | then |
|---|---|---|---|---|
| 12-21 20:06 | STALL | 181 | no new update for 20 minutes while the trainer runs (the last: update 181 at 2026-12-21 19:46:25) | updates went on to 229; the next check update 180: 114-86 (57.0%) |

The card's "shown wrong by" lines:

|  | line | read at | the number | verdict |
|---|---|---|---|---|
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 0 | summary.win_rate 0.485 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 5 | summary.win_rate 0.46 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 10 | summary.win_rate 0.66 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 20 | summary.win_rate 0.665 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 40 | summary.win_rate 0.735 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 60 | summary.win_rate 0.81 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 80 | summary.win_rate 0.745 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 100 | summary.win_rate 0.73 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 120 | summary.win_rate 0.665 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 140 | summary.win_rate 0.485 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 160 | summary.win_rate 0.565 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 180 | summary.win_rate 0.57 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 200 | summary.win_rate 0.65 < 0.4 | not tripped |
| 1 | a check under 40% against 3.0d's end (rule 18: flagged at once; ex_3.0_2 went down to 17.5% at update 160 and came back) | update 220 | summary.win_rate 0.6 < 0.4 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 100 | ex303.pay.rail 0.0149 >= ex303.pay.rocket 2.185 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 120 | ex303.pay.rail 0.0066 >= ex303.pay.rocket 3.235 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 140 | ex303.pay.rail 0.0067 >= ex303.pay.rocket 5.337 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 160 | ex303.pay.rail 0.0067 >= ex303.pay.rocket 5.912 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 180 | ex303.pay.rail 8.00e-04 >= ex303.pay.rocket 6.357 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 200 | ex303.pay.rail 0.005 >= ex303.pay.rocket 6.621 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 220 | ex303.pay.rail 8.00e-04 >= ex303.pay.rocket 6.927 | not tripped |
| 2 | the card: 'Rail pay against rocket pay a minute: rockets over the rail from the first 100 updates on' | update 240 | - | not yet: update 240 not reached |
| 3 | the card: 'Flights judged: shown wrong if the damage the aim lesson credits is over 1.5 times what real rockets deal at the same range' (the start 0.35 and 0.39) | any update | updates 1 to 229, the last 0.2478 | not tripped |
| 4 | the card: 'The aim lesson's miss curve: shown wrong if the lesson's push on his memory capped on most minibatches' (the start 0) | any update | updates 1 to 229, the last 0.1194 | not tripped |
| 5 | the fire-now-or-wait lesson's push on his memory capped on over half the minibatches (kept from ex_3.0_2; the start 0) | any update | updates 1 to 229, the last 0 | not tripped |
| 6 | the card: 'Wait lesson: rows enough from the first updates' (under 500 an update, a level set by the build; the start 3,870 and 3,103) | any update | updates 1 to 229, the last 22124 | not tripped |
| 7 | the card: 'The wait's window, one reload: shown wrong if most rows end with no rocket fired' (the start 0.08 and 0.06) | any update | updates 1 to 229, the last 0.0386 | not tripped |
| 8 | the card: 'The wait's near zone, 15 degrees: shown wrong if waiting worth more on nearly all rows' (0.9, a level set by the build; the start 0.42 and 0.41) | any update | updates 1 to 229, the last 0.5753 | not tripped |
| 9 | the card: 'the share where waiting is worth more neither near 0 nor near 1' (0.05, a level set by the build; the start 0.42 and 0.41) | any update | updates 1 to 229, the last 0.5753 | not tripped |
| 10 | the card: 'The trigger's entropy weight: shown wrong if his chance to fire on ready frames near the enemy goes to 1' (0.9, a level set by the build; the start 0.21) | any update | updates 1 to 229, the last 0.2052 | not tripped |
| 11 | the card: 'The rocket time lost: shown wrong if rockets a minute in view under half of what the reload allows and damage a minute falls' (the first half; the start 0.87 and 0.91; read the damage beside it) | any update | updates 1 to 229, the last 0.9089 | not tripped |
| 12 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (the start 0) | any update | updates 1 to 229, the last 0 | not tripped |
| 13 | kl over 0.08 (ex_3.0_2 sat at 0.042 to 0.048 from update 10 with no harm, its mark raised to 0.08: W-222) | any update | updates 1 to 229, the last 0.05403 | not tripped |
| 14 | the aim's shared layers moved more than 2.5 times their start's size from the start (ex_3.0_2's mark, W-223: 2.0 at update 139) | any update | updates 1 to 229, the last 2.061 | not tripped |
| 15 | the enemy as his target in contact under 0.04 (ex_3.0_2's mark, W-222; the start 0.08 and 0.13) | any update | updates 1 to 229, the last 0.1918 | not tripped |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 0 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 5 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 10 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 20 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 40 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 60 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 80 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 100 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 120 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 140 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 160 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 180 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 200 | - | not machine-checked: plain words: no machine test |
| 16 | the card: 'Rockets' damage weight 1.5: shown wrong if rocket damage rises while his frag share falls (chip splash farmed)' (summary.seats.he.fights.damage_dealt_a_minute.under_500.rl beside summary.frag_share) | update 220 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 0 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 5 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 10 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 20 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 40 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 60 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 80 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 100 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 120 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 140 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 160 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 180 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 200 | - | not machine-checked: plain words: no machine test |
| 17 | the card: 'Rail's weight 1, the far-rail bonus 0: shown wrong if the rail takes over again' (summary.seats.he.fights.weapons.rg.in_hand, summary.seats.he.weapons.frag_share.rg; the first sign: d30g.weapons.rail_shots_a_minute_owning_rail and d30f.weapons.target_rail_of_readings rising, 40 to 60 updates ahead in ex_3.0_2) | update 220 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 0 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 5 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 10 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 20 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 40 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 60 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 80 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 100 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 120 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 140 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 160 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 180 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 200 | - | not machine-checked: plain words: no machine test |
| 18 | the card: 'Lightning's weight 0: shown wrong if he wins with it anyway' (summary.seats.he.weapons.frag_share.lg not falling from the start's 0.81 to 0.88 while summary.win_rate holds) | update 220 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 0 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 5 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 10 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 20 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 40 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 60 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 80 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 100 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 120 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 140 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 160 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 180 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 200 | - | not machine-checked: plain words: no machine test |
| 19 | the card: 'Plasma's weight 1: shown wrong if plasma takes the rockets' place' (summary.seats.he.weapons.frag_share.pg, d30f.weapons.in_hand.{pg,sg}) | update 220 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 0 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 5 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 10 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 20 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 40 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 60 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 80 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 100 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 120 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 140 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 160 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 180 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 200 | - | not machine-checked: plain words: no machine test |
| 20 | the card: 'Flights judged up to 0.6 s: shown wrong if ... direct hits' share rises as the hit rate falls' (ex303.ground.direct_share beside ex303.shots.hit_rate) | update 220 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 0 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 5 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 10 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 20 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 40 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 60 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 80 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 100 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 120 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 140 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 160 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 180 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 200 | - | not machine-checked: plain words: no machine test |
| 21 | the card: 'The aim lesson's start, 0.10 s before the rocket is ready: shown wrong if his aim error at the ready moment does not fall' (d30f.aim_err_before_ready.rl; the start 25 degrees) | update 220 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 0 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 5 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 10 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 20 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 40 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 60 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 80 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 100 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 120 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 140 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 160 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 180 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 200 | - | not machine-checked: plain words: no machine test |
| 22 | the card: 'The trigger's entropy weight: shown wrong if ... he fires at random moments and damage a rocket falls' (ex303.ready_to_shot.spread rising while ex303.shots.damage falls) | update 220 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 0 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 5 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 10 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 20 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 40 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 60 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 80 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 100 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 120 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 140 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 160 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 180 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 200 | - | not machine-checked: plain words: no machine test |
| 23 | the card: 'The rocket time lost: shown wrong if he stops firing with the enemy in view (rockets a minute in view under half of what the reload allows) and damage a minute falls' (ex303.reload_used.in_view beside d30rr.his.damage_dealt_a_minute.under_500.rl) | update 220 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 0 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 5 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 10 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 20 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 40 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 60 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 80 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 100 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 120 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 140 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 160 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 180 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 200 | - | not machine-checked: plain words: no machine test |
| 24 | the card: 'The chooser's bound: shown wrong if the gap sits at the bound on most frames and he cannot settle on rockets' (ex303.chooser.at_bound beside d30rr.his.weapons.rl.in_hand) | update 220 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 0 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 5 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 10 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 20 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 40 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 60 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 80 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 100 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 120 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 140 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 160 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 180 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 200 | - | not machine-checked: plain words: no machine test |
| 25 | the card: 'What the enemy may do next (S1 to S5): shown wrong if the splash spot deals no more than the floor point on real games' (ex303.spot.view.shot_over_worth and took rising while ex303.shots.damage does not) | update 220 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 0 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 5 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 10 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 20 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 40 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 60 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 80 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 100 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 120 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 140 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 160 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 180 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 200 | - | not machine-checked: plain words: no machine test |
| 26 | the card: 'How old a belief may be, 2.5 s: shown wrong if S3 for a hidden enemy is far from what rockets there really deal' (ex303.spot.hidden.worth beside ex303.hidden.damage / 100) | update 220 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 0 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 5 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 10 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 20 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 40 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 60 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 80 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 100 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 120 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 140 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 160 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 180 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 200 | - | not machine-checked: plain words: no machine test |
| 27 | the card: 'The hidden lessons' range, 500 units: shown wrong if too few rows' (ex303.hidden.{aim_rows,wait.rows}) | update 220 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 0 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 5 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 10 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 20 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 40 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 60 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 80 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 100 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 120 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 140 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 160 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 180 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 200 | - | not machine-checked: plain words: no machine test |
| 28 | the card: 'Length, 250 updates: shown wrong if still rising at 250' (summary.win_rate, summary.seats.he.weapons.frag_share.rl over the last checks) | update 220 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 0 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 5 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 10 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 20 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 40 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 60 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 80 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 100 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 120 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 140 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 160 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 180 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 200 | - | not machine-checked: plain words: no machine test |
| 29 | the card: 'His own splash damage a minute; his self-kills a game: do not rise faster than his rockets' (ex303.shots.{own_splash_a_minute,self_kills_ten_minutes} beside d30rr.his.weapons.rl.shots_a_minute; the start 5.7 and 0.14 at 2.7 rockets a minute) | update 220 | - | not machine-checked: plain words: no machine test |

What to look at first:
- no alarm tripped; the largest movers:
  - summary.seats.he.weapons.frag_share.rl 0.0859 to 0.9682 (between the checks at updates 0 and 220)
  - summary.seats.he.fights.damage_dealt_a_minute.under_500.rl 41.51 to 413.9 (between the checks at updates 0 and 220)
  - summary.seats.he.fights.weapons.rl.shots_a_minute 2.15 to 13.34 (between the checks at updates 0 and 220)

Now: update 229 of 300; the trainer alive (python pid 677801, running since 2026-12-21 20:25); the next check at update 240 (checks/u485).
