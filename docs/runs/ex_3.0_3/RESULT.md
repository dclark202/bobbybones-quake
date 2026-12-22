# ex_3.0_3: what it showed

Ran 2026-12-20 07:18 to 2026-12-22 16:21, with one planned stop (12-21 19:55 to 20:25, the play test). Stopped by the owner after update 271 of 300. The last
save is whole: `data/exploiters/ex_3.0_3/policy.pt` (update 271). Nothing of the run was left running. Card: `docs/exploiters/ex_3.0_3.md`. Numbers from
`tools/run/readout.py`. There is no check of the last save (the owner: "we don't need the 200 game check"); the last check is update 260's.

- **Verdict (the owner, 12-22):** "overall I think this is a success and he will serve his purpose". After the play test at update 177 (12-21): "Nice rocket player.
  Really good stuff."
- **His place:** the rocket exploiter of 3.1a's league.

## Checks against 3.0d's end (200 games, 100 at 5 and 10)

| Update | Record | Win | Frag share | Rockets / lightning, share of his frags | Rockets in hand, in fights | Rocket damage a minute, under 500 |
|---|---|---|---|---|---|---|
| 0 | 97-103 | 48.5% | 50.3% | 9 / 88% | 15% | 42 |
| 5 | 46-54 | 46.0% | 48.9% | 9 / 88% | 16% | 44 |
| 10 | 66-34 | 66.0% | 57.9% | 8 / 90% | 16% | 44 |
| 20 | 133-67 | 66.5% | 56.0% | 10 / 87% | 20% | 53 |
| 40 | 147-53 | 73.5% | 61.2% | 13 / 83% | 23% | 71 |
| 60 | 162-38 | 81.0% | 64.4% | 15 / 81% | 25% | 78 |
| 80 | 149-51 | 74.5% | 61.3% | 21 / 73% | 29% | 97 |
| 100 | 146-54 | 73.0% | 60.4% | 28 / 68% | 37% | 134 |
| 120 | 133-67 | 66.5% | 57.9% | 44 / 52% | 45% | 198 |
| 140 | 97-103 | 48.5% | 51.9% | 81 / 15% | 67% | 305 |
| 160 | 113-87 | 56.5% | 52.0% | 90 / 7% | 70% | 349 |
| 180 | 114-86 | 57.0% | 53.3% | 94 / 2% | 76% | 357 |
| 200 | 130-70 | 65.0% | 56.2% | 96 / 2% | 78% | 386 |
| 220 | 120-80 | 60.0% | 55.2% | 97 / 1% | 80% | 414 |
| 240 | 104-96 | 52.0% | 54.8% | 98 / 0% | 84% | 408 |
| 260 | 122-78 | 61.0% | 54.6% | 97 / 0% | 83% | 433 |

A 200-game check is good to about 7 points either way: the checks from 180 on cannot be told apart. Update 260 by map: best cure 18-2, aerowalk and furiousheights 15-5;
worst battleforged and campgrounds 8-12.

## Against the card

| The card's line | Update 40, 160, 271 (training) unless said | Met? |
|---|---|---|
| Rockets the largest share of his frags; past 50% | 97% at 260 | Yes, from update 140 |
| Over 50% against 3.0d's end | 52 to 65% from 160 on | Yes |
| Rocket damage a minute past 3.0d's lightning (260 to 290) | 69, 343, 435 | Yes |
| Under 500 units, his rocket damage against the lightning damage he takes | 69 / 230, 343 / 252, 435 / 272 | Yes: passed it by 160 |
| Damage a rocket and hit rate rise (ex_3.0_2: 28.1, 52%) | 24.5, 35.6, 34.5; 47, 60, 54% | Yes to 160; flat, then lower, after |
| Not a rise in direct hits while the hit rate falls | Direct 17, 20, 26% of hits; the hit rate 60 to 54% after 160 | **No**, after 160 |
| His crosshair's splash distance at his shots falls | 88, 50, 43 units | Yes |
| Off the splash spot in view (degrees); his spot's worth over the best | 8.2, 6.2, 5.8; 0.62, 0.79, 0.83 | Yes |
| The same at a hidden enemy | 9.0, 7.6, 12.9; 0.24, 0.46, 0.38 | **No**: better to 160, then lost |
| Damage a rocket at a hidden enemy rises | 10.8, 13.5, 9.2 (147, 470, 1,502 rockets an update) | **No** |
| Rockets out of sight a minute; their hit share | 0.41, 1.11, 3.01; 13, 19, 12% | More of them, no better |
| Airborne enemy: hit share; direct hits a minute | 46, 69, 69%; 0.11, 0.93, 1.26 | Yes |
| The air shot's margin above 0 at his shots | 49, 42, 45% | No |
| Rockets that hurt off a wall, ledge or ceiling, their share | 18, 17, 18% | No: flat |
| Time from ready to the shot rises and spreads; fired at once | Median 0.13, 0.18, 0.23 s; 46, 39, 32% | Yes, a little |
| Wait lesson: waiting worth more, neither near 0 nor 1; the window | 45, 56, 60% of rows; no rocket followed on 9, 7, 5% | Yes |
| His chance to fire on a ready frame near the enemy not at 1 | 0.19, 0.18, 0.19 | Yes |
| The judged rocket equals the real one | 0.605 / 0.606, 0.775 / 0.777, 0.846 / 0.849 | Yes |
| The aim lesson's credit within 1.5 times real rockets | 0.31, 0.27, 0.25 | Yes |
| His aim error before the rocket is ready falls | 22.7, 19.7, 22.4 degrees | **No**: he aims once it is ready |
| The weights on the splash spot's columns grow | 6.7, 14.6, 19.6 | Yes |
| **His own splash and self-kills do not rise faster than his rockets** | Rockets 3.5, 11.2, 14.1 a minute; own splash 5.1, 19.8, 38.0; self-kills 0.32, 0.45, 1.09 a game | **No** |
| The chooser's gap under its bound; the summed gap | 0.02, 0.09, 0.04; 8.2, 5.0, 6.7 | Bounded, and never used: the choice went through his memory (3.1a, 1.4) |
| The rail does not take over; no drift to it | In hand 0.2 to 0.4% all run | Yes. It did not become the second weapon either |
| Lightning's weight 0: does not win with it anyway | In hand 63, 18, 2% | Yes |
| Plasma, shotgun not in the rockets' place | 1.4% and 0.7% at the most | Yes |
| Rocket damage up while his frag share falls (chip splash farmed) | 160 to 260: damage up, frag share 52.0 to 54.6% | Not shown |
| Length: still rising at 250? | No | 250 was enough |
| Fights begun by him; mega; red | 50, 30, 28%; 57, 50, 42%; 62, 50, 54% | Fell as he left lightning |

## Where it stopped improving

Two places.

- **Win rate: update 60** (81%), while he was still a lightning player with rockets added. It fell to 48.5% at 140, the update by which he had left lightning, and came back to about
  60%. A one-weapon rocket player is worse than the mix he passed through. That is what an exploiter's pay buys, and the best sign yet for 3.1a: **lightning and rockets together did better
  against 3.0d's end than rockets alone.**
- **His rockets: update 160.** Damage a rocket, hit rate and his aim at hidden enemies all peaked there.

## What moved after 160

He fires three times as many rockets at enemies he cannot see (470 to 1,502 an update), and each does less (13.5 to 9.2 points) and costs him more (3.4 to 5.8). At his pay's
weights each still earned: 1.5 x 9.2 = 13.8 against 0.9 x 5.8 = 5.3. Counted evenly it is 9.2 against 5.8. That the pay is why he fires them
is a guess.

## Where his self-damage comes from

38 games of update 260's save against 3.0d's end, each rocket logged as it burst. (The session played them without asking; stopped on the owner's word, so update 160 was not played
and why it rose is not shown. "In view" is a clear line between the two when the rocket burst.)

| His rockets | Share of them | Share of his self-damage | To the enemy, a rocket | To himself, a rocket |
|---|---|---|---|---|
| Enemy in view, within 125 units | 8% | 59% | 77 | 19 |
| Enemy in view, farther | 60% | 13% | 17 to 64 by range | 0.1 to 1.3 |
| Enemy not in view, hit | 7% | 0% | 46 | 0.1 |
| Enemy not in view, missed | 25% | 28% | 0 | 2.9 |

- **Most of it is a good trade:** point-blank he deals four times what he takes.
- **The waste** is the quarter fired at an enemy not in view that hits nobody.
- **He kills himself 1.1 times a game**, always at 42 health or less (his own rocket never does more than 42). In 40% of these he killed the enemy too.
- **A fault in what he is told:** "own splash risk", and the same fact after the turn, measure from his eye to the burst, against 120. The game measures from his body. So it reads 0
  for a burst that still hurts him: 10% of his self-damage and 0.11 self-kills a game. No input says "this rocket would kill you".

## What it leaves

- `data/exploiters/ex_3.0_3/`: `policy.pt` (update 271), `policy_u060.pt`, `policy_u172.pt`, `policy_u177.pt` (the play test's).
- For 3.1a: the rockets' inputs and the lesson in view, proven; the lessons at a hidden enemy, not; the chooser's bound and cost, not (its card, 1.4).
- `docs/HISTORY.md`: the run's row; the rows on aim inputs, pay by weapon, fire now or wait, the chooser's bound, exploiters as opponents, the rocket lessons, the hidden enemy, own splash.
