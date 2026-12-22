# History: what was tried, what happened, what it taught

**Read this before proposing anything.** A card names the entry of every idea it uses; an idea marked *dropped* comes back only with what is
different this time. The skill `design-run` reads this page, `review-run` writes it, `sync` keeps it whole (`tools/sync/drift.py` checks it).

- **In use**: in the network or the trainer now. **Open**: decided or proposed, no run has shown it. **Dropped**: tried and taken out.
- Evidence is a run and its check against the control. "Not split" means several changes ran together and nobody measured which one did it.
- The full story is in the run's card and result, and in the `WORKLOG.csv` row named. This page holds the conclusion only.
- Names: what was called 3.0x is now 3.1a, and the meld, called 3.1, is 4.0 (2026-12-20, W-253).

## The runs

Main: its end can become the next start. Side: it answers one question against a frozen opponent and is never promoted by itself.

| Run | Kind | Dates | Asked | Against the control, 200 games | Verdict |
|---|---|---|---|---|---|
| 3.0a | main | to 12-05 | Does 2.2e's network adapt to the new game? | 176-24 (2.2e) | Adapted; the aim far too jittery (owner) |
| 3.0b | main | 12-05 to 12-06 | Does he learn with a hand that cannot shake the view? | 192-8 at update 100 (2.2e); end check not finished | His lightning fell from 180 to 38 shots a minute; the hand replaced |
| 3.0c | main | 12-06 to 12-07 | Does the old network learn under `aim_1.0`? | 177-23 (2.2e) | Yes: lightning hits 33% to 42%. Collects items, seldom chooses to fight |
| 3.0d | main | 12-08 to 12-09 | Will he choose to fight, and aim with body and mouse together? | 172-28 (3.0c); 175-25 in 3.0c's game | Success (owner). **The best main line and the control since.** Lightning almost only |
| 3.0e | main | 12-11 to 12-12 | Take lightning away for a while, then bring it back: do the other weapons stick? | 58-142 (3.0d) | Failed: rockets rose, then fell back when lightning returned; rail never came |
| 3.0f | main | 12-13 | Do lessons from replays of choices not made move him off lightning? | 13-187 at update 20 (3.0d) | Failed; stopped by the owner at update 38 |
| 3.0g test | main | 12-13 to 12-14 | Do copies of the game, played on, teach the other weapons? | 170-30 at 20, 109-91 at 40 (3.0d) | Rose, then fell |
| 3.0g | main | 12-15 | The same, second build | 179-21 at 20, 167-33 at 40, 19-181 at the end (3.0d) | Failed: collapsed after 40; more lightning, not less |
| 3.0g-nc | main | never run | 3.0g without the copies | - | The base the side runs were built on |
| 3.0h | main | never run | The weapons run before the meld | - | A draft; became 3.1a |
| ex_3.0_1 (run 3.0d-rr) | side | 12-16 | Can a player banned from lightning beat 3.0d? | 15-185 (3.0d) | No. Not evidence about rockets (owner, 12-19); not in 3.1a's league (owner, 12-20) |
| ex_3.0_2 | side | 12-17 to 12-18 | Rail and rockets with their own aim inputs, lightning unpaid | 92-108 at 100, 35-165 at 160, 117-83 at 260 (3.0d) | A rail player: 94% of his frags. The owner: "the rail lessons definitely worked". Kept; on the server as `rg` |
| ex_3.0_3 | side | 12-20 to 12-22 | The pay moved from the rail to the rockets, rockets with their own lessons | 162-38 at 60, 97-103 at 140, 130-70 at 200, 122-78 at 260 (3.0d) | A rocket player: 97% of his frags. The owner: "a success and he will serve his purpose". 3.1a's rocket exploiter. Flat from 180; stopped at 271 |
| 3.1a | main | not started | The exploiters in his league, every fix since 3.0d, three weapons in use | - | The card is a draft |

## Ideas

### Weapons: getting him off the lightning gun

| Idea | Runs | What happened | Status |
|---|---|---|---|
| **Each weapon its own aim inputs** (the flick for the rail, where he will be, the enemy out of sight; splash for rockets) | ex_3.0_2, ex_3.0_3 | ex_3.0_2 reached 77% rail hits and 58.5%; the owner: the flick inputs and tracking were "exactly the right sauce". Not split from the pay and the lessons. Its fine columns sat clipped on 96% of frames. ex_3.0_3, rockets: damage a rocket 24 to 35, his shots within 5.8 degrees of the best splash spot (8.2 before) | In use |
| **Weapon rows and a last layer for each weapon** (one table of facts for both players) | 3.0e on | Proven to replay to the bit at the start. 3.0e, 3.0f and 3.0g had them and stayed on lightning, so they are not enough alone | In use |
| **Pay by weapon** (a weight on each weapon's damage) | ex_3.0_2, ex_3.0_3 | Lightning 0, rockets 1.25, rail 1.75: he left lightning from update 60 and lost games first (17.5% at 160) before the rail carried him. ex_3.0_3 (rockets 1.5, rail 1, lightning 0): left lightning between 100 and 140, 48.5% at 140, then about 60%. It needs about 200 updates. Both exploiters did best while still mixed (69% at 80; 81% at 60, 15% rockets and 81% lightning) | In use for side runs. Main line: machine gun 0 decided (W-251), the rest open |
| **Exploiters as league opponents** | 3.1a | A rail (ex_3.0_2), a rocket (ex_3.0_3) and a lightning exploiter (3.0d's end: the owner, 12-22), beside himself | Open |
| **Fire now or wait** (a lesson for click weapons: would waiting a little pay more?) | ex_3.0_2, ex_3.0_3 | Fired on ready rail hits: 33% at the start, 27% at 100, 38% at 200, 34% at 260. No clear rise by itself. ex_3.0_3, rockets: fired at once 46% to 32% of the time, waiting worth more on 45% to 60% of rows | In use |
| **A bound on the weapon chooser's output** | ex_3.0_3 | A pull on its weights failed twice (below). With the bound 1.5 and a cost of 0.01 its gap stayed at 0.12 or less in 271 updates (6.06 in ex_3.0_2 without them): the choice moved through his memory, flat across range | In use; 3.1a: bound about 4, no cost (W-280) |
| **A lesson for switching weapon** (would a rail from his back, along his real view, have done better? judged only for a kill or an enemy in the air) | 3.1a | W-280. Not 3.0f's replay of whole fights | Open |
| Lightning taken out of half the games, then faded back in; its damage paid 0.25 | 3.0e | Rocket frags 16% to 32% while it lasted, 9.5% once it ended; every check under 40% | Dropped |
| Lightning damage paid less (0.1 to 0.5), with the rail and rocket exploiters in his league | 3.1a | What differs from 3.0e: no rounds without lightning, and opponents that punish lightning alone. The owner 12-21 (W-269, W-270): "it needs to be experimented with"; the value and any rise during the run not set | Open: an experiment for 3.1a |
| A ban on a weapon | ex_3.0_1 | Worse at everything. "Never propose a ban" (owner, 12-19) | Dropped |
| Replay lessons for which weapon, which dodge, where to look and a weapon's price | 3.0f | The recorded enemy never reacts to the swapped choice: 13-187 | Dropped |
| Copies of the game played on, with their credit term | 3.0g | A copy can only show how well he plays a weapon now, so lightning won every class of moment and the loop grew. The owner: too noisy | Dropped |
| Pay for a trip to a weapon | 3.0g | 27% of all pay by size, most of it for lightning trips | Dropped |
| The rail's target raised by hand | 3.0e, W-237 | 3.0e: rail never came. Campgrounds: by 8 he goes more and wins no more; by 14, 10-38 | Dropped |
| Aim drills, dealt weapons, practice trips | 2.2b, 2.2e | Hit 35 to 40% in drills, rail in hand 0 to 1% in real games | Dropped |
| A bonus for the rail in hand at a far sighting; a bonus for far rail hits | 2.2c, 3.0c, 3.0d | Almost never fires: a pay on an event that needs the behaviour already there teaches nothing | Dropped (the far-rail bonus is still on by default: 3.1a's card turns it off) |
| Pay for owning the rail at pickup | 2.2c | Owned 13% to 23%, in hand still 0.3% | Dropped |
| The damage pay lowered for every weapon | 2.0a, 2.0c | 35 to 46%; the weapon unchanged | Dropped |
| A weapon table from the pros; a push on the weapon key while playing | 1.5a, 1.7c | Costs games in proportion to the push | Dropped (and against rule 13) |

**What the failures share:** each pushed the choice of weapon while the weapon itself was worse in his hands, so lightning stayed the right choice.
What moved him was the pay **and** inputs that let him aim the other weapon **and** enough updates to get worse first (ex_3.0_2).

### Choosing where to go and when to fight

| Idea | Runs | What happened | Status |
|---|---|---|---|
| **The place chosen again five times a second, no hold** | 3.0d on | 3.0d is the best network. The owner: "the correct one" | In use |
| **"The enemy" as a place that leads to him; the item picker paid for fights too** | 3.0d | Chosen 13.7% of the time against 3.7% before | In use |
| **Avoid**: a learnt pointer names a hiding place among the map's places; a charge while avoiding for being seen | 3.1a | One of 3.1's three aims (W-254). Its form agreed 12-21 (W-274) | Open: decided for 3.1a |
| **Areas**: the places grouped into 6 to 10 a map; the brain's odds of where the enemy is over them | 3.1a | The owner 12-21 (W-274): 50 places "might be 'too many' for those odds to read meaningfully". Drawn, and "fine" (W-275) | Open: decided for 3.1a |
| **Grenade traps**: inputs only, tuned later if nothing happens | 3.1a | W-253 | Open |
| **The brain believes whether the enemy sees him**, and the enemy's health and armor apart | 3.1a | W-257 | Open |
| "Who dies first in the next 5 s" as a lesson | W-155, no run | Close to fight or leave, where the dice decided more than the choice | Dropped (owner, 12-20) |
| The league's opponent drawn by results | 3.1a | Today's draw is uniform | Open |
| A timed hold or lock on a place | to 3.0c | Every one failed or was hated. Deleted from the code in 3.0f | Dropped for good (owner) |
| A learnt "keep" choice; a "stay" value from forks | 1.7a, 1.9a, 2.1b | Flickered, or never better than chance | Dropped |
| Orders or fight options laid beside the items, taught by practice | 1.7a, 2.2b | Every option worth less than his own choice; 59-101 | Dropped |
| Fight or leave, decided by playing both out | W-162, no run | 903 moments: the dice moved the result more than the choice did | Dropped |
| The pros' holding places as targets | to 3.0c | 12.4% of his time; against rule 13 | Dropped |
| Pay for pressure on an item from afar; pay for near misses | 2.2b, 2.2c | Paid shots that pressured nobody | Dropped |

### Aim and movement

| Idea | Runs | What happened | Status |
|---|---|---|---|
| **`aim_1.0`**: the hand of 2.4i, 100 ms reaction, 175 ms to notice | 3.0c on | Lightning hits 33% to 42%. The owner, 12-19: the reaction is "maybe a bit too low" | In use, open to change; time from sight to shot to be measured for 3.1 |
| **Movement and aim decided together** (a part beside the hands) | 3.0d on | Not split. His aim did not get smoother | In use |
| **A memory in the aim's dice** (127 ms) | 3.0d on | Meant to smooth the view; the shake got worse as it came in (W-076) | In use; its worth is not shown |
| **Where to aim** (a lesson that tries every aim step of an instant weapon) | 3.0f on | Lightning hits 43.5% to 57.5% in 3.0f's pilot. In 3.0g it helped to update 25, then its limit kept stopping it | In use, with limits |
| **Cover from plasma and explosions**: projectiles and explosions on his line of sight raise his sight error, and past a share he does not notice the enemy | 3.1a | Proposed by the owner 12-20 (W-261): he is blind to it today, so a plasma trail gives no cover from his rail. In 3.1a (W-268) | Open: decided for 3.1a |
| **The new maps' places** (22 to 64 a map, what each sees of the others): the enemy's place by place, how exposed each target is, hiding places for avoid | 3.1a | The owner 12-21 (W-273). Today 16 to 24 old zones, and nothing on what one place sees of another | Open: decided for 3.1a |
| **He comes up with his own route** to a target, in place of the one shortest way | 3.2 | The owner 12-20 (W-265): another choice mechanism, left out of 3.1a; to be in a 3.2 run before the meld, learnt by him rather than drawn from a set of ways | Open, for 3.2 |
| **Where to aim a rocket** (every aim step's rocket flown on the recorded game, the enemy in view within 500 units) | ex_3.0_3 | The judged rocket dealt what the real one did (0.846 against 0.849). Damage a rocket 24 to 35 by update 160, then flat. Hits at an airborne enemy 46% to 69% | In use |
| **The same for a hidden enemy, and whether to fire there** | ex_3.0_3 | Better to update 160 (10.8 to 13.5 a rocket), then he fired three times as many and each did 9.2 and cost him 5.8. At his pay's weights such a rocket still earned (1.5 x 9.2 against 0.9 x 5.8) | In use; open for 3.1a |
| **Where to aim before he appears** | ex_3.0_2, ex_3.0_3 | Rail error at first sight 37 to 29 degrees once he held the rail (100 to 200), then 33 | In use |
| Looking where he will appear, as a lesson from replays | 3.0f | Judged in hindsight; the owner: "fine with it out". The aim itself still stands: he should watch where the enemy will appear | Dropped as a lesson |
| A hand that cannot shake the view (aim7) | 3.0b | Lightning "dreadful" (owner) | Dropped |

### Training

| Idea | Runs | What happened | Status |
|---|---|---|---|
| **A new part starts at exactly zero** | 3.0c on | Every one replayed to the bit. Exception (owner, 12-19): a wrong input is corrected even if the start changes | In use |
| **Facts given directly to the part that chooses** (reach, time until he can fire) | 3.0f on | 3.0e gave them through his memory: the weapon in hand did not change with distance. Not enough alone: 3.0g had them | In use |
| **The enemy's predicted place and senses corrected** | ex_3.0_3 | W-235, W-238, W-244 | In use, for his seats |
| A critic that sees the truth | 3.0g, 3.1a | Built and passed its mark in 3.0g, valuing the copies; left with them. In 3.1a the expectation in the head's and the hands' credit, each switching once it beats his own value on held-out matches; reads his head's memory too (W-263, W-264) | Open: decided for 3.1a |
| A pull on weights to hold an output | 3.0g, ex_3.0_2 | The weights held and the output grew (chooser 22.5 against 5; spread 5.94). Bound the output itself | Dropped |
| Lessons matched to the pay again on every small batch | 3.0f | The multiplier ran from 42 to 2,462 | Dropped |
| A network copied first, then swapped in | 1.3a | 87% copied, 37% of games won. Hand over on the learner's own games | Dropped |

## Before this repository

The rows above marked 1.x and 2.x come from the first repository's own history: `git show legacy-final:docs/HISTORY.md`. It holds about 45 more
ideas back to v0.1. Search it before calling an idea new. Anything from before 2.1d is a hint, not proof (owner).
That page was not carried over on 12-05; aim drills, dropped there, were proposed again in 3.0f's design. This page exists so that does not repeat.
