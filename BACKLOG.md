# Backlog

Open work that is not the current build. One row each; a row leaves when it is done (its result goes in `WORKLOG.csv`) or dropped
(with the owner's word).

| # | What | Why | From |
|---|---|---|---|
| B-1 | The brain models this opponent within a game, and remembers past ones | The owner, 12-05: "something the brain should be doing", after the meld | First repository, B-312 |
| B-2 | The item pay becomes the change in the stack difference (the enemy's pickups charged to him); nothing pays for standing at a place | Decided 12-05 (W-015). In the run after 3.1, in one change with B-4 | Proposal 12-05 |
| B-3 | Who he trains against after the meld: a more varied league, exploiters | The research read ranks it first for strategy. 3.1 itself: himself, his own saves, the frozen teacher | Proposal 12-05, Part 3 |
| B-4 | The win-chance judge is deleted; the win pay is the game's result, carried by the critic's win part | Decided 12-05 (W-015): "he needs to go away after 3.1". In the run after 3.1 | Proposal 12-05 |
| B-7 | Goals as two picks, a what and a where; the zones as rows the head reads | Decided 12-05 (W-015), after the meld. `docs/design/STRATEGY_PLAN.md` | Owner, 12-05 |
| B-5 | The turn cap from 1,200 to 1,800 degrees a second | The pros peak near 1,860; held until 3.0b's jitter and aim error are seen | Owner, 12-05 |
| B-6 | Hosting: a GitHub repository for this one, or how it relates to the public one | The owner: "local for now" | Owner, 12-05 |
| B-8 | The settings loader tells a setting that is used from one that is only range-checked | `settings/__init__.py` counts any `S.NAME` in the game's source as read; three dead per-player settings passed it until W-073 | W-073 |
| B-9 | Fourteen per-player settings applied per seat; reaction and notice times per seat on one path for training and checks | Rule 10 and rule 9. No effect on 3.0d: every save it plays holds equal values. After the run (a game change) | W-072 |
| B-10 | The 11 league anchors play under their own hand | The start's builder wrote 3.0c's settings into all of them; ten trained at 125 / 225 ms. The owner's call | W-072 |
| B-11 | A check plays a seat with the target rules it trained with | The trainer's saves hold only NO_SWITCH in `env_vars`, so `checks/run.py` `seat_settings` plays the run's seats with the free contact at 0 and weapon-own off (training: 1.0 and on). All five of 3.0d's checks were played so; replayed right it is 171-29 against 172-28. The save carries the two values, or the check reads them from the settings file. The end step also plays rule 21's two comparisons by itself, as the card says | W-077 |
