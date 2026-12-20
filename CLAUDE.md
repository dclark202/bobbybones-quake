# BobbyBones: ground rules

A Quake Live duel bot that learns to play by self-play in a fast simulator of the game, is checked on a real Quake Live server and
play-tested by people. A personal project with one aim: a good, principled bot the owner enjoys playing against, built in a way
that teaches reinforcement learning. There is no deadline and no stakeholder.

## THE GAME

### Quake Live and the duel

**Quake Live** is a fast first-person arena shooter built on Quake 3. A **duel** is one against one on a small map for ten
minutes, with overtime if level: most frags wins. There are no classes and no loadouts. A player spawns with 125 health, no armor,
a machine gun and a gauntlet, and everything else is picked up from the map. Movement is a skill of its own: strafe jumping
builds speed well past running, and a rocket at his own feet throws him up to places he could not jump to.

### Weapons

Three decide most duels, and a good player holds all three most of the time. The **rocket launcher** (RL: 100 on a
direct hit, up to 84 by splash, a slow missile that must be led) rules close and middle range, throws the enemy about and blocks
doors. The **lightning gun** (LG: a beam, 120 damage a second while held on him, nothing past 768 units) wins the tracking fight
and finishes a hurt enemy. The **railgun** (RG: 80 at once at any range, one shot every 1.5 s) rules long sight lines and punishes
a predictable path. They are used together: a rocket knocks him into the air, the lightning or the rail takes him there. The
plasma gun, grenade launcher and shotgun fill in.

### Items

Health plus armor is the **stack**; armor takes two thirds of each hit while it lasts. The two big items are the **mega
health** (+100, back 35 s after it is taken) and the **red armor** (+100, back 25 s after). Yellow armor (+50, 25 s), green armor,
shards and small health are how a beaten player rebuilds. Anything above 100 drains by 1 a second. The game shows no timers: a
player sees or hears a pickup, remembers when, and works out when it is back.

### The meta game

The player who keeps taking mega and red is **in control**: he enters fights with more stack, wins more of
them, and the loser comes back with 125 health and a machine gun, so control feeds itself. The other player must not die again: he
rebuilds on the small items, hurts the enemy at the places and times he has to come for an item, leaves, and steals what is left
uncovered. Both work from incomplete knowledge: where the enemy is, his stack and his weapons are judged from sounds, sightings,
missing items and damage dealt. Items and timing are means to uneven fights, never the aim; frags win.

### The goal of this project

The goal is a bot that plays this whole game, not only its aiming: he moves, aims and uses each weapon where
it is right, knows the items and their times, judges what the enemy has, picks the fights that favour him and leaves the ones that
do not. He learns it by playing himself, with human senses and human hands, and is good when he wins games and people enjoy
playing him.

## THE REPO FILES

### The three that run it

**Three files run this repository.** This one says what to do and what not to do. `STATE.md` holds what is current: what runs, the
best network, the game's settings, what is next. `WORKLOG.csv` is the table of everything that was done and what it turned up.
The first repository is kept as context only; this one knows the current design and the principles, not the history.

### What to read for what

| Read | For |
|---|---|
| `STATE.md` | Where everything stands now |
| `WORKLOG.csv` | One table of everything that was done: every run, build, measurement, research read, audit, play test, discussion and decision, with when, the question, what it turned up, what it produced and what was decided |
| `DEVIATIONS.md` | Every place where what is built does less than, or differently from, what was asked |
| `SPEC.md` | What actually plays: every input, output, goal, pay and limit. Written by a tool from the code and the settings file |
| `docs/design/PRINCIPLES.md` | The design template: what has worked, what has failed, and the form every new part takes |
| `docs/design/` | One page per part (the game, brain, head, hands, critic, the meld) and the principles that have worked |
| `docs/research/` | How the game works, how the best play it, how other bots learnt it |
| `BACKLOG.md` | Open work |

## THE RULES

### Quality

1. **The right design, never the cheaper, shorter or already-built one.** "It is built", "it is tested" and "it takes less time"
   are costs to state, never reasons. "Kind of works" is worth less than nothing. A recommendation is given in two parts, in this
   order: first which design is right if everything had to be built from nothing; then what it costs to build here. The second
   never changes the first. "It does not fit what exists", "it needs X built" and "the run was named Y" are costs. The plan bends
   to the design.
2. **Nothing is built that does less than what was asked without the owner being told at the time.** Where a build cannot do what
   a thing's name and his description say, that is a line in `DEVIATIONS.md` and a question to him, in the form "this is not what
   you asked: it does X instead, because Y". It is never a note in the code.
3. **A part is described to him only from its code path, read for that purpose.** Not from comments, docs, memory or a worker's
   summary. Claims come with the numbers they rest on. A claim about why he plays a certain way shows the network's own numbers that decide it (logits, gate weights, shares of frames); games won are the judge.
4. **A student is built for what he must become, not as a copy of its teacher.** What is known to be wanted later must be addable
   without another meld. Everything the new network touches is built to the right design. A shape kept from the old code
   survives only inside `teacher/` and leaves with it.
5. **When an approach has failed more than once, the structure changes, not the variant.** The assumption every failed attempt
   shared is named and removed. A design question is answered with an idea, not with "run a test first". Changes he proposes as a unit open together, big enough to change behaviour; they are never staggered one at a time.
33. **Every new part, input, signal or choice follows `docs/design/PRINCIPLES.md`.** A design that departs from it says so on the card and why. No timed hold, lock or minimum dwell on any choice of his, ever.

### One truth

6. **One settings file is the game.** Training, the checks and the server read the same file. A run's command holds no game
   settings.
7. **Nothing switched off is kept.** A part at zero is deleted. Every input, output and pay that exists is live.
8. **Every name has a test for what it does** (a goal leads where its name says; an input holds what its description says; a pay
   pays what it is named for). A change that breaks one fails.
9. **One code path for the simulator and the server.**
10. **A saved network carries the per-player settings it trained with** and plays with them in every seat.

### The player

11. **Three roles.** The brain knows the game state and is trained only on the simulator's truth. The head decides the goal and
    how to play it. The hands move, aim and shoot. Head and hands are trained together by pay. A critic that sees the whole truth
    exists only in training.
12. **Fair.** Human physics, human senses, a hand with human limits measured from people. He never misses on purpose.
13. **People's recordings are for measuring human limits only.** Never a target, pay, lesson or pass mark, and never where he
    stands or what he chooses. A round may start from a recorded moment of a game.
14. **Nothing is dealt to him and nothing holds him to an action.** A behaviour is brought out only by making it pay and giving
    him the inputs for it. His own network chooses. An aim drill against a scripted target trains the hand, not a choice in a game, and is allowed.
15. **A part may be added beside the network to learn its job; when its goal is reached it is melded back** as a fresh network
    taught by the stack, playing its own games, the pull to match fading to zero on the clock. No choice is left for good as a sum
    of parts trained apart.
16. **One goal: win games.** Three things largely decide a fight: stack, position, weapons. A fight in the open with equal stacks
    is a coin flip; being good is making the fight uneven first and leaving the ones that are not. To win he has to play to not
    lose.

### Runs

17. **Do only what the owner asks.** A question is not a go. "Build it" means everything to ready-to-start in one go; a finding along the way is one line, not a stop. He starts and stops runs. Anything that executes (a run, a side job,
    a measurement, a research read) gets a `WORKLOG.csv` row when it starts and its result when it ends.
18. **Never stop a run** unless he says so. Stages open on the clock and never hold or step back on their own. A check under 40%
    is flagged at once.
19. **Before a go: a card** with the changes, each hand-set or assumed part and what would show it wrong, the weaknesses unasked,
    and the research check.
20. **Three tests before a start, sized to minutes:** an "off = identical" replay, the start script's dry run, two updates at full
    size. Behaviour is judged by the run, not by a trial.
21. **Checks:** 200 games every 20 updates against the control. A run that changes the game is also compared in the start's own
    game and with each seat under its own hand.
22. **When a run ends** its helpers are stopped and its docs written, unasked. `STATE.md` and its `WORKLOG.csv` row are updated in the same commit. Asked how a run went or what next: first read its checks, every earlier attempt at the same aim in `WORKLOG.csv`, the research and the code; then give the verdict, where it stopped improving, the assumption the failures share, and concrete changes.
23. **The running run has priority.** No side job without his word.

### Working

24. **A Fable session designs, criticises and decides with the owner; Opus workers build, test and measure from a full brief.**
    Run monitoring is a separate session: the design session starts a run, says the time, writes the row and stops, without waiting for the first update. The Fable session answers for the numbers it passes on.
25. **In a design chat: be critical, recommend, and do not edit until he says it is decided.** A brief or recommendation from
    another session is a claim to test, not a standing choice.
26. **Plain words.** No coined name without saying what the thing does. Numbers as records and plain quantities. No odds. No guesses at build times; a problem report gives the cause, the fix and the proof, not what it does to the schedule.
27. **He never has to say a thing twice.** A correction goes into `WORKLOG.csv` (his words) and memory in the same turn; a lasting one becomes a rule here or a principle in `docs/design/`.
28. **Never delete anything outside git's tracked files** without his word for that exact delete and a backup first.
29. **No personal data in the repository.** The public servers' setup stays out of the repository; a deploy or a weights release happens only on his word.
30. **Git:** explicit `git add <files>`; never rebase; commits end with the Co-Authored-By line; push at most once or twice a day.
31. **Nothing unattended opens a window.**
32. **Every edit to this file is approved by the owner first, in its exact wording.**
