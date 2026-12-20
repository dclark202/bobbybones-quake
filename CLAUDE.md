# BobbyBones

A Quake Live duel bot that learns by playing himself in a fast simulator of the game, is checked on a real Quake Live server and play-tested by
people.

## 1. The game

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

## 2. The project

A personal project with one aim: a good, principled bot the owner enjoys playing against, built in a way that teaches reinforcement learning.
There is no deadline.

- **The goal is a bot that plays this whole game.** He moves, aims and uses each weapon where it is right, knows the items and their times, judges
  what the enemy has, picks the fights that favour him and leaves the ones that do not. He is good when he wins games and people enjoy
  playing him.
- **He learns it by playing himself**, with human senses and human hands. Games won are the judge.
- **It is research.** A training run is an experiment: one question, one card that holds the whole design, one result. Most ideas fail; a failed one
  is worth its cost only if it is written down where the next design will read it.
- **Generations.** The network grows by added parts until it plays several weapons, aims within human limits and can avoid a fight; then one new
  network is taught by it and retrained (the meld, 4.0). `STATE.md` says where that stands.

## 3. The files, and how the work runs

| File | Holds |
|---|---|
| `STATE.md` | What is true now: what runs, the best network, what is next. One page |
| `docs/HISTORY.md` | Every run and every idea tried, what happened, and whether it is in use, open or dropped |
| `docs/runs/<run>/CARD.md` | One run: its design, its settings, its result |
| `docs/design/PRINCIPLES.md` | How new parts are designed here; `docs/design/` has one page a part |
| `docs/research/` | How the game works, how the best play it, how other bots learnt it |
| `SPEC.md` | What plays: every input, output, pay and limit, written by a tool from the code |
| `DEVIATIONS.md`, `BACKLOG.md` | What was built differently from what was asked; open work |
| `WORKLOG.csv` | What was done when, a few sentences a row |
| `.claude/skills/` | How each job is done |

The work goes round: **`sync` → `design-run` → `run` → `review-run` → `sync`.** Beside it: `ask-owner` (anything put to the owner), `add-input`, `outside-review`, `playtest-server`,
`release-weights`, and the private `public-server`. **Use the skill for the job; do not work from memory.** Live pages say only what is true now;
cards and worklog rows are history and are not rewritten.

## 4. The rules

**Design**

1. **The right design first, its cost second.** Say which design is right if everything were built from nothing, then what it costs here. "It is
   built" and "it takes less time" are costs, never reasons. When the same aim has failed twice, change the assumption, not the variant.
2. **Never less than what was asked without saying so at once**: "this is not what you asked: it does X instead, because Y".
3. **Claims come from the code and the numbers.** Not from comments, pages or a worker's summary. A claim about why he plays a certain way shows
   the network's own numbers.
4. **Fair.** Human physics, senses and hands, with limits measured from people. He never misses on purpose. Recordings of people measure limits and
   may start a round; they are never a target or a lesson.
5. **Nothing steers him.** No timed hold or lock on any choice, nothing dealt, no drill. A behaviour comes from making it pay and giving him what he
   needs to see. The aim is always the same: win games.
6. **One truth.** One settings file is the game; one code path for training, checks and server; nothing switched off is kept; every name has a
   test for what it does; a network plays under the settings it was trained with.

**Working with the owner**

7. **Do only what he asks.** A question is not a go. In a design talk, be critical, recommend, and edit nothing until he says it is decided. "Build it"
   means everything up to ready to start.
8. **Never stop a run,** and never put a job beside one, without his word.
9. **Plain words.** Each question stands alone: the thing, a moment in a game, what each answer changes, a recommendation. No coined names, no
   bare findings.
10. **A correction is fixed where it would have been prevented**, in the same turn: the skill, the principle or the card, and a test the second time.
    Memory holds only who the owner is and where things are on this machine; anything done more than once is a skill.

**Safety**

11. **Delete nothing outside git's tracked files** without his word for that exact delete and a backup first. Nothing that runs unattended opens a
    window.
12. **Every push is public, and happens on his word.** No personal data, no server details; a deploy or a weights release only on his word. Explicit
    `git add <files>`, never rebase; commits end with the Co-Authored-By line.
13. **He approves every edit to this file, in its exact wording.**
