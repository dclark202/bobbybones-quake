# The tables (3.1)

**Status: decided by the owner on 2026-12-09 in its tables, its event list (section 6), its map knowledge (section 7a) and its six forks (section 12); `WORKLOG.csv` W-084, W-085, W-091 to W-094. Built so far: the spot facts' table (W-095). The columns of sections 4, 5, 7 and 8 are still to be walked through with him (section 3's decided W-114). Revised 12-10 for W-113 and the review
(W-110), and for the owner's decisions of W-114 (the item rows, a heard pickup, the enemy's weapon, the rocket's inputs as
weapon columns, the map as a graph); for the owner's approval** (the review `docs/runs/3.1/GEMINI_REVIEW_pages.md`, the design session's answer
`CLAUDE_REVIEW_pages_ref.md`, its code claims tested in `GEMINI_REVIEW_pages_check.md`). The network that reads these is `STUDENT.md`. The first of the meld's
pages: what the new network reads, laid out as tables of rows. The brain's, head's, hands' and critic's pages are written
against it. What is **decided** is marked with its row in `WORKLOG.csv`; everything else is **proposed**. The page ends with
the forks that are his.

**Read in code for this page:** every declared input by group (`game/inputs_declared.py`, run and listed); how a map's items
are loaded and grouped (`game/game_setup_arena.py` 200-262, 284-297; `game/game_base3_instr.py` 297-314); the item belief
(`game/game_senses_hunt.py` 8-48, 121-167) and the item inputs' builder (`game/game_inputs.py` 43-87); what he is told of
pickups, deaths, shots and sounds (`game/game_senses_hearing.py` 186-301); the truth labels (`game/game_truth.py` 138-398);
`game/ways_between.py`, `game/zonemap.py` and `game/pvs.py` whole; the weapon-gated inputs (`game/game_inputs_belief.py` 10-24,
`game/inputs_groups.py` 190-266); the map reader and his-place inputs (`game/inputs_groups_world.py` 146-196). Each map's items
were counted from its map file and each map's zones from its zones file. **Not read:** how the zones were made (their tool is
in the first repository); the map reader's cell table; `game/enemy_way.py`'s body; the projectile inputs' code.

## 1. What a table is

- **A table is rows of one kind, any number of them, with a flag a row for "this row exists".** Every row of a kind has the same
  columns. The network reads a kind through weights shared across its rows, so a map with 31 items and one with 61 are read
  by the same network, and a new row is never a new input.
- **A row is the same thing all game.** Item rows are in the map's own item order; they are never sorted by distance. So "the
  third row" is the same pad from the first frame to the last, the brain's answer for a row means the same thing tick after
  tick, and the head's shares can be read against a fixed list.
- **Every column is declared once,** as inputs are today (`game/inputs_declared.py`): its table, name, what it holds, unit,
  range, the sense that supplies it, its measured average and spread, and **who reads it** (decided W-083: the hands see a
  row's place and route, the enemy's believed place and the weapon rows; only the head and brain see the timers, the
  forecasts and the events; nor do the hands see an item column that counts or times a belief, W-110). Each column has its
  test (rule 8).
- **Nothing that is not a finite number enters a network** (W-110, the review's F-02), masked row or not. The game's tables
  keep their honest "unknown": the spot facts write "no way" and "none on this map" as NaN (`game/spot_facts.py:14-17`; on Lost
  World every live point's way to a railgun, since the map has none), the event list fills a row's unused and unknown columns
  with NaN (`game/events.py:192`), the item rows write "no way" as 1e9 (`way_s`, `ways_between.NO_WAY`,
  `game/ways_between.py:27`). At the one place where inputs are packed for a network, every cell that can be unknown becomes a
  "known" flag beside a finite value. A test packs every table on the ten maps and finds every number finite.
- **Everything in a table is what he could sense, remember or know of the map** (rule 12). The truth appears only as the
  brain's lesson (section 9) and in the critic's own tables (the critic's page).
- **Directions are in his own facing, made every frame.** A row's slow facts (belief, route seconds) may be made less often;
  section 10.
- **The game hands the tables out beside the flat groups** from the same `observe()`. The old groups are untouched, so the
  teacher reads exactly what it reads today and nothing in `teacher/` changes.

**One perception, one value (decided 12-09, `WORKLOG.csv` W-108).** The owner: "whatever is written to the event log should be
the same for his internal timer, right? They should always agree?" He perceives a thing once. Every table that shows it holds
the same value: a heard pickup has one believed time, drawn once, in its event row and in its item's row; what a dead player
cannot hear changes neither. A test holds the tables to it.

## 2. The six tables

| Table | A row is | Rows | Read by | New in 3.1's game code |
|---|---|---|---|---|
| Items | A pickup's place: a pad, a group of bubbles or shards, or a dropped weapon | 23 to 32 a map, and the 4 dropped-weapon rows: 27 to 36 (section 3; measured W-110) | Brain, head, hands | Yes: today the items are fixed slots (174 inputs) and only some have a belief |
| The enemy | The enemy as he believes him | 1 (more later: where the brain expects him) | Brain, head, hands | Partly: the facts exist in five flat groups |
| Weapons | One of the nine weapons | 9 | Brain, head, hands | Yes: the aim inputs made for every owned weapon (decided W-082) |
| Events | Something he perceived this game | The last 256 (decided W-092); a meeting's end a row of its own (W-113), so the count a game is to be recounted | Brain, head | Yes: the game keeps only the latest of each kind today |
| Places | A place of the map, drawn from the spot facts; and an area, a group of places, with a table of pairs between places and between areas (section 7; the graph decided W-114) | 22 to 64 places a map (W-104, W-107); areas about 5 to 10 a map, the count not set | Brain, head (context only in 3.1); the hands: his own place and its neighbours (W-114, section 7) | Yes: the zones exist only as a truth label; the areas and most of the pair table are to be built |
| Projectiles | A rocket, grenade or plasma ball he sees, with whose it is (his or the enemy's; W-110) | Up to 8 | Brain, hands | No: 8 fixed slots (6 the enemy's, 2 his own) become rows |

## 3. Items

**What the maps hold** (counted from the ten map files; the game reads the same entities, `game_setup_arena.py` 204):

| Map | All | Mega and armors | Weapons | Ammo boxes | 25 / 50 health | Bubbles and shards |
|---|---|---|---|---|---|---|
| aerowalk | 35 | 5 | 6 | 14 | 6 | 4 |
| battleforged | 43 | 4 | 7 | 12 | 4 | 14 |
| bloodrun | 55 | 4 | 6 | 21 | 5 | 18 |
| campgrounds | 56 | 5 | 10 | 24 | 11 | 5 |
| cure | 61 | 5 | 9 | 21 | 9 | 16 |
| furiousheights | 39 | 4 | 9 | 9 | 8 | 8 |
| hektik | 57 | 5 | 10 | 18 | 10 | 13 |
| lostworld | 44 | 4 | 5 | 11 | 11 | 12 |
| sinister | 44 | 4 | 7 | 14 | 6 | 13 |
| toxicity | 31 | 4 | 6 | 10 | 5 | 6 |

**Corrected 12-09 (W-102): the table above counts every item entity of the map file, for every game type.** The duel's map rows, as the game builds them (each group of bubbles or shards one row; the 4 dropped-weapon rows come beside them; measured again W-110): aerowalk 26, battleforged 26, bloodrun 32, campgrounds 29, cure 32, furiousheights 25, hektik 27, lostworld 28, sinister 28, toxicity 23. The game places no `ammo_pack`, and that is right: a standard duel spawns the box for each weapon and no pack (W-109: 0 packs in 179 pro duel demos, the real server's item listing, the duel factory's settings). The boxes placed equal the real duel's in kind and place on all ten maps. **Every ammo box is a weapon's own** (rockets,
slugs, lightning, bullets, shells, grenades, cells, heavy machine gun rounds: `game/game_base3_instr.py:307-309`; the pack's
definition is removed before any map is read, `:314`). The owner, 12-10 (W-113): "Duel maps do not have generic ammo boxes ...
We should only use weapon specific ammo boxes"; that is what the game has (W-109). In a duel, 5 to 12 ammo rows a map
(measured W-110).

**What he is given today, and what is missing.**
- The items are 13 "nearest of its kind" slots plus 8 small-item slots: where each is, and whether it is up or gone while in
  view. Which pad a slot shows changes as he moves.
- He has a belief ("taken how long ago") only for the items with a route: the mega, the red and yellow armors, and the rocket,
  rail and lightning pads (`route_item`, `game_setup_arena.py` 288-295), and a second one for the small health and armor
  (`sm_bel`). **The shotgun, grenade, plasma and heavy machine gun pads have no belief. The ammo boxes, 5 to 12 a map in a duel
  (measured W-110; the table above counts every game type's), have no input of any kind: he cannot see them, though he picks
  them up.**
- The belief has one number: seconds since he believes it was taken, 99 for "up as far as he knows". "I saw it up a second
  ago" and "I have not looked for two minutes" read the same.

**The rows (decided W-114: "that seems fine").** One row for each: big item and armor pad; weapon pad; 25 or 50 health; group of bubbles or shards
within 200 units (as the game groups them today); ammo box; and each dropped weapon he knows of (up to 4, with its time left; the owner, 12-09: "6 dropped weapons is almost certainly too many, 2 or 4 is fine").
That is the map's count less the bubbles and shards folded into their groups.

**The columns (decided W-114, as written; a group's worth for the hands changed W-114, below).**

| Column | Holds | Today | Read by |
|---|---|---|---|
| Kind | Which of the kinds it is (mega, red, yellow, green, 50, 25, bubbles, shards, each weapon, each ammo, a dropped weapon) | In the slot's position | All |
| What it is worth to him now | The health, armor or ammo it would add by his own state, capped as the game caps it; a group by the members he sees there now, nothing while none is in his view (decided W-114: "b yes"; this replaces "as if all its members were there"); for a weapon, whether he lacks it (W-110: no belief in it. Today a group's worth scales with the members he believes up and a single item's ignores the belief, `game/item_rows.py:461-463`) | Small items only ("gives him") | All |
| What it is worth by his belief | The same, a group by the members he believes up | Not made | Head, brain (W-110) |
| Where | Forward, left, up from him; straight distance | Slots | All |
| Route | Seconds of way; the next step, forward and left; whether that step is a jump pad, a teleporter or one of the open jumps | 7 items (seconds), small items (seconds and step) | All |
| Seen up, seen gone | In his view now and up, or gone | Slots | All |
| Believed taken; seconds since | His belief, with the error a heard pickup carries today | Route items and small items only | Head, brain |
| Seconds until he believes it is back | The kind's respawn time less the seconds since; 0 when believed up | Not made (the network had to subtract) | Head, brain |
| Seconds since he last saw its place or heard it taken | How old his belief is | **Not kept today** | Head, brain |
| Seconds since he took it himself | | Per slot | Head, brain |
| How many are there | For a group: the members he believes are up | Small items | Head, brain (W-110: a count of a belief is a timer for the hands) |
| A dropped weapon's time left; whether he knows it | | Its own 8 inputs | Head, brain (W-110) |
| Which area it is in (W-114; section 7) | The area of the place its standing point lies in | Not made (the areas are to be built) | Head, brain |

The brain adds its own columns to each row (section 9): the enemy's seconds to it, who takes it next.

**New game code.** The belief kept for every item, not only the ones with a route, with the same rule (taken in earshot: known;
its place looked at: corrected). The age of the belief.

**An item's row changes only from what he sees, what he takes, and a pickup he hears** (decided W-113, to be built; the
review's F-03, rule 12; what a heard pickup names, changed W-114). Every pickup makes its real sound, heard by the game's
hearing rules with his reaction delay; nothing he neither sees nor hears reaches him. **A heard pickup names its item**
(decided W-114; this replaces W-113's "a sound names only its class and rough place, never the pad"). The owner: "If he hears
the pickup he should be able to know what item it is (it's obvious) and that makes its way to the game log with the usual
error". So a heard pickup sets that item's row and is written to the event list (section 6, for the kinds the list writes)
with the one believed time of section 1: the true time less one draw of the one shared error, `SM_ITEM_SD`, drawn once and held
by both (as built, W-108: `game/item_rows.py` `ItemRows.pickup`, `game/events.py:22-25`). Which pickups make a sound and which
sound alike is to be read from the game's sound files; the owner's belief, to be read (W-114): "I think the health is distinct
and all armors are the same". The teacher's inputs keep what they had. Today (read 12-10): only the mega, the armors and the weapons make a pickup sound
(`game/game_step.py:240-241`; the mega and the red armor each a sound of their own, the yellow and green one sound); the item
rows perceive every pickup by the event list's rule (`game/events.py:114-123`: the taker in view, or within the event's reach
where the game sends his sounds), the silent ones too (25 health, bubbles, shards, ammo boxes), and set that pad's own row at
the frame of the pickup, with no reaction delay (`game/item_rows.py:326-337`); a pad heard coming back is set at once too
(`:321-324`). The server reads every item's state each frame and passes a pickup to the same note (`server/seat.py:537-561`), so the same holds there. The stack belief of
3.0d's game counts every heard health or armor pickup, silent ones included (`game/game_senses_hunt.py:446-451`: every health and armor pickup of a player within the event's reach; the teacher's game).
The event list names a heard armor only as "an armor (yellow or green)" (`game/events.py:34-35, 85`). Routes to every row from `ways_between` (the tables exist; today only
the route items and small places are looked up). The sight check for every item in his view cone, not only the slots'.

## 4. The enemy

One row in 3.1. It holds what describes the enemy **as something to go to and to judge**, not what the hands need to hit him.

| Column | Today's group | Read by |
|---|---|---|
| In view now; seconds since seen; seconds since heard | enemy, what he knows of the enemy | All |
| Believed place: forward, left, up; that a place is believed; how far he can have got since | what he knows of the enemy | All |
| Route to the believed place: seconds, next step, the step's kind | `game/enemy_way.py` (3.0d) | All |
| Where he last heard him | what he knows of the enemy | All |
| Weapon in his hand when last seen; weapons seen with this life. The weapon in his hand is a live input to the head and hands while he sees him (decided W-114: "it should influence head and hands but it doesn't need a memory"; no event row for it, section 6) | enemy, memory | All |
| Mega, red, yellow or green taken this life, as he saw or heard it | memory, what he knows of the enemy | Head, brain |
| Damage he has dealt him since his spawn; seconds since his stack was pinned; his pain sounds' band | enemy, enemy stack, enemy pain | Head, brain |
| Seconds since his last known death; seconds his life has run | memory, what he knows of the enemy | Head, brain |

**What stays out of the row, as flat inputs to the hands:** everything he needs frame by frame to aim and dodge. The crosshair
error, apparent size, the enemy's velocity and facing, the slide (3.0d), the dodge inputs, the enemy's shots and reload, the
rail and lightning line. They are about this frame, not about a choice.

**Later rows of this table** (not in 3.1): where the brain expects him in a few seconds, where he will next come into view,
the item he is headed for. Each is a row of the same kind with a route, so "cut him off" is a row to weigh.

## 5. Weapons

Nine rows, always present: rocket, rail, lightning, machine gun, shotgun, grenade, plasma, heavy machine gun, gauntlet.

| Column | Holds | Today | Read by |
|---|---|---|---|
| Owned; in his hand; ready to fire | | weapons, self | All |
| Ammo | As a share of a full load; the gauntlet reads full and never falls (decided W-042) | weapons (no gauntlet input) | All |
| Reach | The weapon's range as the game has it (lightning 768, gauntlet 52, the hitscan weapons 8,192); a shot's flight speed (rocket 1,000, grenade 700, plasma 2,000) | Not given: learnt from pay | All |
| The enemy's believed distance against that reach | Inside it or how far outside | Not given | All |
| **Aim point, six numbers, and a "known" flag** | How far his view is, left-right and up-down (coarse and fine), from the view that lands this weapon's shot on the enemy; the shot's flight time; how far below the meeting point the floor under it lies (W-110: the sixth of today's lead inputs is that floor, `game/inputs_groups.py:248-262`; it says whether a rocket meets him in the air or over a floor it can splash). Made only while he sees the enemy, as today (`game/inputs_groups.py:191-193`: a lead worked out on a believed place with no velocity is no lead); the flag says whether the numbers are made, so "no enemy" never reads as "dead on" (W-110) | "lead" (rocket and plasma), "grenade arc": **zero unless that weapon is in his hand** | All |
| **The rocket's extras, 24 numbers, and a "known" flag** (W-114) | The backstop (where a rocket along his view would burst, its splash on the enemy), the floor point under the enemy, the wall by him, the lip by an unseen enemy. Made on the rocket's row whenever he owns rockets with ammo; on the other eight rows the flag is 0 | The rocket's extras, a flat group | All |

- **The aim point is made for every weapon he owns with ammo** (decided W-082), not only the one in hand. For the hitscan
  weapons it is the plain crosshair error, already his.
- **The rocket's extra inputs are columns of the weapon rows** (decided W-114 by the design session, as `MELD.md`'s decided
  12-09 point 2 has it: "a row a weapon"; this replaces W-110's flat group, kept flat because "as columns they would be zeros on
  eight rows": an unmade cell is a "known" flag of 0 beside a finite value, as everywhere in these tables, section 1). The
  brain reads them on the rocket's row, as the teacher's brain reads them today (its columns 0 to 683 hold them,
  `teacher/train/inputs_30d.py:7-9`; W-110, the review's F-11), and so do the hands.
- **Cost, not measured:** these are ray traces. Today they run for the seats holding the weapon (rockets in hand about 10% of
  his time); they would run for every seat that owns it (rockets owned 66%). The rollout's time for them is to be measured
  before the build is accepted.
- Nothing weighs the weapon rows: they are read, and the hands' weapon key is the one chooser (decided W-083).

## 6. Events (decided 12-09: `WORKLOG.csv` W-085, W-091, W-092; measured W-086)

**Today the game keeps the latest of each kind and no list.** One "item pickup heard" with its place and kind, one "weapon fire
heard", one last shot, the seconds since the mega and red were taken, what the enemy took this life. So the list is new game
code, fed from the places the game already tells him things (`note_pickup`, `note_take`, `note_death`, `note_shots`, `_hear`,
the belief's "taken in earshot").

**The rule.** An event is written only when he perceives it, with the error and the delay his senses give it today, and is
never rewritten (made true by W-113: a meeting's end is a row of its own; today the meeting's row is written again at its
close, `game/events.py:348-357`). The list is his, per seat, kept for the whole game (a death does not clear it), in order, **the last 256**.
The owner: "this seems like the spot to learn something *about* the enemy in game, so if it can cover the whole game there's
signal there".

**Which events earn a row** (rates a seat a minute, from 20 games of 3.0d's end against itself, 40 seats):

| Kind | Written when | A minute | Holds beside the common columns |
|---|---|---|---|
| A meeting | It opens when he sees or hears the enemy after 3 seconds of neither | 4.0 | Where the enemy was at its start; seen or only heard (no weapon: the owner, W-114, "just record meeting in the game log"); his stack and his belief of the enemy's stack at its start |
| The meeting ended (decided W-113: "fight start fight end makes sense") | 3 seconds of neither sight nor sound of the enemy | 4.0 (one a meeting) | Where he last perceived the enemy in it; how long it lasted; the damage each way; whether he saw the enemy at any time in it |
| He fragged the enemy; he died | | 1.35; 1.4 | The weapon, where |
| The enemy died by himself (decided W-108: "any death should be. they are globally observable") | Always, seen or not | | The cause; where, if he perceived it |
| The enemy took an item | He sees it, or hears it within earshot | 3.8 | The item, seen or heard (decided W-114: a heard pickup names its item, section 3); its place |
| He took the mega, an armor or a 50 health | | 3.4 | Which kind, where |
| He took a weapon he lacked | | 2.6 | Which, where |

**Not written:** an item heard coming back (9.9 a minute; it corrects that item's row, section 3, and a return is a pickup plus
25 or 35 seconds); a weapon he already held (1.95 a minute); small health, shards, bubbles and ammo. **The enemy's weapon seen
in a meeting** after it opened unseen: no row of its own and no column of the meeting's end (decided W-114, replacing W-113's
"written when seen"; the owner: "it should influence head and hands but it doesn't need a memory"); the weapon in his hand is
a live input to the head and hands while he sees him (section 4). Today the game writes it into the meeting's row at the close
(`game/events.py:344-345, 355-356`). Today a 50 health the enemy takes out of sight is written though it makes no sound
(`game/events.py:206-233`, by the stack belief's rule); with every pickup's real sound (section 3; W-113) it is written only
when he sees or hears it, and a heard pickup names its item (W-114).

**Columns hold only what is fixed** (decided W-113, the review's F-04): the kind; the place on the map; the game-clock time of
the event; what it held; the score difference then. "How long ago" and "where from me now" are not columns of the list: they
enter where the brain's current state looks at the events (`BRAIN.md` section 3). Today `read()` gives every row its seconds
ago and its place turned to his feet and facing at the moment of reading (`game/events.py:364-389`), so an old row's numbers
change at every reading.

**The length.** Under this rule a seat writes 16.5 rows a minute; a whole 10-minute game is 121 to 226 rows (mean 165). The whole
game fits in 64 rows for 0 of the 40 seats, in 128 for 4, in 192 for 32, in 256 for all 40. In overtime the oldest rows fall off.
**These counts are from before W-113:** a meeting's end as its own row adds one row a meeting (4.0 a minute) (the enemy's
weapon seen in a meeting adds none, W-114); the count a game and whether 256 holds a whole game are to be recounted on 3.0d's games.

**Read as a sequence** (W-091). A small reader inside the brain takes the list in order; each event looks back at the earlier
ones, and the seconds between two events are part of that look, through rhythm features the network learns. Each event is
read once, when it arrives; no row changes afterwards, so no reading does (W-113). The brain is also taught, from truth, to
forecast the next events. The head reads the brain's reading of the list; the hands do not
see it. The reader and the lesson are the brain's page's.

**Set by hand, and what would show it wrong.** The 3 seconds that close a meeting (measured beside it: 2 seconds gives 5.4
meetings a minute, 5 seconds 2.6). The choice of which pickups are written. If the brain's forecasts are no better late in a
game than early against an opponent with a habit, the list is not being used: look at what a row holds before adding anything.

**Found in the game on the way** (W-086; not fixed): a dead player waiting to respawn still hears pickups, items coming back and
the enemy's jumps and shots; a heard pickup is judged by distance to the taker in one place and to the item in another; nothing
tells him the enemy took an ammo box. (Since: a dead player perceives nothing, and one rule judges a heard pickup, W-108; every
pickup's sound decided W-113, to be built.)

## 7. Places and areas: the map as a graph (decided 12-09: `WORKLOG.csv` W-100, W-104, W-107; the graph W-114)

**A row is one place of the map, drawn from the map knowledge** (section 7a), not from the old zone files. The owner: "anywhere
that used the old fixed map should use the updated version"; "Verticality/height is a natural separator, and the floor is used
as cover for the ground below ... Not saying never, just saying it's probably not common". Built: `game/places.py`,
`tests/tables/test_places.py`; pictures and the table in `docs/runs/3.1/places/`.

**The rule, the same on every map.** Two standing points are alike by how much they see each other, times a fall with the
seconds of way between them (0.7 s), times a fall with the height between them (one jump's rise, 47 units; soft, no ban).
Groups that touch on foot are joined, the most alike first, until the next join would fall under a set likeness (0.25). A
group of under 4 points joins the place it is beside by the shorter one-way route and height. At most 64 places a map.

| | Places | Old zones |
|---|---|---|
| Rows a map | 22 to 64 (aerowalk 22, toxicity 30, hektik 38, battleforged 41, bloodrun 43, cure 49, lostworld 49, sinister 51, campgrounds 64, furiousheights 64) | 16 to 24, some holding no live standing point |
| Pairs of points in one group that see each other | 96% to 99% | 71% to 89% |
| The median way within a group | 0.51 to 0.57 s | 0.72 to 1.09 s |

Known and left: five places are wider than 2.8 s and two hold one point more than two jumps off their level, each because one
to ten stray one-way points were joined to the place they are beside (listed in `docs/runs/3.1/places/table.md`).

**The map as a graph at three levels** (decided W-114; to be built, `BACKLOG.md` B-25). The owner: "it needs to be basically a
graph not just a static list of places, it's a dense representation of the map"; of the areas: "yes, this makes sense. And he
should have knowledge about what is in an area, item weapon ammo health, etc."

| Level | What it is | A map | Built |
|---|---|---|---|
| Standing points | The route graph's points, each with its 24 spot facts (section 7a) | Hundreds (652 live on aerowalk) | Yes (W-095) |
| Places | Points grouped by the rule above | 22 to 64 | Yes (`game/places.py`, W-104, W-107) |
| Areas | Places grouped by the same merging carried further | About 5 to 10; the count is not set: drawn on the ten maps for the owner's look before anything reads them | No |

- **A table of pairs between places** (decided W-114; it replaces this page's proposed column "its neighbours, and how exposed
  it is to each"): for each pair of places, the seconds of way each direction (each its own number: a drop one way can be a
  climb the other), the share of one seen from the other, the height difference. The brain and the head read it as numbers on
  each pair when the place rows look at each other. **The same table between areas.** Built today: which places touch on foot
  (`adjacent`) and the share of point pairs across two places that see each other, both ways counted together (`shares`),
  both in `game/places.py` `describe` (`:194-216, 294-319`); the seconds each way, the height difference and all of the areas'
  table are to be built.
- **An area row holds what lies in it:** the items, weapons, ammo and health in it, and its places' facts gathered. This is map knowledge, fixed per map and made once with the areas, like the spot facts (the owner, W-114: "this is part of the map knowledge directly"); the state of those items now (up, taken, seconds until back) reaches the area through the item rows, which name their area. **Each place
  row and each item row says which area it is in** (section 3).
- **The brain says where the enemy is at both levels:** the area, then the place within it (`BRAIN.md` section 5).
- **The head chooses over places; it never chooses an area first** (decided W-114). Its "where" over the place rows still opens
  in 3.2 (W-083); the area rows are context to it, as the place rows are in 3.1.
- **How the hands read the graph (decided W-114, the owner 12-10: "map knowledge bit looks excellent, I approve"):** only the
  row of the place he stands in and its neighbours'. This replaces W-083's "in 3.1 the hands read no place row" (below).

| Column | Holds | Read by in 3.1 |
|---|---|---|
| Where: the centre from him, the route's seconds and next step | From `ways_between` to the centre's standing point | Brain, head |
| He stands in it; he believes the enemy is in it | From his place and his believed place | Brain, head |
| The spot facts over its points: the mean and the best of each, where a fact's "best" is stated fact by fact: for the ways, the quickest; for hazard (22) the nearest hazard and for "seen from" (24) the most seen, the worst case (W-110, the review's F-10; today every fact but the seven ways takes its largest value as best, hazard and "seen from" included, `game/spot_facts.py:108-110`) | Section 7a | Brain, head |
| Which area it is in (W-114) | The areas, to be built | Brain, head |
| Its pairs with every other place: the seconds each way, the share seen, the height difference (W-114) | The pair table above | Brain, head, as numbers on each pair where the rows look at each other |

An area row has the same kind of columns gathered over its places (where, he stands in it, he believes the enemy is in it,
the spot facts' mean and best), what lies in it, and its pairs with every other area.

No number in a row says what a place is worth. The brain adds: the enemy is here now; he passes within 1, 2, 4 seconds.

**In 3.1** the brain reads the place and area rows and answers per row; this replaces its 24-way zone answer. The head reads
them among its rows as context. Nothing is weighed over them and the hands do not see them: that opens in 3.2 (decided W-083).

## 7a. What a spot is like: the spot facts (decided 12-09, `WORKLOG.csv` W-094)

The owner: "A good player knows the maps inside and out so this is not cheating, it's just preloading a dense summary of the
map in a format he can use." In place of the old map reader (16 learnt numbers a 64-unit cell on two height layers), every
standing point of a map's route graph gets 24 named facts, computed once a map from the route graph and the map's geometry and
kept in the data folder. They are the same every game. Each has a test of what it holds (rule 8).

"Sees" below: a clear line, by the sight's own trace, from standing eye height at one point to the middle of a standing player
at the other. **To use the game's distances** (W-110, the review's F-10): the game's player sight ends at 4,000 units
(`game/game_senses.py:112`) and its item sight at 1,500 units, the line ending 24 units short of the item
(`game/game_inputs.py:65-72`); the spot facts today trace to 8,192 units (`SIGHT_FAR`, `game/spot_facts.py:37`) and to the
item's own place. Changed with the facts' next build; the test of each fact states its "best" by hand, not from the code's
list (today `tests/tables/test_spot_facts.py:129` reads the code's own `BEST_MIN`).

| # | Fact | Holds |
|---|---|---|
| 1 | Height | Its height's rank among the map's live standing points, 0 to 1 |
| 2 | Height over what it sees | Its height less the average height of the points it sees |
| 3, 4 | Openness | The clear distance at 16 level bearings from eye height: the average, and the shortest. A ray that meets nothing (it has left the map through a gap) ends where it leaves the map's bounds; the sky stops a ray as a wall does |
| 5 | Ceiling | The clear distance straight up, ending at the map's top bound where it meets nothing |
| 6, 7 | What it sees | The share of the map's standing points it sees within lightning reach (768 units), and beyond it |
| 8 | Longest line of sight | The farthest standing point it sees |
| 9, 10, 11 | Sees the big items | It sees the mega's pad; the red armor's pad; the share of the yellow armors' pads it sees |
| 12 | Cover | Over the points within 1 second of way: the average share of what this point sees that they do not see |
| 13 | Ground in reach | The number of standing points within 2 seconds of way |
| 14 | Ways off | The number of different first steps among its shortest ways to every point more than 3 seconds away |
| 15 | A jump pad or teleporter in reach | One lies on a way within 2 seconds |
| 16 to 21 | Travel | The seconds of way to the mega, the red armor, the nearest yellow armor, and the nearest rocket, rail and lightning pads |
| 22 | Hazard | The distance to the nearest place that hurts or kills: lava or slime, or a ledge's edge, a place beside a floor where he can step off into a fall straight down that lands more than 256 units lower (the shortest drop the game's fall damage hurts) or leaves the map (a death). Open air with no floor beside it is not a hazard; dead standing points as such do not count; none on the ten maps holds a kill volume. A fall into water or onto a no-damage surface is not a hazard once the game's fall damage honours them (`BACKLOG.md` B-16, decided W-100; today `fall_drop` counts every drop of more than 256 units, W-110) |
| 23 | Spawn | The seconds of way to the nearest spawn point |
| 24 | Seen from | The share of the map's standing points that see it |

**Where they go:** on his own standing point (flat), the enemy's believed point (the enemy row), each item row, and each place
row (the average and the best over the zone's points). They are looked up by row; nothing is stored a frame. Which point sees
which is kept beside them, for later rows (what a place sees of the enemy's likely ways).

**Later, from 3.2:** the brain reads these with the state of the game and answers on each place row what is likely to follow
there; the head gives the places shares. The facts are fixed, the forecast changes with the game, the weight is his choice.

## 8. What stays flat, and what leaves

**Flat groups the student keeps** (one row a seat, as today): his own body and movement; the walls, floor, sight rays, cover and
hazards; the hits; his keys and fingers; the sounds and hearing (the latest of each, with "coming or going"); the enemy's
frame-by-frame aim inputs (section 4); the teleporter, jump pad and spawn points near him; his
place on the map and his height; the clock and score; the share of the game left and his own noise. The clock, score and game
left go to the head and brain only. **Declared without the inputs that never change or repeat another** (W-110, the review's
F-13; rule 7): "zoomed in" (column 263, always 0 for a network seat) and "zoom finger free" (265, always 1), and column 512,
a second copy of column 217 ("damage he dealt the enemy since the enemy's spawn") (`SPEC.md`). The teacher's 907 stay as they
are inside `teacher/`.

**Leaves, with the count of today's inputs:**

| What | Inputs | Why |
|---|---|---|
| The item slots: items, more items, small items, routes, since he took each item, the yellow timers, the big items' part of memory | 49 + 20 + 105 + 7 + 13 + 4 + 4 | Now the item rows |
| weapons, lead, grenade arc | 26 + 6 + 6 | Now the weapon rows |
| The rocket's extras | 24 | Now columns of the weapon rows, made on the rocket's row (section 5; W-114) |
| projectiles | 90 | Now the projectile rows |
| intention; fight options | 16 + 20 | The teacher's target and its fight options; the student has neither |
| where the brain expects the enemy | 13 | Its yaw is converted twice; the student reads its own brain (decided W-083) |
| The believed place at the row's end (columns 903 to 906) | 4 | No first layer of the teacher reads them; they feed its trainer's guessing lesson and rule fade (`teacher/train/inputs_30d.py:5-6`). The enemy row holds the believed place (W-110) |
| The pros' numbers in "his place on the map" | 8 of its 9 | Made from the pros' choices (decided 12-05) |
| Left-hand stamina | 1 | The key budget (decided W-083) |
| jump ahead, blind-shot places, holding places | 5 + 72 + 56 | The teacher's only |
| The map reader | 32 | 16 learnt numbers a cell on two height layers, from a picture-reading network of the first repository. Replaced by the spot facts (section 7a; decided W-094) |

## 9. The truth the brain is taught, per row

The brain's page decides the lessons. This lists what the game can already give, so the page can be written.

| Row | Lesson | In the game today |
|---|---|---|
| Item | The true seconds until it is back | Yes, for every item (`item_up`, `item_t`) |
| Item | The enemy's true seconds of way to it | For the mega and red only (`_race_cols`); every row is a lookup in `ways_between` |
| Item | Who takes it next, and when | For the mega and red, 90 seconds back (`_ctl_step`); for every row it is new |
| Enemy | His true place, speed, health, armor, weapon in hand, weapons owned | Yes (`aux`, `_trk_cols`); health and armor today only as a band of their sum |
| Enemy | Where he is 1, 2 and 4 seconds on | In the trainer, from the rollout's later frames |
| Enemy | The fight: who dies first within 5 seconds of a contact | Yes (`_fight_step`: `FIGHT_H` 5.0, `FIGHT_PRE` 1.0). The damage each way over those 5 seconds is new |
| Place | He is truly in this zone | Yes (`en_zone`) |
| Area | He is truly in it (W-114) | New: from his true place and the areas, once built |
| Place | He passes it within 1, 2, 4 seconds | In the teacher's tracker, trainer side |

Leaves: "what the enemy goes for" as the teacher's target number (`en_target`), and the landmark nearest him (`en_near`).

## 10. Costs and things not yet known

- **Speed.** The tables are made for about 10,000 seats a frame. The item rows' slow facts (belief, route seconds, worth) do not
  change frame to frame; making them at the head's tick and only the directions every frame is the obvious split. Not decided
  here: a worker measures the plain version first.
- **Memory.** The trainer stores every seat's inputs for a 384-frame rollout. Tables of 50 + 1 + 9 + 64 + 24 + 8 rows are
  several times today's 907 numbers a frame. The events and places change slowly and need not be stored every frame. For the
  trainer's page; the limit that matters is the 143 GB commit limit.
- **The pair tables** (section 7; W-114): up to 64 x 64 pairs of places a map and those of its areas, a few numbers each,
  fixed for the map: made once with the places and never stored a frame. What they add to the attention's time, a number on
  each pair the rows look across, is measured when the brain is built.
- **The weapon traces** (section 5): to be measured when the game side is built. The events a minute are measured (section 6).
- **The event list is stored once a rollout a seat,** not a frame: its reader gives the reading at every moment of the rollout from one pass. This holds because no row is rewritten and no column changes with time (W-113): a row the rollout's later frames wrote is masked at the earlier moments by the time he knew it.

## 11. The tests this page asks for

- Each column: its own test of what its name says (rule 8), on at least three maps.
- A row is the same pad on every frame of a game; the flag is 0 exactly for the rows a map does not have.
- With the tables made, the old groups are bit for bit what they were (the replay of `tests/replay`).
- An item row's belief is the old belief's number wherever the old one exists.
- With only the gauntlet usable, the weapon rows show it owned, full and ready (the test decided in W-042).
- The map's graph (W-114): every place lies in exactly one area; each item row and place row names the area it lies in; an
  area row holds exactly the items that lie in its places; each number of the pair tables is what its name says, on three
  maps (the seconds each way against `ways_between`, the share seen against the points' sight, the height difference).
- A heard pickup (W-114): it sets the named item's row and writes its event row with one believed time, equal to the bit in
  both; a pickup he neither sees nor hears changes neither.
- The enemy's weapon (W-114): it is in the head's and hands' inputs while he sees him, and no event row holds it after a
  meeting opened unseen.

## 12. Decided by the owner, 12-09 (`WORKLOG.csv` W-085)

1. **Ammo boxes are item rows.** His condition: "we need to be careful so that the number of inputs doesn't blow up here".
   Held by: a limit of 64 item rows (the largest map has 61 items before grouping); the count of rows a map and of numbers a
   frame printed by the build and written into `SPEC.md`; the rollout's time and memory measured before the game side is
   accepted (section 10).
2. **Bubbles and shards are a row a group.**
3. **Dropped weapons are item rows; projectiles are a table.**
4. **The event list as written** (section 6), and the count of events a minute on 3.0d's games is a go (W-086).
5. **The places are the existing zones.** (Changed 12-09, W-093: the two held-out maps are dropped; the copy below was made in
   W-087 and is unread.) The two held-out maps' zone files are copied into this repository's data folder from
   the first repository.
6. **The weapon rows carry the reach and the enemy's believed distance against it.**

Still his, later: the measurement of the weapon traces' cost, when the game side is built.

### The size of what he reads (estimates from this page's column lists; exact when the columns are declared)

| | Today | The student |
|---|---|---|
| Kinds of input the network has weights for | 907 | About 470: about 325 flat, and a row's columns once a table (items about 20, the enemy about 35, weapons about 38 with the rocket's extras (W-114), events about 25, places about 14, projectiles about 12; the areas' and the pair tables' columns not yet counted) |
| Numbers a frame, every table made every frame | 907 | About 3,500 (items up to about 1,000, events about 6,400 at 256 rows, stored once a rollout a seat and not a frame, places about 340) |
| Numbers a frame, events and places and the head-only columns made at the head's tick | 907 | About 1,650 |

A row more is no weight more: rows of a kind share their weights.
