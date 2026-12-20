# 3.0h: the rocket-and-rail opponent (scope, not decided)

**Status: a scope for the owner, 2026-12-15 (`WORKLOG.csv` W-212). Nothing decided past his words below; nothing built.**

## The owner's words

"Why not just freeze the main bot and train the rocket+rail specialist now. We could try letting the specialist 'cheat' by having
infinite ammo and always spawning with both weapons, then this trained specialist gets put in the pool as an opponent. We should
have one each for rockets+rail and rail only. Scope that out for me, we'll start by training the rockets+rail specialist."

## What it is

A second network, trained in a run of its own before 3.0h, whose only opponent is 3.0d's end, frozen. It spawns with the rocket
launcher and the railgun, never runs out of ammo, and cannot hold lightning or plasma. Its pay is the game's usual pay: damage,
frags and the win judge. When it is done, its save goes into his league as a fixed opponent and plays with its kit there, because a
save carries its own per-player settings into every seat it plays (rule 10). Then the same run again with the railgun alone.

It is the "exploiter" of AlphaStar's league (Vinyals et al., 2019): a player trained only against the main player, to find what
beats him. Here what it can find is limited to rockets and rail.

## What exists in the code (read for this)

| Needed | What is there | File |
|---|---|---|
| A seat spawning with a set of weapons | A per-seat weapon set for a round: `load_sets[i]` replaces the spawn's weapons, with full ammo | `game/game_setup.py` 177-181 |
| Never running dry | Fire takes one round a shot for every seat; the scripted fighter gets 3 times the ammo, nothing has infinite | `game/game_weapons.py` 390, `game/game_setup.py` 186 |
| Not taking lightning or plasma | Every seat takes every weapon and its ammo on touch | `game/game_step.py` 228-242 |
| Not pressing a weapon it cannot hold | The weapon-key mask: a key for a weapon not owned is never drawn | `WEAPON_KEY_MASK`, `teacher/torch_policy.py` |
| Not heading for the lightning pad | A target that leads nowhere for the whole round is never drawn (`ABSENT_TARGET_MASK`), today by the map only | `game/game_targets*.py` |
| Its settings travelling with it | Per-player settings: the `[player]` block, written into each save, read back for each league save and sent to its seats (`seat_block`) | `teacher/train/setup_league30.py` 108-115, `pre_rollout30.py` 109-120 |
| Training against one frozen opponent only | Half of each worker's matches are self-play, fixed in the code; the other half are league matches, whose opponent is drawn from snapshots or, at `anchor_p`, the fixed anchors | `teacher/train/setup_league30.py` 127-128; `settings/train30.toml` `anchor_p` |

A known fault touches this: fourteen per-player settings still apply to every seat of a worker at once (`BACKLOG.md` B-9; the
trainer prints "block values shared across seats"). The kit must apply to its own seat only, and be tested so.

## What has to be built

**In the game**
1. **The trip pay deleted** (decided, W-210). Without that, a seat lacking lightning is paid for the run to a lightning pad it
   cannot take.
2. **The kit, three per-player settings** (in the `[player]` block, so they are saved with the network and play in every seat it
   holds):
   - `KIT_WEAPONS` (empty: the normal game; "RL,RG"; "RG"): the seat spawns with these weapons at full ammo every life, and in a
     round started from a pro's recorded moment its recorded weapons are replaced by them.
   - `KIT_AMMO` ("normal" or "infinite"): infinite means a shot of a kit weapon takes no ammo.
   - Weapons outside the kit are never taken: the seat walks over their pads and dropped weapons without picking them up, so the
     other player can take them. Its machine gun and gauntlet stay, as every spawn's.
3. **What follows from the kit, per seat:** the weapon-key mask (already follows from what it owns); the pads it cannot take marked
   as leading nowhere, so its item picker never draws them; the win judge's respawn counted with the kit (the judge takes a dead
   player as a bare respawn, so without this every respawn pays the kit seat for "getting" its weapons back).
4. **Readouts for the kit seat:** each weapon in hand, by distance; shots a minute; hit rates; frags by weapon; deaths by the
   enemy's weapon.

**In the trainer**

5. **A setting for the share of league matches** (today half, fixed in `setup_league30.py`): for this run every match is the
   learner against the league.
6. **The league of this run:** one anchor, 3.0d's end, under its own settings; `anchor_p` 1; no snapshots of the learner.
7. **The parts of 3.0g off for this run** (its run file): copies, the credit, the truth-seeing critic. The aim label: see question 4.
8. **The start:** a copy of 3.0d's end with the kit in its `[player]` block (`make_start`).

**Checks**

9. The kit network against 3.0d's end, 200 games every 20 updates (rule 21), with the readouts of item 4.
10. Before 3.0h uses it: his league loads a kit save and plays it in its seat with its kit, the other seat unchanged.

**Tests** (rules 8 and 20): a kit seat spawns with its kit every life and in a pro's start; it never runs dry with infinite ammo;
it never takes lightning or plasma, and the enemy does; the other seat of the match is unchanged (B-9); with the kit empty the
game is the same to the bit ("off = identical"); the start script's dry run; two updates at full size.

## What can go wrong

- **It never learns to beat 3.0d.** It starts as 3.0d's network denied the weapon it plays 80% of the time. In 3.0e, rockets rose
  over tens of updates in rounds without lightning, and rail never came. A weak specialist in his league is worse than none: it is
  another lesson that lightning beats rockets and rail. Shown by its record against 3.0d's end and its rail and rocket frags.
- **Infinite ammo teaches a player no person can be.** Endless rockets at a doorway; no need to fetch ammo or the rail pad. He
  learns to beat that. Shown by its rockets a minute against a person's; the fallback is `KIT_AMMO` "normal".
- **Beating it does not make him use rockets and rail.** He may answer it by closing faster with lightning, or by avoiding sight
  lines. What it does is make lightning-only play lose; the rest of 3.0h has to make rail and rockets good for him.
- **It is a best answer to 3.0d's end only.** 3.0h's main player moves away from 3.0d; the specialist does not follow. A second one
  can be trained later against a 3.0h save.

## Questions for the owner

1. **Can it take the lightning gun and plasma to keep them from 3.0d, or never?** Taking them puts lightning in its hands. My
   recommendation: never; it walks over them and 3.0d keeps its lightning, which is the fight it has to learn to win.
2. **Infinite ammo, or full ammo at every spawn and the pads as normal?** You asked to try infinite: it is the start, with the
   rockets-a-minute readout to show if it plays as no person could.
3. **Its machine gun and gauntlet:** kept, as every spawn has them. My recommendation: kept.
4. **The aim label:** off (3.0d's trainer, the usual pay only: the steadiest set-up, the aim's protection is not fixed yet), or on
   for the rail. My recommendation: off.
5. **The frozen main player:** 3.0d's end, the control and 3.0h's start. My recommendation: 3.0d's end.
6. **How long, and when it is ready:** a number of updates or hours, read by its record against 3.0d's end. Whether it goes into
   his league is your word after its last check.
