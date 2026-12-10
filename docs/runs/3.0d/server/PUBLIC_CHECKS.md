# The public server's image: the checks on the PC (2026-12-09)

Run by an Opus worker on the owner's decision of 2026-12-09 (3.0d goes on the public US Chicago server; one image for the local play
test and the public server; the EU server is gone). The checks are SERVER.md's three, on the image built from branch `server-public`'s
last commit of the image's code, plus the public server's own outputs. Nothing here touched the Chicago server; the deploy script is
private (`private/deploy.sh`, git-ignored).

## The image

| | |
|---|---|
| Tag | `qlbot:7de29d0` (commit 7de29d0: `server/start.sh` runs from a copy of itself on a server with no checkout, `PASSWORD`; the code before it is 1878125's) |
| Built by | `server/start.sh`'s own build path (`git archive` of the commit's `game settings teacher checks runtime server` into `docker build -f server/Dockerfile`), the tree clean |
| Size, id | 3,660,353,329 bytes (3.66 GB unpacked); `sha256:b6664c81c926549ac5e2ddd27b249af09e7aeba75db70b782e442b6d4c89acd9`; label `commit=7de29d0` |
| Interpreter | Python 3.12.7, numpy 2.0.2, scipy 1.13.1, torch 2.7.1+cpu (the brain's own report) |

A first build of 1878125 played a trial game the same way before `server/start.sh` changed; its numbers are not used here.

## The check game

```
DATA_ROOT=<main checkout>/data DATA=<scratch>/pubcheck2/data NAME=qlpubcheck2 PORT=27974 NO_HELPERS=1 \
  DUEL_OPP=bot DUEL_BOT_SKILL=5 BOBBY_RECORD=1 bash server/start.sh bloodrun
docker exec qlpubcheck2 python3 /qlbot2/server/rcon.py "set timelimit 5"
```

Blood Run, Bobby against the game's Nightmare bot (Sarge, skill 5). The match began by itself (two bots ready) before the time limit
was set, so as in SERVER.md his clock read a ten-minute game. The container was removed after the checks.

## Results

| Check | Command | Result |
|---|---|---|
| (a) settings | `python server/check_settings.py --data <data> --save <save> --map bloodrun --commit 7de29d0` | **0 differences**: 57 per-player names, 39 seat-0 values, 14 delays / network / target-rule checks (dice memory 127 ms, keep share 0.821313, react 4 / notice 7 / the enemy's speed 4 frames); the image's 215 code files equal commit 7de29d0's, none of the commit's missing |
| (b) inputs | in the image: `docker run --rm --entrypoint python3 ... qlbot:7de29d0 /qlbot2/server/check_inputs.py --data /tmp/practice --save /save/policy.pt --tag 20261210-023801_bloodrun` | The whole recording of the check game, warmup included: 13,313 frames (7 files), replayed in 150 s. **12,074,891 of 12,074,891 inputs equal to the bit**, 0 frames with a difference, his output scores' largest difference 0 |
| (c) a real game | `python server/check_game.py --data <data> --session 20261210-023807_bloodrun_spar --container-log <file>` | **18-1 to Bobby** by the game's own table (`player_stats`: kills 18, deaths 1, damage dealt 2,932, taken 1,847; lightning gun 1,206 shots, 485 hits, 40.2%, 17 kills), 299 s; by the deaths the plugin saw 18-1, damage 2,927 / 1,847. A minute on average: the enemy in his view 21.8% of frames, firing 21.3%; lightning gun in hand 92%. Error lines: 0 in `duelbot.log`, 0 in `minqlx.log`, 0 in the container's log (436 lines); the check's one hit in the brain's log is its line "closed after 13313 frames, 0 errors" |

The brain's time a frame (`brain_bloodrun.log`, a line every 2,400 frames): median 12.38 to 12.56 ms, 99th percentile 16.48 to 17.20
ms, the longest 209.69 ms in the first 2,400 frames (the start) and at most 20.90 ms after. The plugin's whole frame (`timing.txt`, 7
lines): median 12.77 to 13.17 ms, 99th percentile 16.65 to 19.01 ms, over 15 ms 8.2% to 16.1%, over 25 ms 0.0% to 0.2%. These are the PC's
numbers (another server, `qlduel_v30d`, ran beside it); the Chicago server's are measured by the deploy's spar.

## The public server's outputs (the check game's data folder)

| Output | Found |
|---|---|
| `timing.txt` | 7 lines, all 7 in the first repository's live format (the pattern of `tests/server/test_plugins.py`), one Bobby, 2,400 frames a line |
| `events.jsonl` (the game's session) | 153 `pickup` events (item and taker); 2 `player_stats` events (the game's end table, `warmup` false, `version` "3.0d", no aim field); the warmup's two in `duel_live.jsonl` |
| `frags.jsonl`, `duels.jsonl` | **None written**: the ladder counts only frags and duels between a person and Bobby (`server/plugin/ladder.py`), so a game against the game's bot writes neither. The duel line's version and its missing aim field are checked by `tests/server/test_plugins.py` ("ladder's duel line": version 3.0d, net duel_gru_3_0d, no aim field) |
| `mind.jsonl` | Its first line is the meta line: `"k": "meta"`, `"version": "3.0d"`, `"note": "duel_gru_3_0d"` |

Found on the way: the session's `end` event names the map `battleforged` though the game was Blood Run (it is written after the game's
end loaded the next map; the plugin reads the map's name at the time of writing). `player_stats` lines carry `version` "3.0d" on the
bot's line too (it is the version Bobby played, written on every record).

`tools/board/game_summary.py --data <data> --srv us`: "games: none to do" (no `duels.jsonl`). To see the site's game report fill in,
a probe on a scratch copy: the game's session renamed `_human`, one `duels.jsonl` line written by hand at the game's end (score [0, 18],
version 3.0d), then `game_summary.py`, `board_merge.py --history us` and `board_page.py --history --games --maps --items`:

| The game's summary | The report page's sections |
|---|---|
| positions (1,180 of Bobby, 1,036 of the opponent), 19 frags, 33 items, 80 points of the win chance, the end table (Bobby's only: the opponent's line is a bot's, the summary keeps the person's), the mind (8 parts: ahead, bel, err_timeline, seen_share, sightings, surprises, target, track) | How the game went, Where it was fought, Item control, Frag feed, Weapons, What Bobby was thinking (Tracking the player out of sight, Predicting where the player goes, Reading the player's next item, His most common wrong reads, His error over the game); the board's `index.html` and `history/index.html` with the one game |

## The welcome

`python -m tests.server.test_plugins` (minqlx stood in for; 0 failures) gives the lines a person reads on joining, here with no
shared board loaded:

1. I'm BobbyBones, the learning Quake bot. Here's some commands
2. !map <map> to change maps (!maps lists them), F3 starts a 10-minute game
3. This server has a local leaderboard: see my rank !bobby (!top for the whole board). Every frag between you and me in a game counts
4. Duel record (full games): all versions 0-0
5. See more about the project: github.com/dclark202/bobbybones-quake
6. Join the discord: discord.gg/KpBp9CDUBj (feedback appreciated!)
7. Current bot version: 3.0d (last updated 9 Dec. 2026)

On the public server, read from the code (not seen in a run: nobody joined the check server): the board's `board.json` is there, so
line 3 becomes three lines, "The BobbyBones leaderboard: see my rank !bobby (!top for the whole board). Every frag between you and me in
a game counts", "The leaderboard on the web (updated a few minutes after a game): dclark202.github.io/bobbybones-leaderboard" and
"Games tracked at dclark202.github.io/bobbybones-leaderboard/history, !anonymous to opt out"; line 4 names his version first once
his brain is ready ("Duel record (full games): 3.0d W-L | all versions W-L"); with the QLStats lookup on (`PUBLIC=1`) a person who has not
opted out also reads "I look up your public QLStats rating (your Steam id goes to qlstats.net) to see how strong my opponents are.
!qlstats off stops it."; the last line's date is the deploy's `BOBBY_UPDATED`.

## The game data the brain reads

Traced in the image (an audit hook on every file opened under `/qlbot2data`) while the check game's whole recording was replayed and a
game was built on each of the other nine maps: 151 files of `data/game/repo/` (the maps' `.bsp`, `cells_*.npy`, the walking maps
`nav_*_sim.json` with their `grid_live` and `ways_*` tables, the pros' tables of `sim/`, `sim_runs/judge/judge_v060_wpn.npz`,
`sim_runs/legs_30a.npz`, `docs/runs/2.2/2.2b/items_22b.json`, `docs/pro_rocket_jumps.json`) and `ways_between/` (read during play:
Blood Run's three files were; all 33 files of the ten maps are sent). 184 files, 230,148,664 bytes. Not read by any code of this image:
`places/`, `spot_facts/`, 43 files of `repo/` (0.85 MB); `qsim.dll` and `qsim_fix_b17.dll` are Windows-only. A copy of exactly these 184
files mounted as the data folder: the replay again 12,074,891 of 12,074,891 equal to the bit, and a game built on all nine other maps.
