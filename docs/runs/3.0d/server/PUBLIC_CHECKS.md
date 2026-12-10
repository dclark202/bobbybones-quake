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

# The faster brain: image `qlbot:4777141` checked on the PC (2026-12-10, `WORKLOG.csv` W-S03)

Run by an Opus worker on the owner's word of 2026-12-10 ("Build this, again be careful to do this in a worktree and leave the 3.1
discuss as is"), in the worktree of branch `server-public`. Not deployed: nothing touched the Chicago server.

## What changed (commit 4777141)

| Change | Where | What it does |
|---|---|---|
| The draw without its log-probabilities | `teacher/train/draw30.py` `frame(log_probs=False)`; `checks/torch_seats.py` | Step 6 of the frame's draw (every output's log-probability, read only by the trainer) is not computed where nothing reads it: the checks' and the server's one player (`TorchSeats`; the readouts and the server read none). The trainer keeps it (the default) |
| The network's step traced | `checks/torch_seats.py` `TracedStep`; `server/seat.py` (`TorchSide(..., trace=True)`) | `net.step` as a TorchScript trace (`torch.jit.trace`, not frozen), on the server only (the checks and the trainer play the eager step). On a game's first 80 frames the eager step plays and the trace runs beside it on the same inputs, its logits, memory and the movement part's add compared to the bit; one difference drops it for good. Every later call reads the choices the trace holds as fixed (the rule fade's g, the brain token's gate, the attention's kept rows and embedding path, the turn's opening, the holding places' mask, the layouts, the inputs' shapes and types, grad and inference mode); one not as it was drops it for good. Both are said in the brain's log. On the server none of them changes after the save is loaded (only the trainer sets them). Not at load: `DEVIATIONS.md` 8 |
| Inference mode | `server/brain.py` (each frame and the mind view's line), `server/check_inputs.py` (each replayed frame) | `torch.inference_mode`: torch keeps no record for gradients |
| The fast draw | `runtime/fast_dist.py` `FastCat.sample` | One row on the CPU with a generator: argmax(p / q), q from Exp(1) out of the same generator, which is how `torch.multinomial` draws one sample, without its argument checks. Checked once a process against `torch.multinomial` itself (2,000 distributions); a torch that draws otherwise turns it off, said on the standard error. Several rows, the card and the trainer's global stream stay on `torch.multinomial` |
| The small items' fixed facts | `game/game_senses_hunt.py` `_sm_facts` | Each place's point, kind, members' respawn times and item numbers worked out once a map (again when the map's items are other objects) |

Tests (`python -m tests.server.test_fast_paths`: 25 checks in its process and 12 in its three children, 0 failures on the PC; the parts that need no git, 22 checks, 0 failures in
the image under torch 2.7.1+cpu): the switch off skips step 6 (no distribution made twice, no log-probability asked) and changes no
action, key, lean, score or random stream, on 60,000 seats and on the server's shape with the movement-and-aim part; the trace plays
after its 80 checked calls and its next 120 answers equal the eager step's to the bit, it reads the network's own weights, a difference
while checked drops it, the brain token's gate changed drops it; the fast draw equals `torch.multinomial` on 52,000 draws of the 13
outputs' sizes with the generators equal after; the small items' inputs with the facts held equal those with the facts afresh on 300
frames of Blood Run, Aerowalk and Campgrounds. The suites that touch the changed files: `tests.server.test_seat` 0 failures,
`tests.server.test_plugins` 0 failures, `tests.d30.test_draw30` 0 failures, `tests.d30.test_hold_mask` 0 failures, the names' suite
(`python -m tests.names`, the twelve 3.0d name tests in it) 3,198 passed, 1 skipped, 6 expected failures, 0 failed.

## Equal to the bit, every map

Each recording replayed through `ServerGame.frame(snapshot, forced=the recorded actions)` twice: in the live image `qlbot:7de29d0` (the
code of commit 46ec1e8) as its brain ran, and in `qlbot:4777141` under inference mode as its brain runs. Compared every frame: his 907
inputs, his 145 output scores, the hands' memory (512), the brain's state (256), all to the bit, and the actions his own draw made before
the recorded ones were played. The recordings: the check game of W-S01 on Blood Run, the new check game below, and a short game against
the Nightmare bot on each other map of the pool (`server/config/mappool_lab_duel.txt`), recorded by the new image on an unlisted port
(27972).

| Map | Recording | Frames | Inputs, scores, memory, brain's state, drawn actions |
|---|---|---|---|
| Blood Run | 20261210-023801 (W-S01's check game) | 13,313 | all equal |
| Blood Run | 20261210-163255 (this check game) | 13,313 | all equal |
| Aerowalk | 20261210-163939 | 4,000 | all equal |
| Lost World | 20261210-164211 and 20261210-164510 | 1,289 and 4,017 | all equal |
| Sinister | 20261210-165036 | 4,000 | all equal |
| Furious Heights | 20261210-165308 | 4,000 | all equal |
| Battleforged | 20261210-165542 | 4,000 | all equal |
| Campgrounds | 20261210-165809 | 4,000 | all equal |
| Hektik | 20261210-170035 | 4,000 | all equal |
| Toxicity | 20261210-170306 | 4,000 | all equal |
| Cure | 20261210-170539 | 4,000 | all equal |

64,932 frames, 0 differences. On every replay of the new image the trace was on after its 80 checked frames.

## The time a frame, one CPU

W-S01's Blood Run recording, 13,313 frames, each image on one PC core (`--cpus=1 --cpuset-cpus=2`), nothing else of the check running,
two runs each in turn (old, new, old, new), the whole `ServerGame.frame` timed:

| | Median | Mean | 99th percentile | Over 15 ms |
|---|---|---|---|---|
| `qlbot:7de29d0` (live) | 9.99 and 10.36 ms | 10.39 and 10.77 ms | 14.04 and 14.48 ms | 0.16% and 0.62% |
| `qlbot:4777141` | 8.48 and 8.15 ms | 8.91 and 8.59 ms | 12.61 and 12.16 ms | 0.03% and 0.03% |

The median 1.5 to 2.2 ms less a frame (15% to 21%). The Chicago server's core is slower than the PC's (W-S01: 18.1 ms median there
against 12.4 ms on the PC); its own numbers come only from a spar there.

## The image and its checks

| | |
|---|---|
| Tag | `qlbot:4777141`, built by `server/start.sh`'s own build path from commit 4777141, the tree's code clean |
| Size, id | 3,660,370,265 bytes unpacked; `sha256:8b989c075a94227c24e67c1019ac47b0228f9ecc5786f91943303b809d992ba5`; label `commit=4777141` |
| Interpreter | Python 3.12.7, numpy 2.0.2, scipy 1.13.1, torch 2.7.1+cpu |
| Backup | `T:\qlbot2_backup\2026-12-10_server_3_0d_fast\` (`qlbot_4777141.tar.gz`, 1,336,411,243 bytes, `gzip -t` passed; `image_id.txt`) |

The check game: `DATA_ROOT=<main checkout>/data DATA=<scratch>/s03/data_bloodrun NAME=qls03_bloodrun PORT=27972 NO_HELPERS=1
DUEL_OPP=bot DUEL_BOT_SKILL=5 BOBBY_RECORD=1 bash server/start.sh bloodrun`, the time limit set to 5 minutes after the match began.

| Check | Result |
|---|---|
| (a) settings (`server/check_settings.py --commit 4777141`) | **0 differences**: 57 per-player names, 39 seat-0 values, 14 delays / network / target-rule checks (dice memory 127 ms, keep share 0.821313); the image's 215 code files equal commit 4777141's |
| (b) inputs (`server/check_inputs.py` in the image, recording 20261210-163255_bloodrun) | 13,313 frames replayed in 117 s: **12,074,891 of 12,074,891 inputs equal to the bit**, 0 frames with a difference, his output scores' largest difference 0 |
| (c) a real game (`server/check_game.py`) | **12-0 to Bobby** by the game's own table (`player_stats`: kills 12, deaths 0, damage dealt 2,112, taken 1,285; lightning gun 910 shots, 357 hits, 39.2%, 12 kills), 299 s. A minute on average: the enemy in his view 13.7% of frames, firing 13.7%; lightning gun in hand 92%. Error lines: 0 in `duelbot.log`, 0 in the container's log (434 lines); the check's one hit is the brain's line "closed after 13313 frames, 0 errors" |
| The brain's time a frame (`brain_bloodrun.log`) | median 8.72 to 9.40 ms, 99th percentile 12.10 to 13.14 ms; the longest 249 ms in the first 2,400 frames (the start, the trace made and checked) and 211 ms in the next 2,400 (while two replay containers were being started on the PC), at most 18.37 ms after |
| The plugin's whole frame (`timing.txt`, 5 lines) | median 9.20 to 10.04 ms, 99th percentile 12.81 to 14.82 ms, over 15 ms 0.3% to 0.9%, over 25 ms 0.0% to 0.1% (before, 7de29d0's check with another server beside it: median 12.77 to 13.17 ms) |
| The public outputs | `timing.txt`: 5 lines, all in the live format (`tests/server/test_plugins.py`'s pattern); the session's `events.jsonl`: 162 `pickup` events, 2 `player_stats` (the end table, `warmup` false, `version` "3.0d"); `mind.jsonl`'s first line the meta line, `"version": "3.0d"`, `"note": "duel_gru_3_0d"` |

## Found on the way: Lost World breaks the brain on this data, in the live image too

On Lost World the brain asks for the ways table `ways_between/lostworld_legs_1272_b3febd52.npz`; the data folder (the main checkout's
`data/game`, and the same 33 tables copied to the public server) holds only `lostworld_legs_1272_305812e1.npz`. The game then makes the
table and tries to save it into the data folder, which every server mounts read-only: the frame fails (`OSError: Read-only file
system`), it took over a second, the plugin stops the brain and starts another, and that one fails the same way when the table is next
needed. In 8 minutes the check server's brain was restarted 22 times (its games 7 to 4,017 frames). The live image `qlbot:7de29d0` does
the same (a probe of 100 s on port 27974: 5 restarts, the same file named). Not changed here: it is the game's data, not this brief's;
whether the public server shows it on Lost World is to be read from its `brain_lostworld.log`.

## The board's cron jobs

`private/board/install.sh` (git-ignored) already writes both board jobs under the idle scheduling class, nice 19 and the idle I/O class
(`chrt -i 0 nice -n 19 ionice -c3`), and they start no process outside that tree (no `docker` in `sync.sh` or `publish.sh`): nothing
was changed. The cron text, unchanged:

```
SHELL=/bin/bash
*/5 * * * * root chrt -i 0 nice -n 19 ionice -c3 /root/board/sync.sh
2-59/5 * * * * root chrt -i 0 nice -n 19 ionice -c3 /root/board/publish.sh
```
