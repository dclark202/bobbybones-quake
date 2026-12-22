"""The game side of the play-test server (WORKLOG W-081; docs/runs/3.0d/server/SERVER.md): one saved network playing seat 0 of this
repository's game (game/, DuelEnv) whose two seats are filled, frame by frame, from the real Quake Live game, and whose network and draw
are the checks' one player (checks/torch_seats.py: teacher/torch_policy.py's network, teacher/train/draw30.py's draw). No minqlx here: the
plugin (server/plugin/duelbot.py) sends the real game's state each frame (a "snapshot", plain Python values) and plays the command this
returns. The brain process (server/brain.py) runs this under the pinned interpreter (settings/interpreter.toml).

    g = ServerGame(save, mapname)                       the game built under the save's own per-player block, whole (rule 10)
    out = g.frame(snap)                                 one frame: out["cmd"] = (forward, side, up, buttons, weapon (the game's number), pitch, yaw);
                                                        out["pickups"] = [(seat, item class)] taken this frame; out["ms_inputs"] the time of
                                                        observe() (his inputs), out["ms_network"] of the network and its draw, in ms

One frame, in step()'s own order (game/game_step.py), with the real game in place of the phases that move the world:
  his respawn (the game's own _fresh) and every seat filled from the real game (place, speed, ground, view, health, armor, weapons, ammo,
  crouch); step's costs-and-sounds phase's clocks, jumps and teleports heard, the speed history; the trigger phase's shots (the real
  game's: a weapon's ammunition fell), the lightning gun's deafness, reloads, footsteps, hear(), note_noise(), note_shots(); the damage
  phase from the game's counters of damage dealt and taken (taken(): as the simulator books it) (the dodge's marks, pain sounds, the
  damage per member, note_dealt, the flinch, the hit feedback, the keep choice's clocks); the items (back: note_respawn; taken: the
  pickup sound, note_take, note_pickup, his target reached); the dropped weapons and the projectiles in flight; the way's phase
  itself (_step_way_pay: the target given up, the hunt, the holding places); deaths (note_death, the respawn wait) and the game's
  clock and score; the sight-and-hearing phase itself (_step_sight_and_hearing); observe(). Then the network and the draw
  (TorchSeats.frame), and the action phases themselves (_step_take_actions: his legs' switch, walk-and-jump, the fingers; _step_target:
  his target; _step_keys_mouse_and_weapon: his keys, the mouse with its smoothing, the hand's limits and noise, the pad, the weapon key),
  whose result is the command sent to the game.

What the real game does here and the simulator does differently is listed in docs/runs/3.0d/server/SERVER.md ("Differences from
training") and DEVIATIONS.md."""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from server.plugin.ratings import version_of               # noqa: E402 - the version name of a run (duel_gru_3_0d -> 3.0d), the board's one rule

QLNUM = {"rl": 5, "rg": 7, "lg": 6, "mg": 2, "sg": 3, "gl": 4, "pg": 8, "hmg": 14, "g": 1}     # the game's weapon numbers
GAME_SECS = 600.0                                            # a whole game as he trained on them (the game's GAME_LEN; checked at start)


class GameClock:
    """The clock and the score of a whole-games network on a server (first repository plugins/duelbot.py GameClock at 7971acf, as 3.0c's
    server ran it; plain numbers in and out). key ("game", its start) a real game, ("free",) none (warmup); t0 when it began (wall time);
    length the game's limit in seconds; real a real game; ot seconds of an overtime period (0: none)"""

    def __init__(self, key, t0, length=GAME_SECS, real=False, ot=0.0):
        self.key, self.t0, self.length, self.real, self.ot = key, float(t0), float(length), bool(real), float(ot)
        self.src = None
        self.prev, self.tally = {}, {}

    def elapsed(self, now, level=None):
        """seconds since it began: a real game's own clock (level) once it is seen to agree with the time since its start, else the wall clock"""
        wall = max(0.0, float(now) - self.t0)
        if not self.real:
            return wall
        if self.src is None and level is not None and wall >= 1.0:
            self.src = "level" if abs(float(level) - wall) <= 5.0 else "wall"
        if self.src == "level" and level is not None:
            return max(0.0, float(level))
        return wall

    def fed(self, el, extra=True):
        """the seconds of a ten-minute game he is shown at el seconds of this clock (a shorter game is shown as a game's last minutes;
        in overtime its last ot seconds again, period after period; outside a game a clock that holds at the end)"""
        L = self.length
        if self.key[0] == "free" or L <= 0:
            return min(el, GAME_SECS)
        if el <= L:
            return min(max(0.0, GAME_SECS - L) + el, GAME_SECS)
        if self.real and self.ot > 0 and extra:
            w = min(self.ot, GAME_SECS)
            return GAME_SECS - w + (el - L) % w
        return GAME_SECS

    def score(self, pid, raw):
        """a player's score as he is shown it: a real game's own; outside one, counted from this clock's start"""
        raw = int(raw)
        if self.real:
            return float(raw)
        d = raw - self.prev.get(pid, raw)
        self.prev[pid] = raw
        self.tally[pid] = self.tally.get(pid, 0) + (d if d >= -1 else 0)
        return float(self.tally[pid])


def save_block(path):
    """(the save's [player] block nested by part as the settings file has it, the save's statement name, its record) for a save"""
    import torch
    from teacher.train import save30
    ck = torch.load(path, weights_only=False, map_location="cpu")
    _, list_name = save30.statement_of(ck, path)
    rec = save30.record_of(ck)
    block, _ = save30.player_block(rec, list_name)
    return block, ck


def rows_read(side, env):
    """(W-230) whether the server's save reads the weapon side of observe() (game/game_inputs.py observe: the group ROWS_GROUP, the
    weapon rows, the side tables): its statement reads the group, its movement-and-aim part reads the weapon row (a version-2 part:
    draw30's rows and aim points), it plays the side tables (3.0f), or a seat's SIDE_TABLES is on. Nothing else of the server reads
    them (the person's seat flattens his statement; the checks' readouts, which read the rows' aim points, are not played here)"""
    import game_inputs as GI
    return bool(GI.ROWS_GROUP in side.statement.groups or (side.part is not None and side.part.reads_row) or side.f30
                or np.asarray(env.seat("SIDE_TABLES"), bool).any())


class NullSide:
    """The person's seat in the checks' one player (TorchSeats): draw30.frame needs every seat of the frame drawn by a group, and this
    seat is the real game's person, played by nobody here. Scores of zero (every value even odds), no memory, no part, no adds; its draws are
    thrown away (post() gives the row of no keys, no turn, no fire) and nothing of it reaches the game, which fills that seat from the real
    game every frame. Its group's draws are not read (draws_read False, W-230): draw30 does not draw them (its outputs 0); every number
    of his is the same (tests/server/test_server_bugs.py: a recorded game played with and without)."""

    part, r, rfg, rf_read, fight_due, needs_xl, needs_pose, keep_on = None, 0.0, 0.0, False, False, True, True, True
    draws_read = False                                       # (nothing reads its draws: draw30 leaves them out)

    def __init__(self, statement, dims, turn_mid, pitch_mid, device="cpu"):
        import torch
        self.statement, self.dims, self.dev = statement, list(dims), torch.device(device)
        self.turn_mid, self.pitch_mid = int(turn_mid), int(pitch_mid)
        self.last_logits = None
        self.n = 0

    def start(self, n):
        self.n = n

    def pre(self, obs, xl, pose, zmap, kf, absent, dice=None):
        import torch
        n = len(obs)
        return torch.zeros(n, int(sum(self.dims)), device=self.dev), torch.zeros(n, 512, device=self.dev)

    def unread_outputs(self):
        return ()

    def post(self, act):
        n = int(act.shape[0])
        out = np.zeros((n, len(self.dims) + 1), np.int64)
        out[:, 0], out[:, 1], out[:, 3], out[:, 4] = 1, 1, self.turn_mid, self.pitch_mid
        out[:, -1] = -1
        return out

    def fight_scores(self):
        return np.zeros((self.n, 4), np.float32)

    def brain_answer(self):
        return {}

    def legs_logits(self, xl):
        return np.zeros((len(xl), 17), np.float32)


class ServerGame:
    """seat 0: the save, played as the checks play a save (checks/arena.py, checks/torch_seats.py), under the save's own per-player block;
    seat 1: the person (or the game's own bot), filled from the real game. See the module's note."""

    def __init__(self, save, mapname, seed=1, run=None, ways_make=True):
        import settings
        self.save, self.mapname = os.path.abspath(save), mapname.lower()
        block, ck = save_block(self.save)
        self.block = block                                   # (the save's own per-player block, whole: he plays with his own eyes and hand)
        settings.use(settings.DEFAULT, player=self.block)    # (rule 10: every name of his block, the ones the game takes for all seats too)
        self.S = settings.game()
        import duel_env_ffa as E
        from checks.torch_seats import device as device_
        self.E = E
        if abs(float(E.GAME_LEN) - GAME_SECS) > 1e-6:
            raise RuntimeError("the game's GAME_LEN {} is not the server's {}".format(E.GAME_LEN, GAME_SECS))
        self.device = device_()
        self.run = str(run or ck.get("run") or os.path.basename(os.path.dirname(self.save)))     # (the run's folder: the save is mounted alone on a server)
        self.round_secs = float(ck.get("round_secs") or 120.0)
        if self.round_secs < GAME_SECS:
            raise RuntimeError("a network of rounds ({} s): every save of 3.0c's line plays whole games".format(self.round_secs))
        self.nav = settings.repo("data/maps/nav_{}_sim.json".format(self.mapname))
        self.bsp = settings.repo("data/maps/{}.bsp".format(self.mapname))
        self.ck_ahead = dict(ck["ahead"])                    # (the mind view's readout ahead: its layout)
        del ck
        self.side = None
        self.build(seed, ways_make)
        self.warm = self.warm_up()                           # (the trace made and checked, every first call made: on a game of its own)
        self.build(seed, ways_make)                          # (that game thrown away: the game he plays is built again from nothing)
        self.reset_session()

    def build(self, seed, ways_make):
        """(start-up) his game, the person's seat and the driver, built from nothing (a game built before is let go first); the network
        (self.side) loaded with the first build and kept: drv.start gives it a fresh memory, as every new game does"""
        E = self.E
        from checks import arena as arena_
        from checks.torch_seats import TorchSeats, TorchSide
        self.env = self.drv = self.null = None
        import gc
        gc.collect()                                         # (the game before gone before this one is made: one game's memory at a time)
        nav = self.nav
        env = self.env = E.DuelEnv(self.bsp, n_matches=1, seed=int(seed), loadout="all", nav=nav if os.path.exists(nav) else None)
        eyes = self.block["eyes"]
        self.delays = arena_.set_delays(E, env, [(np.arange(2), eyes["REACT_MS"], eyes["ACQUIRE_MS"])])
        flat = {k: v for part in self.block.values() for k, v in part.items()}
        self.block_alike = env.set_seat_block(np.arange(2), flat)    # (both seats: his values; seat 1's are never read for his inputs)
        self.ways = env.ways_ready(make=ways_make)           # (the ways' tables "the enemy" is read on, made or read now: never in a frame;
        #                                                      ways_make False: a table the data lacks is refused, server/check_ways.py)
        env.arena_stack = False                              # (as a check's game, checks/arena.py: one whole game, nothing drawn)
        env.arena_sets = [(E.MG,)]
        env.loadout_p = (0.0, 1.0, 0.0, 0.0)
        env.stack_p = env.near_item_p = 0.0
        env.close_p = 0.0
        env.item_run_p = 0.0
        env.jump_run_p = 0.0
        env.kind_p = (1.0, 0.0, 0.0, 0.0)
        env.bot_p = 0.0
        env.runner_p = 0.0
        env.round_t[:] = 1e9
        env.stag_first[:] = False
        env._game_draw = lambda m_: (env._game_start(int(m_)), True)[1]
        env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))   # (the game's first frame: a whole game begun, as a check's)
        if not (env.game > 0).all():
            raise RuntimeError("the server's game did not begin a whole game")
        env.round_len = env.arena_len = 1e9
        if self.side is None:
            self.side = TorchSide(self.save, device=self.device[0], trace=True)   # (the network's step traced, checked to the bit first)
            self.side.ahead_L = dict(self.ck_ahead)
        self.null = NullSide(self.side.statement, self.side.dims, len(E.TURN) // 2, len(E.PITCH) // 2, device=self.device[0])
        self.drv = TorchSeats([(np.array([0]), self.side), (np.array([1]), self.null)], self.mapname,
                              device=self.device[0])
        env.rows_read = rows_read(self.side, env)              # (W-230: the weapon side of observe() made only where his save reads it)
        self.drv.start(env)
        self.weapons = tuple(E.WEAPONS)
        self.ql_of = np.array([QLNUM[w] for w in self.weapons], np.int64)
        self.idx_of_ql = {QLNUM[w]: k for k, w in enumerate(self.weapons)}

    WARM_EXTRA = 8                                           # (frames the trace plays alone after its check, in the warm-up)

    def warm_up(self):
        """(start-up, before the brain says it is ready) frames of a game of its own played through this game's frame(): the person
        walking up to him, firing the lightning gun now and then, a rocket of his in flight, the map's items up; his view his own command's.
        What it does: the network's trace made and checked to the bit against the eager step on its first TRACE_CHECK_FRAMES calls
        (checks/torch_seats.py TracedStep: one difference and the eager step plays, said in the log), then WARM_EXTRA frames on the trace
        alone; every lazy first call of a frame made (imports, torch's first runs of each shape) and one mind view's line. Its game is
        then thrown away and built again (build): nothing of it reaches the game he plays, whose state is a cold brain's
        (tests/server/test_warm_up.py: a recorded game played by a warmed brain and by one that did no warm-up, equal to the bit from
        its first frame). -> dict(frames, trace, ms)"""
        import torch
        from checks import torch_seats as TS
        E, env = self.E, self.env
        t0 = time.perf_counter()
        cls_of = {}
        for cls, spec in E.ITEM_DEFS.items():
            cls_of.setdefault(tuple(spec), cls)
        items = [(100 + k, cls_of[tuple(d)], *[float(v) for v in env.item_pos[k]], True, 0, False)
                 for k, d in enumerate(env.item_def) if tuple(d) in cls_of]
        p0, p1 = env.state[0, :3].astype(np.float64), env.state[1, :3].astype(np.float64)
        n_ = TS.TRACE_CHECK_FRAMES + self.WARM_EXTRA
        have = ("rl", "rg", "lg", "mg", "g")
        view0, ammo_lg, cmd = [0.0, 0.0], 100, None

        def seat(i, pos, vel, view, weapon, ammo_lg_, buttons):
            return dict(id=i, alive=True, pos=[float(v) for v in pos], vel=[float(v) for v in vel], view=[float(view[0]), float(view[1])],
                        ground=True, health=125 if i == 0 else 100, armor=0 if i == 0 else 50, weapon=weapon,
                        has={w: w in have for w in self.weapons}, ammo={w: (ammo_lg_ if w == "lg" else 10 if w in ("rl", "rg") else
                                                                        100 if w == "mg" else 0) for w in self.weapons if w != "g"},
                        ducked=False, buttons=buttons, up=0, score=0, kills=0, deaths=0, dmg_dealt=0, dmg_taken=0)
        with torch.inference_mode():
            for k in range(n_):
                t = 1000.0 + 0.025 * k
                a_ = min(1.0, k / float(n_))
                q1 = p1 + (p0 - p1) * a_                      # (the person walks up to him)
                v1 = (p0 - p1) / float(n_) * 40.0
                d = p0 - q1
                yaw1 = math.degrees(math.atan2(d[1], d[0]))
                fire = k % 10 < 3
                ammo_lg -= int(fire)
                if cmd is not None:
                    view0 = [cmd[5], cmd[6]]
                w0 = int(cmd[4]) if cmd is not None and int(cmd[4]) in (5, 7, 6, 2) else 5
                ms = [(900 + k // 20, 1, 5, *(q1 + (d * (k % 20) / 20.0)).tolist(), *(d / max(1e-3, np.linalg.norm(d)) * 1000.0).tolist())] \
                    if k % 20 < 10 else []
                snap = dict(t=t, seats=[seat(0, p0, (0.0, 0.0, 0.0), view0, w0, 100, 0), seat(1, q1, v1, (0.0, yaw1), 6, ammo_lg, int(fire))],
                            missiles=ms, items_now_ms=int(t * 1000), items=items,
                            game=dict(state="warmup", t0=None, timelimit_s=600.0, overtime_s=0.0, level_s=None, scoreboard=False),
                            new_session=k == 0, new_game=False)
                out = self.frame(snap)
                cmd = out["cmd"]
                if k == n_ - 1:
                    self.mind_line(t, out)                   # (its first call's imports)
        ts = self.side.traced
        return dict(frames=n_, trace=ts.state if ts is not None else "none", checked=ts.checked if ts is not None else 0,
                    ms=round(1000.0 * (time.perf_counter() - t0), 1))

    # ------------------------------------------------------------------ what the plugin is told once
    def describe(self):
        E, env = self.E, self.env
        owned, ammo = E.LOADOUTS["all"]
        owned = tuple(k for k in owned if k in env.map_weapons)
        return dict(run=self.run, map=self.mapname, inputs=len(self.side.statement.names), list=self.side.list_name,
                    react_ms=float(self.block["eyes"]["REACT_MS"]), acquire_ms=float(self.block["eyes"]["ACQUIRE_MS"]),
                    dice_memory_ms=float(self.block["hand"]["AIM_DICE_MEMORY_MS"]), part=self.side.part is not None,
                    auto_hop=bool(E.AUTO_HOP), weapons=list(self.weapons),
                    loadout=dict(owned=[self.weapons[k] for k in owned] + ["mg", "g"],
                                 ammo={self.weapons[k]: int(min(E.AMMO_MAX[k], v)) for k, v in ammo.items() if k in owned or self.weapons[k] == "mg"},
                                 hold=self.weapons[owned[0]] if owned else "mg"),
                    bsp_sha256=_sha256(self.bsp), device=self.device[1], block_alike=self.block_alike, delays=self.delays,
                    ways=[dict(field=f, file=os.path.basename(p), made=bool(m), unsaved=u) for f, p, m, u in self.ways],
                    interpreter=_interp())

    def served(self):
        """what this game and network play under, read back from the running objects (server/check_settings.py compares it with
        the save): every per-player name of the settings as loaded, each seat's own values (seat()) and the eyes' per-seat ones
        (seat_aim), the delays in frames, the network's own settings and its dice keep share, the code's files (sha256)"""
        env, S = self.env, self.S
        names = [k for part in self.block.values() for k in part]
        from game_seats import SEAT_OWN
        code = {}
        for d in ("game", "settings", "teacher", "checks", "runtime", "server"):
            for base, _, files in os.walk(os.path.join(ROOT, d)):
                for f in sorted(files):
                    if f.endswith((".py", ".toml", ".json", ".c", ".h", ".tsv")) and "__pycache__" not in base:
                        p = os.path.join(base, f)
                        code[os.path.relpath(p, ROOT).replace(os.sep, "/")] = _sha256(p, text=True)
        return dict(save=self.save, block=self.block, settings={k: getattr(S, k) for k in names},
                    seat_own={k: np.asarray(env.seat(k)).tolist() for k in SEAT_OWN},
                    seat_aim={k: np.asarray(v).tolist() for k, v in (getattr(env, "seat_aim", None) or {}).items()},
                    react_frames=int(env.react_frames), acquire_frames=int(env.acquire_frames), vel_frames=int(env.vel_frames),
                    react_seat=None if env.react_seat is None else np.asarray(env.react_seat).tolist(),
                    acquire_seat=None if env.acquire_seat is None else np.asarray(env.acquire_seat).tolist(),
                    level=float(env.level), no_walk=bool(env.no_walk), network=dict(self.side.settings), dice_keep_share=float(self.side.r),
                    no_switch=bool(self.side.no_switch),
                    contact_seat=None if env.contact_seat is None else np.asarray(env.contact_seat).tolist(),
                    wown_seat=None if env.wown_seat is None else np.asarray(env.wown_seat).tolist(),
                    settings_file=S.path, interpreter=_interp(), code=code)

    # ------------------------------------------------------------------ a session, a game
    def reset_session(self):
        """a new opponent or a new server session: a fresh memory, nothing believed (a new game for both seats)"""
        self.env.books_unread()                              # (W-243: nothing here reads the training's books: the game keeps none)
        self.clock = None
        self.alive = [None, None]                            # each seat alive on the last frame (None: not seen yet)
        self.prev = None                                     # the last frame's per-seat numbers from the game
        self.want_w = (None, 0)                              # (held) his chosen weapon and the frames the game has disagreed
        self.item_ent, self.item_was = {}, {}
        self.pf_slots = {0: {}, 1: {}}
        self.born = {}
        self.act_rec = None                                  # the last action phases' record (intent_before ... for the way's phase)
        self.sent_up = 0
        self.new_game(fresh_seats=False)

    def new_game(self, fresh_seats=True):
        """a new game (a real game's start, a new session): what step() does when a match begins a whole game (_game_start) and a round
        ends (_step_round_ends: nothing is known), and the memory starts over (a new game in a check: TorchSeats.start)"""
        env, E = self.env, self.E
        env.kind[0], env.mode[0], env.game[0] = E.NORMAL, -1, 1
        env.script[:] = 0
        env.goal[:] = -1
        env.snd_t[:] = 99.0
        env.run_k[:] = -1
        env.jrun[:] = False
        env.rjrun[:] = False
        env.drop_w[0] = -1
        done = np.ones(env.n, bool)
        env.it_t[done], env.e_got[done], env.e_life[done] = 99.0, 0.0, 99.0
        env.bel_t[done] = 99.0
        if env.sm_bel is not None:
            env.sm_bel[done] = 99.0
        env._v02_round(done)
        if fresh_seats:
            for i in range(env.n):
                env._fresh(i, float(env.yaw[i]))
        self.drv.start(env)
        self.first = True

    # ------------------------------------------------------------------ one frame
    def frame(self, snap, forced=None):
        """one frame of the real game (snap: the plugin's snapshot) -> dict(cmd, ...). forced: (a replay, server/check_inputs.py) the
        actions to play in place of the network's draw [2, 14]"""
        E, env = self.E, self.env
        env.dice_tick()                                      # (3.0g G1a: the frame's dice, as step()'s first line)
        S = snap["seats"]
        if snap.get("new_session"):
            self.reset_session()
        self.game_reset = False
        if snap.get("new_game"):
            self.new_game()
            self.game_reset = True                           # (the clock's new game below is this one)
        now = float(snap["t"])
        alive = [bool(p["alive"]) for p in S]
        respawned = [alive[i] and (self.alive[i] is False or self.alive[i] is None) for i in range(2)]
        state_before = env.state.copy()
        ground_before = state_before[:, 6] > 0.5
        for i in range(2):                                   # (step: a respawn is _spawn's _fresh at the end of the last frame)
            if respawned[i]:
                env._fresh(i, float(S[i]["view"][1]))
                if i == 0:
                    self.want_w = (None, 0)
                self.pf_slots[i] = {}
                env.proj_clear([i])
        for i in range(2):
            self.fill(i, S[i])
        for i in range(2):                                   # (a respawned seat starts from where it stands: no jump, teleport or step)
            if respawned[i] or self.first:
                state_before[i] = env.state[i]
                ground_before[i] = env.state[i, 6] > 0.5
        ground = env.state[:, 6] > 0.5
        n = env.n
        seats = np.arange(n)
        # ---- step's _step_costs_sounds_and_counters: the sound clocks, jumps and teleports heard, the speed history
        env.snd_t += E.DT
        env.shot_t += E.DT
        env.pain_t += E.DT
        env.trail_t += E.DT
        env._hear(2, np.nonzero(ground_before & ~ground & (env.state[:, 5] > 100))[0])
        env._hear(3, np.nonzero(np.linalg.norm(env.state[:, :3] - state_before[:, :3], axis=1) > 200)[0])
        env.sp_hist = np.roll(env.sp_hist, 1, 1)
        env.sp_hist[:, 0] = np.hypot(state_before[:, 3], state_before[:, 4])
        # ---- the jump held (step's _step_move: PMF_JUMP_HELD from the jump key and the take-off)
        up_key = np.array([self.sent_up, int(S[1].get("up", 0))], np.int64)
        env.jump_held[up_key <= 0] = False
        took_jump = (up_key > 0) & ((ground_before & ~ground & (env.state[:, 5] > 100.0))
                                    | (~ground_before & (state_before[:, 5] < 0.0) & (env.state[:, 5] > 150.0)))
        env.jump_held[took_jump] = True
        # ---- step's _step_trigger: the real game's shots (a weapon's ammunition fell), reloads, the lightning gun's deafness, the sounds
        prev = self.prev
        shot = np.zeros(n, bool)
        shot_w = np.full(n, -1, np.int64)
        if prev is not None:
            for i in range(2):
                if alive[i] and not respawned[i]:
                    fell = np.nonzero((env.ammo[i] < prev["ammo"][i]) & (np.arange(len(self.weapons)) != E.G))[0]
                    if len(fell):
                        shot[i], shot_w[i] = True, int(fell[0])
        env.cool = np.maximum(0.0, env.cool - E.DT).astype(np.float32)
        env.fire_cd = np.maximum(0.0, env.fire_cd - E.DT).astype(np.float32)
        env.cool = np.where(shot, E.W_REFIRE[np.maximum(shot_w, 0)], env.cool).astype(np.float32)
        env.fire_cd = np.where(shot, E.W_REFIRE[np.maximum(shot_w, 0)], env.fire_cd).astype(np.float32)
        fire_button = np.array([bool(int(p.get("buttons", 0)) & 1) for p in S])
        hp_pos = env.hp > 0
        env.lgd_fire = fire_button & (env.weapon == E.LG) & (env.ammo[seats, env.weapon] > 0) & env.has[seats, env.weapon] & hp_pos
        shooters = np.nonzero(shot)[0]
        env._hear(1, shooters)
        footstep = env._hf_steps(ground, ground_before, env.state[:, 3:6], env.duck, hp_pos)
        hop = ground_before != ground
        noisy = shot | hop
        env.hear(noisy | footstep, foot=footstep & ~noisy)
        env.note_noise(shot, hop, ground & (np.hypot(env.state[:, 3], env.state[:, 4]) > E.HF_STEP_SPEED) & ~env.duck)
        env.note_shots(shooters)
        # ---- step's _step_damage_pay, from the game's counters of the damage each dealt (in a duel: to the other) and took (taken())
        dealt = np.zeros(n, np.float32)
        dmg_taken = np.zeros(n, np.float32)
        if prev is not None:
            for i in range(2):
                dealt[i] = max(0.0, float(S[i]["dmg_dealt"]) - float(prev["dmg_dealt"][i]))
            arrived = np.linalg.norm(env.state[:, :3] - state_before[:, :3], axis=1) > 200     # (a teleport, as step's)
            for i in range(2):
                if self.alive[i]:                            # (alive on the last frame: the hit that kills him counts, a body's do not)
                    dmg_taken[i], tele = self.taken(S[i], prev["seats"][i], float(dealt[i ^ 1]), bool(arrived[i ^ 1]) and not alive[i])
                    if tele:                                 # (a telefrag: the arriver's hit of the victim's whole stack and one, as step's)
                        dealt[i ^ 1] += dmg_taken[i]
        enemy_dmg = dealt[seats ^ 1]                          # what the other dealt him
        hit_by_enemy = enemy_dmg > 0
        env.dg_fire = shot & ((shot_w == E.LG) | (shot_w == E.RG))
        env.dg_fire_lg = shot & (shot_w == E.LG)
        env.dg_lghit = np.zeros(n, np.float32)
        for v in range(2):
            if enemy_dmg[v] > 0 and int(env.weapon[v ^ 1]) == E.LG:
                env.dg_lghit[v] = float(max(1, round(float(enemy_dmg[v]) / max(1.0, float(E.W_DMG[E.LG])))))
        hurt = np.nonzero((dmg_taken > 0) & (env.hp > 0))[0]
        if len(hurt):
            lis = env.others[hurt].reshape(-1)
            hurt_r = np.repeat(hurt, env.G - 1)
            ear = (np.linalg.norm(env.state[hurt_r, :3] - env.state[lis, :3], axis=1) < env._evt_reach(lis)) & env._hear_ok(lis, hurt_r)
            env.pain_t[lis[ear]] = 0.0
            env.pain_src[lis[ear]] = hurt_r[ear]
            env.pain_b[lis[ear]] = np.minimum(3, (env.hp[hurt_r[ear]] // 25).astype(np.int64))
        for d in range(2):
            if dealt[d] > 0:
                env.dmg_on[d, env.slot[d ^ 1]] += dealt[d]
                if env.hp[d ^ 1] > 0:
                    env.note_dealt(d, d ^ 1, float(dealt[d]))
        env.dmg_life += dealt
        if env.flinch_on and hit_by_enemy.any():
            fmax = env._sa("FLINCH_MAX")
            add = np.minimum(fmax, env._sa("FLINCH_PER_DMG") * dmg_taken) * hit_by_enemy * (env.script == 0)
            env.flinch = np.minimum(fmax, env.flinch + add).astype(np.float32)
            if not env._sa("AIM2_FLINCH"):                    # (AIM2_FLINCH on, the settings': the sustained error only, no kick)
                env.percept = (env.percept + add[:, None] * env.dice_n("flinch kick", np.arange(n), 2)).astype(np.float32)
        hit_from = seats ^ 1
        ang = np.arctan2(env.state[hit_from, 1] - env.state[:, 1], env.state[hit_from, 0] - env.state[:, 0]) - np.radians(env.yaw)
        env.fb = np.stack([np.minimum(dealt / 100.0, 2.0), np.minimum(dmg_taken / 100.0, 2.0), np.sin(ang) * hit_by_enemy,
                           np.cos(ang) * hit_by_enemy], 1).astype(np.float32)
        env.khit_t = np.where(hit_by_enemy & ~np.asarray(env.visible, bool), 0.0, np.minimum(env.khit_t + E.DT, 99.0)).astype(np.float32)
        engaged = (dealt > 0) | hit_by_enemy | np.asarray(env.visible, bool)
        env.out_qt = np.where(engaged, 0.0, np.minimum(env.out_qt + E.DT, 99.0)).astype(np.float32)
        # ---- step's _step_items: items back (heard), pickups; the dropped weapons; the projectiles in flight
        took = self.sync_items(snap)
        pickups = [(int(i), str(cls)) for i, k, cls in took]
        for i, k, cls in took:
            self.pickup(i, k)
        self.sync_projectiles(snap, now)
        # ---- step's _step_way_pay: the target given up, the hunt, the holding places (the pay it books is not read)
        if self.act_rec is not None:
            rec = self._record()
            rec.in_run = env.run_k >= 0
            rec.intent_before, rec.intent_done_before = self.act_rec
            rec.reward = np.zeros(n, np.float32)
            rec.pay_game = np.zeros(n, np.float32)
            rec.way_gained = 0.0
            env._pt_begin()
            env._step_way_pay(rec)
        # ---- step's _step_respawns_and_deaths: deaths (who knows, what is forgotten, the respawn wait)
        events = []
        for v in range(2):
            if self.alive[v] and not alive[v]:
                killer = (v ^ 1) if (prev is not None and int(S[v ^ 1]["kills"]) > int(prev["kills"][v ^ 1])) else -1
                events.append(dict(victim=v, killer=killer))
                env.note_death(v, killer)
                env._wait_on(v)
            elif not alive[v] and env.rsp_wait[v] > 0:
                env.rsp_wait[v] = max(1, int(env.rsp_wait[v]) - 1)    # (the real game respawns him: the wait holds until it does)
            elif not alive[v] and env.rsp_wait[v] <= 0:
                env.rsp_wait[v] = 1                          # (dead when first seen: out of play until the game brings him back)
        # ---- step's _step_round_ends: the game's clock and score (a real game's own; outside one a clock of ten minutes)
        self.clock_frame(snap)
        # ---- step's _step_sight_and_hearing, and observe()
        rec = self._record()
        rec.events = events
        env._step_sight_and_hearing(rec)
        t_in = time.perf_counter()
        groups = env.observe()
        t_net = time.perf_counter()
        # ---- the network and the frame's draw (the checks' one player)
        done = np.zeros(n, np.int64)
        died = np.zeros(n, bool)                             # (3.0f: the one seat runner's deaths, the real game's of this frame)
        for e_ in events:
            died[int(e_["victim"])] = True
        a = self.drv.frame(env, groups, clock=None, done=done, died=died)
        t_end = time.perf_counter()
        if forced is not None:
            a = np.asarray(forced, np.int64).copy()
        logits = None if self.side.last_logits is None else self.side.last_logits[0].copy()
        # ---- step's action phases: his legs' switch, walk-and-jump, the fingers; his target; his keys, mouse, hand and weapon key
        rec = self._record()
        rec.actions = a
        env._en_reset()
        env._step_take_actions(rec)
        env._step_target(rec)
        self.act_rec = (rec.intent_before.copy(), rec.intent_done_before.copy())
        env._step_keys_mouse_and_weapon(rec)
        fire = bool(rec.fire[0])
        if fire and float(env.cool[0]) <= 1e-4 and int(env.weapon[0]) != E.G and env.ammo[0, int(env.weapon[0])] <= 0 \
                and env.hp[0] > 0 and env.rsp_wait[0] <= 0:   # (step's _step_trigger: an empty gun is switched, as the game does for a person)
            usable = env.has[0] & (env.ammo[0] > 0)
            usable[E.G] = True
            env.weapon[0] = int(E.AUTO_ORDER[usable[E.AUTO_ORDER].argmax()])
            env.cool[0] = max(float(env.cool[0]), E.NOAMMO_WAIT + E.SWITCH)
        moves = rec.moves[0]
        level_pull = env.level if float(env.seen_t[0]) > 0.5 else 1.0
        pitch = float(np.clip(float(env.pitch[0]) * level_pull + float(rec.pitch_turn[0]), -89.0, 89.0))   # (step's _step_move: the view)
        yaw = (float(env.yaw[0]) + float(rec.yaw_turn[0]) + 180.0) % 360.0 - 180.0
        weapon = int(env.weapon[0])
        self.chose(weapon)
        dead = not alive[0]
        self.sent_up = 0 if dead else int(moves[2])
        if dead:                                             # (waiting to respawn: he presses nothing; the game wants a press of fire)
            cmd = (0, 0, 0, int(now * 4) % 2, 0, 0.0, 0.0)
        else:
            cmd = (int(moves[0]), int(moves[1]), int(moves[2]), 1 if fire else 0, int(QLNUM[self.weapons[weapon]]), pitch, yaw)
        self.prev = dict(ammo=env.ammo.copy(), dmg_dealt=[float(p["dmg_dealt"]) for p in S], kills=[int(p["kills"]) for p in S], seats=S)
        self.alive = alive
        self.first = False
        return dict(cmd=cmd, a=a, logits=logits, groups=groups, events=events, visible=bool(np.asarray(env.visible)[0]),
                    intent=int(env.intent[0]), pickups=pickups, ms_inputs=1000.0 * (t_net - t_in), ms_network=1000.0 * (t_end - t_net))

    # ------------------------------------------------------------------ the parts of a frame
    def _record(self):
        from game_step import StepRecord
        rec = StepRecord()
        rec.n_seats = self.env.n
        rec.seat_ids = np.arange(self.env.n)
        rec.state = self.env.state
        return rec

    def fill(self, i, p):
        """seat i from the real game: place, speed, on the ground (the game's own: groundEntityNum is not ENTITYNUM_NONE, as the
        simulator's qsim_get), view, health, armor, the weapon in hand (his: held()), weapons, ammo, crouch"""
        env, E = self.env, self.E
        pos = np.asarray(p["pos"], np.float32)
        vel = np.asarray(p["vel"], np.float32)
        ground = 1.0 if p["ground"] else 0.0
        pitch, yaw = float(p["view"][0]), float(p["view"][1])
        env.state[i] = [*pos, *vel, ground, yaw]
        env.yaw[i], env.pitch[i] = yaw, pitch
        env.hp[i], env.armor[i] = float(p["health"]), float(p["armor"])
        banned = i == 0 and env.lg_banned(0)                 # (3.0d-rr, W-219: rule 9) his save bans the lightning gun: the real game hands
        for k, nm in enumerate(self.weapons):               # it to him at its pad, his seat never counts it his (game_seats.lg_banned, as
            env.has[i, k] = bool(p["has"].get(nm, False)) and not (banned and nm == "lg")   # the simulator's pickup); the person's seat as the game says
            env.ammo[i, k] = 0 if nm == "g" else max(0, int(p["ammo"].get(nm, 0)))
        real = self.idx_of_ql.get(int(p["weapon"]), self.weapons.index("mg"))
        env.weapon[i] = self.held(real) if i == 0 else real
        if p.get("ducked") is not None:
            env.duck[i] = bool(p["ducked"])

    def taken(self, p, q, enemy, telefrag):
        """the damage a seat took this frame as the simulator books it (step's damage_book dmg_taken: every hit at its full value, the
        armor's share in it, his own splash, lava and slime, a telefrag; never a fall nor the tick-down above 100), from the real game
        (p: this frame's seat, q: the last frame's; enemy: the other's counter of damage dealt this frame; telefrag: he died as the
        other arrived by a teleporter) -> (damage, a telefrag).
        The game's counter of damage taken (the minqlx stats' damage_taken) counts every hit by the other, lava and slime, falls and a
        telefrag, the armor's share in, and never his own splash nor the tick-down; on the hit that kills him it counts only the stack he
        had, where the other's counter of damage dealt counts the hit's whole value (tests/server/test_server_bugs.py; the probe of
        WORKLOG W-S07). So: the other's hit at its whole value; the rest of the counter is the world's, kept in lava or slime, a telefrag
        (the stack and one, the other's hit), else a fall and not counted; his own splash is what his health and armor lost beyond the
        counter and the tick-down (one a second from each of health and armor above 100; a pickup on the same frame hides as much).
        A seat the game takes out of play without a death (its count of deaths not risen: the reset at a match's countdown, where
        health, place and weapon go to 0) took nothing"""
        if not p["alive"] and int(p["deaths"]) <= int(q["deaths"]):
            return 0.0, False
        c = max(0.0, float(p["dmg_taken"]) - float(q["dmg_taken"]))
        h0, a0, h1, a1 = float(q["health"]), float(q["armor"]), float(p["health"]), float(p["armor"])
        tick = float(h0 > 100 and h1 < h0) + float(a0 > 100 and a1 < a0)
        own = max(0.0, (max(0.0, h0) + a0) - (max(0.0, h1) + a1) - c - tick)
        world = max(0.0, c - enemy)
        if world > 0 and not self.in_liquid(q["pos"], p["pos"]):
            if telefrag and enemy <= 0:
                return max(0.0, h0) + a0 + 1.0, True
            world = 0.0                                      # (a fall: the simulator keeps falls out of the damage taken)
        return enemy + world + own, False

    def in_liquid(self, *places):
        """any of these places (a player's origin) with his feet in lava or slime (the contents one unit above his box's bottom, as the
        simulator's _step_telefrags_falls_lava)"""
        E = self.E
        pts = np.array([[x, y, z + float(E.MINS[2]) + 1.0] for x, y, z in places], np.float32)
        return bool(((self.env.w.contents_n(pts) & (E.C_LAVA | E.C_SLIME)) != 0).any())

    def chose(self, weapon):
        """his weapon chosen this frame (the game's index): kept with the count of frames the game has disagreed with it (held()); a new
        choice starts the count again"""
        self.want_w = (int(weapon), self.want_w[1] if weapon == self.want_w[0] else 0)

    def held(self, real):
        """(first repository plugins/duelbot.py held(), as 3.0c's server) the weapon he has chosen, as the game shows it in the simulator
        (where a switch is at once, the reload apart); the game's own weapon when nothing was chosen, the chosen one is not owned, or the
        game has disagreed with this choice for over two seconds (80 frames at 40 a second; the count starts again with each new choice)"""
        want, since = self.want_w
        if want is None:
            want = real
        since = 0 if want == real else since + 1
        if want >= self.env.has.shape[1] or not self.env.has[0, want] or since > 80:
            want, since = real, 0
        self.want_w = (want, since)
        return want

    def sync_items(self, snap):
        """the items from the real game (step's _items_respawn: one that came back is heard; the clocks; the pickups by the nearer player)
        and the dropped weapons (the game's dropped flag, FL_DROPPED_ITEM: a weapon a dead player left, removed 30 s after it fell) ->
        [(seat, item, class)] taken this frame. A dropped item is never one of the map's items; a map's item entity is bound once to his
        game's item of the same class within 40 units, or to none (bind_item)"""
        env, E = self.env, self.E
        now_ms = int(snap["items_now_ms"])
        taken, drops = [], []
        dropped = {"weapon_rocketlauncher": E.RL, "weapon_railgun": E.RG, "weapon_lightning": E.LG, "weapon_shotgun": E.SG,
                   "weapon_grenadelauncher": E.GL, "weapon_plasmagun": E.PG, "weapon_hmg": E.HMG}
        if env.nI:
            for num, cls, x, y, z, up, back_ms, is_drop in snap["items"]:
                up = bool(up)
                if is_drop:
                    if up and cls in dropped:
                        drops.append((dropped[cls], (x, y, z), max(0.0, (back_ms - now_ms) / 1000.0)))
                    continue
                k = self.item_ent.get(num)
                if k is None:
                    k = self.item_ent[num] = self.bind_item(cls, (x, y, z))
                if k >= 0:
                    if up and not env.item_up[0, k] and self.item_was.get(num) is not None:
                        env.note_respawn(k, np.arange(env.n))
                    env.item_up[0, k] = up
                    env.item_t[0, k] = 0.0 if up else min(60.0, max(0.0, (back_ms - now_ms) / 1000.0))
                if self.item_was.get(num, up) and not up and k >= 0:
                    d = np.linalg.norm(env.state[:, :3] - np.array([x, y, z], np.float32), axis=1)
                    if d.min() < 120:
                        taken.append((int(d.argmin()), int(k), cls))
                self.item_was[num] = up
        env.drop_w[0] = -1
        for j, (w_, p_, t_) in enumerate(drops[:env.drop_w.shape[1]]):
            env.drop_pos[0, j] = p_
            env.drop_w[0, j] = w_
            env.drop_t[0, j] = t_
            env.drop_kn[:, j] = True                         # (in a duel each knows of the death that left it: his own, or his frag)
        return taken

    def bind_item(self, cls, pos):
        """the item of his game that a map's item entity of the real game is (class cls at pos): the nearest of the same class (its
        ITEM_DEFS entry) within 40 units; -1 when there is none (a class his game does not have, or none of it there)"""
        env = self.env
        spec = self.E.ITEM_DEFS.get(cls)
        same = np.array([tuple(d) == tuple(spec) for d in env.item_def], bool) if spec is not None else np.zeros(env.nI, bool)
        if not same.any():
            return -1
        d = np.linalg.norm(env.item_pos - np.array(pos, np.float32), axis=1)
        d[~same] = np.inf
        return int(d.argmin()) if d.min() < 40 else -1

    def pickup(self, seat, item):
        """seat took item (step's _items_pickups, what it does for the inputs): the pickup's sound, note_take, the mega's or red armor's
        note_pickup, his target reached, the place's item taken (SM_PASS)"""
        env, E = self.env, self.E
        kind, amount, _, _, label = env.item_def[item]
        if label in ("MH", "RA", "YA", "GA") or kind == "wp":
            env._hear(0, np.array([seat]), 0 if label == "MH" else 1 if label == "RA" else 2 if kind == "ar" else 3)
        env.note_take(int(seat), int(item))
        own_target = bool(env.jrun[seat]) and item == env.jrun_it[seat]
        if label in ("MH", "RA") and not own_target:
            env.note_pickup(int(seat), 0 if label == "MH" else 1)
        name = label if label in ("MH", "RA") else E.WEAPONS[int(amount)].upper() if kind == "wp" else ""
        if label == "YA" and item in env.route_item:
            name = env.route_goal[env.route_item.index(item)]
        if name in E.INTENTS and env.intent[seat] == E.INTENTS.index(name) and not env.intent_done[seat]:
            env.intent_done[seat] = True
            if kind == "wp":
                env.intent_new[seat] = True
        if E.SM_PASS and env.sm_took is not None and int(item) in env.sm_place_of:
            env.sm_took[seat, env.sm_place_of[int(item)]] = True

    def sync_projectiles(self, snap, now):
        """(first repository plugins/duelbot.py sync_world, PROJ_FIX, as 3.0c's server) each seat's rockets, grenades and plasma in flight:
        a projectile keeps its slot while it flies; a grenade's age from when it was first seen"""
        env, E = self.env, self.E
        kinds = {5: E.RL, 4: E.GL, 8: E.PG}
        ms = snap["missiles"]
        live = {m[0] for m in ms}
        for num in [q for q in self.born if q not in live]:
            del self.born[num]
        env.ra[:] = False
        for slot in range(2):
            prev = self.pf_slots.get(slot, {})
            mine = [m for m in ms if m[1] == slot and m[2] in kinds]
            cur = {m[0]: prev[m[0]] for m in mine if m[0] in prev}
            free = [q for q in range(E.K) if q not in cur.values()]
            for m in mine:
                if m[0] not in cur and free:
                    cur[m[0]] = free.pop(0)
            self.pf_slots[slot] = cur
            for num, own, weapon, x, y, z, vx, vy, vz in mine:
                if num in cur:
                    k = cur[num]
                    env.rp[slot, k], env.rv[slot, k], env.ra[slot, k] = (x, y, z), (vx, vy, vz), True
                    env.rw[slot, k] = kinds[weapon]
                    env.rage[slot, k] = now - self.born.setdefault(num, now)

    def clock_frame(self, snap):
        """(first repository plugins/duelbot.py clock_frame, as 3.0c's server) the game's clock and score for every seat: a real game's
        own; outside one (warmup) a clock of ten minutes that starts over; a new clock is a new game (memory and beliefs anew)"""
        env = self.env
        g = snap["game"]
        now = float(snap["t"])
        t0g = g.get("t0")
        key = ("game", t0g) if t0g is not None else ("free",)
        c = self.clock
        why = None
        if c is None:
            why = "a new session"
        elif c.key != key:
            why = "a game began" if key[0] == "game" else "the game is over"
        elif key[0] == "free" and now - c.t0 > GAME_SECS:
            why = "{:.0f} s outside a game".format(GAME_SECS)
        if why:
            if key[0] == "game":
                c = GameClock(key, t0g, float(g.get("timelimit_s") or GAME_SECS), True, float(g.get("overtime_s") or 0.0))
            else:
                c = GameClock(key, now)
            if self.clock is not None and not (key[0] == "game" and self.game_reset):    # (the session's first clock comes with
                self.new_game()                                                        # reset_session's new game; a real game's with its start)
            self.clock = c
            self.clock_why = why
        extra = True
        if c.real:
            el = c.elapsed(now, g.get("level_s"))
            if el > c.length:
                extra = not bool(g.get("scoreboard"))
        else:
            el = c.elapsed(now)
        t = c.fed(el, extra)
        env.clock_t = np.full(env.n, t, np.float32)
        env.clock_game = np.ones(env.n, bool)
        env.clock_score = np.zeros((env.n, 2), np.float32)
        env.round_t[0] = t
        env.v02_left = min(1.0, max(0.0, 1.0 - t / GAME_SECS))
        for k, p in enumerate(snap["seats"]):
            env.frags_r[k] = c.score(p["id"], p["score"])

    # ------------------------------------------------------------------ the mind view's line
    def mind_line(self, now, out):
        """a line of the mind view's log, as the first repository's plugins/mindlog.py build() writes it for the viewer (tools/mind_view.py):
        his place and the enemy's (the truth), seen, the brain's answer (the token: the believed place, its spreads, the time unseen), the
        readout ahead on the brain's state (the enemy's place in 1, 2 and 4 s, what the enemy goes for, when he next comes into view, the
        races for the mega and the red armor: teacher/ahead.py's module, decoded as mindlog's ahead_of), "in control" (the control
        readout "belief": two, one, mh, ra), the score and the time left as he is shown them; and, beside mindlog's fields, his own target
        (mine: the item picker's odds as drawn, and the target he holds). The win table's and his win value's lines are not given."""
        import torch
        from teacher import ahead as AH
        env, E, side = self.env, self.E, self.side
        tok = side.TOK
        me = [float(v) for v in env.state[0, :3]] + [float(env.yaw[0])]
        en = [float(v) for v in env.state[1, :3]] + [float(env.yaw[1])]
        r1 = lambda v: [round(float(x), 1) for x in v]           # noqa: E731
        rec = dict(k="f", t=round(float(now), 3), fr=int(side.gv), map=self.mapname, me=r1(me[:3]) + [round(me[3], 1)],
                   en=r1(en[:3]) + [round(en[3], 1)], seen=bool(tok.unseen[0] < 0.1))
        rec["bel"] = dict(ok=bool(tok.valid[0]), p=r1(tok.P[0]), sxy=round(1000.0 * math.exp(float(tok.ls[0, 0])), 1),
                          sz=round(1000.0 * math.exp(float(tok.ls[0, 1])), 1), unseen=round(float(tok.unseen[0]), 2))
        sb = side.BS.s[:1]
        with torch.no_grad():
            o = side.net.ahead(sb).float().cpu().numpy()[0].astype(np.float64)
            ctl = (torch.sigmoid(side.net.control["belief"](sb.detach().float().half().float()).float())).cpu().numpy()[0]
        L = side.ahead_L
        nh, nt = len(L["horiz"]), int(L["n_target"])
        ahead = []
        for k in range(nh):
            f, l_, u, lxy, lz = o[5 * k:5 * k + 5]
            yr = math.radians(me[3])
            x_, y_ = math.cos(yr) * f * 1000.0 - math.sin(yr) * l_ * 1000.0, math.sin(yr) * f * 1000.0 + math.cos(yr) * l_ * 1000.0
            ahead.append(dict(h=float(L["horiz"][k]), p=r1([me[0] + x_, me[1] + y_, me[2] + u * 1000.0]),
                              sxy=round(1000.0 * math.exp(float(_squash(lxy, *AH.LS_XY))), 1),
                              sz=round(1000.0 * math.exp(float(_squash(lz, *AH.LS_Z))), 1)))
        tg = _softmax(o[5 * nh:5 * nh + nt])
        na = len(L["appear"]) + 1
        rec["ahead"] = ahead
        places = dict(self.mind_places(), EN=r1(me[:3]))
        top = np.argsort(-tg, kind="stable")[:4]
        rec["tgt"] = [[E.INTENTS[int(i)], round(float(tg[i]), 3), places.get(E.INTENTS[int(i)])] for i in top]
        rec["appear"] = [round(float(x), 3) for x in _softmax(o[5 * nh + nt:5 * nh + nt + na])]
        rec["race"] = None
        if L.get("race"):
            r0 = 5 * nh + nt + na
            rec["race"] = {}
            for k, nm in enumerate(("mh", "ra")):
                le, ls, th = o[r0 + 3 * k:r0 + 3 * k + 3]
                rec["race"][nm] = dict(lead=round(float(le) * AH.LEAD_U, 1), sd=round(AH.LEAD_U * math.exp(float(_squash(ls, *AH.LS_L))), 1),
                                       there=round(1.0 / (1.0 + math.exp(-float(th))), 3))
        outs = ["two", "one", "mh", "ra"]
        rec["ctl"] = round(float(ctl[0]), 3)
        rec["ctl_src"] = "belief"
        rec["ctl4"] = {o_: round(float(ctl[i]), 3) for i, o_ in enumerate(outs)}
        tl = side.last_target_logits
        mine = None
        if tl is not None:
            pm = _softmax(np.asarray(tl[0], np.float64))
            topm = np.argsort(-pm, kind="stable")[:4]
            mine = [[E.INTENTS[int(i)], round(float(pm[i]), 3)] for i in topm]
        rec["mine"] = dict(odds=mine, target=E.INTENTS[int(env.intent[0])])
        rec["c23"] = None
        rec["score"] = [int(env.frags_r[0]), int(env.frags_r[1])]
        rec["left"] = round(max(0.0, GAME_SECS - float(env.clock_t[0])), 1) if env.clock_t is not None else None
        rec["win"] = rec["win_his"] = rec["wv"] = rec["win_ref"] = None
        rec["hp"] = [int(env.hp[0]), int(env.hp[1])]
        return rec

    def mind_places(self):
        """{target name: [x, y, z]}: the map's big items (the first item of each name) and holding places (H1 ...), as mindlog's"""
        env = self.env
        pl = {}
        for lab, k in zip(env.route_goal or [], env.route_item or []):
            if lab not in pl:
                pl[lab] = [round(float(v), 1) for v in env.item_pos[k]]
        for i_, hp_ in enumerate(np.asarray(getattr(env, "hold_pos", np.zeros((0, 3))))[:8]):
            pl["H{}".format(i_ + 1)] = [round(float(v), 1) for v in hp_]
        return pl

    def mind_meta(self):
        """the meta line (mindlog's meta()): the map's items and holding places, the version"""
        pl = self.mind_places()
        return dict(k="meta", t=round(__import__("time").time(), 3), map=self.mapname, items={k: v for k, v in pl.items() if not k.startswith("H")},
                    holds=[pl["H{}".format(i + 1)] for i in range(8) if "H{}".format(i + 1) in pl], version=version_of(self.run), note=self.run)


def _squash(x, lo, hi):
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return mid + half * math.tanh((float(x) - mid) / half)


def _softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def _sha256(path, text=False):
    """a file's sha256; text: with its line ends as git keeps them (CRLF read as LF: a Windows checkout's text is the same file)"""
    import hashlib
    if text:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _interp():
    import numpy
    import scipy
    import torch
    return dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, torch=torch.__version__)
