"""(3.0f; card 2e; docs/runs/3.0f/BUILD.md ANSWERS 8) The dodge: on a threat frame, what each body-key combination his fingers could play
would have cost him in damage over the four frames the fingers hold it. Methods of the game (DuelEnv), part of GameCounterfactualsPart
(cf_common.py); runs only where the per-player name COUNTERFACTUALS is on, like every label.

The label of frame t (a step counted by cf.t), finished at the end of frame t + 3 (DODGE frames: the fingers' 100 ms hold):
- **Due** (a threat frame) for a seat his network plays, alive on frame t, when the enemy is in his view on frame t (`visible` at the
  frame's start), or one of the enemy's shells (in flight at the frame's start, or leaving on frame t) would pass within its splash
  radius of his box within SHELL_SOON (0.3 s) along its flight with no wall (a straight line, the grenade's fall included), or he really
  took damage (the enemy's, or his own splash) on frames t .. t + 3.
- **The combinations:** forward or back, strafe, jump or crouch, 27 (index fb x 9 + strafe x 3 + jump/crouch, each the output's value:
  forward/back 0 back, 1 none, 2 forward; strafe 0 left, 1 none, 2 right; jump/crouch 0 none, 1 jump, 2 crouch). **Playable** (`cfd_mask`):
  a combination his fingers play on frame t for some draw of the three outputs, his other outputs as drawn: every draw is put through the
  game's own finger rule (game_keys._fingers on a copy of the fingers' state, as game/keys_will_play.py does it). The played one
  (`cfd_played`) is what the game played.
- **Each playable combination is held over the four frames** with his walk key of frame t (the little finger walks and crouches; a
  finger that acted on frame t is held FINGER_HOLD = 4 frames by the game's rule; one that did not act may free inside the four frames:
  the alternative keeps its value, as the brief says, and so does the played one: the played combination is held like every other, so
  its cost differs from what really happened where his real keys changed on frames t + 1 .. t + 3).
- **His body replayed** from his whole movement state saved at frame t's start (qsim5.dll's qsim_save_one), with the game's own move
  (qsim_step_one, the frame's substeps) and his real view of those frames, substep by substep (the angles the game moved him with);
  the game's crouch kept under a low ceiling (game_step._step_move's rule). No knockback on any replayed path (ANSWERS 8c); his real
  state is loaded back after (qsim_load_one), byte for byte.
- **Against the real shots of those four frames** (the enemy sees him 100 ms late, so they do not depend on what he does in them): the
  enemy's instant shots (rail, lightning, machine guns with the spread the game drew, gauntlet) by the game's box test against his box at
  the frame's start (the game tests instant shots there: game_weapons._step_trigger's target_state); the shotgun by the blast's own
  rule; the enemy's shells (in flight at frame t's start and fired on frames t .. t + 3: launched, flown frame by frame as the game flies
  them, and burst on his replayed body, a wall or the fuse); his own shells (in flight, and fired on those frames from his replayed
  place: their splash on him). Every burst's damage by the game's own burst code (game_weapons_proj._explode, _explode_ql) run on a
  copy that changes nothing (cf_common._Dry), with his replayed place and crouch.
- **The cost:** the enemy's damage plus OWN_SPLASH (0.9) x his own splash, over the frames to his real death or the round's end (that
  frame included). Fall damage, lava and a telefrag are not counted. `cfd[k]` = (cost of k less the cost of the played one) / 25, the
  chooser's scale (ANSWERS 8a); 0 where k is not playable. A seat whose four frames hold nothing that can reach any of his alternatives
  (the reach test below) is "ok, all equal" (`cfd_skip`; every cost 0).

**The reach test** (efficiency; exact): with no knockback and no map trigger, a body moves at most |v| x 0.1 s + REACH_PAD units in
four frames from where it stands (its speed can change by at most the ground's acceleration, 80 units a second a frame, and a jump, 385;
the fall, 4 units): an enemy instant shot on frames t + 1 .. t + 3 whose line passes farther than that plus the box's reach (BOX_REACH)
from his place, a shell (his or the enemy's) farther than that plus its own flight in 0.1 s plus its splash radius, cannot touch any
alternative. A jump pad or a teleporter within that reach, the enemy's shotgun on those frames, or his own shot of a shell on those
frames always runs the replays.

Kept (cf_take, docs/runs/3.0f/LABELS_BUILT.md): cfd [seats, T, 27] float32, cfd_mask [seats, T, 27] bool, cfd_played [seats, T] int8,
cfd_due, cfd_ok, cfd_skip [seats, T] bool. cfd_ok: the label is finished (frame t + 3 played) and valid; a due seat whose keys this module
cannot answer (KEY_EVERY not 1, or the game's played keys differ from the finger copy's: a draw changed after the fingers' copy, the legs'
network's) is due and not ok."""
import math

from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_keys import GameKeysPart  # noqa: E402
from game_weapons import sg_pellets_landing  # noqa: E402
from game_weapons_proj import GameWeaponsProjPart  # noqa: E402
from keys_will_play import fingers_before, _NoBook  # noqa: E402
from cf_common import SHOT_RING, LABEL_RING, OWN_SPLASH, _Dry  # noqa: E402

DODGE = 4                      # frames a combination is held: the fingers' hold (FINGER_HOLD, 100 ms)
NK = 27                        # forward or back x strafe x jump or crouch
COMBOS = np.array([[fb, st, jc] for fb in range(3) for st in range(3) for jc in range(3)], np.int64)
SCALE = 25.0                   # damage points a unit (the chooser's scale, ANSWERS 8a)
SHELL_SOON = 0.3               # s: an enemy shell within its splash of him within this is a threat
REACH_PAD = 100.0              # units beyond |v| x 0.1 s an alternative can stray in four frames (the bound is about 75: see the note)
BOX_REACH = 45.0               # units from a box's origin to its farthest corner (38.4) and a margin
DR = 8                         # frames of the dodge's own frame record kept (the window's four and a margin)
FAR = 100.0                    # a burst farther than its splash radius plus this from his origin cannot reach his box (cf_weapon's rule)


def combo_index(keys):
    """[.., 3] forward/back, strafe, jump/crouch values -> the combination's index"""
    k = np.asarray(keys, np.int64)
    return k[..., 0] * 9 + k[..., 1] * 3 + k[..., 2]


def body_moves(keys, walk):
    """the moves the engine takes for body keys [.., 3] and the walk key [..], as game_hand._step_keys_mouse_and_weapon makes them
    (int8 forward, side, up); the name test checks them against the game's own moves on every frame"""
    keys = np.asarray(keys, np.int32)
    kv = np.where(np.asarray(walk, bool), WALK, 127).astype(np.int32)
    fwd = (keys[..., 0] - 1) * kv
    side = (keys[..., 1] - 1) * kv
    vert = np.where(keys[..., 2] == 1, 127, np.where(keys[..., 2] == 2, -127, 0)).astype(np.int32)
    return np.stack([fwd, side, vert], -1).astype(np.int8)


def seg_point_dist(p0, p1, q):
    """the distance from point q [3] to the segments p0 -> p1 [m, 3] -> [m]"""
    d = p1 - p0
    dd = np.maximum((d * d).sum(-1), 1e-9)
    u = np.clip(((q - p0) * d).sum(-1) / dd, 0.0, 1.0)
    return np.linalg.norm(p0 + d * u[:, None] - q, axis=-1)


def box_dist(p, c, top):
    """the distance from points p [m, 3] to the player box at c [3] (its top `top` above the origin)"""
    lo = c + MINS
    hi = (c + MAXS).astype(np.float64)
    hi[2] = c[2] + top
    return np.linalg.norm(p - np.clip(p, lo, hi), axis=-1)


class DodgeRing:
    """the dodge's frame record: DR frames (index t % DR)"""

    def __init__(self, n, ps, nsub, nslot):
        f32, b = np.float32, bool
        self.n, self.nsub, self.nslot = n, nsub, nslot
        self.fr = np.full(DR, -1, np.int64)
        self.ps = np.zeros((DR, n, ps), np.uint8)            # his whole movement state at the frame's start (qsim_save_one)
        self.ps_move = None                                  # (a test sets it: the state after the frame's move, kept for the name test)
        self.vis = np.zeros((DR, n), b)
        self.duck0 = np.zeros((DR, n), b)                    # the crouch at the frame's start (the box instant shots meet)
        self.before = np.zeros((DR, n, 8), f32)              # the state at the frame's start (rec.state_before)
        self.mask = np.zeros((DR, n, NK), b)
        self.pred = np.full((DR, n), -1, np.int64)           # the combination the finger copy plays for his real draw
        self.played = np.full((DR, n), -1, np.int64)
        self.keys_ok = np.zeros((DR, n), b)
        self.walk = np.zeros((DR, n), b)
        self.moves = np.zeros((DR, n, 3), np.int8)
        self.ang = np.zeros((DR, nsub, n, 2), f32)           # the view the game moved him with, each substep
        self.ms = np.zeros((DR, nsub), np.int64)
        self.st_shots = np.zeros((DR, n, 8), f32)            # the state when the shots leave
        self.duck1 = np.zeros((DR, n), b)                    # the crouch after the move (the shells' box)
        self.st_fly = np.zeros((DR, n, 8), f32)              # the state when the shells fly
        self.wait = np.zeros((DR, n), f32)                   # the seconds each waits to respawn, at the frame's start (a burst passes a
#                                                              waiting body: the replays run three frames later, so the frame's own value)
        self.ra = np.zeros((DR, n, nslot), b)                # the shells at the frame's start
        self.rp = np.zeros((DR, n, nslot, 3), f32)
        self.rv = np.zeros((DR, n, nslot, 3), f32)
        self.rage = np.zeros((DR, n, nslot), f32)
        self.rrest = np.zeros((DR, n, nslot), b)
        self.rbase = np.zeros((DR, n, nslot, 3), f32)
        self.rw = np.zeros((DR, n, nslot), np.int64)
        self.shots = [None] * DR                             # the frame's shots (see _cfd_shots)
        self.trig = None                                     # the map's jump pads and teleporters: their boxes


class _Rows:
    """the shells of one replay job: one row a (combination, shell)"""
    KEYS = ("k", "own", "w", "rp", "rv", "age", "rest", "rbase")

    def __init__(self):
        self.k = np.zeros(0, np.int64)
        self.own = np.zeros(0, bool)
        self.w = np.zeros(0, np.int64)
        self.rp = np.zeros((0, 3), np.float32)
        self.rv = np.zeros((0, 3), np.float32)
        self.age = np.zeros(0, np.float32)
        self.rest = np.zeros(0, bool)
        self.rbase = np.zeros((0, 3), np.float32)

    def add(self, **kw):
        for key in self.KEYS:
            setattr(self, key, np.concatenate([getattr(self, key), np.asarray(kw[key], getattr(self, key).dtype)]))

    def keep(self, m):
        for key in self.KEYS:
            setattr(self, key, getattr(self, key)[m])


class GameCFDodgePart:
    """2e, the dodge (see the module's note)"""

    # ------------------------------------------------------------------ the frame record
    def _cfd_ring(self):
        C = self.cf
        dg = getattr(C, "dg", None)
        if dg is None:
            ps = self.w.state_size()
            if ps <= 0:
                raise RuntimeError("the dodge's label (COUNTERFACTUALS) needs the engine's library with qsim_save_one and qsim_load_one "
                                   "(data/game/qsim5.dll, game/engine/build.bat)")
            dg = C.dg = DodgeRing(self.n, ps, len(self.substeps), self.ra.shape[1])
            n, L = self.n, LABEL_RING
            C.cfd = np.zeros((L, n, NK), np.float32)
            C.cfd_mask = np.zeros((L, n, NK), bool)
            C.cfd_played = np.full((L, n), -1, np.int8)
            C.cfd_due = np.zeros((L, n), bool)
            C.cfd_ok = np.zeros((L, n), bool)
            C.cfd_skip = np.zeros((L, n), bool)
            C.dodge_log = None                               # (a test sets a list: each replayed job's record)
            C.dodge_cost = None                              # (a test or a measure sets a dict: seconds by part)
        return dg

    def _cfd_begin(self, rec):
        """(the step's start, from cf_common._cf_begin) his movement state saved; the frame-start facts; the combinations his fingers can
        play this frame"""
        C, n = self.cf, self.n
        dg = self._cfd_ring()
        t, r = C.t, C.t % SHOT_RING
        d = t % DR
        dg.fr[d] = t
        save = self.w.fast["qsim_save_one"]
        base, stride = dg.ps[d].ctypes.data, dg.ps.shape[2]
        live = C.alive0[r] & C.on[r]
        for i in np.nonzero(live)[0]:
            save(int(i), base + int(i) * stride)
        dg.vis[d] = self._cf_s0["vis"]
        dg.duck0[d] = np.asarray(self.duck, bool)[:n]
        dg.wait[d] = np.asarray(self.rsp_wait, np.float32)[:n]
        dg.before[d] = np.asarray(self.state, np.float32)[:n]
        dg.ra[d], dg.rp[d], dg.rv[d] = self.ra[:n], self.rp[:n], self.rv[:n]
        dg.rage[d], dg.rrest[d], dg.rbase[d], dg.rw[d] = self.rage[:n], self.rrest[:n], self.rbase[:n], self.rw[:n]
        dg.mask[d], dg.pred[d], dg.keys_ok[d], dg.played[d] = False, -1, False, -1
        dg.shots[d] = None
        who = live & (np.asarray(self.script)[:n] == 0)
        idx = np.nonzero(who)[0]
        if not len(idx):
            return
        a = np.array(rec.actions, np.int64, copy=True)
        if a.ndim == 2 and a.shape[1] == len(ACTION_DIMS) + 1:   # (the keep column cut, as _step_take_actions cuts it)
            a = a[:, :-1]
        a = a[:n]
        if not self.key_limits:                              # (no finger limits: every combination plays, the draw is played)
            dg.mask[d, idx] = True
            dg.pred[d, idx] = combo_index(a[idx, :3])
            return
        ke = np.asarray(self.seat("KEY_EVERY"))[:n]
        idx = idx[ke[idx] == 1]                             # (the finger copy answers KEY_EVERY 1 only: keys_will_play's rule)
        if not len(idx):
            return
        fs = fingers_before(self)
        for nm in fs.NAMES:                                  # (the seats asked, then one copy a combination)
            v = getattr(fs, nm)
            if v is not None and np.ndim(v) >= 1 and len(v) >= n:
                setattr(fs, nm, np.asarray(v)[idx])
        m = len(idx)
        fs.tile(NK)
        A = np.repeat(a[idx][None], NK, 0)
        A[:, :, :3] = COMBOS[:, None, :]
        A = A.reshape(NK * m, -1)
        walk_no_jump(A)
        if A.shape[1] > 8:
            A[:, 8] = 0
        whoT = np.ones(NK * m, bool)
        GameKeysPart._fingers(_NoBook(), fs, A, whoT, whoT.copy(), False)
        got = combo_index(A[:, :3]).reshape(NK, m)
        mk = np.zeros((m, NK), bool)
        mk[np.repeat(np.arange(m)[None], NK, 0).ravel(), got.ravel()] = True
        dg.mask[d, idx] = mk
        dg.pred[d, idx] = got[combo_index(a[idx, :3]), np.arange(m)]

    def _cfd_shots(self, rec):
        """(just before the frame's shots leave, from cf_common._cf_before_shots) what the game played and moved him with; the shots of
        the frame as _step_shots makes them (the machine guns' spread from a copy of the game's random stream: the game's own draws, the
        stream itself untouched)"""
        C, n = self.cf, self.n
        dg = C.dg
        d = C.t % DR
        played = combo_index(np.asarray(rec.act)[:n, :3])
        dg.played[d] = played
        dg.keys_ok[d] = (dg.pred[d] >= 0) & (dg.pred[d] == played)
        dg.walk[d] = np.asarray(rec.walk, bool)[:n]
        dg.moves[d] = np.asarray(rec.moves)[:n]
        for s_, (ang_, ms_) in enumerate(self.kn_subs):
            dg.ang[d, s_] = np.asarray(ang_)[:n]
            dg.ms[d, s_] = ms_
        dg.st_shots[d] = np.asarray(rec.state, np.float32)[:n]
        dg.duck1[d] = np.asarray(self.duck, bool)[:n]
        if dg.ps_move is not None:                           # (the name test: his state after the move)
            save = self.w.fast["qsim_save_one"]
            base, stride = dg.ps_move[d].ctypes.data, dg.ps_move.shape[2]
            for i in range(n):
                save(int(i), base + i * stride)
        if not rec.shots_out[:n].any():
            return
        # ---- the shots' eye and aim, as game_weapons._step_shots makes them
        yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
        aim_dir = _stack(
            [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
        ).astype(np.float32)
        eye = self._eye(rec.state)
        if rec.shots_first_sub.any():
            yaw_rad = np.where(rec.shots_first_sub, np.radians(rec.yaw_sub1), yaw_rad)
            aim_dir[rec.shots_first_sub] = _stack(
                [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
            ).astype(np.float32)[rec.shots_first_sub]
            eye[rec.shots_first_sub] = self._eye(rec.state_sub1)[rec.shots_first_sub]
        rng = None
        out = dict(shooter=[], wpn=[], eye=[], aim=[], end=[], yaw=[], pitch=[])
        for shooter in np.nonzero(rec.shots_out)[0]:
            wpn = int(rec.shots_weapon[shooter])
            kind = W_KIND[wpn]
            end = np.zeros(3, np.float32)
            if kind not in ("proj", "pellet"):               # an instant shot: its line (game_weapons._shot_instant)
                shot_dir = aim_dir[shooter]
                if MG_SPREAD > 0 and wpn in (MG, HMG):        # (the game's own draws, from a copy of its stream)
                    if rng is None:
                        bg = type(self.rng.bit_generator)()
                        bg.state = self.rng.bit_generator.state
                        rng = np.random.Generator(bg)
                    side_axis = np.cross(shot_dir, np.array([0.0, 0.0, 1.0], np.float32))
                    side_axis = side_axis / (_norm(side_axis) + 1e-6)
                    up_axis = np.cross(shot_dir, side_axis)
                    spread_angle_rad = rng.random() * 2 * math.pi
                    side_share, up_share = (
                        math.cos(spread_angle_rad) * (2.0 * rng.random() - 1.0),
                        math.sin(spread_angle_rad) * (2.0 * rng.random() - 1.0),
                    )
                    shot_dir = shot_dir + (side_axis * side_share + up_axis * up_share) * math.tan(math.radians(MG_SPREAD))
                    shot_dir = (shot_dir / _norm(shot_dir)).astype(np.float32)
                end = self._shot_line(eye[shooter:shooter + 1], shot_dir[None, :], W_RANGE[wpn])[1][0]
            out["shooter"].append(int(shooter))
            out["wpn"].append(wpn)
            out["eye"].append(np.asarray(eye[shooter], np.float32))
            out["aim"].append(np.asarray(aim_dir[shooter], np.float32))
            out["end"].append(np.asarray(end, np.float32))
            out["yaw"].append(float(yaw_rad[shooter]))
            out["pitch"].append(float(pitch_rad[shooter]))
        dg.shots[d] = dict(shooter=np.array(out["shooter"], np.int64), wpn=np.array(out["wpn"], np.int64),
                           eye=np.array(out["eye"], np.float32).reshape(-1, 3), aim=np.array(out["aim"], np.float32).reshape(-1, 3),
                           end=np.array(out["end"], np.float32).reshape(-1, 3), yaw=out["yaw"], pitch=out["pitch"])

    def _cfd_flight(self, rec):
        """(just before the shells fly, from cf_common._cf_before_flight) the state they fly against"""
        C = self.cf
        C.dg.st_fly[C.t % DR] = np.asarray(rec.state, np.float32)[:self.n]

    # ------------------------------------------------------------------ the label
    def _cfd_end(self, rec):
        """(the frame's end, from cf_common._cf_end) this frame's label cleared; the label of the frame DODGE - 1 back worked out"""
        C, n = self.cf, self.n
        dg = C.dg
        t = C.t
        li = t % LABEL_RING
        C.cfd[li], C.cfd_mask[li], C.cfd_played[li] = 0.0, False, -1
        C.cfd_due[li], C.cfd_ok[li], C.cfd_skip[li] = False, False, False
        t0 = t - (DODGE - 1)
        if t0 < 0 or any(dg.fr[(t0 + j) % DR] != t0 + j for j in range(DODGE)) or C.lab_t[t0 % LABEL_RING] != t0:
            return
        if any(C.fr_t[(t0 + j) % SHOT_RING] != t0 + j for j in range(DODGE)):
            return
        d0, r0, l0 = t0 % DR, t0 % SHOT_RING, t0 % LABEL_RING
        enemy = np.asarray(self._others_arr())[:n, 0]
        who = C.alive0[r0] & C.on[r0] & (np.asarray(self.script)[:n] == 0)
        # the frames counted: to his real death or the round's end (that frame in)
        ncount = np.full(n, DODGE, np.int64)
        cut = np.zeros(n, bool)
        for j in range(DODGE):
            rj = (t0 + j) % SHOT_RING
            stop = (C.me_died[rj] | C.done[rj]) & ~cut
            ncount[stop] = j + 1
            cut |= stop
        real = np.zeros(n)
        for j in range(DODGE):
            rj = (t0 + j) % SHOT_RING
            real += np.where(j < ncount, C.real_e[rj][enemy] + C.real_s[rj], 0.0)     # (real_e: what each dealt his enemy)
        soon = self._cfd_soon(d0, enemy, who)
        due = who & (dg.vis[d0] | soon | (real > 0))
        C.cfd_due[l0] = due
        C.cfd_played[l0] = np.where(due, dg.played[d0], -1).astype(np.int8)
        ok_keys = due & dg.keys_ok[d0]
        C.cfd_mask[l0] = np.where(ok_keys[:, None], dg.mask[d0], False)
        C.cfd[l0] = 0.0
        if self.G != 2:                                      # (a duel's two players only: the game's nearest-body rules are not worked out)
            return
        tick = getattr(C, "dodge_cost", None)
        for i in np.nonzero(ok_keys)[0]:
            i = int(i)
            ks = np.nonzero(dg.mask[d0, i])[0]
            if len(ks) <= 1:                                 # (one combination: nothing to compare)
                C.cfd_ok[l0, i] = C.cfd_skip[l0, i] = True
                continue
            if not self._cfd_reach(i, int(enemy[i]), t0, int(ncount[i])):
                C.cfd_ok[l0, i] = C.cfd_skip[l0, i] = True
                if tick is not None:
                    tick["skipped"] = tick.get("skipped", 0) + 1
                continue
            cost = self._cfd_job(i, int(enemy[i]), t0, int(ncount[i]), ks)
            kp = int(dg.played[d0, i])
            C.cfd[l0, i, ks] = ((cost - cost[list(ks).index(kp)]) / SCALE).astype(np.float32)
            C.cfd_ok[l0, i] = True
            if tick is not None:
                tick["jobs"] = tick.get("jobs", 0) + 1
                tick["combos"] = tick.get("combos", 0) + len(ks)

    def _cfd_soon(self, d0, enemy, who):
        """[n] an enemy shell (in flight at the frame's start, or leaving on it) passes within its splash radius of his box within
        SHELL_SOON along a flight with no wall"""
        dg = self.cf.dg
        n = self.n
        out = np.zeros(n, bool)
        taus = np.arange(0.0, SHELL_SOON + 1e-9, DT)
        sh = dg.shots[d0]
        has = dg.ra[d0][enemy].any(1)
        if sh is not None:
            has |= np.isin(enemy, sh["shooter"][np.isin(sh["wpn"], (RL, PG, GL))])
        for i in np.nonzero(who & has)[0]:
            e = int(enemy[i])
            ps, vs, ws = [], [], []
            for k in np.nonzero(dg.ra[d0, e])[0]:
                ps.append(dg.rp[d0, e, k])
                vs.append(np.zeros(3, np.float32) if dg.rrest[d0, e, k] else dg.rv[d0, e, k])
                ws.append(int(dg.rw[d0, e, k]) if not dg.rrest[d0, e, k] else -int(dg.rw[d0, e, k]) - 1)
            if sh is not None:
                for q in np.nonzero((sh["shooter"] == e) & np.isin(sh["wpn"], (RL, PG, GL)))[0]:
                    w = int(sh["wpn"][q])
                    ps.append(sh["eye"][q] + sh["aim"][q] * 14.0)
                    vs.append(sh["aim"][q] * P_SPEED[w])
                    ws.append(w)
            if not ps:
                continue
            c = dg.before[d0, i, :3].astype(np.float64)
            top = TOP_DUCK if dg.duck0[d0, i] else TOP
            for p, v, w in zip(ps, vs, ws):
                rest = w < 0
                w = -w - 1 if rest else w
                g = 0.0 if (rest or w != GL) else 800.0
                pts = np.asarray(p, np.float64)[None, :] + np.asarray(v, np.float64)[None, :] * taus[:, None]
                pts[:, 2] -= 0.5 * g * taus ** 2
                if (box_dist(pts, c, top) < float(P_RADIUS[w])).any():
                    out[i] = True
                    break
        return out

    def _cfd_reach(self, i, e, t0, nc):
        """can anything of frames t0 .. t0 + nc - 1 reach any of his alternatives (the module's note)?"""
        dg = self.cf.dg
        d0 = t0 % DR
        c = dg.before[d0, i, :3].astype(np.float64)
        R = float(np.linalg.norm(dg.before[d0, i, 3:6])) * DODGE * DT + REACH_PAD
        if dg.trig is None:
            boxes = []
            if hasattr(self.w.lib, "qsim_model_bounds"):
                import ctypes
                self.w.lib.qsim_model_bounds.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
                for _cls, model, _dest in self.w.triggers:
                    b = np.zeros(6, np.float32)
                    self.w.lib.qsim_model_bounds(int(model[1:]), b)
                    boxes.append(b.astype(np.float64))
            dg.trig = np.array(boxes, np.float64).reshape(-1, 6)
        if len(dg.trig):
            q = np.clip(c[None, :], dg.trig[:, :3], dg.trig[:, 3:])
            if (np.linalg.norm(q - c[None, :], axis=1) < R + BOX_REACH).any():
                return True
        for j in range(nc):
            dj = (t0 + j) % DR
            if j == 0:                                       # his own shells in flight, the enemy's, at the window's start
                for owner in (e, i):
                    for k in np.nonzero(dg.ra[d0, owner])[0]:
                        w = int(dg.rw[d0, owner, k])
                        fly = float(np.linalg.norm(dg.rv[d0, owner, k])) * nc * DT + 5.0
                        if np.linalg.norm(dg.rp[d0, owner, k] - c) < R + fly + float(P_RADIUS[w]) + BOX_REACH:
                            return True
            sh = dg.shots[dj]
            if sh is None:
                continue
            for q in range(len(sh["shooter"])):
                s_, w = int(sh["shooter"][q]), int(sh["wpn"][q])
                if s_ == i and W_KIND[w] == "proj":
                    return True                              # (his own shell leaves from his replayed place)
                if s_ != e:
                    continue
                if W_KIND[w] == "proj":
                    fly = float(P_SPEED[w]) * (nc - j) * DT + 60.0
                    if np.linalg.norm(sh["eye"][q] - c) < R + fly + float(P_RADIUS[w]) + BOX_REACH:
                        return True
                elif j >= 1:                                 # (frame t0's instant shots meet the same box for every combination)
                    if W_KIND[w] == "pellet":
                        return True
                    if seg_point_dist(sh["eye"][q][None].astype(np.float64), sh["end"][q][None].astype(np.float64), c)[0] < R + BOX_REACH:
                        return True
        return False

    def _cfd_job(self, i, e, t0, nc, ks):
        """the costs [len(ks)] of his combinations ks on frame t0 (the module's note)"""
        import time
        C = self.cf
        dg = C.dg
        tick = getattr(C, "dodge_cost", None)
        t_a = time.perf_counter()
        nkk = len(ks)
        d0 = t0 % DR
        ds = [(t0 + j) % DR for j in range(nc)]
        f = self.w.fast
        save, load, step1, get = f["qsim_save_one"], f["qsim_load_one"], f["qsim_step_one"], f["qsim_get"]
        cur = np.zeros(dg.ps.shape[2], np.uint8)
        save(i, cur.ctypes.data)
        moves = np.ascontiguousarray(body_moves(COMBOS[ks], np.full(nkk, dg.walk[d0, i])))   # [K, 3] int8
        ang = np.ascontiguousarray(np.stack([dg.ang[dj, :, i] for dj in ds], 0), np.float32)   # [nc, nsub, 2]
        ms = [[int(dg.ms[dj, s_]) for s_ in range(dg.nsub)] for dj in ds]
        buf = np.zeros((i + 1, 8), np.float32)
        sub1 = np.zeros((nkk, nc, 8), np.float32)
        end = np.zeros((nkk, nc, 8), np.float32)
        test = dg.ps_move is not None
        kp = int(dg.played[d0, i])
        pbytes = np.zeros((nc, dg.ps.shape[2]), np.uint8) if test else None
        ps0 = dg.ps[d0, i]
        a_base, a_str = ang.ctypes.data, ang.strides
        m_base = moves.ctypes.data
        for kk in range(nkk):
            load(i, ps0.ctypes.data)
            mv = m_base + kk * 3
            for j in range(nc):
                for s_ in range(dg.nsub):
                    step1(i, mv, a_base + j * a_str[0] + s_ * a_str[1], ms[j][s_])
                    if s_ == 0:
                        get(i + 1, buf.ctypes.data)
                        sub1[kk, j] = buf[i]
                get(i + 1, buf.ctypes.data)
                end[kk, j] = buf[i]
                if test and int(ks[kk]) == kp:
                    save(i, pbytes[j].ctypes.data)
        load(i, cur.ctypes.data)                              # (his real state back, byte for byte)
        t_b = time.perf_counter()
        # ---- his crouch: the key, kept under a low ceiling when he lets it go (game_step._step_move)
        duck_keys = COMBOS[ks, 2] == 2
        duck_end = np.zeros((nkk, nc), bool)
        prev = np.full(nkk, bool(dg.duck0[d0, i]))
        head_corners = np.array(
            [[0.0, 0.0, 15.5], [-14.5, -14.5, 15.5], [-14.5, 14.5, 15.5], [14.5, -14.5, 15.5], [14.5, 14.5, 15.5]], np.float32)
        for j in range(nc):
            now = duck_keys.copy()
            up = np.nonzero(prev & ~duck_keys)[0]
            if len(up):
                starts = (end[up, j, None, :3] + head_corners[None, :, :]).reshape(-1, 3).astype(np.float32)
                frac = self.w.rays(starts, np.array([[0.0, 0.0, 1.0]], np.float32), 16.5)[:, 0].reshape(len(up), 5)
                now[up[frac.min(1) < 1.0]] = True
            duck_end[:, j] = now
            prev = now
        # ---- the box each frame's instant shots meet (the frame's start)
        box0 = np.zeros((nkk, nc, 3), np.float32)
        duck0 = np.zeros((nkk, nc), bool)
        box0[:, 0] = dg.before[d0, i, :3]
        duck0[:, 0] = dg.duck0[d0, i]
        if nc > 1:
            box0[:, 1:] = end[:, :nc - 1, :3]
            duck0[:, 1:] = duck_end[:, :nc - 1]
        inst = np.zeros((nkk, nc))
        shell_e = np.zeros((nkk, nc))
        own = np.zeros((nkk, nc))
        for j in range(nc):
            sh = dg.shots[ds[j]]
            if sh is None:
                continue
            for q in np.nonzero(sh["shooter"] == e)[0]:
                w = int(sh["wpn"][q])
                if W_KIND[w] == "proj":
                    continue
                eye = sh["eye"][q]
                if W_KIND[w] == "pellet":                    # the shotgun: the blast's own rule (game_weapons._shot_pellets)
                    for kk in range(nkk):
                        center_dz, half_height = (-4.0, 20.0) if duck0[kk, j] else (4.0, 28.0)
                        aim_point = box0[kk, j] + np.array([0, 0, center_dz], np.float32)
                        to_target = aim_point - eye
                        dist_units = float(_norm(to_target)) + 1e-6
                        if self.w.trace(eye, aim_point, mask=self.sight)["fraction"] < 0.999:
                            continue
                        flat_dist = math.hypot(to_target[0], to_target[1]) + 1e-6
                        yaw_err_deg = math.degrees(((math.atan2(to_target[1], to_target[0]) - sh["yaw"][q]) + math.pi) % (2 * math.pi)
                                                   - math.pi)
                        pitch_err_deg = math.degrees(-math.atan2(to_target[2], flat_dist) - sh["pitch"][q])
                        inst[kk, j] += float(W_DMG[w] * sg_pellets_landing(dist_units, half_height, yaw_err_deg, pitch_err_deg))
                    continue
                hit = self._seg_box(np.repeat(eye[None], nkk, 0), np.repeat(sh["end"][q][None], nkk, 0), box0[:, j],
                                    np.where(duck0[:, j], TOP_DUCK, TOP))
                inst[:, j] += np.where(hit, float(W_DMG[w]), 0.0)
        t_c = time.perf_counter()
        self._cfd_shells(i, e, t0, nc, ks, sub1, end, duck_end, shell_e, own)
        t_d = time.perf_counter()
        cost = (inst + shell_e).sum(1) + OWN_SPLASH * own.sum(1)
        if C.dodge_log is not None:                          # (a test's record of each job)
            kk = list(ks).index(kp)
            C.dodge_log.append(dict(t0=int(t0), seat=i, nc=nc, ks=np.array(ks), kp=kp, inst=inst[kk].copy(), shell=shell_e[kk].copy(),
                                    own=own[kk].copy(), end=end[kk].copy(), sub1=sub1[kk].copy(), duck=duck_end[kk].copy(),
                                    bytes=pbytes, moves=moves[kk].copy(), cost=cost.copy()))
        if tick is not None:
            for nm, x in (("move", t_b - t_a), ("instant", t_c - t_b), ("shells", t_d - t_c)):
                tick[nm] = tick.get(nm, 0.0) + x
        return cost

    # ------------------------------------------------------------------ the shells of a job
    def _cfd_dry(self, s_row, duck_row, i, base_s, base_duck, base_wait):
        """the copy that changes nothing, with his replayed place and crouch, and the frame's own waits to respawn (the game's are three
        frames later)"""
        dry = self.__dict__.get("_cfd_dry_copy")
        if dry is None:
            dry = self._cfd_dry_copy = _Dry(self)
        s = np.array(base_s, np.float32, copy=True)
        s[i, :8] = s_row
        dk = np.array(base_duck, bool, copy=True)
        dk[i] = duck_row
        object.__setattr__(dry, "duck", dk)
        object.__setattr__(dry, "rsp_wait", np.array(base_wait, copy=True))
        return dry, s

    def _cfd_burst(self, i, e, own, w, ep, direct_on, hit_dir, back, kk, j, phase, end, duck_end, t0):
        """a burst of a replay: his damage from it (the enemy's shell: the damage it deals him; his own: his own splash)"""
        dg = self.cf.dg
        dj = (t0 + j) % DR
        me = end[kk, j]
        if direct_on != i and float(_norm(np.asarray(ep, np.float32) - me[:3])) > float(P_RADIUS[w]) + FAR:
            return 0.0
        base = dg.st_shots[dj] if phase == 0 else dg.st_fly[dj]
        full_s = np.array(self.state, np.float32, copy=True)
        full_s[:self.n] = base
        full_d = np.array(self.duck, bool, copy=True)
        full_d[:self.n] = dg.duck1[dj]
        full_w = np.array(self.rsp_wait, copy=True)
        full_w[:self.n] = dg.wait[dj]
        dry, s = self._cfd_dry(me, bool(duck_end[kk, j]), i, full_s, full_d, full_w)
        n = len(s)
        st = dict(dmg_taken=np.zeros(n, np.float32), dmg_enemy=np.zeros(n, np.float32), dmg_self=np.zeros(n, np.float32),
                  attacker=np.full(n, -1), kill_w={}, kicked=False, by={}, killer=np.full(n, -1))      # (the burst's book: _explode's keys)
        shooter = i if own else e
        GameWeaponsProjPart._explode(dry, int(shooter), int(w), ep, direct_on, hit_dir, s, st, back=back)
        return float(st["dmg_self"][i]) if own else float(st["dmg_enemy"][i])

    def _cfd_shells(self, i, e, t0, nc, ks, sub1, end, duck_end, shell_e, own):
        """the shells of frames t0 .. t0 + nc - 1 for every combination: in flight at the window's start and fired in it, launched and
        flown as the game launches and flies them (game_weapons_proj._shot_projectile, _fire_launch, _fly_point; vectorised over the
        combinations as cf_weapon's shells), each burst by the game's burst code on the copy that changes nothing"""
        dg = self.cf.dg
        nkk = len(ks)
        d0 = t0 % DR
        nslot = dg.nslot
        R = _Rows()
        for owner, is_own in ((e, False), (i, True)):
            for k in np.nonzero(dg.ra[d0, owner])[0]:
                R.add(k=np.arange(nkk), own=np.full(nkk, is_own), w=np.full(nkk, dg.rw[d0, owner, k]),
                      rp=np.repeat(dg.rp[d0, owner, k][None], nkk, 0), rv=np.repeat(dg.rv[d0, owner, k][None], nkk, 0),
                      age=np.full(nkk, dg.rage[d0, owner, k]), rest=np.full(nkk, dg.rrest[d0, owner, k]),
                      rbase=np.repeat(dg.rbase[d0, owner, k][None], nkk, 0))
        mask_fly = PLAYER_MASK if self.sight is None else self.sight
        for j in range(nc):
            dj = (t0 + j) % DR
            sh = dg.shots[dj]
            st_shots, duck1 = dg.st_shots[dj], dg.duck1[dj]
            me = end[:, j, :3]
            my_top = np.where(duck_end[:, j], TOP_DUCK, TOP)
            # ---- the launches of the frame
            if sh is not None:
                for q in np.nonzero(np.isin(sh["shooter"], (i, e)) & np.isin(sh["wpn"], (RL, PG, GL)))[0]:
                    w = int(sh["wpn"][q])
                    is_own = int(sh["shooter"][q]) == i
                    aim = sh["aim"][q]
                    free = np.array([((R.k == kk) & (R.own == is_own)).sum() < nslot for kk in range(nkk)])
                    if not free.any():
                        continue
                    if is_own:                               # his own shell leaves from his replayed place
                        body_c = np.repeat(st_shots[e, :3][None], nkk, 0)
                        body_top = np.full(nkk, TOP_DUCK if duck1[e] else TOP)
                        body_id = e
                    else:
                        body_c, body_top, body_id = me, my_top, i
                    if w == RL:                              # (_shot_projectile: the muzzle at the first of the frame's three moves)
                        if is_own:
                            before = dg.before[d0, i, :3][None] if j == 0 else end[:, j - 1, :3]
                            before = np.broadcast_to(before, (nkk, 3)).astype(np.float32)
                            ofm = before + (me - before) / 3.0
                            hv = np.zeros((nkk, 3), np.float32)
                            hv[:, 2] = np.where(duck_end[:, j], np.float32(RL_EYE_PT - (VIEW_H - VIEW_H_DUCK)), np.float32(RL_EYE_PT))
                            muzzle = np.trunc(ofm + hv + aim[None] * 14.0).astype(np.float32)
                        else:
                            muzzle = np.repeat(self._cfd_enemy_muzzle(e, t0, j)[None], nkk, 0)
                        stretch_units = RL_AHEAD_PT + DT * P_SPEED[RL]
                        frac = [self.w.trace(muzzle[kk], muzzle[kk] + aim * stretch_units, mask=self.sight)["fraction"]
                                for kk in range(nkk)]                # (python floats, as the game's trace hands them)
                        stop = np.array([muzzle[kk] + aim * min(RL_AHEAD_PT, frac[kk] * stretch_units) for kk in range(nkk)],
                                        np.float32).reshape(nkk, 3)
                        frac = np.array(frac, np.float64)
                        met = self._seg_box(muzzle, stop, body_c, body_top)
                        now = met | (frac * stretch_units <= RL_AHEAD_PT)
                        for kk in np.nonzero(free & now)[0]:
                            sp = stop[kk]
                            if met[kk]:
                                sp = self._box_entry(muzzle[kk], stop[kk].astype(np.float32), body_c[kk], float(body_top[kk]))
                            dmg = self._cfd_burst(i, e, is_own, RL, sp.astype(np.float32), body_id if met[kk] else None,
                                                  aim if met[kk] else None, aim, kk, j, 0, end, duck_end, t0)
                            (own if is_own else shell_e)[kk, j] += dmg
                        fl = np.nonzero(free & ~now)[0]
                        if len(fl):
                            R.add(k=fl, own=np.full(len(fl), is_own), w=np.full(len(fl), RL),
                                  rp=muzzle[fl] + aim[None] * (RL_AHEAD_PT - DT * P_SPEED[RL]),
                                  rv=np.repeat(np.trunc(aim * P_SPEED[RL])[None], len(fl), 0), age=np.zeros(len(fl), np.float32),
                                  rest=np.zeros(len(fl), bool), rbase=muzzle[fl])
                        continue
                    # plasma and grenades: _fire_launch
                    if w == GL:
                        lofted = aim.copy()
                        lofted[2] += 0.2
                        rv0 = (lofted / _norm(lofted) * P_SPEED[w]).astype(np.float32)
                    else:
                        rv0 = (aim * P_SPEED[w]).astype(np.float32)
                    if is_own:
                        eye_k = sub1[:, j, :3].copy()
                        eye_k[:, 2] += np.where(duck_end[:, j], VIEW_H_DUCK, VIEW_H)
                    else:
                        eye_k = np.repeat(sh["eye"][q][None], nkk, 0)
                    g_ = 800.0 if w == GL else 0.0
                    mz = np.trunc(eye_k + aim[None] * FIRE_MZ).astype(np.float32)
                    v0 = np.trunc(rv0).astype(np.float32)
                    ta = FIRE_FLY - DT
                    pa = (mz + v0[None] * ta).astype(np.float32)
                    pa[:, 2] -= 0.5 * g_ * ta * ta
                    if ta > 0:
                        fr = self.w.lines(mz, pa, mask=mask_fly)
                        hp_ = (mz + (pa - mz) * fr[:, None]).astype(np.float32)
                        met = self._seg_box(mz, hp_, body_c, body_top)
                        gone = met | ((fr < 1) & (w != GL))
                    else:
                        fr = np.ones(nkk, np.float32)
                        met = gone = np.zeros(nkk, bool)
                        hp_ = pa
                    for kk in np.nonzero(free & gone)[0]:
                        ep = hp_[kk]
                        if met[kk]:
                            ep = self._box_entry(mz[kk], hp_[kk], body_c[kk], float(body_top[kk]))
                        dq = pa[kk] - mz[kk]
                        dirq = (dq / max(1e-6, float(_norm(dq)))).astype(np.float32)
                        dmg = self._cfd_burst(i, e, is_own, w, self._snap_towards(ep, mz[kk]), body_id if met[kk] else None,
                                              dirq if met[kk] else None, None, kk, j, 0, end, duck_end, t0)
                        (own if is_own else shell_e)[kk, j] += dmg
                    fl = np.nonzero(free & ~gone)[0]
                    if len(fl):
                        at_wall = fr[fl] < 1
                        R.add(k=fl, own=np.full(len(fl), is_own), w=np.full(len(fl), w),
                              rp=np.where(at_wall[:, None], mz[fl], pa[fl]),
                              rv=np.where(at_wall[:, None], v0[None], (v0 - np.array([0.0, 0.0, g_ * ta], np.float32))[None]),
                              age=np.zeros(len(fl), np.float32), rest=np.zeros(len(fl), bool), rbase=mz[fl])
            # ---- the shells fly (game_weapons_proj._fly_point, as cf_weapon._cf_fly)
            if not len(R.k):
                continue
            st_fly, duck1 = dg.st_fly[dj], dg.duck1[dj]
            gravity = np.where(R.w == GL, 800.0, 0.0).astype(np.float32)
            gravity = np.where(R.rest, 0.0, gravity).astype(np.float32)
            vel_start = R.rv.copy()
            R.rv[:, 2] -= gravity * DT
            R.age += DT
            pos_start = R.rp.copy()
            pos_end = pos_start + vel_start * DT
            pos_end[:, 2] -= 0.5 * gravity * DT * DT
            frac = self.w.lines(pos_start, pos_end, mask=mask_fly)
            stop = (pos_start + (pos_end - pos_start) * frac[:, None]).astype(np.float32)
            fuse_s = np.array([P_FUSE[int(x)] for x in R.w], np.float32)
            fuse_out = (fuse_s > 0) & (R.age >= fuse_s)
            hit_wall = frac < 1
            R.rp = stop
            body_c = np.where(R.own[:, None], st_fly[e, :3][None], end[R.k, j, :3])
            body_duck = np.where(R.own, duck1[e], duck_end[R.k, j])
            body_top = np.where(body_duck, TOP_DUCK, TOP)
            body = self._seg_box(pos_start, stop, body_c, body_top)
            keep = np.ones(len(R.k), bool)
            for q in np.nonzero(body | hit_wall | fuse_out)[0]:
                w, kk, is_own = int(R.w[q]), int(R.k[q]), bool(R.own[q])
                travel = pos_end[q] - pos_start[q]
                travel_len = float(_norm(travel))
                travel_dir = (travel / travel_len).astype(np.float32) if travel_len > 1e-9 else np.array([0.0, 0.0, -1.0], np.float32)
                body_hit, end_pos = None, stop[q]
                if body[q]:
                    body_hit = e if is_own else i
                    end_pos = self._box_entry(pos_start[q], stop[q], body_c[q], float(body_top[q]))
                if body_hit is not None or (hit_wall[q] and w != GL):
                    keep[q] = False
                    end_pos = self._snap_towards(end_pos, R.rbase[q])
                    dmg = self._cfd_burst(i, e, is_own, w, end_pos, body_hit, travel_dir if body_hit is not None else None, None, kk, j,
                                          1, end, duck_end, t0)
                    (own if is_own else shell_e)[kk, j] += dmg
                    continue
                if hit_wall[q]:                              # G_BounceMissile (as _fly_point)
                    wall_trace = self.w.trace(pos_start[q], pos_end[q], mask=self.sight)
                    normal = np.asarray(wall_trace["normal"], np.float32)
                    vel_at_hit = vel_start[q].copy()
                    vel_at_hit[2] -= float(gravity[q]) * (math.floor(1000.0 * DT * (1.0 - float(frac[q])) + 1e-6) / 1000.0)
                    vel_bounced = ((vel_at_hit - 2.0 * float(vel_at_hit @ normal) * normal) * GL_BOUNCE).astype(np.float32)
                    if normal[2] > 0.2 and float(_norm(vel_bounced)) < 40.0:
                        R.rv[q] = 0.0
                        R.rest[q] = True
                        R.rp[q] = np.trunc(stop[q] + normal)
                    else:
                        R.rv[q] = vel_bounced
                        R.rp[q] = stop[q] + normal
                    R.rbase[q] = R.rp[q]
                if fuse_out[q]:                              # G_ExplodeMissile
                    keep[q] = False
                    dmg = self._cfd_burst(i, e, is_own, w, np.trunc(R.rp[q]).astype(np.float32), None, None, None, kk, j, 1, end,
                                          duck_end, t0)
                    (own if is_own else shell_e)[kk, j] += dmg
            R.keep(keep)

    def _cfd_enemy_muzzle(self, e, t0, j):
        """the enemy's rocket's muzzle on frame t0 + j, as _shot_projectile makes it (from his real frame: it does not depend on the
        replays)"""
        dg = self.cf.dg
        dj = (t0 + j) % DR
        sh = dg.shots[dj]
        q = int(np.nonzero((sh["shooter"] == e) & (sh["wpn"] == RL))[0][0])
        aim = sh["aim"][q]
        before, state = dg.before[dj, e], dg.st_shots[dj, e]
        origin_first_move = before[:3] + (state[:3] - before[:3]) / 3.0
        return np.trunc(
            origin_first_move
            + np.array([0.0, 0.0, RL_EYE_PT - (VIEW_H - VIEW_H_DUCK) * float(dg.duck1[dj, e])], np.float32)
            + aim * 14.0
        ).astype(np.float32)
