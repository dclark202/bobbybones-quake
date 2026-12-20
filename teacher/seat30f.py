"""(3.0f, stage S6) THE ONE SEAT RUNNER (CLAUDE.md rule 9; the card's "What the build must also do"; BUILD.md S4 and S6): the seat's side of
the situation block, the stack he was short by, the item picker's and the fight lever's item facts, one frame at a time. The trainer's rollout (teacher/train/rollout_step30.py, rollout30.py), the checks' player
(checks/torch_seats.py TorchSide) and the server (server/seat.py, through TorchSeats) all hold one SeatRunner per network's seats and call
the same methods in the same order:

    R = SeatRunner(n)                                at a game's start
    pk = R.tables(A, yaw, pitch, tables, x, names)   before the network's step: the frame's tables (the brain's placeholders filled from its
                                                     last tick's answers, teacher/fill30f.py fill), packed as the network reads them
                                                     (side30f.pack); A the game's arrays of the seats (game_arrays), yaw / pitch his view
                                                     as the game's truth row holds it (view_of)
    R.after_step(alive, game_start, lost_now)        after the step: the stack he was short by
    R.tick(net, sb, tin, ah_L, pose, trk)            at the brain's tick: its answers held for the fill until the next tick; pose [n, 4] his place and
                                                     yaw at it (teacher/btoken.py pose_from_env, pose_from_aux: the truth row's numbers)
    R.h2_seat(pad, names), R.lever_seat()            the item picker's seat numbers by its layout's names (pad: the game's pad_belief,
                                                     pad_belief() below; 3.0g H3) and the lever's (fill30f)
    R.end_life(gone)                                 a death or a game's end: the brain's answers are no longer known in this life
                                                     (SeatRunner(n, forgets=True), his SEES_ENEMY_RIGHT: nor read by the picker and the lever)
    R.next_answer()                                  (ex_3.0_2) after the network's step: the brain's next-appearance answer and (ex_3.0_3) its places for the enemy
                                                     now and in half a second, handed to the game (its brain_next_in) for the next frame's weapon rows

What the drivers give it is read from the game by the functions below (game_arrays, view_of, shots_of, lost_now, died_of, pad_belief),
so a
driver adds no computation of its own. Nothing here draws a random number. Moved here from rollout_step30.Side30f (stage S5) unchanged in its numbers."""
import numpy as np

from teacher import btoken as btoken_
from teacher import fill30f as fill30f_
from teacher import tracker as tracker_                      # (numpy at module level: the trainer's workers import this module, which
#                                                              never import torch at module level; side30f's torch is imported in tables())

TABLE_ARRAYS = ("wrows", "wrows_add", "wrows_known", "erows", "erows_known", "sit", "sit_known")   # (the game's side tables, observe())
SHOT_ARRAY = "fr_shot"                                       # (game/fair_records.py: the enemy's shots he perceived this frame, by weapon)


class SeatRunner:
    """per seat: the brain's last answers (fill30f.answers / tracker_answers), whether they are known in this life, his yaw at that tick,
    the stack he was short by [n]. forgets: his SEES_ENEMY_RIGHT (DEVIATIONS.md 36): at a life's end the tracker's answers held for the item
    picker and the lever are 0 until the brain's next tick; the margin of the life that ended is still read by the stack he was short by"""

    def __init__(self, n, forgets=False):
        self.n, self.forgets = int(n), bool(forgets)
        self.ended, self.margin = np.zeros(self.n, bool), np.zeros(self.n)   # (a life ended since the last step; the margin held then)
        self.short = np.zeros(self.n)
        self.known = np.zeros(self.n, bool)
        self.yaw_tick = np.zeros(self.n)
        self.pos_tick, self.age = np.zeros((self.n, 3)), 0     # (his place at the brain's tick; the frames since it)
        self.ans = None
        self.trk = np.zeros((self.n, len(tracker_.OUTS)))
        self.trk_x = np.zeros((self.n, len(tracker_.OUTS30F)))
        self.sit = self.sit_known = None

    def end_life(self, gone):
        """a death or a round's end: the brain's answers are no longer known in this life"""
        gone = np.asarray(gone, bool)
        self.known &= ~gone
        if self.forgets and gone.any():
            self.margin = np.where(gone & ~self.ended, np.asarray(self.trk_x, np.float64)[:, tracker_.X_MARGIN], self.margin)
            self.ended = self.ended | gone
            self.trk, self.trk_x = (np.where(gone[:, None], 0.0, x) for x in (self.trk, self.trk_x))

    def tables(self, A, yaw_now, pitch_now, tables, x=None, x_names=None):
        """the frame's tables as the network reads them (side30f.pack), the brain's placeholders filled from its last answers
        (fill30f.fill) on copies of the game's arrays A (wrows, wrows_add, wrows_known, erows, erows_known, sit, sit_known)"""
        import situation as SI_                              # (the game's: every driver has game/ on its path)
        from teacher import side30f as side30f_
        self.age += 1                                        # (once a frame, before the network's step)
        sit, sk = np.array(A["sit"], np.float64), np.array(A["sit_known"], np.float64)
        er, ek = np.array(A["erows"], np.float64), np.array(A["erows_known"], np.float64)
        if self.ans is not None:
            seen = sit[:, SI_.IX["the enemy seen now"]] > 0.5
            fill30f_.fill(sit, sk, er, ek, self.ans, self.known, seen, yaw_now, pitch_now, self.yaw_tick)
        self.sit, self.sit_known = sit.astype(np.float32), sk.astype(np.float32)
        src = _Src(wrows=A["wrows"], wrows_add=A["wrows_add"], wrows_known=A["wrows_known"], erows=er.astype(np.float32),
                   erows_known=ek.astype(np.float32), sit=self.sit, sit_known=self.sit_known)
        return side30f_.pack(src, tables, x=x, x_names=x_names)

    def tick(self, net, sb, tin, ah_L, pose, trk_mod):
        """the brain ticked: its answers held for the fill until the next tick"""
        if not hasattr(net.ahead, "both") or not hasattr(trk_mod, "both"):
            raise ValueError("a 3.0f network's seat runner fills the block from the brain's new readouts (S4b): its save holds no widened "
                             "readout ahead or tracker (teacher/train/make_start_30gnc.py widen)")
        ans = fill30f_.answers(net, sb, ah_L)
        self.trk, self.trk_x = fill30f_.tracker_answers(trk_mod, tin)
        ans.update(trk=self.trk, trk_x=self.trk_x)
        self.ans = ans
        pose = np.asarray(pose, np.float64)
        self.yaw_tick, self.pos_tick, self.age = pose[:, 3].copy(), pose[:, :3].copy(), 0
        self.known[:] = True

    def next_answer(self):
        """(ex_3.0_2) the brain's answer of where the enemy next appears, as held from its last tick, for the game (its brain_next_in: the
        weapon rows' "where he appears" columns): d [n, 3] the readout's direction (fill30f's ax[:, 5:8], his facing at the tick), yaw_tick
        [n], dist [n] its distance in half a second (thousands of units: |ax[:, 0:3]|, as the block's "his distance in half a second"),
        known [n] (answered in this life). Every driver hands it to the game after the network's step (rule 9). (ex_3.0_3, for the splash spot of a
        hidden enemy, game/splash_spot.py) now [n, 3] the place its tracker (net.track) gives the enemy at the tick, half [n, 3] its place for him half a
        second after it, in the map's units; sd [n, 2] the spread across each gives itself; age [n] the frames since the tick. The half second's
        place is two answers of the readout ahead, each counted by how sure it is of itself (1 / its spread squared): its own answer for half a
        second, and halfway from the place now to its answer for one second. (3.0d's end never learnt the first: it answers his own place with a
        spread of 800 units until the run has taught it; alone it would put the enemy on himself)"""
        if self.ans is None:
            return no_answer(self.n)
        from teacher import ahead as ahead_                  # (torch: not at module level, see above)
        ax, tk = (np.asarray(self.ans[k], np.float64)[:self.n] for k in ("ahead_x", "track"))
        place, sd = [], []
        a1 = np.asarray(self.ans["ahead"], np.float64)[:self.n, 0:5]   # (the readout ahead's first horizon: one second)
        for o, ls in ((tk, btoken_.TRK_LS["ls_xy"]), (ax, ahead_.LS_XY), (a1, ahead_.LS_XY)):
            x, y = btoken_._turn(self.yaw_tick, o[:, 0] * 1000.0, o[:, 1] * 1000.0)   # (forward, left, up in his facing at the tick -> the map)
            place.append(self.pos_tick + np.stack([x, y, o[:, 2] * 1000.0], 1))
            sd.append(np.exp(btoken_._squash(o[:, 3], *ls)) * 1000.0)
        between, sd_b = (place[0] + place[2]) / 2.0, (sd[0] + sd[2]) / 2.0
        w = (sd_b ** 2 / (sd_b ** 2 + sd[1] ** 2))[:, None]   # (the half second's own answer's share)
        return dict(d=ax[:, 5:8].copy(), yaw_tick=self.yaw_tick.copy(), dist=np.linalg.norm(ax[:, 0:3], axis=1), known=self.known.copy(),
                    now=place[0], half=place[1] * w + between * (1.0 - w), sd=np.stack([sd[0], sd[1] * w[:, 0] + sd_b * (1.0 - w[:, 0])], 1),
                    age=np.full(self.n, float(self.age)))

    def after_step(self, alive, game_start, lost_now):
        """after the network's step: the stack he was short by (fill30f.short_step)"""
        margin = np.where(self.ended, self.margin, self.trk_x[:, tracker_.X_MARGIN])
        self.ended = np.zeros(self.n, bool)
        self.short = fill30f_.short_step(self.short, lost_now, margin * tracker_.STACK_U, alive, game_start)

    def h2_seat(self, pad, names):
        """the item picker's seat numbers by its layout's names (names: L["x30f_seat"]); pad [n, 6] the big three's pads from his own item
        belief (pad_belief(env, seats): the game's)"""
        return fill30f_.h2_seat(self.short, self.trk, self.trk_x, pad, names)

    def lever_seat(self):
        return fill30f_.lever_seat(self.short, self.sit, self.sit_known, self.trk_x)


def no_answer(n):
    """next_answer() of n seats whose brain has not answered"""
    return dict(d=np.zeros((n, 3)), yaw_tick=np.zeros(n), dist=np.zeros(n), known=np.zeros(n, bool), now=np.zeros((n, 3)), half=np.zeros((n, 3)),
                sd=np.zeros((n, 2)), age=np.zeros(n))


class _Src:
    """the arrays side30f.pack reads, by attribute"""

    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---- what the drivers read of the game for the runner (the trainer's workers ship the same arrays by name: worker30.F30_SHM)


def game_arrays(env, seats=None):
    """{name: array} of the side tables observe() made (TABLE_ARRAYS), of the seats (all where None)"""
    out = {}
    for k in TABLE_ARRAYS:
        v = getattr(env, k, None)
        if v is None:
            raise ValueError("a 3.0f network reads the side tables: the game made no {} (its seats' SIDE_TABLES is off?)".format(k))
        v = np.asarray(v, np.float32)
        out[k] = v if seats is None else v[seats]
    return out


def shots_of(env, seats=None):
    """[n, 9] float32: the enemy's shots he perceived this frame by weapon (the brain's shot count, belief.State.frame shots=), or None
    where the game makes none"""
    v = getattr(env, SHOT_ARRAY, None)
    if v is None:
        return None
    v = np.asarray(v, np.float32)
    return v if seats is None else v[seats]


def view_of(env, seats=None):
    """(yaw, pitch) [n] float32, degrees: his view as the game's truth row holds it (game_truth.aux: yaw wrapped to -180 .. 180,
    float32), the numbers the trainer's rollout reads from that row"""
    n = env.n
    yaw = ((np.asarray(env.yaw[:n], np.float64) + 180.0) % 360.0 - 180.0).astype(np.float32)
    pitch = np.asarray(env.pitch[:n]).astype(np.float32)
    if seats is not None:
        return yaw[seats], pitch[seats]
    return yaw, pitch


def lost_now(env):
    """[n] bool: a fight he lost closed on the step just made (game/ledger.py lost_now: the fight opened and closed by his own delayed
    senses), for the stack he was short by (fill30f.short_step); all False while the game works out no fight's close (AIM_LABEL off)"""
    C = getattr(env, "cf", None)
    if C is None or getattr(C, "lost_now", None) is None:
        return np.zeros(env.n, bool)
    return np.asarray(C.lost_now, bool)[:env.n].copy()


def pad_belief(env, seats=None):
    """(3.0g H3) [n, 6] float32: the big three's pads as his own item belief has them (the game's pad_belief: believed up, seconds until
    back / 10, for the rocket launcher, railgun, lightning gun; never the truth), of the seats (all where None)"""
    v = np.asarray(env.pad_belief(), np.float32)
    return v if seats is None else v[seats]


def died_of(info):
    """[n] bool: the deaths of the step just made, from its info's truth row (game_truth.aux "died": the trainer's end of a life), for
    a driver that steps the game itself (checks/arena.py, the tests' drivers); the server gives its own (server/seat.py: the real game's)"""
    import duel_env_ffa as E_                               # (the game's own truth row, its columns by name)
    return np.asarray(info["aux"])[:, list(E_.AUX_COLS).index("died")] > 0.5
