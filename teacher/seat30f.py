"""(3.0f, stage S6) THE ONE SEAT RUNNER (CLAUDE.md rule 9; the card's "What the build must also do"; BUILD.md S4 and S6): the seat's side of
the situation block, the price of a missing weapon, the stack he was short by, the item picker's and the fight lever's item facts, one
frame at a time. The trainer's rollout (teacher/train/rollout_step30.py, rollout30.py), the checks' player
(checks/torch_seats.py TorchSide) and the server (server/seat.py, through TorchSeats) all hold one SeatRunner per network's seats and call
the same methods in the same order:

    R = SeatRunner(n, map_has)                       at a game's start (map_has [n, 3]: map_has(env))
    pk = R.tables(A, yaw, pitch, tables, x, names)   before the network's step: the frame's tables (the brain's placeholders filled from its
                                                     last tick's answers, teacher/fill30f.py fill), packed as the network reads them
                                                     (side30f.pack); A the game's arrays of the seats (game_arrays), yaw / pitch his view
                                                     as the game's truth row holds it (view_of)
    R.after_step(efp_r, pk[0], ..., alive, in_view, game_start, lost_now)   after the step: the price fed by the every-frame part's
                                                     answers as read and faded; the stack he was short by
    R.tick(net, sb, tin, ah_L, yaw, trk)             at the brain's tick: its answers held for the fill until the next tick
    R.h2_seat(pad, names), R.lever_seat()            the item picker's seat numbers by its layout's names (pad: the game's pad_belief,
                                                     pad_belief() below; 3.0g H3) and the lever's (fill30f)
    R.end_life(gone)                                 a death or a game's end: the brain's answers are no longer known in this life

What the drivers give it is read from the game by the functions below (game_arrays, view_of, shots_of, lost_now, map_has, died_of,
pad_belief), so a
driver adds no computation of its own. Nothing here draws a random number. Moved here from rollout_step30.Side30f (stage S5) unchanged in its numbers."""
import numpy as np

from teacher import fill30f as fill30f_
from teacher import tracker as tracker_                      # (numpy at module level: the trainer's workers import this module, which
#                                                              never import torch at module level; side30f's torch is imported in tables())

TABLE_ARRAYS = ("wrows", "wrows_add", "wrows_known", "erows", "erows_known", "sit", "sit_known")   # (the game's side tables, observe())
SHOT_ARRAY = "fr_shot"                                       # (game/fair_records.py: the enemy's shots he perceived this frame, by weapon)


class SeatRunner:
    """per seat: the brain's last answers (fill30f.answers / tracker_answers), whether they are known in this life, his yaw at that tick,
    the price's fading average [n, 3] and its input as read, the stack he was short by [n]. map_has [n, 3]: the map has the rocket launcher,
    railgun, lightning gun"""

    def __init__(self, n, map_has):
        self.n = int(n)
        self.map_has = np.asarray(map_has, bool)
        self.price = np.zeros((self.n, 3))
        self.price_in = np.zeros((self.n, 3))
        self.short = np.zeros(self.n)
        self.known = np.zeros(self.n, bool)
        self.yaw_tick = np.zeros(self.n)
        self.ans = None
        self.trk = np.zeros((self.n, len(tracker_.OUTS)))
        self.trk_x = np.zeros((self.n, len(tracker_.OUTS30F)))
        self.sit = self.sit_known = None

    def end_life(self, gone):
        """a death or a round's end: the brain's answers are no longer known in this life"""
        self.known &= ~np.asarray(gone, bool)

    def tables(self, A, yaw_now, pitch_now, tables, x=None, x_names=None):
        """the frame's tables as the network reads them (side30f.pack), the brain's placeholders filled from its last answers
        (fill30f.fill) on copies of the game's arrays A (wrows, wrows_add, wrows_known, erows, erows_known, sit, sit_known)"""
        import situation as SI_                              # (the game's: every driver has game/ on its path)
        from teacher import side30f as side30f_
        sit, sk = np.array(A["sit"], np.float64), np.array(A["sit_known"], np.float64)
        er, ek = np.array(A["erows"], np.float64), np.array(A["erows_known"], np.float64)
        if self.ans is not None:
            seen = sit[:, SI_.IX["the enemy seen now"]] > 0.5
            fill30f_.fill(sit, sk, er, ek, self.ans, self.known, seen, yaw_now, pitch_now, self.yaw_tick)
        self.sit, self.sit_known = sit.astype(np.float32), sk.astype(np.float32)
        src = _Src(wrows=A["wrows"], wrows_add=A["wrows_add"], wrows_known=A["wrows_known"], erows=er.astype(np.float32),
                   erows_known=ek.astype(np.float32), sit=self.sit, sit_known=self.sit_known)
        return side30f_.pack(src, tables, x=x, x_names=x_names)

    def tick(self, net, sb, tin, ah_L, yaw, trk_mod):
        """the brain ticked: its answers held for the fill until the next tick"""
        if not hasattr(net.ahead, "both") or not hasattr(trk_mod, "both"):
            raise ValueError("a 3.0f network's seat runner fills the block from the brain's new readouts (S4b): its save holds no widened "
                             "readout ahead or tracker (teacher/train/make_start_30g.py widen)")
        ans = fill30f_.answers(net, sb, ah_L)
        self.trk, self.trk_x = fill30f_.tracker_answers(trk_mod, tin)
        ans.update(trk=self.trk, trk_x=self.trk_x)
        self.ans = ans
        self.yaw_tick = np.asarray(yaw, np.float64).copy()
        self.known[:] = True

    def after_step(self, efp_r, trow, owned_ix, ammo_ix, alive, in_view, game_start, lost_now):
        """after the network's step: the price fed by the every-frame part's worth answer (3.0g G3: a main weapon's value less his best
        owned weapon's, in pay units), faded; the stack short. trow [n, 9, cols] his rows as read (owned and ammo by their columns: a weapon
        with an ammo share of 0 he lacks)"""
        has = np.asarray(trow[:, :, owned_ix]) > 0.5
        ammo = (np.asarray(trow[:, :, ammo_ix]) > 0.0).astype(np.float64)
        est = np.asarray(efp_r[..., 0], np.float64)
        self.price = fill30f_.price_step(self.price, est, has, ammo, alive, in_view, game_start)
        self.price_in = fill30f_.price_input(self.price, has, ammo, self.map_has)
        self.short = fill30f_.short_step(self.short, lost_now, self.trk_x[:, tracker_.X_MARGIN] * tracker_.STACK_U, alive, game_start)

    def h2_seat(self, pad, names):
        """the item picker's seat numbers by its layout's names (names: L["x30f_seat"]); pad [n, 6] the big three's pads from his own item
        belief (pad_belief(env, seats): the game's)"""
        return fill30f_.h2_seat(self.price_in, self.short, self.trk, self.trk_x, pad, names)

    def lever_seat(self):
        return fill30f_.lever_seat(self.price_in, self.short, self.sit, self.sit_known, self.trk_x)


class _Src:
    """the arrays side30f.pack reads, by attribute"""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def owned_ammo_ix(tables):
    """(owned, ammo): the columns of his rows the price reads, by name"""
    return list(tables["row"]).index("owned"), list(tables["row"]).index("ammo")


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
    senses), for the stack he was short by (fill30f.short_step); all False while the game works out no fight's close (COUNTERFACTUALS off)"""
    C = getattr(env, "cf", None)
    if C is None or getattr(C, "lost_now", None) is None:
        return np.zeros(env.n, bool)
    return np.asarray(C.lost_now, bool)[:env.n].copy()


def map_has(env):
    """[3] bool: the map has a pad of the rocket launcher, the railgun, the lightning gun (the game's items, item_def: ("wp", weapon))"""
    ws = {int(d[1]) for d in env.item_def if d[0] == "wp"}
    return np.array([w in ws for w in fill30f_.PRICE_W], bool)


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
