"""(3.0f, S2; card section 2) The counterfactual labels: what each choice he did not make would have done, worked out from the game's own
truth after the fact. Methods of the game (DuelEnv), mixed in as GameCounterfactualsPart; the per-player name COUNTERFACTUALS
(game/game_seats.py) switches them: off for every seat (a save made before 3.0f), nothing here runs and nothing is kept.

Every label reads the game and never changes it: no real projectile slot, no damage, no knockback, no count in stats, no number drawn
from any random stream (a label that needs dice reads the dice the game drew that frame, kept by the marked lines in game_hand.py and
game_weapons.py; the machine guns' spread is worked out as an expectation over the cone). A label belongs to the frame (the step) of
the choice it judges and is finished later, when its window has closed and its shells have burst; until then its "ok" is false.

The hooks (game/game_step.py, the lines marked "(3.0f S2)"): _cf_begin at the step's start (the frame-start facts: his hand, his
weapon and its clocks, the weapon rows as he read them), _cf_before_shots just before the frame's shots leave (the shots each label
needs, instant ones traced at once, shells launched as shells that deal nothing), _cf_before_flight just before the projectiles fly
(the shells that deal nothing fly this frame, against the same state the real ones fly against), _cf_end after the round ends (what
really happened this frame; the windows that close now are finished).

The labels (docs/runs/3.0f/LABELS_BUILT.md says every array, its shape, its frame and when it is ready):
  cf_weapon.py  cfw   2a: what every weapon would have dealt in the 1.5 s from this frame
  cf_fire.py    cff   2b: fire now against hold, for the weapon in his hand
  cf_aim.py     cfa   2c: every turn and pitch step he could have drawn, scored by a hit of the settled view
  cf_freelook.py cfl  2d: where the enemy next comes into a clear line, with no enemy in a clear line now
  cf_price.py   cfp   2f: the price of a missing rocket launcher, railgun, lightning gun (the truth side), and the pad's reach
  cf_dodge.py   cfd   2e: the dodge: what each body-key combination his fingers could play would have cost him in damage over four frames
  ledger.py           2h: the fight ledger, readouts in stats"""
import collections
import inspect
import math

from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_hand import HandState  # noqa: E402
from weapon_rows import AIM_KNOWN  # noqa: E402

# ---- the hand-set values (card section 2; the second review's question 14 where the card set none; docs/runs/3.0f/BUILD.md ANSWERS)
WINDOW = 60                    # 2a's window: 1.5 s, the rail's reload, in frames
KILL_EDGE = 30.0               # a kill at t seconds into a window scores KILL_EDGE x (1 - t / 1.5) more damage points (second review Q14)
OWN_SPLASH = 0.9               # his own splash on himself, subtracted at this share (the price kept from 3.0e, item 8)
MISS_SHARE = 0.05              # 2b: a beam's missed shot costs MISS_SHARE x the weapon's damage a hit (second review Q14) ...
MISS_LOW_AMMO = 0.15           # ... twice that at or under this share of a full load (Q14)
NV = 10                        # the shots a frame: the nine weapons, and the rocket at the floor point
RLF = 9                        # the variant index of the rocket at the floor point
FLOOR_BOX = 30.0               # the floor point's crossing: the view's line meets the floor within 30 units of it (G-10)
SHOT_RING = 256                # frames of shots and frame facts kept (a window of 60 frames plus the longest shell's flight)
LABEL_RING = 512               # frames of finished labels kept (a rollout is 384)
GHOST_MAX_S = 4.0              # a shell that deals nothing still flying after this is ended as having dealt nothing
JITTER_MEAN = RELOAD_JITTER * (1.0 - math.exp(-RELOAD_JITTER_MAX / RELOAD_JITTER))   # (ANSWERS 11) the reload spread's mean: E min(Exp, max)


def variant_weapon(v):
    """the weapon a shot variant fires (the floor variant is the rocket)"""
    return RL if v == RLF else v


V_WEAPON = np.array([variant_weapon(v) for v in range(NV)], np.int64)


class _DryWorld:
    """the movement world for a shell that deals nothing: its traces are the world's, its knockback does nothing"""

    def __init__(self, w):
        self._w = w

    def knockback(self, *a, **k):
        return None

    def knockback_t(self, *a, **k):
        return None

    def __getattr__(self, name):
        return getattr(self._w, name)


class _Dry:
    """the game seen by a shell that deals nothing: the game's own burst code (game_weapons_proj._explode, _explode_ql) runs on it and
    changes nothing: no damage (the burst's damage is handed back, not taken), no knockback, no counts, no near-miss or contest books.
    Every other attribute is the game's own, read only; every method is the game's own, run on this object"""

    def __init__(self, game):
        object.__setattr__(self, "_g", game)
        object.__setattr__(self, "stats", collections.defaultdict(float))
        object.__setattr__(self, "seat_wc", None)
        object.__setattr__(self, "w", _DryWorld(game.w))

    def __getattr__(self, name):
        g = object.__getattribute__(self, "_g")
        if name in g.__dict__:                               # (the game's own value, read each time)
            return g.__dict__[name]
        cls = type(self._g)
        st = inspect.getattr_static(cls, name, None)
        if isinstance(st, staticmethod):
            out = st.__func__
        elif inspect.isfunction(st):
            out = st.__get__(self)
        else:
            return getattr(self._g, name)                   # (the game's own value, read each time)
        object.__setattr__(self, name, out)                  # (a method of the game's class: resolved once)
        return out

    def _damage(self, v, dmg):
        return dmg

    def _book(self, *a, **k):
        return None

    def _near_miss(self, *a, **k):
        return None

    def _cb_burst(self, *a, **k):
        return None


def armor_counted(hp, ar, dmg):
    """one hit of dmg on a stack (hp, ar) by the game's armor rule (game_weapons._damage: the armor takes ceil(ARMOR_ABSORB x dmg) while
    it lasts, the rest comes off the health); arrays -> (hp, ar) after it"""
    save = np.minimum(ar, np.ceil(np.asarray(dmg, np.float64) * float(ARMOR_ABSORB)))
    return hp - (dmg - save), ar - save


def window_value(ev_e, ev_s, ev_land, ev_ok, t0, hp0, ar0, cut):
    """the value of windows from their shots: ev_* [G, E] (padded; ev_ok marks the real events), each window's shots' damage to the
    enemy, his own splash, the frame it lands; t0 [G] the window's first frame; hp0, ar0 [G] the enemy's stack at t0; cut [G] the last
    frame damage counts on (the enemy's real death or the round's end; big when none). The shots are taken in the order they land; each
    lowers the stack by the game's armor rule; the damage counted stops at the stack (a kill: the shot that kills counts only what was
    left); a kill at t seconds scores KILL_EDGE x (1 - t / 1.5) more; his own splash up to the kill is subtracted at OWN_SPLASH.
    -> (value [G], counted damage [G], kill frame [G] (-1 none), own splash [G])"""
    G = len(t0)
    if G == 0 or ev_e.shape[1] == 0:
        z = np.zeros(G)
        return z, z.copy(), np.full(G, -1, np.int64), z.copy()
    order = np.lexsort((np.arange(ev_land.shape[1])[None, :].repeat(G, 0), np.where(ev_ok, ev_land, 1 << 62)), axis=1)
    rows = np.arange(G)[:, None]
    used = int(np.asarray(ev_ok).sum(1).max())            # (the shots each window fired come first: the rest is padding)
    order = order[:, :used]
    e, s, land, ok = ev_e[rows, order], ev_s[rows, order], ev_land[rows, order], ev_ok[rows, order]
    hp, ar = np.asarray(hp0, np.float64).copy(), np.asarray(ar0, np.float64).copy()
    counted, own = np.zeros(G), np.zeros(G)
    kill = np.full(G, -1, np.int64)
    alive = hp > 0
    for k in range(e.shape[1]):
        live = ok[:, k] & alive & (land[:, k] <= cut)
        d = np.where(live, e[:, k].astype(np.float64), 0.0)
        hp2, ar2 = armor_counted(hp, ar, d)
        over = np.maximum(0.0, -hp2)
        counted += np.where(live, d - over, 0.0)
        own += np.where(live, s[:, k].astype(np.float64), 0.0)
        died = live & (hp2 <= 0)
        kill = np.where(died, land[:, k], kill)
        hp, ar = np.where(live, hp2, hp), np.where(live, ar2, ar)
        alive = alive & ~died
    t_kill = (kill - np.asarray(t0)) * DT
    edge = np.where(kill >= 0, KILL_EDGE * np.maximum(0.0, 1.0 - t_kill / (WINDOW * DT)), 0.0)
    return counted + edge - OWN_SPLASH * own, counted, kill, own


class CFState:
    """the labels' rings (see the module's note); n seats"""

    def __init__(self, n):
        self.n = n
        R, L = SHOT_RING, LABEL_RING
        self.t = -1                                          # the frame (step) now, counted from the first step with the name on
        f32, b = np.float32, bool
        z = lambda shape, dt: np.zeros(shape, dt)          # noqa: E731
        # ---- frame facts, SHOT_RING frames (ring index t % SHOT_RING)
        self.fr_t = np.full(R, -1, np.int64)
        self.held0 = z((R, n), np.int64)                     # the weapon in his hand at the frame's start
        self.held1 = z((R, n), np.int64)                     # ... after the frame's weapon key
        self.cool0, self.fcd0 = z((R, n), f32), z((R, n), f32)
        self.ammo0, self.has0 = z((R, n, NW), f32), z((R, n, NW), b)
        self.alive0, self.en_alive0 = z((R, n), b), z((R, n), b)
        self.en_hp0, self.en_ar0 = z((R, n), f32), z((R, n), f32)
        self.jit = z((R, n), f32)                            # the reload spread the game drew this frame (x his AIM3_RELOAD)
        self.slow = z((R, n), b)                             # ... and the seats it applies to (human aim, a network's seat)
        self.cross = z((R, n, NV), b)                        # his seen crosshair crosses that shot's aim point (his error carried)
        self.off = z((R, n, NV, 2), f32)                     # the shot's view against his real view: left-right, up-down degrees
        self.need = z((R, n, NV), b)                         # the shot is made this frame (some label reads it)
        self.shot_e, self.shot_s, self.shot_p = z((R, n, NV), f32), z((R, n, NV), f32), z((R, n, NV), f32)
        self.shot_land = np.full((R, n, NV), -1, np.int64)
        self.shot_done = z((R, n, NV), b)
        self.real_e, self.real_s = z((R, n), f32), z((R, n), f32)
        self.real_fire, self.real_w = z((R, n), b), z((R, n), np.int64)
        self.real_ra0 = z((R, n), b)                         # a real shell of his in flight at the frame's start
        self.en_died, self.me_died, self.done = z((R, n), b), z((R, n), b), z((R, n), b)
        self.click_ok, self.beam_ok = z((R, n), b), z((R, n), b)
        self.on = z((R, n), b)                               # the seat's COUNTERFACTUALS
        # ---- the shells that deal nothing (grown as needed)
        self.ghosts = None
        self.log = None                                      # (a test sets a list here: the shells' bursts are recorded in it)
        self.test_held = False                               # (a test sets it: the weapon in his hand's shot is made on every frame)
        # ---- finished labels, LABEL_RING frames (ring index t % LABEL_RING)
        self.lab_t = np.full(L, -1, np.int64)
        self.cfw = z((L, n, NW), f32)
        self.cfw_ok = z((L, n), b)
        self.cfw_real = z((L, n), f32)
        self.cfw_rlv = z((L, n), np.int8)                    # which rocket point scored: 0 the body lead, 1 the floor point
        self.cff = z((L, n, 2), f32)
        self.cff_due, self.cff_ok = z((L, n), b), z((L, n), b)
        self.cfa_due, self.cfa_ok = z((L, n), b), z((L, n), b)
        self.cfa = {}                                        # frame -> dict (cf_aim.py: the judged seats' grids)
        self.pending_w = []                                  # 2a windows waiting for shells: (t0, seats, events)
        self.pending_f = []                                  # 2b windows waiting for shells
        self.hand = {}                                       # frame -> the hand's copy and his commands (cf_aim.py)
        self.view = {}                                       # frame -> the shot view of the frame (cf_aim.py)


class GameCFCommonPart:
    """the labels' hooks, the frame-start facts, the aim points (see the module's note)"""

    def cf_live(self):
        """True when some seat's COUNTERFACTUALS is on (then labels are made; else nothing runs)"""
        ss = getattr(self, "seat_settings", None)
        return ss is not None and "COUNTERFACTUALS" in ss and bool(np.asarray(self.seat("COUNTERFACTUALS")).any())

    def _cf_keep(self, name, value):
        """(the marked lines in game_hand.py and game_weapons.py) a value the game drew this frame, kept for the labels; the value is
        handed back unchanged. Nothing is kept when no seat has the name on"""
        if self.__dict__.get("_cf_on_now"):
            self.__dict__.setdefault("_cf_kept", {})[name] = np.array(value, copy=True)
        return value

    # ------------------------------------------------------------------ the hooks
    def _cf_begin(self, rec):
        """(the step's start) the frame-start facts every label reads"""
        on = self.cf_live()
        self._cf_on_now = on
        if not on:
            self.cf = None
            return
        n = self.n
        if getattr(self, "cf", None) is None or self.cf.n != n:
            self.cf = CFState(n)
        C = self.cf
        C.t += 1
        t, r = C.t, C.t % SHOT_RING
        self._cf_kept = {}
        C.fr_t[r] = t
        enemy = np.asarray(self._others_arr())[:n, 0]
        self._cf_enemy = enemy
        alive = (self.hp[:n] > 0) & (np.asarray(self.rsp_wait[:n]) <= 0)
        C.held0[r], C.cool0[r], C.fcd0[r] = self.weapon[:n], self.cool[:n], self.fire_cd[:n]
        C.ammo0[r], C.has0[r] = self.ammo[:n], self.has[:n]
        C.alive0[r], C.en_alive0[r] = alive, alive[enemy]
        C.en_hp0[r], C.en_ar0[r] = self.hp[enemy], self.armor[enemy]
        C.real_ra0[r] = np.asarray(self.ra[:n]).any(1)
        C.on[r] = np.asarray(self.seat("COUNTERFACTUALS"), bool)[:n]
        C.jit[r], C.slow[r] = 0.0, False
        for arr in (C.need[r], C.cross[r], C.shot_done[r], C.click_ok[r], C.beam_ok[r]):
            arr[...] = False
        C.shot_e[r], C.shot_s[r], C.shot_p[r], C.off[r], C.shot_land[r] = 0.0, 0.0, 0.0, 0.0, -1
        self._cf_s0 = dict(mh=np.asarray(self.mouse_hold[:n, 0]).copy(), yaw=np.asarray(self.yaw[:n]).copy(),
                           pitch=np.asarray(self.pitch[:n]).copy(), seen_t=np.asarray(self.seen_t[:n]).copy(),
                           hand=HandState(self), points=self.cf_aim_points(), vis=np.asarray(self.visible, bool)[:n].copy())
        self._cf_cross(r)
        self._cfd_begin(rec)                                 # (3.0f, the dodge) his movement state saved; the combinations he could play

    def _cf_before_shots(self, rec):
        """(just before the frame's shots leave) the shots the labels need this frame: instant ones traced now, shells launched"""
        if not self.__dict__.get("_cf_on_now"):
            return
        C, n = self.cf, self.n
        r = C.t % SHOT_RING
        spread = self._cf_kept.get("reload_spread")          # (the trigger's draw this frame, game_weapons.py: none without the human aim)
        C.jit[r] = 0.0 if spread is None else np.asarray(spread, np.float32)[:n]
        C.slow[r] = bool(self.human_aim) & (np.asarray(self.script[:n]) == 0)
        self._cf_shots_now(rec)
        self._cfd_shots(rec)                                 # (3.0f, the dodge) what moved him; the frame's real shots

    def _cf_before_flight(self, rec):
        """(just before the projectiles fly) the shells that deal nothing fly this frame"""
        if not self.__dict__.get("_cf_on_now"):
            return
        self._cf_fly(rec)
        self._cfd_flight(rec)                                # (3.0f, the dodge) the state the shells fly against

    def _cf_end(self, rec):
        """(after the round's end) what really happened this frame; the windows that close now are finished"""
        if not self.__dict__.get("_cf_on_now"):
            return
        C = self.cf
        n, r, t = self.n, self.cf.t % SHOT_RING, self.cf.t
        enemy = self._cf_enemy
        by = rec.damage_book["by"]
        real_e = np.zeros(n, np.float32)
        for (i, v), d in by.items():
            if i < n and v == enemy[i]:
                real_e[i] += d
        C.real_e[r] = real_e
        C.real_s[r] = rec.damage_book["dmg_self"][:n]
        died = np.asarray(rec.died, bool)[:n] if rec.died is not None else np.zeros(n, bool)
        C.me_died[r], C.en_died[r] = died, died[enemy]
        C.done[r] = np.asarray(rec.done, bool)[:n]
        C.real_fire[r] = np.asarray(self.trig_shoots[:n], bool)
        C.real_w[r] = self.trig_weapon[:n]
        li = t % LABEL_RING
        C.lab_t[li] = t
        C.cfw[li], C.cfw_ok[li], C.cfw_real[li], C.cfw_rlv[li] = 0.0, False, 0.0, 0
        C.cff[li], C.cff_ok[li], C.cfa_ok[li] = 0.0, False, False
        C.cff_due[li] = C.click_ok[r] | C.beam_ok[r]
        C.cfa.pop(t - LABEL_RING, None)
        self._cf_weapon_close()
        self._cf_fire_close()
        self._cf_aim_end(rec)
        self._cf_price_end(rec)
        self._cf_ledger_end(rec)
        self._cfd_end(rec)                                   # (3.0f, the dodge) the label of the frame three back worked out

    # ------------------------------------------------------------------ the aim points (S1's rows)
    def cf_aim_points(self):
        """(the adapter to S1's weapon rows) every weapon's aim point as he read it at this frame's start: from waim (game/weapon_rows.py:
        the error to the point, left-right and up-down degrees, the box's apparent half width and half height, known and inside the
        reach) and the rows' "the aim point is known"; the rocket's floor point from waim_floor (S1: its square, 30 units about the point
        on the floor; made only for a seat whose SIDE_TABLES is on). -> dict(err [n, NV, 2], half [n, NV, 3] (the half width; the pitch
        halves above and below the point), ok [n, NV] (known and inside the reach), known [n, NV])"""
        n = self.n
        err = np.zeros((n, NV, 2), np.float64)
        half = np.zeros((n, NV, 3), np.float64)
        ok = np.zeros((n, NV), bool)
        known = np.zeros((n, NV), bool)
        waim = getattr(self, "waim", None)
        wrows = getattr(self, "wrows", None)
        if waim is None or wrows is None or len(waim) < n:
            return dict(err=err, half=half, ok=ok, known=known)
        waim = np.asarray(waim, np.float64)[:n]
        err[:, :NW] = waim[:, :, :2]
        half[:, :NW, 0], half[:, :NW, 1], half[:, :NW, 2] = waim[:, :, 2], waim[:, :, 3], waim[:, :, 3]
        ok[:, :NW] = waim[:, :, 4] > 0.5
        known[:, :NW] = np.asarray(wrows, np.float64)[:n, :, AIM_KNOWN] > 0.5
        wf = getattr(self, "waim_floor", None)              # (S1, SIDE_TABLES on: the floor point's square, docs/runs/3.0f/TABLES_BUILT.md)
        if wf is not None and len(wf) >= n:
            wf = np.asarray(wf, np.float64)[:n]
            err[:, RLF] = wf[:, :2]
            half[:, RLF, 0], half[:, RLF, 1], half[:, RLF, 2] = wf[:, 2], wf[:, 3], wf[:, 3]
            ok[:, RLF] = known[:, RLF] = wf[:, 4] > 0.5
        return dict(err=err, half=half, ok=ok, known=known)

    def _cf_cross(self, r):
        """his seen crosshair against every shot's aim point at the frame's start, his error carried over from the weapon in his hand:
        the shot of weapon w is aimed as he aims the weapon in his hand, at w's own point (its view his real view turned by w's error
        less his error to his own weapon's point); it fires when that error lies inside w's box (or the floor point's square)"""
        C, n = self.cf, self.n
        P = self._cf_s0["points"]
        err, half, ok, known = P["err"], P["half"], P["ok"], P["known"]
        rows = np.arange(n)
        h = np.asarray(self.weapon[:n], np.int64)
        carry = known[rows, h]
        e_h = np.where(carry[:, None, None], err[rows, h][:, None, :], err)       # [n, NV, 2]
        ey, ep = e_h[..., 0], e_h[..., 1]
        # (Quake's pitch sign, + down: the error is the point less the view, so the view may sit up to the near half below the point and
        # up to the far half above it; the body's halves are equal)
        inside = (np.abs(ey) <= half[..., 0]) & (ep >= -half[..., 2]) & (ep <= half[..., 1])
        alive = C.alive0[r] & C.en_alive0[r]
        C.cross[r] = ok & inside & alive[:, None]
        C.off[r] = np.where((known & carry[:, None])[..., None], err - e_h, 0.0).astype(np.float32)

    def cf_take(self, t_from, t_to):
        """the finished labels of frames t_from .. t_to - 1 (the steps counted by self.cf.t), for the learner: dict of arrays [seats,
        frames, ...] and their ok flags (see docs/runs/3.0f/LABELS_BUILT.md); a frame no longer kept reads not ok"""
        C = self.cf
        ts = np.arange(t_from, t_to)
        li = ts % LABEL_RING
        kept = C.lab_t[li] == ts
        out = dict(t=ts, kept=kept)
        for nm in ("cfw", "cfw_ok", "cfw_real", "cfw_rlv", "cff", "cff_due", "cff_ok", "cfa_due", "cfa_ok"):
            a = getattr(C, nm)[li]
            if a.dtype == bool:
                a = a & kept.reshape((-1,) + (1,) * (a.ndim - 1))
            out[nm] = np.swapaxes(a, 0, 1)
        out["cfa"] = {int(x): C.cfa[int(x)] for x in ts if int(x) in C.cfa}
        if hasattr(C, "cfp_price"):                          # (the price's truth side and the pads' reach: cf_price.py)
            out["cfp_price"] = np.swapaxes(C.cfp_price[li], 0, 1)
            ready = C.cfp_due[li] & (C.cfp_at[li] <= C.t) & kept[:, None, None]
            out["cfp_due"] = np.swapaxes(C.cfp_due[li] & kept[:, None, None], 0, 1)
            out["cfp_ready"] = np.swapaxes(ready, 0, 1)
            out["cfp_ok"] = np.swapaxes(C.cfp_ok[li] & ready, 0, 1)
        if hasattr(C, "cfd"):                                # (3.0f, the dodge: cf_dodge.py)
            for nm in ("cfd", "cfd_mask", "cfd_played", "cfd_due", "cfd_ok", "cfd_skip"):
                a = getattr(C, nm)[li]
                if a.dtype == bool:
                    a = a & kept.reshape((-1,) + (1,) * (a.ndim - 1))
                out[nm] = np.swapaxes(a, 0, 1)
        if hasattr(C, "cfl"):                                # (the freelook label: cf_freelook.py)
            for nm in ("cfl_due", "cfl_ok"):
                out[nm] = np.swapaxes(getattr(C, nm)[li] & kept[:, None], 0, 1)
            out["cfl"] = {int(x): C.cfl[int(x)] for x in ts if int(x) in C.cfl}
        return out


# the parts of the labels, mixed into the game as one (their modules import this one's names: imported last)
from cf_weapon import GameCFWeaponPart  # noqa: E402
from cf_fire import GameCFFirePart  # noqa: E402
from cf_aim import GameCFAimPart  # noqa: E402
from cf_freelook import GameCFFreelookPart  # noqa: E402
from cf_price import GameCFPricePart  # noqa: E402
from ledger import GameCFLedgerPart  # noqa: E402
from cf_dodge import GameCFDodgePart  # noqa: E402                (3.0f, the dodge)


class GameCounterfactualsPart(GameCFCommonPart, GameCFWeaponPart, GameCFFirePart, GameCFAimPart, GameCFFreelookPart, GameCFPricePart,
                              GameCFLedgerPart, GameCFDodgePart):
    """the counterfactual labels (see the module's note)"""
