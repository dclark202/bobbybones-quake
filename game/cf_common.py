"""(3.0f, S2; 3.0g, stage G0; 3.0g-nc: the click label) The aim label of the instant weapons, the click label and the fight's close, worked
out from the game's own truth after the fact.
Methods of the game (DuelEnv), mixed in as GameCounterfactualsPart; the per-player name AIM_LABEL (game/game_seats.py) switches them:
off for every seat (a save made before 3.0f), nothing here runs and nothing is kept.

Nothing here changes the game: no projectile, no damage, no count in stats, no number drawn from any random stream (the aim's hand copy
reads the hand noise the game drew that frame, kept by the marked line in game_hand.py). A label belongs to the frame (the step) of the
choice it judges and is finished two frames later, when the shot it scores leaves; until then its "ok" is false. (3.0g-nc) The click
label of a frame is finished when its window closes: his next shot of the weapon, his death, the round's end, or one reload of frames.

3.0g (docs/runs/3.0g/CARD.md, "Dropped from 3.0f") deleted the weapon, fire, dodge and freelook labels, the price's truth side and the
fight ledger's rows; what this module keeps is what the aim label for the instant weapons reads (the frame-start facts: his weapon before
and after the frame's weapon key, its reload, who is alive, his hand and view; the frame's end: who died, the round's end) and what the
fight's close reads (the damage he dealt this frame).

The hooks (game/game_step.py, the lines marked "(3.0f S2)"): _cf_begin at the step's start, _cf_before_shots just before the frame's
shots leave (the weapon in his hand after the frame's weapon key; the click label's shot he did not fire), _cf_end after the round ends
(what really happened this frame; the aim grids that can be settled now, the click label's windows that close now, the fights that close
now).

  cf_aim.py     cfa   every turn and pitch step he could have drawn, scored by a hit of the settled view (the instant weapons; ex_3.0_3:
                      the rocket launcher's by the rocket flown along it, cf_rocket.py)
  cf_click.py   ck    (3.0g-nc) the rail's and the shotgun's fire on a frame the trigger could fire: the damage the shot would have dealt,
                      and what his own next shot of that weapon within one reload really dealt
  cf_rocket.py  rw    (ex_3.0_3) the judged rocket (a rocket he did not fire, flown on the recorded game), the rocket launcher's rows of the
                      aim label, the fire-now-or-wait rows, his real rockets and what each dealt
  ledger.py           the fight's close: a fight he lost closing on this frame (lost_now), from his own delayed senses"""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_hand import HandState  # noqa: E402

SHOT_RING = 256                # frames of frame facts kept (the aim's three frames and his senses' delay, with room; ex_3.0_2: the rail's
#                                flick's frames to its ready frame, the pre-aim's second)
FAST_SPEED = 330.0             # (ex_3.0_2) strafe jumping: in the air with a ground speed over this (the rollout's readout air_fast's rule)
LABEL_RING = 512               # frames of finished labels kept (a rollout is 384)


class CFState:
    """the rings (see the module's note); n seats"""

    def __init__(self, n):
        self.n = n
        R, L = SHOT_RING, LABEL_RING
        self.t = -1                                          # the frame (step) now, counted from the first step with the name on
        b = bool
        z = lambda shape, dt: np.zeros(shape, dt)          # noqa: E731
        # ---- frame facts, SHOT_RING frames (ring index t % SHOT_RING)
        self.fr_t = np.full(R, -1, np.int64)
        self.held0 = z((R, n), np.int64)                     # the weapon in his hand at the frame's start
        self.held1 = z((R, n), np.int64)                     # ... after the frame's weapon key
        self.cool0 = z((R, n), np.float32)                   # its reload left at the frame's start
        self.alive0, self.en_alive0 = z((R, n), b), z((R, n), b)
        self.real_e = z((R, n), np.float32)                  # the damage he dealt the enemy this frame
        self.en_died, self.me_died, self.done = z((R, n), b), z((R, n), b), z((R, n), b)
        self.on = z((R, n), b)                               # the seat's AIM_LABEL
        # (ex_3.0_2) what the rail's flick, the pre-aim and the click label read besides
        self.fcd0 = z((R, n), np.float32)                    # the last shot's lock at the frame's start (fire_cd: a switch waits it out)
        self.vis0 = z((R, n), b)                             # the enemy noticed in his view at the frame's start (his senses: visible)
        self.fast0 = z((R, n), b)                            # strafe jumping at the frame's start: in the air, ground speed over 330
        self.bt0 = z((R, n), np.float32)                     # (ex_3.0_3) how old his belief of the enemy is at the frame's start, seconds
        self.clear = z((R, n), b)                            # the line from his eye to the enemy's middle clear at the frame's end
        self.taken_e = z((R, n), np.float32)                 # the damage the enemy dealt him this frame
        self.rg_raise = np.zeros(n, b)                       # the rail being raised: switched to since it last could fire
        # (ex_3.0_3, cf_rocket.py) what a judged rocket meets: both players' places at the frame's start, before its shots and after them (the
        # flight's), crouched, a body that takes damage, on the ground; health and armor before the shots
        self.rk_before, self.rk_shots, self.rk_fly = (z((R, n, 3), np.float32) for _ in range(3))
        self.rk_duck, self.rk_body, self.rk_ground = z((R, n), b), z((R, n), b), z((R, n), b)
        self.rk_hp, self.rk_armor = z((R, n), np.float32), z((R, n), np.float32)
        self.rw = RocketWaits(n)                             # the wait lesson's frames and his real rockets
        self.settle_rocket = {}                              # frame -> [(the choice's frame, the frame its rocket leaves, its seats ...)]
        self.settle = {}                                     # frame -> the judged frames whose shot frame it is (cf_aim.py)
        self.pre = {}                                        # frame -> the pre-aim's candidate seats and his hand's copy (cf_aim.py)
        # ---- finished labels, LABEL_RING frames (ring index t % LABEL_RING)
        self.lab_t = np.full(L, -1, np.int64)
        self.cfa_due, self.cfa_ok = z((L, n), b), z((L, n), b)
        self.cfa = {}                                        # frame -> dict (cf_aim.py: the judged seats' grids)
        self.ck = ClickWindows(n, L)                         # (3.0g-nc) the click label's frames and windows (cf_click.py)
        self.hand = {}                                       # frame -> the hand's copy and his commands (cf_aim.py)
        self.view = {}                                       # frame -> the shot view of the frame (cf_aim.py)


LESSON_W = dict(aim=(RG, RL, MG, SG, HMG, G), click=(RG, RL, SG), preaim=(RG, RL))   # (ex_3.0_3) the weapons each lesson can judge
#                                (preaim: with one of them in his hand, or being raised)


class GameCFCommonPart:
    """the hooks and the frame-start facts (see the module's note)"""

    # (ex_3.0_3) the weapons each lesson judges: a setting of the run's file (lesson_aim_weapons, lesson_click_weapons,
    # lesson_preaim_weapons), given by set_lessons; as it stands here, those of ex_3.0_2. With the rocket launcher in "aim" and "click" those
    # lessons fly the judged rocket (cf_rocket.py); with the rail in "aim" its flick (cf_aim.py)
    cf_lesson_w = dict(aim=(RG, MG, SG, HMG, G), click=(RG, SG), preaim=(RG, RL))
    cf_hidden = False                                        # (ex_3.0_3) lesson_hidden_rockets: the rockets' two lessons for a hidden enemy too

    def set_lessons(self, aim, click, preaim, hidden=False):
        """(ex_3.0_3) the weapons each lesson judges from now on, by their names (WEAPONS: "rl", "rg", ...); a name a lesson cannot judge is
        refused; hidden: the rockets' aim and fire-now-or-wait lessons judge an enemy he has no clear line to as well (cf_rocket.py), refused
        where the rocket launcher is in neither -> the weapons as numbers"""
        out = {}
        for nm, given in (("aim", aim), ("click", click), ("preaim", preaim)):
            w = tuple(WEAPONS.index(x) for x in given)
            if len(set(w)) != len(w) or any(x not in LESSON_W[nm] for x in w):
                raise ValueError("the lesson {!r} cannot judge {}: it judges some of {}".format(nm, given, [WEAPONS[x] for x in LESSON_W[nm]]))
            out[nm] = w
        if hidden and not (RL in out["aim"] and RL in out["click"]):
            raise ValueError("lesson_hidden_rockets needs the rocket launcher in the aim lesson and in the fire-now-or-wait lesson")
        self.cf_lesson_w, self.cf_hidden = out, bool(hidden)
        return out

    def cf_live(self):
        """True when some seat's AIM_LABEL is on (then the label and the fight's close are made; else nothing runs)"""
        ss = getattr(self, "seat_settings", None)
        return ss is not None and "AIM_LABEL" in ss and bool(np.asarray(self.seat("AIM_LABEL")).any())

    def _cf_keep(self, name, value):
        """(the marked line in game_hand.py) a value the game drew this frame, kept for the aim label; the value is handed back
        unchanged. Nothing is kept when no seat has the name on"""
        if self.__dict__.get("_cf_on_now"):
            self.__dict__.setdefault("_cf_kept", {})[name] = np.array(value, copy=True)
        return value

    # ------------------------------------------------------------------ the hooks
    def _cf_begin(self, rec):
        """(the step's start) the frame-start facts the aim label reads"""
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
        C.held0[r], C.cool0[r] = self.weapon[:n], self.cool[:n]
        C.fcd0[r] = np.asarray(self.fire_cd[:n], np.float32)
        C.vis0[r] = np.asarray(self.visible[:n], bool)
        C.bt0[r] = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0)), np.float32)[:n]
        st_ = self.state[:n]
        C.fast0[r] = (np.hypot(st_[:, 3], st_[:, 4]) > FAST_SPEED) & (st_[:, 6] < 0.5)   # (the rollout's air_fast: worker30._build_delta)
        C.alive0[r], C.en_alive0[r] = alive, alive[enemy]
        C.on[r] = np.asarray(self.seat("AIM_LABEL"), bool)[:n]
        self._cf_s0 = dict(yaw=np.asarray(self.yaw[:n]).copy(), pitch=np.asarray(self.pitch[:n]).copy(),
                           seen_t=np.asarray(self.seen_t[:n]).copy(), hand=HandState(self))

    def _cf_before_shots(self, rec):
        """(just before the frame's shots leave) the weapon in his hand after the frame's weapon key"""
        if not self.__dict__.get("_cf_on_now"):
            return
        C = self.cf
        C.held1[C.t % SHOT_RING] = np.asarray(self.weapon[:self.n], np.int64)
        self._cf_click_pre(rec)
        self._cf_rocket_pre(rec)

    def _cf_before_flight(self, rec):
        """(ex_3.0_3: after the frame's shots, just before the projectiles fly) the places the projectiles meet"""
        if self.__dict__.get("_cf_on_now"):
            self._cf_rocket_fly(rec)

    def _cf_end(self, rec):
        """(after the round's end) what really happened this frame; the aim grids that can be settled now; the fights that close now"""
        if not self.__dict__.get("_cf_on_now"):
            return
        C = self.cf
        n, r, t = self.n, self.cf.t % SHOT_RING, self.cf.t
        enemy = self._cf_enemy
        by = rec.damage_book["by"]
        real_e = np.zeros(n, np.float32)
        taken_e = np.zeros(n, np.float32)
        for (i, v), d in by.items():
            if i < n and v == enemy[i]:
                real_e[i] += d
            if v < n and i == enemy[v]:                      # (ex_3.0_2) the damage the enemy dealt him (the click label's wait)
                taken_e[v] += d
        C.real_e[r] = real_e
        C.taken_e[r] = taken_e
        died = np.asarray(rec.died, bool)[:n] if rec.died is not None else np.zeros(n, bool)
        C.me_died[r], C.en_died[r] = died, died[enemy]
        C.done[r] = np.asarray(rec.done, bool)[:n]
        li = t % LABEL_RING
        C.lab_t[li] = t
        C.cfa_ok[li] = False
        C.cfa.pop(t - LABEL_RING, None)
        self._cf_clear_now = self._cf_clear_line(rec)
        C.clear[r] = self._cf_clear_now
        self._cf_aim_end(rec)
        self._cf_click_end(rec)
        self._cf_rocket_end(rec)
        self._cf_ledger_end(rec)

    def _cf_clear_line(self, rec):
        """[n] bool: the line from his eye to the enemy's middle is clear (the truth, at the frame's end): read by the aim label's and
        (3.0g-nc) the click label's judged frames"""
        n = self.n
        eye_end = self._eye(rec.state)[:n].astype(np.float32)
        mid = (rec.state[self._cf_enemy, :3] + np.array([0, 0, 4.0], np.float32)).astype(np.float32)
        return self.w.lines(eye_end, mid, mask=self.sight) >= 0.999

    def cf_take(self, t_from, t_to):
        """the finished aim labels of frames t_from .. t_to - 1 (the steps counted by self.cf.t), for the learner: dict(t, kept, cfa_due,
        cfa_ok [seats, frames], cfa {frame: the judged seats' grids}, (3.0g-nc) click: the click label's frames as rows, (ex_3.0_3) waits
        and rockets: the fire-now-or-wait lesson's rows and his real rockets, cf_rocket.RocketWaits.take); a frame no longer kept reads not
        ok"""
        C = self.cf
        ts = np.arange(t_from, t_to)
        li = ts % LABEL_RING
        kept = C.lab_t[li] == ts
        out = dict(t=ts, kept=kept)
        for nm in ("cfa_due", "cfa_ok"):
            out[nm] = np.swapaxes(getattr(C, nm)[li] & kept[:, None], 0, 1)
        out["cfa"] = {int(x): C.cfa[int(x)] for x in ts if int(x) in C.cfa}
        out["click"] = C.ck.take(int(t_from), int(t_to))      # (3.0g-nc) the click label's frames (cf_click.ClickWindows.take)
        out["waits"], out["rockets"] = C.rw.take(int(t_from), int(t_to))
        return out


# the parts, mixed into the game as one (their modules import this one's names: imported last)
from cf_aim import GameCFAimPart  # noqa: E402
from cf_click import ClickWindows, GameCFClickPart  # noqa: E402
from cf_rocket import RocketWaits, GameCFRocketPart  # noqa: E402
from ledger import GameCFLedgerPart  # noqa: E402


class GameCounterfactualsPart(GameCFCommonPart, GameCFAimPart, GameCFClickPart, GameCFRocketPart, GameCFLedgerPart):
    """the aim label, the click label, the judged rocket and its lessons, and the fight's close (see the module's note)"""
