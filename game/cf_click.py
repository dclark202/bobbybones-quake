"""(3.0g-nc; docs/runs/3.0g-nc/CARD.md "The click label"; the owner 2026-12-15, W-216) The click label of the rail and the shotgun: on a
frame his click trigger could fire and he did not, what firing was worth against what holding was worth, from the game's own truth after
the fact. Methods of the game (DuelEnv), part of GameCounterfactualsPart (cf_common.py); nothing here changes the game.

A frame t is a candidate for a seat when the weapon in his hand after the frame's weapon key is a click-label weapon (CLICK_LABEL_W: the
railgun, the shotgun) and it can fire on this frame by the game's own test (fire_leaves, the one test _step_trigger and the click
trigger's fire_ready use: his shot left this frame, or the reload over with ammo, owned, not waiting to respawn), he and the enemy alive at
the frame's start, neither dead by its end, the round not over on it, and the line from his eye to the enemy's middle clear at its end (the
aim label's line, cf_common._cf_clear_line). The learner labels a candidate only where he did not fire (fired frames: their hold branch is
never seen) and where his click trigger was asked with his fire choice live (teacher/train/cf_loss30f.click_rows).

  fire  the damage the shot would have dealt (damage points; the learner divides by 100): the game's own shot of this frame as it would
        have left. With FIRE_QL every shot leaves on the frame of its command (game_weapons._step_trigger: the instant weapons and the
        shotgun in shots_first_sub), so the shot he did not fire is the one of this frame: from the eye and yaw of the frame's first substep
        and the frame's final pitch (_shot_aim), against the box an instant shot tests (rec.target_state, target_duck: the frame's start).
        His view does not depend on his fire (his aim is drawn before his trigger, and the hand never reads the fire key), so the real
        frame's view is the fired branch's. Rail: _shot_line then _shot_meets, x W_DMG[RG]; shotgun: _pellets_on x W_DMG[SG]. The same
        functions the game's shot calls, read just before the frame's shots leave (_cf_before_shots), on every candidate (the fired ones
        too: on those it is the game's own shot, the proof that it is exact: tests/g30/test_click_label.py, and every update's readout
        d30g.click.fired_check)
  hold  what his own next shot of the same weapon within one reload of it (WINDOW: W_REFIRE / DT frames, rail 60, shotgun 40, from the
        frame after) really dealt: the damage the game booked on his enemy by that weapon on that shot's frame (damage_book by_w), and the
        frames until it left (k). 0 where no such shot came: he died, the round ended (a shot on the frame he dies or the round ends still
        counts: it left before), or the window passed (he held, switched away, or fired something else). A window never crosses into a
        new round. (ex_3.0_2) taken: the damage the enemy dealt him on the frames after it up to the shot's frame, or to the window's close
        where none came (the closing frame's own included).

(ex_3.0_2, docs/exploiters/ex_3.0_2.md section 3) A candidate also needs a shot now to hit (fire > 0) or his view after the frame's turn
within NEAR_DEG (4) degrees of the enemy's middle (the run-up frames, where waiting is plainly right, are not judged). The values are in
his pay's own units (the learner, cf_loss30f.click_rows): fire dw x fire / 100, hold (dw x hold - tw x taken) / 100, dw his DMG_W of the
weapon, tw his pay's weight on the damage he takes (dmg_taken_w, 0.9); no discount by the frames waited.

A frame's label is finished (ok) when its window closes: the shot came, he died, the round ended, or WINDOW frames passed. A frame whose
window is still open when the learner takes the rollout's labels (its last frames) is left unfinished (ok False): the learner leaves it
unlabelled (it does not count it as 0); one whose shot already came is finished and labelled.

Kept per frame and seat (ClickWindows, a ring of cf_common.LABEL_RING frames): cand, weapon, fire (points), fired, real (on a fired frame:
the damage his shot of it booked), hold (points), k (frames; -1 none), ok, (ex_3.0_2) taken (points), dw, tw."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from cf_common import SHOT_RING, LABEL_RING  # noqa: E402
from game_weapons import fire_leaves  # noqa: E402

CLICK_LABEL_W = (RG, SG)                                     # the click label's weapons (the card: the rail and the shotgun)
NEAR_DEG = 4.0                                               # (ex_3.0_2) judged only where a shot now would hit, or his view after the frame's
#                                                              turn is within this many degrees of the enemy's middle
WINDOW = np.zeros(len(W_REFIRE), np.int64)                   # one reload of each, in frames: rail 1.5 s = 60, shotgun 1.0 s = 40
for _w in CLICK_LABEL_W:
    WINDOW[_w] = int(round(float(W_REFIRE[_w]) / DT))
WMAX = int(WINDOW.max())


class ClickWindows:
    """the click label's frames and their windows (see the module's note): frame(f, ...) once a frame, in order; take(t0, t1) the rows"""

    def __init__(self, n, ring=LABEL_RING):
        R = int(ring)
        self.R = R
        self.lab_t = np.full(R, -1, np.int64)
        z = lambda dt, v=0: np.full((R, n), v, dt)         # noqa: E731
        self.cand, self.fired, self.ok = z(bool), z(bool), z(bool)
        self.w = z(np.int8, -1)
        self.fire, self.real, self.hold = z(np.float32), z(np.float32), z(np.float32)
        self.k = z(np.int16, -1)
        self.taken = z(np.float32)                           # (ex_3.0_2) the damage the enemy dealt him on the frames after it, to its close
        self.dw = z(np.float32, 1.0)                         # (ex_3.0_2) his pay's weight on its weapon's damage (DMG_W)
        self.tw = z(np.float32)                              # (ex_3.0_2) his pay's weight on the damage he takes (dmg_taken_w)

    def frame(self, f, cand, weapon, fire, fired, sh_w, sh_dmg, close, taken=None, dw=None, tw=0.0):
        """frame f (counted in order): first the open windows of the frames before it closed by what happened on f (sh_w [n] the weapon
        of his shot that left on f, -1 none; sh_dmg [n] the damage it booked on his enemy; close [n] he died on f, the round ended on f,
        or he was not alive at its start; ex_3.0_2: taken [n] the damage the enemy dealt him on f, added to every open window), then frame
        f's own candidates (cand, weapon, fire, fired [n]; ex_3.0_2: dw [n] his pay's weight on the weapon's damage, tw his pay's weight on
        the damage he takes) written, their windows open"""
        R = self.R
        ts = np.arange(max(f - WMAX, 0), f)
        if len(ts):
            ii = ts % R
            op = self.cand[ii] & ~self.fired[ii] & ~self.ok[ii] & (self.lab_t[ii] == ts)[:, None]
            if op.any():
                d = (f - ts)[:, None]
                W = WINDOW[np.clip(self.w[ii], 0, None)]
                if taken is not None:                        # (the frames after it up to its close, the closing frame's own included)
                    self.taken[ii] = self.taken[ii] + np.where(op & (d <= W), np.asarray(taken, np.float32)[None, :], np.float32(0.0))
                shot = op & (d <= W) & (np.asarray(sh_w)[None, :] == self.w[ii])
                self.hold[ii] = np.where(shot, np.asarray(sh_dmg, np.float32)[None, :], self.hold[ii])
                self.k[ii] = np.where(shot, d, self.k[ii]).astype(np.int16)
                self.ok[ii] = self.ok[ii] | shot | (op & np.asarray(close, bool)[None, :]) | (op & (d >= W))
        i = f % R
        self.lab_t[i] = f
        self.cand[i] = cand
        self.w[i] = np.where(cand, weapon, -1)
        self.fire[i] = np.where(cand, fire, 0.0)
        self.fired[i] = cand & fired
        self.real[i] = np.where(cand & fired & (np.asarray(sh_w) == weapon), sh_dmg, 0.0)
        self.hold[i] = 0.0
        self.k[i] = -1
        self.ok[i] = False
        self.taken[i] = 0.0
        self.dw[i] = 1.0 if dw is None else np.where(cand, dw, 1.0)
        self.tw[i] = float(tw)

    def take(self, t0, t1):
        """the candidates of frames t0 .. t1 - 1 as rows, frame by frame, seat by seat: t (the frame's place, 0 .. t1 - t0 - 1), seat,
        weapon, fire, fired, real, hold, k, ok, (ex_3.0_2) taken, dw, tw (a frame no longer kept: none)"""
        ts = np.arange(t0, t1)
        ii = ts % self.R
        kept = self.lab_t[ii] == ts
        fr, se = np.nonzero(self.cand[ii] & kept[:, None])
        g = (ii[fr], se)
        return dict(t=fr.astype(np.int16), seat=se.astype(np.int16), weapon=self.w[g].astype(np.int8), fire=self.fire[g],
                    fired=self.fired[g], real=self.real[g], hold=self.hold[g], k=self.k[g], ok=self.ok[g], taken=self.taken[g],
                    dw=self.dw[g], tw=self.tw[g])


class GameCFClickPart:
    """the click label (see the module's note)"""

    def _click_w(self):
        """(ex_3.0_3) the weapons judged here: of CLICK_LABEL_W those the run's setting names (cf_common.set_lessons)"""
        return tuple(w for w in CLICK_LABEL_W if w in self.cf_lesson_w["click"])

    def _cf_click_pre(self, rec):
        """(just before the frame's shots leave) each seat's click-label weapon in hand, ready by the game's own test, with both alive at the
        frame's start: the damage its shot of this frame would deal (the fired ones: the shot that is leaving)"""
        C, n = self.cf, self.n
        r = C.t % SHOT_RING
        held = np.asarray(C.held1[r], np.int64)
        ar = np.arange(n)
        shot = np.asarray(self.trig_shoots[:n], bool) & (np.asarray(self.trig_weapon[:n], np.int64) == held)
        could = fire_leaves(np.asarray(self.cool[:n]), np.asarray(self.ammo)[ar, held], held, np.asarray(self.has)[ar, held])[0]
        ready = shot | (could & ~(np.asarray(self.rsp_wait[:n]) > 0))
        pre = C.on[r] & C.alive0[r] & C.en_alive0[r] & ready & np.isin(held, self._click_w())
        fire = np.zeros(n, np.float32)
        near = np.zeros(n, bool)
        seats = np.nonzero(pre)[0]
        if len(seats):
            first = np.zeros(len(np.asarray(self.yaw)), bool)
            first[seats] = True
            eye, aim_dir, yaw_rad, pitch_rad = self._shot_aim(rec, first)
            enemy = np.asarray(self._cf_enemy, np.int64)
            rs = seats[held[seats] == RG]
            if len(rs):
                end = self._shot_line(eye[rs], aim_dir[rs], W_RANGE[RG])[1]
                fire[rs] = float(W_DMG[RG]) * self._shot_meets(rec, eye[rs], end, enemy[rs]).astype(np.float32)
            for s in seats[held[seats] == SG]:
                fire[s] = float(W_DMG[SG]) * self._pellets_on(rec, eye[s], yaw_rad[s], pitch_rad[s], int(enemy[s]))
            # (ex_3.0_2) his view after the frame's turn (the shot's own) against the line to the enemy's middle (the box an instant shot
            # tests: the frame's start), degrees
            mid = np.asarray(rec.target_state, np.float64)[enemy[seats], :3] + np.array([0.0, 0.0, 4.0])
            to = mid - np.asarray(eye, np.float64)[seats]
            to = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-9)
            ad = np.asarray(aim_dir, np.float64)[seats]
            ad = ad / (np.linalg.norm(ad, axis=1, keepdims=True) + 1e-9)
            near[seats] = np.degrees(np.arccos(np.clip((to * ad).sum(1), -1.0, 1.0))) <= NEAR_DEG
        self._ck_pre = dict(pre=pre, held=held, fire=fire, shot=shot, near=near)

    def _cf_click_end(self, rec):
        """(after the round's end) the frame's candidates kept, the open windows closed by this frame's shots, deaths and round ends"""
        C, n = self.cf, self.n
        r = C.t % SHOT_RING
        P = self._ck_pre
        cand = P["pre"] & ~C.me_died[r] & ~C.en_died[r] & ~C.done[r] & self._cf_clear_now & ((P["fire"] > 0) | P["near"])
        tw = np.asarray(self.trig_weapon[:n], np.int64)
        shoots = np.asarray(self.trig_shoots[:n], bool) & np.isin(tw, self._click_w())
        sh_w = np.where(shoots, tw, -1)
        sh_dmg = np.zeros(n, np.float32)
        by_w = rec.damage_book["by_w"]
        enemy = self._cf_enemy
        for s in np.nonzero(shoots)[0]:
            sh_dmg[s] = by_w.get((int(s), int(enemy[s]), int(tw[s])), 0.0)
        close = C.me_died[r] | C.done[r] | ~C.alive0[r]
        dw_all = np.asarray(self.seat("DMG_W"), np.float64)[:n]                       # (ex_3.0_2: his pay's weights, by weapon)
        dw = dw_all[np.arange(n), np.clip(P["held"], 0, dw_all.shape[1] - 1)].astype(np.float32)
        C.ck.frame(C.t, cand, P["held"], P["fire"], P["shot"], sh_w, sh_dmg, close, taken=C.taken_e[r], dw=dw,
                   tw=float(self.dmg_taken_w))
