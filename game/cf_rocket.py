"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 3) The rocket he did not fire, flown on the recorded game: the judged rocket, the aim
lesson's rows for the rocket launcher, and the fire-now-or-wait lesson. Methods of the game (DuelEnv), part of GameCounterfactualsPart
(cf_common.py); nothing here changes the game.

THE JUDGED ROCKET (rockets_judged): from where he really was on the frame it leaves, along the view asked: the game's own muzzle, first
stretch, 1,000 units a second, wall and box tests, whole-unit burst point and splash (rocket_flight.py, the functions the game's own rocket
calls; _seg_box), against both players' recorded places, frame by frame (the flight tests the places after the frame's shots, as
_step_projectiles does). It flies at most FLIGHT_FRAMES (0.6 s); one still flying then deals nothing. A body waiting to respawn takes
nothing, and a round's end takes the rocket out of the air, as in the game. Its own splash kills him when the armor rule on his health
and armor of that frame says so (inputs_weapon_choice.would_kill). The other player did not react to it: the departure the card names.

THE AIM LESSON'S ROWS: a frame is judged when the rocket launcher is in his hand, the rocket can fire within READY_LEAD (0.10 s), both
alive, the line to the enemy's middle clear, and the enemy within NEAR_UNITS (500) when the rocket leaves: the later of two frames after the
choice and the first frame it can fire (his hand run through the frames between by the game's own code, as the rail's flick). Every cell of
the turn and pitch grid: the points dealt to the enemy, the points to himself, whether those kill him (cf_aim.cf_aim_scores makes the worth).
The miss curve's errors are to the enemy's middle where a rocket flown that distance meets his recorded path.

A HIDDEN ENEMY (cf_common.set_lessons hidden, the run's lesson_hidden_rockets; the card, "The same two lessons for a hidden enemy"): no clear line to him at
the frame's end, his own belief of him under splash_spot.BELIEF_S (2.5 s) old, the enemy truly within NEAR_UNITS. Both lessons judge those frames too, by
the same flown rocket on the recorded game, told apart from the frames in view (cf_aim.KIND_ROCKET_HID; the wait rows' hid). The aim: only frames where
some cell's rocket hurts the enemy without killing himself. Where the pre-aim lesson judged the same frame, the flown rocket's row takes its place.
Fire now or wait: a rocket now would hurt him, or the view is within NEAR_VIEW_DEG of the splash spot he read that frame (splash_spot.py): the rockets
that would have been wasted are among them.

THE WAIT LESSON'S ROWS (RocketWaits): a frame the rocket could fire (or fired), both alive, clear line, the enemy within 500 units, and
either a rocket along his view after the frame's turn would damage the enemy or that view is within NEAR_VIEW_DEG (15) degrees of the meeting
point (the enemy's middle where such a rocket meets his recorded path), the floor under it, or where an enemy in the air lands (on his
recorded path, within the flight). Firing now: the judged rocket along that view. Waiting: the next rocket he really fired within WAIT_FRAMES
(one reload, 32), what that very rocket dealt when it burst (followed by its slot: game_weapons_proj's "bursts"); none came when he died,
the round ended or the window passed. A row whose rocket has not burst, or whose window is open, when the rollout ends is unfinished.

HIS REAL ROCKETS: every one, with what it dealt, whether it was fired in view (clear line) within 500 units, and whether his rocket came
ready again (within AGAIN_FRAMES) with the enemy in view within 500 units (again), or in view or hidden and believed there (again_hid): the rocket time
lost is worked out from them (the learner: in view by the first, at a hidden enemy by the second), and the readouts. For those also: how far his shot
left from the splash spot he read and what that spot and the one he shot at were worth, and the surface a rocket burst on that hurt the enemy without
meeting him (splash_spot.SURFACES)."""
import time  # noqa: E402

from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402
from cf_common import SHOT_RING, LABEL_RING  # noqa: E402
from game_weapons import fire_leaves  # noqa: E402
from inputs_weapon_choice import would_kill  # noqa: E402

FLIGHT_FRAMES = 24                                           # 0.6 s: 617 units from the muzzle
NEAR_UNITS = 500.0
READY_LEAD = 0.10                                            # seconds before the rocket is ready from which the aim is judged
READY_LEAD_FRAMES = int(round(READY_LEAD / DT))
NEAR_VIEW_DEG = 15.0
WAIT_FRAMES = int(round(float(W_REFIRE[RL]) / DT))           # one reload: 32
AGAIN_FRAMES = 48                                            # 1.2 s: a reload, its jitter and a switch there and back fall inside it
KILL = 128                                                   # the flag on a cell's own points: his own splash kills him
STEP = DT * RF.RL_SPEED                                      # 25 units a frame
BELIEF_S = float(S.SPLASH_BELIEF_S)                          # (a hidden enemy: believed this short a time ago, as the splash spot's places)
REACH_BOX = 60.0                                             # units: no point of a player's box is farther from its origin (42), with room


def sq(x):
    """[k] each row's squared length"""
    return np.einsum("ij,ij->i", x, x)


def angle_deg(a, b):
    """[k] degrees between the directions a and b [k, 3]"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


class RocketWaits:
    """the wait lesson's frames and his real rockets, rings of LABEL_RING frames (ring index t % LABEL_RING)"""
    ROW = dict(cand=(bool, 0), fired=(bool, 0), judged=(bool, 0), closed=(bool, 0), came=(bool, 0), k=(np.int16, 0), shot=(np.int64, -1),
               dealt=(np.float32, 0), own=(np.float32, 0), kill=(bool, 0), near=(bool, 0), hid=(bool, 0))
    SHOT = dict(left=(bool, 0), burst=(bool, 0), s_dealt=(np.float32, 0), s_own=(np.float32, 0), s_kill=(bool, 0), direct=(bool, 0),
                again=(bool, 0), again_hid=(bool, 0), again_done=(bool, 0), surface=(np.int8, 0))
    NOTE = ("view", "seen", "dist", "air", "feet_up", "r1", "r9", "r13", "ready_s", "ground",   # (the shot's facts for the readouts: _cf_rocket_pre)
            "belief_s", "spot_off", "spot_worth", "shot_worth")    # (his belief's age; degrees from the splash spot he read, its worth / 100, the
    #                                                                shot's own line's by the same average; nan: there was no spot)

    def __init__(self, n):
        self.n, self.lab_t = n, np.full(LABEL_RING, -1, np.int64)
        for nm, (dt, v) in {**self.ROW, **self.SHOT}.items():
            setattr(self, nm, np.full((LABEL_RING, n), v, dt))
        self.note = np.zeros((LABEL_RING, n, len(self.NOTE)), np.float32)
        self.flying = {}                                     # (seat, slot) -> the frame that rocket left on
        self.todo = {}                                       # frame -> its rows still to be judged (cf_rocket._cf_rocket_judge)

    def open_frame(self, t):
        i = t % LABEL_RING
        self.lab_t[i] = t
        for nm, (_, v) in {**self.ROW, **self.SHOT}.items():
            getattr(self, nm)[i] = v
        self.note[i] = 0.0
        return i

    def close_rows(self, t, came, close):
        """closes the rows of frames before t: of the seats whose rocket left on t (came [n]: waited for, within WAIT_FRAMES), then of those
        whose window closes for another reason (close [n]: his death, the round's end), and those WAIT_FRAMES old"""
        ts = np.arange(max(t - WAIT_FRAMES, 0), t)
        if not len(ts):
            return
        ii = ts % LABEL_RING
        op = self.cand[ii] & ~self.fired[ii] & ~self.closed[ii] & (self.lab_t[ii] == ts)[:, None]
        if not op.any():
            return
        d = (t - ts)[:, None]
        hit = op & came[None, :]
        end = op & ~hit & (close[None, :] | (d >= WAIT_FRAMES))
        self.came[ii] |= hit
        self.shot[ii] = np.where(hit, t, self.shot[ii])
        self.k[ii] = np.where(hit | end, d, self.k[ii]).astype(np.int16)
        self.closed[ii] |= hit | end

    def take(self, t0, t1):
        """frames t0 .. t1 - 1: (the rows, his rockets): dicts of columns, frame by frame, seat by seat. A row's ok: judged, its window
        closed and, where a rocket came, that rocket burst (or was taken out of the air)"""
        ts = np.arange(t0, t1)
        ii = ts % LABEL_RING
        kept = (self.lab_t[ii] == ts)[:, None]
        fr, se = np.nonzero(self.cand[ii] & kept)
        g = (ii[fr], se)
        came, shot = self.came[g], self.shot[g]
        q = (np.where(self.fired[g], ts[fr], shot) % LABEL_RING, se)     # (a fired frame's own rocket; else the one waited for)
        have = came | self.fired[g]
        real = {nm: np.where(have, getattr(self, "s_" + nm)[q], 0) for nm in ("dealt", "own", "kill")}
        rows = dict(t=fr.astype(np.int16), seat=se.astype(np.int16), fired=self.fired[g], came=came, k=self.k[g],
                    now_dealt=self.dealt[g], now_own=self.own[g], now_kill=self.kill[g], near=self.near[g], hid=self.hid[g],
                    then_dealt=real["dealt"].astype(np.float32), then_own=real["own"].astype(np.float32), then_kill=real["kill"].astype(bool),
                    ok=self.judged[g] & (self.fired[g] | self.closed[g]) & (~have | self.burst[q]))
        fr, se = np.nonzero(self.left[ii] & kept)
        g = (ii[fr], se)
        shots = dict(t=fr.astype(np.int16), seat=se.astype(np.int16), dealt=self.s_dealt[g], own=self.s_own[g], kill=self.s_kill[g],
                     direct=self.direct[g], burst=self.burst[g], again=self.again[g], again_hid=self.again_hid[g], again_done=self.again_done[g],
                     surface=self.surface[g])
        shots.update({nm: self.note[g][:, j] for j, nm in enumerate(self.NOTE)})
        return rows, shots


class GameCFRocketPart:
    """the judged rocket, the aim lesson's rows for the rocket launcher, the wait lesson (see the module's note)"""

    # ------------------------------------------------------------------ the judged rocket
    def _rk_path(self, seats, leave):
        """what the recorded game held from frame `leave` on, FLIGHT_FRAMES frames: of the seats and their enemies [m, frames, ...]; live
        [m, frames]: the round still on (a rocket in the air flies on that frame)"""
        C = self.cf
        rr = np.arange(leave, leave + FLIGHT_FRAMES) % SHOT_RING
        if not (C.fr_t[rr] == np.arange(leave, leave + FLIGHT_FRAMES)).all():
            raise ValueError("a judged rocket's flight is not on the recorded frames: frame {}".format(leave))
        foe = np.asarray(self._cf_enemy)[seats]
        pick = lambda a, s: np.swapaxes(a[rr][:, s], 0, 1)   # noqa: E731
        done = pick(C.done, seats)
        live = np.concatenate([np.ones((len(seats), 1), bool), ~np.logical_or.accumulate(done, 1)[:, :-1]], 1)
        return dict(live=live, en=pick(C.rk_fly, foe), en0=C.rk_shots[rr[0]][foe], en_duck=pick(C.rk_duck, foe), en_body=pick(C.rk_body, foe),
                    me=pick(C.rk_fly, seats), me0=C.rk_shots[rr[0]][seats], me_duck=pick(C.rk_duck, seats), me_body=pick(C.rk_body, seats),
                    hp=pick(C.rk_hp, seats), armor=pick(C.rk_armor, seats), before=C.rk_before[rr[0]][seats])

    def rockets_judged(self, seats, leave, aim_dir):
        """rockets of the seats [m] leaving on frame `leave` along aim_dir [m, K, 3] (float32 unit vectors, the game's shot's) ->
        dict(dealt, own [m, K] float32 points, kill [m, K] bool his own splash kills him, direct [m, K] bool, frame [m, K] int the flight's
        frame it burst on (-1: not within the flight), at [m, K, 3] where)"""
        seats = np.asarray(seats, np.int64)
        m, K = np.asarray(aim_dir).shape[:2]
        N = m * K
        way = np.asarray(aim_dir, np.float32).reshape(N, 3)
        P = self._rk_path(seats, leave)
        row = np.repeat(np.arange(m), K)
        frame, at, direct = np.full(N, -1, np.int64), np.zeros((N, 3), np.float32), np.zeros(N, bool)
        early = np.zeros(N, bool)                            # (burst in the first stretch: the places before the frame's shots)
        muzzle = RF.muzzle_of(P["before"][row], P["me0"][row], P["me_duck"][row, 0], way)
        top = np.where(P["en_duck"], TOP_DUCK, TOP)          # [m, frames]
        # ---- the first stretch (_shot_projectile): a trace of 67 units, a thing within 42 bursts it
        seg = float(RF.RL_STRETCH)
        fr = self.w.lines(muzzle, (muzzle + way * np.float32(seg)).astype(np.float32), mask=self.sight).astype(np.float64)
        stop = (muzzle + way * np.minimum(RL_AHEAD_PT, fr * seg).astype(np.float32)[:, None]).astype(np.float32)
        wall = fr * seg <= RL_AHEAD_PT
        body = np.zeros(N, bool)
        close = np.nonzero(np.linalg.norm(P["en0"] - P["me0"], axis=1) <= RL_AHEAD_PT + 14.0 + 2 * REACH_BOX)[0]
        if len(close):
            q = np.nonzero(np.isin(row, close))[0]
            body[q] = self._seg_box(muzzle[q], stop[q], P["en0"][row[q]], top[row[q], 0])
            q = np.nonzero(body)[0]
            stop[q] = RF.box_entry(muzzle[q], stop[q], P["en0"][row[q]], top[row[q], 0])
        q = np.nonzero(body | wall)[0]
        frame[q], early[q], direct[q], at[q] = 0, True, body[q], RF.snap_back(stop[q], way[q])
        # ---- the flight (_fly_point), 25 units a frame from 17 beyond the muzzle: the cells that can matter by one long trace and the
        # distances, then those frame by frame as the game does it
        fly = np.nonzero(~early)[0]
        if len(fly):
            p0 = (muzzle[fly] + way[fly] * np.float32(RF.RL_BACK)).astype(np.float32)
            step = RF.velocity_of(way[fly]) * DT             # (float32, as vel_start * DT)
            r_ = row[fly]
            long = self.w.lines(p0, (p0 + step * np.float32(FLIGHT_FRAMES)).astype(np.float32), mask=self.sight).astype(np.float64)
            f_wall = np.minimum((long * FLIGHT_FRAMES).astype(np.int64), FLIGHT_FRAMES - 1)
            has_wall = long < 1.0
            end = p0 + step * (long * FLIGHT_FRAMES).astype(np.float32)[:, None]
            near = np.zeros(len(fly), bool)
            for who in ("en", "me"):                         # (a burst within the splash's radius of a box, with a frame's room)
                near |= has_wall & (sq(end - P[who][r_, f_wall]) <= (P_RADIUS[RL] + REACH_BOX + STEP) ** 2)
            unit = step / STEP
            on_way = np.zeros((len(fly), FLIGHT_FRAMES), bool)
            base = np.linalg.norm(P["en"] - P["me0"][:, None, :], axis=2)                  # [m, frames]
            k_of = np.arange(FLIGHT_FRAMES)
            maybe = np.abs(base - (RF.RL_BACK + 14.0 + STEP * (k_of + 0.5))[None, :]) <= STEP + 2 * REACH_BOX
            for k in np.nonzero(maybe.any(0))[0]:
                rel = P["en"][r_, k] - p0
                along = np.einsum("ij,ij->i", rel, unit)
                aside = sq(rel) - along * along
                on_way[:, k] = maybe[r_, k] & (aside <= REACH_BOX ** 2) & (along >= STEP * k - REACH_BOX) & (along <= STEP * (k + 1) + REACH_BOX)
            q = np.nonzero(near | (on_way & (k_of[None, :] <= f_wall[:, None] + 1)).any(1))[0]
            if len(q):
                self._rk_fly(P, fly[q], r_[q], p0[q], step[q], f_wall[q], has_wall[q], long[q], on_way[q], muzzle, top, frame, at, direct)
        dealt, own, kill = self._rk_blast(P, row, frame, at, direct, early)
        sh = (m, K)
        return dict(dealt=dealt.reshape(sh), own=own.reshape(sh), kill=kill.reshape(sh), direct=direct.reshape(sh), frame=frame.reshape(sh),
                    at=at.reshape(sh + (3,)))

    def _rk_fly(self, P, cell, r_, p0, step, f_wall, has_wall, long, on_way, muzzle, top, frame, at, direct):
        """the flight of the cells `cell` frame by frame (positions summed in float32 as self.rp is): the first wall (the one long trace's
        frame, found again by that frame's own trace) and the first body before it; writes frame, at, direct"""
        n = len(cell)
        start, stop = np.empty((FLIGHT_FRAMES, n, 3), np.float32), np.empty((FLIGHT_FRAMES, n, 3), np.float32)
        p = p0
        for k in range(FLIGHT_FRAMES):
            e = p + step
            start[k] = p
            p = stop[k] = p + (e - p) * np.float32(1.0)
        kw = np.full(n, FLIGHT_FRAMES)                       # (the frame the wall stops it on; none)
        place = long * FLIGHT_FRAMES - f_wall
        for shift in (-1, 0, 1):                             # (the long trace's frame; the one beside it at a boundary)
            k_ = f_wall + shift
            w_ = np.nonzero(has_wall & (kw == FLIGHT_FRAMES) & (k_ >= 0) & (k_ < FLIGHT_FRAMES) & ((shift >= 0) | (place < 0.05)))[0]
            if len(w_):
                a_, b_ = start[k_[w_], w_], stop[k_[w_], w_]
                fr = self.w.lines(a_, b_, mask=self.sight)
                got = fr < 1.0
                g = w_[got]
                kw[g] = k_[g]
                stop[kw[g], g] = a_[got] + (b_[got] - a_[got]) * fr[got][:, None]
        kb = np.full(n, FLIGHT_FRAMES)
        for k in np.nonzero(on_way.any(0))[0]:
            q = np.nonzero(on_way[:, k] & (kb == FLIGHT_FRAMES) & (k <= kw))[0]
            if len(q):
                kb[q[self._seg_box(start[k, q], stop[k, q], P["en"][r_[q], k], top[r_[q], k])]] = k
        k_ = np.minimum(kb, kw)
        b = np.nonzero(k_ < FLIGHT_FRAMES)[0]
        b = b[P["live"][r_[b], k_[b]]]
        hit = kb[b] < FLIGHT_FRAMES                          # (a body before the wall, or within the wall's frame short of it)
        ep = stop[k_[b], b]
        h = b[hit]
        if len(h):
            ep[hit] = RF.box_entry(start[k_[h], h], stop[k_[h], h], P["en"][r_[h], k_[h]], top[r_[h], k_[h]])
        frame[cell[b]], direct[cell[b]] = k_[b], hit
        at[cell[b]] = RF.snap_towards(ep, muzzle[cell[b]])

    def _rk_blast(self, P, row, frame, at, direct, early):
        """what the bursts deal (_explode_ql): -> (dealt [N], own [N] float32 points, kill [N] bool)"""
        N = len(frame)
        dealt, own, kill = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, bool)
        b = np.nonzero(frame >= 0)[0]
        if not len(b):
            return dealt, own, kill
        r_, k_ = row[b], frame[b]
        for who, out in (("en", dealt), ("me", own)):
            place = np.where(early[b][:, None], P[who + "0"][r_], P[who][r_, k_]).astype(np.float32)
            q = np.nonzero(P[who + "_body"][r_, k_] & (sq(place - at[b]) <= (P_RADIUS[RL] + REACH_BOX) ** 2)
                           & ~(direct[b] & (who == "en")))[0]
            _, pts, reached = RF.splash_on(self.w, self.sight, at[b[q]], place[q], P[who + "_duck"][r_[q], k_[q]])
            out[b[q]] = np.where(reached, RF.taken_points(pts, who == "me"), 0.0)
        d = b[direct[b] & P["en_body"][r_, k_]]
        dealt[d] = RF.taken_points(W_DMG[RL], False)
        kill[b] = (own[b] > 0) & would_kill(P["hp"][r_, k_], P["armor"][r_, k_], own[b].astype(np.float64), float(ARMOR_ABSORB))
        return dealt, own, kill

    def _rk_meets(self, seats, leave):
        """where a rocket leaving on frame `leave` at the enemy meets his recorded path: the first frame of its flight that reaches as far
        as his middle is from the muzzle (the last judged frame when none does; his last living place once he is dead) -> dict(base [m, 3]
        the point the rocket leaves from, mid [m, 3] the enemy's middle there, floor [m, 3] the floor under it, land [m, 3] where an enemy
        in the air on `leave` first stands again within the flight, lands [m] bool)"""
        C, m = self.cf, len(seats)
        rr = np.arange(leave, leave + FLIGHT_FRAMES) % SHOT_RING
        foe = np.asarray(self._cf_enemy)[seats]
        pos, duck = np.swapaxes(C.rk_fly[rr][:, foe], 0, 1).astype(np.float64), np.swapaxes(C.rk_duck[rr][:, foe], 0, 1)
        body, ground = np.swapaxes(C.rk_body[rr][:, foe], 0, 1), np.swapaxes(C.rk_ground[rr][:, foe], 0, 1)
        last = np.maximum.accumulate(np.where(body, np.arange(FLIGHT_FRAMES), 0), 1)       # (his last living frame up to each)
        pos, duck = pos[np.arange(m)[:, None], last], duck[np.arange(m)[:, None], last]
        base = RF.muzzle_of(C.rk_before[rr[0]][seats], C.rk_shots[rr[0]][seats], C.rk_duck[rr[0]][seats], np.zeros((m, 3), np.float32)).astype(np.float64)
        mid = pos + np.stack([np.zeros_like(duck, np.float64)] * 2 + [np.where(duck, -4.0, 4.0)], -1)
        flown = 14.0 + RL_AHEAD_PT + STEP * np.arange(FLIGHT_FRAMES)
        there = np.linalg.norm(mid - base[:, None, :], axis=2) <= flown[None, :]
        k = np.where(there.any(1), there.argmax(1), FLIGHT_FRAMES - 1)
        ar = np.arange(m)
        top_ = (pos[ar, k] + np.array([0.0, 0.0, 16.0])).astype(np.float32)
        fr = self.w.lines(top_, (top_ - np.array([0.0, 0.0, 1024.0], np.float32)).astype(np.float32), mask=self.sight)
        floor = top_.astype(np.float64)
        floor[:, 2] = np.where(fr < 1.0, top_[:, 2] - fr * 1024.0, pos[ar, k, 2] + MINS[2]) + PF_LIFT
        stands = ground & body
        stands[:, 0] = False
        lands = ~ground[:, 0] & stands.any(1)
        land = pos[ar, np.where(lands, stands.argmax(1), 0)] + np.array([0.0, 0.0, MINS[2] + PF_LIFT])
        return dict(base=base, mid=mid[ar, k], floor=floor, land=land, lands=lands)

    def _cf_hidden_now(self):
        """[n] bool: the hidden enemy's lessons are on and he believed the enemy's place under BELIEF_S ago at this frame's start (his own belief)"""
        C = self.cf
        return np.asarray(C.bt0[C.t % SHOT_RING] < BELIEF_S) & bool(self.cf_hidden)

    # ------------------------------------------------------------------ the aim lesson's rows
    def _cf_rocket_aim(self, t0, leave, H):
        """frame t0's judged seats with the rocket launcher whose rocket leaves on frame `leave`, its flight now recorded: their settled views
        for every bin, each cell's rocket flown (H: dict(seats, hand, hid ...) of _cf_aim_keep; hid: no clear line to the enemy on t0)"""
        from cf_aim import KIND_ROCKET, KIND_ROCKET_HID, NT, NP
        C, seats, hid, lag = self.cf, H["seats"], H["hid"], leave - t0
        li = t0 % LABEL_RING
        r = leave % SHOT_RING
        gone = self._cf_aim_gone(t0, seats, lag)
        apart = np.linalg.norm(C.rk_shots[r][np.asarray(self._cf_enemy)[seats]] - C.rk_shots[r][seats], axis=1)
        gone |= apart > NEAR_UNITS
        C.cfa_due[li][seats[gone]] = C.cfa_ok[li][seats[gone]]   # (a hidden frame the pre-aim judged stays its)
        seats, apart, hid = seats[~gone], apart[~gone], hid[~gone]
        if not len(seats):
            return
        t_ = time.perf_counter()
        k = len(seats)
        gy, gp, cy, cp, _ = self._grid_views(t0, seats, lag, H)
        yr, pr = np.radians(gy.reshape(k, -1)), np.radians(gp.reshape(k, -1))
        way = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1).astype(np.float32)
        J = self.rockets_judged(seats, leave, way)
        M = self._rk_meets(seats, leave)
        keep = ~hid | ((J["dealt"] > 0) & ~J["kill"]).any(1)   # (a hidden enemy no cell's rocket would hurt: nothing to teach)
        C.cfa_due[li][seats[~keep]] = C.cfa_ok[li][seats[~keep]]
        if keep.any():
            self._cf_drop_pre(t0, seats[keep])
            C.cfa_due[li][seats[keep]] = True
            self._cf_write(t0, seats[keep], np.full(int(keep.sum()), RL), M["base"][keep], M["mid"][keep], cy[keep], cp[keep], None,
                           (J["dealt"].reshape(k, NT, NP) > 0)[keep], np.where(hid, KIND_ROCKET_HID, KIND_ROCKET).astype(np.uint8)[keep],
                           np.full(int(keep.sum()), lag, np.uint8),
                           rocket=(J["dealt"].astype(np.uint8)[keep], (J["own"] + KILL * J["kill"]).astype(np.uint8)[keep], apart.astype(np.float32)[keep]))
        self._rk_stats()[4] += time.perf_counter() - t_

    def _rk_stats(self):
        """stats["ex303_rl"] [6], the trainer's readouts (metrics_ex303.py), of his seats: frames the rocket launcher was in his hand, both
        alive, the line to the enemy's middle clear; of them the enemy within 500 units; rockets fired on the first, on the second; the
        seconds this worker spent on the aim lesson's rows and on the wait lesson's"""
        if "ex303_rl" not in self.stats:
            self.stats["ex303_rl"] = np.zeros(6)
        return self.stats["ex303_rl"]

    # ------------------------------------------------------------------ the hooks (cf_common.py)
    def _cf_rocket_pre(self, rec):
        """(just before the frame's shots leave) both players' places, health and armor as the frame's rockets read them; the frame's
        candidate rows of the wait lesson and the facts of a rocket leaving now"""
        C, n = self.cf, self.n
        r = C.t % SHOT_RING
        C.rk_before[r], C.rk_shots[r] = rec.state_before[:n, :3], rec.state[:n, :3]
        C.rk_fly[r] = rec.state[:n, :3]                      # (again after the shots: _cf_rocket_fly)
        C.rk_duck[r] = np.asarray(self.duck[:n], bool)
        C.rk_ground[r] = rec.state[:n, 6] > 0.5
        C.rk_body[r] = (self.hp[:n] > 0) & ~(np.asarray(self.rsp_wait[:n]) > 0)
        C.rk_hp[r], C.rk_armor[r] = self.hp[:n], self.armor[:n]
        if RL not in self.cf_lesson_w["click"]:
            return
        i = C.rw.open_frame(C.t)
        ar, held = np.arange(n), np.asarray(C.held1[r], np.int64)
        shot = np.asarray(self.trig_shoots[:n], bool) & (np.asarray(self.trig_weapon[:n]) == RL)
        could = fire_leaves(np.asarray(self.cool[:n]), np.asarray(self.ammo)[ar, held], held, np.asarray(self.has)[ar, held])[0]
        ready = (held == RL) & (shot | (could & ~(np.asarray(self.rsp_wait[:n]) > 0)))
        foe = np.asarray(self._cf_enemy)
        apart = np.linalg.norm(C.rk_shots[r][foe] - C.rk_shots[r], axis=1)
        way = np.zeros((n, 3), np.float32)
        if ready.any():
            eye, aim_dir, _, pitch = self._shot_aim(rec, np.concatenate([ready, np.zeros(len(self.yaw) - n, bool)]))
            way[ready] = aim_dir[:n][ready]
        free = ~np.asarray(self.ra[:n], bool)
        left = shot & C.on[r] & free.any(1)                  # (no slot free: nothing leaves, _shot_projectile)
        C.rw.left[i] = left
        for s in np.nonzero(left)[0]:
            C.rw.flying[(int(s), int(free[s].argmax()))] = C.t
        self._rw_now = dict(pre=C.on[r] & C.alive0[r] & C.en_alive0[r] & ready & (apart <= NEAR_UNITS), near=apart <= NEAR_UNITS, way=way,
                            shot=shot, could=ready, hid=self._cf_hidden_now(), spot=self._cf_spot_now(eye) if ready.any() else None)
        if left.any():                                       # (the shot's facts, as he read them before it: the readouts)
            N_ = C.rw.note[i]
            A, K = self.wrows_add, self.wrows_known
            s = np.nonzero(left)[0]
            N_[s, 1], N_[s, 2], N_[s, 3] = C.vis0[r][s], apart[s], ~C.rk_ground[r][foe[s]]
            feet = C.rk_shots[r][foe[s]].astype(np.float64) + np.array([0.0, 0.0, MINS[2]]) - eye[s]
            N_[s, 4] = np.degrees(-pitch[s]) - np.degrees(np.arctan2(feet[:, 2], np.hypot(feet[:, 0], feet[:, 1]) + 1e-6))
            N_[s, 9] = C.rk_ground[r][foe[s]]
            N_[s, 10] = C.bt0[r][s]
            N_[s, 11:] = np.nan
            spot = self._rw_now["spot"]
            k = s[spot["has"][s]] if spot is not None else s[:0]
            if len(k):
                N_[k, 11] = angle_deg(spot["to"][k], way[k])
                N_[k, 12] = spot["worth"][k] / 100.0
                N_[k, 13] = self.spot_along(k, np.degrees(np.arctan2(way[k, 1], way[k, 0])), np.degrees(-np.arctan2(way[k, 2], np.hypot(way[k, 0], way[k, 1]))))
            if A is not None:
                from weapon_rows import ADD_IX, WIDTH
                for col, nm in ((5, "rocket: along the crosshair, distance"), (6, "rocket: the air shot's margin"),
                                (7, "rocket: launched by him")):
                    c_ = ADD_IX[nm]
                    N_[s, col] = np.where(K[s, RL, WIDTH + c_] > 0.5, A[s, RL, c_], np.nan)
                N_[s, 8] = self.rk_ready_t[s]

    def _cf_spot_now(self, eye):
        """the splash spots he read for this frame's choice (splash_spot.py) from the eye the shot leaves from: dict(has [n] bool, to [n, 3], worth
        [n]); None where the game works none out"""
        kept = self.__dict__.get("sp_frame")
        if kept is None or not len(kept[1]["has"]):
            return None
        S_ = kept[1]
        return dict(has=S_["has"], to=S_["point"] - np.asarray(eye, np.float64)[:self.n], worth=S_["worth"])

    def _cf_rocket_fly(self, rec):
        """(after the frame's shots, before the projectiles fly) the places the flight tests (a hit's knock moved them)"""
        C = self.cf
        C.rk_fly[C.t % SHOT_RING] = rec.state[:self.n, :3]

    def _cf_rocket_end(self, rec):
        """(after the round's end) the frame's rockets and bursts booked, the windows that close now, and the rows of the frame whose flight
        is now recorded judged"""
        C, n = self.cf, self.n
        if RL not in self.cf_lesson_w["click"]:
            return
        t, r, W, N = C.t, C.t % SHOT_RING, C.rw, self._rw_now
        i = t % LABEL_RING
        clear = np.asarray(self._cf_clear_now, bool)
        W.note[i, :, 0] = clear
        st_ = self._rk_stats()
        seen = C.on[r] & C.alive0[r] & C.en_alive0[r] & clear & (np.asarray(C.held1[r]) == RL)
        st_[:4] += (seen.sum(), (seen & N["near"]).sum(), (seen & W.left[i]).sum(), (seen & N["near"] & W.left[i]).sum())
        hid = ~clear & N["hid"]                              # (no clear line, believed: cf_hidden on)
        cand = N["pre"] & (clear | hid) & ~C.me_died[r] & ~C.en_died[r] & ~C.done[r]
        W.hid[i] = cand & hid
        W.cand[i], W.fired[i] = cand, cand & N["shot"] & W.left[i]
        W.cand[i] &= ~N["shot"] | W.left[i]
        close = C.me_died[r] | C.done[r] | ~C.alive0[r]
        W.close_rows(t, W.left[i], close)
        if cand.any():
            W.todo[t + FLIGHT_FRAMES - 1] = (t, np.nonzero(W.cand[i])[0], N["way"], N["spot"])
        for b in rec.damage_book.get("bursts", ()):          # (each of his rockets: what that very one dealt)
            f = W.flying.pop((b["seat"], b["slot"]), None)
            if f is not None and W.lab_t[f % LABEL_RING] == f:
                g = (f % LABEL_RING, b["seat"])
                W.burst[g], W.s_dealt[g], W.s_own[g], W.s_kill[g], W.direct[g] = True, b["dealt"], b["own"], b["own_kill"], b["direct"]
                if b["dealt"] > 0 and not b["direct"]:
                    W.surface[g] = self.burst_on(b["at"], C.rk_fly[r][self._cf_enemy[b["seat"]], 2] + float(MINS[2]))[0]
        for (s, q), f in list(W.flying.items()):             # (taken out of the air by the round's end or his respawn: it dealt nothing)
            if not self.ra[s, q]:
                del W.flying[(s, q)]
                if W.lab_t[f % LABEL_RING] == f:
                    W.burst[f % LABEL_RING, s] = True
        ts = np.arange(max(t - AGAIN_FRAMES, 0), t)          # his rocket ready again after each shot, the enemy still there
        if len(ts):
            ii = ts % LABEL_RING
            op = W.left[ii] & ~W.again_done[ii] & (W.lab_t[ii] == ts)[:, None]
            if op.any():
                up = op & (N["could"] & ~close)[None, :]
                W.again[ii] |= up & (clear & N["pre"])[None, :]
                W.again_hid[ii] |= up & ((clear | hid) & N["pre"])[None, :]
                W.again_done[ii] |= up | (op & (close[None, :] | ((t - ts)[:, None] >= AGAIN_FRAMES)))
        job = W.todo.pop(t, None)
        if job is not None:
            t_ = time.perf_counter()
            self._cf_rocket_judge(*job)
            st_[5] += time.perf_counter() - t_

    def _cf_rocket_judge(self, t0, seats, way, spot):
        """frame t0's rows: the judged rocket along his real view; kept where it damages the enemy or the view is near one of the three points (the
        enemy hidden: near the splash spot he read, `spot`: _cf_spot_now)"""
        C, W, i = self.cf, self.cf.rw, t0 % LABEL_RING
        if W.lab_t[i] != t0 or not len(seats):
            return
        J = self.rockets_judged(seats, t0, way[seats][:, None, :])
        M = self._rk_meets(seats, t0)
        near = np.zeros(len(seats), bool)
        u = way[seats].astype(np.float64)
        hid = W.hid[i, seats]
        for point, there in ((M["mid"], ~hid), (M["floor"], ~hid), (M["land"], M["lands"] & ~hid)):
            near |= (angle_deg(point - M["base"], u) <= NEAR_VIEW_DEG) & there
        if spot is not None:
            near |= hid & spot["has"][seats] & (angle_deg(spot["to"][seats], u) <= NEAR_VIEW_DEG)
        dealt = J["dealt"][:, 0]
        W.dealt[i, seats], W.own[i, seats], W.kill[i, seats], W.near[i, seats] = dealt, J["own"][:, 0], J["kill"][:, 0], near
        W.judged[i, seats] = True
        W.cand[i, seats] = (dealt > 0) | near
        W.fired[i] &= W.cand[i]
