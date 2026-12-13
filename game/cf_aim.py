"""(3.0f, S2; card 2c, second review G-01; docs/runs/3.0f/BUILD.md ANSWERS 6 and 7) The aim with a clear line: every turn step and pitch
step he could have drawn, scored by whether a shot at the view his hand settles on would hit. Methods of the game (DuelEnv), part of
GameCounterfactualsPart.

A frame t is judged when he and the enemy are alive, the line from his eye to the enemy's middle is clear (the truth, at the frame's end),
and the weapon in his hand (after the frame's weapon key) is an instant weapon or the rocket launcher or the plasma gun (the grenade
launcher has no label); a click weapon (railgun, shotgun, rocket launcher, gauntlet) only on a frame its reload is within 0.25 s of
over (its ready frames included).

The hand: a copy of his hand's state at the frame's start (game_hand.HandState) is run through the game's own hand code (hand_turn) for
three frames: on frame t the step judged (turn bin i, pitch bin j) with the hand noise he really drew on frame t; on frames t+1 and t+2
no command (the middle bins) and no noise (ANSWERS 6). The view a shot leaves with on frame t+2 is the game's: the yaw at that frame's
first substep (the frame's start yaw, as the movement world keeps it to a 65,536th of a turn, plus the share first_share of the frame's
yaw turn) and the pitch at that frame's end (pitch_after); the eye at that frame's first substep (his real body). The hand runs one
axis apart from the other (the turn and the pitch are each their own in hand_turn), so the 61 turn rows and the 35 pitch rows are run and
the 61 x 35 grid is put together from them; where the mouse is lifted in the air on one of the three frames (the pad: it holds the pitch
still), the seat's whole grid is run cell by cell.

The hit (ANSWERS 7, 0 or 1): the line from the eye along the cell's view, out to the weapon's reach, meets the enemy's box where he truly
is at the first substep of frame t+2 (instant weapons), or, for the rocket and the plasma gun, at the true meeting point (his real place
on the frame a shell leaving then would reach him, at the weapon's speed, found in hindsight; and for the rocket also the floor under it
within FLOOR_BOX units of that place); and the line from the eye to that box is clear (traced to the box's middle and its eight corners;
where one of the nine is blocked, each meeting cell's own line is traced).

Kept for each judged frame (cf.cfa[t]): the seats, the weapon, the 61 x 35 grid of hits packed in bits (numpy packbits of the grid read
row by row, turn bin first), the settled error of each turn row and each pitch row to the target's middle in degrees (float16), for "closer
is better" (cfa_err_turn [k, 61], cfa_err_pitch [k, 35]: the pair's error is their length); cfa_ok [frame, seat]. cf_aim_scores works out
each output's score from them with the odds he had."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_hand import hand_turn, pitch_after  # noqa: E402
from cf_common import SHOT_RING, LABEL_RING, FLOOR_BOX  # noqa: E402

AIM_LEAD_S = 0.25                                            # a click weapon is judged from this long before its reload is over
CLOSER = 0.1                                                 # "closer is better" when no cell hits: - CLOSER x min(error / 15 degrees, 1)
CLOSER_DEG = 15.0
MEET_MAX = 60                                                # the meeting point is looked for this many frames ahead at most
CLICK_AIM = (RG, SG, RL, G)
AIM_W = (RG, LG, MG, SG, HMG, G, RL, PG)
NT, NP = len(TURN), len(PITCH)
T0, P0 = NT // 2, NP // 2                                    # the middle bins: no command


def engine_yaw(x):
    """the yaw the movement world keeps after a frame turned to x degrees (game/engine/sim_api.c qsim_step: ANGLE2SHORT, then Pmove's
    SHORT2ANGLE of a short): float32"""
    x = np.asarray(x, np.float32)
    q = np.trunc((x * np.float32(65536.0)) / np.float32(360.0)).astype(np.int64) & 65535
    q = np.where(q >= 32768, q - 65536, q)
    return (q * (360.0 / 65536.0)).astype(np.float32)


def tile_hand(S, idx):
    """a HandState holding the rows idx of S (a seat may be taken many times)"""
    T = object.__new__(type(S))
    for nm in type(S).NAMES:
        setattr(T, nm, np.array(np.asarray(getattr(S, nm))[idx], copy=True))
    T._seat = {k: np.array(v[idx], copy=True) for k, v in S._seat.items()}
    T.human_aim, T.pad_on, T.t_rev, T.level, T.first_share = S.human_aim, S.pad_on, S.t_rev, S.level, S.first_share
    return T


def cat_hands(hands):
    """one HandState holding the rows of several (each from tile_hand), in order"""
    S0 = hands[0]
    T = object.__new__(type(S0))
    for nm in type(S0).NAMES:
        setattr(T, nm, np.concatenate([np.asarray(getattr(h, nm)) for h in hands]))
    T._seat = {k: np.concatenate([h._seat[k] for h in hands]) for k in S0._seat}
    T.human_aim, T.pad_on, T.t_rev, T.level, T.first_share = S0.human_aim, S0.pad_on, S0.t_rev, S0.level, S0.first_share
    return T


def run_hand(S, cmds, noises, pads, seen_ts, yaw0, pitch0):
    """the hand copy S (rows) through frames with commands cmds [(turn [rows], pitch [rows])], noises [rows x 2 normals or None],
    pads [bool rows], seen_ts [[rows]] (his seen_t at each frame's start); yaw0, pitch0 the view at the first frame's start.
    -> (the yaw at the last frame's first substep, the pitch at its end, air [rows, frames]: the mouse lifted on that frame)"""
    rows = len(yaw0)
    yaw, pitch = np.asarray(yaw0, np.float32), np.asarray(pitch0)
    waiting = np.zeros(rows, bool)
    air = np.zeros((rows, len(cmds)), bool)
    shot_yaw = None
    for k, ((ti, pi), N, pad, seen_t) in enumerate(zip(cmds, noises, pads, seen_ts)):
        air[:, k] = (np.asarray(S.pad_lift) > 0) & bool(S.pad_on) & (np.asarray(S.script) == 0)
        noise = None if N is None else (lambda shape, N=N: N)
        yt, pt, _ = hand_turn(S, np.asarray(ti, np.int64), np.asarray(pi, np.int64), np.asarray(pad, bool), waiting, noise=noise)
        if k == len(cmds) - 1:
            shot_yaw = yaw + yt * S.first_share
        pitch = pitch_after(pitch, np.asarray(seen_t), S.level, pt)
        yaw = engine_yaw((yaw + yt * 1.0).astype(np.float32))
    return shot_yaw, pitch, air


def cf_aim_scores(entry, q_turn=None, q_pitch=None):
    """(for the learner) each output's score from a judged frame's entry (cf.cfa[t]) and the odds he had: q_turn [k, 61], q_pitch [k, 35]
    (None: even). A turn bin's score is the chance its shot hits with the pitch drawn by his pitch odds, and the same for a pitch bin
    with his turn odds; where no cell of the grid hits, every bin scores - CLOSER x min(its settled error / CLOSER_DEG, 1) (the turn bin
    with the pitch's best row, and the reverse). -> (turn [k, 61], pitch [k, 35]) float64"""
    k = len(entry["seats"])
    hits = np.unpackbits(entry["hits"], axis=1)[:, :NT * NP].reshape(k, NT, NP).astype(np.float64)
    q_turn = np.full((k, NT), 1.0 / NT) if q_turn is None else np.asarray(q_turn, np.float64)
    q_pitch = np.full((k, NP), 1.0 / NP) if q_pitch is None else np.asarray(q_pitch, np.float64)
    st = np.einsum("kij,kj->ki", hits, q_pitch)
    sp = np.einsum("kij,ki->kj", hits, q_turn)
    et, ep = np.abs(entry["err_turn"].astype(np.float64)), np.abs(entry["err_pitch"].astype(np.float64))
    none = hits.reshape(k, -1).max(1) == 0
    ct = -CLOSER * np.minimum(np.hypot(et, ep.min(1, keepdims=True)) / CLOSER_DEG, 1.0)
    cp = -CLOSER * np.minimum(np.hypot(ep, et.min(1, keepdims=True)) / CLOSER_DEG, 1.0)
    return np.where(none[:, None], ct, st), np.where(none[:, None], cp, sp)


class GameCFAimPart:
    """2c (see the module's note)"""

    def _cf_aim_keep(self, rec):
        """(hook C of frame t) the frame's facts the aim's grid reads later: the shot view and the enemy, his hand's copy and his
        commands on the frames judged"""
        C, n, t = self.cf, self.n, self.cf.t
        s0 = self._cf_s0
        r = t % SHOT_RING
        enemy = self._cf_enemy
        eye_end = self._eye(rec.state)[:n].astype(np.float32)
        mid = (rec.state[enemy, :3] + np.array([0, 0, 4.0], np.float32)).astype(np.float32)
        clear = self.w.lines(eye_end, mid, mask=self.sight) >= 0.999
        self._cf_los = (clear, eye_end, mid)                 # (the freelook label's: a clear line at the frame's end, any direction)
        held = C.held1[r]
        cool_after = np.maximum(np.float32(0.0), C.cool0[r] - DT)
        switched = C.held0[r] != held
        click_ok = ~switched & (cool_after <= AIM_LEAD_S)
        judged = (C.on[r] & C.alive0[r] & C.en_alive0[r] & ~C.me_died[r] & ~C.en_died[r] & ~C.done[r] & clear & np.isin(held, AIM_W)
                  & (~np.isin(held, CLICK_AIM) | click_ok))
        C.view[t] = dict(eye1=self._eye(rec.state_sub1)[:n].astype(np.float32), yaw_start=s0["yaw"], seen_t=s0["seen_t"],
                         en1=rec.state_sub1[enemy, :3].astype(np.float32), en_end=rec.state[enemy, :3].astype(np.float32),
                         en_duck=np.asarray(self.duck)[enemy].copy(), pitch_start=s0["pitch"],
                         yaw_turn=np.asarray(rec.yaw_turn)[:n].copy(), pitch_turn=np.asarray(rec.pitch_turn)[:n].copy(),
                         act=np.asarray(rec.act)[:n].copy(), noise=self.__dict__.get("_cf_kept", {}).get("hand_noise"),
                         yaw1=np.asarray(rec.yaw_sub1)[:n].copy(), pitch_end=np.asarray(self.pitch)[:n].copy(),
                         tbox=np.asarray(rec.target_state)[enemy, :3].copy(), tduck=np.asarray(rec.target_duck)[enemy].copy())
        C.view.pop(t - SHOT_RING, None)
        li = t % LABEL_RING
        C.cfa_due[li] = judged
        if judged.any():
            seats = np.nonzero(judged)[0]
            hs = s0["hand"]
            hs.zoom = np.asarray(self.zoom).copy()            # (the fingers set the zoom before the hand turns)
            C.hand[t] = dict(seats=seats, weapon=held[seats], hand=hs)
        C.hand.pop(t - SHOT_RING, None)

    def _cf_aim_end(self, rec):
        self._cf_aim_keep(rec)
        self._cf_freelook_end(rec)
        C, t = self.cf, self.cf.t
        if (t - 2) in C.hand:
            self._cf_aim_settle(t - 2)
        for t0 in [x for x in C.hand if isinstance(x, tuple)]:
            if t0[1] <= t:
                self._cf_aim_meet(t0)

    def cf_aim_settle_views(self, t0, seats, cmds_turn, cmds_pitch, real=False):
        """the views a shot leaves with on frame t0 + 2 for these seats with frame t0's commands cmds_turn, cmds_pitch [rows] (rows: a
        seat may repeat; seats [rows]); real=True: his real commands, pad keys and hand noise on all three frames (the copy's test)
        -> (shot yaw [rows], shot pitch [rows], air [rows, 3])"""
        C = self.cf
        H = C.hand[t0]
        pos = {int(s): k for k, s in enumerate(H["seats"])}
        idx = np.array([pos[int(s)] for s in seats], np.int64) if len(seats) else np.zeros(0, np.int64)
        S = tile_hand(H["hand"], np.asarray(seats, np.int64))
        V = [C.view[t0 + k] for k in range(3)]
        rows = len(seats)
        mid_t, mid_p = np.full(rows, T0), np.full(rows, P0)
        if real:
            cmds = [(V[k]["act"][seats, 3], V[k]["act"][seats, 4]) for k in range(3)]
            noises = [None if V[k]["noise"] is None else V[k]["noise"][seats] for k in range(3)]
            pads = [(V[k]["act"][seats, 9] == 1) if V[k]["act"].shape[1] > 9 else np.zeros(rows, bool) for k in range(3)]
        else:
            cmds = [(cmds_turn, cmds_pitch), (mid_t, mid_p), (mid_t, mid_p)]
            N0 = V[0]["noise"]
            noises = [None if N0 is None else N0[seats], None, None]
            pad0 = (V[0]["act"][seats, 9] == 1) if V[0]["act"].shape[1] > 9 else np.zeros(rows, bool)
            pads = [pad0, np.zeros(rows, bool), np.zeros(rows, bool)]
        del idx
        return run_hand(S, cmds, noises, pads, [V[k]["seen_t"][seats] for k in range(3)], V[0]["yaw_start"][seats],
                        V[0]["pitch_start"][seats])

    def _cf_aim_gone(self, t0, seats):
        """[len(seats)] the judged seats of frame t0 whose shot of frame t0 + 2 cannot be judged: he dies, the enemy dies or the round ends
        before it leaves, or his view is moved by something besides his hand (a teleporter: the movement world's yaw is not his hand's)"""
        C = self.cf
        gone = np.zeros(len(seats), bool)
        for k in (1, 2):
            r_ = (t0 + k) % SHOT_RING
            gone |= C.me_died[r_][seats] | C.en_died[r_][seats] | C.done[r_][seats] | ~C.alive0[r_][seats]
        for k in (0, 1):
            Vk, Vn = C.view[t0 + k], C.view[t0 + k + 1]
            gone |= engine_yaw((Vk["yaw_start"][seats] + Vk["yaw_turn"][seats] * 1.0).astype(np.float32)) != Vn["yaw_start"][seats]
        return gone

    def _cf_aim_settle(self, t0):
        """frame t0's judged seats: their settled views for every bin; instant weapons are scored now, the rocket's and the plasma's
        once the meeting frame is known"""
        C = self.cf
        H = C.hand.pop(t0)
        seats, weapon = H["seats"], H["weapon"]
        if any((t0 + k) not in C.view for k in range(3)):
            return
        gone = self._cf_aim_gone(t0, seats)
        if gone.any():
            C.cfa_due[t0 % LABEL_RING][seats[gone]] = False
            seats, weapon = seats[~gone], weapon[~gone]
            H = dict(H, seats=seats, weapon=weapon)
            if not len(seats):
                return
        C.hand[t0] = H                                       # (cf_aim_settle_views reads it)
        k = len(seats)
        rs = np.repeat(seats, NT + NP)
        ti = np.tile(np.concatenate([np.arange(NT), np.full(NP, T0)]), k)
        pi = np.tile(np.concatenate([np.full(NT, P0), np.arange(NP)]), k)
        yaw, pitch, air = self.cf_aim_settle_views(t0, rs, ti, pi)
        yaw, pitch, air = yaw.reshape(k, NT + NP), pitch.reshape(k, NT + NP), air.reshape(k, NT + NP, 3)
        gy = np.repeat(yaw[:, :NT, None], NP, 2)               # [k, 61, 35]
        gp = np.repeat(pitch[:, None, NT:], NT, 1)
        lifted = np.nonzero(air.any((1, 2)))[0]
        if len(lifted):                                      # (the mouse lifted: these seats' grids cell by cell, in one run)
            L = len(lifted)
            ti_q = np.tile(np.repeat(np.arange(NT), NP), L)
            pi_q = np.tile(np.tile(np.arange(NP), NT), L)
            yq, pq, _ = self.cf_aim_settle_views(t0, np.repeat(seats[lifted], NT * NP), ti_q, pi_q)
            gy[lifted], gp[lifted] = yq.reshape(L, NT, NP), pq.reshape(L, NT, NP)
        C.hand.pop(t0)
        V2 = C.view[t0 + 2]
        eye = V2["eye1"][seats]
        entry = dict(seats=seats, weapon=weapon, eye=eye, gy=gy, gp=gp, cy=yaw[:, :NT], cp=pitch[:, NT:])
        inst = ~np.isin(weapon, (RL, PG))
        if inst.any():
            q = np.nonzero(inst)[0]
            box = V2["en1"][seats[q]]
            duck = V2["en_duck"][seats[q]]
            self._cf_aim_score(t0, entry, q, box, duck, None)
        if (~inst).any():
            q = np.nonzero(~inst)[0]
            C.hand[("meet", t0 + 2 + MEET_MAX, t0)] = dict(entry=entry, rows=q)

    def _cf_aim_meet(self, key):
        """the rocket's and the plasma's judged frames, once every frame up to the last a meeting may need is known"""
        C = self.cf
        D = C.hand.pop(key)
        t0 = key[2]
        entry, q = D["entry"], D["rows"]
        seats = entry["seats"][q]
        t_shot = t0 + 2
        eye = entry["eye"][q]
        speed = np.where(entry["weapon"][q] == RL, P_SPEED[RL], P_SPEED[PG])
        en = C.view[t_shot]["en1"][seats]
        m = np.full(len(q), t_shot)
        for _ in range(3):                                   # the frame a shell leaving then reaches where he truly is then
            d = _norm(en - eye, axis=1)
            m = t_shot + np.ceil(d / (speed * DT)).astype(np.int64)
            ok = m <= t_shot + MEET_MAX
            m = np.minimum(m, t_shot + MEET_MAX)
            en = np.stack([C.view[int(f)]["en_end"][s] if int(f) in C.view else en[j] for j, (f, s) in enumerate(zip(m, seats))])
        duck = np.array([C.view[int(f)]["en_duck"][s] if int(f) in C.view else False for f, s in zip(m, seats)], bool)
        good = ok & np.array([int(f) in C.view for f in m], bool)
        if good.any():
            self._cf_aim_score(t0, entry, q[good], en[good], duck[good], entry["weapon"][q][good] == RL)

    def _cf_aim_score(self, t0, entry, q, box, duck, rocket):
        """the hits of rows q of a judged frame's entry against the enemy's box at `box` [len(q), 3] (his origin), crouched `duck`; rocket
        [len(q)] bool (or None): the floor under the box within FLOOR_BOX units counts too. Writes cf.cfa[t0] and cfa_ok"""
        C = self.cf
        seats, weapon = entry["seats"][q], entry["weapon"][q]
        eye = entry["eye"][q].astype(np.float32)
        k = len(q)
        gy, gp = entry["gy"][q].astype(np.float32), entry["gp"][q].astype(np.float32)   # (float32: a hit is a cell's line on a box)
        yr, pr = np.radians(gy), np.radians(gp)
        d = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1)        # [k, 61, 35, 3]
        reach = np.where(np.isin(weapon, (RL, PG)), float(W_RANGE[RG]), W_RANGE[weapon].astype(np.float64))
        top = np.where(duck, TOP_DUCK, TOP)
        box = np.asarray(box, np.float32)
        lo = box + MINS
        hi = box + MAXS
        hi[:, 2] = box[:, 2] + top
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo[:, None, None, :] - eye[:, None, None, :]) / d
            t2 = (hi[:, None, None, :] - eye[:, None, None, :]) / d
        tn = np.fmax.reduce(np.fmin(t1, t2), axis=-1)     # (the slab test; an axis the line runs along gives no bound: NaN skipped)
        tf = np.fmin.reduce(np.fmax(t1, t2), axis=-1)
        meet = (tf >= np.maximum(tn, 0.0)) & (tn <= reach[:, None, None])
        entry_t = np.maximum(tn, 0.0)
        if rocket is not None and np.any(rocket):            # the floor under him within FLOOR_BOX units of his place
            start = (box + np.array([0, 0, 0.0])).astype(np.float32)
            frac = self.w.rays(start, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
            fz = np.where(frac < 1.0, start[:, 2] - frac * 1024.0, box[:, 2] - 24.0) + PF_LIFT
            with np.errstate(divide="ignore", invalid="ignore"):
                tz = (fz[:, None, None] - eye[:, 2, None, None]) / d[..., 2]
            px = eye[:, 0, None, None] + d[..., 0] * tz - box[:, 0, None, None]
            py = eye[:, 1, None, None] + d[..., 1] * tz - box[:, 1, None, None]
            on_floor = (tz > 0) & (np.hypot(px, py) <= FLOOR_BOX) & np.asarray(rocket)[:, None, None]
            entry_t = np.where(meet, entry_t, np.where(on_floor, tz, entry_t))
            meet = meet | on_floor
        hits = np.zeros_like(meet)
        some = np.nonzero(meet.any((1, 2)))[0]
        clear9 = np.zeros(k, bool)
        if len(some):                                        # the line from the eye to the box's middle and eight corners: all clear?
            sel = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], bool)
            corners = np.where(sel[None], hi[some][:, None, :], lo[some][:, None, :])                   # [m, 8, 3]
            pts = np.concatenate([corners, (box[some] + np.array([0, 0, 4.0]))[:, None, :]], 1).reshape(-1, 3).astype(np.float32)
            fr = self.w.lines(np.repeat(eye[some].astype(np.float32), 9, 0), pts, mask=self.sight).reshape(len(some), 9)
            clear9[some] = (fr >= 0.999).all(1)
        hits[clear9] = meet[clear9]
        for j in np.nonzero(~clear9 & meet.any((1, 2)))[0]:  # (one blocked: each meeting cell's own line)
            ci, cj = np.nonzero(meet[j])
            ends = (eye[j] + d[j, ci, cj] * (entry_t[j, ci, cj] - 0.5)[:, None]).astype(np.float32)
            clear = self.w.lines(np.repeat(eye[j:j + 1].astype(np.float32), len(ci), 0), ends, mask=self.sight) >= 0.999
            hits[j, ci[clear], cj[clear]] = True
        target = box + np.array([0, 0, 4.0])
        to = target - eye
        ty = np.degrees(np.arctan2(to[:, 1], to[:, 0]))
        tp = np.degrees(-np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1])))
        err_t = (entry["cy"][q] - ty[:, None] + 180.0) % 360.0 - 180.0
        err_p = entry["cp"][q] - tp[:, None]
        out = C.cfa.setdefault(t0, dict(seats=np.zeros(0, np.int64), weapon=np.zeros(0, np.int64), hits=np.zeros((0, (NT * NP + 7) // 8), np.uint8),
                                        err_turn=np.zeros((0, NT), np.float16), err_pitch=np.zeros((0, NP), np.float16)))
        out["seats"] = np.concatenate([out["seats"], seats])
        out["weapon"] = np.concatenate([out["weapon"], weapon])
        out["hits"] = np.concatenate([out["hits"], np.packbits(hits.reshape(k, -1), axis=1)])
        out["err_turn"] = np.concatenate([out["err_turn"], err_t.astype(np.float16)])
        out["err_pitch"] = np.concatenate([out["err_pitch"], err_p.astype(np.float16)])
        li = t0 % LABEL_RING
        if C.lab_t[li] == t0:
            C.cfa_ok[li][seats] = True
