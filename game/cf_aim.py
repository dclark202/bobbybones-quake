"""(3.0f, S2; card 2c, second review G-01; docs/runs/3.0f/BUILD.md ANSWERS 6 and 7; 3.0g: the instant weapons only) The aim with a clear
line: every turn step and pitch step he could have drawn, scored by whether a shot at the view his hand settles on would hit. Methods of the
game (DuelEnv), part of GameCounterfactualsPart.

A frame t is judged when he and the enemy are alive, the line from his eye to the enemy's middle is clear (the truth, at the frame's end),
and the weapon in his hand (after the frame's weapon key) is an instant weapon (AIM_W: the railgun, the lightning gun, the machine guns,
the shotgun, the gauntlet); a click weapon among them (the railgun, the shotgun, the gauntlet) only on a frame its reload is within 0.25 s
of over (its ready frames included). 3.0g (docs/runs/3.0g/CARD.md section 4): the rocket launcher and the plasma gun are not judged (their
shells were scored against where the enemy walked with no such shell coming).

The hand: a copy of his hand's state at the frame's start (game_hand.HandState) is run through the game's own hand code (hand_turn) for
three frames: on frame t the step judged (turn bin i, pitch bin j) with the hand noise he really drew on frame t; on frames t+1 and t+2
no command (the middle bins) and no noise (ANSWERS 6). The view a shot leaves with on frame t+2 is the game's: the yaw at that frame's
first substep (the frame's start yaw, as the movement world keeps it to a 65,536th of a turn, plus the share first_share of the frame's
yaw turn) and the pitch at that frame's end (pitch_after); the eye at that frame's first substep (his real body). The hand runs one
axis apart from the other (the turn and the pitch are each their own in hand_turn), so the 61 turn rows and the 35 pitch rows are run and
the 61 x 35 grid is put together from them; where the mouse is lifted in the air on one of the three frames (the pad: it holds the pitch
still), the seat's whole grid is run cell by cell.

The hit (ANSWERS 7, 0 or 1): the line from the eye along the cell's view, out to the weapon's reach, meets the enemy's box the real shot
of frame t+2 tests (3.0g G2: the step's target_state and target_duck, the frame's start, where _shot_instant and _shot_pellets look; before,
the place a substep later); and the line from the eye to that box is clear (traced to the box's middle and its eight corners; where one of
the nine is blocked, each meeting cell's own line is traced). The enemy sees him 100 ms late, so the enemy's place then does not depend on
the step judged.

(3.0g G2) The spread weapons (SPREAD_W) by the share of their spread that hits, kept as hitp (0 to 255, the share x 255, rounded):
  shotgun       the game's own rule, its own arithmetic (game_weapons.sg_aim_errs, sg_halves, sg_axis_share, sg_pellets_of, the
                pieces of sg_pellets_landing): the pellets that land of SG_PELLETS, the aim's error to the box's middle in yaw and in pitch,
                the box at the frame's start crouched as the blast reads it (the crouch after the move); none where the line to the box's
                middle is blocked (as there); no reach (as there)
  machine guns  a bullet leaves in the cone of MG_SPREAD as _shot_instant draws it (the side and up shares cos(a)(2u - 1), sin(a)(2v - 1)
                of tan(MG_SPREAD) on the view's side and up axes, a, u, v even): the chance that it meets the box, with the box seen as
                the rectangle bounding its eight corners on the plane across the line to its middle (its side and up axes, the game's),
                the cell's view placed on that plane by its turn (at the middle's pitch) and its pitch (at the middle's turn); the chance
                exact in u and v, the angle a in MG_K even steps; the nine lines' clear share times it where some are blocked; none
                past the reach. An approximation of the game's own draw where the box's outline is not its bounding rectangle (seen
                from above or below) and where the view is far off the middle (the plane's axes turn with the view)
  the rest      hitp = 255 x the hit

(ex_3.0_3) The rocket launcher, where the run's setting names it (cf_common.set_lessons): every cell by the rocket flown along it
(cf_rocket.py), kept as the points it deals the enemy (dealt) and himself (own, + cf_rocket.KILL where those kill him), the rocket rows only,
in their order; its errors are to the enemy's middle where such a rocket meets him. A hit is a rocket that deals him something. A rocket at a
HIDDEN enemy (KIND_ROCKET_HID: no clear line; cf_rocket.py says which frames) the same, but a cell that deals nothing slopes to the nearest cell
whose rocket hurts him and does not kill himself (nearest_error): his own middle lies behind the wall.

Kept for each judged frame (cf.cfa[t]): the seats, the weapon, the 61 x 35 grid of hits packed in bits (numpy packbits of the grid read
row by row, turn bin first; 3.0g G2: a cell with any share hitting), the grid's share that hits (hitp, uint8, 255 x the share: the spread
weapons' chance, the others' 0 or 255), the settled error of each turn row and each pitch row to the target's middle in degrees (float16), for "closer
is better" (cfa_err_turn [k, 61], cfa_err_pitch [k, 35]: the pair's error is their length); cfa_ok [frame, seat]. cf_aim_scores works out
each output's score from them with the odds he had."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_hand import hand_turn, pitch_after  # noqa: E402
from cf_common import SHOT_RING, LABEL_RING  # noqa: E402
from cf_rocket import FLIGHT_FRAMES, READY_LEAD_FRAMES  # noqa: E402
from game_weapons import sg_aim_errs, sg_axis_share, sg_halves, sg_pellets_of  # noqa: E402

AIM_LEAD_S = 0.25                                            # a click weapon is judged from this long before its reload is over
CLOSER = 0.1                                                 # "closer is better" when no cell hits: - CLOSER x min(error / 15 degrees, 1)
CLOSER_DEG = 15.0
CURVE_DEG = 5.0                                              # (ex_3.0_2) the rail's flick and the pre-aim: a miss - CLOSER x log(1 + error / 5)
CLICK_AIM = (SG, G)                                          # the click weapons among AIM_W judged near their ready frames (ex_3.0_2: the
#                                                              rail by its flick's own rule, FLICK_S)
AIM_W = (RG, MG, SG, HMG, G)                                 # (3.0g) the instant weapons: the only ones judged (ex_3.0_2: the lightning gun
#                                                              out, the card's section 3)
FLICK_S = 0.5                                                # (ex_3.0_2) the rail is judged from this long before it can fire, and its raise
FLICK_FRAMES = int(round(FLICK_S / DT))
PRE_S = 1.0                                                  # (ex_3.0_2) the pre-aim: the last second before a sighting ...
PRE_FRAMES = int(round(PRE_S / DT))
PRE_FAR = 500.0                                              # ... beyond this many units (his eye to the enemy's middle at the sighting)
KIND_USUAL, KIND_FLICK, KIND_PRE, KIND_ROCKET, KIND_ROCKET_HID = 0, 1, 2, 3, 4   # (ex_3.0_2) an entry row's kind: today's rule; the rail's flick;
#                                                              the pre-aim; (ex_3.0_3) the judged rocket; the same at a hidden enemy
ROCKET_KINDS = (KIND_ROCKET, KIND_ROCKET_HID)
SPREAD_W = (MG, SG, HMG)                                     # (3.0g G2) scored by the share of their spread that hits (hitp)
MG_K = 64                                                    # (3.0g G2) the machine gun spread's angle in this many even steps (the
#                                                              chance over its two other numbers worked out exactly at each)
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


def nearest_error(et, ep, good):
    """[k, 61, 35] degrees from each cell to the nearest cell of its row that is `good` [k, 61, 35] bool, by the settled views' turn et [k, 61] and
    pitch ep [k, 35] (differences of their errors); inf in a row with none"""
    far = np.float64(1e12)
    dp2 = (ep[:, :, None] - ep[:, None, :]) ** 2             # [k, 35, 35]
    along = np.where(good[:, :, None, :], dp2[:, None, :, :], far).min(3)          # [k, 61, 35] the nearest good pitch on each turn row
    dt = np.abs(et[:, :, None] - et[:, None, :])
    dt2 = np.minimum(dt, 360.0 - dt) ** 2
    d2 = (dt2[:, :, :, None] + along[:, None, :, :]).min(2)
    return np.where(d2 >= far, np.inf, np.sqrt(d2))


def cf_aim_scores(entry, q_turn=None, q_pitch=None):
    """(for the learner) each output's score from a judged frame's entry (cf.cfa[t]) and the odds he had: q_turn [k, 61], q_pitch [k, 35]
    (None: even). A turn bin's score is the chance its shot hits with the pitch drawn by his pitch odds, and the same for a pitch bin
    with his turn odds; where no cell of the grid hits, every bin scores - CLOSER x min(its settled error / CLOSER_DEG, 1) (the turn bin
    with the pitch's best row, and the reverse). (ex_3.0_2) A row of the rail's flick or the pre-aim (entry["kind"] KIND_FLICK, KIND_PRE)
    where no cell hits: each cell (i, j) scores - CLOSER x log(1 + hypot(turn row i's error, pitch row j's error) / CURVE_DEG), and a bin
    its cells' scores under the other axis's odds (as a hit's). (ex_3.0_3) A rocket's row (KIND_ROCKET): each cell its rocket's worth, (dw x
    the points dealt - tw x his own points) / 100, less 1 where those kill him (dw, tw: the entry's, his pay's weights on the rocket's damage
    and on damage taken), and where it deals the enemy nothing the smooth curve as well; a bin its cells under the other axis's odds. A rocket at a
    hidden enemy (KIND_ROCKET_HID): the smooth curve's error is to the nearest cell that hurts him without killing himself.
    -> (turn [k, 61], pitch [k, 35]) float64"""
    k = len(entry["seats"])
    hits = np.unpackbits(entry["hits"], axis=1)[:, :NT * NP].reshape(k, NT, NP).astype(np.float64)
    if "hitp" in entry:                                      # (3.0g G2) the spread weapons: the share that hits
        sp = np.isin(np.asarray(entry["weapon"]), SPREAD_W)
        hits[sp] = np.asarray(entry["hitp"])[sp].reshape(-1, NT, NP).astype(np.float64) / 255.0
    q_turn = np.full((k, NT), 1.0 / NT) if q_turn is None else np.asarray(q_turn, np.float64)
    q_pitch = np.full((k, NP), 1.0 / NP) if q_pitch is None else np.asarray(q_pitch, np.float64)
    st = np.einsum("kij,kj->ki", hits, q_pitch)
    sp = np.einsum("kij,ki->kj", hits, q_turn)
    et, ep = np.abs(entry["err_turn"].astype(np.float64)), np.abs(entry["err_pitch"].astype(np.float64))
    none = hits.reshape(k, -1).max(1) == 0
    ct = -CLOSER * np.minimum(np.hypot(et, ep.min(1, keepdims=True)) / CLOSER_DEG, 1.0)
    cp = -CLOSER * np.minimum(np.hypot(ep, et.min(1, keepdims=True)) / CLOSER_DEG, 1.0)
    kind = np.asarray(entry.get("kind", np.zeros(k, np.uint8)))
    cv = kind != KIND_USUAL                                  # (ex_3.0_2) the smooth curve, its cells under the other axis's odds
    if cv.any():
        cell = -CLOSER * np.log1p(np.hypot(et[:, :, None], ep[:, None, :]) / CURVE_DEG)   # [k, 61, 35]
        ct = np.where(cv[:, None], np.einsum("kij,kj->ki", cell, q_pitch), ct)
        cp = np.where(cv[:, None], np.einsum("kij,ki->kj", cell, q_turn), cp)
    ct, cp = np.where(none[:, None], ct, st), np.where(none[:, None], cp, sp)
    rk = np.nonzero(np.isin(kind, ROCKET_KINDS))[0]
    if len(rk):
        own = np.asarray(entry["own"]).reshape(-1, NT, NP)
        dealt = np.asarray(entry["dealt"]).reshape(-1, NT, NP).astype(np.float64)
        dw, tw = (np.asarray(entry[nm], np.float64)[rk][:, None, None] for nm in ("dw", "tw"))
        miss = cell[rk]
        h = np.nonzero(kind[rk] == KIND_ROCKET_HID)[0]
        if len(h):
            e_ = nearest_error(entry["err_turn"][rk[h]].astype(np.float64), entry["err_pitch"][rk[h]].astype(np.float64), (dealt[h] > 0) & (own[h] < 128))
            miss[h] = -CLOSER * np.log1p(e_ / CURVE_DEG)
        worth = (dw * dealt - tw * (own & 127)) / 100.0 - (own >= 128) + np.where(dealt > 0, 0.0, miss)
        ct[rk] = np.einsum("kij,kj->ki", worth, q_pitch[rk])
        cp[rk] = np.einsum("kij,ki->kj", worth, q_turn[rk])
    return ct, cp


def ready_frames(cool0, fcd0, switched, cap=None):
    """(ex_3.0_2) the frames from frame t until the frame a shot of the weapon in his hand could leave (0: on frame t), by the game's own
    rule (game_weapons.fire_ready, its reload arithmetic frame by frame): the reload at the frame's start cool0, a switch on frame t
    (switched) waiting out the last shot's lock fcd0 plus SWITCH, then DT off each frame until it is within 1e-4 (fire_leaves); ammo is
    not read (the reload is). [seats] int64; cap: counted at most to cap"""
    c = np.where(switched, np.maximum(cool0, np.asarray(fcd0, np.float32) + np.float32(SWITCH)), cool0).astype(np.float32)
    c = np.maximum(np.float32(0.0), c - DT)
    k = np.zeros(len(c), np.int64)
    top = int(cap) if cap is not None else 10 ** 6
    while True:
        wait = c > 1e-4
        if not wait.any() or int(k.max()) >= top:
            return k
        k = k + wait
        c = np.where(wait, np.maximum(np.float32(0.0), c - DT), c)


class GameCFAimPart:
    """2c (see the module's note)"""

    def _cf_aim_keep(self, rec):
        """(hook C of frame t) the frame's facts the aim's grid reads later: the shot view and the enemy, his hand's copy and his
        commands on the frames judged; (ex_3.0_2) the rail's flick's frames with their shot frame, the pre-aim's candidate frames"""
        C, n, t = self.cf, self.n, self.cf.t
        s0 = self._cf_s0
        r = t % SHOT_RING
        enemy = self._cf_enemy
        clear = self._cf_clear_now                           # (cf_common._cf_clear_line: the frame's end, shared with the click label)
        held = C.held1[r]
        cool_after = np.maximum(np.float32(0.0), C.cool0[r] - DT)
        switched = C.held0[r] != held
        click_ok = ~switched & (cool_after <= AIM_LEAD_S)
        base = C.on[r] & C.alive0[r] & C.en_alive0[r] & ~C.me_died[r] & ~C.en_died[r] & ~C.done[r]
        aim_w, pre_w = self.cf_lesson_w["aim"], self.cf_lesson_w["preaim"]   # (ex_3.0_3: the run's setting)
        judged = (base & clear & np.isin(held, [w for w in AIM_W if w in aim_w]) & (held != RG) & (~np.isin(held, CLICK_AIM) | click_ok))
        # (ex_3.0_2) the rail's flick: from FLICK_S before the rail can fire, and while it is being raised (switched to it since it last
        # could fire); its shot frame the later of t + 2 and the first frame it can fire
        k_ready = ready_frames(C.cool0[r], C.fcd0[r], switched, cap=SHOT_RING // 2)
        rail = (held == RG) & (RG in aim_w)
        C.rg_raise = rail & (switched | C.rg_raise) & (k_ready > 0)
        flick = base & clear & rail & ((k_ready <= FLICK_FRAMES) | C.rg_raise)
        lag = np.where(flick, np.maximum(2, k_ready), 2)
        judged = judged | flick
        rocket = base & (held == RL) & (RL in aim_w) & (k_ready <= READY_LEAD_FRAMES)   # (ex_3.0_3: cf_rocket.py)
        hid = rocket & ~clear & self._cf_hidden_now()
        rocket = rocket & (clear | hid)
        C.view[t] = dict(eye1=self._eye(rec.state_sub1)[:n].astype(np.float32), yaw_start=s0["yaw"], seen_t=s0["seen_t"],
                         en1=rec.state_sub1[enemy, :3].astype(np.float32),
                         en_duck=np.asarray(self.duck)[enemy].copy(), pitch_start=s0["pitch"],
                         yaw_turn=np.asarray(rec.yaw_turn)[:n].copy(), pitch_turn=np.asarray(rec.pitch_turn)[:n].copy(),
                         act=np.asarray(rec.act)[:n].copy(), noise=self.__dict__.get("_cf_kept", {}).get("hand_noise"),
                         yaw1=np.asarray(rec.yaw_sub1)[:n].copy(), pitch_end=np.asarray(self.pitch)[:n].copy(),
                         tbox=np.asarray(rec.target_state)[enemy, :3].copy(), tduck=np.asarray(rec.target_duck)[enemy].copy())
        C.view.pop(t - SHOT_RING, None)
        li = t % LABEL_RING
        C.cfa_due[li] = judged | rocket
        hs = None
        if judged.any():
            seats = np.nonzero(judged)[0]
            hs = s0["hand"]
            hs.zoom = np.asarray(self.zoom).copy()            # (the fingers set the zoom before the hand turns)
            kind = np.where(flick[seats], KIND_FLICK, KIND_USUAL).astype(np.uint8)
            C.hand[t] = dict(seats=seats, weapon=held[seats], hand=hs, lag=lag[seats], kind=kind)
            for L in np.unique(lag[seats]):
                C.settle.setdefault(t + int(L), []).append(t)
        if rocket.any():                                     # (ex_3.0_3) judged once the rocket's flight is on the record
            if hs is None:
                hs = s0["hand"]
                hs.zoom = np.asarray(self.zoom).copy()
            leave = t + np.maximum(2, k_ready)
            for L in np.unique(leave[rocket]):
                C.settle_rocket.setdefault(int(L) + FLIGHT_FRAMES - 1, []).append(
                    (t, int(L), dict(seats=np.nonzero(rocket & (leave == L))[0], hand=hs, hid=hid[rocket & (leave == L)])))
        C.hand.pop(t - SHOT_RING, None)
        # (ex_3.0_2) the pre-aim's candidates: the rail or the rocket launcher in his hand, the enemy not noticed in his view and the line
        # to him not clear (the in-sight label's frames are the others), not strafe jumping; judged once a sighting comes (_cf_pre_end)
        pre = base & ~clear & ~C.vis0[r] & np.isin(held, pre_w) & ~C.fast0[r]
        if pre.any():
            if hs is None:
                hs = s0["hand"]
                hs.zoom = np.asarray(self.zoom).copy()
            C.pre[t] = dict(seats=np.nonzero(pre)[0], weapon=held[pre], hand=hs)
        C.pre.pop(t - PRE_FRAMES - 4, None)

    def _cf_aim_end(self, rec):
        self._cf_aim_keep(rec)
        C, t = self.cf, self.cf.t
        for t0 in sorted(C.settle.pop(t, ())):
            if t0 in C.hand:
                self._cf_aim_settle(t0, t - t0)
        for f in [f for f in C.settle if f < t - SHOT_RING]:
            C.settle.pop(f)
        for t0, leave, H in C.settle_rocket.pop(t, ()):
            self._cf_rocket_aim(t0, leave, H)
        self._cf_pre_end()

    def cf_aim_settle_views(self, t0, seats, cmds_turn, cmds_pitch, real=False, lag=2, H=None):
        """the views a shot leaves with on frame t0 + lag (2: today's rule; ex_3.0_2: the rail's flick's shot frame) for these seats with
        frame t0's commands cmds_turn, cmds_pitch [rows] and none after, no hand noise after (rows: a seat may repeat; seats [rows]);
        real=True: his real commands, pad keys and hand noise on every frame (the copy's test). H: the hand's copy (None: cf.hand[t0])
        -> (shot yaw [rows], shot pitch [rows], air [rows, lag + 1])"""
        C = self.cf
        H = C.hand[t0] if H is None else H
        S = tile_hand(H["hand"], np.asarray(seats, np.int64))
        nf = int(lag) + 1
        V = [C.view[t0 + k] for k in range(nf)]
        rows = len(seats)
        mid_t, mid_p = np.full(rows, T0), np.full(rows, P0)
        if real:
            cmds = [(V[k]["act"][seats, 3], V[k]["act"][seats, 4]) for k in range(nf)]
            noises = [None if V[k]["noise"] is None else V[k]["noise"][seats] for k in range(nf)]
            pads = [(V[k]["act"][seats, 9] == 1) if V[k]["act"].shape[1] > 9 else np.zeros(rows, bool) for k in range(nf)]
        else:
            cmds = [(cmds_turn, cmds_pitch)] + [(mid_t, mid_p)] * (nf - 1)
            N0 = V[0]["noise"]
            noises = [None if N0 is None else N0[seats]] + [None] * (nf - 1)
            pad0 = (V[0]["act"][seats, 9] == 1) if V[0]["act"].shape[1] > 9 else np.zeros(rows, bool)
            pads = [pad0] + [np.zeros(rows, bool)] * (nf - 1)
        return run_hand(S, cmds, noises, pads, [V[k]["seen_t"][seats] for k in range(nf)], V[0]["yaw_start"][seats],
                        V[0]["pitch_start"][seats])

    def _cf_aim_gone(self, t0, seats, lag=2):
        """[len(seats)] the judged seats of frame t0 whose shot of frame t0 + lag cannot be judged: he dies, the enemy dies or the round
        ends before it leaves, or his view is moved by something besides his hand (a teleporter: the movement world's yaw is not his hand's)"""
        C = self.cf
        gone = np.zeros(len(seats), bool)
        for k in range(1, int(lag) + 1):
            r_ = (t0 + k) % SHOT_RING
            gone |= C.me_died[r_][seats] | C.en_died[r_][seats] | C.done[r_][seats] | ~C.alive0[r_][seats]
        for k in range(int(lag)):
            Vk, Vn = C.view[t0 + k], C.view[t0 + k + 1]
            gone |= engine_yaw((Vk["yaw_start"][seats] + Vk["yaw_turn"][seats] * 1.0).astype(np.float32)) != Vn["yaw_start"][seats]
        return gone

    def _grid_views(self, t0, seats, lag, H):
        """every bin's settled view of these seats of frame t0 (shot frame t0 + lag): (gy, gp [k, 61, 35] each cell's view, cy [k, 61] the
        turn rows' yaw, cp [k, 35] the pitch rows' pitch, lifted [k] bool: the mouse lifted on some frame, the seat's grid run cell by cell)"""
        k = len(seats)
        rs = np.repeat(seats, NT + NP)
        ti = np.tile(np.concatenate([np.arange(NT), np.full(NP, T0)]), k)
        pi = np.tile(np.concatenate([np.full(NT, P0), np.arange(NP)]), k)
        yaw, pitch, air = self.cf_aim_settle_views(t0, rs, ti, pi, lag=lag, H=H)
        yaw, pitch, air = yaw.reshape(k, NT + NP), pitch.reshape(k, NT + NP), air.reshape(k, NT + NP, lag + 1)
        gy = np.repeat(yaw[:, :NT, None], NP, 2)               # [k, 61, 35]
        gp = np.repeat(pitch[:, None, NT:], NT, 1)
        lifted = np.nonzero(air.any((1, 2)))[0]
        if len(lifted):                                      # (the mouse lifted: these seats' grids cell by cell, in one run)
            L = len(lifted)
            ti_q = np.tile(np.repeat(np.arange(NT), NP), L)
            pi_q = np.tile(np.tile(np.arange(NP), NT), L)
            yq, pq, _ = self.cf_aim_settle_views(t0, np.repeat(seats[lifted], NT * NP), ti_q, pi_q, lag=lag, H=H)
            gy[lifted], gp[lifted] = yq.reshape(L, NT, NP), pq.reshape(L, NT, NP)
        lf = np.zeros(k, bool)
        lf[lifted] = True
        return gy, gp, yaw[:, :NT], pitch[:, NT:], lf

    def _cf_aim_settle(self, t0, lag=2):
        """frame t0's judged seats whose shot frame is t0 + lag: their settled views for every bin, scored against the enemy's box at the
        shot's frame. (ex_3.0_2) The rail's flick also needs the line to the enemy clear at the shot's frame"""
        C = self.cf
        H = C.hand[t0]
        sel = np.asarray(H["lag"]) == lag
        rest = {k_: (v_[~sel] if isinstance(v_, np.ndarray) and len(v_) == len(sel) else v_) for k_, v_ in H.items()}
        if (~sel).any():
            C.hand[t0] = rest
        else:
            C.hand.pop(t0)
        seats, weapon, kind = H["seats"][sel], H["weapon"][sel], H["kind"][sel]
        if not len(seats) or any((t0 + k) not in C.view for k in range(lag + 1)):
            if len(seats):
                C.cfa_due[t0 % LABEL_RING][seats] = False
            return
        gone = self._cf_aim_gone(t0, seats, lag)
        gone |= (kind == KIND_FLICK) & ~C.clear[(t0 + lag) % SHOT_RING][seats]
        if gone.any():
            C.cfa_due[t0 % LABEL_RING][seats[gone]] = False
            seats, weapon, kind = seats[~gone], weapon[~gone], kind[~gone]
            if not len(seats):
                return
        gy, gp, cy, cp, lifted = self._grid_views(t0, seats, lag, H)
        Vs = C.view[t0 + lag]
        entry = dict(seats=seats, weapon=weapon, eye=Vs["eye1"][seats], gy=gy, gp=gp, cy=cy, cp=cp, lifted=lifted, kind=kind,
                     lag=np.full(len(seats), lag, np.uint8))
        q = np.arange(len(seats))
        self._cf_aim_score(t0, entry, q, Vs["tbox"][seats], Vs["tduck"][seats],   # (3.0g G2: the box the real shot tests; the
                           sg_duck=Vs["en_duck"][seats])     # shotgun's box crouched by his crouch as the blast reads it, after the move)

    def _cf_pre_end(self):
        """(ex_3.0_2, the pre-aim) on the frame after a sighting (frame u: the enemy noticed in his view at its start and not at the frame
        before's, his eye to the enemy's middle beyond PRE_FAR, both alive, the round on), the seat's candidate frames of the last PRE_S
        before it (cf.pre: the rail or the rocket launcher in hand, out of sight, not strafe jumping; no sighting, death or round's end
        between) are judged: each bin's view settled as today's (t + 2) against where the enemy came out (the rail: his box's middle at
        frame u's start; the rockets: the floor under him then), every cell on the smooth curve (no hits)"""
        C = self.cf
        u = C.t - 1
        ru, rp = u % SHOT_RING, (u - 1) % SHOT_RING
        if u < 1 or C.fr_t[ru] != u or C.fr_t[rp] != u - 1 or u not in C.view:
            return
        sighted = C.vis0[ru] & ~C.vis0[rp] & C.alive0[ru] & C.en_alive0[ru] & C.on[ru] & ~C.done[ru] & ~C.me_died[ru] & ~C.en_died[ru]
        if not sighted.any():
            return
        Vu = C.view[u]
        box = np.asarray(Vu["tbox"], np.float64)
        far = np.linalg.norm(box + np.array([0.0, 0.0, 4.0]) - np.asarray(Vu["eye1"], np.float64), axis=1) > PRE_FAR
        who = np.nonzero(sighted & far)[0]
        if not len(who):
            return
        rail_pt = (box + np.array([0.0, 0.0, 4.0])).astype(np.float32)
        top_ = (box + np.array([0.0, 0.0, 16.0])).astype(np.float32)            # (the floor under him: rocket_floor_believed's rule on the
        fr_ = self.w.lines(top_, (top_ - np.array([0.0, 0.0, 1024.0], np.float32)).astype(np.float32), mask=self.sight)   # truth)
        floor_z = np.where(fr_ < 1.0, top_[:, 2] - fr_ * 1024.0, box[:, 2] - 24.0)
        rock_pt = np.stack([box[:, 0], box[:, 1], floor_z + PF_LIFT], 1).astype(np.float32)
        ok_run = np.ones(len(who), bool)                     # (no sighting, death or round's end between the frame and u, walking back)
        for t0 in range(u - 1, u - PRE_FRAMES - 1, -1):
            r0 = t0 % SHOT_RING
            if C.fr_t[r0] != t0:
                break
            ok_run &= ~C.vis0[r0][who] & ~C.me_died[r0][who] & ~C.en_died[r0][who] & ~C.done[r0][who] & C.alive0[r0][who]
            P = C.pre.get(t0)
            if P is None or not ok_run.any() or any((t0 + k) not in C.view for k in range(3)):
                if not ok_run.any():
                    break
                continue
            m = np.isin(P["seats"], who[ok_run])
            if not m.any():
                continue
            seats, weapon = P["seats"][m], P["weapon"][m]
            li = t0 % LABEL_RING
            if C.lab_t[li] != t0:
                continue
            fresh = ~C.cfa_ok[li][seats]                     # (a frame judged once: the first sighting after it)
            gone = self._cf_aim_gone(t0, seats, 2) | ~fresh
            seats, weapon = seats[~gone], weapon[~gone]
            if not len(seats):
                continue
            H = dict(hand=P["hand"])
            _, _, cy, cp, _ = self._grid_views(t0, seats, 2, H)
            eye = C.view[t0 + 2]["eye1"][seats]
            target = np.where((weapon == RL)[:, None], rock_pt[seats], rail_pt[seats])
            self._cf_write(t0, seats, weapon, eye, target, cy, cp, np.zeros((len(seats), NT, NP), bool), np.zeros((len(seats), NT, NP)),
                           np.full(len(seats), KIND_PRE, np.uint8), np.full(len(seats), 2, np.uint8))
            C.cfa_due[li][seats] = True

    def _cf_aim_score(self, t0, entry, q, box, duck, sg_duck=None):
        """the hits of rows q of a judged frame's entry against the enemy's box at `box` [len(q), 3] (his origin), crouched `duck`, out to
        the weapon's reach; (3.0g G2) the spread weapons' share that hits (the shotgun's box crouched by sg_duck, as _shot_pellets reads
        the crouch). Writes cf.cfa[t0] and cfa_ok"""
        k = len(q)
        hits, hitp = self.cf_aim_hits(entry, q, box, duck, sg_duck)
        target = np.asarray(box, np.float32) + np.array([0, 0, 4.0])
        self._cf_write(t0, entry["seats"][q], entry["weapon"][q], entry["eye"][q], target, entry["cy"][q], entry["cp"][q], hits, hitp,
                       np.asarray(entry.get("kind", np.zeros(len(entry["seats"]), np.uint8)))[q],
                       np.asarray(entry.get("lag", np.full(len(entry["seats"]), 2, np.uint8)))[q])
        del k

    def _cf_drop_pre(self, t0, seats):
        """(ex_3.0_3) the pre-aim's rows of these seats taken out of frame t0's entry: the flown rocket judges the frame"""
        E = self.cf.cfa.get(t0)
        if E is None or not len(seats):
            return
        gone = np.isin(E["seats"], seats) & (E["kind"] == KIND_PRE)
        if gone.any():                                       # (dealt, own, apart hold the rockets' rows alone: no pre-aim row is among them)
            for nm in E:
                if nm not in ("dealt", "own", "apart"):
                    E[nm] = E[nm][~gone]

    def _cf_write(self, t0, seats, weapon, eye, target, cy, cp, hits, hitp, kind, lag, rocket=None):
        """rows of frame t0's entry (cf.cfa[t0]) written: the grid of hits and its share, the settled rows' errors to the target point
        (target [k, 3]: the box's middle, or the pre-aim's point), the kind and the shot frame's lag; (ex_3.0_3) dw, tw his pay's
        weights on that weapon's damage and on damage taken, rocket: the points (dealt, own) [k, 61 x 35] uint8 and the distance to the
        enemy as it leaves [k] (apart: a readout's) of rocket rows; cfa_ok set"""
        C = self.cf
        k = len(seats)
        eye = np.asarray(eye, np.float32)
        to = np.asarray(target, np.float32) - eye
        ty = np.degrees(np.arctan2(to[:, 1], to[:, 0]))
        tp = np.degrees(-np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1])))
        err_t = (cy - ty[:, None] + 180.0) % 360.0 - 180.0
        err_p = cp - tp[:, None]
        out = C.cfa.setdefault(t0, dict(seats=np.zeros(0, np.int64), weapon=np.zeros(0, np.int64), hits=np.zeros((0, (NT * NP + 7) // 8), np.uint8),
                                        hitp=np.zeros((0, NT * NP), np.uint8),
                                        err_turn=np.zeros((0, NT), np.float16), err_pitch=np.zeros((0, NP), np.float16),
                                        kind=np.zeros(0, np.uint8), lag=np.zeros(0, np.uint8), dw=np.zeros(0, np.float32),
                                        tw=np.zeros(0, np.float32), dealt=np.zeros((0, NT * NP), np.uint8),
                                        own=np.zeros((0, NT * NP), np.uint8), apart=np.zeros(0, np.float32)))
        out["seats"] = np.concatenate([out["seats"], seats])
        out["weapon"] = np.concatenate([out["weapon"], weapon])
        out["hits"] = np.concatenate([out["hits"], np.packbits((hitp > 0).reshape(k, -1), axis=1)])
        out["hitp"] = np.concatenate([out["hitp"], np.rint(255.0 * np.clip(hitp, 0.0, 1.0)).astype(np.uint8).reshape(k, -1)])
        out["err_turn"] = np.concatenate([out["err_turn"], err_t.astype(np.float16)])
        out["err_pitch"] = np.concatenate([out["err_pitch"], err_p.astype(np.float16)])
        out["kind"] = np.concatenate([out["kind"], np.asarray(kind, np.uint8)])
        out["lag"] = np.concatenate([out["lag"], np.asarray(lag, np.uint8)])
        out["dw"] = np.concatenate([out["dw"], np.asarray(self.seat("DMG_W"), np.float32)[seats, np.asarray(weapon, np.int64)]])
        out["tw"] = np.concatenate([out["tw"], np.full(k, self.dmg_taken_w, np.float32)])
        if rocket is not None:
            out["dealt"], out["own"] = np.concatenate([out["dealt"], rocket[0]]), np.concatenate([out["own"], rocket[1]])
            out["apart"] = np.concatenate([out["apart"], rocket[2]])
        li = t0 % LABEL_RING
        if C.lab_t[li] == t0:
            C.cfa_ok[li][seats] = True

    def _cf_spread(self, eye, box, duck, weapon, cy, cp, gy, gp, lifted):
        """(3.0g G2) the share of a spread weapon's shot that hits the box, for every cell of rows' grids [k, A, B] (see the module's note):
        eye, box [k, 3] (the box's origin), duck [k], weapon [k], cy [k, A], cp [k, B] the settled views' turn rows and pitch rows, gy, gp
        [k, A, B] each cell's view (read where lifted: the cells one by one) -> [k, A, B] float64"""
        k, A, B = gy.shape
        out = np.zeros((k, A, B))
        top = np.where(duck, TOP_DUCK, TOP).astype(np.float64)
        lo = box.astype(np.float64) + MINS
        hi = box.astype(np.float64) + MAXS
        hi[:, 2] = box[:, 2] + top
        mid = (lo + hi) / 2.0
        to = mid - eye.astype(np.float64)
        dist = np.linalg.norm(to, axis=1) + 1e-6
        yaw_c = np.degrees(np.arctan2(to[:, 1], to[:, 0]))
        pit_c = np.degrees(-np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1])))
        clear_mid = self.w.lines(eye.astype(np.float32), mid.astype(np.float32), mask=self.sight) >= 0.999
        for r in range(k):
            w = int(weapon[r])
            if w == SG:                                      # (the game's own rule, axis by axis: _shot_pellets' arithmetic)
                center_dz, half_height = (-4.0, 20.0) if duck[r] else (4.0, 28.0)
                aim_point = np.asarray(box[r], np.float32) + np.array([0, 0, center_dz], np.float32)
                if self.w.trace(eye[r], aim_point, mask=self.sight)["fraction"] < 0.999:
                    continue
                e_r = np.asarray(eye[r], np.float32)
                yr_ = np.radians(np.asarray(cy[r]))
                pr_ = np.radians(np.asarray(cp[r]))
                dist_u, _, _ = sg_aim_errs(aim_point, e_r, yr_[0], pr_[0])
                hw, hh = sg_halves(dist_u, half_height)
                if not lifted[r]:
                    sy = [sg_axis_share(hw, sg_aim_errs(aim_point, e_r, y_, pr_[0])[1]) for y_ in yr_]
                    spp = [sg_axis_share(hh, sg_aim_errs(aim_point, e_r, yr_[0], p_)[2]) for p_ in pr_]
                    out[r] = np.array([[sg_pellets_of(a_, b_) for b_ in spp] for a_ in sy]) / float(SG_PELLETS)
                else:
                    gyr, gpr = np.radians(np.asarray(gy[r])), np.radians(np.asarray(gp[r]))
                    for i in range(A):
                        for j in range(B):
                            _, ey_, ep_ = sg_aim_errs(aim_point, e_r, gyr[i, j], gpr[i, j])
                            out[r, i, j] = sg_pellets_of(sg_axis_share(hw, ey_), sg_axis_share(hh, ep_)) / float(SG_PELLETS)
                continue
            if dist[r] > float(W_RANGE[w]):
                continue
            dc = to[r] / dist[r]                             # (the line to the middle and its side and up axes, as _shot_instant makes them)
            side = np.cross(dc, np.array([0.0, 0.0, 1.0]))
            side = side / (np.linalg.norm(side) + 1e-6)
            up = np.cross(dc, side)
            corners = np.array([[(hi if a_ else lo)[r, 0], (hi if b_ else lo)[r, 1], (hi if c_ else lo)[r, 2]]
                                for a_ in (0, 1) for b_ in (0, 1) for c_ in (0, 1)]) - eye[r]
            fwd = corners @ dc
            if (fwd <= 1.0).any():                           # (the eye inside or beside the box: every bullet meets it)
                out[r] = 1.0
                continue
            xs, ys = (corners @ side) / fwd, (corners @ up) / fwd
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

            def view_xy(yw, pt):                             # (a view's place on the plane across the middle's line: tangents)
                yr, pr = np.radians(yw), np.radians(pt)
                v = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1)
                f = v @ dc
                return (v @ side) / f, (v @ up) / f
            ts = math.tan(math.radians(MG_SPREAD))
            a = (np.arange(MG_K) + 0.5) * (2.0 * math.pi / MG_K)
            ca, sa = np.cos(a), np.sin(a)

            def share(lo_, hi_, c):                          # P(lo_ <= c x (2u - 1) <= hi_), u even, for each angle's c [K] and place [n]
                c = c[:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    l_, h_ = lo_[None, :] / c, hi_[None, :] / c
                l2, h2 = np.where(c >= 0, l_, h_), np.where(c >= 0, h_, l_)
                got = np.clip(np.minimum(h2, 1.0) - np.maximum(l2, -1.0), 0.0, None) / 2.0
                zero = np.abs(c) < 1e-12
                return np.where(zero, ((lo_[None, :] <= 0) & (hi_[None, :] >= 0)).astype(np.float64), got)
            if not lifted[r]:
                xa, _ = view_xy(cy[r], np.full(A, pit_c[r]))
                _, yb = view_xy(np.full(B, yaw_c[r]), cp[r])
                pa = share((x0 - xa) / ts, (x1 - xa) / ts, ca)    # [K, A]
                pb = share((y0 - yb) / ts, (y1 - yb) / ts, sa)    # [K, B]
                out[r] = pa.T @ pb / MG_K
            else:
                xg, yg = view_xy(gy[r].reshape(-1), gp[r].reshape(-1))
                pa = share((x0 - xg) / ts, (x1 - xg) / ts, ca)
                pb = share((y0 - yg) / ts, (y1 - yg) / ts, sa)
                out[r] = (pa * pb).mean(0).reshape(A, B)
        if k:                                                # (the line to the box: the share of the nine lines that are clear)
            sel = np.array([[a_, b_, c_] for a_ in (0, 1) for b_ in (0, 1) for c_ in (0, 1)], bool)
            pts = np.concatenate([np.where(sel[None], hi[:, None, :], lo[:, None, :]), (box + np.array([0, 0, 4.0]))[:, None, :]], 1)
            fr = self.w.lines(np.repeat(eye.astype(np.float32), 9, 0), pts.reshape(-1, 3).astype(np.float32), mask=self.sight).reshape(k, 9)
            cl = (fr >= 0.999).mean(1)
            mg = np.asarray(weapon) != SG
            out[mg] = out[mg] * cl[mg, None, None]
        return out

    def cf_aim_hits(self, entry, q, box, duck, sg_duck=None):
        """(3.0g G2: the label's own scoring, apart from its writing) rows q of an entry (seats, weapon, eye [k, 3], gy, gp [k, A, B]
        the cells' views, cy [k, A], cp [k, B] its turn and pitch rows, lifted [k]) against the enemy's box at `box` (his origin),
        crouched `duck` (the shotgun's by sg_duck) -> (hits [k, A, B] bool: a cell's line meets the box, clear; hitp [k, A, B] float64:
        the share that hits, the spread weapons' chance, the others' 0 or 1)"""
        eye = entry["eye"][q].astype(np.float32)
        weapon = entry["weapon"][q]
        k = len(q)
        gy, gp = entry["gy"][q].astype(np.float32), entry["gp"][q].astype(np.float32)   # (float32: a hit is a cell's line on a box)
        yr, pr = np.radians(gy), np.radians(gp)
        d = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1)        # [k, 61, 35, 3]
        reach = W_RANGE[weapon].astype(np.float64)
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
        hitp = hits.astype(np.float64)
        sp = np.nonzero(np.isin(weapon, SPREAD_W))[0]
        if len(sp):                                          # (3.0g G2) the spread weapons: the share of the spread that hits
            lifted = entry.get("lifted", np.zeros(len(entry["seats"]), bool))[q]
            sgd = np.asarray(duck if sg_duck is None else sg_duck, bool)
            dk = np.where(weapon == SG, sgd, np.asarray(duck, bool))
            hitp[sp] = self._cf_spread(eye[sp], box[sp], dk[sp], weapon[sp], entry["cy"][q][sp], entry["cp"][q][sp],
                                       gy[sp], gp[sp], lifted[sp])
        return hits, hitp
