"""his hand and eyes: the mouse, the pad, the sight error, the flinch, the perceived speed and range: methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_seats import SEAT_OWN  # noqa: E402  (the hand's, the keys' and 3.0d's names: their own table)


def weapon_after_key(in_hand, key_played, has, waiting):
    """the weapon in his hand after the weapon key as the fingers play it (key_played: 0 none, else the weapon + 1): a key of a weapon he
    does not own keeps his weapon (only weapons owned); a seat waiting to respawn keeps his weapon (RESPAWN_QL: his weapon key does
    nothing). in_hand [seats], has [seats, 9], waiting [seats] bool -> [seats] int64. One rule for the step (_step_keys_mouse_and_weapon)
    and for what the aim and the trigger read before it (game/keys_will_play.py, weapon=True)"""
    in_hand = np.asarray(in_hand)
    weapon_wanted = np.where(np.asarray(key_played) == 0, in_hand, np.asarray(key_played).astype(np.int64) - 1)
    weapon_wanted = np.where(np.asarray(has)[np.arange(len(in_hand)), weapon_wanted], weapon_wanted, in_hand)
    return np.where(waiting, in_hand, weapon_wanted)


def hand_band(S, who):
    """(HAND_BAND) players who, on the hand's state S (the game, or a HandState copy): their view's velocity (hb) one frame on toward the hand's (mv) through a first-order
    low-pass whose cutoff is HB_FC + HB_BETA x |hb| Hz (|hb| in degrees a frame), per axis. -> hb (all players).
    step() and the plugins' drive() call it after the flick cap, before the hand noise"""
    same_ = (S.hb * S.mv) >= 0.0
    codir_off = (1.0 - S.seat("HB_CODIR")).astype(np.float32)[:, None]    # (each seat's HB_CODIR; float32 as the one number was)
    eff_ = np.where(same_, np.abs(S.hb), codir_off * np.abs(S.hb))
    fc = HB_FC + HB_BETA * eff_
    k = (1.0 - np.exp(-2.0 * np.pi * fc * DT)).astype(np.float32)
    new = S.hb + k * (S.mv - S.hb)
    S.hb = np.where(np.asarray(who, bool)[:, None], new, S.hb).astype(np.float32)
    return S.hb


def pad_turn(S, turn, dpit, lift, zs, who):
    """the mouse pad (see PAD_DEG), on the hand's state S (the game, or a HandState copy): what is left of this frame's view movement. turn, dpit in degrees, lift =
    he asks to lift the mouse, zs = zoom scale (zoomed, the same hand movement turns the view less), who = the
    players it applies to"""
    if not S.pad_on:
        return turn, dpit
    half = S.seat("PAD_DEG") / 2.0                    # (each seat's pad, float64 as the one number was against the turn (float64);
    lift_at = (0.15 * half).astype(np.float32)           #  float32 against the pad's place (float32), as the one number took)
    air = (S.pad_lift > 0) & who
    S.pad_lift = np.where(air, S.pad_lift - 1, S.pad_lift)
    S.pad = np.where(air & (S.pad_lift == 0), 0.0, S.pad).astype(np.float32)    # set down in the middle
    hand = turn / zs                                     # how far the hand would move
    new = S.pad + np.where(air, 0.0, hand)
    over = (np.abs(new) > half) & who & ~air
    new = _clip(new, -half, half)
    moved = np.where(who & ~air, (new - S.pad) * zs, np.where(who, 0.0, turn))
    S.pad = np.where(who, new, S.pad).astype(np.float32)
    start = who & ~air & (over | (lift & (np.abs(S.pad) > lift_at)))
    S.pad_lift = np.where(start, PAD_LIFT, S.pad_lift)
    return moved.astype(np.float32), np.where(air, 0.0, dpit).astype(np.float32)


def hand_turn(S, turn_idx, pitch_idx, pad_held, waiting, noise=None):
    """The mouse and the hand, one frame, on the hand's state S (the game itself in the step; a HandState copy for what his view will
    turn, game/keys_will_play.py's way for the fingers): the turn and pitch bins drawn (turn_idx, pitch_idx [seats]) as the mouse's
    command, its smoothing, the flick cap, the hand's bandwidth (hand_band), the hand's noise, the mouse pad (pad_turn; pad_held: the
    lift key held), nothing for a body waiting to respawn (waiting). noise: a function of a shape giving the hand noise's normal numbers
    (the step's: its random stream); None: no noise (nothing drawn: the deterministic part of the turn). Changes on S: cmd, rev_wait,
    turn_dir, mv, hb, pad, pad_lift. -> (yaw_turn, pitch_turn [seats] degrees: what turns his view this frame, jerk [seats])"""
    mouse_cmd = _stack([TURN[turn_idx], PITCH[pitch_idx]], 1)
    mouse_cmd = mouse_cmd * np.where(S.zoom, ZOOM, 1.0).astype(np.float32)[:, None]      # zoomed: the same hand movement turns less
    if waiting.any():                                   # (RESPAWN_QL) ... nor his mouse
        mouse_cmd = np.where(waiting[:, None], 0.0, mouse_cmd).astype(mouse_cmd.dtype)
    jerk = np.abs(mouse_cmd - S.cmd).sum(1)
    jerk = np.where(waiting, 0.0, jerk).astype(jerk.dtype)   # (RESPAWN_QL: and costs nothing)
    S.cmd = mouse_cmd
    turn_sign = np.sign(mouse_cmd[:, 0])
    reverses = (turn_sign != 0) & (S.turn_dir != 0) & (turn_sign != S.turn_dir)
    S.rev_wait = np.where(reverses, S.t_rev, np.maximum(0.0, S.rev_wait - 1.0)).astype(np.float32)
    S.turn_dir = np.where(turn_sign != 0, turn_sign, S.turn_dir).astype(np.float32)
    # small corrections (up to one step of the turn, less when zoomed) follow faster
    smoothing = np.where(np.abs(mouse_cmd) <= np.where(S.zoom, ZOOM, 1.0)[:, None] + 1e-6, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)
    S.mv = smoothing * S.mv + (1.0 - smoothing) * mouse_cmd
    if S.human_aim:
        zoom_scale = np.where(S.zoom, ZOOM, 1.0).astype(np.float32)
        S.mv[:, 0] = _clip(S.mv[:, 0], -TURN_CAP * zoom_scale, TURN_CAP * zoom_scale)
        hand = np.where((S.script > 0)[:, None], S.mv, hand_band(S, S.script == 0))
        if noise is not None:
            # (each seat's; in the type the one number took against each operand: float64 against the view's movement (float64),
            # float32 against the zoom's scale (float32))
            motor_noise = S.seat("MOTOR_NOISE").astype(np.float64)[:, None]
            motor_base = S.seat("MOTOR_BASE").astype(np.float32)[:, None]
            jitter = noise(S.mv.shape).astype(np.float32) * (motor_noise * np.abs(hand) + motor_base * zoom_scale[:, None])
            jitter[S.script > 0] = 0.0
            yaw_turn, pitch_turn = hand[:, 0] + jitter[:, 0], hand[:, 1] + jitter[:, 1]
        else:
            yaw_turn, pitch_turn = hand[:, 0], hand[:, 1]
        yaw_turn, pitch_turn = pad_turn(S, yaw_turn, pitch_turn, pad_held, zoom_scale, S.script == 0)
    else:
        yaw_turn, pitch_turn = S.mv[:, 0], S.mv[:, 1]
    if waiting.any():                                   # (RESPAWN_QL) his view stays where it was
        yaw_turn = np.where(waiting, 0.0, yaw_turn).astype(np.float32)
        pitch_turn = np.where(waiting, 0.0, pitch_turn).astype(np.float32)
    return yaw_turn, pitch_turn, jerk


def pitch_after(pitch, seen_t, level, pitch_turn):
    """his view's pitch at the frame's end: it eases back toward level unless an enemy was in sight (no pull against vertical aim),
    then the frame's pitch turn, clipped. One rule for the step (_step_move) and for what the trigger reads (shot_view_change)"""
    level_pull = np.where(seen_t > 0.5, level, 1.0)
    return _clip(pitch * level_pull + pitch_turn, -89, 89)


class HandState:
    """(3.0e, card 18) a copy of the hand's state as hand_turn reads it before the frame, for what his view will turn this frame (the
    trigger's facts after the turn: game/weapon_rows.py after_turn) without changing the game. From the game itself, or from the trainer's
    copy of the workers' (NAMES, the per-seat settings as seat_<name>, and the game's one values as arrays a seat: teacher/train/worker30.py
    fingers_of)"""
    NAMES = ("zoom", "cmd", "turn_dir", "rev_wait", "mv", "script", "hb", "pad", "pad_lift", "pitch", "seen_t", "rsp_wait")
    SEAT = ("HB_CODIR", "MOTOR_NOISE", "MOTOR_BASE", "PAD_DEG")
    ONE = ("human_aim", "pad_on", "t_rev", "level", "first_share")    # (one value for the game: a seat's array when shipped)

    def __init__(self, src):
        game = callable(getattr(src, "seat", None))
        for nm in self.NAMES:
            setattr(self, nm, np.array(getattr(src, nm), copy=True))
        n = len(self.script)
        self._seat = {nm: np.array((src.seat(nm) if game else getattr(src, "seat_" + nm))[:n], copy=True) for nm in self.SEAT}
        one = hand_ones(src) if game else {nm: np.asarray(getattr(src, nm)).ravel()[0] for nm in self.ONE}
        self.human_aim, self.pad_on = bool(one["human_aim"]), bool(one["pad_on"])
        self.t_rev, self.level, self.first_share = float(one["t_rev"]), float(one["level"]), float(one["first_share"])

    def seat(self, name):
        return self._seat[name]


def hand_ones(game):
    """the game's one values HandState reads: whether the hand's limits apply, whether the pad is on, the reversal's wait, the pull toward
    level, the share of the frame its first substep runs (an instant shot, a rocket, a plasma ball and a grenade leave with the view's yaw
    at that substep: game_weapons._step_shots, game_step._step_move)"""
    return dict(human_aim=bool(game.human_aim), pad_on=bool(game.pad_on), t_rev=float(game.t_rev), level=float(game.level),
                first_share=float(game.substeps[0]) / 25.0)


def hand_shipped(game):
    """the hand's state as the workers ship it (teacher/train/worker30.py fingers_of): {name: array a seat}"""
    n = len(game.script)
    out = {nm: np.array(getattr(game, nm), copy=True) for nm in HandState.NAMES}
    out.update({"seat_" + nm: np.array(game.seat(nm)[:n], copy=True) for nm in HandState.SEAT})
    out.update({nm: np.full(n, v) for nm, v in hand_ones(game).items()})
    return out


def shot_view_change(S, turn_idx, pitch_idx, pad_held):
    """(3.0e, card 18) how far his view will have moved when a shot fired this frame leaves, as his hand makes it without its noise:
    hand_turn on a copy S (HandState; not changed), the yaw at the frame's first substep (the share first_share of the frame's yaw turn:
    _step_move's yaw_sub1, the view _step_shots aims every shot that leaves this frame with), the pitch at the frame's end (pitch_after:
    _step_shots' pitch). -> (left-right, up-down) degrees [seats] (Quake's signs: yaw + left, pitch + down)"""
    import copy
    T = copy.deepcopy(S)
    yaw_turn, pitch_turn, _ = hand_turn(T, np.asarray(turn_idx, np.int64), np.asarray(pitch_idx, np.int64), np.asarray(pad_held, bool),
                                        np.asarray(T.rsp_wait) > 0, noise=None)
    dyaw = np.asarray(yaw_turn, np.float64) * T.first_share
    dpitch = np.asarray(pitch_after(T.pitch, T.seen_t, T.level, pitch_turn), np.float64) - np.asarray(T.pitch, np.float64)
    return dyaw, dpitch


def _drift(kept, scale, draw, skip):
    """a drifting error's next value: (kept + scale x draw()) as float32, kept a float32 array [n], scale a number, draw() the site's
    bell-curve numbers (float64 [n]). (W-243) At scale 0 the draw is not made (skip(): the site's counts raised as the draw would,
    game_dice dice_skip): kept + 0 x d is kept to the bit, as float32, for every finite d (a draw is finite: dice.normal_np), but where
    kept holds -0.0 (-0 + 0 x d is -0 or +0 by d's sign): there it is drawn"""
    if scale == 0.0 and not (np.signbit(kept) & (kept == 0)).any():
        skip()
        return kept.astype(np.float32)
    return (kept + scale * draw()).astype(np.float32)


class GameHandPart:
    """his hand and eyes: the mouse, the pad, the sight error, the flinch, the perceived speed and range"""

    def _hand_band(self, who):
        """(HAND_BAND) players who: their view's velocity (hb) one frame on toward the hand's (mv): hand_band on the game itself. -> hb.
        step() and the plugins' drive() call it after the flick cap, before the hand noise"""
        return hand_band(self, who)

    def _evd(self, key, x):
        """(EVT_DELAY) x (one row a player) as it was his reaction delay ago (the pick observe() set: _sight_delay_rows into a
        history of _delay_history_frames frames, the oldest standing for the frames before it). Called once a frame per key, by observe()"""
        H_ = self.evd_hist.setdefault(key, [])
        H_.append(np.array(x, copy=True))
        K_ = self._delay_history_frames
        while len(H_) > K_:
            H_.pop(0)
        while len(H_) < K_:
            H_.insert(0, H_[0])
        x_ = np.asarray(x)
        R_ = self._sight_delay_rows
        if len(R_) == len(x_) and all(h_.dtype == x_.dtype and h_.shape == x_.shape for h_ in H_):
            out = np.empty(x_.shape, x_.dtype)               # (W-243: each row read from its frame of the line, as the stacked line's pick
            for i_, r_ in enumerate(R_.tolist()):            # gives it: the same values in the same dtype, without the stack)
                out[i_] = H_[r_][i_]
            return out
        return np.stack(H_, 0)[R_, np.arange(len(x_))].astype(x_.dtype)

    def pad_turn(self, turn, dpit, lift, zs, who):
        """the mouse pad (see PAD_DEG): pad_turn on the game itself"""
        return pad_turn(self, turn, dpit, lift, zs, who)

    def _eye(self, s):
        e = s[:, :3].copy()
        e[:, 2] += np.where(self.duck[:len(e)], VIEW_H_DUCK, VIEW_H)
        return e

    def fov(self):
        """half-width and half-height of each player's view (radians) and the cosine of his sight cone"""
        z = np.where(self.zoom, ZOOM, 1.0)
        return FOV_H * z, FOV_V * z, np.cos(np.radians(55.0) * z)

    def _vel_percept(self, v):
        """(VEL_FIX) the enemy's velocity as he reads it: times a drifting scale error (VEL_WEBER, VEL_TAU). Keeps the error (vf_w);
        called once a frame by observe()"""
        n = len(v)
        if getattr(self, "vf_w", None) is None or len(self.vf_w) != n:
            self.vf_w = np.zeros(n, np.float32)
        rho = math.exp(-DT / max(VEL_TAU, 1e-3))
        self.vf_w = _drift(rho * self.vf_w, math.sqrt(1.0 - rho * rho) * VEL_WEBER, lambda: self.dice_n("speed error", np.arange(n)),
                           lambda: self.dice_skip("speed error", np.arange(n)))
        v = np.asarray(v, np.float32) * (1.0 + self.vf_w)[:, None]
        return v.astype(np.float32)

    def _sa(self, name):
        """(SEAT_AIM, branch aim2) a check that seats two aim models: env.seat_aim = {name: one value a seat} for the names of
        SEAT_AIM; a name it does not hold, or seat_aim None (the default): the module's value (PERCEPT_SIGMA: the
        simulator's own percept_sigma), so nothing changes. To seat the old model beside AIM2 the module runs with AIM2,
        AIM2_SPLIT and AIM2_FOCUS on and the old seats get AIM2_W 0, AIM2_SPLIT_W 0, AIM2_FOCUS_GAIN 2, AIM2_FOCUS_SIG 1,
        AIM2_FLINCH 0 (the blend's start: the old model exactly, section 7 of docs/v0.5.2/AIM_MODEL.md)"""
        if name in SEAT_OWN:
            return self.seat(name)
        sa = getattr(self, "seat_aim", None)
        if sa is not None and name in sa:
            return np.asarray(sa[name], np.float64)[:self.n]
        return self.percept_sigma if name == "PERCEPT_SIGMA" else globals()[name]

    def _aim2_note(self, eye, n):
        """(AIM2) keeps a frame of his view (yaw, elevation) and of the true bearing to the enemy's acquired place (self.known,
        as opp_hist keeps it), with the acquired flag: the slip and the eccentricity are read from it at his read delay.
        observe() calls it every frame (the plugins too, through observe()); aim2_clear() empties it"""
        if getattr(self, "a2_hist", None) is None:
            self.a2_hist = []
        tb_ = self.known[:n] + np.array([0, 0, 4.0], np.float32) - eye
        by_ = np.degrees(np.arctan2(tb_[:, 1], tb_[:, 0]))
        bp_ = np.degrees(np.arctan2(tb_[:, 2], np.hypot(tb_[:, 0], tb_[:, 1]) + 1e-6))
        row_ = [np.asarray(self.yaw[:n], np.float64), -np.asarray(self.pitch[:n], np.float64), by_, bp_,
                np.asarray(self.acquired[:n], np.float64)]
        acq_ = np.asarray(self.acquired[:n], bool)
        if getattr(self, "a3_e", None) is None or len(self.a3_e) != n:
            self.a3_e = np.zeros((n, 2), np.float64)     # the eye's rate after the target's bearing, degrees a frame (yaw on the screen, up)
            self.a3_b = np.zeros((n, 2), np.float64)     # the bearing a frame ago
            self.a3_ok = np.zeros(n, bool)               # ... of an acquired enemy
            self.a3_run = np.zeros(n, np.float64)        # frames he has been acquired
        br_ = np.stack([((by_ - self.a3_b[:, 0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(bp_)), bp_ - self.a3_b[:, 1]], 1)
        two_ = acq_ & self.a3_ok
        br_ = np.where(two_[:, None], br_, 0.0)
        k_ = 1.0 - np.exp(-DT / np.asarray(self._sa("AIM3_PURSUIT_TAU"), np.float64))
        e_ = np.where(two_[:, None], self.a3_e + (k_[:, None] if np.ndim(k_) else k_) * (br_ - self.a3_e), 0.0)
        g_ = np.asarray(self._sa("AIM3_PURSUIT_GAIN"), np.float64)
        sl_ = br_ - (g_[:, None] if np.ndim(g_) else g_) * e_
        self.a3_run = np.where(acq_, self.a3_run + 1.0, 0.0)
        self.a3_e, self.a3_b, self.a3_ok = e_, np.stack([by_, bp_], 1), acq_
        row_ += [np.where(two_, np.hypot(sl_[:, 0], sl_[:, 1]) / DT, 0.0),
                 np.exp(-np.maximum(self.a3_run - 1.0, 0.0) * DT / np.asarray(self._sa("AIM3_FIX_TAU"), np.float64))]
        self.a2_hist.append(_stack(row_, 1))
        keep = max(self.react_frames + FOCUS_LOSS, self.vel_frames) + 3
        while len(self.a2_hist) > keep:
            self.a2_hist.pop(0)

    def aim2_clear(self):
        """(AIM2) no slip until two new frames: where a plugin clears opp_hist"""
        self.a2_hist = []
        self.a2_last = None
        if getattr(self, "a3_ok", None) is not None:         # (AIM3) the eye starts again
            self.a3_ok[:] = False
            self.a3_run[:] = 0.0
            self.a3_e[:] = 0.0

    def _aim2_err(self, n, pick, rf_):
        """(AIM2) the slip and eccentricity terms of the sight error (degrees, a player), as of his read delay: pick (the
        index into opp_hist each player reads, with focus) or rf_ (his delay in frames: one number or one a seat). Keeps
        a2_last = (slip deg/s, ecc deg, error) for the measurements"""
        H = self.a2_hist
        L = len(H)
        Lo = len(self.opp_hist)
        if pick is not None:
            back = (Lo - 1) - np.asarray(pick, np.int64)
        else:
            back = np.broadcast_to(np.asarray(rf_, np.int64), (n,)).copy()
        back = np.minimum(back, Lo - 1)
        i1 = (L - 1) - back
        i0 = i1 - 1
        ok = i0 >= 0
        h1 = _hist_pick(H, None, np.maximum(i1, 0))         # (_stack(H): L, n, 5, read at these rows)
        h0 = _hist_pick(H, None, np.maximum(i0, 0))
        w = lambda x: (x + 180.0) % 360.0 - 180.0
        sy = w(h1[:, 2] - h0[:, 2]) - w(h1[:, 0] - h0[:, 0])     # the target's turn across his view, a frame
        sp = (h1[:, 3] - h0[:, 3]) - (h1[:, 1] - h0[:, 1])
        both = ok & (h1[:, 4] > 0) & (h0[:, 4] > 0)
        slip = np.where(both, np.hypot(sy * np.cos(np.radians(h1[:, 3])), sp) / DT, 0.0)
        y1, e1, by, bp = (np.radians(h1[:, j]) for j in range(4))
        cosang = np.cos(e1) * np.cos(bp) * np.cos(by - y1) + np.sin(e1) * np.sin(bp)
        ecc = np.where((i1 >= 0) & (h1[:, 4] > 0), np.degrees(np.arccos(_clip(cosang, -1.0, 1.0))), 0.0)
        g_ = self._sa
        err = (np.minimum(g_("AIM2_C_SLIP") * np.maximum(0.0, slip - g_("AIM2_S0")), g_("AIM2_CAP_SLIP"))
               + np.minimum(g_("AIM2_C_ECC") * np.maximum(0.0, ecc - g_("AIM2_E0")), g_("AIM2_CAP_ECC")))
        if np.shape(H[-1])[-1] >= 7:                         # (AIM3) the same two terms against the eye, blended by AIM3_W (_stack(H).shape[2])
            slip3 = np.where((i1 >= 0) & (h1[:, 4] > 0), h1[:, 5], 0.0)
            ecc3 = ecc * h1[:, 6]
            err3 = (np.minimum(g_("AIM2_C_SLIP") * np.maximum(0.0, slip3 - g_("AIM2_S0")), g_("AIM2_CAP_SLIP"))
                    + np.minimum(g_("AIM2_C_ECC") * np.maximum(0.0, ecc3 - g_("AIM2_E0")), g_("AIM2_CAP_ECC")))
            w3_ = g_("AIM3_W")
            err = (1.0 - w3_) * err + w3_ * err3
            self.a3_last = (slip3.astype(np.float32), ecc3.astype(np.float32), (err * (self.script[:n] == 0)).astype(np.float32))
        err = err * (self.script[:n] == 0)
        self.a2_last = (slip.astype(np.float32), ecc.astype(np.float32), err.astype(np.float32))
        return err.astype(np.float32)

    def _range_percept(self, known, eye, visible):
        """(RANGE_FIX) the place of an enemy in view moved along the line from his eyes by a drifting share of the distance
        (RANGE_WEBER, RANGE_TAU; at most half). Keeps the error (rf_e); called once a frame by observe()"""
        n = len(known)
        if getattr(self, "rf_e", None) is None or len(self.rf_e) != n:
            self.rf_e = np.zeros(n, np.float32)
        rho = math.exp(-DT / max(RANGE_TAU, 1e-3))
        self.rf_e = _drift(rho * self.rf_e, math.sqrt(1.0 - rho * rho) * RANGE_WEBER, lambda: self.dice_n("range error", np.arange(n)),
                           lambda: self.dice_skip("range error", np.arange(n)))
        g_ = (np.asarray(visible, bool)[:n] & (self.script[:n] == 0)).astype(np.float32) * _clip(self.rf_e, -0.5, 0.5)
        self._rf_g = g_                                      # (AIM2_SPLIT: the same share for the world's place)
        return (known + (known - eye) * g_[:, None]).astype(np.float32)

    @staticmethod
    def _aim_at(e, p, yaw, pit):
        """degrees from his crosshair (yaw, pit in radians) to the points p seen from the eyes e: (yaw, pitch; + = left, down)"""
        to = p - e
        hd = np.hypot(to[..., 0], to[..., 1]) + 1e-6
        ey = np.degrees((np.arctan2(to[..., 1], to[..., 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        ep = np.degrees(-np.arctan2(to[..., 2], hd) - pit)
        return ey, ep

    def _hand_step(self, done, died):
        """the weapon in his hand with nobody in view: what is kept for it and its counters, every frame. self.hand_lab, the
        target of his next reading of the weapon key, is set to zeros here every frame (no label: nothing fills it). Called at
        the end of step(), after the senses. Draws no random number and changes nothing the game reads."""
        n_seats = self.n
        seats = np.arange(n_seats)
        body, weapon_in_hand = self.state, self.weapon
        new_round, died = np.asarray(done, bool), np.asarray(died, bool)
        sees_members = getattr(self, "vis2", None)          # in view: any other member of his group
        in_view = np.asarray(self.visible, bool) if sees_members is None else sees_members.any(1)
        frames_out_before = np.where(new_round, 0, self.hand_fr)
        came_into_view = in_view & (frames_out_before >= HAND_OUT_F)    # an enemy comes into view after 1 s or more out of it
        frames_out = np.where(in_view, 0, np.minimum(frames_out_before + 1, 1 << 30))
        seen_this_round = (self.hand_ever & ~new_round) | in_view
        # a hold, as tools/pro_yardsticks.py's: within HAND_HOLD_R of where the stretch began, nobody in view, a big weapon in hand
        can_hold = (self.hp > 0) & ~in_view & ((weapon_in_hand == RL) | (weapon_in_hand == RG) | (weapon_in_hand == LG))
        stretch_restarts = ~can_hold | new_round | died | (_norm(body[:, :3] - self.hand_p0, axis=1) > HAND_HOLD_R)
        self.hand_p0 = np.where(stretch_restarts[:, None], body[:, :3], self.hand_p0).astype(np.float32)
        self.hand_a0 = np.where(stretch_restarts, can_hold, self.hand_a0)
        hold_frames = np.where(stretch_restarts, 0, self.hand_hf + 1)
        holding = can_hold & (hold_frames >= HAND_HOLD_F)
        stance = np.where(holding, 1, np.where(np.hypot(body[:, 3], body[:, 4]) >= HAND_TRAVEL, 0, 2))
        band = np.where(~seen_this_round, 3, np.where(frames_out < HAND_BAND_F[0], 0, np.where(frames_out < HAND_BAND_F[1], 1, 2)))
        group = seats // (self._others_arr().shape[1] + 1)
        # a network's seat, alive, in a game
        in_game = (self.script == 0) & (self.hp > 0) & (self.kind[group] == NORMAL) & (self.mode[group] < 0) & (self.run_k < 0) & ~self.jrun
        quiet = in_game & ~in_view & (frames_out >= HAND_OUT_F)
        counted = self._counted(seats)
        stats = self.stats
        quiet_counted = quiet & counted
        # qhand: a frame waits HAND_HOLD_F frames before it is counted; a stretch that becomes a hold meanwhile was one from its first frame
        oldest_slot = self.hand_bp
        oldest_entries = self.hand_buf[oldest_slot]
        stats["qhand"] += np.bincount(oldest_entries[oldest_entries >= 0], minlength=3 * 4 * NW).reshape(3, 4, NW)
        self.hand_buf[oldest_slot] = np.where(quiet_counted, (stance * 4 + band) * NW + weapon_in_hand, -1)
        self.hand_bp = oldest_slot = (oldest_slot + 1) % (HAND_HOLD_F + 1)    # (now the oldest frame kept: HAND_HOLD_F frames ago)
        holds_known = np.nonzero(can_hold & (hold_frames == HAND_HOLD_F))[0]   # a hold is known now
        if len(holds_known):
            kept_entries = self.hand_buf[:, holds_known]
            # the same band and weapon, the state "holding"; the stretch's first frame only if he could hold on it
            as_held = np.where(kept_entries >= 0, kept_entries % (4 * NW) + 4 * NW, kept_entries)
            as_held[oldest_slot] = np.where(self.hand_a0[holds_known], as_held[oldest_slot], kept_entries[oldest_slot])
            self.hand_buf[:, holds_known] = as_held
        stats["qhand_meet"] += np.bincount(weapon_in_hand[came_into_view & in_game & counted], minlength=NW)
        stats["qhand_sw"] += np.array(
            [
                int((quiet_counted & (weapon_in_hand != self.hand_wp) & (self.hand_wp >= 0) & ~died & ~new_round).sum()),
                int(quiet_counted.sum()),
            ],
            np.float64,
        )
        label = np.zeros((n_seats, 1 + NW), np.float32)
        if self.hand_tab is not None:
            row = holding.astype(np.int64)                   # the lesson's row: a hold's, else the travelling row
            # the pros' shares of what he owns
            pro_shares = np.where(self.has & (self.ammo > 0), self.hand_tab[row, band], 0.0).astype(np.float64)
            eligible = quiet & seen_this_round & ((pro_shares > 0).sum(1) >= 2)
            pro_shares = pro_shares / np.maximum(pro_shares.sum(1), 1e-12)[:, None]
            eligible_counted = np.nonzero(eligible & counted)[0]
            if len(eligible_counted):
                stats["qhand_on"] += np.bincount(
                    (row[eligible_counted] * 4 + band[eligible_counted]) * NW + weapon_in_hand[eligible_counted], minlength=2 * 4 * NW
                ).reshape(2, 4, NW)
                np.add.at(stats["qhand_pro"], (row[eligible_counted], band[eligible_counted]), pro_shares[eligible_counted])
        self.hand_lab = label
        self.hand_fr, self.hand_ever, self.hand_hf, self.hand_wp = frames_out, seen_this_round, hold_frames, weapon_in_hand.copy()
        self.hand_state, self.hand_band, self.hand_quiet = stance, band, quiet

    def _setup_hand_and_hops(self, su):
        """The weapon in his hand with nobody in view (the pros' table and its state), the hop pay's state, the jump-every
        counters.
        Reads from the set-up's record: bsp, seats, seed
        Sets on the game: hand_a0, hand_band, hand_bp, hand_buf, hand_ever, hand_fr, hand_hf, hand_lab, hand_p0, hand_quiet, hand_state,
            hand_tab, hand_wp, hc_best, hc_gnd, hc_len, hc_sp, hop_best, hop_gnd, hop_k, hop_sp, hop_sum, key_jump, stats"""
        # the weapon in his hand with nobody in view: the pros' table for this map, what is kept a player, the counters
        self.hand_tab = None                                # [state, band, weapon] the pros' shares (None: no sim/pro_hand.json)
        table_path = os.path.join(_paths.SIM, "pro_hand.json")
        if os.path.exists(table_path):
            with open(table_path, encoding="utf-8") as table_file:
                table = json.load(table_file)
            map_table = table["maps"].get(os.path.splitext(os.path.basename(su.bsp))[0].lower()) or table["maps"]["all"]
            self.hand_tab = np.zeros((2, 4, NW), np.float32)
            self.hand_tab[:, :, [WEAPONS.index(w_) for w_ in table["weapons"]]] = np.array(map_table["share"], np.float32)
        self.hand_fr = np.zeros(su.seats, np.int64)                 # frames since an enemy was last in his view (in a new round: since it began)
        self.hand_ever = np.zeros(su.seats, bool)                   # an enemy has been in his view in this round
        self.hand_p0 = np.zeros((su.seats, 3), np.float32)          # where his standing stretch began, and its frames (a hold from HAND_HOLD_F on)
        self.hand_hf = np.zeros(su.seats, np.int64)
        self.hand_a0 = np.zeros(su.seats, bool)                     # ... he could hold on the stretch's first frame (it is the hold's first then)
        self.hand_buf = np.full((HAND_HOLD_F + 1, su.seats), -1, np.int64)   # the last frames' places in qhand, until it is known whether they
        self.hand_bp = 0                                            # were in a hold (-1: a frame that is not counted); where the oldest is
        self.hand_wp = np.full(su.seats, -1, np.int64)              # the weapon in his hand a frame ago
        self.hand_state = np.full(su.seats, 2, np.int64)            # this frame: 0 travelling, 1 holding, 2 neither; the band; nobody in view
        self.hand_band = np.full(su.seats, 3, np.int64)             # for 1 s or more in a game on a network's seat (for the checks)
        self.hand_quiet = np.zeros(su.seats, bool)
        self.hand_lab = np.zeros((su.seats, 1 + NW), np.float32)    # the target of his next reading of the weapon key (zeros: no label)
        self.stats["qhand"], self.stats["qhand_meet"], self.stats["qhand_sw"] = np.zeros((3, 4, NW)), np.zeros(NW), np.zeros(2)
        self.stats["qhand_on"], self.stats["qhand_pro"] = np.zeros((2, 4, NW)), np.zeros((2, 4, NW))
        # the hop pay: what it paid, take-offs that paid, his take-offs with nobody in view, chains begun
        self.stats["hop_pay"], self.stats["hop_n"], self.stats["hop_takeoffs"], self.stats["hop_chains"] = 0.0, 0, 0, 0
        self.hop_best = np.zeros(su.seats, np.float32)             # ... the best take-off speed of his chain of hops (0: no take-off yet)
        self.hop_sum = np.zeros(su.seats, np.float32)              # ... what the chain has paid him
        self.hop_gnd = np.zeros(su.seats, np.int64)                # ... his frames on the ground since he landed
        self.hop_k = np.zeros(su.seats, np.int64)                  # ... the chain's take-offs so far that could be paid
        self.hop_sp = np.zeros(su.seats, np.float32)               # ... his speed over the ground a frame ago
        self.hc_len = np.zeros(su.seats, np.int64)                 # (the chain of hops) the hops of his chain so far (0: none)
        self.hc_best = np.zeros(su.seats, np.float32)              # ... its best take-off speed over the ground
        self.hc_gnd = np.zeros(su.seats, np.int64)                 # ... his frames on the ground since he landed
        self.hc_sp = np.zeros(su.seats, np.float32)                # ... his speed over the ground a frame ago
        self.key_jump = np.zeros(su.seats, bool)                   # (JUMP_EVERY) this frame his jump was read between the hand's readings
        self.stats["jump_every"] = np.zeros(len(JE_COLS))

    def _step_keys_mouse_and_weapon(self, rec):
        """The hand: the movement keys (walk, crouch) and fire, nothing pressed for a body waiting to respawn; the mouse's turn
        with its smoothing, the hand's limits and noise; the weapon key (a change waits for the reload).
        Reads from the step's record: act, n_seats, seat_ids
        Hands on: duck_at_start, duck_before, fire, jerk, moves, pitch_turn, state_before, switched, waiting, walk, yaw_turn
        Changes on the game: cmd, cool, duck, mv, rev_wait, script, stats, turn_dir, weapon"""
        rec.walk = (rec.act[:, 7] == 1) & (not self.no_walk)
        key_value = np.where(rec.walk, WALK, 127).astype(np.int32)   # walking: slower and silent
        forward_key = (rec.act[:, 0].astype(np.int32) - 1) * key_value
        side_key = (rec.act[:, 1].astype(np.int32) - 1) * key_value
        vertical_key = np.where(rec.act[:, 2] == 1, 127, np.where(rec.act[:, 2] == 2, -127, 0)).astype(np.int32)   # jump / crouch
        rec.duck_at_start = self.duck.copy()                # the crouch each had at the frame's start (for instant shots)
        rec.duck_before = self.duck.copy()                  # the same, a copy of its own (for standing up)
        self.duck = (rec.act[:, 2] == 2) & (self.hp > 0)
        rec.fire = rec.act[:, 5] == 1
        rec.waiting = (self.rsp_wait > 0)                   # (RESPAWN_QL) waiting to respawn: nothing he presses has an effect
        if rec.waiting.any():
            forward_key, side_key, vertical_key, rec.fire = (
                np.where(rec.waiting, 0, forward_key),
                np.where(rec.waiting, 0, side_key),
                np.where(rec.waiting, 0, vertical_key),
                rec.fire & ~rec.waiting,
            )
            self.stats["rsp_wait_frames"] += int(rec.waiting.sum())
        rec.state_before = self.state.copy()
        # mouse: the chosen turn speed is followed with a little inertia; jerky commands cost a little (hand_turn: one code path with
        # what the trigger reads of the turn to come, shot_view_change)
        pad_held = (rec.act[:, 9] == 1) if rec.act.shape[1] > 9 else np.zeros(rec.n_seats, bool)
        rec.yaw_turn, rec.pitch_turn, rec.jerk = hand_turn(self, rec.act[:, 3], rec.act[:, 4], pad_held, rec.waiting,
                                                           noise=lambda shape: self._cf_keep("hand_noise", self.dice_n("hand noise", np.arange(shape[0]), shape[1])))   # (kept for the aim label)
        self.view_turn = _stack([rec.yaw_turn, rec.pitch_turn], 1).astype(np.float32)    # (3.0e, card 14) what turned his view: an input
        # weapon switch (only to weapons owned)
        weapon_wanted = weapon_after_key(self.weapon, rec.act[:, 6], self.has[rec.seat_ids], rec.waiting)
        rec.switched = weapon_wanted != self.weapon
        self.weapon = weapon_wanted
        # as in the game: a weapon change only starts once the reload from the last shot is over
        self.cool = np.where(rec.switched, np.maximum(self.cool, self.fire_cd + SWITCH), self.cool)
        rec.moves = _stack([forward_key, side_key, vertical_key], 1).astype(np.int8)
