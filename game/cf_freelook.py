"""(3.0f, S2; card 2d, second review G-04; docs/runs/3.0f/BUILD.md ANSWERS 6) Freelook: on a frame without the enemy in a clear line, where he
next comes into one. Methods of the game (DuelEnv), part of GameCounterfactualsPart.

A frame t is due when he and the enemy are alive and the line from his eye to the enemy's middle (at the frame's end) is not clear. Its
label exists when, within FREELOOK frames (2.0 s), a frame t* comes with that line clear, in any direction (not his view's cone), with no
death of either and no round's end on the frames between (t* included: his and the enemy's deaths cut it). The target: the direction
from his eye at t* to the enemy's middle at t* (world yaw and pitch). His turn and pitch bins at t are scored as the aim's are (cf_aim:
the hand's copy, the step on frame t with the noise he drew, nothing on the two after): each bin's settled shot view less the target,
degrees (cfl_err_turn [k, 61], cfl_err_pitch [k, 35], float16; the pair's error is their length). The frame's weight exp(-(t* - t) /
0.5 s) (cfl_w); cfl_turn false when on frame t he is in the air and faster than 330 units a second over the ground (the turn is then
not judged: strafe jumping holds his yaw; the pitch is). Kept: cf.cfl[t] (the seats, the two error arrays, the weight, cfl_turn, the
target against his view at the frame's start, left-right and up-down degrees); cfl_due, cfl_ok [frame, seat]."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from cf_common import SHOT_RING, LABEL_RING  # noqa: E402
from cf_aim import NT, NP, T0, P0, tile_hand, cat_hands, run_hand  # noqa: E402

FREELOOK = 80                                                # 2.0 s: the window for the next clear line
FREELOOK_TAU = 0.5                                           # the weight's time constant, seconds
AIR_FAST = 330.0                                             # in the air and faster than this over the ground: the turn not judged


class GameCFFreelookPart:
    """2d (see the module's note)"""

    def _cf_freelook_end(self, rec):
        C, n, t = self.cf, self.n, self.cf.t
        r, li = t % SHOT_RING, t % LABEL_RING
        if not hasattr(C, "fl_last"):
            C.fl_last = np.full(n, -1 << 40, np.int64)       # the last frame each seat had a clear line, or a cut (a death, a round's end)
            C.fl_air = np.zeros((SHOT_RING, n), bool)
            C.fl_hand = {}
            C.fl_todo = []
            C.cfl = {}
            C.cfl_due = np.zeros((LABEL_RING, n), bool)
            C.cfl_ok = np.zeros((LABEL_RING, n), bool)
        clear, eye_end, mid = self._cf_los
        alive = C.alive0[r] & C.en_alive0[r] & C.on[r]
        cut = C.me_died[r] | C.en_died[r] | C.done[r] | ~alive
        los = clear & alive & ~cut
        C.cfl_due[li] = alive & ~cut & ~clear
        C.cfl_ok[li] = False
        C.cfl.pop(t - LABEL_RING, None)
        before = np.asarray(rec.state_before)[:n]
        C.fl_air[r] = (before[:, 6] < 0.5) & (np.hypot(before[:, 3], before[:, 4]) > AIR_FAST)
        C.fl_hand[t] = self._cf_s0["hand"]
        C.fl_hand.pop(t - FREELOOK - 4, None)
        seats = np.nonzero(los)[0]
        if len(seats):                                      # the frames since his last clear line (within the window) get this target
            to = mid[seats].astype(np.float64) - eye_end[seats].astype(np.float64)
            ty = np.degrees(np.arctan2(to[:, 1], to[:, 0]))
            tp = np.degrees(-np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1])))
            first = np.maximum(C.fl_last[seats] + 1, t - FREELOOK)
            for j, s in enumerate(seats):
                for t0 in range(int(first[j]), t):
                    if C.cfl_due[t0 % LABEL_RING][s] and C.lab_t[t0 % LABEL_RING] == t0:
                        C.fl_todo.append((t0, int(s), t, float(ty[j]), float(tp[j])))
        C.fl_last = np.where(los | cut, t, C.fl_last)
        ready = [x for x in C.fl_todo if x[0] + 2 <= t]
        C.fl_todo = [x for x in C.fl_todo if x[0] + 2 > t]
        by_t = {}
        for x in ready:
            by_t.setdefault(x[0], []).append(x)
        if by_t:
            self._cf_freelook_settle(by_t)

    def _cf_freelook_settle(self, by_t):
        """the ready freelook frames of every frame t0 (by_t: t0 -> entries), their hand copies run together"""
        C = self.cf
        parts = []
        for t0, xs in by_t.items():
            if t0 not in C.fl_hand or any((t0 + k) not in C.view for k in range(3)):
                continue
            seats = np.array([x[1] for x in xs], np.int64)
            tstar = np.array([x[2] for x in xs], np.int64)
            ty, tp = np.array([x[3] for x in xs]), np.array([x[4] for x in xs])
            keep = ~self._cf_aim_gone(t0, seats)             # (a death or the round's end before the shot view, a teleporter)
            if keep.any():
                parts.append((t0, seats[keep], tstar[keep], ty[keep], tp[keep]))
        if not parts:
            return
        H, cmds, N, P, seen, y0, p0 = [], [], [], [], [[], [], []], [], []
        for t0, seats, tstar, ty, tp in parts:
            k = len(seats)
            rs = np.repeat(seats, NT + NP)
            V = [C.view[t0 + j] for j in range(3)]
            H.append(tile_hand(C.fl_hand[t0], rs))
            cmds.append((np.tile(np.concatenate([np.arange(NT), np.full(NP, T0)]), k), np.tile(np.concatenate([np.full(NT, P0), np.arange(NP)]), k)))
            N0 = V[0]["noise"]
            N.append(np.zeros((len(rs), 2)) if N0 is None else N0[rs])
            P.append((V[0]["act"][rs, 9] == 1) if V[0]["act"].shape[1] > 9 else np.zeros(len(rs), bool))
            for j in range(3):
                seen[j].append(V[j]["seen_t"][rs])
            y0.append(V[0]["yaw_start"][rs])
            p0.append(V[0]["pitch_start"][rs])
        S = cat_hands(H)
        rows = len(S.script)
        ti, pi = np.concatenate([c[0] for c in cmds]), np.concatenate([c[1] for c in cmds])
        mid_t, mid_p = np.full(rows, T0), np.full(rows, P0)
        y, p, _ = run_hand(S, [(ti, pi), (mid_t, mid_p), (mid_t, mid_p)], [np.concatenate(N), None, None],
                           [np.concatenate(P), np.zeros(rows, bool), np.zeros(rows, bool)], [np.concatenate(x) for x in seen],
                           np.concatenate(y0), np.concatenate(p0))
        at = 0
        for t0, seats, tstar, ty, tp in parts:
            k = len(seats)
            yy = y[at:at + k * (NT + NP)].reshape(k, NT + NP).astype(np.float64)
            pp = p[at:at + k * (NT + NP)].reshape(k, NT + NP).astype(np.float64)
            at += k * (NT + NP)
            V0 = C.view[t0]
            err_t = (yy[:, :NT] - ty[:, None] + 180.0) % 360.0 - 180.0
            err_p = pp[:, NT:] - tp[:, None]
            w = np.exp(-(tstar - t0) * DT / FREELOOK_TAU)
            turn = ~C.fl_air[t0 % SHOT_RING][seats]
            rel = np.stack([(ty - V0["yaw_start"][seats] + 180.0) % 360.0 - 180.0, tp - V0["pitch_start"][seats]], 1)
            out = C.cfl.setdefault(t0, dict(seats=np.zeros(0, np.int64), err_turn=np.zeros((0, NT), np.float16),
                                            err_pitch=np.zeros((0, NP), np.float16), w=np.zeros(0, np.float16), turn=np.zeros(0, bool),
                                            target=np.zeros((0, 2), np.float32), tstar=np.zeros(0, np.int64)))
            for nm, v in (("seats", seats), ("err_turn", err_t.astype(np.float16)), ("err_pitch", err_p.astype(np.float16)),
                          ("w", w.astype(np.float16)), ("turn", turn), ("target", rel.astype(np.float32)), ("tstar", tstar)):
                out[nm] = np.concatenate([out[nm], v])
            li = t0 % LABEL_RING
            if C.lab_t[li] == t0:
                C.cfl_ok[li][seats] = True
