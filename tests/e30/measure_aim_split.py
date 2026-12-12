"""(3.0e; WORKLOG.csv W-132; docs/runs/3.0e/AIM_AT_RANGE.md "Recommendation", action 2) Where his crosshair error at range comes from.
Feeds the decision: if rail's far aim has not tightened by update 40 of 3.0e, which part changes (AIM_AT_RANGE.md's table: the draw of
the turn from his odds, the dice's memory, the hand's stages, the hand's noise, the sight error).

    python -m tests.e30.measure_aim_split --variants V0,V1,V2,V3 --work <folder>      (plays; one process a variant and map)
    python -m tests.e30.measure_aim_split --aggregate --work <folder>                   (the json and the tables from what was played)

PART 1, closed loop. 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt, 3.0d's end on list 30e under its own saved block)
plays itself in the checks' arena (checks/arena.py play(), the checks' one player checks/torch_seats.py, settings/game.toml with the save's
block laid over it, both seats under the same block), the same maps and seeds under every variant (--games whole matches a map, seed
5000 + 7 x the map's place in the list), both seats alike:

  V0   as he is.
  V1   the turn and the pitch played at the MEDIAN of his final odds: the dice's lean held at z = 0 at the draw (aim_dice.draw wrapped:
       the same scores, z replaced by 0, so u = 0.5 and the step played is the first whose cumulative odds reach one half). The dice's
       stream is drawn as before (draw30.frame draws the fresh numbers before the draw), only the lean read at the draw is 0.
  V2   the hand's noise off: MOTOR_NOISE = 0 and MOTOR_BASE = 0 in the per-player block (both seats). game/game_hand.py hand_turn: the
       jitter is noise() x (MOTOR_NOISE x |hand| + MOTOR_BASE x zoom), its only random part; the noise numbers are still drawn from the
       game's stream (the jitter is 0). Nothing else in the hand draws a random number (hand_band, pad_turn, the smoothing: none).
  V3   the sight error off: PERCEPT_SIGMA = 0 in the per-player block (eyes). game/game_inputs.py _sight_error: with every seat's sigma 0
       (PERCEPT_SIGMA x (AIM3_SIZE_A + AIM3_SIZE_B x size)) the whole drifting error is skipped, and with it the flinch and AIM2's slip and
       off-centre terms (they are added to the same sigma inside that branch); PERCEPT_SPEED is 0 in the block; the range error
       (RANGE_WEBER) is 0 in the block. The probe checks it: on every seat that sees the enemy (the delayed sight), the place _sight_error
       returns for the aim against the true place of the enemy react-delay observations ago (this script's own record of the game's
       state at each observe), reported as the largest difference in units.
  V4   the dice's memory 0 (a fresh roll every frame), V4b 500 ms: AIM_DICE_MEMORY_MS in the block, and the keep share the draw uses
       (aim_dice.lean_step wrapped: r = aim_dice.keep_share(memory)); the save's own is 127 ms (the checks' player reads it from the save,
       not from the block, so the block alone does not change it).
  V5p  the hand's second stage and its noise off by the hand's own settings: HB_FC = 1e6 (game_hand.hand_band's step is
       1 - exp(-2 pi HB_FC 25 ms) = 1: the view's velocity is the mouse's), MOTOR_NOISE = MOTOR_BASE = 0. The first stage (the mouse's
       inertia, MOUSE_SMOOTH 0.75 and MOUSE_SMOOTH_FINE 0.2 in game/game_base1_aim.py and game_base1_const.py) is a constant of the code,
       not a setting: V5 as asked (every stage off) cannot be played by the hand's settings or arguments, so it is not played.
  V6   V1 + V2 + V3.

A qualifying seat-frame, the bands and the hit probe are W-130's (tests/e30/measure_rail_triggers.py, its game loop reused): he alive,
the enemy alive, the enemy noticed in view (wr_seen); inside the step, at the moment the game aims its instant shots, a rail leaving on
this frame at the shot's own view (the eye and yaw at the first substep, the frame's end pitch, his hand's noise in it) truly hits the
enemy's box (the game's _shot_line and _seg_box; nothing fired). Per band (true distance, eye to the box's middle: under 400, 400-768,
768-1200, 1200 and over): the share with a hit available; the left-right and up-down error from the shot's view to the true box's middle
(median, 75th, 90th); the box's apparent half width (median); his yaw's change a frame while tracking (the seat qualified the frame before;
median, 90th); and the lightning gun's real hit rate over the whole games (the arena's seat_wc, every seat, every shot).

PART 2, per qualifying frame (every variant recorded; the report's part 2 is V0's):
  a. the spread of his final turn odds (draw30.frame's scores at the draw, every add in, aim_dice.odds): the standard deviation in
     degrees of the command over the 61 steps (game TURN), its interquartile range (the steps where the cumulative odds reach 0.25 and
     0.75), the share of frames with at least 10% of the odds on each side of zero; the same for the pitch (35 steps, PITCH). Also the
     standard deviation with the steps clamped to +-30 (the trainer's own d30.turn_sd), for comparison with its record.
  b. the needed turn: the turn step whose view change at the shot (game_hand.shot_view_change, the hand without its noise, on the hand's
     state before the frame, every one of the 61 steps with the pitch drawn) puts the shot's yaw closest to the true box's middle; the same
     for the pitch (35 steps, the turn drawn). Reported: |median step - needed step| and |drawn step - needed step| in command degrees, the
     same as view degrees at the shot (the hand's own change of each step), and the floor: the error left at the shot with the needed step.
  d. the error at the frame's start (his view before the frame against the true box's middle seen from the shot's eye), at the shot's
     view, and the share of frames on which this frame's turn reduced it; left-right and up-down.

Every process: below normal priority, no window, the CPU only (CUDA_VISIBLE_DEVICES=-1), pinned to logical cores 2-5 and 10-17 for the
whole job (the machine's other eight cores are another job's), at most --procs at once; --skip-started leaves out a variant and map whose
record or error file already exists (a job begun by an earlier call). Nothing he does is changed except the
variant's one change: the player's frame(), the game's _step_shots and _sight_error and aim_dice's draw are wrapped to read, and call the
originals. Needs the pinned interpreter (settings/interpreter.toml)."""
import argparse
import copy
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVE = ("data", "runs", "start_30e_from_30d", "control_30d_end.pt")
CORES_SHARED = (2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17)    # (the brief's: 0, 1, 6, 7, 8, 9, 18, 19 are another job's)
BANDS = ((0.0, 400.0, "under 400"), (400.0, 768.0, "400-768"), (768.0, 1200.0, "768-1200"), (1200.0, 1e9, "1200 and over"))
NO_NOISE = {"MOTOR_NOISE": 0.0, "MOTOR_BASE": 0.0}
VARIANTS = {
    "V0": dict(what="as he is"),
    "V1": dict(what="turn and pitch at the median of his odds (the lean held at z = 0 at the draw)", median=True),
    "V2": dict(what="the hand's noise off (MOTOR_NOISE = MOTOR_BASE = 0)", block={"hand": dict(NO_NOISE)}),
    "V3": dict(what="the sight error off (PERCEPT_SIGMA = 0)", block={"eyes": {"PERCEPT_SIGMA": 0.0}}),
    "V4": dict(what="the dice's memory 0 ms (a fresh roll every frame)", memory=0.0),
    "V4b": dict(what="the dice's memory 500 ms", memory=500.0),
    "V5p": dict(what="the hand's second stage off (HB_FC = 1e6) and its noise off; the first stage kept (a code constant)",
                block={"hand": dict(NO_NOISE, HB_FC=1e6)}),
    "V6": dict(what="V1 + V2 + V3", median=True, block={"hand": dict(NO_NOISE), "eyes": {"PERCEPT_SIGMA": 0.0}}),
}
FIELDS = ("dist", "t3", "yerr", "perr", "halfw", "dyaw", "yerr0", "perr0",
          "tsd", "tsd30", "tiqr", "ttwo", "psd", "piqr", "ptwo",
          "t_med", "t_drawn", "t_need", "dy_med", "dy_drawn", "dy_need", "y_floor",
          "p_med", "p_drawn", "p_need", "dp_med", "dp_drawn", "dp_need", "p_floor")


class Stop(Exception):
    pass


def pin(cores):
    import psutil
    psutil.Process().cpu_affinity(list(cores))


def cores_now():
    """the cores this measurement may use: the twelve given it, for the whole job"""
    return CORES_SHARED


def odds_stats(p, vals):
    """p [n, steps] odds over the steps' values vals (ascending) -> sd, interquartile range, two-sided (>= 10% each side of 0)"""
    import numpy as np
    mu = p @ vals
    sd = np.sqrt(np.maximum(p @ (vals ** 2) - mu ** 2, 0.0))
    cs = np.cumsum(p, 1)
    cs = cs / cs[:, -1:]
    q25 = vals[np.argmax(cs >= 0.25, 1)]
    q75 = vals[np.argmax(cs >= 0.75, 1)]
    two = (p[:, vals < 0].sum(1) >= 0.1) & (p[:, vals > 0].sum(1) >= 0.1)
    return sd, q75 - q25, two


def tiled(GH, S, K):
    """the hand's state S (game_hand.HandState) repeated K times along its seats: row k * n + s is seat s under candidate k"""
    import numpy as np
    T = copy.copy(S)
    for nm in GH.HandState.NAMES:
        setattr(T, nm, np.concatenate([np.asarray(getattr(S, nm))] * K, 0))
    T._seat = {k: np.concatenate([v] * K, 0) for k, v in S._seat.items()}
    return T


def one(variant, mp, games, seed, out, cores, frames=0):
    pin(cores)
    root = C.setup()
    save = os.path.join(root, *SAVE)
    import numpy as np
    import torch
    import settings
    import aim_dice as AD
    V = VARIANTS[variant]
    gs = os.path.join(ROOT, "settings", "game.toml")
    from checks import arena as A
    from checks import torch_seats as TS
    from checks.run import seat_settings
    M = {}

    def game_modules():
        if not M:
            import duel_env_ffa as E
            import game_hand as GH
            M.update(E=E, GH=GH)
        return M
    rows = {k: [] for k in FIELDS}
    probe_check = {}
    sight = dict(rows=0, max_out_vs_in=0.0, max_vs_true=0.0, within_1_unit_of_true=0, lag_used=None)
    st = dict(frame=0, pend=None, prevq=None, draws=[], hist=[])

    # ---- the draw: read the final odds; V1 / V6 play the median (z = 0); V4 / V4b the keep share of their memory
    real_draw, real_lean = AD.draw, AD.lean_step

    def draw(logits, z):
        st["draws"].append(logits.detach().double().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits, np.float64))
        if V.get("median"):
            z = torch.zeros_like(z) if hasattr(z, "detach") else np.zeros_like(z)
        return real_draw(logits, z)
    AD.draw = draw
    if "memory" in V:
        r_ = AD.keep_share(V["memory"])

        def lean_step(z_before, fresh, r, reset=None):
            return real_lean(z_before, fresh, r_, reset)
        AD.lean_step = lean_step

    def at_shot(env, rec):
        """inside the step, after _step_move: W-130's probe, and the errors and the needed turn against the true box"""
        p = st["pend"]
        st["pend"] = None
        if p is None:
            return
        if "dyt" not in p:                                   # (no qualifying seat this frame: only the tracking flag moves on)
            st["prevq"] = p["q"].copy()
            return
        E = M["E"]
        RG = E.RG
        q = p["q"]
        idx = np.nonzero(q)[0]
        if len(idx):
            e = np.array([int(env.others[s][0]) for s in idx], np.int64)
            eye = env._eye(rec.state_sub1)[idx].astype(np.float32)
            yr, pr = np.radians(np.asarray(rec.yaw_sub1, np.float64)[idx]), np.radians(np.asarray(env.pitch, np.float64)[idx])
            d = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
            end = env._shot_line(eye, d, E.W_RANGE[RG])[1]
            tb = np.asarray(rec.target_state, np.float32)[e, :3]
            duck = np.asarray(rec.target_duck, bool)[e]
            hit = np.asarray(env._seg_box(eye, end, tb, np.where(duck, E.TOP_DUCK, E.TOP)), bool)
            chk = {}
            for w in (RG, E.LG):
                fired = (np.asarray(rec.shots_out, bool) & (np.asarray(rec.shots_weapon) == w) & np.asarray(rec.shots_first_sub, bool))[idx]
                if fired.any():
                    hw = hit[fired] if w == RG else np.asarray(env._seg_box(
                        eye[fired], env._shot_line(eye[fired], d[fired], E.W_RANGE[w])[1], tb[fired],
                        np.where(duck[fired], E.TOP_DUCK, E.TOP)), bool)
                    chk[w] = (idx[fired], hw)
            st["check"] = chk
            mid = tb.astype(np.float64) + np.where(duck, -4.0, 4.0)[:, None] * np.array([0.0, 0.0, 1.0])
            to = mid - eye.astype(np.float64)
            flat = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            dist = np.linalg.norm(to, axis=1)
            brg = np.arctan2(to[:, 1], to[:, 0])
            brgd, tgtp = np.degrees(brg), np.degrees(-np.arctan2(to[:, 2], flat))
            yerr = np.degrees((brg - yr + np.pi) % (2 * np.pi) - np.pi)
            perr = np.degrees(-np.arctan2(to[:, 2], flat) - pr)
            halfw = np.degrees(np.arctan2(15.0 * (np.abs(np.cos(brg)) + np.abs(np.sin(brg))), dist))
            dyaw = (np.asarray(env.yaw, np.float64)[idx] - p["yaw0"][idx] + 180.0) % 360.0 - 180.0
            prevq = st["prevq"]
            track = prevq[idx] if prevq is not None else np.zeros(len(idx), bool)
            y0, p0 = p["yaw0"][idx], p["pitch0"][idx]
            wrap = lambda x: (x + 180.0) % 360.0 - 180.0      # noqa: E731
            yerr0, perr0 = wrap(brgd - y0), tgtp - p0
            dyt, dpt = p["dyt"][idx], p["dpt"][idx]          # [k, 61] / [k, 35]: each step's view change at the shot (no noise)
            ymiss = np.abs(wrap(y0[:, None] + dyt - brgd[:, None]))
            pmiss = np.abs(p0[:, None] + dpt - tgtp[:, None])
            t_need, p_need = ymiss.argmin(1), pmiss.argmin(1)
            ar = np.arange(len(idx))
            tm, td, pm, pd = p["t_med"][idx], p["t_drawn"][idx], p["p_med"][idx], p["p_drawn"][idx]
            for k, val in (("dist", dist), ("t3", hit), ("yerr", yerr), ("perr", perr), ("halfw", halfw),
                           ("dyaw", np.where(track, np.abs(dyaw), np.nan)), ("yerr0", yerr0), ("perr0", perr0),
                           ("tsd", p["tsd"][idx]), ("tsd30", p["tsd30"][idx]), ("tiqr", p["tiqr"][idx]), ("ttwo", p["ttwo"][idx]),
                           ("psd", p["psd"][idx]), ("piqr", p["piqr"][idx]), ("ptwo", p["ptwo"][idx]),
                           ("t_med", tm), ("t_drawn", td), ("t_need", t_need),
                           ("dy_med", dyt[ar, tm]), ("dy_drawn", dyt[ar, td]), ("dy_need", dyt[ar, t_need]), ("y_floor", ymiss[ar, t_need]),
                           ("p_med", pm), ("p_drawn", pd), ("p_need", p_need),
                           ("dp_med", dpt[ar, pm]), ("dp_drawn", dpt[ar, pd]), ("dp_need", dpt[ar, p_need]), ("p_floor", pmiss[ar, p_need])):
                rows[k].append(np.asarray(val, np.float32))
        st["prevq"] = q.copy()

    def sight_watch(env):
        """(V3, V6) the place _sight_error returns for the aim against the place it was given and against the true place"""
        real_se = env._sight_error

        def se(known, eye, visible, n_seats, reaction_frames, focus_pick):
            st["hist"].append(np.asarray(env.state, np.float64)[:, :3].copy())
            st["hist"] = st["hist"][-40:]
            k_in = np.array(known, copy=True)
            k_aim, k_world = real_se(known, eye, visible, n_seats, reaction_frames, focus_pick)
            m = np.asarray(visible, bool)[:n_seats] & (np.asarray(env.script)[:n_seats] == 0)
            lag = int(np.max(reaction_frames))
            if m.any() and len(st["hist"]) > lag + 1:
                foe = np.array([int(env.others[s][0]) for s in range(n_seats)], np.int64)
                true = st["hist"][-1 - lag][foe]
                sight["rows"] += int(m.sum())
                sight["lag_used"] = lag
                sight["max_out_vs_in"] = max(sight["max_out_vs_in"], float(np.abs(np.asarray(k_aim, np.float64)[m] - k_in[m]).max()))
                dv = np.abs(np.asarray(k_aim, np.float64)[m] - true[m]).max(1)
                sight["max_vs_true"] = max(sight["max_vs_true"], float(dv.max()))
                sight["within_1_unit_of_true"] += int((dv <= 1.0).sum())
                for lg_ in range(0, min(9, len(st["hist"]))):     # (which observation's true place it is: within 0.01 units, by lag)
                    tr_ = st["hist"][-1 - lg_][foe]
                    c_ = int((np.abs(np.asarray(k_aim, np.float64)[m] - tr_[m]).max(1) <= 0.01).sum())
                    sight.setdefault("exact_by_lag", {})
                    sight["exact_by_lag"][str(lg_)] = sight["exact_by_lag"].get(str(lg_), 0) + c_
            return k_aim, k_world
        env._sight_error = se

    real_frame = TS.TorchSeats.frame

    def frame(self, env, groups, clock=None, done=None):
        st["draws"] = []
        a = real_frame(self, env, groups, clock=clock, done=done)
        g_ = game_modules()
        GH, E = g_["GH"], g_["E"]
        if not getattr(env, "_split_watch", False):
            real_shots = env._step_shots

            def step_shots(rec):
                at_shot(env, rec)
                h0 = np.asarray(env.seat_wc, np.float64)[:, :, 1].copy()
                out_ = real_shots(rec)
                for w, (who, hw) in (st.pop("check", None) or {}).items():
                    got = np.asarray(env.seat_wc, np.float64)[who, w, 1] > h0[who, w]
                    probe_check.setdefault(int(w), []).extend(zip(hw.tolist(), got.tolist()))
                return out_
            env._step_shots = step_shots
            if "eyes" in (V.get("block") or {}):
                sight_watch(env)
            env._split_watch = True
        if frames and st["frame"] >= frames:
            raise Stop()
        st["frame"] += 1
        n = env.n
        alive = np.asarray(env.hp[:n]) > 0
        foe = np.array([int(env.others[s][0]) for s in range(n)], np.int64)
        q = np.asarray(env.wr_seen, bool)[:n] & alive & alive[foe]
        pend = dict(q=q, yaw0=np.asarray(env.yaw, np.float64)[:n].copy(), pitch0=np.asarray(env.pitch, np.float64)[:n].copy())
        if q.any():
            tl, pl = st["draws"][-2], st["draws"][-1]          # (draw30.frame: the turn's scores, then the pitch's, at the draw)
            assert tl.shape[1] == len(E.TURN) and pl.shape[1] == len(E.PITCH)
            pt, pp = AD.odds(tl)[:n], AD.odds(pl)[:n]
            TV, PV = np.asarray(E.TURN, np.float64), np.asarray(E.PITCH, np.float64)
            pend["tsd"], pend["tiqr"], pend["ttwo"] = odds_stats(pt, TV)
            pend["tsd30"] = odds_stats(pt, np.clip(TV, -30.0, 30.0))[0]
            pend["psd"], pend["piqr"], pend["ptwo"] = odds_stats(pp, PV)
            pend["t_med"], pend["p_med"] = AD.pick(pt, np.full(n, 0.5)), AD.pick(pp, np.full(n, 0.5))
            pend["t_drawn"], pend["p_drawn"] = a[:n, 3].astype(np.int64), a[:n, 4].astype(np.int64)
            NT_, NP_ = len(TV), len(PV)
            K = NT_ + NP_
            S = GH.HandState(env)
            T = tiled(GH, S, K)
            ti = np.concatenate([np.repeat(np.arange(NT_), n), np.tile(pend["t_drawn"], NP_)])
            pi = np.concatenate([np.tile(pend["p_drawn"], NT_), np.repeat(np.arange(NP_), n)])
            pad = np.tile(a[:n, 9] == 1, K)
            dy, dp = GH.shot_view_change(T, ti, pi, pad)
            dy, dp = np.asarray(dy, np.float64).reshape(K, n), np.asarray(dp, np.float64).reshape(K, n)
            pend["dyt"], pend["dpt"] = dy[:NT_].T.copy(), dp[NT_:].T.copy()
            st["pend"] = pend
        else:
            st["pend"] = dict(q=q)
        return a

    TS.TorchSeats.frame = frame
    t = TS.Record(save)
    S_ = settings.read(gs)
    ss = seat_settings(t, S_)
    blk, _ = t.player_block()
    blk = copy.deepcopy(blk)
    for part, vals in (V.get("block") or {}).items():
        for k, v in vals.items():
            assert k in blk[part], (part, k)
            blk[part][k] = v
    if "memory" in V:
        blk["hand"]["AIM_DICE_MEMORY_MS"] = float(V["memory"])
    flat = {k: v for part in blk.values() for k, v in part.items()}
    job = dict(settings=gs, player=blk, map=mp, games=games, minutes=10.0, seed=seed, swap=False, he=save, opp=save,
               seat_settings=dict(he=ss, opp=ss), blocks=dict(he=flat, opp=flat), rounds=[float(t.round_secs)] * 2, pin=True)
    t0 = time.time()
    try:
        res = A.play(job)
    except Stop:                                               # (--frames: a short smoke test, no whole-game counts)
        res = None
    E = M["E"]
    swc = np.asarray(res["swc"], np.float64).sum(0) if res else np.zeros((len(E.WEAPONS), 2))   # [weapons, (shots, hits)] both sides
    np.savez(out, probe_rg=np.asarray(probe_check.get(int(E.RG), []), bool).reshape(-1, 2),
             probe_lg=np.asarray(probe_check.get(int(E.LG), []), bool).reshape(-1, 2), frames=st["frame"], secs=time.time() - t0,
             seats=2 * games, lg=swc[E.LG], rg=swc[E.RG], sight=json.dumps(sight),
             **{k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in rows.items()})


def _pct(x, qs=(50, 75, 90), nd=3):
    import numpy as np
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(frames=0)
    v = np.percentile(x, qs)
    return dict(frames=int(len(x)), **{"p{}".format(q): round(float(u), nd) for q, u in zip(qs, v)})


def block(D, m, TV, PV):
    import numpy as np
    out = dict(frames=int(m.sum()))
    if not out["frames"]:
        return out
    out["hit available share"] = round(float((D["t3"][m] > 0.5).mean()), 4)
    out["left-right error |deg|"] = _pct(np.abs(D["yerr"][m]))
    out["up-down error |deg|"] = _pct(np.abs(D["perr"][m]))
    out["apparent half width deg"] = _pct(D["halfw"][m], (50,))
    out["yaw change a frame while tracking |deg|"] = _pct(D["dyaw"][m], (50, 90))
    # part 2
    a = {}
    a["turn odds sd deg"] = dict(_pct(D["tsd"][m], (25, 50, 75)), mean=round(float(D["tsd"][m].mean()), 3))
    a["turn odds sd deg, steps clamped to +-30 (the trainer's d30.turn_sd)"] = dict(_pct(D["tsd30"][m], (50,)),
                                                                                     mean=round(float(D["tsd30"][m].mean()), 3))
    a["turn odds interquartile range deg"] = _pct(D["tiqr"][m], (25, 50, 75))
    a["turn odds two-sided share (>= 10% each side of 0)"] = round(float((D["ttwo"][m] > 0.5).mean()), 4)
    a["pitch odds sd deg"] = dict(_pct(D["psd"][m], (25, 50, 75)), mean=round(float(D["psd"][m].mean()), 3))
    a["pitch odds interquartile range deg"] = _pct(D["piqr"][m], (25, 50, 75))
    a["pitch odds two-sided share (>= 10% each side of 0)"] = round(float((D["ptwo"][m] > 0.5).mean()), 4)
    out["a. the spread of his odds within a frame"] = a
    b = {}
    ti = lambda k: D[k][m].astype(np.int64)                # noqa: E731
    b["turn: |median step - needed step|, command deg"] = _pct(np.abs(TV[ti("t_med")] - TV[ti("t_need")]))
    b["turn: |drawn step - needed step|, command deg"] = _pct(np.abs(TV[ti("t_drawn")] - TV[ti("t_need")]))
    b["turn: |median - needed|, view deg at the shot"] = _pct(np.abs(D["dy_med"][m] - D["dy_need"][m]))
    b["turn: |drawn - needed|, view deg at the shot"] = _pct(np.abs(D["dy_drawn"][m] - D["dy_need"][m]))
    b["turn: the floor, the left-right error at the shot with the needed step (no noise), deg"] = _pct(D["y_floor"][m])
    b["turn: median step = needed step, share"] = round(float((ti("t_med") == ti("t_need")).mean()), 4)
    b["turn: drawn step = needed step, share"] = round(float((ti("t_drawn") == ti("t_need")).mean()), 4)
    b["turn: median step on the needed side of 0 when the needed step is not 0, share"] = (
        lambda need, med: round(float((np.sign(med[need != 0]) == np.sign(need[need != 0])).mean()), 4) if (need != 0).any() else None)(
        TV[ti("t_need")], TV[ti("t_med")])
    reach = D["y_floor"][m] < D["halfw"][m]                # (the needed step puts the shot's yaw inside the box's half width)
    b["turn: frames where the needed step reaches the box left-right (floor under the half width), share"] = dict(
        frames=int(reach.sum()), share=round(float(reach.mean()), 4))
    if reach.any():
        b["turn, on those frames: |median - needed|, view deg at the shot"] = _pct(np.abs(D["dy_med"][m] - D["dy_need"][m])[reach])
        b["turn, on those frames: |drawn - needed|, view deg at the shot"] = _pct(np.abs(D["dy_drawn"][m] - D["dy_need"][m])[reach])
        b["turn, on those frames: |median step - needed step|, command deg"] = _pct(np.abs(TV[ti("t_med")] - TV[ti("t_need")])[reach])
        b["turn, on those frames: |drawn step - needed step|, command deg"] = _pct(np.abs(TV[ti("t_drawn")] - TV[ti("t_need")])[reach])
    b["pitch: |median step - needed step|, command deg"] = _pct(np.abs(PV[ti("p_med")] - PV[ti("p_need")]))
    b["pitch: |drawn step - needed step|, command deg"] = _pct(np.abs(PV[ti("p_drawn")] - PV[ti("p_need")]))
    b["pitch: |median - needed|, view deg at the shot"] = _pct(np.abs(D["dp_med"][m] - D["dp_need"][m]))
    b["pitch: |drawn - needed|, view deg at the shot"] = _pct(np.abs(D["dp_drawn"][m] - D["dp_need"][m]))
    b["pitch: the floor, the up-down error at the shot with the needed step (no noise), deg"] = _pct(D["p_floor"][m])
    out["b. the middle of his odds against the needed turn"] = b
    d = {}
    d["left-right error at the frame's start |deg|"] = _pct(np.abs(D["yerr0"][m]), (50,))
    d["left-right error at the shot |deg|"] = _pct(np.abs(D["yerr"][m]), (50,))
    d["left-right: his turn reduced the error, share"] = round(float((np.abs(D["yerr"][m]) < np.abs(D["yerr0"][m])).mean()), 4)
    d["up-down error at the frame's start |deg|"] = _pct(np.abs(D["perr0"][m]), (50,))
    d["up-down error at the shot |deg|"] = _pct(np.abs(D["perr"][m]), (50,))
    d["up-down: his turn reduced the error, share"] = round(float((np.abs(D["perr"][m]) < np.abs(D["perr0"][m])).mean()), 4)
    out["d. the error carried in against the frame's turn"] = d
    return out


def aggregate(work, out_json, maps):
    import numpy as np
    C.setup()
    import settings
    settings.use(os.path.join(ROOT, "settings", "game.toml"))
    import game_base1_const as K
    TV, PV = np.asarray(K.TURN, np.float64), np.asarray(K.PITCH, np.float64)
    rep = dict(save="/".join(SAVE), settings="settings/game.toml with the save's block (both seats alike), the variant's change laid over it",
               maps=list(maps), variants={})
    for v in VARIANTS:
        files = [os.path.join(work, "{}_{}.npz".format(v, mp)) for mp in maps]
        if not all(os.path.exists(f) for f in files):
            continue
        res = [dict(np.load(f)) for f in files]
        D = {f: np.concatenate([r[f] for r in res]) for f in FIELDS}
        R = dict(what=VARIANTS[v]["what"], matches_a_map=int(res[0]["seats"]) // 2,
                 seat_frames_played=int(sum(int(r["frames"]) * int(r["seats"]) for r in res)), qualifying_seat_frames=int(len(D["dist"])),
                 process_seconds_max=round(max(float(r["secs"]) for r in res), 1))
        lg, rg = sum(r["lg"] for r in res), sum(r["rg"] for r in res)
        R["lightning gun, whole games, every seat"] = dict(shots=int(lg[0]), hits=int(lg[1]), rate=round(float(lg[1] / max(lg[0], 1)), 4))
        R["railgun, whole games, every seat"] = dict(shots=int(rg[0]), hits=int(rg[1]), rate=round(float(rg[1] / max(rg[0], 1)), 4))
        for key, nm in (("probe_rg", "rail"), ("probe_lg", "lightning")):
            P = np.concatenate([r[key].reshape(-1, 2) for r in res])
            R["probe check, his real {} shots on qualifying frames".format(nm)] = dict(
                shots=int(len(P)), probe_equals_the_games_hit=int((P[:, 0] == P[:, 1]).sum()))
        sg = [json.loads(str(r["sight"])) for r in res]
        if any(s["rows"] for s in sg):
            R["sight check: the aim's place against the place given and the true place react-delay observations ago (units)"] = dict(
                seat_rows=int(sum(s["rows"] for s in sg)), lag_frames=sorted({s["lag_used"] for s in sg if s["lag_used"] is not None}),
                largest_vs_given=round(max(s["max_out_vs_in"] for s in sg), 4), largest_vs_true=round(max(s["max_vs_true"] for s in sg), 4),
                within_1_unit_of_true=int(sum(s["within_1_unit_of_true"] for s in sg)),
                exact_by_lag={k: int(sum(s.get("exact_by_lag", {}).get(k, 0) for s in sg)) for k in sorted(
                    {k for s in sg for k in s.get("exact_by_lag", {})}, key=int)})
        R["overall"] = block(D, np.ones(len(D["dist"]), bool), TV, PV)
        R["by distance"] = {nm: block(D, (D["dist"] >= lo) & (D["dist"] < hi), TV, PV) for lo, hi, nm in BANDS}
        rep["variants"][v] = R
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    return rep


def tables(rep):
    """the report's tables (markdown) from the json"""
    def f(x, k="p50"):
        return "-" if not x or k not in x else "{:.2f}".format(x[k])

    def pc(x):
        return "-" if x is None else "{:.1f}%".format(100.0 * x)
    L = []
    BN = ["overall"] + [b[2] for b in BANDS]
    get = lambda R, bn: R["overall"] if bn == "overall" else R["by distance"][bn]     # noqa: E731
    L.append("## Part 1. Each variant, by band (degrees; frames are qualifying seat-frames)\n")
    for bn in BN:
        L.append("**{}**\n".format(bn))
        L.append("| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | "
                 "yaw change a frame tracking p50 / p90 (frames) |")
        L.append("|---|---|---|---|---|---|---|")
        for v, R in rep["variants"].items():
            B = get(R, bn)
            if not B.get("frames"):
                continue
            lr, ud, yc = B["left-right error |deg|"], B["up-down error |deg|"], B["yaw change a frame while tracking |deg|"]
            L.append("| {} | {:,} | {} | {} / {} / {} | {} / {} / {} | {} | {} / {} ({:,}) |".format(
                v, B["frames"], pc(B["hit available share"]), f(lr), f(lr, "p75"), f(lr, "p90"), f(ud), f(ud, "p75"), f(ud, "p90"),
                f(B["apparent half width deg"]), f(yc), f(yc, "p90"), yc.get("frames", 0)))
        L.append("")
    L.append("**The variants' whole games** (every seat, every shot; the probe's check on qualifying frames)\n")
    L.append("| variant | what | seat-frames played | lightning hit rate (shots) | rail hit rate (shots) | probe = game, lightning | probe = game, rail |")
    L.append("|---|---|---|---|---|---|---|")
    for v, R in rep["variants"].items():
        lg, rg = R["lightning gun, whole games, every seat"], R["railgun, whole games, every seat"]
        pl, pr = R["probe check, his real lightning shots on qualifying frames"], R["probe check, his real rail shots on qualifying frames"]
        L.append("| {} | {} | {:,} | {} ({:,}) | {} ({:,}) | {:,} of {:,} | {:,} of {:,} |".format(
            v, R["what"], R["seat_frames_played"], pc(lg["rate"]), lg["shots"], pc(rg["rate"]), rg["shots"],
            pl["probe_equals_the_games_hit"], pl["shots"], pr["probe_equals_the_games_hit"], pr["shots"]))
    L.append("")
    R0 = rep["variants"].get("V0")
    if R0:
        a_, b_, d_ = "a. the spread of his odds within a frame", "b. the middle of his odds against the needed turn", \
            "d. the error carried in against the frame's turn"
        L.append("## Part 2. Per frame, V0 (as he is)\n")
        L.append("**a. The spread of his final odds within a frame** (degrees of command a frame)\n")
        L.append("| band | frames | turn sd p25 / p50 / p75 (mean; mean clamped to +-30) | turn interquartile range p50 / p75 | turn two-sided | "
                 "pitch sd p50 (mean) | pitch interquartile range p50 / p75 | pitch two-sided |")
        L.append("|---|---|---|---|---|---|---|---|")
        for bn in BN:
            B = get(R0, bn)
            if not B.get("frames"):
                continue
            A_ = B[a_]
            ts, tq, ps, pq = A_["turn odds sd deg"], A_["turn odds interquartile range deg"], A_["pitch odds sd deg"], A_["pitch odds interquartile range deg"]
            L.append("| {} | {:,} | {} / {} / {} ({:.2f}; {:.2f}) | {} / {} | {} | {} ({:.2f}) | {} / {} | {} |".format(
                bn, B["frames"], f(ts, "p25"), f(ts), f(ts, "p75"), ts["mean"],
                A_["turn odds sd deg, steps clamped to +-30 (the trainer's d30.turn_sd)"]["mean"], f(tq), f(tq, "p75"),
                pc(A_["turn odds two-sided share (>= 10% each side of 0)"]), f(ps), ps["mean"], f(pq), f(pq, "p75"),
                pc(A_["pitch odds two-sided share (>= 10% each side of 0)"])))
        L.append("")
        L.append("**b. The middle of his odds against the needed turn** (view degrees at the shot, each step's change by "
                 "game_hand.shot_view_change without noise; the floor: the error left with the needed step)\n")
        L.append("| band | frames | left-right floor p50 / p75 | needed step reaches the box (frames) | turn \\|median - needed\\| p50 / p75 | "
                 "turn \\|drawn - needed\\| p50 / p75 | the same on reaching frames: median / drawn p50 | turn in command deg: \\|median - needed\\| / "
                 "\\|drawn - needed\\| p50 | up-down floor p50 | pitch \\|median - needed\\| / \\|drawn - needed\\| p50 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for bn in BN:
            B = get(R0, bn)
            if not B.get("frames"):
                continue
            X = B[b_]
            rch = X["turn: frames where the needed step reaches the box left-right (floor under the half width), share"]
            L.append("| {} | {:,} | {} / {} | {} ({:,}) | {} / {} | {} / {} | {} / {} | {} / {} | {} | {} / {} |".format(
                bn, B["frames"], f(X["turn: the floor, the left-right error at the shot with the needed step (no noise), deg"]),
                f(X["turn: the floor, the left-right error at the shot with the needed step (no noise), deg"], "p75"),
                pc(rch["share"]), rch["frames"],
                f(X["turn: |median - needed|, view deg at the shot"]), f(X["turn: |median - needed|, view deg at the shot"], "p75"),
                f(X["turn: |drawn - needed|, view deg at the shot"]), f(X["turn: |drawn - needed|, view deg at the shot"], "p75"),
                f(X.get("turn, on those frames: |median - needed|, view deg at the shot")),
                f(X.get("turn, on those frames: |drawn - needed|, view deg at the shot")),
                f(X["turn: |median step - needed step|, command deg"]), f(X["turn: |drawn step - needed step|, command deg"]),
                f(X["pitch: the floor, the up-down error at the shot with the needed step (no noise), deg"]),
                f(X["pitch: |median - needed|, view deg at the shot"]), f(X["pitch: |drawn - needed|, view deg at the shot"])))
        L.append("")
        L.append("**d. The error carried in against this frame's turn** (degrees, medians)\n")
        L.append("| band | frames | left-right at the frame's start | left-right at the shot | his turn reduced it | up-down at the start | "
                 "up-down at the shot | his turn reduced it |")
        L.append("|---|---|---|---|---|---|---|---|")
        for bn in BN:
            B = get(R0, bn)
            if not B.get("frames"):
                continue
            X = B[d_]
            L.append("| {} | {:,} | {} | {} | {} | {} | {} | {} |".format(
                bn, B["frames"], f(X["left-right error at the frame's start |deg|"]), f(X["left-right error at the shot |deg|"]),
                pc(X["left-right: his turn reduced the error, share"]), f(X["up-down error at the frame's start |deg|"]),
                f(X["up-down error at the shot |deg|"]), pc(X["up-down: his turn reduced the error, share"])))
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--variants", default="V0,V1,V2,V3")
    ap.add_argument("--games", type=int, default=2, help="whole matches a map (one process a variant and map)")
    ap.add_argument("--work", required=True, help="folder for each process's raw records (npz)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "runs", "3.0e", "measure", "aim_split.json"))
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--one", nargs=4, default=None)
    ap.add_argument("--cores", default=None)
    ap.add_argument("--frames", type=int, default=0, help="frames a game (0: whole games; a smoke test only)")
    ap.add_argument("--procs", type=int, default=12, help="processes at once")
    ap.add_argument("--skip-started", action="store_true")
    a = ap.parse_args()
    maps = a.maps.split(",")
    if a.one:
        return one(a.one[0], a.one[1], a.games, int(a.one[2]), a.one[3], tuple(int(c) for c in a.cores.split(",")), a.frames)
    if a.aggregate:
        rep = aggregate(a.work, a.out, maps)
        with open(os.path.splitext(a.out)[0] + "_tables.md", "w", encoding="utf-8") as fh:
            fh.write(tables(rep) + "\n")
        print(json.dumps({v: r["by distance"]["768-1200"].get("left-right error |deg|") for v, r in rep["variants"].items()}), flush=True)
        return
    pin(cores_now())
    C.setup()
    import psutil
    os.makedirs(a.work, exist_ok=True)
    todo = [(v, mp, 5000 + 7 * i) for v in a.variants.split(",") for i, mp in enumerate(C.MAPS) if mp in maps]
    if a.skip_started:
        todo = [j for j in todo if not os.path.exists(os.path.join(a.work, "{}_{}.npz.err".format(j[0], j[1])))]
    run = []
    env_ = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    t0 = time.time()
    while todo or run:
        cores = cores_now()
        while todo and len(run) < min(a.procs, len(cores)):
            v, mp, seed = todo.pop(0)
            o = os.path.join(a.work, "{}_{}.npz".format(v, mp))
            p = subprocess.Popen([sys.executable, "-m", "tests.e30.measure_aim_split", "--games", str(a.games), "--frames", str(a.frames), "--cores",
                                  ",".join(str(c) for c in cores), "--work", a.work, "--one", v, mp, str(seed), o], cwd=ROOT, env=env_,
                                 stdout=subprocess.DEVNULL, stderr=open(o + ".err", "w"), creationflags=C.child_flags())
            psutil.Process(p.pid).cpu_affinity(list(cores))
            run.append((v, mp, o, p))
        time.sleep(5)
        for r in list(run):
            if r[3].poll() is not None:
                run.remove(r)
                if os.path.exists(r[2]):
                    print("{} {} done ({:.0f} s since the start)".format(r[0], r[1], time.time() - t0), flush=True)
                else:
                    print("FAIL {} {}: {}".format(r[0], r[1], open(r[2] + ".err").read()[-3000:]), flush=True)
    print("all done, {:.0f} s".format(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
