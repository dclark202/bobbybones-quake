"""(3.0e, W-128 item 3; WORKLOG.csv W-130; docs/runs/3.0e/CARD.md "A measurement once the build is in") Three rail triggers on 3.0d's end.
Feeds the decision: must his view's jitter change before rail can pay, or is the trigger's information the limit? On frames where a rail
could be fired at an enemy he sees, how often would a rail leaving on that frame truly hit, under

  T1  "crosshair on him" (the group "enemy", game/inputs_groups.py _in_enemy: the line along his view at the frame's start against the
      enemy's box at the place he sees him, 100 ms old with his sight error);
  T2  the railgun's weapon row (game/weapon_rows.py): "crosshair on the point" (the frame's start, the point where the enemy would be
      now), and "crosshair on the point after the turn" (weapon_rows.after_turn on the railgun's own aim point, waim[:, RG], against
      the view's move by the time a shot leaves as his hand makes it without its noise: game_hand.shot_view_change on a copy of the
      hand's state, the turn, pitch and lift keys he chose this frame). The game makes the after-turn facts only for the weapon that will
      be in his hand (teacher/train/draw30.py after_turn_facts); here the railgun's are made for every seat by the same two functions,
      whatever he holds;
  T3  a rail leaving this frame truly hits: the share of frames on which a hit is there to be had at all.

    python -m tests.e30.measure_rail_triggers [--games 4] [--frames 0] [--procs 12] [--out docs/runs/3.0e/measure/rail_triggers.json]

How. The control save (data/runs/start_30e_from_30d/control_30d_end.pt: 3.0d's end on the run's input list, under 3.0d's own saved
block) plays itself in the checks' arena as it is (checks/arena.py play(): settings/game.toml with the save's block laid over it, each
side's seats under the save's whole block, the checks' one player checks/torch_seats.py), one process a map, below normal priority, no
window, on the CPU (CUDA_VISIBLE_DEVICES=-1), every process pinned to the cores given (--cores). --frames 0 plays every game whole.
Nothing he does is changed: the player's frame() and the game's _step_shots are wrapped to read, and call the originals unchanged.

A qualifying seat-frame: he alive, the enemy alive, the enemy noticed in view (the weapon rows' wr_seen: noticed in view, he alive, not
alone). Read before the step (after the player's frame): T1, T2 before the turn, T2 after the turn. Read inside the step, at the moment the
game aims its instant shots (_step_shots is called after _step_move): the view a shot leaving this frame really has (game_weapons.
_step_shots: the eye and the yaw at the frame's first substep, rec.state_sub1 and rec.yaw_sub1, the frame's end pitch, his hand's noise
in it) and the enemy's box where the game puts it for an instant shot (rec.target_state, rec.target_duck: the frame's start). T3 is
_shot_instant's own test for a railgun shot, without its counting and damage: the game's _shot_line (the thin line up to W_RANGE[RG],
walls by the sight mask) and the game's _seg_box against the enemy's box; nothing is fired. At the same moment: the true distance (eye to
the box's middle, 4 above the origin standing, 4 below crouched), the true crosshair error from that view to the box's middle left-right
and up-down (degrees; up-down in Quake's sign, + = the middle below the view), the box's apparent half width (its 30 x 30 square seen from
his bearing, 15 x (|cos| + |sin|) units, as weapon_rows' keep_raw) and half height (28, 20 crouched) in degrees, the enemy's sideways
speed (his true velocity across the horizontal line from the eye to him, units a second, the enemy's own velocity, not less the
shooter's), and the frame's change of his yaw (the frame's end yaw less its start, wrapped), kept only where the seat also qualified on
the frame before ("while tracking").

The probe's own check: on every real rail and lightning shot of a qualifying seat that leaves on its frame, the same line and box at
that weapon's range is compared with the game's own hit (seat_wc); the report gives the count that agree.

Needs the pinned interpreter (settings/interpreter.toml): C:\\Users\\<you>\\anaconda3\\python.exe -m tests.e30.measure_rail_triggers.

Reported by true distance band (under 400, 400-768, 768-1200, 1200 and over) and overall, with the frame count of every number: the share of
frames each flag is on and P(true hit | flag); the true error's spread; the yaw's change a frame; the same P split by sideways speed
(under 100, 100-250, 250 and over); the run lengths of consecutive T3 frames of a seat (a run ends on a frame without a hit available or
not qualifying; open runs at the end are closed)."""
import argparse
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
CORES = (2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17)       # (the brief's: the trainer's test holds 0, 1, 6, 7, 8, 9, 18, 19)
BANDS = ((0.0, 400.0, "under 400"), (400.0, 768.0, "400-768"), (768.0, 1200.0, "768-1200"), (1200.0, 1e9, "1200 and over"))
SPEEDS = ((0.0, 100.0, "under 100"), (100.0, 250.0, "100-250"), (250.0, 1e9, "250 and over"))
FIELDS = ("dist", "t1", "t2pre", "t2aft", "t3", "yerr", "perr", "halfw", "halfh", "side", "dyaw")


class Stop(Exception):
    pass


def pin(cores):
    import psutil
    psutil.Process().cpu_affinity(list(cores))


def one(mp, games, frames, seed, out, cores):
    pin(cores)
    root = C.setup()
    save = os.path.join(root, *SAVE)
    import numpy as np
    import settings
    gs = os.path.join(ROOT, "settings", "game.toml")
    from checks import arena as A
    from checks import torch_seats as TS
    from checks.run import seat_settings
    M = {}                                                   # (the game's modules: imported on the first frame, once play() has loaded
    #                                                          the settings with the save's block; settings.use refuses a second load)

    def game_modules():
        if not M:
            import duel_env_ffa as E
            import game_hand as GH
            import weapon_rows as WR
            import inputs_declared as ID
            grp = [g for g in ID.GROUPS if g.name == "enemy"][0]
            M.update(E=E, GH=GH, WR=WR, T1_COL=[i.name for i in grp.inputs].index("crosshair on him"))
        return M
    rows = {k: [] for k in FIELDS}
    runs = []
    probe_check = {}                                         # {weapon: [(the probe's hit, the game's own hit)]} on every real rail and
    #                                                          lightning shot of a qualifying seat
    st = dict(frame=0, pend=None, prevq=None, run=None)

    def at_shot(env, rec):
        """inside the step, after _step_move: the view a shot leaving now has, the enemy's box where the game puts it; T3 by the game's
        own line and box test (nothing fired)"""
        p = st["pend"]
        st["pend"] = None
        if p is None:
            return
        E = M["E"]
        RG = E.RG
        n = env.n
        q = p["q"]
        idx = np.nonzero(q)[0]
        t3 = np.zeros(n, bool)
        if len(idx):
            e = np.array([int(env.others[s][0]) for s in idx], np.int64)
            eye = env._eye(rec.state_sub1)[idx].astype(np.float32)
            yr, pr = np.radians(np.asarray(rec.yaw_sub1, np.float64)[idx]), np.radians(np.asarray(env.pitch, np.float64)[idx])
            d = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
            end = env._shot_line(eye, d, E.W_RANGE[RG])[1]
            tb = np.asarray(rec.target_state, np.float32)[e, :3]
            duck = np.asarray(rec.target_duck, bool)[e]
            hit = np.asarray(env._seg_box(eye, end, tb, np.where(duck, E.TOP_DUCK, E.TOP)), bool)
            t3[idx] = hit
            chk = {}                                         # (the probe's own check, every real rail and lightning shot of a qualifying
            for w in (RG, E.LG):                             # seat that leaves this frame: the same line and box at the weapon's range)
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
            yerr = np.degrees((brg - yr + np.pi) % (2 * np.pi) - np.pi)
            perr = np.degrees(-np.arctan2(to[:, 2], flat) - pr)
            halfw = np.degrees(np.arctan2(15.0 * (np.abs(np.cos(brg)) + np.abs(np.sin(brg))), dist))
            halfh = np.degrees(np.arctan2(np.where(duck, 20.0, 28.0), dist))
            v = np.asarray(rec.target_state, np.float64)[e, 3:5]
            side = np.abs(v[:, 0] * to[:, 1] - v[:, 1] * to[:, 0]) / flat
            dyaw = (np.asarray(env.yaw, np.float64)[idx] - p["yaw0"][idx] + 180.0) % 360.0 - 180.0
            prevq = st["prevq"]
            track = prevq[idx] if prevq is not None else np.zeros(len(idx), bool)
            for k, val in (("dist", dist), ("t1", p["t1"][idx]), ("t2pre", p["t2pre"][idx]), ("t2aft", p["t2aft"][idx]), ("t3", hit),
                           ("yerr", yerr), ("perr", perr), ("halfw", halfw), ("halfh", halfh), ("side", side),
                           ("dyaw", np.where(track, np.abs(dyaw), np.nan))):
                rows[k].append(np.asarray(val, np.float32))
        run = st["run"] if st["run"] is not None else np.zeros(n, np.int64)
        on = q & t3
        for s in np.nonzero(~on & (run > 0))[0]:
            runs.append(int(run[s]))
        st["run"] = np.where(on, run + 1, 0)
        st["prevq"] = q.copy()

    real_frame = TS.TorchSeats.frame

    def frame(self, env, groups, clock=None, done=None):
        a = real_frame(self, env, groups, clock=clock, done=done)
        g_ = game_modules()
        GH, WR, RG, T1_COL = g_["GH"], g_["WR"], g_["E"].RG, g_["T1_COL"]
        if not getattr(env, "_rail_watch", False):
            real_shots = env._step_shots

            def step_shots(rec):
                at_shot(env, rec)
                h0 = np.asarray(env.seat_wc, np.float64)[:, :, 1].copy()
                out_ = real_shots(rec)
                for w, (who, hw) in (st.pop("check", None) or {}).items():   # (the probe's own check against the game's hits)
                    got = np.asarray(env.seat_wc, np.float64)[who, w, 1] > h0[who, w]
                    probe_check.setdefault(int(w), []).extend(zip(hw.tolist(), got.tolist()))
                return out_
            env._step_shots = step_shots
            env._rail_watch = True
        if frames and st["frame"] >= frames:
            raise Stop()
        st["frame"] += 1
        n = env.n
        alive = np.asarray(env.hp[:n]) > 0
        foe = np.array([int(env.others[s][0]) for s in range(n)], np.int64)
        q = np.asarray(env.wr_seen, bool)[:n] & alive & alive[foe]
        t1 = np.asarray(groups["enemy"], np.float32)[:n, T1_COL] > 0.5
        t2pre = np.asarray(env.wrows, np.float32)[:n, RG, WR.ON_POINT] > 0.5
        S = GH.HandState(env)
        dyaw, dpitch = GH.shot_view_change(S, a[:n, 3], a[:n, 4], a[:n, 9] == 1)
        t2aft = WR.after_turn(np.asarray(env.waim, np.float32)[:n, RG], dyaw, dpitch)[:, 4] > 0.5
        st["pend"] = dict(q=q, t1=t1, t2pre=t2pre, t2aft=t2aft, yaw0=np.asarray(env.yaw, np.float64).copy())
        return a
    TS.TorchSeats.frame = frame
    t = TS.Record(save)
    S_ = settings.read(gs)
    ss = seat_settings(t, S_)
    blk, _ = t.player_block()
    flat = {k: v for part in blk.values() for k, v in part.items()}
    job = dict(settings=gs, player=blk, map=mp, games=games, minutes=10.0, seed=seed, swap=False, he=save, opp=save,
               seat_settings=dict(he=ss, opp=ss), blocks=dict(he=flat, opp=flat), rounds=[float(t.round_secs)] * 2, pin=True)
    t0 = time.time()
    try:
        A.play(job)
    except Stop:
        pass
    if st["run"] is not None:
        runs.extend(int(x) for x in st["run"][st["run"] > 0])
    np.savez(out, runs=np.asarray(runs, np.int64), probe_rg=np.asarray(probe_check.get(int(M["E"].RG), []), bool).reshape(-1, 2),
             probe_lg=np.asarray(probe_check.get(int(M["E"].LG), []), bool).reshape(-1, 2), frames=st["frame"], secs=time.time() - t0, seats=2 * games,
             **{k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in rows.items()})


def _p(hit, flag):
    import numpy as np
    n = int(flag.sum())
    return dict(frames=n, p_hit=(round(float(hit[flag].mean()), 4) if n else None))


def _pct(x, qs=(25, 50, 75, 90)):
    import numpy as np
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(frames=0)
    v = np.percentile(x, qs)
    return dict(frames=int(len(x)), **{"p{}".format(q): round(float(u), 3) for q, u in zip(qs, v)})


def block(D, m):
    import numpy as np
    hit = D["t3"][m] > 0.5
    out = dict(frames=int(m.sum()))
    if not out["frames"]:
        return out
    out["t3_hit_available"] = dict(frames=out["frames"], share=round(float(hit.mean()), 4))
    for k, nm in (("t1", "T1 crosshair on him (seen place)"), ("t2pre", "T2 crosshair on the point (before the turn)"),
                  ("t2aft", "T2 crosshair on the point after the turn")):
        f = D[k][m] > 0.5
        out[nm] = dict(share_on=round(float(f.mean()), 4), **_p(hit, f), hit_when_off=_p(hit, ~f))
    out["true error left-right |deg|"] = _pct(np.abs(D["yerr"][m]))
    out["true error up-down |deg|"] = _pct(np.abs(D["perr"][m]))
    out["apparent half width deg"] = _pct(D["halfw"][m], (50,))
    out["apparent half height deg"] = _pct(D["halfh"][m], (50,))
    out["yaw change a frame while tracking |deg|"] = _pct(D["dyaw"][m], (50, 90))
    out["by sideways speed"] = {}
    for lo, hi, nm in SPEEDS:
        ms = m & (D["side"] >= lo) & (D["side"] < hi)
        h = D["t3"][ms] > 0.5
        r = dict(frames=int(ms.sum()), t3_share=(round(float(h.mean()), 4) if ms.any() else None))
        for k in ("t1", "t2pre", "t2aft"):
            r[k] = _p(h, D[k][ms] > 0.5)
        out["by sideways speed"][nm] = r
    return out


def runs_summary(r):
    import numpy as np
    if not len(r):
        return dict(runs=0)
    return dict(runs=int(len(r)), frames_in_runs=int(r.sum()), median=float(np.median(r)), mean=round(float(r.mean()), 3),
                share_1_frame=round(float((r == 1).mean()), 4), share_2_frames=round(float((r == 2).mean()), 4),
                share_3_frames=round(float((r == 3).mean()), 4), share_4_or_more=round(float((r >= 4).mean()), 4),
                share_of_hit_frames_in_runs_of_4_or_more=round(float(r[r >= 4].sum() / r.sum()), 4), p90=float(np.percentile(r, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--games", type=int, default=4, help="matches a map (one process a map)")
    ap.add_argument("--frames", type=int, default=0, help="frames a game to play; 0: every game whole")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--cores", default=",".join(str(c) for c in CORES))
    ap.add_argument("--work", default=None, help="folder for each map's raw records (npz)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "runs", "3.0e", "measure", "rail_triggers.json"))
    ap.add_argument("--one", nargs=3, default=None)
    a = ap.parse_args()
    cores = tuple(int(c) for c in a.cores.split(","))
    if a.one:
        return one(a.one[0], a.games, a.frames, int(a.one[1]), a.one[2], cores)
    pin(cores)
    C.setup()
    import numpy as np
    import tempfile
    work = a.work or tempfile.mkdtemp(prefix="railtrig_")
    os.makedirs(work, exist_ok=True)
    todo, run, res = a.maps.split(","), [], {}
    env_ = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    t0 = time.time()
    k = 0
    import psutil
    while todo or run:
        while todo and len(run) < a.procs:
            mp = todo.pop(0)
            k += 1
            o = os.path.join(work, mp + ".npz")
            p = subprocess.Popen([sys.executable, "-m", "tests.e30.measure_rail_triggers", "--games", str(a.games), "--frames", str(a.frames),
                                  "--cores", a.cores, "--one", mp, str(3000 + 7 * k), o], cwd=ROOT, env=env_,
                                 stdout=subprocess.DEVNULL, stderr=open(o + ".err", "w"), creationflags=C.child_flags())
            psutil.Process(p.pid).cpu_affinity(list(cores))
            run.append((mp, o, p))
        time.sleep(5)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                if os.path.exists(r[1]):
                    res[r[0]] = dict(np.load(r[1]))
                    print("{} done: {} frames, {:.0f} s".format(r[0], int(res[r[0]]["frames"]), float(res[r[0]]["secs"])), flush=True)
                else:
                    print("FAIL {}: {}".format(r[0], open(r[1] + ".err").read()[-2000:]), flush=True)
    D = {f: np.concatenate([v[f] for v in res.values()]) for f in FIELDS}
    R = np.concatenate([v["runs"] for v in res.values()])
    rep = dict(save="/".join(SAVE), settings="settings/game.toml with the save's block", maps=sorted(res), matches_a_map=a.games,
               frames_a_game=(a.frames or "whole games"), cores=list(cores), wall_seconds=round(time.time() - t0, 1),
               seat_frames_played=int(sum(int(v["frames"]) * int(v["seats"]) for v in res.values())),
               qualifying_seat_frames=int(len(D["dist"])))
    for key, nm in (("probe_rg", "rail"), ("probe_lg", "lightning")):
        P = np.concatenate([v[key].reshape(-1, 2) for v in res.values()])
        rep["probe check: his real {} shots on qualifying frames, the probe's line and box at the weapon's range".format(nm)] = dict(
            shots=int(len(P)), probe_equals_the_games_hit=int((P[:, 0] == P[:, 1]).sum()), games_hits=int(P[:, 1].sum()),
            probe_hits=int(P[:, 0].sum()))
    rep["overall"] = block(D, np.ones(len(D["dist"]), bool))
    rep["by distance"] = {nm: block(D, (D["dist"] >= lo) & (D["dist"] < hi)) for lo, hi, nm in BANDS}
    rep["T3 run lengths (consecutive frames with a hit available, a seat)"] = runs_summary(R)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
