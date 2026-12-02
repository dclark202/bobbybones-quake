"""2.3a's plays of the start in the simulator (2.2e's play22e.py / 2.2d's play22d.py: every seat played by the checks' player) under 2.3a's command
(train.cmd and aim2_env.cmd: aim4 for every seat, the command's delays), whole games only (RACE_P 0 and RDRILL_P 0 in these plays: the races are
never in the start's games; the checks never play one):
    pay <policy.pt> <out.json> [--maps ...] [--frames 4000] [--matches 16]
        CHANGE 10: the pay by term and by learner on the start's game frames (play22d's pay), for docs/runs/2.2/2.2d/win_scale.py
    hop <policy.pt> <out.json> [--maps ...] [--frames 2400] [--matches 16]
        CHANGE 9's cost at update 0 (PLAY_SET=AUTO_HOP=0 or 1): the start playing itself, every seat: speed on trips (the simulator's trip counters:
        on his way, nobody about) and the share over 320 and over 400, take-offs a seat-minute (from the floor, rising over 100 units a second), frags a
        seat-minute, big items (mega, red armor) a seat-minute, rocket and lightning gun hit rates
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3a/play23a.py {pay|hop} ...
    (PLAY_LIVE=<live.json> lays the start's live file over the command; PLAY_SET=NAME=v,... more)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PLAY_CMD", os.path.join(HERE, "train.cmd"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2.2", "2.2e"))
import play22e as P22E  # noqa: E402  (its make_env: the command's delays, no drill)
P = P22E.P                                                   # (play22d)


def make_env(mp, matches, seed, pol):
    E, env = P22E.make_env(mp, matches, seed, pol)
    if "RACE_P" in getattr(E, "LIVE_VARS", ()):              # (whole games only: no race)
        E.live_set({"RACE_P": "0"})
    print("play23a: RACE_P {} AUTO_HOP {}".format(getattr(E, "RACE_P", None), getattr(E, "AUTO_HOP", None)), flush=True)
    return E, env


P.make_env = make_env


def hop(a):
    P.setup()
    import test_suite as T
    now = P.full_names()
    S = dict(seat_frames=0, takeoffs=0, frags=0, mega=0, red=0, trip_frames=0, trip_speed=0.0, over_320=0, over_400=0, rl_shots=0, rl_hits=0, lg_shots=0,
             lg_hits=0, own_deaths=0)
    for mp in a.maps.split(","):
        pol = T.Policy(a.policy, seed=a.seed)
        idx = np.array([now.index(tuple(x_)) for x_ in pol.names])
        E, env = make_env(mp, a.matches, a.seed, pol)
        n = env.n
        obs = env.observe()
        h = pol.zeros(n)
        st0 = {k_: float(np.sum(env.stats.get(k_, 0))) for k_ in ("trip_frames", "trip_speed", "pace_frames", "rl_shots", "rl_hits", "lg_shots", "lg_hits")}
        sg0 = np.array(env.stats.get("self_game", np.zeros(5)), np.float64).copy()
        gr0 = np.asarray(env.state[:n, 6] > 0.5)
        hp0, ar0 = env.hp[:n].copy(), env.armor[:n].copy()
        for t in range(a.frames):
            act, h = P.frame(E, env, pol, obs, h, idx, mp)
            obs, r_, done, info = env.step(act)
            s = env.state[:n]
            gr1 = s[:, 6] > 0.5
            alive = env.hp[:n] > 0
            S["takeoffs"] += int((gr0 & ~gr1 & (s[:, 5] > 100.0) & alive).sum())
            gr0 = gr1
            died = np.zeros(n, bool)
            for e_ in info["events"]:
                died[int(e_["victim"])] = True
                if int(e_["killer"]) >= 0 and int(e_["killer"]) != int(e_["victim"]):
                    S["frags"] += 1
                else:
                    S["own_deaths"] += 1
            same = alive & ~died
            S["mega"] += int(((env.hp[:n] - hp0) >= 60)[same].sum())
            S["red"] += int(((env.armor[:n] - ar0) >= 75)[same].sum())
            hp0, ar0 = env.hp[:n].copy(), env.armor[:n].copy()
            S["seat_frames"] += int(alive.sum())
            d = np.asarray(done, bool)
            if d.any():
                pol.clear(h, d)
        st1 = {k_: float(np.sum(env.stats.get(k_, 0))) for k_ in st0}
        S["trip_frames"] += st1["trip_frames"] - st0["trip_frames"]
        S["trip_speed"] += st1["trip_speed"] - st0["trip_speed"]
        S["over_320"] += st1["pace_frames"] - st0["pace_frames"]
        S["over_400"] += float(np.array(env.stats.get("self_game", np.zeros(5)), np.float64)[4] - sg0[4])
        for k_ in ("rl_shots", "rl_hits", "lg_shots", "lg_hits"):
            S[k_] += st1[k_] - st0[k_]
        print("{}: seat-minutes so far {:.1f}".format(mp, S["seat_frames"] * E.DT / 60.0), flush=True)
    sm_ = S["seat_frames"] * 0.025 / 60.0
    out = dict(auto_hop=os.environ.get("AUTO_HOP"), seat_minutes=round(sm_, 1), maps=a.maps, frames=a.frames, matches=a.matches,
               trip_speed=round(S["trip_speed"] / max(1.0, S["trip_frames"]), 1), over_320=round(S["over_320"] / max(1.0, S["trip_frames"]), 4),
               over_400=round(S["over_400"] / max(1.0, S["trip_frames"]), 4), takeoffs_per_min=round(S["takeoffs"] / max(1e-9, sm_), 2),
               frags_per_seat_min=round(S["frags"] / max(1e-9, sm_), 3), big_items_per_seat_min=round((S["mega"] + S["red"]) / max(1e-9, sm_), 3),
               mega_per_seat_min=round(S["mega"] / max(1e-9, sm_), 3), red_per_seat_min=round(S["red"] / max(1e-9, sm_), 3),
               own_deaths_per_seat_min=round(S["own_deaths"] / max(1e-9, sm_), 3),
               rl_hit=round(S["rl_hits"] / max(1.0, S["rl_shots"]), 4), lg_hit=round(S["lg_hits"] / max(1.0, S["lg_shots"]), 4), raw=S)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k_: v_ for k_, v_ in out.items() if k_ != "raw"}), flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "hop":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("policy")
        ap.add_argument("out")
        ap.add_argument("--maps", default="bloodrun,aerowalk,campgrounds,toxicity")
        ap.add_argument("--frames", type=int, default=2400)
        ap.add_argument("--matches", type=int, default=16)
        ap.add_argument("--seed", type=int, default=61)
        hop(ap.parse_args())
        return
    P.main()


if __name__ == "__main__":
    main()
