"""2.3c measurements M1-M3: a hook on tools/duel_eval.py's game loop (BRANCH_HOOK=m23c_hook, PYTHONPATH = this folder). Reads only; the
games are duel_eval's own. The counting itself is the simulator's (EASY_LOG=1 STUCK_LOG=1 in the games' settings: sim/duel_env.py); this
hook adds the frags and deaths of every seat and writes, at the job's end, <MEAS_OUT>/<map>_<seed>_<swap>.json: the counters, the stuck
cells, the map's items and teleporters (for naming places)."""
import json
import os

import numpy as np

OUT = os.environ.get("MEAS_OUT", ".")
KEYS = ("ez_pass", "ez_pick", "ez_big", "ez_dmg", "st_stuck", "st_tele", "sm_pass", "pick_by", "item_pt")


class Hook:
    def __init__(self, E, env, mp, seed, ev, od):
        self.E, self.env, self.mp, self.seed = E, env, mp, seed
        self.swap = int(np.asarray(ev)[0] % 2 == 1)
        self.n = env.n
        self.frags = np.zeros(self.n)
        self.deaths = np.zeros(self.n)
        self.suicides = np.zeros(self.n)
        self.t = 0
        os.makedirs(OUT, exist_ok=True)
        self.sm0 = {k: np.array(env.stats[k], np.float64).copy() for k in ("sm_pass", "pick_by", "item_pt") if k in env.stats}

    def top(self, t, obs, h, h2):
        pass

    def after(self, t, r, info):
        self.t = t + 1
        for e in info["events"]:
            v, k = int(e["victim"]), int(e["killer"])
            self.deaths[v] += 1
            if k >= 0 and k != v:
                self.frags[k] += 1
            else:
                self.suicides[v] += 1

    def end(self):
        env, E = self.env, self.E
        out = dict(map=self.mp, seed=self.seed, swap=self.swap, frames=self.t, seats=self.n, dt=float(E.DT),
                   frags=float(self.frags.sum()), deaths=float(self.deaths.sum()), suicides=float(self.suicides.sum()),
                   ez_kinds=list(E.EZ_KINDS), ez_vars=[list(v) for v in E.EZ_VARS], ez_cols=list(E.EZ_COLS) + ["opened while truly gone"],
                   st_cols=list(E.ST_COLS), intents=list(E.INTENTS))
        for k in KEYS:
            if k in env.stats:
                v = np.array(env.stats[k], np.float64)
                if k in self.sm0:
                    v = v - self.sm0[k]
                out[k] = v.tolist()
        out["st_cells"] = {"{},{},{}".format(*c): v.tolist() for c, v in getattr(env, "st_cells", {}).items()}
        out["tele_in"] = np.asarray(env.tele_in).tolist()
        out["tele_out"] = np.asarray(env.tele_out).tolist()
        labs = []
        for k_, d_ in enumerate(env.item_def):
            labs.append([d_[0], int(d_[1]) if d_[0] in ("wp", "am") else float(d_[1]), d_[4] or "", [round(float(x), 1) for x in env.item_pos[k_]]])
        out["items"] = labs
        out["route_goal"] = list(env.route_goal)
        out["hold_pos"] = (np.asarray(env.route.goals[len(env.route_goal):]).tolist() if env.route is not None else [])
        fn = os.path.join(OUT, "{}_{}_{}.json".format(self.mp, self.seed, self.swap))
        with open(fn, "w") as fh:
            json.dump(out, fh)
