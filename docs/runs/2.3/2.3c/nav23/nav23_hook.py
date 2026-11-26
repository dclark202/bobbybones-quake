"""2.3c nav23: a hook on tools/duel_eval.py's game loop (BRANCH_HOOK=nav23_hook, PYTHONPATH = this folder and ../measure). Reads only.
It is m23c_hook (the counters, the stuck cells) plus samples of the seats while they are stuck (the simulator's STUCK_LOG spell: env.st_in,
alive): every 4th frame, where they stand, their speed, on the floor or not, their yaw, their target row, whether there is a way, their
legs (the switch, whether the movement network moved them), the keys of the frame (forward/back, left/right, jump/crouch, turn) after the
legs, and the next point of the way (the field his games use) toward the target. Written at the job's end beside the m23c file as
<map>_<seed>_<swap>_stuck.npz."""
import os

import numpy as np

import m23c_hook

OUT = os.environ.get("MEAS_OUT", ".")


class Hook(m23c_hook.Hook):
    def __init__(self, E, env, mp, seed, ev, od):
        super().__init__(E, env, mp, seed, ev, od)
        self.rows = []
        self.a = None

    def act(self, t, obs, a):
        self.a = np.array(a[:, :4], np.int64).copy()          # (his choice; LEGS replaces it inside step(): read again after)

    def after(self, t, r, info):
        super().after(t, r, info)
        env = self.env
        if t % 4 or not hasattr(env, "st_in"):
            return
        n = env.n
        alive = np.asarray(env.hp[:n] > 0, bool)
        if not hasattr(self, "nw"):                          # every 4th frame alive: by intention, [frames, frames with no way to its target]
            self.nw = np.zeros((len(self.E.INTENTS), 2))
        it_ = np.asarray(env.intent[:n], np.int64)
        ok_ = alive & (it_ >= 0) & (it_ < len(self.E.INTENTS)) & (np.asarray(env.st_g[:n]) >= 0)
        nowy_ = ok_ & (np.asarray(env.st_best[:n]) >= 1e8)
        np.add.at(self.nw[:, 0], it_[ok_], 1.0)
        np.add.at(self.nw[:, 1], it_[nowy_], 1.0)
        st = np.asarray(env.st_in[:n], bool) & alive
        if not st.any():
            return
        R = env.route
        s = np.asarray(env.state[:n], np.float64)
        node = np.asarray(R.locate(env.state[:n, :3]), np.int64)
        g = np.asarray(env.st_g[:n], np.int64)
        alt = env._alt()
        nx = np.full(n, -1, np.int64)
        tt = np.full(n, 1e9)
        for i in np.nonzero(st)[0]:
            X = R
            for m_, X_ in alt:
                if m_[i]:
                    X = X_
            if g[i] >= 0:
                nx[i] = int(X.next[g[i], node[i]])
                tt[i] = float(X.T[g[i], node[i]])
        for i in np.nonzero(st)[0]:
            npos = R.nodes[nx[i]] if nx[i] >= 0 else np.full(3, np.nan)
            self.rows.append([t, i, *s[i, :3], *s[i, 3:6], s[i, 6], float(env.yaw[i]), int(env.intent[i]), int(g[i]), tt[i],
                              int(bool(env.legs[i])), int(bool(env.legs_on[i])), *(self.a[i] if self.a is not None else (-1,) * 4),
                              int(node[i]), int(nx[i]), *npos])

    def end(self):
        super().end()
        cols = ["t", "seat", "x", "y", "z", "vx", "vy", "vz", "ground", "yaw", "intent", "g", "T", "legs", "legs_on", "k0", "k1", "k2", "k3",
                "node", "next", "nx", "ny", "nz"]
        fn = os.path.join(OUT, "{}_{}_{}_stuck.npz".format(self.mp, self.seed, self.swap))
        np.savez_compressed(fn, cols=np.array(cols), rows=np.array(self.rows, np.float64).reshape(-1, len(cols)),
                            nw=getattr(self, "nw", np.zeros((len(self.E.INTENTS), 2))), dt4=4.0 * float(self.E.DT))
