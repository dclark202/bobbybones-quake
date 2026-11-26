"""2.3c nav23, an experiment on Aerowalk's red armor (not a fix): nav23_hook, and before every policy step the travel-time inputs that read
0 where there is NO way set to the cap (2.0 = "20 s or more") for the network's seats:
  routes | <item>: travel time  (INPUTS.csv 326-332)  where the item has no way in the field his games use (the alt fields, as _routes)
  intention | chosen way: travel time (440)            where his intention names an item and that item has no way from where he stands
The simulator's own numbers and its pay are untouched (the hook edits only the array the network reads this frame). This asks: does the
item picker choose a target it has no way to because "no way" reads as "0 s away" (the same as standing on it)?
BRANCH_HOOK=nav23_noway_hook, PYTHONPATH = this folder and ../measure."""
import numpy as np

import nav23_hook

ROUTE_COL0, INTENT_COL = 326, 440


class Hook(nav23_hook.Hook):
    def __init__(self, E, env, mp, seed, ev, od):
        super().__init__(E, env, mp, seed, ev, od)
        self.cnt = np.zeros(3)                               # frames x seats seen, route inputs set, intention inputs set

    def top(self, t, obs, h, h2):
        super().top(t, obs, h, h2)
        env, E = self.env, self.E
        R = env.route
        if R is None or obs is None:
            return
        n = env.n
        pos = np.asarray(env.state[:n, :3], np.float32)
        node = R.locate(pos)
        alt = env._alt()
        self.cnt[0] += n
        for gi, lab in enumerate(env.route_goal):
            if env.route_goal.index(lab) != gi:              # (NEAREST: the first of a kind's row only, as the input's own first write)
                continue
            tt = R.T[gi, node]
            for m_, X_ in alt:
                tt = np.where(m_, X_.T[gi, node], tt)
            others = [g_ for g_, l_ in enumerate(env.route_goal) if l_ == lab and g_ != gi]
            none_ = tt >= 1e8
            for g_ in others:                               # (another item of the kind with a way: the input shows that one)
                t2 = R.T[g_, node]
                for m_, X_ in alt:
                    t2 = np.where(m_, X_.T[g_, node], t2)
                none_ &= t2 >= 1e8
            c = ROUTE_COL0 + E.ROUTE_ITEMS.index(lab)
            w = none_ & (np.asarray(obs[:n, c]) == 0)
            obs[:n, c] = np.where(w, 2.0, obs[:n, c])
            self.cnt[1] += float(w.sum())
        k = np.asarray(env.intent[:n], np.int64)
        gi = env._trip_goal(k, node)
        for m_, X_ in alt:
            gi[m_] = env._trip_goal(k[m_], node[m_], X_, who=np.nonzero(m_)[0])
        g = np.maximum(gi, 0)
        tt = R.T[g, node]
        for m_, X_ in alt:
            tt = np.where(m_, X_.T[g, node], tt)
        w = (gi >= 0) & (tt >= 1e8) & (k >= 1) & (k < E.EN_INTENT) & (np.asarray(obs[:n, INTENT_COL]) == 0)
        obs[:n, INTENT_COL] = np.where(w, 2.0, obs[:n, INTENT_COL])
        self.cnt[2] += float(w.sum())

    def end(self):
        super().end()
        import json
        import os
        with open(os.path.join(nav23_hook.OUT, "{}_{}_{}_noway.json".format(self.mp, self.seed, self.swap)), "w") as fh:
            json.dump(dict(seat_frames=self.cnt[0], route_inputs_set=self.cnt[1], intention_inputs_set=self.cnt[2]), fh)
