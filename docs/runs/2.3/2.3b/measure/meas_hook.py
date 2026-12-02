"""2.3b measurements of 2.3a's fall: a hook on tools/duel_eval.py's game loop (BRANCH_HOOK=meas_hook, PYTHONPATH = this folder).
Reads and records only; the games are duel_eval's own. Two modes (MEAS_MODE):

  own   (test b) the item picker's travel-time change of 2.3a (RACE_OWN, the factors of RACE_GHOSTS' latest save) on HIS seats only:
        env.rc_own_factor returns 1 for the opponent's seats. Needs RACE=1 RACE_OWN=1 RACE_GHOSTS=<file> in the games' settings (RACE_P
        unset: no races). Records, his seats: the route travel-time inputs (7 items) and his chosen target's travel time, how many
        seat-frame values the factor changed and by how much.
  rec   (tests a and c) every frame, his seats: the playing network's hands' value v(zo) and v2(zo), the simulator's pay r and
        r_long, enemy in view, alive, his weapon; and on the SAME frames a shadow network (MEAS_SHADOW, a checkpoint) fed his exact
        inputs and side inputs with its own memory: both networks' probability of the rocket launcher key, of fire. The shadow
        never acts.
MEAS_OUT: a folder; each job writes <map>_<seed>_<swap>.npz there.
"""
import os

import numpy as np
import torch

MODE = os.environ.get("MEAS_MODE", "own")
OUT = os.environ.get("MEAS_OUT", ".")
RL = 0


def _softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


class Hook:
    def __init__(self, E, env, mp, seed, ev, od):
        self.E, self.env, self.mp, self.seed = E, env, mp, seed
        self.ev, self.od = np.asarray(ev), np.asarray(od)
        self.swap = int(self.ev[0] % 2 == 1)
        n = env.n
        self.he = np.zeros(n, bool)
        self.he[self.ev] = True
        os.makedirs(OUT, exist_ok=True)
        if MODE == "own":
            self._own_setup()
        else:
            self._rec_setup()

    # ---------------------------------------------------------------- test b
    def _own_setup(self):
        env = self.env
        orig = env.rc_own_factor
        self.cur_pos = None
        self.n_route = np.zeros(2)          # route inputs (seat-frame x item) of his seats: all, changed
        self.f_route = []                   # factors where changed (sampled)
        self.n_int = np.zeros(2)            # his chosen target's travel time: all calls on his seats, changed
        self.f_int = []
        self.calls = 0
        hook = self
        o_routes, o_intent = env._routes, env._intent

        def routes(pos, rot):
            hook.cur_pos, hook.cur_kind = pos, "routes"
            return o_routes(pos, rot)

        def intent(pos, rot, known, seen_t):
            hook.cur_pos, hook.cur_kind = pos, "intent"
            return o_intent(pos, rot, known, seen_t)

        def factor(rows, pos):
            out = np.asarray(orig(rows, pos), np.float64).copy()
            P = hook.cur_pos
            pos = np.asarray(pos)
            if P is not None and len(pos) == len(P):
                who = np.arange(len(pos))
            else:                                       # (a subset of the seats: matched by their place)
                key = {np.asarray(P[i], np.float32).tobytes(): i for i in range(len(P))} if P is not None else {}
                who = np.array([key.get(np.asarray(p_, np.float32).tobytes(), -1) for p_ in pos], np.int64)
            mine = (who >= 0) & hook.he[np.maximum(who, 0)]
            out[~mine] = 1.0
            ch = mine & (out != 1.0)
            if hook.cur_kind == "routes":
                hook.n_route += (mine.sum(), ch.sum())
                if ch.any() and len(hook.f_route) < 400000:
                    hook.f_route.extend(out[ch].tolist())
            else:
                hook.n_int += (mine.sum(), ch.sum())
                if ch.any() and len(hook.f_int) < 400000:
                    hook.f_int.extend(out[ch].tolist())
            hook.calls += 1
            return out

        env._routes, env._intent, env.rc_own_factor = routes, intent, factor

    # ---------------------------------------------------------------- tests a and c
    def _rec_setup(self):
        import test_suite as T
        self.T = T
        sh = os.environ.get("MEAS_SHADOW")
        self.shadow = T.Policy(sh, seed=7) if sh else None
        self.sh_h = self.shadow.zeros(len(self.ev)) if sh else None
        if self.shadow is not None:
            self.shadow.rng = np.random.default_rng(self.seed + 5)
            if hasattr(self.shadow, "set_maps"):
                self.shadow.set_maps(self.mp)
            if hasattr(self.shadow, "ins_map"):
                self.shadow.ins_map = self.mp
        self.he_pol = None
        self.expect = False
        self.rec = {k: [] for k in ("v", "v2", "vis", "alive", "w", "own_rl", "p_rl", "p_fire", "sp_rl", "sp_fire", "sv")}
        self.r, self.rl = [], []
        hook = self
        orig_act = T.Policy.act
        self.orig_act = orig_act

        def act(pol, obs, h, *args, **kw):
            out = orig_act(pol, obs, h, *args, **kw)
            if hook.expect:                              # his seats' act(): the first call of the frame
                hook.expect = False
                hook.he_pol = pol
                hook._after_he(pol, obs, args, kw)
            return out

        T.Policy.act = act
        self.vW = self.v2W = None

    def _heads(self, pol, path_attr):
        """the value outputs' weights of a numpy Policy (from its checkpoint)"""
        ck = torch.load(path_attr, map_location="cpu", weights_only=False)
        m = ck["model"]
        v = (m["v.weight"].numpy().astype(np.float32), m["v.bias"].numpy().astype(np.float32))
        v2 = (m["v2.weight"].numpy().astype(np.float32), m["v2.bias"].numpy().astype(np.float32)) if "v2.weight" in m else None
        return v, v2

    def _probs(self, pol):
        lg = np.asarray(pol.last_logits, np.float32)
        d = [int(x) for x in pol.dims]
        f0, w0 = int(np.sum(d[:5])), int(np.sum(d[:6]))
        pf = _softmax(lg[:, f0:f0 + d[5]])[:, 1]                 # fire: 1 = pressed
        pw = _softmax(lg[:, w0:w0 + d[6]])[:, 1 + RL]            # the weapon key: 0 keep, then 1 + the weapon's index
        return pw, pf

    def _after_he(self, pol, obs, args, kw):
        if self.vW is None:
            p_ = os.environ.get("MEAS_PLAY")
            self.vW, self.v2W = self._heads(pol, p_)
        zo = np.asarray(pol.last_zo, np.float32)
        v = zo @ self.vW[0].T + self.vW[1]
        v2 = zo @ self.v2W[0].T + self.v2W[1] if self.v2W is not None else np.zeros((len(zo), 2), np.float32)
        pw, pf = self._probs(pol)
        env = self.env
        ev = self.ev
        self.rec["v"].append(v[:, 0].astype(np.float32))
        self.rec["v2"].append(v2.astype(np.float32))
        self.rec["vis"].append(np.asarray(env.visible, bool)[ev].copy())
        self.rec["alive"].append((env.hp[ev] > 0).copy())
        self.rec["w"].append(np.asarray(env.weapon)[ev].astype(np.int8).copy())
        own_ = np.asarray(env.has)[ev, self.E.RL] & (np.asarray(env.ammo)[ev, self.E.RL] > 0)
        self.rec["own_rl"].append(own_.copy())
        self.rec["p_rl"].append(pw.astype(np.float32))
        self.rec["p_fire"].append(pf.astype(np.float32))
        if self.shadow is not None:                              # the same inputs and side inputs, its own memory and draws
            _, self.sh_h = self.orig_act(self.shadow, obs, self.sh_h, *args, **kw)
            sw, sf = self._probs(self.shadow)
            zs = np.asarray(self.shadow.last_zo, np.float32)
            if not hasattr(self, "svW"):
                self.svW, _ = self._heads(self.shadow, os.environ.get("MEAS_SHADOW"))
            self.rec["sp_rl"].append(sw.astype(np.float32))
            self.rec["sp_fire"].append(sf.astype(np.float32))
            self.rec["sv"].append((zs @ self.svW[0].T + self.svW[1])[:, 0].astype(np.float32))

    # ---------------------------------------------------------------- the loop's calls
    def top(self, t, obs, h, h2):
        if MODE == "rec":
            self.expect = True

    def after(self, t, r, info):
        if MODE == "rec":
            r = np.asarray(r)
            self.r.append((r[self.ev] if r.ndim == 1 else r[self.ev, 0]).astype(np.float32))
            rl_ = info.get("r_long")
            self.rl.append(np.asarray(rl_)[self.ev].astype(np.float32) if rl_ is not None else np.zeros(len(self.ev), np.float32))

    def end(self):
        f = os.path.join(OUT, "{}_{}_{}.npz".format(self.mp, self.seed, self.swap))
        if MODE == "own":
            np.savez_compressed(f, n_route=self.n_route, f_route=np.asarray(self.f_route, np.float32), n_int=self.n_int,
                                f_int=np.asarray(self.f_int, np.float32), calls=self.calls)
        else:
            d = {k: np.stack(v) for k, v in self.rec.items() if v}
            d["r"], d["rl"] = np.stack(self.r), np.stack(self.rl)
            np.savez_compressed(f, **d)
