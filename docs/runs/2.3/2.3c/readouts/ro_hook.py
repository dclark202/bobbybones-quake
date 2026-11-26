"""2.3c change 5, the readouts' calibration: a hook on tools/duel_eval.py's game loop (BRANCH_HOOK=ro_hook, PYTHONPATH = this folder).
Reads only; the games are duel_eval's own. For every seat it records, at every tick of the brain (every 8 frames, the trainer's tracker rows
are a subset of these: every second tick), the tracker's 18 outputs (head2.trk, sim/tracker.py, its input built as the trainer's
tracker_.inp: the brain's state after the frame and the frame's normalised inputs at the layout's obs_cols, rounded to half precision) and
the stale aux head "fight" (aux.fight: 3 logits neither / frag / fragged + damage) on the hands' memory after the frame; and every frame,
from info["aux"] after each step, what the labels are made of (died, frag, fragged, enemy in view, enemy alive, fo_win, fo_lose,
damage dealt and taken). Writes <RO_OUT>/<map>_<seed>_<swap>.npz at the job's end. The labels are made afterwards by ro_analyze.py.

Frame f: the obs of frame f (before step f), the act of frame f, step f. top(f + 1) sees the memory after the act of frame f: the row of
frame f is made there, from the obs kept at top(f)."""
import os
import sys

import numpy as np

OUT = os.environ.get("RO_OUT", ".")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import tracker as tracker_  # noqa: E402  (numpy at its top level)

ACOLS = ("died", "frag", "fragged", "en_in_view", "en_alive", "fo_win", "fo_lose", "fo_ok", "dmg_dealt", "dmg_taken")


class Hook:
    def __init__(self, E, env, mp, seed, ev, od):
        fr = sys._getframe(1).f_locals                     # duel_eval.play's own: the two Policy objects and their input lists
        self.pols = [(np.asarray(ev), fr["pol"], np.asarray(fr["idx"])), (np.asarray(od), fr["opp_pol"], np.asarray(fr["opp_idx"]))]
        self.E, self.env, self.mp, self.seed = E, env, mp, seed
        self.swap = int(np.asarray(ev)[0] % 2 == 1)
        self.n = env.n
        import torch
        ck = torch.load(os.environ["RO_POLICY"], weights_only=False, map_location="cpu")   # (both seats play this one file)
        sd = {k: v.cpu().numpy() for k, v in ck["model"].items()}
        self.L = ck["head2"]["trk22"]
        self.PW = tracker_.np_params(sd, prefix="head2.trk.")
        assert self.PW is not None
        self.AW, self.AB = sd["aux.fight.weight"].astype(np.float32), sd["aux.fight.bias"].astype(np.float32)
        for _, p_, _ in self.pols:
            assert p_.brain_at is not None and p_.slow is None and p_.head is None, "brain stepped, no slow memory, no v0.4 head"
        self.Hb = int(self.pols[0][1].brainP["H"])
        self.K = int(self.pols[0][1].brainP["K"])
        self.H = int(self.pols[0][1].H)
        assert self.AW.shape[1] == self.H
        self.C = {k: list(E.AUX_COLS).index(k) for k in ACOLS}
        self.prev_obs = None
        self.frames = []                                   # per step: [n, len(ACOLS)] float32 (info["aux"] after the step)
        self.rows_f, self.rows_trk, self.rows_aux, self.rows_gv = [], [], [], []
        self.t = 0
        os.makedirs(OUT, exist_ok=True)

    def top(self, t, obs, h, h2):
        if self.prev_obs is not None:                      # the row of frame t - 1: the memory after its act
            trk = np.zeros((self.n, len(tracker_.OUTS)), np.float32)
            axo = np.zeros((self.n, 4), np.float32)
            gv = np.zeros(self.n, np.int64)
            for (seats, pol, idx), hs in zip(self.pols, (h, h2)):
                ob = self.prev_obs[seats][:, idx]
                if ob.shape[1] > len(pol.mean):
                    ob = ob[:, :len(pol.mean)]
                x = pol.norm(ob)
                hb = hs[:, pol.brain_at:]
                s = hb[:, :self.Hb].astype(np.float32)
                gv[seats] = np.round(hb[:, 3 * self.Hb + 1]).astype(np.int64)
                trk[seats] = tracker_.np_forward(self.PW, tracker_.np_inp(self.L, s, x))
                axo[seats] = hs[:, :self.H].astype(np.float32) @ self.AW.T + self.AB
            tk = (gv % self.K == 0) & (gv > 0)
            if tk.all():                                   # (every seat ticks on the same frames here: one clock from the game's start)
                self.rows_f.append(t - 1)
                self.rows_trk.append(trk)
                self.rows_aux.append(axo)
                self.rows_gv.append(gv)
            elif tk.any():
                raise RuntimeError("seats tick on different frames: {}".format(gv))
        self.prev_obs = np.array(obs, copy=True)

    def after(self, t, r, info):
        self.t = t + 1
        A = np.asarray(info["aux"], np.float32)
        self.frames.append(A[:, [self.C[k] for k in ACOLS]].copy())

    def end(self):
        fn = os.path.join(OUT, "{}_{}_{}.npz".format(self.mp, self.seed, self.swap))
        np.savez_compressed(fn, post=np.stack(self.frames).astype(np.float32), rows_f=np.asarray(self.rows_f, np.int64),
                            trk=np.stack(self.rows_trk).astype(np.float32), aux=np.stack(self.rows_aux).astype(np.float32),
                            gv=np.stack(self.rows_gv), acols=np.asarray(ACOLS), outs=np.asarray(tracker_.OUTS), frames=self.t,
                            mp=self.mp, seed=self.seed, swap=self.swap, dt=float(self.E.DT), fight_d=int(self.E.FIGHT_D))
