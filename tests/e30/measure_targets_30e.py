"""(3.0e, card 17) His target scores for the rocket launcher, the railgun and the lightning gun on 3.0d's end, read at his target
readings in ordinary games, and the lift of the railgun target's bias for 3.0e's start. Feeds the decision: by how much is the railgun
target's score below the rocket launcher's before the pull, and what bias lift makes their averages equal (the start's one-time lift,
teacher/train/make_start_30e.py --rg-lift)?

    python -m tests.e30.measure_targets_30e [--maps all] [--frames 3000] [--games 4] [--jobs 5] [--out <json>]

3.0d's end (data/runs/duel_gru_3_0d/keep/policy_end_30d.pt) plays itself in the checks' arena as it is (checks/arena.py play(): whole
games, each side under its own saved block, the checks' one player checks/torch_seats.py), each map a process, below normal, no
window; the first --frames frames of each game. On every frame, every seat: his target scores as his network gives them before the
pull (Policy.step's: the hands' output layer pi, k x 0 + its own scores and the item picker's add, the holding places' mask), split
into the output layer's weights' part (pi.weight's target rows x his memory), its bias (pi.bias's target rows) and the rest (the item
picker's add: head2's target scores x its add, and its bias); the pull's add (pull_g x log(max(the plan's odds, its floor)), the checks'
own pull_vec). A target reading: a frame on which the game read his target (env.intent_live after the step); its target the one the
game took (env.intent). Reported per map and in all, for "RL", "RG", "LG": the mean of each part over his readings, each target's share
of the readings, and the lift: the rocket launcher's mean score before the pull less the railgun's, on the same readings (its standard
error from the per-reading differences)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVE = ("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
TARGETS = ("RL", "RG", "LG")


class Stop(Exception):
    pass


def one(mp, games, frames, seed, out):
    save = os.path.join(C.setup(), *SAVE)
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    gs = settings.DEFAULT
    settings.use(gs)
    import duel_env_ffa as E
    from checks import arena as A
    from checks import torch_seats as TS
    from checks.run import seat_settings
    from teacher import torch_policy as TP
    I = [E.INTENTS.index(t) for t in TARGETS]
    rec = []                                                 # per frame: [n seats, 3 targets, (score, weights, bias, pull)]
    live = []                                                # per frame: (intent_live [n], intent [n])
    cur = {}
    real_pull = TS.head2_.pull_vec

    def pull_vec(*a, **k):
        v = real_pull(*a, **k)
        cur["pull"] = v
        return v
    TS.head2_.pull_vec = pull_vec
    real_pre = TS.TorchSide.pre

    def pre(self, obs, xl, pose, zmap, kf, absent):
        net = self.net
        real_step = net.step

        def step(x, h, **kw):
            lg, v, h2 = real_step(x, h, **kw)
            cur["lg"], cur["h"] = lg.detach().float(), h2.detach().float()
            return lg, v, h2
        net.step = step
        cur.pop("pull", None)
        try:
            out_ = real_pre(self, obs, xl, pose, zmap, kf, absent)
        finally:
            del net.step
        rows = [TP.HD_I0 + i for i in I]
        lg, h = cur["lg"], cur["h"]
        with torch.no_grad():
            w = h @ net.pi.weight[rows].float().T
            b = net.pi.bias[rows].float()[None, :].expand_as(w)
        pull = cur["pull"][:, I].float() if "pull" in cur else torch.zeros_like(w)
        cur.setdefault("sides", []).append(torch.stack([lg[:, rows], w, b, pull], -1).cpu().numpy())
        return out_
    TS.TorchSide.pre = pre
    real_env_step = E.DuelEnv.step

    def env_step(self, a):
        o = real_env_step(self, a)
        if "sides" in cur and len(cur["sides"]) == 2:
            he, op = cur.pop("sides")                       # (he: the even seats, the opponent: the odd; swap off)
            fr = np.empty((self.n,) + he.shape[1:], np.float64)
            fr[0::2], fr[1::2] = he, op
            rec.append(fr)
            live.append((np.asarray(self.intent_live, bool).copy(), np.asarray(self.intent, np.int64).copy()))
            if len(rec) >= frames:
                raise Stop()
        else:
            cur.pop("sides", None)
        return o
    E.DuelEnv.step = env_step
    from checks.torch_seats import Record
    S = settings.read(gs)
    t = Record(save)
    ss = seat_settings(t, S)
    blk, _ = t.player_block()
    flat = {k: v for p in blk.values() for k, v in p.items()}
    job = dict(settings=gs, player=None, map=mp, games=games, minutes=10.0, seed=seed, swap=False, he=save, opp=save,
               seat_settings=dict(he=ss, opp=ss), blocks=dict(he=flat, opp=flat), rounds=[float(t.round_secs)] * 2, pin=True)
    t0 = time.time()
    try:
        A.play(job)
    except Stop:
        pass
    R = np.stack(rec, 0)                                     # [frames, seats, 3, 4]
    L = np.stack([x[0] for x in live], 0)
    T = np.stack([x[1] for x in live], 0)
    sel = L                                                  # (his readings: the frames the game read his target)
    np.savez(out, parts=R[sel], taken=T[sel], secs=time.time() - t0)


def summary(parts, taken):
    import numpy as np
    import duel_env_ffa as E
    I = [E.INTENTS.index(t) for t in TARGETS]
    n = len(parts)
    out = dict(readings=int(n))
    for j, t in enumerate(TARGETS):
        s, w, b, p = (parts[:, j, k] for k in range(4))
        out[t] = dict(score_before_pull=round(float(s.mean()), 4), pull=round(float(p.mean()), 4), bias=round(float(b.mean()), 4),
                      weights_part=round(float(w.mean()), 4), item_picker_part=round(float((s - w - b).mean()), 4),
                      score_with_pull=round(float((s + p).mean()), 4), share_of_readings=round(float((taken == I[j]).mean()), 4))
    d = parts[:, 0, 0] - parts[:, 1, 0]
    out["lift_rg"] = dict(value=float(d.mean()), standard_error=float(d.std() / max(1.0, np.sqrt(n))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--one", nargs=3, default=None)
    a = ap.parse_args()
    if a.one:
        return one(a.one[0], a.games, a.frames, int(a.one[1]), a.one[2])
    C.setup()
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    tmp = tempfile.mkdtemp(prefix="targets30e_")
    todo, run, res = a.maps.split(","), [], {}
    k = 0
    while todo or run:
        while todo and len(run) < a.jobs:
            mp = todo.pop(0)
            k += 1
            o = os.path.join(tmp, mp + ".npz")
            run.append((mp, o, subprocess.Popen([sys.executable, "-m", "tests.e30.measure_targets_30e", "--frames", str(a.frames), "--games",
                                                 str(a.games), "--one", mp, str(2000 + k), o], cwd=ROOT,
                                                stdout=subprocess.DEVNULL, stderr=open(o + ".err", "w"), creationflags=C.child_flags())))
        time.sleep(2)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                if os.path.exists(r[1]):
                    z = np.load(r[1])
                    res[r[0]] = (z["parts"], z["taken"])
                else:
                    print("FAIL {}: {}".format(r[0], open(r[1] + ".err").read()[-1500:]), flush=True)
    rep = dict(save="/".join(SAVE), frames_per_game=a.frames, games_per_map=a.games,
               by_map={mp: summary(*v) for mp, v in sorted(res.items())})
    P = np.concatenate([v[0] for v in res.values()])
    Tk = np.concatenate([v[1] for v in res.values()])
    rep["all"] = summary(P, Tk)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
