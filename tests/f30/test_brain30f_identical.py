"""(3.0f S4b; CLAUDE.md rule 20, "off = identical") The brain's new readouts and inputs, the item picker's and the fight lever's new inputs,
each at zero, change no old output: 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt) and 3.0e's end (data/runs/duel_gru_3_0e/
policy.pt), each loaded as it is and loaded into its widened layout (teacher/ahead.py layout30f, teacher/belief.py layout30f, teacher/
tracker.py layout30f, teacher/head2_np.py layout30f, teacher/fightnet.py layout30f; the file's own weights, the new ones made by
teacher/policy_check.py FILL), are fed the same frames of a real game: every old output equal to the bit while the new inputs carry
non-zero numbers. Feeds the decision: may stage S6 make 3.0f's start save by widening 3.0d's end, the start playing as 3.0d's end?

    python -m tests.f30.test_brain30f_identical [--frames 2000] [--map bloodrun]

Compared on every frame (the brain's memory runs every frame, the readouts at its ticks, every 8th frame): the brain's state (State.frame,
the shot count given from the game's fr_shot); at each tick the readout ahead's 42 outputs, track's and track_z's, the tracker's 18, the
item picker's GRU input (pre) and its state after the tick (u with the item facts given), the fight lever's two outputs (its inputs from
the frame, the fight facts given). And over the whole run the learner's path: belief.seq over the frames (the shot counts given) against
the old, the ahead and track readouts on its states."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVES = (("3.0d's end", os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")),
         ("3.0e's end", os.path.join("data", "runs", "duel_gru_3_0e", "policy.pt")))


def widen(ck):
    """the save with every 3.0f S4b layout (its weights unchanged)"""
    from teacher import ahead as ahead_
    from teacher import belief as belief_
    from teacher import fightnet as fightnet_
    from teacher import head2_np as h2np
    from teacher import tracker as tracker_
    import copy
    w = dict(ck)
    w["ahead"] = ahead_.layout30f(ck["ahead"])
    w["belief"] = belief_.layout30f(ck["belief"])
    h2 = h2np.layout30f(ck["head2"], ck["input_names"])
    h2["trk22"] = tracker_.layout30f(ck["head2"]["trk22"])
    w["head2"] = h2
    f = copy.copy(ck["fight22"])
    f["layout"] = fightnet_.layout30f(ck["fight22"]["layout"], ck["input_names"])
    w["fight22"] = f
    return w


def run(label, path, mp, frames, seed):
    import numpy as np
    import torch
    import duel_env_ffa as E
    from teacher import belief as belief_
    from teacher import fightnet as fightnet_
    from teacher import head2 as head2_
    from teacher import policy_check as PC
    from teacher import tracker as tracker_
    from teacher.train import save30
    ck = torch.load(path, weights_only=False, map_location="cpu")
    old, _, _ = PC.load(ck)
    ckw = widen(ck)
    new = PC.net_of(ckw)
    PC.load_net(new, ck["model"])
    sd_new = new.state_dict()
    held = [k for k in sd_new if k.startswith(tuple(PC.PARTS[p] for p in PC.parts_30f(new)))]
    C.check(len(PC.parts_30f(new)) == 4 and len(held) == 8,
            "{}: the widened network holds the four new parts ({}), {} new tensors, made by FILL".format(label, PC.parts_30f(new), len(held)))
    same_old = all(torch.equal(sd_new[k], v) for k, v in old.state_dict().items())
    C.check(same_old, "{}: every weight of the file loaded into the widened network unchanged".format(label))
    old.eval()
    new.eval()
    FLo, FLn = ck["fight22"]["layout"], ckw["fight22"]["layout"]
    fo, fn = fightnet_.make_module(FLo), fightnet_.make_module(FLn)
    fsd = {k: torch.as_tensor(np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)) for k, v in ck["fight22"]["model"].items()}
    fo.load_state_dict(fsd)
    fightnet_.load_lever(fn, fsd)
    st, _ = save30.statement_of(ck, path)
    mean, inv = np.asarray(ck["obs_mean"]), 1.0 / np.sqrt(np.asarray(ck["obs_var"]) + 1e-8)
    env = E.new_game(mp, 2, seed)
    n = env.n
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    Lb_o, Lb_n = old.layouts["BEL_L"], new.layouts["BEL_L"]
    BSo, BSn = belief_.State(n, Lb_o, "cpu"), belief_.State(n, Lb_n, "cpu")
    H2o, H2n = old.layouts["H2L"], new.layouts["H2L"]
    Ho, Hn = head2_.State(n, H2o, "cpu"), head2_.State(n, H2n, "cpu")
    TL = H2o["trk22"]
    K = int(Lb_o["every"])
    bad = dict(state=0, ahead=0, track=0, trackz=0, tracker=0, pre=0, head=0, lever=0)
    ticks, shots = 0, 0.0
    X, D, SH = [], [], []
    groups, _, _, _ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    with torch.no_grad():
        for t in range(frames):
            a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
            a[:, 5] = rng.random(n) < 0.6
            groups, _, done, _ = env.step(a)
            obs = st.flatten(groups)[:n]
            x = torch.from_numpy(np.clip((obs - mean) * inv, -10, 10).astype(np.float16).astype(np.float32))
            sh = torch.from_numpy(np.asarray(env.fr_shot, np.float32)[:n].copy())
            shots += float(sh.sum())
            X.append(x)
            SH.append(sh)
            D.append(torch.as_tensor(np.asarray(done, np.float32)[:n]))
            tick = (t + 1) % K == 0
            BSo.frame(old.belief, x, tick)
            BSn.frame(new.belief, x, tick, shots=sh)
            bad["state"] += int(not torch.equal(BSo.s, BSn.s))
            if tick:
                ticks += 1
                sb_o, sb_n = BSo.s, BSn.s
                ao, (an, _) = old.ahead(sb_o), new.ahead.both(sb_n)
                bad["ahead"] += int(not (torch.equal(ao, an) and torch.equal(ao, new.ahead(sb_n))))
                bad["track"] += int(not torch.equal(old.track(sb_o), new.track(sb_n)))
                bad["trackz"] += int(not torch.equal(old.trackz(sb_o), new.trackz(sb_n)))
                tin = tracker_.inp(TL, sb_o, x)
                to, (tn, _) = old.head2.trk(tin), new.head2.trk.both(tin)
                bad["tracker"] += int(not (torch.equal(to, tn) and torch.equal(to, new.head2.trk(tin))))
                hands = torch.randn(n, 512, generator=gen)
                kw = dict(brain=sb_o, trk=old.track(sb_o), trz=old.trackz(sb_o), ahead=ao,
                          ctrl=head2_.control_t(old, sb_o), obs=x, hands=hands, goal=torch.randn(n, 19, generator=gen))
                uo = head2_.feats(H2o, **kw)
                un = head2_.feats(H2n, x30f=torch.randn(n, len(H2n["x30f_seat"]), generator=gen), **kw)
                po, pn = head2_.pre(old.head2, uo), head2_.pre(new.head2, un)
                bad["pre"] += int(not torch.equal(po, pn))
                Ho.tick(old.head2, uo)
                Hn.tick(new.head2, un)
                bad["head"] += int(not (torch.equal(Ho.s, Hn.s) and torch.equal(Ho.bias, Hn.bias) and torch.equal(Ho.plan, Hn.plan)))
                xr = fightnet_.norm_in(FLo, torch.randn(n, int(FLo["width"]), generator=gen) * 3.0, torch)
                xx = fightnet_.lever_x30f(FLn, x, torch.randn(n, len(FLn["x30f"]["seat"]), generator=gen))
                lo_, vo_ = fo(xr)
                ln_, vn_ = fn(xr, xx)
                bad["lever"] += int(not (torch.equal(lo_, ln_) and torch.equal(vo_, vn_)))
            if done.any():
                d_ = torch.as_tensor(np.asarray(done, np.float32)[:n])
                BSo.reset(d_)
                BSn.reset(d_)
                Ho.reset(d_)
                Hn.reset(d_)
        Xs, Ds, Ss = torch.stack(X), torch.stack(D), torch.stack(SH)
        T = (len(Xs) // K) * K
        s0 = torch.zeros(n, int(Lb_o["hid"]))
        qo = belief_.seq(old.belief, Xs[:T], Ds[:T], s0, K)
        qn = belief_.seq(new.belief, Xs[:T], Ds[:T], s0, K, shots=Ss[:T])
        seq_ok = torch.equal(qo, qn) and torch.equal(old.ahead(qo), new.ahead(qn)) and torch.equal(old.track(qo), new.track(qn))
        # the probe can fail: each new layer given small weights moves what it feeds
        for p_ in (new.belief.shots.weight, new.head2.xinp.weight, fn.xin.weight):
            p_.copy_(torch.randn(p_.shape, generator=gen) * 0.01)
        qm = belief_.seq(new.belief, Xs[:T], Ds[:T], s0, K, shots=Ss[:T])
        moved = dict(brain=not torch.equal(qo, qm), pre=not torch.equal(po, head2_.pre(new.head2, un)), lever=not torch.equal(lo_, fn(xr, xx)[0]))
    C.check(all(moved.values()), "{}: the probe can fail: with small weights on the new layers the brain, the item picker's input and the "
            "lever move ({})".format(label, moved))
    C.check(shots > 0, "{}: the game's fr_shot gave {:.0f} perceived shots over {} frames (the new input carried numbers)".format(
        label, shots, frames))
    for k, v in bad.items():
        C.check(v == 0, "{}: {} equal to the bit on {} of {} {}".format(label, k, (frames if k == "state" else ticks) - v,
                                                                       frames if k == "state" else ticks, "frames" if k == "state" else "ticks"))
    C.check(seq_ok, "{}: the learner's path (belief.seq over {} frames with the shot counts; ahead and track on its states) equal to the "
            "bit".format(label, T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--seed", type=int, default=31)
    o = ap.parse_args()
    main_ = C.setup()
    import torch
    torch.set_num_threads(4)
    for label, rel in SAVES:
        p = os.path.join(main_, rel)
        if not os.path.exists(p):
            C.check(False, "{}: {} is not there".format(label, p))
            continue
        run(label, p, o.map, o.frames, o.seed)
    C.finish()


if __name__ == "__main__":
    main()
