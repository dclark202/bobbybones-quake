"""(3.0d, W-059 stage 2c) The draw's proof, its probe: the rollout's own draw recorded on every frame of its first rollout, with everything
the draw reads (both networks' scores before the part's adds and the memories their parts read, the parts' weights, the fingers' state, the
leans and their resets, the keep shares, the league's seats, torch's global random stream and the dice's stream as they stand before the
frame's first draw) and everything it gives (the actions before the held draw, every log-probability, the leans after, the keys that will
play), for draw30_replay.py to give the same inputs to teacher/train/draw30.py.

    python draw30_probe.py <run_here.py's arguments, --probe among them>

It is run_here.py with four more lines patched into the copy of the trainer (each appended to an existing line, so every line keeps its
number; trainer30.py itself is not changed) and this file copied beside it (tree/teacher/train/draw30_probe.py). Writes
<out>/probe/draw30_<update>.pkl at the end of that rollout. Not part of the trainer: a run never imports it."""
import os
import pickle
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

ANCHORS = (
    ("NRH_[0] = None   # (2.3c) the intention's distribution over the 17 and the rows (at share 0",
     "_D30P.before(upd, t, logits, net.zl, net.move_aim if MA_ON else None, DZ_, DRES_, DR_, FING_, DGEN, snap_players if has_snaps else None); "
     "NRH_[0] = None   # (2.3c) the intention's distribution over the 17 and the rows (at share 0"),
    ("lo, _, h_opp = onet.step(x, h_opp, xl=xlu_o_, bt=bt_t, g2=H2O.adds(onet.head2) if (H2 and onet.h2_open) else None)",
     "lo, _, h_opp = onet.step(x, h_opp, xl=xlu_o_, bt=bt_t, g2=H2O.adds(onet.head2) if (H2 and onet.h2_open) else None); _D30P.league_step(lo)"),
    ('lo = head2_.add_bias(lo, fightnet_.lever_vec(FG_["levadd"] * nm_l.float(), ACTION_DIMS[I_HEAD], torch), HD_I0)',
     'lo = head2_.add_bias(lo, fightnet_.lever_vec(FG_["levadd"] * nm_l.float(), ACTION_DIMS[I_HEAD], torch), HD_I0); '
     '_D30P.league(lo, onet.zl, onet.move_aim if MA_ON else None)'),
    ("lps = [d.log_prob(act_his_[:, i]) for i, d in enumerate(ds)]   # seat his own draws, as before: weightless there)",
     "lps = [d.log_prob(act_his_[:, i]) for i, d in enumerate(ds)]; _D30P.after(T, act, lps, DZ_, b_kp[t] if b_kp is not None else None, "
     "logits, lo if has_snaps else None)   # seat his own draws, as before: weightless there)"),
)
IMPORT = ("import numpy as np; import probe as _W45", "import numpy as np; import probe as _W45; import draw30_probe as _D30P")

UPDATE = 1                                                   # (the run's first rollout: the one every probe of the carry compares)
REC = dict(frames=[], cur=None, parts=None)


def _c(v):
    import torch
    return None if v is None else (v.detach().cpu().clone() if torch.is_tensor(v) else v)


def _part_state(p):
    return None if p is None else {k: v.detach().cpu().clone() for k, v in p.state_dict().items()}


def before(upd, t, logits, zl, part, DZ, DRES, DR, FING, DGEN, snap):
    import torch
    from game_base2 import _KeyState
    if upd != UPDATE:
        return
    if REC["parts"] is None:
        REC["parts"] = dict(his=_part_state(part), his_cfg=None if part is None else part.config())
    REC["cur"] = dict(t=t, logits=_c(logits), zl=_c(zl), lean=_c(DZ), reset=_c(DRES), r=tuple(float(x) for x in DR),
                      fingers={nm: (None if getattr(FING, nm, None) is None else getattr(FING, nm).copy()) for nm in tuple(_KeyState.NAMES) + ("script",)},
                      rng=torch.get_rng_state().clone(), dgen=DGEN.get_state().clone(), snap=_c(snap), part_same=True,
                      cuda_rng=torch.cuda.get_rng_state(logits.device).clone() if logits.is_cuda else None, device=str(logits.device))
    if part is not None:                                     # (the part's weights do not move within a rollout: checked on every frame)
        st = part.state_dict()
        REC["cur"]["part_same"] = all(torch.equal(st[k].cpu(), REC["parts"]["his"][k]) for k in st)


def league_step(lo):
    if REC["cur"] is not None:
        REC["cur"]["lo_step"] = _c(lo)


def league(lo, ozl, opart):
    if REC["cur"] is None:
        return
    REC["cur"]["lo_final"] = _c(lo)
    REC["cur"]["ozl"] = _c(ozl)
    st = _part_state(opart)
    if REC["parts"].get("opp") is None and st is not None:
        REC["parts"]["opp"], REC["parts"]["opp_cfg"] = st, opart.config()


def after(T, act, lps, DZ, kp, logits, lo):
    import torch
    cur = REC["cur"]
    if cur is None:
        return
    cur.update(act=_c(act), lps=torch.stack([x.detach().float() for x in lps], -1).cpu(), lean_after=_c(DZ), keys=_c(kp),
               logits_final=_c(logits), lo_after=_c(lo))
    REC["frames"].append(cur)
    REC["cur"] = None
    if cur["t"] == T - 1:
        import probe
        out = probe.OUT[0]
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "draw30_{}.pkl".format(UPDATE)), "wb") as fh:
            pickle.dump(dict(frames=REC["frames"], parts=REC["parts"]), fh, protocol=4)


def patch_tree(trainer_py):
    """the four lines and the import, appended to the copy's lines (each must occur once); this file copied beside it"""
    lines = open(trainer_py, encoding="utf-8").read().split("\n")
    for old, new in ANCHORS + (IMPORT,):
        if any(ln.strip() == new for ln in lines):
            continue
        hits = [i for i, ln in enumerate(lines) if ln.strip() == old]
        if len(hits) != 1:
            raise SystemExit("draw30 anchor {!r}: {} lines".format(old[:60], len(hits)))
        i = hits[0]
        lines[i] = lines[i][:len(lines[i]) - len(lines[i].lstrip())] + new
        print("line {}: {}".format(i + 1, new[:100]))
    open(trainer_py, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    shutil.copy2(os.path.abspath(__file__), os.path.join(os.path.dirname(trainer_py), "draw30_probe.py"))


def main():
    sys.path.insert(0, HERE)
    import patch
    import run_here
    orig = patch.patch

    def both(path):
        orig(path)
        patch_tree(path)
    patch.patch = both
    run_here.patch = patch
    if "--probe" not in sys.argv:
        raise SystemExit("draw30_probe: give --probe (the probe's own lines are needed: its output folder)")
    run_here.main()


if __name__ == "__main__":
    main()
