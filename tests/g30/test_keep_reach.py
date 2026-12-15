"""(3.0g H2; CLAUDE.md rules 8 and 9; BUILD.md "The second build", H2: "nothing of it exists in a real match, a check or the server") The
kept weapon of a weapon copy (teacher/train/draw30.py Keep, made by teacher/train/copies30g.py keep_rows) can reach no seat but a copy
slot's. Feeds the decision: may the one seat runner carry the kept weapon's code without play outside the trainer's copies reaching it?

    python -m tests.g30.test_keep_reach

 1. the draw's keep defaults to none, and with none it changes nothing: the same frame drawn with keep=None and with an empty Keep gives the
    same actions (a made-up two-seat frame through draw30.frame's own path is not needed: the argument is read only inside
    `if keep is not None and len(keep.rows)`, checked in the source)
 2. no module of the checks (checks/), the server (server/), the seat runner (teacher/seat30f.py) or any other module outside the trainer's
    copies names the kept weapon (Keep, G30_KEEP, keep_rows, copies30g) or passes a keep or a given choice to a draw (every call of a function
    named frame: its keywords read from the source's syntax tree)
 3. the only call that passes one is the trainer's rollout (teacher/train/rollout_step30.py), and only from ctx.G30 (set by
    copies30g.setup alone, and only where g30_copy_share is over 0)
 4. keep_rows refuses a real match's seat (a copy slot's seats only) and marks the frames it keeps KEPT with the weapon key concerned
 5. the learner on a kept frame (teacher/train/learn30g.py): the weapon key is left out of the joint log-chance, the played one (b_logp less
    its own term b_glp) and the learner's (the head mask of output 6 zero there) alike, so no usual-pay lesson reaches it; every other
    output and every other frame as before; his value outputs' lesson stays (value_mask: the given frame only)
No game is played. CPU, seconds."""
import ast
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

NAMES = ("Keep", "G30_KEEP", "keep_rows", "copies30g")
TRAINER_OK = {os.path.join("teacher", "train", f) for f in ("copies30g.py", "draw30.py", "rollout_step30.py", "copy30.py",
                                                            "learn30g.py", "credit30g.py", "metrics_30g.py", "rollout30.py",
                                                            "ppo_prep30.py", "moments30g.py", "trainer30.py", "worker30.py",
                                                            "setup_heads30.py")}


def _files(sub):
    out = []
    base = os.path.join(ROOT, sub)
    if os.path.isfile(base):
        return [base]
    for dp, _dn, fn in os.walk(base):
        if "__pycache__" in dp:
            continue
        out += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
    return sorted(out)


def _scan(path):
    """(names of NAMES used, calls passing keep= or given= [(line, function)]) in one file's syntax tree"""
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    used, calls = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in NAMES:
            used.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in NAMES:
            used.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if any(n in (a.name or "") for n in NAMES) or (isinstance(node, ast.ImportFrom) and "copies30g" in (node.module or "")):
                    used.add("copies30g")
        if isinstance(node, ast.Call):
            f = node.func
            fn = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "?")
            if fn != "frame":                                # (a draw: draw30.frame, by any name it is reached as: D.frame, DRAW30_.frame)
                continue
            for kw in node.keywords:
                if kw.arg in ("keep", "given") and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    calls.append((node.lineno, fn, kw.arg))
    return used, calls


def main():
    C.setup()
    import numpy as np
    import torch
    from teacher.train import draw30 as D
    from teacher.train import copies30g as CG
    # 1
    sig = inspect.signature(D.frame)
    src = inspect.getsource(D.frame)
    guarded = [ln for ln in src.splitlines() if "keep." in ln and "keep_share" not in ln]
    C.check(sig.parameters["keep"].default is None and sig.parameters["given"].default is None
            and src.count("if keep is not None and len(keep.rows):") == 2 and len(guarded) == 4,
            "1. the draw's keep and given default to none; the keep is read only under 'if keep is not None and len(keep.rows)' (twice; "
            "lines reading it: {})".format([ln.strip()[:60] for ln in guarded]))
    act = torch.zeros(4, 13, dtype=torch.long)
    act[:, 6] = torch.tensor([0, 2, 3, 1])
    a0 = act.clone()
    k = D.Keep([], [])
    k.put(act, np.array([2, 1, 2, 0]), np.array([2, 1, 2, 0]))
    C.check(torch.equal(act, a0), "1. an empty Keep changes no action")
    k = D.Keep([1, 2], [1, 2])                               # (row 1 keeps rail: his draw keeps it; row 2 keeps lightning: his draw leaves)
    k.put(act, np.array([2, 1, 0, 0]), np.array([2, 1, 2, 0]))
    C.check(int(act[1, 6]) == 2 and int(act[2, 6]) == 0 and k.replaced.tolist() == [False, True] and torch.equal(act[[0, 3]], a0[[0, 3]]),
            "1. a Keep replaces his key only where it would leave the weapon (row 2: press nothing, the weapon in his hand), rows not kept "
            "untouched")
    # 2, 3
    bad, seen_ok = [], []
    for sub in ("checks", "server", os.path.join("teacher", "seat30f.py"), "teacher", "game", "tools"):
        for f in _files(sub):
            rel = os.path.relpath(f, ROOT)
            used, calls = _scan(f)
            if rel in TRAINER_OK:
                if calls:
                    seen_ok.append((rel, calls))
                continue
            if used or calls:
                bad.append((rel, sorted(used), calls))
    C.check(not bad, "2. no module of the checks, the server, the seat runner, the game or tools names the kept weapon or passes a keep "
            "or a given choice to a call: {}".format(bad[:6] if bad else "none"))
    callers = [(r, c) for r, c in seen_ok if any(x[2] == "keep" for x in c)]
    rsrc = open(os.path.join(ROOT, "teacher", "train", "rollout_step30.py"), encoding="utf-8").read()
    C.check([r for r, _ in callers] == [os.path.join("teacher", "train", "rollout_step30.py")]
            and "keep=(rs.G30_KEEP if cp_ is not None else None)" in rsrc and 'cp_ = getattr(ctx, "G30", None)' in rsrc,
            "3. the only call passing a keep is the trainer's rollout, from ctx.G30: {}".format(callers))
    ssrc = inspect.getsource(CG.setup)
    C.check("if float(a.g30_copy_share) <= 0.0:" in ssrc and "ctx.G30 = G" in ssrc,
            "3. ctx.G30 is set by copies30g.setup alone, and none without copy slots")
    # 4
    from types import SimpleNamespace
    G = CG.Copies.__new__(CG.Copies)
    G.slot = np.array([False, True])
    G.state = np.array([CG.FREE, CG.RUN])
    G.mom = np.array([-1, 7])
    G.moments = {7: dict(kind="weapon", copy_seat={1: 2}, keep={1: dict(w=1, why=None, n=0)})}
    rs = SimpleNamespace(b_gmark=torch.zeros(3, 4, dtype=torch.int8), b_gout=torch.full((3, 4), -1, dtype=torch.int8),
                         G30_CNT=dict(keep_frames=0))
    kk = G.keep_rows(rs, 1)
    C.check(kk is not None and kk.rows.tolist() == [2] and kk.w.tolist() == [1] and int(rs.b_gmark[1, 2]) == CG.KEPT
            and int(rs.b_gout[1, 2]) == 6 and int((rs.b_gmark != 0).sum()) == 1 and G.moments[7]["keep"][1]["n"] == 1,
            "4. keep_rows keeps the copy slot's seat 2 on rail, marks that frame KEPT with the weapon key concerned, nothing else")
    G.moments[7]["copy_seat"] = {1: 0}                       # (a real match's seat: refused)
    try:
        G.keep_rows(rs, 2)
        C.check(False, "4. keep_rows refuses a real match's seat")
    except RuntimeError as e:
        C.check("real match" in str(e), "4. keep_rows refuses a real match's seat ({})".format(e))
    # 5
    from teacher.train import learn30g as L
    gm = torch.zeros(3, 2, dtype=torch.int8)
    go = torch.full((3, 2), -1, dtype=torch.int8)
    gm[1, 1], go[1, 1] = L.KEPT, 6
    gm[2, 0], go[2, 0] = L.GIVEN, 6
    hm = L.head_mask([None] * 13, gm, go, 13)
    lp = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]])
    glp = torch.tensor([[0.0, 0.0], [0.0, -0.5], [-0.25, 0.0]])
    pl = L.played_logp(lp, glp, gm, go)
    vm = L.value_mask(gm, go)
    C.check(L.KEPT == CG.KEPT and hm[6] is not None and hm[6].tolist() == [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
            and all(hm[j] is None for j in range(13) if j != 6) and pl.tolist() == [[-1.0, -2.0], [-3.0, -3.5], [-4.75, -6.0]]
            and vm.tolist() == [[1.0, 1.0], [1.0, 1.0], [0.0, 1.0]],
            "5. a kept frame: the weapon key out of the learner's mask {} and of the played joint {}; the value lesson kept there {}".format(
                hm[6].tolist(), pl.tolist(), vm.tolist()))
    C.finish()


if __name__ == "__main__":
    main()
