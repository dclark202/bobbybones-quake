"""(3.0d stage 2b, edit 6) The averages and spreads of the nine new inputs (the seven slide inputs, hearing's 'coming or going' made live
and 'trend known') and of the 54 inputs 3.0a added whose averages 3.0c's save holds at 0 and 1, not measured (3.0c's columns 840 to 893,
its save's inputs "b24h": the sight rays, close walls and cover, and the splash places), measured on 3.0c's end playing itself in this game with 3.0d's settings on (the settings file as it is), through
the checks' arena as it is (checks/arena.py play(): its game, its player, its jobs), the game's step() wrapped only to add up the
nine inputs of every seat on every frame. Feeds the decision: the declared averages and spreads the new network's inputs are scaled by.
(Measured at stage 2b through the numpy player, which the integration removed (d30i); since then the checks' one player, torch, plays
3.0c's end converted to list 30d, data/runs/start_30d_from_30c/control_30c_end.pt, every seat under the file's block as before.)

    python -m tests.d30.measure_new_inputs [--maps all] [--games 2] [--minutes 2] [--jobs 8] [--out <json>] [--write]

--write: the measured averages and spreads written into the declarations (game/inputs_declared.py; the nine new ones where they are
declared: game/hearing_trend.py, game/inputs_slide.py), the numbers 3.0d's start is made with (teacher/train/inputs_30d.py).

Each map a process (one game a process), below-normal priority, no window. Writes per map and in all: seat-frames, mean, spread
(the standard deviation), and the share of seat-frames where the input is not 0; every seat-frame counts, alive or not, as the
trainer's normaliser counted them."""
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

SAVE = ("data", "runs", "start_30d_from_30c", "control_30c_end.pt")    # (under the main checkout: 3.0c's end, converted to list 30d)
NINE = [("hearing", "coming or going"), ("hearing", "trend known")] + [("slide", n) for n in (
    "slide left-right: the enemy's part", "slide left-right: his own part", "slide up-down: the enemy's part",
    "slide up-down: his own part", "his sideways speed to the line", "his closing speed", "time until he lands")]


def names():
    """the nine new inputs, then the 54, by declared name"""
    from teacher import inputs_30c as I
    return NINE + [tuple(x) for x in I.STATEMENT[840:894]]


def one(mp, games, minutes, seed, out):
    save = os.path.join(C.setup(), *SAVE)
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    from checks import arena as A
    import duel_env_ffa as E
    import inputs_declared as D
    NAMES = names()
    cols = [(g, D.col(g, n)) for g, n in NAMES]
    m = len(cols)
    acc = dict(n=0, s=np.zeros(m), q=np.zeros(m), nz=np.zeros(m))
    real = E.DuelEnv.step

    def step(self, a):
        out_ = real(self, a)
        x = np.stack([np.asarray(out_[0][g][:, c], np.float64) for g, c in cols], 1)
        acc["n"] += len(x)
        acc["s"] += x.sum(0)
        acc["q"] += (x * x).sum(0)
        acc["nz"] += (x != 0).sum(0)
        return out_
    E.DuelEnv.step = step
    from checks.torch_seats import Record
    from checks.run import seat_settings
    S = settings.read(settings.DEFAULT)
    t = Record(save)
    ss = seat_settings(t, S)
    file_block = {k: getattr(S, k) for part in S.parts if part.startswith("player.") for k in S.parts[part]}   # (every seat the file's, as measured)
    job = dict(settings=settings.DEFAULT, player=None, map=mp, games=games, minutes=minutes, seed=seed, swap=False, he=save, opp=save,
               seat_settings=dict(he=ss, opp=ss), blocks=dict(he=file_block, opp=file_block), rounds=[float(t.round_secs)] * 2, pin=True)
    t0 = time.time()
    A.play(job)
    json.dump(dict(map=mp, n=int(acc["n"]), s=acc["s"].tolist(), q=acc["q"].tolist(), nz=acc["nz"].tolist(), secs=time.time() - t0),
              open(out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--one", nargs=4, default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.one:
        one(a.one[0], a.games, a.minutes, int(a.one[1]), a.one[2])
        return
    C.setup()
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="measure30d_")
    todo, run, res = a.maps.split(","), [], []
    k = 0
    while todo or run:
        while todo and len(run) < a.jobs:
            mp = todo.pop(0)
            k += 1
            o = os.path.join(tmp, mp + ".json")
            run.append((mp, o, subprocess.Popen([sys.executable, "-m", "tests.d30.measure_new_inputs", "--games", str(a.games), "--minutes",
                                                 str(a.minutes), "--one", mp, str(1000 + k), o, "x"], cwd=ROOT,
                                                stderr=subprocess.PIPE, creationflags=C.child_flags())))
        time.sleep(2)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    res.append(json.load(open(r[1])))
                else:
                    print("FAIL {}: {}".format(r[0], err[-1500:]), flush=True)
    n = sum(r["n"] for r in res)
    s = np.sum([r["s"] for r in res], 0)
    q = np.sum([r["q"] for r in res], 0)
    nz = np.sum([r["nz"] for r in res], 0)
    mean = s / max(n, 1)
    sd = np.sqrt(np.maximum(q / max(n, 1) - mean * mean, 0.0))
    table = [dict(group=g, input=nm, mean=float(mean[i]), spread=float(sd[i]), nonzero=float(nz[i] / max(n, 1)))
             for i, (g, nm) in enumerate(names())]
    rep = dict(maps=[r["map"] for r in res], seat_frames=int(n), games_per_map=a.games, minutes=a.minutes,
               per_map={r["map"]: r["n"] for r in res}, table=table)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    if a.write:
        write(table)


def _num(x):
    return "{:.6g}".format(float(x))


def write(table):
    """each measured input's average and spread into its declaration (the Input's last two arguments), found by the syntax tree: in
    the module that declares its group (game/inputs_declared.py and the two it gathers, game/inputs_decl_own.py and
    game/inputs_decl_world.py; game/hearing_trend.py and game/inputs_slide.py for theirs)"""
    import ast
    want = {(r["group"], r["input"]): (r["mean"], r["spread"]) for r in table}
    found = set()
    for f in ("inputs_declared.py", "inputs_decl_own.py", "inputs_decl_world.py", "hearing_trend.py", "inputs_slide.py"):
        path = os.path.join(ROOT, "game", f)
        text = open(path, encoding="utf-8").read()
        lines = text.splitlines(keepends=True)
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln))
        edits = []

        def visit(node, group):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Group" and node.args and isinstance(node.args[0], ast.Constant):
                group = node.args[0].value
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Input" and len(node.args) == 8
                    and isinstance(node.args[0], ast.Constant)):
                g_ = group if group is not None else ("hearing" if f == "hearing_trend.py" else "slide")
                key = (g_, node.args[0].value)
                if key in want and key not in found:
                    m_, s_ = node.args[6], node.args[7]
                    a_ = offs[m_.lineno - 1] + m_.col_offset
                    b_ = offs[s_.end_lineno - 1] + s_.end_col_offset
                    edits.append((a_, b_, "{}, {}".format(_num(want[key][0]), _num(want[key][1]))))
                    found.add(key)
            for ch in ast.iter_child_nodes(node):
                visit(ch, group)
        visit(ast.parse(text), None)
        for a_, b_, rep in sorted(edits, reverse=True):
            text = text[:a_] + rep + text[b_:]
        open(path, "w", encoding="utf-8", newline="").write(text)
    missing = set(want) - found
    assert not missing, "not declared: {}".format(sorted(missing))
    print("written into the declarations: {} inputs".format(len(found)))


if __name__ == "__main__":
    main()
