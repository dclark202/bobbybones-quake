"""(3.0g, stage G1's reader) Every attribute of the trainer's batched game after a few hundred frames of play, with its type and shape,
grouped by how a copy of one match into another would treat it. Read-only: builds its own small game, changes no file.

    .venv/bin/python docs/runs/3.0g/measure/state_inventory.py [map] [matches] [frames] > out.txt
    .venv/bin/python docs/runs/3.0g/measure/state_inventory.py --md out5.txt out7.txt   (two dumps, 5 and 7 matches: the rows of
                                                                                      STATE_INVENTORY.md section 2, kind by both)

The game is the trainer's (teacher/train/game30.py new_game: duel_env_ffa.new_game, every value from the settings file laid over by the
start save's [player] block, as the checks' build_jobs makes it); both seats are played by the checks' one player (checks/torch_seats.py
TorchSeats: the 3.0f start save on the even seats, 3.0d's end converted on the odd), the trainer's draw (draw30.frame) on the CPU.
Prints, per attribute of the game object: its kind (seat / match / other), type, shape, dtype, whether it changed between frame F/2
and frame F (the state that moves), and one level into dicts, lists and objects. Then the same for the drivers' per-seat state."""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "game"))
os.nice(10)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from tests.replay.common import digest  # noqa: E402

MAP = sys.argv[1] if len(sys.argv) > 1 else "bloodrun"
_MD = len(sys.argv) > 1 and sys.argv[1] == "--md"
M = int(sys.argv[2]) if len(sys.argv) > 2 and not _MD else 3
F = int(sys.argv[3]) if len(sys.argv) > 3 and not _MD else 300
START = os.path.join(ROOT, "data", "runs", "start_30f_from_30d")
HE, OPP = os.path.join(START, "policy.pt"), os.path.join(START, "control_30d_end.pt")


def describe(v):
    if isinstance(v, np.ndarray):
        return "ndarray", tuple(v.shape), str(v.dtype)
    if torch.is_tensor(v):
        return "tensor", tuple(v.shape), str(v.dtype)
    if isinstance(v, (list, tuple)):
        inner = type(v[0]).__name__ if len(v) else "-"
        if len(v) and isinstance(v[0], np.ndarray):
            inner += str(tuple(v[0].shape))
        elif len(v) and isinstance(v[0], (list, tuple)):
            inner += "[" + ",".join(type(x).__name__ + (str(tuple(x.shape)) if isinstance(x, np.ndarray) else "") for x in v[0][:6]) + "]"
        return type(v).__name__, (len(v),), inner
    if isinstance(v, dict):
        return "dict", (len(v),), ",".join(sorted({type(k).__name__ for k in v}))
    if isinstance(v, (set, frozenset)):
        return type(v).__name__, (len(v),), ""
    if isinstance(v, (np.random.Generator, np.random.RandomState)):
        return "RNG:" + type(v).__name__, (), ""
    if isinstance(v, torch.Generator):
        return "RNG:torch.Generator", (), str(v.device)
    return type(v).__name__, (), ""


def kind_of(v, n, m):
    shp = None
    if isinstance(v, np.ndarray) or torch.is_tensor(v):
        shp = tuple(v.shape)
    elif isinstance(v, (list, tuple)):
        shp = (len(v),)
    if not shp:
        return "other"
    if shp[0] == n and n != m:
        return "seat"
    if shp[0] == m:
        return "match"
    if len(shp) > 1 and shp[1] == n:
        return "x-seat"                                    # (a ring: [frames, seats, ...])
    if len(shp) > 1 and shp[1] == m:
        return "x-match"
    return "other"


def dig(v):
    try:
        return digest(v)
    except Exception as e:                                 # noqa: BLE001
        return "ERR " + type(e).__name__


def table(obj, n, m, before=None, prefix="", depth=0, seen=None):
    seen = set() if seen is None else seen
    rows = []
    if id(obj) in seen:
        return rows
    seen.add(id(obj))
    items = sorted(vars(obj).items()) if hasattr(obj, "__dict__") and not isinstance(obj, dict) else sorted(obj.items(), key=repr)
    for k, v in items:
        name = prefix + str(k)
        t, shp, dt = describe(v)
        d = dig(v) if depth == 0 else ""
        ch = "" if before is None or depth else ("CHANGED" if before.get(name) != d else "")
        rows.append((name, kind_of(v, n, m), t, shp, dt, ch, id(v)))
        if depth < 1 and isinstance(v, dict) and 0 < len(v) <= 60:
            rows += table(v, n, m, None, name + ".", depth + 1, seen)
        elif depth < 1 and hasattr(v, "__dict__") and not isinstance(v, (np.ndarray, type)) and not callable(v) and \
                type(v).__module__ not in ("ctypes",) and "CDLL" not in type(v).__name__ and not torch.is_tensor(v):
            rows += table(v, n, m, None, name + ".", depth + 1, seen)
    return rows


def main():
    import argparse
    import tempfile
    import settings
    from checks.run import build_jobs
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=HE, opp=OPP, maps=MAP, games=M, batch=M, minutes=10.0, seed=7, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="g30_inventory_"))
    job = jobs[0]
    settings.use(job["settings"], player=job.get("player"))
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    import game30 as E
    from checks.torch_seats import TorchSeats, TorchSide
    from teacher import seat30f
    env = E.new_game(MAP, M, 7)
    n = env.n
    he_s, op_s = np.arange(0, n, 2), np.arange(1, n, 2)
    for side_, seats_ in (("he", he_s), ("opp", op_s)):
        env.set_seat_block(seats_, job["blocks"][side_])
    pol, opp = TorchSide(HE, 1), TorchSide(OPP, 2)
    drv = TorchSeats([(he_s, pol, 7), (op_s, opp, 8)], MAP)
    drv.start(env)
    groups, _, done, info = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    died = seat30f.died_of(info) if hasattr(seat30f, "died_of") else np.zeros(n, bool)
    half = None
    import time
    t0 = time.time()
    for f in range(F):
        a = drv.frame(env, groups, done=done, died=died)
        groups, _, done, info = env.step(a)
        died = seat30f.died_of(info)
        if f == F // 2:
            half = {k: dig(v) for k, v in vars(env).items()}
    secs = time.time() - t0
    print("# map {} matches {} seats {} frames {} in {:.1f} s; env.n_matches {}".format(MAP, M, n, F, secs, getattr(env, "n_matches", "?")))
    rows = table(env, n, M, before=half)
    ids = {}
    for r in rows:
        ids.setdefault(r[6], []).append(r[0])
    print("name\tkind\ttype\tshape\tdtype\tchanged\tshared_with")
    for name, k, t, shp, dt, ch, i in rows:
        sh = [x for x in ids[i] if x != name]
        print("{}\t{}\t{}\t{}\t{}\t{}\t{}".format(name, k, t, shp, dt, ch, ",".join(sh[:3]) if (sh and not isinstance(i, int) or sh) and t not in ("int", "float", "bool", "NoneType", "str") else ""))
    print("# DRIVER (checks/torch_seats.py TorchSeats) and the sides (TorchSide)")
    for nm, o in (("drv", drv), ("pol", pol), ("opp", opp)):
        for name, k, t, shp, dt, ch, i in table(o, len(he_s), len(he_s)):
            print("{}.{}\t{}\t{}\t{}\t{}".format(nm, name, k, t, shp, dt))


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "--md"):
    main()


def where(name, files=None):
    """file:line of the first whole assignment of self.<name> inside one of the game's parts (a class named ...Part, or DuelEnv), set-up
    files first; else its first indexed write; else its first mention (game/*.py; env.<name> in functions taking the game counts too)"""
    import glob
    import re
    files = files or sorted(glob.glob(os.path.join(ROOT, "game", "*.py")), key=lambda f: (not os.path.basename(f).startswith("game_setup"), f))
    nm = re.escape(name)
    pats = (re.compile(r"(self|env)\.{}\s*(=[^=]|[+\-*/|&]=)".format(nm)),
            re.compile(r"(self|env)\.{}\b\s*(,.*)?=[^=]".format(nm)),
            re.compile(r"(self|env)\.{}\b".format(nm)))
    cls_re = re.compile(r"^class\s+(\w+)")
    for pat in pats:
        for f in files:
            cls = None
            for i, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
                m = cls_re.match(line)
                if m:
                    cls = m.group(1)
                if line.lstrip().startswith("#"):
                    continue
                if cls is not None and not (cls.endswith("Part") or cls == "DuelEnv") and line.startswith(" "):
                    continue
                if pat.search(line):
                    return "{}:{}".format(os.path.relpath(f, ROOT), i)
    return "?"


def md(path_a, path_b):
    """markdown rows of the top-level game attributes from two runs with different match counts (a kind holds only where both agree)"""
    def read(p):
        out = {}
        for line in open(p):
            if line.startswith("#") or line.startswith("name\t") or line.startswith(("drv.", "pol.", "opp.")):
                continue
            c = line.rstrip("\n").split("\t")
            out[c[0]] = c
        return out
    A, B = read(path_a), read(path_b)
    for name in sorted(B):
        if "." in name or name not in A:
            continue
        a, b = A[name], B[name]
        k = b[1] if a[1] == b[1] else "other"
        print("\t".join([k, name, b[2], b[3].replace(" ", ""), b[4], "moved" if (a[5] or b[5]) else "", where(name)]))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--md":
    md(sys.argv[2], sys.argv[3])
    sys.exit(0)
