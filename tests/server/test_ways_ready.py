"""(W-S04; CLAUDE.md rule 8) The ways' tables of a server's game are made or read at its load and never in a frame, and a table the data
folder lacks does not stop the brain. Feeds the decision: may 3.0d's server play Lost World (and every map) with no brain restart, on
the tables training made?

    python -m tests.server.test_ways_ready [--save data/runs/duel_gru_3_0d/policy.pt] [--map lostworld]

  Ways on a folder that cannot be written   game/ways_between.py Ways, a table missing and its folder impossible to make (a file stands
                       where its parent would be: an OSError on every system): no exception; the table made in memory equals build()
                       of the field to the bit; `made` true, `unsaved` names the error; "WAYS TABLE MISSING" said on stderr; nothing
                       written. With make=False the same raises FileNotFoundError naming the file
  ways_ready           game/enemy_way.py, in the brain's game (server/seat.py ServerGame, the save's block) on the map (default Lost
                       World, the map whose table was missing): it names the field his ways come from (route_o), the walking map's
                       (route: a trip's goal is read on it, _trip_goal; 2026-12-19, W-243: it was read at its first use in a frame, 60
                       to 100 ms once a brain) and the movement network's own field with the open jumps (t_field_o), each read from
                       the data folder (made false), Lost World's legs table lostworld_legs_1272_38685422.npz (the one training made);
                       then the frame's own path for a seat hunting the enemy (_en_slot, then _ways_rows on the three fields, as
                       step(), the trip's goal and the legs ask) builds no table (no Ways made) and its rows are the tables' rows; with
                       ENEMY_WAY off on every seat it names nothing
  the brain's game refuses a missing table when asked   ServerGame(ways_make=False) with the data folder pointed at an empty folder
                       raises FileNotFoundError naming the table (server/check_ways.py relies on it)"""
import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


class _Field:
    """a small graph shaped as the fields are (nodes, radj: links into each point (from, seconds, kind), valid)"""

    def __init__(self, np):
        rng = np.random.default_rng(3)
        n = 40
        self.nodes = rng.random((n, 3)).astype(np.float32) * 1000.0
        self.valid = np.ones(n, bool)
        self.valid[7] = False
        self.radj = [[] for _ in range(n)]
        for a in range(n):
            for b in rng.choice(n, 4, replace=False):
                if a != b and self.valid[a] and self.valid[b]:
                    self.radj[int(b)].append((a, float(rng.random() + 0.05), "walk"))


def part_unwritable():
    import numpy as np
    import ways_between as WB
    f = _Field(np)
    with tempfile.TemporaryDirectory() as tmp:
        blocker = os.path.join(tmp, "a_file")
        with open(blocker, "w") as fh:
            fh.write("x")
        folder = os.path.join(blocker, "ways_between")
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                W = WB.Ways(f, "test_map", folder=folder)
            raised = None
        except Exception as e:                               # noqa: BLE001
            raised, W = e, None
        C.check(raised is None, "a missing table on a folder that cannot be written raises nothing ({})".format(raised))
        if W is not None:
            T, step = WB.build(f)
            C.check(np.array_equal(W.T, T) and np.array_equal(W.step, step), "the table made in memory equals build() of the field to the bit")
            C.check(W.made and W.unsaved is not None and "WAYS TABLE MISSING" in err.getvalue(),
                    "made {}, unsaved {!r}, said on stderr: {}".format(W.made, W.unsaved, "WAYS TABLE MISSING" in err.getvalue()))
        C.check(sorted(os.listdir(tmp)) == ["a_file"], "nothing written beside it: {}".format(sorted(os.listdir(tmp))))
        try:
            WB.Ways(f, "test_map", folder=folder, make=False)
            C.check(False, "make=False on a missing table raises FileNotFoundError")
        except FileNotFoundError as e:
            C.check(str(e.args[0]).endswith(".npz") and "test_map_" in str(e.args[0]), "make=False raises FileNotFoundError naming {}".format(
                os.path.basename(str(e.args[0]))))


def part_ready(save, mapname):
    """(a child: one game a process)"""
    import numpy as np
    import ways_between as WB
    from server.seat import ServerGame
    g = ServerGame(save, mapname)
    env = g.env
    names = [(f, os.path.basename(p), m) for f, p, m, u in g.ways]
    print("ways_ready:", names)
    C.check([f for f, _, _ in names] == ["route_o", "route", "t_field_o"] and not any(m for _, _, m in names),
            "ways_ready names route_o, route and t_field_o, each read from the data folder: {}".format(names))
    if mapname == "lostworld":
        C.check(names[2][1] == "lostworld_legs_1272_38685422.npz", "Lost World's legs table is training's: {}".format(names[2][1]))
    made = []
    init_ = WB.Ways.__init__

    def counted(self, *a, **k):
        made.append(a[1] if len(a) > 1 else k.get("map_name"))
        return init_(self, *a, **k)
    WB.Ways.__init__ = counted
    try:
        env._en_reset()
        place = np.asarray(env.t_field_o.nodes[len(env.t_field_o.nodes) // 2], np.float32)
        k = env._en_slot(0, place)
        X1 = env._ways_rows(env.route_o)
        X2 = env._ways_rows(env.t_field_o)
        X3 = env._ways_rows(env.route)
    finally:
        WB.Ways.__init__ = init_
    C.check(not made, "a hunting seat's rows on the three fields made no table in the frame's path ({} made)".format(len(made)))
    W1, _ = env._en_tables(env.route_o)
    W2, _ = env._en_tables(env.t_field_o)
    W3, _ = env._en_tables(env.route)
    C.check(np.array_equal(X1.T[X1.en_rows + k], W1.T[X1.en_b[k]]) and np.array_equal(X2.T[X2.en_rows + k], W2.T[X2.en_b[k]])
            and np.array_equal(X3.T[X3.en_rows + k], W3.T[X3.en_b[k]]),
            "the rows added are the tables' rows of the believed place's standing point")
    env.seat_settings["ENEMY_WAY"] = np.zeros_like(np.asarray(env.seat_settings["ENEMY_WAY"]))
    C.check(env.ways_ready() == [], "with ENEMY_WAY off on every seat ways_ready names nothing")


def part_refuse(save, mapname):
    """(a child, its data folder an empty copy of nothing but what the game needs is not made here: the tables' folder is pointed away)"""
    import ways_between as WB
    from server.seat import ServerGame
    WB.FOLDER = "ways_between_none_here"                     # (a folder the data does not have: every table missing)
    try:
        ServerGame(save, mapname, ways_make=False)
        C.check(False, "ServerGame(ways_make=False) with no tables raises FileNotFoundError")
    except FileNotFoundError as e:
        C.check("ways_between_none_here" in str(e.args[0]), "ServerGame(ways_make=False) refuses a missing table: {}".format(
            os.path.basename(str(e.args[0]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=None)
    ap.add_argument("--map", default="lostworld")
    ap.add_argument("--part", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    main_root = C.setup()
    save = a.save or os.path.join(main_root, "data", "runs", "duel_gru_3_0d", "policy.pt")
    if a.part == "ready":
        part_ready(save, a.map)
        C.finish()
    if a.part == "refuse":
        part_refuse(save, a.map)
        C.finish()
    part_unwritable()
    for part in ("ready", "refuse"):
        p = subprocess.run([sys.executable, "-m", "tests.server.test_ways_ready", "--save", save, "--map", a.map, "--part", part], cwd=ROOT,
                           capture_output=True, text=True, creationflags=C.child_flags(),
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"))
        out = [x for x in p.stdout.splitlines() if x.startswith(("ok", "FAIL", "ways_ready"))]
        print("\n".join(out))
        C.check(p.returncode == 0 and out, "the {} part's process: exit {}{}".format(part, p.returncode, "" if out else " " + p.stderr[-800:]))
    C.finish()


if __name__ == "__main__":
    main()
