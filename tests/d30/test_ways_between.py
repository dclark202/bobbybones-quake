"""(3.0d, CARD A1) The ways between any two standing points (game/ways_between.py), on every map. Feeds the decision: may "the enemy"
lead to the enemy's believed place over these tables (the game's item ways unchanged)?

    python -m tests.d30.test_ways_between [--maps a,b] [--jobs 5]

Each map in a process of its own (below-normal priority, no window; one game a process, as the carry's replays): its game built from
the settings file, the tables made (or read from the data folder), then
- every goal row of the field the network's seats take their ways from (the items' and the holding places', `game_field`): the
  table's row for that goal's standing point equals the field's seconds and next point to the bit;
- the first step agrees with the seconds: from every point a with a way to b, T[b, a] = T[b, step] + the link's seconds (float32);
- the triangle: T[c, a] <= T[b, a] + T[c, b] on 200,000 random triples;
- symmetric where the graph is: on the field's links that exist both ways at the same seconds alone, 120 points' searches, the
  seconds from a to b equal those from b to a;
- the nearest standing point of a place: never a dead point; a live standing point's own place gives that point;
- the movement network's own field (the graph its way inputs are read on: `t_field_o` on maps with open jumps, else `t_field`;
  built by the game on the carry's network recording's first 40 frames): the same tables, its goal rows equal to the bit.
Reports per map the standing points (all, dead), the build's seconds, the file's size and the tables' size in memory."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def one_map(name, out):
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import ways_between as WB
    t0 = time.perf_counter()
    game = E.new_game(name, 1, 1)
    t_game = time.perf_counter() - t0
    F = WB.game_field(game)
    rep = dict(map=name, field="route_o" if F is game.route_o else "route", points=len(F.nodes), dead=int(F.dead.sum()),
               game_seconds=round(t_game, 1))
    t0 = time.perf_counter()
    W = WB.Ways(F, name)
    rep["made_now"] = W.made
    rep["table_seconds"] = round(time.perf_counter() - t0, 1)
    rep["file_mb"] = round(os.path.getsize(W.path) / 1e6, 2)
    rep["memory_mb"] = round((W.T.nbytes + W.step.nbytes) / 1e6, 2)
    rep["path"] = W.path
    n = len(F.nodes)
    # 1. the field's own goal rows
    rows = []
    for gi, gp in enumerate(F.goals):
        b = int(F.locate(gp[None])[0])
        rows.append(dict(goal=gi, point=b, seconds_equal=bool(np.array_equal(W.T[b], F.T[gi])),
                         step_equal=bool(np.array_equal(W.step[b].astype(np.int32), F.next[gi])),
                         reached=int((F.T[gi] < 1e8).sum())))
    rep["goal_rows"] = rows
    # 2. the first step against the seconds
    cost = {}
    for b_, lst in enumerate(F.radj):                       # radj[b] holds (a, seconds of a -> b)
        for a_, c_ in lst:
            cost[(a_, b_)] = min(c_, cost.get((a_, b_), 1e18))
    rng = np.random.default_rng(7)
    worst, bad_link, checked = 0.0, 0, 0
    for b in rng.choice(n, size=min(n, 150), replace=False):
        a_ = np.nonzero((W.T[b] < 1e8) & (np.arange(n) != b))[0]
        s_ = W.step[b, a_].astype(np.int64)
        for a, s in zip(a_, s_):
            c_ = cost.get((int(a), int(s)))
            if c_ is None:
                bad_link += 1
                continue
            worst = max(worst, abs(float(W.T[b, a]) - (float(W.T[b, s]) + c_)))
            checked += 1
    rep["step_checked"], rep["step_not_a_link"], rep["step_worst_seconds"] = checked, bad_link, worst
    # 3. the triangle
    a, b, c = (rng.integers(0, n, 200000) for _ in range(3))
    ok_ = (W.T[b, a] < 1e8) & (W.T[c, b] < 1e8)
    over = W.T[c, a][ok_].astype(np.float64) - (W.T[b, a][ok_].astype(np.float64) + W.T[c, b][ok_])
    rep["triangle_checked"], rep["triangle_worst_over"] = int(ok_.sum()), float(max(0.0, over.max()) if len(over) else 0.0)
    # 4. symmetric where the graph is
    sym = [[(a_, c_) for a_, c_ in F.radj[b_] if abs(cost.get((b_, a_), 1e18) - c_) < 1e-9] for b_ in range(n)]
    src = rng.choice(np.nonzero(~F.dead)[0], size=120, replace=False)
    Ts = {int(s): WB.search(sym, int(s), n)[0] for s in src}
    d_ = [abs(float(Ts[int(p)][int(q)]) - float(Ts[int(q)][int(p)])) for p in src for q in src
          if Ts[int(p)][int(q)] < 1e8 or Ts[int(q)][int(p)] < 1e8]
    rep["sym_pairs"], rep["sym_worst"] = len(d_), float(max(d_) if d_ else 0.0)
    rep["sym_links"] = int(sum(len(l_) for l_ in sym))
    rep["links"] = int(sum(len(l_) for l_ in F.radj))
    # 5. the nearest standing point
    near = W.nearest_point(F.nodes)
    live = ~F.dead
    rep["near_dead_returned"] = int(F.dead[near].sum())
    rep["near_own_share_live"] = float((near[live] == np.nonzero(live)[0]).mean())
    # 6. the movement network's own field (the graph its way inputs read): built by the game on a network's first frames with a target
    #    (the carry's network recording of the map, 40 frames, legs_prep as the trainer's worker calls it)
    main_ = C.main_checkout()
    rec = os.path.join(main_, "data", "carry", "rec", "n_{}.npz".format(name))
    if os.path.exists(rec):
        from tests.d30.drive import drive
        box = {}

        def after(t, env, act, obs):
            env.legs_prep()
            box["env"] = env
        drive(rec, after=after, frames=40)
        env = box["env"]
        L = env.t_field_o if getattr(env, "t_field_o", None) is not None else env.t_field
        t0 = time.perf_counter()
        WL = WB.Ways(L, name + "_legs")
        lrows = []
        for gi, gp in enumerate(L.goals):
            b = int(L.locate(gp[None])[0][0])
            lrows.append(bool(np.array_equal(WL.T[b], L.T[gi]) and np.array_equal(WL.step[b].astype(np.int32), L.next[gi])))
        rep["legs"] = dict(field="t_field_o" if L is getattr(env, "t_field_o", None) else "t_field", points=len(L.nodes),
                           invalid=int((~L.valid).sum()), goals=len(lrows), equal=int(sum(lrows)), seconds=round(time.perf_counter() - t0, 1),
                           file_mb=round(os.path.getsize(WL.path) / 1e6, 2))
    json.dump(rep, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--one", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        one_map(*a.one)
        return
    C.setup()
    todo = a.maps.split(",")
    tmp = tempfile.mkdtemp(prefix="d30_ways_")
    run, reps = [], []
    while todo or run:
        while todo and len(run) < min(a.jobs, 6):
            m = todo.pop(0)
            out = os.path.join(tmp, m + ".json")
            p = subprocess.Popen([sys.executable, "-m", "tests.d30.test_ways_between", "--one", m, out], cwd=C.ROOT,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=C.child_flags())
            run.append((m, out, p))
        time.sleep(2)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    reps.append(json.load(open(r[1])))
                else:
                    C.check(False, "{}: the map's process failed: {}".format(r[0], err[-1200:]))
    print("map             field    points  dead  built_s  file_MB  memory_MB")
    for r in sorted(reps, key=lambda r: r["points"]):
        print("{:15s} {:8s} {:6d} {:5d} {:8.1f} {:8.2f} {:10.2f}{}".format(r["map"], r["field"], r["points"], r["dead"], r["table_seconds"],
                                                                         r["file_mb"], r["memory_mb"], "" if r["made_now"] else "  (read)"))
    for r in sorted(reps, key=lambda r: r["map"]):
        m = r["map"]
        g = r["goal_rows"]
        C.check(all(x["seconds_equal"] and x["step_equal"] for x in g),
                "{}: the table's rows for the field's {} goals (items and holding places) equal its seconds and next points to the bit".format(m, len(g)))
        C.check(r["step_not_a_link"] == 0 and r["step_worst_seconds"] < 1e-3,
                "{}: first step = a link, and seconds = the next point's + the link's ({} pairs, worst {:.2e} s)".format(m, r["step_checked"], r["step_worst_seconds"]))
        C.check(r["triangle_worst_over"] < 1e-3, "{}: triangle on {} triples (worst over {:.2e} s)".format(m, r["triangle_checked"], r["triangle_worst_over"]))
        C.check(r["sym_worst"] < 1e-3, "{}: symmetric links alone ({} of {} links): a to b = b to a on {} pairs (worst {:.2e} s)".format(
            m, r["sym_links"], r["links"], r["sym_pairs"], r["sym_worst"]))
        if "legs" in r:
            L = r["legs"]
            C.check(L["equal"] == L["goals"], "{}: the movement network's field ({}, {} points, {} invalid): the table's rows for its {} goals equal "
                    "its seconds and next points to the bit ({} equal; built in {} s, {} MB)".format(m, L["field"], L["points"], L["invalid"],
                                                                                                L["goals"], L["equal"], L["seconds"], L["file_mb"]))
        C.check(r["near_dead_returned"] == 0, "{}: the nearest standing point is never a dead one; a live point's own place gives itself on {:.1%}".format(
            m, r["near_own_share_live"]))
    C.finish()


if __name__ == "__main__":
    main()
