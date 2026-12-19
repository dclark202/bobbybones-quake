"""(3.0d stage 2b, edit 1; CARD A1; CLAUDE.md rule 8) "The enemy" leads to the enemy: for a seat whose ENEMY_WAY is on, the way of
the target "the enemy" leads to the standing point nearest the place he believes the enemy at; seeing the enemy marks the arrival
only; for a seat whose ENEMY_WAY is off (3.0c's value) everything is as before. Feeds the decision: may 3.0d's hunt use this way?

    python -m tests.d30.test_enemy_way [--maps aerowalk,bloodrun,campgrounds,hektik] [--jobs 2]

Each map in a process of its own (one game a process), built as training builds it (one two-seat match). On a built state (seat 0
placed on a standing point, his believed place of the enemy given to the hunt's reader, _bel_src("hunt"), as the brain or the rule
would give it):
- his inputs 'chosen way: travel time' and 'next step' equal what the ways' table (game/ways_between.py, on the field his ways come
  from) gives for that pair: its seconds, its first step (the pad's plate or the teleporter's entrance where the step goes through one:
  a map where the first step does is looked for and tested);
- the movement network's inputs (legs_prep, its own field) hold the seconds and the first step of its own ways' table (through a jump pad
  the plate until the pad has thrown him, then the landing);
- with ENEMY_WAY off for the seat: the travel time is the old one (the item or holding place nearest in seconds to the believed place);
- sight: two seats hunt each other in view, one with ENEMY_WAY on and one off: the first arrives and hunts on, the second's hunt is done;
  then the enemy dies and the first's hunt ends."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def one_map(name, out, seed=3):
    C.setup()
    import numpy as np
    from tests.names import game as T
    import movement_nav as MN
    import ways_between as WB
    from enemy_way import _LinkTable
    G = T.E()
    env = T.build(name, 1, seed)
    T.alive(env)
    rep = dict(map=name, checks=[])

    def chk(ok, what):
        rep["checks"].append([bool(ok), what])

    F = WB.game_field(env)
    W = WB.Ways(F, name)
    L = _LinkTable(F)
    nodes = np.asarray(F.nodes, np.float64)
    live = np.nonzero(~WB.dead_points(F))[0]
    rng = np.random.default_rng(11)
    # pairs: a plain one and, where the map has one, one whose first step goes through a jump pad or a teleporter
    plain, special = None, None
    for _ in range(40000):
        a, b = int(rng.choice(live)), int(rng.choice(live))
        if a == b or W.T[b, a] >= 1e8 or W.T[b, a] < 1.0 or np.linalg.norm(nodes[a] - nodes[b]) < 600:
            continue
        s = int(W.step[b, a])
        via, move, _, _ = L.look(np.array([a]), np.array([s]))
        if special is None and not np.isnan(via[0, 0]):
            special = (a, b)
        if plain is None and np.isnan(via[0, 0]):
            plain = (a, b)
        if plain is not None and special is not None:
            break
    rep["special_found"] = special is not None
    orig_bel = env._bel_src
    col = {nm: k for k, nm in enumerate(T.names("intention"))}
    for label, pair in (("plain", plain), ("through a pad or teleporter", special)):
        if pair is None:
            continue
        a, b = pair
        T.place(env, 0, nodes[a] + [0, 0, 0.0], yaw=0.0)
        far = live[np.argmax(np.linalg.norm(nodes[live] - nodes[a], axis=1))]
        T.place(env, 1, nodes[far], yaw=0.0)
        T.step(env, 3)
        env.intent[0] = G.EN_INTENT
        bel = np.zeros((env.n, 3), np.float32)
        ok = np.zeros(env.n, bool)
        bel[0], ok[0] = nodes[b], True

        def hunt_reader(key, rows=None, _b=bel, _o=ok):
            return (_b.copy(), _o.copy()) if key == "hunt" else orig_bel(key, rows)
        env._bel_src = hunt_reader
        try:
            pos = env.state[0, :3].astype(np.float64)
            # (the field his ways come from now: the open jumps' where the map has them, the rocket jumps' while he can make one)
            FS = next((ways for on, ways in env._alt() if on[0]), env.route)
            WS, LS = (W, L) if FS is F else (WB.Ways(FS, name), _LinkTable(FS))
            a_now = int(np.asarray(WS.nearest_point(pos[None]))[0])
            bs = int(np.asarray(WS.nearest_point(nodes[b][None]))[0])
            o = env.observe()
            secs = float(WS.T[bs, a_now])
            want_t = min((secs + np.linalg.norm(nodes[a_now] - pos) / 320.0) / 10.0, 2.0)
            got_t = float(o["intention"][0, col["chosen way: travel time"]])
            s = int(WS.step[bs, a_now])
            via, _, _, _ = LS.look(np.array([a_now]), np.array([s]))
            on_ground = env.state[0, 6] > 0.5
            wp = via[0].astype(np.float64) if (on_ground and not np.isnan(via[0, 0])) else (nodes[s] if s >= 0 else nodes[b])
            d = wp - pos
            y = np.radians(float(env.yaw[0]))
            want_s = np.clip(np.array([np.cos(y) * d[0] + np.sin(y) * d[1], -np.sin(y) * d[0] + np.cos(y) * d[1], d[2]]) / 200.0, -1, 1)
            got_s = np.array([o["intention"][0, col[k]] for k in ("chosen way: next step forward", "chosen way: next step left",
                                                                  "chosen way: next step up")], np.float64)
            chk(abs(got_t - want_t) < 1e-5 and np.allclose(got_s, want_s, atol=1e-4),
                "{}: {}: from point {} to the believed place's point {} ({:.0f} units): travel time {:.5f} (the table's {:.3f} s -> "
                "{:.5f}), next step {} (the table's first step {}{}: {})".format(
                    name, label, a_now, b, np.linalg.norm(nodes[b] - pos), got_t, secs, want_t, np.round(got_s, 4).tolist(), s,
                    ", through its plate or entrance" if not np.isnan(via[0, 0]) else "", np.round(want_s, 4).tolist()))
            # the movement network's own field: its ways' table, the same believed place
            uses_o = env.route_o is not None and getattr(env.teacher, "jump_obs", False) and getattr(env, "t_field_o", None) is not None
            cap = {}
            ask = env._move_labels_ask

            def spy(ri, teacher, tg, k, into, _c=cap):     # (what the movement network is asked: its goal row, its seconds)
                r = ask(ri, teacher, tg, k, into)
                _c.update(ri=ri.copy(), phi=np.asarray(teacher.phi, np.float64).copy())
                return r
            env._move_labels_ask = spy
            try:
                env.legs_prep()
            finally:
                del env._move_labels_ask
            Lf = env.t_field_o if (uses_o or (env.route_o is not None and getattr(env.teacher, "jump_obs", False))) else env.t_field
            WL = WB.Ways(Lf, name + "_legs")
            bl = int(np.asarray(WL.nearest_point(nodes[b][None]))[0])
            al, dl = Lf.locate(env.state[0:1, :3].astype(np.float32))
            al, dl = int(al[0]), float(dl[0])
            if WL.T[bl, al] >= 1e8:                          # (out of his legs' reach: the nearest point they reach, game/enemy_way.py)
                reach = WL.T[:, al] < 1e8
                ln = np.asarray(Lf.nodes, np.float64)
                if reach.any():
                    bl = int(np.argmin(np.where(reach, (((ln - nodes[b]) * np.array([1.0, 1.0, 2.0])) ** 2).sum(1), np.inf)))
            if WL.T[bl, al] >= 1e8:
                chk(not env.legs_xok[0], "{}: {}: his legs' own field has no way to the believed place's point: none given ({})".format(
                    name, label, not env.legs_xok[0]))
            elif env.legs_xok[0]:
                mean, var = env.teacher_w[6], env.teacher_w[7]
                x = env.legs_x[0].astype(np.float64) * np.sqrt(var.astype(np.float64) + 1e-8) + mean
                i0 = int(np.nonzero(cap["ri"] == 0)[0][0])
                phi = float(cap["phi"][i0])
                want_phi = float(WL.T[bl, al]) + dl / 320.0
                sl = int(WL.step[bl, al])
                pos0 = env.state[0, :3].astype(np.float64)
                d = np.asarray(Lf.nodes[sl], np.float64) - pos0
                y = np.radians(float(env.yaw[0]))
                want_wp = np.array([np.cos(y) * d[0] + np.sin(y) * d[1], -np.sin(y) * d[0] + np.cos(y) * d[1], d[2]]) / 512.0
                via_l, _, _, kind_l = _LinkTable(Lf).look(np.array([al]), np.array([sl]))
                # (a pad that has thrown him: the waypoint is where the step takes him, movement_nav.pad_thrown: W-234)
                thrown = not np.isnan(via_l[0, 0]) and int(kind_l[0]) == 1 and bool(MN.pad_thrown(
                    env.state[0:1, :3], env.state[0:1, 5], env.state[0:1, 6], via_l, np.asarray(Lf.nodes[[sl]]))[0])
                if not np.isnan(via_l[0, 0]) and not thrown:
                    d = via_l[0].astype(np.float64) - pos0
                    want_wp = np.array([np.cos(y) * d[0] + np.sin(y) * d[1], -np.sin(y) * d[0] + np.cos(y) * d[1], d[2]]) / 512.0
                chk(abs(phi - want_phi) < 1e-3 * max(1.0, want_phi) and np.allclose(x[4:7], want_wp, atol=2e-3),
                    "{}: {}: his legs (the movement network's own field, its own ways' table): seconds {:.4f} (want {:.4f}); its first "
                    "waypoint input {} (the table's first step {}: {})".format(name, label, phi, want_phi, np.round(x[4:7], 4).tolist(), sl,
                                                                           np.round(want_wp, 4).tolist()))
            else:
                chk(False, "{}: {}: his legs were given no way (legs_xok false)".format(name, label))
            # the same seat at 3.0c's value: the old goal, the item or holding place nearest in seconds to the believed place
            env.set_seat_values([0], {"ENEMY_WAY": False})
            o = env.observe()
            Tf = F.T
            nr = len(env.route_goal) + (env.hold_n if len(Tf) >= len(env.route_goal) + env.hold_n else 0)
            bn = int(np.asarray(F.locate(nodes[b][None].astype(np.float32))).reshape(-1)[0])
            gi = int(np.argmin(Tf[:nr, bn]))
            want_old = min((float(Tf[gi, a_now]) + np.linalg.norm(nodes[a_now] - pos) / 320.0) / 10.0, 2.0)
            got_old = float(o["intention"][0, col["chosen way: travel time"]])
            chk(abs(got_old - want_old) < 1e-5, "{}: {}: ENEMY_WAY off (3.0c): travel time {:.5f}, the old goal's (row {}, {:.3f} s) "
                "{:.5f}".format(name, label, got_old, gi, float(Tf[gi, a_now]), want_old))
            env.set_seat_values([0], {"ENEMY_WAY": True})
        finally:
            env._bel_src = orig_bel
    # sight: both seats hunt each other in view; seat 0 with ENEMY_WAY on, seat 1 off
    pa, pb = T.open_pair(env, 350, 700)
    T.place(env, 0, pa)
    T.place(env, 1, pb)
    T.look_at(env, 0, pb + [0, 0, 26])
    T.look_at(env, 1, pa + [0, 0, 26])
    env.hp[:2] = 100.0
    env.set_seat_values([0], {"ENEMY_WAY": True})
    env.set_seat_values([1], {"ENEMY_WAY": False})
    act = T.null(env)
    act[:, 10] = G.EN_INTENT
    seen = [None, None]
    for t in range(40):
        T.step(env, act=act)
        for i in (0, 1):
            if seen[i] is None and env.visible[i] and env.intent[i] == G.EN_INTENT and env.intent_arr[i]:
                seen[i] = (t, bool(env.intent_done[i]), bool(env.intent_arr[i]))
    chk(seen[0] is not None and seen[0][1] is False and seen[1] is not None and seen[1][1] is True,
        "{}: sight: ENEMY_WAY on: arrived, hunt not done ({}); off: done ({}) (frame, done, arrived)".format(name, seen[0], seen[1]))
    still_hunting = bool(env.intent[0] == G.EN_INTENT and not env.intent_done[0])
    env.hp[1] = -10.0                                         # the enemy dies (the game's death and respawn follow)
    ended = None
    for t in range(6):
        T.step(env, act=act)
        if env.intent_gone[0] or env.intent_changed[0] or env.intent_done[0]:
            ended = (t, bool(env.intent_gone[0]), bool(env.intent_changed[0]))
            break
    chk(still_hunting and ended is not None, "{}: ENEMY_WAY on: hunting while the enemy is in view ({}); the hunt ends when he dies "
        "(frame, given up, target changed: {})".format(name, still_hunting, ended))
    json.dump(rep, open(out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="aerowalk,bloodrun,campgrounds,hektik")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--one", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.one:
        one_map(a.one, a.out)
        return
    C.setup()
    tmp = tempfile.mkdtemp(prefix="enemy_way_")
    todo, run, reps = a.maps.split(","), [], []
    import time
    while todo or run:
        while todo and len(run) < a.jobs:
            m = todo.pop(0)
            o = os.path.join(tmp, m + ".json")
            run.append((m, o, subprocess.Popen([sys.executable, "-m", "tests.d30.test_enemy_way", "--one", m, "--out", o], cwd=C.ROOT,
                                               stderr=subprocess.PIPE, creationflags=C.child_flags())))
        time.sleep(1)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    reps.append(json.load(open(r[1])))
                else:
                    C.check(False, "{}: the test failed to run: {}".format(r[0], err[-2000:]))
    for rep in reps:
        for ok, what in rep["checks"]:
            C.check(ok, what)
    C.check(sum(r.get("special_found", False) for r in reps) >= 1 and len(reps) >= 3,
            "{} maps tested; a way whose first step goes through a pad or a teleporter on: {}".format(
                len(reps), [r["map"] for r in reps if r.get("special_found")]))
    C.finish()


if __name__ == "__main__":
    main()
