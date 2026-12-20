"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2; CLAUDE.md rules 8 and 12) The rockets' row's 13 new columns (game/weapon_rows.py ADD:
"rocket: ..." less the splash spot's five, tests/ex303/test_splash_spot.py) and the trigger's four facts after the turn hold what their names say, in scripted scenes of a real game (Campgrounds, one
match, side tables on), and read only what his aim sees. Feeds the decision: may the network read them (ex_3.0_3's start)?

    python -m tests.ex303.test_columns_ex303

Scenes 1 to 5 take his senses' errors out (his sight's error on the place, his read of the speed: they are his senses', tested with them and
put back in scene 6), so his seen place is the true place as old as his sight delay. Everything they are held against is worked out here.

1. Along the crosshair (R1, R2): he stands, the enemy stands 300 to 500 units off, his view on 30 points of the floor and walls around
   him, some of them behind his body: R1 x 120 is 0 where the view's line meets his box before the world (worked out here), else the distance from where it meets the world (traced
   here) to the enemy's box 1.5 units wider, within 1.5 (the game bursts a rocket on a whole unit); then the game's own rocket is fired along that view: what it deals him against R2 x 100, direct hits
   too, within 3 points (along a view his hand's noise moved: points at an edge are left out). An enemy on the ground: the nine air columns 0 and unknown. The clear line (R12) to where he stands 1.
2. After the turn: the four facts for a turn and pitch from one of these views to another equal R1, R2 and the worth of the spot (S5) the row read there,
   within 0.002, and his own splash is 1 less the traced distance / 120.
3. An enemy in the air (R4, R5, R8 to R11, R13, R15, R16): launched up and across, the game moving him; on every frame he is seen in the
   air, against his recorded flight: the seconds until he stands again (R8, within two frames), the turn and pitch to the floor point under
   him there (R4, R5 turned back through their scale, within 2 degrees), the landing shot's margin (R15: that time less the rocket's flight
   there, within 0.03 s), the air shot's margin (R9: that time less the flight to the first recorded place a rocket fired now can reach,
   within 0.03 s; the game's rocket is 56 units from his eye at the end of the frame it leaves on, tests/ex303/test_predicts_enemy.py 1, and flies
   25 more a frame), the box's half width and height there / 15 degrees (R10, R11, within 0.5 degree), the clear lines (R12, R16) as traced here; never launched by him (R13 0).
4. Launched by him (R13): his own rocket at the enemy's feet throws the enemy up: R13 x 0.5 s is the time since the enemy left the ground,
   as late as his sight delay, within two frames, and 0 once he is seen on the ground; an enemy who jumps by himself reads 0 (scene 3).
5. How long it has been ready (R14): the rocket launcher in hand: 0 from the shot until the frame it can fire again, then a frame more each
   frame, / 0.8 s, up to 1; another weapon in hand: 0 and unknown.
6. What he cannot see: (a) the enemy hidden: every column but R14 is 0 and unknown, and moving the hidden enemy changes none of the 13; (b)
   his seen place held still while the true enemy moves 60 units: none of the 13 moves; (c) his sight error redrawn (40 units) with the
   true enemy still: R1, R4, R5 and R10 move.
7. Every scene, every frame: the 13 columns and their known flags are 0 on the other eight weapons' rows."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.f30.test_side_tables import _hidden, _line, null  # noqa: E402

AIR = ("aim error to the landing point left-right", "aim error to the landing point up-down", "seconds until he lands", "the air shot's margin",
       "his box at the meeting point, half width", "his box at the meeting point, half height", "launched by him", "the landing shot's margin",
       "a clear line to the landing point")
SEEN = ("along the crosshair, distance", "along the crosshair, damage", "a clear line to the meeting point")
HAND = "how long it has been ready"
SPOT_HERE = ("what the spot under the crosshair is worth",)


class Scene:
    """one match, he (seat 0) held at A, the enemy (seat 1) where each scene puts him"""

    def __init__(self, E, WR, seed=81, error=None, still=None):
        import numpy as np
        self.E, self.WR, self.bad_rows = E, WR, []
        g = self.g = E.new_game("campgrounds", 1, seed)
        if error is not None:                                # (his senses' errors: none, or the same made-up one)
            g._sight_error = lambda known, eye, visible, n_seats, rf, fp: (self.seen(known, error, still),) * 2
            g._vel_percept = lambda v: np.asarray(v, np.float32) * (0.0 if still is not None else 1.0)
        g.step(null(E, g.n))
        g.has[:] = True
        self.full()

    def seen(self, known, error, still):
        import numpy as np
        k = np.array(known, np.float32)
        if still is not None:
            k[0] = still
        k[0] += np.asarray(error, np.float32)
        return k

    def full(self):
        self.g.ammo[:] = self.E.AMMO_MAX
        self.g.hp[:] = 200.0
        self.g.armor[:] = 0.0

    def step(self, A, B=None, vel=None, view=None, fire=False, weapon=None):
        """a frame: he at A, the enemy at B (None: the game moves him on), the view kept"""
        import numpy as np
        g, E = self.g, self.E
        g.w.reset(0, A, (0, 0, 0), 0.0)
        if B is not None:
            g.w.reset(1, B, (0, 0, 0) if vel is None else tuple(float(x) for x in vel), 0.0)
        g.state = g.w.state()
        if view is not None:
            g.yaw[0], g.pitch[0] = view
        g.duck[:] = False
        g.weapon[0] = E.RL if weapon is None else weapon
        g.weapon[1] = E.WEAPONS.index("g")
        a = null(E, g.n)
        a[0, 5] = 1 if fire else 0
        g.step(a)
        for nm in self.WR.EX303_COLS:
            j = self.WR.ADD_IX[nm]
            other = [w for w in range(9) if w != E.RL]
            if np.abs(g.wrows_add[:, other, j]).max() != 0 or np.abs(g.wrows_known[:, other, self.WR.WIDTH + j]).max() != 0:
                self.bad_rows.append(nm)

    def read(self, names):
        import numpy as np
        ix = [self.WR.ADD_IX["rocket: " + nm] for nm in names]
        rl = self.E.RL
        return (np.array([self.g.wrows_add[0, rl, j] for j in ix], np.float64),
                np.array([self.g.wrows_known[0, rl, self.WR.WIDTH + j] for j in ix], np.float64))

    def eye(self):
        import numpy as np
        return np.asarray(self.g._eye(self.g.state)[0], np.float64)

    def meets(self, eye, yaw, pitch):
        """(here) where the line of a view from eye meets the world, and how far"""
        import numpy as np
        y, p = np.radians(yaw), np.radians(pitch)
        u = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
        fr = float(self.g.w.trace(eye.astype(np.float32), (eye + u * 8192.0).astype(np.float32), mask=self.g.sight)["fraction"])
        return eye + u * fr * 8192.0, fr * 8192.0


def through(a, b, origin, grow):
    """(here) does the line a -> b pass through a standing player's box at origin, grow units wider"""
    import numpy as np
    lo, hi = origin + np.array([-15.0, -15.0, -24.0]) - grow, origin + np.array([15.0, 15.0, 32.0]) + grow
    d = np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)
    t = np.sort(np.stack([(lo - a) / d, (hi - a) / d]), 0)
    return bool(max(t[0].max(), 0.0) <= min(t[1].min(), 1.0))


def look(A, p):
    """(here) the view (yaw, pitch, degrees) from the eye of a player standing at A to the point p"""
    import numpy as np
    ty, tp = turn_to(np.asarray(A, np.float64) + np.array([0, 0, 26.125]), 0.0, 0.0, np.asarray(p, np.float64))
    return float(ty), float(tp)


def clear(g, a, b):
    import numpy as np
    return float(g.w.trace(np.asarray(a, np.float32), np.asarray(b, np.float32), mask=g.sight)["fraction"]) >= 0.999


def to_box(p, origin, grow=1.5):
    """(here) the distance from a point to a standing player's box at origin, grow units wider"""
    import numpy as np
    lo, hi = origin + np.array([-15.0, -15.0, -24.0]) - grow, origin + np.array([15.0, 15.0, 32.0]) + grow
    return float(np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0.0)))


def rocket_s(units):
    """(here) the seconds from now until a rocket fired now is `units` from his eye"""
    return max((units - 56.0) / 1000.0, 0.0) + 0.025


def turn_to(eye, yaw, pitch, p):
    import numpy as np
    d = p - eye
    return ((np.degrees(np.arctan2(d[1], d[0])) - yaw + 180.0) % 360.0 - 180.0, -np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))) - pitch)


def unlog(v):
    import numpy as np
    return np.sign(v) * 2.0 * (np.exp(np.abs(v) * np.log(46.0)) - 1.0)


def splash_scene(E, WR, A, B):
    """scenes 1 and 2"""
    import numpy as np
    S = Scene(E, WR, error=(0, 0, 0))
    g = S.g
    rng = np.random.default_rng(3)
    r1, r2, own, after, air_bad, line = [], [], [], [], 0, []
    hits = n_direct = n_on = n_edge = 0
    prev = None
    d = (B - A) / np.linalg.norm(B - A)
    side = np.array([-d[1], d[0], 0.0])
    for k in range(30):
        point = B + side * rng.uniform(-110, 110) + d * rng.uniform(-90, 60) + np.array([0, 0, -24.0])
        if k % 4 == 1:                                       # (at him and just beside him)
            point = B + side * rng.uniform(-22, 22) + np.array([0, 0, rng.uniform(-20, 28)])
        view = look(A, point)
        if k % 6 == 5:
            view = (view[0] + rng.uniform(-20, 20), rng.uniform(26, 32))        # (at the floor near himself, the enemy still in view)
        for _ in range(14):
            S.step(A, B, view=view)
        v, kn = S.read(SEEN)
        at, dist = S.meets(S.eye(), g.yaw[0], g.pitch[0])
        on = [through(S.eye(), at, B.astype(np.float64), m) for m in (-1.0, 1.0)]      # (the line through his box: a unit smaller, a unit wider)
        want = 0.0 if on[0] else to_box(at, B.astype(np.float64)) / 120.0
        if on[0] == on[1]:
            r1.append(abs(v[0] - min(want, 2.0)) * 120.0 if kn[0] > 0.5 else 999.0)
            n_on += int(on[0])
        line.append((v[2], kn[2]))
        now = (float(g.yaw[0]), float(g.pitch[0]), float(v[0]), float(v[1]), float(np.clip(1.0 - dist / 120.0, 0, 1)), float(S.read(SPOT_HERE)[0][0]))
        if prev is not None:                                 # 2. a turn from this view to the one before: what the row read there
            for to in (prev, now):
                f = g.rocket_after(np.array([0]), np.array([(to[0] - now[0] + 180.0) % 360.0 - 180.0]), np.array([to[1] - now[1]]))[0]
                after.append(float(np.abs(f - np.array(to[2:])).max()))
            own.append(now[4])
        va, ka = S.read(AIR)
        air_bad += int(np.abs(va).max() != 0 or ka.max() != 0)
        prev = now
        near = [S.meets(S.eye(), now[0] + dy, now[1] + dp)[1] for dy in (-0.15, 0.15) for dp in (-0.15, 0.15)]
        edge = max(abs(x - dist) for x in near) > 12.0       # (the point lies at an edge: his hand's noise on the shot moves it far)
        # the game's own rocket along that view
        S.full()
        for _ in range(40):
            S.step(A, B, view=view)
        S.full()
        S.step(A, B, view=view, fire=True)
        (v2, _), dealt, hp, flew = S.read(SEEN), 0.0, 200.0, False
        for _ in range(40):                                  # (200 health falls by itself, 1 a second: not his rocket's)
            drop, hp = hp - float(g.hp[1]), float(g.hp[1])
            dealt += drop if drop > 0.5 else 0.0
            if flew and not g.ra[0].any():
                break
            flew = bool(g.ra[0].any())
            S.step(A, B, view=view)
        S.full()
        if edge or on[0] != on[1]:
            n_edge += 1
            continue
        n_direct += int(dealt >= 99.5)
        hits += int(dealt > 0)
        lo, hi = sorted((v[1] * 100.0, v2[1] * 100.0))       # (the row before the shot's frame and after it: the shot left between them)
        r2.append(max(lo - dealt, dealt - hi, 0.0))
    C.check(max(r1) <= 1.5 and n_on >= 5 and len(r1) - n_on >= 10, "1. R1 on {} views, {} of them through his body: the distance from the rocket's burst to the enemy's box, largest "
            "difference {:.3f} units".format(len(r1), n_on, max(r1)))
    C.check(len(r2) >= 15 and hits >= 8 and n_direct >= 4 and max(r2) <= 3.0, "1. R2 against what the game's own rocket dealt along the view: {} rockets ({} hurt him, {} of them "
            "directly; {} at an edge left out), largest difference {:.2f} points".format(len(r2), hits, n_direct, n_edge, max(r2)))
    C.check(air_bad == 0 and all(x == (1.0, 1.0) for x in line), "1. an enemy on the ground: the nine air columns 0 and unknown (bad {}), the line to "
            "where he stands clear".format(air_bad))
    C.check(max(after) <= 0.002 and max(own) > 0.1, "2. the four facts after {} turns equal what the row read at that view, and his own splash (up to "
            "{:.2f}) the traced distance's: largest difference {:.4f}".format(len(after), max(own), max(after)))
    return S.bad_rows


def air_scene(E, WR, A, B, vel):
    """scene 3: one launch -> the errors"""
    import numpy as np
    S = Scene(E, WR, error=(0, 0, 0))
    g = S.g
    view = look(A, B + np.array([0, 0, 30.0], np.float32))
    for _ in range(14):
        S.step(A, B, view=view)
    rec = []
    for f in range(60):
        S.step(A, B if f == 0 else None, vel=vel, view=view)
        v, kn = S.read(AIR + ("a clear line to the meeting point",))
        rec.append(dict(p=np.asarray(g.state[1, :3], np.float64).copy(), ground=bool(g.state[1, 6] > 0.5), v=v, k=kn, eye=S.eye(), yaw=float(g.yaw[0]),
                        pitch=float(g.pitch[0]), air=bool(g._enemy_as_seen["air"][0]), see=bool(g.visible[0])))
        if f > 4 and rec[-1]["ground"] and not rec[-1]["air"]:
            break
    lands = next((i for i, o in enumerate(rec) if i > 2 and o["ground"]), None)
    out = dict(secs=[], turn=[], ground=[], airm=[], box=[], line=[], lift=0.0, unknown=0, n=0)
    if lands is None:
        return out, S.bad_rows
    floor = rec[lands]["p"] + np.array([0, 0, -24.0])
    for f, o in enumerate(rec[:lands]):
        if not (o["see"] and o["air"]):
            out["unknown"] += int(np.abs(o["v"][:9]).max() != 0 or o["k"][:9].max() != 0)
            continue
        out["n"] += 1
        v, left = o["v"], (lands - f) * E.DT
        if o["k"].min() < 0.5:
            out["secs"].append(99.0)
            continue
        out["secs"].append(abs(v[2] - min(left, 1.0)))
        ty, tp = turn_to(o["eye"], o["yaw"], o["pitch"], floor)
        out["turn"].append(max(abs(unlog(v[0]) - ty), abs(unlog(v[1]) - tp)))
        out["ground"].append(abs(v[7] - np.clip(left - rocket_s(np.linalg.norm(floor - o["eye"])), -1, 1)))
        k = next((k for k in range(len(rec) - f) if np.linalg.norm(rec[f + k]["p"] + np.array([0, 0, 4.0]) - o["eye"]) <= 31.0 + 25.0 * k and k), None)
        if k is not None and k < lands - f:                  # (the rocket meets him in the air)
            m = rec[f + k]["p"] + np.array([0, 0, 4.0])
            out["airm"].append(abs(v[3] - np.clip(left - rocket_s(np.linalg.norm(m - o["eye"])), -1, 1)))
            b = np.arctan2(m[1] - o["eye"][1], m[0] - o["eye"][0])
            hw = np.degrees(np.arctan2(15.0 * (abs(np.cos(b)) + abs(np.sin(b))), np.linalg.norm(m - o["eye"])))
            hh = np.degrees(np.arctan2(28.0, np.linalg.norm(m - o["eye"])))
            out["box"].append(max(abs(v[4] * 15.0 - min(hw, 15.0)), abs(v[5] * 15.0 - min(hh, 15.0))))
            out["line"].append((f, "meeting", float(v[9]), clear(g, o["eye"], m)))
        out["line"].append((f, "landing", float(v[8]), clear(g, o["eye"], floor + np.array([0, 0, 2.0]))))
        out["lift"] = max(out["lift"], abs(float(v[6])))
    return out, S.bad_rows


def lift_scene(E, WR, A, B):
    """scene 4"""
    import numpy as np
    S = Scene(E, WR, error=(0, 0, 0))
    g = S.g
    view = look(A, B - (B - A) / np.linalg.norm(B - A) * 45.0 + np.array([0, 0, -24.0]))   # (the floor just before his feet)
    for _ in range(50):                                      # (the rocket launcher up and ready)
        S.step(A, B, view=view)
    S.full()
    S.step(A, B, view=view, fire=True)
    up, errs, rec = None, [], []
    for f in range(90):
        S.step(A, None, view=view)
        g.hp[1] = 200.0
        rec.append(bool(g.state[1, 6] > 0.5))
        if up is None and not rec[-1]:
            up = f
        v, kn = S.read(("launched by him",))
        if up is None:
            errs.append(0.0 if v[0] == 0 else 9.0)
            continue
        if kn[0] > 0.5 and g._enemy_as_seen["air"][0]:
            errs.append(abs(v[0] * 0.5 - min((f - up) * E.DT, 0.5)))
        else:
            errs.append(float(abs(v[0])))
        if f - up > 12 and rec[-1] and kn[0] < 0.5:
            break
    return up, errs, S.bad_rows


def ready_scene(E, WR, A, B):
    """scene 5"""
    import numpy as np
    S = Scene(E, WR, error=(0, 0, 0))
    g = S.g
    from game_weapons import fire_ready
    view = look(A, B + np.array([0, 0, 200.0], np.float32))
    for _ in range(50):
        S.step(A, B, view=view)
    full, _ = S.read((HAND,))
    S.step(A, B, view=view, fire=True)
    n, bad, seen0 = 0, [], 0
    for f in range(80):
        can = bool(fire_ready(g, np.asarray(g.weapon[:g.n]))[0])
        n = n + 1 if can else 0
        v, kn = S.read((HAND,))
        want = min(max(n - 1, 0) * E.DT / 0.8, 1.0)
        seen0 += int(not can)
        if kn[0] < 0.5 or abs(v[0] - want) > 1e-5:
            bad.append((f, float(v[0]), want))
        S.step(A, B, view=view)
    for _ in range(20):
        S.step(A, B, view=view, weapon=E.RG)
    v, kn = S.read((HAND,))
    return float(full[0]), bad, seen0, (float(v[0]), float(kn[0])), S.bad_rows


def sight_scene(E, WR, A, B):
    """scene 6"""
    import numpy as np
    NM = tuple(nm[len("rocket: "):] for nm in WR.EX303_COLS if nm not in WR.ROCKET_SPOT + WR.ROCKET_PLACES)
    view = None

    def run(where, error=(0, 0, 0), still=None, vel=None, frames=16):
        nonlocal view
        S = Scene(E, WR, error=error, still=still)
        if view is None:
            view = look(A, B + np.array([30.0, 0, -24.0], np.float32))
        for _ in range(frames):
            S.step(A, where, vel=vel, view=view)
        return S.read(NM), bool(S.g.visible[0]), S.bad_rows
    hid = _hidden(E, Scene(E, WR).g, A)
    (va, ka), sa, b1 = run(hid)
    (vb, kb), sb, b2 = run(hid + np.array([40.0, 25.0, 0], np.float32))
    j = NM.index(HAND)
    rest = [i for i in range(13) if i != j]
    C.check(not sa and not sb and np.abs(va[rest]).max() == 0 and ka[rest].max() == 0 and ka[j] == 1 and np.array_equal(va, vb) and np.array_equal(ka, kb),
            "6a. the enemy hidden: every column but how long the rocket has been ready 0 and unknown; the hidden enemy moved 47 units: none of the 13 moves")
    d = (B - A) / np.linalg.norm(B - A)
    across = np.array([-d[1], d[0], 0.0], np.float32)
    lift = (0, 0, 60.0)                                      # (in the air where he is held: every column known)
    up = B + np.array([0, 0, 60.0], np.float32)
    (v0, k0), s0, b3 = run(up, still=up, vel=lift)
    (v1, k1), s1, b4 = run(up + across * np.float32(60.0), still=up, vel=lift)
    C.check(s0 and s1 and k0.min() == 1 and np.array_equal(v0, v1) and np.array_equal(k0, k1),
            "6b. his seen place held still, the true enemy 60 units aside: none of the 13 moves (known {} / {})".format(int(k0.sum()), int(k1.sum())))
    (v2, k2), s2, b5 = run(up, error=across * 40.0, still=up, vel=lift)
    moved = [NM[i] for i in range(13) if abs(v2[i] - v0[i]) > 1e-3]
    need = ("along the crosshair, distance", "aim error to the landing point left-right")
    C.check(s2 and all(nm in moved for nm in need), "6c. his sight error redrawn, the true enemy still: moved {}".format(moved))
    return b1 + b2 + b3 + b4 + b5


def main():
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    lines = [ln for ln in (_line(E, g, d) for d in (300.0, 400.0, 480.0)) if ln is not None]
    C.check(len(lines) >= 2, "open lines of 300 to 480 units on Campgrounds: {}".format(len(lines)))
    lines = [(A, np.asarray(g.w.trace(B, B - np.array([0, 0, 64.0], np.float32), np.array([-15, -15, -24], np.float32),
                                      np.array([15, 15, 32], np.float32))["endpos"], np.float32) + np.array([0, 0, 0.25], np.float32)) for A, B in lines]
    bad = []
    bad += splash_scene(E, WR, *lines[1])
    tot = {}
    for (A, B), vel in ((lines[0], (60, 40, 420)), (lines[1], (-80, 60, 330)), (lines[-1], (0, 100, 520)), (lines[-1], (-120, 0, 270))):
        out, b = air_scene(E, WR, A, B, vel)
        bad += b
        for k, v in out.items():
            tot[k] = (tot.get(k, []) + v) if isinstance(v, list) else tot.get(k, 0) + v
    C.check(tot["n"] >= 60 and tot["unknown"] == 0, "3. {} frames with the enemy seen in the air on 4 launches; on the others the air columns 0 and unknown "
            "(bad {})".format(tot["n"], tot["unknown"]))
    line = [x for x in tot.pop("line") if x[2] != float(x[3])]
    top = {k: float(max(v)) if v else None for k, v in tot.items() if isinstance(v, list)}
    C.check(top["secs"] <= 2 * E.DT + 1e-6, "3. R8: the seconds until he lands against his recorded flight, largest difference {:.3f} s".format(top["secs"]))
    C.check(top["turn"] <= 2.0, "3. R4, R5: the turn and pitch to where he landed, largest difference {:.2f} degrees".format(top["turn"]))
    C.check(top["ground"] <= 0.03 and len(tot["airm"]) >= 20 and top["airm"] <= 0.03, "3. R15, the landing shot's margin: {:.3f} s; R9, the air shot's "
            "margin ({} frames a rocket meets him in the air): {:.3f} s".format(top["ground"], len(tot["airm"]), top["airm"]))
    C.check(top["box"] <= 0.5 and not line, "3. R10, R11: his box there, largest difference {:.3f} degrees; R12, R16: the clear lines as traced "
            "here (wrong: {})".format(top["box"], line[:6]))
    C.check(tot["lift"] == 0.0, "3. an enemy who leaves the ground by himself is never launched by him (R13 0)")
    up, errs, b = lift_scene(E, WR, *lines[0])
    bad += b
    C.check(up is not None and len(errs) > 15 and max(errs) <= 2 * E.DT + 1e-6, "4. R13: his rocket at the enemy's feet lifts him on frame {}; the "
            "seconds since then, {} frames, largest difference {:.3f} s".format(up, len(errs), max(errs)))
    full, bd, n0, other, b = ready_scene(E, WR, *lines[0])
    bad += b
    C.check(full == 1.0 and not bd and n0 >= 25 and other == (0.0, 0.0), "5. R14: 1 after 1.25 s ready; after a shot 0 on the {} frames it reloads, then a "
            "frame more each frame (wrong on {}); the rail in hand: 0 and unknown".format(n0, bd[:3]))
    bad += sight_scene(E, WR, *lines[1])
    C.check(not bad, "7. the 13 columns 0 and unknown on the other eight rows, every frame of every scene (bad: {})".format(sorted(set(bad))))
    C.finish()


if __name__ == "__main__":
    main()
