"""(3.1, W-105; BACKLOG B-14) The point trace: every instant shot's hit traces a thin line for every seat (a rule of the game), and each
seat's senses trace by its own per-player setting SENSE_POINT (game/game_sense_trace.py; on: a thin line, the student's; off: the
2-unit box, the teacher's, as it trained). Feeds the decision: may this game be the meld's game, the teacher's inputs as it trained
them and the student's senses and every shot a thin line as the real game's (owner 12-09, W-100)?

    python -m tests.tables.test_sense_trace [--frames 600] [--work <folder>]

On the CPU, below normal, no window (check 3's three games each in a process of its own: the engine keeps one world a process); toxicity (W-099's points: a ceiling edge 1 unit beside the line of a standing eye, the
box meets it at 157.78 units, the line passes to 685.78). Each check prints its numbers; exit 1 on a failure.
  1. the shot rule: the instant shot's line (game_weapons._shot_line, read by the shot and by the rail-would counter) equals
     World.trace with no box, to the bit, on 600 rays from the map's standing eyes and on W-099's ceiling (the box blocked at 157.78,
     the line to 685.78); the shot itself (_shot_instant): an enemy on the line at 400 units up is hit, one at 800 is not;
  2. the senses by the setting: two seats of one match at one eye, one on and one off: the item sight (the item rows' look, the item
     slots' and the beliefs' rule, game_sense_trace._sense_sees) of every item of the map from 26 eyes, each looking at every item:
     on equals the enemy sight's line test (in the cone, within 1,500 units, a point trace with the sight mask, fraction >= 0.999),
     off the old box rule, pair by pair; W-099's pair (the point sees the item, the box does not); the rays (_sense_rays_each,
     _sense_rays, _sense_rays_md) on W-099's ceiling: on, World.trace with no box; off, with the 2-unit box;
  3. two seats, two settings, a whole game: three games of 2 matches, the same seed and the same random actions (fire included),
     all off, all on, and seats 0 and 3 on with 1 and 2 off: every frame, every input group of a seat equals, to the bit, that seat's
     in the game where every seat plays its setting, and so does its item table (game/item_rows.py);
  4. the setting reaches a seat through the save (rule 10): 3.0d's end (its block lacks the name) plays off in the settings as
     loaded with its block (settings.read) and in its seats (set_seat_block); a block naming it on plays on; the file's value is on."""
import argparse
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

MAP = "toxicity"
CEIL_EYE = (-1265.0, 2095.0, 1026.1)                         # W-099: the ceiling 156.78 units up by the box, 685.78 by the line
ITEM_EYE, ITEM_AT = (-689.0, 1231.0, 1202.1), (-688.0, 1680.0, 1231.1)    # W-099: the point sees the item, the box does not
SAVE = os.path.join("runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")


def place(g, seats, eye, at=None, yaw=None, pitch=None):
    """the seats' origins so their eyes are at `eye` (standing), facing `at` (or yaw / pitch in degrees)"""
    import numpy as np
    eye = np.asarray(eye, np.float32)
    for s in seats:
        g.state[s, :3] = eye - np.array([0, 0, 26.0], np.float32)
        g.duck[s] = False
        if at is not None:
            d = np.asarray(at, np.float64) - eye
            g.yaw[s] = np.degrees(np.arctan2(d[1], d[0]))
            g.pitch[s] = -np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
        else:
            g.yaw[s], g.pitch[s] = yaw, pitch


def game(E, seed=3, matches=1):
    import numpy as np
    g = E.new_game(MAP, matches, seed)
    g.step(np.zeros((g.n, len(E.ACTION_DIMS)), np.int64))
    return g


# ------------------------------------------------------------------------------------------------------------ 1. the shot rule
def shot_rule(E):
    import numpy as np
    g = game(E)
    w = g.w
    up = np.array([0.0, 0.0, 1.0], np.float32)
    eye = np.asarray(CEIL_EYE, np.float32)
    R = float(E.W_RANGE[E.RG])
    fr, end = g._shot_line(eye[None], up[None], R)
    t = w.trace(eye, eye + up * np.float32(R), mask=g.sight)
    box = float(w.rays_each(eye[None], up[None, None], R, mask=g.sight)[0, 0]) * R
    C.check(float(fr[0]) == t["fraction"] and np.array_equal(end[0], (eye + up * (np.float32(R) * fr[0])).astype(np.float32)),
            "the shot's line on W-099's ceiling: {:.2f} units, World.trace with no box {:.2f} (equal to the bit); the 2-unit box "
            "{:.2f}".format(float(fr[0]) * R, t["fraction"] * R, box))
    C.check(box < float(fr[0]) * R - 8.0, "there the box is blocked short of the line: {:.2f} against {:.2f}".format(box, float(fr[0]) * R))
    rng = np.random.default_rng(105)
    eyes = (np.asarray(g.spawns, np.float32)[:, :3] + np.array([0, 0, 26.0], np.float32))
    eyes = eyes[rng.integers(0, len(eyes), 600)]
    d = rng.normal(size=(600, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    unequal, differs_box, n = 0, 0, 0
    for wpn in (E.RG, E.LG, E.MG, E.HMG, E.G):
        R = float(E.W_RANGE[wpn])
        fr, end = g._shot_line(eyes, d, R)
        bx = w.rays_each(eyes, d[:, None, :], R, mask=g.sight)[:, 0]
        for k in range(len(eyes)):
            t = w.trace(eyes[k], eyes[k] + d[k] * np.float32(R), mask=g.sight)
            unequal += int(float(fr[k]) != t["fraction"])
            differs_box += int(abs(float(fr[k]) - float(bx[k])) * R > 1.0)
            n += 1
    C.check(unequal == 0, "the shot's line against World.trace with no box: {} rays (rail, lightning, machine guns, gauntlet; 600 each "
            "from the map's standing eyes), {} unequal; {} of them differ from the 2-unit box by more than 1 unit".format(n, unequal, differs_box))
    # the shot itself: seat 0 fires the rail straight up from W-099's eye; seat 1 stands on the line, 400 or 800 units up
    for height, want in ((400.0, True), (800.0, False)):
        hits = []
        g._hit = lambda i, v, wpn, dmg, kdir, st: hits.append((int(i), int(v)))
        ts = np.asarray(g.state, np.float32).copy()
        ts[1, :3] = eye + np.array([0, 0, height], np.float32)
        rec = types.SimpleNamespace(target_state=ts, target_duck=np.zeros(g.n, bool), damage_book=None)
        eyes2 = np.repeat(eye[None], g.n, 0)
        aims = np.repeat(up[None], g.n, 0)
        g._shot_instant(rec, 0, E.RG, 1, E.WEAPONS[E.RG], [1], eyes2, aims)
        C.check(bool(hits) == want, "the rail fired up from W-099's eye, the enemy {:.0f} units up: {} (the line reaches 685.78, the box "
                "would stop at 156.78)".format(height, "hit" if hits else "not hit"))
    del g


# ------------------------------------------------------------------------------------------------------------ 2. the senses by the setting
def senses(E):
    import numpy as np
    g = game(E)
    w = g.w
    g.set_seat_values([0], {"SENSE_POINT": True})
    g.set_seat_values([1], {"SENSE_POINT": False})
    C.check(bool(g.seat("SENSE_POINT")[0]) and not bool(g.seat("SENSE_POINT")[1]), "seat 0 on, seat 1 off")
    items = np.asarray(g.item_pos, np.float32)
    eyes = list(np.asarray(g.spawns, np.float32)[:, :3] + np.array([0, 0, 26.0], np.float32)) + [np.asarray(ITEM_EYE, np.float32)]
    pairs = agree_on = agree_off = point_only = box_only = 0
    for e0 in eyes:
        for it in range(len(items)):
            place(g, (0, 1), e0, at=items[it])
            got = g.item_rows.sight(items[it:it + 1])[:2, 0]
            e = g._eye(g.state)[0].astype(np.float32)                   # (the eye as the game has it, the arithmetic as the rule's)
            to = items[it:it + 1] - e[None]
            dist = np.linalg.norm(to, axis=1) + 1e-6
            u = (to / dist[:, None]).astype(np.float32)
            in_range = bool(dist[0] < 1500.0)                           # (looking at it: in his cone)
            line = bool(w.lines(e[None], items[it][None], mask=g.sight)[0] >= 0.999) or bool(np.linalg.norm(items[it] - e) < 1)
            boxr = bool(w.rays_md(e[None], u, np.array([1500.0], np.float32), mask=g.sight)[0] * 1500.0 >= dist[0] - 24)
            pairs += 1
            agree_on += int(bool(got[0]) == (in_range and line))
            agree_off += int(bool(got[1]) == (in_range and boxr))
            point_only += int(bool(got[0]) and not got[1])
            box_only += int(bool(got[1]) and not got[0])
    C.check(agree_on == pairs and agree_off == pairs,
            "the item sight, {} eye-item pairs ({} eyes looking at each of {} items): the seat on agrees with the enemy sight's line test "
            "on {}, the seat off with the box rule on {}; seen by the line only {}, by the box only {}".format(
                pairs, len(eyes), len(items), agree_on, agree_off, point_only, box_only))
    place(g, (0, 1), ITEM_EYE, at=ITEM_AT)
    got = g.item_rows.sight(np.asarray([ITEM_AT], np.float32))[:2, 0]
    C.check(bool(got[0]) and not bool(got[1]), "W-099's pair (eye {}, item {}): seen by the seat on {}, by the seat off {}".format(
        ITEM_EYE, ITEM_AT, bool(got[0]), bool(got[1])))
    # the rays: two seats at W-099's ceiling eye, looking up
    eye = np.asarray(CEIL_EYE, np.float32)
    up = np.array([0, 0, 1.0], np.float32)
    o = np.repeat(eye[None], 2, 0)
    line = w.trace(eye, eye + up * 2000.0, mask=g.sight)["fraction"]
    box = w.trace(eye, eye + up * 2000.0, mins=np.full(3, -1.0, np.float32), maxs=np.full(3, 1.0, np.float32), mask=g.sight)["fraction"]
    each = g._sense_rays_each([0, 1], o, np.repeat(up[None, None], 2, 0), 2000.0, mask=g.sight)[:, 0]
    shared = g._sense_rays([0, 1], o, up[None], 2000.0, mask=g.sight)[:, 0]
    md = g._sense_rays_md([0, 1], o, np.repeat(up[None], 2, 0), np.full(2, 2000.0, np.float32), mask=g.sight)
    ok = all(float(x[0]) == line and float(x[1]) == box for x in (each, shared, md))
    C.check(ok, "the rays up from W-099's ceiling eye (2,000 units, sight mask): rays_each / rays / rays_md give the seat on {} / {} / {} "
            "units (World.trace, no box: {:.2f}), the seat off {} / {} / {} (the 2-unit box: {:.2f})".format(
                *["{:.2f}".format(float(x[0]) * 2000) for x in (each, shared, md)], line * 2000,
                *["{:.2f}".format(float(x[1]) * 2000) for x in (each, shared, md)], box * 2000))
    pm = w.trace(eye, eye + up * 2000.0, mask=E.PLAYER_MASK)["fraction"]
    each_p = g._sense_rays_each([0], o[:1], up[None, None], 2000.0)[0, 0]
    C.check(float(each_p) == pm, "a sense ray with the player's mask (mask None) on: {:.2f} units, World.trace with that mask and no box "
            "{:.2f}".format(float(each_p) * 2000, pm * 2000))
    del g


# ------------------------------------------------------------------------------------------------------------ 3. two seats, two settings
ON_SEATS = (0, 3)


def play_child(kind, out_path, frames):
    """one of the three games (a process of its own: the engine keeps one world a process): kind off / on / mixed; every frame's input
    groups, item tables and places saved to out_path"""
    import numpy as np
    C.setup()
    import duel_env_ffa as E
    g = E.new_game(MAP, 2, 11)
    g.set_seat_values(np.arange(g.n), {"SENSE_POINT": kind == "on"})
    if kind == "mixed":
        g.set_seat_values(list(ON_SEATS), {"SENSE_POINT": True})
    rng = np.random.default_rng(7)
    obs, tabs, places = {}, [], []
    for t in range(frames):
        a = np.stack([rng.integers(0, d_, g.n) for d_ in E.ACTION_DIMS], 1).astype(np.int64)
        o = g.step(a)[0]
        for grp, v in o.items():
            obs.setdefault(grp, []).append(np.asarray(v).copy())
        tabs.append(g.item_rows.table()["values"].copy())
        places.append(np.asarray(g.state[:, :3]).copy())
    np.savez(out_path, point=np.asarray(g.seat("SENSE_POINT"), bool), places=np.stack(places), tables=np.stack(tabs),
             **{"g_" + k: np.stack(v) for k, v in obs.items()})


def two_settings(frames, work):
    import subprocess
    import numpy as np
    outs = {k: os.path.join(work, "sense_{}.npz".format(k)) for k in ("off", "on", "mixed")}
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1")
    ps = [subprocess.Popen([sys.executable, "-m", "tests.tables.test_sense_trace", "--play", k, o, str(frames)], cwd=ROOT, env=env_,
                           creationflags=C.child_flags(), stdout=subprocess.DEVNULL, stderr=open(o + ".log", "w"))
          for k, o in outs.items()]
    codes = [p.wait() for p in ps]
    if not C.check(codes == [0, 0, 0], "the three games played, each in its own process: exits {}".format(codes)):
        return
    Z = {k: np.load(o) for k, o in outs.items()}
    point = Z["mixed"]["point"]
    n = len(point)
    C.check(point.tolist() == [s in ON_SEATS for s in range(n)] and not Z["off"]["point"].any() and Z["on"]["point"].all(),
            "the seats' settings: all off, all on, mixed {}".format(point.tolist()))
    same_places = np.array_equal(Z["mixed"]["places"], Z["on"]["places"]) and np.array_equal(Z["mixed"]["places"], Z["off"]["places"])
    C.check(same_places, "the three games' players stand in the same places on every frame (the same actions, the shots a thin line "
            "for every seat)")
    groups = sorted(k for k in Z["mixed"].files if k.startswith("g_"))
    bad, rows = [], 0
    for s in range(n):
        ref = Z["on"] if point[s] else Z["off"]
        for k in groups:
            a, b = Z["mixed"][k][:, s], ref[k][:, s]
            rows += len(a)
            eq = np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=tuple(range(1, a.ndim))) if a.dtype.kind == "f" else \
                np.all(a == b, axis=tuple(range(1, a.ndim)))
            if not eq.all():
                bad.append((int(np.argmin(eq)), s, k[2:]))
        ta, tb = Z["mixed"]["tables"][:, s], ref["tables"][:, s]
        if not np.array_equal(ta, tb, equal_nan=True):
            bad.append((-1, s, "item table"))
    frames_n = len(Z["mixed"]["places"])
    C.check(not bad, "{} frames x {} seats, {} groups: {} seat-group-frames and {} item tables of the mixed game, each against its seat's "
            "own setting's game: {} unequal{}".format(frames_n, n, len(groups), rows, frames_n * n, len(bad),
                                                   (" first " + str(bad[:6])) if bad else ""))
    differ = sorted({k[2:] for k in groups if not np.array_equal(Z["on"][k], Z["off"][k], equal_nan=True)})
    tab_differ = not np.array_equal(Z["on"]["tables"], Z["off"]["tables"], equal_nan=True)
    C.check(bool(differ), "the setting matters here: the groups that differ between the all-on and the all-off games: {}; the item "
            "tables differ: {}".format(", ".join(differ) or "none", tab_differ))


# ------------------------------------------------------------------------------------------------------------ 4. through the save
def through_save(E, main):
    import numpy as np
    import settings
    from checks.torch_seats import Record
    rec = Record(os.path.join(main, "data", SAVE))
    block, _ = rec.player_block()
    flat = {k: v for part in block.values() for k, v in part.items()}
    saved = rec._ck_record["player"] or {}                     # (the block as saved; the reader fills a name added after it with its value
    C.check("SENSE_POINT" not in saved and flat.get("SENSE_POINT") is False,   # before: 3.0e, teacher/train/save30.py player_block)
            "3.0d's end's saved block names SENSE_POINT: {}; as read (save30.player_block): {}".format("SENSE_POINT" in saved,
                                                                                                     flat.get("SENSE_POINT")))
    S_t = settings.read(settings.DEFAULT, player={p: {k: v for k, v in ns.items() if k in saved} for p, ns in block.items()})
    S_f = settings.read(settings.DEFAULT)
    C.check(S_t.SENSE_POINT is False and S_f.SENSE_POINT is True,
            "the settings as loaded with 3.0d's end's block: SENSE_POINT {}; the file's own: {}".format(S_t.SENSE_POINT, S_f.SENSE_POINT))
    g = E.new_game(MAP, 1, 5)
    g.set_seat_block([0], saved)
    student = dict(flat, SENSE_POINT=True)
    g.set_seat_block([1], student)
    C.check(g.seat("SENSE_POINT").tolist() == [False, True],
            "seats by their saves' blocks (set_seat_block): 3.0d's end {}, a block naming it on {}".format(*g.seat("SENSE_POINT").tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--work", default=None)
    ap.add_argument("--play", nargs=3, default=None)
    a = ap.parse_args()
    if a.play:
        return play_child(a.play[0], a.play[1], int(a.play[2]))
    main_root = C.setup()
    import tempfile
    work = a.work or tempfile.mkdtemp(prefix="test_sense_trace_")
    os.makedirs(work, exist_ok=True)
    import duel_env_ffa as E
    shot_rule(E)
    senses(E)
    two_settings(a.frames, work)
    through_save(E, main_root)
    C.finish()


if __name__ == "__main__":
    main()
