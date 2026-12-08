"""The replay proof: this repository's game fed a reference recording's seeds and action stream, compared on every frame.

    python -m tests.replay.play <recording.npz> [<recording.npz> ...] [--out <folder>] [--frames N]

The game's data folder is `data/game/` at the repository's root or QLBOT2_DATA; the engine's library `data/game/qsim.dll` or
QLBOT2_QSIM. Compared on every frame: the 907 inputs of every seat, the movement network's inputs, the pay, the done flags, and the
hash of every attribute of the game object (a static attribute, such as the route fields, on the frames the reference hashed it: every
100th and the last). An attribute the reference has and the game no longer has is listed, not failed (a cut removes state); one whose
value differs is a difference. Exit 0 when every recording replays identical, 1 otherwise.

The interpreter is pinned (settings/interpreter.toml: Python 3.12.7, numpy 2.0.2, scipy 1.13.1, Anaconda's, the one 3.0c trains
with): the settings loader refuses another, and this tool refuses before it starts (exit 2), with the same check."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.replay.common import pin, state_digest, digest, SKIPPED  # noqa: E402

GAME_ROOT = [ROOT]                   # the repository whose game/ and settings/ are replayed (--game-root)
GAME = os.path.join(ROOT, "game")


ENTRY = "duel_env_ffa"              # the game's module that builds a game (new_game)
def env_check(paths):
    """the interpreter against the pin (settings/interpreter.toml, the settings loader's own check) and against each recording's
    versions where it stores them: a list of the differences"""
    import numpy as np
    sys.path.insert(0, GAME_ROOT[0])
    import settings
    out = list(settings.interpreter_differences())
    have = settings.interpreter_versions()
    for p in paths:
        want = json.loads(str(np.load(p)["meta"])).get("versions") or {}
        bad = ["{} {} here, {} in the recording".format(k, have.get(k), v) for k, v in want.items() if have.get(k) != v]
        if bad:
            out.append("{}: {}".format(os.path.basename(p), ", ".join(bad)))
    return out


def build(meta):
    """the game set up as the reference recording's was: from the settings file (stage 2 on: the game's new_game), else as the
    trainer's worker set up stage 1's copy"""
    sys.path.insert(0, os.path.join(GAME_ROOT[0], "game"))
    if not os.path.exists(os.path.join(GAME_ROOT[0], "settings", "game.toml")):
        return build_stage1(meta)
    import importlib
    import paths as P
    from tests.replay import common as C
    ref = meta.get("ref_root") or os.path.dirname(os.path.dirname(os.path.dirname(meta["worker_args"]["bsp"])))
    C.PATH_ROOTS[:] = [(P.REPO, ref)]
    E = importlib.import_module(ENTRY)
    if not hasattr(E, "new_game"):                          # (a tree from before part B: its wrapper module built the game)
        E = importlib.import_module("duel_env_ffa30c")
    wa = meta["worker_args"]
    env = E.new_game(meta["map"], int(wa["matches"]), int(wa["seed"]))
    return E, env, (lambda c: None)       # (the curriculum's values are the settings file's: the trainer's message changes nothing)


def build_stage1(meta):
    """stage 1 (the copy): the game still reads 3.0c's environment, and the trainer's worker sets its attributes"""
    import paths as P
    from tests.replay import common as C
    ref = meta.get("ref_root") or os.path.dirname(os.path.dirname(os.path.dirname(meta["worker_args"]["bsp"])))
    C.PATH_ROOTS[:] = [(P.REPO, ref)]
    env = dict(meta["env"])
    for k, v in list(env.items()):
        if isinstance(v, str) and os.path.normcase(v).startswith(os.path.normcase(ref)):
            env[k] = os.path.join(P.REPO, os.path.relpath(v, ref))
    for k in ("QLBOT_ROOT",):
        env.pop(k, None)
    os.environ.update(env)
    import importlib
    E = importlib.import_module(meta["env_module"])
    wa = meta["worker_args"]
    mp = meta["map"]
    nav = os.path.join(P.REPO, "data", "maps", "nav_{}_sim.json".format(mp))
    teacher = os.path.join(P.REPO, os.path.relpath(wa["teacher"], ref)) if wa.get("teacher") else None
    import numpy as np
    env_ = E.DuelEnv(os.path.join(P.REPO, "data", "maps", mp + ".bsp"), n_matches=int(wa["matches"]), seed=int(wa["seed"]),
                     nav=nav if os.path.exists(nav) else None, close_p=1.0, loadout=wa["loadout"], teacher=teacher)
    # the trainer's worker (sim/train_duel_rnn.py, worker()), its writes in its order
    env_.item_reward = float(wa["item_reward"])
    env_.item_seek = float(os.environ.get("ITEM_SEEK", "0"))
    env_.intent_seek, env_.item_loss = float(wa["intent_seek"]), float(wa["item_loss"])
    env_.stack_p, env_.near_item_p = float(wa["stack_p"]), float(wa["near_item_p"])
    env_.drill_p = float(wa["drill_p"])
    rf = tuple(wa["react_frames"])
    env_.react_frames, env_.acquire_frames = rf[0], rf[1]
    env_.kind_p = tuple(wa["kind_p"])
    if env_.lab is not None:
        raise SystemExit("a test map: not 3.0c's")
    env_.bot_p = float(wa["bot_p"])
    if wa["loadout_p"]:
        env_.loadout_p = tuple(wa["loadout_p"])
    env_.lab_items_p = float(wa["lab_items_p"])
    env_.lab_gun_p = float(wa["lab_gun_p"])
    env_.dmg_taken_w = float(wa["dmg_taken_w"])
    env_.no_walk = bool(wa["no_walk"])
    env_.arena_len, env_.arena_full_p = float(wa["arena_len"]), float(wa["arena_full"])
    W = E.WEAPONS
    if os.environ.get("ARENA_SETS"):
        env_.arena_sets = [tuple(W.index(x) for x in s_.split(",")) for s_ in os.environ["ARENA_SETS"].split(";")]
    if os.environ.get("ARENA_ROOMS"):
        env_.arena_rooms = tuple({"box": 1, "env": 2, "yard": 3}[x] for x in os.environ["ARENA_ROOMS"].split(","))
    if os.environ.get("ARENA_STACK") == "0":
        env_.arena_stack = False
    env_.sg_spawn = os.environ.get("NO_SG_SPAWN") != "1"
    env_.drill_weapons = tuple(W.index(w) for w in wa["drill_weapons"].split(","))
    if hasattr(env_, "teach_runs"):
        skip_ = (os.environ.get("TEACHER_SKIP") or "").split(",")
        env_.teach_runs = "none" if mp in skip_ else ("jump" if mp + ":item" in skip_ else "all")
    if hasattr(env_, "count_even"):
        env_.count_even = True
    G = int(wa["group"])
    if hasattr(env_, "legs_keep_who"):
        i_ = np.arange(env_.n)
        env_.legs_keep_who = ~((i_ >= env_.n // 2) & (i_ % G % 2 == 1))
    if hasattr(env_, "rc_mine"):
        i_ = np.arange(env_.n)
        env_.rc_mine = ~((i_ >= env_.n // 2) & (i_ % G % 2 == 1))
    env_.round_t[:] = 1e9
    env_._teach_update()

    def curriculum(c):
        env_.close_p, env_.round_len, env_.dmg_reward, env_.intent_seek = c

    return E, env_, curriculum


WATCH = [None, False, {}]            # --watch <out.json> [--project]: the narrowed attributes' hashes a frame (tests/replay/narrowed.py)
STATES = [None, {}]                 # --states <out.json>: every attribute's hash a frame (run-length), to compare two games (compare_states.py)
EVENTS = [None, None]               # --events <out.json>: what happened in the replayed game (deaths, teleports, pickups by item, shots by weapon)
MOMENTS = [None]                    # --moments: the saved moments are compared by name (a dump a full frame), not by one hash


def replay(path, frames=None, quiet=False):
    import numpy as np
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    E, env, curriculum = build(meta)
    T = int(frames or meta["frames"])
    names = [str(x) for x in z["state_names"]]
    ref_state = z["state"]
    rep = dict(recording=os.path.basename(path), map=meta["map"], seats=int(meta["n"]), frames=T, diffs=[], first=None,
               missing_attrs=[], new_attrs=[])
    diffs = rep["diffs"]

    def fail(t, what, detail):
        if rep["first"] is None:
            rep["first"] = dict(frame=t, what=what, detail=detail)
        if len(diffs) < 200:
            diffs.append(dict(frame=t, what=what, detail=detail))

    o0 = _row(env.observe())
    lx0 = env.legs_prep() if getattr(E, "LEGS_IN", False) else None
    _cmp_arr(fail, -1, "inputs", z["obs0"], o0)
    if lx0 is not None:
        _cmp_arr(fail, -1, "legs inputs", z["legs_x0"], lx0)
    from tests.replay.renamed import as_old
    s0 = as_old(state_digest(env))                          # (attributes renamed since: under the recording's names, renamed.py)
    if os.path.exists(os.path.join(GAME_ROOT[0], "settings", "game.toml")):
        for k_ in FIRST_MESSAGE:                              # (built from the settings, the game holds the curriculum's values from the
            if k_ in names and k_ in s0:                      # start; the reference's frame -1 was hashed before the trainer's first
                s0[k_] = z["state0"][names.index(k_)].decode()     # message: not compared on frame -1, compared from frame 0 on)
    _cmp_state(fail, -1, names, z["state0"], s0, rep)
    _watch(env, -1)
    _states(env, -1, s0)
    act, lgn = z["act"], z["lgn"]
    ans_k = ("bel", "ok", "band", "ztop", "fut")
    ans_v = {k: z[k] for k in ans_k}
    fsn, fsn_on = z["fsn"], z["fsn_on"]
    want = z["want"]
    hev_call = z["hev_call"] if "hev_call" in z.files else None
    hev_ref = z["hev"] if "hev" in z.files else None
    obs_r, rew_r, done_r, lx_r = z["obs"], z["rew"], z["done"], z["legs_x"]
    rollout = int(meta["rollout"])
    gate = float(meta["brain_g"])
    t0 = time.perf_counter()
    tstep = 0.0
    maxd = dict(inputs=0.0, pay=0.0, legs=0.0)
    for t in range(T):
        if t % rollout == 0:
            curriculum((0.0, 120.0, float(meta["trainer_live"].get("DMG_REWARD", 0.005)), 1.0))
            env.set_brain_g(np.full(env.n, gate, np.float32))
        if hev_call is not None and hev_call[t]:              # (the network's head ticked: its events fetched before the step)
            hv = digest(np.asarray(env.head_events(), np.float32))
            if hv != hev_ref[t].decode():
                fail(t, "head events", "differ")
        if fsn_on[t]:
            env.fg_score = np.asarray(fsn[t], np.float32)
        env.brain_in({k: ans_v[k][t] for k in ans_k})
        env.legs_lg = lgn[t]
        before = _events_before(env) if EVENTS[0] is not None else None
        ts = time.perf_counter()
        obs, rew, done, info = env.step(act[t])
        obs = _row(obs)
        if want[t]:                                           # (the trainer's worker on a tick's frame, FG22: the fight options' numbers
            env.fight_feat()                                  # for the coming readings, which the game keeps)
        lx = env.legs_prep() if lx0 is not None else None
        tstep += time.perf_counter() - ts
        maxd["inputs"] = max(maxd["inputs"], _cmp_arr(fail, t, "inputs", obs_r[t], obs))
        maxd["pay"] = max(maxd["pay"], _cmp_arr(fail, t, "pay", rew_r[t], rew))
        _cmp_arr(fail, t, "done", done_r[t], done)
        if lx is not None:
            maxd["legs"] = max(maxd["legs"], _cmp_arr(fail, t, "legs inputs", lx_r[t], lx))
        full = (ref_state[t] != SKIPPED.encode()).all() if len(ref_state) > t else True
        st = state_digest(env, slow=set(n for n, v in zip(names, ref_state[t]) if v == SKIPPED.encode()), full=False) if not full else state_digest(env)
        st = as_old(st)
        if MOMENTS[0] is not None:
            st.pop("mom_bank", None)
            if full and hasattr(env, "mom_bank"):
                from tests.replay.common import moments_digest
                MOMENTS[1][t] = moments_digest(env.mom_bank, getattr(E, "INPUT_SRC", None))
        _cmp_state(fail, t, names, ref_state[t], st, rep)
        _watch(env, t)
        _states(env, t, st)
        if before is not None:
            _events_after(E, env, before)
        if not quiet and (t + 1) % 1000 == 0:
            print("  {} frame {}: {} differences so far ({:.0f} s)".format(meta["map"], t + 1, len(diffs), time.perf_counter() - t0), flush=True)
    rep["seconds"] = time.perf_counter() - t0
    rep["step_seconds"] = tstep
    rep["seat_frames"] = T * int(meta["n"])
    rep["largest"] = maxd
    rep["identical"] = rep["first"] is None
    if MOMENTS[0] is not None:
        json.dump(MOMENTS[1], open(MOMENTS[0], "w"))
    if WATCH[0] is not None:
        json.dump(WATCH[2], open(WATCH[0], "w"))
    if STATES[0] is not None:
        json.dump(STATES[1], open(STATES[0], "w"))
    if EVENTS[0] is not None:
        ev = EVENTS[1]
        W = list(getattr(E, "WEAPONS", ()))
        ev["shots"] = {w: int(env.stats.get(w + "_shots", 0)) for w in W}
        ev["games"] = [float(x) for x in env.stats.get("games", [])]
        ev["overtime"] = [float(x) for x in env.stats.get("overtime", [])]
        ev["pro_start"] = [float(x) for x in env.stats.get("pro_start", [])]
        ev["pick_drop"] = int(env.stats.get("pick_drop", 0))
        ev["items_on_map"] = sorted(set(_item_name(E, d) for d in env.item_def))
        ev["frames"], ev["seats"] = T, int(env.n)
        json.dump(ev, open(EVENTS[0], "w"), indent=1)
    return rep


def _item_name(E, d):
    """an item's name from its definition (kind, value, respawn, cap, label)"""
    kind, val, _, _, lab = d
    W = list(getattr(E, "WEAPONS", ()))
    if kind == "wp":
        return "weapon " + W[int(val)]
    if kind == "am":
        return "ammo " + W[int(val)]
    if kind == "pack":
        return "ammo pack"
    return "{} {}".format({"hp": "health", "ar": "armor"}.get(kind, kind), lab or int(val))


def _events_before(env):
    import numpy as np
    return dict(hp=np.asarray(env.hp).copy(), pos=np.asarray(env.state)[:, :3].copy(), up=np.asarray(env.item_up).copy(),
                life=np.asarray(env.life_t).copy())


def _events_after(E, env, b):
    """(--events) this frame's deaths (health from above 0 to 0 or below), teleports (a move of over 100 units in one frame while
    alive before and after, in the same life, ending within 150 units of a teleporter's exit), pickups (an item of a match there before the frame and taken after it)"""
    import numpy as np
    ev = EVENTS[1]
    hp, pos, up, life = np.asarray(env.hp), np.asarray(env.state)[:, :3], np.asarray(env.item_up), np.asarray(env.life_t)
    ev["deaths"] = ev.get("deaths", 0) + int(((b["hp"] > 0) & (hp <= 0)).sum())
    moved = np.linalg.norm(pos - b["pos"], axis=1)
    jump = (moved > 100.0) & (b["hp"] > 0) & (hp > 0) & (life >= b["life"])
    outs = np.asarray(env.tele_out, np.float64).reshape(-1, 3)
    near_exit = (np.linalg.norm(pos[:, None, :] - outs[None, :, :], axis=2) < 150.0).any(1) if len(outs) else np.zeros(len(pos), bool)
    ev["teleports"] = ev.get("teleports", 0) + int((jump & near_exit).sum())
    ev["other_jumps_over_100"] = ev.get("other_jumps_over_100", 0) + int((jump & ~near_exit).sum())     # (placed by a round's start)
    picks = ev.setdefault("pickups", {})
    for m, k in zip(*np.nonzero(b["up"] & ~up)):
        nm = _item_name(E, env.item_def[int(k)])
        picks[nm] = picks.get(nm, 0) + 1


def _states(env, t, st):
    """(--states) every attribute's hash on frame t, run-length coded by attribute ([hash, first frame, frames]); with --project
    the attributes changed since part 1 (narrowed.py's SINCE_PART1) of the game before are put through their function first"""
    if STATES[0] is None:
        return
    from tests.replay.narrowed import SINCE_PART1
    for k, h in st.items():
        if WATCH[1] and k in SINCE_PART1 and h != SKIPPED:
            h = digest(SINCE_PART1[k][1](getattr(env, k)))
        runs = STATES[1].setdefault(k, [])
        if runs and runs[-1][0] == h and runs[-1][1] + runs[-1][2] == t:
            runs[-1][2] += 1
        else:
            runs.append([h, t, 1])


def _row(obs):
    """the game's inputs as list 30c's row a seat: a game that hands out named groups is flattened by the teacher's statement
    (teacher/inputs_30c.py); an older game's row is its own"""
    if isinstance(obs, dict):
        from teacher.inputs_30c import flatten
        return flatten(obs)
    return obs


def _watch(env, t):
    """(--watch) the narrowed attributes' hashes on frame t; with --project, of the game before the change put through narrowed.py"""
    if WATCH[0] is None:
        return
    from tests.replay.narrowed import NARROWED
    row = {}
    for k, (_, f) in NARROWED.items():
        if hasattr(env, k):
            v = getattr(env, k)
            row[k] = digest(f(v) if WATCH[1] else v)
    WATCH[2][t] = row


def _cmp_arr(fail, t, what, ref, new):
    import numpy as np
    ref = np.asarray(ref)
    new = np.asarray(new)
    if ref.shape != new.shape:
        fail(t, what, "shape {} against the reference's {}".format(new.shape, ref.shape))
        return float("inf")
    if ref.dtype != new.dtype and not (ref.dtype.kind == new.dtype.kind == "b"):
        fail(t, what, "dtype {} against the reference's {}".format(new.dtype, ref.dtype))
    if ref.dtype.kind == "b":
        bad = ref != new
        if bad.any():
            fail(t, what, "{} entries differ".format(int(bad.sum())))
            return 1.0
        return 0.0
    a, b = ref.astype(np.float64), new.astype(np.float64)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not same.all():
        d = np.where(same, 0.0, np.abs(a - b))
        d = np.where(np.isnan(d), np.inf, d)
        idx = np.unravel_index(int(np.argmax(d)), d.shape)
        fail(t, what, "{} entries differ, largest {:.6g} at {}".format(int((~same).sum()), float(d.max()), tuple(int(i) for i in idx)))
        return float(d.max())
    return 0.0


FIRST_MESSAGE = ("close_p", "round_len", "dmg_reward", "intent_seek")     # the trainer's curriculum message's attributes
NOT_COMPARED = {
    "_pvs_key": "a cache key that holds id() of the state array: it differs between any two processes, the reference against itself too",
}


def _cmp_state(fail, t, names, ref_row, st, rep):
    bad = []
    for k, h in zip(names, ref_row):
        if k in NOT_COMPARED or (MOMENTS[0] is not None and k == "mom_bank"):
            continue
        h = h.decode() if isinstance(h, bytes) else str(h)
        if h == SKIPPED:
            continue
        if k not in st:
            if h != "<absent>" and k not in rep["missing_attrs"]:
                rep["missing_attrs"].append(k)
            continue
        if st[k] == SKIPPED:
            continue
        if h == "<absent>":
            continue
        if st[k] != h:
            from tests.replay.narrowed import NARROWED
            if k in NARROWED:                                 # (narrowed on purpose: proven against the game before, compare_watch.py)
                if k not in rep.setdefault("narrowed_attrs", []):
                    rep["narrowed_attrs"].append(k)
                continue
            bad.append(k)
    for k in st:
        if k not in names and k not in rep["new_attrs"]:
            rep["new_attrs"].append(k)
    if bad:
        fail(t, "state", "{} attributes differ: {}".format(len(bad), ", ".join(bad[:20])))


def run_each(a):
    """every recording replayed by a child process of its own (at most a.jobs at once); their reports"""
    import subprocess
    import tempfile
    from tests.replay.common import child_flags
    todo = list(a.recordings)
    run, reps = [], []
    tmp = a.work or tempfile.mkdtemp(prefix="replay_")
    os.makedirs(tmp, exist_ok=True)
    k = 0
    while todo or run:
        while todo and len(run) < a.jobs:
            p = todo.pop(0)
            k += 1
            rp = os.path.join(tmp, "r{}.json".format(k))
            cmd = [sys.executable, "-m", "tests.replay.play", p, "--report", rp, "--show", "0", "--game-root", GAME_ROOT[0]] + \
                []
            if a.frames:
                cmd += ["--frames", str(a.frames)]
            if a.coverage:
                cmd += ["--coverage", rp + ".cov.json"]
            if a.moments:
                cmd += ["--moments", os.path.join(a.moments, os.path.basename(p) + ".moments.json")]
            if a.watch:
                cmd += ["--watch", os.path.join(a.watch, os.path.basename(p) + ".watch.json")]
            if a.states:
                cmd += ["--states", os.path.join(a.states, os.path.basename(p) + ".states.json")]
            if a.events:
                cmd += ["--events", os.path.join(a.events, os.path.basename(p) + ".events.json")]
            if a.project:
                cmd += ["--project"]
            run.append((p, rp, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=child_flags())))
        time.sleep(1)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    reps.extend(json.load(open(r[1])))
                else:
                    reps.append(dict(recording=os.path.basename(r[0]), map="?", frames=0, seats=0, seat_frames=0, identical=False,
                                     first=dict(frame=-1, what="the replay failed", detail=err[-1500:]), diffs=[], largest=dict(inputs=0, pay=0, legs=0),
                                     seconds=0, step_seconds=0, missing_attrs=[], new_attrs=[]))
    if a.coverage:
        merged = {}
        for f in os.listdir(tmp):
            if f.endswith(".cov.json"):
                for k_, v_ in json.load(open(os.path.join(tmp, f))).items():
                    merged.setdefault(k_, set()).update(v_)
        json.dump({k_: sorted(v_) for k_, v_ in merged.items()}, open(a.coverage, "w"))
    reps.sort(key=lambda r: r["recording"])
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--report", default=None, help="write the reports here (json)")
    ap.add_argument("--show", type=int, default=12, help="print this many of the first differences")
    ap.add_argument("--jobs", type=int, default=4, help="recordings replayed at once, each in its own process (on cores 14 to 17)")
    ap.add_argument("--coverage", default=None, help="write the game's executed lines here (json; one recording a process)")
    ap.add_argument("--work", default=None, help="a folder for the child processes' reports (default: a new temporary folder)")
    ap.add_argument("--game-root", default=ROOT, help="the repository whose game/ and settings/ are replayed (default: this one)")
    ap.add_argument("--moments", default=None, help="compare the saved moments by name: write their digests here (json; one recording)")
    ap.add_argument("--watch", default=None, help="write the narrowed attributes' hashes a frame here (json; one recording; a folder for several)")
    ap.add_argument("--states", default=None, help="write every attribute's hash a frame here (json; one recording; a folder for several)")
    ap.add_argument("--events", default=None, help="write what happened in the game (deaths, teleports, pickups, shots) here (json; one recording; a folder for several)")
    ap.add_argument("--project", action="store_true", help="with --watch or --states: the game before the change, its narrowed attributes put through narrowed.py")
    a = ap.parse_args()
    GAME_ROOT[0] = os.path.abspath(a.game_root)
    pin()
    bad = env_check(a.recordings) if os.path.exists(os.path.join(GAME_ROOT[0], "settings", "interpreter.toml")) else []
    if bad:
        print("REFUSED: this interpreter is not the pinned one (settings/interpreter.toml; the game's numbers depend on numpy's and "
              "scipy's versions):\n  " + "\n  ".join(bad))
        sys.exit(2)
    reps = []
    if len(a.recordings) > 1:                                # (each recording in a process of its own, as each reference was recorded)
        reps = run_each(a)
    else:
        cov = None
        if a.coverage:
            import glob
            from tests.replay.common import Coverage
            cov = Coverage(glob.glob(os.path.join(GAME_ROOT[0], "game", "*.py")))
            cov.start()
        if a.moments:
            MOMENTS[:] = [a.moments, {}]
        if a.watch:
            WATCH[:] = [a.watch, a.project, {}]
        WATCH[1] = a.project
        if a.states:
            STATES[:] = [a.states, {}]
        if a.events:
            EVENTS[:] = [a.events, {}]
        reps = [replay(a.recordings[0], a.frames)]
        if cov:
            cov.stop()
            json.dump({os.path.relpath(f, ROOT).replace("\\", "/"): v for f, v in cov.result().items()}, open(a.coverage, "w"))
    for r in reps:
        print("{} ({}): {} frames x {} seats = {} seat-frames; {}; largest difference inputs {} pay {} legs inputs {}; {:.0f} s ({:.0f} s stepping)".format(
            r["recording"], r["map"], r["frames"], r["seats"], r["seat_frames"],
            "IDENTICAL" if r["identical"] else "DIFFERENT from frame {} ({}: {})".format(r["first"]["frame"], r["first"]["what"], r["first"]["detail"]),
            r["largest"]["inputs"], r["largest"]["pay"], r["largest"]["legs"], r["seconds"], r["step_seconds"]), flush=True)
        for d_ in r["diffs"][:a.show]:
            print("    frame {frame}: {what}: {detail}".format(**d_))
        if r["missing_attrs"]:
            print("  attributes the game no longer has: {}: {}".format(len(r["missing_attrs"]), ", ".join(sorted(r["missing_attrs"]))))
        if r.get("narrowed_attrs"):
            print("  attributes narrowed on purpose (their proof: compare_watch.py): {}".format(", ".join(sorted(r["narrowed_attrs"]))))
        if r["new_attrs"]:
            print("  attributes the reference does not have: {}".format(", ".join(r["new_attrs"][:30])))
    if a.report:
        json.dump(reps, open(a.report, "w"), indent=1)
    ok = all(r["identical"] for r in reps)
    print("REPLAY: " + ("IDENTICAL on every recording" if ok else "NOT IDENTICAL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
