"""Stage 0: record a reference replay from the first repository's game at 3.0c (its code at 47f2017, archived to a folder).

    python -m tests.replay.record --ref <the archived tree> --map bloodrun --seed 7 --frames 3000 --out <file.npz>

What plays: the first repository's own trainer worker (`sim/train_duel_rnn.py`'s `worker`, driven through a stand-in for its pipe), so
the game is built, set and stepped exactly as 3.0c's training does it: the simulator module the run loads (`duel_env_ffa30c`, list 30c's
907 inputs), the environment 3.0c's `train.cmd` (and the `aim2_env.cmd` it calls) sets, the trainer's own environment writes that reach
the simulator (SOLO_SELF, FG22, WIN_SHAPE_G, TEACHER_SKIP), the worker's arguments from the command's last line, the curriculum message,
the brain's gate, and the values the run's live file holds at its end (`live_checks.json`, clock 25), set before the import (the
simulator's own `live_set` defines a live value as "the module as if it had started so").

The actions: a fixed-seed random player (each output uniform; the turn and pitch turned toward the enemy on 70% of the frames, as the
first repository's identity replays did; fire half the frames), the legs' switch off for every seat (3.0c's trainer sets it off for his
seats and every league file: `--no-switch 1`), the keep column (`--held 1`) random, and the network's per-frame messages to the game
(the movement branch's logits, the brain's answer, the lever's score) random within their ranges. Everything the game is given is
stored, so the replay feeds the same.

Per frame it stores: the 907 inputs, the movement network's 61 inputs, the pay, the done flags, a hash of the worker's whole reply, and
a hash of every attribute of the game object (its arrays, numbers, random generators). It also logs every file the game opens and the
simulator's lines executed."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.replay.common import pin, state_digest, digest, Coverage  # noqa: E402

NOT_SETTINGS = ("GPU_MEM_FRACTION", "LEARN", "OPENBLAS_NUM_THREADS", "PYTHONFAULTHANDLER", "ROOT")


def reference_environment(ref, cmd, live):
    """(environment for the simulator, the trainer's arguments) as 3.0c's command and held live values give them"""
    sys.path.insert(0, os.path.join(ref, "tools", "run"))
    import check_settings as CS
    env, args = CS.read_cmd(cmd)
    env = {k: (os.path.join(ref, v) if v.startswith(("data\\", "docs\\")) else v) for k, v in env.items()
           if k not in NOT_SETTINGS and v != ""}
    env.update(SOLO_SELF="1",                                 # the trainer's own writes (--solo-self-drive 1, --fight22 1, --gamma)
               FG22="1", WIN_SHAPE_G=repr(float(args["--gamma"])), TEACHER_SKIP="")
    lv = json.load(open(live, encoding="utf-8"))
    sys.path.insert(0, os.path.join(ref, "sim"))
    import train_duel_rnn as T                                # (its top imports numpy only; torch is imported inside main)
    sim_live = {k: v for k, v in lv.items() if k not in T.LIVE_TRAINER}
    for k, v in sim_live.items():
        env[k] = str(v)                                       # (live_read: vals[k] = str(x))
    trainer_live = {k: v for k, v in lv.items() if k in T.LIVE_TRAINER}
    return env, args, sim_live, trainer_live


class Pipe:
    """the worker's end of the trainer's pipe: recv() gives the trainer's next message, send() takes the worker's reply"""

    def __init__(self, drive):
        self.drive = drive

    def recv(self):
        return self.drive.next_message()

    def send(self, x):
        self.drive.reply(x)


class Drive:
    def __init__(self, a, E, T, tr_live, hold):
        import numpy as np
        self.np = np
        self.a, self.E, self.T = a, E, T
        self.rng = np.random.default_rng(a.seed + 1)
        self.t = -1                                          # frames stepped
        self.phase = "start"
        self.env = hold
        self.rec = dict(act=[], lgn=[], bel=[], ok=[], band=[], ztop=[], fut=[], want=[], fsn=[], fsn_on=[],
                        rew=[], done=[], legs_x=[], reply=[], state=[], hev_call=[], hev=[])
        self.obs = None                                      # the inputs, [frames, seats, 907], filled in place (a whole game's
        #                                                      recording holds 40,000 frames: a list and a stack would hold it twice)
        self.state_names, self.state_col = [], {}            # the state's digests a frame as one row of fixed-width bytes, a column an
        #                                                      attribute in the order first met (a dict a frame holds ten times more)
        self.first = None
        self.awaiting_hev = False
        self.hev_for = -1
        self.hev = None
        self.pol = None
        if a.policy == "net":
            sys.path.insert(0, os.path.join(a.ref, "tools"))
            import test_suite as TS
            self.pol = TS.Policy(a.net, seed=a.seed + 2)
        self.dmg_reward = float(tr_live.get("DMG_REWARD", 0.005))
        self.t0 = time.perf_counter()
        self.step_time = 0.0
        self.digest_time = 0.0

    # ---- the trainer's side
    def next_message(self):
        np = self.np
        a = self.a
        if self.phase == "start" or (self.phase == "steps" and (self.t + 1) % a.rollout == 0 and self.t + 1 < a.frames and self.sent_cur != self.t + 1):
            self.phase = "cur"
            self.sent_cur = self.t + 1
            # the curriculum as 3.0c's trainer sends it: --close-floor 0 --close-minutes 1 (close_p 0 after 1.25 minutes), round_len 120,
            # --dmg-reward 0.005 (the live DMG_REWARD), the way pay's factor 1 x --intent-seek 1.0 (--intent-seek-minutes 0)
            return ("curriculum", (0.0, 120.0, self.dmg_reward, 1.0))
        if self.phase == "cur":
            self.phase = "steps"
            return ("brain_g", np.full(self.env[0].n, float(a.brain_g), np.float32))
        if self.t + 1 >= a.frames:
            return ("close", None)
        if self.pol is not None and self.hev_for != self.t + 1:
            self.hev_for = self.t + 1                         # (the network's head ticks on the coming frame: its events first, as the
            self.hev = None                                   # trainer's "head_events" message and the checks' env.head_events() do)
            if self.pol.head_due(self.h).any():
                self.awaiting_hev = True
                return ("head_events", None)
        return ("step", self.make_step() if self.pol is None else self.make_step_net())

    def make_step_net(self):
        """3.0c's start network plays every seat (the checks' numpy player, sim/test_suite.py Policy, driven as tools/duel_eval.py does),
        its inputs taken by name; the legs' switch off (--no-switch 1)"""
        np, E = self.np, self.E
        env = self.env[0]
        n = env.n
        pol = self.pol
        import head2 as head2_
        import btoken as btoken_
        kf = head2_.np_kf_end(env)
        pz, zz = btoken_.pose_from_env(env, self.a.map)
        obs = np.asarray(self.last_obs, np.float32)
        al, self.h = pol.act(obs[:, self.idx], self.h, self.hev, xl=self.last_lx, pose=pz, zmap=zz, kf=kf)
        nA = len(E.ACTION_DIMS)
        act = np.zeros((n, nA + 1), np.int64)
        act[:, :nA] = al[:, :nA]
        act[:, -1] = al[:, -1]
        act[:, E.LEGS_HEAD] = 0
        fs = pol.fight_scores()
        fsn = np.zeros((n, 4), np.float32) if fs is None else np.asarray(fs, np.float32)
        an = pol.brain_answer(self.h)
        ans = dict(bel=np.zeros((n, 3), np.float32), ok=np.zeros(n, bool), band=np.zeros((n, 4), np.float32), ztop=np.full(n, -1, np.int16),
                   fut=np.zeros((n, 3, 3), np.float32))
        if an is not None:
            for k in ans:
                if k in an:
                    ans[k][:] = an[k]
        lgn = pol.legs_logits(self.last_lx)
        lgn = np.zeros((n, 17), np.float32) if lgn is None else np.asarray(lgn, np.float32)
        t = self.t + 1
        want = (t + 1) % self.a.every == 0
        fsn_on = fs is not None
        R = self.rec
        R["act"].append(act); R["lgn"].append(lgn); R["bel"].append(ans["bel"]); R["ok"].append(ans["ok"]); R["band"].append(ans["band"])
        R["ztop"].append(ans["ztop"]); R["fut"].append(ans["fut"]); R["want"].append(want); R["fsn"].append(fsn); R["fsn_on"].append(fsn_on)
        R["hev_call"].append(self.hev is not None)
        R["hev"].append(digest(self.hev) if self.hev is not None else "")
        self.ts = time.perf_counter()
        return (act, lgn, ans, want, fsn if fsn_on else None)

    def make_step(self):
        np, E, rng = self.np, self.E, self.rng
        env = self.env[0]
        n = env.n
        self.rec["hev_call"].append(False)
        self.rec["hev"].append("")
        D = E.ACTION_DIMS
        act = np.stack([rng.integers(0, d, n) for d in D], 1)
        act[:, 5] = rng.random(n) < 0.5
        s_ = env.state
        opp = np.arange(n) ^ 1
        to_ = s_[opp, :3] - s_[:, :3]
        ey_ = (np.degrees(np.arctan2(to_[:, 1], to_[:, 0])) - env.yaw + 180.0) % 360.0 - 180.0
        ep_ = -np.degrees(np.arctan2(to_[:, 2], np.hypot(to_[:, 0], to_[:, 1]) + 1e-6)) - env.pitch
        aim_ = rng.random(n) < 0.7
        act[:, 3] = np.where(aim_, np.abs(E.TURN[None, :] - np.clip(ey_, -20, 20)[:, None]).argmin(1), act[:, 3])
        act[:, 4] = np.where(aim_, np.abs(E.PITCH[None, :] - np.clip(ep_, -10, 10)[:, None]).argmin(1), act[:, 4])
        act[:, E.LEGS_HEAD] = 0                              # (--no-switch 1: the trainer sets the legs' switch off for every seat)
        keep = np.where(rng.random(n) < 0.2, -1, rng.integers(0, 4096, n))     # (--held 1: the keep column, the simulator takes it off)
        act = np.concatenate([act, keep[:, None]], 1).astype(np.int64)
        lgn = rng.normal(0.0, 1.0, (n, 17)).astype(np.float32)                 # (LEGS_IN: the movement branch's logits)
        bel = (s_[opp, :3] + rng.normal(0.0, 200.0, (n, 3))).astype(np.float32)   # (BRAIN_READ: the brain's answer)
        ok = rng.random(n) < 0.8
        band = rng.dirichlet(np.ones(4), n).astype(np.float32)
        ztop = rng.integers(-1, 24, n).astype(np.int16)
        fut = (bel[:, None, :] + rng.normal(0.0, 150.0, (n, 3, 3))).astype(np.float32)
        ans = dict(bel=bel, ok=ok, band=band, ztop=ztop, fut=fut)
        t = self.t + 1
        want = (t + 1) % self.a.every == 0                    # (WOX_: a tick's frame)
        fsn_on = t % self.a.every == 0                        # (--lever 1: the lever's add in the first score's column on a tick)
        fsn = np.zeros((n, 4), np.float32)
        fsn[:, 0] = np.clip(rng.normal(0.0, 2.0, n), -5.0, 5.0)
        R = self.rec
        R["act"].append(act); R["lgn"].append(lgn); R["bel"].append(bel); R["ok"].append(ok); R["band"].append(band)
        R["ztop"].append(ztop); R["fut"].append(fut); R["want"].append(want); R["fsn"].append(fsn); R["fsn_on"].append(fsn_on)
        self.ts = time.perf_counter()
        return (act, lgn, ans, want, fsn if fsn_on else None)

    def state_row(self, st):
        """a frame's {attribute: digest} as a row of S24 in the columns' order (an attribute not met before gets a new column)"""
        for k in st:
            if k not in self.state_col:
                self.state_col[k] = len(self.state_names)
                self.state_names.append(k)
        row = self.np.full(len(self.state_names), b"<absent>", dtype="S24")
        for k, h in st.items():
            row[self.state_col[k]] = h.encode()
        return row

    def state_table(self, names):
        """every frame's row in the order of names (sorted), "<absent>" where a frame's row is shorter than the columns met"""
        np = self.np
        out = np.full((len(self.rec["state"]), len(names)), b"<absent>", dtype="S24")
        cols = [self.state_col[k] for k in names]
        for t, row in enumerate(self.rec["state"]):
            for j, c in enumerate(cols):
                if c < len(row):
                    out[t, j] = row[c]
        return out

    # ---- the worker's side
    def reply(self, x):
        np = self.np
        if self.awaiting_hev:
            self.awaiting_hev = False
            self.hev = x
            return
        if self.first is None:
            self.first = x
            env = self.env[0]
            self.last_obs, self.last_lx = x[0], x[4]
            if self.pol is not None:
                self.h = self.pol.zeros(env.n)
                names = [tuple(v) for v in self.E.INPUT_NAMES]
                self.idx = np.array([names.index(tuple(v)) for v in self.pol.names])     # (the network's inputs by name)
            self.rec["obs0"] = np.asarray(x[0]).copy()
            self.rec["legs_x0"] = np.asarray(x[4]).copy() if x[4] is not None else None
            self.slow = set()
            self.rec["state0"] = state_digest(env, self.slow, full=True)
            return
        if self.phase != "steps" or not isinstance(x, tuple):
            return
        self.t += 1
        t1 = time.perf_counter()
        self.step_time += t1 - self.ts
        env = self.env[0]
        R = self.rec
        self.last_obs, self.last_lx = x[0], x[15]
        if self.obs is None:
            self.obs = np.empty((self.a.frames,) + np.asarray(x[0]).shape, np.float32)
        self.obs[self.t] = x[0]
        R["rew"].append(np.asarray(x[1]).copy())
        R["done"].append(np.asarray(x[2]).copy())
        R["legs_x"].append(np.asarray(x[15]).copy() if x[15] is not None else np.zeros((env.n, 0), np.float32))
        R["reply"].append(digest(x))
        full = (self.t + 1) % self.a.slow_every == 0 or self.t + 1 == self.a.frames
        R["state"].append(self.state_row(state_digest(env, self.slow, full=full)))
        self.digest_time += time.perf_counter() - t1
        if (self.t + 1) % 500 == 0:
            print("frame {} ({:.1f} s: step {:.1f}, digest {:.1f})".format(self.t + 1, time.perf_counter() - self.t0, self.step_time,
                                                                      self.digest_time), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the first repository's tree at 47f2017 (git archive), with sim/qsim.dll and data/")
    ap.add_argument("--cmd", default=None, help="3.0c's train.cmd (default: the tree's docs/runs/3.0/3.0c/train.cmd)")
    ap.add_argument("--live", required=True, help="3.0c's live_checks.json (the values held from clock 25)")
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=384, help="frames between two curriculum messages (--steps)")
    ap.add_argument("--every", type=int, default=8, help="the brain's tick (--belief-every)")
    ap.add_argument("--brain-g", type=float, default=1.0, help="each seat's chance that a life reads the brain's answer (the rule fade's gate)")
    ap.add_argument("--policy", default="random", choices=("random", "net"))
    ap.add_argument("--net", default=None, help="with --policy net: the network's save (3.0c's start: keep/policy_start_30c.pt)")
    ap.add_argument("--slow-every", type=int, default=100, help="frames between two digests of the slow (static) attributes")
    ap.add_argument("--coverage", default=None, help="write the simulator's executed lines here (json)")
    ap.add_argument("--opens", default=None, help="write the files the game opens here (json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pin()
    ref = os.path.abspath(a.ref)
    cmd = a.cmd or os.path.join(ref, "docs", "runs", "3.0", "3.0c", "train.cmd")
    env, targs, sim_live, tr_live = reference_environment(ref, cmd, a.live)
    os.environ.update(env)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["QLBOT_ROOT"] = ref
    opens = {}

    def hook(ev, args):
        if ev == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            m = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            opens.setdefault(p, set()).add(m)
    sys.addaudithook(hook)
    import glob
    cov = Coverage(glob.glob(os.path.join(ref, "sim", "*.py"))) if a.coverage else None
    if cov:
        cov.start()
    import numpy as np
    import importlib
    T = importlib.import_module("train_duel_rnn")
    E = importlib.import_module(targs["--env"])
    B = getattr(E, "_B", E)
    assert os.path.normcase(os.path.dirname(os.path.abspath(B.__file__))) == os.path.normcase(os.path.join(ref, "sim")), B.__file__
    hold = []
    init0 = E.DuelEnv.__init__

    def init(self, *x, **k):
        init0(self, *x, **k)
        hold.append(self)
    E.DuelEnv.__init__ = init
    drive = Drive(a, E, T, tr_live, hold)
    g = lambda k_, d_=None: targs.get(k_, d_)                 # noqa: E731
    nav = os.path.join(ref, "data", "maps", "nav_{}_sim.json".format(a.map))
    teacher = g("--teacher")
    teacher = teacher if os.path.isabs(teacher) else os.path.join(ref, teacher)
    w_args = dict(remote=Pipe(drive), bsp=os.path.join(ref, "data", "maps", a.map + ".bsp"), matches=a.matches, seed=a.seed,
                  nav=nav if os.path.exists(nav) else None, loadout=g("--loadout", "all"), item_reward=float(g("--item-reward", 0.3)),
                  drill_p=float(g("--drill-p", 0.0)), drill_weapons=g("--drill-weapons"),
                  react_frames=(round(float(g("--react-ms")) / 25), round(float(g("--acquire-ms")) / 25)),
                  kind_p=tuple(float(x) for x in g("--kind-p").split(",")), bot_p=float(g("--bot-p")), teacher=teacher,
                  lab_courses=tuple(g("--lab-courses", "speed,slalom,ramps").split(",")), lab_p=tuple(float(x) for x in g("--lab-p").split(",")),
                  loadout_p=tuple(float(x) for x in g("--loadout-p").split(",")), lab_items_p=float(g("--lab-items", 0.0)),
                  lab_gun_p=float(g("--lab-gun", 0.0)), dmg_taken_w=float(tr_live.get("DMG_TAKEN_W", g("--dmg-taken-w"))),
                  no_walk="--no-walk" in targs, arena_len=float(g("--arena-len")), arena_full=float(g("--arena-full", 0.5)),
                  env_module=g("--env"), group=int(g("--group", 2)), intent_seek=float(g("--intent-seek")), item_loss=float(g("--item-loss")),
                  stack_p=float(g("--stack-p")), near_item_p=float(g("--near-item-p")), move_only=False)
    t0 = time.perf_counter()
    T.worker(**w_args)
    secs = time.perf_counter() - t0
    if cov:
        cov.stop()
    env = hold[0]
    R = drive.rec
    names = sorted(set(drive.state_names) | set(R["state0"]))
    for k in names:
        drive.state_col.setdefault(k, 10 ** 9)                # (an attribute only frame -1 held: absent on every frame)
    st = drive.state_table(names)
    assert drive.obs is not None and len(R["rew"]) == a.frames, "the recording stopped before its last frame"
    mod_glob = {k: digest(v) for k, v in sorted(vars(B).items()) if isinstance(v, (np.ndarray, list, dict, set))}
    import scipy
    meta = dict(versions={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}, ref_root=ref, policy=a.policy, net=a.net, map=a.map, seed=a.seed, frames=a.frames, matches=a.matches, n=int(env.n), rollout=a.rollout, every=a.every,
                brain_g=a.brain_g, env_module=g("--env"), obs_dim=int(drive.obs.shape[2]), seconds=secs,
                step_seconds=drive.step_time, digest_seconds=drive.digest_time, env=env_vars_sorted(env_snapshot(env_keys=None)),
                sim_live=sim_live, trainer_live=tr_live, worker_args={k: (v if isinstance(v, (int, float, str, bool, tuple, type(None))) else repr(v))
                                                                      for k, v in w_args.items() if k != "remote"},
                stats={k: np.asarray(v).tolist() for k, v in env.stats.items()}, module_globals=mod_glob)
    np.savez_compressed(a.out, meta=json.dumps(meta, default=str), state_names=np.array(names), state=st,
                        state0=np.array([R["state0"].get(k, "<absent>") for k in names], dtype="S24"),
                        obs0=R["obs0"], legs_x0=R["legs_x0"] if R["legs_x0"] is not None else np.zeros(0),
                        obs=drive.obs, **{k: np.stack(R[k]) for k in ("act", "lgn", "bel", "ok", "band", "ztop", "fut", "want", "fsn", "fsn_on",
                                                                      "rew", "done", "legs_x", "hev_call")},
                        reply=np.array(R["reply"], dtype="S24"), hev=np.array(R["hev"], dtype="S24"))
    if a.coverage:
        json.dump(cov.result(), open(a.coverage, "w"))
    if a.opens:
        json.dump({p: sorted(m) for p, m in sorted(opens.items())}, open(a.opens, "w"), indent=0)
    fr = env.stats.get("frags", 0)
    print("recorded {}: {} frames, {} seats, {} inputs; {:.1f} s (step {:.1f} s, digest {:.1f} s); frags {}, damage {}".format(
        a.out, a.frames, env.n, drive.obs.shape[2], secs, drive.step_time, drive.digest_time, np.asarray(fr).tolist(),
        np.asarray(env.stats.get("dmg", 0)).tolist()), flush=True)


def env_snapshot(env_keys=None):
    return {k: v for k, v in os.environ.items() if env_keys is None or k in env_keys}


def env_vars_sorted(d):
    drop = ("PATH", "TEMP", "TMP", "USERPROFILE", "HOMEPATH", "USERNAME", "COMPUTERNAME", "APPDATA", "LOCALAPPDATA", "HOME", "ONEDRIVE")
    return {k: d[k] for k in sorted(d) if k.upper() not in drop and k.isupper()}


if __name__ == "__main__":
    main()
