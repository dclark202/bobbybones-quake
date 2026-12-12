"""(3.1, WORKLOG.csv W-088) Two measurements on 3.0d's end (the meld's teacher), for MELD.md sections 3.2, 3.3 and 6.

    python docs/runs/3.1/measure/teacher_targets.py [--procs 6] [--maps a,b,...] [--seed 300]
    python docs/runs/3.1/measure/teacher_targets.py --aggregate          (only the json and the log, from the per-map files)

Feeds the decision: is pulling the student's head toward the teacher's target odds without its kept random numbers a lesson (are
those odds peaked), and do the teacher's hands carry out the target they are given (do their odds move with it)?

How the games are played. 3.0d's end against itself, one whole game a map on the ten training maps (settings/train30.toml `map`),
through the checks' own code: checks/run.py build_jobs makes the job (each side's whole saved [player] block, the settings file with
his block laid over it), checks/arena.py play() plays it, checks/torch_seats.py plays each seat (torch_policy's network, draw30's
draw). Two things are changed for this measurement, without editing a tracked file:
  - BACKLOG.md B-11: the job's per-side free contact and weapon-own are set to the training's values (the settings file's CONTACT_FREE;
    the game's WEAPON_OWN, game/game_base1_aim.py 101: the settings file has no WEAPON_OWN), in place of checks/run.py seat_settings'
    fallback (0 and off when the save's env_vars do not carry them).
  - The checks' driver and side are subclassed here (MSeats, MSide) and put in checks.torch_seats' place before arena.play imports
    them. The subclasses call the originals unchanged and only read what they computed (and, for measurement 2, run copies).

Measurement 1 (peakedness). A reading: a frame whose step takes his target (env.intent_live after the step: game_targets_intent.py
203, 218). Its scores: TorchSide.last_target_logits of that frame (the hands' 17 target scores with the item picker's mix, the
holding-place mask, the slow plan's pull and the fight lever: checks/torch_seats.py 178, 212-214), the exact numbers the held draw
adds its kept Gumbel numbers to (torch_seats.py 215, 224). Softmax over the 9 targets that are not holding places.

Measurement 2 (the hands' dependence on the target). At a sampled reading of seat s (frame t0), the whole game (its Python state;
the engine's only moving state, its players, is the same in both because the same actions are played: see below) and the checks'
driver (memories, brain, item picker, held draw, pull, lever, dice leans, its random streams) are deep-copied 3 frames before t0
(copy P). P is stepped in lockstep with the game, fed the game's own actions; its scores are compared with the game's to the bit on
those frames and on frame t0 (the proof). At t0 P is copied once for every other target (B); B's step at t0 is given
env.force_intent[s] = the other target (game_targets_intent.py 196-202: a reading at once, past the hold), the game itself steps with
its own target. On the next 8 frames every B is fed the game's actions; its hands' scores for seat s are compared with the game's.
A null copy forced to his own target checks the method (its scores must stay equal to the bit). The engine (game/engine/sim_api.c)
keeps one players array; a copy's step runs first and the players are put back to the frame's start (qsim_restore_one(i, 0): the
copy the step's own qsim_backup made, game_step.py 107) before the game's own step; the copies' positions after each step are
compared with the game's.

The movement-and-aim part's three adds read the keys that will play and the steps drawn (teacher/train/move_aim.py play_scores,
draw30.py 98-137): on both sides they are recomputed with the game's own (copy A's) keys and steps. The scores compared on each
output: final = the hands' scores (with the movement network's add, legs_add) + the part's adds. Decomposed by swapping one part
from B into A's: the hands' own scores (everything but legs_add and the part), legs_add (torch_policy.py 349-350), the part's adds."""
import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
WORK = os.path.join(HERE, "teacher_targets_work")
SAVE = os.path.join(ROOT, "data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
OUT_JSON = os.path.join(HERE, "teacher_targets.json")
OUT_LOG = os.path.join(HERE, "teacher_targets.log")
TARGETS = ("none", "mega", "red armor", "rocket", "rail", "lightning", "yellow armor", "yellow armor 2", "the enemy")
N_T = 9                                                      # the targets that are not holding places (HOLD_INTENT 9)
EN = 8
OUTS = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk")
P_PRE = 3                                                    # the copy's frames before the reading, compared to the bit
WIN = 8                                                      # the frames after a reading compared
EB_EDGES = np.array([-75.0, -25.0, 25.0, 75.0])              # teacher/train/aux_track30.py 21 (the trainer's stack readout)


def log_line(fh, s):
    fh.write(s + "\n")
    fh.flush()
    print(s, flush=True)


# ------------------------------------------------------------------------------------------------------------ the parent
def train_maps():
    import tomllib
    with open(os.path.join(ROOT, "settings", "train30.toml"), "rb") as fh:
        doc = tomllib.load(fh)

    def find(d):
        for k, v in d.items():
            if k == "map" and isinstance(v, str):
                return v
            if isinstance(v, dict):
                r = find(v)
                if r:
                    return r
        return None
    return find(doc).split(",")


def make_job(mp, seed):
    sys.path.insert(0, ROOT)
    from checks import run as R
    import settings
    S = settings.read(os.path.join(ROOT, "settings", "game.toml"))
    a = argparse.Namespace(he=SAVE, opp=SAVE, settings=os.path.join(ROOT, "settings", "game.toml"), player="he", maps=mp, games=1,
                           minutes=10.0, seed=seed, batch=1)
    jobs, told = R.build_jobs(a, WORK)
    assert len(jobs) == 1
    job = jobs[0]
    was = {k: dict(job["seat_settings"][k]) for k in ("he", "opp")}
    for k in ("he", "opp"):                                  # (B-11) the training's free contact and weapon-own
        job["seat_settings"][k]["contact"] = float(S.CONTACT_FREE)
        job["seat_settings"][k]["wown"] = 1.0                # (game/game_base1_aim.py 101 WEAPON_OWN = True; not in the settings file)
    return job, was


def parent(a):
    os.makedirs(WORK, exist_ok=True)
    sys.path.insert(0, ROOT)
    from tests.d30.common import child_flags
    maps = a.maps.split(",") if a.maps else train_maps()
    with open(OUT_LOG, "a", encoding="utf-8") as lf:
        log_line(lf, time.strftime("%Y-%m-%d %H:%M:%S") + " teacher_targets: {} maps, 1 game each, seed {}, at most {} processes".format(
            len(maps), a.seed, a.procs))
        pend, live = [], []
        for i, mp in enumerate(maps):
            job, was = make_job(mp, a.seed + 101 * i)
            jf = os.path.join(WORK, "job_{}.json".format(mp))
            with open(jf, "w") as fh:
                json.dump({k: v for k, v in job.items() if k != "_out"}, fh)
            if i == 0:
                log_line(lf, "B-11: checks/run.py seat_settings gave he {} / opp {}; played: he {} / opp {}".format(
                    {k: was["he"][k] for k in ("hold", "contact", "wown")}, {k: was["opp"][k] for k in ("hold", "contact", "wown")},
                    {k: job["seat_settings"]["he"][k] for k in ("hold", "contact", "wown")},
                    {k: job["seat_settings"]["opp"][k] for k in ("hold", "contact", "wown")}))
            pend.append((mp, jf, os.path.join(WORK, "raw_{}.npz".format(mp))))
        env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                    CUDA_VISIBLE_DEVICES="-1")
        while pend or live:
            while pend and len(live) < a.procs:
                mp, jf, of = pend.pop(0)
                lfh = open(os.path.join(WORK, "worker_{}.log".format(mp)), "w")
                cmd = [sys.executable, os.path.abspath(__file__), "--worker", jf, of]
                if a.frames:
                    cmd += ["--frames", str(a.frames)]
                p = subprocess.Popen(cmd, cwd=ROOT, creationflags=child_flags(), stdout=lfh, stderr=subprocess.STDOUT, env=env_)
                live.append((mp, p, lfh))
                log_line(lf, time.strftime("%H:%M:%S") + " started {} (pid {})".format(mp, p.pid))
            time.sleep(5)
            for item in list(live):
                mp, p, lfh = item
                if p.poll() is not None:
                    lfh.close()
                    live.remove(item)
                    log_line(lf, time.strftime("%H:%M:%S") + " {} ended (exit {})".format(mp, p.returncode))
    aggregate(maps)


# ------------------------------------------------------------------------------------------------------------ the worker
def worker(job_path, out_path, frames_cap):
    sys.path.insert(0, ROOT)
    from tests.d30 import common
    common.setup()                                           # paths, data folder, below-normal priority, no card, no bytecode
    with open(job_path) as fh:
        job = json.load(fh)
    import settings
    settings.use(job["settings"], player=job["player"])      # (the same call arena.play makes; it is made again there with player None)
    import torch
    import checks.torch_seats as TS
    from checks import arena as AR
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    import duel_env_ffa as E
    import game_base3 as B3

    LAST = [None]
    orig_frame = D.frame

    def frame_rec(*args, **kw):                              # (draw30.frame unchanged; its result kept for reading)
        out = orig_frame(*args, **kw)
        LAST[0] = out
        return out
    D.frame = frame_rec

    class MSide(TS.TorchSide):
        def pre(self, obs, xl, pose, zmap, kf, absent):     # (3.0e, change 19: the targets that lead nowhere, passed on)
            lg, zl = super().pre(obs, xl, pose, zmap, kf, absent)
            self.m_lg, self.m_zl, self.m_legs = lg, zl, self.last_legs_add
            return lg, zl

    rng = np.random.default_rng(int(job["seed"]) + 77)
    OFFS = D.OFFS
    REG = int(E.GAME_FRAMES)
    CONTACT_S = float(E.CONTACT_S)
    rec1 = dict(t=[], seat=[], tl=[], alive=[], vis=[], contact=[], stack=[], held=[], intent=[], pick=[])
    rec2_s = []                                              # samples
    rec2_f = []                                              # frames of samples
    proof = dict(pre_frames=0, pre_frames_equal=0, pre_inputs_equal=0, t0_frames=0, t0_equal=0, a_recomputed=0, a_recomputed_equal=0,
                 null_frames=0, null_equal=0, physics_checks=0, physics_equal=0, b_forced_ok=0, b_forced=0, samples_dropped={})

    def drop(why):
        proof["samples_dropped"][why] = proof["samples_dropped"].get(why, 0) + 1

    def finalize(part, lg, z, kp_row, ti, pi_, TT, PT):
        L = part.with_keys(lg, z)
        p11 = MA.eleven(torch.from_numpy(np.ascontiguousarray(kp_row))).to(lg.device)
        L = part.with_aim(L, z, p11)
        return part.with_fire(L, z, p11, TT[ti], PT[pi_])

    def soft(x):
        x = np.asarray(x, np.float64)
        e = np.exp(x - x.max())
        return e / e.sum()

    class Copy:
        pass

    BaseSeats = TS.TorchSeats

    class MSeats(BaseSeats):
        def __init__(self, *a_, **k_):
            super().__init__(*a_, **k_)
            self.t = 0
            self.pending1 = None
            self.copies = []
            self.cur = None

        # -------------------------------------------------------------- a copy of the game and the driver
        def clone_of(self, env, drv, groups, done):
            w = env.w
            watch = drv.watch
            drv.watch = None
            memo = {id(w): w}
            for _, pol, _ in drv.sides:
                memo[id(pol.net)] = pol.net
                memo[id(pol.fnet)] = pol.fnet
                if pol.part is not None:
                    memo[id(pol.part)] = pol.part
                g2 = torch.Generator(device=pol.hgen.device)
                g2.set_state(pol.hgen.get_state())
                memo[id(pol.hgen)] = g2
            for nm in ("gen", "dgen"):
                g = getattr(drv, nm)
                g2 = torch.Generator(device=g.device)
                g2.set_state(g.get_state())
                memo[id(g)] = g2
            cur, copies = drv.cur, drv.copies
            drv.cur, drv.copies = None, []
            try:
                e2, d2, gr2, dn2 = copy.deepcopy((env, drv, groups, done), memo)
            finally:
                drv.watch, drv.cur, drv.copies = watch, cur, copies
            e2._game_draw = (lambda m_, e_=e2: (e_._game_start(int(m_)), True)[1])
            c = Copy()
            c.env, c.drv, c.groups, c.done = e2, d2, gr2, dn2
            return c

        def seat_state(self, env, s):
            hp, ar = np.asarray(env.hp, np.float64), np.asarray(env.armor, np.float64)
            h_, a_ = np.maximum(hp, 0.0), np.maximum(ar, 0.0)
            eff = np.minimum(h_ + a_, 3.0 * h_)
            stack = int(np.digitize(eff[s] - eff[s ^ 1], EB_EDGES))
            return bool(hp[s] > 0), bool(np.asarray(env.visible)[s]), bool(np.asarray(env.seen_t)[s] < CONTACT_S), stack

        def side_data(self, drv, out):
            """per seat: (pre scores [145], memory, legs_add, final scores) of drv's sides this frame"""
            d = {}
            for i, (seats, pol, _) in enumerate(drv.sides):
                s = int(seats[0])
                d[s] = dict(lg=pol.m_lg, z=pol.m_zl, legs=pol.m_legs, fin=out["groups"][i].logits, part=pol.part,
                            tl=pol.last_target_logits[0].copy(), obs=drv.last[i]["obs"])
            return d

        # -------------------------------------------------------------- one frame
        def frame(self, env, groups, clock=None, done=None):
            t = self.t
            n = env.n
            # measurement 1: the readings of the last step
            if self.pending1 is not None:
                live = np.asarray(env.intent_live)[:n]
                for s, row in self.pending1.items():
                    if live[s]:
                        for k, v in row.items():
                            rec1[k].append(v)
                        rec1["intent"].append(int(np.asarray(env.intent)[s]))
                self.pending1 = None
            # measurement 2: the copies' positions after their last step against the game's; the readings at t0 taken or not
            for c in self.copies:
                if getattr(c, "state_after", None) is not None:
                    proof["physics_checks"] += 1
                    proof["physics_equal"] += int(np.array_equal(c.state_after, np.asarray(env.state)))
                    c.state_after = None
            for c in list(self.copies):
                if c.kind != "pre" and c.t0 == t - 1:
                    ok = bool(np.asarray(env.intent_live)[c.seat]) and int(np.asarray(env.intent)[c.seat]) == c.own
                    c.valid = ok
                    if not ok:
                        self.copies.remove(c)
                        drop("the game took no reading of {} at t0".format(c.kind))
                elif c.kind != "pre" and t - 1 > c.t0 and bool(np.asarray(env.intent_live)[c.seat]) and t - 1 < c.t0 + WIN:
                    c.end = t - 1                             # (a reading of the game before the window's end: its frames stop there)
            # a new copy, P_PRE frames before a reading
            if frames_cap is None or t < frames_cap:
                t0 = t + P_PRE
                if t0 % 8 == 0 and t0 >= 16 and t0 < REG - 2 * WIN:
                    s = (t0 // 8) % 2
                    alive, vis, con, _ = self.seat_state(env, s)
                    if alive and rng.random() < (0.35 if con else 0.12):
                        c = self.clone_of(env, self, groups, done)
                        c.kind, c.seat, c.t0, c.contact = "pre", s, t0, con
                        self.copies.append(c)
            # the game's own frame
            a = super().frame(env, groups, clock=clock, done=done)
            outA = LAST[0]
            A = self.side_data(self, outA)
            kpA = outA["keys"]
            actA = outA["act"]
            with torch.no_grad():
                for s, d in A.items():                       # (the recomputation from the parts gives the draw's final scores)
                    f = finalize(d["part"], d["lg"], d["z"], kpA[[s]], actA[[s], 3], actA[[s], 4], self.TT, self.PT)
                    d["fin_r"] = f
                    proof["a_recomputed"] += 1
                    proof["a_recomputed_equal"] += int(torch.equal(f, d["fin"]))
            pend = {}
            for s in A:
                alive, vis, con, stack = self.seat_state(env, s)
                pend[s] = dict(t=t, seat=s, tl=A[s]["tl"].astype(np.float32), alive=alive, vis=vis, contact=con, stack=stack,
                               held=int(a[s, 10]), pick=int(self.sides[s][1].held_pick[1][0]))
            self.pending1 = pend
            # the copies' frames, then their steps (before the game's own step)
            Aenv = env

            def clk_for(e_):
                def clk():
                    e_.clock_t = np.array(Aenv.clock_t, copy=True)
                    e_.clock_score = np.array(Aenv.clock_score, copy=True)
                return clk
            new = []
            for c in list(self.copies):
                BaseSeats.frame(c.drv, c.env, c.groups, clock=clk_for(c.env), done=c.done)   # (the checks' own frame, not this one)
                outB = LAST[0]
                Bd = self.side_data(c.drv, outB)
                s = c.seat
                if c.kind == "pre":
                    eq = all(torch.equal(Bd[q]["fin"], A[q]["fin"]) for q in A)
                    ieq = all(np.array_equal(Bd[q]["obs"], A[q]["obs"]) for q in A)
                    if t < c.t0:
                        proof["pre_frames"] += 1
                        proof["pre_frames_equal"] += int(eq)
                        proof["pre_inputs_equal"] += int(ieq)
                    if not (eq and ieq):
                        self.copies.remove(c)
                        drop("copy differs before the reading")
                        continue
                    if t == c.t0:
                        proof["t0_frames"] += 1
                        proof["t0_equal"] += int(eq)
                        self.copies.remove(c)
                        alive, vis, con, stack = self.seat_state(env, s)
                        if not alive:
                            drop("dead at t0")
                            continue
                        own = int(a[s, 10])
                        tl = A[s]["tl"][:N_T].astype(np.float64)
                        gi = np.asarray(env.intent_gi)[:N_T]
                        has = np.array([k in (0, EN) or gi[k] >= 0 for k in range(N_T)])
                        order = [k for k in np.argsort(-tl, kind="stable") if has[k]]
                        alts = []
                        sec = [k for k in order if k != own]
                        if sec:
                            alts.append(("a_second", sec[0]))
                        if 1 <= own <= 7:
                            alts.append(("b_item_to_enemy", EN))
                        elif own == EN:
                            items = [k for k in order if 1 <= k <= 7]
                            if items:
                                alts.append(("b_enemy_to_item", items[0]))
                        rest = [k for k in range(N_T) if has[k] and k != own]
                        if rest:
                            alts.append(("c_even", int(rng.choice(rest))))
                        if (len(rec2_s) % 10) == 0:
                            alts.append(("null_own", own))
                        sid = len(rec2_s)
                        rec2_s.append(dict(id=sid, t0=t, seat=s, own=own, top=int(np.argmax(tl)), contact=con, vis=vis, stack=stack,
                                           alts=[(k_, int(v_)) for k_, v_ in alts], valid=None))
                        for kind, alt in alts:
                            b = self.clone_of(c.env, c.drv, c.groups, c.done)
                            b.kind, b.seat, b.t0, b.contact, b.own, b.alt, b.sid, b.end = kind, s, t, con, own, int(alt), sid, t + WIN
                            new.append(b)
                        continue
                    # a pre copy steps on with the game's actions
                    c.groups, _r, c.done, _i = c.env.step(a.copy())
                    c.state_after = np.asarray(c.env.state).copy()
                    for i_ in range(n):
                        env.w.restore_one(i_, 0)
                    continue
                # an alternative's frames after t0
                if t > c.end:
                    self.copies.remove(c)
                    continue
                if not self.seat_state(env, s)[0]:
                    self.copies.remove(c)
                    drop("dead in the window (frames after kept)")
                    continue
                k = t - c.t0
                with torch.no_grad():
                    fb = finalize(Bd[s]["part"], Bd[s]["lg"], Bd[s]["z"], kpA[[s]], actA[[s], 3], actA[[s], 4], self.TT, self.PT)
                fa = A[s]["fin_r"]
                lgA, lgB = A[s]["lg"], Bd[s]["lg"]
                laA, laB = A[s]["legs"], Bd[s]["legs"]
                paA, paB = fa - lgA, fb - lgB
                baA, baB = lgA - laA, lgB - laB
                vars_ = dict(full=fb, hands=baB + laA + paA, legs=baA + laB + paA, part=baA + laA + paB)
                FA = fa[0].double().cpu().numpy()
                row = dict(sid=c.sid, kind=c.kind, k=k, contact=c.contact, own=c.own, alt=c.alt, bit_equal=bool(torch.equal(fa, fb)))
                for nm, v in vars_.items():
                    V = v[0].double().cpu().numpy()
                    tv = []
                    amax = []
                    for j in range(len(OUTS)):
                        pa_, pb_ = soft(FA[OFFS[j]:OFFS[j + 1]]), soft(V[OFFS[j]:OFFS[j + 1]])
                        tv.append(0.5 * float(np.abs(pa_ - pb_).sum()))
                        amax.append(int(np.argmax(pa_) != np.argmax(pb_)))
                    row["tv_" + nm] = tv
                    if nm == "full":
                        row["argmax_differs"] = amax
                row["dlogit_hands"] = float((baB - baA)[0, :OFFS[len(OUTS)]].abs().mean())
                row["dlogit_legs"] = float((laB - laA)[0, :OFFS[len(OUTS)]].abs().mean())
                row["dlogit_part"] = float((paB - paA)[0, :OFFS[len(OUTS)]].abs().mean())
                if c.kind == "null_own":
                    proof["null_frames"] += 1
                    proof["null_equal"] += int(row["bit_equal"] and all(torch.equal(Bd[q]["fin"], A[q]["fin"]) for q in A))
                rec2_f.append(row)
                if t >= c.end:
                    self.copies.remove(c)
                    continue
                c.groups, _r, c.done, _i = c.env.step(a.copy())
                c.state_after = np.asarray(c.env.state).copy()
                for i_ in range(n):
                    env.w.restore_one(i_, 0)
            for b in new:                                    # the alternatives' step at t0: the other target forced
                fi = np.full(n, -1, np.int64)
                fi[b.seat] = b.alt
                b.env.force_intent = fi
                b.groups, _r, b.done, _i = b.env.step(a.copy())
                b.env.force_intent = None
                proof["b_forced"] += 1
                proof["b_forced_ok"] += int(int(np.asarray(b.env.intent)[b.seat]) == b.alt and bool(np.asarray(b.env.intent_live)[b.seat]))
                b.state_after = np.asarray(b.env.state).copy()
                for i_ in range(n):
                    env.w.restore_one(i_, 0)
                self.copies.append(b)
            self.t += 1
            if frames_cap is not None and t >= frames_cap + 2 * WIN + P_PRE:
                raise _Stop()
            return a

    class _Stop(Exception):
        pass

    TS.TorchSeats = MSeats
    TS.TorchSide = MSide
    t_start = time.time()
    res = None
    try:
        res = AR.play(dict(job, player=None))
    except _Stop:
        pass
    secs = time.time() - t_start
    # samples' validity: a sample whose game took its reading at t0 (its alternatives' frames were kept)
    got = set(r["sid"] for r in rec2_f)
    for s_ in rec2_s:
        s_["valid"] = s_["id"] in got
    np.savez_compressed(out_path, **{"r1_" + k: np.asarray(v) for k, v in rec1.items()},
                        r2=np.array(json.dumps(dict(samples=rec2_s, frames=rec2_f))),
                        meta=np.array(json.dumps(dict(map=job["map"], seed=job["seed"], seconds=secs, proof=proof,
                                                      score=(res or {}).get("score"), game_frames=(res or {}).get("game_frames"),
                                                      seat_settings=job["seat_settings"]))))
    print("done: {} readings, {} samples, {} sample frames, {:.0f} s; proof {}".format(len(rec1["t"]), len(rec2_s), len(rec2_f), secs,
                                                                                         json.dumps(proof)), flush=True)


# ------------------------------------------------------------------------------------------------------------ the numbers
def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def peak_stats(P, top, H, gap):
    n = len(top)
    if not n:
        return dict(readings=0)
    return dict(readings=int(n), top_p_mean=round(float(top.mean()), 4), top_p_median=round(float(np.median(top)), 4),
                top_p_p10=round(pct(top, 10), 4), top_p_p90=round(pct(top, 90), 4),
                share_top_over_0_5=round(float((top > 0.5).mean()), 4), share_top_over_0_8=round(float((top > 0.8).mean()), 4),
                share_top_over_0_95=round(float((top > 0.95).mean()), 4),
                entropy_nats_mean=round(float(H.mean()), 4), entropy_nats_median=round(float(np.median(H)), 4),
                gap_first_second_median=round(float(np.median(gap)), 4))


def aggregate(maps=None):
    maps = maps or train_maps()
    files = [(mp, os.path.join(WORK, "raw_{}.npz".format(mp))) for mp in maps]
    files = [(mp, f) for mp, f in files if os.path.exists(f)]
    R1 = {}
    S2, F2, metas = [], [], {}
    for mp, f in files:
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        metas[mp] = m
        n = len(z["r1_t"])
        for k in ("t", "seat", "tl", "alive", "vis", "contact", "stack", "held", "intent", "pick"):
            R1.setdefault(k, []).append(z["r1_" + k])
        R1.setdefault("map", []).append(np.array([mp] * n))
        r2 = json.loads(str(z["r2"]))
        for s_ in r2["samples"]:
            s_["map"] = mp
        for f_ in r2["frames"]:
            f_["map"] = mp
        S2 += r2["samples"]
        F2 += r2["frames"]
    out = dict(save=os.path.relpath(SAVE, ROOT).replace("\\", "/"), maps=[mp for mp, _ in files], games=len(files),
               per_map={mp: dict(seconds=round(m["seconds"]), score=m["score"], game_frames=m["game_frames"], proof=m["proof"])
                        for mp, m in metas.items()},
               seat_settings=next(iter(metas.values()))["seat_settings"] if metas else None)
    # ---- measurement 1
    if R1:
        R = {k: np.concatenate(v) for k, v in R1.items()}
        tl = R["tl"][:, :N_T].astype(np.float64)
        P = np.exp(tl - tl.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        srt = np.sort(P, 1)
        top = srt[:, -1]
        H = -(P * np.log(np.clip(P, 1e-300, 1.0))).sum(1)
        ls = np.sort(tl, 1)
        gap = ls[:, -1] - ls[:, -2]
        arg = P.argmax(1)
        al = R["alive"].astype(bool)
        m1 = dict(readings=int(len(top)), readings_alive=int(al.sum()), maps=len(files), games=len(files), seats=2 * len(files),
                  note="a reading: a frame whose step took his target (env.intent_live); scores: the 9 targets that are not holding places; "
                       "entropy in nats (the most for 9 targets: ln 9 = 2.197)")
        m1["all"] = peak_stats(P, top, H, gap)
        m1["alive_only"] = peak_stats(P[al], top[al], H[al], gap[al])
        v = R["vis"].astype(bool)
        m1["enemy_in_view"] = peak_stats(P[v], top[v], H[v], gap[v])
        m1["enemy_not_in_view"] = peak_stats(P[~v], top[~v], H[~v], gap[~v])
        st = R["stack"]
        for nm, msk in (("ahead", st >= 3), ("level", st == 2), ("behind", st <= 1)):
            m1["stack_" + nm] = peak_stats(P[msk], top[msk], H[msk], gap[msk])
        m1["stack_rule"] = ("teacher/train/rollout_step30.py 317-318 with aux_track30.py 21-27: effective stack min(health + armor, 3 x health) "
                            "(each at least 0), his minus the enemy's, binned at -75, -25, 25, 75: ahead >= 25, level -25 to 25, behind < -25")
        by_top = {}
        for k in range(N_T):
            msk = arg == k
            by_top[TARGETS[k]] = dict(share=round(float(msk.mean()), 4), readings=int(msk.sum()),
                                      top_p_mean=round(float(top[msk].mean()), 4) if msk.any() else None)
        m1["by_top_target"] = by_top
        held = R["intent"]
        m1["held_is_top_without_random_numbers"] = dict(share=round(float((held == arg).mean()), 4), readings=int(len(held)),
                                                        alive_only=round(float((held[al] == arg[al]).mean()), 4),
                                                        held_is_a_holding_place=int((held >= N_T).sum()))
        m1["by_map"] = {mp: int((R["map"] == mp).sum()) for mp, _ in files}
        m1["enemy_in_view_readings"] = int(v.sum())
        out["measurement_1"] = m1
    # ---- measurement 2
    if S2:
        valid = [s_ for s_ in S2 if s_["valid"]]
        m2 = dict(samples=len(S2), samples_valid=len(valid), frames=len(F2), maps=len(set(s_["map"] for s_ in valid)),
                  samples_in_contact=sum(1 for s_ in valid if s_["contact"]), samples_out_of_contact=sum(1 for s_ in valid if not s_["contact"]),
                  samples_by_map={mp: sum(1 for s_ in valid if s_["map"] == mp) for mp in sorted(set(s_["map"] for s_ in valid))})
        proof = {}
        for m in metas.values():
            for k, v in m["proof"].items():
                if isinstance(v, dict):
                    d = proof.setdefault(k, {})
                    for k2, v2 in v.items():
                        d[k2] = d.get(k2, 0) + v2
                else:
                    proof[k] = proof.get(k, 0) + v
        m2["proof"] = proof

        def block(rows):
            if not rows:
                return dict(frames=0)
            o = dict(frames=len(rows), samples=len(set((r["map"], r["sid"]) for r in rows)))
            for nm in ("full", "hands", "legs", "part"):
                T = np.array([r["tv_" + nm] for r in rows])
                o["tv_" + nm] = {OUTS[j]: dict(mean=round(float(T[:, j].mean()), 4), median=round(float(np.median(T[:, j])), 4),
                                               p90=round(pct(T[:, j], 90), 4)) for j in range(len(OUTS))}
            Amx = np.array([r["argmax_differs"] for r in rows])
            o["most_likely_differs_share"] = {OUTS[j]: round(float(Amx[:, j].mean()), 4) for j in range(len(OUTS))}
            o["mean_abs_logit_change"] = {k: round(float(np.mean([r["dlogit_" + k] for r in rows])), 4) for k in ("hands", "legs", "part")}
            return o

        def frame1_and_all(rows):
            return dict(frame_1=block([r for r in rows if r["k"] == 1]), frames_1_to_8=block(rows))
        res2 = {}
        for kind in ("a_second", "b_item_to_enemy", "b_enemy_to_item", "c_even", "null_own"):
            rows = [r for r in F2 if r["kind"] == kind]
            res2[kind] = dict(all=frame1_and_all(rows), in_contact=frame1_and_all([r for r in rows if r["contact"]]),
                              out_of_contact=frame1_and_all([r for r in rows if not r["contact"]]))
        rb = [r for r in F2 if r["kind"].startswith("b_")]
        res2["b_both_directions"] = dict(all=frame1_and_all(rb), in_contact=frame1_and_all([r for r in rb if r["contact"]]),
                                         out_of_contact=frame1_and_all([r for r in rb if not r["contact"]]))
        m2["by_alternative"] = res2
        m2["null_bit_equal_frames"] = [sum(1 for r in F2 if r["kind"] == "null_own" and r["bit_equal"]),
                                       sum(1 for r in F2 if r["kind"] == "null_own")]
        m2["own_target_of_samples"] = {TARGETS[k]: sum(1 for s_ in valid if s_["own"] == k) for k in range(N_T)}
        out["measurement_2"] = m2
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(OUT_LOG, "a", encoding="utf-8") as lf:
        log_line(lf, time.strftime("%Y-%m-%d %H:%M:%S") + " aggregated {} maps into {}".format(len(files), OUT_JSON))
        if "measurement_1" in out:
            m1 = out["measurement_1"]
            log_line(lf, "M1 readings {} (alive {}): all {}".format(m1["readings"], m1["readings_alive"], json.dumps(m1["all"])))
            for k in ("enemy_in_view", "enemy_not_in_view", "stack_ahead", "stack_level", "stack_behind"):
                log_line(lf, "M1 {}: {}".format(k, json.dumps(m1[k])))
            log_line(lf, "M1 by top target: {}".format(json.dumps(m1["by_top_target"])))
            log_line(lf, "M1 held is top: {}".format(json.dumps(m1["held_is_top_without_random_numbers"])))
        if "measurement_2" in out:
            m2 = out["measurement_2"]
            log_line(lf, "M2 samples {} valid {} frames {}; in contact {} out {}; proof {}".format(
                m2["samples"], m2["samples_valid"], m2["frames"], m2["samples_in_contact"], m2["samples_out_of_contact"], json.dumps(m2["proof"])))
            for kind, d in m2["by_alternative"].items():
                for part in ("all", "in_contact", "out_of_contact"):
                    b = d[part]["frames_1_to_8"]
                    if b.get("frames"):
                        log_line(lf, "M2 {} {} frames {}: TV mean full {} | most likely differs {}".format(
                            kind, part, b["frames"], {k: v["mean"] for k, v in b["tv_full"].items()}, b["most_likely_differs_share"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--frames", type=int, default=None, help="(a trial) stop the game after this many frames")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--maps", default="")
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a.worker[0], a.worker[1], a.frames)
    elif a.aggregate:
        aggregate(a.maps.split(",") if a.maps else None)
    else:
        parent(a)


if __name__ == "__main__":
    main()
