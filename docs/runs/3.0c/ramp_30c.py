"""3.0c's ramp (qlbot2 docs/runs/3.0c/CARD.md "Stages"; 3.0b's ramp with aim6's hand out and aim_1.0's live numbers in): every dial
from its start to its end linearly on the clock over updates 0 -> 25, then held; nothing ever holds or steps back on its own (CLAUDE.md rule 3).
The clock is the number of updates the trainer has finished (its metrics.jsonl rows); live.json is written after each one, the trainer reads it
before its next rollout.
  0 -> 1: TURN_MID_G (the 61/35 steps open), SIGHT24_G, RAIM_BELIEF, TRAIL_RELOAD (the new senses; the cover and splash ones on the brain's belief:
          BEL24_BRAIN 1 in the command), DEAD_TOK_FADE (the four dead attention tokens out). LEGS_RLD_G is NOT ramped: 0 for the whole run
  aim4 (2.2e's) -> aim_1.0 (2.4i's hand as it ended, with 3.0b's eyes; qlbot2 docs/research/AIM.md section 5, decisions 7-9):
          the hand: HB_CODIR 0 -> 1 (the 4 Hz stage widens with speed only while view and command go the same way); PAD_DEG 240 -> 600
          (the hand's other numbers are 2.2e's already: MOUSE_SMOOTH 0.75 / 0.2, AIM2_SMOOTH_K 1, HB_FC 4, HB_BETA 0.5; its noise, MOTOR_NOISE
          0.05 and MOTOR_BASE 0.015, is not a live number: from update 0, in aim2_env.cmd)
          the sight error: AIM3_SIZE_B 0.49 -> 0.390625 (PERCEPT_SIGMA 0.64, not live, x AIM3_SIZE_B: 0.3136 -> 0.25 x the enemy's half width)
          the flinch: FLINCH_PER_DMG 0 -> 0.008, FLINCH_MAX 0 -> 0.25, FLINCH_TAU 0.3 -> 0.25
          the other sight terms out: AIM2_C_SLIP 0.007 -> 0, AIM2_CAP_SLIP 1.1 -> 0, AIM2_C_ECC 0.01 -> 0, AIM2_CAP_ECC 2.8 -> 0,
          AIM2_FOCUS_SIG 0.7 -> 1, VEL_WEBER 0.15 -> 0, VEL_MIN 30 -> 0, RANGE_WEBER 0.17 -> 0
  pays out: KNOW_PAY 0.25 -> 0, PREAIM_PAY 0.05 -> 0, WATCH_PAY 0.03 -> 0 (each its own dial: one can be put back by hand)
Also: every FLAG and MAJOR line into watch/watch.log (2.2d's alarms on every update; the movement network's add over 40; a check under 40%;
a refused live file); keep/policy_u<n>.pt + opt_u<n>.pt every 20 updates; at the trainer's end keep/policy_end_30c.pt + opt_end_30c.pt and
docs/runs/3.0/3.0c/PLAYED.md (played_30c.py: what played, from the command and the final live file).
A restart (after a crash, or a change of the schedule on the owner's word) is `--resume`: it goes on at the clock (metrics rows) and does not
re-log or re-keep.
    python docs/runs/3.0/3.0c/ramp_30c.py <run> [--poll S] [--settle S] [--resume] [--once]"""
import argparse
import json
import os
import shutil
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "docs", "runs", "2.2", "2.2d"))

OPEN = 25
SCHEDULE = {
    "TURN_MID_G": (0.0, 1.0), "SIGHT24_G": (0.0, 1.0), "RAIM_BELIEF": (0.0, 1.0), "TRAIL_RELOAD": (0.0, 1.0), "DEAD_TOK_FADE": (0.0, 1.0),
    "HB_CODIR": (0.0, 1.0), "PAD_DEG": (240.0, 600.0),
    "AIM3_SIZE_B": (0.49, 0.390625), "FLINCH_PER_DMG": (0.0, 0.008), "FLINCH_MAX": (0.0, 0.25), "FLINCH_TAU": (0.3, 0.25),
    "AIM2_C_SLIP": (0.007, 0.0), "AIM2_CAP_SLIP": (1.1, 0.0), "AIM2_C_ECC": (0.01, 0.0), "AIM2_CAP_ECC": (2.8, 0.0), "AIM2_FOCUS_SIG": (0.7, 1.0),
    "VEL_WEBER": (0.15, 0.0), "VEL_MIN": (30.0, 0.0), "RANGE_WEBER": (0.17, 0.0),
    "KNOW_PAY": (0.25, 0.0), "PREAIM_PAY": (0.05, 0.0), "WATCH_PAY": (0.03, 0.0),
}
IN_22E = ("AIM3_SIZE_B",)                                   # (2.2e's last live.json has it: 0.49, the ramp's start)
KEEP_EVERY = 20
SIZE_FLAG = 40.0
MAJOR = 0.40
RUN_TAG = "30c"


def value(name, clock):
    v0_, v1_ = SCHEDULE[name]
    f_ = min(1.0, max(0.0, float(clock) / OPEN))
    return v0_ + (v1_ - v0_) * f_


def sched(clock):
    return {n_: round(value(n_, float(clock)), 6) for n_ in SCHEDULE}


def values(clock):
    return sched(clock)


DIALS = tuple((n_, 0, OPEN, SCHEDULE[n_][0], SCHEDULE[n_][1], None) for n_ in SCHEDULE)


def dial_at(clock, lo, hi, v0, v1, pre):
    f_ = min(1.0, max(0.0, (float(clock) - lo) / float(hi - lo)))
    return v0 + (v1 - v0) * f_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--poll", type=float, default=30)
    ap.add_argument("--settle", type=float, default=20)
    ap.add_argument("--dir", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    D = a.dir or os.path.join(ROOT, "data", "sim_runs", a.run)
    WD, LIVE, POL, OPT, KEEP, MET = (os.path.join(D, "watch"), os.path.join(D, "live.json"), os.path.join(D, "policy.pt"),
                                     os.path.join(D, "opt.pt"), os.path.join(D, "keep"), os.path.join(D, "metrics.jsonl"))
    LOGF = os.path.join(os.path.dirname(D), a.run + ".log")
    os.makedirs(WD, exist_ok=True)
    os.makedirs(KEEP, exist_ok=True)
    import alarms_22d as AL

    def log(s):
        line = time.strftime("%m-%d %H:%M:%S ") + s
        for f in ("ramp.log", "watch.log"):
            with open(os.path.join(WD, f), "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")

    def jl(p):
        try:
            with open(p, encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.strip()]
        except FileNotFoundError:
            return []

    def update_lines(m_, u_):
        for l_ in AL.lines(m_, u_):
            log(l_)
        mv_ = m_.get("mvadd") or {}
        log("update {}: dials played {} | the movement network's add: door {} gate {} motor {} | log p learner vs played, first piece: {} "
            "(unify.first_err {})".format(u_, m_.get("dials_played"), mv_.get("door"), mv_.get("gate"), mv_.get("motor"), m_.get("lp_check"),
                                          (m_.get("unify") or {}).get("first_err")))
        for k_ in mv_.get("flags") or ():
            log("FLAG update {}: the movement network's add, {} = {}, is over {} (rule 13; log only, the owner's decision 3)".format(u_, k_, mv_.get(k_), SIZE_FLAG))
        if not mv_ and u_:
            log("FLAG update {}: no mvadd record in metrics".format(u_))

    def wr(d):
        return d["won"] / max(1, d["won"] + d["lost"])

    def flags(once=False):
        seen = {"checks_prev.jsonl": 0, "checks_ref.jsonl": 0}
        names = {"checks_prev.jsonl": "the control (2.2e's end in 3.0c's game)", "checks_ref.jsonl": "2.1d's end"}
        if a.resume:
            seen = {f_: len(jl(os.path.join(WD, f_))) for f_ in seen}
        seen_m = [len(jl(MET)) if a.resume else 0]
        seen_st = [None]
        while True:
            for f_, n_ in seen.items():
                R = jl(os.path.join(WD, f_))
                for d in R[n_:]:
                    log(("MAJOR PROBLEM " if wr(d) < MAJOR else "") + "check update {} against {}: {}-{} = {:.1%}{}".format(
                        d["update"], names[f_], d["won"], d["lost"], wr(d), " (under 40%)" if wr(d) < MAJOR else ""))
                    for al_ in d.get("alarms") or ():
                        log("FLAG check update {} against {}: {}".format(d["update"], names[f_], al_))
                seen[f_] = len(R)
            try:
                st_ = json.load(open(os.path.join(D, "live_status.json"), encoding="utf-8"))
            except (OSError, ValueError):
                st_ = {}
            if st_.get("status") == "refused" and st_.get("update") != seen_st[0]:
                seen_st[0] = st_.get("update")
                log("MAJOR PROBLEM update {}: live.json refused: {}".format(st_.get("update"), st_.get("reason")))
            for m_ in jl(MET)[seen_m[0]:]:
                seen_m[0] += 1
                update_lines(m_, seen_m[0])
            if once:
                return
            time.sleep(a.poll)

    if a.once:
        flags(once=True)
        return
    cur = json.load(open(LIVE, encoding="utf-8"))
    if not a.resume:
        for n_ in SCHEDULE:
            assert abs(float(cur.get(n_, -99)) - value(n_, 0.0)) < 1e-9, "{} is {} in live.json, the ramp starts it at {}".format(n_, cur.get(n_), value(n_, 0.0))

    def mtime():
        try:
            return os.path.getmtime(POL)
        except FileNotFoundError:
            return 0.0

    def keep(name):
        if os.path.exists(os.path.join(KEEP, name)):
            return False
        shutil.copy2(POL, os.path.join(KEEP, name))
        shutil.copy2(OPT, os.path.join(KEEP, name.replace("policy_", "opt_", 1)))
        return True

    def write(clock):
        v_ = sched(clock)
        d = json.load(open(LIVE, encoding="utf-8"))
        d.update(v_)
        with open(LIVE + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(d))
        os.replace(LIVE + ".tmp", LIVE)
        return v_

    def flags_guard():
        import traceback
        while True:
            try:
                flags()
            except Exception:                                # noqa: BLE001
                log("MAJOR PROBLEM: the ramp's flag thread failed: " + traceback.format_exc().replace(chr(10), " | ")[-1500:])
                time.sleep(60)

    threading.Thread(target=flags_guard, daemon=True).start()
    log("ramp_30c started for {}: updates 0 -> {} linear, then held: {}".format(a.run, OPEN, json.dumps(SCHEDULE)))
    L0 = jl(MET)
    done_n = len(L0) if (a.resume and L0) else 0
    seen, marked, ended = mtime(), set(), [False]
    if a.resume:
        marked = {k_ for k_ in range(KEEP_EVERY, done_n + 1, KEEP_EVERY)}
    v_ = write(float(done_n))
    log("clock {}: wrote {}".format(done_n, v_))
    while True:
        time.sleep(a.poll)
        n = len(jl(MET))
        if n > done_n:
            v_ = write(float(n))
            log("clock {} after update {}: wrote {}".format(n, n, v_))
            done_n = n
        m_ = mtime()
        if m_ > seen and time.time() - m_ >= a.settle:
            seen = m_
            for k_ in range(KEEP_EVERY, n + 1, KEEP_EVERY):
                if k_ not in marked:
                    marked.add(k_)
                    keep("policy_u{}.pt".format(n))
                    log("kept keep/policy_u{}.pt + opt_u{}.pt (mark {})".format(n, n, k_))
        if not ended[0]:
            try:
                tail_ = open(LOGF, encoding="utf-8", errors="replace").read()[-400:].strip().splitlines()
            except OSError:
                tail_ = []
            if tail_ and tail_[-1].startswith("exit "):
                ended[0] = True
                time.sleep(a.settle)
                keep("policy_u{}.pt".format(n))
                for nm_ in ("policy_end_{}.pt".format(RUN_TAG), "opt_end_{}.pt".format(RUN_TAG)):
                    shutil.copy2(POL if nm_.startswith("policy") else OPT, os.path.join(KEEP, nm_))
                log("trainer ended ({}): kept keep/policy_u{}.pt and keep/policy_end_{}.pt + optimizers".format(tail_[-1], n, RUN_TAG))
                try:                                         # (brief item 9) the record of what played, from the command and the final live file
                    import subprocess
                    r_ = subprocess.run([sys.executable, os.path.join(HERE, "played_30c.py"), D], capture_output=True, text=True,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    log("PLAYED.md: " + ((r_.stdout or "") + (r_.stderr or "")).strip().replace(chr(10), " | ")[-600:])
                except Exception as e_:                      # noqa: BLE001
                    log("FLAG: PLAYED.md was not written: " + repr(e_)[:300])


if __name__ == "__main__":
    main()
