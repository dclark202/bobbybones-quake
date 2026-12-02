"""2.4a ramp & live telemetry monitor (docs/runs/2.4/2.4a/CARD.md & SPEC.md, 18h schedule):
  Stage 1a (u0 -> u15):  NEAR_ROWS 0 -> 1, W24_IN 0 -> 1, LEGS_YAW 1 -> 0, H2_CPAY 0 -> 1, LEV_G 1 -> 0
  Stage 1b (u15 -> u40): hold NEAR_ROWS=1, W24_IN=1, LEGS_YAW=0, H2_CPAY=1, LEV_G=0, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0
  Stage 2  (u40 -> u80): H2_HSCALE 1 -> 0, SFADE 0 -> 1, CLEAN_FADE 0 -> 1
  Hold     (u80 -> end): H2_HSCALE=0, SFADE=1, CLEAN_FADE=1, NEAR_ROWS=1, W24_IN=1, LEGS_YAW=0, H2_CPAY=1, LEV_G=0
Saves banked with optimizer every 10 updates (+ keep/policy_u40.pt + opt_u40.pt before Stage 2, keep/policy_u80.pt + opt_u80.pt after Stage 2, and keep/policy_end_24a.pt + opt_end_24a.pt).
    python docs/runs/2.4/2.4a/ramp_24a.py <run> [--poll S] [--settle S] [--dir D] [--resume] [--once] [--scale K]"""
import argparse
import json
import os
import shutil
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "2.2", "2.2d"))
import alarms_22d as alarms_22c  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

SCHEDULE = {
    "NEAR_ROWS": ((0, 0.0), (15, 1.0)),
    "W24_IN": ((0, 0.0), (15, 1.0)),
    "LEGS_YAW": ((0, 1.0), (15, 0.0)),
    "H2_CPAY": ((0, 0.0), (15, 1.0)),
    "LEV_G": ((0, 1.0), (15, 0.0)),
    "H2_HSCALE": ((40, 1.0), (80, 0.0)),
    "SFADE": ((40, 0.0), (80, 1.0)),
    "CLEAN_FADE": ((40, 0.0), (80, 1.0)),
}
UNSCHEDULED = (
    "PULL_G", "HELD_G", "NEAR_OUT", "H2_WPG", "NEAR_PAY", "CONTEST_W", "CEDE_W",
    "RAIL_PICK_PAY", "RAIL_LINE_PAY", "RAIL_FAR_PAY", "AIM3_SIZE_A", "AIM3_SIZE_B",
    "AIM3_PURSUIT_TAU", "RDRILL_P", "H2_WADD", "FGT_GATE", "SMALL_W", "READOUTS24_W", "SPACE_W",
)
LEV_FROM = 0
SIZE_FLAG = 40.0
MAJOR = 0.40
FRAGS_MIN = 1.5
PROOF_MAX = 0.01
PROOF_FLOOR_FLAG = 0.003
RUN_TAG = "24a"
DROPPED = ("contest", "contest_sec", "rail_line", "near_miss", "rail_pick")
SCALE = [1.0]


def value(name, clock):
    k_ = [(u_ / SCALE[0], y_) for u_, y_ in SCHEDULE[name]]
    if clock <= k_[0][0]:
        return float(k_[0][1])
    if clock >= k_[-1][0]:
        return float(k_[-1][1])
    for (u0_, y0_), (u1_, y1_) in zip(k_[:-1], k_[1:]):
        if u0_ <= clock <= u1_:
            return y0_ + (y1_ - y0_) * (clock - u0_) / float(u1_ - u0_)
    return float(k_[-1][1])


def sched(clock):
    return {n_: round(value(n_, float(clock)), 6) for n_ in SCHEDULE}


def values(clock):
    return sched(clock)


DIALS = tuple((n_, 0, 100, None, None, None) for n_ in SCHEDULE)
END = 10 ** 6


def marks_now(n):
    s_ = SCALE[0]
    return sorted(set(int(round(u_ / s_)) for u_ in range(10, max(10, int(n * s_) + 11), 10)))


def c23_lines(m_, u_, log):
    c_ = m_.get("c23")
    if not c_ or c_.get("record_error"):
        if u_:
            log("MAJOR PROBLEM update {}: no c23 record in metrics ({})".format(u_, (c_ or {}).get("record_error")))
        return
    ez_ = c_.get("easy") or {}
    for k_, r_ in ez_.items():
        log("update {}: easy items {}: all {} | health/armor {} | weapons lacked {} | ammo {}".format(
            u_, k_, r_.get("all"), r_.get("health_armor"), r_.get("weapons_lacked"), r_.get("ammo")))
    rp_, rt_, rw_ = c_.get("rows_play") or {}, c_.get("rows_term") or {}, c_.get("rows") or {}
    log("update {}: rows: share played {} | draws a row {} | choices {} taken/choices {} gone/choices {} | "
        "size mean {} max {} | term frames {} raw_max {} grad {}".format(
            u_, c_.get("near_rows_share"), rp_.get("share_of_draws_a_row"),
            rw_.get("choices of a row (a new place)"), rw_.get("trips taken / choices"), rw_.get("trips gone / choices"),
            rp_.get("size_mean"), rp_.get("size_max"), rt_.get("frames"), rt_.get("raw_max"), rt_.get("grad")))
    for src_, k_ in ((rp_, "size_max"), (rt_, "size_max"), (rp_, "size_mean"), (rt_, "size_mean"), (rt_, "raw_max")):
        if (src_.get(k_) or 0.0) > SIZE_FLAG:
            log("FLAG update {}: nearby rows {} = {} is over {} (rule 13)".format(u_, k_, src_.get(k_), SIZE_FLAG))
    log("update {}: pickup pay/min {} | way pay/min {} | stuck {} | value_parts {}".format(
        u_, json.dumps(c_.get("pickup_pay_per_min")), rp_.get("way_pay_per_min"),
        json.dumps(c_.get("stuck")), json.dumps(c_.get("value_parts_ev"))))


def v24a_lines(m_, u_, log):
    h2_ = m_.get("head2") or {}
    if h2_:
        log("update {}: head2: hscale {} h2_cpay {} mix {} add {} | raw {} (max {}) hands {} (max {}, scaled_max {}) | sum {} | cos {}".format(
            u_, h2_.get("hscale"), h2_.get("h2_cpay"), h2_.get("mix"), h2_.get("add"), h2_.get("raw"), h2_.get("raw_max"),
            h2_.get("hands"), h2_.get("hands_max"), h2_.get("hands_scaled_max"), h2_.get("sum"), h2_.get("cos")))
        for k_ in ("raw_max", "hands_max", "raw", "hands"):
            if (h2_.get(k_) or 0.0) > SIZE_FLAG:
                log("FLAG update {}: head2 {} = {} is over {} (rule 13)".format(u_, k_, h2_.get(k_), SIZE_FLAG))
    w24_ = m_.get("w24") or {}
    wm_ = m_.get("wpn_med") or {}
    cf_ = m_.get("clean_fade") or {}
    sf_ = m_.get("sfade") or {}
    ly_ = m_.get("legs_yaw") or {}
    if w24_ or wm_ or cf_ or sf_ or ly_:
        log("update {}: clean-slate/weapon: w24 g={} w_norm={} grad={} | legs_yaw g={} | wpn_med w={} frames={} pg={} kl={} | sfade g={} clean_fade g={} ({} cols)".format(
            u_, w24_.get("g"), w24_.get("w_norm"), w24_.get("grad"), ly_.get("g"),
            wm_.get("w"), wm_.get("frames"), wm_.get("pg"), wm_.get("kl"),
            sf_.get("g"), cf_.get("g"), cf_.get("cols")))
    r24_ = m_.get("readouts24")
    if r24_:
        if r24_.get("error"):
            log("FLAG update {}: readouts24 error: {}".format(u_, r24_["error"]))
        else:
            outs_ = r24_.get("outs") or {}
            summ_ = {k_: ({sk_: sv_ for sk_, sv_ in v_.items() if sk_ in ("n", "brier", "skill", "auc", "mse")}
                          if isinstance(v_, dict) else v_) for k_, v_ in outs_.items()}
            log("update {}: readouts24: rows {} loss {} lr {} ring_gb {} hist_gb {} | {}".format(
                u_, r24_.get("rows"), r24_.get("loss"), r24_.get("lr"), r24_.get("ring_gb"), r24_.get("hist_gb"), json.dumps(summ_)))
    elif u_:
        log("FLAG update {}: no readouts24 record in metrics".format(u_))
    sp_ = m_.get("space")
    if sp_:
        log("update {}: space readout: {}".format(u_, json.dumps(sp_)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--poll", type=float, default=30)
    ap.add_argument("--settle", type=float, default=20)
    ap.add_argument("--dir", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    SCALE[0] = max(1e-6, float(a.scale))
    D = a.dir or os.path.join(ROOT, "data", "sim_runs", a.run)
    WD, LIVE, POL, OPT, KEEP, MET = (
        os.path.join(D, "watch"), os.path.join(D, "live.json"), os.path.join(D, "policy.pt"),
        os.path.join(D, "opt.pt"), os.path.join(D, "keep"), os.path.join(D, "metrics.jsonl"),
    )
    LOGF = os.path.join(os.path.dirname(D), a.run + ".log")
    os.makedirs(WD, exist_ok=True)
    os.makedirs(KEEP, exist_ok=True)
    WRITES, WRITES0, WLOCK = [], {}, threading.Lock()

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

    def wr(d):
        return d["won"] / max(1, d["won"] + d["lost"])

    cur = json.load(open(LIVE, encoding="utf-8"))
    WRITES0.update({n_: cur.get(n_) for n_ in tuple(SCHEDULE) + UNSCHEDULED})
    if not a.resume and not a.once:
        for n_ in SCHEDULE:
            assert abs(float(cur.get(n_, -99)) - value(n_, 0.0)) < 1e-9, "{} is {} in live.json, expected {}".format(n_, cur.get(n_), value(n_, 0.0))

    def update_lines(m_, u_):
        for l_ in alarms_22c.lines(m_, u_):
            log(l_)
        f_ = m_.get("fight") or {}
        if not f_ and u_:
            log("MAJOR PROBLEM update {}: no fight block in metrics".format(u_))
        elif f_:
            pl_ = f_.get("played") or {}
            ls_ = f_.get("lesson") or {}
            log("update {}: lever: LEV_G={} skipped={} win_scale={}".format(
                u_, pl_.get("LEV_G"), ls_.get("skipped_zero_lev_g"), ls_.get("win_scale")))
            if f_.get("win_scale_below_flat"):
                log("FLAG update {}: win_scale below flat pay: {}".format(u_, f_["win_scale_below_flat"]))
        c23_lines(m_, u_, log)
        v24a_lines(m_, u_, log)
        klh_ = m_.get("kl_heads") or {}
        if isinstance(klh_, dict) and "6" in klh_:
            log("update {}: weapon kl_heads[6]={}".format(u_, klh_["6"]))
        fm_ = m_.get("frags_per_match_min")
        if fm_ is not None:
            log("update {}: frags/match-min {}{}".format(u_, fm_, " FLAG: under {}".format(FRAGS_MIN) if fm_ < FRAGS_MIN else ""))

    def flags(once=False):
        seen = {"checks_prev.jsonl": 0, "checks_ref.jsonl": 0}
        names = {"checks_prev.jsonl": "control (2.2e end)", "checks_ref.jsonl": "2.1d end"}
        if a.resume:
            seen = {f_: len(jl(os.path.join(WD, f_))) for f_ in seen}
        seen_m = [len(jl(MET)) if a.resume else 0]
        seen_st, seen_ap = [None], [None]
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
            try:
                ap_ = json.load(open(os.path.join(D, "live_applied.json"), encoding="utf-8"))
            except (OSError, ValueError):
                ap_ = {}
            if ap_.get("from_update") is not None and ap_.get("from_update") != seen_ap[0]:
                seen_ap[0] = ap_.get("from_update")
                log("live applied from update {}: {}".format(
                    ap_.get("from_update"), {k_: (ap_.get("file") or {}).get(k_) for k_ in SCHEDULE}))
            for m_ in jl(MET)[seen_m[0]:]:
                seen_m[0] += 1
                update_lines(m_, seen_m[0])
            if once:
                return
            time.sleep(a.poll)

    if a.once:
        flags(once=True)
        return

    def mtime():
        try:
            return os.path.getmtime(POL)
        except FileNotFoundError:
            return 0.0

    def keep(name):
        if os.path.exists(os.path.join(KEEP, name)) or os.path.exists(os.path.join(KEEP, name.replace("policy_", "opt_", 1))):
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
        with WLOCK:
            WRITES.append((clock, v_))
        return v_

    def flags_guard():
        import traceback
        while True:
            try:
                flags()
            except Exception:
                log("MAJOR PROBLEM: ramp flag thread crashed: " + traceback.format_exc().replace(chr(10), " | ")[-1500:])
                time.sleep(60)

    threading.Thread(target=flags_guard, daemon=True).start()
    log("ramp_24a started for {} (scale={}): Stage 1a u0->15 (NEAR_ROWS/W24_IN/H2_CPAY 0->1, LEGS_YAW/LEV_G 1->0), "
        "Stage 2 u40->80 (H2_HSCALE 1->0, SFADE/CLEAN_FADE 0->1)".format(a.run, SCALE[0]))
    L0 = jl(MET)
    done_n = len(L0) if (a.resume and L0) else 0
    seen, marked, ended = mtime(), set(), [False]
    if a.resume:
        marked = {k_ for k_ in marks_now(10 ** 6) if any(f_.startswith("policy_u") and f_.endswith(".pt") and f_[8:-3].isdigit() and int(f_[8:-3]) >= k_
                                                        for f_ in os.listdir(KEEP))}
        v_ = write(float(done_n))
        log("resumed at update {}: wrote {}".format(done_n, v_))
    else:
        v_ = write(0.0)
        log("clock 0: wrote {}".format(v_))

    while True:
        time.sleep(a.poll)
        L = jl(MET)
        n = len(L)
        if n > done_n:
            v_ = write(float(n))
            log("clock {} after update {}: wrote {}".format(n, n, v_))
            done_n = n
        m_ = mtime()
        if m_ > seen and time.time() - m_ >= a.settle:
            seen = m_
            for k_ in marks_now(n):
                if n >= k_ and k_ not in marked:
                    marked.add(k_)
                    keep("policy_u{}.pt".format(n))
                    log("kept keep/policy_u{}.pt + opt_u{}.pt (mark {}{})".format(
                        n, n, k_, " - pre-Stage-2 clean bank" if k_ == 40 else (" - post-Stage-2 clean bank" if k_ == 80 else "")))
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
                    if not os.path.exists(os.path.join(KEEP, nm_)):
                        shutil.copy2(POL if nm_.startswith("policy") else OPT, os.path.join(KEEP, nm_))
                log("trainer ended ({}): kept keep/policy_u{}.pt and keep/policy_end_{}.pt + optimizers".format(tail_[-1], n, RUN_TAG))


if __name__ == "__main__":
    main()
