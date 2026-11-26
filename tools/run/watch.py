"""v0.6.1's watch (from v0.5.1's, scratchpad v050/watch_v051.py). Every save is kept (keep/policy_<n>.pt, n = the metrics line).
  1. games: CHECK_GAMES (16) ten-minute games a map on ten maps, seats swapped, against the previous best (CTRL_PREV, default v0.6.0's end; every
     fourth check the reference CTRL_REF, default v0.4.2b's end), both seats at !aim default with the panel's settings
     (panel_v061.settings: the run's live PERCEPT_SPEED and caps, PANEL_SETS for v0.6.0's aim switches); the first at update 10,
     then one every CHECK_EVERY (10) updates when none still runs. Written to checks_prev.jsonl / checks_ref.jsonl; the stop rule (under 45%, or two under 50%).
  2. the behaviour panel (panel_v061.py) at EVERY save.
The fix against v0.5.1's watch (owner, 2026-10-27: panels were skipped while a check ran, so the ramp, which waits for a panel
of a save after its step, waited for the check's end): the games and the panel run in threads of their own, each skipped only
while one of its own kind still runs; a panel that starts while a check plays runs at PANEL_PAR_BUSY (3) games at once instead
of 6, and the fixed control's panel is played once per PERCEPT_SPEED (panel_v061: cached), so a panel costs half of v0.5.1's.
A save whose panel was skipped is written down ("panel skipped: a panel still runs").
Usage: watch_v061.py [run] (default duel_gru_v0_6_1)."""
import importlib, json, os, shutil, subprocess, sys, threading, time
ROOT_ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # (the repo root: tools/run/ is two down)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panel as P

SR = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT_, "data", "sim_runs")
RUN = sys.argv[1] if len(sys.argv) > 1 else "duel_gru_v0_6_0"
OUT = os.path.join(SR, RUN)
PY = (os.environ.get("BB_PY") or r"C:\Users\dacla\anaconda3\python.exe")
CTRL_PREV = os.environ.get("CTRL_PREV") or os.path.join(SR, "duel_gru_v0_4_2", "keep", "policy_end_v042.pt")
CTRL_REF = os.environ.get("CTRL_REF") or os.path.join(SR, "duel_gru_v0_4_2", "keep", "policy_end_v042.pt")
PREV_LABEL = os.environ.get("CTRL_PREV_LABEL") or "v0.4.2b's end (the start, both at the new default)"
REF_LABEL = os.environ.get("CTRL_REF_LABEL") or "v0.4.2b's end (reference)"
CTRL_TABLE = os.environ.get("CTRL_TABLE") or ""            # (1.7c) a second control played UNDER the pros' weapon table (--opp-wpush): the same hands and
TABLE_LABEL = os.environ.get("CTRL_TABLE_LABEL") or "the start under the table"   # the same table, so the check reads what the training added
CHECK_TABLE_GAMES = int(os.environ.get("CHECK_TABLE_GAMES") or 10)   # games a map against it (after the previous-best check, in its thread)
PAR_BUSY = int(os.environ.get("PANEL_PAR_BUSY") or 3)
CHECK_EVERY = int(os.environ.get("CHECK_EVERY") or 20)   # (v0.6.1: the ramp steps every 10 updates and waits for a check after its step)
CHECK_GAMES = int(os.environ.get("CHECK_GAMES") or 16)   # games a map, seats swapped (owner, 2026-11-02: 20 from the run after b1.2d, with CHECK_EVERY 20)
CHECK_BATCH = int(os.environ.get("CHECK_BATCH") or 5)    # (b1.2d) maps played at once in a check (two processes each): 4 on 8 efficiency cores
MAPS = ["bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure"]
# (2.2d) checks at named updates, in a queue (none skipped; one check at a time, in order). Unset: the rule above, unchanged.
#   CHECK_AT="10,30,50,60,70"  a check against CTRL_PREV at the first save at or past each of these updates (no "every fourth" against the reference)
#   CHECK_REF_AT="60"          ... and at these, a second check against CTRL_REF, queued after the first
#   CHECK_END="1"              when the trainer's log ends with its "exit" line: the end save (policy.pt after the trainer exited, copied to
#                              keep/policy_end_check_<n>.pt) checked against CTRL_PREV, unless its update was checked already
# (2.2e) CHECK_DELAYS="react,acquire": both seats' tracking and acquire delays in a check (ms; unset: 125, 225 as before: !aim default under aim3).
#   CHECK_ALARMS="1": two alarms on every check's ten maps (pooled, maps alike), FLAG lines in watch.log and "alarms" in checks_<tag>.jsonl:
#   his red armor share (duel_eval's red_share) 0.05 or more under the opponent's; his time holding an empty weapon (empty_in_hand) over 0.015
CHECK_DELAYS = [str(int(float(x_))) for x_ in (os.environ.get("CHECK_DELAYS") or "125,225").split(",")]
CHECK_ALARMS = os.environ.get("CHECK_ALARMS") == "1"
# (2.3a) RACE_MEASURE="1": the races' ghost table and the fixed-legs readout (tools/run/race_ghosts.py): at the first save at or past every RACE_EVERY (10)
#   updates, the save races every leg of the list alone (a side job of its own, hidden, at the lowest priority, the checks' cores; one at a time: a mark
#   reached while one runs waits, and only the newest waiting save is measured), its times are added to RACE_TABLE (default <run>/race_ghosts.json: the
#   simulators read it again when it changes) and the readout is written into watch.log and watch/race.jsonl.
#   CHECK_RACE_BASE=<json {"lg": .., "rl": ..}>: the card's alarm on every check: his lightning gun or rocket hit rate (the ten maps pooled) 5 points or
#   more under the start's (measured before the start), a FLAG line and "alarms" in checks_<tag>.jsonl.
RACE_MEASURE = os.environ.get("RACE_MEASURE") == "1"
RACE_EVERY = int(os.environ.get("RACE_EVERY") or 10)
CHECK_RACE_BASE = os.environ.get("CHECK_RACE_BASE") or ""
CHECK_AT = sorted(int(x_) for x_ in (os.environ.get("CHECK_AT") or "").split(",") if x_.strip())
CHECK_REF_AT = sorted(int(x_) for x_ in (os.environ.get("CHECK_REF_AT") or "").split(",") if x_.strip())
CHECK_END = os.environ.get("CHECK_END") == "1"
WD = os.path.join(SR, RUN, "watch")
os.makedirs(WD, exist_ok=True)
LOCK = threading.Lock()


def say(*a):
    line = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    with LOCK:
        print(line, flush=True)
        with open(os.path.join(WD, "watch.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def lines():
    p = os.path.join(OUT, "metrics.jsonl")
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def live_ps():
    try:
        return float(json.load(open(os.path.join(OUT, "live.json"))).get("PERCEPT_SPEED") or 0.0)
    except Exception:
        return 0.0


def hold_args(pol, ctrl, table=False):
    """(b1.2) each side at the target lock it was trained at (its env_vars), not one lock for both; table (1.7c): the control plays under
    the pros' weapon table too"""
    import torch
    out = []
    for name, cname, wname, p_ in (("--hold", "--contact", "--wown", pol), ("--opp-hold", "--opp-contact", "--opp-wown", ctrl)):
        ev_ = torch.load(p_, map_location="cpu", weights_only=False).get("env_vars") or {}
        v_ = ev_.get("INTENT_HOLD")
        if v_ not in (None, ""):
            out += [name, str(v_)]
        out += [cname, str(ev_.get("CONTACT_FREE") or 0)]      # (b1.3a) and its own chance of a free contact (older saves: none)
        out += [wname, "1" if str(ev_.get("WEAPON_OWN") or "0") not in ("0", "", "0.0") else "0"]   # (1.4b) its own WEAPON_OWN (older saves: off)
    if torch.load(pol, map_location="cpu", weights_only=False).get("wrule"):      # (1.7c) a save trained under the pros' weapon table plays under it
        out += ["--wpush", "1", "--wpush-form", "replace"]
    if table:                                                # (1.7c) the second control plays under the table too
        out += ["--opp-wpush", "1"] + ([] if "--wpush-form" in out else ["--wpush-form", "replace"])
    return out


def games(pol, upd, ctrl, label, ps, table=False):
    sets = P.settings(ps, pol)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1")
    res = {}
    tag = "table" if table else ("prev" if ctrl == CTRL_PREV else "ref")   # (1.7c: the control under the table; by the flag, not the path: it may be the same file)
    cyd_ = os.path.join(WD, "cy", "u{}".format(upd)) if (tag == "prev" and os.environ.get("CHECK_CYPHER") == "1") else ""
    if cyd_:                                                 # (1.7b) Cypher's measures of the check's games: each job's summary
        env = dict(env, CY_REC=cyd_)
    for w in range(0, len(MAPS), CHECK_BATCH):
        jobs = []
        for mp in MAPS[w:w + CHECK_BATCH]:
            js = os.path.join(WD, "chk_{}_{}_{}.json".format(upd, tag, mp))
            cmd = [PY, "tools/duel_eval.py", "--run", RUN, "--policy", pol, "--opp", "policy:" + ctrl, "--opp-inputs",
                   os.path.join(P.CODE, "docs", "INPUTS.csv"), "--map", mp, "--games", str(CHECK_TABLE_GAMES if tag == "table" else CHECK_GAMES),
                   "--minutes", "10", "--procs", "2", "--swap",
                   "--json", js, "--react-ms", CHECK_DELAYS[0], "--acquire-ms", CHECK_DELAYS[1], "--opp-react-ms", CHECK_DELAYS[0],
                   "--opp-acquire-ms", CHECK_DELAYS[1], "--round", "600", "--opp-round", "600"]
            cmd += [x for s_ in sets for x in ("--set", s_)]
            cmd += hold_args(pol, ctrl, table)
            jobs.append((mp, js, subprocess.Popen(cmd, cwd=P.CODE, env=env, creationflags=0x4000 | 0x08000000, stdout=open(js + ".log", "w"),
                                                  stderr=subprocess.STDOUT)))
        for mp, js, p in jobs:
            p.wait()
            try:
                v = json.load(open(js))["maps"][mp]
                res[mp] = dict(share=v["frag_share"], won=v["won"], lost=v["lost"], hit=v["he"]["hit_rate"], spm=v["he"]["shots_per_min"],
                               easy=v.get("easy"), stuck=v.get("stuck"),    # (2.3c: his easy items taken, his stuck seconds; none without EASY_LOG / STUCK_LOG)
                               owned=v["he"].get("weapons_owned"), hand=v["he"].get("in_hand_by_distance"))   # (1.7c) the rail owned, his hand by distance
                if CHECK_ALARMS:                             # (2.2e) the two alarms' numbers: the red armor share, his and the opponent's; empty in hand
                    res[mp].update(red=v["he"].get("red_share"), red_opp=v["opponent"].get("red_share"), empty=v["he"].get("empty_in_hand"))
                if CHECK_RACE_BASE:                          # (2.3a) his shots and hits by weapon (the hit-rate alarm pools them)
                    res[mp].update(shots_n={w_: x_ * 10.0 * CHECK_GAMES for w_, x_ in (v["he"].get("shots_per_min") or {}).items()})
            except Exception as e:                           # noqa: BLE001
                res[mp] = dict(error=str(e))
    ok = [v for v in res.values() if "share" in v]
    mean = sum(v["share"] for v in ok) / max(1, len(ok))
    W_, L_ = sum(v["won"] for v in ok), sum(v["lost"] for v in ok)
    say("check update", upd, "against", label, "(ten maps, PERCEPT_SPEED {}):".format(ps), "record {}-{}".format(W_, L_),
        "win rate {:.1%}".format(W_ / max(1, W_ + L_)), "frag share {:.1%}".format(mean),
        "|", {k: "{}-{} {:.0%}".format(v["won"], v["lost"], v["share"]) for k, v in res.items() if "share" in v})
    ez_ = {k: v["easy"] for k, v in res.items() if v.get("easy")}
    if ez_:                                                  # (2.3c, the card: the easy items taken and the stuck seconds beside the record)
        st_ = {k: v["stuck"] for k, v in res.items() if v.get("stuck")}
        say("check update", upd, "against", label, "easy items taken (detour 0.5 s, in view) {:.1%} (1 s: {:.1%}; weapons lacked {:.1%}; ammo {:.1%}), "
            "passes a player-minute {:.2f} | stuck seconds a player-minute on the way {:.2f}, at the target {:.2f}, no way {:.2f} | by map {}".format(
                sum(v["taken_05"] for v in ez_.values()) / len(ez_), sum(v["taken_10"] for v in ez_.values()) / len(ez_),
                sum(v["weapons_lacked_05"] for v in ez_.values()) / len(ez_), sum(v["ammo_05"] for v in ez_.values()) / len(ez_),
                sum(v["passes_05"] for v in ez_.values()) / len(ez_),
                sum(v["on_the_way"] for v in st_.values()) / max(1, len(st_)), sum(v["at_target"] for v in st_.values()) / max(1, len(st_)),
                sum(v["no_way"] for v in st_.values()) / max(1, len(st_)),
                {k: "{:.0%}".format(v["taken_05"]) for k, v in ez_.items()}))
    ow_ = {k: v["owned"] for k, v in res.items() if v.get("owned")}
    if ow_:                                                  # (1.7c) the rail owned by map: the one number the play-time rules could not move
        say("check update", upd, "weapons owned (of his time alive), rail by map:", {k: "{:.0%}".format(v["rg"]) for k, v in ow_.items()},
            "| all maps rockets / rail / lightning {:.0%} / {:.0%} / {:.0%}".format(*[sum(v[w] for v in ow_.values()) / len(ow_) for w in ("rl", "rg", "lg")]))
    alarms_ = []
    if CHECK_ALARMS:                                         # (2.2e) the two alarms, the ten maps pooled (each map alike)
        rd_ = [(v["red"], v["red_opp"]) for v in ok if v.get("red") is not None and v.get("red_opp") is not None]
        em_ = [v["empty"] for v in ok if v.get("empty") is not None]
        if rd_:
            hr_, or_ = sum(x_ for x_, _ in rd_) / len(rd_), sum(y_ for _, y_ in rd_) / len(rd_)
            if hr_ <= or_ - 0.05:
                alarms_.append("his red armor share {:.1%} is 5 points or more under the opponent's {:.1%} ({} maps)".format(hr_, or_, len(rd_)))
            say("check update", upd, "against", label, "red armor share (his / the opponent's) {:.1%} / {:.1%}".format(hr_, or_),
                "| empty weapon in hand {:.2%}".format(sum(em_) / len(em_)) if em_ else "")
        else:
            alarms_.append("the red armor shares were not in the check's results (the alarm could not be read)")
        if em_ and sum(em_) / len(em_) > 0.015:
            alarms_.append("his time holding an empty weapon {:.2%} is over 1.5% ({} maps)".format(sum(em_) / len(em_), len(em_)))
        if CHECK_RACE_BASE and tag == "prev":                # (2.3a) the card's alarm: his lightning gun or rocket hit rate 5 points under the start's
            try:
                b_ = json.load(open(CHECK_RACE_BASE, encoding="utf-8"))
                for w_ in ("lg", "rl"):
                    sh_ = [(v["hit"].get(w_), (v.get("shots_n") or {}).get(w_)) for v in ok if (v.get("hit") or {}).get(w_) is not None]
                    n_ = sum((x_[1] or 0.0) for x_ in sh_)
                    h_ = sum(x_[0] * (x_[1] or 0.0) for x_ in sh_) / n_ if n_ > 0 else None
                    say("check update", upd, "against", label, "{} hit rate {} (the start's {})".format(w_, None if h_ is None else round(h_, 4), b_.get(w_)))
                    if h_ is not None and b_.get(w_) is not None and h_ <= float(b_[w_]) - 0.05:
                        alarms_.append("his {} hit rate {:.1%} is 5 points or more under the start's {:.1%}".format(w_, h_, float(b_[w_])))
            except Exception as e_:                          # noqa: BLE001
                alarms_.append("the hit-rate alarm could not be read: {}".format(repr(e_)[:200]))
        for al_ in alarms_:
            say("FLAG check update", upd, "against", label + ":", al_)
    with open(os.path.join(WD, "checks_{}.jsonl".format(tag)), "a") as f:
        f.write(json.dumps(dict(update=upd, mean=mean, won=W_, lost=L_, percept_speed=ps, maps=res, **({"alarms": alarms_} if (CHECK_ALARMS or CHECK_RACE_BASE) else {}))) + "\n")
    if cyd_:                                                 # (1.7b) the learner's and the control's fights by the stack ratio, beside the pros'
        try:
            r_ = subprocess.run([PY, "tools/run/cypher_measure.py", "check", cyd_, "--update", str(upd), "--out_", os.path.join(WD, "cypher.jsonl")],
                                cwd=P.CODE, env=env, capture_output=True, text=True, timeout=600)
            d_ = json.loads(r_.stdout.strip().splitlines()[-1])
            h_, c_ = d_["he"], d_["control"]
            say("Cypher's measures update", upd, "| out-stacked: he dies {} gets away {} (control {} / {}; pros 0.30 / 0.64) | weaker hits first {} (control {}; "
                "pros 0.47) | bigger stack wins {} (pros 0.78) | dealt a minute {} | his items {}".format(
                    h_["out_dies"], h_["out_escapes"], c_["out_dies"], c_["out_escapes"], h_["weaker_hits_first"], c_["weaker_hits_first"],
                    h_["bigger_wins"], h_["dealt_per_min"], h_["items"]))
        except Exception as e:                               # noqa: BLE001
            say("Cypher's measures update", upd, ": not read ({})".format(repr(e)[:200]))


def rule():
    p = os.path.join(WD, "checks_prev.jsonl")
    if not os.path.exists(p):
        return
    wr = [d["won"] / max(1, d["won"] + d["lost"]) for d in (json.loads(x) for x in open(p))]
    why = []
    if wr and wr[-1] < 0.45:
        why.append("the last check under 45% against the previous best")
    if len(wr) >= 2 and wr[-1] < 0.5 and wr[-2] < 0.5:
        why.append("two checks in a row under 50%")
    if why:
        say("STOP RULE:", "; ".join(why), "(written down: the ramp steps back; the owner and Claude decide the rest)")


def race_job(pol, upd):
    """(2.3a, RACE_MEASURE) the save's races on the fixed legs: the ghost table's new save and the readout (tools/run/race_ghosts.py)"""
    rd_ = os.path.join(WD, "race")
    os.makedirs(rd_, exist_ok=True)
    table_ = os.environ.get("RACE_TABLE") or os.path.join(OUT, "race_ghosts.json")
    sets = P.settings(live_ps(), pol)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    t0_ = time.time()
    try:
        r_ = subprocess.run([PY, os.path.join(P.CODE, "tools", "run", "race_ghosts.py"), "measure", pol, "--tag", "u{}".format(upd), "--dir", rd_,
                             "--races-dir", os.path.join(OUT, "races")]
                            + [x for s_ in sets for x in ("--set", s_)], cwd=P.CODE, env=env, capture_output=True, text=True, creationflags=0x40 | 0x08000000)
        lines_ = [x_ for x_ in (r_.stdout or "").splitlines() if x_.startswith("race readout")]
        if r_.returncode != 0 or not lines_:
            say("MAJOR PROBLEM: the races' measurement of update", upd, "failed:", (r_.stdout + r_.stderr)[-600:].replace("\n", " | "))
            return
        say(lines_[-1], "({:.0f} min)".format((time.time() - t0_) / 60.0))
        m_ = subprocess.run([PY, os.path.join(P.CODE, "tools", "run", "race_ghosts.py"), "merge", "--table", table_, "--add",
                             os.path.join(rd_, "race_u{}.json".format(upd)), "--name", "u{}".format(upd)], cwd=P.CODE, env=env, capture_output=True,
                            text=True, creationflags=0x08000000)
        say((m_.stdout or m_.stderr).strip()[-400:])
        d_ = json.load(open(os.path.join(rd_, "race_u{}.json".format(upd)), encoding="utf-8"))
        with open(os.path.join(WD, "race.jsonl"), "a") as f:
            f.write(json.dumps(dict(update=upd, readout=d_.get("readout"), seconds=d_.get("seconds"))) + "\n")
    except Exception as e_:                                  # noqa: BLE001
        say("MAJOR PROBLEM: the races' measurement of update", upd, "failed:", repr(e_)[:300])


def check_games(pol, upd, ctrl, label):
    games(pol, upd, ctrl, label, live_ps())
    if CTRL_TABLE and ctrl == CTRL_PREV:                     # (1.7c) and the same save against the start under the table, in the same turn
        games(pol, upd, CTRL_TABLE, TABLE_LABEL, live_ps(), table=True)
    if ctrl == CTRL_PREV and os.environ.get("CHECK_RULE") != "0":    # (b1.0a: CHECK_RULE=0, the run's own ramp flags its checks)
        rule()


def check_panel(pol, upd, busy):
    ps = live_ps()
    importlib.reload(P)                                      # (the panel's triggers can change between checks)
    P.PAR = PAR_BUSY if busy() else P.PAR
    r = P.run(pol, "u{}".format(upd), ps, root=os.path.join(WD, "panel"))
    with open(os.path.join(WD, "behaviour.jsonl"), "a") as f:
        f.write(json.dumps(dict(update=upd, green=r["green"], reasons=r["reasons"], save=r["save"], ctrl=r["ctrl"], percept_speed=ps,
                                report=r.get("report"))) + "\n")
    if r["green"]:
        say("behaviour panel u{}: GREEN".format(upd), "|", json.dumps(r["save"])[:700], "| report", json.dumps(r.get("report"))[:600])
    else:
        say("BEHAVIOUR RED u{}:".format(upd), "; ".join(r["reasons"]), "|", json.dumps(r["save"])[:700], "| report", json.dumps(r.get("report"))[:600])


def collapse_line(L):
    if not L:
        return ""
    m = lambda f: sum(f(d) for d in L) / len(L)              # noqa: E731
    ih = {w: m(lambda d: ((d.get("hand_teach") or {}).get("in_hand") or {}).get(w, 0.0)) for w in ("rl", "rg", "lg", "pg", "mg")}
    pk = m(lambda d: sum((d.get("pickups_per_player_min") or {}).get(k_, 0.0) for k_ in ("mega", "ra")))
    wb = L[-1].get("win_blend") or {}
    ws = L[-1].get("win_shape") or {}
    vw = L[-1].get("value_warm") or {}
    sz = (L[-1].get("pay_terms") or {}).get("size_share") or {}      # (b1.2d) combat against items and movement, by size (both sides' halves)
    cb_ = sum(sz.get(k_, 0.0) for k_ in ("dmg_dealt", "dmg_taken", "frag", "death"))
    im_ = sum(v_ for k_, v_ in sz.items() if k_.startswith("item") or k_ in ("speed", "speed_run", "big_order", "stack_diff", "stack_keep"))
    sp_ = L[-1].get("sm_pass") or {}
    ps_ = sum(v_[0] for v_ in sp_.values())
    tk_ = sum(v_[0] * v_[1] for v_ in sp_.values()) / ps_ if ps_ else None
    extra_ = (" | combat {:.2f}x items and movement".format(cb_ / im_) if im_ else "") + (" | small taken near {:.0%}".format(tk_) if tk_ is not None else "")
    return ("in hand " + " ".join("{} {:.2f}".format(w, v) for w, v in ih.items()) + " | mega+red/min {:.2f}".format(pk)
            + " | kl {:.4f}".format(L[-1].get("kl", 0.0)) + " | win part G1 size {} combat size {} | shaping size {} | value warm-up {}".format(
                wb.get("win_g1_size"), wb.get("combat_size"), ws.get("size"), vw or "off") + extra_)


def main():
    pol = os.path.join(OUT, "policy.pt")
    keep = os.path.join(OUT, "keep")
    os.makedirs(keep, exist_ok=True)
    say("watch attached to", RUN, "| previous best", CTRL_PREV, "| reference", CTRL_REF)
    mt, n, last, stalled = os.path.getmtime(pol), len(lines()), time.time(), False
    gth, pth = [], []
    last_chk, n_chk = -100, 0
    refused_at = None
    busy = lambda: any(t_.is_alive() for t_ in gth)          # noqa: E731
    QUEUE, done_at, ended, RUNNING = [], set(), [False], [False]   # (2.2d, CHECK_AT) the checks waiting, in order; the updates checked
    RQ, RDONE, RTH = [], set(), []                           # (2.3a, RACE_MEASURE) the newest save waiting for the races' measurement; the marks done; its thread
    if RACE_MEASURE:
        say("the races' measurement (ghost table and readout) at the first save at or past every", RACE_EVERY, "updates; one at a time, the newest waiting")

        def r_worker():
            while True:
                if RQ:
                    k_, n_ = RQ.pop()
                    RQ.clear()
                    race_job(k_, n_)
                elif ended[0]:
                    return
                else:
                    time.sleep(10)
        rt_ = threading.Thread(target=r_worker)
        rt_.start()
        RTH.append(rt_)
    if CHECK_AT:
        busy = lambda: RUNNING[0]                            # noqa: E731  (the panel's "a check plays": the queue's check, not its thread)
        say("checks at updates", CHECK_AT, "against", PREV_LABEL, "| also against", REF_LABEL, "at", CHECK_REF_AT,
            "| the end save" if CHECK_END else "", "| in a queue, one at a time, none skipped")

        def q_worker():
            while True:
                if QUEUE:
                    k_, n_, c_, l_ = QUEUE.pop(0)
                    RUNNING[0] = True
                    try:
                        check_games(k_, n_, c_, l_)
                    except Exception as e_:                  # noqa: BLE001
                        say("MAJOR PROBLEM: the check of update", n_, "against", l_, "failed:", repr(e_)[:300])
                    RUNNING[0] = False
                elif ended[0]:
                    return
                else:
                    time.sleep(10)
        qt_ = threading.Thread(target=q_worker)
        qt_.start()
        gth.append(qt_)
    while True:
        time.sleep(20)
        L = lines()
        if len(L) != n:
            n, last, stalled = len(L), time.time(), False
        if CHECK_AT and CHECK_END and not ended[0]:          # (2.2d) the trainer's end: its last save checked
            try:
                tl_ = open(os.path.join(SR, RUN + ".log"), encoding="utf-8", errors="replace").read()[-400:].strip().splitlines()
            except OSError:
                tl_ = []
            if tl_ and tl_[-1].startswith("exit "):
                time.sleep(60)
                n = len(lines())
                if n not in done_at:
                    k = os.path.join(keep, "policy_end_check_{}.pt".format(n))
                    shutil.copy(pol, k)
                    done_at.add(n)
                    QUEUE.append((k, n, CTRL_PREV, PREV_LABEL))
                    say("the trainer ended ({}) at update {}: the end save queued for a check against {} ({} checks waiting)".format(
                        tl_[-1], n, PREV_LABEL, len(QUEUE)))
                else:
                    say("the trainer ended ({}) at update {}: that update was checked already".format(tl_[-1], n))
                ended[0] = True
        if os.path.getmtime(pol) > mt + 60:
            time.sleep(20)
            mt = os.path.getmtime(pol)
            k = os.path.join(keep, "policy_{}.pt".format(n))
            shutil.copy(pol, k)
            say("update", n, collapse_line(L[-10:]))
            if CHECK_AT:                                     # (2.2d) the named updates, queued
                us_ = [u_ for u_ in CHECK_AT if n >= u_ and u_ not in done_at]   # (the marks this save reaches: checked once, by this save)
                if us_ and n not in done_at:
                    ref_ = any(u_ in CHECK_REF_AT for u_ in us_)
                    QUEUE.append((k, n, CTRL_PREV, PREV_LABEL))
                    if ref_:
                        QUEUE.append((k, n, CTRL_REF, REF_LABEL))
                    say("save", n, "(the marks {}) queued for a check against".format(us_), PREV_LABEL, ("and " + REF_LABEL) if ref_ else "",
                        "({} checks waiting)".format(len(QUEUE)))
                done_at.update(us_)
                if us_:
                    done_at.add(n)
                want_games = False
            else:
                want_games = n == 10 or (n > 10 and n - last_chk >= CHECK_EVERY)
            if want_games and busy():
                say("save", n, "games not started: a check still runs (the next save takes its turn)")
            elif want_games:
                n_chk += 1
                ctrl_, lab_ = (CTRL_REF, REF_LABEL) if n_chk % 4 == 0 else (CTRL_PREV, PREV_LABEL)
                last_chk = n
                t = threading.Thread(target=check_games, args=(k, n, ctrl_, lab_))
                t.start()
                gth.append(t)
            if RACE_MEASURE:                                 # (2.3a) the races' measurement at every RACE_EVERY's mark
                mk_ = [u_ for u_ in range(RACE_EVERY, n + 1, RACE_EVERY) if u_ not in RDONE]
                if mk_:
                    RDONE.update(mk_)
                    if RQ:
                        say("save", n, "for the races' measurement: the waiting save", RQ[-1][1], "is passed over (the newest is measured)")
                    RQ.append((k, n))
            if any(t_.is_alive() for t_ in pth):
                say("save", n, "panel skipped: a panel still runs")
            else:
                t = threading.Thread(target=check_panel, args=(k, n, busy))
                t.start()
                pth.append(t)
        try:                                                 # (1.7a's false start, 11-05) the trainer refused live.json: every run, any ramp
            st_ = json.load(open(os.path.join(OUT, "live_status.json"), encoding="utf-8"))
        except (OSError, ValueError):
            st_ = {}
        if st_.get("status") == "refused" and st_.get("update") != refused_at:
            refused_at = st_.get("update")
            say("MAJOR PROBLEM update", refused_at, ": THE TRAINER REFUSED live.json, nothing applied:", st_.get("reason"))
        if time.time() - last > 15 * 60 and not stalled:
            say("STALL: no new update for 15 min at update", n)
            stalled = True
        if time.time() - last > 45 * 60:
            break
    ended[0] = True                                          # (2.2d, CHECK_AT) the queue's thread ends once the checks waiting are played
    if CHECK_AT and QUEUE:
        say("the watch's loop ends with {} checks waiting: they are played before it exits".format(len(QUEUE)))
    for t in gth + pth + (RTH if RACE_MEASURE else []):
        t.join()
    say("watch done")


if __name__ == "__main__":
    main()
