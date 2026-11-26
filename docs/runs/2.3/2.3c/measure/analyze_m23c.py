"""2.3c measurements M1-M3: the tables from run_m23c.py's raw files (<out>/raw/<map>_<seed>_<swap>.json, one a duel_eval job).
    python docs/runs/2.3/2.3c/measure/analyze_m23c.py <out folder>   -> <out>/tables.md, <out>/tables.json (printed too)"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
SMK = ("bubbles", "25 health", "50 health", "shards", "green armor")
W = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
LO, HI = 0.004, 0.002


def load(out):
    by = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(out, "raw", "*.json"))):
        d = json.load(open(f))
        by[d["map"]].append(d)
    return by


def ssum(ds, k):
    return np.sum([np.array(d[k], np.float64) for d in ds], 0)


def item_name(it):
    kind, val, lab, pos = it
    if lab:
        return lab
    if kind == "wp":
        return W[int(val)].upper()
    if kind == "am":
        return W[int(val)] + " ammo"
    if kind == "hp":
        return {5: "bubble", 25: "25h", 50: "50h"}.get(int(val), "hp")
    if kind == "ar":
        return {5: "shard", 25: "GA"}.get(int(val), "ar")
    return kind


def near_items(items, p, k=2):
    P = np.array([it[3] for it in items], np.float64)
    d = np.linalg.norm(P - p, axis=1)
    o = np.argsort(d)[:k]
    return ", ".join("{} {:.0f}".format(item_name(items[j]), d[j]) for j in o)


def main():
    out = sys.argv[1]
    by = load(out)
    L = []
    J = {}
    P = lambda *a: L.append(" ".join(str(x) for x in a))  # noqa: E731
    all_ = [d for m in by.values() for d in m]
    dt = all_[0]["dt"]
    kinds, vars_ = all_[0]["ez_kinds"], all_[0]["ez_vars"]
    D = ssum(all_, "ez_dmg")
    pm = D[3] * dt / 60.0                                    # player-minutes in games (both seats, overtime included)
    am = D[4] * dt / 60.0
    games = sum(d["seats"] // 2 for d in all_)
    P("# 2.3c measurements M1-M3: 2.2e's end against itself, {} games, {:.0f} player-minutes ({:.0f} alive)".format(games, pm, am))
    P("")
    P("Games by map: " + ", ".join("{} {}".format(m, sum(d["seats"] // 2 for d in by[m])) for m in MAPS if m in by))
    P("")
    # ------------------------------------------------------------------ M1
    E = ssum(all_, "ez_pass")                                # [variant, kind, band, cols]
    J["ez_pass"] = E.tolist()
    P("## M1 easy items: passes a player-minute and the share taken")
    for v, (dmax, view) in enumerate(vars_):
        P("")
        P("### detour <= {} s, {}".format(dmax, "in his view" if view else "known there (no view needed)"))
        P("")
        P("| kind | band | passes/min | taken | share taken | opened while truly gone |")
        P("|---|---|---|---|---|---|")
        tot = np.zeros(7)
        for k, kn in enumerate(kinds):
            for b in (0, 1):
                r = E[v, k, b]
                if r[0] <= 0:
                    continue
                tot += r
                bn = ("-" if k >= 5 else ("under 100" if b == 0 else "100 or more"))
                P("| {} | {} | {:.3f} | {:.0f} | {:.1%} | {:.1%} |".format(kn, bn, r[0] / pm, r[1], r[1] / r[0], r[6] / r[0]))
        P("| **all** | | {:.3f} | {:.0f} | {:.1%} | {:.1%} |".format(tot[0] / pm, tot[1], tot[1] / max(1, tot[0]), tot[6] / max(1, tot[0])))
    sm = ssum(all_, "sm_pass")
    P("")
    P("### the existing counter sm_pass (truth, within 1 s of his way, open while within 2 s, no view or enemy condition)")
    P("")
    P("| kind | passes/min | share taken |")
    P("|---|---|---|")
    for k in range(5):
        P("| {} | {:.3f} | {:.1%} |".format(SMK[k], sm[k] / pm, sm[5 + k] / max(1, sm[k])))
    P("| **all** | {:.3f} | {:.1%} |".format(sm[:5].sum() / pm, sm[5:].sum() / max(1, sm[:5].sum())))
    pk = ssum(all_, "ez_pick")
    P("")
    P("### every pickup of these kinds in games (pass or not), a player-minute")
    P("")
    P("| kind | pickups/min | points/min | pay/min at the 2.3c table |")
    P("|---|---|---|---|")
    for k, kn in enumerate(kinds):
        P("| {} | {:.3f} | {:.2f} | {:.4f} |".format(kn, pk[k, 0] / pm, pk[k, 1] / pm, pk[k, 2] / pm))
    # per map, the main variant
    P("")
    P("### by map: detour <= 0.5 s, in his view (all kinds)")
    P("")
    P("| map | player-min | passes/min | share taken | health/armor passes/min | share | weapon lacked passes/min | share | ammo (box + held) passes/min | share |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for m in MAPS:
        if m not in by:
            continue
        Em = ssum(by[m], "ez_pass")[0]
        pmm = ssum(by[m], "ez_dmg")[3] * dt / 60.0
        a, h, w_, am_ = Em.sum((0, 1)), Em[:5].sum((0, 1)), Em[5:12].sum((0, 1)), Em[12:].sum((0, 1))
        P("| {} | {:.0f} | {:.3f} | {:.1%} | {:.3f} | {:.1%} | {:.3f} | {:.1%} | {:.3f} | {:.1%} |".format(
            m, pmm, a[0] / pmm, a[1] / max(1, a[0]), h[0] / pmm, h[1] / max(1, h[0]), w_[0] / pmm, w_[1] / max(1, w_[0]), am_[0] / pmm, am_[1] / max(1, am_[0])))
    # ------------------------------------------------------------------ M3
    P("")
    P("## M3 sizing (a player-minute; pay at the 2.3c table, SMALL_W = 1)")
    P("")
    P("Passes of detour <= 0.5 s, in his view / known there: the pay offered by all passes, by the passes taken, by those missed.")
    P("")
    P("| kind | in view: offered | taken | missed | known: offered | taken | missed | points missed/min (in view) |")
    P("|---|---|---|---|---|---|---|---|")
    tv = np.zeros(7)
    tk = np.zeros(7)
    for k, kn in enumerate(kinds):
        rv, rk = E[0, k].sum(0), E[2, k].sum(0)
        if rv[0] <= 0 and rk[0] <= 0:
            continue
        tv += rv
        tk += rk
        P("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.2f} |".format(kn, rv[3] / pm, rv[5] / pm, (rv[3] - rv[5]) / pm, rk[3] / pm,
                                                                            rk[5] / pm, (rk[3] - rk[5]) / pm, (rv[2] - rv[4]) / pm))
    P("| **all** | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.2f} |".format(tv[3] / pm, tv[5] / pm, (tv[3] - tv[5]) / pm, tk[3] / pm,
                                                                           tk[5] / pm, (tk[3] - tk[5]) / pm, (tv[2] - tv[4]) / pm))
    B = ssum(all_, "ez_big")
    fl = dict(MH=0.35, RA=0.30, YA=0.15)
    P("")
    P("The big items he collected (every pickup in games):")
    P("")
    P("| item | pickups/min | points <=100 /min | points >100 /min | pay at the points table (2.2e as it paid) /min | ITEM_FLAT /min | flat + points /min |")
    P("|---|---|---|---|---|---|---|")
    tb = np.zeros(3)
    for j, lab in enumerate(("MH", "RA", "YA")):
        r = B[j]
        ptp = (LO * r[1] + HI * r[2]) / pm
        flp = fl[lab] * r[0] / pm
        tb += (ptp, flp, ptp + flp)
        P("| {} | {:.3f} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} |".format(lab, r[0] / pm, r[1] / pm, r[2] / pm, ptp, flp, ptp + flp))
    P("| **all** | | | | {:.4f} | {:.4f} | {:.4f} |".format(*tb))
    fr = sum(d["frags"] for d in all_)
    de = sum(d["deaths"] for d in all_)
    su = sum(d["suicides"] for d in all_)
    P("")
    P("For scale: frags {:.3f} a player-minute (frag pay +1, death -1: {:.3f} and -{:.3f}; own deaths {:.3f}); damage dealt to the enemy {:.1f} "
      "a player-minute (x 0.005 = {:.4f}), taken from the enemy {:.1f} (x 0.0045 = {:.4f}), taken otherwise (own splash, falls, hazards) {:.1f} "
      "(x 0.005 = {:.4f}); the combat pay's absolute flow {:.4f} a player-minute.".format(
          fr / pm, fr / pm, de / pm, su / pm, D[0] / pm, 0.005 * D[0] / pm, D[1] / pm, 0.0045 * D[1] / pm, D[2] / pm, 0.005 * D[2] / pm,
          (fr + de) / pm + 0.005 * D[0] / pm + 0.0045 * D[1] / pm + 0.005 * D[2] / pm))
    J.update(pm=pm, games=games, frags=fr, deaths=de, dmg=D.tolist(), big=B.tolist(), pick=pk.tolist(), sm_pass=sm.tolist())
    # ------------------------------------------------------------------ M2
    P("")
    P("## M2 stuck: alive, the enemy out of view 2 s, the same target, no new ground (0.25 s of way) for 4 s; until new ground")
    P("")
    P("| map | player-min | stuck on the way s/min | stuck at the target s/min | the 4 s before each spell s/min | spells/min | of stuck: enemy in view | of stuck: no way | no target (alive) | teleports/min |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    J["stuck"] = {}
    for m in MAPS:
        if m not in by:
            continue
        S = ssum(by[m], "st_stuck")
        pmm = S[0] * dt / 60.0
        st_ = (S[2] + S[3] + S[7])
        P("| {} | {:.0f} | {:.2f} | {:.2f} | {:.2f} | {:.3f} | {:.1%} | {:.1%} | {:.1%} | {:.3f} |".format(
            m, pmm, S[2] * dt / pmm, S[3] * dt / pmm, S[5] * dt / pmm, S[4] / pmm, S[6] / max(1, st_), S[7] / max(1, st_), S[9] / max(1, S[1]), S[8] / pmm))
        J["stuck"][m] = S.tolist()
    Sa = ssum(all_, "st_stuck")
    P("| **all** | {:.0f} | {:.2f} | {:.2f} | {:.2f} | {:.3f} | {:.1%} | {:.1%} | {:.1%} | {:.3f} |".format(
        pm, Sa[2] * dt / pm, Sa[3] * dt / pm, Sa[5] * dt / pm, Sa[4] / pm, Sa[6] / max(1, Sa[2] + Sa[3] + Sa[7]), Sa[7] / max(1, Sa[2] + Sa[3] + Sa[7]),
        Sa[9] / max(1, Sa[1]), Sa[8] / pm))
    real = json.load(open(os.path.join(ROOT, "sim", "stuck_starts.json")))
    J["cells"] = {}
    for m in MAPS:
        if m not in by:
            continue
        cells = defaultdict(lambda: None)
        for d in by[m]:
            for k, v in d["st_cells"].items():
                a = np.array(v, np.float64)
                cells[k] = a if cells[k] is None else cells[k] + a
        items = by[m][0]["items"]
        intents = by[m][0]["intents"]
        pmm = ssum(by[m], "st_stuck")[0] * dt / 60.0
        rows = sorted(cells.items(), key=lambda kv: -kv[1][0])
        P("")
        P("### {}: the top 10 cells (128 units) by seconds stuck on the way ({:.0f} player-minutes)".format(m, pmm))
        P("")
        P("| cell centre x y z | on the way s | s per 100 player-min | at target s | mean speed | mean way left s | targets (share of stuck s) | nearest items (units) |")
        P("|---|---|---|---|---|---|---|---|")
        J["cells"][m] = []
        for k, v in rows[:10]:
            c = np.array([int(x) for x in k.split(",")], np.float64) * 128.0 + 64.0
            tot = v[0] + v[1]
            th = v[4:]
            o = np.argsort(-th)[:2]
            tg = ", ".join("{} {:.0%}".format(intents[j], th[j] / max(1e-9, th.sum())) for j in o if th[j] > 0)
            P("| {:.0f} {:.0f} {:.0f} | {:.1f} | {:.1f} | {:.1f} | {:.0f} | {:.2f} | {} | {} |".format(
                c[0], c[1], c[2], v[0], 100.0 * v[0] / pmm, v[1], v[2] / max(1e-9, tot), v[3] / max(1e-9, tot), tg, near_items(items, c)))
            J["cells"][m].append(dict(cell=c.tolist(), way=v[0], at=v[1], speed=v[2] / max(1e-9, tot), left=v[3] / max(1e-9, tot), targets=tg))
        at_rows = sorted(cells.items(), key=lambda kv: -kv[1][1])[:3]
        P("")
        P("At the target (way left under 0.5 s: waiting, holding) the top 3: " + "; ".join(
            "{} ({:.1f} s, {})".format(" ".join("{:.0f}".format(x * 128 + 64) for x in (int(y) for y in k.split(","))), v[1],
                                       intents[int(np.argmax(v[4:]))]) for k, v in at_rows))
        tele = ssum(by[m], "st_tele")
        tin = by[m][0]["tele_in"]
        if len(tin):
            P("")
            P("Teleports a player-minute by entrance: " + "; ".join("{:.0f} {:.0f} {:.0f}: {:.3f}".format(*tin[j], tele[j] / pmm) for j in range(len(tin)))
              + "; none near (a move over 250 units in a frame, no entrance within 200): {:.3f}".format(tele[-1] / pmm))
        for r in real:
            if r["map"] != m:
                continue
            p = np.array(r["start"], np.float64)
            s_ = sum(v[0] + v[1] for k, v in cells.items()
                     if np.linalg.norm(np.array([int(x) for x in k.split(",")], np.float64) * 128.0 + 64.0 - p) < 256.0)
            P("")
            P("Real-game stuck spot \"{}\" ({:.0f} {:.0f} {:.0f}, going for {}): the simulator's stuck seconds within 256 units: {:.1f} ({:.2f} per 100 "
              "player-minutes)".format(r["name"], p[0], p[1], p[2], r["goal"], s_, 100.0 * s_ / pmm))
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(out, "tables.json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
