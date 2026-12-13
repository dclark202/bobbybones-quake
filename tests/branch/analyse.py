"""(W-162) The fight-or-leave measurement's numbers from the workers' rows (tests/branch/fight_or_leave.py): per horizon (4 s, 6 s) and
value (pay, trainer, dmg) the signal (F - L's mean over a moment's seed sets, across moments), the noise (F - L's spread across a
moment's seed sets), their ratio, the sign agreement, the splits, the getaway share, the cost.

    python -m tests.branch.analyse <work folder> <out.json> <out tables.md>"""
import glob
import json
import os
import sys

import numpy as np

KINDS = ("pay", "trainer", "dmg")
HS = ("160", "240")


def load(work):
    rows = []
    for p in sorted(glob.glob(os.path.join(work, "w*.jsonl"))):
        for line in open(p):
            line = line.strip()
            if line:
                r = json.loads(line)
                if len(r["runs"]) == 4:
                    rows.append(r)
    return rows


def dmat(rows, h, q):
    return np.array([[run["F"][h][q] - run["L"][h][q] for run in r["runs"]] for r in rows], np.float64)


def stats(d):
    """d [moments, K] -> the numbers"""
    n, K = d.shape
    if n < 2:
        return dict(n=n)
    mb = d.mean(1)
    wv = d.var(1, ddof=1)
    sig_var_raw = float(mb.var(ddof=1))
    noise_var = float(wv.mean())
    sig_var = sig_var_raw - noise_var / K
    pos, neg = (d > 0).sum(1), (d < 0).sum(1)
    return dict(n=n, mean=float(mb.mean()), sd_across=float(np.sqrt(sig_var_raw)), se_mean=float(mb.std(ddof=1) / np.sqrt(n)),
                noise_sd_mean=float(np.sqrt(wv).mean()), noise_sd_rms=float(np.sqrt(noise_var)),
                ratio_raw=sig_var_raw / noise_var if noise_var > 0 else None,
                ratio=sig_var / noise_var if noise_var > 0 else None,
                all4=float(((pos == K) | (neg == K)).mean()), atleast3=float(((pos >= K - 1) | (neg >= K - 1)).mean()),
                all_zero=float((d == 0).all(1).mean()))


def bins(rows, d, key):
    out = {}
    for name, test in key:
        m = np.array([test(r) for r in rows], bool)
        if m.sum():
            mb = d[m].mean(1)
            out[name] = dict(n=int(m.sum()), mean=float(mb.mean()), se=float(mb.std(ddof=1) / np.sqrt(m.sum())) if m.sum() > 1 else None)
    return out


def stack(r, s):
    return r["at"]["hp"][s] + r["at"]["armor"][s]


STACK = [("behind by over 50", lambda r: stack(r, 0) - stack(r, 1) < -50),
         ("behind by 0 to 50", lambda r: -50 <= stack(r, 0) - stack(r, 1) < 0),
         ("level", lambda r: stack(r, 0) == stack(r, 1)),
         ("ahead by 0 to 50", lambda r: 0 < stack(r, 0) - stack(r, 1) <= 50),
         ("ahead by over 50", lambda r: stack(r, 0) - stack(r, 1) > 50)]
DIST = [("under 400", lambda r: r["at"]["dist"] < 400), ("400 to 768", lambda r: 400 <= r["at"]["dist"] <= 768),
        ("over 768", lambda r: r["at"]["dist"] > 768)]
WEAP = [("lightning", lambda r: r["at"]["weapon"][0] == "lg"), ("rail", lambda r: r["at"]["weapon"][0] == "rg"),
        ("rockets", lambda r: r["at"]["weapon"][0] == "rl"), ("other", lambda r: r["at"]["weapon"][0] not in ("lg", "rg", "rl"))]
DRAWN = [("drew the enemy", lambda r: r["drawn"] == r["F"]), ("drew the leave target", lambda r: r["drawn"] == r["L"]),
         ("drew another", lambda r: r["drawn"] not in (r["F"], r["L"]))]


def main():
    work, out_json, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = load(work)
    res = dict(N=len(rows), by_map={}, table={}, splits={}, away={}, drawn={}, cost={})
    for r in rows:
        res["by_map"][r["map"]] = res["by_map"].get(r["map"], 0) + 1
    for h in HS:
        for q in KINDS:
            d = dmat(rows, h, q)
            res["table"]["{} {}".format(h, q)] = stats(d)
            res["splits"]["{} {}".format(h, q)] = dict(stack=bins(rows, d, STACK), dist=bins(rows, d, DIST), weapon=bins(rows, d, WEAP),
                                                       drawn=bins(rows, d, DRAWN))
    aw = [(run["L"]["away"]["dist"], run["L"]["away"]["los"]) for r in rows for run in r["runs"]]
    if aw:
        a = np.array(aw, bool)
        res["away"] = dict(branches=len(aw), dist=float(a[:, 0].mean()), los=float(a[:, 1].mean()), either=float(a.any(1).mean()))
    res["drawn"] = dict(enemy=float(np.mean([r["drawn"] == r["F"] for r in rows])) if rows else None,
                        leave_target=float(np.mean([r["drawn"] == r["L"] for r in rows])) if rows else None,
                        p_enemy_median=float(np.median([r["p_F"] for r in rows])) if rows else None,
                        p_enemy_p90=float(np.percentile([r["p_F"] for r in rows], 90)) if rows else None,
                        p_enemy_max=float(np.max([r["p_F"] for r in rows])) if rows else None,
                        leave_names={nm: int(sum(r["L_name"] == nm for r in rows)) for nm in sorted({r["L_name"] for r in rows})})
    died = dict(F=float(np.mean([run["F"]["240"]["died"] for r in rows for run in r["runs"]])),
                L=float(np.mean([run["L"]["240"]["died"] for r in rows for run in r["runs"]])),
                F_killed=float(np.mean([run["F"]["240"]["killed"] for r in rows for run in r["runs"]])),
                L_killed=float(np.mean([run["L"]["240"]["killed"] for r in rows for run in r["runs"]])))
    res["deaths_in_6s"] = died
    res["held"] = dict(F=float(np.mean([run["F"].get("held", np.nan) for r in rows for run in r["runs"]])),
                       L=float(np.mean([run["L"].get("held", np.nan) for r in rows for run in r["runs"]])))
    secs = np.array([r["secs"] for r in rows])
    res["cost"] = dict(secs_per_moment_mean=float(secs.mean()), secs_per_moment_median=float(np.median(secs)),
                       frames_per_moment=2 * 4 * 241, frames_a_second=float(2 * 4 * 241 / np.median(secs)),
                       added_match_frames_per_match_frame_one_seat=2 * 4 * 240 / 320.0,
                       added_match_frames_per_match_frame_both_seats=2 * 2 * 4 * 240 / 320.0)
    with open(out_json, "w") as fh:
        json.dump(dict(summary=res, rows=rows), fh)
    L = ["N = {} moments x 4 seed sets; by map: {}".format(res["N"], res["by_map"]), ""]
    L.append("| horizon, value | mean F-L | spread across moments (SD of the moment means) | noise: mean SD over a moment's 4 seed sets | "
             "noise RMS SD | signal var / noise var (raw) | (signal var - noise var/4) / noise var | all 4 agree on sign | 3 of 4 agree | all 4 exactly 0 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, s in res["table"].items():
        if s.get("n", 0) < 2:
            continue
        L.append("| {} | {:.3f} (se {:.3f}) | {:.3f} | {:.3f} | {:.3f} | {:.2f} | {:.2f} | {:.0%} | {:.0%} | {:.0%} |".format(
            k, s["mean"], s["se_mean"], s["sd_across"], s["noise_sd_mean"], s["noise_sd_rms"], s["ratio_raw"], s["ratio"], s["all4"],
            s["atleast3"], s["all_zero"]))
    for k, sp in res["splits"].items():
        L.append("")
        L.append("{}: ".format(k) + "; ".join("{}: ".format(g) + ", ".join("{} {:.3f} (n {})".format(b, v["mean"], v["n"]) for b, v in d.items())
                                              for g, d in sp.items()))
    L += ["", "away: {}".format(res["away"]), "drawn: {}".format(res["drawn"]), "deaths in 6 s: {}".format(died), "his game target the forced one, share of the hold's frames: {}".format(res["held"]), "cost: {}".format(res["cost"])]
    open(out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
