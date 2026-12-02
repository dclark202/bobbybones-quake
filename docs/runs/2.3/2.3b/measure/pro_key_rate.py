"""2.3b, change 11: the pros' movement-key changes a second, in sliding 1-second windows (measurement only; system Python).

    python docs/runs/2.3/2.3b/measure/pro_key_rate.py [--per-map 30] [--seed 1] [--out docs/runs/2.3/2.3b/key_rate_23b.json]

The data: the raw pro demos (<demo root>/demos/<map>/, data/demo_root.txt), the ten training maps, a fixed random sample per map,
parsed with tools/demodump into a scratch folder (nothing kept). One row a server snapshot (25 ms) of the followed player.

The keys, as the game records them (a demo holds no key presses):
  forward, back, left, right   from the player state's movementDir (eight directions). "No key" is not recorded: the game keeps
                               the last direction when no key is down (2 -> 1, 6 -> 7 aside). So releases to "no keys" and presses
                               out of it are not seen; only changes between directions are. A LOWER BOUND on these four.
  jump                         pm_flags PMF_JUMP_HELD (2): set when a jump is made, cleared when the key is let go. A press that
                               makes no jump (in the air) is not seen. A LOWER BOUND.
  crouch                       pm_flags PMF_DUCKED (1).
  Each press and each release of one of the six keys is one change: the counting of the simulator's KEY_RATE budget
  (sim/duel_env.py limit_keys: a press and a release are one action each; forward to back passes through "no key", two actions).
  Changes faster than one snapshot (25 ms) are not seen either.

A window: 40 transitions (1 s) inside one stretch: the same followed client, alive (health > 0, pm_type normal, or pm_type 2 with
PMF_FOLLOW: how the dm_91 demos send a followed player), every step 25 ms.
"over 400": every snapshot of the window over 400 units a second over the ground (strafe jumping). Also reported: the window's mean
speed over 400 (looser), and all windows. Percentiles over every window position (sliding by one snapshot) pooled over players;
also the median over players of each player's own 95th percentile (players with at least 100 over-400 windows).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import demo_reader as R  # noqa: E402

EXE = os.path.join(ROOT, "tools", "demodump", "demodump.exe")
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
MDIR = {0: (1, 0), 1: (1, -1), 2: (0, -1), 3: (-1, -1), 4: (-1, 0), 5: (-1, 1), 6: (0, 1), 7: (1, 1)}
W = 40                      # 1 s of 25 ms snapshots
KEYS = ("forward", "back", "left", "right", "jump", "crouch")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def demo_root():
    return open(os.path.join(ROOT, "data", "demo_root.txt")).read().strip()


def clean(name):
    return re.sub(r"\^.", "", name).strip().lower()


def names(meta):
    out = {}
    for g in meta.get("gamestates", []):
        for k, v in g["cs"].items():
            if k.startswith("player"):
                p = v.split("\\")
                d = dict(zip(p[0::2], p[1::2]))
                if "n" in d:
                    out.setdefault(int(k[6:]), clean(d["n"]))
    return out


def one(f, tmp):
    b, js, ev = (os.path.join(tmp, x) for x in ("d.bin", "d.json", "d.events.json"))
    subprocess.run([EXE, f, b, js, ev], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300, creationflags=NOWIN)
    d = R.load(b)
    ps = d["ps"]
    P = R.PS
    n = len(ps)
    if n < 100:
        return None
    t = d["time"]
    cl = d["clientNum"]
    # alive and playing: pm_type normal (0), or (dm_91, a followed player) pm_type 2 with PMF_FOLLOW (4096); 3 dead, 5 intermission out
    alive = (ps[:, P["stats"]] > 0) & ((d["pm_type"] == 0) | ((d["pm_type"] == 2) & ((d["pm_flags"] & 4096) != 0)))
    md = ps[:, P["movementDir"]].astype(np.int64) & 7
    fs = np.array([MDIR[int(x)] for x in md], np.int64)
    pf = d["pm_flags"]
    st = np.stack([fs[:, 0] > 0, fs[:, 0] < 0, fs[:, 1] < 0, fs[:, 1] > 0, (pf & 2) != 0, (pf & 1) != 0], 1)
    vel = d["velocity"]
    sp = np.hypot(vel[:, 0], vel[:, 1])
    ground = d["groundEntityNum"] != R.ENTITYNUM_NONE
    # transition k: from snapshot k-1 to k, valid if both alive, same client, 25 ms apart
    ok = np.zeros(n, bool)
    ok[1:] = alive[1:] & alive[:-1] & (cl[1:] == cl[:-1]) & (np.diff(t) == 25)
    ch = np.zeros((n, 6), np.int64)
    ch[1:] = (st[1:] != st[:-1])
    ch[~ok] = 0
    off = np.zeros(n, bool)                                  # a take-off: on the ground, then in the air rising at a jump's speed
    off[1:] = ground[:-1] & ~ground[1:] & (vel[1:, 2] > 150)
    off[1:] |= ~ground[:-1] & (vel[:-1, 2] < -50) & ~ground[1:] & (vel[1:, 2] > 150)   # a hop right on landing (in the air both snapshots)
    off &= ok
    jpress = np.zeros(n, bool)
    jpress[1:] = st[1:, 4] & ~st[:-1, 4]
    jpress &= ok
    # sliding windows of W transitions, all valid
    okc = np.concatenate([[0], np.cumsum(ok)])
    full = (okc[W:] - okc[:-W]) == W                        # window of transitions [i, i+W)
    if not full.any():
        return None
    chc = np.concatenate([np.zeros((1, 6), np.int64), np.cumsum(ch, 0)])
    perkey = chc[W:] - chc[:-W]                             # [n-W+1, 6]
    tot = perkey.sum(1)
    # speed over the window's snapshots: transitions i..i+W-1 end at snapshots i..i+W-1; include start snapshot i-1
    spmin = np.array([sp[max(0, i - 1):i + W].min() for i in range(n - W + 1)]) if n - W + 1 > 0 else np.zeros(0)
    spc = np.concatenate([[0.0], np.cumsum(sp)])
    spmean = (spc[W:] - spc[:-W]) / W
    offc = np.concatenate([[0], np.cumsum(off)])
    offs = offc[W:] - offc[:-W]
    jpc = np.concatenate([[0], np.cumsum(jpress)])
    jps = jpc[W:] - jpc[:-W]
    nm = names(d["meta"])
    whoname = [nm.get(int(c), "?") for c in cl[:n - W + 1]]
    m = full
    return dict(tot=tot[m], perkey=perkey[m], spmin=spmin[m], spmean=spmean[m], offs=offs[m], jps=jps[m],
                who=[whoname[i] for i in np.nonzero(m)[0]],
                takeoffs=int(off.sum()), takeoffs_with_press=int((off & (jpress | np.roll(jpress, 1) | np.roll(jpress, -1))).sum()),
                frames=int(ok.sum()))


def pct(x):
    x = np.asarray(x, np.float64)
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.percentile(x, 90)), p95=float(np.percentile(x, 95)),
                p99=float(np.percentile(x, 99)), max=float(x.max()), mean=round(float(x.mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-map", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "runs", "2.3", "2.3b", "key_rate_23b.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tmp = tempfile.mkdtemp(prefix="keyrate_", dir=os.environ.get("KR_TMP") or None)
    rows, used, takeoffs, tw = [], 0, 0, 0
    frames = 0
    for mp in MAPS:
        fl = sorted(glob.glob(os.path.join(demo_root(), "demos", mp, "*.dm_*")))
        pick = [fl[i] for i in rng.permutation(len(fl))[:a.per_map]]
        for f in pick:
            try:
                r = one(f, tmp)
            except Exception as e:  # noqa: BLE001
                print("skip", os.path.basename(f)[:40], type(e).__name__, flush=True)
                continue
            if r is None:
                continue
            r["map"] = mp
            rows.append(r)
            used += 1
            takeoffs += r["takeoffs"]
            tw += r["takeoffs_with_press"]
            frames += r["frames"]
        print(mp, used, flush=True)
    tot = np.concatenate([r["tot"] for r in rows])
    pk = np.concatenate([r["perkey"] for r in rows])
    spmin = np.concatenate([r["spmin"] for r in rows])
    spmean = np.concatenate([r["spmean"] for r in rows])
    offs = np.concatenate([r["offs"] for r in rows])
    jps = np.concatenate([r["jps"] for r in rows])
    who = np.array(sum([r["who"] for r in rows], []))
    s400 = spmin > 400
    m400 = spmean > 400
    mov = spmean > 200
    per_player = []
    for p in np.unique(who[s400]):
        x = tot[s400 & (who == p)]
        if len(x) >= 100:
            per_player.append(float(np.percentile(x, 95)))
    sel = {"over_400_every_snapshot": s400, "over_400_window_mean": m400, "moving_window_mean_over_200": mov,
           "all_alive": np.ones(len(tot), bool)}
    out = dict(
        made="2026-11-24, docs/runs/2.3/2.3b/measure/pro_key_rate.py --per-map {} --seed {}".format(a.per_map, a.seed),
        source="raw pro demos, <demo root>/demos/<map>, ten training maps, {} demos per map drawn at random (seed {})".format(a.per_map, a.seed),
        demos=used, alive_seconds=round(frames * 0.025, 1),
        players=int(len(np.unique(who))), players_with_over_400_windows=int(len(np.unique(who[s400]))),
        counting="a press and a release of forward, back, left, right, jump, crouch are one change each (sim KEY_RATE's counting); "
                 "forward/back/left/right from movementDir (releases to no keys unseen), jump from PMF_JUMP_HELD, crouch from PMF_DUCKED; "
                 "25 ms snapshots: a LOWER BOUND on the true key changes",
        windows={k: dict(changes_per_s=pct(tot[m]), players=int(len(np.unique(who[m]))),
                         independent_seconds=round(float(m.sum()) / W, 1),
                         per_key_mean={KEYS[j]: round(float(pk[m, j].mean()), 3) for j in range(6)},
                         takeoffs_per_s_mean=round(float(offs[m].mean()), 3),
                         jump_presses_seen_per_s_mean=round(float(jps[m].mean()), 3)) for k, m in sel.items()},
        over_400_per_player_p95=dict(players=len(per_player), median=float(np.median(per_player)) if per_player else None,
                                     max=float(np.max(per_player)) if per_player else None),
        takeoffs_total=takeoffs, takeoffs_with_a_jump_press_seen_within_one_snapshot=tw,
    )
    p95 = out["windows"]["over_400_every_snapshot"]["changes_per_s"]["p95"]
    out["KEY_RATE"] = int(max(8, int(np.ceil(p95))))
    out["KEY_RATE_rule"] = "the 95th percentile of the over-400 windows (every snapshot over 400 u/s) rounded up, never under 8"
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
