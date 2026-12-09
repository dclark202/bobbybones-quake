"""Check (c) of 3.0d's play-test server (WORKLOG W-081; docs/runs/3.0d/server/SERVER.md "The checks"): a real game on the server, Bobby
against the game's own Nightmare bot. Decides whether the server plays (he moves, fights, scores) without errors.

    python server/check_game_30d.py --data data/duellive_v30d_check2 [--session <folder name>] [--container-log <file>]

Reads the session's logs the plugin writes (sessions/<session>/: meta.json, frames.csv, events.jsonl), the plugin's log (duelbot.log), the
brain's (brain_<map>_<aim>.log) and the container's log (docker logs, saved to a file): the game's length, the score by the deaths the
plugin saw, his hits and damage by the drops of health and armor, his share of frames with the enemy in view and firing, his weapons, the
brain's time a frame, and every error line."""
import argparse
import glob
import json
import os
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--session", default=None)
    ap.add_argument("--container-log", default=None)
    a = ap.parse_args()
    sess = sorted(glob.glob(os.path.join(a.data, "sessions", "*")))
    if a.session:
        sess = [s for s in sess if os.path.basename(s) == a.session]
    if not sess:
        sys.exit("no session")
    s = sess[-1]
    meta = json.load(open(os.path.join(s, "meta.json")))
    ev = [json.loads(x) for x in open(os.path.join(s, "events.jsonl")) if x.strip()] if os.path.exists(os.path.join(s, "events.jsonl")) else []
    rows = [x.rstrip("\n").split(",") for x in open(os.path.join(s, "frames.csv"))][1:]
    t = [float(r[0]) for r in rows if r and r[0].replace(".", "", 1).isdigit()]
    mins = (t[-1] - t[0]) / 60.0 if len(t) > 1 else 0.0
    deaths = [e for e in ev if e.get("event") == "death"]
    he = sum(1 for e in deaths if e["who"] == "opp")
    op = sum(1 for e in deaths if e["who"] == "bobby")
    hits = [e for e in ev if e.get("event") == "hit"]
    dealt = sum(e["dmg"] for e in hits if e["victim"] == "opp")
    taken = sum(e["dmg"] for e in hits if e["victim"] == "bobby")
    minute = [e for e in ev if e.get("event") == "minute"]
    W = {}
    for e in minute:
        for k, v in e.get("weapon_share", {}).items():
            W[k] = W.get(k, 0.0) + v / max(1, len(minute))
    vis = sum(e["visible"] for e in minute) / max(1, len(minute))
    fire = sum(e["fire"] for e in minute) / max(1, len(minute))
    bms = [e.get("brain_ms") for e in minute if e.get("brain_ms") is not None]
    print("session {} ({}, against {}): {:.1f} minutes, {} frames recorded".format(os.path.basename(s), meta.get("map"), meta.get("opponent_name"),
                                                                                    mins, len(rows)))
    print("score by the deaths seen: Bobby {} - {} the game's bot; damage by the drops of health and armor: dealt {}, taken {} ({} and {} hits)".format(
        he, op, dealt, taken, sum(1 for e in hits if e["victim"] == "opp"), sum(1 for e in hits if e["victim"] == "bobby")))
    print("a minute on average: the enemy in his view {:.1%} of frames, firing {:.1%}; weapon in hand {}; the brain's time a frame {} ms".format(
        vis, fire, {k: round(v, 2) for k, v in sorted(W.items(), key=lambda x: -x[1])}, [round(x, 1) for x in bms]))
    bad = []
    for f in [os.path.join(a.data, "duelbot.log")] + glob.glob(os.path.join(a.data, "brain_*.log")) + ([a.container_log] if a.container_log else []):
        if not f or not os.path.exists(f):
            continue
        for ln in open(f, errors="replace"):
            if re.search(r"error|traceback|exception", ln, re.I) and "errors 0" not in ln:
                bad.append("{}: {}".format(os.path.basename(f), ln.strip()[:200]))
    print("error lines in the plugin's, the brain's{} logs: {}".format(" and the container's" if a.container_log else "", len(bad)))
    for b in bad[:20]:
        print("   " + b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
