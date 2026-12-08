"""3.0c's play-test server (WORKLOG W-053), rule 10: the file the server plays by default (policy_default.npz, what !aim "default" and the
server's start load) carries 3.0c's per-player settings at the values that played at the end of its run. Decision it feeds: whether the
server may be handed to the owner as "3.0c as it trained".

Expected, name by name, for every simulator setting the save carries: the value in force at the end of 3.0c's run, that is the first
repository's docs/runs/3.0/3.0c/PLAYED.md "Played at the end" column where it names the setting, else the run's command (train.cmd with the
files it calls, read by tools/run/check_settings.py's read_cmd). Also: reaction and notice times against the command's --react-ms and
--acquire-ms, the opening of the 61/35 mouse steps (TURN_MID_G, played 1.0 at the end) and the dead tokens' gate (DEAD_TOK_FADE 1.0: -30
on the emerge and prefire rows), and that the default file is the exported one with only AIM_NAME added. Prints every difference.

    python served_settings_30c.py <data folder of the server>      (first repository: data/duellive_v30c)
"""
import json
import os
import re
import sys

import numpy as np

BB = r"C:\Users\dacla\Documents\gh\BobbyBones"
sys.path.insert(0, os.path.join(BB, "tools", "run"))
import check_settings as CS  # noqa: E402


def played_end():
    """PLAYED.md's first table: name -> the value played at the end"""
    out = {}
    for line in open(os.path.join(BB, "docs", "runs", "3.0", "3.0c", "PLAYED.md"), encoding="utf-8"):
        m = re.match(r"^\| `([A-Z0-9_]+)` \| ([^|]+) \| ([^|]+) \| (\d+) \|", line)
        if m:
            out[m.group(1)] = m.group(3).strip()
    return out


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return str(a).strip() == str(b).strip()


def main():
    D = sys.argv[1]
    env, args = CS.read_cmd(os.path.join(BB, "docs", "runs", "3.0", "3.0c", "train.cmd"))
    env = {k: CS.norm(v) for k, v in env.items()}
    end = played_end()
    P = np.load(os.path.join(D, "policy_default.npz"))
    T = np.load(os.path.join(D, "policy_trained.npz"))
    ev, evt = json.loads(str(P["env_vars"])), json.loads(str(T["env_vars"]))
    bad = 0
    print("PLAYED.md's end values read: {} names ({})".format(len(end), ", ".join(sorted(end))))
    rows = []
    for k in sorted(ev):
        if k == "AIM_NAME":
            continue
        if k in end:
            want, src = end[k], "PLAYED.md end"
        elif k in env:
            want, src = env[k], "command"
        else:
            want, src = None, "not set by the command (the simulator's default when trained: carried as saved)"
        ok = want is None or same(ev[k], want)
        bad += not ok
        rows.append((k, ev[k], want, src, ok))
    for k, v, w, s, ok in rows:
        if not ok or s == "PLAYED.md end":
            print("{:5s} {:16s} served {!r:14} expected {!r:14} ({})".format("ok" if ok else "DIFF", k, v, w, s))
    unset_ = [k for k, v, w, s, ok in rows if w is None]
    print("names the command does not set, served as saved: {} ({})".format(len(unset_), ", ".join(unset_)))
    print("names served: {}, compared with the command or PLAYED.md: {}, differing: {}".format(len(rows), len(rows) - len(unset_), bad))
    for nm, key in (("react_ms", "--react-ms"), ("acquire_ms", "--acquire-ms")):
        ok = same(float(P[nm]), args.get(key))
        bad += not ok
        print("{:5s} {} served {} command {}".format("ok" if ok else "DIFF", nm, float(P[nm]), args.get(key)))
    g = float(P["turn_mid30_g"]) if "turn_mid30_g" in P else None
    ok = g is not None and same(g, end.get("TURN_MID_G", "1.0"))
    bad += not ok
    print("{:5s} TURN_MID_G (turn_mid30_g in the file) {} expected {}".format("ok" if ok else "DIFF", g, end.get("TURN_MID_G")))
    att = json.loads(str(P["attn"]))
    gate = np.asarray(P["attn.gate"], np.float32)
    rows_d, r_ = [], 0
    for k_ in att["kinds"]:
        if k_["name"] in ("emerge", "prefire"):
            rows_d += list(range(r_, r_ + len(k_["idx"])))
        r_ += len(k_["idx"])
    want_g = -30.0 * float(end.get("DEAD_TOK_FADE", 0.0))
    ok = len(rows_d) > 0 and bool(np.all(gate[rows_d] == want_g)) and bool(np.all(np.delete(gate, rows_d) == 0.0))
    bad += not ok
    print("{:5s} DEAD_TOK_FADE: the gate on the {} emerge/prefire rows {} (expected {}), every other row 0: {}".format(
        "ok" if ok else "DIFF", len(rows_d), sorted(set(gate[rows_d].tolist())), want_g, bool(np.all(np.delete(gate, rows_d) == 0.0))))
    ok = {k: v for k, v in ev.items() if k != "AIM_NAME"} == evt and ev.get("AIM_NAME") == "default"
    bad += not ok
    print("{:5s} policy_default.npz = the export (policy_trained.npz) with AIM_NAME default only".format("ok" if ok else "DIFF"))
    I = json.loads(str(P["inputs"]))
    print("the network's list {} ({} inputs of the simulator's {}), version {}, run {}, legs {}".format(
        I["list"], I["n"], I["full"], str(P["version"]), str(P["run"]), str(P["legs_run"]) if "legs_run" in P else None))
    print("SERVED SETTINGS: " + ("AS PLAYED AT 3.0c's END" if bad == 0 else "{} DIFFERENCES".format(bad)))


if __name__ == "__main__":
    main()
