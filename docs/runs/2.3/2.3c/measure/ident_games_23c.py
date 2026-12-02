"""2.3c: the counters on = off in real games of 2.2e's end against itself (tools/duel_eval.py, the measurement's own settings from
<settings.json> of run_m23c.py): the same games with EASY_LOG=1 STUCK_LOG=1 and with both 0; every number duel_eval writes must match.
    C:\\Users\\<you>\\anaconda3\\python.exe docs/runs/2.3/2.3c/measure/ident_games_23c.py <settings.json> <out folder> [map] [minutes]"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def main():
    st, out = sys.argv[1], sys.argv[2]
    mp = sys.argv[3] if len(sys.argv) > 3 else "hektik"
    mins = sys.argv[4] if len(sys.argv) > 4 else "2"
    S = json.load(open(st))
    os.makedirs(out, exist_ok=True)
    res = []
    for on in ("1", "0"):
        sets = dict(S["sets"], EASY_LOG=on, STUCK_LOG=on)
        js = os.path.join(out, "games_{}_{}.json".format(mp, "on" if on == "1" else "off"))
        cmd = [sys.executable, os.path.join(ROOT, "tools", "duel_eval.py"), "--run", "duel_gru_2_2e", "--policy", S["policy"], "--opp", "policy:" + S["policy"],
               "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", "4", "--minutes", mins, "--procs", "2", "--swap",
               "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100", "--opp-acquire-ms", "175", "--round", "600",
               "--opp-round", "600", "--seed", "777", "--hold", "8.0", "--opp-hold", "8.0", "--contact", "1.0", "--opp-contact", "1.0", "--wown", "1",
               "--opp-wown", "1"]
        for k_, v_ in sets.items():
            cmd += ["--set", "{}={}".format(k_, v_)]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
        r_ = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, creationflags=NOWIN)
        open(js + ".log", "w").write(r_.stdout + r_.stderr)
        assert r_.returncode == 0, (r_.stdout + r_.stderr)[-2000:]
        res.append(json.load(open(js)))

    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k not in ("json", "args", "elapsed", "seconds", "time", "set")}
        if isinstance(d, list):
            return [strip(x) for x in d]
        return d

    a, b = strip(res[0]), strip(res[1])
    same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    if not same:
        ka = json.dumps(a, sort_keys=True, indent=0).splitlines()
        kb = json.dumps(b, sort_keys=True, indent=0).splitlines()
        diff = [(x, y) for x, y in zip(ka, kb) if x != y][:20]
        print("DIFFERENT (first lines):", diff)
    else:
        print("IDENTICAL: {} {} min x 4 games, every number of duel_eval's json (on = off)".format(mp, mins))
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
