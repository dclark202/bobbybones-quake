"""The first repository's own check (tools/duel_eval.py at 3.0c's code, extracted at data/carry/ref_src), run as 3.0c's watcher ran it
(tools/run/watch.py games(): --minutes 10 --procs 2 --swap, the delays 100 / 175 ms both sides, --round 600 --opp-round 600, the check's
environment as its json's "set" block, each side's hold, contact and weapon choice), for the carry's proofs; it writes only under --out.

    python -m tools.carry_proofs.checks.ref_check --ref <ref_src> --set-json <a check's json> --he <save> --opp <save> --out <folder>
                                     [--maps a,b] [--games 20] [--minutes 10] [--seed 100] [--procs 8]
"""
import argparse
import json
import os
import subprocess
import sys
import time

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--set-json", required=True)
    ap.add_argument("--he", required=True)
    ap.add_argument("--opp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.set_json) as fh:
        s = json.load(fh)
    s = s.get("set", s)
    seat = {k: s[k] for k in s if k.startswith("SEAT_")}
    sets = ["{}={}".format(k, v) for k, v in s.items() if not k.startswith("SEAT_")]
    hold = ["--hold", seat["SEAT_HOLD_HE"], "--contact", seat["SEAT_CONTACT_HE"], "--wown", seat["SEAT_WOWN_HE"],
            "--opp-hold", seat["SEAT_HOLD_OPP"], "--opp-contact", seat["SEAT_CONTACT_OPP"], "--opp-wown", seat["SEAT_WOWN_OPP"]]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1")
    for k in [k for k in env if k.startswith("QLBOT2_")]:
        env.pop(k)
    env.update({k: str(v) for k, v in s.items() if not k.startswith("SEAT_")})   # (the check's command set these before duel_eval ran)
    pend = list(a.maps.split(","))
    live = []
    per = max(1, a.procs // 2)
    while pend or live:
        while pend and len(live) < per:
            mp = pend.pop(0)
            js = os.path.join(a.out, "chk_{}.json".format(mp))
            cmd = [sys.executable, "tools/duel_eval.py", "--run", "duel_gru_3_0c", "--policy", a.he, "--opp", "policy:" + a.opp, "--map", mp,
                   "--games", str(a.games), "--minutes", str(a.minutes), "--procs", "2", "--swap", "--seed", str(a.seed), "--json", js,
                   "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100", "--opp-acquire-ms", "175", "--round", "600", "--opp-round", "600"]
            cmd += [x for s_ in sets for x in ("--set", s_)] + hold
            with open(js + ".log", "w") as log_fh:
                p = subprocess.Popen(cmd, cwd=a.ref, env=env, creationflags=NO_WINDOW | BELOW_NORMAL, stdout=log_fh,
                                     stderr=subprocess.STDOUT)
            live.append((mp, p))
        time.sleep(2.0)
        for mp, p in list(live):
            if p.poll() is not None:
                live.remove((mp, p))
                print(mp, "exit", p.returncode, flush=True)


if __name__ == "__main__":
    main()
