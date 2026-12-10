"""The play-test server's two helpers on the PC, kept alive with the server and ended with it (WORKLOG W-081; the owner 12-07: helpers end
with what they serve). Started hidden by server/start.sh with the pinned interpreter's pythonw:

    pythonw server/helpers.py --container qlduel --data <data root>/duellive_duel_gru_3_0d --mind-port 8765 --games-port 8766

It starts, with no window, the first repository's mind view (tools/mind_view.py: reads the data folder's mind.jsonl) and games site
(tools/local_games.py: builds into local_site_<run> beside the server's data folder, never into the first repository), as 3.0c's server had them,
and looks at the container every minute: when it has not been running for ten minutes (stopped, or gone), it stops the two and ends.
Its log: helpers.log in the data folder."""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIRST = os.path.join(os.path.dirname(ROOT), "BobbyBones")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def running(name):
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True, timeout=60,
                           creationflags=NO_WINDOW)
        return r.returncode == 0 and r.stdout.strip() == "true"
    except Exception:                                        # noqa: BLE001 - docker busy: counted as running
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mind-port", type=int, default=8765)
    ap.add_argument("--games-port", type=int, default=8766)
    ap.add_argument("--grace", type=float, default=10.0, help="minutes the container may be down before the helpers end")
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    out = os.path.join(os.path.dirname(data), "local_site_" + os.path.basename(data).replace("duellive_", ""))
    logf = open(os.path.join(data, "helpers.log"), "a")

    def log(msg):
        logf.write("{} {}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), msg))
        logf.flush()
    py = sys.executable                                       # (pythonw: none of the children opens a window)
    kids = []
    for args, name in (([os.path.join(FIRST, "tools", "mind_view.py"), "--data", data, "--port", str(a.mind_port)], "mind_view"),
                       ([os.path.join(FIRST, "tools", "local_games.py"), "--data", data, "--out", out, "--port", str(a.games_port),
                         "--watch", "60"], "local_games")):
        o = open(os.path.join(data, name + ".log"), "a")
        e = open(os.path.join(data, name + ".err"), "a")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")  # (nothing written into the first repository: no bytecode beside its tools)
        kids.append((name, subprocess.Popen([py] + args, stdout=o, stderr=e, cwd=FIRST, creationflags=NO_WINDOW, env=env)))
        log("started {} (pid {}): {}".format(name, kids[-1][1].pid, " ".join(args)))
    down = None
    while True:
        time.sleep(60)
        if running(a.container):
            down = None
        else:
            down = down or time.time()
            if time.time() - down >= a.grace * 60:
                log("the container {} has not run for {:.0f} minutes: the helpers stop".format(a.container, a.grace))
                break
        if all(p.poll() is not None for _, p in kids):
            log("both helpers ended by themselves")
            break
    for name, p in kids:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:                                # noqa: BLE001
                p.kill()
        log("{} ended (code {})".format(name, p.returncode))


if __name__ == "__main__":
    main()
