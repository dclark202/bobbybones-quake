"""Runs a trainer's main() for the proof (W-045 P1), with the lines it executes recorded, in every process it starts.

    python driver.py <job.json>

job.json: {"trainer_dir": folder holding the trainer module, "module": its name, "argv": its arguments, "call_main": main()'s own
arguments, "out": the probe's and the coverage's folder, "coverage": [folders whose .py files are covered], "paths": [folders put
first on sys.path], "paths_last": [folders put last]}. The worker
processes (spawned) import this file again as __mp_main__ and read the same job: their lines are recorded too, written every 10 s
and at exit to <out>/coverage/cov_<pid>.json. The probe (probe.py) writes in the main process only."""
import atexit
import json
import os
import sys
import threading

if __name__ == "__main__":                                  # (the worker processes are given the job's path by the environment:
    os.environ["W045_JOB"] = os.path.abspath(sys.argv[1])   # their sys.argv is the trainer's)
JOB = json.load(open(os.environ["W045_JOB"], encoding="utf-8"))
HERE = os.path.dirname(os.path.abspath(__file__))
for p in [HERE] + list(reversed(JOB.get("paths", []))) + [JOB["trainer_dir"]]:
    sys.path.insert(0, p)
sys.path += JOB.get("paths_last", [])                       # (folders searched after everything else)

_FILES = set()
for d in JOB.get("coverage", []):
    for r, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".py"):
                _FILES.add(os.path.normcase(os.path.abspath(os.path.join(r, f))))
_HIT = {}
_KNOWN = {}
_LOCK = threading.Lock()


def _line(code, line):
    f = _KNOWN.get(code.co_filename)
    if f is None:
        f = os.path.normcase(os.path.abspath(code.co_filename))
        _KNOWN[code.co_filename] = f
    if f in _FILES:
        _HIT.setdefault(f, set()).add(line)
    return sys.monitoring.DISABLE


def _dump():
    cd = os.path.join(JOB["out"], "coverage")
    os.makedirs(cd, exist_ok=True)
    with _LOCK:
        snap = {f: sorted(v) for f, v in list(_HIT.items())}
    tmp = os.path.join(cd, "cov_{}.json.tmp".format(os.getpid()))
    json.dump(dict(pid=os.getpid(), main=(__name__ == "__main__"), hit=snap), open(tmp, "w"))
    os.replace(tmp, os.path.join(cd, "cov_{}.json".format(os.getpid())))


def _every():
    import time
    while True:
        time.sleep(10)
        _dump()


if _FILES:
    sys.monitoring.use_tool_id(4, "w045-coverage")
    sys.monitoring.register_callback(4, sys.monitoring.events.LINE, _line)
    sys.monitoring.set_events(4, sys.monitoring.events.LINE)
    atexit.register(_dump)
    threading.Thread(target=_every, daemon=True).start()


if __name__ == "__main__":
    import importlib
    import probe
    probe.OUT[0] = os.path.join(JOB["out"], "probe")
    sys.argv = [os.path.join(JOB["trainer_dir"], JOB["module"] + ".py")] + list(JOB["argv"])
    T = importlib.import_module(JOB["module"])
    T.main(*JOB.get("call_main", []))
    _dump()
