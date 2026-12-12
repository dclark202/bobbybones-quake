"""A run made in a temporary folder for the watch and report tests: docs/runs/9.9t/run.toml and tools.toml, and its run folder
data/runs/duel_test (start.json, metrics.jsonl, trainer.log, checks/, watch/), with a clock and a trainer the tests set."""
import datetime
import json
import os
import tempfile

RUN_TOML = """[run]
name = "duel_test"
start = "x"
updates = 40
until = "2030-01-01 00:00"

[checks]
control = "c.pt"
label = "control_x"

[settings]
runs_dir = "data/runs"
check_every = 20

[[schedule]]
name = "p"
from_value = 0.5
to_value = 0.0
from_update = 20
to_update = 30
"""

TOOLS_TOML = """[readout]
key = ["kl", "d30e.x.{a,b}"]
check = ["summary.seats.{he,opponent}.speed", "summary.seats.{he,opponent}.hit_rates.{lg,rl}"]
check_trend = ["summary.seats.he.speed"]

[monitor]
hourly_minutes = 60
morning = "07:00"
clock = "p 0.5 to update 20, 0 by 30"
expect = "early lows expected"
wrong_if = ["update 20: a plain line with no number"]

[[monitor.alarm]]
at = [20]
path = "summary.win_rate"
op = "<"
value = 0.4
text = "update 20: a check under 40%"

[[monitor.alarm]]
at = "any"
path = "d30e.x.a"
op = ">"
value = 0
text = "any update: a above 0"

[[monitor.alarm]]
at = "any"
path = "summary.seats.he.speed"
op = ">="
value = "summary.seats.opponent.speed"
text = "he as fast as the opponent or faster"
"""

T0 = datetime.datetime(2026, 12, 11, 22, 0, 0).timestamp()      # the tests' clock starts at a local 22:00


class Fake:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="watch_test_")
        d = os.path.join(self.root, "docs", "runs", "9.9t")
        os.makedirs(d)
        with open(os.path.join(d, "run.toml"), "w", encoding="utf-8") as fh:
            fh.write(RUN_TOML)
        with open(os.path.join(d, "tools.toml"), "w", encoding="utf-8") as fh:
            fh.write(TOOLS_TOML)
        self.folder = os.path.join(self.root, "data", "runs", "duel_test")
        os.makedirs(os.path.join(self.folder, "checks"))
        os.makedirs(os.path.join(self.folder, "watch"))
        with open(self.p("start.json"), "w") as fh:
            json.dump({"start": "x", "records": 2}, fh)
        os.utime(self.p("start.json"), (T0 - 600, T0 - 600))
        with open(self.p("metrics.jsonl"), "w") as fh:
            for u in (1, 2):
                fh.write(json.dumps({"update": u, "run_update": u - 1, "minutes": 100.0, "kl": 0.01}) + "\n")   # the start's own
        self.write("trainer.log", "settings: ...\n")
        self.now = T0
        self.trainer = (4242, T0 - 600)      # alive; None: gone
        self.state = os.path.join(self.root, "state.json")

    def p(self, *a):
        return os.path.join(self.folder, *a)

    def write(self, name, text, mode="w"):
        with open(self.p(name), mode, encoding="utf-8", newline="\n") as fh:
            fh.write(text)

    def rec(self, u, at=None, **kw):
        r = {"update": u, "run_update": u - 1, "minutes": 100.0 + 8 * u, "kl": 0.01, "d30e": {"x": {"a": 0.0, "b": 2.0}},
             "d30": {"played_vs_learner_logp": {"mean_err": 1e-6}}}
        for k, v in kw.items():
            r[k] = v
        self.write("metrics.jsonl", json.dumps(r) + "\n", "a")
        t = at if at is not None else self.now
        os.utime(self.p("metrics.jsonl"), (t, t))
        self.write("trainer.log", "update {} done: run-update {}\n".format(u, u - 1), "a")

    def check(self, u, won, lost, speed=(310.0, 300.0)):
        d = self.p("checks", "u{}".format(u))
        os.makedirs(d, exist_ok=True)
        s = {"won": won, "lost": lost, "drawn": 0, "win_rate": won / float(won + lost), "frag_share": 0.45,
             "by_map": {"bloodrun": "7-13 45%"},
             "seats": {"he": {"speed": speed[0], "hit_rates": {"lg": 0.36, "rl": 0.46}},
                       "opponent": {"speed": speed[1], "hit_rates": {"lg": 0.43, "rl": 0.43}}}}
        with open(os.path.join(d, "check.json"), "w") as fh:
            json.dump({"summary": s}, fh)

    def finder(self, run, hint=None):
        return self.trainer

    def clock(self):
        return self.now
