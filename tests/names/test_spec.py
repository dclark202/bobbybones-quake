"""SPEC.md is what the code and the settings give (tools/spec_writer.py --check), and the writer's check fails on a changed SPEC.
Feeds: whether SPEC.md can be read as what plays (CARRY_PLAN.md: a run's start refuses when they disagree)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "spec_writer.py")] + list(args), cwd=ROOT, capture_output=True,
                          text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def test_spec_is_current():
    r = run("--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_spec_names_every_input_output_and_term():
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as G
    import inputs_declared as D
    text = open(os.path.join(ROOT, "SPEC.md"), encoding="utf-8").read()
    for g in D.GROUPS:
        assert "### " + g.name in text
    assert all("`{}`".format(t) in text for t in G.PAY_TERMS)
    assert text.count("\n### ") >= len(D.GROUPS) + len(G.ACTION_DIMS)
