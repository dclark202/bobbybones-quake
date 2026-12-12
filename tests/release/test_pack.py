"""(WORKLOG W-136; CLAUDE.md rule 8) tools/release/pack.py --run <run> packs, for 3.0d, exactly what the pack written for 3.0d by name
packed (commit cd8d64f4, the one that made the 3.0d release's two downloads, WORKLOG W-112, W-113). Feeds the decision: may the
release skill (.claude/skills/release-weights/SKILL.md) pack a run by its name, 3.0d's downloads unchanged?

    python -m tests.release.test_pack

Lists only: no zip is written (the downloads are hundreds of MB). The old pack is read from git at cd8d64f4 and its main() run with
its write() replaced by one that keeps the members it is given; the new pack's run_members("3.0d") and game_members() are compared with
them:
  the downloads' file names        bobbybones-game-data.zip and bobbybones-3.0d.zip, the same
  each download's members          the same (file on disk, path inside the zip) pairs in the same order
  the save made a run's start      the old rule (a path inside the zip ending /duel_gru_3_0d/policy.pt, which pack leaves without its
                                   run-update count) picks the same one member as the new one (data/runs/<run's name>/policy.pt)
  the run's own file               run_files("3.0d") reads docs/runs/3.0d/run.toml: duel_gru_3_0d and its control
  a run with no run.toml           refused before anything is written
Needs the main checkout's data/ (data/game, data/runs/duel_gru_3_0d, data/runs/start_30d_from_30c)."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

OLD_COMMIT = "cd8d64f4"
PACK = os.path.join(ROOT, "tools", "release", "pack.py")


def old_members():
    """the old pack's main() with write() keeping what it is given -> [(zip file name, members)]"""
    src = subprocess.run(["git", "show", "{}:tools/release/pack.py".format(OLD_COMMIT)], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", creationflags=C.child_flags(), check=True).stdout
    C.check('as_start=arc.endswith("/duel_gru_3_0d/policy.pt")' in src, "the old pack's rule for the start save is the one this test reads")
    mod = types.ModuleType("pack_old")
    mod.__file__ = PACK                                       # (its ROOT: this repository)
    exec(compile(src, "pack_old.py", "exec"), mod.__dict__)
    got = []
    mod.write = lambda zip_path, members: got.append((os.path.basename(zip_path), list(members)))
    argv = sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["pack.py", "--out", tmp]
        try:
            mod.main()
        finally:
            sys.argv = argv
        C.check(os.listdir(tmp) == [], "the old pack, its write() replaced, wrote nothing")
    return got


def new_pack():
    spec = importlib.util.spec_from_file_location("pack_new", PACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    old = old_members()
    new = new_pack()
    zip_name, run, start = new.run_members("3.0d")
    game = new.game_members()
    C.check([z for z, _ in old] == ["bobbybones-game-data.zip", zip_name] and zip_name == "bobbybones-3.0d.zip",
            "the downloads' names: old {}, new {}".format([z for z, _ in old], ["bobbybones-game-data.zip", zip_name]))
    C.check(old[0][1] == game, "bobbybones-game-data.zip: {} members old, {} new, the same pairs in the same order".format(len(old[0][1]), len(game)))
    C.check(old[1][1] == run, "bobbybones-3.0d.zip: {} members old, {} new, the same pairs in the same order".format(len(old[1][1]), len(run)))
    for src, arc in run:
        print("      {}".format(arc))
    old_start = [arc for _, arc in old[0][1] + old[1][1] if arc.endswith("/duel_gru_3_0d/policy.pt")]
    new_start = [arc for _, arc in game + run if arc == start]
    C.check(old_start == new_start == ["data/runs/duel_gru_3_0d/policy.pt"],
            "the save made a run's start: old {}, new {}".format(old_start, new_start))
    name, control = new.run_files("3.0d")
    C.check(name == "duel_gru_3_0d" and os.path.normcase(control) == os.path.normcase(
        os.path.join(ROOT, "data", "runs", "start_30d_from_30c", "control_30c_end.pt")),
        "docs/runs/3.0d/run.toml: the run's folder {}, the control {}".format(name, os.path.relpath(control, ROOT)))
    try:
        new.run_files("no_such_run")
        C.check(False, "a run with no run.toml refused")
    except SystemExit as e:
        C.check("run.toml" in str(e), "a run with no run.toml refused ({})".format(os.path.basename(str(e))))
    C.finish()


if __name__ == "__main__":
    main()
