"""tools/run/frozen.py does what its names say, on a small repository made here: a copy holds the commit's files and not what this folder has
since; its links lead here; a start refuses changes not committed and replaces an earlier copy; a resume takes the run's file and nothing else, and
refuses without a copy; remove() leaves what the links lead to, and any folder that is no copy.

    python -m tests.run_tools.test_frozen        (or pytest)"""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools", "run"))
import frozen as F  # noqa: E402


def write(root, path, text):
    p = os.path.join(root, *path.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(text)


def read(*p):
    return open(os.path.join(*p)).read()


@pytest.fixture
def repo(tmp_path):
    r = str(tmp_path / "repo")
    write(r, "game/a.py", "one")
    write(r, "docs/runs/x/run.toml", "updates = 1")
    write(r, ".gitignore", "data/\n.venv/\n")
    write(r, "data/save.pt", "the save")
    write(r, ".venv/bin/python", "p")
    for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one"]):
        subprocess.run(["git", "-C", r] + c, check=True, creationflags=F.NO_WINDOW)
    return r


def test_start_is_the_commit(repo):
    d, _ = F.start("x", repo)
    assert d == os.path.join(repo, "data", "run_code", "x")
    write(repo, "game/a.py", "two")                          # (main goes on)
    assert read(d, "game", "a.py") == "one" and read(d, "data", "save.pt") == "the save" and os.path.exists(os.path.join(d, ".venv", "bin", "python"))
    assert read(d, F.MARK).strip() == F.git(["rev-parse", "HEAD"], repo).strip()


@pytest.mark.parametrize("path", ["game/a.py", "game/new.py", "docs/runs/x/run.toml"])
def test_start_refuses_uncommitted(repo, path):
    write(repo, path, "changed")
    with pytest.raises(RuntimeError, match="not committed"):
        F.start("x", repo)


def test_start_again_replaces(repo):
    d, _ = F.start("x", repo)
    write(d, "game/left.py", "x")
    F.start("x", repo)
    assert not os.path.exists(os.path.join(d, "game", "left.py")) and read(repo, "data", "save.pt") == "the save"


def test_resume(repo):
    with pytest.raises(RuntimeError, match="no frozen copy"):
        F.resume("x", repo)
    d, _ = F.start("x", repo)
    write(repo, "game/a.py", "two")
    write(repo, "docs/runs/x/run.toml", "updates = 2")
    assert F.resume("x", repo)[0] == d
    assert read(d, "game", "a.py") == "one" and read(d, "docs", "runs", "x", "run.toml") == "updates = 2"


def test_remove(repo):
    d, _ = F.start("x", repo)
    F.remove(d)
    assert not os.path.exists(d) and read(repo, "data", "save.pt") == "the save" and os.path.exists(os.path.join(repo, ".venv", "bin", "python"))
    with pytest.raises(RuntimeError, match="not a frozen copy"):
        F.remove(os.path.join(repo, "game"))
    F.remove(d)                                              # (nothing there: nothing done)


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", os.path.abspath(__file__)]))
