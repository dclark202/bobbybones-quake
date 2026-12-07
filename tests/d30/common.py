"""Shared by 3.0d's tests (tests/d30/): the paths, the data folder, this process at below-normal priority, a check that prints and
counts its failures, and the flags for a child process (no window, below-normal priority).

The game's data folder: QLBOT2_DATA if set, else `data/game` of the main checkout (a worktree has no data folder of its own); the
engine's library: QLBOT2_QSIM if set, else `data/carry/qsim.dll` of the main checkout (the first repository's library, the one every
proof of the carry ran with). The interpreter is the pinned one (settings/interpreter.toml): the settings loader refuses another."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


def main_checkout():
    """the main checkout's root (the folder that holds the shared .git)"""
    out = subprocess.run(["git", "-C", ROOT, "rev-parse", "--git-common-dir"], capture_output=True, text=True,
                         creationflags=NO_WINDOW if os.name == "nt" else 0).stdout.strip()
    common = out if os.path.isabs(out) else os.path.join(ROOT, out)
    return os.path.dirname(os.path.abspath(common))


def setup():
    """paths, data folder and priority for a test process; returns the main checkout's root"""
    main = main_checkout()
    os.environ.setdefault("QLBOT2_DATA", os.path.join(main, "data", "game"))
    os.environ.setdefault("QLBOT2_QSIM", os.path.join(main, "data", "carry", "qsim.dll"))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True
    for p in (ROOT, os.path.join(ROOT, "game")):
        if p not in sys.path:
            sys.path.insert(0, p)
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL)
    return main


def child_flags():
    return (NO_WINDOW | BELOW_NORMAL) if os.name == "nt" else 0


BAD = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        BAD.append(what)
    return ok


def finish():
    print("{} failure(s)".format(len(BAD)), flush=True)
    sys.exit(1 if BAD else 0)


MAPS = ("aerowalk", "battleforged", "bloodrun", "campgrounds", "cure", "furiousheights", "hektik", "lostworld", "sinister", "toxicity")
