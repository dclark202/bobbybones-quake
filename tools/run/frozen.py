"""A run trains from its own frozen copy of a commit, so `main` may change while it trains (the owner, 12-21: W-270).

    python tools/run/frozen.py start <run>       a new copy of HEAD in data/run_code/<run>; prints `CODE <folder>`
    python tools/run/frozen.py resume <run>      the copy the run was started from, with the run file as it is in this folder now

tools/train30_start.sh calls both; the trainer, its workers and its checks then import from the copy. A copy holds the commit's tracked files
(git archive), FROZEN (the commit), and two links: data (this repository's data/) and .venv (its Python). It is named by the run's folder under
docs/runs, never by its run folder's name: the reaper stops every process whose command line names that one (tools/run/reaper.py).
start refuses when code or the run's file has changes not committed: they would not be in the copy. A second start of the same run replaces the
copy (the start script refuses first when the run folder holds a save). resume refuses without a copy, and takes only the run's file from here (its
length and stop time are the owner's to change).
tree() is the same for a reference (tools/run/prestart.py): any commit or tag, in any folder. remove() takes one away: only a folder that holds
FROZEN, its links first, so nothing they lead to is touched."""
import io
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MARK = "FROZEN"
LINKS = ("data", ".venv")
CODE = ("game", "teacher", "checks", "settings", "runtime", "tools", "SPEC.md")       # (what a run's processes import or read)


def git(args, root=ROOT, text=True):
    r = subprocess.run(["git", "-C", root] + args, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError("git {} failed: {}".format(args[0], r.stderr.decode(errors="replace").strip()))
    return r.stdout.decode() if text else r.stdout


def tree(commit, dest, root=ROOT):
    """commit's tracked files in dest (which must not exist), marked, with the links -> the commit's full name"""
    full = git(["rev-parse", "--verify", commit + "^{commit}"], root).strip()
    if os.path.lexists(dest):
        raise RuntimeError("{} exists already".format(dest))
    part = dest + ".part"
    remove(part)
    os.makedirs(part)
    with open(os.path.join(part, MARK), "w") as fh:
        fh.write(full + "\n")
    with tarfile.open(fileobj=io.BytesIO(git(["archive", full], root, text=False))) as tf:
        tf.extractall(part, filter="data")
    for name in LINKS:
        if os.path.exists(os.path.join(root, name)):
            os.symlink(os.path.join(root, name), os.path.join(part, name), target_is_directory=True)
    os.rename(part, dest)
    return full


def remove(dest):
    """a copy tree() made taken away; nothing when there is none"""
    if not os.path.lexists(dest):
        return
    if os.path.islink(dest) or not os.path.isfile(os.path.join(dest, MARK)):
        raise RuntimeError("{} is not a frozen copy (no {}): left as it is".format(dest, MARK))
    for name in LINKS:
        p = os.path.join(dest, name)
        if os.path.islink(p):
            os.unlink(p)
        elif os.path.lexists(p):
            raise RuntimeError("{} is not a link: left as it is".format(p))
    shutil.rmtree(dest)                                      # (rmtree follows no link)


def folder(run, root=ROOT):
    return os.path.join(root, "data", "run_code", run)


def run_file(run, root):
    return os.path.join(root, "docs", "runs", run, "run.toml")


def start(run, root=ROOT):
    paths = [p for p in CODE if os.path.exists(os.path.join(root, p))]
    own = os.path.relpath(run_file(run, root), root)
    if os.path.exists(os.path.join(root, own)):
        paths.append(own)
    dirty = git(["status", "--porcelain", "--"] + paths, root).rstrip()
    if dirty:
        raise RuntimeError("changes not committed, and the run trains from a commit:\n" + dirty)
    dest = folder(run, root)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    remove(dest)
    full = tree("HEAD", dest, root)
    return dest, "a frozen copy of {}".format(full[:7])


def resume(run, root=ROOT):
    dest = folder(run, root)
    if not os.path.isfile(os.path.join(dest, MARK)):
        raise RuntimeError("no frozen copy in {}: the run cannot go on with the code it was trained with. Made by hand from its commit "
                           "(its start.log): python -c \"import sys; sys.path.insert(0, 'tools/run'); import frozen; "
                           "frozen.tree('<commit>', frozen.folder('{}'))\"".format(dest, run))
    here, there = run_file(run, root), run_file(run, dest)
    said = "the frozen copy of {}".format(open(os.path.join(dest, MARK)).read().strip()[:7])
    if not os.path.exists(here):                             # (a test's: its run file is named by -RunFile)
        return dest, said
    new = open(here, "rb").read()
    if new != open(there, "rb").read():
        with open(there, "wb") as fh:
            fh.write(new)
        said += ", with the run's file as it is now (it had changed)"
    return dest, said


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2 or a[0] not in ("start", "resume"):
        print(__doc__)
        return 2
    try:
        dest, said = (start if a[0] == "start" else resume)(a[1])
    except RuntimeError as e:
        print("REFUSED: {}".format(e))
        return 1
    print(said)
    print("CODE " + dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
