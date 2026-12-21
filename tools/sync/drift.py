"""What in the repository no longer agrees with itself (the skill `sync`; WORKLOG.csv W-255). It reads; it changes nothing.

    python tools/sync/drift.py               every check; exit 1 when a fault is found
    python tools/sync/drift.py --card <run>  only that run's card: its settings table against the run's files

FAULT: wrong now, to be put right before a run starts. LOOK: a person or a session has to judge it. What it reads: tools/sync/pages.toml.
Standard library only, a few seconds, no game code imported: safe beside a training run."""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLUMNS = ["id", "date", "kind", "title", "question", "what was done", "result", "produced", "decided / next", "status"]
TOP = "docs|game|teacher|tools|settings|tests|server|runtime|checks|private|\\.claude"
PATH = re.compile(r"`((?:" + TOP + r")/[\w./\-]+\.(?:md|py|toml|sh|ps1|json|csv))(?::[\d, \-]+)?`")
ROOTPAGE = re.compile(r"`([A-Z][A-Z0-9_]+\.(?:md|csv))`")
SETTING = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=", re.M)


class Report:
    def __init__(self):
        self.faults, self.looks = [], []

    def fault(self, where, what):
        self.faults.append((where, what))

    def look(self, where, what):
        self.looks.append((where, what))


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def expand(root, patterns):
    out = []
    for p in patterns:
        full = os.path.expanduser(p) if p.startswith("~") else os.path.join(root, p)
        out += sorted(glob.glob(full))
    return out


def live_pages(root, cfg):
    kept = set(expand(root, cfg["pages"].get("history", [])))
    return [p for p in expand(root, cfg["pages"]["live"] + cfg["pages"].get("live_private", [])) if p not in kept]


def short(root, path):
    rel = os.path.relpath(path, root)
    return path.replace(os.path.expanduser("~"), "~") if rel.startswith("..") else rel


def rows_of_table(text):
    """the cells of each row of the first table in the text, without its head and rule"""
    out, seen = [], 0
    for ln in text.splitlines():
        if ln.startswith("|"):
            seen += 1
            if seen > 2:
                out.append([c.strip() for c in re.split(r"(?<!\\)\|", ln)[1:-1]])
        elif seen:
            break
    return out


def section(text, title):
    m = re.search(r"^" + re.escape(title) + r"[^\n]*\n", text, re.M)
    if not m:
        return None
    level = title.split(" ")[0]
    end = re.search(r"^#{1," + str(len(level)) + r"} ", text[m.end():], re.M)
    return text[m.end():m.end() + end.start()] if end else text[m.end():]


# ---- the pages
def missing_files(root, pages, rep, private_root=None):
    """a live page names a file that is not there (private/ is in no git: it is looked for in the server's worktree as well)"""
    for p in pages:
        text = read(p)
        for m in sorted(set(PATH.findall(text))):
            kept = private_root and m.startswith("private/") and os.path.exists(os.path.join(os.path.expanduser(private_root), m))
            if not kept and not os.path.exists(os.path.join(root, m)):
                rep.fault(short(root, p), "names `{}`, which does not exist".format(m))
        for m in sorted(set(ROOTPAGE.findall(text))):
            here = (os.path.join(root, m), os.path.join(os.path.dirname(p), m), os.path.join(root, "docs", "design", m), os.path.join(root, "docs", "research", m))
            if m not in ("CARD.md", "RESULT.md", "START.md", "SERVER.md", "SKILL.md", "MONITOR.md", "BUILD.md", "PUBLIC_CHECKS.md", "DETAILS.md", "EVIDENCE.md",
                         "REVIEW.md") and "GEMINI_" not in m and not any(map(os.path.exists, here)):
                rep.look(short(root, p), "names `{}`, not found at the root, beside the page, or in docs/design and docs/research".format(m))


def old_names(root, pages, renamed, rep):
    """a live page still uses a name that was changed (outside quoted words and code; a line that says "was" or "called" explains it)"""
    for p in pages:
        for i, ln in enumerate(read(p).splitlines(), 1):
            bare = re.sub(r"`[^`]*`|\"[^\"]*\"", "", ln)
            for r in renamed:
                if re.search(r["old"], bare) and not re.search(r"\b(was|were|called|old name|is now|until 20)\b", bare):
                    rep.fault("{}:{}".format(short(root, p), i), "uses an old name; now {}".format(r["new"]))


def too_long(root, limits, rep):
    for name, most in limits.items():
        path = os.path.join(root, name)
        if os.path.exists(path):
            n = len(read(path).split())
            if n > most:
                rep.look(name, "{} words; {} is the most: cut it back to what is current".format(n, most))


# ---- the skills
def changed_at(path):
    """when the file last changed: its last commit, or its time on disk when it holds uncommitted changes or is in no repository"""
    folder = path if os.path.isdir(path) else os.path.dirname(path)

    def git(*a):
        return subprocess.run(["git", "-C", folder, *a], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    stamp = git("log", "-1", "--format=%ct", "--", path)
    if stamp and not git("status", "--porcelain", "--", path):
        return dt.datetime.fromtimestamp(int(stamp))
    return dt.datetime.fromtimestamp(os.path.getmtime(path))


def stale_skills(root, pages, rep, changed=changed_at):
    """a skill is older than a file it describes: its last lines `Describes: a, b` and `Checked: YYYY-MM-DD HH:MM`"""
    for p in pages:
        if os.path.basename(p) != "SKILL.md":
            continue
        text, where = read(p), short(root, p)
        d, c = re.search(r"^Describes: (.+)$", text, re.M), re.search(r"^Checked: (\d{4}-\d\d-\d\d \d\d:\d\d)", text, re.M)
        if not d or not c:
            rep.fault(where, "has no `Describes:` and `Checked:` lines")
            continue
        when = dt.datetime.strptime(c.group(1), "%Y-%m-%d %H:%M") + dt.timedelta(minutes=1)
        for f in (s.strip().strip("`") for s in d.group(1).split(",")):
            full = os.path.expanduser(f) if f.startswith("~") else os.path.join(root, f)
            if not os.path.exists(full):
                rep.fault(where, "describes {}, which does not exist".format(f))
            elif changed(full) > when:
                rep.fault(where, "{} changed after the skill was last checked ({})".format(f, c.group(1)))


def skills_listed(root, rep):
    page = os.path.join(root, "docs", "guide", "SKILLS.md")
    have = {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(root, ".claude", "skills", "*", "SKILL.md"))}
    named = set(re.findall(r"^\| `([a-z0-9\-]+)`", read(page), re.M)) if os.path.exists(page) else set()
    for s in sorted(have - named):
        rep.fault("docs/guide/SKILLS.md", "does not list the skill {}".format(s))
    for s in sorted(named - have):
        rep.fault("docs/guide/SKILLS.md", "lists {}, which is not a skill here".format(s))


# ---- the runs
def trainers():
    """the runs training on this machine, by their run file's folder (from /proc; none where there is no /proc)"""
    out = set()
    for f in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            with open(f, "rb") as fh:
                words = fh.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if any(w.endswith("trainer30.py") for w in words):
            out |= {os.path.basename(os.path.dirname(w)) for w in words if w.endswith("run.toml")}
    return out


def running(root, live, worklog, rep):
    """STATE.md's "Running" row and the worklog's running rows against the trainers on the machine"""
    m = re.search(r"^\| \*\*Running\*\* \| (.*)$", read(os.path.join(root, "STATE.md")), re.M)
    said = m.group(1) if m else ""
    for r in sorted(live):
        if r not in said:
            rep.fault("STATE.md", "{} is training and the \"Running\" row does not name it".format(r))
    if not live and not re.match(r"(\*\*)?(nothing|none)", said, re.I):
        rep.fault("STATE.md", "the \"Running\" row names a run, and nothing is training here")
    for row in worklog:
        if row[2] == "run" and row[9] == "running" and not any(r in row[3] for r in live) and number(row[0]) is not None:
            rep.fault("WORKLOG.csv " + row[0], "says running, and nothing of that name is training: \"{}\"".format(row[3][:60]))


def history(root, rep):
    """every run folder with a run file or a card is in docs/HISTORY.md's table, and every idea has a status"""
    path = os.path.join(root, "docs", "HISTORY.md")
    if not os.path.exists(path):
        rep.fault("docs/HISTORY.md", "is missing")
        return
    text = read(path)
    runs = section(text, "## The runs") or ""
    known = " ".join(r[0] for r in rows_of_table(runs[runs.find("\n|"):].lstrip("\n")))
    for f in sorted(glob.glob(os.path.join(root, "docs", "runs", "*", ""))):
        name = os.path.basename(os.path.dirname(f))
        has = any(os.path.exists(os.path.join(f, x)) for x in ("run.toml", "CARD.md"))
        if has and not name.startswith("_") and not name.endswith("_accept") and not re.search(r"(?<![\w.\-])" + re.escape(name) + r"(?![\w.\-])", known):
            rep.fault("docs/HISTORY.md", "has no row for the run {}".format(name))
    ideas = section(text, "## Ideas") or ""
    for ln in ideas.splitlines():
        if ln.startswith("| ") and not ln.startswith("| Idea |"):
            cells = [c.strip() for c in ln.split("|")[1:-1]]
            if len(cells) != 4 or not re.match(r"(In use|Open|Dropped)\b", cells[3]):
                rep.fault("docs/HISTORY.md", "this idea's status is not In use, Open or Dropped: {}".format(cells[0][:60]))


# ---- a card's settings
def plain(v):
    s = str(v).strip().strip("`\"").strip()
    if s.lower() in ("true", "false"):
        return s.lower()
    try:
        return repr(float(s))
    except ValueError:
        return re.sub(r"\s+", " ", s)


def flat(doc, out=None):
    out = {} if out is None else out
    for k, v in doc.items():
        flat(v, out) if isinstance(v, dict) else out.__setitem__(k, v)
    return out


def card_path(root, run):
    for p in (os.path.join(root, "docs", "runs", run, "CARD.md"), os.path.join(root, "docs", "exploiters", run + ".md")):
        if os.path.exists(p):
            return p
    return None


def card(root, run, rep):
    """the card's "Settings that must be on" against the run's files. Returns the rows it could not check here (the start save's)"""
    path = card_path(root, run)
    if not path:
        rep.fault(run, "has no card")
        return []
    sec, where = section(read(path), "## Settings that must be on"), short(root, path)
    if sec is None:
        rep.fault(where, "has no section \"Settings that must be on\"")
        return []
    table = rows_of_table(sec[sec.find("\n|"):].lstrip("\n"))
    if not table:
        rep.fault(where, "its settings table is empty")
    toml = os.path.join(root, "docs", "runs", run, "run.toml")
    own = {}
    if os.path.exists(toml):
        with open(toml, "rb") as fh:
            own = tomllib.load(fh).get("settings", {})
    else:
        rep.fault(where, "the run has no run.toml")
    files = {}
    for k, f in (("run", "train30.toml"), ("game", "game.toml")):
        with open(os.path.join(root, "settings", f), "rb") as fh:
            files[k] = flat(tomllib.load(fh))
    files["run"].update(own)
    left = []
    for cells in table:
        name, value, place = cells[0].strip("`"), cells[1], cells[2].strip("`").lower()
        if place == "start":
            left.append((name, value))
        elif place not in files:
            rep.fault(where, "{}: where is \"{}\"; it must be run, game or start".format(name, place))
        elif name not in files[place]:
            rep.fault(where, "{} is in no {} file".format(name, place))
        elif plain(files[place][name]) != plain(value):
            rep.fault(where, "{} must be {}, and the {} files say {}".format(name, value, place, files[place][name]))
    return left


# ---- the branches
def git_out(root, *a):
    return subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def branches(root, b, today, rep):
    """main is the one long-lived branch. A branch is for trying something and is closed when done: merged into main, or dropped, and
    deleted. One with work main lacks, far behind main or long unmerged, is a fault; one with nothing main lacks is finished and still
    there, a fault (delete it); one open within the limits is a look. A reference that is not on main is kept as a tag, never a branch"""
    for ln in git_out(root, "for-each-ref", "--format=%(refname:short) %(committerdate:short)", "refs/heads").splitlines():
        name, day = ln.rsplit(" ", 1)
        if name == b["main"]:
            continue
        ahead = int(git_out(root, "rev-list", "--count", "{}..{}".format(b["main"], name)).strip() or 0)
        behind = int(git_out(root, "rev-list", "--count", "{}..{}".format(name, b["main"])).strip() or 0)
        age = (today - dt.date.fromisoformat(day)).days
        if not ahead:
            rep.fault("branch " + name, "holds nothing main lacks: finished; delete it and remove its worktree")
        elif behind > b["most_behind"] or age > b["most_days"]:
            rep.fault("branch " + name, "{} commits main lacks, {} behind main, last commit {} days ago: merge it into main".format(ahead, behind, age))
        else:
            rep.look("branch " + name, "open ({} commits main lacks, last commit {} days ago): merge or drop it, then delete it".format(ahead, age))


def worktrees(root, b, rep):
    """the repository's one folder is its own; any other worktree is closed when its job ends. A worktree with no branch (a reference copy,
    a worker's folder) is a fault: remove it; one whose folder is gone is a fault: prune; one on a branch is a fault once the branch is
    finished, else a look while the branch is open"""
    top = os.path.realpath(git_out(root, "rev-parse", "--show-toplevel").strip() or root)
    cur = {}
    for ln in git_out(root, "worktree", "list", "--porcelain").splitlines() + [""]:
        if not ln.strip():
            if cur.get("worktree") and os.path.realpath(cur["worktree"]) != top:
                path, branch = cur["worktree"], cur.get("branch", "").replace("refs/heads/", "")
                if "prunable" in cur:
                    rep.fault("worktree " + path, "its folder is gone: git worktree prune")
                elif not branch:
                    rep.fault("worktree " + path, "a folder on no branch: remove it (git worktree remove)")
                elif not int(git_out(root, "rev-list", "--count", "{}..{}".format(b["main"], branch)).strip() or 0):
                    rep.fault("worktree " + path, "its branch {} is finished: remove the folder and delete the branch".format(branch))
                else:
                    rep.look("worktree " + path, "open for branch {}: removed when the branch is closed".format(branch))
            cur = {}
            continue
        k, _, v = ln.partition(" ")
        cur[k] = v


# ---- the worklog, the settings, the memory
def number(i):
    m = re.fullmatch(r"W-(\d+)", i)
    return int(m.group(1)) if m else None


def check_worklog(rows, w, today, rep):
    seen, old = {}, []
    for r in rows:
        if len(r) != len(COLUMNS):
            rep.fault("WORKLOG.csv " + (r[0] if r else "?"), "has {} columns, not {}".format(len(r), len(COLUMNS)))
            continue
        if r[0] in seen:
            rep.fault("WORKLOG.csv " + r[0], "this id is used twice")
        seen[r[0]] = 1
        n = number(r[0])
        if n is not None and n >= w["rules_from"]:
            size = len(",".join(r))
            if size > w["most_characters"]:
                rep.fault("WORKLOG.csv " + r[0], "{} characters; {} is the most: the story goes on the card".format(size, w["most_characters"]))
            for col, allowed in ((2, "kinds"), (9, "status")):
                if r[col] not in w[allowed]:
                    rep.fault("WORKLOG.csv " + r[0], "{} \"{}\" is not one of {}".format(COLUMNS[col], r[col], ", ".join(w[allowed])))
        if r[9].startswith("open") and (today - dt.date.fromisoformat(r[1])).days > w["open_days"]:
            old.append(r[0])
    if old:
        rep.look("WORKLOG.csv", "{} rows open for over {} days: {}".format(len(old), w["open_days"], ", ".join(old)))


def unread_settings(root, rep):
    """a name in the game's settings file that no code names"""
    path = os.path.join(root, "settings", "game.toml")
    if not os.path.exists(path):
        return
    code = "\n".join(read(f) for d in ("game", "teacher", "checks", "server", "runtime", "settings") for f in glob.glob(os.path.join(root, d, "**", "*.py"), recursive=True))
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))
    names = [n for n in SETTING.findall(read(path)) if n not in words]
    if names:
        rep.look("settings/game.toml", "no code names these settings: " + ", ".join(names))


def memory(m, rep):
    folder = os.path.expanduser(m["folder"])
    wrong = []
    for f in sorted(glob.glob(os.path.join(folder, "*.md"))):
        if os.path.basename(f) == "MEMORY.md":
            continue
        t = re.search(r"^\s*type:\s*(\w+)", read(f), re.M)
        if not t or t.group(1) not in m["types"]:
            wrong.append(os.path.basename(f))
    if wrong:
        rep.look("memory", "{} notes belong in a skill, a principle, a card or a test".format(len(wrong)))


def everything(root, cfg, rep, live=None, today=None):
    pages = live_pages(root, cfg)
    rows, log = [], os.path.join(root, "WORKLOG.csv")
    if os.path.exists(log):                    # in no git: a fresh clone has none
        with open(log, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))[1:]
    else:
        rep.look("WORKLOG.csv", "not here: it is kept on the owner's machine only")
    missing_files(root, pages, rep, cfg["pages"].get("private_root"))
    old_names(root, pages, cfg.get("renamed", []), rep)
    too_long(root, cfg.get("limits", {}), rep)
    stale_skills(root, pages, rep)
    skills_listed(root, rep)
    running(root, trainers() if live is None else live, [r for r in rows if len(r) == len(COLUMNS)], rep)
    history(root, rep)
    check_worklog(rows, cfg["worklog"], today or dt.date.today(), rep)
    unread_settings(root, rep)
    if "branches" in cfg:
        branches(root, cfg["branches"], today or dt.date.today(), rep)
        worktrees(root, cfg["branches"], rep)
    if "memory" in cfg:
        memory(cfg["memory"], rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--card", metavar="RUN")
    a = ap.parse_args(argv)
    rep = Report()
    if a.card:
        for name, value in card(ROOT, a.card, rep):
            print("NOT CHECKED HERE  {} = {}: in the start save".format(name, value))
    else:
        with open(os.path.join(ROOT, "tools", "sync", "pages.toml"), "rb") as fh:
            everything(ROOT, tomllib.load(fh), rep)
    for kind, found in (("FAULT", rep.faults), ("LOOK", rep.looks)):
        for where, what in found:
            print("{:5} {}: {}".format(kind, where, what))
    print("{} faults, {} to look at".format(len(rep.faults), len(rep.looks)))
    return 1 if rep.faults else 0


if __name__ == "__main__":
    sys.exit(main())
