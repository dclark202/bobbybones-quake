"""pull_game_logs.py: the public server's finished game logs pulled to this PC, checked, then deleted on the server (owner,
2026-12-19, WORKLOG W-231: "set up weekly pulls of the game logs to my machine and then delete them from the server image").

    python3 -I tools/server/pull_game_logs.py

Run weekly by the systemd user timer tools/server/systemd/qlbot2-pull-game-logs.timer (installed in ~/.config/systemd/user/).

What is pulled (the server's data folder, /root/qlbot2/duellive, mounted in the live container as /tmp/practice): its finished files only,
  - sessions/<UTC>_<map>_<human|spar>/: every session folder but the newest one (the open one: duelbot.py writes frames.csv,
    events.jsonl, missiles.csv and re-reads meta.json in it), and only when nothing in it was written in the last QUIET_S seconds
    (the board's game_summary.py reads a session to summarise a game within minutes of its end and retries for an hour);
  - archive/<UTC>_<map>_<kind>.tar.gz: packed sessions (nothing writes there);
  - mind.<yyyymmdd-hhmmss>.jsonl: the mind logs server/brain.py has rotated away at 64 MB (mind.jsonl, the open one, stays).
Nothing else is touched: frags.jsonl, duels.jsonl, ratings.json, board.json, games/, the logs and the rest are live or the board's.

The steps, each refusing to go on after a failure:
  1. on the server (at idle priority: the server has one core and the game runs on it), the list of finished files with their
     size, mtime and sha256;
  2. rsync over ssh into data/public_server/duellive/ (the server's layout kept; nothing deleted or overwritten on the PC:
     --ignore-existing; bandwidth capped);
  3. every pulled file's sha256 worked out on the PC and compared with the server's; any file missing or different and nothing
     is deleted;
  4. on the server, each checked file deleted only if the server still counts it as finished and its size and mtime are those
     it had when it was hashed; then the session folders left empty are removed.
Every run appends its lines to data/public_server/pull.log and keeps its list in data/public_server/manifests/. The server's
address is read at run time from the server worktree's private/server.env (PUBLIC_HOST_US) and never printed or logged.
"""
import base64
import datetime
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENVF = os.environ.get("QLBOT_SERVER_ENV", os.path.join(os.path.dirname(REPO), "qlbot2-server-public", "private", "server.env"))
DEST = os.path.join(REPO, "data", "public_server")
REMOTE_D = "/root/qlbot2/duellive"
QUIET_S = 2 * 3600                       # a session or rotated mind log must have been left alone this long to count as finished
BWLIMIT_KBPS = 5000                      # rsync's cap on the server's upload (KB/s), beside the live game
IDLE = "chrt -i 0 nice -n 19 ionice -c3"  # the server's side runs only on time the game leaves free
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10"]
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The program run on the server (python3 there, read from stdin). ARGS_B64 is put in front of it: base64 of a JSON object.
REMOTE = r'''
import base64, hashlib, json, os, re, shutil, sys, time
A = json.loads(base64.b64decode(ARGS_B64).decode())
D, QUIET = A["dir"], A["quiet_s"]
MIND = re.compile(r"^mind\.\d{8}-\d{6}\.jsonl$")
SESS = re.compile(r"^\d{8}-\d{6}_[a-z0-9_]+_(human|spar)$")
ARCH = re.compile(r"^\d{8}-\d{6}_[a-z0-9_]+_(human|spar)\.tar\.gz$")

def finished():
    """(files, empty finished session folders, the newest session's name): what counts as finished now"""
    now = time.time()
    files, empty = [], []
    for n in sorted(os.listdir(D)):
        p = os.path.join(D, n)
        if MIND.match(n) and os.path.isfile(p) and not os.path.islink(p) and now - os.stat(p).st_mtime > QUIET:
            files.append(n)
    ad = os.path.join(D, "archive")
    if os.path.isdir(ad):
        for n in sorted(os.listdir(ad)):
            p = os.path.join(ad, n)
            if ARCH.match(n) and os.path.isfile(p) and not os.path.islink(p):
                files.append("archive/" + n)
    sd = os.path.join(D, "sessions")
    names = sorted(n for n in os.listdir(sd) if SESS.match(n) and os.path.isdir(os.path.join(sd, n))) if os.path.isdir(sd) else []
    for n in names[:-1]:                                     # never the newest: it is the open one
        sp = os.path.join(sd, n)
        mine, last = [], os.stat(sp).st_mtime
        for root, dirs, fs in os.walk(sp):
            for f in fs:
                p = os.path.join(root, f)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                last = max(last, os.stat(p).st_mtime)
                mine.append(os.path.relpath(p, D))
        if now - last <= QUIET:
            continue
        if mine:
            files += sorted(mine)
        else:
            empty.append("sessions/" + n)
    return files, empty, (names[-1] if names else None)

def free():
    u = shutil.disk_usage("/")
    return dict(total=u.total, used=u.used, free=u.free)

if A["mode"] == "list":
    files, empty, newest = finished()
    for rel in files:
        p = os.path.join(D, rel)
        st = os.stat(p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        print(json.dumps(dict(path=rel, size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h.hexdigest())))
    print(json.dumps(dict(end=True, newest=newest, empty=empty, disk=free())))
elif A["mode"] == "delete":
    files, empty, newest = finished()
    ok = set(files)
    deleted, freed, refused = 0, 0, []
    touched = set()
    for d in A["files"]:
        rel, p = d["path"], os.path.join(D, d["path"])
        if rel not in ok:
            refused.append([rel, "not finished now"]); continue
        try:
            st = os.stat(p)
            if st.st_size != d["size"] or st.st_mtime_ns != d["mtime_ns"]:
                refused.append([rel, "changed since it was hashed"]); continue
            os.remove(p)
        except OSError as e:
            refused.append([rel, repr(e)]); continue
        deleted += 1; freed += st.st_size
        if rel.startswith("sessions/"):
            touched.add("/".join(rel.split("/")[:2]))
    rmdirs = 0
    for s in sorted(touched | (set(empty) & set(A.get("empty", [])))):
        sp = os.path.join(D, s)
        for root, dirs, fs in os.walk(sp, topdown=False):    # (the session's own empty sub-folders, then itself)
            if not os.listdir(root):
                os.rmdir(root); rmdirs += 1
    print(json.dumps(dict(end=True, deleted=deleted, freed=freed, refused=refused, rmdirs=rmdirs, disk=free())))
'''


def env_val(key):
    with open(ENVF, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(key + "="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("{} has no {}".format(ENVF, key))


HOST = None
MASKS = []


def mask(text):
    for m in MASKS:
        if m:
            text = text.replace(m, "<host>")
    return text


def log(msg):
    line = "{} {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mask(msg))
    with open(os.path.join(DEST, "pull.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def remote(args):
    """the REMOTE program run on the server at idle priority; returns its JSON lines (the last is the summary)"""
    prog = "ARGS_B64 = {!r}\n".format(base64.b64encode(json.dumps(args).encode()).decode()) + REMOTE
    r = subprocess.run(["ssh"] + SSH_OPTS + [HOST, IDLE + " python3 -"], input=prog.encode(), capture_output=True,
                       creationflags=NOWIN)
    if r.returncode != 0:
        raise RuntimeError("the server's {} step failed (exit {}): {}".format(args["mode"], r.returncode,
                                                                            mask(r.stderr.decode(errors="replace"))[-800:]))
    rows = [json.loads(ln) for ln in r.stdout.decode().splitlines() if ln.strip()]
    if not rows or not rows[-1].get("end"):
        raise RuntimeError("the server's {} step gave no end line".format(args["mode"]))
    return rows


GATE = "/root/board/live_gate.sh pull"                      # (the board's gate on the server, W-243: 0 run, 3 a real game is on, 4 warmup play)
GATE_SLEEP_S, GATE_MAX_S = 60, 4 * 3600


def wait_for_gate(stamp):
    """the owner (2026-12-19, W-243): nothing runs on the server during a match people play. The server's gate says when: a real
    game waits with no limit, warmup play up to 30 minutes (the gate counts them). True to go on; False after GATE_MAX_S, or when
    the gate cannot be read (it is installed with the board: private/board/install.sh)"""
    t0 = time.time()
    said = None
    while True:
        r = subprocess.run(["ssh"] + SSH_OPTS + [HOST, GATE], capture_output=True, creationflags=NOWIN)
        if r.returncode == 0:
            return True
        if r.returncode not in (3, 4):
            log("pull {}: the server's gate could not be read (exit {}: {}); nothing pulled or deleted".format(
                stamp, r.returncode, mask((r.stdout + r.stderr).decode(errors="replace")).strip()[-300:]))
            return False
        if said != r.returncode:
            said = r.returncode
            log("pull {}: waiting: {}".format(stamp, mask(r.stdout.decode(errors="replace")).strip()[-200:]))
        if time.time() - t0 > GATE_MAX_S:
            log("pull {}: still waiting after {} h: given up; nothing pulled or deleted".format(stamp, GATE_MAX_S // 3600))
            return False
        time.sleep(GATE_SLEEP_S)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gb(n):
    return "{:.2f} GB".format(n / 1e9)


def main():
    global HOST
    os.makedirs(os.path.join(DEST, "manifests"), exist_ok=True)
    lock = open(os.path.join(DEST, ".pull.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another pull is running", flush=True)
        return 0
    HOST = env_val("PUBLIC_HOST_US")
    MASKS.extend([HOST, HOST.split("@")[-1]])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    try:
        if not wait_for_gate(stamp):
            return 1
        # 1. the server's list of finished files, hashed there
        rows = remote(dict(mode="list", dir=REMOTE_D, quiet_s=QUIET_S))
        files, end = rows[:-1], rows[-1]
        man = os.path.join(DEST, "manifests", stamp + ".jsonl")
        with open(man, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        kinds = {"sessions": 0, "archive": 0, "mind": 0}
        for r in files:
            kinds["sessions" if r["path"].startswith("sessions/") else "archive" if r["path"].startswith("archive/") else "mind"] += 1
        total = sum(r["size"] for r in files)
        log("pull {}: the server lists {} finished files, {} (session files {}, archives {}, mind logs {}); {} empty finished "
            "session folders; the open session {} left; the server's disk: {} free of {}".format(
                stamp, len(files), gb(total), kinds["sessions"], kinds["archive"], kinds["mind"], len(end["empty"]),
                end["newest"], gb(end["disk"]["free"]), gb(end["disk"]["total"])))
        if not files and not end["empty"]:
            log("pull {}: nothing to pull".format(stamp))
            return 0
        # 2. rsync to the PC: nothing deleted or overwritten here
        dest_d = os.path.join(DEST, "duellive")
        os.makedirs(dest_d, exist_ok=True)
        lst = os.path.join(DEST, "manifests", stamp + ".files")
        with open(lst, "w", encoding="utf-8") as f:
            for r in files:
                f.write(r["path"] + "\n")
        if files:
            ssh_cmd = " ".join(["ssh"] + SSH_OPTS)
            rs = subprocess.run(["rsync", "-a", "-z", "--ignore-existing", "--bwlimit={}".format(BWLIMIT_KBPS),
                                 "--files-from=" + lst, "--rsync-path=" + IDLE + " rsync", "-e", ssh_cmd,
                                 HOST + ":" + REMOTE_D + "/", dest_d + "/"], capture_output=True, creationflags=NOWIN)
            if rs.returncode != 0:
                log("pull {}: FAILED: rsync exit {}: {}; nothing deleted on the server".format(
                    stamp, rs.returncode, rs.stderr.decode(errors="replace")[-800:]))
                return 1
        # 3. every file checked on the PC
        bad = []
        for r in files:
            p = os.path.join(dest_d, r["path"])
            if not os.path.isfile(p):
                bad.append((r["path"], "missing"))
            elif os.path.getsize(p) != r["size"] or sha256_file(p) != r["sha256"]:
                bad.append((r["path"], "sha256 or size differs"))
        if bad:
            log("pull {}: FAILED: {} of {} files did not check out on the PC (first: {}); nothing deleted on the server".format(
                stamp, len(bad), len(files), bad[:3]))
            return 1
        log("pull {}: {} files, {}, on the PC in {}, every sha256 equal to the server's".format(stamp, len(files), gb(total), dest_d))
        # 4. deleted on the server: only these files, only if still finished and unchanged
        res = remote(dict(mode="delete", dir=REMOTE_D, quiet_s=QUIET_S, empty=end["empty"],
                          files=[dict(path=r["path"], size=r["size"], mtime_ns=r["mtime_ns"]) for r in files]))[-1]
        log("pull {}: deleted on the server {} files, {}; {} folders removed; refused {}{}; the server's disk: {} free".format(
            stamp, res["deleted"], gb(res["freed"]), res["rmdirs"], len(res["refused"]),
            " (first: {})".format(res["refused"][:3]) if res["refused"] else "", gb(res["disk"]["free"])))
        return 0 if not res["refused"] else 1
    except Exception as e:                                   # noqa: BLE001 - logged, and the run fails
        log("pull {}: FAILED: {!r}; nothing deleted on the server unless a line above says so".format(stamp, e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
