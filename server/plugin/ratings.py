"""The leaderboard's arithmetic and its file. Not a plugin: server/plugin/ladder.py keeps it on the server, and the board's
tools (tools/board/: board_merge.py, board_page.py, board_games.py, game_summary.py) import it from here.

What counts (owner, 2026-10-30: "it should just be win loss"): a full game between a person and BobbyBones, and a quit by
a person who is behind after more than FORFEIT_WIN_MIN minutes, which is that person's loss (duel_result). Any other quit
does not count, and frags do not move a rating: they are kept beside it (won, lost: frags made and taken in live games).

Ratings are Glicko-1 (Glickman 1999), updated at every counted game: a number, and how unsure it is (RD). A difference of
d points means the higher one wins 1 / (1 + 10^(-d/400)) of the games between the two: 100 points is 64%, 200 is 76%, 400
is 91%. A person is ranked from the first counted game. The unsure one moves more: a new network of Bobby starts at the
last one's number with RD 150, so that it is Bobby's number that moves when he has got better or worse, not the people's.

Every person meets only Bobby here, so a person's number says how he does against Bobby, and Bobby's says how he does
against the people who come.

One board for several servers (owner, 2026-10-23: the US and EU servers shared one board; 2026-12-09: the EU server is
gone, its past lines keep counting from their last copy). Each server only appends to its own frags.jsonl and duels.jsonl
(a line carries "srv": the server's name). tools/board/board_merge.py, run every few minutes on one server, reads every
server's files, takes each frag once (a frag is its time, killer and victim: the history the servers started from is in
every copy) and works the table out again from all frags in time order: board.json, which it gives to every server with
"upto", how far into each server's own files it read. A server's plugin plays on that
board plus its own lines after "upto" (read_tail, replay); it never writes board.json. The functions for both are here.
"""
import hashlib
import json
import math
import os
import re
import time

Q = math.log(10.0) / 400.0
R0, RD0 = 1500.0, 350.0          # where everybody starts, and how unsure
RD_MIN = 50.0                    # never surer than this (people get better, and so does he)
RD_NEW_NET = 150.0               # a new network of Bobby: the last one's number, this unsure
C_DAY = 35.0                     # away for a while: RD grows to sqrt(RD^2 + C_DAY^2 * days)
MIN_GAMES = 1                    # counted games with Bobby before a person has a rank
BOT = "bobby:"                   # Bobby's keys: bobby:<the network's run>


def g(rd):
    return 1.0 / math.sqrt(1.0 + 3.0 * Q * Q * rd * rd / (math.pi * math.pi))


def expect(r, r_j, rd_j):
    """the share of the games the one rated r is expected to win against the one rated r_j"""
    return 1.0 / (1.0 + 10.0 ** (-g(rd_j) * (r - r_j) / 400.0))


def update(r, rd, r_j, rd_j, s):
    """one game against (r_j, rd_j) with result s (1 won, 0.5 drawn, 0 lost): the new number and RD"""
    e, gj = expect(r, r_j, rd_j), g(rd_j)
    v = 1.0 / (1.0 / (rd * rd) + Q * Q * gj * gj * e * (1.0 - e))
    return r + Q * v * gj * (s - e), max(RD_MIN, math.sqrt(v))


def label(run):
    """a network's name as people see it: the same as version_of (the in-game lines call it by this name)"""
    return version_of(run)


class Table:
    def __init__(self, path=None):
        self.path = path
        self.players = {}        # key -> dict(name, r, rd, won, lost (frags), games, gw, gl, gd, t, since, bot)
        self.names = {}          # key -> dict(name, t): a person's last name seen against a side version (note_name); never a rating row
        self.dirty = False
        if path and os.path.exists(path):
            try:
                d = json.load(open(path, encoding="utf-8"))
                self.players = d["players"]
                self.names = d.get("names") or {}
            except Exception:                                # noqa: BLE001 - a broken file is set aside, not written over
                os.replace(path, path + ".broken-{}".format(int(time.time())))

    def payload(self):
        """what ratings.json holds: the rating rows and the names-only record"""
        return dict(schema=1, saved=round(time.time(), 1), players=self.players, names=self.names)

    def save(self):
        if not self.path or not self.dirty:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.payload(), f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)
        self.dirty = False

    def note_name(self, key, name, now=None):
        """a person seen playing a side version (SIDE), which makes no row: his name is kept apart, in `names`, so that the board
        and its site can name him and give him a page (owner, 2026-12-19, W-234). Rates nothing; a bot's key is never kept."""
        if not key or str(key).startswith(BOT) or not name:
            return
        now = time.time() if now is None else now
        old = self.names.get(key)
        if old is None or old.get("name") != name or now - float(old.get("t") or 0) > 3600.0:
            self.names[key] = dict(name=name, t=round(now, 1))
            self.dirty = True

    def entry(self, key, name, now=None):
        """a player's row, made at the first frag or game; a new network of Bobby takes over the last one's number"""
        now = time.time() if now is None else now
        e = self.players.get(key)
        if e is None:
            r, rd = R0, RD0
            if key.startswith(BOT):
                last = max((p for k, p in self.players.items() if k.startswith(BOT) and not is_side(k)), key=lambda p: p["t"], default=None)
                if last is not None:
                    r, rd = last["r"], max(last["rd"], RD_NEW_NET)
            e = self.players[key] = dict(name=name, r=r, rd=rd, won=0, lost=0, games=0, gw=0, gl=0, gd=0, t=now, since=now, bot=key.startswith(BOT))
        else:
            e["name"] = name
            days = max(0.0, (now - e["t"]) / 86400.0)
            e["rd"] = min(RD0, math.sqrt(e["rd"] ** 2 + C_DAY * C_DAY * days))
        return e

    def frag(self, killer, killer_name, victim, victim_name, now=None):
        """one frag in a live game: counted beside the rating, which it does not move; returns the two rows"""
        now = time.time() if now is None else now
        a, b = self.entry(killer, killer_name, now), self.entry(victim, victim_name, now)
        a.update(won=a["won"] + 1, t=now)
        b.update(lost=b["lost"] + 1, t=now)
        self.dirty = True
        return a, b

    def game(self, person, person_name, bot, bot_name, s, now=None):
        """one counted game; s: the person's result (1 won, 0.5 drawn, 0 lost); returns the two rows"""
        now = time.time() if now is None else now
        a, b = self.entry(person, person_name, now), self.entry(bot, bot_name, now)
        (ra, rda), (rb, rdb) = update(a["r"], a["rd"], b["r"], b["rd"], s), update(b["r"], b["rd"], a["r"], a["rd"], 1.0 - s)
        for e, r, rd, res in ((a, ra, rda, s), (b, rb, rdb, 1.0 - s)):
            e.update(r=r, rd=rd, t=now, games=e.get("games", 0) + 1)
            f = "gw" if res == 1.0 else "gl" if res == 0.0 else "gd"
            e[f] = e.get(f, 0) + 1
        self.dirty = True
        return a, b

    def board(self, bobby=None):
        """the ranked rows, best first: people with MIN_GAMES counted games or more, and Bobby's current network (key `bobby`;
        his earlier networks keep their rows in the file and are not ranked)"""
        rows = [(k, p) for k, p in self.players.items()
                if (k == bobby) or (not k.startswith(BOT) and p.get("games", 0) >= MIN_GAMES)]
        return sorted(rows, key=lambda kp: -kp[1]["r"])

    def rank(self, key, bobby=None):
        """(rank, of how many) on the board, or (None, of how many) for somebody not ranked yet"""
        rows = self.board(bobby)
        for n, (k, p) in enumerate(rows, 1):
            if k == key:
                return n, len(rows)
        return None, len(rows)

    def earlier(self, bobby):
        """Bobby's main-line networks before the current one, newest first (a side version has no row: SIDE)"""
        return sorted(((k, p) for k, p in self.players.items() if k.startswith(BOT) and k != bobby and not is_side(k)),
                      key=lambda kp: -kp[1]["t"])

    def main_now(self):
        """the main line's network on the table now: the key of the main-line row that played last, or None"""
        rows = [(k, p) for k, p in self.players.items() if k.startswith(BOT) and not is_side(k)]
        return max(rows, key=lambda kp: float(kp[1].get("t") or 0))[0] if rows else None


# ---------------------------------------------------------------------- the shared board (several servers, one table)
BOARD_SCHEMA = 1


RUN_PREFIX = "duel_gru_"
RELEASED = {"b1.1a": "b1.1",           # a version released under another name than its run's (owner, 2026-12-09)
            "ex_3.0_2": "3.0-rg"}      # the rail specialist, the version "rg" (owner, 2026-12-19, WORKLOG W-234)
# Side versions (owner, 2026-12-19, WORKLOG W-234: "no elo change means no elo change for either bobby or the human"): networks the
# server offers beside the main line for people to pick, by their run's name. Their games and frags are written down as any other (frags.jsonl,
# duels.jsonl, the session logs, the game history and its pages) but rate nothing: no row of the table is made or moved by them, the
# person's included (rated, apply_game), and they are out of the main line's record ("all"). Bobby's rating, his row on the board and
# his chart by version are the main line's alone. A network is the main line unless it is named here: a network that is promoted is
# taken out of this set, whatever its run is called.
SIDE = {"ex_3.0_2"}


def is_side(name):
    """is this a side version? name: a run's name, Bobby's key (bobby:<run>) or a shown version name (3.0-rg)"""
    s = str(name or "")
    if s.startswith(BOT):
        s = s[len(BOT):]
    return s in SIDE or version_of(s) in {version_of(x) for x in SIDE}


def line_side(d):
    """is a frag or duel line one of a side version's? (its network's run, else its "version")"""
    return isinstance(d, dict) and is_side(d.get("net") or d.get("version") or "")


def version_of(net):
    """the name a version of Bobby is shown by, from its run's name or from a version name already stored (owner,
    2026-12-09). Idempotent: version_of(version_of(x)) == version_of(x), so a stored name passes through unchanged.
        duel_gru_v0_3_1b -> v0.3.1     the first networks keep their "v" (v0.2 ... v0.6.0)
        duel_gru_v15c    -> v0.1
        duel_gru_2_2e    -> 2.2e       the families' runs: duel_gru_<a>_<b><letter> -> <a>.<b><letter>
        duel_gru_b1_2d   -> b1.2d      (the same with the b family)
        duel_gru_b1_1a   -> b1.1       (released under that name: RELEASED)
        v3.0d            -> 3.0d       (a family's version is never written with a "v")
    The run's prefix is optional (2_2e -> 2.2e); a name that fits none of these loses the prefix only (duel_gru_v14end ->
    v14end). Never returns a name with "duel_gru_" in it."""
    s = str(net or "").strip()
    if s.startswith(RUN_PREFIX):
        s = s[len(RUN_PREFIX):]
    if s == "v15c":
        return "v0.1"
    m = re.match(r"v(\d+(?:_\d+)+)[a-z]?$", s)
    if m:
        return "v" + m.group(1).replace("_", ".")
    m = re.match(r"(b?\d+)_(\d+)([a-z])$", s)
    if m:
        s = "{}.{}{}".format(*m.groups())
    m = re.match(r"v(b?[1-9]\d*\.\d+[a-z])$", s)
    if m:
        s = m.group(1)
    return RELEASED.get(s, s)


def line_version(d):
    """the version of a frag or duel line, as version_of names it: its "version" (written from 2026-11-22: the version Bobby
    played), else its network's run"""
    if not isinstance(d, dict):
        return ""
    return version_of(d.get("version") or d.get("net") or "")


FORFEIT_WIN_MIN = 5.0                                  # minutes (owner, 2026-10-24)


def duel_result(d):
    """a duels.jsonl line as Bobby's result: 0 won, 1 lost, 2 drawn; None for a line that does not count (a timed duel or
    a forfeit: the record is of full games, owner 2026-10-16). A forfeit after more than FORFEIT_WIN_MIN minutes with Bobby
    ahead is his win (owner, 2026-10-24: "if someone quits a duel and they are behind they are forfeiting ... treat it as a win")"""
    try:
        if d.get("kind") != "game":
            return None
        p_, b_ = d["score"]
        if d.get("forfeit"):
            if not (b_ > p_ and float(d.get("minutes") or 0.0) > FORFEIT_WIN_MIN):
                return None
        return 0 if b_ > p_ else 1 if b_ < p_ else 2
    except (KeyError, TypeError, ValueError):
        return None


def game_t0(d):
    """a duels.jsonl line's game start (unix time): its "t0" (from 2026-10-25), else its end less the minutes played"""
    try:
        if d.get("t0"):
            return float(d["t0"])
        return float(d["t"]) - 60.0 * float(d.get("minutes") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def page_id(key):
    """a person's page on the site: a code worked out from the anonymous key, so a new name keeps the page and the key
    itself does not leave"""
    return hashlib.sha256(("bobbybones-page:" + str(key)).encode("utf-8")).hexdigest()[:12]


def game_id(d, srv):
    """a finished game's id on the site (owner, 2026-10-25: "each game gets a unique id ... so it can be tracked"):
    <server>-<UTC start yyyymmdd-hhmmss>-<map>, e.g. us-20261025-143207-campgrounds. Worked out from the line alone, the
    same on every machine; one server plays one game at a time, so two games never share it."""
    return "{}-{}-{}".format(srv or "x", time.strftime("%Y%m%d-%H%M%S", time.gmtime(int(game_t0(d)))),
                             re.sub(r"[^a-z0-9]", "", str(d.get("map") or "map").lower()) or "map")


def read_tail(path, offset=0):
    """the complete lines of a jsonl file from a byte offset on: (parsed lines, the offset after the last complete line).
    A last line still being written (no newline yet) is left for the next read; a line that does not parse is skipped.
    An offset past the file's end (the file was replaced) reads nothing."""
    out = []
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if offset > size:
                return out, offset
            f.seek(offset)
            data = f.read()
    except OSError:
        return out, offset
    end = data.rfind(b"\n") + 1
    for raw in data[:end].splitlines():
        try:
            d = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(d, dict):
            out.append(d)
    return out, offset + end


def rated(f):
    """a frag line that counts: one in a live game (owner, 2026-10-26: "ladder should be actual games only") against the main
    line (a side version's frags rate nothing: SIDE)"""
    return (f.get("state") or "in_progress") == "in_progress" and not line_side(f)


def replay(table, frags, names=None):
    """apply frag lines (in their order) to a table: the same arithmetic as the live plugin. names: key -> name (the rows'
    names otherwise stay as they are; a new row is named by its key until a name is known)"""
    names = names or {}
    for f in frags:
        if not rated(f):
            continue
        try:
            k, v, t = f["killer"], f["victim"], float(f["t"])
        except (KeyError, TypeError, ValueError):
            continue
        nk = names.get(k) or table.players.get(k, {}).get("name") or k
        nv = names.get(v) or table.players.get(v, {}).get("name") or v
        a, b = table.frag(k, nk, v, nv, t)
        if f.get("owner"):
            (b if a.get("bot") else a)["owner"] = True
    return table


def apply_game(table, d, names=None):
    """a duels.jsonl line onto a table, if it counts (duel_result) and was against the main line (a side version's game rates
    nothing: SIDE); returns (person's row, Bobby's row) or None"""
    res = duel_result(d)
    if res is None or line_side(d):
        return None
    names = names or {}
    try:
        k, b, t = d["key"], BOT + str(d["net"]), float(d["t"])
    except (KeyError, TypeError, ValueError):
        return None
    nk = names.get(k) or table.players.get(k, {}).get("name") or k
    nb = names.get(b) or table.players.get(b, {}).get("name") or b
    return table.game(k, nk, b, nb, {0: 0.0, 1: 1.0, 2: 0.5}[res], t)


def events(frags, duels):
    """frag lines and game lines in time order: ("f", line) and ("d", line)"""
    ev = [(float(f.get("t") or 0), 0, "f", f) for f in frags] + [(float(d.get("t") or 0), 1, "d", d) for d in duels]
    ev.sort(key=lambda x: x[:2])
    return [(x[2], x[3]) for x in ev]


def replay_all(table, frags, duels, names=None):
    """frags and games, in time order, onto a table: what tools/board_merge.py works the board out with"""
    for kind, line in events(frags, duels):
        if kind == "f":
            replay(table, [line], names)
        else:
            apply_game(table, line, names)
    return table


def load_board(path):
    """a board.json written by tools/board_merge.py, or None (missing, broken or of another schema)"""
    try:
        with open(path, encoding="utf-8") as f:
            b = json.load(f)
        if isinstance(b, dict) and b.get("schema") == BOARD_SCHEMA and isinstance(b.get("players"), dict):
            return b
    except Exception:                                        # noqa: BLE001 - a broken file is no board: the last one stays
        pass
    return None
