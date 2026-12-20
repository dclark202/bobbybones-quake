"""The server's plugins say and write what their names say (CLAUDE.md rule 8), without a game server: minqlx is stood in for by a module
made here that records what a plugin asks of it. Feeds the decision: may the one image go to the public server with these plugins (one aim,
the version named from the save's run, the public welcome, the frame-time file the spar compares against)?

    python -m tests.server.test_plugins

  the chat           no plugin file of server/plugin/ mentions "!aim" or "!weapons" (one aim, no weapon dial); "!version" only duelbot.py
                     (the owner's word 2026-12-19, W-229: !version <default|rg>; its rules: tests/server/test_version.py)
  version name       duel_gru_3_0d is "3.0d" (ratings.version_of, the one rule duelbot and the brain's mind view read); duelbot's
                     bot_version() names the run of BOBBY_RUN before a brain is ready and the brain's run after
  bot_updated        BOBBY_UPDATED 2026-12-09 is said "9 Dec. 2026"; without it, the save's file date
  welcome and help   the welcome is the public server's: who he is, how to play (F3, maps), the leaderboard's lines, the project, the
                     Discord, "Current bot version: 3.0d (last updated ...)"; !help is HELP and the leaderboard's HELP; none names an aim
                     level, a version switch or the weapon dial on a server of one version (no BOBBY_SAVE_RG)
  timing.txt         2,400 frames make one line in the first repository's format (plugins/duelbot.py time_note at c4a9827), its numbers
                     the frames' own (the median, the percentiles as numpy's, the longest, the shares over 15 and 25 ms); after its old
                     fields (2026-12-19) the time between the frame hook's calls (median, 99th percentile, longest, the count over 50 ms)
                     and the brain's frame (its wall time's median, 99th percentile and longest, its CPU time's median and 99th
                     percentile, its wall time beyond its CPU time: 99th percentile and longest), each the frames' own; the gc
                     settle's own collections (a map's load) are not in its gc figures
  ladder's duel line a finished duel's line in duels.jsonl carries the version of the bot playing and no aim field
  a side version     (owner 2026-12-19, W-234: "no elo change means no elo change for either bobby or the human") a duel against
                     3.0-rg (ex_3.0_2) is written to duels.jsonl with its version, and leaves the table as it was: every row's rating,
                     RD and counts equal, no row made for the bot or the person; its record counts under 3.0-rg and not in "all"; a
                     live frag against it is not rated (ratings.rated); with it playing, the board's Bobby (rated_key) is the main
                     line's network, !bobby says 3.0-rg is not rated and gives the main line's rating, and the line after a game gives its own record, unrated;
                     the person of a game against it is named in the table's names-only record (Table.note_name, from the duel's
                     start), never in a rating row, and ratings.json keeps it across a save and a load
  EU                 no plugin's text says a second (EU) server is live
  botctl's frame     (2026-12-19) on a public server (DUEL_PUBLIC=1) botctl registers none of its tools and no frame hook (its frame work,
                     !range's history, !record and !drive, serves only those tools); on a private server both
  the board's reload (2026-12-19) ladder's look for a new board.json (every 30 s) is not made while a real game counts down or runs; it is
                     made in warmup
  mind log           the brain's mind log (server/brain.py MindLog): a file over its limit is kept as mind.<date-time>.jsonl, every
                     line written once and in order, every file opening with the meta line"""
import json
import os
import re
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PLUG = os.path.join(ROOT, "server", "plugin")
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

# the first repository's timing line (plugins/duelbot.py time_note at c4a9827), as a pattern
LIVE_LINE = re.compile(r"^\d\d:\d\d:\d\d (\d+) bobbys (\d+) frames \| frame median (\S+) p90 (\S+) p99 (\S+) max (\S+), over 15 ms (\S+)%, "
                       r"over 25 ms (\S+)% \| inputs median (\S+) p99 (\S+) \| network median (\S+) p99 (\S+) \| gc (\d+)/(\d+)/(\d+) max (\S+) "
                       r"total (\S+) ms frozen")
# (2026-12-19) what follows the first repository's fields: the time between the hook's calls and the brain's wall and CPU time
MORE = re.compile(r" \| between calls median (\S+) p99 (\S+) max (\S+), over 50 ms (\d+) \| brain wall median (\S+) p99 (\S+) max (\S+), "
                  r"cpu median (\S+) p99 (\S+), off the processor p99 (\S+) max (\S+)$")


def stub_minqlx():
    """a stand-in for minqlx: a Plugin base that records hooks, commands and chat; the cvars and console as plain records"""
    m = types.ModuleType("minqlx")
    m.RET_STOP_ALL, m.RET_USAGE, m.PRI_HIGH = 1, 2, 3
    m.console = []
    m.cvars = {"mapname": "bloodrun"}
    m.console_print = lambda s: m.console.append(s)
    m.console_command = lambda s: m.console.append("cmd " + s)
    m.get_cvar = lambda name: m.cvars.get(name)
    m.thread = m.next_frame = lambda f: f                    # (decorators: run in place here)
    m.delay = lambda secs: (lambda f: f)

    class Plugin:
        _loaded_plugins = {}
        game = None

        def add_hook(self, *a, **k):
            self.__dict__.setdefault("hooks", []).append(a[0])

        def add_command(self, name, *a, **k):
            self.__dict__.setdefault("commands", []).append(name if isinstance(name, str) else name[0])

        def players(self):
            return []

        def msg(self, s):
            m.console.append("msg " + s)

        def set_cvar(self, k, v):
            m.cvars[k] = v
    m.Plugin = Plugin
    sys.modules["minqlx"] = m
    return m


class Person:
    steam_id, id, team, clean_name = 76561190000000001, 3, "free", "someone"

    def __init__(self):
        self.told = []

    def tell(self, s):
        self.told.append(s)


def main():
    C.setup()
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="qlbot2_test_plugins_")
    # ---- the chat
    files = sorted(f for f in os.listdir(PLUG) if f.endswith(".py"))
    for word in ("!aim", "!weapons"):
        hits = [f for f in files if word in open(os.path.join(PLUG, f), encoding="utf-8").read()]
        C.check(not hits, "no plugin file mentions {} ({} files read; in: {})".format(word, len(files), hits))
    hits = [f for f in files if "!version" in open(os.path.join(PLUG, f), encoding="utf-8").read()]
    C.check(hits == ["duelbot.py"], "!version is duelbot.py's only (W-229; in: {})".format(hits))
    eu = re.compile(r"both servers|both public servers|Both BobbyBones servers|\(US and EU\)|EU server is (up|live|open)")
    hits = [f for f in files if eu.search(open(os.path.join(PLUG, f), encoding="utf-8").read())]
    C.check(not hits, "no plugin file says a second (EU) server is live (in: {})".format(hits))
    # ---- the plugins under the stand-in
    mq = stub_minqlx()
    sys.path.insert(0, PLUG)
    save = os.path.join(tmp, "policy.pt")
    with open(save, "w") as f:
        f.write("a save's stand-in: only its date is read here")
    os.utime(save, (1796819002.0, 1796819002.0))
    os.environ.update(BOBBY_RUN="duel_gru_3_0d", BOBBY_SAVE=save, LADDER_DIR=tmp)
    os.environ.pop("BOBBY_UPDATED", None)
    os.environ.pop("BOBBY_SAVE_RG", None)                    # (a server of one version)
    import ratings
    import duelbot as DB
    import ladder as LD
    DB.D = tmp
    # ---- version name
    C.check(ratings.version_of("duel_gru_3_0d") == "3.0d", "ratings.version_of(duel_gru_3_0d) = {}".format(ratings.version_of("duel_gru_3_0d")))
    C.check(DB._ra.version_of is ratings.version_of, "duelbot reads the version name from ratings.version_of, the one rule")
    C.check(not hasattr(DB, "VERSION") and not hasattr(DB, "AIM_LEVELS") and not hasattr(DB, "AIM_SAY"),
            "duelbot has no hard-coded version and no aim levels")
    bot = DB.duelbot()
    C.check(not any(hasattr(bot, n) for n in ("cmd_aim", "set_aim", "aim_level", "aim_here", "aim", "aim_want")),
            "the plugin has no aim command, setting or answer")
    C.check("aim" not in bot.commands and "weapons" not in bot.commands and "version" in bot.commands,
            "its chat commands: {}".format(bot.commands))
    C.check(bot.bot_version() == "3.0d", "bot_version() before a brain is ready: {} (BOBBY_RUN duel_gru_3_0d)".format(bot.bot_version()))
    bot.desc = dict(run="duel_gru_3_0d")
    C.check(bot.bot_version() == "3.0d" and bot.run_name() == "duel_gru_3_0d", "bot_version() once the brain said its run: {}".format(bot.bot_version()))
    # ---- bot_updated
    import time
    t = time.localtime(1796819002.0)
    want = "{} {} {}".format(t.tm_mday, DB.MONTHS[t.tm_mon - 1], t.tm_year)
    C.check(bot.bot_updated() == want, "without BOBBY_UPDATED, the save's file date: {} (want {})".format(bot.bot_updated(), want))
    os.environ["BOBBY_UPDATED"] = "2026-12-09"
    C.check(bot.bot_updated() == "9 Dec. 2026", "BOBBY_UPDATED 2026-12-09 is said {}".format(bot.bot_updated()))
    # ---- welcome and help, with the leaderboard loaded
    lad = LD.ladder()
    mq.Plugin._loaded_plugins.update(ladder=lad, duelbot=bot)
    who = Person()
    bot.on_player_loaded(who)
    w = who.told
    plain = [re.sub(r"\^\d", "", s) for s in w]
    print("      the welcome:\n" + "\n".join("        " + s for s in plain))
    C.check(plain[0].startswith("I'm BobbyBones, the learning Quake bot.") and "F3" in plain[1] and "!maps" in plain[1],
            "the welcome opens with who he is and how to play (F3, maps)")
    C.check(any(s == re.sub(r"\^\d", "", x) for x in lad.welcome_lines(who) for s in plain) and len(lad.welcome_lines(who)) >= 1,
            "the leaderboard's welcome lines are in it ({})".format(len(lad.welcome_lines(who))))
    C.check(any("Duel record" in s for s in plain), "the record line is in it")
    shared = re.sub(r"\^\d", "", lad.SHARED_WELCOME)
    C.check(shared == "The BobbyBones leaderboard: see my rank !bobby (!top for the whole board). Every frag between you and me in a game counts",
            "the shared board's welcome line names one server: {}".format(shared))
    C.check(plain[-3] == "See more about the project: github.com/dclark202/bobbybones-quake" and plain[-2].startswith("Join the discord:"),
            "the project's and the Discord's lines")
    C.check(plain[-1] == "Current bot version: 3.0d (last updated 9 Dec. 2026)", "the last line: {}".format(plain[-1]))
    who2 = Person()
    bot.cmd_help(who2, ["!help"], None)
    C.check(who2.told == bot.HELP + [lad.HELP], "!help is HELP and the leaderboard's HELP ({} lines)".format(len(who2.told)))
    said = " ".join(w + who2.told)
    C.check(not re.search(r"!aim|!version|!weapons|[Aa]im level|aim max|aim default", said), "the welcome and !help name no aim level, "
            "version switch or weapon dial")
    # ---- timing.txt
    rng = np.random.default_rng(3)
    fr, ins, net = rng.gamma(4.0, 2.0, 2400), rng.gamma(4.0, 0.4, 2400), rng.gamma(4.0, 0.6, 2400)
    fr[:30] = 30.0                                           # (some frames over 25 ms)
    wl, cp, gp = rng.gamma(4.0, 3.0, 2400), None, 25.0 + rng.gamma(1.0, 0.5, 2400)
    cp = wl * rng.uniform(0.6, 1.0, 2400)
    gp[100:107] = 60.0 + np.arange(7)                        # (seven late frames)
    for k in range(2399):
        bot.time_note(float(fr[k]), float(ins[k]), float(net[k]), float(wl[k]), float(cp[k]), float(gp[k]))
    C.check(not os.path.exists(os.path.join(tmp, "timing.txt")), "no line before 2,400 frames")
    bot.time_note(float(fr[2399]), float(ins[2399]), float(net[2399]), float(wl[2399]), float(cp[2399]), float(gp[2399]))
    lines = open(os.path.join(tmp, "timing.txt"), encoding="utf-8").read().splitlines()
    print("      " + lines[-1])
    m = LIVE_LINE.match(lines[-1]) if len(lines) == 1 else None
    m2 = MORE.search(lines[-1]) if m is not None else None
    C.check(m2 is not None and m2.start() == m.end(), "the new fields follow the first repository's, at the line's end")
    if m2 is not None:
        g2 = [float(x) for x in m2.groups()]
        off = wl - cp
        want2 = [np.median(gp), np.percentile(gp, 99), gp.max(), (gp > 50).sum(), np.median(wl), np.percentile(wl, 99), wl.max(),
                 np.median(cp), np.percentile(cp, 99), np.percentile(off, 99), off.max()]
        bad2 = [(i, g2[i], round(float(v), 3)) for i, v in enumerate(want2) if abs(g2[i] - float(v)) > 0.005 + 1e-9]
        C.check(not bad2 and g2[3] == 7, "the time between calls and the brain's wall and CPU times are the frames' own (differ: {})".format(bad2))
    C.check(m is not None, "2,400 frames make one line in the first repository's format")
    # ---- the gc settle's own collections stay out of timing.txt's gc figures (they are not a played frame's)
    import gc as gc_
    bot.gc_n[1], bot.gc_n[2], bot.gc_n[3] = [0, 0, 0], 0.0, 0.0
    gc_.collect(0)                                           # (a collection as a played frame's: counted)
    n_before = list(bot.gc_n[1])
    bot.gc_settle("a test")
    C.check(n_before[0] >= 1 and bot.gc_n[1] == n_before, "the gc settle's collections are not counted (before {}, after {})".format(
        n_before, bot.gc_n[1]))
    gc_.unfreeze()
    if m is not None:
        g = [float(x) for x in m.groups()]
        want = [1, 2400, np.median(fr), np.percentile(fr, 90), np.percentile(fr, 99), fr.max(), 100 * (fr > 15).mean(), 100 * (fr > 25).mean(),
                np.median(ins), np.percentile(ins, 99), np.median(net), np.percentile(net, 99)]
        rounding = [0, 0] + [0.005] * 4 + [0.05] * 2 + [0.005] * 4
        bad = [(i, g[i], round(float(v), 3)) for i, (v, r) in enumerate(zip(want, rounding)) if abs(g[i] - float(v)) > r + 1e-9]
        C.check(not bad, "its numbers are the frames' own (differ: {})".format(bad))
    # ---- ladder's duel line
    bot.ready, bot.P = True, dict(run="duel_gru_3_0d", minutes=0, version="3.0d")
    lad.note_duel("k1", 0, 10.0, 3, 7, False, "game", t0=time.time() - 600)
    dl = [json.loads(x) for x in open(os.path.join(tmp, "duels.jsonl"), encoding="utf-8")]
    C.check(len(dl) == 1 and dl[0]["version"] == "3.0d" and dl[0]["net"] == "duel_gru_3_0d" and "aim" not in dl[0],
            "a finished duel's line: version 3.0d, net duel_gru_3_0d, no aim field ({})".format(sorted(dl[0]) if dl else None))
    # ---- a side version (ratings.SIDE): written down, rates nothing
    import copy
    before = copy.deepcopy(lad.table.players)
    rec0 = copy.deepcopy(lad.duel_record())
    bot.P = dict(run="ex_3.0_2", minutes=0, version="3.0-rg")
    lad.note_duel("k1", 0, 10.0, 9, 4, False, "game", net="ex_3.0_2", version="3.0-rg", t0=time.time() - 600)
    lad.note_duel("k_new", 0, 10.0, 2, 10, False, "game", net="ex_3.0_2", version="3.0-rg", t0=time.time() - 300)
    dl = [json.loads(x) for x in open(os.path.join(tmp, "duels.jsonl"), encoding="utf-8")]
    C.check(len(dl) == 3 and [d["version"] for d in dl[1:]] == ["3.0-rg", "3.0-rg"] and [d["net"] for d in dl[1:]] == ["ex_3.0_2"] * 2,
            "two duels against 3.0-rg written down: {}".format([(d["net"], d["version"]) for d in dl]))
    C.check(lad.table.players == before and "k_new" not in lad.table.players and ratings.BOT + "ex_3.0_2" not in lad.table.players,
            "the table after them is as before, every rating, RD and count ({} rows; k_new and bobby:ex_3.0_2 have none)".format(len(lad.table.players)))
    lad._rec = None
    rec1 = lad.duel_record()
    C.check(rec1["all"] == rec0["all"] and rec1.get("3.0-rg") == [1, 1, 0] and rec1.get("3.0d") == rec0.get("3.0d"),
            "the record: all {} as before, 3.0-rg {} apart".format(rec1["all"], rec1.get("3.0-rg")))
    C.check(not ratings.rated(dict(state="in_progress", net="ex_3.0_2")) and ratings.rated(dict(state="in_progress", net="duel_gru_3_0d"))
            and not ratings.rated(dict(state="warmup", net="duel_gru_3_0d")), "a live frag against 3.0-rg is not rated; 3.0d's is, warmup's is not")
    C.check(lad.bobby_key() == ratings.BOT + "ex_3.0_2" and lad.rated_key() == ratings.BOT + "duel_gru_3_0d",
            "3.0-rg playing: the board's Bobby is {}".format(lad.rated_key()))
    who3 = Person()
    lad.cmd_bobby(who3, ["!bobby"], None)
    C.check(who3.told and "3.0-rg" in who3.told[0] and "not rated" in who3.told[0] and len(who3.told) >= 2
            and "rating ^2{:.0f}^7".format(lad.table.players[ratings.BOT + "duel_gru_3_0d"]["r"]) in who3.told[1],
            "!bobby under 3.0-rg: {}".format([re.sub(r"\^\d", "", x) for x in who3.told]))
    el = lad.end_lines()
    C.check(len(el) == 1 and "3.0-rg" in el[0] and "1-1" in el[0] and "not rated" in el[0], "the line after a game under 3.0-rg: {}".format(el))
    pp = types.SimpleNamespace(steam_id=76561190000000042, clean_name="rgonly", team="free")
    bp = types.SimpleNamespace(steam_id=90071992547409920, clean_name="BobbyBones", team="free")
    lad.duel = dict(t0=time.time(), score=[0, 0])
    lad.duel_track(bot, [(pp, 0), (bp, 0)])
    kp = lad.key(pp)
    C.check(lad.duel.get("net") == "ex_3.0_2" and lad.table.names.get(kp, {}).get("name") == "rgonly" and kp not in lad.table.players,
            "a game against 3.0-rg names its person in the names-only record ({}), no rating row".format(lad.table.names.get(kp)))
    lad.table.dirty = True
    lad.table.save()
    t2 = ratings.Table(lad.table.path)
    C.check(t2.names.get(kp, {}).get("name") == "rgonly" and t2.players == lad.table.players,
            "ratings.json keeps the record across a save and a load, the rows as they were")
    lad.duel = None
    bot.P = dict(run="duel_gru_3_0d", minutes=0, version="3.0d")
    # ---- botctl's frame hook: a private server's tools only
    import importlib
    for pub, want in (("1", False), ("", True)):
        os.environ["DUEL_PUBLIC"] = pub
        import botctl as BC
        BC = importlib.reload(BC)
        bc = BC.botctl()
        hooks, cmds = getattr(bc, "hooks", []), getattr(bc, "commands", [])
        C.check(("frame" in hooks) == want and ("range" in cmds) == want and ("player_loaded" in hooks),
                "botctl, DUEL_PUBLIC={!r}: frame hook {}, its tools {} (hooks {}, commands {})".format(pub, "frame" in hooks, bool(cmds), hooks, cmds))
    os.environ.pop("DUEL_PUBLIC", None)
    # ---- the board's reload: between games only
    looked = []
    bc0 = lad.board_check
    lad.board_check = lambda: looked.append(1)
    try:
        for st, want in (("in_progress", 0), ("countdown", 0), ("warmup", 1)):
            lad.game = types.SimpleNamespace(state=st)
            lad.next_board = 0.0
            n0 = len(looked)
            lad.on_frame()
            C.check(len(looked) - n0 == want, "ladder looks for a new board in state {}: {}".format(st, "yes" if len(looked) > n0 else "no"))
    finally:
        lad.board_check = bc0
        del lad.game
    # ---- the brain's mind log (server/brain.py MindLog)
    from server import brain as BR
    md = tempfile.mkdtemp(prefix="qlbot2_test_mind_")
    meta = dict(k="meta", map="bloodrun", version="3.0d")
    ml = BR.MindLog(md, meta, rotate=4000)
    for k in range(200):
        ml.write(dict(k="f", t=float(k), map="bloodrun", pad="x" * 40))
    ml.close()
    ml.th.join(timeout=20)
    files = sorted(os.listdir(md))
    recs = {f: [json.loads(x) for x in open(os.path.join(md, f), encoding="utf-8")] for f in files}
    kept = [f for f in files if re.match(r"^mind\.\d{8}-\d{6}(-\d+)?\.jsonl$", f)]
    frames = sorted(r["t"] for v in recs.values() for r in v if r["k"] == "f")
    C.check("mind.jsonl" in files and len(kept) >= 2, "a mind log over its limit is kept as mind.<date-time>.jsonl ({} kept)".format(len(kept)))
    C.check(frames == [float(k) for k in range(200)], "every line written once, in order across the files ({} lines)".format(len(frames)))
    C.check(all(v[0]["k"] == "meta" for v in recs.values()), "every file opens with the meta line")
    C.check(all(os.path.getsize(os.path.join(md, f)) <= 4000 + 200 for f in kept), "no kept file runs past the limit by more than a line")
    C.finish()


if __name__ == "__main__":
    main()
