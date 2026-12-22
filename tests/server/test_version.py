"""(W-229) !version <default|rg> on the server (CLAUDE.md rule 8): server/plugin/duelbot.py under the stand-in for minqlx of
tests/server/test_server_bugs_plugin.py. Feeds the decision: may the image with !version go to the public server, 3.0d as default and
ex_3.0_2 at update 260 as rg?

    python -m tests.server.test_version [--no-brains]

  the versions     versions_from_env: BOBBY_SAVE_RG unset or not a file: one version; a file: rg, its run BOBBY_RUN_RG (else its folder)
  the command      !version alone says the version playing and both choices; a word other than default or rg gets the usage line; on a
                   server of one version it says so and switches nothing
  who and when     refused while a real game counts down or runs and while F3's start is under way ("between games"); refused to a
                   spectator while a person plays; allowed to the person in the duel in warmup and to anyone while nobody plays;
                   the version playing again: said, nothing switched
  the switch       closes the brain (one brain at a time), Bobby stands (no ready brain, his keys all zero) until the new one is ready;
                   the brain started has the named save and run; the chat says who switched and, once ready, that it is ready
  the records      the session under the old version ends with the old version's name on its end line; the next session's meta.json,
                   events and the game's end table carry ex_3.0_2; the board rates 3.0d alone (bobby:duel_gru_3_0d; a game against ex_3.0_2
                   rates nothing, W-234), and ratings.version_of shows ex_3.0_2 as 3.0-rg; a duel line of each version counts apart
  map and idle     a map change keeps the chosen version; no person connected (playing or spectating) for IDLE_DEFAULT_S: back to
                   default; a spectator connected keeps it; a switch made with nobody on (the server's console) counts from
                   the switch
  the welcome      the version line names the version playing (rg: "a rail specialist"), the next line offers !version rg and default
  the turn-over    (the server's stalls, 2026-12-19) a map's load closes the playing brain at once (one brain at a time) and settles the
                   collector there; the frame a new brain becomes ready on asks nothing of it (Bobby stands), the next one plays; the
                   map file check is said from the brain's own (desc map_check)
  live.json        the server's state for the box's maintenance jobs, written by the frame (once a second, at a game's start and end):
                   "warmup" while a person plays outside a real game, "game" while a real game counts down or runs, "warmup" again
                   with "ended" set once it ended (the game's state still in progress at its end), "idle" with nobody playing; a
                   whole JSON file every time
  the brains       (unless --no-brains) the plugin's own Brain (server/brain.py under this interpreter) started on Blood Run by a switch
                   to rg and back: each comes ready, its served_bloodrun.json names its run and holds its own save's per-player block
                   (the seven names where ex_3.0_2's block differs from 3.0d's: DMG_W, UNOWNED_IN_PAY, AIM_LABEL, ...), as the save says;
                   each is ready only once its trace is made and checked (desc warm: trace on) and its map file check made (desc
                   map_check: on this PC, no game pak: said)"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PLUG = os.path.join(ROOT, "server", "plugin")
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.server import test_server_bugs_plugin as TP  # noqa: E402

DB_WARM_EXTRA = 8                                            # (server/seat.py ServerGame.WARM_EXTRA: the warm-up's frames after the check)


class Person(TP.Player):
    def __init__(self, m, pid, sid, name, team="free"):
        super().__init__(m, pid, sid, name)
        self.team, self.told = team, []

    def tell(self, s):
        self.told.append(s)


class FakeBrain:
    """the plugin's Brain stand-in: records the save and run it was started with; ready on its first poll; answers frames"""
    made = []

    def __init__(self, mapname, mind, log, save=None, run=None):
        self.map, self.save, self.run, self.t0, self.closed = mapname, save, run, time.time(), False
        self.desc, self.failed = None, None
        self.inner = TP.Brain()
        self.proc = self.inner.proc
        FakeBrain.made.append(self)

    def poll(self):
        self.desc = dict(run=self.run or os.path.basename(os.path.dirname(self.save)), map=self.map, auto_hop=False, loadout={})
        return True

    def ask(self, kind, body, wait=1.0):
        return self.inner.ask(kind, body, wait)

    def close(self):
        self.closed = True


class NoPowerups:
    @staticmethod
    def map_pool(*a):
        pass

    @staticmethod
    def strip(*a):
        pass

    @staticmethod
    def load_map(*a):
        pass


def make(DB, mq, folder, rg=True):
    """a plugin of module DB with Bobby, a person playing and a spectator; its brain a FakeBrain of the default version, ready"""
    DB.D = folder
    DB.Brain = FakeBrain
    DB._pu = NoPowerups
    mq.world = TP.world_at(0)
    bobby = TP.Player(mq, 0, TP.BOBBY_SID, "BobbyBones")
    person = Person(mq, 1, TP.PERSON_SID, "someone")
    spec = Person(mq, 2, TP.PERSON_SID + 1, "watcher", team="spectator")
    mq.world["players"] = [bobby, person, spec]
    bot = DB.duelbot()
    C.check(set(bot.versions) == ({"default", "rg"} if rg else {"default"}), "the versions held: {}".format(sorted(bot.versions)))
    bot.ready, bot.setup_map = True, "bloodrun"
    bot.desc = dict(run=DB.run_of(bot.versions["default"]), auto_hop=False, loadout={})
    bot.brain = FakeBrain("bloodrun", False, None, save=bot.versions["default"]["save"], run=bot.versions["default"]["run"])
    bot.P = dict(run=bot.run_name(), minutes=0, version=bot.bot_version())
    bot.powerup_check = bot.autohop_next = 1e12
    bot.human_t = 0.0
    return bot, bobby, person, spec


def frames(bot, mq, k0, n):
    for k in range(k0, k0 + n):
        mq.world.update({kk: v for kk, v in TP.world_at(k).items() if kk not in ("players", "state")})
        bot.frame()


def said(mq):
    return [c for c in mq.console if isinstance(c, str) and c.startswith("msg ")]


def rules_and_records(DB, mq, tmp, saves):
    bot, bobby, person, spec = make(DB, mq, tmp)
    from server.plugin import ratings as RA
    frames(bot, mq, 0, 3)
    sess0 = bot.sess
    C.check(bot.bot_version() == "3.0d" and sess0 is not None, "the default plays first: {}".format(bot.bot_version()))
    # ---- the welcome
    w = bot.welcome(person)
    C.check(any("Current bot version" in x and "3.0d" in x for x in w) and any("!version rg" in x and "3.0-rg" in x and "rail" in x for x in w),
            "the welcome names 3.0d and offers !version rg (3.0-rg, a rail specialist): {}".format(w[-2:]))
    # ---- the command's words
    person.told.clear()
    bot.cmd_version(person, ["!version"], None)
    C.check(len(person.told) == 1 and "3.0d" in person.told[0] and "!version default" in person.told[0] and "!version rg" in person.told[0]
            and "3.0-rg" in person.told[0], "!version alone: {}".format(person.told))
    person.told.clear()
    bot.cmd_version(person, ["!version", "lg"], None)
    C.check(len(person.told) == 1 and person.told[0].startswith("Usage") and bot.choice == "default", "!version lg: {}".format(person.told))
    person.told.clear()
    bot.cmd_version(person, ["!version", "default"], None)
    C.check(bot.choice == "default" and "playing already" in person.told[0] and bot.brain is not None, "!version default while it plays: {}".format(
        person.told))
    # ---- who and when
    for state in ("countdown", "in_progress"):
        mq.world["state"] = state
        person.told.clear()
        bot.cmd_version(person, ["!version", "rg"], None)
        C.check(bot.choice == "default" and "between games" in person.told[0], "a game {}: refused ({})".format(state, person.told))
    mq.world["state"] = "warmup"
    bot.go_f3 = time.time()
    person.told.clear()
    bot.cmd_version(person, ["!version", "rg"], None)
    C.check(bot.choice == "default" and "between games" in person.told[0], "F3's start under way: refused ({})".format(person.told))
    bot.go_f3 = 0.0
    spec.told.clear()
    bot.cmd_version(spec, ["!version", "rg"], None)
    C.check(bot.choice == "default" and "Only the player in the duel" in spec.told[0], "a spectator while a person plays: refused ({})".format(spec.told))
    # ---- the switch, by the person in the duel in warmup
    n_made = len(FakeBrain.made)
    old_brain = bot.brain
    mq.console.clear()
    bot.cmd_version(person, ["!version", "rg"], None)
    C.check(bot.choice == "rg" and old_brain.closed and bot.brain is None and not bot.ready,
            "the person in the duel in warmup: switched to rg, the old brain closed, none ready")
    C.check(any("someone switched Bobby to" in x and "3.0-rg" in x for x in said(mq)), "the chat says who switched: {}".format(said(mq)))
    lines = [json.loads(x) for x in open(os.path.join(sess0, "events.jsonl")).read().splitlines()]
    C.check(lines[-1]["event"] == "end" and lines[-1]["version"] == "3.0d" and bot.sess is None,
            "the session under 3.0d ended, its end line 3.0d ({})".format(lines[-1].get("version")))
    mq.console.clear()
    mq.world.update({kk: v for kk, v in TP.world_at(3).items() if kk not in ("players", "state")})
    bot.frame()                                              # (the frame starts the new brain: setup)
    stood = [c for c in mq.console if isinstance(c, tuple) and c[0] == "input"]
    nb = FakeBrain.made[-1] if len(FakeBrain.made) > n_made else None
    C.check(nb is not None and nb.save == saves["rg"] and nb.run == "ex_3.0_2" and not bot.ready,
            "the brain started has rg's save and run ({}, {})".format(nb and nb.save, nb and nb.run))
    C.check(stood and all(c[2:7] == (0, 0, 0, 0, 0) for c in stood), "Bobby stands while it loads: {}".format(stood[:2]))
    frames(bot, mq, 4, 4)
    C.check(bot.ready and bot.brain is nb and bot.bot_version() == "3.0-rg" and bot.P["version"] == "3.0-rg",
            "ready: 3.0-rg plays ({})".format(bot.bot_version()))
    C.check(any("3.0-rg^7 is ready" in x for x in said(mq)), "the chat says it is ready: {}".format(said(mq)))
    w = bot.welcome(person)
    C.check(any("Current bot version" in x and "3.0-rg" in x and "rail specialist" in x for x in w)
            and any("!version default" in x and "3.0d" in x and "Back to our main bot" in x for x in w),
            "the welcome under rg: {}".format([x for x in w if "version" in x.lower()]))
    # ---- the records under rg
    sess1 = bot.sess
    bot.on_stats(dict(TYPE="PLAYER_STATS", DATA=dict(STEAM_ID=str(TP.BOBBY_SID), NAME="BobbyBones", WARMUP=False, ABORTED=False, KILLS=3)))
    bot.end_session()
    meta = json.load(open(os.path.join(sess1, "meta.json")))
    ev = [json.loads(x) for x in open(os.path.join(sess1, "events.jsonl")).read().splitlines()]
    vers = {e["event"]: e.get("version") for e in ev if "version" in e}
    C.check(meta["version"] == "3.0-rg" and meta["policy"] == "ex_3.0_2" and vers == {"player_stats": "3.0-rg", "end": "3.0-rg"},
            "the session under rg: meta version {}, policy {}; events {}".format(meta["version"], meta["policy"], vers))
    C.check(RA.version_of("ex_3.0_2") == "3.0-rg" and RA.version_of("3.0-rg") == "3.0-rg" and RA.version_of("duel_gru_3_0d") == "3.0d", "ratings.version_of: ex_3.0_2 shown as 3.0-rg, 3.0d")
    table = RA.Table() if hasattr(RA, "Table") else None
    if table is not None:
        for net, sc in (("duel_gru_3_0d", [3, 10]), ("ex_3.0_2", [10, 3])):
            RA.apply_game(table, dict(t=time.time(), key="p:someone", net=net, version=RA.version_of(net), score=sc, forfeit=0, kind="game",
                                      minutes=10.0, owner=0))
        keys = sorted(k for k in table.players if k.startswith(RA.BOT))
        C.check(keys == [RA.BOT + "duel_gru_3_0d"] and table.players["p:someone"]["games"] == 1,
                "the board rates 3.0d only; 3.0-rg's game rates nothing, the person's row included (W-234): {}, games {}".format(
                    keys, table.players["p:someone"]["games"]))
    recs = {}
    for d in (dict(version="3.0d", net="duel_gru_3_0d"), dict(version="ex_3.0_2", net="ex_3.0_2")):
        recs[RA.line_version(d)] = 1
    C.check(sorted(recs) == ["3.0-rg", "3.0d"], "a duel line of each version counts apart: {}".format(sorted(recs)))
    # ---- a map change keeps the choice
    mq.cvars["mapname"] = "aerowalk"
    bot.on_map("aerowalk", "duel")
    bot.want_map = "aerowalk"
    n_made = len(FakeBrain.made)
    bot.next_check = 0.0
    frames(bot, mq, 8, 1)
    nb = FakeBrain.made[-1] if len(FakeBrain.made) > n_made else None
    C.check(nb is not None and nb.map == "aerowalk" and nb.save == saves["rg"] and bot.choice == "rg",
            "a map change: the new map's brain is rg's ({})".format(nb and (nb.map, nb.save)))
    frames(bot, mq, 9, 2)
    # ---- nobody playing: a spectator may switch; idle
    person.team = "spectator"
    bot.on_roster_change()
    spec.told.clear()
    bot.cmd_version(spec, ["!version", "default"], None)
    C.check(bot.choice == "default" and not spec.told, "nobody plays: a spectator switches to default ({})".format(spec.told))
    frames(bot, mq, 11, 3)
    bot.cmd_version(spec, ["!version", "rg"], None)
    frames(bot, mq, 14, 3)
    t0 = time.time()
    clock = [t0]
    real = DB.time.time
    DB.time.time = lambda: clock[0]
    try:
        mq.world["players"] = [bobby, spec]                  # (a spectator connected: rg stays)
        bot.on_roster_change()
        for dt in (1.0, 60.0, DB.IDLE_DEFAULT_S + 10.0):
            clock[0] = t0 + dt
            bot.idle_check = 0.0
            bot.frame()
        C.check(bot.choice == "rg", "a spectator connected for {:.0f} s: rg stays".format(DB.IDLE_DEFAULT_S + 10.0))
        mq.world["players"] = [bobby]
        bot.on_roster_change()
        base = clock[0]
        for dt in (1.0, 60.0, DB.IDLE_DEFAULT_S - 5.0):
            clock[0] = base + dt
            bot.idle_check = 0.0
            bot.roster_t = 0.0
            bot.frame()
        mid = bot.choice
        clock[0] = base + DB.IDLE_DEFAULT_S + 5.0
        bot.idle_check = 0.0
        bot.roster_t = 0.0
        bot.frame()
        C.check(mid == "rg" and bot.choice == "default", "nobody connected: rg at {:.0f} s, default after {:.0f} s ({} then {})".format(
            DB.IDLE_DEFAULT_S - 5.0, DB.IDLE_DEFAULT_S + 5.0, mid, bot.choice))
        clock[0] += 3600.0                                   # (an hour with nobody on, then a switch by the console)
        bot.idle_check = 0.0
        bot.frame()
        bot.switch("rg")
        for dt in (1.0, DB.IDLE_DEFAULT_S - 5.0):
            bot.idle_check = 0.0
            bot.roster_t = 0.0
            clock[0] += dt if dt == 1.0 else dt - 1.0
            bot.frame()
        mid = bot.choice
        clock[0] += 10.0
        bot.idle_check = 0.0
        bot.frame()
        C.check(mid == "rg" and bot.choice == "default", "a switch made with nobody on (the console's) stays {:.0f} s, then default "
                "({} then {})".format(DB.IDLE_DEFAULT_S, mid, bot.choice))
    finally:
        DB.time.time = real


def turnover_and_live(DB, mq, tmp):
    """(2026-12-19) a map's load, the brain's turn-over frame, live.json"""
    mq.cvars["mapname"] = "bloodrun"
    mq.world["state"] = "warmup"
    bot, bobby, person, spec = make(DB, mq, tmp)
    frames(bot, mq, 0, 2)
    old = bot.brain
    asked = []
    ask0 = FakeBrain.ask

    def ask_count(self, kind, body, wait=1.0):
        asked.append(self)
        return ask0(self, kind, body, wait)
    FakeBrain.ask = ask_count
    log0 = len(open(os.path.join(tmp, "duelbot.log")).read().splitlines())
    try:
        bot.on_map("bloodrun", "duel")
        C.check(old.closed and bot.brain is None and bot.next_brain is None and not bot.ready,
                "a map's load closes the playing brain at once: none open, none ready")
        bot.next_check = 0.0
        frames(bot, mq, 2, 1)                                # (the frame starts the new brain)
        nb = bot.next_brain
        C.check(nb is not None and bot.brain is None and not asked, "the next frame starts a new brain and asks nothing")
        nb.desc = None
        poll0 = nb.poll

        def poll_with_check():
            ok = poll0()
            nb.desc["map_check"] = dict(game="ab" * 32, his="ab" * 32, same=True)
            return ok
        nb.poll = poll_with_check
        mq.console.clear()
        frames(bot, mq, 3, 1)                                # (it becomes ready on this frame)
        stood = [c for c in mq.console if isinstance(c, tuple) and c[0] == "input"]
        C.check(bot.ready and bot.brain is nb and not asked and stood and all(c[2:7] == (0, 0, 0, 0, 0) for c in stood),
                "the frame the brain becomes ready on asks nothing of it and Bobby stands ({} asks, inputs {})".format(len(asked), stood[:1]))
        frames(bot, mq, 4, 1)
        C.check(len(asked) == 1 and asked[0] is nb, "the next frame plays: one frame asked of the new brain ({})".format(len(asked)))
        lines = open(os.path.join(tmp, "duelbot.log")).read().splitlines()[log0:]
        C.check(any("gc:" in x and "a map's load" in x for x in lines) and any("map file check bloodrun: the game's abababab" in x and
                                                                                   x.endswith("same") for x in lines),
                "the collector settled at the map's load; the map file check said from the brain's: {}".format(
                    [x for x in lines if "gc:" in x or "map file" in x]))
    finally:
        FakeBrain.ask = ask0
    # ---- live.json
    path = os.path.join(tmp, "live.json")

    def live():
        bot.idle_check = 0.0
        frames(bot, mq, 5, 1)
        return json.load(open(path))
    mq.world["state"] = "warmup"
    a = live()
    C.check(a["state"] == "warmup" and a["map"] == "bloodrun" and abs(a["t"] - time.time()) < 5, "a person plays in warmup: {}".format(a))
    mq.world["state"] = "countdown"
    b = live()
    C.check(b["state"] == "game" and b["since"] >= a["since"], "a real game counts down: {}".format(b))
    mq.world["state"] = "in_progress"
    bot.on_game_start({})
    c = json.load(open(path))
    C.check(c["state"] == "game", "the game's start writes it at once: {}".format(c))
    bot.on_game_end({"ABORTED": False})
    d = json.load(open(path))
    C.check(d["state"] == "warmup" and d["ended"] > 0 and d["ended"] >= c["since"],
            "its end (the game's state still in progress) writes it at once: warmup, ended set ({})".format(d))
    mq.world["state"] = "warmup"
    person.team = "spectator"
    bot.on_roster_change()
    e = live()
    C.check(e["state"] == "idle" and e["ended"] == d["ended"], "nobody plays: idle, the last end kept ({})".format(e))
    person.team = "free"
    bot.on_roster_change()


def one_version(DB, mq, tmp):
    os.environ.pop("BOBBY_SAVE_RG", None)
    bot, bobby, person, spec = make(DB, mq, tmp, rg=False)
    person.told.clear()
    bot.cmd_version(person, ["!version", "rg"], None)
    C.check(bot.choice == "default" and "only version" in person.told[0], "one version on the server: {}".format(person.told))
    C.check(not any("!version" in x for x in bot.welcome(person)), "one version: the welcome offers no !version")
    env = dict(BOBBY_SAVE="/x/policy.pt", BOBBY_SAVE_RG=os.path.join(tmp, "nowhere.pt"))
    C.check(set(DB.versions_from_env(env)) == {"default"}, "BOBBY_SAVE_RG not a file: one version")


def brains(DB, mq, tmp, saves, block_of):
    """the plugin's own Brain, the real brain process, through a switch to rg and back"""
    a = block_of(saves["default"])
    b = block_of(saves["rg"])
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    mq.cvars["mapname"] = "bloodrun"
    bot, bobby, person, spec = make(DB, mq, tmp)
    DB.Brain = DB.__dict__["_RealBrain"]                     # (after make(): the plugin's own Brain, a real brain process)
    DB.PY, DB.BRAIN = sys.executable, os.path.join(ROOT, "server", "brain.py")
    bot.brain = None
    for key, run, blk in (("rg", "ex_3.0_2", b), ("default", "duel_gru_3_0d", a)):
        served = os.path.join(tmp, "served_bloodrun.json")
        if os.path.exists(served):
            os.replace(served, served + ".before_" + key)
        if bot.choice == key:
            bot.switch(key)
        else:
            bot.cmd_version(person, ["!version", key], None)
        t0 = time.time()
        while not bot.ready and time.time() - t0 < 300:
            frames(bot, mq, 0, 1)
            time.sleep(0.2)
        C.check(bot.ready and bot.desc.get("run") == run, "{}: the brain process came ready in {:.0f} s, its run {}".format(
            key, time.time() - t0, (bot.desc or {}).get("run")))
        wm, mc = (bot.desc or {}).get("warm") or {}, (bot.desc or {}).get("map_check") or {}
        C.check(wm.get("trace") == "on" and wm.get("checked") == wm.get("frames", 0) - DB_WARM_EXTRA and ("game" in mc or "error" in mc),
                "{}: ready once its trace is made and checked ({}) and its map file check made ({})".format(key, wm, mc))
        for _ in range(50):
            if os.path.exists(served):
                break
            time.sleep(0.2)
        sv = json.load(open(served))
        got = {k: sv["settings"].get(k) for k in differ}
        C.check((sv.get("desc") or {}).get("run") == run and all(str(got[k]) == str(blk.get(k)) for k in differ),
                "{}: served_bloodrun.json names {} and holds its save's own {} of the {} names that differ between the two saves: {}".format(
                    key, (sv.get("desc") or {}).get("run"), sum(str(got[k]) == str(blk.get(k)) for k in differ), len(differ), differ))
    for b_ in (bot.brain, bot.next_brain):
        if b_ is not None:
            b_.close()


def main():
    main_root = C.setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.join(main_root, "data", "runs", "duel_gru_3_0d", "policy.pt"))
    ap.add_argument("--save-rg", default=os.path.join(main_root, "data", "exploiters", "ex_3.0_2", "policy_u260.pt"))
    ap.add_argument("--no-brains", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="qlbot2_test_version_")
    saves = {"default": a.save, "rg": a.save_rg}
    mq = TP.stub_minqlx()
    sys.path.insert(0, PLUG)
    os.environ.update(BOBBY_RUN="duel_gru_3_0d", BOBBY_SAVE=a.save, BOBBY_SAVE_RG=a.save_rg, BOBBY_RUN_RG="ex_3.0_2", LAB_MAP="bloodrun")
    import duelbot as DB
    DB._RealBrain = DB.Brain
    rules_and_records(DB, mq, tmp, saves)
    turnover_and_live(DB, mq, tempfile.mkdtemp(prefix="qlbot2_test_version_turn_"))
    if not a.no_brains:
        from server.seat import save_block

        def block_of(p):
            return {k: v for part in save_block(p)[0].values() for k, v in part.items()}
        os.environ.update(BOBBY_SAVE_RG=a.save_rg)
        tmp2 = tempfile.mkdtemp(prefix="qlbot2_test_version_brains_")
        brains(DB, mq, tmp2, saves, block_of)
    tmp3 = tempfile.mkdtemp(prefix="qlbot2_test_version_one_")
    one_version(DB, mq, tmp3)
    C.finish()


if __name__ == "__main__":
    main()
