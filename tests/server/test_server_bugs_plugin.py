"""(W-S07) The plugin's frame reads the game once for what it needs and writes what it wrote before (CLAUDE.md rule 8): server/plugin/
duelbot.py under a stand-in for minqlx made here that counts what the plugin asks of it. Feeds the decision: may the image with the
plugin's faster frame go to the public server?

    python -m tests.server.test_server_bugs_plugin

  the snapshot   carries each seat's ground flag (minqlx.on_ground: the game's groundEntityNum) and damage-taken counter, and each item's
                 dropped flag (item_states' eighth field), as the brain's server/seat.py reads them
  one read       a frame of play asks the game once for each player's view, once for each player's last keys, once for the projectiles
                 and once for the items (the frames.csv row reuses the snapshot's), and reads the game's state (minqlx.Game) at most once;
                 the players are read once a second, and again after a team change; the map's name, the time limit and the overtime
                 once a second
  the row        the frames.csv row shows the views, the other's keys, the projectiles' count and the level time the game gave that frame
  events         a session's events.jsonl, kept open, holds every event in order once the session ends (each line flushed by then)
  write_msg      the brain's message is written whole to a file that takes at most 3 bytes a call and sometimes none
                 (server/brain.py), and read back equal

    driver(DB, mq, folder, frames) runs a session of frames through a duelbot module DB under the stand-in mq (also used to compare the
    files the plugin writes with another version's: the same frames, the same clock)"""
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PLUG = os.path.join(ROOT, "server", "plugin")
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

BOBBY_SID, PERSON_SID = 90071996842377216, 76561190000000001


def stub_minqlx(item_fields=8):
    """a stand-in for minqlx whose game functions answer from m.world (set each frame) and count their calls in m.calls"""
    m = types.ModuleType("minqlx")
    m.RET_STOP_ALL, m.RET_USAGE, m.PRI_HIGH = 1, 2, 3
    m.console, m.calls = [], {}
    m.cvars = {"mapname": "bloodrun", "timelimit": "10", "g_overtime": "120", "g_factory": "duel"}
    m.world = {}

    def counted(name, fn):
        def f(*a):
            m.calls[name] = m.calls.get(name, 0) + 1
            return fn(*a)
        return f
    m.console_print = lambda s: m.console.append(s)
    m.console_command = lambda s: m.console.append("cmd " + s)
    m.get_cvar = counted("get_cvar", lambda name: m.cvars.get(name))
    m.thread = m.next_frame = lambda f: f
    m.view_angles = counted("view_angles", lambda i: m.world["views"][i])
    m.ran_usercmd = counted("ran_usercmd", lambda i: m.world["ucs"][i])
    m.missiles = counted("missiles", lambda: list(m.world["missiles"]))
    m.item_states = counted("item_states", lambda: (m.world["level"], [it[:item_fields] for it in m.world["items"]]))
    m.key_counts = counted("key_counts", lambda i: (1, 2, 3, 4, 5, 6))
    m.on_ground = counted("on_ground", lambda i: m.world["ground"][i])
    m.get_configstring = counted("get_configstring", lambda i: {13: "0", 14: "0"}.get(i, ""))
    m.set_bot_input = lambda *a: m.console.append(("input",) + a)
    m.set_bot_substeps = lambda *a: None

    class Game:
        def __init__(self):
            m.calls["Game"] = m.calls.get("Game", 0) + 1
            self.state = m.world.get("state", "warmup")

    class Plugin:
        _loaded_plugins = {}

        @property
        def game(self):
            return Game()

        def add_hook(self, *a, **k):
            self.__dict__.setdefault("hooks", {})[a[0]] = a[1]

        def add_command(self, name, *a, **k):
            pass

        def players(self):
            m.calls["players"] = m.calls.get("players", 0) + 1
            return list(m.world["players"])

        def msg(self, s):
            m.console.append("msg " + s)

        def set_cvar(self, k, v):
            m.cvars[k] = v
    m.Plugin = Plugin
    sys.modules["minqlx"] = m
    return m


class Obj:
    def __init__(self, **k):
        self.__dict__.update(k)


class Player:
    def __init__(self, m, pid, sid, name):
        self.m, self.id, self.steam_id, self.clean_name, self.team = m, pid, sid, name, "free"
        self.cvars = {"cg_autoHop": "0"}

    @property
    def state(self):
        w = self.m.world["seats"][self.id]
        guns = Obj(**{g: True for g in ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")})
        ammo = Obj(**{g: 10 + self.id for g in ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")})
        return Obj(health=w["h"], armor=w["a"], position=w["pos"], velocity=w["vel"], weapon=w["weapon"], weapons=guns, ammo=ammo)

    @property
    def stats(self):
        w = self.m.world["seats"][self.id]
        return Obj(score=w["score"], kills=w["kills"], deaths=0, damage_dealt=w["dd"], damage_taken=w["dt"])

    @property
    def health(self):
        return self.state.health


class Brain:
    """the brain's stand-in: answers every frame with a command (a pickup on every fifth) and keeps the snapshots it was sent"""

    def __init__(self):
        self.snaps, self.n = [], 0
        self.proc = Obj(poll=lambda: None)

    def ask(self, kind, body, wait=1.0):
        self.snaps.append(body)
        self.n += 1
        return ("cmd", dict(cmd=[127, 0, 0, self.n % 2, 5, 1.5 + self.n, 30.0 - self.n], visible=self.n % 3 == 0, intent=0, events=[],
                            ms=1.0, pickups=[(0, "item_armor_shard")] if self.n % 5 == 0 else [], ms_inputs=0.5, ms_network=0.7))


def world_at(k):
    """the game's frame k, made here: two players moving, a projectile on odd frames, items (the last a dropped weapon, taken at frame 7)"""
    seats = {i: dict(h=100 - k if i else 125, a=k, pos=(100.0 + 3 * k + i, 20.0 * i, 24.0), vel=(320.0, -k, 0.0), weapon=5 + i,
                     score=k // 4, kills=k // 4, dd=10 * k, dt=7 * k) for i in (0, 1)}
    items = [(60, "item_armor_shard", 10.0, 20.0, 30.0, 1, 0, 0), (61, "weapon_railgun", 40.0, 50.0, 60.0, 1, 0, 0),
             (62, "weapon_railgun", 45.0, 50.0, 60.0, 1 if k < 7 else 0, 30000, 1)]
    return dict(seats=seats, items=items, level=1000 + 25 * k, state="warmup",
                views={0: (1.0 + k, 2.0 - k, 0.0), 1: (-3.0, 4.0 + k, 0.0)},
                ucs={0: (0, 0, 5, 127, 0, 0, 0.0, 0.0), 1: (25 * k, k % 2, 6, -127 if k % 2 else 0, 127, 0, 0.0, 0.0)},
                missiles=[(70, 1, 5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)] if k % 2 else [], ground={0: k % 3 != 0, 1: True})


def driver(DB, mq, folder, frames, clock=None, hook=None):
    """frames of a session through the plugin module DB (its data folder folder): -> (the plugin, the brain's stand-in, the session's
    folder). clock(k): the time.time() the plugin reads on frame k (None: the real clock); hook(k, bot): run before frame k"""
    DB.D = folder
    mq.world = world_at(0)
    bobby, person = Player(mq, 0, BOBBY_SID, "BobbyBones"), Player(mq, 1, PERSON_SID, "someone")
    mq.world["players"] = [bobby, person]
    real_time = DB.time.time
    try:
        if clock is not None:
            DB.time.time = lambda: clock(cur[0])
        cur = [0]
        bot = DB.duelbot()
        bot.ready, bot.setup_map, bot.desc = True, "bloodrun", dict(run="duel_gru_3_0d", auto_hop=False, loadout={})
        bot.brain = Brain()
        bot.powerup_check = bot.autohop_next = 1e12
        bot.human_t = 0.0
        for k in range(frames):
            cur[0] = k
            mq.world.update({kk: v for kk, v in world_at(k).items()})
            if hook is not None:
                hook(k, bot)
            bot.frame()
        sess = bot.sess
        bot.end_session()
    finally:
        DB.time.time = real_time
    return bot, bot.brain, sess


def main():
    C.setup()
    tmp = tempfile.mkdtemp(prefix="qlbot2_test_server_bugs_plugin_")
    mq = stub_minqlx()
    sys.path.insert(0, PLUG)
    os.environ.update(BOBBY_RUN="duel_gru_3_0d", BOBBY_SAVE=os.path.join(tmp, "policy.pt"))
    import duelbot as DB
    per = []

    def hook(k, bot):
        per.append(dict(mq.calls))
        if k == 4:
            bot.on_roster_change(None, "free", "spectator")
    bot, brain, sess = driver(DB, mq, tmp, 6, clock=lambda k: 1796819002.0 + 0.025 * k, hook=hook)
    per.append(dict(mq.calls))
    d = [{n: per[k + 1].get(n, 0) - per[k].get(n, 0) for n in set(per[k + 1]) | set(per[k])} for k in range(len(per) - 1)]
    # ---- the snapshot
    s0 = brain.snaps[1]
    C.check([p["ground"] for p in s0["seats"]] == [True, True] and [p["ground"] for p in brain.snaps[0]["seats"]] == [False, True],
            "the snapshot carries each seat's ground flag from on_ground ({} / {})".format(
                [p["ground"] for p in brain.snaps[0]["seats"]], [p["ground"] for p in s0["seats"]]))
    C.check([p["dmg_taken"] for p in s0["seats"]] == [7, 7], "the snapshot carries each seat's damage-taken counter ({})".format(
        [p["dmg_taken"] for p in s0["seats"]]))
    C.check(all(len(it) == 8 for it in s0["items"]) and [it[7] for it in s0["items"]] == [False, False, True],
            "each item carries the game's dropped flag ({})".format([it[7] for it in s0["items"]]))
    # ---- one read
    play = d[1:]
    C.check(all(x.get("view_angles") == 2 and x.get("ran_usercmd") == 2 and x.get("missiles") == 1 and x.get("item_states") == 1 for x in play),
            "a frame asks the game once a player for the view and the keys, once for the projectiles and the items: {}".format(
                [(x.get("view_angles"), x.get("ran_usercmd"), x.get("missiles"), x.get("item_states")) for x in play]))
    C.check(all(x.get("Game", 0) <= 1 for x in d), "the game's state read at most once a frame: {}".format([x.get("Game", 0) for x in d]))
    reads = [x.get("players", 0) for x in d]
    C.check(reads == [1, 0, 0, 0, 1, 0], "the players read on the first frame, and again only after a team change (before frame 5): {}".format(reads))
    C.check(sum(x.get("get_cvar", 0) for x in d) <= 3, "the map's name, the time limit and the overtime read once in the second: {} reads".format(
        sum(x.get("get_cvar", 0) for x in d)))
    # ---- the row
    rows = [r.split(",") for r in open(os.path.join(sess, "frames.csv")).read().splitlines()]
    head, body = rows[0], rows[1:]
    col = {c: i for i, c in enumerate(head)}
    ok = len(body) == 6
    for k, r in enumerate(body):
        w = world_at(k)
        ok &= r[col["server_ms"]] == str(w["level"]) and float(r[col["b_pitch"]]) == round(w["views"][0][0], 2) \
            and float(r[col["o_yaw"]]) == round(w["views"][1][1], 2) and int(r[col["missiles"]]) == len(w["missiles"]) \
            and int(r[col["o_buttons"]]) == w["ucs"][1][1] and int(r[col["o_fwd"]]) == w["ucs"][1][3]
    C.check(ok, "the frames.csv rows show the views, the other's keys, the projectiles and the level time of their frame ({} rows)".format(len(body)))
    # ---- events
    ev = [json.loads(x) for x in open(os.path.join(sess, "events.jsonl")).read().splitlines()]
    kinds = [e["event"] for e in ev]
    C.check(kinds == ["pickup", "end"] and ev[0]["map"] == "bloodrun", "events.jsonl holds every event in order once the session ended: {}".format(kinds))
    # ---- write_msg
    import io
    from server import brain as BR

    class Trickle(io.RawIOBase):
        def __init__(self):
            self.buf, self.k = bytearray(), 0

        def writable(self):
            return True

        def write(self, b):
            self.k += 1
            if self.k % 4 == 0:
                return None
            take = bytes(b[:3])
            self.buf += take
            return len(take)
    tr = Trickle()
    msg = ("cmd", dict(cmd=[127, 0, 0, 1, 5, 1.5, 2.5], pickups=[(0, "item_armor_shard")], ms=1.25))
    BR.write_msg(tr, msg)
    back = BR.read_msg(io.BytesIO(bytes(tr.buf)))
    C.check(back == msg and tr.k > 10, "write_msg: written whole in {} calls of at most 3 bytes, read back equal".format(tr.k))
    C.finish()


if __name__ == "__main__":
    main()
