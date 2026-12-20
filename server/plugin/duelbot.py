"""duelbot (qlbot2, WORKLOG W-081): the minqlx plugin of the BobbyBones server, the local play test and the public server alike (one image;
docs/runs/3.0d/server/SERVER.md).

It is the game's side only: it reads the real game every frame (both players' place, speed, view, health, armor, weapons, ammo, crouch,
the keys that ran, their scores and damage counts; the projectiles in flight; the items; the game's clock) and hands it, as plain values,
to the brain process (server/brain.py under this repository's pinned interpreter, the image's one Python), which plays it through this repository's
game, network and draw (server/seat.py: game/, teacher/torch_policy.py, teacher/train/draw30.py, checks/torch_seats.py) and answers the
command, which it plays (minqlx.set_bot_input). Nothing of the game's rules or of the network is here. The plumbing around a play test
(Bobby added and kept in the game, F3 starting a real ten-minute game, the map list, the session logs the games site reads) is 3.0c's
server's (first repository plugins/duelbot.py at 7971acf), kept in meaning; the public welcome and the frame-time file are the public
server's (first repository plugins/duelbot.py at c4a9827). Named duelbot because the server's other plugins (ladder, banter, botmode,
server/plugin/) find the bot's plugin by that name.

He plays with the save's own per-player block, whole: one aim, his own. One brain a map: a map change starts a new one (his memory starts
over with it); Bobby stands while it builds. His version's name is his run's (server/plugin/ratings.py version_of: duel_gru_3_0d -> 3.0d).

Versions (owner 2026-12-19, WORKLOG W-229: "!version <default|rg> where default remains our main line of bots (currently 3.0d) and rg
is the current rail exploiter"): the server may hold a second save, the rail specialist (BOBBY_SAVE_RG). !version says the one playing
and the choices; !version default | !version rg switches. Who may: the person in the duel, or anyone while no person plays. When: not
while a real game counts down or runs (between games, in warmup). A switch ends the session (its events keep the old version), closes
the brain and starts one with the other save (one brain at a time: the box has one core and little memory); Bobby stands while it
loads, as at a map change. Each save plays with its own per-player block (the brain reads it from the save; rule 10), and every record
carries the version playing (bot_version(): the board keeps each version's rating and record apart: ratings' key is the run's). The
choice stays across map changes and restarts of the game; the server goes back to default once no person has been connected for
IDLE_DEFAULT_S seconds (nobody on, nobody spectating), and on a restart of the plugin or the container.

Chat: !help, !maps, !map <name> (botmode's), !note <text>, !version [default|rg], !mind on|off (the owner).
Environment: BOBBY_SAVE (the save, default /save/policy.pt), BOBBY_RUN (its run's name: the version said in the welcome and written in every
record; without it, the save's folder's name), BOBBY_UPDATED (YYYY-MM-DD, the day the welcome says he was updated; without it, the save's
file date); BOBBY_SAVE_RG, BOBBY_RUN_RG, BOBBY_UPDATED_RG (the same for the rail specialist; without BOBBY_SAVE_RG, or no file there,
there is one version and !version says so), DUEL_OPP=bot (the game's own bot fills in with no person), DUEL_BOT_SKILL (5 Nightmare), DUEL_MIND=1 (the mind view's log on
from the start), BOBBY_RECORD=1 (the brain records every frame for the input check), LAB_MAP (the start map), QLX_OWNER (the owner's Steam
id, given at the container's start; never in the repository).

Every frame on which he played: the whole frame hook's time, his inputs' (observe) and the network's go to timing.txt in the data folder,
a line every 2,400 such frames (a minute), in the first repository's format (its plugins/duelbot.py time_note), with the plugin's own
garbage collections since, then (2026-12-19) the time between the hook's calls (a late server frame from any cause) and the brain's frame,
its wall time against its CPU time (time_note). A played frame whose hook took, or came, over 50 ms after the last is said in duelbot.log
(at most one line every 2 s). The plugin's live objects are moved out of the collector's sight where no frame of his is played: at the
plugin's load, at a map's load and at a version switch (gc_settle; gc.freeze, as the first repository's servers did with DUEL_GC_FREEZE=1);
the brain does the same with its game before it says ready (server/brain.py). Nothing of a brain's load is in a played frame: the brain
makes and checks its network's trace and the map file check before it says ready, and the frame on which it becomes ready plays nothing
(brain_frame); one brain at a time (a map's load and a version switch close the playing one at once).

live.json in the data folder (live_note): the server's state for the box's maintenance jobs (idle, a person in warmup, a real game on),
rewritten every 5 s and on each change (the owner, 2026-12-19: maintenance waits until a match is over)."""
import gc
import importlib
import json
import math
import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time

import minqlx

try:                                                        # the first repository's map helpers in the image (powerups.py): no powerups,
    _pu = importlib.import_module(__package__ + ".powerups")     # the vote's map pool, a map load
except Exception:                                           # noqa: BLE001 - loaded outside the plugin package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _pu = importlib.import_module("powerups")
try:                                                        # the board's rules (ratings.py): the version name of a run
    _ra = importlib.import_module(__package__ + ".ratings")
except Exception:                                           # noqa: BLE001 - loaded outside the plugin package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _ra = importlib.import_module("ratings")

D = "/tmp/practice"                                          # the data folder (qlbot2 data/duellive_v30d)
PY = "/usr/local/bin/python3.12"                            # the pinned interpreter, the one Python of the image (server/Dockerfile)
BRAIN = "/qlbot2/server/brain.py"
SAVE = os.environ.get("BOBBY_SAVE", "/save/policy.pt")
RUN = os.environ.get("BOBBY_RUN", "").strip()
IDLE_DEFAULT_S = 120.0                                       # (versions) no person connected this long: back to the default version
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
QLNUM = {"rl": 5, "rg": 7, "lg": 6, "mg": 2, "sg": 3, "gl": 4, "pg": 8, "hmg": 14, "g": 1}
NAME_OF_QL = {v: k for k, v in QLNUM.items()}                # the game's weapon number -> its name
WEAPON_NAMES = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
BOT_NAMES = ("BobbyBones", "Mr Skeleton", "THE JUGGERNAUT", "Dr Evil")
SCHEMA = 3
_P = ["x", "y", "z", "vx", "vy", "vz", "pitch", "yaw", "health", "armor", "weapon", "ammo_rl", "ammo_rg", "ammo_lg",
      "fwd", "right", "up", "fire"]
FRAME_COLS = ["t", "server_ms", "drill"] + ["b_" + c for c in _P] + ["o_" + c for c in _P] + \
    ["b_sees", "b_seen_ago", "los", "b_aim_err", "o_aim_err", "missiles"] + \
    ["o_buttons", "o_k_fwd", "o_k_side", "o_k_up", "o_k_fire", "o_k_btn", "o_k_wpn"]
AFTER_GAME = 90.0
MONTHS = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "June", "July", "Aug.", "Sept.", "Oct.", "Nov.", "Dec.")
TIMING_EVERY = 2400                                          # frames a line of timing.txt (a minute)
LATE_MS = 50.0                                               # (timing.txt, the frames' log) a frame hook called this long after the last: a late frame
LIVE_EVERY = 5.0                                             # (live.json) seconds between its writes when nothing changes
EVENTS_FLUSH = 20                                            # a session's events.jsonl is flushed every this many lines, and once a second


def pct(v, q):
    """the q-th percentile of the sorted list v, by straight lines between its values (numpy's percentile, its default way)"""
    if len(v) == 1:
        return float(v[0])
    x = (len(v) - 1) * q / 100.0
    i = int(x)
    return float(v[i]) if i + 1 >= len(v) else float(v[i]) + (float(v[i + 1]) - float(v[i])) * (x - i)


def is_bot(p):
    return str(p.steam_id).startswith("9007199")


def is_bobby(p):
    return is_bot(p) and any(n in p.clean_name for n in BOT_NAMES)


def versions_from_env(env=None):
    """the versions this server holds: {"default": ..., ["rg": ...]}, each dict(save, run, updated, what). default: BOBBY_SAVE, BOBBY_RUN,
    BOBBY_UPDATED; rg (the rail specialist): BOBBY_SAVE_RG, BOBBY_RUN_RG, BOBBY_UPDATED_RG, offered only when its save is a file"""
    env = os.environ if env is None else env
    out = {"default": dict(save=env.get("BOBBY_SAVE", "/save/policy.pt"), run=env.get("BOBBY_RUN", "").strip(),
                           updated=env.get("BOBBY_UPDATED", "").strip(), what="our main bot")}
    rg = env.get("BOBBY_SAVE_RG", "").strip()
    if rg and os.path.isfile(rg):
        out["rg"] = dict(save=rg, run=env.get("BOBBY_RUN_RG", "").strip(), updated=env.get("BOBBY_UPDATED_RG", "").strip(),
                         what="a rail specialist")
    return out


def run_of(v):
    """a version's run: BOBBY_RUN(_RG), else its save's folder's name (as server/seat.py names a run)"""
    return v["run"] or os.path.basename(os.path.dirname(os.path.abspath(v["save"])))


class Brain:
    """the brain process for one map (server/brain.py) with one save (and its run's name): started at once, ready when it says so"""

    def __init__(self, mapname, mind, log, save=SAVE, run=RUN):
        self.map, self.log, self.save, self.run = mapname, log, save, run
        self.desc, self.failed, self.t0 = None, None, time.time()
        args = [PY, "-u", BRAIN, "--save", save, "--map", mapname, "--data", D] + (["--run", run] if run else [])
        if os.environ.get("BOBBY_RECORD", "") == "1":
            args.append("--record")
        if mind:
            args.append("--mind")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1",
                   PYTHONDONTWRITEBYTECODE="1", QLBOT2_DATA=os.environ.get("QLBOT2_DATA", "/qlbot2data"))
        env.pop("PYTHONPATH", None)
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)                         # (the game server's own: minqlx)
        self.err = open(os.path.join(D, "brain_{}.log".format(mapname)), "a")
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env,
                                     cwd=os.path.dirname(os.path.dirname(BRAIN)))   # (/qlbot2 in the image)

    def poll(self):
        """True once ready; the reply read without waiting"""
        if self.desc is not None:
            return True
        if self.failed is not None or self.proc.poll() is not None:
            if self.failed is None:
                self.failed = "the brain ended (code {})".format(self.proc.returncode)
            return False
        r, _, _ = select.select([self.proc.stdout], [], [], 0)
        if not r:
            return False
        try:
            msg = self._read()
        except Exception as e:                               # noqa: BLE001 - an answer it cannot read: the brain is not used
            msg = ("unreadable", repr(e))
        if msg is None:
            self.failed = "the brain closed its output"
        elif msg[0] == "ready":
            self.desc = msg[1]
            return True
        else:
            self.failed = str(msg[1])[-500:]
        return False

    def ask(self, kind, body, wait=1.0):
        """one message and its answer (None when it does not come in time: the brain is stopped)"""
        if self.proc.poll() is not None:
            return None
        try:
            data = pickle.dumps((kind, body), protocol=4)
            self.proc.stdin.write(struct.pack(">I", len(data)) + data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return None
        r, _, _ = select.select([self.proc.stdout], [], [], wait)
        if not r:
            self.log("the brain did not answer in {:.1f} s: stopped".format(wait))
            self.close()
            return None
        return self._read()

    def _read(self):
        f = self.proc.stdout
        head = f.read(4)
        if len(head) < 4:
            return None
        n = struct.unpack(">I", head)[0]
        body = f.read(n)
        return pickle.loads(body) if len(body) == n else None

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    data = pickle.dumps(("close", None), protocol=4)
                    self.proc.stdin.write(struct.pack(">I", len(data)) + data)
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                p = self.proc

                def reap():
                    try:
                        p.wait(timeout=20)
                    except Exception:                        # noqa: BLE001
                        p.kill()
                threading.Thread(target=reap, daemon=True).start()
        finally:
            try:
                self.err.close()
            except Exception:                                # noqa: BLE001
                pass


class duelbot(minqlx.Plugin):
    FACTORY = "duel"
    BOT_NAMES = BOT_NAMES

    def __init__(self):
        self.add_hook("frame", self.on_frame)
        self.add_hook("map", self.on_map)
        self.add_hook("player_loaded", self.on_player_loaded)
        self.add_hook("vote_called", self.on_vote_called)
        self.add_hook("team_switch_attempt", self.on_team_switch)
        self.add_hook("client_command", self.on_client_command)
        self.add_hook("game_start", self.on_game_start)
        self.add_hook("game_end", self.on_game_end)
        self.add_hook("stats", self.on_stats)
        self.add_hook("unload", self.on_unload)
        self.add_hook("player_connect", self.on_roster_change)
        self.add_hook("player_disconnect", self.on_roster_change)
        self.add_hook("team_switch", self.on_roster_change)
        self.add_command("help", self.cmd_help, 0)
        self.add_command("maps", self.cmd_maps, 0)
        self.add_command("note", self.cmd_note, 0, usage="<anything you noticed>")
        self.add_command("mind", self.cmd_mind, 5, usage="<on|off>")
        self.add_command("version", self.cmd_version, 0, usage="[default|rg]")
        self.versions = versions_from_env()                  # (versions) what this server holds; the one playing; when a person was last on
        self.choice, self.person_t, self.idle_check = "default", time.time(), 0.0
        self.switched = None                                 # (versions) a switch's version name, said in the chat once its brain is ready
        self.ready, self.P, self.room, self.desc = False, None, None, None
        self.brain, self.next_brain = None, None
        self.mind_on = os.environ.get("DUEL_MIND", "") == "1"
        self.want_map = os.environ.get("LAB_MAP", "bloodrun").lower()
        self.opp_bot = os.environ.get("DUEL_OPP", "") == "bot"
        self.next_check = 0.0
        self.real_game, self.ready_ids, self.go_f3, self.go_sent = False, set(), 0.0, 0.0
        self.game_t0, self.game_over_t, self.last_abort, self.vote_map_ok = None, 0.0, 0.0, False
        self.alive, self.score, self.tot, self.last = {}, dict(bobby=0, opp=0), {}, {}
        self.sess, self.sess_opp, self.frames_f, self.missiles_f = None, None, None, None
        self.new_session, self.new_game = True, False
        self.acc = dict(frames=0, visible=0, fire=0, w={}, brain_ms=0.0)
        self.next_summary = time.time() + 60
        self.err_t, self.brain_errs, self.autohop_next = 0.0, 0, 0.0
        self.t_rows, self.t_frame = [], None                 # (timing.txt) the frames since the last line; this frame's (inputs, network) ms
        self.frame_no, self.gs = 0, (-1, None)              # (game_state_now) the frames played through; the game's state read on which one
        self.t_call, self.slow_t = None, 0.0                 # (timing.txt) when the frame hook was last called; (duelbot.log) the last slow frame's line
        self.live = dict(state=None, since=0.0, ended=0.0, t=0.0, start=0.0)   # (live.json) the server's state for the maintenance jobs
        self.gc_n = [0.0, [0, 0, 0], 0.0, 0.0]               # (timing.txt) a collection's start, collections by generation, the longest, the total ms
        self.events_f, self.events_n = None, 0               # (the session's events.jsonl, kept open) its file, lines not flushed yet
        self.roster_l, self.roster_t = None, 0.0             # (roster()) the players, when they were read (None: read them again)
        self.cv, self.cv_t = {}, 0.0                         # (cvars()) mapname, timelimit and g_overtime, when they were read
        self.reads = None                                    # (snapshot -> log_frame) what this frame read of the game
        gc.callbacks.append(self.gc_cb)
        self.log("plugin loaded: qlbot2 server/, save {}, run {}; versions: {}".format(
            SAVE, RUN or "(the save's folder)", ", ".join("{} {} ({})".format(k, v["save"], run_of(v)) for k, v in self.versions.items())))
        if os.environ.get("BOBBY_SAVE_RG", "").strip() and "rg" not in self.versions:
            self.log("versions: BOBBY_SAVE_RG {} is not a file: one version only".format(os.environ.get("BOBBY_SAVE_RG")))
        self.gc_settle("the plugin's load")

    # ------------------------------------------------------------------ what the other plugins read (ladder, banter, botmode)
    def run_name(self):
        """the run of the version playing: as its brain read it (BOBBY_RUN(_RG), else the save's folder), before a brain is ready the
        version's own (run_of)"""
        return str((self.desc or {}).get("run") or run_of(self.versions[self.choice]))

    def bot_version(self):
        """his version's name, from his run's (the board's rule, ratings.version_of: duel_gru_3_0d -> 3.0d); "" while no run is known"""
        run = self.run_name()
        return _ra.version_of(run) if run else ""

    def bot_updated(self):
        """the day he was put on this server, as "9 Dec. 2026": BOBBY_UPDATED (YYYY-MM-DD) if the server sets it, else the save's file date"""
        try:
            v = self.versions[self.choice]
            d = v["updated"]
            if d:
                y, mo, da = (int(x) for x in d[:10].split("-"))
            else:
                t = time.localtime(os.path.getmtime(v["save"]))
                y, mo, da = t.tm_year, t.tm_mon, t.tm_mday
            return "{} {} {}".format(da, MONTHS[mo - 1], y)
        except Exception:                                    # noqa: BLE001 - no date: the line goes without it
            return ""

    def log(self, msg):
        minqlx.console_print("[duelbot] " + msg + "\n")
        try:
            with open(os.path.join(D, "duelbot.log"), "a") as f:
                f.write("{} {}\n".format(time.strftime("%H:%M:%S"), msg))
        except OSError:
            pass

    def record(self, **rec):
        """an event line: to the session's events.jsonl (kept open, flushed every EVENTS_FLUSH lines, once a second (housekeeping) and
        when the session ends), outside a session to duel_live.jsonl"""
        rec["t"] = round(time.time(), 2)
        rec["map"] = self.cvars()["mapname"]
        line = json.dumps(rec) + "\n"
        try:
            if self.sess:
                if self.events_f is None:
                    self.events_f = open(os.path.join(self.sess, "events.jsonl"), "a")
                self.events_f.write(line)
                self.events_n += 1
                if self.events_n >= EVENTS_FLUSH:
                    self.events_f.flush()
                    self.events_n = 0
            else:
                with open(os.path.join(D, "duel_live.jsonl"), "a") as f:
                    f.write(line)
        except OSError:
            pass

    def flush_events(self, close=False):
        f = self.events_f
        if f is None:
            return
        try:
            if close:
                f.close()
            elif self.events_n:
                f.flush()
        except (OSError, ValueError):
            pass
        self.events_n = 0
        if close:
            self.events_f = None

    # ------------------------------------------------------------------ what is read of the game less often than every frame
    def roster(self, fresh=False):
        """the players (minqlx's Player objects), read again once a second, after a connect, a disconnect, a team change or a load, after
        a command of this plugin that adds, moves or kicks one, or when asked (fresh); a player's state and stats are read live from them"""
        now = time.time()
        if fresh or self.roster_l is None or now - self.roster_t >= 1.0:
            self.roster_l, self.roster_t = self.players(), now
        return self.roster_l

    def on_roster_change(self, *args):
        self.roster_l = None

    def console(self, cmd):
        """a console command that may add, move or kick a player: the roster is read again"""
        minqlx.console_command(cmd)
        self.roster_l = None

    def cvars(self, fresh=False):
        """the map's name, the time limit (s) and the overtime (s): read once a second, at a map's load and a game's start, and when this
        plugin sets the time limit. Each read also flushes the session's events (record())"""
        now = time.time()
        if fresh or not self.cv or now - self.cv_t >= 1.0:
            def cv(name, scale=1.0):
                try:
                    return max(0.0, float(minqlx.get_cvar(name) or 0) * scale)
                except (TypeError, ValueError):
                    return 0.0
            self.cv = dict(mapname=(minqlx.get_cvar("mapname") or "").lower(), timelimit_s=cv("timelimit", 60.0) or 600.0,
                           overtime_s=cv("g_overtime"))
            self.cv_t = now
            self.flush_events()
        return self.cv

    # ------------------------------------------------------------------ the brain
    def start_brain(self, mapname):
        """a brain for this map, started now; it takes over once ready"""
        if self.next_brain is not None:
            self.next_brain.close()
        v = self.versions[self.choice]
        self.next_brain = Brain(mapname, self.mind_on, self.log, save=v["save"], run=v["run"])
        self.log("brain starting: map {}, version {} ({})".format(mapname, self.choice, v["save"]))

    def brain_frame(self):
        """the brain's turn-over: a brain that has become ready takes the place of the one before -> True on the frame it did (that frame
        plays nothing: frame() returns, Bobby standing; his first frame is the next one). Everything of a load is the brain's, done before
        it says ready (server/brain.py: the trace made and checked, the map file check); the plugin's collector settles where no frame is
        played (gc_settle: the plugin's load, a map's load, a version switch)"""
        nb = self.next_brain
        if nb is None:
            return False
        if nb.poll():
            old, self.brain, self.next_brain = self.brain, nb, None
            if old is not None:
                old.close()
            d = nb.desc
            self.desc = d
            self.P = dict(run=self.run_name(), minutes=0, version=self.bot_version())
            self.ready = True
            self.new_session = True                          # (a new brain: a new memory, said to it with the first frame)
            self.log("brain ready in {:.1f} s: {}".format(time.time() - nb.t0, json.dumps({k: v for k, v in d.items() if k != "block_alike"})))
            self.log(self.map_check_line(d))
            if self.switched:
                self.msg("^2{}^7 is ready.".format(self.switched))
                self.switched = None
            return True
        if nb.failed is not None:
            self.log("brain failed: {}".format(nb.failed))
            self.next_brain = None
            nb.close()
        return False

    @staticmethod
    def map_check_line(d):
        """the map file check's line: the real game's map file against the one his game is built from (sha256), as the brain found them
        in its load (server/brain.py map_check)"""
        mc = d.get("map_check") or {}
        if "game" not in mc:
            return "map file check: {}".format(mc.get("error", "not made"))
        return "map file check {}: the game's {} his game's {}: {}".format(d.get("map"), str(mc["game"])[:16], str(mc.get("his"))[:16],
                                                                          "same" if mc.get("same") else "DIFFERENT")

    # ------------------------------------------------------------------ commands
    HELP = ["^3What I can do:^7 I learned to play from scratch in a simulator, with human limits on my eyes and hands: movement, aim, "
            "picking up items, choosing weapons.",
            "^3Play me:^7 join the game, I'm already in it. ^2F3^7 starts a real 10-minute game (the scoreboard and a vote for the next map "
            "at its end).",
            "^3Maps:^7 one against one on the ten duel maps: ^2!maps^7 lists them, ^2!map <name>^7 changes it.",
            "^3Give feedback:^7 ^2!note <text>^7 tells me what you noticed. Every match I play is recorded, without names."]
    # the second line a person reads on joining (as the public server's, first repository c4a9827)
    WELCOME = "^2!map <map>^7 to change maps (^2!maps^7 lists them), ^2F3^7 starts a 10-minute game"
    PROJECT = "^3See more about the project:^7 ^5github.com/dclark202/bobbybones-quake"
    DISCORD = "^3Join the discord:^7 ^5discord.gg/KpBp9CDUBj^7 ^6(feedback appreciated!)^7"

    def cmd_help(self, player, msg, channel):
        for line in self.HELP:
            player.tell(line)
        lad = minqlx.Plugin._loaded_plugins.get("ladder")    # the leaderboard, where it is loaded (server/plugin/ladder.py)
        if lad is not None:
            player.tell(lad.HELP)
        ch = self.choices_line()
        if ch:
            player.tell(ch)

    def version_line(self):
        """the welcome's version line, as "Current bot version: 3.0d (last updated 9 Dec. 2026)"; the rail specialist's says what he is:
        "Current bot version: ex_3.0_2, a rail specialist (last updated 18 Dec. 2026)" """
        up = self.bot_updated()
        what = ", {}".format(self.versions[self.choice]["what"]) if self.choice != "default" else ""
        return "^3Current bot version:^7 ^2{}^7{}{}".format(self.bot_version() or "unknown", what,
                                                            " (last updated ^5{}^7)".format(up) if up else "")

    def name_of(self, key):
        """a version's name as the board shows it (ratings.version_of of its run)"""
        return _ra.version_of(run_of(self.versions[key]))

    def choices_line(self):
        """(versions) the line that offers the other version, or None when the server holds one: under default "Want a rail specialist?
        !version rg (ex_3.0_2); !version default (3.0d) for our main bot. Switch between games."; under rg "Back to our main bot: !version
        default (3.0d). !version rg (ex_3.0_2) is the rail specialist. Switch between games." """
        if len(self.versions) < 2:
            return None
        if self.choice == "rg":
            return "^3Back to our main bot:^7 ^2!version default^7 ({}). ^2!version rg^7 ({}) is the rail specialist. Switch between games.".format(
                self.name_of("default"), self.name_of("rg"))
        return "^3Want a rail specialist?^7 ^2!version rg^7 ({}); ^2!version default^7 ({}) for our main bot. Switch between games.".format(
            self.name_of("rg"), self.name_of("default"))

    def welcome(self, player):
        """what a person reads on joining (the public server's welcome, first repository c4a9827 on_player_loaded, without its aim,
        version-switch and weapons lines): who he is, how to play, the leaderboard's lines, the project, the Discord, his version"""
        out = ["^3I'm ^5BobbyBones^3, the learning Quake bot.^7 Here's some commands", self.WELCOME]
        lad = minqlx.Plugin._loaded_plugins.get("ladder")
        if lad is not None:
            try:
                out += list(lad.welcome_lines(player) if hasattr(lad, "welcome_lines") else [lad.WELCOME])
            except Exception as e:                           # noqa: BLE001 - the rest of the welcome still goes
                self.log("welcome: ladder {!r}".format(e))
        out += [self.PROJECT, self.DISCORD, self.version_line()]
        ch = self.choices_line()
        if ch:
            out.append(ch)
        return out

    def cmd_maps(self, player, msg, channel):
        player.tell("^3Maps:^7 {}. Change with ^2!map <name>^7.".format(", ".join(MAPS)))

    def cmd_note(self, player, msg, channel):
        if len(msg) < 2:
            return minqlx.RET_USAGE
        self.record(event="note", text=" ".join(msg[1:]), state=self.last, **self.score)
        player.tell("noted")

    # ------------------------------------------------------------------ versions (!version)
    def cmd_version(self, player, msg, channel):
        """!version: the version playing and the choices; !version <default|rg>: switch (may_switch's rules)"""
        arg = msg[1].lower().strip() if len(msg) > 1 else ""
        now_ = "^3Bot version now:^7 ^2{}^7 ({}).".format(self.bot_version() or self.name_of(self.choice),
                                                        self.versions[self.choice]["what"])
        if len(self.versions) < 2:
            player.tell(now_ + " It is the only version on this server.")
            return minqlx.RET_STOP_ALL
        if not arg:
            player.tell(now_ + " Choices: ^2!version default^7 ({}, our main bot), ^2!version rg^7 ({}, a rail specialist).".format(
                self.name_of("default"), self.name_of("rg")))
            return minqlx.RET_STOP_ALL
        if arg not in self.versions:
            player.tell("Usage: ^2!version default^7 or ^2!version rg^7 (now: {})".format(self.choice))
            return minqlx.RET_STOP_ALL
        why = self.may_switch(player)
        if why:
            player.tell(why)
            return minqlx.RET_STOP_ALL
        if arg == self.choice:
            player.tell("^2{}^7 is playing already.".format(self.name_of(arg)))
            return minqlx.RET_STOP_ALL
        self.switch(arg)
        self.msg("^3{} switched Bobby to ^2{}^7 ({}): he stands still while it loads.".format(
            player.clean_name, self.name_of(arg), self.versions[arg]["what"]))
        return minqlx.RET_STOP_ALL

    def may_switch(self, player):
        """None when player may switch the version now, else the line that says why not: only between games (a real game counting down
        or running, or F3's start under way, refuses), and only the person in the duel, or anyone while no person plays"""
        state = self.game.state if self.game is not None else None
        if state in ("countdown", "in_progress") or self.go_f3:
            return "^3Switch versions between games^7 (in warmup): a game is on now."
        playing = [p for p in self.roster(fresh=True) if not is_bot(p) and p.team in ("free", "red", "blue")]
        if playing and player.id not in [p.id for p in playing]:
            return "^3Only the player in the duel can switch versions^7 (anyone can while nobody plays)."
        return None

    def switch(self, key):
        """the version key plays from now: the session under the old one ended, its brain closed (one brain at a time), and a brain of
        the new save started by the frame (setup), Bobby standing while it loads"""
        old = self.choice
        self.end_session()                                   # (its end line carries the old version)
        self.choice = key
        for b in (self.next_brain, self.brain):
            if b is not None:
                b.close()
        self.next_brain = self.brain = None
        self.desc, self.ready, self.setup_map = None, False, None
        self.gc_settle("a version switch")                   # (Bobby stands from here until the new brain is ready: no frame of his)
        self.switched = self.name_of(key)
        self.next_check = 0.0
        self.person_t = time.time()                          # (the idle clock counts from the switch: one made with nobody on, by the
        #                                                      server's console, stays IDLE_DEFAULT_S like any other)
        self.log("version {} -> {} ({})".format(old, key, self.versions[key]["save"]))

    def idle_frame(self, now):
        """(once a second) no person connected for IDLE_DEFAULT_S seconds (nobody on, nobody spectating): the default version again"""
        if any(not is_bot(p) for p in self.roster()):
            self.person_t = now
        elif self.choice != "default" and now - self.person_t > IDLE_DEFAULT_S:
            self.log("versions: nobody on for {:.0f} s: back to default".format(now - self.person_t))
            self.switch("default")
            self.switched = None

    def game_state_now(self, fresh=False):
        """the game's state (minqlx.Game, its configstring), read once a frame (the frame's own and live_note's), and again after this
        frame's own command (fresh)"""
        if fresh or self.gs[0] != self.frame_no:
            g_ = self.game
            self.gs = (self.frame_no, g_.state if g_ is not None else None)
        return self.gs[1]

    def live_note(self, now, mapname, force=False):
        """(once a second, and at a real game's start and end) the server's state for the box's maintenance jobs (the owner, 2026-12-19:
        "the actual match that people play needs to run as smoothly as possible"): live.json in the data folder, rewritten whole (a
        new file renamed over it) on each change of state and every LIVE_EVERY seconds: {t: when written, state, since: when the state
        began, ended: when a real game last ended (0: none since the plugin's load), map}. state: "game" while a real game counts down
        or runs (or F3's start is under way; a game ended since it began is not on), "warmup" while a person plays outside one (in the
        duel: free, red or blue), else "idle". The jobs read it through the box's live_gate.sh (a file older than 60 s is idle)"""
        L = self.live
        try:
            st = self.game_state_now(fresh=force)            # (a game's start or end, its hook: read now)
        except Exception:                                    # noqa: BLE001 - no game (a map loading): not a real game
            st = None
        game_on = bool(self.go_f3) or st == "countdown" or (st == "in_progress" and not L["ended"] > L["start"])
        people = any(not is_bot(p) and p.team in ("free", "red", "blue") for p in self.roster())
        state = "game" if game_on else "warmup" if people else "idle"
        if state != L["state"]:
            L["state"], L["since"] = state, now
            force = True
        if not force and now - L["t"] < LIVE_EVERY:
            return
        L["t"] = now
        try:
            path = os.path.join(D, "live.json")
            with open(path + ".tmp", "w") as f:
                json.dump(dict(t=round(now, 1), state=state, since=round(L["since"], 1), ended=round(L["ended"], 1), map=mapname), f)
            os.replace(path + ".tmp", path)
        except OSError:
            pass

    def cmd_mind(self, player, msg, channel):
        on = len(msg) < 2 or msg[1].lower() not in ("off", "0", "stop")
        self.mind_on = on
        if self.brain is not None:
            self.brain.ask("mind", on)
        player.tell("Mind view {}.".format("on" if on else "off"))

    # ------------------------------------------------------------------ hooks
    def on_player_loaded(self, player):
        self.roster_l = None
        if not is_bot(player):
            for line in self.welcome(player):
                player.tell(line)

    def on_unload(self, plugin):
        """(a reload of the plugin) its garbage collector's counter goes with it; the session's events written out"""
        if plugin == self or getattr(plugin, "name", plugin) == "duelbot":
            self.flush_events(close=True)
            try:
                gc.callbacks.remove(self.gc_cb)
            except ValueError:
                pass

    def on_vote_called(self, player, vote, args):
        player.tell("Voting is off on this server. ^2!map <{}>^7 changes the map.".format("|".join(MAPS)))
        return minqlx.RET_STOP_ALL

    def on_team_switch(self, player, old, new):
        if is_bot(player) or new == "spectator":
            return
        for p in self.players():
            if p.id != player.id and not is_bot(p) and p.team in ("free", "red", "blue"):
                player.tell("^5BobbyBones^3 is playing {}.^7 Spectate: you play when they leave.".format(p.clean_name))
                return minqlx.RET_STOP_ALL

    def on_client_command(self, player, cmd):
        """F3 (the game's "readyup"): a real ten-minute game when the person in the game is ready; Bobby is readied the next frame"""
        if cmd.strip().lower() != "readyup" or is_bot(player) or self.game is None or self.game.state != "warmup":
            return
        people = [p for p in self.players() if not is_bot(p) and p.team != "spectator"]
        if player.id not in [p.id for p in people] or self.go_f3:
            return
        if player.id in self.ready_ids:
            self.ready_ids.discard(player.id)
        else:
            self.ready_ids.add(player.id)
        if people and len([q for q in people if q.id in self.ready_ids]) * 2 > len(people):
            self.ready_ids = set()
            self.real_game = True
            self.go_f3 = time.time()
            self.set_cvar("timelimit", "10")
            self.cvars(fresh=True)

    def on_game_start(self, data):
        self.cvars(fresh=True)
        self.ready_ids = set()
        self.new_game = True
        self.game_t0 = time.time()
        self.game_over_t = 0.0
        self.live["start"] = self.game_t0
        self.live_note(self.game_t0, self.cvars()["mapname"], force=True)

    def on_game_end(self, data):
        if self.real_game and not (isinstance(data, dict) and data.get("ABORTED")):
            self.game_over_t = time.time()
            self.vote_map_ok = True
        self.real_game = False
        self.live["ended"] = time.time()                     # (live.json: the match is over, the maintenance may run)
        self.live_note(self.live["ended"], self.cvars()["mapname"], force=True)

    def on_stats(self, stats):
        try:
            if stats.get("TYPE") != "PLAYER_STATS":
                return
            d = stats.get("DATA", {})
            sid = str(d.get("STEAM_ID", "0"))
            pl = next((p for p in self.players() if str(p.steam_id) == sid), None) if sid not in ("0", "") else None
            bot = pl is None or is_bot(pl)
            weapons = {k.lower(): {q: v.get(q, 0) for q in ("S", "H", "DG", "DR", "K", "D", "T", "P")}
                       for k, v in (d.get("WEAPONS") or {}).items() if v.get("S") or v.get("T") or v.get("P")}
            self.record(event="player_stats", bot=bool(bot), who=(d.get("NAME") if bot else "person"), version=self.bot_version(),
                        warmup=bool(d.get("WARMUP")), aborted=bool(d.get("ABORTED")), play_time=d.get("PLAY_TIME"),
                        kills=d.get("KILLS"), deaths=d.get("DEATHS"), damage=d.get("DAMAGE"), weapons=weapons,
                        pickups={k.lower(): v for k, v in (d.get("PICKUPS") or {}).items() if v})
        except Exception as e:                               # noqa: BLE001
            self.log("stats: {!r}".format(e))

    def on_map(self, mapname, factory):
        self.end_session()
        self.cvars(fresh=True)
        self.roster_l = None
        self.ready = False
        self.alive = {}
        self.game_over_t, self.go_f3 = 0.0, 0.0
        for b in (self.next_brain, self.brain):             # (one brain at a time, as a version switch: the playing one closed now, not
            if b is not None:                                # when the next is ready; the box has one core and 2 GB)
                b.close()
        self.next_brain = self.brain = None
        self.gc_settle("a map's load")                       # (inside the engine's own map load: no frame is played)

    def after_game(self, now):
        return now - self.game_over_t < AFTER_GAME

    # ------------------------------------------------------------------ the frame
    def on_frame(self):
        t0_ = time.perf_counter()
        gap = None if self.t_call is None else 1000.0 * (t0_ - self.t_call)   # (since the last call of the hook: the server's frame as it came)
        self.t_call = t0_
        self.t_frame = None
        try:
            self.frame()
        except Exception as e:                               # noqa: BLE001
            if time.time() > self.err_t:
                self.err_t = time.time() + 5
                import traceback
                self.log("frame error: {!r} | {}".format(e, " | ".join(l_.strip() for l_ in traceback.format_exc().splitlines()[-6:-1])))
        if self.t_frame is not None:
            total = 1000.0 * (time.perf_counter() - t0_)
            self.time_note(total, *self.t_frame[:4], gap if gap is not None else 0.0)
            if (total > LATE_MS or (gap or 0.0) > LATE_MS) and t0_ - self.slow_t > 2.0:
                self.slow_t = t0_                            # (at most one line every 2 s)
                ins, net, wall, cpu, first = self.t_frame
                self.log("slow frame: the hook {:.1f} ms, {:.1f} ms after the last call; the brain {:.1f} ms ({:.1f} ms of its CPU; inputs {:.1f}, "
                         "network {:.1f}){}".format(total, gap or 0.0, wall, cpu, ins, net, first))

    # ------------------------------------------------------------------ the frame's time (timing.txt) and the garbage collector
    def gc_cb(self, phase, info):
        c = self.gc_n
        if phase == "start":
            c[0] = time.perf_counter()
        else:
            ms = (time.perf_counter() - c[0]) * 1000.0
            c[1][info["generation"]] += 1
            c[2], c[3] = max(c[2], ms), c[3] + ms

    def gc_settle(self, why):
        """(the plugin's load, a map's load, a version switch: where no frame of his is played) the objects of before let back
        (gc.unfreeze) and collected, then what is alive moved out of the collector's sight (gc.freeze), so that a full collection inside a
        frame looks only at what was made since. Its own collections are not counted in timing.txt's gc figures (those are the played
        frames')"""
        c = self.gc_n
        kept = (list(c[1]), c[2], c[3])
        t_ = time.perf_counter()
        gc.unfreeze()
        gc.collect()
        gc.freeze()
        c[1], c[2], c[3] = kept
        self.log("gc: {} objects frozen at {} ({:.0f} ms)".format(gc.get_freeze_count(), why, (time.perf_counter() - t_) * 1000.0))

    def gc_note(self):
        """the collections since the last timing line: counts by generation, the longest and the total, in ms"""
        c = self.gc_n
        s = " | gc {}/{}/{} max {:.1f} total {:.0f} ms frozen".format(c[1][0], c[1][1], c[1][2], c[2], c[3])
        c[1], c[2], c[3] = [0, 0, 0], 0.0, 0.0
        return s

    def time_note(self, total, inputs, network, wall, cpu, gap):
        """a frame on which he played: the whole frame hook's time, his inputs' (the brain's observe) and the network's, the brain's frame
        (its wall time and its thread's CPU time over it) and the time since the hook's last call (the server's frame as it came: 25 ms
        on time; a late frame from any cause, the engine, another plugin, the box), in ms. Every TIMING_EVERY such frames a line to
        timing.txt in the first repository's format (plugins/duelbot.py time_note at c4a9827): the median, 90th and 99th percentiles and
        the longest of the frame, its shares over 15 and 25 ms, the median and 99th percentile of the inputs and of the network, then the
        plugin's garbage collections since; then (2026-12-19, after the old fields) the time between calls: median, 99th percentile,
        longest and the count over LATE_MS (50 ms); the brain's frame: its wall time's median, 99th percentile and longest, its CPU time's
        median and 99th percentile, and its wall time beyond its CPU time (the brain off the processor: preempted, the box's other work,
        the host's steal; not slow code), 99th percentile and longest"""
        T = self.t_rows
        T.append((total, inputs, network, wall, cpu, gap, wall - cpu))
        if len(T) < TIMING_EVERY:
            return
        self.t_rows = []
        fr, ins, net, wl, cp, gp, off = (sorted(r[k] for r in T) for k in range(7))
        try:
            with open(os.path.join(D, "timing.txt"), "a") as f:
                f.write("{} {} bobbys {} frames | frame median {:.2f} p90 {:.2f} p99 {:.2f} max {:.2f}, over 15 ms {:.1%}, over 25 ms {:.1%} | "
                        "inputs median {:.2f} p99 {:.2f} | network median {:.2f} p99 {:.2f}{} | between calls median {:.2f} p99 {:.2f} max "
                        "{:.2f}, over {:.0f} ms {} | brain wall median {:.2f} p99 {:.2f} max {:.2f}, cpu median {:.2f} p99 {:.2f}, off the "
                        "processor p99 {:.2f} max {:.2f}\n".format(
                            time.strftime("%H:%M:%S"), 1, len(fr), pct(fr, 50), pct(fr, 90), pct(fr, 99), fr[-1],
                            sum(1 for v in fr if v > 15.0) / len(fr), sum(1 for v in fr if v > 25.0) / len(fr),
                            pct(ins, 50), pct(ins, 99), pct(net, 50), pct(net, 99), self.gc_note(),
                            pct(gp, 50), pct(gp, 99), gp[-1], LATE_MS, sum(1 for v in gp if v > LATE_MS),
                            pct(wl, 50), pct(wl, 99), wl[-1], pct(cp, 50), pct(cp, 99), pct(off, 99), off[-1]))
        except OSError:
            pass

    def cast(self):
        bobby, human, filler = None, None, None
        for p in sorted(self.roster(), key=lambda q: q.id):
            if p.team == "spectator":
                continue
            if is_bot(p):
                if is_bobby(p):
                    if bobby is None:
                        bobby = p
                    elif time.time() > self.next_check:
                        self.next_check = time.time() + 3
                        self.console("clientkick {}".format(p.id))
                else:
                    filler = p
            elif human is None:
                human = p
        return bobby, human, filler

    def setup(self, mapname):
        self.set_cvar("g_weaponRespawn", "5")
        _pu.map_pool(self.FACTORY)
        try:
            _pu.strip()
        except Exception as e:                               # noqa: BLE001
            self.log("powerups: {!r}".format(e))
        self.start_brain(mapname)
        self.setup_map = mapname

    def frame(self):
        now = time.time()
        self.frame_no += 1                                   # (game_state_now: the game's state read anew this frame)
        mapname = self.cvars()["mapname"]
        turned = self.brain_frame()
        if now > self.idle_check:
            self.idle_check = now + 1.0
            self.idle_frame(now)
            self.live_note(now, mapname)
        if turned or not self.ready or getattr(self, "setup_map", None) != mapname:
            for p in self.roster():
                if is_bobby(p):
                    minqlx.set_bot_input(p.id, 0, 0, 0, 0, 0, 0.0, 0.0)
            if turned:                                       # (the frame a brain became ready on: he stands, his first frame is the next)
                return
            if now > self.next_check:
                self.next_check = now + 2
                if self.vote_map_ok and mapname in MAPS:
                    self.want_map = mapname
                self.vote_map_ok = False
                if mapname != self.want_map or (minqlx.get_cvar("g_factory") or "").lower() != "duel":
                    self.next_check = now + 10
                    _pu.load_map(self.want_map, "duel")
                    return
                if getattr(self, "setup_map", None) != mapname or (self.next_brain is None and not self.ready):
                    self.ready = False
                    self.setup(mapname)
            return
        if mapname not in MAPS:
            if now > self.next_check:
                self.next_check = now + 10
                _pu.load_map(self.want_map, "duel")
            return
        if now > getattr(self, "powerup_check", 0.0):
            self.powerup_check = now + 3.0
            try:
                _pu.strip()
            except Exception:                                # noqa: BLE001
                pass
        bobby, human, filler = self.cast()
        game_state = self.game_state_now
        real_human = human is not None and not is_bot(human)
        if real_human:
            self.human_t = now
        elif now - getattr(self, "human_t", 0.0) > 3.0:
            self.real_game = False
        if self.go_f3:
            state_ = game_state()
            if state_ in ("countdown", "in_progress"):
                self.go_f3 = 0.0
            elif not self.go_sent or self.go_sent < self.go_f3:
                self.go_sent = now
                minqlx.console_command("allready")
                game_state(fresh=True)
            elif now - self.go_f3 > 5.0:
                self.go_f3, self.real_game = 0.0, False
                self.msg("^3The game did not start.^7 Press F3 again.")
        if self.vote_map_ok and not self.after_game(now):
            self.vote_map_ok = False
        if real_human and not self.real_game and game_state() not in ("warmup", None) \
                and now - self.last_abort > 30 and not self.after_game(now):
            self.last_abort = now
            self.log("game state {} - back to warmup".format(game_state()))
            minqlx.console_command("abort")
            game_state(fresh=True)
        if bobby is None:
            spec_ = [p_ for p_ in self.roster() if is_bobby(p_)]
            if spec_:
                t_ = self.__dict__.setdefault("bobby_spec_t", now)
                if now - t_ > 3.0:
                    self.bobby_spec_t = now
                    self.console("put {} free".format(spec_[0].id))
                return
            self.__dict__.pop("bobby_spec_t", None)
            if now > self.next_check:
                self.next_check = now + 5
                self.console("addbot bones 5 free 0 \"^6BOT ^5BobbyBones\"")
                for p_ in self.roster(fresh=True):
                    if is_bobby(p_):
                        self.console("put {} free".format(p_.id))
                self.log("BobbyBones added")
            return
        self.__dict__.pop("bobby_spec_t", None)
        self.give_autohop(bobby, now)
        if human is not None and filler is not None:
            if now > self.next_check:
                self.next_check = now + 5
                self.console("clientkick {}".format(filler.id))
            return
        opp = human or filler
        if opp is None:
            if self.opp_bot and now > self.next_check:
                self.next_check = now + 5
                self.console("addbot sarge {}".format(os.environ.get("DUEL_BOT_SKILL") or 5))
            minqlx.set_bot_input(bobby.id, 0, 0, 0, 0, 0, 0.0, 0.0)
            if self.sess:
                self.end_session()
            return
        bs, os_ = bobby.state, opp.state
        if bs is None or os_ is None:
            self.roster_l = None                             # (a player of the roster gone: it is read again next frame)
            return
        if self.sess is None or self.sess_opp != opp.id:
            self.start_session(opp)
        for p, st, who in ((bobby, bs, "bobby"), (opp, os_, "opp")):
            up = st.health > 0
            was = self.alive.get(p.id)
            if up and not was:
                if not self.real_game:
                    self.give_loadout(p)                     # (warmup: the spawn he trained with, as 3.0c's server; a real game: the game's own)
                if who == "bobby":
                    minqlx.set_bot_substeps(bobby.id, 3)
            if was and not up:
                self.score["opp" if who == "bobby" else "bobby"] += 1
                self.record(event="death", who=who, state=self.last, **self.score)
            self.alive[p.id] = up
        snap = self.snapshot(now, bobby, opp, bs, os_, game_state())
        first = "".join(s_ for s_, on_ in (("; the first frame of a session", self.new_session), ("; the first frame of a game", self.new_game)) if on_)
        ans = self.brain.ask("frame", snap) if self.brain is not None else None
        if ans is None:
            minqlx.set_bot_input(bobby.id, 0, 0, 0, 0, 0, 0.0, 0.0)
            if self.brain is not None and self.brain.proc.poll() is not None:
                self.log("the brain is gone: a new one")
                self.brain = None
                self.ready = False
            return
        if ans[0] != "cmd":
            self.brain_errs += 1
            if now > self.err_t:
                self.err_t = now + 5
                self.log("brain error {}: {}".format(self.brain_errs, str(ans[1]).strip().splitlines()[-1:]))
            minqlx.set_bot_input(bobby.id, 0, 0, 0, 0, 0, float(minqlx.view_angles(bobby.id)[0]), float(minqlx.view_angles(bobby.id)[1]))
            return
        r = ans[1]
        fwd, side, upk, buttons, weapon, pitch, yaw = r["cmd"]
        minqlx.set_bot_input(bobby.id, int(fwd), int(side), int(upk), int(buttons), int(weapon), float(pitch), float(yaw))
        self.new_session = self.new_game = False
        self.t_frame = (float(r["ms_inputs"]), float(r["ms_network"]), float(r["ms"]), float(r.get("ms_cpu", r["ms"])), first)
        for seat_, cls_ in r["pickups"]:                     # (the items taken this frame, by the nearer player: the board's game reports read them)
            self.record(event="pickup", item=cls_, by=("bobby", "opp")[int(seat_)])
        self.log_frame(now, bobby, opp, bs, os_, [int(fwd), int(side), int(upk), int(buttons) & 1], r)
        c = self.acc
        c["frames"] += 1
        c["visible"] += int(r["visible"])
        c["fire"] += int(buttons) & 1
        c["brain_ms"] += float(r["ms"])
        wn_ = NAME_OF_QL.get(int(weapon), "?")
        c["w"][wn_] = c["w"].get(wn_, 0) + 1
        if now > self.next_summary:
            self.next_summary = now + 60
            f = max(1, c["frames"])
            self.record(event="minute", visible=round(c["visible"] / f, 3), fire=round(c["fire"] / f, 3),
                        weapon_share={k: round(v / f, 2) for k, v in c["w"].items()}, brain_ms=round(c["brain_ms"] / f, 2),
                        dmg_dealt=bobby.stats.damage_dealt, dmg_taken=bobby.stats.damage_taken, **self.score)
            self.acc = dict(frames=0, visible=0, fire=0, w={}, brain_ms=0.0)

    def give_autohop(self, p, now):
        """(as 3.0c's server) the auto-hop he trained with (the game's AUTO_HOP, said by the brain) in his userinfo"""
        if now < self.autohop_next:
            return
        self.autohop_next = now + 10.0
        val = "1" if (self.desc or {}).get("auto_hop") else "0"
        try:
            cv = p.cvars
            if str(cv.get("cg_autoHop", "")) != val:
                cv["cg_autoHop"] = val
                p.cvars = cv
                self.log("cg_autoHop {} given to client {}".format(val, p.id))
        except Exception:                                    # noqa: BLE001
            pass

    def give_loadout(self, p):
        """(warmup) the weapons and ammo he spawns with in training (the game's LOADOUTS["all"], the map's weapons only, as 3.0c's server)"""
        try:
            lo = (self.desc or {}).get("loadout") or {}
            owned = lo.get("owned") or ["mg", "g"]
            p.weapons(reset=True, **{w: True for w in owned})
            p.ammo(**{w: int(v) for w, v in (lo.get("ammo") or {}).items()})
            p.weapon(QLNUM.get(lo.get("hold", "mg"), 2))
        except Exception as e:                               # noqa: BLE001
            self.log("loadout error: {!r}".format(e))

    def snapshot(self, now, bobby, opp, bs, os_, state):
        """the real game this frame, as plain values (server/seat.py ServerGame.frame reads it); what it reads of the game that the
        frame's log row also shows (the views, the other's keys, the projectiles, the level time) is kept in self.reads for log_frame"""
        seats, views, ucs = [], {}, {}
        for p, st in ((bobby, bs), (opp, os_)):
            va = views[p.id] = minqlx.view_angles(p.id)
            uc = ucs[p.id] = minqlx.ran_usercmd(p.id)
            try:
                pf = int(minqlx.pm_flags(p.id)) if hasattr(minqlx, "pm_flags") else -1
            except Exception:                                # noqa: BLE001
                pf = -1
            own, am = st.weapons, st.ammo
            stats = p.stats
            seats.append(dict(id=int(p.id), alive=bool(st.health > 0), pos=[float(v) for v in st.position],
                              vel=[float(v) for v in st.velocity], view=[float(va[0]), float(va[1])], ground=bool(minqlx.on_ground(p.id)),
                              health=int(st.health), armor=int(st.armor), weapon=int(st.weapon),
                              has={w: bool(getattr(own, w)) for w in WEAPON_NAMES},
                              ammo={w: int(getattr(am, w)) for w in WEAPON_NAMES if w != "g"},
                              ducked=(bool(pf & 1) if pf >= 0 else (int(uc[5]) < 0)), buttons=int(uc[1]), up=int(uc[5]),
                              score=int(stats.score), kills=int(stats.kills), deaths=int(stats.deaths), dmg_dealt=int(stats.damage_dealt),
                              dmg_taken=int(stats.damage_taken)))
        ids = {bobby.id: 0, opp.id: 1}
        raw_ms = minqlx.missiles()
        ms = [(int(m[0]), ids.get(m[1], -1), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7]), float(m[8]))
              for m in raw_ms]
        now_ms, items = minqlx.item_states()
        self.reads = dict(views=views, opp_uc=ucs[opp.id], missiles=raw_ms, level_ms=now_ms)
        t0g = self.game_t0
        if t0g is not None and state != "in_progress" and now - t0g > 3.0:
            t0g = self.game_t0 = None
        level = None
        if t0g is not None:
            try:
                level = (int(now_ms) - int(minqlx.get_configstring(13))) / 1000.0
            except Exception:                                # noqa: BLE001
                level = None
        cv = self.cvars()
        game = dict(state=state, t0=t0g, timelimit_s=cv["timelimit_s"], overtime_s=cv["overtime_s"], level_s=level,
                    scoreboard=(minqlx.get_configstring(14) or "") == "1")
        self.last = dict(bobby=[round(v) for v in bs.position], opp=[round(v) for v in os_.position], bobby_hp=[bs.health, bs.armor],
                         opp_hp=[os_.health, os_.armor])
        return dict(t=now, seats=seats, missiles=ms, items_now_ms=int(now_ms),
                    items=[(int(a), str(b), float(x), float(y), float(z), bool(u), int(bk), bool(dr)) for a, b, x, y, z, u, bk, dr in items],
                    game=game, new_session=self.new_session, new_game=self.new_game)

    # ------------------------------------------------------------------ the session logs (first repository docs/guides/LOGS.md, schema 3)
    def start_session(self, opp):
        self.end_session()
        kind = "spar" if is_bot(opp) else "human"
        mapname = self.cvars()["mapname"]
        self.sess = os.path.join(D, "sessions", "{}_{}_{}".format(time.strftime("%Y%m%d-%H%M%S"), mapname, kind))
        os.makedirs(self.sess, exist_ok=True)
        self.sess_opp = opp.id
        self.score, self.tot = dict(bobby=0, opp=0), {}
        self.new_session = True
        self.events_f, self.events_n = None, 0
        d = self.desc or {}
        meta = dict(schema=SCHEMA, started=round(time.time(), 2), map=mapname, opponent=kind,
                    opponent_name=opp.clean_name if is_bot(opp) else "human", policy=str(d.get("run", "")), train_minutes=0,
                    env="qlbot2 game/ (server/seat.py)", react_ms=int(d.get("react_ms", 0)), frame_ms=25, frame_columns=FRAME_COLS,
                    version=self.bot_version())
        with open(os.path.join(self.sess, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        self.frames_f = open(os.path.join(self.sess, "frames.csv"), "a")
        self.frames_f.write(",".join(FRAME_COLS) + "\n")
        self.missiles_f = open(os.path.join(self.sess, "missiles.csv"), "a")
        self.missiles_f.write("t,num,owner,weapon,x,y,z,vx,vy,vz\n")
        self.note_person(opp)
        self.log("session {}".format(os.path.basename(self.sess)))

    def note_person(self, p):
        if not self.sess or p is None or is_bot(p):
            return
        try:
            lad = minqlx.Plugin._loaded_plugins.get("ladder")
            key = lad.person_key(p) if lad is not None and hasattr(lad, "person_key") else None
            if not key:
                return
            owner = int(bool(lad.is_owner(p))) if hasattr(lad, "is_owner") else 0
            self.record(event="person", seat=1, key=key, owner=owner)
            path = os.path.join(self.sess, "meta.json")
            with open(path) as f:
                meta = json.load(f)
            meta.setdefault("people", []).append(dict(seat=1, key=key, owner=owner, t=round(time.time(), 2)))
            with open(path + ".tmp", "w") as f:
                json.dump(meta, f, indent=1)
            os.replace(path + ".tmp", path)
        except Exception as e:                               # noqa: BLE001
            minqlx.console_print("[duelbot] person: {}\n".format(type(e).__name__))

    def end_session(self):
        if self.sess:
            self.record(event="end", version=self.bot_version(), **self.score)
            self.flush_events(close=True)
            for f in (self.frames_f, self.missiles_f):
                try:
                    f.close()
                except Exception:                            # noqa: BLE001
                    pass
        self.sess, self.frames_f, self.missiles_f, self.sess_opp = None, None, None, None

    def player_row(self, p, st, cmd, va):
        own, am = st.weapons, st.ammo
        return [*[round(float(v), 1) for v in st.position], *[round(float(v), 1) for v in st.velocity],
                round(float(va[0]), 2), round(float(va[1]), 2), st.health, st.armor, int(st.weapon),
                am.rl if own.rl else -1, am.rg if own.rg else -1, am.lg if own.lg else -1, *cmd]

    @staticmethod
    def aim_err(a, b, va):
        """degrees between a player's crosshair (view angles va at place a) and the true direction to the other's body at b"""
        eye = (a[0], a[1], a[2] + 26.0)
        to = (b[0] - eye[0], b[1] - eye[1], b[2] + 4.0 - eye[2])
        yr, pr = math.radians(float(va[1])), math.radians(float(va[0]))
        f = (math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), -math.sin(pr))
        n = math.sqrt(sum(x * x for x in to)) + 1e-6
        c = sum(x * y for x, y in zip(to, f)) / n
        return round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 2)

    def log_frame(self, now, bobby, opp, bs, os_, bcmd, r):
        """one frames.csv row (the los column: -1, not worked out here) and the hits from the drops of health and armor. The views, the
        other's keys, the projectiles and the level time are the snapshot's own reads of this frame (self.reads): nothing of the game
        moves between the snapshot and this row"""
        rd = self.reads
        oc, ms_, va = rd["opp_uc"], rd["missiles"], rd["views"]
        row = [round(now, 3), rd["level_ms"], "-",
               *self.player_row(bobby, bs, bcmd, va[bobby.id]), *self.player_row(opp, os_, [oc[3], oc[4], oc[5], oc[1] & 1], va[opp.id]),
               int(r["visible"]), -1, -1, self.aim_err(bs.position, os_.position, va[bobby.id]),
               self.aim_err(os_.position, bs.position, va[opp.id]), len(ms_), oc[1],
               *(minqlx.key_counts(opp.id) if hasattr(minqlx, "key_counts") else (0, 0, 0, 0, 0, 0))]
        try:
            self.frames_f.write(",".join(str(v) for v in row) + "\n")
            for num, own, weapon, x, y, z, vx, vy, vz in ms_:
                who = 0 if own == bobby.id else 1 if own == opp.id else -1
                self.missiles_f.write("{},{},{},{},{:.1f},{:.1f},{:.1f},{:.0f},{:.0f},{:.0f}\n".format(round(now, 3), num, who, weapon, x, y, z, vx, vy, vz))
        except (OSError, AttributeError):
            pass
        for who, st, other in (("bobby", bs, os_), ("opp", os_, bs)):
            tot = max(0, st.health) + st.armor
            prev = self.tot.get(who)
            if prev is not None and prev - tot >= 3 and prev > 0:
                self.record(event="hit", victim=who, dmg=int(prev - tot), killed=bool(st.health <= 0),
                            attacker_weapon=int(other.weapon), victim_weapon=int(st.weapon))
            self.tot[who] = tot
