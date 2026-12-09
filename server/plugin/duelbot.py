"""duelbot (qlbot2, WORKLOG W-081): the minqlx plugin of the local play-test server of 3.0d's end (docs/runs/3.0d/server/SERVER.md).

It is the game's side only: it reads the real game every frame (both players' place, speed, view, health, armor, weapons, ammo, crouch,
the keys that ran, their scores and damage counts; the projectiles in flight; the items; the game's clock) and hands it, as plain values,
to the brain process (server/brain.py under this repository's pinned interpreter in /opt/py), which plays it through this repository's
game, network and draw (server/seat.py: game/, teacher/torch_policy.py, teacher/train/draw30.py, checks/torch_seats.py) and answers the
command, which it plays (minqlx.set_bot_input). Nothing of the game's rules or of the network is here. The plumbing around a play test
(Bobby added and kept in the game, F3 starting a real ten-minute game, the map list, the session logs the games site reads) is 3.0c's
server's (first repository plugins/duelbot.py at 7971acf), kept in meaning. Named duelbot because the server's other plugins (ladder,
banter, botmode, from the first repository's image) find the bot's plugin by that name.

One brain a map and aim level: a map change or "!aim max" starts a new one (his memory starts over with it); Bobby stands while it builds.

Chat: !help, !maps, !map <name> (botmode's), !aim [default|max], !note <text>, !mind on|off (the owner).
Environment: BOBBY_SAVE (the save, default /save/policy.pt), BOBBY_RUN (its run's name), DUEL_OPP=bot (the game's own bot fills in with no person), DUEL_BOT_SKILL
(5 Nightmare), DUEL_MIND=1 (the mind view's log on from the start), BOBBY_RECORD=1 (the brain records every frame for the input check),
LAB_MAP (the start map), QLX_OWNER (the owner's Steam id, given at the container's start; never in the repository)."""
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
import zipfile

import minqlx

try:                                                        # the first repository's map helpers in the image (powerups.py): no powerups,
    _pu = importlib.import_module(__package__ + ".powerups")     # the vote's map pool, a map load
except Exception:                                           # noqa: BLE001 - loaded outside the plugin package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _pu = importlib.import_module("powerups")

D = "/tmp/practice"                                          # the data folder (qlbot2 data/duellive_v30d)
PY = "/opt/py/bin/python3.12"                                # the pinned interpreter (server/Dockerfile.30d)
BRAIN = "/qlbot2/server/brain.py"
SAVE = os.environ.get("BOBBY_SAVE", "/save/policy.pt")
RUN = os.environ.get("BOBBY_RUN", "duel_gru_3_0d")
VERSION = "v3.0d"
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
QLNUM = {"rl": 5, "rg": 7, "lg": 6, "mg": 2, "sg": 3, "gl": 4, "pg": 8, "hmg": 14, "g": 1}
WEAPON_NAMES = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
BOT_NAMES = ("BobbyBones", "Mr Skeleton", "THE JUGGERNAUT", "Dr Evil")
SCHEMA = 3
_P = ["x", "y", "z", "vx", "vy", "vz", "pitch", "yaw", "health", "armor", "weapon", "ammo_rl", "ammo_rg", "ammo_lg",
      "fwd", "right", "up", "fire"]
FRAME_COLS = ["t", "server_ms", "drill"] + ["b_" + c for c in _P] + ["o_" + c for c in _P] + \
    ["b_sees", "b_seen_ago", "los", "b_aim_err", "o_aim_err", "missiles"] + \
    ["o_buttons", "o_k_fwd", "o_k_side", "o_k_up", "o_k_fire", "o_k_btn", "o_k_wpn"]
AIM_LEVELS = ("default", "max")
AIM_SAY = dict(default="as he trained (his own saved settings)", max="no human limits on his eyes, the hand as trained")
AFTER_GAME = 90.0


def is_bot(p):
    return str(p.steam_id).startswith("9007199")


def is_bobby(p):
    return is_bot(p) and any(n in p.clean_name for n in BOT_NAMES)


class Brain:
    """the brain process for one map and aim level (server/brain.py): started at once, ready when it says so"""

    def __init__(self, mapname, aim, mind, log):
        self.map, self.aim, self.log = mapname, aim, log
        self.desc, self.failed, self.t0 = None, None, time.time()
        args = [PY, "-u", BRAIN, "--save", SAVE, "--run", RUN, "--map", mapname, "--aim", aim, "--data", D]
        if os.environ.get("BOBBY_RECORD", "") == "1":
            args.append("--record")
        if mind:
            args.append("--mind")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1",
                   PYTHONDONTWRITEBYTECODE="1", QLBOT2_DATA=os.environ.get("QLBOT2_DATA", "/qlbot2data"))
        env.pop("PYTHONPATH", None)
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)                         # (the game server's own: minqlx)
        self.err = open(os.path.join(D, "brain_{}_{}.log".format(mapname, aim)), "a")
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env, cwd="/qlbot2")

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
        self.add_command("help", self.cmd_help, 0)
        self.add_command("maps", self.cmd_maps, 0)
        self.add_command("note", self.cmd_note, 0, usage="<anything you noticed>")
        self.add_command("aim", self.cmd_aim, 0, usage="[default|max]")
        self.add_command("mind", self.cmd_mind, 5, usage="<on|off>")
        self.ready, self.P, self.room, self.desc = False, None, None, None
        self.brain, self.next_brain = None, None
        self.aim, self.aim_want = "default", "default"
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
        self.log("plugin loaded: 3.0d's server (qlbot2 server/), save {}".format(SAVE))

    # ------------------------------------------------------------------ what the other plugins read (ladder, banter, botmode)
    def bot_version(self):
        return VERSION

    def aim_level(self):
        return self.aim

    def aim_here(self):
        return list(AIM_LEVELS)

    def log(self, msg):
        minqlx.console_print("[duelbot] " + msg + "\n")
        try:
            with open(os.path.join(D, "duelbot.log"), "a") as f:
                f.write("{} {}\n".format(time.strftime("%H:%M:%S"), msg))
        except OSError:
            pass

    def record(self, **rec):
        rec["t"] = round(time.time(), 2)
        rec["map"] = (minqlx.get_cvar("mapname") or "").lower()
        path = os.path.join(self.sess, "events.jsonl") if self.sess else os.path.join(D, "duel_live.jsonl")
        try:
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ the brain
    def start_brain(self, mapname, aim):
        """a brain for this map and aim level, started now; it takes over once ready"""
        if self.next_brain is not None:
            self.next_brain.close()
        self.next_brain = Brain(mapname, aim, self.mind_on, self.log)
        self.log("brain starting: map {}, aim {}".format(mapname, aim))

    def brain_frame(self):
        """the brain's turn-over: a brain that has become ready takes the place of the one before"""
        nb = self.next_brain
        if nb is None:
            return
        if nb.poll():
            old, self.brain, self.next_brain = self.brain, nb, None
            if old is not None:
                old.close()
            d = nb.desc
            self.aim = nb.aim
            self.P = dict(run=d.get("run", "duel_gru_3_0d"), minutes=0, version=VERSION)
            self.desc = d
            self.ready = True
            self.new_session = True                          # (a new brain: a new memory, said to it with the first frame)
            self.log("brain ready in {:.1f} s: {}".format(time.time() - nb.t0, json.dumps({k: v for k, v in d.items() if k != "block_alike"})))
            self.check_bsp(d)
        elif nb.failed is not None:
            self.log("brain failed: {}".format(nb.failed))
            self.next_brain = None
            nb.close()

    def check_bsp(self, d):
        """the real game's map file against the one his game is built from (sha256)"""
        try:
            mapname = d.get("map")
            data = zipfile.ZipFile("/ql/baseq3/pak00.pk3").read("maps/{}.bsp".format(mapname))
            import hashlib
            h = hashlib.sha256(data).hexdigest()
            self.log("map file check {}: the game's {} his game's {}: {}".format(mapname, h[:16], str(d.get("bsp_sha256"))[:16],
                                                                               "same" if h == d.get("bsp_sha256") else "DIFFERENT"))
        except Exception as e:                               # noqa: BLE001
            self.log("map file check: {!r}".format(e))

    # ------------------------------------------------------------------ commands
    HELP = ["^3I'm ^5BobbyBones^3 3.0d.^7 I learned to play from scratch in a simulator, with human limits on my eyes and hands.",
            "^3Play me:^7 join the game. ^2F3^7 starts a real 10-minute game.",
            "^3Maps:^7 the ten duel maps: ^2!maps^7 lists them, ^2!map <name>^7 changes it.",
            "^3Aim:^7 ^2!aim default^7 as he trained, ^2!aim max^7 no human limits on his eyes. ^2!note <text>^7 tells us what you noticed."]

    def cmd_help(self, player, msg, channel):
        for line in self.HELP:
            player.tell(line)

    def cmd_maps(self, player, msg, channel):
        player.tell("^3Maps:^7 {}. Change with ^2!map <name>^7.".format(", ".join(MAPS)))

    def cmd_note(self, player, msg, channel):
        if len(msg) < 2:
            return minqlx.RET_USAGE
        self.record(event="note", text=" ".join(msg[1:]), state=self.last, aim=self.aim, **self.score)
        player.tell("noted")

    def cmd_mind(self, player, msg, channel):
        on = len(msg) < 2 or msg[1].lower() not in ("off", "0", "stop")
        self.mind_on = on
        if self.brain is not None:
            self.brain.ask("mind", on)
        player.tell("Mind view {}.".format("on" if on else "off"))

    def cmd_aim(self, player, msg, channel):
        if len(msg) < 2:
            player.tell("^3Aim^7 ^2{}^7 ({}). ^2!aim {}^7 to change.".format(self.aim, AIM_SAY[self.aim], "|".join(AIM_LEVELS)))
            return
        lv = msg[1].lower().strip()
        if lv not in AIM_LEVELS:
            player.tell("^3Aim:^7 " + ", ".join("^2!aim {}^7 {}".format(k, v) for k, v in AIM_SAY.items()))
            return
        owner = (minqlx.get_cvar("qlx_owner") or "").strip()
        may = (not is_bot(player) and player.team in ("free", "red", "blue")) or (owner and str(player.steam_id) == owner)
        if not may:
            player.tell("^3Only the player in the duel can change the aim.^7")
            return
        if lv == self.aim_want:
            self.msg("^3Aim^7 ^2{}^7 stays.".format(lv))
            return
        self.set_aim(lv, "asked")
        self.msg("^3Aim^7 ^2{}^7: loading (a few seconds; his memory starts over).".format(lv))

    def set_aim(self, lv, why):
        self.aim_want = lv
        self.record(event="aim", level=lv, why=why)
        if self.ready:
            self.start_brain((minqlx.get_cvar("mapname") or "").lower(), lv)

    # ------------------------------------------------------------------ hooks
    def on_player_loaded(self, player):
        if not is_bot(player):
            for line in self.HELP:
                player.tell(line)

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

    def on_game_start(self, data):
        self.ready_ids = set()
        self.new_game = True
        self.game_t0 = time.time()
        self.game_over_t = 0.0

    def on_game_end(self, data):
        if self.real_game and not (isinstance(data, dict) and data.get("ABORTED")):
            self.game_over_t = time.time()
            self.vote_map_ok = True
        self.real_game = False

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
            self.record(event="player_stats", bot=bool(bot), who=(d.get("NAME") if bot else "person"), version=VERSION,
                        warmup=bool(d.get("WARMUP")), aborted=bool(d.get("ABORTED")), play_time=d.get("PLAY_TIME"),
                        kills=d.get("KILLS"), deaths=d.get("DEATHS"), damage=d.get("DAMAGE"), weapons=weapons,
                        pickups={k.lower(): v for k, v in (d.get("PICKUPS") or {}).items() if v})
        except Exception as e:                               # noqa: BLE001
            self.log("stats: {!r}".format(e))

    def on_map(self, mapname, factory):
        self.end_session()
        self.ready = False
        self.alive = {}
        self.game_over_t, self.go_f3 = 0.0, 0.0
        if self.aim_want != "default":
            self.record(event="aim", level="default", why="new map")
        self.aim_want = "default"                            # (as 3.0c's: back to the default on a new map)
        if self.next_brain is not None:
            self.next_brain.close()
            self.next_brain = None

    def after_game(self, now):
        return now - self.game_over_t < AFTER_GAME

    # ------------------------------------------------------------------ the frame
    def on_frame(self):
        try:
            self.frame()
        except Exception as e:                               # noqa: BLE001
            if time.time() > self.err_t:
                self.err_t = time.time() + 5
                import traceback
                self.log("frame error: {!r} | {}".format(e, " | ".join(l_.strip() for l_ in traceback.format_exc().splitlines()[-6:-1])))

    def cast(self):
        bobby, human, filler = None, None, None
        for p in sorted(self.players(), key=lambda q: q.id):
            if p.team == "spectator":
                continue
            if is_bot(p):
                if is_bobby(p):
                    if bobby is None:
                        bobby = p
                    elif time.time() > self.next_check:
                        self.next_check = time.time() + 3
                        minqlx.console_command("clientkick {}".format(p.id))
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
        self.start_brain(mapname, self.aim_want)
        self.setup_map = mapname

    def frame(self):
        now = time.time()
        mapname = (minqlx.get_cvar("mapname") or "").lower()
        self.brain_frame()
        if not self.ready or getattr(self, "setup_map", None) != mapname:
            for p in self.players():
                if is_bobby(p):
                    minqlx.set_bot_input(p.id, 0, 0, 0, 0, 0, 0.0, 0.0)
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
        real_human = human is not None and not is_bot(human)
        if real_human:
            self.human_t = now
        elif now - getattr(self, "human_t", 0.0) > 3.0:
            self.real_game = False
            if self.aim_want != "default" and now - getattr(self, "human_t", 0.0) > 3.0 and getattr(self, "human_t", 0.0) > 0:
                self.set_aim("default", "the player in the duel left")
                self.msg("^3Aim reset to^7 ^2default^7.")
        if self.go_f3:
            state_ = self.game.state if self.game is not None else None
            if state_ in ("countdown", "in_progress"):
                self.go_f3 = 0.0
            elif not self.go_sent or self.go_sent < self.go_f3:
                self.go_sent = now
                minqlx.console_command("allready")
            elif now - self.go_f3 > 5.0:
                self.go_f3, self.real_game = 0.0, False
                self.msg("^3The game did not start.^7 Press F3 again.")
        if self.vote_map_ok and not self.after_game(now):
            self.vote_map_ok = False
        if real_human and not self.real_game and self.game is not None and self.game.state not in ("warmup", None) \
                and now - self.last_abort > 30 and not self.after_game(now):
            self.last_abort = now
            self.log("game state {} - back to warmup".format(self.game.state))
            minqlx.console_command("abort")
        if bobby is None:
            spec_ = [p_ for p_ in self.players() if is_bobby(p_)]
            if spec_:
                t_ = self.__dict__.setdefault("bobby_spec_t", now)
                if now - t_ > 3.0:
                    self.bobby_spec_t = now
                    minqlx.console_command("put {} free".format(spec_[0].id))
                return
            self.__dict__.pop("bobby_spec_t", None)
            if now > self.next_check:
                self.next_check = now + 5
                minqlx.console_command("addbot bones 5 free 0 \"^6BOT ^5BobbyBones\"")
                for p_ in self.players():
                    if is_bobby(p_):
                        minqlx.console_command("put {} free".format(p_.id))
                self.log("BobbyBones added")
            return
        self.__dict__.pop("bobby_spec_t", None)
        self.give_autohop(bobby, now)
        if human is not None and filler is not None:
            if now > self.next_check:
                self.next_check = now + 5
                minqlx.console_command("clientkick {}".format(filler.id))
            return
        opp = human or filler
        if opp is None:
            if self.opp_bot and now > self.next_check:
                self.next_check = now + 5
                minqlx.console_command("addbot sarge {}".format(os.environ.get("DUEL_BOT_SKILL") or 5))
            minqlx.set_bot_input(bobby.id, 0, 0, 0, 0, 0, 0.0, 0.0)
            if self.sess:
                self.end_session()
            return
        bs, os_ = bobby.state, opp.state
        if bs is None or os_ is None:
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
        snap = self.snapshot(now, bobby, opp, bs, os_)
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
        self.log_frame(now, bobby, opp, bs, os_, [int(fwd), int(side), int(upk), int(buttons) & 1], r)
        c = self.acc
        c["frames"] += 1
        c["visible"] += int(r["visible"])
        c["fire"] += int(buttons) & 1
        c["brain_ms"] += float(r["ms"])
        wn_ = {v: k for k, v in QLNUM.items()}.get(int(weapon), "?")
        c["w"][wn_] = c["w"].get(wn_, 0) + 1
        if now > self.next_summary:
            self.next_summary = now + 60
            f = max(1, c["frames"])
            self.record(event="minute", visible=round(c["visible"] / f, 3), fire=round(c["fire"] / f, 3),
                        weapon_share={k: round(v / f, 2) for k, v in c["w"].items()}, brain_ms=round(c["brain_ms"] / f, 2),
                        dmg_dealt=bobby.stats.damage_dealt, dmg_taken=bobby.stats.damage_taken, aim=self.aim, **self.score)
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

    def snapshot(self, now, bobby, opp, bs, os_):
        """the real game this frame, as plain values (server/seat.py ServerGame.frame reads it)"""
        seats = []
        for p, st in ((bobby, bs), (opp, os_)):
            va = minqlx.view_angles(p.id)
            uc = minqlx.ran_usercmd(p.id)
            try:
                pf = int(minqlx.pm_flags(p.id)) if hasattr(minqlx, "pm_flags") else -1
            except Exception:                                # noqa: BLE001
                pf = -1
            own, am = st.weapons, st.ammo
            stats = p.stats
            seats.append(dict(id=int(p.id), alive=bool(st.health > 0), pos=[float(v) for v in st.position],
                              vel=[float(v) for v in st.velocity], view=[float(va[0]), float(va[1])], health=int(st.health),
                              armor=int(st.armor), weapon=int(st.weapon), has={w: bool(getattr(own, w)) for w in WEAPON_NAMES},
                              ammo={w: int(getattr(am, w)) for w in WEAPON_NAMES if w != "g"},
                              ducked=(bool(pf & 1) if pf >= 0 else (int(uc[5]) < 0)), buttons=int(uc[1]), up=int(uc[5]),
                              score=int(stats.score), kills=int(stats.kills), deaths=int(stats.deaths), dmg_dealt=int(stats.damage_dealt)))
        ids = {bobby.id: 0, opp.id: 1}
        ms = [(int(m[0]), ids.get(m[1], -1), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7]), float(m[8]))
              for m in minqlx.missiles()]
        now_ms, items = minqlx.item_states()
        state = self.game.state if self.game is not None else None
        t0g = self.game_t0
        if t0g is not None and state != "in_progress" and now - t0g > 3.0:
            t0g = self.game_t0 = None
        level = None
        if t0g is not None:
            try:
                level = (int(now_ms) - int(minqlx.get_configstring(13))) / 1000.0
            except Exception:                                # noqa: BLE001
                level = None

        def cv(name, scale=1.0):
            try:
                return max(0.0, float(minqlx.get_cvar(name) or 0) * scale)
            except (TypeError, ValueError):
                return 0.0
        game = dict(state=state, t0=t0g, timelimit_s=cv("timelimit", 60.0) or 600.0, overtime_s=cv("g_overtime"), level_s=level,
                    scoreboard=(minqlx.get_configstring(14) or "") == "1")
        self.last = dict(bobby=[round(v) for v in bs.position], opp=[round(v) for v in os_.position], bobby_hp=[bs.health, bs.armor],
                         opp_hp=[os_.health, os_.armor])
        return dict(t=now, seats=seats, missiles=ms, items_now_ms=int(now_ms),
                    items=[(int(a), str(b), float(x), float(y), float(z), bool(u), int(bk)) for a, b, x, y, z, u, bk in items],
                    game=game, new_session=self.new_session, new_game=self.new_game)

    # ------------------------------------------------------------------ the session logs (first repository docs/guides/LOGS.md, schema 3)
    def start_session(self, opp):
        self.end_session()
        kind = "spar" if is_bot(opp) else "human"
        mapname = (minqlx.get_cvar("mapname") or "").lower()
        self.sess = os.path.join(D, "sessions", "{}_{}_{}".format(time.strftime("%Y%m%d-%H%M%S"), mapname, kind))
        os.makedirs(self.sess, exist_ok=True)
        self.sess_opp = opp.id
        self.score, self.tot = dict(bobby=0, opp=0), {}
        self.new_session = True
        d = self.desc or {}
        meta = dict(schema=SCHEMA, started=round(time.time(), 2), map=mapname, opponent=kind,
                    opponent_name=opp.clean_name if is_bot(opp) else "human", policy=str(d.get("run", "")), train_minutes=0,
                    env="qlbot2 game/ (server/seat.py)", react_ms=int(d.get("react_ms", 0)), frame_ms=25, frame_columns=FRAME_COLS,
                    version=VERSION, aim=self.aim)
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
            self.record(event="end", version=VERSION, **self.score)
            for f in (self.frames_f, self.missiles_f):
                try:
                    f.close()
                except Exception:                            # noqa: BLE001
                    pass
        self.sess, self.frames_f, self.missiles_f, self.sess_opp = None, None, None, None

    def player_row(self, p, st, cmd):
        va = minqlx.view_angles(p.id)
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
        """one frames.csv row (the los column: -1, not worked out here) and the hits from the drops of health and armor"""
        oc = minqlx.ran_usercmd(opp.id)
        ms_ = minqlx.missiles()
        row = [round(now, 3), minqlx.item_states()[0], "-",
               *self.player_row(bobby, bs, bcmd), *self.player_row(opp, os_, [oc[3], oc[4], oc[5], oc[1] & 1]),
               int(r["visible"]), -1, -1, self.aim_err(bs.position, os_.position, minqlx.view_angles(bobby.id)),
               self.aim_err(os_.position, bs.position, minqlx.view_angles(opp.id)), len(ms_), oc[1],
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
