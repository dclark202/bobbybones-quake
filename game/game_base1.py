"""Duel simulator: two players per match, all duel weapons, items, damage, knockback, respawn. Self-play ready.

Same movement physics as movement_env (human 125 fps substeps). Each player only knows what a human would:
the opponent's position when in line of sight and inside a 110 degree view (150 ms late), or roughly when
heard nearby; incoming projectiles; item positions (map knowledge) and whether an item is up only while
looking at it. One policy can control both players (self-play).
Reward: +1 frag, -1 death (suicide = death), plus optional damage-dealt / item shaping (curriculum).

Weapons, measured on a real server (plugins/weaponlab.py, sim/validate_weapons.py, docs/RESULTS.md):
  rocket launcher   100 direct, 84 splash within 120 units, 1000 u/s, refire 0.8 s
  railgun           80, instant, refire 1.5 s
  lightning gun     6 per 50 ms, range 768
  machine gun       5 per 100 ms (the starting weapon)
  shotgun           20 pellets x 5, spread ~3 degrees (100 at 100 units, 60 at 300, 25 at 600), refire 1 s
  grenade launcher  100 direct, 100 splash within 150, 700 u/s with gravity, bounces, 2.5 s fuse, refire 0.8 s
  plasma gun        20 per hit every 100 ms, 2000 u/s, 15 splash within 20 units
  heavy machine gun 8 per 75 ms
  gauntlet          50 per 400 ms, melee reach
  A shot leaves one frame after the command; a projectile does not move on the frame it appears.
  Knockback: 5 u/s per point, with a factor per weapon; splash pushes upward; own splash damage is halved.
Items (Quake Live duel rules; pickup amounts measured on a real server, ammo caps not yet):
  health +5 (to 200) / +25 / +50 (to 100) / mega +100 (to 200), respawn 35 s; armor shard +5 / 25 / 50 / 100
  (to 200), respawn 25 s; weapons respawn 5 s; ammo 40 s. Armor absorbs 2/3 of damage. Health and armor above
  100 decay 1 per second. Spawn: 125 health, 0 armor.
Aim: mouse-like turn speeds (0.1 .. 60 degrees per frame) followed with a little inertia; jerky changes cost a
tiny bit of reward. The reticle-to-enemy distance is an input, computed from the player's current view and the
opponent's (150 ms old) position.
Weapon drills: in a share of rounds both players have exactly one weapon (see drill_p / drill_weapons).
"""
import json
import math
import os
import paths as _paths  # (carry, stage 1) where the data files are
import sys

import numpy as np
try:                                                         # (the frame budget, 2026-10-29) see _clip
    from numpy._core.umath import clip as _UCLIP
except ImportError:                                          # (numpy 1.x: np.clip itself)
    _UCLIP = None


def _clip(a, lo, hi):
    """_clip(a, lo, hi): a float array with both bounds straight to the ufunc that np.clip ends in (np.clip ->
    ndarray.clip -> numpy's _methods._clip -> umath.clip), without the three Python layers on the way"""
    if _UCLIP is not None and type(a) is np.ndarray and a.dtype.kind == "f" and lo is not None and hi is not None:
        return _UCLIP(a, lo, hi)
    return np.clip(a, lo, hi)


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # (the repository's root: settings/)
import settings as _settings  # noqa: E402
S = _settings.game()                                       # the settings file's values (settings/game.toml): every setting is S.<its name>
from fastnp import norm as _norm, stack as _stack  # noqa: E402  (the frame budget, 2026-10-30)


def _hist_pick(hist, j, pick, rows=None):
    """_stack([h[j] for h in hist])[pick, rows] (rows: 0 .. n-1 when None) without stacking the whole history: each
    player's one entry read where it is, in the dtype the stack would have had (the frame budget, 2026-10-30). j None:
    the history's entries themselves"""
    col = hist if j is None else [h_[j] for h_ in hist]
    dt_ = np.result_type(*col)
    pk_ = np.asarray(pick).tolist()
    rw_ = range(len(pk_)) if rows is None else np.asarray(rows).tolist()
    return np.array([col[p_][r_] for p_, r_ in zip(pk_, rw_)], dt_)
import qsim  # noqa: E402
from qsim import World  # noqa: E402
import jump_links as JL  # noqa: E402
import rocket_jumps as RJM  # noqa: E402

DT = 0.025
MOUSE_DENSE = True
_T23 = [0.03, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60]
_T61 = [0.03, 0.1, 0.17, 0.25, 0.35, 0.5, 0.65, 0.82, 1.0, 1.2, 1.45, 1.7, 2.0, 2.35, 2.75, 3.2, 3.6, 4.0, 4.6, 5.3, 6.0, 7.0, 8.0, 9.5, 11.2, 13.0, 15.0, 21.0, 30.0, 60.0]
_T = _T61
TURN = np.array([-v for v in reversed(_T)] + [0] + _T, np.float32)            # degrees per frame (23 or 61)
TURN_23 = np.array([-v for v in reversed(_T23)] + [0] + _T23, np.float32)
_P15 = [0.03, 0.1, 0.3, 1, 3, 8, 20]
_P35 = [0.03, 0.1, 0.18, 0.3, 0.48, 0.7, 1.0, 1.4, 1.9, 2.4, 3.0, 4.0, 5.2, 6.5, 8.0, 12.5, 20.0]
_P = _P35
PITCH = np.array([-v for v in reversed(_P)] + [0] + _P, np.float32)           # degrees per frame (15 or 35)
PITCH_15 = np.array([-v for v in reversed(_P15)] + [0] + _P15, np.float32)

# weapon table. kind: proj (projectile), hit (instant trace), pellet (shotgun), melee
RL, RG, LG, MG, SG, GL, PG, HMG, G = range(9)
WEAPONS = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
NW = len(WEAPONS)
W_KIND = ("proj", "hit", "hit", "hit", "pellet", "proj", "proj", "hit", "melee")
W_DMG = np.array([100, 80, 6, 5, 5, 100, 20, 8, 50], np.float32)             # per hit / pellet
W_REFIRE = np.array([0.8, 1.5, 0.05, 0.1, 1.0, 0.8, 0.1, 0.075, 0.4], np.float32)
W_KNOCK = np.array([0.9, 0.85, 1.167, 0.4, 0.85, 1.1, 1.1, 0.625, 1.0], np.float32)     # direct hits, on other players
W_RANGE = np.array([0, 8192, 768, 8192, 8192, 0, 0, 8192, 52], np.float32)
# projectiles: speed, splash damage, splash radius, gravity, fuse seconds (0 = explodes on contact only)
P_SPEED = {RL: 1000.0, GL: 700.0, PG: 2000.0}
P_SPLASH = {RL: 84.0, GL: 100.0, PG: 15.0}
P_RADIUS = {RL: 120.0, GL: 150.0, PG: 20.0}
P_GRAV = {RL: 0.0, GL: 800.0, PG: 0.0}
P_FUSE = {RL: 0.0, GL: 2.5, PG: 0.0}
GL_BOUNCE = 0.65
# (2.1, third pass; the owner, 2026-11-11: the lightning gun "is for cleanup": break the enemy's stack down with the chunk weapons, then
# finish him with what does it surely; "we need to have a way to estimate whether the lg ammo owned is (on average) enough to cover
# the expected remaining stack"; "not if every shot hit ... It needs to be based around the hit rate he believes he will get, or perhaps
# simpler just an average dps of each weapon") THE FINISH TIME's table: FIN_RATE [weapon, distance band] = HIS OWN damage a second of
# trigger held (misses and splash in it), by the distance to the enemy (under 400, 400 to 768, over 768 units). Measured from his own
# recorded games by tools/run/fin_rate.py and given as the environment's FIN_RATE (27 numbers: the weapons in WEAPONS' order joined by
# ";", a weapon's three bands by ","); a play variable (the checkpoint's and the export's env_vars carry it: play, checks and a server
# read the same table) and a live one (re-measured as his aim changes). A fact about his own hands: nothing of the pros' (CLAUDE.md
# rule 12). FIN_RATE_DEFAULT IS A PLACEHOLDER, by design and not measured (a guessed hit share of each weapon's full rate): it is
# there so the code runs before the first measurement on 1.8's end; a run's command carries the measured table.
FIN_BANDS = (400.0, 768.0)
FIN_RATE_DEFAULT = np.array([[45.0, 30.0, 15.0],      # rl    PLACEHOLDER
                             [25.0, 22.0, 20.0],      # rg    PLACEHOLDER
                             [48.0, 38.0, 0.0],       # lg    PLACEHOLDER (its reach is 768 units)
                             [18.0, 15.0, 12.0],      # mg    PLACEHOLDER
                             [40.0, 15.0, 5.0],       # sg    PLACEHOLDER
                             [25.0, 12.0, 4.0],       # gl    PLACEHOLDER
                             [50.0, 30.0, 12.0],      # pg    PLACEHOLDER
                             [35.0, 28.0, 20.0],      # hmg   PLACEHOLDER
                             [40.0, 0.0, 0.0]],       # g     PLACEHOLDER
                            np.float32)
FIN_RATE_MAX = 250.0                                   # (no weapon's full rate reaches it: plasma's is 200)


def fin_rate_parse(s):
    """FIN_RATE's string -> [NW, 3] float32 (unset or empty: the placeholder). Raises ValueError on anything else"""
    s = (s or "").strip()
    if not s:
        return FIN_RATE_DEFAULT.copy()
    try:
        t = np.array([[float(x_) for x_ in r_.split(",")] for r_ in s.split(";")], np.float32)
    except ValueError:
        raise ValueError("FIN_RATE {!r}: numbers only".format(s))
    if t.shape != (NW, 3) or not np.isfinite(t).all() or (t < 0).any() or (t > FIN_RATE_MAX).any():
        raise ValueError("FIN_RATE: {} weapons by 3 distance bands, each within 0 .. {}".format(NW, FIN_RATE_MAX))
    return t




FIN_RATE = fin_rate_parse(S.FIN_RATE)
SPLASH_KNOCK, SPLASH_KNOCK_SELF = 1.07, 1.3            # splash pushes 5 u/s per point of splash damage, times this
                                                       # (rocket at an enemy's feet 450 u/s, at your own 549; plasma 80 / 95)
SPLASH_NEAR = 20.0                                     # measured splash falloff sits ~20 units closer than box distance
SG_PELLETS, SG_SIGMA = 20, 3.0                         # pellet spread: gaussian, degrees
# Machine guns scatter (owner, 2026-10-07: "mg all game is garbage"; the simulator's had none, so at 50% hits it was a
# laser at any range). Each bullet leaves inside a cone of this half-angle, as in the Quake 3 source (spread 200 at
# 8192 units, radius uniform). NOT yet measured on a Quake Live server: to be checked with plugins/weaponlab.py.
MG_SPREAD = 1.4                                        # degrees; 0 = none (duel_env_v8 and older)
SELF_FACTOR, SPAWN_HP, VIEW_H = 0.5, 125.0, 26.0
SWITCH = 0.425                                         # seconds from the switch command until the new weapon can fire
                                                       # (measured: 17 frames, weaponlab set 3; was a guessed 0.1)
SWITCH_COST = 0.02                                     # reward cost per weapon switch (0.002 was drowned out by the entropy bonus)
BLIND_FIRE_COST = 0.003                                # per frame of holding fire with no enemy seen for over a second (was 0.0005)
MOUSE_SMOOTH_FINE = 0.2                                # less view inertia for small corrections (commands up to 1 degree)
NORMAL, AIM, DRILL, MOVE, SOLO, COURSE = range(6)      # round kinds (SOLO: test rooms only; COURSE: lab-map movement courses)
STYLES = ("random", "still", "slow", "fast", "jump")   # scripted target movement (test rooms use 1-4)
DRILL_AMMO = np.array([15, 10, 100, 100, 15, 10, 80, 100, 1], np.float32)   # finite ammo in drill and aim rounds
MOVE_SCALE, MOVE_ARRIVE = 0.2, 0.3                     # movement rounds: reward per second gained toward the goal, arrival
# Item runs (owner, 2026-10-07: "solo runs on the maps to learn where the things are", as people learn a map; RESULTS
# 2026-10-07 09:15: alone, with the intention fixed, he took the item in 0 to 29% of 30-second rounds). A share of the
# playing time (ITEM_RUN_P) he is alone on the map: the target is given to him as his intention (one of the big items
# that is lying there, drawn at random, the next one when he has it), he is paid for every second of the way gained,
# loses the same for every second that passes, and gets a bonus on taking it. The game's spawn, real pickups.
RUN_LEN, RUN_SCALE, RUN_ARRIVE = 60.0, 0.2, 0.5
# Collect, then fight (the second half of the owner's solo-run idea: "actually see the benefit of picking them up"): a
# share of the item runs (COLLECT_FIGHT_P) turns into a fight after RUN_COLLECT seconds. Half of the seats, drawn at
# random, are put back to a plain spawn; the others keep what they gathered. So he meets, from both sides, a fight
# that was decided by what was collected before it.
RUN_COLLECT = 20.0
# The weapon rule (owner, 2026-10-07: "rockets are probably the most used weapon in the game, he needs to be coaxed
# into using them"; he picked the launcher up nine times in three games against Nightmare and never fired it): what a
# plain player would hold at this distance from an enemy seen in the last 1.5 s, among the weapons he has with ammo:
# rockets from W_RULE_RL[0] to W_RULE_RL[1] units, lightning up to its range, the rail beyond, else the machine gun.
# A label for the trainer's --weapon-teach loss on the weapon key, like the intention seed; not a reward.
W_RULE_RL, W_RULE_LG, W_RULE_RG = (60.0, 300.0), 700.0, 500.0
W_RULE_RG_OK = 300.0   # owner (2026-10-07): lightning and rail overlap by a lot. The rail is the choice from 500 on, the lightning
                       # gun up to 700; with the lightning gun in hand up to 700, or the rail in hand from 300 on, he is left alone
# (the distances are people's: in 183 minutes of logged play, with every weapon to hand, the weapon fired most was
# rockets below 150 units (28%), lightning from 150 to 700 (28% rising to 64%, rockets 17% then 6%), the rail beyond
# 700 (40%); tools/player_card.py. The first guess was rockets 100 to 450, the rail beyond 600.)
N_GOAL = 7                                             # goal inputs: on, where (3), next waypoint (3)
# inputs added after duel_gru_v3 (appended at the end, so an older network can be widened without losing skills):
# clock and score 10, more items 8 x 6, sounds 20, map position and identity 6, view / up / long rays 28,
# enemy details 12, hit feedback 4, nearest teleporter and jump pad 11, crouched 1
# (2026-10-06, v8) Inputs that are always zero on arena1 were retired, to keep the network near 400 inputs: yellow
# and green armor and the heavy machine gun (as items, as weapons held, owned, with ammo, in the enemy's hands, in
# memory, as shot sounds), the third health, the ammo boxes, the map name, the 60 s clock, and the directions of the
# routes (the chosen route keeps its direction, see N_INTENT). They come back with the duel maps (BACKLOG B-101): a
# widening, as before. The shotgun, grenade launcher and plasma gun stay (owner, 12:50: he must know the game's main
# weapons on every map, whether this map has them or not).
OBS_W = np.arange(9)                                       # the weapons the inputs cover: all nine (HMG back for v9: 29 of the 62 maps have one)
N_XITEMS = 4
N_VIEW, N_UP, N_LONG = 15, 5, 8
N_EXTRA = 8 + 6 * N_XITEMS + 20 + 3 + (N_VIEW + N_UP + N_LONG) + (len(OBS_W) + 3) + 4 + 11 + 1
MAP_IDS = ("bloodrun", "aerowalk", "lostworld")       # third slot was campgrounds until 2026-10-04
HEAR_EVT = 1200.0                                      # item pickups, weapon fire, jumps, teleports are heard this far
                                                       # (not measured against the game)
VIEW_H_DUCK, TOP, TOP_DUCK = 12.0, 32.0, 16.0          # eye height and box top when crouched (Quake 3 values)
WALK_SILENT = True
WALK = 58                       # key strength when walking (WALK_SILENT=1: 146.1 < 150 u/s HF_STEP_SPEED)
# Finger limits (2026-10-05): the left hand as on a keyboard. Five fingers, each with its own keys:
#   ring = strafe left, middle = forward AND back (one finger: no direct reversal, it passes through "no key"),
#   index = strafe right AND the weapon keys, thumb = jump, little finger = crouch (and walk).
# A finger that has just acted cannot act again for FINGER_HOLD frames, and the whole hand has a budget of
# KEY_RATE key actions a second (a press and a release are one action each; a weapon switch is one action).
# The numbers come from how fast a hand taps, not from the demos: keys inferred from demos flicker too much.
RING, MIDDLE, INDEX, THUMB, LITTLE = range(5)
KEY_EVERY = max(1, int(S.KEY_EVERY))
FINGER_HOLD = np.array([4, 4, 4, 4, 4], np.int64)     # frames: FAST_HANDS=1 aligns all 5 fingers to 100 ms (THUMB_50MS=1: 50 ms thumb)
KEY_RATE = S.KEY_RATE
KEY_BURST = S.KEY_BURST     # (owner, 2026-10-08: 5 a second from v13 on; he asked for 6.8 and
#   got 3.8, and people sustain 6.8 over ten seconds at their 90th percentile: to be watched)
# (2026-10-05, later) The budget is the hand's stamina: a burst of up to KEY_BURST key actions in quick succession,
# refilled at KEY_RATE a second, so that after a burst the hand is slow until it has recovered.
# The left hand also decides only every KEY_EVERY frames (ten times a second at the default 4; every frame with KEY_EVERY=1, as 3.0a): what the keys and the weapon choice
# should be is read from the network then and held in between. The mouse and the fire button stay at 40 a second.
# The right hand on the mouse: index finger = fire, middle finger = zoom (held). The same rule: a finger that has
# just acted cannot act again for this many frames (a click is a press and a release). Fire: 200 ms, so at most 2.5
# clicks a second (owner, 2026-10-07: "he is spamming the lightning fire button; you hold it down; 2 or 3 clicks a
# second max"; it was 100 ms, five clicks a second, until v10). FIRE_HOLD sets the frames.
MOUSE_HOLD = np.array([S.FIRE_HOLD, 6], np.int64)   # fire 175 ms: 2.9 clicks a second (owner, 2026-10-08: "up the clicks to 3"; 8 frames in v11), zoom 150 ms
# Zoom: the view narrows to ZOOM of its size (100 x 75 degrees -> 40 x 30), and the same hand movement turns the
# view ZOOM as far: finer aim and less shake in degrees, but slower turning and no view of the surroundings.
ZOOM = 0.4
# Sight limits (2026-10-05): distances to walls, floor and ceiling are only known inside the field of view (about
# 100 x 75 degrees around where he is looking, pitch included). Outside it they read UNSEEN.
FOV_H, FOV_V = math.radians(50.0), math.radians(37.5)
UNSEEN = -1.0
VEL_REACT_FRAMES = 8                                   # the enemy's velocity is known 200 ms late
ITEMS_ROOM_REWARD = 0.5                                # per pickup in the lab map's items room
FALL_MED, FALL_FAR = 40.0, 60.0                        # Quake 3 fall damage: 5 above "medium", 10 above "far"
# scripted fighter styles, good and bad. Columns: turn gain, aim noise (deg), backs off below this distance,
# advances above this distance, fixed weapon (-1 = rockets close / lightning mid / rail far, -2 = random)
# The ninth, "nightmare", is a stand-in for the game's Nightmare bot in the simulator, for checks only (tools/duel_eval.py;
# never drawn in training: persona_p gives it no share, and the game's bots are a yardstick, not a teacher): the item
# runner (script 3) with the weapons the game's bot was logged to fire (692 minutes of sparring: shotgun 36%, rail 26%,
# rockets 15%, lightning 12%, machine gun 11%; the rail beyond 700 units), little jumping, and an aim whose noise
# (NM_NOISE, degrees a frame) is set so that its scores against v10 and v11 come out as the real bot's did.
PERSONAS = ("allround", "sniper", "rusher", "tracker", "dodger", "stander", "jumper", "spammer", "nightmare",
            "holder", "lobber", "watcher")
NIGHTMARE = 8
# The last three (owner, 2026-10-09; docs/SCOPE_v15.md A1) are item runners (script 3) that do to him what people do:
#   holder   takes the mega and the red armor on their clocks whatever he has, and comes for him after a frag (B-188)
#   lobber   grenades and plasma into the place he is about to come out of (B-189)
#   watcher  stands where his way to an item can be seen, with the rail (B-190)
# Never drawn unless persona_p gives them a share.
HOLDER, LOBBER, WATCHER = 9, 10, 11
HOLD_EARLY = 3.0                                          # the holder leaves for an item so as to be there this early
P_GAIN = np.array([0.4, 0.4, 0.4, 0.45, 0.4, 0.15, 0.3, 0.3, S.NM_GAIN, 0.4, 0.4, 0.4], np.float32)
P_NOISE = np.array([0.3, 0.3, 0.5, 0.3, 0.3, 0.6, 1.5, 1.5, S.NM_NOISE,
                    S.NM_NOISE, 0.5, 0.3], np.float32)
P_NEAR = np.array([200, 700, 0, 250, 300, 0, 0, 200, 150, 150, 300, 700], np.float32)
P_FAR = np.array([500, 1200, 0, 550, 600, 1e9, 0, 500, 600, 600, 700, 1200], np.float32)
P_WEAPON = np.array([-1, RG, RL, LG, -1, -1, -1, -2, -3, -1, -1, RG], np.int64)
NM_WEAPONS, NM_WEIGHTS = np.array([SG, RG, RL, LG, MG], np.int64), np.array([0.36, 0.26, 0.15, 0.12, 0.11])
# ---- Aim ability (2026-10-08): the error in where he sees the enemy, the delays, the flinch and the hand's noise are the
# settings file's (settings/game.toml, [player.eyes] and [player.hand]); the old aim levels and presets that made them are gone.
REACT_FRAMES = 4                                       # 100 ms (!aim default; 2 = 50 ms until branch aim2, 2026-10-27): tracking an enemy already in view lags by this much.
ACQUIRE_FRAMES = 8                                     # 200 ms: an enemy who has just come into view is not reacted to before this
# SEAT_DELAYS (2026-10-12, B-226): the two delays above are one number for every seat of a simulator (env.react_frames,
# env.acquire_frames: the trainer's --react-ms and --acquire-ms), or, in a check that seats two networks trained with
# different delays, one a seat: env.react_seat / env.acquire_seat (whole-number arrays, a number a seat; None: the one
# number). With them set, react_frames and acquire_frames must be the largest of the seats' (the lengths of the kept
# history go by them); sim/test_suite.py's set_delays() does it. In a group of more than two the block of the other
# enemies in view (_ffa) takes the largest delay for every seat.
SEAT_DELAYS = True
TURN_CAP = 30.0                                        # fastest flick, degrees per frame (1200 deg/s)
MOTOR_NOISE, MOTOR_BASE = S.MOTOR_NOISE, S.MOTOR_BASE   # (0.10, 0.05 at level 3) hand noise: this share of the view movement, plus a little, per frame (0.14 until 2026-10-06 evening, owner: tune up)
RELOAD_JITTER, RELOAD_JITTER_MAX = 0.05, 0.12          # slow weapons: random extra delay after the reload (mean, max seconds)
DMG_TAKEN_W = 2.0                                      # damage taken (any source) weighs this much against damage dealt
FIRE_TOGGLE_COST = 0.003                               # reward cost each time the fire button changes (holding is free)
LOAD_GUNS = (0, 1, 2, 4, 5, 6, 7)                      # weapons that random loadouts draw from (all but machine gun, gauntlet)
#                                                       older note: default 25 ms (one frame): what a player knows about the opponent lags.
                                                       # Was 6 (150 ms) up to duel_gru_v2; per run: env.react_frames / --react-ms
# (2026-10-05) He reads where the enemy is against his crosshair only this well: a slowly drifting error, in degrees,
# on the direction to an enemy in view (every input that gives that direction carries it). A person judges the
# gap between crosshair and target by eye, not to a hundredth of a degree.
PERCEPT_SIGMA, PERCEPT_TAU = S.PERCEPT_SIGMA, S.PERCEPT_TAU   # (by the aim level since 2026-10-08; 1.2, 0.5 in v11 and v12)
# degrees; seconds over which the error drifts. 2026-10-06 evening 1.0 -> 0.6 after the reflex room (he was wider than the owner
# there). 2026-10-07 evening the owner asks for LESS hitscan aim: in real games he is on target 56% of the time an enemy is in view
# (people 23%, Nightmare 27%) and 2.1 degrees off while firing (people 3.2): the reflex room flatters people. What makes a
# person's aim worse in play than in the room is not reaction: it is a slow, wandering offset (he "thinks" the enemy is a little
# off for half a second, not for a frame) that grows with how fast the target crosses his view. So for v11 (set by the launch
# file): a larger error that drifts slowly (PERCEPT_TAU 0.5: the memory cannot average it away as it does the 0.15 s one) and
# PERCEPT_SPEED degrees more for every degree a second the enemy's direction moves, at most PERCEPT_SPEED_MAX.
PERCEPT_SPEED, PERCEPT_SPEED_MAX = S.PERCEPT_SPEED, S.PERCEPT_SPEED_MAX
# (v0.5.0: PERCEPT_SPEED_MAX settable, a PLAY_VAR; 3 degrees as before. The calibration of 2026-10-26: at 3 the lightning gun's
#  hit rate stops falling near 40% whatever PERCEPT_SPEED, the pros' is 33%.)
# PERCEPT_SPEED_MAX_RG / PERCEPT_SPEED_MAX_LG (v0.5.0, after the review of 2026-10-26; PLAY_VARS and live): the cap with the
# railgun / the lightning gun in hand (0: PERCEPT_SPEED_MAX). One cap moved both together (cap 5: lightning 37.4%, rail 38.2%,
# the pros 32.7 / 43.5): a rail shot is a flick, the lightning gun a track. Both 0 = the simulator before, bit for bit.
PERCEPT_SPEED_MAX_RG = S.PERCEPT_SPEED_MAX_RG     # (aim2 branch: !aim default's 0.001 when unset)
PERCEPT_SPEED_MAX_LG = S.PERCEPT_SPEED_MAX_LG
# Values since 2026-10-07 20:15 (the first "click", owner: "nudge hitscan aim down 1-2 clicks"): 1.2 degrees, 0.5 s, 0.012.
# v10 under them in the reflex room, not yet adapted: error on a strafing target 3.0 -> 3.8 degrees (the owner 2.45), time on
# it 58% -> 54% (40%), lightning damage a second 83 -> 75 (58), first rail shot on a jumping target 74% -> 65% (88%).
# The second click, measured and kept ready: 1.6 / 0.6 / 0.02 -> 5.2 degrees, 44%, 67, 57%. Before: 0.6 / 0.15 / 0.
# (2026-10-05, B-94) Being shot at costs aim: a hit throws his read of the enemy's direction off by FLINCH_PER_DMG
# degrees per point of damage (at most FLINCH_MAX at a time), and the error stays larger while the flinch fades
# (FLINCH_TAU seconds). First values; to be set from players in the reflex test (calm half against the half under fire).
FLINCH_PER_DMG, FLINCH_MAX, FLINCH_TAU = S.FLINCH_PER_DMG, S.FLINCH_MAX, S.FLINCH_TAU   # (0.12, 3.0, 0.3 until v12)
SURPRISE_MS = S.SURPRISE_MS


def surprise_frames(ecc, seen_t, ms=None):
    """frames more before an enemy who comes into view is noticed: by how far off the crosshair he is (degrees) and by
    whether he was seen or heard in the last two seconds (see the aim ability above)"""
    return np.rint((SURPRISE_MS if ms is None else ms) * _clip((ecc - 10.0) / 30.0, 0.0, 1.0) * np.where(seen_t < 2.0, 0.5, 1.0) / 25.0).astype(np.int64)
# (2026-10-05, B-93) The tracking delay is an average, not a floor: with an enemy in view he is sharper for a short
# spell (FOCUS_GAIN frames quicker) while his focus lasts, then slower than the average (FOCUS_LOSS frames) until
# it has come back. Focus runs down at one second a second with an enemy in view and comes back at FOCUS_REFILL.
FOCUS_SECS, FOCUS_REFILL, FOCUS_GAIN, FOCUS_LOSS = 2.0, 0.25, 2, 1
# ---- AIM2 (v0.5.2 proposal, 2026-10-27; docs/v0.5.2/AIM_MODEL.md). All off by default: the simulator before, bit for bit.
# PLAY_VARS (a checkpoint, policy.npz and the plugins carry them); the numbers are live (live.json) so a run can open them
# slowly. One model for every weapon: nothing here looks at the weapon in hand.
#   AIM2=1          the sight error's speed term is the RETINAL SLIP and the ECCENTRICITY, not the world bearing's rate
#                   (PERCEPT_SPEED and its caps): slip = |the target's angular rate - his view's angular rate| (deg/s), as of
#                   his read delay (the same frame of the past as the place he reads); error + min(AIM2_C_SLIP x max(0, slip -
#                   AIM2_S0), AIM2_CAP_SLIP). Eccentricity = the angle between his view and the target as of the delay;
#                   error + min(AIM2_C_ECC x max(0, ecc - AIM2_E0), AIM2_CAP_ECC). Zoomed, the whole error (base, flinch,
#                   slip, eccentricity) is ZOOM as large (with ZOOM_PERCEPT; before: the base only). AIM2_W (live, 0..1, 1 by
#                   default) blends: the old speed term x (1 - W) + the new terms x W (W = 0: the old error exactly).
#   AIM2_SPLIT=1    the world picture apart from the aim error: the perceived place for his map memory, belief, places and
#                   tokens (and the geometry of the rocket and plasma lead and the rocket floor point) gets the delay and
#                   RANGE_FIX (VEL_FIX on the velocity) but the sight error only x (1 - AIM2_SPLIT_W) (live, 1 by default);
#                   the sight error stays on the crosshair-to-target angles, the on-target flag, the burst-to-enemy closeness
#                   and the final angles of the lead and rocket aim inputs.
#   AIM2_FOCUS=1    focus no longer cuts the read delay by FOCUS_GAIN frames: the cut is AIM2_FOCUS_GAIN (live, 0 by
#                   default; 2 = the old cut) and while focus lasts the base sight error is x AIM2_FOCUS_SIG (live, 0.75).
#   AIM2_FLINCH=1   a hit grows the flinch's sustained error only (FLINCH_TAU), no instantaneous kick to the error itself.
#   AIM2_SMOOTH_K   (live, 1 by default = as before) the view inertia MOUSE_SMOOTH / _FINE times this factor (0: none; the
#                   hand's bandwidth HAND_BAND then is the only filter between his command and his view).
AIM2 = True
AIM2_FLINCH = True


def _aim2_values():
    """the numbers of AIM2 (see above) from the settings"""
    v = dict(AIM2_W=S.AIM2_W, AIM2_C_SLIP=S.AIM2_C_SLIP, AIM2_S0=S.AIM2_S0,
             AIM2_CAP_SLIP=S.AIM2_CAP_SLIP, AIM2_C_ECC=S.AIM2_C_ECC, AIM2_E0=S.AIM2_E0,
             AIM2_CAP_ECC=S.AIM2_CAP_ECC, AIM2_SPLIT_W=S.AIM2_SPLIT_W,
             AIM2_FOCUS_GAIN=S.AIM2_FOCUS_GAIN, AIM2_FOCUS_SIG=S.AIM2_FOCUS_SIG,
             AIM2_SMOOTH_K=S.AIM2_SMOOTH_K,
             AIM3_W=S.AIM3_W, AIM3_PURSUIT_TAU=S.AIM3_PURSUIT_TAU, AIM3_PURSUIT_GAIN=S.AIM3_PURSUIT_GAIN,
             AIM3_FIX_TAU=S.AIM3_FIX_TAU, AIM3_SIZE_A=S.AIM3_SIZE_A, AIM3_SIZE_B=S.AIM3_SIZE_B,
             AIM3_LEAD=S.AIM3_LEAD, AIM3_RELOAD=S.AIM3_RELOAD, AIM5_LEAD=S.AIM5_LEAD)
    if not (0.0 <= v["AIM3_LEAD"] <= 1.0 and 0.0 <= v["AIM3_RELOAD"] <= 1.0):
        raise ValueError("AIM3_LEAD and AIM3_RELOAD must be within 0 .. 1")
    if not 0.0 <= v["AIM5_LEAD"] <= 1.0:
        raise ValueError("AIM5_LEAD must be within 0 .. 1")
    if not (0.0 <= v["AIM3_SIZE_A"] <= 5.0 and 0.0 <= v["AIM3_SIZE_B"] <= 5.0):
        raise ValueError("AIM3_SIZE_A and AIM3_SIZE_B must be within 0 .. 5")
    if not (0.0 <= v["AIM3_W"] <= 1.0 and 0.0 <= v["AIM3_PURSUIT_GAIN"] <= 1.0):
        raise ValueError("AIM3_W and AIM3_PURSUIT_GAIN must be within 0 .. 1")
    if not (0.01 <= v["AIM3_PURSUIT_TAU"] <= 10.0 and 0.01 <= v["AIM3_FIX_TAU"] <= 10.0):
        raise ValueError("AIM3_PURSUIT_TAU and AIM3_FIX_TAU must be within 0.01 .. 10 (seconds)")
    for k_ in ("AIM2_W", "AIM2_SPLIT_W", "AIM2_FOCUS_SIG", "AIM2_SMOOTH_K"):
        if not 0.0 <= v[k_] <= 1.0:
            raise ValueError(k_ + " must be within 0 .. 1")
    for k_ in ("AIM2_C_SLIP", "AIM2_S0", "AIM2_CAP_SLIP", "AIM2_C_ECC", "AIM2_E0", "AIM2_CAP_ECC"):
        if not 0.0 <= v[k_] <= 1000.0:
            raise ValueError(k_ + " must be within 0 .. 1000")
    if v["AIM2_FOCUS_GAIN"] not in (0.0, 1.0, 2.0):
        raise ValueError("AIM2_FOCUS_GAIN must be 0, 1 or 2 (frames)")
    return v


globals().update(_aim2_values())


HAND7_MAX = 16             # (HAND7_AVG) the longest average the hand can take, frames (its history is kept this long)
HAND6_STAGES_MAX = 6       # (HAND6_STAGES) the most stages aim6's hand can have


def _aim6_values():
    """(3.0a) the live numbers of aim6: HAND6, HAND6_FC, and VEL_WEBER, VEL_MIN, RANGE_WEBER, PAD_DEG made live (their import defaults;
    PAD_DEG: the mouse pad's width, read where it is used: the pad's edge and his pad input)"""
    v = dict(HAND6=S.HAND6, HAND6_FC=S.HAND6_FC, VEL_WEBER=S.VEL_WEBER, VEL_MIN=S.VEL_MIN,
             RANGE_WEBER=S.RANGE_WEBER, PAD_DEG=S.PAD_DEG,
             HAND7_AVG=S.HAND7_AVG, HAND6_STAGES=S.HAND6_STAGES)
    if not 0.0 <= v["HAND6"] <= 1.0:
        raise ValueError("HAND6 must be within 0 .. 1")
    if not 0.5 <= v["HAND6_FC"] <= 40.0:
        raise ValueError("HAND6_FC must be within 0.5 .. 40 (Hz)")
    if not (0.0 <= v["HAND7_AVG"] <= HAND7_MAX and float(v["HAND7_AVG"]).is_integer()):
        raise ValueError("HAND7_AVG must be a whole number of frames within 0 .. {}".format(HAND7_MAX))
    if not (1.0 <= v["HAND6_STAGES"] <= HAND6_STAGES_MAX and float(v["HAND6_STAGES"]).is_integer()):
        raise ValueError("HAND6_STAGES must be a whole number within 1 .. {}".format(HAND6_STAGES_MAX))
    for k_ in ("VEL_WEBER", "RANGE_WEBER"):
        if not 0.0 <= v[k_] <= 1.0:
            raise ValueError(k_ + " must be within 0 .. 1")
    if not 60.0 <= v["PAD_DEG"] <= 2000.0:
        raise ValueError("PAD_DEG must be within 60 .. 2000 (degrees)")
    if not 0.0 <= v["VEL_MIN"] <= 400.0:
        raise ValueError("VEL_MIN must be within 0 .. 400")
    return v


# AIM3_RELOAD (2026-11-11, docs/design/AIM3.md section 5; with AIM3; live; 1 = as before to the bit): a factor on the slow weapons' random extra
# wait after every shot (RELOAD_JITTER: mean about 43 ms, never none). Measured on the pros (tools/run/pro_refire.py, 400 demos): with the
# trigger held their next rocket leaves on the reload's own frame in 48% of pairs (grenades 77%, shotgun 39%, rail 25%), the median wait 25 ms:
# a held trigger has no such delay, and a fresh press is already under his finger limits. 0 = none.
# AIM3_LEAD (2026-11-11, docs/design/AIM3.md section 5; with AIM3; live; 0 = as before to the bit): the rocket's and the plasma's meeting point
# (the six "lead" inputs, _v14) was made from the enemy as he saw him a reaction time ago plus the enemy's speed x the shot's flight time,
# so it lay behind a crossing enemy by his speed x that delay (his rockets: 0.17 of a full lead behind; the pros 0.02: a person leads over
# his own delay too). At 1 the enemy's move over the delay (his own perceived speed, late and with its error, x react_frames x DT) is added
# before the flight; between: that share of it. From his own senses only.
AIM3_SIZE_MAX = 5.0                                    # degrees: his half width as it counts for the base error, at most (nearer than 170 units)
MOUSE_SMOOTH = 0.75                                    # view velocity inertia per frame
JERK_COST = 0.00002                                    # reward cost per degree/frame of change in the turn command
FOV_COS = math.cos(math.radians(55))
HEAR = 800.0
K = 8                                                  # projectiles in flight per player, max
MINS = np.array([-15, -15, -24], np.float32)
MAXS = np.array([15, 15, 32], np.float32)
ARMOR_ABSORB = 0.66
AMMO_MAX = np.array([25, 25, 150, 150, 25, 25, 150, 150, 1], np.float32)      # per weapon (gauntlet: none)
ALWAYS = np.array([False, False, False, True, False, False, False, False, True])   # machine gun + gauntlet
LOADOUTS = {   # weapons owned at spawn, ammo
    # ammo = what one weapon pickup gives in the real game (measured, plugins/itemlab.py)
    "full": ((RL, RG, LG), {RL: 10, RG: 10, LG: 100, MG: 100}),
    "all": ((RL, RG, LG, SG, GL, PG, HMG), {RL: 10, RG: 10, LG: 100, MG: 100, SG: 10, GL: 10, PG: 50, HMG: 50}),
    "mg": ((), {MG: 100}),
}
# forward, strafe, vertical (none / jump / crouch), turn, pitch, fire, weapon (keep/...), walk
# Intention (2026-10-06, v8): an explicit choice of what to go for, read once a second (INTENT_EVERY frames, staggered
# by player) and held in between: nothing, the mega, the red armor, the rocket launcher, the railgun, the lightning
# gun. Changing it costs INTENT_SWITCH. Travel toward the chosen item pays (env.intent_seek per second of the way
# gained, while the item is up or comes up before he gets there), taking it pays env.item_reward. The choice is an
# input back to him, with the way to it, so "follow the arrow" is easy and "which arrow" is the decision.
# (Corrected 2026-12-05: the above is v8's design. What runs now: "once a second" is the lock rule only, for a seat with
# no keep column; with the trainer's held draw (--held 1, HELD_G; 2.1c on, 3.0a at HELD_G 1) the keep column makes every
# head tick (every HEAD_EVERY = 8 frames, five a second) a reading, and the target changes there when his scores plus the
# trip's held random numbers put another first (intend()). INTENT_SWITCH is unset 0.02 but 0 since 1.5a (3.0a: 0). The
# travel pay is intent_seek x item_reward x the item's INTENT_VALUE: 3.0a's command has --item-reward 0, so the way and
# the pickup pay nothing through it; items are paid by the point (ITEM_PT_LO / ITEM_PT_HI) and BIG_PICK_SEQ.)
INTENTS = ("none", "MH", "RA", "RL", "RG", "LG", "YA", "YA2", "EN",   # (v13: the yellow armors, up to two a map; the pros take them most of all)
           "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")                # (TARGETS: the map's holding places, see below)
# "EN" (FIGHT_TARGET; owner, 2026-10-11: "'fight' is a target"): the enemy. Until then every target was an item, so his
# legs could carry him only to an item, which mostly means away from a fight: with more than 125 health and armor he
# closed on an enemy in view at 60 to 80 units a second, a stroll. With the enemy as his intention his way leads to the
# route goal nearest (in seconds of way) to where he believes the enemy is, his legs take it as any other way, and the
# intention is reached when the enemy is in view. A believed place older than EN_KNOWN seconds is no target. Nothing is
# paid for the way there: it pays by what the fight brings. With the switch off the choice counts as "none".
# (Corrected 2026-12-05: EN_KNOWN is FIGHT_TARGET's limit only. Under HUNT (HUNT=1 in 3.0a's command) the
# hunt reads _bel_src("hunt"): the rule's believed place (v02_bel, believed for V02_KNOWN = 20 s) or, for a life on the
# brain, the brain's answer within BRAIN_KNOWN seconds (unset: V02_KNOWN). Either way the way leads to the route goal
# (an item's place or, with TARGETS, a holding place) nearest in seconds to that believed place, not to the place
# itself: _trip_goal.)
EN_INTENT = 8
FIGHT_TARGET = False
N_EN = 1                                                   # one more input (the last): his intention is the enemy
# TARGETS (stage B part 2, docs/design/V02_STAGE_B.md; owner, 2026-10-11: "Yes"): a target that is never "nothing". Measured
# that day: with no item due his intention is "nothing", his legs have nowhere to go, and he stands on his own feet at
# 270 units a second for 13 to 23% of his time, in odd places. "H1" to "H8" are the map's holding places: the eight
# places of sim/pro_holds/<map>.json (tools/pro_holds.py: where the pros hold longest and fare best), in the file's
# order; a map without the file, or with fewer places, has no such choice (it counts as "nothing"), and so does every
# place with the switch off. A place as his intention: his way leads to it (rows of the route field of their own, the
# walking map's ways; with jumps open in games, those too), his legs carry him there as to an item, the inputs "his
# way" show it as they show an item's. It is reached when he stands within HOLD_R units of it (and HOLD_Z in height):
# from then on he may choose anew at every reading, as after a pickup, but it stays his target for as long as he chooses
# it, and his legs do nothing while he stands there (he holds it on his own feet; they carry him back when he has left
# it). (Corrected 2026-12-05: "his legs carry him" is the old walker's wording. Since v0.3.5 (--no-switch 1) his own
# network always drives: his legs are a branch of his own network that reads the way (legs_prep, LEGS_IN) and feeds
# what it suggests into his own key choices (the trainer's --legs-feat, --legs-gate). Within HOLD_R of the place there
# is no way, so the branch is given nothing (_legs_who); outside it the way back is given again and he walks it or not
# by his own choice. With the trainer's held draw the hold below is not INTENT_HOLD's: see the note under INTENTS.)
# Before he has reached it the choice holds as an item's does (INTENT_HOLD), unless TARGETS_FREE=1: then a place
# can be left at any reading, as "nothing" can. TARGETS_FREE=2 (2026-10-12): a place is left at any reading for an
# ITEM and for nothing else (a place held for 8 s cost him the mega: a place opened at 5% of his readings was 22% of
# his time and 38% of the frags against the same network on Blood Run); so an item is chosen when he would have
# chosen it from "nothing", and a place is not dropped for "nothing" or another place at the next reading. Nothing is paid for it: no pay for the way, none for speed on it, no
# pay for being there, and leaving it costs nothing (INTENT_SWITCH is not charged). In an item run or a jump run the
# target is given, so a place is never one there. The item rule's lesson (intent_teach, the intention's teacher): where
# the rule names no item its label is -1 with the switch on, and the trainer leaves such a frame out, so that what he
# does with no item due is his own (it taught "nothing" there); the lesson is about which item among the items, so the
# trainer also takes the places out of its sum, as the enemy.
# A game server's plugin, which does not call step(): note_holds() every frame (the place reached).
HOLD_INTENT, HOLD_SLOTS = 9, 8                             # the first place among the intentions; how many
TARGETS = True
TARGETS_FREE = int(S.TARGETS_FREE)
#   WEAPON_FREE=1  (v0.5.0, a PLAY_VAR; owner 2026-10-26: "Make the loophole fix") a weapon he holds is no target. Weapons come
#                  back every 5 s and a chosen weapon, once taken, stayed his "done" target with his way and legs still pointing
#                  at its spawn; choosing it again began no new trip. So a weapon was a free "hold this spawn" order: v0.4.4 sat
#                  on the lightning gun's (head open) or the rail's (head shut), re-taking it every 5 s for full ammunition and
#                  keeping it from the enemy (RESULTS 2026-10-26). With the switch: (1) taking the weapon he chose ends the choice
#                  (a new reading at once, as after a spawn); (2) a reading of a weapon he owns with at least one pickup's worth of
#                  ammunition (ITEM_DEFS: rockets 10, rail 10, lightning 100) is read as "nothing" (the hands his own, no way to a
#                  spawn), as the enemy is without HUNT. Going for a weapon he lacks, or to refill one that is low, stays.
#                  Off: as before, bit for bit.
WEAPON_FREE = True
#   WEAPON_OWN=1   (1.4b, a PLAY_VAR; owner 2026-11-03: "He should be able to decide 'oh I need rocket ammo the most right now' and go
#                  get the ammo") with WEAPON_FREE: (2) is off, a weapon he holds may be chosen whatever its ammunition; (1) stays (taking
#                  the weapon he chose ends the choice). A held weapon's pickup pays nothing (BIG_PICK_SEQ: once a life, never one he held).
#                  env.wown_seat [players] (a check of two networks): each seat's own (1: may choose it); None: the one setting.
#                  Counted: stats["weapon_own"] (his readings; those of a held weapon turned into "nothing").
WEAPON_OWN = True
# v0.5.0's other loophole fixes (owner, 2026-10-26, the audit of v0.4.4's simulator; RESULTS 2026-10-26), each off by default:
#   SPEED_LOS=1        the speed pay (SPEED_PAY) only while the enemy is out of his LINE OF SIGHT: before, out of his view cone
#                      was enough, so facing away from the enemy kept it coming (a pay for not looking)
#   GONE_BELIEF=1      a choice held for INTENT_HOLD is let go early when its item is gone and not back in time ("gone"):
#                      judged by what he knows of the item (ITEM_BELIEF's bel_t), not the truth (a free probe of the item
#                      clocks out of his sight: a new reading taken early meant "it was taken")
#   TELEFRAG=1         a teleport that comes out on the other player kills him (the game's G_KillBox; the frag is the
#                      teleporter's, his damage the victim's whole stack): standing on an exit was safe in the simulator
#   JRUN_SPEED_BACK=1  a jump run's try that ends without the jump gives back its speed pay (SPEED_PAY_RUN) with the rest
#   SMALL_ZERO=1       the knowledge pay (KNOW_PAY) and the big weapons' pay by order (BIG_PICK_SEQ) zero-sum: what one
#                      player gets the other loses (both paid each other's pay before: a pay for peace)
SPEED_LOS = S.SPEED_LOS
GONE_BELIEF = True
JRUN_SPEED_BACK = S.JRUN_SPEED_BACK
SMALL_ZERO = S.SMALL_ZERO
HOLD_R, HOLD_Z = 96.0, 64.0
assert INTENTS[HOLD_INTENT] == "H1" and len(INTENTS) == HOLD_INTENT + HOLD_SLOTS
# WAYS (stage B part 3, docs/design/V02_STAGE_B.md; owner, 2026-10-11: "Yes"; his "main failure point is that their routes are
# predictable"): several ways to a target. Until now there was one way to each target, the shortest, and his legs took it
# every time. With the switch on every target (an item; with TARGETS a holding place) has up to two more sets of ways
# beside the shortest, "the shortest way that follows the pros' second and third ways where they exist" (sim/ways.py
# says how they are made from sim/pro_ways/<map>.json: a way of the pros that the walking map can follow from its
# origin and that is not the shortest; where there is none, or it would cost more than WAY_CAP (1.5) times the shortest
# from where he stands, the set's way is the shortest; every set arrives from everywhere). Only ways that his legs were
# measured to make are taken (sim/pro_ways_legs/<map>.json, written by tools/ways_check.py with the movement network
# that is his legs: make it again when that network or the walking map changes); a map without the file has no second
# or third ways. WAY_UNTESTED=1 takes the ways that were never measured too (the tool's own passes, and checks).
#   The choice: one more output, the last (WAY_HEAD; N_WAYS choices: the shortest, the second, the third), read on the
# frames the intention is read and only on them (intend(): its tick, and INTENT_HOLD holds both), and held between.
# So the way is chosen with the target; at a later reading he may keep the target and change the way, which is no
# change of intention: nothing is charged (INTENT_SWITCH), nothing given back, the trip and its seconds go on (and
# INTENT_HOLD, which counts from the target's choice, does not start again). In an item run or a jump run the way is
# the shortest. A scripted player's way is the shortest.
#   What follows the way: the inputs "his way" (seconds to go, the next step: _intent), his legs (the movement
# network is shown that set's steps and seconds: copies of its own field made the same way, _move_ways), the trip's pay
# and what is counted on it (speed on his way; "the item comes back in time"). The item rule, the ways to the items
# as inputs (N_ROUTE), the way to a holding place as an input (N_B2) and which of two items of a kind is "nearest"
# stay the shortest set's.
#   The pay: nothing is paid for a way as such; a trip pays what it paid, at most its item, whichever way. The trip's
# count is "the least seconds to go so far" on the set he is on, as a share of that set's whole way at the moment the
# target was chosen (way_phi0, kept for all three). Where he changes the way alone, the share already paid goes over
# to the new set's scale (best = best x new whole way / old whole way), and where the new set has him further along
# than that share, the difference is forfeited, not paid (best = the least of that and the seconds to go now). So
# what a trip has paid is a running best over everything he has been through on the way he was on at the time: going
# back and forth between two places while flipping the way pays nothing after the first time (2026-10-08's rule: pay
# for progress on a running best), and a player who flips earns at most what the best of the three ways would have
# paid him over the same path.
#   WAY_MEASURE (on with WAYS; may be set alone, to measure a network without ways): his trips between two places
# (from his pickup of one route item to his next pickup of another in the same life, WT_MIN_S to WT_MAX_S seconds, in
# games) are kept as 16 points along the path (env.way_trips: this step's, [from, to, 48 numbers]) for the trainer's
# measure "of his trips between the same two places, the share on the commonest way" (the pros 43%, v0.1 57%).
# Changes nothing he does.
#   The last N_B3 inputs (zeros with the switch off): his way now (N_WAYS flags), how much longer the second and the
# third way to his target are than the shortest from where he stands (seconds / B3_LONGER, capped at 1), and whether each
# differs from the shortest from here (more than a quarter of its seconds farther than 128 units from the shortest way).
#   A game server's plugin: intend(choice, who, way) with the network's thirteenth output; nothing else (step() is not
# needed for the inputs: _intent() and _b3() read the sets directly).
WAYS = False
WAY_HEAD, N_WAYS = 12, 3
N_B3, B3_LONGER = N_WAYS + 2 * (N_WAYS - 1), 5.0
WT_EVERY, WT_MAX, WT_MIN_S, WT_MAX_S = 4, 202, 1.0, 20.0   # a trip's path: a point every WT_EVERY frames, at most WT_MAX; the trips that count
INTENT_EVERY = 40
INTENT_SWITCH = S.INTENT_SWITCH     # (1.4b, owner 2026-11-03: the switch cost "can just go") a change of target's cost; unset: 0.02
BLIND_FIRE_W = S.BLIND_FIRE_W        # (1.4c, owner 2026-11-04: "make sure its out in 1.4c") a factor on BLIND_FIRE_COST; unset: 1
# (1.7, owner 2026-11-04 night and 11-05: "chase an enemy, decide to cut the enemy off X seconds into the future, decide to hold
# an angle for a rail shot, decide to spam a corridor or chokepoint ... and that decision happens every 0.2s"; "break off needs to be
# part of it too"; "it's all 1.7"; docs/runs/1.7/README.md, BUILD.md) COMBAT=1 (a PLAY_VAR): the strategy head's combat order. At
# each keep reading (the frame after the head's tick) order_feat() gives every seat's candidates of every kind with their numbers:
# the 17 targets (CMB_T rows: their numbers for the head's scores added to the target's), the order's new kinds (CMB_NEW rows: cut
# him off where the brain puts him 1, 2, 4 s ahead; spam: of the map's spam points, sim/order_maps/<map>.npz, the CMB_SLOT nearest
# the brain's places ahead; break off: of the map's ways out and the health and armor items, the CMB_SLOT the brain's places do not
# see that favour him most), and the three ways to his target (CMB_W rows: the head's scores added to the way's). The keep column
# (above) carries the order: + 8 kind (CMB_KINDS: 0 the target as chosen, 1 cut off, 2 spam, 3 break off) + 32 candidate + 256 q
# (asked: the head's share, cmb_g). At a reading that counts an order of a new kind takes the place of the drawn target: his target
# is "the enemy" (EN_INTENT) and the hunt's way leads to the order's point (the hunt's reader of _bel_src), his legs look at its look
# point. Cut off and its point follow the brain's place as it moves; spam's place to fire from and its point, break off's way out,
# are kept from the reading. Arrived (keepable): cut off within CMB_ARRIVE_R or the enemy in view; spam at its place to fire from
# or its point in sight within CMB_SPAM_RANGE; break off at a place out of the brain's places' sight. Ended (forced): break off at
# its item; any order without its point (given up). The drawn target is not applied under an order (cmb_over: the trainer does not
# learn it there); the order is learnt where it was asked (cmb_live). stats["cmb"]: readings asked; by kind chosen, frames, arrivals, damage dealt.
# With no order asked nothing changes (COMBAT on or off: the simulator to the bit).
COMBAT = False
CMB_KINDS = ("target", "cut", "spam", "out")
CMB_SLOT = 8                                                       # candidates of spam and of break off
CMB_SLOTS = (0, 3, CMB_SLOT, CMB_SLOT)                             # each kind's candidates (cut off: the three horizons)
CMB_C0 = (0, 0, 3, 3 + CMB_SLOT)                                   # each kind's first among the CMB_NEW
CMB_NEW = sum(CMB_SLOTS)
CMB_T, CMB_W = 17, 3                                               # the targets' rows (INTENTS), the ways' rows
CMB_ROWS = CMB_T + CMB_NEW + CMB_W
CMB_FEAT = ("k_none", "k_item", "k_enemy", "k_hold", "k_cut", "k_spam", "k_out", "k_way", "valid", "t_me", "t_en", "height", "range",
            "fwd", "left", "up", "sees_1", "sees_2", "sees_4", "seen_me", "door", "corridor", "width", "tele_out", "tele_in",
            "item_up", "item_back", "pro_rl", "pro_gl", "pro_pg", "pro_hold", "pass_1", "pass_2", "pass_4")
CMB_F = len(CMB_FEAT)
CMB_PASS0 = CMB_FEAT.index("pass_1")                               # (the brain's odds: written in by the trainer, sim/passodds.py)
CMB_CTX = ("contact", "seen_ago", "health", "armor", "en_health", "en_armor", "ahead_ok", "belief_ok", "ahead_range", "ahead_height",
           "w_rl", "w_lg", "w_rg", "w_other")
CMB_ARRIVE_R, CMB_SPAM_R, CMB_SPAM_RANGE, CMB_OUT_R, CMB_PATH = 300.0, 200.0, 1500.0, 80.0, 30
# (1.7b, OUT_LIVE=s; docs/runs/1.7/1.7b/CARD.md part 2; 0 or unset: 1.7a's rule) break off is reached by living through it: arrived
# (keepable, as cut off and spam) when for s seconds he has not seen the enemy and no damage has gone either way between them (out_qt,
# kept every frame by step() and by the plugin), wherever he is; a way out that is an item still ends it when he gets there (taken).
# From his own senses only (he cannot know whether the enemy sees him), so the arrival is fair as one of the keep choice's numbers.
OUT_LIVE = S.OUT_LIVE
# (2.2b, docs/runs/2.2/2.2b/CARD.md "The fight network"; the owner, 11-17) FIGHT=1 (a PLAY_VAR): the four fight options, each a place on the
# map he heads for as he heads for an item, carried out by his own network (his way inputs, the legs' branch's suggestion, the look point),
# nothing that moves him but his network. They ride on 1.7's order's points (the hunt's way to cmb_rt, the legs' look at cmb_lk) with the
# target "the enemy" (EN_INTENT):
#   0 at him     the hunt as it is: the place he believes the enemy at (no order's point)
#   1 cut off    one of FG_NC candidate places (the 8 holding places and the FG_CHOKE chokepoints of the order maps nearest the brain's places
#                ahead), the one the trainer picks by the tracker's pass odds at 2 and 4 s among those he reaches before the enemy; he goes
#                there and looks at it. Kept from the reading. Arrived within CMB_ARRIVE_R of it or the enemy in view
#   2 an angle   for that same place, the standing point of the walking map that sees it (the order maps' sight table), that he reaches before
#                the enemy, FG_ANG_LO to FG_ANG_HI units from it, the quickest for him; he stands there and looks at the place. Kept.
#                Arrived within HOLD_R (HOLD_Z up or down) of the standing point, or the enemy in view
#   3 back off   1.7b's break off (the best way out the brain's places ahead do not see; an item up or due there), looking at the brain's
#                place 1 s ahead; arrived by OUT_LIVE seconds quiet (1.7b), ended at an item taken
# The trainer asks in the keep column (env.step's last; with the held draw's d + 2c + 4r): + FG_ASK + FG_KIND x kind + FG_CAND x candidate.
# fight_feat() (at a tick's frame) gives the candidates' numbers (order_feat's columns) and validity, and keeps the places for the readings.
# Without the asked bit nothing changes; with FIGHT off nothing of it runs (the simulator to the bit, fixed-seed replays: docs/runs/2.2/2.2b).
FIGHT = True
FG_ASK, FG_KIND, FG_CAND = 2048, 4096, 65536
FG_CHOKE = 8
FG_NC = 8 + FG_CHOKE                                       # (cut off's candidates: the holding places, then the chokepoints)
FG_ANG_LO, FG_ANG_HI = 150.0, 1500.0
FG_PASS_XY, FG_PASS_Z = 192.0, 128.0                       # (the enemy passed the place: within this across and up or down; the pass odds' rule)
FG_IN_G = S.FG_IN_G         # (2.2b) a factor on the hands' new inputs (N_FG); 1 by default (the attention gate opens them)
# (2.2b, change 13; the owner, 11-17) NEAR_MISS=1: a rocket, grenade or plasma ball that deals the enemy no damage but bursts near him pays
# its shooter NEAR_PAY points of damage's pay (env.dmg_reward a point) times f, f = 1 at the splash's edge (the splash radius, its distance as
# the splash reads it; nearer but behind a wall counts 1) falling straight to 0 at NEAR_OUT units; the enemy is charged the same (zero-sum).
# At most one full near miss a second a shooter (a budget refilled at 1 a second, at most 1). Never in "dealt" or his feedback inputs; no
# firing cost anywhere. Live NEAR_PAY (0 .. 10) and NEAR_OUT (above the largest splash radius .. 600). The pay term "near_miss" (PAY_SPLIT).
NEAR_MISS = S.NEAR_MISS
NEAR_PAY = S.NEAR_PAY
NEAR_OUT = S.NEAR_OUT
assert 0.0 <= NEAR_PAY <= 10.0 and max(P_RADIUS.values()) < NEAR_OUT <= 600.0, "NEAR_PAY within 0 .. 10, NEAR_OUT above the largest splash radius, at most 600"
# (2.2c, docs/runs/2.2/2.2c/CARD.md change 1; the owner, 11-18: "He doesn't pressure the items at all ... Do literally anything but let the
# opponent just pick it up") CONTEST=1: THE CONTEST PAY. A contested item: the mega, a red or yellow armor, the rocket launcher, the railgun,
# the lightning gun (the map's route goals of those kinds). Its "pay" for this pay: ITEM_FLAT's value (MH, RA, YA; a second yellow is YA) or
# CONTEST_WPN (0.10) for a weapon, never more than what the item pays (or would pay) the player it moves from (the by-the-point table and the
# weapons' order pay what the stack and weapons let them: a mega at 190 health pays little, so little can be moved off it).
#   At an enemy's pickup the simulator looks back CB_BACK (4) seconds and grades the other player's pressure on it, 0 .. 1:
#     rung 1  in the last CB_R1 (1) second, his best of: a clear line to the item (or the enemy in his view), his crosshair within 60 degrees
#             of it (graded 1 dead on, 0 at 60, as the pre-aim pay), with a weapon in hand that does damage at that range by the game's own
#             numbers (CB_REACH: the lightning gun 768, the shotgun 1500, the gauntlet never; projectiles always) -> x 0.25
#     rung 2  each of his rockets, grenades or plasma balls that burst in the window and dealt the enemy nothing: 0.25 x f x (its splash /
#             a rocket's, at most 1), f the near-miss rule's grade (1 inside the splash radius, straight to 0 at NEAR_OUT) of the burst against
#             the item's place or the enemy (at the burst), the larger; summed, at most 0.5
#     rung 3  the damage he dealt the enemy in the window, 100 points = 0.5, at most 0.5 (the damage is paid as damage as always)
#     total at most 1, less the damage he took from the enemy in the window (100 points = 0.5), never below 0.
#   The transfer from the picker to him: pay x (CONTEST_W x p - CEDE_W x (1 - p)): at no pressure he pays the picker CEDE_W of it (always: a
#   free pickup costs him), at full pressure he is paid CONTEST_W of it. THE STEAL: when the enemy was headed for the item (his target) with
#   under CB_STEAL_WAY (4) seconds of way while he pressured it (a rung 2 or 3 event in the window), and HE picks it up within CB_STEAL_T (10)
#   seconds of that: CONTEST_W of the item's flat pay from the enemy to him, on top of the item's own pay. BY THE SECOND (the mega and the
#   armors only): while the item is up and the enemy is nearer to it than he (seconds of way) and under CB_SEC_WAY (6) seconds from it, each
#   second CONTEST_W / 5 of its pay (that enemy's) x the pressure moves from the enemy to him; the pressure: 2 x rung 2 now (his shells, full
#   weight) + 0.25 x his crosshair on the item now with a weapon that reaches (a quarter weight), at most 1. ONE CAP A SPAWN: at most CB_CAP
#   (0.8) of the item's flat pay moves to the others in all (the by-the-second pay, the pickup's, the steal), and the picker is never charged
#   more than CB_CAP of what his pickup paid him (he keeps at least 20%). Zero-sum; whole games and normal rounds only (no runs, no rooms).
#   The pay terms "contest" (the pickup's, the free pickup's, the steal) and "contest_sec" (by the second), with the switch only. Counters
#   stats["contest"] (CB_COLS). Live CONTEST_W (0 .. 1) and CEDE_W (0 .. 0.5). Off: the simulator as before, to the bit.
# RAIL_CHAIN=1 (change 1b; the owner, 11-18: "Pay him to pickup and own the rail. Pay him to have it out when the enemy is suspected far away
# and in possible sightlines"): RAIL_PICK_PAY (0.15, live) when he takes a railgun while he holds none, once a life, zero-sum as every item's
# pay (the term "rail_pick"); RAIL_LINE_PAY (0.10, live) at the pre-aim pay's own event (a fresh sighting) from beyond RAIL_LINE_D (768)
# units: RAIL_LINE_PAY x (his pre-aim grade with the railgun in his hand, else 0, less the enemy's the same), zero-sum (the term "rail_line";
# PREAIM_PAY beside it unchanged). The far-rail pay is RAIL_FAR_PAY's (its own switch, live).
CONTEST = S.CONTEST
CONTEST_W = S.CONTEST_W
CEDE_W = S.CEDE_W
CONTEST_WPN = 0.10
CB_BACK, CB_R1, CB_STEAL_WAY, CB_STEAL_T, CB_SEC_WAY, CB_CAP, CB_LOG = 4.0, 1.0, 4.0, 10.0, 6.0, 0.8, 8.0
CB_LABS = ("MH", "RA", "YA", "YA2", "RL", "RG", "LG")
CB_BIG = ("MH", "RA", "YA", "YA2")
CB_K = 256                                                  # (each seat's ring of bursts: plasma at 20 a second for 8 s fits)
CB_NEAR = 300.0                                             # (the readouts' "near an item": a burst within this of its place)
CB_COLS = ("enemy big pickups (his counted seats' enemy)", "of them under pressure (p > 0)", "pressure summed", "rung 1 summed", "rung 2 summed",
           "rung 3 summed", "taken off summed", "free pickups (p = 0)", "his distance from the item at a free pickup, summed",
           "enemy weapon pickups (rl, rg, lg)", "of them under pressure", "steals", "the pickup pay to him", "the pickup pay from him",
           "the by-the-second pay to him", "the by-the-second pay from him", "frames he was paid by the second", "the cap reached",
           "bursts near an item that nobody then took within 8 s", "bursts near an item 4 to 8 s before the enemy took it (no pay)",
           "his own big pickups", "his free-pickup distance under 1000", "1000 to 2000", "over 2000")
CB_BCOLS = ("rl", "gl", "pg")                               # (stats["contest_burst"] [3 weapons, 2: in view / out of view, 3: near an item up,
#                                                             about to come up (4 s), just taken (4 s)]: his bursts within CB_NEAR of an item)
RAIL_CHAIN = S.RAIL_CHAIN
RAIL_PICK_PAY = S.RAIL_PICK_PAY
RAIL_LINE_PAY = S.RAIL_LINE_PAY
RAIL_LINE_D = 768.0
assert 0.0 <= CONTEST_W <= 1.0 and 0.0 <= CEDE_W <= 0.5, "CONTEST_W within 0 .. 1, CEDE_W within 0 .. 0.5"
assert 0.0 <= RAIL_PICK_PAY <= 1.0 and 0.0 <= RAIL_LINE_PAY <= 1.0, "RAIL_PICK_PAY and RAIL_LINE_PAY within 0 .. 1"
# (2.2d, docs/runs/2.2/2.2d/CARD.md "What is added": logging only; none of it reaches his play or his pay)
# CONTEST_LOG=1 (with CONTEST=1): THE CONTEST PAY'S COUNTERS ONLY. Every transfer of the contest pay is exactly 0.0 (at the pickup, the free
#   pickup's charge, the steal, by the second): nothing is added to the frame's pay, to r_long or to the terms "contest" and "contest_sec"
#   (they stay 0.0), whatever CONTEST_W and CEDE_W are. The counters (stats["contest"], stats["contest_burst"]) count as with the pay: the
#   steals (C[11]: he took the item within 10 s of a mark) and the frames by the second (C[16]: the enemy nearer, his pressure above 0) are
#   counted on the event itself, not on a pay above 0; the pay columns (C[12] to C[15]) and "the cap reached" (C[17]) stay 0.
# RAIL_WOULD=1: stats["rail_would"] [4 distance bands (< 500, 500 to 768, 768 to 1200, > 1200), 2 (he did not / did own the rail at the
#   window's start), 3 (windows, a rail's possible damage, the damage he dealt)]: from a frame the enemy is in his sight (self.visible, his
#   sight as he chose the frame's action), a window of RW_SECS (1.5 s, the rail's reload) for his seat, windows not overlapping: one possible
#   rail hit of W_DMG[RG] (80) if at any frame of it his crosshair (his view now, from his eye) crosses the enemy's body with a clear line to
#   it (the rail's own test: the world traced along it to 8192 units, then the player's box), against the damage he dealt the enemy in it
#   (every weapon, the points booked). The band by the two players' places at the window's start. Policy seats, not runs (as the rail's
#   counters). A measurement only: it assumes he would aim the same with the rail in hand.
# FREE_SEE=1 (with CONTEST=1): stats["free_see"] [6: with a clear line (count, his distance summed), without (count, distance summed), he was
#   dead or out of play (count), 0]: at each of the enemy's big pickups (mega, armors) with no pressure of his (p = 0, the contest counters'
#   "free pickups"), a point trace from his eye to the item's place + 16 units up, at the pickup.
CONTEST_LOG = S.CONTEST_LOG
RAIL_WOULD = S.RAIL_WOULD
FREE_SEE = S.FREE_SEE
RW_SECS = 1.5
RW_BANDS = (500.0, 768.0, 1200.0)
assert not (CONTEST_LOG or FREE_SEE) or CONTEST, "CONTEST_LOG and FREE_SEE count the contest pay's events: they need CONTEST=1"
# (2.2c, change 1's "what he needs to see"; CLAUDE.md "Inputs") AHEAD_IN=1: the last N_AH inputs (group "b22c ahead", the hands' only, read
# by their encoder): where the brain expects the enemy in 1, 2 and 4 s (its readout ahead, sim/ahead.py "fut", kept in map coordinates at
# the brain's tick and sent with its answer: brain_in's "fut"), each from his eye now: forward, left, up (thousands of units, in his facing's
# yaw) and its distance (thousands); and that there is such an answer. From his own networks only. Zeros with it off or without an answer.
AHEAD_IN = True
# (2.2b; the owner's correction, 11-17) JUDGE_PAY=1 with WIN_JUDGE and JUDGE_ITEMS: the PAID win part (WIN_ADD x the blend's win part, the
# hands' and every learner's) is the judge WITH the items (wh_raw), not the item-blind judge (wb_raw). Off: as before, to the bit
JUDGE_PAY = S.JUDGE_PAY
# (2.2b, change 7) FIGHT_START_P: a share of all rounds that start just after a frag: a pro start's moment for one seat (its stack, weapons,
# place, the score with his frag added), the other fresh at a spawn point by the measured rule (_spawn: the far half from the enemy).
# Taken out of the pro starts' machinery (PRO_START_P's moments); its own counters stats["fight_start"]
FIGHT_START_P = S.FIGHT_START_P
# (12:50) A choice holds for INTENT_HOLD seconds unless the item was taken or he died ("none" can be left at any read);
# the way to the chosen item is worth its pickup (INTENT_VALUE x env.item_reward), paid in parts as the way is gained,
# so a whole trip never pays more than the item itself.
# Pay for keeping a stack (owner, 2026-10-07: "good players maintain stack; bad players spawn and immediately start
# fighting"). Paid every second of a normal game while alive, in frags a minute at full value: STACK_PAY for health
# above 100 and armor (each counted to 100, half each), STACK_WPN for the big weapons in hand (rockets, lightning, rail:
# a third each). Costs: STACK_BARE while he holds none of the three, growing with the time he has gone without (nothing
# at the spawn, the full rate after STACK_BARE_RAMP seconds, on up to STACK_BARE_MAX times it); STACK_LOW while health
# and armor together are under STACK_LOW_AT (one rail shot kills), in proportion to how far under. All zero by default.
STACK_PAY = S.STACK_PAY
STACK_WPN = S.STACK_WPN
STACK_BARE = S.STACK_BARE
STACK_LOW = S.STACK_LOW
STACK_BARE_RAMP, STACK_LOW_AT = 5.0, 70.0
STACK_BARE_MAX = S.STACK_BARE_MAX   # (v0.3.1's pay, the owner 2026-10-15: 1 = a steady bleed, capped)
# v0.3.1's pay (the owner, 2026-10-15 evening, after his play test: "a bot that doesn't want to fight"), all off by default:
# BIG_PICK  > 0: a weapon picked up pays this once a life for each of the rocket launcher, lightning gun and railgun, and
#           nothing for the other weapons (off: any weapon he did not have counts as 25 points of item pay)
# SELF_DEBT = 1: health and armor he took off himself (his own splash, falls, lava and slime) are not paid again when a
#           pickup refills them ("never paid after self-damage")
# BIG_ONCE  = 1 (with BIG_PICK): BIG_PICK once a life for the first of the three only, not for each
# STACK_DIFF > 0: frags a minute for his stack against the enemy's (health and armor, a dead player's 0): STACK_DIFF x
#           (his - the enemy's) / 200, clamped to +-1, paid to him and taken from the enemy (zero-sum); duels only
# ITEM_FLAT = "MH:0.12,RA:0.12,YA:0.06": a flat pay a pickup of these items (whatever it adds), the same taken from the
#           enemy (zero-sum); every other item pays nothing under it (run with --item-reward 0 for the points' pay)
BIG_PICK = S.BIG_PICK
BIG_ONCE = S.BIG_ONCE
# BIG_PICK_SEQ = "0.10,0.06,0.05" (v0.3.8, the owner 2026-10-19; live): in place of BIG_PICK and BIG_ONCE, the big three paid
#           a life by the order he gets them: the first of the rocket launcher, lightning gun and railgun the first number,
#           the second the second, the third the third (missing numbers: nothing). A weapon he held already or got earlier
#           in the life pays nothing (BIG_PICK's rules, held weapons too: a rail start's railgun is one of his). Paid to
#           him only, nothing taken from the enemy (as BIG_PICK). Counters: stats["big_seq"] (pickups by order, pay by order).
#           (Corrected 2026-12-05: with SMALL_ZERO=1 (v0.5.0 on, 3.0a included) the enemy IS charged the same amount: the pay
#           is zero-sum, see SMALL_ZERO and the pickup code. "Nothing taken from the enemy" holds only with SMALL_ZERO off.)
BIG_PICK_SEQ = tuple(float(x_) for x_ in (S.BIG_PICK_SEQ).split(",") if x_.strip())
ITEM_FLAT = {k_: float(v_) for k_, v_ in (x_.split(":") for x_ in (S.ITEM_FLAT).split(",") if ":" in x_)}
# The walking teacher inside normal games (the fallback of 2026-10-07, off by default): while he holds none of the big
# weapons or is under STACK_LOW_AT, and no enemy is in view, the keys that walk to what the item rule names (intent_rule)
# are the labels of the trainer's teacher loss (--teach, fading), as in the item runs of v10.
STACK_TEACH = S.STACK_TEACH
# Playing styles (owner, 2026-10-08: "some people do genuinely have a preference for weapons"): every life he is in one of
# four states, given to him as four inputs: general, or a preferred weapon (rockets, rail, lightning). With a preferred
# weapon he is pushed to fetch it first (the item rule names it), to hold it whenever he has it (the weapon teacher names
# it at every distance), to hurt with it (damage with it pays STYLE_DMG more) and to fight at its distance (STYLE_BAND
# frags a minute while the enemy is in view inside the band with it in hand). STYLE_P = the share of lives with a
# preferred weapon, split evenly; 0 = always general. Who chooses the state is a later step: here it is drawn.
STYLES = ("general", "rockets", "rail", "lightning")
STYLE_W = np.array([-1, RL, RG, LG], np.int64)
STYLE_LO = np.array([0.0, 60.0, 500.0, 150.0], np.float32)
STYLE_HI = np.array([0.0, 300.0, 1e9, 700.0], np.float32)
STYLE_P = S.STYLE_P
# STYLE_MIX (2026-10-12, the owner's decision 1 of docs/runs/PROPOSAL_v0.2.1.md; a PLAY_VAR, because the game servers draw
# a life's style too): the draw of his lives, e.g. "rockets:0.40,lightning:0.15,rail:0.10" = the share of ALL lives for
# each style named, the rest general (a style not named: no such lives; "general" may be named and must then be the
# rest). It replaces STYLE_P's even split. How the two combine: STYLE_P above 0 is still what turns styles on in this
# simulator (the draw in _fresh, the extra pay, the counters, the teachers' labels) and its size no longer sets any
# share; with STYLE_P at 0 nothing is drawn here whatever the mix says. Unset: today's draw.
# The main random stream moves exactly as it does without the mix (one number a life, and the even split's second
# number whenever the first is under STYLE_P: drawn and not used), so a fixed run with the mix set stays in step with
# the same run without it and differs only by what a style changes. A rail life on a map without a railgun is a
# general life, as ever. The plugins draw for themselves (they never call _fresh): style_draw() is theirs to call.


def style_mix(text):
    """ "rockets:0.40,lightning:0.15,rail:0.10" -> the running sums of the shares of STYLES[1:], in that order (None: no mix)"""
    if not (text or "").strip():
        return None
    sh = {}
    for part in text.split(","):
        k_, v_ = part.split(":")
        k_ = k_.strip()
        assert k_ in STYLES and k_ not in sh, "STYLE_MIX: '{}' is not one of {} or is named twice".format(k_, STYLES)
        sh[k_] = float(v_)
        assert sh[k_] >= 0.0, "STYLE_MIX: a share below nothing"
    tot = sum(v_ for k_, v_ in sh.items() if k_ != STYLES[0])
    assert tot <= 1.0 + 1e-9, "STYLE_MIX: the styles' shares add up to {:g}, more than all lives".format(tot)
    assert STYLES[0] not in sh or abs(sh[STYLES[0]] - (1.0 - tot)) < 1e-6, "STYLE_MIX: 'general' is the rest ({:g}), not {:g}".format(1.0 - tot, sh[STYLES[0]])
    return np.cumsum([sh.get(k_, 0.0) for k_ in STYLES[1:]])


STYLE_CUM = style_mix(S.STYLE_MIX)




# Seeds from the pro demos (owner, 2026-10-08; docs/PLAN.md "seeding his behavior from the pro demos"), off by default:
#   PRO_WEAPON=1    the weapon teacher names the pros' first choice for the distance among the big weapons he owns
#                   (sim/pro_seed.json, written from docs/pro_tables.json: per map, else all maps together); holding one
#                   within PRO_WEAPON_TIE of the first choice is left alone. Replaces the hand-set distances (W_RULE_*).
#   SPAWN_TEACH=1   the keys-only walking teacher (STACK_TEACH) also with an enemy in view while he holds no big weapon:
#                   the pros have one 2.7 s after a spawn and fight half as much without (the view stays his own).
PRO_WEAPON = S.PRO_WEAPON
PRO_WEAPON_TIE = 0.10
SPAWN_TEACH = S.SPAWN_TEACH
# The pros' weapon in hand with nobody in view, as a small standing pull (2026-10-12; change 7 of
# docs/runs/PROPOSAL_v0.2.1.md, the owner's decision 3). The pros put the humming weapons away when the enemy is out of
# sight (rail or lightning in hand 28% of their travelling time when he was seen under 5 s ago, 9% when over 15 s ago) and
# hold a spot on rockets (82%); he had rail or lightning in hand 61% and 73%, rockets 15% (docs/pro_yardsticks2.json,
# docs/bobby_yardsticks_v02m04272.json: weapon_in_hand). The table: sim/pro_hand.json (tools/pro_hand.py), per map, by
# state (travelling, holding) and by how long ago the enemy was in view, every weapon's share of the pros' time.
#   HAND_TEACH=1  step() gives info["hand_lab"]: per player a target over the choices of his weapon output (float32
#                 [players, 1 + weapons]; zeros = no label) for his NEXT reading of it, for the trainer's --hand-teach
#                 (cross-entropy on the frames his hand reads the weapon key). A training switch: not a PLAY_VAR, nothing
#                 of it is in the inputs or on a server.
#       A label is there when: the seat is a network's (not a scripted player's), he is alive, the round is a game (a normal
#       round on a duel map: no item run, no jump run, no one-weapon round, no aim round, not the test map), no enemy has
#       been in his view for HAND_OUT_F frames (1 s) or more, he has seen one in this round (until then the pros' row is
#       the opening of a game, when they own little: the lesson is silent), and he owns with ammunition at least two of
#       the weapons his row names.
#       In view: the enemy inside his sight cone under 4000 units with a clear line (self.visible; in a group any other
#       member), as tools/pro_yardsticks.py's see(): the fact, not what he has noticed. NOT seen_t, which a sound resets.
#       The row: his map's (sim/pro_hand.json: the ten maps' together where the map has too little of its own), by
#         state  holding: as the pros' tool counts a hold as nearly as a simulator can: he has stayed within HAND_HOLD_R
#                (150) units of where the stretch began for HAND_HOLD_F frames (2 s) or more, alive, nobody in view, rockets,
#                lightning or rail in hand all the while. (The tool marks a hold from its first frame, by hindsight; a label
#                cannot: here it begins when the two seconds are up. The pros' holds last 2.6 s at the median, so a hold's
#                row is on few frames. Little is lost: among the three big weapons the two rows are nearly the same, rockets
#                64 / 83 / 88% of them travelling and 71 / 86 / 92% holding by band; a hold's row only names no small weapon.)
#                Every other labelled frame takes the travelling row, also under 200 units a second (the tool counts
#                travelling at 200 or more: the counters below keep that apart).
#         band   frames since an enemy was last in view: under 5 s, 5 to 15 s, over 15 s. Not reset by his death (the
#                tool's is not); a new round begins with nobody seen.
#       The target: the row's shares of the weapons he owns with ammunition, made to sum to 1 (a weapon he lacks is
#       never named), in the weapon output's own choices as _weapon_teach writes a wanted weapon: choice w + 1 for
#       weapon w, and the share of the weapon already in his hand on choice 0, "keep".
#       HAND_TEACH_REDRAW (seconds, default 4; 0 = at every reading): the shares are of the pros' TIME. Given as the
#       target of every reading (ten a second) they would have him draw his weapon afresh ten times a second: from
#       rockets to something else at half of all readings while travelling. So the target is "keep" with chance 1 - L and
#       a fresh draw from the shares with chance L = (KEY_EVERY frames) / (HAND_TEACH_REDRAW seconds): followed to the
#       letter that is still the pros' shares of his time, with a change of weapon every few seconds and not every tenth.
#       How often: with the enemy out of view the pros' weapon is another within a second 19.7% of the time, within two
#       33.9% (docs/pro_yardsticks2.json, sounds -> baseline): a change every 4.7 s. He: 4.0% and 8.0%, a change every
#       24 s. The target followed to the letter changes about every 2 x REDRAW seconds (a fresh draw is the same weapon
#       about half the time): every 8 s at the default, the pros' own rate at about 2.5.
#   HAND_TEACH_GENERAL=1  the label in general lives only (STYLES: not in a rockets, rail or lightning life). Unset, a
#                 styled life is labelled as a general one: a lightning life is then pulled to rockets while nobody is in
#                 view and has to change when the fight begins.
# Always on, whatever the switches (stats; the seats count_even counts, alive, in a game):
#   qhand      [state, band, weapon] frames with nobody in view for 1 s or more, by the weapon in his hand. States as the
#              pros' tool: 0 travelling (200 units a second or more, not in a hold), 1 holding, 2 neither; a hold from its
#              first frame, as the tool has it: a frame is counted HAND_HOLD_F frames after it was played, when it is known
#              whether its stretch became a hold (a simulator's last two seconds are never counted). Bands: under 5 s, 5 to
#              15 s, over 15 s, nobody seen yet in this round.
#   qhand_meet [weapon] the weapon in his hand on the frame an enemy comes into view after 1 s or more out of it
#   qhand_sw   changes of the weapon in his hand on the frames of qhand (his key, a pickup's, the game's on an empty
#              weapon; not a death's), and those frames
#   qhand_on   [row, band, weapon] his hand on the frames the lesson would label (all conditions but the switches)
#   qhand_pro  [row, band, weapon] ... and the sum of the pros' shares for what he owned there: beside qhand_on, how far
#              his hand is from the lesson's
HAND_TEACH = False
HAND_TEACH_GENERAL = False
HAND_TEACH_REDRAW = S.HAND_TEACH_REDRAW
HAND_LAM = min(1.0, KEY_EVERY * DT / HAND_TEACH_REDRAW)     # a reading's chance of a fresh draw
HAND_OUT_F, HAND_BAND_F = 40, (200, 600)               # frames: 1 s out of view; the bands' edges, 5 s and 15 s
HAND_HOLD_R, HAND_HOLD_F, HAND_TRAVEL = 150.0, 80, 200.0   # a hold: within this far for this many frames; travelling: this fast
#   PRO_ITEMS=1     the item rule (the intention head's teacher, and the walking teacher's target) in the pros' order:
#                   with no big weapon the nearest one that is there, rockets when it is within PRO_RL_EDGE seconds of
#                   the nearest (half of their first weapons are rockets); armed, the nearest of yellow armor, red armor
#                   and mega that is there and that he can still use; else the nearest big weapon he lacks.
PRO_ITEMS = S.PRO_ITEMS
# ITEM_BELIEF=1 (audit of 2026-10-08): what he is told about the item he has chosen ("is up", "comes back in") and what the
# item rule goes by is what he can know, not the true state: for every thing he can go for, the seconds since he knows it
# was taken (he took it, or it was taken within earshot, HEAR_EVT; or he saw its place empty, then counted as taken
# half its time ago); seeing it there clears that. Not known = thought to be there. The owner plays without item timers.
ITEM_BELIEF = True
# RG_FAR_PRICE (v0.3.8, the owner 2026-10-19: "0.010"; live; with SHOT_COST): a railgun shot fired while the nearest living
#              enemy is more than RG_FAR_DIST units away (3D, origin to origin, as RAIL_FAR_PAY measures it) costs this
#              fixed price in place of SHOT_COST's (no scarcity factor, no SHOT_W, no damage reward in it: today's base is
#              0.10 x 0.0055 x 80 = 0.044 times the factor 0.25 .. 3). Nearer, or nobody alive to shoot at: SHOT_COST's price.
#              0 = off. Counters: stats["rg_far"] (far rail shots, their price, what SHOT_COST would have priced them).
RG_FAR_PRICE = S.RG_FAR_PRICE
RG_FAR_DIST = S.RG_FAR_DIST
# CONTEST_P (owner, 2026-10-08: "yes", after "go pick up the red armor"): this share of the normal rounds on a real map
# starts as a race for a big item. The mega, the red armor or a yellow armor is not there and comes back in 4 to 8
# seconds (CONTEST_T), every player knows it, and everybody starts at a spawn point about that far from it by the
# walking graph. Whoever gets it fights the next fight with it. No new reward: the situation, dealt often. In self-play
# the big items lie untaken most of the time (the red armor 70% of the time on arena1 in training), so the race for
# one hardly ever happened, and nothing was lost by not running it.
CONTEST_P = S.CONTEST_P
# PRO_JUMP=1 (owner, 2026-10-08: "incentivise him to jump again, but informed by pro play ... jumping is how you strafe
# jump which IS a goal"): the walking teacher's label for the jump key comes from where the pros are in the air
# (tools/pro_jumps.py -> sim/pro_jump/<map>.npz: the share of their moving time in the air per cell of 64 units). It
# labels the key down where that share is over PRO_JUMP_AT while he is on his way at speed, and gives the key no label
# elsewhere (his own choice). Before, every taught frame that was not a gap or a step carried the label "no jump": the
# teacher that showed him the ways also taught him to keep his feet on the floor (he jumps in 1 to 2% of frames; the
# pros are in the air for most of their moving time).
PRO_JUMP = S.PRO_JUMP
# PACE_PAY (owner, 2026-10-08: "basically no strafe jumping. This needs to be a priority now"): per second, for every
# 320 units a second he moves above running speed (held to one), while he is on the way to the item he chose, gains
# new ground on it at 60% of running pace or more, and no enemy was seen or heard for 1.5 s. It counts as pay of the
# trip: a trip given up gives it back. Item runs have their own pay for the pace (RUN_SCALE). The owner moved at 348 to
# 355 and above 400 for 27% of his moving time, Bobby at 313 to 322 and 3 to 5%.
PACE_PAY = S.PACE_PAY
DROP_LIFE, DROP_MAX, DROP_THROW, DROP_TEACH = 30.0, 6, 140.0, 500.0
DROP_AMMO = np.array([10, 10, 100, 100, 10, 10, 50, 50, 0], np.float32)       # one pickup's worth per weapon (as LOADOUTS)
N_DROP = 8
# v14 (owner, 2026-10-09: "yes to additional inputs"; "He needs to have lead reading ... If there's additional inputs that
# would help him with this scope them"), the last N_V14 inputs:
#   his own movement, read out for strafe jumping (4): speed over the ground / 400; the sine and cosine of the angle from
#   his view to the way he is moving (zero under 50 units a second); the speed gained over the last 100 ms / 100.
#   where a rocket or a plasma ball fired now would meet the enemy he sees (6; zero with another weapon in hand or no enemy
#   in view): the crosshair's distance from that meeting point left-right (30 degrees, and fine: 2) and up-down (15, 2),
#   the flight time / 1.5 s, and how far below the meeting point the floor under it lies, as an angle / 15 degrees (a
#   rocket at his feet). Worked out from what he knows of the enemy (as old as his reaction time, the enemy's movement
#   200 ms old): a straight line on the ground, a thrown body's arc in the air, the projectile's speed (P_SPEED).
N_V14 = 10
# v15 (2026-10-10, docs/design/SCOPE_v15.md), the last N_V15 inputs: the jump ahead on his way (jump_links.N_JUMP: that
# there is one, the speed it needs, the way to its take-off, its length, its rise; in a jump run, zero elsewhere), and for
# the grenade launcher in his hand what the lead inputs are for rockets and plasma: how far his view is from the one that
# lands a grenade where he believes the enemy is (the low arc: yaw and pitch, coarse and fine), the seconds of its
# flight, and that it reaches. The enemy counts while in view and for GL_KNOWN seconds after.
# ... and (PROJ_SEE, owner 2026-10-10: every projectile in his field of vision, none through a wall, and what each
# one is and does) the enemy projectiles as a player sees them: inside his view cone, within PROJ_FAR units, the line
# from his eyes to it clear. The old inputs then show the nearest two he sees (they showed the nearest two in flight,
# through walls inside the cone, and anything within 400 units in any direction); four more follow here (place 3,
# speed 3, kind 3), and each of the six gets three more: a grenade's fuse left (1 = just fired), the seconds until it
# passes closest to him (over 2), and how close that is in splash radii (over 3; under a third: inside its blast).
N_PROJ_MORE, PROJ_FAR = 4, 1500.0
# The movement network as his legs (LEGS; owner, 2026-10-10: "build movement/fighting as a switch and let him decide when
# to use it"). Taught as a side lesson, strafe jumping never reached him: a network copies the movement network only
# loosely, and a loose copy does not strafe jump (RESULTS 2026-10-10 20:45). So it is not copied: it is a part of him.
# One more output (the last, LEGS_HEAD: his own movement, or his legs), read every LEGS_EVERY frames (four times a second,
# staggered by player) and held between. While it is on and he has a target (the item of his intention, or of his run)
# that the movement network knows a way to, his movement keys, his view's turn, walk and zoom (LEGS_TAKES) are the
# movement network's choices for that frame, made from its own inputs and under his finger and mouse limits; his view's
# pitch, his trigger, his weapon key and his intention stay his own. Without a way (no target, a map the network has no
# walking map of, the try of a jump its pupil fails at before its landing) the switch does nothing and he moves himself.
# Two inputs, the last of N_V15: the switch as it stands, and that his legs carried him on the last frame.
# The trainer counts the taken outputs on the frames he moved himself only, and the switch on the frames it was read.
LEGS = True
LEGS_EVERY = int(S.LEGS_EVERY)
LEGS_OFF = int(S.LEGS_OFF)    # readings of "my own movement" in a row that end a stretch on his legs (2026-10-11: with
LEGS_KEEP = min(1.0, max(0.0, S.LEGS_KEEP))
LEGS_LAB = True and (False or LEGS_KEEP < 1.0)       # the labels are worked out and given
LEGS_FAST, LEGS_GAIN_FRAMES = 400.0, 80
N_LEGS = 2
INTENT_HEAD, LEGS_HEAD, LEGS_TAKES = 10, 11, (0, 1, 2, 3, 7, 8)
# B-253 stage (a) (the owner, 2026-10-15: "the separate movement network should really be part of the main fast network"):
# his legs' network as a branch of his own network. LEGS_IN=1 (with LEGS; a PLAY_VAR): legs_prep(), called by whoever
# plays him after observe() (the trainer's workers, the plugins, the checks' tools), gives the movement network's 61
# inputs of every seat that his legs could carry on the next step (normalised and cut at +-10 as the movement network
# takes them; zeros where it has no way), the same inputs _legs_step() would make. The player's network works out the
# branch's logits (17: forward 3, sideways 3, jump 3... in the movement network's order 3, 3, 2, 9) and hands them over
# in env.legs_lg [players, 17] before step(); _legs_step() then samples from them exactly as from its own sums (the
# same draws of the simulator's random stream, the same hand rule for the view's turn, the same turn bins). Given no
# logits (a caller that does not know the branch) it works them out itself as before. LEGS_IN_CHECK=1 works them out
# all the same and keeps the largest difference (legs_in_err: the largest logit difference, the rows compared, the
# rows whose sampled choice would differ). With LEGS_IN off nothing here runs and nothing changes.
LEGS_IN = True and True
assert not (False and True), "COMBAT (1.7's order) and FIGHT (2.2b's options) share the order's points: one or the other"
CMB_PTS = False or True                                           # (the order's points drive his way and look)
# v0.3.2 (the owner's play test of 2026-10-16: on his legs, 54% of his time, he has "blinders": they own his view's turn and
# know nothing of the enemy). LEGS_TURN_ADD=1 (with LEGS; a PLAY_VAR): one more output, the last (TA_HEAD: his own turn
# correction, the TA_BINS degrees a frame, the first of them 0), drawn every frame. On the frames his legs carry him his
# view's turn command is the legs' turn plus his correction (cut to the largest turn of TURN); the sum then goes through
# his mouse as any turn of his does (inertia, the flick cap, hand noise, the pad, the jerk's price): the same hand limits
# as now. On every other frame the output does nothing (the trainer counts it on the frames his legs moved him only).
# A network without the output (an older one, a league file, the control) gives 0 there, which is no correction. The
# converted start has the output shut (its weights 0, the bias of "0" TA_SHUT above the others: another bin is drawn
# with the chance e^-20) and the trainer's --turn-add-open opens it on a clock (as --gate-open). With it off ACTION_DIMS
# and everything else are as before.
LEGS_TURN_ADD = True and False
TA_BINS = np.array([0.0, -0.5, 0.5, -1.0, 1.0, -2.0, 2.0, -4.0, 4.0, -8.0, 8.0, -15.0, 15.0], np.float32)   # degrees a frame (0 first)
TA_SHUT = 20.0 + float(np.log(len(TA_BINS) - 1))            # the shut start's bias of "0" over the others (weights 0): P(not 0) ~ e^-20
# v0.3.3, one movement network step 2 (the same way as LEGS_TURN_ADD): LEGS_KEYS_ADD=1 (with LEGS; a PLAY_VAR) gives five
# more outputs at the end (KA_HEAD to KA_HEAD + 4, two choices each: 0 "my legs'", 1 "mine"), one for each of the legs'
# other outputs (KA_COLS: forward/back, sideways, jump/crouch, walk, zoom), drawn every frame. On the frames his legs carry
# him, where the choice is 1 his own output of that column takes the place of the legs' (his own outputs are drawn on
# every frame anyway); the result goes through his finger limits as any key of his (_legs_step is before them). Elsewhere
# the five do nothing. A network without them is given them shut (weights 0, the bias of 0 KA_SHUT over 1: "mine" with
# the chance e^-30, which a float32 draw never gives) and the trainer's --keys-add-open opens them on a clock. With it off
# ACTION_DIMS and everything else are as before.
LEGS_KEYS_ADD = True and False
KA_COLS = (0, 1, 2, 7, 8)                                   # forward/back, sideways, jump/crouch, walk, zoom
KA_SHUT = 30.0


def turn_sum(turn, add):
    """(LEGS_TURN_ADD) his view's turn command: the legs' (or his own) turn plus his correction, cut to the largest turn
    a command can ask for; where the correction is 0 the turn is left exactly as it was"""
    t_ = np.asarray(turn, np.float32)
    a_ = np.asarray(add, np.float32)
    return np.where(a_ != 0.0, _clip(t_ + a_, -float(TURN[-1]), float(TURN[-1])), t_).astype(np.float32)


N_V15 = JL.N_JUMP + 6 + 9 * N_PROJ_MORE + 3 * (2 + N_PROJ_MORE) + N_LEGS + N_EN
# AUTO_SWITCH (owner, 2026-10-10: "if you run out of ammo it moves you to a different weapon. Give him that setting and
# use the weapon swaps from quake live"): the trigger pressed on an empty weapon brings up the highest weapon of the
# game's own order that has ammunition (the client's cg_switchOnEmpty, in the game's weapon numbers from the top:
# heavy machine gun, plasma, rail, lightning, rockets, grenades, shotgun, machine gun, gauntlet), after the empty click's
# half second (Quake 3's source: pm->ps->weaponTime += 500; not measured in Quake Live yet) and the weapon change itself.
AUTO_SWITCH = True
AUTO_ORDER = np.array([HMG, PG, RG, LG, RL, GL, SG, MG, G], np.int64)
NOAMMO_WAIT = 0.5
GL_KNOWN = 3.0
LEAD_SPEED = np.zeros(NW, np.float32)
LEAD_SPEED[RL], LEAD_SPEED[PG] = P_SPEED[RL], P_SPEED[PG]
# TEACH_KEYS_ONLY=1 (owner, 2026-10-08: "KEYS TOWARD THE GOAL given the current view he has, meaning he can look freely
# around and is not being given a rule that forces him to look a certain way"): the walking teacher names no turn of the
# view in item runs either (in normal games it never did).
TEACH_KEYS_ONLY = S.TEACH_KEYS_ONLY
# The map fixes of 2026-10-09 (the game's maps set beside the simulator: docs/RESULTS.md that day). Each has its own
# switch and all are off by default: v13 and every older network was trained without them.
#   SHOT_MASK=1   shots, missiles, splash and sight stop at solid brushes only, as in the game (its MASK_SHOT). Until now
#                 every trace also stopped at player-clip brushes: bars, grates and railings that the game does not draw
#                 and lets shots through (owner: "the wall between grenades and mega health; there's bars in it ... and
#                 you can shoot through it"): 1 to 5% of a map's lines of sight and fire were closed. What he feels of the
#                 walls, floors and ceilings for moving keeps the player's mask.
SHOT_MASK = True
SOLID_ONLY = 1                                             # CONTENTS_SOLID
#   LAVA=1        lava and slime hurt, as in the game: 30 (slime 10) times how deep he stands in it (1 = the feet, 2 = to
#                 the waist, 3 = over the eyes), at once and again every LAVA_TICK seconds. Measured in the game on
#                 2026-10-09 (plugins/poollab.py): Lost World, feet in lava, 100 health gone in 1.55 s; Battleforged, to
#                 the waist, in 0.83 s. Until now only a lab map's rooms.json named places that hurt: on the game's maps
#                 lava was water (on Lost World 59 points of the walking map, 4.6%, stand in it; Battleforged 30). With
#                 the switch the hazard inputs name lava under the spots round him, and no way leads through lava.
LAVA = True
TELE_FAR = 160.0                                       # (WALK_FIX) a teleporter link starts within this of its entrance
#   QL_MOVE=1     two numbers of Quake Live's movement that the simulator had from Quake 3: with the feet in water he
#                 moves at 0.933 of running speed (measured 298.7 units a second on Furious Heights and Hektik; the
#                 simulator 267), and a step may be 22 units high (the game's pmove_StepHeight; Quake 3's 18).
QL_MOVE = True
#   QL_FLOAT=1    velocity is not cut to whole units after every move (Quake 3's SnapVector, kept in the library from Quake 3):
#                 Quake Live keeps it as it is (plugins/rjlab.py, 2026-10-15: speeds of 549.88, -202.08 and 69.8 u/s after
#                 moves, a fall's speed down by exactly 20 a frame). Cut, the simulator's gravity loses about one unit a
#                 frame (19 for the game's 20): every jump and fall in the air about 5% higher and longer than the game's
#                 (a plain jump 49.8 units high against 47.3; a rocket jump at his feet 198 against 189). Needs the
#                 library of 2026-10-15 (qsim_snap). Off: the simulator is v0.3's.
QL_FLOAT = True
#   QL_FWD=1      Quake Live's push with the forward (or back) key alone (B-258; plugins/physlab.py, 2026-10-16): where
#                 Quake 3's move gives nothing (he moves at the wish speed or faster along it) the game pushes him along
#                 the wish direction by 0.2059 x (640 - his speed) a second, to 640 and never as a brake (at 320: 1.65
#                 u/s a frame; the simulator had nothing), in the air and on the floor (after friction: he slows down
#                 less). With a strafe key held the game is Quake 3's, to 0.01 u/s. This is why running rocket jumps and
#                 short hops with forward held landed short (B-252).
#   QL_LAND=1     his fall's speed is put to nothing when he lands, as in the game: Quake 3's walk move turned it into
#                 speed along the floor when the floor was met just at the end of a move (a launch at 400 up, 320 along:
#                 the game 320 after the landing, the simulator 447). Both need the library of 2026-10-16 (qsim_params3).
#                 Off: the simulator is v0.3's.
#   QL_JUMP=1     Quake Live's jumps (B-258; plugins/physlab.py, the game's pmove_ChainJump, AirSteps, StepJump): a jump
#                 within 500 ms of the last is faster by 110 x (1 - ms / 500) (125 ms after: 357.5 against 275), none within
#                 100 ms; a move in the air that ends on a floor with the jump held is a jump at once (a stair, a ledge:
#                 holding jump up stairs and onto ledges is the game's double jump); rising, he steps onto a ledge up to a
#                 step high (Quake 3 does not), losing 3% of his speed. Library of 2026-10-16 (qsim_params4).
QL_FWD = False
QL_LAND = True
QL_JUMP = True
#   SOLIDS=1      the map's solid pieces that are brush models of their own (func_static, a teleporter's face) are part of
#                 the collision, as in the game: Battleforged has a platform 24 units high beside its mega.
SOLIDS = True
#   RULE_CONTEST=<seconds>   (2026-10-12; the owner: "we should be pushing him hard to prioritize knowing where the enemy is and
#                 how that should inform what he does next") the item rule, his intention's teacher through a whole run, names the
#                 nearest item he can use and never looks at the enemy: a template by construction. With the switch the rule's
#                 lesson is SILENT (a negative label, as where it names nothing under TARGETS) on the frames he believes the enemy
#                 (his own inputs' believed place, not the truth) nearer to the item it names than he is himself by this many
#                 seconds of way or more: there what he goes for is his own to find, by what it pays him. Nothing is paid, nothing
#                 else is taught. 0: off. A training switch: not a PLAY_VAR. Counted: stats["rule_contest"] (frames silenced,
#                 frames the rule named an item for one of his seats).
RULE_CONTEST = S.RULE_CONTEST
#   RULE_HUNT=<points>   (2026-10-16; the owner: "Silence the item lesson when hunting is reasonable", for the hunt, HUNT, which
#                 the item rule never names and so taught down on every reading: 1.2% of his intentions at update 10 of
#                 duel_gru_v0_3_1b, 0.1% at update 40) the item rule's lesson is SILENT (a negative label, as RULE_CONTEST) on the
#                 frames where, for one of his seats in a game: neither the mega nor the red armor is up or due within his way
#                 to it and 3 s (the rule's own "soon"), he owns a big weapon with ammunition (rockets, rail, lightning), the enemy is not in
#                 view, and his own stack (health + armor) is above the enemy's as he believes it (EN_STACK, his inputs) by
#                 this many points or more. There his choice is his own, by what it pays him. Nothing is paid, nothing else is
#                 taught. 0: off. A training switch: not a PLAY_VAR. Counted: stats["rule_hunt"] (frames silenced, frames the
#                 rule named an item for one of his seats).
RULE_HUNT = S.RULE_HUNT
# b1.3a (owner, 2026-11-01: "look around, notice the enemy, do chip damage, and decide if he wants to fight instead"), off by default:
#   CONTACT_FREE=<chance>  (a PLAY_VAR and live) a contact is a stretch with the enemy seen or heard within CONTACT_S seconds (seen_t: his own
#                 senses). When one begins it is free with this chance: a reading at once, the target lock (INTENT_HOLD) does not hold
#                 while it lasts, and the item rule's lesson is silent (a negative label, the openings' too). Out of contact the lock stands.
#                 The draw has a stream of its own, so the off simulator is today's in fixed runs. env.contact_seat [players], in a check of two
#                 networks: each seat's own chance. Counted: stats["contact"] (begun, free, readings in free contact, changes, changes to the enemy).
#   DMG_ENEMY_ONLY=1      (a training switch) dmg_taken_w applies to damage from an enemy only: his own splash, falls and hazards stay at full cost.
CONTACT_FREE = S.CONTACT_FREE
CONTACT_S = S.CONTACT_S
# 2.1 (owner 2026-11-14, docs/runs/2.1/README.md; off by default, off = bit-identical):
#   KEEP_ZONE=1  (a PLAY_VAR and live) the keep choice (1.7a's: the keep column) is split by where he is. In contact (the enemy seen or
#                heard within CONTACT_S) or at an arrival (intent_arr) its zone layer decides, as 1.7a's did (bit 0 of the column). In
#                quiet (neither) a reading is the quiet layer's (bit 9 of the column: 512) only in a second whose quiet coin (bit 10: 1024,
#                taken with the keep coin at his lock reading) gave it to the quiet layer; otherwise the lock rule (INTENT_HOLD) decides
#                there as before. The quiet coin's share is the network's keepq_g (the trainer's KEEPQ_G). env.keep_live: 1 where the
#                zone layer decided, 2 where the quiet layer did (an int8; 0 nowhere). With KEEP_ZONE=0: 1.7a's keep choice, unchanged.
#   KEEP_SIG=1   (a PLAY_VAR) the change signals of his TARGET (the instruction's, 2.1a, taken out from behind INSTR for the target):
#                keep_feat() gains KSIG columns after its seven: his target is an item that is there or back within his way to it by
#                what he knows (0 or 1); his target is an item (0 or 1); how far his belief of the enemy's place moved since the target
#                was chosen (units / 1000, at most 2; 2 when a belief came or went); a pain sound of the enemy within the head's tick
#                (0 or 1); how far his believed stack of the enemy fell since the target was chosen (/ 100, 0 .. 2). The belief's
#                numbers are made at the head's tick (every HEAD_EVERY frames, held between; reads only, no draw).
KEEP_ZONE = False
KEEP_SIG = False
KSIG = 5
DMG_ENEMY_ONLY = S.DMG_ENEMY_ONLY
# b1.3a (owner, 2026-11-01: "We need to price ALL the health/armor on the map"; "remove fire toggle, jerk, weapon switch"), off by default:
#   ITEM_RATE_HP, ITEM_RATE_AR  (live) pay a point of health or armor actually gained, on every such item, bubbles and shards too; zero-sum: the enemy loses as much.
#                 With either above 0 they take ITEM_FLAT's place on health and armor. Both 0: as before. Counted: stats["pick_by"] (for H5, H25, H50, MH, A5, A25, A50, A100: pickups, points gained).
#   COST_FIRE_W   (live; 1: as before) a factor on the shot's price (SHOT_COST, RG_FAR_PRICE), the fire-toggle cost and the weapon-switch cost
#   COST_JERK_W   (live; 1: as before) a factor on the jerk cost. Neither touches an ammunition count or a human limit.
ITEM_RATE_HP = S.ITEM_RATE_HP
ITEM_RATE_AR = S.ITEM_RATE_AR
COST_FIRE_W = S.COST_FIRE_W
COST_JERK_W = S.COST_JERK_W
PICK_BY = {("hp", 5): 0, ("hp", 25): 1, ("hp", 50): 2, ("hp", 100): 3, ("ar", 5): 4, ("ar", 25): 5, ("ar", 50): 6, ("ar", 100): 7}
# b1.2d (owner, 2026-11-02: "trend the speed pay down and spread it out over the small items", "combat still wins out";
# docs/runs/b1.2/b1.2d/CARD.md), off by default (all 0: as before, to the bit):
#   ITEM_PT_LO, ITEM_PT_HI, ITEM_DECAY  (live) the table by the point, health and armor alike: a point gained that lands at
#                 or under 100 pays ITEM_PT_LO, one that lands above 100 ITEM_PT_HI, and each point lost to the tick-down above
#                 100 costs ITEM_DECAY, up to the points that were paid above 100 (the spawn's 125 and what damage takes first
#                 are not charged); all zero-sum (the enemy loses what he gains, and gains what decays). With ITEM_PT_LO
#                 above 0 it takes the place of ITEM_RATE_HP / _AR and of ITEM_FLAT on health and armor. Counted:
#                 stats["item_pt"] (points at or under 100, above 100, decayed: every seat).
#   SM_PASS=1     (a counter only; with SM_ITEMS) a small place that is there, within 1 s of his way and gives him points
#                 opens a pass; taken while within 2 s of his way, or left. Counted: stats["sm_pass"] (passes, then taken,
#                 by kind: bubbles, 25 health, 50 health, shards, green; every seat).
ITEM_PT_LO = S.ITEM_PT_LO
ITEM_PT_HI = S.ITEM_PT_HI
ITEM_DECAY = S.ITEM_DECAY
#   ITEM_PT_MIX   (live; 1 by default) the fade into the table by the point: a pickup pays MIX x the table's + (1 - MIX) x
#                 ITEM_RATE_HP / _AR's, and the decay costs MIX x ITEM_DECAY (b1.2d, owner: "fade over 40 updates from where they are now")
ITEM_PT_MIX = S.ITEM_PT_MIX
SM_PASS = S.SM_PASS
# 2.3c (docs/runs/2.3/2.3c/measure/, the owner's go of 2026-11-25: "he takes all the easy items he sees"), both off by default, LOGGING ONLY
# (they read the state, draw nothing, change nothing: the game's numbers are those without them, to the bit). Every seat of a game counts
# (no count_even): a game frame is a NORMAL match's, no script, run, drill, race or items room.
#   EASY_LOG=1    THE EASY ITEMS' PASSES. A candidate: a small health or armor place as SM_ITEMS groups them (bubbles, 25 and 50 health,
#                 shards, the green armor), every weapon on the map, every ammo box. Looked at every EZ_EVERY frames (0.1 s). A pass of
#                 variant v (EZ_VARS: the detour at most 0.5 or 1 s; the place in his view, or only known there) OPENS when, at once: he is
#                 alive; the enemy has not been in his view (env.visible) for EZ_UNSEEN (2) s; the place is there BY HIS KNOWLEDGE (a member
#                 believed there: sm_bel for the small places, bel_t for the route items (the big weapons), for the rest (the lesser weapons,
#                 the ammo boxes) a belief of the same rule kept here: seen there 99, seen gone resp / 2, heard taken in earshot 0, + time);
#                 it gives him something now (health or armor under the item's cap, by the members believed there; a weapon he lacks;
#                 ammo under AMMO_MAX for a weapon he holds: an ammo box, or the weapon itself held); in his view (a member inside his
#                 sight cone, within BELIEF_SEE, the line to it clear: the item belief's own look) for the view variants; and its DETOUR
#                 = way(him -> place) + way(place -> his target) - way(him -> his target) is at most the variant's (the route field's
#                 seconds: him -> place by the walking map's own table to that place, the rest by the route's table of his target; no
#                 target, or no way to it: way(him -> place)). A pass CLOSES when the detour is over EZ_CLOSE (1.5) s, the place is gone
#                 (truth: no member up), or he dies; TAKEN when he picks up one of its members while it is open. Counted stats["ez_pass"]
#                 [variant, kind (EZ_KINDS), band (the item's own pool at the pass's opening under 100 / 100 or more; weapons and
#                 ammo: 0), EZ_COLS]: passes, taken, the points offered (health / armor by the believed members; a weapon lacked 25; ammo
#                 EZ_AMMO_PT (10) points a box's worth) and their pay at the 2.3c table (EZ_LO 0.004 a point landing at or under 100,
#                 EZ_HI 0.002 above; a weapon lacked 25 x EZ_LO; ammo x EZ_LO); the same of the passes taken. stats["ez_pick"] [kind,
#                 3]: every pickup of those kinds in games (pass or not): pickups, points, pay at the table; stats["ez_big"] [MH, RA, YA:
#                 pickups, points at or under 100, points above]; stats["ez_dmg"]: damage dealt to the enemy, taken, seat-frames in games,
#                 of them alive.
#   STUCK_LOG=1   NO NEW GROUND. Per seat a trip: his chosen target (the intention and its route row); its best (least) way seconds so
#                 far (the way pay's own phi); new ground = the way 0.25 s (ST_NEW) under the trip's best. A STUCK spell begins on a frame
#                 he is alive, the enemy out of his view for 2 s (ST_UNSEEN), the trip the same and no new ground for 4 s (ST_AFTER); it
#                 runs until new ground, a new trip (a target changed, a new life) or his death. Counted stats["st_stuck"] (ST_COLS) and by
#                 128-unit cell of where he stands (env.st_cells: cell -> [seconds stuck on the way (way left 0.5 s or more), seconds
#                 stuck at the target (under 0.5 s: waiting, holding), the speed summed (seconds x units/s), the way left summed, then
#                 seconds by intention]); teleports (a frame's move over 250 units while alive, a teleporter's entrance within 200 units
#                 of where he was): stats["st_tele"] by teleporter (env.tele_in's order), the last column: none near.
EASY_LOG = False
STUCK_LOG = False
EZ_KINDS = ("bubbles", "25 health", "50 health", "shards", "green armor", "RL lacked", "RG lacked", "LG lacked", "SG lacked", "GL lacked",
            "PG lacked", "HMG lacked", "ammo box", "weapon held (ammo)")
EZ_VARS = ((0.5, True), (1.0, True), (0.5, False), (1.0, False))     # (the detour at most; in his view (True) or known there (False))
EZ_CLOSE, EZ_UNSEEN, EZ_EVERY, EZ_LO, EZ_HI, EZ_WPN, EZ_AMMO_PT = 1.5, 2.0, 4, 0.004, 0.002, 25.0, 10.0
ST_NEW, ST_UNSEEN, ST_AFTER, ST_CELL, ST_AT = 0.25, 2.0, 4.0, 128.0, 0.5
ST_JUMP_Z, ST_JUMP_V = 16.0, 10.0
# 2.3c (docs/runs/2.3/2.3c/CARD.md, the owner's go of 2026-11-25), each off by default (off: the simulator as before, to the bit):
#   NEAR23=1      THE ITEM PICKER'S EIGHT NEARBY-PICKUP ROWS (change 1). The candidates are EASY_LOG's (the small health and armor places as
#                 SM_ITEMS groups them, every weapon of the map, every ammo box), each with its belief (sm_bel, bel_t, or the same rule kept
#                 here for the lesser weapons and ammo boxes). Every frame (after the step, for the coming one) each seat's rows: the
#                 NR_SLOTS (8) nearest candidates by his way's seconds that are there by his knowledge and would give him something now
#                 (health or armor under the item's cap; a weapon he lacks; ammo for a weapon he holds under AMMO_MAX: an ammo box or the
#                 weapon itself), each row NR_F numbers (NR_COLS): kind (EZ_KINDS one-hot), where (his view's frame / 1000), the way's
#                 seconds / 10, the detour from his way to his present target / 2 (EASY_LOG's detour), there by his knowledge, the points
#                 it gives / 50, what it would pay by the table x 10 (nr_pay), in his view now, valid. The trainer reads env.near_pack().
#                 A CHOICE of row k: the intention column's value len(INTENTS) + k (17 .. 24); the place of that row (as the rows stood
#                 after the frame before) is bound: his intention is "nothing" (0) with near_c the place, his way's goal the place's own
#                 route row (route goals added for every candidate place, in every route field the games use), the way and target
#                 inputs as any target's ("there" by his knowledge; the one-hot of "nothing" cleared). It ends when he takes one of its
#                 items (done, read anew at once), when it is gone by his knowledge or would give him nothing (gone), when he chooses
#                 another row or target, at his death. Counted: stats["nr"] (NR_STATS).
#   PICK23=1      EVERY PICKUP PAYS (change 2), zero-sum (the enemy loses what he gains), each in its own pay term: "pick_small" (bubbles, 25 and
#                 50 health, shards, the green armor: a point landing at or under 100 ITEM_PT_LO, above 100 ITEM_PT_HI with NO decay charge-back),
#                 "pick_weapon" (a weapon he lacks: EZ_WPN (25) points x ITEM_PT_LO, every one, every life; the big weapons' order pay
#                 BIG_PICK_SEQ / BIG_PICK not paid), "pick_ammo" (ammo for a weapon he holds: the rounds above the most of that weapon's ammo he
#                 has held this life, a full ammo box = EZ_AMMO_PT (10) points x ITEM_PT_LO; a held weapon's own pickup the same). Each x live
#                 SMALL_W. The mega, red and yellow armor as before. Counted: stats["pick23"] (by kind: pickups, points, pay).
#   WAY23=1       THE WAY PAY'S WORTH (change 3): a trip's worth is what its pickup would pay him by the table at the moment of choice (the
#                 mega, red and yellow armor: their points at ITEM_PT_LO / _HI; a weapon he lacks EZ_WPN x ITEM_PT_LO; ammo by its points;
#                 a nearby row's own nr_pay), in place of item_reward x INTENT_VALUE; the enemy and the holding places stay unpaid. With
#                 the trainer's --intent-seek (2.3c: 0.5) as before: new ground of the trip's way, running best, given up = taken back.
#   SMALL_W       (live, 1) the scale of every PICK23 pay and the nearby rows' worth (not the mega, red or yellow armor's).
NEAR23 = False
VIA24 = False
NOWAY_MAX = S.NOWAY_MAX
N_W24 = 20
W24_FEAT = False
PICK23 = False
NR_SLOTS, NR_LOOK = 8, 4                                   # (the rows; the look at the candidates every NR_LOOK frames: 0.1 s)
NR_COLS = tuple("kind " + k_ for k_ in EZ_KINDS) + ("place: forward", "place: left", "place: up", "way seconds", "detour", "there",
                                                    "points it gives", "pay by the table", "in view", "valid")
NR_F = len(NR_COLS)
NR_STATS = ("readings on a row", "choices of a row (a new place)", "trips taken", "trips gone", "trips changed", "seat-frames bound",
            "seat-frames with a valid row", "valid rows summed")
VIA_SLOTS, VIA_F = 4, 24                                   # (2.4b, VIA24) up to 4 corridor candidates; 13 kind + 11 features
VIA_HI_MAX, VIA_DET_MAX, VIA_BOUND_HI, VIA_TIMEOUT = 1.5, 0.75, 2.2, 1.5
VIA_13_MAP = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -1, 11, 12], np.int64)   # map EZ_KINDS (14) -> 13-way one-hot
assert not False or len(EZ_KINDS) == 14, "NEAR23: the rows' kind columns are EASY_LOG's"
# v15 (2026-10-10), both off by default:
#   JUMPS=1       the pros' jumps that a walker cannot make (tools/pro_gaps.py -> sim/pro_gaps/<map>.json) are links of a
#                 second set of ways (route_j), which are his in a jump run: a share of the playing time (JUMP_RUN_P, beside
#                 ITEM_RUN_P) in which he is alone on the map, begins a second or two of way before a take-off and goes
#                 for the item behind it, paid as in an item run; a try ends with the item, with a fall short of the
#                 landing, or after twice the way's seconds and JUMP_TRY_SLACK. Per jump: tries, over, fallen short. In
#                 games his ways stay a walker's (a jump is opened there when he is measured to make it: not built yet).
#   START_GUN_P   the share of his lives in games that begin with the grenade launcher or the plasma gun in his hand, with
#                 a pickup's ammunition (owner, 2026-10-10: "they are a real limitation to his play"; in every run before
#                 he held either 0.0% of the time and never found out what they do)
JUMPS = S.JUMPS
#   JUMP_ALL=1    tries also at the jumps that lie on no item's fastest way, or with no room for their run-up on one (62 of
#                 the 144 in use, 2026-10-10). First a second set of his ways in which that one jump costs nothing, so
#                 the way to the two items nearest behind its landing takes it from a full run-up back. A jump that still
#                 has none gets ways to its landing first and from there to the nearest item of a kind the map has once
#                 (he has the plain ways again when he has landed there); with less way before the take-off than the
#                 run-up asks, the try begins as far back as the map allows (at the take-off itself where another jump
#                 lands there). In every jump run the movement teacher is asked for the landing until he is over it, as
#                 in its own tries, then for the item. It gives no labels before the landing of a jump named in
#                 sim/jump_labels.json (tools/jump_labels.py: the jumps at which a player who presses its labels alone
#                 does not come to the take-off in half of the tries: its own way goes round them from where his tries
#                 begin. A jump it goes for and seldom lands keeps its labels: they show the way, not the one execution).
JUMP_ALL = S.JUMP_ALL
#   JUMP_WEIGHT=1 (v0.3.6, the owner's go of 2026-10-18) a jump run's jump is drawn with weight max(JUMP_W_FLOOR, 1 - his
#                 success there) instead of every jump as often as any other: the jumps he fails get most of the practice,
#                 the ones he makes still some. His success: per jump of this map in each simulator, a running average of
#                 "over" per try (over as the counters have it: at the take-off, then within 110 units of the landing on
#                 the floor or at the item), prior 0.5; a try's weight is 1 / (tries + 2) at first (the prior counts two
#                 tries), then that of an exponential average with a half-life of JUMP_W_HALF tries. A try counts when the
#                 next one begins (over or not: a fall short, his time over, a death, the item reached) or at once when he
#                 gets over; a try cut by the run's end counts nothing. The counted seats only (count_even): his own tries.
#                 The estimate lives in the process (a restart begins at the prior again). A training switch: not a PLAY_VAR.
#   JUMP_FAR_P    (v0.3.6, the owner's go of 2026-10-18; his value 0.5) the share of jump runs' tries that begin further back:
#                 JUMP_FAR_LO to JUMP_FAR_HI seconds of way before the take-off (3 to 5; with less way to it, from the
#                 farthest fifth of what there is), on the same way as the near start (the jump the first one ahead, the
#                 item behind it the nearest of its kind), and moving along the way at JUMP_FAR_SPEED (300 units a second:
#                 about his speed in games), so that he builds the jump's speed himself. The near start is as before (a
#                 second or two of way, standing). Its try's time: twice the way's seconds and JUMP_TRY_SLACK, as before.
#                 Counted: stats["jump_far"] (JUMP_FAR_COLS). A training switch: not a PLAY_VAR.
JUMP_WEIGHT = S.JUMP_WEIGHT
JUMP_W_FLOOR = S.JUMP_W_FLOOR
JUMP_W_HALF = S.JUMP_W_HALF
#   JUMP_W_DROP   (the owner, 2026-10-20: "any jump he's already making >80% of the time can go, and he should focus on the ones
#                 that are really low") with JUMP_WEIGHT, a jump whose success (jw_s) is at this or above gets no tries (its
#                 weight 0; if every jump of the map is there, all as often as any other). 0: off. A training switch.
#   JUMP_OVER_PAY (the owner, 2026-10-20: "he needs better reinforcement for making that leap") paid once a try when he gets over
#                 the jump in a jump run (over as the counters have it), never given back by a try that then ends without the
#                 item. Jump runs only: he is alone there, so the equilibrium is simply to clear the gap; nothing in games
#                 changes. 0: off. A training switch.
#   PRO_JSTART_P  (the owner, 2026-10-20: "give him more a fighting chance with it") the share of a jump run's tries at a jump that
#                 has the pros' run-ups (sim/pro_jump_starts/<map>.npz: pos, vel, yaw, lead in frames before the pros' take-off,
#                 from plain jumps that landed) that begin in a pro's own state 0.2 to 1 s before the take-off: his speed and
#                 line, so that he meets the edge as they do and learns to press jump there. 0: off. A training switch.
#   JUMP_FOCUS    "aerowalk:1": jumps (by id) whose jump-run weight is multiplied by JUMP_FOCUS_W (the owner: "he should get it
#                 tonight"). A training switch.
JUMP_W_DROP = S.JUMP_W_DROP
JUMP_OVER_PAY = S.JUMP_OVER_PAY
PRO_JSTART_P = S.PRO_JSTART_P
JUMP_FOCUS = {p_.split(":")[0].strip(): {int(x_) for x_ in p_.split(":")[1].split(",") if x_.strip()}
              for p_ in (S.JUMP_FOCUS).split(";") if ":" in p_}
JUMP_FOCUS_W = S.JUMP_FOCUS_W
#   JUMP_SKIP     "aerowalk:16" (the owner, 2026-10-21: "aerowalk jump 16 is nonsensical"): per map ("map:id,id;map:id"), the pros'
#                 jumps (by id) left out of the jump runs altogether: no tries, never drawn (the jump stays in his inputs, in
#                 JUMP_OPEN and in the counters' list). Unset: nothing left out. A training switch.
JUMP_SKIP = {p_.split(":")[0].strip(): {int(x_) for x_ in p_.split(":")[1].split(",") if x_.strip()}
             for p_ in (S.JUMP_SKIP).split(";") if ":" in p_}
#   STUCK_STARTS=1 (the owner, 2026-10-21: the stuck spots as practice in "advanced movement") the spots where he gets stuck in
#                 real games (sim/stuck_starts.json: map, start, his heading, the item he was going for) are tries of the jump
#                 runs beside the jumps: he begins there standing (a little apart, his heading +-30 deg), and the try is over
#                 when he reaches the first spot of his way STUCK_ESC units away (or 48 up or down), then he goes on to the item
#                 as after a jump. They are drawn as the jumps are (JUMP_WEIGHT: the ones he fails more), counted at the end of
#                 the map's jump list (v15.jumps). A training switch.
STUCK_STARTS = S.STUCK_STARTS
#   JUMP_PAST_PICK=1 (2026-10-21: Blood Run's jump id 2 starts 33 u from the red armor, its try's target: he took it within a few
#                 frames, the try ended "arrived" before the jump, a new one began, ~16,000 tries a 40 s, each paying the pickup
#                 and the arrival; under JUMP_WEIGHT it took 73% of all jump-run draws) a jump run's own target item cannot be
#                 taken before he is past the jump (jrun_past: over it, or landed at its landing). A training switch.

__all__ = [_k for _k in dir() if not _k.startswith("__")]      # (every global, the private ones too: the next file imports them all)
