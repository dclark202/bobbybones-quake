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
P_FUSE = {RL: 0.0, GL: 2.5, PG: 0.0}
GL_BOUNCE = 0.65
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
NORMAL, AIM, DRILL, MOVE = range(4)                    # round kinds
STYLES = ("random", "still", "slow", "fast", "jump")   # scripted target movement (test rooms use 1-4)
DRILL_AMMO = np.array([15, 10, 100, 100, 15, 10, 80, 100, 1], np.float32)   # finite ammo in drill and aim rounds
MOVE_SCALE, MOVE_ARRIVE = 0.2, 0.3                     # movement rounds: reward per second gained toward the goal, arrival
# Item runs (owner, 2026-10-07: "solo runs on the maps to learn where the things are", as people learn a map; RESULTS
# 2026-10-07 09:15: alone, with the intention fixed, he took the item in 0 to 29% of 30-second rounds). A share of the
# playing time (ITEM_RUN_P) he is alone on the map: the target is given to him as his intention (one of the big items
# that is lying there, drawn at random, the next one when he has it), he is paid for every second of the way gained,
# loses the same for every second that passes, and gets a bonus on taking it. The game's spawn, real pickups.
RUN_LEN, RUN_SCALE, RUN_ARRIVE = 60.0, 0.2, 0.5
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
# inputs added after duel_gru_v3 (appended at the end, so an older network can be widened without losing skills):
# clock and score 10, more items 8 x 6, sounds 20, map position and identity 6, view / up / long rays 28,
# enemy details 12, hit feedback 4, nearest teleporter and jump pad 11, crouched 1
# (2026-10-06, v8) Inputs that are always zero on arena1 were retired, to keep the network near 400 inputs: yellow
# and green armor and the heavy machine gun (as items, as weapons held, owned, with ammo, in the enemy's hands, in
# memory, as shot sounds), the third health, the ammo boxes, the map name, the 60 s clock, and the directions of the
# routes (the chosen route keeps its direction, see the group "intention"). They come back with the duel maps (BACKLOG B-101): a
# widening, as before. The shotgun, grenade launcher and plasma gun stay (owner, 12:50: he must know the game's main
# weapons on every map, whether this map has them or not).
OBS_W = np.arange(9)                                       # the weapons the inputs cover: all nine (HMG back for v9: 29 of the 62 maps have one)
OBS_AMMO = OBS_W[np.asarray(WEAPONS)[OBS_W] != "g"]       # (3.0d, CARD E) the weapons whose ammo is an input: all but the gauntlet, which has none
N_XITEMS = 4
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
FINGER_HOLD = np.array([4, 4, 4, 4, 4], np.int64)     # frames: FAST_HANDS=1 aligns all 5 fingers to 100 ms (THUMB_50MS=1: 50 ms thumb)
# KEY_EVERY, KEY_RATE, KEY_BURST and FIRE_HOLD are per-player settings, a value a seat (3.0d stage 2b: game/game_seats.py, read as
# self.seat(name)); (owner, 2026-10-08, on KEY_BURST: 5 a second from v13 on; he asked for 6.8 and
#   got 3.8, and people sustain 6.8 over ten seconds at their 90th percentile: to be watched)
# (2026-10-05, later) The budget is the hand's stamina: a burst of up to KEY_BURST key actions in quick succession,
# refilled at KEY_RATE a second, so that after a burst the hand is slow until it has recovered.
# The left hand also decides only every KEY_EVERY frames (ten times a second at the default 4; every frame with KEY_EVERY=1, as 3.0a): what the keys and the weapon choice
# should be is read from the network then and held in between. The mouse and the fire button stay at 40 a second.
# The right hand on the mouse: index finger = fire, middle finger = zoom (held). The same rule: a finger that has
# just acted cannot act again for this many frames (a click is a press and a release). Fire: 200 ms, so at most 2.5
# clicks a second (owner, 2026-10-07: "he is spamming the lightning fire button; you hold it down; 2 or 3 clicks a
# second max"; it was 100 ms, five clicks a second, until v10). FIRE_HOLD sets the frames.
ZOOM_HOLD = 6                                        # the zoom finger's hold, 150 ms (the fire finger's: each seat's FIRE_HOLD, game_seats.py;
#                                                      owner, 2026-10-08: "up the clicks to 3"; 8 frames in v11)
# Zoom: the view narrows to ZOOM of its size (100 x 75 degrees -> 40 x 30), and the same hand movement turns the
# view ZOOM as far: finer aim and less shake in degrees, but slower turning and no view of the surroundings.
ZOOM = 0.4
# Sight limits (2026-10-05): distances to walls, floor and ceiling are only known inside the field of view (about
# 100 x 75 degrees around where he is looking, pitch included). Outside it they read UNSEEN.
FOV_H, FOV_V = math.radians(50.0), math.radians(37.5)
UNSEEN = -1.0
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
# MOTOR_NOISE, MOTOR_BASE: per-player settings, a value a seat (3.0d stage 2b: game/game_seats.py) (0.10, 0.05 at level 3) hand noise: this share of the view movement, plus a little, per frame (0.14 until 2026-10-06 evening, owner: tune up)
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




def _aim6_values():
    """(3.0a) the live numbers of aim6: HAND6, HAND6_FC, and VEL_WEBER, VEL_MIN, RANGE_WEBER, PAD_DEG made live (their import defaults;
    PAD_DEG: the mouse pad's width, read where it is used: the pad's edge and his pad input)"""
    v = dict(VEL_WEBER=S.VEL_WEBER, VEL_MIN=S.VEL_MIN,
             RANGE_WEBER=S.RANGE_WEBER, PAD_DEG=S.PAD_DEG)
    for k_ in ("VEL_WEBER", "RANGE_WEBER"):
        if not 0.0 <= v[k_] <= 1.0:
            raise ValueError(k_ + " must be within 0 .. 1")
    if not 60.0 <= v["PAD_DEG"] <= 2000.0:
        raise ValueError("PAD_DEG must be within 60 .. 2000 (degrees)")
    if not 0.0 <= v["VEL_MIN"] <= 400.0:
        raise ValueError("VEL_MIN must be within 0 .. 400")
    return v



__all__ = [_k for _k in dir() if not _k.startswith("__")]
