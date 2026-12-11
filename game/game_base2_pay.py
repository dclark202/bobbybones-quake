"""Combat pay, hearing, blind fire, observation tables, and belief constants (from game_base2)."""
from game_base2_win import *  # noqa: F401,F403

#   HIGH_PAY      who stands higher (B-160: he fights from below; owner, 2026-10-09: "fights from the low ground"): a hit
#                 from above counts for more, to the one who deals it and to the one who takes it, and a hit from below
#                 for less: by HIGH_PAY (0.25 = a quarter) at HIGH_Z units of height between the two, in proportion
#                 below that. Own splash and falls are not changed. 0 = off.
HIGH_PAY = S.HIGH_PAY
HIGH_Z = S.HIGH_Z
#   RAIL_FAR_PAY  (v0.3.6, the owner's go of 2026-10-18; a PLAY_VAR, 0 = off) the long-range rail: every railgun hit of a
#                 player on another pays the shooter RAIL_FAR_PAY x clip((d - RAIL_FAR_LO) / (RAIL_FAR_HI - RAIL_FAR_LO), 0, 1)
#                 and takes the same from the one hit (zero-sum); d = the 3D distance between the two players' origins (the
#                 state's x, y, z, not the eyes) at the hit; once a hit, whatever its damage. Its own term of the pay: not
#                 in `dealt` (his feedback inputs), not in the damage taken, not in r_long (combat pay, as HIGH_PAY).
#                 Equilibrium in self-play: each side is paid for its long rail hits what it pays for the other's, so a far
#                 rail fight is worth more to the one who wins it and long sight lines get more dangerous for both (goals 2
#                 and 3: weapon use, positioning: keep out of long lines without the rail, hold them with it).
#                 Counters always on (stats "rail", RAIL_COLS): the counted seats in games.
RAIL_FAR_PAY = S.RAIL_FAR_PAY
RAIL_FAR_LO = S.RAIL_FAR_LO
RAIL_FAR_HI = S.RAIL_FAR_HI
RAIL_STREAK_CAP = int(S.RAIL_STREAK_CAP)
#   PREAIM_PAY=<k> (v0.3.9, the owner, 2026-10-21, after his Blood Run duel against v0.3.8: pre-aiming, "looking where the enemy will
#                 come from when it matters") a fresh sighting between the two players of a duel: the frame the line between them
#                 opens (an eye to the other's body, 8 u above his origin, clear, as the sight test traces it, within 4000 u; no
#                 view cone: either one's line will do) after it was shut for PREAIM_SHUT seconds (1.0) or more; both alive (and
#                 not waiting to respawn); neither placed in the last PREAIM_SHUT seconds (a spawn, a run's or a moment's start,
#                 a teleporter: a move of 100 u or more in one frame, or his life's clock begun again); only in games: NORMAL
#                 rounds (whole games, mid-game and pro starts too), not one-weapon rounds, not item, jump or rocket jump runs,
#                 not the test map's rooms. On that frame each player's error: the angle from his view (yaw and pitch) to the
#                 other's chest (that same point 8 u above the origin), q = clip(1 - err / 60, 0, 1); player i is paid
#                 k x (q_i - q_j) and j the same less (zero-sum, once a sighting; its own term, not in `dealt`, not in r_long,
#                 as RAIL_FAR_PAY). Equilibrium in self-play: each side gains what the other loses by facing the corner the
#                 other comes round, so both learn to hold their crosshair where the enemy will appear and to come round where
#                 he is not looking (wide, from above, from another door), and a sighting that is the other's surprise is
#                 worth more than his (goals 2, 3 and 4: weapon use, positioning, counterplay). 0: off. A training switch.
#                 Counters always on (they read the state only: the random stream is the same): stats["preaim"] (4 x NW, by the
#                 weapon in his hand: sightings, the error summed, within 15 deg, q summed) and stats["preaim_x"] (PREAIM_X_COLS)
#                 for the counted seats (_counted, policy seats).
PREAIM_PAY = S.PREAIM_PAY
PREAIM_SHUT = S.PREAIM_SHUT
PREAIM_X_COLS = ("seat-frames in games, both alive (counted seats)", "pay to every seat, summed (zero-sum: 0)", "pay to the counted seats",
                 "pay, absolute, summed over every seat")
#   STAGGER_START=1 (v0.3.9, the owner, 2026-10-21: the safe restart, "settings for the games that start next; no running game
#                 cut off") the first whole game (GAME_P) of each match after a simulator is made begins at a drawn point of its
#                 clock (0 to GAME_LEN seconds gone, uniform), 0-0, every item there, as a whole game's start is otherwise: the
#                 games of a process do not all end together, ten minutes after a (re)start. A late round, a mid-game or a spawn
#                 start, a pro start (its own clock) are as before; a match's later games begin at 0:00. Its own random stream
#                 (stag_rng): the run's is untouched. Counted: stats["stagger"] (games so begun, their start seconds summed).
#                 A training switch.
STAGGER_START = S.STAGGER_START
# MIX_FIRST=1 (3.0c, the round mix as played: 3.0b asked 65 / 35 and played 51 / 49 for its first 40 updates, 65 / 35 only from about update
#                80; training only; off: as before to the bit). The draw of a new round weighs each kind by its share over its mean length
#                (_moment_draw), which gives each kind its share of the time once the rounds have followed one another a few times; but
#                every match starts at once when a worker starts, and the first round was drawn the same way: by count, not by time (with
#                3.0b's numbers 50 / 50, the pros' moments being half a game long), and a match plays only about 20 minutes of game in a
#                whole run (384 frames an update). With MIX_FIRST each match's first round is drawn by the shares of the time themselves,
#                and starts as a match drawn at a random moment of a long run would stand: a whole game at a random point of its clock
#                (STAGGER_START, needed), a pro start at a moment drawn for what is left of a pro start in progress (a pro start drawn
#                by its length, a point of it drawn evenly, the moment whose time left is nearest that point's). Every later round as before.
MIX_FIRST = S.MIX_FIRST
assert not MIX_FIRST or STAGGER_START, "MIX_FIRST needs STAGGER_START (a first whole game at a random point of its clock)"
#   LG_QUIET_COST=<c> (v0.3.10, live; the owner, 2026-10-22: "small noise pay for LG ... monitor over the first few hours and adjust
#                 if needed") a cost of c a second while a network's seat (script 0) is alive with the lightning gun in hand and, by
#                 HIS OWN SENSES, the enemy is away: not noticed in view (`acquired`, his own noticing after the reaction time) for
#                 3 s or more (lgq_t, his own clock: seconds since he last had the enemy acquired) and nothing of the enemy heard in
#                 the last 2 s (the newest of what reached his ears: ear_t, the ear inputs' clock that hear() resets on a footstep,
#                 a jump or landing, a shot or the hum of a rail or a lightning gun; snd_t, the event sounds of _hear (the enemy's
#                 pickups, shots, jumps, teleports); pain_t, the enemy's pain sound). The cost ramps with the time out of view:
#                 r = clip((lgq_t - 3) / (10 - 3), 0, 1), c x r x DT a frame; a sound heard in the last 2 s holds it at 0 (it does
#                 not start the ramp again). Games only: NORMAL rounds, whole games and pro starts (not one-weapon rounds, item,
#                 jump or rocket jump runs, the test map's rooms). Not in r_long, nothing in `dealt`. Equilibrium in self-play: a
#                 cost each side pays alone (nothing passes between them): rockets or the rail carried between fights, the LG
#                 brought out when a close fight is heard or expected; the enemy's sounds become worth more (goals 2 and 4:
#                 weapon use, counterplay). The escape is a switch while it is quiet (a switch takes time: not at contact). 0: off.
#                 Counters while it is on (the counted seats): stats["lg_quiet"] (LGQ_COLS), stats["lg_quiet_w"] (quiet frames,
#                 r > 0, by the weapon in hand), stats["lg_late"] (NW x NW: weapon changes in the 2 s before a fresh sighting, the
#                 PREAIM_PAY event, from -> to) and stats["lg_late_n"] (those sightings). The clocks and the ring of the last
#                 2 s (_watch_ring) are kept only while it (or WATCH_PAY) is on and only read the state: no random draw.
LG_QUIET_COST = S.LG_QUIET_COST
LGQ_UNSEEN, LGQ_FULL, LGQ_HEARD = 3.0, 10.0, 2.0          # (LG_QUIET_COST) out of view from 3 s, full at 10 s; a sound within 2 s holds it
#   WATCH_PAY=<k> (v0.3.10, live; the owner, 2026-10-22: "back pay for 'having been looking in the right direction prior to enemy
#                 seen'. This is the first step into resurrecting the 'pay for knowing where the enemy is'") at each fresh
#                 sighting (exactly PREAIM_PAY's event: the line between the two opens after PREAIM_SHUT s or more shut, both
#                 alive, neither placed in the last PREAIM_SHUT s, games only), each of the two looks back over the previous
#                 WATCH_WIN seconds (1.5 s, 60 frames): on every frame of it that he was alive, the line between them was shut
#                 (the enemy hidden) and that came after his last placement, the angle between his view then (yaw and pitch)
#                 and the direction from his eye then to the spot the enemy came out at (the enemy's chest, 8 u above his origin,
#                 on the sighting frame); w = clip(1 - angle / 45, 0, 1). His score: the weighted mean of w over those frames,
#                 the weights rising linearly from 0.5 (the oldest frame) to 1 (the last before the sighting); 0 when no frame
#                 counts. Player i is paid k x (s_i - s_j) and j the same less (zero-sum, once a sighting, on the sighting frame;
#                 not in `dealt`, not in r_long, as PREAIM_PAY). The pay reads the truth (where the enemy came out); his inputs
#                 stay what he perceives. Equilibrium in self-play: watching an opening pays only if the enemy watched his
#                 worse, so both learn to watch the openings the other comes out of and to come out of the ones not watched
#                 (goals 3 and 4: positioning, counterplay). 0: off. Counters while it (or LG_QUIET_COST) is on: stats["watch"]
#                 (2 x NW by the weapon in hand at the sighting: sightings, score summed) and stats["watch_x"] (WATCH_X_COLS),
#                 the counted seats.
WATCH_PAY = S.WATCH_PAY
WATCH_WIN, WATCH_DEG, WATCH_RING = 60, 45.0, 80           # frames looked back (1.5 s), the angle where w reaches 0, the ring kept (2 s)
#   LG_DEAF=1     (v0.3.10, a PLAY_VAR: the checkpoints, checks and plugins carry it; the owner's choice of 2026-10-22, from the game's
#                 sound files: scratchpad lghum/REPORT.md) his own lightning gun muffles his hearing. While the weapon in his hand
#                 is the LG (alive) and he is not firing it: an enemy footstep (a footstep alone, not a jump, a landing or a
#                 shot) is heard only within LGD_STEP units (700; hear()'s 1,000 and the place-from-footsteps rule's HEAR 800
#                 both cut to it), with LGD_DIR x (d / LGD_STEP)^2 degrees (8) more direction error and LGD_LOUD (0.1) more of
#                 the distance as error (one draw a sound, as HEAR_FIX: the random stream is the same); the enemy's LG hum is not
#                 heard (a rail's hum is). While he fires the LG (the trigger held with the LG in hand and ammunition: lgd_fire,
#                 set by step() and by the plugins): footsteps within LGD_FIRE_STEP (500), every other sound of the enemy
#                 (pickups, jumps, landings, shots, pain: hear(), _hear, note_shots, the pain sound, note_pickup, note_take, the
#                 item belief) within LGD_FIRE_EVT (1,000) at most. Item returns, a death's obituary and his own sounds are as
#                 before. The footstep rules need HEAR_FIX (on since v0.3.8). Off: the simulator as it was.
LG_DEAF = True
LGD_STEP = S.LGD_STEP
LGD_FIRE_STEP = S.LGD_FIRE_STEP
LGD_FIRE_EVT = S.LGD_FIRE_EVT
LGD_DIR = S.LGD_DIR
LGD_LOUD = S.LGD_LOUD
RAIL_COLS = ("frames", "shots_near", "shots_mid", "shots_far", "hits_near", "hits_mid", "hits_far",
             "hand_near", "hand_mid", "hand_far", "hand_view_near", "hand_view_mid", "hand_view_far", "pay_got", "pay_lost")
# ZOOM_PERCEPT (v0.3.8, the zoom check of 2026-10-19; a PLAY_VAR, 0 = off): zoomed as a person is. His hand noise already
#              shrinks with the zoom (MOTOR_NOISE on the zoomed movement, MOTOR_BASE and TURN_CAP times ZOOM); two things
#              did not: (1) the sight error PERCEPT_SIGMA (degrees) is ZOOM as large while zoomed (the target is drawn
#              1/ZOOM = 2.5 times larger: the gap between crosshair and target is judged as well in screen terms; the
#              flinch is not changed); (2) the faster follow of small corrections (MOUSE_SMOOTH_FINE) is for hand
#              movements up to 1 degree unzoomed (in view degrees: up to ZOOM degrees while zoomed), not view movements
#              up to 1 degree. The game: the owner's cg_zoomfov 42 against cg_fov 103 (0.41) with cg_zoomScaling 1 (the
#              mouse turns the view by the same ratio) is ZOOM = 0.4.
ZOOM_PERCEPT = True
TRAIL_RELOAD = S.TRAIL_RELOAD
RAIM_BELIEF = S.RAIM_BELIEF
SIGHT24_G = S.SIGHT24_G
LEGS_RLD_G = S.LEGS_RLD_G
HOLD_HUNT, HOLD_HUNT_P = 10.0, 0.6                         # the holder after a frag: seconds he looks for him, and how often
WATCH_SECS = 25.0                                         # the watcher keeps a post this long
LOB_PG_NEAR, LOB_PG_FAR = 150.0, 1000.0                    # ... and in a fight it holds the plasma gun at these distances
LOB_AHEAD, LOB_PG_ETA, LOB_GL_ETA = 3.2, 1.0, (1.6, 3.0)   # the lobber: seconds of the other one's way he looks along; he fires plasma at an
#   exit when the other one is under LOB_PG_ETA from coming out of it, a grenade when LOB_GL_ETA away (its fuse is 2.5 s)
TRICK_P = np.zeros(3)                                     # of the item runner's rounds, the shares with the holder, the lobber, the watcher
for part_ in (S.TRICK_P).split(","):
    if ":" in part_:
        TRICK_P[("holder", "lobber", "watcher").index(part_.split(":")[0].strip())] = float(part_.split(":")[1])
P_NOISE[HOLDER:WATCHER + 1] = S.TRICK_NOISE                # their aim: degrees of noise a frame
HOLD_STACK = S.HOLD_STACK   # the share of his rounds the holder starts ahead (100 armor, the big weapons)
STACK_KEYS = S.STACK_KEYS
#   BLIND_RULE=1  shots with no enemy seen or heard for a second (owner, 2026-10-09). Until v13 every frame of fire then cost
#                 BLIND_FIRE_COST, whatever the weapon: a rocket held down blind cost 19 points of damage, and he fired
#                 blind in 0.0% of his frames where the pros with the launcher fire 22 to 40% of the time. Now:
#                 plasma and grenades are free ("no opportunity cost": zoning). A rocket is free when it is a rocket jump
#                 (lands within BLIND_JUMP units of him), lands within BLIND_NEAR units of where he thinks the enemy is
#                 (the last place seen or heard plus up to a second of the movement last seen: "leading the shots will
#                 likely go outside that"), or lands on a way the enemy is likely to take from there, toward him or toward
#                 a big item, at a point the enemy can have reached by the time it lands; any other rocket ("firing them
#                 at nonsense") costs BLIND_RL_DMG points of damage. Machine gun, shotgun, lightning and rail keep the
#                 cost per frame, but not in the first PREFIRE_T seconds while the crosshair is within PREFIRE_R units of
#                 where the enemy must be ("a small radius for allowance of prefire for hitscan weapons").
BLIND_RULE = S.BLIND_RULE
BLIND_NEAR, BLIND_JUMP, BLIND_WAY_R, BLIND_SLACK, BLIND_RL_DMG = 600.0, 100.0, 200.0, 1.0, 6.0
BLIND_RL_DMG = S.BLIND_RL_DMG      # (owner, 2026-10-11: more forgiving: 3)
# BLIND_PLACES=<radius>: a rocket with no enemy in view is free as well when it lands within that many units of one of the
# places the pros' blind shots land on this map (sim/pro_places/<map>.json: the 24 heaviest, from 4,085 demos). The pros
# fire half their rockets with nobody in view, 4.5 a minute; he fired 0.001.
BLIND_PLACES = S.BLIND_PLACES
PREFIRE_R, PREFIRE_T = 150.0, 1.5
LAVA_DMG, SLIME_DMG, LAVA_TICK = 30.0, 10.0, 0.5
C_LAVA, C_SLIME, C_WATER = 8, 16, 32                       # brush contents
PRO_JUMP_AT = S.PRO_JUMP_AT
CONTEST_T = (4.0, 8.0)
SHOT_DMG = W_DMG * np.where(np.arange(NW) == SG, SG_PELLETS, 1).astype(np.float32)     # a whole shot's damage
SHOT_UNIT = np.array([10, 10, 100, 100, 10, 10, 50, 50, 1], np.float32)                # one pickup's worth (the spawn's bullets)
BELIEF_SEE = 1500.0                                    # an item's place is seen up to this far (as the item inputs)
PRO_RL_EDGE = 1.5
STACK_TEACH_QUIET = 1.5
INTENT_HOLD = S.INTENT_HOLD     # (v11: longer, with a release when the item is gone, see intend)
INTENT_VALUE = (0.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.5, 0.5, 0.0) + (0.0,) * 8     # (the enemy, a holding place: no pay for the way)
                                                       # trips ending in death the long ones (mega, red) lost money and he chose the
                                                       # launcher 92% of the time (v9 night, 2026-10-07). Now only a trip given up is clawed back (owner)
ACTION_DIMS = (3, 3, 3, len(TURN), len(PITCH), 2, 1 + NW, 2, 2, 2, len(INTENTS), 2, N_WAYS)  # ..., walk, zoom, lift the mouse, intention, his legs (LEGS), his way (WAYS)
assert len(ACTION_DIMS) == WAY_HEAD + 1
KA_HEAD = len(ACTION_DIMS)                             # (LEGS_KEYS_ADD) the first of his five choices "my legs' / mine" on his legs
N_WALL, N_FLOOR, N_PROJ = 16, 8, 2
# (the frame budget, 2026-10-29) tables observe() used to build every frame: the same numbers, made once (read only)
_EYE4, _EYE_NW, _EYE_INT = np.eye(4, dtype=np.float32), np.eye(NW, dtype=np.float32), np.eye(len(INTENTS), dtype=np.float32)
_PROJ_RAD = None                                             # (made below P_RADIUS: the splash radius by weapon, 1 for the others)
_WALL_A = (np.linspace(0, 2 * np.pi, N_WALL, endpoint=False) + np.pi) % (2 * np.pi) - np.pi
WALL_SEEN = [0, 1, 2, 14, 15]                               # the wall rays his inputs read: 0, 22.5, 45, 315 and 337.5 deg (the
#                                                             others lie outside his field of view; all 16 feed his legs' inputs)
_FLOOR_A = (np.linspace(0, 2 * np.pi, N_FLOOR, endpoint=False) + np.pi) % (2 * np.pi) - np.pi
_HAZ_A = np.linspace(0, 2 * np.pi, 8, endpoint=False)
_HAZ_COS, _HAZ_SIN, _HAZ_SEE = np.cos(_HAZ_A), np.sin(_HAZ_A), np.abs((_HAZ_A + np.pi) % (2 * np.pi) - np.pi)
for _t in (_EYE4, _EYE_NW, _EYE_INT, _WALL_A, _FLOOR_A, _HAZ_A, _HAZ_COS, _HAZ_SIN, _HAZ_SEE):
    _t.flags.writeable = False
SLOTS = ("MH", "RA", "RL", "RG", "LG", "SG", "GL", "PG", "HMG")   # nearest item of each kind is an input
# whether a slot's "the map has one" input is made: the mega, the red armor, the rocket, lightning and grenade launchers are on
# every one of the ten maps (that input is always 1 there, and list 30c does not hold it)
SLOT_EXISTS = tuple(k_ not in ("MH", "RA", "RL", "LG", "GL") for k_ in SLOTS)
MEM_COLS = np.array([0, 1] + [2 + int(w) for w in OBS_W])  # the columns of e_got that are inputs (the group "memory")
# Fight inputs (2026-10-05), appended after everything else:
#   enemy shots he saw or heard: firing right now 1, time since the last one 2, which weapon it was 9 (every weapon
#     has its own sound), how long until that weapon can fire again 1, whether he saw it or only heard it 1   = 14
#   the line of the enemy's last bullet, rail or lightning shot, while it is on screen (nearest point of it,
#     relative to him) 3 + a flag that fades with the trail 1                                             = 4
#   the enemy in view: crouched 1, in the air 1                                                           = 2
#   his own hand: the keys in effect 3, the budget of key actions 1, which fingers are free 5              = 9
#   his right hand: zoomed 1, fire finger free 1, zoom finger free 1                                       = 3
#   the enemy's pain sound when he is hit within earshot: which of the four (it depends on his health: under 25,
#     under 50, under 75, above) 4, fading 1. The only clue to the enemy's health; his health itself is never an input. = 5
# Memory aids (2026-10-05, B-90: things a player keeps in his head), appended after the fight inputs:
#   the mega health and the red armor: known to have been taken (he took it or heard it taken) 1, and how long ago
#     as a share of its timer (35 s, 25 s) 1, for each: 4
#   what the enemy is known to have since his last death: mega 1, red armor 1 (heard or seen taken), each weapon
#     seen in his hands 9: 11
#   seconds since his own respawn 1; the enemy's last death known 1 and how long ago 1: 3
#   his own focus (see FOCUS_SECS): 1
# Routes (2026-10-06): the way to the mega health, the red armor and the three main weapons along the floor, as a
# player who knows the map has it: seconds of travel 1, and where the next step of the way lies 3, for each. The
# straight line he had before points through walls, and to the red armor of arena1 across a drop that kills.
ROUTE_ITEMS = ("MH", "RA", "RL", "RG", "LG", "YA", "YA2")
N_ROUTE = len(ROUTE_ITEMS)                               # v8: seconds only; the chosen route has its direction
# The mouse pad (2026-10-06): the view is turned by a mouse on a pad of finite width. PAD_DEG degrees of turning
# take the hand from one edge to the other; at the edge it cannot turn further that way: the mouse has to be lifted
# and set back in the middle, PAD_LIFT frames during which the view does not move. He can also lift it himself in
# a quiet moment (action "lift"). Set from the owner's sessions: longest one-way turn 219 degrees (99 in 100 under
# 170), pauses inside long turns 125 ms. Inputs: where the hand is on the pad (-1 to 1), mouse in the air: 2
PAD_DEG, PAD_LIFT = S.PAD_DEG, 5
# Hearing (2026-10-06): in the game a sound tells where it comes from, whether it is above or below, and whether
# its maker is coming or going. For the nearest enemy heard (running steps, jumps and landings, shots, within
# EAR_RANGE; no line of sight needed): just heard 1, fading 1, direction 2 (sin, cos against his view), above or
# below 1, loudness 1, closing or receding 1: 7. Direction and height are rough (EAR_NOISE degrees, 40 units).
# A railgun or a lightning gun in an enemy's hands hums: heard within HUM_RANGE even when he stands still and does not
# fire, and the hum tells which of the two it is: 2 more inputs.
EAR_RANGE, EAR_NOISE, HUM_RANGE = 1000.0, 10.0, 500.0
# The game's rules for hearing and for a respawn (B-270, 2026-10-19; docs/v0.4/FIDELITY_AUDIT.md gaps 3, 4 and 9). All off
# by default; off, the simulator is what it was (fixed runs of the trainer's workers, bit for bit).
#   HEAR_QL=1        (a PLAY_VAR) a sound is heard only where the game sends it: a Quake 3 / Quake Live server sends a client
#                    an entity, and so its events (steps, jumps, shots, pickups, pain), only when the entity's box touches a
#                    cluster in the potentially-visible set (PVS) of the client's eye (sim/pvs.py reads it from the map's
#                    .bsp). Checked on the pros' own demos (twelve maps, 6.8 million frames): when the server sent the enemy
#                    his box was in the PVS on 99.3% of the frames; in the gaps when it did not, 9% (places guessed between
#                    two sightings). The spheres (EAR_RANGE, HEAR_EVT, HEAR, HUM_RANGE) stay as the reach;
#                    a sound outside the PVS is silent, however near (within 1,000 units, 27% of the pros' frames and 31%
#                    on our servers' duels are walled off; Lost World 56%). A death is known to every other player (the obituary is a broadcast
#                    event). An item's sounds (taken, back) are tested at the item's place.
#   HEAR_QL_RANGE=u  (a PLAY_VAR, with HEAR_QL) every sphere becomes u units (Quake 3's client: the volume falls to nothing at
#                    1,330 units; Quake Live's client is closed). 0 (the default): the simulator's spheres.
#   RESPAWN_QL=s     (a PLAY_VAR; 1 = 2.1 s) a player killed in a fight round (not an item run, a jump run, a drill or the
#                    lab) is out of play for s seconds before he is back at a spawn point: not seen, not heard, not hurt
#                    (a shot or a rocket stops on his body and does nothing), takes nothing, presses nothing (keys, mouse,
#                    trigger and weapon key have no effect; his view stays where it was). His inputs go on from where his
#                    body lies, with the dead flag on, as a game server's plugin shows him while dead. The spawn point is
#                    chosen at the wait's end by the enemy's place then (_spawn's rule, the far half from the enemy, which
#                    fits the pros' respawns best). Measured (the pros' demos, twelve maps, and our servers): the game lets a
#                    player back 2.1 s after his death at the earliest and forces it at 4.5 s; Bobby taps fire and is
#                    back in 2.1 to 2.4 s (median 2.125). Pay unchanged: the death costs what it did, the wait pays nothing.
#                    Counters: rsp_waits (deaths that waited), rsp_wait_frames (player-frames out of play).
HEAR_QL = True
RESPAWN_QL = S.RESPAWN_QL
RESPAWN_QL_FRAMES = int(round((2.1) / DT))
# More of what a player sees and remembers (2026-10-06, after an audit of the inputs):
#   hazards: 8 directions round him at 96 and at 224 units, is the floor there lava (hurts) 16, a deadly drop 16.
#     Only inside his field of view, like the floor readings. Before, a deadly drop read like any ledge.
#   the enemy's last known speed and heading, kept for 5 s after he is lost from view: 3
#   where the nearest jump pad lands: 3
#   his own two nearest projectiles in flight: place 3, speed 3, kind 3, each: 18
HAZ_DIST = (96.0, 224.0)
# A denser picture of the view (an experiment, off unless the environment variable DENSE_VIEW is 1): 9 x 5 distances
# across his view where the standard picture has 5 x 3, for reading cover, doorways and corners. Not in any run yet.
DENSE_YAW, DENSE_PITCH = np.radians(np.linspace(-48, 48, 9)), np.radians(np.linspace(-30, 30, 5))
# The intention as an input (see INTENTS): the chosen way's seconds 1, next step 3, the item up 1, seconds until it
# comes back 1, which intention 6, seconds since chosen 1; and the map cells (v8): the 64-unit cell of the map he
# stands in and the one the enemy was last known in, as numbers for a learned table (the network keeps 16 learned
# numbers per cell: what that place is like). 0 = unknown. Always the last two inputs (CELL_COLS).
# (v9, 2026-10-06) The two cell numbers are replaced by what the map reader says about the two cells (16 numbers each,
# sim/map_reader.py, cached per map in data/maps/cells_<map>.npy; zeros without the file). Also new: item respawn
# sounds (mega, red, a weapon, a small health or armor came back within earshot: 4) and the four nearest spawn
# points (where he is from each: 12).
MAX_CELLS, CELL_SIZE = 16384, 64.0                        # enough cells for the big maps (v9; the table is a file, not weights)
# His belief of the enemy (v0.2, 2026-10-11), kept by _v02_update (game/inputs_groups.py) and read by the groups "game left and his
# noise", "his place on the map", "what he knows of the enemy", "since he took each item" and the teacher's "blind-shot places"
# (game/inputs_declared.py says what each input holds). A sighting reaches it as late as it can reach the other inputs (his
# reaction time, and a frame for a used-up focus). What step() keeps for it, and a game server's plugin must (it calls observe()
# only): note_noise(), note_take(), the reset at a round's start (_v02_round), v02_left; hear(), _hear(), note_death() and
# _fresh() do their part themselves.
V02_SLOTS, V02_PF = 8, 9                                   # the blind-shot places: slots, and each one's inputs
V02_ITEMS = len(SLOTS) + N_XITEMS                          # the items whose "since he took it" is an input
V02_KNOWN, V02_BY_KNOWN, V02_LOUD_T, V02_LOUD_EVT = 20.0, 3.0, 3.0, 8.0
V02_SEE_EVERY, V02_SEE_TOL, V02_SEE_LIFT, V02_WAY_MAX = 8, 24.0, 8.0, 15.0
# Stage B part 2: the holding places' inputs (the teacher's group "holding places"), always there (zeros on a map without sim/pro_holds/<map>.json; the same with
# TARGETS on or off, but for "his target"). For each of the map's eight holding places, in the file's order (slot j is
# the intention "place j"), B2_F numbers: where it is in his own frame (forward, left, up) / 1500; the way to it in
# seconds along the walking map / 15, capped at 1 (1 = none; the table of the belief's ways); the pros' share of holds
# there, per cent / 10, capped at 1; how a pro seen standing there fares against what his stack would give anywhere /
# 0.3, between -1 and 1; that it is his target now; that the slot holds a place.
B2_F = 7


__all__ = [_k for _k in dir() if not _k.startswith("__")]
