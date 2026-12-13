"""(carry stage 4) the game's shared names, part game_base2: lines 1301 to 2590 of the module as it stood before the split."""
from game_base1 import *  # noqa: F401,F403  (the files before this one, in order)
JUMP_PAST_PICK = S.JUMP_PAST_PICK
#   JUMP_KEEP_CLOSED=1 (the owner, 2026-10-21: "if a jump is failing in games remove that route from the games and put it back in
#                 the trainer") JUMP_W_DROP drops only the jumps open in games (JUMP_OPEN) and the stuck spots: a jump closed in
#                 games is practised whatever his success in the runs. A training switch.
#   JUMP_VARY=1   (the owner, 2026-10-21: "make sure there's enough variance in position, look dir, speed, etc. for the jump
#                 practice that he's learning generally how to make the jump") far starts at 220-420 u/s (not 300) and +-12 deg
#                 off the way; near starts half the time already moving (0-350 u/s, +-15 deg); a pro's run-up start +-8 u in
#                 place, +-8 deg and 0.9-1.1x in speed, +-20 deg in view. (Start spots were already many nodes along the way,
#                 the view +-40 deg.) A training switch.
JUMP_KEEP_CLOSED = S.JUMP_KEEP_CLOSED
#   JUMP_W_CAP=<share> (2026-10-21: Blood Run's id 2, made ~1%, took two thirds of the map's tries once the others passed
#                 JUMP_W_DROP) no one jump gets more than this share of a map's jump-run draws (when enough jumps are drawn
#                 for it to be possible). 0: off. A training switch.
JUMP_W_CAP = S.JUMP_W_CAP
JUMP_VARY = S.JUMP_VARY
#   JUMP_SOLID_FIX=1 (2026-10-21: Aerowalk's jump 4 had one start spot and the player box was inside solid there: 20 of 20 tries
#                 stood still; ~60 spots on nine maps were inside solid) a jump run's start spots (near and far) where the player
#                 box is in something solid are left out; an entry left with none is moved to the nearest free spot (up to 32 u
#                 up, 16 u aside, with a floor under it), or dropped. A training switch.
JUMP_SOLID_FIX = S.JUMP_SOLID_FIX
#   JUMP_OVER_ANY=1 (the owner, 2026-10-21, on the video: Sinister 26 and Toxicity 10 "made it though and you marked it as a miss")
#                 a try is over the jump when he touches the floor (or hops off it) within 110 u of its landing, no more than 40 u
#                 below it (not in the air: a jump short passes near it), from a flight that left the floor at least 60% of the gap's length
#                 from the landing and no more than 48 u below the lower of take-off and landing: his own take-off counts, not
#                 only the pros'; a walk round does not (it touches the floor near the landing). A training switch.
#                 =2 (2026-10-21 evening: =1 counted hops onto the landing from beyond it and hops on a lower floor at its height:
#                 Battleforged 3, Hektik 15, Aerowalk 17) the flight must leave the floor on the take-off's side (at least half the gap
#                 back along the landing-to-take-off line) and within 48 u of the take-off's height; the landing ring is 128 u; and this
#                 is the only rule (the old one, "at the take-off once, at the landing later", counted walks round: Hektik 15).
#                 =3 (the owner, 2026-10-21, on Sinister 29: "attempt 3 is not really a success he lucked into it": a run-off dropped
#                 onto the floor 122 u short) as =2, and where he comes down must be at least the gap less 64 u along the line from
#                 the take-off to the landing (horizontal: dot(p - A, unit(B - A)) >= gap - 64): a drop short of it, inside the
#                 ring, is not over.
JUMP_OVER_ANY = S.JUMP_OVER_ANY
#   JUMP_RUNUP=<u/s> (the owner, 2026-10-21: Campgrounds' bridge-to-rail jump "is basically never going to work, you need two
#                 hops"; "aerowalk red armor is easier with two hops") the jumps whose take-off needs this speed or more (the pros'
#                 'need') begin their near tries JUMP_RUNUP_LO to JUMP_RUNUP_HI seconds of way back, moving along the way (220-420
#                 u/s), room for a hop or two; for every jump: near start spots within 40 u of the take-off (on its lip: Toxicity 7
#                 slid off every try) are left out (the run-up spots instead when none is left), and an entry with no far spots
#                 gets them from every way that has the jump first (not only the ways to the nearest item: Cure 8, Blood Run 2).
#                 0: off. A training switch.
JUMP_RUNUP = S.JUMP_RUNUP
JUMP_RUNUP_LO = S.JUMP_RUNUP_LO
JUMP_RUNUP_HI = S.JUMP_RUNUP_HI
#   PRO_JSTART_MAXLEAD=<frames> (PRO_JSTART_P) the pros' run-up states used: up to this many frames before their take-off
#                 (the files hold 8 to 80; 40 = what was used before 2026-10-21 evening; 80: two seconds, their hops included).
PRO_JSTART_MAXLEAD = S.PRO_JSTART_MAXLEAD
STUCK_FILE = os.path.join(_paths.SIM, "stuck_starts.json")
STUCK_ESC = S.STUCK_ESC
JUMP_FAR_P = S.JUMP_FAR_P
JUMP_FAR_LO = S.JUMP_FAR_LO
JUMP_FAR_HI = S.JUMP_FAR_HI
JUMP_FAR_SPEED = S.JUMP_FAR_SPEED
JUMP_FAR_COLS = ("near tries", "near over", "far tries", "far over")
assert 0.0 <= JUMP_FAR_P <= 1.0 and 0.0 < JUMP_W_FLOOR <= 1.0 and JUMP_W_HALF > 0 and JUMP_FAR_HI > JUMP_FAR_LO
#   JUMP_OPEN     "aerowalk:1;bloodrun:1,26": per map, the jumps (their numbers in its list) that his ways take in games and
#                 item runs too: the inputs of his way, its pay, the item rule and the item runs' targets follow the
#                 walking map with those jumps (route_o). Scripted players keep the walking map's ways. A jump is opened
#                 when he is measured to make it in jump runs (tools/jump_check.py, the trainer's v15.jumps).
JUMP_OPEN = S.JUMP_OPEN
# Rocket jump runs (B-252, 2026-10-16; sim/rocket_jumps.py), all off by default (with them off the simulator is v0.3.1's,
# by fixed runs). Meant with RL_QL=1 and the physics switches (QL_FLOAT, QL_FWD, QL_LAND, QL_JUMP): v0.3's rockets jump
# 60 units too low (RESULTS 2026-10-15 21:25).
#   RJ_RUN_P      the share of the playing time in rocket jump runs (beside ITEM_RUN_P and JUMP_RUN_P, from the same
#                 draw): he is put 30 to 90 units of way (RJ_BACK) before the take-off of one of the pros' rocket jumps on the map
#                 (docs/pro_rocket_jumps.json; every link as often as any other), facing its landing, with the machine gun
#                 and the rocket launcher in his hand (RJ_AMMO rockets) and the pros' health and armor at that take-off
#                 (their median; sim/rocket_jumps.stack). His target is the landing: his way's inputs lead there through
#                 the link (the five jump inputs show it as a jump ahead that needs no speed, N_JUMP). He ARRIVES when he
#                 comes down within 110 units of the landing from a flight of 8 frames or more that passed the take-off (120
#                 units about it, on the floor or in the air): paid RJ_ARRIVE, once, the next try at once. Nothing is paid for the way,
#                 for speed, or for a near miss (the owner, 2026-10-10: "the pros' take-off and landing places only count");
#                 the health a rocket costs him is priced as in games (damage taken). A try ends without pay when he stands
#                 on the floor outside the take-off and away from the landing after having been at the take-off, when he
#                 dies, or after RJ_TRY seconds plus the flight's. His legs (LEGS) and the movement and walking teachers are
#                 silent in these runs: his own keys, view and trigger move him. Counted: stats["rj_tries"],
#                 stats["rj_over"] (per link of the map, its number in the list less one), stats["rj_frames"],
#                 stats["rj_shots"] (rockets he fired in them).
#   RJ_LOOK_P     the share of the tries that begin with his view already down at the pros' look-down of that link
#                 (their median, within 5 degrees): the jump and the shot still his (the proposal's first rung). 0: level.
#   RJ_CLEARED=1  the runs and RJ_OPEN take only the rocket jumps that tools/rj_check.py clear found a scripted player with
#                 the right keys to clear in this simulator (sim/rj_clear.json: 77 of the 174 on the walking maps, 2026-10-16):
#                 a run must not ask for what cannot be done (Aerowalk's red armor in v14)
#   RJ_BACK       "30,90": a try begins this many units of way (the walking map's, to the take-off) before the take-off;
#                 "200,600" gives room for a run-up or a strafe jump in (the check: tools/rj_check.py clear)
#   RJ_ARRIVE     the pay for an arrival (default 0.5: an item run's or a jump run's arrival, RUN_ARRIVE)
#   RJ_OPEN       "bloodrun:1,3;aerowalk:all": per map, the rocket jumps (numbers in its list) his ways in games and item
#                 runs take while he holds the rocket launcher with a rocket and RJ_OPEN_HP or more of health and armor:
#                 his way's inputs and its pay follow those ways (the item rule, the item runs' targets and the scripted
#                 players keep theirs). A link costs its flight's seconds plus RJ_OPEN_COST (the health and the rocket).
#                 Open a link only when he is measured to make it in the runs (stats["rj_over"]): a way that names what he
#                 cannot do costs a map (Aerowalk in v14).
RJ_RUN_P = S.RJ_RUN_P
RJ_LOOK_P = S.RJ_LOOK_P
RJ_ARRIVE = S.RJ_ARRIVE
RJ_AMMO = S.RJ_AMMO
RJ_TRY = S.RJ_TRY
RJ_OPEN = S.RJ_OPEN
RJ_OPEN_COST = S.RJ_OPEN_COST
RJ_OPEN_HP = S.RJ_OPEN_HP
RJ_BACK = tuple(float(x_) for x_ in S.RJ_BACK)   # units of way before the take-off a try begins (from, to)
RJ_EDGE, RJ_LAND = 120.0, 110.0                       # (the take-off's reach about it, the landing's: as the jump runs')
#   RJ_ONLY       "aerowalk:1" (the owner, 2026-10-23: rocket jump practice for Aerowalk's red armor only): per map the rocket
#                 jumps (numbers in its list) the runs may take; the runs are on those maps only (on the others a draw that
#                 would be a rocket jump run is what it would be without them), within RJ_CLEARED's list when that is on. With
#                 it set the runs' ways are built at the start even at RJ_RUN_P=0, so that RJ_RUN_P can be opened from 0 by
#                 live_settings.env (the trainer's LS_SPEC). RJ_OPEN is not limited by it. Unset: as before
#   RJ_FROM_JUMP=1 (the owner, 2026-10-23: rocket jumps are part of the 10% of advanced movement): on a map with rocket
#                 jump runs their share comes out of JUMP_RUN_P's (jump runs at JUMP_RUN_P - RJ_RUN_P, at least 0), so the runs
#                 together stay at JUMP_RUN_P; on a map without them the jump runs keep JUMP_RUN_P. Off: on top, as before
RJ_ONLY = S.RJ_ONLY
RJ_FROM_JUMP = S.RJ_FROM_JUMP
#   RJ_LOOK_CLEAR=1 (2026-10-23): RJ_LOOK_P's look-down is the pitch of the execution that cleared the link in this
#                 simulator (sim/rj_clear.json "first": Aerowalk 1 at 70 degrees), not the pros' median (47 there, which does
#                 not clear it in the run's physics); a link with no such entry keeps the pros'. Off: the pros', as before
RJ_LOOK_CLEAR = S.RJ_LOOK_CLEAR
#   RJ_TEACH=1    (the owner, 2026-10-23: a lesson on the moment of the jump only) step() gives info["rj_lab"]: per player 1
#                 where the label says "jump and fire now" for his NEXT frame, 0 elsewhere (int8). Given only in a rocket jump
#                 run (RJ_RUN_P), alive and his own (no script), on the floor within RJ_TEACH_R units (horizontally; 30 in
#                 height) of the try's take-off, the rocket launcher in hand with a rocket and ready to fire by the next frame,
#                 his view RJ_TEACH_PITCH degrees or more down. Labels only: where he stands, how he looks and his air steering
#                 stay his own, the pay is unchanged (the landing only). The trainer's --rj-teach (live RJ_TEACH_W) grades his
#                 vertical key (jump) and his trigger toward it, each on the frames it is read. Off: no label, nothing else
#                 changes (the label is never an input and draws nothing from the random stream)
RJ_TEACH = S.RJ_TEACH
RJ_TEACH_R = S.RJ_TEACH_R
RJ_TEACH_PITCH = S.RJ_TEACH_PITCH
#   LEVEL_PULL=x  (B-275, v0.4.3; a PLAY_VAR and a live name) the view's pull toward level: with no enemy in view his pitch is
#                 times x every frame (env.level reads it; 1.0 = no pull). Unset: 0.95, the pull of 2026-10-03 exactly. The
#                 phase-out 0.95 -> 0.98 -> 0.99 -> 0.995 -> 1.0 by the run's live.json; the checkpoint's env_vars carry it
#                 (the trainer's environment), sim/export_duel.py writes it and the plugins set it before loading the simulator.
LEVEL_PULL = S.LEVEL_PULL
if not 0.0 <= LEVEL_PULL <= 1.0:
    raise ValueError("LEVEL_PULL must be within 0 .. 1")
#   RJ_COPY=1     (the owner, 2026-10-23, "option 1": "one route that works that he has to use when he wants to get there") the
#                 whole route as a lesson: step() gives info["rj_copy"], per player and output (int8, -1 = no label) the scripted
#                 runner's choice for his NEXT frame in a rocket jump run (RJ_RUN_P), from the try's start to its landing: his
#                 forward, side and vertical keys, the view's turn and pitch commands, the trigger, the weapon key (keep with the
#                 launcher in hand, else the launcher), walk (on his way to the take-off) and zoom (off). The runner is the execution that cleared Aerowalk's
#                 red armor (sim/rj_clear.json "first": standing at the take-off, the view down at 70 degrees toward the landing,
#                 jump and fire on the same frame, forward held in the air), run as a policy on his state as the frame ends,
#                 never a tape: facing the jump (the take-off toward the landing), he steps to the take-off with the keys
#                 (aiming where his speed would stop him, Quake's friction), brings the view to the jump's yaw and RJ_COPY_PITCH
#                 down with commands chosen through his own mouse (the smoothing, the flick cap, HAND_BAND's low-pass and the
#                 ease toward level, a few frames ahead), and on the floor within RJ_COPY_R of the take-off, slower than
#                 RJ_COPY_V, the view within RJ_COPY_YAW of the jump's yaw and RJ_COPY_PTOL of its pitch and the launcher ready
#                 by the next frame: jump and fire; in the air from the take-off: forward, nothing else (a shot not yet fired:
#                 fire within RJ_COPY_LATE frames of leaving the floor). The finger limits, the key rate and the mouse act on
#                 the labels as on his own choices (a player who presses the labels is held to his hands: tools/rj_copy_check.py).
#                 Silent: not in a try, dead, a scripted seat, 40 units or more below the take-off (fallen off), more than
#                 RJ_COPY_FAR from it, or in the air without having left from it. Labels only, never an input, no draw from the
#                 random stream; the pay is unchanged. Counted (his counted seats): stats["rj_copy"] = [labelled frames, tries
#                 ended, arrived, died, health and armor lost in them, tries that lost RJ_COPY_BIG or more]. The trainer's
#                 --rj-copy (live RJ_COPY_W). Meant with RJ_LOOK_FREE=1 (the pupil test, 2026-10-23: 80% of tries over with it,
#                 50% with the ease toward level). Off: no label, nothing else changes
RJ_COPY = False
RJC_HEADS = 9                                          # (RJ_COPY) the outputs labelled: keys 0-2, turn 3, pitch 4, fire 5, weapon 6, walk 7, zoom 8


RJ_ONLY_MAP = {}
for part_ in RJ_ONLY.split(";"):
    if ":" in part_:
        RJ_ONLY_MAP[part_.split(":")[0].strip()] = {int(x_) for x_ in part_.split(":")[1].split(",") if x_.strip()}
#   RL_QL=1       rockets as measured in the game on 2026-10-15 (plugins/rjlab.py: 600 scripted rocket jumps on the test map
#                 and Blood Run; B-252): a rocket leaves on the frame of the command (not one frame after it), from the
#                 muzzle at the first of the frame's three moves (eye RL_EYE above his origin, 14 units ahead, cut to
#                 whole units as in Quake 3) and is RL_AHEAD units further on at that frame's end (the game's prestep); its
#                 blast point is cut to whole units toward where it came from; splash reaches a player's box grown by
#                 RL_BOX a side (fitted: 0.5 best, Quake 3's absmin / absmax are grown by 1), with no SPLASH_NEAR; RL_EYE
#                 and RL_AHEAD fitted too, on his own rockets and on weaponlab's rockets at the floor before another (26 is
#                 Quake 3's view height); damage in whole points as Quake 3 counts
#                 them (84 x falloff cut, halved and cut on oneself, at least 1); the push is 5 u/s per point of 100 x
#                 falloff times 1.1 on oneself and 0.9 on others (the game's: 550 u/s at a rocket at one's own feet, 450 at
#                 another's). Checked on others with weaponlab's rockets at the floor 0 to 140 units before a player
#                 (data/weaponlab2, 2026-10-07): within 2 to 6 points; weaponlab aimed from the placed height, 2 units
#                 above the resting eye, so its 'splash acts 20 units closer' (SPLASH_NEAR) was its own aim.
#                 Off: the simulator is v0.3's.
RL_QL = True
RL_EYE, RL_AHEAD, RL_BOX, RL_KNOCK_BASE, RL_KNOCK_SELF, RL_KNOCK_OTHER = 26.5, 41.0, 0.5, 100.0, 1.1, 0.9
# (MISSILE_POINT with RL_QL) RL_QL's fitted numbers for a point: a box's trace met the floor about a unit sooner and blew
# up about a unit further from it, so the fit of 2026-10-15 is taken again on the same rjlab records (tools/rj_compare.py,
# the test map's 486 jumps and Blood Run's 90; branch v037-missile, 2026-10-19): the first stretch one unit longer (42;
# 41 put 22 blasts a frame late), the splash box grown 1.5 a side (Quake 3's absmin / absmax grow by 1: damage exact in
# 398 of 486 with 1, 410 with 1.5, as with the box and 0.5), the muzzle's height as before (26.5; 26: rise within 5% in
# 471 of 486 against 479)
RL_AHEAD_PT, RL_BOX_PT, RL_EYE_PT = 42.0, 1.5, RL_EYE
PLAYER_MASK = 0x2010001                                 # MASK_PLAYERSOLID (what a trace with mask=None stops at), for qsim_lines_m
START_GUN_P = S.START_GUN_P
#   START_GUN_W   "rl:0.5,pg:0.25,gl:0.25": which weapons those lives begin with and their shares, among the ones the map
#                 has (owner, 2026-10-10 17:35: rockets too, "50%/25%/25% rockets/plasma/grenades"). Unset: grenades and
#                 plasma evenly, as before.
START_GUN_W = {p_.split(":")[0].strip(): float(p_.split(":")[1]) for p_ in (S.START_GUN_W).split(",") if ":" in p_}
JUMP_TRY_SLACK = 4.0
# v14's own changes (the owner's calls of 2026-10-09, docs/MANIFEST_v14.md), each off by default:
#   SHOT_W        the shot's price by weapon, as multipliers of SHOT_COST, e.g. "rl:0.2,gl:0,pg:0" (rockets: "there should be
#                 an opportunity cost ... the cost can be very low"; plasma and grenades: "no opportunity cost").
#   TEACH_FREE=1  the weapon teacher is silent while he holds the shotgun, the grenade launcher or the plasma gun, and where
#                 its answer would be the machine gun while he owns one of those with ammo ("neutral *if* he switches to
#                 sg/plasma/grenade ... he can experiment with them"). Until v13 its label there was "switch", in every
#                 run since v10: 0.0% of his frags were with them.
#   SPEED_PAY     pay for covering his way fast ("320 -- 480 pay for speed bonus (flat above 480), it can be aggressive at
#                 first"): for every stretch of new ground on the way to his chosen item, by the speed he covers it at,
#                 nothing at SPEED_LO units a second, full from SPEED_HI on. The number is what a second at SPEED_HI straight
#                 along the way earns. Paid per stretch of ground and not per second, so a detour or a zigzag at speed earns
#                 nothing more and a way pays at most SPEED_PAY * 2/3 * its seconds however long he takes. In item runs, and
#                 in games with nobody seen for 1.5 s, where it counts as pay of the trip (a trip given up gives it back).
#                 In place of PACE_PAY, which paid 0.02 a player-minute.
SHOT_W = np.ones(NW, np.float32)
for part_ in (S.SHOT_W).split(","):
    if ":" in part_:
        SHOT_W[WEAPONS.index(part_.split(":")[0].strip())] = float(part_.split(":")[1])
SPEED_PAY = S.SPEED_PAY
SPEED_PAY_RUN = S.SPEED_PAY_RUN       # ... its number in item runs (the same unless given)
SPEED_LO, SPEED_HI = 320.0, 480.0
# AWARE_LOG=1   (2026-10-18, the owner: "anything to help us confirm that he's doing the things we want him to") measuring
#               only: counters of the awareness check (tools/awareness.py) in training, the counted seats in games (not runs):
#               moving (250 u/s and over) with the enemy alive and not in view, his yaw within 30 degrees of the believed
#               place (at most 5 s old) and of the true one; after a new enemy sound (none for 1 s before, not in view, not
#               already faced) the time until he faces it (0.1 s bins to 2 s, then never); his speed and take-offs in view,
#               unseen with the enemy near (heard within 2 s or believed within 700 units), unseen and far. Nothing is paid.
AWARE_LOG = S.AWARE_LOG
# v0.3.4 D: WALK_NO_JUMP=1 (a PLAY_VAR; the owner's hard rule of 2026-10-17: in the game a held walk key does not stop a
# jump, so walking means jump off): wherever his walk key is on as his hands and legs leave it, before the finger limits,
# his jump (the vertical key's 1) is let go. Counter: walk_jump (frames of policy seats with both asked, before the rule).
WALK_NO_JUMP = True
# v0.3.4 C: SOLO_SELF=1 (a training switch, not a PLAY_VAR: the trainer's --solo-self-drive sets it) in item runs and jump
# runs (run_k >= 0: no enemy) his legs do not carry him: he drives himself. The legs are still worked out as before (the
# simulator's random numbers are the same), only their choices are not taken there; the switch input reads "off" there.
SOLO_SELF = S.SOLO_SELF
# v0.3.5, one movement network step 6: NO_SWITCH=1 (a PLAY_VAR) retires the switch to his legs: it is read as "my own
# movement" for every seat on every frame (the output stays in ACTION_DIMS, so every other output's draw is as before);
# his own network always drives. The legs' network is still worked out by whoever feeds it (legs_prep) for the parts that
# read it (legs_door, the gate and its motor layer), never to move him.
NO_SWITCH = S.NO_SWITCH


def walk_no_jump(a):
    """(WALK_NO_JUMP) a [players, outputs], in place: where the walk key (7) is on, the jump (vertical key 1) let go.
    Returns the rows that had both."""
    if a.shape[1] <= 7:
        return np.zeros(len(a), bool)
    both = (a[:, 7] == 1) & (a[:, 2] == 1)
    a[both, 2] = 0
    return both


# KEY_SETS=1 (3.0c, qlbot2 docs/runs/3.0c/CARD.md "A locked finger"; the trainer's --key-sets 1 reads it; training only, not a PLAY_VAR; off:
#                nothing computed, the simulator as before to the bit): every frame limit_keys also gives key_set [players, 6], one bit mask
#                per key output of KEY_SET_OUTS (forward/back, strafe, jump/crouch, fire, the weapon key, walk): bit v set where drawing v
#                in place of his draw (his other outputs' draws as they were) would have played the same on that output. Every value is
#                tried through what turns a draw into a key (WALK_NO_JUMP, ZOOM_OFF, the request) and through the fingers' own code
#                (_fingers: the holds, the key budget, the weapon keys' hold, the fire finger's hold, the middle finger's let-go on a
#                reversal) from the state they acted from; the weapon key by the key pressed (drawing the weapon in hand presses none,
#                as drawing "none" does). A finger that cannot act: every value plays the same, the whole mask (no
#                choice was his: the trainer scores it log 1 and gives it no width bonus); a free finger: his own value alone (as
#                before). Needs KEY_EVERY 1 (every frame a reading of the left hand: the trainer's JUMP_EVERY codes are then 1 always).
#                (3.0d stage 2b) KEY_SETS is a per-player setting, a value a seat (game/game_seats.py; a seat with it off gets
#                his drawn value alone, every draw a choice); its condition on KEY_EVERY is checked a seat there.
KEY_SET_OUTS = (0, 1, 2, 5, 6, 7)


class _KeyState:
    """(KEY_SETS) a copy of the fingers' state as limit_keys hands it to _fingers (after the budget's refill and the left hand's
    holds counted on), tiled for the counterfactual draws"""
    NAMES = ("key_hold", "key_tok", "key_last", "walk_last", "fire_last", "mouse_hold", "zoom", "wkey_hold", "weapon",
             "fire_hold", "key_burst", "key_rate", "key_every",     # (these four: each seat's own, game_seats.py's properties)
             "has", "rsp_wait",                                     # (3.0e, card 18: what the weapon key plays, game/keys_will_play.py)
             "cool", "fire_cd", "ammo")                             # (3.0f, card 3c: a fire would leave, game/game_weapons.py fire_ready)

    def __init__(self, env, k, who):
        for nm_ in self.NAMES:
            v_ = getattr(env, nm_, None)
            setattr(self, nm_, None if v_ is None else np.array(v_, copy=True))

    def tile(self, k):
        for nm_ in self.NAMES:
            v_ = getattr(self, nm_)
            if v_ is not None:
                setattr(self, nm_, np.concatenate([v_] * k, 0))
HOP_GROUND, HOP_SLOW, HOP_GIVEN, HOP_VZ = 0.4, 250.0, 40.0, 400.0     # (a jump gives 275 upward, 385 soon after another; a pad more)
#   JUMP_COST=<c> (v0.3.9, live; the owner, 2026-10-21: "pay for hops that encourages NOT doing this [re-earning the 320->480 hop
#                 pay by starting new chains] and also not just spamming hop. He should use jumping to get placed quickly.
#                 Period.") a flat cost of c for every take-off of a network's seat (the take-off as HOP_CHAIN's, worked out on
#                 its own: the jump key down, off the floor, rising at a jump's speed, 100 < vz < HOP_VZ, from the floor or
#                 touching it inside the frame), alive, with no enemy in view (`visible`), in NORMAL rounds and item runs only
#                 (not jump runs, rocket jump runs, the test map's rooms). Not in r_long, nothing in `dealt`. With HOP_PAY and
#                 HOP_CHAIN off, jumping pays only through SPEED_PAY (speed over new ground on his way, not farmable), so a hop
#                 that does not buy speed is a small loss. Equilibrium: hop when it makes the way faster, not otherwise (each
#                 side alone pays its own; nothing passes between them: goal 1, speed and movement). With the enemy in view it
#                 costs nothing (the owner, 2026-10-19: few jumps in fights, his own choice there). 0: off. Counted:
#                 stats["jump_cost"] (JC_COLS, the counted seats).
JUMP_COST = S.JUMP_COST
# v0.3.7 (the owner's go of 2026-10-19), three switches, all off (or as today) by default:
#   JUMP_EVERY=<share> (a PLAY_VAR, live; 1 = always) the jump key read from his output on every frame (on that share of the
#                 frames between his hand's readings, drawn per seat and frame from a random stream of its own): his left hand
#                 still decides its other keys
#                 (forward and back, strafe, crouch, walk, the weapon key) once in KEY_EVERY frames, but whether the jump is
#                 down is taken from his vertical output (none, jump, crouch: "jump" or not) on every frame. Humans time a
#                 press to the millisecond; the finger limit is how often, not when: the thumb's FINGER_HOLD and the hand's
#                 KEY_RATE budget count every press and release as before. Crouch stays his hand's last reading (a jump asked
#                 in between wins, as in one reading). The trainer credits the vertical output on the hand's frames as
#                 before, and on the frames between for its jump bit alone (train_duel_rnn's JumpCat: the value 3 = "not
#                 jump"). Off: the 4-frame grid of v0.3.6 (he could not time a jump to a landing better than 0 to 3 frames).
#                 Set (any value, 0 too) it is on: a network trained on the grid has never been asked for its jump between the
#                 hand's readings (v0.3.6 read at JUMP_EVERY=1 pressed 44 times a minute instead of 24 and ran 6% slower,
#                 RESULTS 2026-10-19), so a run can start at a small share and raise it in live.json (B-265); at 0 everything
#                 is as off. key_jump [players]: this frame his jump was read between the hand's readings (the worker sends
#                 key_dec + 2 key_jump to the trainer). Counter: stats["jump_every"] (JE_COLS), the network's seats.
#   AUTO_HOP=0|1  (a PLAY_VAR, 1 = today) the movement code's pm_autoHop (qsim QL_PARAMS auto_hop): 1, a jump key held over a
#                 landing jumps again (the game's cg_autoHop 1); 0, a jump needs a new press (released and pressed again).
#                 sim/export_duel.py writes it into every policy.npz and the plugins put the bot's cg_autoHop to match.
#   HOP_CHAIN     (a pay; live, B-265; 0 = off) a chain of hops: jumps that each take off within HOP_CHAIN_MS of the last
#                 landing (any floor; a take-off as HOP_PAY's: the jump key down, rising at a jump's speed). A hop in a chain
#                 is paid when its take-off speed over the ground is at least the chain's best take-off so far less
#                 HOP_CHAIN_TOL (kept or gained); one that loses more ends the chain and begins a new one, unpaid. The pay of
#                 the k-th hop of a chain (k >= 2): HOP_CHAIN x min(HOP_CHAIN_CAP, 1 + HOP_CHAIN_STEP x (k - 2)) x
#                 clip((speed - SPEED_LO) / (SPEED_HI - SPEED_LO), 0, 1): 1, 1.5, 2, 2.5, 3 (the cap) for the 2nd to 6th
#                 hop, nothing for hopping under 320. The test is against the chain's running best, so speed lost and won
#                 back pays nothing more: a setback past the tolerance ends the chain and its multiplier. A chain also ends on
#                 the ground for longer than HOP_CHAIN_MS, with speed given in one frame (over HOP_GIVEN: a teleporter, a pad,
#                 a blast), at a death, and whenever the enemy is in his view (the awareness counters' notion: `visible`, or
#                 aimed at / acquired): the owner, 2026-10-19, "you really dont want to jump in fights it makes you easy to
#                 hit". A hop in view pays nothing, begins no chain and keeps none, so a chain cannot be carried through a
#                 fight for its multiplier: the pay is for traversal with the enemy unseen. Paid to the network's seats in
#                 games (under HOP_QUIET not where it silences HOP_PAY) and in item runs; not in jump runs and rocket jump
#                 runs, whose take-off is the pros' place and its approach, not a chain. Beside HOP_PAY, which pays the speed a
#                 chain gains above its best (at most 160 units' worth a chain): HOP_CHAIN pays each hop that keeps the speed, by
#                 the chain's length; on a gaining hop each pays its own part (the gain, the hop). HOP_CHAIN alone: HOP_PAY=0
#                 (both live). Not in r_long, nothing of it in `dealt`. Counters: stats["hop_chain"] (HC_COLS, then a
#                 histogram of the chains' lengths as they end, 1 to HC_BINS and over), the network's seats alive.
JE_ON = True     # (the machinery: the trainer's JumpCat, the codes sent with key_dec; JUMP_EVERY is always given now)
JUMP_EVERY = min(1.0, max(0.0, S.JUMP_EVERY))    # (the share; read at every frame: live)
AUTO_HOP = False
JE_COLS = ("frames_between", "presses_between", "presses_grid", "releases_between", "releases_grid")
HC_COLS = ("takeoffs", "starts", "gained", "kept", "lost", "paid", "pay", "kept_unpaid", "takeoffs_view", "ended_view", "frames_view", "frames")
#   GAME_P, LATE_P, WIN_PAY   stage B part 4 (docs/design/V02_STAGE_B.md; the owner, 2026-10-11: whole games "Yes", a frag
#                 paid by what it moves his chance of winning "yes", late-game rounds from drawn states "yes, up to 25%").
#                 Training switches, all off by default. Duels on a real map only: a group of more than two, the test
#                 map and the test rooms play as before.
#   GAME_P=<share>  that share of the games' playing time (the NORMAL rounds': not the one-weapon rounds, not the item
#                 runs and jump runs) is whole duel games: GAME_LEN seconds on one clock and one score. Nothing is put
#                 back in between: the items return on their own clocks, stacks, dropped weapons and what each player
#                 knows carry on; a death is a respawn at a spawn point with the game's spawn (no weapon in hand by
#                 START_GUN_P, no random stack, no spawn near an item or in front of the enemy). Both seats are networks
#                 (no scripted opponent) and no game starts as a race for an item. The score is the game's: a frag is a
#                 point, a death by his own hand or by the world takes one off him (the round score of today counts
#                 frags only). The game ends at the limit, to the frame, and only then is the round "done"; level at the
#                 limit is a draw (no overtime; counted). The clock input is the share of the game played (in a round it
#                 is seconds / 120, held at 2: it would stand still from 4:00 on), the "time left" input the share left.
#   WIN_PAY=1     in whole games and late rounds the flat pay for a frag (+1) and a death (-1) is not paid. Every frame
#                 pays the change in his chance of winning the game since the frame before, WIN_SCALE x (p - p before),
#                 p by his lead and the time left from sim/win_chance.json (tools/win_chance.py, the pros' games: the
#                 lead -10..10 by the time left in steps of 30 s, a straight line between the steps; 1 / 0.5 / 0 at the
#                 limit). WIN_SCALE = 1 / (p(one ahead, ten minutes left) - 0.5): a frag at 0:0 with ten minutes left is
#                 worth what a frag pays today. The second seat is paid the same amount with the other sign, so the two
#                 sum to nothing; and because each frame pays a difference of the same function, a game's pays sum to
#                 WIN_SCALE x (1, 0.5 or 0 less the chance at its start) whatever happened on the way: nothing in it
#                 can be pumped. Most of a frame's pay is at a frag (the step in the table); between frags the leader is
#                 paid a trickle as the clock runs down and the other one loses it. Paid at frags alone the sum would
#                 depend on the way: one frag behind early and level again late would pay more than it costs. Everything
#                 else of the pay stays. Not part of r_long.
#                 Counters: stats["games"] (GAMES_COLS); info["win_pay"] is the frame's pay by the game, per player.

__all__ = [_k for _k in dir() if not _k.startswith("__")]
