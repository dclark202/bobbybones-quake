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
#   ROUTE_COPY=aerowalk_ra[:circle|:hop2] (the owner, 2026-10-23 evening: "one route that works", in the jump runs, no rocket
#                 jump) the whole route to Aerowalk's red armor over the pros' gap jump (sim/pro_gaps/aerowalk.json id 1) as a
#                 lesson: step() gives info["rj_copy"] (as RJ_COPY: per player and output, int8, -1 = none) the scripted
#                 runner's choice for his NEXT frame in a jump run's try at that jump, from the try's start to the armor. Two
#                 routes (sim/route_copy_aerowalk_ra.json, from tools/route_copy_ref.py: the open-loop execution that clears
#                 the gap from the most of 9 starts): "circle", a circle jump from a standing start about 95 units behind the
#                 take-off, and "hop2", a circle-jump hop from about 330 back and the gap jump on its landing (the jump held:
#                 AUTO_HOP). Each try draws one (a stream of its own, ROUTE_COPY_P the share of circle; ":circle" or ":hop2"
#                 one only; the pupil test, tools/rj_copy_check.py --route, 2026-10-23: hop2 62 to 66% of tries at the armor in
#                 three samples of about 350, circle 6%: the standing circle jump leaves at 370 u/s, the gap asks about 425, and
#                 even the open loop with the view put exactly made it from 4 of its 9 starts; use ":hop2"). The runner as a
#                 policy on his state as the frame ends: (0) away from the staging spot's level or 250 units from it: along his
#                 try's way, running, the view toward the way two spots ahead (never across a jump: to the staging spot
#                 instead); near it, on the floor, not in the maneuver: walk to the route's staging spot (where his speed would
#                 stop him), the view to its start yaw; (1) at it,
#                 slow and facing: the maneuver, its frame found by his place and velocity (the nearest of the next few
#                 reference frames; off by more than ROUTE_COPY_TOL: back to 0): the reference's keys, its view yaw a few
#                 frames ahead (and its turn rate) turned by the angle between his velocity and the reference's, the jump where the reference
#                 jumps or he is past it; (2) the hop's flight (hop2): air strafing toward 60 units past the take-off (the
#                 strafe key by the side his velocity must turn to, the view ROUTE_COPY_MARGIN degrees past the angle that
#                 gains most: a hand a few degrees short of it gains nothing), the jump held as he comes down; (3) the gap's
#                 flight (from the hop's landing, also when he touches down and leaves inside one frame): air strafing toward
#                 the landing; (4) over it: walk onto the armor.
#                 The view through his own mouse (RJ_COPY's chooser), the keys through his hand. Silent: another jump's
#                 try, dead, a scripted seat, 64 units or more below the take-off on the floor, down off the landing's
#                 ledge after the gap, more than ROUTE_COPY_FAR from the take-off. Labels only, never an input, no draw from
#                 the simulator's random stream; the pay is unchanged. Counted (his counted seats): stats["route_copy"] =
#                 per route [labelled frames, tries ended, over the gap, at the armor (the run's arrival), fallen short].
#                 The trainer's --rj-copy (live RJ_COPY_W). Off: nothing changes
ROUTE_COPY = S.ROUTE_COPY
ROUTE_COPY_P = S.ROUTE_COPY_P
RC_WISH, RC_DTS = 320.0, 0.008                         # (the strafe angle: Quake's wish speed, the move's step)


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
KEY_SETS = S.KEY_SETS
KEY_SET_OUTS = (0, 1, 2, 5, 6, 7)
assert not KEY_SETS or int(S.KEY_EVERY) == 1, "KEY_SETS needs KEY_EVERY=1 (a reading of the left hand every frame)"


class _KeyState:
    """(KEY_SETS) a copy of the fingers' state as limit_keys hands it to _fingers (after the budget's refill and the left hand's
    holds counted on), tiled for the counterfactual draws"""
    NAMES = ("key_hold", "key_tok", "key_last", "walk_last", "fire_last", "mouse_hold", "zoom", "wkey_hold", "weapon")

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
#   LATE_P=<share>  that share of it is late rounds: the last LATE_LEN seconds of such a game, begun at LATE_AT and
#                 played to the limit as a whole game is. The score is drawn: his lead uniform over -LATE_LEAD..LATE_LEAD
#                 on top of LATE_BASE frags each. The stacks go with it: each seat begins stacked with the chance
#                 0.5 + LATE_STACK x his lead (three ahead 0.8, level 0.5, three behind 0.2), as the simulator's random
#                 stack (stack_p: health 100 to 200, armor 0 to 150) with the big weapons the map has at 40% of full
#                 ammunition (the holder's start, HOLD_STACK); else as he spawns. The items' clocks are drawn as in the
#                 middle of a game: a mega or an armor is away with the chance LATE_DOWN[0], a weapon LATE_DOWN[1],
#                 anything else LATE_DOWN[2], for a time uniform over its return time; one of the stacked seats (any
#                 seat if none is) took it and knows when it is back, the other does not.
#                 The shares are of playing time, as kind_p's: a new round's kind is drawn by share / length.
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
GAME_P = S.GAME_P
LATE_P = S.LATE_P
WIN_PAY = False
GAME_ON = GAME_P > 0 or LATE_P > 0
assert GAME_P >= 0 and LATE_P >= 0 and GAME_P + LATE_P <= 1.0 + 1e-9, "GAME_P and LATE_P are shares of the games' time"
GAME_LEN, LATE_AT = 600.0, 420.0
LATE_LEN = GAME_LEN - LATE_AT
GAME_FRAMES, LATE_FRAME = int(round(GAME_LEN / DT)), int(round(LATE_AT / DT))
LATE_LEAD, LATE_BASE, LATE_STACK, LATE_DOWN = 3, (2, 8), 0.1, (0.7, 0.2, 0.4)
GAMES_COLS = ("whole games ended", "late rounds ended", "of both: level at the limit", "the two scores of the whole games, summed",
              "ended in the second half of the matches (the trainer's league half: the first seat is his)", "of those: he won", "level", "he lost",
              "his lead at the end, summed", "what WIN_PAY paid him in them", "what the flat pay for frags and deaths would have",
              "all that ended: the size of the first seat's WIN_PAY, summed", "... of his flat pay", "frames of matches in whole games",
              "in late rounds", "whole games and late rounds begun")
#   PAY_SPLIT=1   (record only; the pay is the same to the bit with it on or off) each frame's pay split by term:
#                 info["pay_terms"] [players, PAY_TERMS] (they sum to the frame's pay, to float rounding) and the counters
#                 stats["pay_terms"] [3, PAY_TERMS]: his counted seats' sums in every round, in whole games (a game under way
#                 at the frame's start), and the size (|x| summed, every round). A segment of step() between two marks goes
#                 to the mark's term; a few terms are booked where they are paid (damage dealt and taken, the item flats, the
#                 big three's order, the way, speed, frags, deaths, watching) and the segment around them keeps the rest
#                 ("..._other" terms are float rounding, or a pay of that segment this list does not name). tools/pay_ledger.py.
#   WIN_SHADOW=1  (record only) in whole games, late rounds and pro starts what WIN_PAY would pay this frame (the same
#                 table, scale and rule as _game_step, its own chance as last "paid", ws_p), never paid:
#                 info["win_shadow"], info["flat_frag"] (this frame's flat frag pay in such games, +1 a frag, -1 a death,
#                 what WIN_PAY takes out) and stats["win_shadow"] (WS_COLS, his counted seats). With WIN_PAY on it equals
#                 info["win_pay"].
PAY_SPLIT = S.PAY_SPLIT
WIN_SHADOW = S.WIN_SHADOW
PAY_TERMS = ("jerk", "weapon_switch", "hop", "blind_fire", "move_round", "course", "fire_toggle", "shot_price", "blind_rocket",
             "dmg_dealt", "dmg_taken", "high", "rail", "style", "item_MH", "item_RA", "item_YA", "item_flat_other", "big_order",
             "item_points", "item_loss", "items_other", "item_seek", "way", "way_claw", "speed", "speed_run", "intent_switch",
             "runs", "stack_diff", "stack_keep", "drops", "know", "frag", "death", "deaths_other", "win_pay", "watch", "preaim",
             "lg_quiet", "win_part", "item_decay", "edge", "cover")
if NEAR_MISS:                                               # (2.2b) the near miss's own term, with the switch only (the list as before without it)
    PAY_TERMS = PAY_TERMS + ("near_miss",)
if CONTEST:                                                 # (2.2c) the contest pay's terms, with the switch only
    PAY_TERMS = PAY_TERMS + ("contest", "contest_sec")
if RAIL_CHAIN:                                              # (2.2c) the rail chain's terms, with the switch only
    PAY_TERMS = PAY_TERMS + ("rail_pick", "rail_line")
PT_IX = {k_: i_ for i_, k_ in enumerate(PAY_TERMS)}
WS_COLS = ("his shadow WIN_PAY in games, summed", "its size", "his flat frag pay in games, summed", "its size", "his frames in games",
           "his games' frags (+1) and deaths (-1) counted")
#   WIN_W=w, WIN_GAIN=G, FADE_V=v   (v0.5.1; live names, all three; 0 / 1 / 0 by default, and with WIN_W and FADE_V both 0
#                 the simulator is what it was, to the bit: not one draw more, nothing paid otherwise) the cross-fade from the
#                 pays made by hand to the pay by the chance of winning (the generation's goal, owner 2026-10-23: "pay by win
#                 chance only"). It applies to the frames of every match with a game under way (self.game > 0 when the
#                 frame's clock is run, _game_step): whole games (1), late rounds (2), mid-game starts and the pros' and
#                 people's starts (3; PRO_KIND, to the game's limit with PRO_START_LEN=0, overtime as there), spawn starts and
#                 short starts (4) and rail starts. The practice rounds with no game keep their own pays as they were: jump
#                 runs, rocket jump runs, item runs (kind MOVE), the one-weapon and aim rounds (DRILL, AIM), the ordinary
#                 short NORMAL rounds, the test map's labs and courses (none of them is in v0.5.0's mix but the jump runs).
#                 In such a frame, per player, the pay is cut in three:
#                   combat   the flat pay for a frag (+1) and a death (-1) and the damage pay (dealt x dmg_reward less taken x
#                            dmg_taken_w x dmg_reward): the terms "frag", "death", "dmg_dealt", "dmg_taken";
#                   win      WIN_SCALE x (p - p before), p his chance of winning by lead and time left (WIN_PAY's rule, its
#                            own chance as last counted: wb_p, kept up every frame of every game whatever the switches, so
#                            a WIN_W opened in the middle of a game pays from that frame's chance on);
#                   other    everything else the frame pays (reward - combat): the item flats (the taker's gain and the
#                            mates' loss alike), the big three's order, the weapon and target switches, the shot price,
#                            the view jerk, the fire toggle, blind fire and blind rockets, KNOW_PAY, WATCH_PAY, PREAIM_PAY,
#                            RAIL_FAR_PAY, HIGH_PAY, STACK_DIFF and the stack keep, drops, the way and its claw, speed,
#                            LG_QUIET_COST: whatever is in it, no list to keep up;
#                 and paid  (1 - v) x other + (1 - w) x combat + w x G x win.  r_long (the items' and stack's part, not
#                 combat, not win) is (1 - v) x r_long: the win part is not in r_long, as WIN_PAY's was not. At w = 1 and
#                 v = 1 a game's frame pays the win part alone, exactly (0 x other is 0). With WIN_W > 0 or FADE_V > 0 the
#                 flat frag pay is counted as combat even with WIN_PAY=1 and WIN_PAY's own pay is not added (the blend
#                 takes its place); WIN_PAY=1 with both at 0 is what it was (the flat frag pay out, the win pay in, damage
#                 untouched). The trainer's own --info-pay (added to the reward outside the simulator; 0 in v0.5.0) is not
#                 faded.
#                 The equilibrium: the win part is zero-sum (the second seat is paid exactly the first seat's amount with
#                 the other sign) and each frame pays a difference of one function of the score and the clock, so a game's
#                 win part sums to w x G x WIN_SCALE x (its result 1 / 0.5 / 0 less the chance at its start, or at the
#                 frame w was last changed) whatever happened on the way: nothing in it can be pumped, and the only way to
#                 more of it is to win more games. In self-play the fixed point of the win part alone is the policy that
#                 wins most against the league. The (1 - w) combat part and the (1 - v) other part keep today's behaviour
#                 while they fade; the overtime's last frame reads 0 s left (_ot_left, fixed 2026-10-24, 4e52053: the fold
#                 showed 120 s there), so a game decided in overtime pays its outcome. Counters: stats["win_blend"] (WB_COLS,
#                 his counted seats in such frames, kept whether the blend is on or not, for sizing G); info["win_blend"]
#                 (blend on: per player [win, combat, the win part paid]); the pay term "win_part" (PAY_SPLIT; the other
#                 terms scaled with the pay they stand for). sim/win_chance.json is read whenever GAME_ON.
#   WIN_LONG=1    (live, 0 / 1, default 0; with the blend on) the win part paid (w x G x win) goes into r_long as well: the
#                 long value (--long-gamma, about two minutes ahead) learns the chance of winning when FADE_V takes the items
#                 out of r_long. r_long = (1 - v) x r_long + w x G x win in the games' frames.
#   WIN_STACK=1   (live, 0 / 1, default 0; the coefficients live too, their defaults the fit of 2026-10-26 (held out: the
#                 win chance's log loss 0.3959 -> 0.3848): WIN_TAU 32.5 s, WIN_PA 2.7546, WIN_PS 300, WIN_PRL 0.4277,
#                 WIN_PLG 0.4485, WIN_PRG 0.2922) the blend's chance with the stack in it:
#                 W~ = clip(W(lead, left) + PHI, 0, 1), PHI = (p_next - 0.5) x (W(lead + 1, left) - W(lead - 1, left)) x
#                 (1 - exp(-left / WIN_TAU)), p_next = sigmoid(WIN_PA x f(d) + WIN_PRL x dRL + WIN_PLG x dLG + WIN_PRG x dRG)
#                 the chance that the first seat scores the next frag: d his true stack (health + armor) less the other's,
#                 f(d) = tanh(d / WIN_PS) with WIN_PS > 0 else d / 100, dRL / dLG / dRG the big weapons owned (1 he only, -1
#                 the other only, 0 both or neither). A dead player (health 0 or less, or waiting to respawn) counts as his
#                 respawn will have him: SPAWN_HP, no armor, no big weapon (the fit saw both alive only; so PHI does not
#                 jump at the respawn, it steps once, at the frag, with the score). No intercept: the second seat's W~ is
#                 1 - the first's exactly (p_next and the lead swap, W(lead + 1) - W(lead - 1) is the same for both), so
#                 the win part stays zero-sum; PHI is 0 at the game's end (left 0), so a game's win part still sums to
#                 w x G x WIN_SCALE x (result - W~ at its start) (the start's W~ is taken with the start's stacks: a whole
#                 game's spawn, a late round's drawn stacks, a pro start's). A pickup, a hit, a weapon taken move the pay on
#                 that frame. Switched on or off in the middle of a game: one frame's step from W to W~ (or back). Only the
#                 blend reads it (WIN_PAY and WIN_SHADOW keep the table alone). The trainer's live.json takes numbers of 0
#                 or more only: a negative coefficient goes by live_settings.env or the run's environment.
#   WIN_SHAPE_K=k (v0.6.1; live, 0 or more, default 0: off, the simulator is v0.5.1's to the bit) a dense pay beside the win
#                 part that leaves its equilibrium alone (potential-based shaping, Ng, Harada and Russell 1999): in every frame
#                 of a game under way (the blend's frames, wb_gm) the first seat of a match is paid
#                     k x (WIN_SHAPE_G x PSI(now) - PSI(the frame before))      and the second seat exactly the opposite,
#                 PSI = (p_next - 0.5) x (1 - exp(-left / WIN_SHAPE_TAU)), p_next WIN_STACK's chance of the next frag (the same
#                 coefficients WIN_PA .. WIN_PRG, the same dead-player rule: a dead player counts as his respawn will have him),
#                 left the seconds to play as the blend reads them (overtime: the period's, 0 on its last frame). PSI is a
#                 function of the state only (stacks, big weapons, the clock), zero-sum (the second seat's PSI is minus the
#                 first's) and 0 at a game's end (left 0); a round that ends before (a spawn start, a moment's end) is cut
#                 there with PSI(end) := 0 (the frame's pay is corrected: k x (0 - PSI before)), as a terminal state must be.
#                 So over a game the shaping sums to  k x (WIN_SHAPE_G^T x 0 - PSI(start)) discounted at WIN_SHAPE_G, i.e. it adds
#                 a constant, -k PSI(start), to the value of the start and nothing to any choice: with WIN_SHAPE_G = the
#                 trainer's --gamma (0.999 a frame in v0.5.x; the trainer sets WIN_SHAPE_G to its --gamma when the run's
#                 environment does not name it) the discounted objective PPO maximises, and with it its fixed point in self-play,
#                 is exactly the win part's. Undiscounted, a game's shaping sums to -k PSI(start) - k (1 - WIN_SHAPE_G) x the sum
#                 of PSI over its frames (a stack lead held costs 0.1% of its PSI a frame): small and, being zero-sum, cancels
#                 between equal players. What it changes: a hit, a pickup, a big weapon taken pay on their frame instead of only
#                 through the frag they make likelier, and the pay is taken back when the advantage goes (a frag resets the
#                 dead player to the spawn's stack; the respawn moves nothing). Not faded by FADE_V or scaled by WIN_W (added
#                 after the blend), not in r_long. Opened in the middle of a game it pays from that frame on (its PSI before
#                 is read there, nothing paid that frame); set to 0 it forgets PSI. Counters (with k > 0): stats["win_shape"]
#                 (WSH_COLS); info["win_shape"]; PAY_SPLIT: in the term "win_part".
#   WIN_SHAPE_TAU (live, seconds, default 32.5: WIN_STACK's) how fast PSI goes to 0 at the end;  WIN_SHAPE_G (live, default
#                 0.999) its discount a frame: must be the trainer's --gamma.
#   WIN_ADD=A     (b1.0, owner 2026-10-31: win chance "purely additive (or subtractive)" on the table; live, 0 by default, and at 0 with
#                 WIN_W and FADE_V at 0 the simulator is what it was, to the bit) A x the win part added to the blend's pay, nothing else
#                 moved: paid  (1 - v) x other + (1 - w) x combat + (w x G + A) x win.  It can be negative and is zero-sum, as the win part.


def _win_live():
    """(v0.5.1) WIN_W, WIN_GAIN, FADE_V, WIN_LONG and the stack term's names from the settings; ValueError on a value out of range"""
    v = dict(WIN_ADD=S.WIN_ADD, WIN_W=S.WIN_W, WIN_GAIN=S.WIN_GAIN, FADE_V=S.FADE_V, WIN_LONG=False, WIN_STACK=False,
             WIN_TAU=S.WIN_TAU, WIN_PA=S.WIN_PA, WIN_PS=S.WIN_PS, WIN_PRL=S.WIN_PRL, WIN_PLG=S.WIN_PLG, WIN_PRG=S.WIN_PRG,
             WIN_SHAPE_K=S.WIN_SHAPE_K, WIN_SHAPE_TAU=S.WIN_SHAPE_TAU, WIN_SHAPE_G=S.WIN_SHAPE_G)
    for k_ in v:
        if not np.isfinite(v[k_]):
            raise ValueError("{}: not a finite number".format(k_))
    if not 0.0 <= v["WIN_W"] <= 1.0 or not 0.0 <= v["FADE_V"] <= 1.0:
        raise ValueError("WIN_W and FADE_V must be within 0 .. 1")
    if not 0.0 <= v["WIN_ADD"] <= 100.0:
        raise ValueError("WIN_ADD must be within 0 .. 100")
    if not 0.0 < v["WIN_GAIN"] <= 100.0:
        raise ValueError("WIN_GAIN must be above 0 (at most 100)")
    if v["WIN_LONG"] not in (0.0, 1.0) or v["WIN_STACK"] not in (0.0, 1.0):
        raise ValueError("WIN_LONG and WIN_STACK are 0 or 1")
    if not v["WIN_TAU"] > 0 or v["WIN_PS"] < 0:
        raise ValueError("WIN_TAU must be above 0 and WIN_PS 0 or more")
    if v["WIN_SHAPE_K"] < 0 or not v["WIN_SHAPE_TAU"] > 0 or not 0.0 < v["WIN_SHAPE_G"] <= 1.0:
        raise ValueError("WIN_SHAPE_K must be 0 or more, WIN_SHAPE_TAU above 0, WIN_SHAPE_G within (0, 1]")
    v["WIN_LONG"], v["WIN_STACK"] = v["WIN_LONG"] > 0, v["WIN_STACK"] > 0
    return v


globals().update(_win_live())
WB_COLS = ("his frames in games", "the win part at G = 1 (WIN_SCALE x the change in his chance), summed", "its size",
           "the combat pay (frags, deaths, damage) before the blend, summed", "its size", "the other pay before the blend: size",
           "the pay after the blend: size", "frames with the blend on")
#   WIN_JUDGE=<file.npz> (v0.6.1, owner 2026-10-28: "Build judge. Freeze now, train later"; unset = off, the simulator as before
#                 to the bit) the win part's chance (the blend's, WIN_W) is the judge's (sim/win_judge.py, fitted by
#                 tools/run/fit_b.py on his own self-play games, frozen): his lead, the time left (the period's in overtime), each
#                 player's stack in a lasting and a decaying part (health and armor above 100 decay; dead: a respawn) and the big
#                 weapons owned (dead: none), with
#                 the owner's four axioms in its shape (a frag and damage dealt raise his chance, a death and damage taken lower
#                 it). It takes the place of win_chance.json's table and WIN_STACK's term in _wb_chance (the table is still read:
#                 the blend needs it loaded). WIN_SCALE becomes 1 / (the judge's chance at a lead of 1 with ten minutes left and
#                 both at a respawn - 0.5): a frag at the start is still worth 1 before WIN_GAIN. Not a PLAY_VAR (pay only).
WIN_JUDGE = _paths.repo(S.WIN_JUDGE) if S.WIN_JUDGE else ""      # (a path under the data folder; empty: none)
#   WIN_END=1     (v0.6.2, owner 2026-10-29; found by an audit that day) the blend's win part pays a game's RESULT: with the
#                 judge (WIN_JUDGE) the chance on a game's last frame is not 1 / 0.5 / 0 (its spread at 0 s is sqrt(0.02), and
#                 the stacks still count there), so a game paid scale x (chance on the last frame - chance at the start), not
#                 its result (a won game on 10 hp against 200/200 was paid as a loss). (1) When a game really ends (at its
#                 limit, overtime decided or at OT_CAP), _game_end adds scale x (result - the chance just paid) to seat a, the
#                 minus to seat b, on that frame: a game pays scale x (result - its start chance) exactly, zero-sum, whatever
#                 the judge reads at 0 s. (2) A limit frame (regulation's last, or an overtime period's last) with the score
#                 level that goes on into another period reads the next period's start (OT_LEN), not 0: no swing there and
#                 back on the next frame. Off: the simulator as before to the bit. Pay only (not a PLAY_VAR).
WIN_END = S.WIN_END
#   OVERTIME=1   Quake Live's duel overtime (g_overtime 120): a whole game, a late round or a mid-game start that reaches
#                 the game's limit (GAME_LEN) with the score level goes on for another OT_LEN seconds, period after period,
#                 until a period ends with the score not level, or after OT_CAP periods (OVERTIME_CAP, 10): then it is a
#                 draw. A spawn start (SPAWN_START_P) ends after its seconds as before. Groups of three or more have no
#                 whole games (_game_ok), so nothing changes there. In overtime every time input reads as the game
#                 server's plugin shows it (plugins/duelbot.py GameClock.fed): the last OT_LEN seconds of the game again,
#                 round_t = 480 + ((t - 600) mod 120) for t past 600 (exactly 600: 600; the first frame of each further
#                 period: 480): the clock input (round_t / GAME_LEN), the item-timer waves, the v0.2 "left" (1 - round_t /
#                 GAME_LEN) and WIN_PAY's time left (the seconds left in the period). The game's frame counter g_tick runs
#                 on; nothing is reset between periods (no done: the memory goes on). Saved moments are taken before the
#                 limit only (a mid-game moment is at most at MID_HI; a respawn in overtime is not saved as a spawn moment).
#                 Counters: stats["overtime"] (OT_COLS). A training switch: not a PLAY_VAR.
OVERTIME = True
OT_LEN = 120.0
OT_FRAMES = int(round(OT_LEN / DT))
OT_CAP = S.OVERTIME_CAP
OT_KINDS = (1, 2, 3)                                        # whole games, late rounds, mid-game starts (not spawn starts: 4)
assert OT_CAP >= 1 and OT_FRAMES <= GAME_FRAMES
OT_COLS = ("games that went to overtime (whole, late, mid-game starts)", "overtime periods begun", "of those games: ended with a lead",
           "ended level at the cap (a draw)", "frames of matches in overtime",
           "overtime games ended in the second half of the matches (the trainer's league half: the first seat is his)",
           "of those: he won", "level", "he lost")
#   OPENINGS=1    the pros' spawn openings as the item rule's label (the owner, 2026-10-13: "spawn openings like chess
#                 openings"; sim/pro_spawn_openings/<map>.json of tools/pro_openings.py, docs/design/openings/README.md).
#                 It changes ONLY what the intention's teacher (intent_rule(), the trainer's --intent-teach) names in the
#                 first OPEN_SECS seconds of a life that begins at a spawn point, in a game (a NORMAL round, a whole game,
#                 a round begun from a saved moment), for his own seats: no output, no pay, no lesson on keys or view, and
#                 a scripted player's rule is what it was.
#                   first pickup    the pros' commonest first pickup from that spawn point;
#                   second pickup   their commonest second pickup after that first one, UNLESS he believes the enemy
#                                   within OPEN_AVOID units of it (his own belief, v02_bel of the frame before: never the
#                                   place of an enemy he could not know); then the next on that spawn's list (the other
#                                   seconds after that first by their lives, then the first and second pickups of the
#                                   spawn's other openings); if none is left the opening names nothing and the normal
#                                   rule speaks. After the second pickup or OPEN_SECS seconds: the normal rule.
#                   too little data (a spawn point the demos do not have, fewer than OPEN_MIN_LIVES lives at it, or no
#                                   first pickup he can name in OPEN_MIN_SHARE of them): the general rule the demos show:
#                                   the nearest big weapon first (by the rule's ways), then the nearest armor or mega the
#                                   enemy is not believed within OPEN_AVOID units of.
#                 An opening is cut to what he can name as an intention (INTENTS: plasma, grenades, the shotgun, the green
#                 armor and small items fall out of it), and a step is named only while the rule could name it: an item
#                 he believes there (or back within the way and 3 s, an armor or the mega), a weapon he does not own, with
#                 a way by the rule's own times (RULE_WALK: a walker's). A step that cannot be named is passed over.
#                 The opening's label is not silenced by RULE_CONTEST (the pros take the weapon whoever stands there; the
#                 second pickup has its own rule) and stands where TARGETS would be silent.
#                 OPEN_SILENT=1 (off by default: the owner's design is that the normal rule speaks): on the frames the
#                 avoid rule leaves no second pickup the lesson is silent (a negative label) instead: the normal rule
#                 knows nothing of the enemy and often names the very item avoided (Blood Run from the rocket spawns:
#                 the yellow armor) unless RULE_CONTEST silences it.
#                 Counters: stats["open"] (OPEN_COLS), of the seats the jump counters count (count_even: the even
#                 seats, his in the trainer's league half). A training switch: not a PLAY_VAR.
OPENINGS = S.OPENINGS
OPEN_DIR = _paths.repo(S.OPEN_DIR)            # (the pros' openings by spawn point, a folder of one file a map)
OPEN_AVOID = S.OPEN_AVOID
OPEN_SECS = S.OPEN_SECS
OPEN_SILENT = S.OPEN_SILENT     # (see below: 1 = where the avoid rule leaves none the lesson is silent)
OPEN_MIN_LIVES, OPEN_MIN_SHARE = 30, 0.10                  # a spawn point's lives in the demos, the first pickup's share of them
OPEN_SPAWN_R, OPEN_ITEM_R, OPEN_AT = 80.0, 64.0, 48.0      # a pros' start to the map's spawn point, an item of the file to
#                                                            the simulator's, his place at a life's first frame to a spawn point
OPEN_COLS = ("his lives begun in games", "of them at a spawn point with the pros' opening", "... with the general rule (too little data)",
             "lives in which the avoid rule changed the second pickup", "of them: it left none (the normal rule spoke)",
             "readings of his intention with an opening's label", "of them his choice was the label",
             "lives that took the first pickup named", "lives that took a second pickup of the opening",
             "seconds to the first big pickup of a life, summed", "lives with a big pickup")
#   MID_START_P, SPAWN_START_P   rounds begun from SAVED MOMENTS of whole games (the owner, 2026-10-13: "full games, mid game
#                 starts and '10s after a spawn with a believed enemy location'"): shares of the games' time, beside GAME_P
#                 and LATE_P and counted like them (a round's kind is drawn by share / length). Whole games must be on
#                 (GAME_P > 0): the moments come from them, in this simulator, while it runs.
#                 A moment is everything the simulator keeps for the two players of a match and for the match: every array
#                 with a row a player or a row a match (bodies, stacks, weapons, rockets in the air, the items' clocks,
#                 dropped weapons, score and game clock, and what each player KNOWS: where he last saw or heard the enemy
#                 and when, the item clocks he knows, what he saw the enemy take), the delayed sightings on their way, and
#                 the inputs of that frame. Begun from it, a round is that game from that frame on: nothing is invented.
#                 What is not kept: the network's own memory (the trainer's; it starts empty, as at every round), the
#                 simulator's random numbers, the frame counters that stagger the players' readings (his next reading of
#                 keys and intention can fall up to a few frames earlier or later), the hand statistics' last two seconds,
#                 and of the movement library the flags of a body in motion (jump held, the 160 ms after a teleporter,
#                 the double-jump clock): place, speed and view are exact (measured: tools of 2026-10-13).
#                   spawn moments   every respawn in a whole game or a mid-game start (SPAWN_START_BEL=1, the default: only
#                                   with a believed enemy place at that frame), the frame he stands at the spawn point.
#                   mid moments     MID_PER_GAME frames of every whole game, drawn evenly between MID_LO and MID_HI seconds.
#                 The newest SPAWN_BANK and MID_BANK moments are kept (a simulator's own; gone with the process).
#   MID_START_P=<share>   a mid-game start: a mid moment, played to the game's limit as a whole game is.
#   SPAWN_START_P=<share> a spawn start: a spawn moment, played for SPAWN_START_LEN seconds (10) of that game, then the
#                 round ends. In the second half of a simulator's matches (the trainer's league half, where the first seat
#                 is his) only moments whose spawning player is the first seat are used.
#                 Asked for with no moment saved yet (the first minutes of a process), a whole game begins instead or
#                 a round of the other kinds (the drills), by their shares of the time. A process begins with every
#                 whole game at 0:00: the mix is the one asked for only after a game's length (as with GAME_P alone).
#                 WIN_PAY carries on in both from the chance as last paid. Counters: stats["moments"] (MOMENT_COLS).
MID_START_P = S.MID_START_P
SPAWN_START_P = S.SPAWN_START_P
SPAWN_START_LEN = S.SPAWN_START_LEN
#   RAIL_START_P=<share>   (v0.3.6, the owner's go of 2026-10-19: "let's plan to add some rail practice tonight") rail range
#                 starts: a share of the games' time, beside MID_START_P and counted like it (a round's kind is drawn by
#                 share / length), in rounds that begin as a mid-game start does (a saved mid moment: score, clock, stacks,
#                 items, what each knows) with the two players put at long range instead, where the pros fired the rail:
#                 a pair of places (the shooter's and the enemy's) of sim/rail_pairs/<map>.json (tools/rail_pairs.py: the
#                 pros' rail shots at 600 to 1100 units in the demos, each place let down onto the floor and the lines between
#                 them checked in this simulator), which seat stands at which end drawn evenly (zero-sum: the two seats are
#                 alike). Both get the railgun in hand, ready to fire, with at least RAIL_START_AMMO slugs; the rest of each
#                 one's stack is the moment's. Each keeps the pros' horizontal speed at that frame (at most 320) and looks
#                 toward the other within RAIL_START_YAW degrees (a uniform draw; pitch level): he has to notice and aim as
#                 ever (the reaction, acquire and surprise delays start at nothing seen; the sightings on their way are void).
#                 Rockets in the air from the moment are gone. Then it is a normal duel with normal pay: to the game's limit
#                 like a mid-game start (RAIL_START_LEN=0, the default; overtime as there) or for RAIL_START_LEN seconds of
#                 that game (as a spawn start). Its frames are a mid-game start's (game kind 3; with RAIL_START_LEN a spawn
#                 start's, kind 4) for everything that reads the kind (overtime, the head's win label), but not counted as
#                 one (stats["moments"]), and no moment is saved from it. A map with no railgun
#                 or no pairs (Lost World has no railgun) has none: its share goes to the other kinds by their shares.
#                 What the first frame's inputs show is the moment's (a frame of 25 ms before the change; the next frame's
#                 are the new places'). A training switch (a curriculum), not a PLAY_VAR: the servers need nothing.
#                 Counters: stats["rail_start"] (RAIL_START_COLS), the counted seats as RAIL_COLS's.
RAIL_START_P = S.RAIL_START_P
RAIL_START_LEN = S.RAIL_START_LEN
RAIL_START_YAW = S.RAIL_START_YAW
RAIL_START_AMMO = S.RAIL_START_AMMO
RAIL_EARLY = 10.0                                          # (the counters: a start's first seconds)
RAIL_TRIES = 16                                            # pairs tried at a start before the last one drawn stands
#   RDRILL=1, RDRILL_P=<share>   (2.2e, the owner's rail drill of 2026-11-19; docs/runs/2.2/2.2e/CARD.md "The rail drill": "him in a long
#                 room, spawned at different distances to the enemy 500--1500 units. Enemy moves fastly and randomly with jumps. He has only
#                 the rail no mg or gauntlet can move but has no other incentive in this space other than to just shoot at the enemy. he gets
#                 paid for shots that land", "fine use the duel maps") a round kind of its own (RDR), not a game: a share RDRILL_P of the
#                 playing time (live: live.json; 0 = not one draw more), drawn at a round's end before the whole games' draw (a drill or
#                 not, then the other kinds by their shares as before; a match's first round after the simulator is made: a drill with the
#                 chance RDRILL_P, begun at a drawn point of its stretch, as STAGGER_START's games: the share holds from a process's
#                 first frame), on this map's long sight lines (sim/rdrill_spots.json, the aim
#                 room's line finder, tools/run/aim_room.py spots, on a grid of 500 to 1,500 units by 100: a clear line between his spot
#                 and the target's home at that distance +-4 %, the same floor height +-40, a lane across the line through the target's
#                 home at least 160 units each way (96 at 1,500), walkable and in his sight).
#                 A stretch: RDR_LEN (30) seconds in RDR_PLACES (3) placements of RDR_PLACE (10) seconds. At each placement a distance is
#                 drawn evenly from RDR_LO to RDR_HI (500 to 1,500), the map's line band nearest to it taken (a map without a band near:
#                 its nearest; stats["rdrill"] counts the bands used), one of that band's lines drawn evenly; he stands at the line's
#                 near end, the target at its home, his view a random 0 to RDR_YAW (45) degrees off the target's bearing either side
#                 (pitch level), the target facing him; both 100 health and 100 armor; nothing of the other is seen (the notice delay
#                 runs as in a game). He is the even seat (the network's: in the league half of the matches the first seat is his),
#                 the target the odd seat (script 5: never a network's frame).
#                 Him: the railgun only (no machine gun, no gauntlet, no other weapon), in hand, its ammunition full every frame; no
#                 item of any kind is picked up in a drill. Free to move and jump. A death (lava, a fall) is a new placement at once.
#                 The target (script 5, the aim room's strafe and dodger): unarmed, never fires; runs at full speed along its lane,
#                 reversing at a random time RDR_PATS[k] after the last reversal (0.3-1.2 s in half the stretches, 0.15-0.5 s in the
#                 other half, drawn a stretch) or at the lane's end; holds the jump key in RDR_JUMP (20 %) of the stretches between two
#                 reversals; faces him; pulled back onto its lane if pushed off it. Its health and armor are 100 again every frame.
#                 THE PAY in a drill, his seat: ONLY the hands' damage pay of a landed rail (the term dmg_dealt: DMG_REWARD x the
#                 points booked) and the far-rail pay (the term rail: RAIL_FAR_PAY by the band, as in a game); every other term of the
#                 frame (frags, deaths, items, the win chance, damage taken, falls, shaping, ...) is set to exactly 0 and the frame's
#                 pay is the sum of the two (needs PAY_SPLIT=1). The target's pay is 0. r_long, the win pay and the win shadow: 0.
#                 A training switch (a curriculum), never a PLAY_VAR: the checks and the servers never play a drill.
#                 Counters: stats["rdrill"] (RDR_COLS), stats["rdr_band"] (placements by line band, RDR_BANDS), stats["rdr_shot"]
#                 [RDR_SB bands of the true distance at the shot x (shots, hits, shots with the crosshair off the body on the frame
#                 before)], stats["rdr_pt"] [2, PAY_TERMS] (his drill frames: each term's sum and size, after the drill's pay).
#                 The trainer is told a seat's frame is a drill by info's "rdr" (per seat); off (RDRILL unset): nothing of it runs.
RDRILL = S.RDRILL
RDRILL_P = S.RDRILL_P
RDR = 6                                                   # (RDRILL) the round kind (after NORMAL .. COURSE)
RDR_LEN, RDR_PLACE, RDR_PLACES = 30.0, 10.0, 3
RDR_LO, RDR_HI, RDR_YAW, RDR_JUMP = 500.0, 1500.0, 45.0, 0.2
RDR_PATS = ((0.3, 1.2), (0.15, 0.5))                       # (the aim room's strafe and dodger: seconds between two reversals)
RDR_SPOTS = _paths.repo(S.RDRILL_SPOTS)
RDR_BANDS = tuple(range(500, 1501, 100))
RDR_SB = (0.0, 500.0, 750.0, 1000.0, 1250.0)               # (the shots' bands of the true distance: under 500, 500-750, 750-1000, 1000-1250, 1250+)
RDR_COLS = ("drills begun", "drills ended", "placements", "of them after a death of his", "his frames in drills", "the target's frames",
            "the placements' distance, summed", "his deaths in drills", "rail shots (all bands)", "rail hits", "the target's reversals",
            "his frames with the railgun in hand", "items touched (not taken)", "weapons other than the rail taken away (a placement's spawn loadout included)")
assert not RDRILL or (0.0 <= RDRILL_P < 1.0 and PAY_SPLIT and GAME_ON), "RDRILL: RDRILL_P a share of the playing time, under 1; it needs PAY_SPLIT=1 and whole games"
#   RACE=1, RACE_P=<share>   (2.3a, docs/runs/2.3/2.3a/CARD.md: "movement learnt by racing"; owner 2026-11-23: "20% race share") RACE
#                 STRETCHES: a round kind of its own (RCE), not a game: a share RACE_P of the playing time (live; drawn at a round's end
#                 before the drill's and the games' draws, as RDRILL's: a match's first round after the simulator is made is a race
#                 with the chance RACE_P, begun at a drawn point of its stretch), RACE_LEN (60) seconds long. EVERY SEAT OF THE MATCH
#                 RACES ALONE: each runs its own legs one after another; the two never see, hear, hit or block each other (the
#                 senses as a MOVE round's; a shot, a rocket's body hit and a blast never touch the other seat), no item is taken.
#                 A LEG: from the map's fixed list (RACE_LEGS, sim/race_legs.json, tools/run/race_legs.py: about 200 a map, half to an
#                 item the item picker can choose, a quarter to any floor spot of the walking map, a quarter to a spot at least 64
#                 units above the start within 400 units across; made from the walking map, nothing from the pros), drawn evenly. He
#                 is put at its start with a speed drawn evenly 0 .. 320 along a direction drawn evenly, his view any yaw and a pitch
#                 drawn evenly from level to straight down (89), a stack drawn evenly (health 50 .. 200, armor 0 .. 150), the machine
#                 gun and the gauntlet; the rocket launcher (10 rockets) and the plasma gun (50 cells) on half the legs and always on
#                 the high legs; the weapon in hand drawn evenly among his guns. THE DESTINATION IS SHOWN AS A GAME'S TARGET: his
#                 intention is the leg's (an item leg: that item, exactly its row; a spot leg: a row of its own, after the holding
#                 places', shown as a holding place is without the "stand there" and holding-place flags), so the way's seconds and
#                 next step, the jump ahead, the legs' features and the item flags are the very inputs a game's target gives; no
#                 input says "a race" (the trainer masks his target and its way, never chosen in a race). A leg ends when he reaches
#                 the destination (his box within 36 units across and PICK_Z in height, as a pickup), dies, or the time limit passes
#                 (twice the walker's time from the start, at least 6 s, at most 25 s; a leg the walker has no way to: twice the
#                 straight line / 320). Then the next leg at once.
#                 THE PAY on a racing seat's frames: ONLY three terms, every other term exactly 0 (needs PAY_SPLIT): "race" (at the
#                 leg's end RACE_PAY, the size of a frag's pay, for a finish under the GHOST's time, -RACE_PAY otherwise: slower, dead
#                 or out of time), "progress" (each frame gamma x PHI(after) - PHI(before), PHI = k x (T0 - T), T the remaining
#                 time to the destination from the walking map's table (the walker's; in the air from the floor under him; a point
#                 the walker has no way from: 2 x T0 + 5 s when the leg has a walker's way, else the straight line / 320 on the whole
#                 leg), T0 its value at the leg's start, k = RACE_PAY / max(T0, 1 s): a whole leg's progress sums to RACE_PAY; at
#                 the start PHI = 0, so any stretch that ends where it began nets gamma^n x PHI - PHI <= 0 there, and going away
#                 gives back what coming nearer paid), and "dmg_taken" (his own splash, falls and hazards at the game's price).
#                 r_long, the win pay and the shadow: 0. RACE_GAMMA = the trainer's gamma (0.999).
#                 GHOSTS (RACE_GHOSTS, a json the side process tools/run/race_ghosts.py writes every 10 updates, read again when it
#                 changes): per map and leg, the times of each measured save (null: not finished); a leg's ghost is drawn evenly
#                 among the saves with a value (a save that did not finish: no time to beat but the limit), the walker's time when
#                 the table has none. RACE_OWN (live 0 .. 1; change 8): the travel-time inputs to an item (the routes' seconds and
#                 his chosen way's seconds, in games) times (1 - RACE_OWN + RACE_OWN x f), f = min(1, his median time / the
#                 walker's) of the latest measured save on the item leg whose start is nearest him (within RACE_OWN_R units; else
#                 1): identical while no time of his beats the walker's.
#                 RACE_ALL=1: a test only (every round a race from the first frame). RACE_FIX=1: a measurement only (the legs of the
#                 list and the readout legs in order, each RACE_REPS times, starts drawn from the leg's own seed; no stretch end;
#                 every run into env.rc_log). Counters: stats["race"] (RC_COLS), stats["rc_kind"], stats["rc_pt"] (his racing
#                 frames: each term's sum and size), stats["rj_game"], stats["self_game"]. The trainer is told a racing seat by
#                 info's "rdr" (3). Off (RACE unset): nothing of it runs, not one draw.
RACE = False
RACE_P = S.RACE_P
RACE_OWN = S.RACE_OWN
RACE_REPS = int(S.RACE_REPS)
RCE = 7                                                   # (RACE) the round kind (after RDR)
RACE_LEN, RACE_PAY, RACE_GAMMA = 60.0, 1.0, S.RACE_GAMMA
RACE_HP, RACE_AR, RACE_ARMED = (50.0, 200.0), (0.0, 150.0), 0.5
RACE_AMMO = {"rl": 10.0, "pg": 50.0}
RACE_PITCH, RACE_SPEED, RACE_REACH = 89.0, 320.0, 36.0
RACE_LEGS = _paths.repo(S.RACE_LEGS)
RC_KIND = ("item", "floor", "high", "long", "named")       # (2.3b: kind 2 is a ROCKET course with RACE_B, 3 a long open course, 4 a named jump)
RCK_COLS = ("begun", "finished", "won", "finished by rocket or plasma", "finish time summed", "the walker's time of finished summed",
            "health and armor spent on finished summed", "lost by death or lava", "lost by time", "rockets fired", "top speed summed (finished)")
#   RACE_LOG=1, RACE_LOG_DIR=<folder>   (2.3a, the owner's addition for 2.3b: the routes the item picker will choose among, built from his own race lines;
#                 LOGGING ONLY: it reads the state, draws nothing, changes nothing, so the training's numbers are those without it, to the bit) every
#                 race leg's row (map, leg, the update the trainer last wrote into <dir>/update.json, the result won / lost / timed out / died, the
#                 time, health and armor spent, rockets and plasma fired, take-offs, top and mean speed) and, for one leg in RACE_LOG_SAMPLE (10;
#                 by the process's count of legs, no draw), THE PATH: the walking map's points of the floor under him, each with the frame of the
#                 leg it was entered at (a time per stretch); and, in games, for each trip of his to a big item (MH, RA, YA, YA2, RL, RG, LG) the
#                 walking map's points it passed (a count table a map and item, per update). Appended to <dir>/train_<map>_<pid>.jsonl every 60 s
#                 (or 500 rows) by the simulator's own process (a worker: the rollout never waits on the trainer for it). The ghost measurement
#                 (RACE_FIX) keeps every leg's path and his place every 5th frame in env.rc_log (tools/run/race_hook.py, race_ghosts.py).
RACE_LOG = False
RACE_LOG_DIR = S.RACE_LOG_DIR
RACE_LOG_SAMPLE = int(S.RACE_LOG_SAMPLE)
assert not False or (RDRILL and PAY_SPLIT and GAME_ON and 0.0 <= RACE_P < 1.0), "RACE: needs RDRILL=1 (the trainer's channel), PAY_SPLIT=1, whole games; RACE_P under 1"
#   RACE_B=1, RACE_A=<A>, RACE_REF=<file>   (2.3b, docs/runs/2.3/2.3b/CARD.md: "speed, the standard jumps and rocket jumps, by racing against the
#                 clock"; with RACE=1) THE RACES OF 2.3b. A COURSE (2.3a's leg; the list sim/race_legs.json of tools/run/race_legs.py, its kinds:
#                 0 an item, 1 a floor spot, 2 a ROCKET course (a spot at least 64 units above the start within 400 units across, or a place the
#                 walker cannot reach), 3 a LONG OPEN course (800 to 1,500 units of the walker's way with a long clear run), 4 a NAMED JUMP (Aerowalk
#                 lightning gun to red armor, Campgrounds bridge to rail); a course's "w" its weight in the draw, 1 when absent) begins with a speed
#                 drawn evenly 0 .. 600 (RACE_B_SPEED) along a direction drawn evenly, any yaw, a pitch level to straight down. LOADOUT: a rocket
#                 course the rocket launcher in hand with 10 rockets (the gauntlet and the machine gun beside it), health 100 .. 200, armor
#                 0 .. 150; every other course the machine gun in hand (and the gauntlet), health 100, armor 0. No plasma.
#                 THE PAY on a racing frame (no won-or-lost pay, no discount): A x [(T before - T after) - K x dt] ("progress": the first part;
#                 "race": the clock, -A K dt), T the remaining walking time to the destination (the walker's table at the floor point under him;
#                 a course the walker cannot do: the straight line / 320, 2.3a's rule), HELD AT ITS TAKE-OFF VALUE WHILE HE IS IN THE AIR (T moves
#                 only on a frame he stands on the floor, or reaches the destination: T = 0), T before the first frame = W (the walker's time of
#                 the course from its start; the straight line / 320 where the walker has none). K = W / R, R the course's REFERENCE TIME: the
#                 median of his own last finished training runs on it (tools: sim/race_ref.py, written by the trainer every update into
#                 RACE_REF; at least 8 runs in it, else R = W), read again by every simulator process when the file's version changes (looked
#                 at every 2 s of the process's clock at a course's end). So a finished course sums to A (W - K T) = A K (R - T). A DEATH, LAVA
#                 (hazard damage on the frame: the course ends there) or THE TIME LIMIT: the clock cost of the remaining time to the limit,
#                 A K (limit - t), charged at once ("race"), so finishing at any time beats any death or time-out. A course cut by the stretch's
#                 end: its last frame's two parts, nothing more. "dmg_taken" (his own damage at the game's price, not scaled by A) as 2.3a; every
#                 other term 0. The trainer is told a racing seat by info's "rdr": 3, on a rocket course 4. Off (RACE_B unset): 2.3a's races.
RACE_B = False
RACE_A = S.RACE_A
RACE_REF = S.RACE_REF
RACE_B_SPEED, RACE_B_HP, RACE_B_AR, RACE_B_RL = 600.0, (100.0, 200.0), (0.0, 150.0), 10.0
RCB_ROCKET, RCB_LONG, RCB_NAMED = 2, 3, 4
assert not False or (False and RACE_A > 0.0), "RACE_B: needs RACE=1 and RACE_A above 0"
#   PRO_START_P=<share>   (v0.3.7, the owner's go of 2026-10-19: "this is what I thought they were. Can we do that instead?")
#                 pro starts: rounds that begin at a moment of a pros' duel on this map (sim/pro_moments/<map>.npz of
#                 tools/pro_moments.py: every few seconds of the demos' live games, both players in play, the items' states
#                 known). A share of the games' time beside GAME_P, MID_START_P and the rest, counted like them (a round's kind
#                 is drawn by share / length; the length is the map's moments' mean of the game time left). The round begins
#                 as a whole game does (_game_start: both seats networks, the round's reset: nothing is known, the memory
#                 empty) and is then put at the moment (after the reset, as a late round's draw is):
#                   the two players   each seat one of the two pros, which drawn evenly (zero-sum: the seats are alike):
#                                   place, speed (the game's), view (yaw and pitch), health, armor, the weapons he owns
#                                   (those the map has, the machine gun and the gauntlet always), their ammunition (at most
#                                   AMMO_MAX), the weapon in hand (ready: no switch, no reload), the seconds of his life;
#                                   one pro's stack is read from the demo's player state, the other's worked out (see
#                                   tools/pro_moments.py: no demo holds the other player's stats)
#                   the game        the score (frags each), the clock (the game's frame), WIN_PAY's chance from them, the
#                                   items: each there or back in its seconds; dropped weapons and rockets in the air: none
#                   his knowledge   what that pro could know and nothing else: the items he took himself are known to him
#                                   (when back: the item belief, the v0.2 "when he last took it", the mega and red clocks),
#                                   as _late_start does for its taker; of the enemy nothing (where, his stack: EN_STACK's
#                                   "nothing known"); the senses fill it from the first frame (the enemy is often in
#                                   view: a moment needs him sent, so in the PVS). No warm-in: nothing he could not know is
#                                   given, and the network's memory starts empty as at every round.
#                 Then it is a mid-game start: game kind 3 (PRO_START_LEN=0, the default: to the game's limit, overtime as
#                 there) or kind 4 for PRO_START_LEN seconds; normal pay (WIN_PAY from the chance at the moment). No moment
#                 is saved from it (mid or spawn). A map without the file has none: its share goes to the other kinds by
#                 their shares. A training switch (a curriculum), not a PLAY_VAR: the servers need nothing.
#                 Counters: stats["pro_start"] (PRO_START_COLS).
PRO_START_P = S.PRO_START_P
PRO_START_LEN = S.PRO_START_LEN
#   PEOPLE_START_SHARE=<share>   (2026-10-25, owner: "a variety of in game starts with different stack, positions and weapons in
#                 hand ... sample them from actual moments in the games played ... so he knows that 'rail on campgrounds is
#                 good'"): the share of the pro starts (PRO_START_P) that begin at a moment of a PERSON's duel against Bobby
#                 instead of a pros' demo: data/people_moments/<map>.npz of tools/people_moments.py (PEOPLE_MOMENTS_DIR), the
#                 same format and the same code (_pro_start; both players' truth: est 0). A map without the file keeps the
#                 pros' only; a map with people's moments and no pros' has people's only (at any share above 0). The share is
#                 of the starts' time: the starts' mean length is the two sources' mean by the share. Read at every draw (live:
#                 the trainer's live_settings.env); the file is read at the start whenever PRO_START_P is on. 0 (the default):
#                 not one random draw more, the simulator as before.
#   MOMENT_WEIGHTED=1    a pro start's moment is drawn by the file's "weight" column (tools/people_moments.py: moments a few
#                 seconds before a weapon he lacks or a big item is taken, and moments with the map's key weapon owned, count
#                 more); a file without the column (the pros') is drawn evenly. 0: evenly, as before. Live as well.
#   GEN_START_SHARE=<share>   (2026-10-25, owner: "a generative way of putting people in random positions, stacks, ammo, weapons
#                 in possession, on the map some point in time in the game, with all the in game timers in a random state ... make
#                 sure they get placed in reasonable spots, and then we can bias the sampling toward the things we want to
#                 encourage"; "new for each round basically unlimited"; places "biased towards [the pros'] heatmaps, but tunable"):
#                 the share of the pro starts (PRO_START_P) that begin at a GENERATED moment, drawn fresh for every start
#                 (_gen_moment): the places from sim/gen_places/<map>.npz (tools/gen_places.py: every point of the walking map
#                 reachable from a spawn and tried in this simulator: free box, no lava / slime / water, stood one second he
#                 stays on the ground), drawn by the pros' heatmap there (with a uniform share); the clock uniform in
#                 GEN_T_LO..GEN_T_HI, a score drawn for it, each seat's health, armor, weapons owned, ammunition, weapon in hand,
#                 life and speed drawn, the enemy at least GEN_APART away, every item up or back in a random part of its
#                 time (a big item that is back: one of the two took it and knows when). Then it is a pro start in every way
#                 (_pro_start: both seats' truth, nothing known of the enemy). The bias: GEN_BIAS (default sim/gen_bias.json,
#                 re-read when it changes, every GEN_RELOAD seconds at most): {"heat": exponent on the pros' heat (0: uniform
#                 over the safe places), "uniform": share drawn uniformly, "own": the chance a weapon of the map is owned,
#                 "maps": {map: {"own": {label: + chance}, "hand": {label: weight in hand}, "near": {label: chance the first
#                 seat starts within GEN_NEAR of that item's spawn}}}}; near an item, it is there and not owned half the
#                 time (the pickup), owned the other half (its use). Read at every draw (live). 0 (the default): not one
#                 random draw more, the simulator as before. Counters: stats["gen_start"] (GEN_START_COLS).
GEN_START_SHARE = S.GEN_START_SHARE
GEN_BIAS = _paths.repo(S.GEN_BIAS)
GEN_PLACES_DIR = os.path.join(_paths.SIM, "gen_places")
GEN_T_LO, GEN_T_HI, GEN_APART, GEN_NEAR, GEN_RELOAD = 20.0, 580.0, 300.0, 320.0, 30.0
GEN_FAR = S.GEN_FAR        # (owner, 2026-10-25 ~22:45: "make the enemy spawn farther away and out of sight"):
#                 the enemy of a generated start at least GEN_FAR units away with no line of sight between the two (eye to eye);
#                 of 40 draws the first that is both, else the farthest unseen one, else the farthest
GEN_NEAR_S = S.GEN_NEAR_S    # (owner, 2026-10-25: "close needs to mean close in the sense of being able to
#                 walk to it quickly"): "near" an item = a place his ways reach it from in GEN_NEAR_S seconds or less (the route
#                 field's time: walking, pads, teleporters, the open jumps); an item with no way of its own: within GEN_NEAR units
GEN_START_COLS = ("generated starts begun", "of them placed near an item by the bias", "weapons owned (both seats, the map's, summed)",
                  "a big weapon in hand (both seats, summed)", "the bias file read")
PEOPLE_START_SHARE = S.PEOPLE_START_SHARE
MOMENT_WEIGHTED = int(S.MOMENT_WEIGHTED)
PEOPLE_MOMENTS_DIR = _paths.repo(S.PEOPLE_MOMENTS_DIR)
PEOPLE_START_COLS = ("pro starts from people's moments", "... counted seats begun", "... of them playing the person's seat",
                     "moments drawn by weight (either source)")
#   RUN_TARGET_W=1   (2026-10-25, owner's go: targeted practice for the items he never picks up): the item runs (ITEM_RUN_P:
#                 alone on the map from the game's spawn, his intention the target, paid by RUN_SCALE for the way gained and
#                 RUN_ARRIVE on taking it) draw their target by the map's weights in sim/run_targets.json ({map: {intention
#                 label: weight}}, tools/run_targets.py: from his own pickups a minute in whole games, the items he takes
#                 least weigh most) among the items lying there that his ways reach (_run_pick's rule, the walking map with
#                 its jump pads and teleporters), the next one drawn the same way when he has it. A map without a row in the
#                 table: evenly, as before. Read at every draw (live). 0 (the default): evenly, not one random draw changed.
RUN_TARGET_W = int(S.RUN_TARGET_W)
RUN_TARGETS = _paths.repo(S.RUN_TARGETS)
PRO_KIND = 3                 # (the game kind of its frames: a mid-game start's, or a spawn start's)
PRO_FRAMES = int(round(PRO_START_LEN / DT))
PRO_EARLY = 10.0                                           # (the counters: a start's first seconds)
PRO_START_COLS = ("pro starts begun", "pro starts ended", "frames of matches in pro starts", "of them in a start's first PRO_EARLY seconds",
                  "pro starts ended in the second half of the matches (the first seat is his)", "of those: he won", "level", "he lost",
                  "frags in pro starts (all seats)", "frags of the counted seats", "big pickups (mega, red, yellow) in pro starts, all seats",
                  "... of the counted seats", "pickups of any item, all seats", "the first seat's lead at the start, summed (abs)",
                  "counted seats begun", "of them with the worked-out stack (the demo's other player)", "the clock at the start, summed",
                  "his share of the frags in the ended starts (counted seats), summed", "ended starts with a frag")
MOMENT_P = MID_START_P + SPAWN_START_P + RAIL_START_P + PRO_START_P + FIGHT_START_P
assert FIGHT_START_P <= 0 or PRO_START_P > 0, "FIGHT_START_P takes its moments from the pro starts': PRO_START_P must be on"
MOMENTS = MOMENT_P > 0
assert MID_START_P >= 0 and SPAWN_START_P >= 0 and RAIL_START_P >= 0 and PRO_START_P >= 0 and GAME_P + LATE_P + MOMENT_P <= 1.0 + 1e-9, \
    "GAME_P, LATE_P, MID_START_P, SPAWN_START_P, RAIL_START_P and PRO_START_P are shares of the games' time"
assert MID_START_P + SPAWN_START_P + RAIL_START_P <= 0 or GAME_P > 0, \
    "MID_START_P, SPAWN_START_P and RAIL_START_P begin from moments of whole games: GAME_P must be on"
MID_LO, MID_HI, MID_PER_GAME = 60.0, 480.0, 2
MID_MEAN = GAME_LEN - 0.5 * (MID_LO + MID_HI)             # a mid-game start's length on average (for the shares)
RAIL_MEAN = MID_MEAN if RAIL_START_LEN <= 0 else min(RAIL_START_LEN, GAME_LEN - MID_HI)   # a rail start's length on average
RAIL_FRAMES = int(round(RAIL_START_LEN / DT))
RAIL_KIND = 3 if RAIL_START_LEN <= 0 else 4               # (the game kind of its frames: a mid-game start's, or a spawn start's)
SPAWN_BANK, MID_BANK = 256, 64
SPAWN_FRAMES = int(round(SPAWN_START_LEN / DT))
MOMENT_COLS = ("mid-game starts begun", "spawn starts begun", "mid-game starts ended", "spawn starts ended",
               "a start asked for with no moment saved: a whole game or another kind instead", "frames of matches in mid-game starts", "in spawn starts",
               "spawn moments saved", "mid-game moments saved", "respawns in whole games and mid-game starts", "of them with a believed enemy place",
               "mid-game starts ended in the second half of the matches (the first seat is his)", "of those: he won", "level", "he lost")
# what a moment does not hold: the map's and the setup's tables (some have as many rows as there are players or matches
# in one simulator or another), the group's fixed structure, and what only reports the step just made to the trainer
MOMENT_STATIC = ("cell_n", "cell_table", "floor_off", "hand_tab", "hi", "hold_feat", "hold_node", "hold_pos", "hurt_zones", "item_pos", "jump_a",
                 "jump_b", "jump_lab_off", "lo", "long_dirs", "pad_dest", "pads", "persona_p", "shot_fire", "shot_scarce", "shot_way", "spam_places",
                 "spawn_yaw", "spawns", "spots", "t_bins", "t_goal", "t_route", "t_turn", "tele_in", "tele_out", "up_dirs", "v02_pf", "v02_pp",
                 "v02_ways", "v02_zs", "view_grid", "w_table", "wall_dirs", "xpts", "open_first", "open_rank", "open_kind", "rule_tn", "hand_buf",
                 "foe", "fidx", "others", "grp", "slot", "legs_keep_who", "react_seat", "acquire_seat", "hold_seat", "wown_seat", "g_end",
                 "intent_live", "intent_changed", "intent_teach", "key_dec", "legs_live", "legs_on", "way_live", "legs_lab", "legs_wh", "win_pay",
                 "r_long", "op_lab", "pf_node", "emg_links",
                 "hd_ev", "hd_frames", "hd_clear", "hd_gr", "hd_z0", "hd_pos", "hd_w", "hd_gid", "hd_gid_ran", "hd_band",   # (HEAD_EVENTS)
                 "rail_m", "rail_t0", "rail_shot", "rail_pairs",    # (RAIL_START_P)
                 "pro_mm", "pro_t0", "pro_s0",                     # (PRO_START_P)
                 "pa_closed", "pa_since", "pa_pos", "pa_life", "stag_first", "mix_first", "_ov_eye", "_ov_fdir",    # (the pre-aim counters, STAGGER_START, MIX_FIRST, OWN_PROJ_VIEW)
                 "force_instr", "ins_drill", "ins_drill_t", "ins_drill_arm", "ins_drill_w", "force_quiet", "ins_spn", "ins_spfire",   # (2.1: a force and a drill are the seat's, not the moment's)
                 "rdr_m", "rdr_pat", "rdr_k", "rdr_dir", "rdr_tmr", "rdr_jump", "rdr_home", "rdr_u", "rdr_v", "rdr_lane", "rdr_d", "rdr_on",   # (RDRILL: a drill's
                 "rdr_prev", "rdr_ammo", "rdr_m0", "rdr_first",                                                                                       # state is the match's, never a moment's)
                 "rc_m", "rc_m0", "rc_first", "rc_on", "rc_leg", "rc_rep", "rc_t", "rc_lim", "rc_ghost", "rc_phi", "rc_k", "rc_t0", "rc_row",   # (RACE: a race's state is
                 "rc_int", "rc_new", "rc_st0", "rc_sw", "rc_fired", "rc_dmg", "rc_W", "rc_euc", "rc_log", "rc_fixq", "rc_g0", "rc_tg",       # the seat's, never a moment's)
                 "rc_legs", "rc_Tw", "rc_rows", "rc_own", "rc_gh", "rc_gh_t", "rc_gh_m", "rc_cut", "rc_ro", "rc_spl", "rc_rlspl", "rce_rng",
                 "rcl_path", "rcl_pos", "rcl_to", "rcl_vmax", "rcl_vsum", "rcl_gr", "rcl_buf", "rcl_legs", "rcl_t", "rcl_tn", "rcl_trip", "_rcl_last", "_rc_nd")
MOMENT_HIST = ("opp_hist", "v02_q", "drift_q")                          # the last frames' sightings: lists of tuples of arrays a player a row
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
TA_HEAD = len(ACTION_DIMS)                             # (LEGS_TURN_ADD) his turn correction while his legs carry him: the last output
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
MEM_COLS = np.array([0, 1] + [2 + int(w) for w in OBS_W])  # the columns of e_got that are inputs (see N_MEM)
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
N_FIGHT = (5 + len(OBS_W)) + 4 + 2 + 9 + 3 + 5
# Memory aids (2026-10-05, B-90: things a player keeps in his head), appended after the fight inputs:
#   the mega health and the red armor: known to have been taken (he took it or heard it taken) 1, and how long ago
#     as a share of its timer (35 s, 25 s) 1, for each: 4
#   what the enemy is known to have since his last death: mega 1, red armor 1 (heard or seen taken), each weapon
#     seen in his hands 9: 11
#   seconds since his own respawn 1; the enemy's last death known 1 and how long ago 1: 3
#   his own focus (see FOCUS_SECS): 1
N_MEM = 4 + len(MEM_COLS) + 3 + 1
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
N_INTENT = 13 + 32 + 2                                     # (+ 2 since v13: going for a yellow armor)
N_V9 = 4 + 12
MAX_CELLS, CELL_SIZE = 16384, 64.0                        # enough cells for the big maps (v9; the table is a file, not weights)
# v0.2 (2026-10-11; docs/runs/MANIFEST_v0.2.md section 2, docs/design/V16_ATTENTION.md: stage A of the attention model),
# the last N_V02 inputs, always there (zeros or "nothing known" where a map has no file). Nothing of the game changes
# with them. Positions are in his own frame (forward, left, up). Five groups, one after the other:
#   the game (V02_GAME, 3): the share of the round's time left; how loud he has been in the last V02_LOUD_T seconds (the
#     events hear() is called with: a frame of running steps counts a frame, a shot with anything but the gauntlet, a
#     jump or a landing V02_LOUD_EVT frames; 1 = heard all the time); he made such a noise in the last second while he
#     believed an enemy within earshot (seen or heard in the last V02_BY_KNOWN seconds, within EAR_RANGE of where he was
#     then). Not "an enemy heard him": that would tell him of an enemy standing still behind a wall.
#   his position (V02_POS, 10): his height above the place he believes the enemy is / 300; his height as a share of the
#     map's standing places below him; from sim/pro_places/<map>_cells.json for the cell (256 x 256 x 128 units) he
#     stands in: how a pro seen standing there fares against what his stack would give anywhere (/ 0.3), its sightings
#     (log, against the map's busiest cell), the pros' weapon in hand there (rockets, rail, lightning), the share of
#     their sightings there that they push, and that the cell has numbers; how many of the eight places below he has a
#     clear line to / 8.
#   the enemy as he believes him (V02_BEL, 21; in a group: the enemy he attends to, a reaction time after his attention
#     turned, as the older inputs of the enemy's place): that he believes anything (seen or
#     heard in the last V02_KNOWN seconds, in this round, and not known dead since) and where (his last known place and
#     a second of his last known movement) / 1500; seconds since he last heard him / 20 (running within HEAR, any sound
#     of hear() or _hear()) and where / 1500; how far he can have got since (400 units a second, to 3000); the way in
#     seconds from where he stands to the believed place, and from there to the mega and to the red armor (/ 15; 1 =
#     none, or nothing believed); the damage dealt to him this life / 200; seconds since his life began (/ 60: since the
#     frag he made or heard, else since the round began) and that the frag is known; how often he heard or saw him take
#     the mega, the red armor, a yellow (or green) armor this life (/ 2); rockets, rail, lightning seen in his hands.
#   the items (V02_ITEMS, 13: the nine SLOTS and the four more items, in the order of their own inputs): seconds since HE
#     last took the item of that slot / 40 (1 = never in this round).
#   the places (V02_SLOTS x V02_PF = 8 x 12): the places of sim/pro_places/<map>.json (where the pros' shots land with
#     nobody in view) nearest to him, nearest first: where / 1500, how far / 2000, a clear line from his eyes (traced every
#     V02_SEE_EVERY frames a player, kept between), how far from the believed place / 1500, the place's share of the pros'
#     blind shots / 15, how often they meet and hit the enemy there / 100, how a pro seen standing there fares / 0.3, that
#     it is the place nearest to the believed one, and that the slot holds a place.
# A sighting reaches them as late as it can reach the older inputs (his reaction time, and a frame for a used-up focus).
# What step() keeps for them, and a game server's plugin must (it calls observe() only): note_noise(), note_take(), the
# reset at a round's start (_v02_round), v02_left; hear(), _hear(), note_death() and _fresh() do their part themselves.
V02_GAME, V02_POS, V02_BEL, V02_SLOTS, V02_PF = 3, 9, 18, 8, 9
V02_ITEMS = len(SLOTS) + N_XITEMS
N_V02 = V02_GAME + V02_POS + V02_BEL + V02_ITEMS + V02_SLOTS * V02_PF
V02_KNOWN, V02_BY_KNOWN, V02_LOUD_T, V02_LOUD_EVT = 20.0, 3.0, 3.0, 8.0
V02_SEE_EVERY, V02_SEE_TOL, V02_SEE_LIFT, V02_WAY_MAX = 8, 24.0, 8.0, 15.0
# Stage B part 2: the last N_B2 inputs, always there (zeros on a map without sim/pro_holds/<map>.json; the same with
# TARGETS on or off, but for "his target"). For each of the map's eight holding places, in the file's order (slot j is
# the intention "place j"), B2_F numbers: where it is in his own frame (forward, left, up) / 1500; the way to it in
# seconds along the walking map / 15, capped at 1 (1 = none; the table of N_V02's ways); the pros' share of holds
# there, per cent / 10, capped at 1; how a pro seen standing there fares against what his stack would give anywhere /
# 0.3, between -1 and 1; that it is his target now; that the slot holds a place.
B2_F = 7

__all__ = [_k for _k in dir() if not _k.startswith("__")]      # (every global, the private ones too: the next file imports them all)
