"""(carry stage 4) the game's shared names, part game_base3: lines 2591 to 3706 of the module as it stood before the split."""
from game_base2 import *  # noqa: F401,F403  (the files before this one, in order)
# v0.3.1, B-257 (the owner, 2026-10-15: "he should have a belief about my stack ... an expectation of the enemy's health +
# uncertainty"): the enemy's stack as he believes it, the group "enemy stack" (one input; zeros with EN_STACK off; with it off nothing
# else changes). Worked out from his senses only, never from the enemy's true health: a filter he keeps in his head, a
# mean and a variance for the enemy's health and for his armor, per other player of his group (in a group the inputs
# are about the enemy he attends to, as the other enemy inputs):
#   a known spawn (the frag he made or heard: note_death; a round's start: _v02_round): health 125, armor 0, exactly;
#   health and armor over 100 tick down 1 a second, as in the game (exact);
#   a pickup heard within HEAR_EVT (1,200 units) or seen (note_take: every health and armor item, the rule of the game the
#     simulator uses: health +5 to 200, +25 and +50 only under 100 and to 100, the mega +100 to 200, armor to 200);
#   the damage he deals that player (his own hits only, never his own splash, and not the blow that kills: es_dmg, which
#     step() fills from the hits of the frame and a game server's plugin from the game's count of the damage he dealt,
#     note_dealt()) is taken off as the game takes it (armor soaks ARMOR_ABSORB of it while it lasts, the rest is health);
#   a pain sound heard (pain_t, pain_b: the bands under 25, 25 to 49, 50 to 74, 75 and over) pins the health into its band
#     (the three low bands set its spread to the band's; "75 and over" only lifts a mean below 75);
#   while that player is not in his view, the belief drifts toward what an unseen enemy's stack is on average (ES_MU_H,
#     ES_MU_A) and its spread grows toward that of an unseen enemy (ES_SD_H, ES_SD_A), with the time constant ES_TAU: the
#     items he may have taken unheard, the damage he may have taken from others, his own rockets and falls (an
#     Ornstein-Uhlenbeck prior; the four numbers are measured once in self-play, as a player knows from experience what
#     an enemy he has not seen for a while is likely to hold: ES_* below, and ES_TAU chosen against the truth: RESULTS 2026-10-15 21:15).
# The inputs: expected health / 200, expected armor / 200, expected health and armor together / 300, the spread (the
# standard deviation of the two together) / 150, seconds since the estimate was pinned (a known spawn, or a pain sound of
# the three low bands) / 30 capped at 1, "the estimate is weak" (expected health and armor together under ES_WEAK).
# Zeros in movement rounds and solo rooms (no enemy). A late round (LATE_P: drawn stacks) begins with nothing known: the
# unseen enemy's average and spread. What step() keeps and a game server's plugin must (it calls observe() only):
# note_take(), note_death(), _v02_round() and the pain sound (pain_t, pain_b, in a group pain_src) as the plugins keep them
# for v0.2's inputs; note_dealt() for every hit he lands on a living enemy; _es_set() for a seat a newcomer takes; on a frame
# on which observe() is not called, _es_update() (the plugins' v02_tick). The filter advances a frame at every observe():
# call observe() once a frame (as for v0.2's clocks).
EN_STACK = True
N_ES = 1                                                   # (the group "enemy stack": the seconds since his belief was pinned)
ES_MU_H = S.ES_MU_H
ES_MU_A = S.ES_MU_A
ES_SD_H = S.ES_SD_H
ES_SD_A = S.ES_SD_A
ES_TAU = S.ES_TAU
ES_BAND_VAR = 25.0 ** 2 / 12.0                             # the spread of a health known to lie in a band of 25
EN_ON = False or True
N_HEAD_EVENTS = 32                                         # (the head's events, HEAD_EVENTS: never counted; head_events() gives zeros)
N_RAIM = 20
RAIM_FAR, RAIM_WALL, RAIM_WALL_N = 4096.0, 192.0, 8
PF_SLOTS, PF_F = 3, 13
N_PREF = PF_SLOTS * PF_F
PF_SELF, PF_LIFT, PF_TOL = 160.0, 2.0, 24.0
N_EMG = 8
EMG_EVERY, EMG_FRESH, EMG_STEPS = 4, 5.0, 96
# DRIFT_IN=1 (v0.3.8, the owner, 2026-10-20: "promising"; a PLAY_VAR, off by default), the last N_DRIFT inputs: how fast the
# enemy slides across his screen. The crosshair-to-enemy angles he already reads (opp_feat's coarse and fine yaw and pitch)
# are where the enemy is against the crosshair; a person also sees directly how fast that gap changes. The rate is the
# frame-to-frame change of exactly those perceived angles (the "known" enemy: his reaction and focus delays, the sight
# error PERCEPT_SIGMA / PERCEPT_TAU with the flinch, PERCEPT_SPEED, ZOOM_PERCEPT), his own view turn included as on a
# screen, in degrees a second. No truth: the sight error's own wander passes into the rate (at aim level 3 about 13 deg/s
# a frame on the raw rate, about 5 on the smoothed one, measured on testlab). On top of it, all named and all placeholders
# until pro-play measurements set them (the owner's standing policy of 2026-10-20):
#   DRIFT_DELAY  ms more before a motion is read than a place (0: the place's own delays only, which the rate inherits)
#   DRIFT_SIGMA  deg/s, a slowly wandering error on the rate (correlation time DRIFT_TAU s) beyond what the sight error gives
#   DRIFT_WEBER  the rate is read this share off (a wandering scale error, correlation time DRIFT_TAU): speed discrimination
#                in people is 5 to 10 % at best (Weber fraction), 0.10 a placeholder
#   DRIFT_MIN    deg/s: a slower slide is not noticed (reads 0); 2 a placeholder (a still-ish target)
#   DRIFT_SMOOTH s: the smoothed pair's decay (a person's motion sense integrates over about 0.1 s)
# Zeros with the enemy not in view (as he knows it: the delayed sighting), while dead, on the first frame of a sighting (no
# rate before two perceived frames), on a frame where the delay picked changes (focus), on a teleport or a respawn of either
# (a jump of 64 units in a frame) and when the attended enemy changes (groups). The inputs: the rate yaw / 180 and pitch / 90
# (clipped to -1..1; the sign of the angle inputs: + yaw = the enemy moves left of the crosshair, + pitch = down), then the
# same smoothed. A token of its own ("drift", sim/attn.py's LATE2, after every older kind: older networks keep their rows;
# tools/v038_init.py gives it with its gate shut). A plugin needs nothing more than observe() once a frame (it keeps the
# state; the plugins clear it where they clear opp_hist and on frames without observe()).
DRIFT_IN = False
N_DRIFT = 4
SM_SLOTS, SM_F, SM_GROUP = 8, 13, 200.0                    # (with groups the ten maps hold 7 to 12 places)
N_ITEMS = SM_SLOTS * SM_F + 1                              # (the last slot's first column: it holds a place; the slots before it
#                                                             always do on the ten maps, so theirs is not made)
# (1.7, COMBAT; docs/runs/1.7/BUILD.md part 6: "the point to watch or shoot as a few inputs of the hands (its direction from his view,
# its distance, its height), beside the way") the last N_ORD inputs (group "b17 order", one attention token): the order he follows
# (cut off, spam, break off: one-hot; the target as chosen: none), whether its point is one to shoot (spam), and the point to watch or
# shoot: its direction from his crosshair (sine and cosine of the yaw, the pitch / 90), its distance (/ 2000, at most 2), its height
# from him (/ 200, -3 to 3), valid. The point: an order's look point (cut off: the brain's place for the enemy at its horizon; spam:
# the spam point; break off: the brain's place 1 s ahead); the target as chosen: the enemy, where he believes him; a holding place,
# the first of the brain's places 1, 2, 4 s ahead its lane sees; an item, the brain's place 1 s ahead. All from his own senses and his
# brain. Zeros with COMBAT off.
N_ORD = 10
# (1.7b, docs/runs/1.7/1.7b/CARD.md part 6; the owner, 2026-11-06 evening: the yellow armors' timers "can't hurt, as long as it doesn't
# increase the latency too much") the last N_YT inputs (group "b17b timers"): for the yellow armor and the second yellow armor, as
# the mega's and the red armor's have been since v6 (the group "memory"): known to be taken (1: he took it, heard it taken or saw its place empty;
# ITEM_BELIEF's books, bel_t, which every player keeps already) and the seconds since, against its 25 s (/ 25, at most 2; 0 while not
# known). Zeros where the map has no such item or ITEM_BELIEF is off. From his own senses only (the heard error of SENSE_MINOR).
N_YT = 4
# (2.0b, docs/runs/2.0/2.0b/CARD.md part 2, docs/design/SPACE.md; sim/space.py: the table of a map) SPACE_IN=1 (a PLAY_VAR: a network
# trained with it plays with it; off: the columns are zeros and nothing is kept) the last N_SP + N_SPT inputs, all from his own
# belief of the enemy: his place = where he sees him, else where he believes him (the rule's belief or, for a life on the brain,
# the brain's: _sp_bel); his weapon = the one last seen in his hand (the machine gun before any sighting and after his death).
# The table spreads that place over the ground the enemy can walk to within 1.5 s. Every column times SPACE_GATE (live, 0 .. 1;
# a PLAY_VAR too: a save plays at the gate it was trained at).
#   group "b20b space" (N_SP = 8): he believes a place (0 or 1); the threat on him and the threat he puts on the enemy's place
#   (damage a second / SP_DMG, at most 1.5); the edge (the second less the first; -1.5 .. 1.5); the direction, in his view's frame
#   (forward, left), of the neighbouring walking point with the least threat, times its gain (/ SP_GAIN, at most 1); that gain;
#   the map's cover (his share of the zones less the enemy's, by their size; -1 .. 1)
#   group "b20b targets" (N_SPT = 3 for each intention, in INTENTS' order; zeros for "none", the enemy, a target the map has not):
#   the threat on the target's place; the edge he would have standing there; the most threat on the next SP_HOPS points of his way
#   to it (an item's way; a holding place: its own place)
N_SP = 8
N_SPT = 3 * len(INTENTS)
SPACE_GATE = S.SPACE_GATE
assert 0.0 <= SPACE_GATE <= 1.0, "SPACE_GATE must be within 0 .. 1"
SP_DMG, SP_GAIN, SP_HOPS = 40.0, 20.0, 6
# (2.0b part 3) the pay by the place, live, zero-sum between a duel's two players, from the true places and weapons:
#   EDGE_PAY=a    a second pays a times the edge (the damage a second he puts on where the enemy is less what the enemy puts on
#                 where he is: sim/space.py). 0: off. The ledger's term "edge"
#   COVER_PAY=a   a second pays a times his cover of the item ground less the enemy's (-1 .. 1): the places of the mega, the red
#                 and the yellow armors (weight 1 while there or back within SP_ITEM_SOON seconds, else SP_ITEM_AWAY) and of the
#                 rockets, the rail and the lightning gun (SP_ITEM_AWAY); a cover of space.COVER_SCALE damage a second = 1.
#                 0: off. The ledger's term "cover"
EDGE_PAY = S.EDGE_PAY
COVER_PAY = S.COVER_PAY
assert 0.0 <= EDGE_PAY <= 0.01 and 0.0 <= COVER_PAY <= 0.1, "EDGE_PAY within 0 .. 0.01, COVER_PAY within 0 .. 0.1"
SP_ITEM_SOON, SP_ITEM_AWAY = 10.0, 0.3
SM_KINDS = {("hp", 5): 0, ("hp", 25): 1, ("hp", 50): 2, ("ar", 5): 3, ("ar", 25): 4}
# FIRE_QL=1 (v0.3.8, off by default; a PLAY_VAR: the plugins follow it; meant with RL_QL and MISSILE_POINT): every
# weapon fires on the frame of the command, as Quake Live does for a driven bot, not one frame later (fire_q; the rocket
# already does under RL_QL). How the game makes the shot (minqlx/botctl.c: the frame's command is moved as three, the
# press in each, the pitch final from the first and the yaw a share of the turn on each, y0 + turn * 8/25 on the first;
# the game fires in the first, after its 8 ms of movement, before G_RunFrame, so at the frame start's level time):
#   instant weapons (rail, lightning, machine guns, shotgun, gauntlet): from the eye after the first substep, along its
#     yaw and the final pitch, at the enemy where he stood at the frame's start, with the crouch he had then (the
#     game's own bot is moved after ours in its frame; a person's last command is at or before it: where his inputs
#     showed him);
#   rocket (with RL_QL): RL_QL's launch along that same yaw and pitch (RL_QL alone: the final yaw);
#   plasma and grenade: from the muzzle FIRE_MZ ahead of that eye (cut to whole units toward zero), its velocity cut
#     to whole units too (Quake 3's SnapVector on trBase and trDelta; the rocket's velocity as well), on the command's
#     frame, FIRE_FLY of flight at the frame's end (the game's 25 ms prestep and the frame: a driven bot's command runs
#     before G_RunFrame, at the frame start's level time). Fitted on weaponlab5's 29 grenades (2026-10-10, an AI-driven
#     bot: made inside G_RunFrame, so 25 ms of flight at that frame's end): a 26-unit eye, 5 units ahead, cut toward
#     zero, velocity cut, 25 ms: every first position within 0.43 units (mean 0.09; the record has one decimal); 14
#     ahead with 17 ms: 3.7 off. RL_QL's own fit agrees: 14 + 42 units at 1000 u/s = 5 + 51. A grenade's fuse counts
#     from the frame's start; what the first part of that flight meets (the enemy where he ends the frame, a wall) it
#     meets on this frame;
#   machine guns: the scatter of Quake 3's Bullet_Fire (a random angle, each axis a uniform share of it), MG_SPREAD wide
#     (its width not measured in the game: weaponlab3's machine guns at 400 units hit with every bullet);
#   shotgun: the pellets that hit are the expected share rounded, not a random draw: the game's pattern is fixed
#     (weaponlab3, 2026-10-03: 100, 60 and 25 damage at 100, 300 and 600 units on every repeat; the rounded share of the
#     simulator's spread gives exactly 100, 60, 25).
# The plugins send every press at once (duelbot.drive: no press_q hold; the rocket's only with RL_QL).
FIRE_QL = True
KNOCK_QL_F = {2: 1.75, 3: 1.0, 7: 1.0, 4: 1.0}           # LG, MG, HMG, SG (the weapon indices: RL, RG, LG, MG, SG, GL, PG, HMG, G)
HS_W = np.array([k_ != "proj" for k_ in W_KIND], bool)    # (FIRE_QL) the instant weapons
FIRE_MZ, FIRE_FLY = 5.0, 0.050                            # (FIRE_QL) the plasma's and the grenade's muzzle and first flight
# The senses as a person has them (v0.3.8; the input audit of 2026-10-20: scratch patches measured on v0.3.7's network, then
# made switches here). All PLAY_VARS, all off by default; off, the simulator is what it was (fixed runs, bit for bit).
#   HEAR_FIX=1       (with HEAR_QL for the walls) hearing by the game's events. Footsteps are events: one every HF_STEP_DT
#                    seconds (0.55) while a player is on the ground faster than HF_STEP_SPEED (150 units a second), not
#                    crouched; the first at once. A jump (off the ground, going up) is one too; in the air there is no
#                    step. The enemy's believed place (known) is set from a sound only on a footstep or a jump of his on
#                    that frame (no longer from every frame he runs faster than 250 units a second), with one direction
#                    error a sound (HF_DIR degrees, 10) and one error of the distance along it (HF_LOUD, a share: 0.3),
#                    the height HF_UP units off (40). The ear inputs (N_EAR): the same footsteps in place of every running
#                    frame (shots, jumps and landings as before); an event's own direction error (HF_DIR) and loudness
#                    error (HF_LOUD), once a sound; the closing-speed column 0 (a sound does not tell it); a weapon's hum
#                    (heard every frame) has a direction error that drifts (HF_HUM_TAU seconds, 1) instead of a fresh one a
#                    frame. The plugins make the same events (_hf_steps) and place the enemy by the same rule (_hf_place).
HEAR_FIX = True
HF_STEP_DT = S.HF_STEP_DT
HF_STEP_SPEED = S.HF_STEP_SPEED
HF_DIR = S.HF_DIR
HF_LOUD = S.HF_LOUD
HF_HUM_TAU = S.HF_HUM_TAU
HF_UP = S.HF_UP                       # (units: the height error of a sound)
HF_STEP_FRAMES = max(1, int(round(HF_STEP_DT / DT)))
#   VEL_FIX=1        the enemy's velocity as a person reads it, wherever his inputs use it (the velocity inputs, his speed when
#                    last seen, the believed place v02_bel that is made of it, the lead of a rocket or a plasma ball, the
#                    rocket's floor aim point): VEL_DELAY_MS old (200: the same as before, now a setting), times a scale error
#                    that drifts (VEL_WEBER, a share of the speed, 0.2; VEL_TAU seconds, 0.3), and below VEL_MIN units a
#                    second (30) read as standing still.
#   RANGE_FIX=1      the distance to an enemy in view judged by eye: his place (as the sight error leaves it) moved along
#                    the line from the eyes by a share of the distance that drifts (RANGE_WEBER, 0.15; RANGE_TAU seconds,
#                    0.5; at most half the distance); every input built on that place takes it (his place, his apparent
#                    size, the lead's flight time, the grenade arc, the rocket aim, the believed place).
#                    Both are kept in observe(): the plugins have them as they are.
VEL_FIX = True
VEL_DELAY_MS = S.VEL_DELAY_MS
VEL_WEBER = S.VEL_WEBER
VEL_TAU = S.VEL_TAU
VEL_MIN = S.VEL_MIN
RANGE_WEBER = S.RANGE_WEBER
RANGE_TAU = S.RANGE_TAU
#   PROJ_FIX=1       (with PROJ_SEE) an enemy projectile as a person sees it: noticed only after PROJ_NOTICE_MS (100) in his
#                    sight on end (the view cone, a clear line); what he reads of it (place, speed, and the closest pass and
#                    its time worked out from them) is PROJ_READ_MS (100) old; a grenade's fuse only if he has seen it on
#                    every frame since it left (else the fuse input reads 0, as at its end). A projectile is followed by its
#                    slot (a new one when the slot's age goes back); the plugins keep a projectile in one slot while it
#                    flies (sync_world), as the simulator does.
PROJ_FIX = True
PROJ_NOTICE_MS = S.PROJ_NOTICE_MS
PROJ_READ_MS = S.PROJ_READ_MS
#   SENSE_MINOR=1    the small ones, together: (a) the enemy's facing, crouch, being in the air and weapon in hand are read
#                    as he was one reaction time ago (the same old sighting as his place: opp_hist's pick; sm_hist keeps
#                    them), his facing with an error that drifts (SM_FACE_DEG, 15 degrees; SM_FACE_TAU, 0.5 s): the enemy
#                    inputs (his facing from where he was seen then), his body inputs, the weapon seen in his hands, and the in-air of the lead and the rocket aim;
#                    (b) a dropped weapon's time left only for a player who saw or heard the death (the killer, the dead,
#                    one with the dead in view or within earshot: drop_kn), else 0; (c) only a railgun's or a lightning
#                    gun's line is seen as a trail (no machine gun, shotgun or heavy machine gun lines); (d) a big item's
#                    pickup known only by its sound (not seen) starts his item clock with an error (SM_ITEM_SD, 0.75 s):
#                    it_t (the mega and the red armor) and ITEM_BELIEF's bel_t. All kept by the simulator's own calls,
#                    which the plugins make too (observe, note_pickup, note_shots); the duel plugin shows a dropped
#                    weapon's time to both (in a duel the killer and the dead know of every death that drops one).
SENSE_MINOR = True
SM_FACE_DEG = S.SM_FACE_DEG
SM_FACE_TAU = S.SM_FACE_TAU
SM_ITEM_SD = S.SM_ITEM_SD
#   HAND_BAND=1      a hand's bandwidth (the owner, 2026-10-20: "some kind of low pass filter on his LG aim"; every weapon,
#                    the hand is the same): the view's velocity follows the hand's (mv, after its smoothing and the flick
#                    cap) through a low-pass whose cutoff rises with the view's own speed, per axis: HB_FC Hz (4.0) plus
#                    HB_BETA Hz (0.5) for every degree a frame it turns (the one-euro filter's rule): small corrections are
#                    smoothed, a flick is let through. Sized offline on save 220's own commands while firing lightning
#                    (aim tables of 2026-10-20): yaw acceleration rms 4,600 -> 2,610 deg/s2, reversals 8.3 -> 4.8 a
#                    second, the view rate's power above 4 Hz 0.43 -> 0.27 (the pros: 2,455, 4.6, 0.29); a small step
#                    (0.8 deg/frame) at 50% / 90% in 50 / 100 ms (25 / 50 today), a flick (20 deg/frame) 66% -> 60% of its
#                    turn in 8 frames. The hand noise then rides on the filtered velocity. hb keeps the view's velocity; it
#                    is reset with mv. Scripted players are not filtered. The plugins call the same _hand_band.
HAND_BAND = True
HB_FC = S.HB_FC
HB_BETA = S.HB_BETA                                  # (HB_CODIR: a per-player setting, a value a seat: game/game_seats.py)
# ---- 3.0a (docs/runs/3.0/3.0a/CARD.md, owner 2026-12-04). Every switch off by default: the simulator before, bit for bit.
#   HAND6=g        (live, 0..1, 0 by default; with HAND6_ON) aim6's hand: one smooth second-order low-pass on the turn command
#                  (yaw and pitch), two equal first-order stages, each k = 1 - exp(-2 pi HAND6_FC DT), HAND6_FC (live, 8 Hz).
#                  It replaces the old chain (MOUSE_SMOOTH inertia x AIM2_SMOOTH_K, the flick cap, HAND_BAND's speed-dependent
#                  band) through a blend: the view's velocity = (1 - g) x the old chain's + g x the new filter's, both filters
#                  advanced every frame from the same command (policy players; scripted players keep the old chain). The flick
#                  cap (TURN_CAP) is applied to the new filter's input (yaw), so its output never exceeds it (two convex stages);
#                  the hand noise rides on the blended velocity, then the mouse pad, as before. The inputs that showed the
#                  inertia's velocity (mv: his own view-speed inputs and the movement network's) show the same blend.
#                  HAND6_ON=1 (a PLAY_VAR) builds it; at HAND6 = 0 the old chain exactly.
#   EVT_DELAY=1    (a PLAY_VAR) every input made from the enemy's state or actions that reached him faster than his reaction
#                  delay (the shot, reload and trail inputs, the pain inputs with the enemy's health quarter, the enemy's event
#                  sounds and the hearing inputs, the hits dealt and taken, the memory of his pickups and death, the believed
#                  stack, the dodge inputs' beam and felt damage, the crosshair-on-him box height, the space inputs' "enemy
#                  dead") is delivered his reaction delay late (the same per-player delay as his place: opp_hist's pick).
#                  A delay line per block (evd_hist), kept and read in observe(), not cleared on a respawn (as opp_hist).
#   ZOOM_OFF=1     (a PLAY_VAR) a policy player's zoom is always off: limit_keys sets his zoom choice (action column 8) to 0.
#   TRAIL_EAR_FIX=1 (a PLAY_VAR) TRAIL_RELOAD no longer widens the reach of the enemy's event sounds (HEAR_EVT stays 1,200).
#   LEGS_KEY_FIX=1 (a PLAY_VAR) the movement network's key-budget input is read on its own training scale: the budget's share of
#                  the bucket (key_tok / KEY_BURST) times the movement network's bucket (movement_env.KEY_BURST), so it lies in
#                  0..1 there whatever KEY_BURST is.
ZOOM_OFF = True


globals().update(_aim6_values())
DQ_JUMP_MS = S.DQ_JUMP_MS
DQ_WADE = S.DQ_WADE
DQ_PICK_Z = S.DQ_PICK_Z
PICK_Z = DQ_PICK_Z                    # an item's reach in height (|dz| under it)
# CROUCH_FIX=1 (2.4i, off by default; a PLAY_VAR): exact Quake Live crouch rules: (a) <56 u ceiling blocks stand-up
# (self.duck stays True when PM_CheckDuck allsolid keeps PMF_DUCKED), (b) 2x crouched fall-damage delta (bg_pmove.c:1118),
# (c) crouched shotgun target bounds (z-4, vertical half-height 20 u instead of 28 u).
CROUCH_FIX = True
# v0.4.2a (docs/v0.4.0/RUN_v0.4.2a.md; the trainer's --rule-fade): what the simulator itself did with the old hand-built belief
# of the unseen enemy (v02_bel, v02_bel_ok, the stack filter es_h + es_a) moves to the brain's answer on the fade's gate g.
#   BRAIN_READ=1   (a PLAY_VAR) at each life's start (_fresh) a draw with chance g, his seat's (set_brain_g; the trainer sends his
#                  g for his seats and the league file's for the league's), on its own random stream (brain_rng: the game's
#                  stream is never touched, so g = 0 is exactly the simulator without it). A life drawn "on the brain" reads
#                  the brain's answer of the frame (brain_in: the trainer's token answer, sent with the actions; in the checks
#                  test_suite.Policy.brain_answer) in place of the rule in: the legs' look point (_legs_c2, LEGS_LOOK), the
#                  hunt's target (_trip_goal, HUNT), the item lesson's silences (_rule_contested, RULE_CONTEST; RULE_HUNT by
#                  the brain's stack band: its odds times BRAIN_BAND_MID), the openings' "enemy near the item" (_open_step).
#                  The brain's place counts as believed while the answer is there and he saw or heard the enemy within
#                  BRAIN_KNOWN seconds (the same raw clock as the rule's: V02_KNOWN; 0: whenever there is an answer). A life on
#                  the brain with no answer believes nothing (it never falls back on the rule). Left on the rule: the
#                  AWARE_LOG, the readout's yardstick (aux).
#                  Counted: stats["brain_lives"] (his lives begun, on the brain), stats["brain_read"] (per reader of
#                  BRAIN_READERS: seats read, on the brain), stats["brain_err"] (per band of BRAIN_ERR_BINS, seconds since
#                  seen, out of view, both believing: frames, the rule's place error, the brain's).
#   BLIND_BRAIN=1  (a training switch: a pay; the owner's word 2026-10-23) BLIND_RULE's pre-fire exemption (a hitscan shot
#                  within PREFIRE_R of where the enemy must be, in the first PREFIRE_T seconds unseen) and the blind rockets'
#                  "near where he thinks the enemy is" / "on a way from there" read the brain's place for a life on the brain
BRAIN_READ = True
BLIND_BRAIN = S.BLIND_BRAIN
#   BLIND_AHEAD=1  (v0.4.3, a training switch beside BLIND_BRAIN; the owner, 2026-10-23: "no cost to spam/prefire where he expects
#                  the enemy is/will be", "it probably should be 'will be'") for a life on the brain, the waiver also where the
#                  brain says the enemy WILL BE: its readout ahead (sim/ahead.py "fut": his place in 1, 2 and 4 s, kept in map
#                  coordinates at the brain's tick; the trainer sends it with the answer, brain_in's "fut") within PREFIRE_R of
#                  the crosshair's line (a billed hitscan shot, seen_t up to BLIND_AHEAD_T seconds, 6) or within BLIND_NEAR of a
#                  blind rocket's landing (blind_rl_how's sixth column, "ahead"). A cost waived, never a pay; no answer ahead
#                  (none sent, a reset, the brain's answer not believed: brain_ok): nothing waived. Off: as before, bit for bit.
BLIND_AHEAD = False
BLIND_AHEAD_T = S.BLIND_AHEAD_T
#   BLIND_AHEAD_P=p  (v0.4.3; a LIVE_VARS name: live.json opens it slowly) with BLIND_AHEAD=1, the chance that a life (drawn at its
#                  start with BRAIN_READ's draw, brain_draw) has the waiver on "will be": a life on the brain AND drawn with chance
#                  p. Its own random stream (ahead_rng: the game's and the brain's streams are never touched), one number a seat
#                  at every life's start whatever p is: p = 0 is exactly BLIND_AHEAD off in play and pay. Unset: 1 (every life on
#                  the brain, the switch as first built). Counted: stats["ahead_lives"] (his lives begun, with the waiver).
BLIND_AHEAD_P = S.BLIND_AHEAD_P
if not 0.0 <= BLIND_AHEAD_P <= 1.0:
    raise ValueError("BLIND_AHEAD_P must be within 0 .. 1")
BRAIN_KNOWN = S.BRAIN_KNOWN
BRAIN_BAND_MID = np.array([37.5, 100.0, 162.5, 250.0], np.float32)    # the stack bands' middles (under 75, 75-124, 125-200, over 200)
BRAIN_READERS = ("legs_look", "hunt", "contest", "rule_hunt", "open", "blind")
BRAIN_READERS = BRAIN_READERS + ("cover24", "splash24")
BRAIN_ERR_BINS = ("0-2s", "2-5s", "5-10s", "10s+")
# (2.1, docs/runs/2.1/INSTRUCTION.md; owner, 2026-11-10: "It decides between a suite of questions, recurrently, with instructions that
# feed to hand for execution") INSTR=1 (a PLAY_VAR): the instruction the strategy head sends the hands, given every head tick through
# instr_in() (the trainer, a drill, a check's hook, a game server's plugin): a verb (INS_VERBS), a place (a target of INTENTS and / or
# a point of the map), a point to watch or shoot, a weapon, and the seconds until the enemy is expected at the point. Everything about
# the enemy in it is the giver's belief (the brain's), never the truth. While a seat is under one:
#   his target is the instruction's (read at once and held, as force_intent); a place that is a point of the map goes to his way and
#   the point to his legs' look through _bel_src, as the order's of 1.7 did;
#   its state (INS_ON_WAY, INS_DOING, INS_DONE, INS_FAILED: _ins_step, from what he sees and knows only) is kept every frame;
#   the last N_INS inputs (group "b21 instruction") carry it: the verb (8, one of them "none"); doing, done, failed (3); how long he
#   has been on it (seconds / 10, at most 2); the place (5: from him, turned to his facing: forward, left / 1000 within -2 .. 2, up /
#   200 within -3 .. 3; the seconds of walking there / 10, at most 2; a place is given); the point (5: sideways from his crosshair /
#   180 degrees, up or down / 90, its distance / 1000, at most 3; inside his field of view; his eye has a clear line to it); the weapon
#   asked for (NW) and that it is in his hand (1); the firing solution on the point for that weapon (7: there is one (rockets, plasma,
#   grenades within reach); the flight time / 2, at most 2; where to aim, sideways / 180 and up or down / 90 (the grenade's arc in
#   it); the time the enemy is expected there is known; that time / 4, at most 2; the flight time less it / 2 within -1 .. 1: 0 = it
#   lands as he arrives).
# Off, or a seat under none: the columns are zeros and nothing else is changed (no draw is made, nothing kept that anything reads).
INSTR = False
# DESC_OX=1 (2.2a, docs/runs/2.2/DESIGN.md; the outlook that scores a description of a play): the order's map numbers (sim/order_maps/<map>.npz)
# are loaded without COMBAT or INSTR, so order_feat() gives the 17 targets' numbers (the way's seconds from him and from where he believes the
# enemy, the place's height, range and direction, its sight of the enemy's coming places, the item's state as he knows it) and the situation
# (contact, his health and armor, the weapon in his hand) for the trainer's description of each target. A read only: nothing of the game reads
# them without COMBAT or INSTR (off and on: the simulator to the bit; proven by a fixed-seed replay, docs/runs/2.2/2.2a)
DESC_OX = False
# INS_BIND=1 (2.1a; the owner, 2026-11-12: "I think that makes sense"; a PLAY_VAR): THE WEAPON ASKED FOR IS BINDING. While a seat is
# under an instruction that names a weapon he owns with ammunition (the gauntlet: owned), his weapon key's action is that weapon's
# (ins_bind_act(): 0 keep where it is in his hand, 1 + the weapon else), set after his own draw and before the finger limits, so
# the hand reads it at its own rate and the game's weapon-switch time stays. An instruction that names no weapon, or "none": his
# own choice stands. For as long as the instruction stands (the head re-reads every HEAD_EVERY frames). env.ins_bind_a [n]: the
# action set this frame (-1: his own stood), for the trainer's mask (the weapon key gets no policy gradient and no entropy bonus on
# those frames: 1.7c's path, b_wd); stats["ins_bind"]: [his hand's readings alive, of them bound, of them the binding was not his
# own pick, weapon changes]. Off, or INSTR off: nothing of it runs (bit-identical).
INS_BIND = False


# (2.1, second pass; owner, 2026-11-11) the verb "check": go where he can see the place the brain expects the enemy at, to find out
# (doing: on his way; done: his eye has a clear line to that place, or the enemy is noticed in view; it never fails by itself).
# And a sixth field, quiet (0 or 1): asked to be quiet (the last input of N_INS, "quiet asked"); nothing forces the walk key and
# nothing pays for it: what it is worth is the hands' to learn from the game's pay.
INS_VERBS = ("none", "go", "contest", "hold", "spam", "push", "cut", "out", "check")
INS_GO, INS_CONTEST, INS_HOLD, INS_SPAM, INS_PUSH, INS_CUT, INS_OUT, INS_CHECK = range(1, 9)
INS_ON_WAY, INS_DOING, INS_DONE, INS_FAILED = range(4)
INS_GO_R, INS_CONTEST_R, INS_HOLD_R, INS_HOLD_OFF, INS_CUT_R = 36.0, 96.0, 48.0, 128.0, 96.0    # units: reached, on the ground, in place, pushed off
INS_SPAM_R, INS_SPAM_RANGE = 200.0, 1500.0                 # (the order's of 1.7: at the place to fire from, or the point in sight within reach)
INS_CUT_LATE, INS_OUT_T, INS_OUT_D = 2.0, 1.0, 400.0       # seconds past the forecast; seconds out of sight and units away for "broken off"

__all__ = [_k for _k in dir() if not _k.startswith("__")]
