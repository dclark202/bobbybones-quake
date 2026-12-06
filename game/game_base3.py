"""(carry stage 4) the game's shared names, part game_base3: lines 2591 to 3706 of the module as it stood before the split."""
from game_base2 import *  # noqa: F401,F403  (the files before this one, in order)
N_B2 = HOLD_SLOTS * B2_F
# v0.3.1, B-257 (the owner, 2026-10-15: "he should have a belief about my stack ... an expectation of the enemy's health +
# uncertainty"): the enemy's stack as he believes it, the last N_ES inputs (zeros with EN_STACK off; with it off nothing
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
N_ES = 6
ES_MU_H = S.ES_MU_H
ES_MU_A = S.ES_MU_A
ES_SD_H = S.ES_SD_H
ES_SD_A = S.ES_SD_A
ES_TAU = S.ES_TAU
ES_WEAK = 80.0
ES_BAND_VAR = 25.0 ** 2 / 12.0                             # the spread of a health known to lie in a band of 25
EN_ON = False or True
# v0.4, the head (docs/v0.4/BUILD_v0.4.md section 3), HEAD_EVENTS=1 (a PLAY_VAR, off by default): what happened to him since
# the head last asked, as he could know it (never more than his inputs could tell him). head_events() gives [players, 32]
# float32 (HEAD_EVENT_COLS) and starts the count again; the trainer asks on the head's ticks. Fed by hooks that a game
# server's plugin calls too (it never calls step()):
#   note_combat(dealt, taken, frag, died)   dmg_dealt, dmg_taken (points; kept / 100), frag, died: step() from its books
#                                           of the frame (info["aux"]'s columns of the same names), once a frame
#   note_frame()                            en_seen (frames with an enemy noticed, as a share of the frames counted here),
#                                           en_pain (and en_heard: the pain sound is an event sound), weapon_change,
#                                           takeoff, fall_land: once a frame, after the senses, the pain sound and the
#                                           weapon in hand are set for the frame
#   _hear()                                 en_heard: the enemy's event sounds he hears (a shot, a pickup of a big item or
#                                           a weapon, a jump, a teleport); never the steady hum or running steps (hear())
#   note_take(i, it)                        took_*: his own pickup; en_took_*: another's pickup he saw (noticed in view) or
#                                           heard (HEAR_EVT), not in movement rounds and solo rooms
#   note_respawn(k, who)                    resp_*: an item's return heard (HEAR_EVT)
#   note_event(i, name, value)              anything else, by column name (adds)
# A round's end (done) starts a player's count again at the next step (the frame that ended it is still in the count, for
# a tick on that frame). Off: nothing of this is computed or kept, the simulator is today's.
# With it on, also the win label in info["aux"] (labels only, never inputs; AUX_COLS' last two):
#   win_game    the number of the whole game (GAME_P) or mid-game start (MID_START_P) the frame just played belongs to (a
#               running number of this simulator, from 0); -1: none (a normal round, an item run, a late round, a spawn start)
#   win_band    on the frame that ends such a game (done): the band of his final score margin (his frags less the best of
#               the others', a mid-game start's saved score included, overtime played out): 0 for -5 or less, 1 for -4 to -1,
#               2 level, 3 for 1 to 4, 4 for 5 or more (WIN_BAND_EDGES); -1 on every other frame
HEAD_EVENTS = False
HEAD_EVENT_COLS = ("dmg_dealt", "dmg_taken", "frag", "died", "en_seen", "en_heard",
                   "took_mh", "took_ra", "took_ya", "took_rl", "took_rg", "took_lg", "took_small",
                   "en_took_mh", "en_took_ra", "en_took_ya", "en_took_rl", "en_took_rg", "en_took_lg", "en_took_small",
                   "resp_mh", "resp_ra", "resp_ya", "resp_wp", "en_pain", "weapon_change", "takeoff", "fall_land",
                   "took_pg", "took_gl", "en_took_pg", "en_took_gl")
#   dmg_dealt, dmg_taken  points (health and armor together) / 100: dealt to other players; taken from anything (enemies,
#                         his own splash, lava, falls)
#   frag, died            frags he made of another player; his deaths of anything (counts)
#   en_seen               the share of the frames with an enemy noticed in view (his reaction time and acquire delay, as
#                         the inputs); en_heard: the enemy's event sounds he heard (see _hear() above, and his pain
#                         sounds), a count capped at HEAD_HEARD_CAP a tick
#   took_*                his pickups by class: mega, red armor, yellow armor, rocket launcher, railgun, lightning gun,
#                         plasma gun (took_pg), grenade launcher (took_gl), small = everything else (health, shards, green
#                         armor, ammunition, the shotgun, the heavy machine gun)
#   en_took_*             the same classes, for the pickups of others he saw or heard
#   resp_*                the returns he heard: mega, red armor, yellow armor, any weapon
#   en_pain               the enemy's pain sounds he heard; weapon_change: the weapon in his hand changed (not at a spawn)
#   takeoff               he left the ground going up (over 100 u/s: a jump, a jump pad); fall_land: he landed
#                         HEAD_FALL_DROP units or more below where he left the ground
N_HEAD_EVENTS = 32
assert len(HEAD_EVENT_COLS) == N_HEAD_EVENTS
HEAD_COL = {k_: i_ for i_, k_ in enumerate(HEAD_EVENT_COLS)}
HEAD_FALL_DROP = 64.0
HEAD_HEARD_CAP = 8.0                                       # en_heard: at most this many a tick (a tick is 8 frames)
WIN_BAND_EDGES = (-4.5, -0.5, 0.5, 4.5)                    # margin -> band: np.digitize(margin, WIN_BAND_EDGES)
WIN_KINDS = (1, 3)                                         # self.game: a whole game, a mid-game start
N_RAIM = 20
RAIM_FAR, RAIM_WALL, RAIM_WALL_N = 4096.0, 192.0, 8
PF_SLOTS, PF_F = 3, 13
PF_KINDS = ("rl", "gl", "pg")                              # the lists, and the order of the fallback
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
SM_SLOTS, SM_F, SM_GROUP = 8, 14, 200.0                    # (with groups the ten maps hold 7 to 12 places)
N_ITEMS = SM_SLOTS * SM_F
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
# the mega's and the red armor's have been since v6 (N_MEM): known to be taken (1: he took it, heard it taken or saw its place empty;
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
DRIFT_DELAY = S.DRIFT_DELAY
DRIFT_SIGMA = S.DRIFT_SIGMA
DRIFT_WEBER = S.DRIFT_WEBER
DRIFT_MIN = S.DRIFT_MIN
DRIFT_TAU = S.DRIFT_TAU
DRIFT_SMOOTH = S.DRIFT_SMOOTH
DRIFT_JUMP = 64.0
DRIFT_SCALE = (180.0, 90.0)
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
HB_BETA = S.HB_BETA
HB_CODIR = S.HB_CODIR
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
HAND6_ON = False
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
#                  spawn-moment curriculum (_moment_step), AWARE_LOG, the readout's yardstick (aux).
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
# (2.1, third pass; the owner, 2026-11-11) THE FINISH TIME, from FIN_RATE (see there) and his BELIEF of the enemy's stack, never the
# truth (_fin_belief: a life on the brain with an answer: the brain's stack band odds times BRAIN_BAND_MID, the spread of those odds;
# any other seat: the stack belief EN_STACK keeps from what he dealt, heard and saw, and its spread; neither: no belief):
#   seconds to finish him with a weapon = the believed stack / FIN_RATE[weapon, the band of the distance] (the distance: to the enemy
#     in his view, else to where he believes him, else the middle band); the cautious one: the believed stack plus its spread;
#   seconds of fire he has = its ammunition x its refire time (the gauntlet: without end).
# Scales: a finish time / FIN_T, at most 2 (2 too: a weapon he cannot use, a rate of 0, no belief); seconds of fire / FIN_FIRE_T, at
# most 2. For the hands, N_FIN more inputs at the group's end (after "quiet asked"): the weapon asked for (3: finish, cautious,
# seconds of fire; zeros under no instruction or none asked), the weapon in his hand (3: live for every living seat with INSTR on,
# under an instruction or not: what lets the hands learn to let go of the trigger), "he has a belief of the stack" (1).
# For the head and the appraisals: FIN_F numbers a weapon in every candidate row (INS_FEAT's last 3 x NW; the same in a seat's rows).
FIN_T, FIN_FIRE_T, FIN_MID = 5.0, 10.0, 600.0
N_FIN = 7
FIN_F = 3
# THE PATTERN'S MOMENTS (the frozen moments that teach it, sim/branch.py; instr_pattern()): 1 = within INS_PAT_SECS of a chunk hit of
# his on the living enemy (INS_CHUNK points or more in one frame: a rocket, a rail, a grenade, a close shotgun) or of a pain sound
# heard, the enemy alive and within INS_PAT_NEAR units by his belief (or in view); 2 = a fight's start with both stacks high: the
# enemy in his view for under INS_PAT_SECS after INS_PAT_UNSEEN seconds or more out of it, his own stack and his believed stack of
# the enemy both INS_PAT_HIGH or more. From his senses and his belief only. (A chunk hit is booked by note_dealt: EN_STACK.)
INS_CHUNK, INS_PAT_SECS, INS_PAT_NEAR, INS_PAT_UNSEEN, INS_PAT_HIGH = 40.0, 1.0, 1500.0, 2.0, 150.0
N_INS = len(INS_VERBS) + 3 + 1 + 5 + 5 + NW + 1 + 7 + 1 + N_FIN
# (2.1) THE CANDIDATES: what the head may choose among at a tick, INS_C rows a seat in a fixed order (a row means the same thing at
# every tick: the head's last choice is "row c", and a held instruction stays in its row): go to each item (INS_GO_TG), contest the
# mega, the red and the yellows (INS_CONTEST_TG), hold each of the map's holding places watching its best opening, spam the
# INS_BLOCKS' four points nearest where the brain expects the enemy, push, cut him off 1, 2 or 4 s ahead, break off by the three best
# ways out, "none" (no instruction: he plays by his own target), and a spare row that is never valid. The weapon is a second choice
# of the head's, among those he owns with ammunition (instr_feat's third answer). instr_feat() makes the rows and their numbers
# (INS_FEAT: all from his own place and stack, the item belief's books, the brain's places and the map's own numbers; nothing of
# the pros' habits: CLAUDE.md rule 12) and keeps the rows; instr_pick() gives a seat the row and the weapon chosen through
# instr_in(); force_instr [n, 2] (row, weapon; -1: not forced) overrides whatever is passed (a frozen moment's branch, a drill).
# (second pass) after the first 32 rows, which stay where they were: check x 3 (the brain's places 1, 2, 4 s ahead); and, valid only
# for INS_SPAWN_SECS after the enemy's death (he knows it: the game tells every player), the SPAWN_K spawn points of the far half
# from where he stands now (the simulator's own rule, _spawn: the enemy comes back at a random one of the half of the map's spawn
# points farthest from his enemy at that moment) nearest him by his way: "spush" x 3 (push: rush that spawn point) and "sspam" x 3
# (spam: from the nearest point by his way that sees it within reach, on that spawn point; the time the enemy is expected there:
# what is left of the respawn's wait). ins_cspawn [n, INS_C] says which of env.spawns a row is about (-1: none).
INS_BLOCKS = (("go", 7), ("contest", 4), ("hold", 8), ("spam", 4), ("push", 1), ("cut", 3), ("out", 3), ("none", 1), ("spare", 1),
              ("check", 3), ("spush", 3), ("sspam", 3))
INS_BLOCK_VERB = {"spush": "push", "sspam": "spam"}
INS_ROW0 = {k_: sum(m_ for _, m_ in INS_BLOCKS[:j_]) for j_, (k_, _) in enumerate(INS_BLOCKS)}
INS_C = sum(m_ for _, m_ in INS_BLOCKS)
INS_ROW_VERB = np.concatenate([np.full(m_, INS_VERBS.index(INS_BLOCK_VERB.get(k_, k_)) if INS_BLOCK_VERB.get(k_, k_) in INS_VERBS else 0, np.int64)
                               for k_, m_ in INS_BLOCKS])
INS_NONE_ROW = INS_ROW0["none"]
# INS_NO_NONE=1 (2.1a; the owner, 2026-11-12: "The head DOES NOT WORK if it's allowed to pick 'none' as an option and return the
# decision to the hands"; a PLAY_VAR): the row "none" is never offered: its `valid` is 0 in the candidates (_instr_feat), which is
# the ONE mask every reader takes (the row log-probabilities of the trainer, the checks' player and the server pass; the branches'
# candidates; the lesson's softmax over the offered rows). The row keeps its place (no resize). A seat with no valid real row at a
# tick is offered nothing and keeps the order he is on; env.ins_norow counts them: [living network seat-readings, of them with no
# valid real row, of those on a map without its tables]. The weapon's "none" is not touched. Off: as before, to the bit.
INS_NO_NONE = False
INS_WAY_FEAT = ()
INS_FEAT = tuple("v_" + v_ for v_ in INS_VERBS) + (
    "valid",                                               # the row can be chosen now
    "on_now",                                              # it is the instruction he is under (the row "none": he is under none)
    "t_me", "t_en", "lead",                                # seconds of walking to the place: his, the enemy's from his believed place (/ 10, at most 2; 2 with no belief); the enemy's less his (/ 10, -2 .. 2)
    "height", "range", "fwd", "left",                      # the place from him: its height (/ 200, -3 .. 3), its distance, forward and left of his facing (/ 1000, within 3)
    "sees_1", "sees_2", "sees_4",                          # the place sees where the brain expects the enemy in 1, 2, 4 s (the belief without the brain's forecast)
    "seen_me",                                             # the place sees where he stands now
    "item_up", "item_back",                                # an item's row: there by what he knows; the seconds until it is back (/ 30, at most 2)
    "door", "corridor", "width", "tele",                   # a spam point's or a way out's own map numbers (a doorway; a corridor; its width / 1000; a teleporter's end)
    "pt_given", "pt_range", "pt_line",                     # the point to watch or shoot: there is one; its distance from his eye (/ 1000, at most 3); the place sees it
    "when_ok", "when",                                     # the seconds until the enemy is expected at the point: known; / 4, at most 2
    "spawn_row",                                           # the row is about a spawn point (ins_cspawn says which)
    "unsure", "known", "spawn_odds") + tuple(              # ZEROS here: the trainer fills them from the brain (INS_FILL): how spread its place odds are; its chance that the enemy knows where he is; its odds that the enemy comes back at the row's spawn point
    "{}_{}".format(k_, w_) for w_ in WEAPONS for k_ in ("fin", "fin_hi", "fire")) + INS_WAY_FEAT   # (third pass) THE FINISH TIME of every weapon: seconds to finish him, the cautious one, seconds of fire he has (see FIN_T)
INS_F = len(INS_FEAT)
INS_FILL = {k_: INS_FEAT.index(k_) for k_ in ("unsure", "known", "spawn_odds")}
INS_FIN0 = INS_FEAT.index("fin_" + WEAPONS[0])             # a row's finish numbers begin here: FIN_F a weapon, in WEAPONS' order
assert INS_C == 41 and INS_F == 37 + FIN_F * NW + len(INS_WAY_FEAT) and INS_NONE_ROW == 30 and INS_FIN0 == 37
DRILL_INS_QUIET = S.DRILL_INS_QUIET   # (live) the chance a drill of a verb of INS_QUIET_VERBS asks quiet
assert 0.0 <= DRILL_INS_QUIET <= 1.0, "DRILL_INS_QUIET within 0 .. 1"
DRILL_INS_P = S.DRILL_INS_P   # (live: live_values' rules; the drills, see _ins_drill_step)
# DRILL_INS_RATE (2.1a, live; found by the two-update trial of 2026-11-12: a drill only after a game's start is 0.15% of a seat's time,
# far too little for the hands to learn to follow): the chance A SECOND that a network seat alive in a game, in no drill and not
# waiting for one, begins one in the middle of the game (the same script, window and force). The share of a seat's time in a
# drill is about rate x INS_DRILL_SECS / (1 + rate x INS_DRILL_SECS): 0.02 with 8 s is 14%. 0: none, and no draw is made.
DRILL_INS_RATE = S.DRILL_INS_RATE
assert 0.0 <= DRILL_INS_RATE <= 1.0, "DRILL_INS_RATE within 0 .. 1"
INS_DRILL_SECS = S.INS_DRILL_SECS
DRILL_INS_VERBS = {k_.strip(): float(x_) for k_, x_ in (p_.split(":") for p_ in (S.DRILL_INS_VERBS).split(",") if ":" in p_)}
assert 0.0 <= DRILL_INS_P <= 1.0 and 1.0 <= INS_DRILL_SECS <= 60.0 and all(k_ in INS_VERBS[1:] and x_ >= 0 for k_, x_ in DRILL_INS_VERBS.items()),     "DRILL_INS_P within 0 .. 1, INS_DRILL_SECS within 1 .. 60, DRILL_INS_VERBS verb:share pairs"
# (2.0d, docs/runs/2.0/2.0d/CARD.md item 9; the owner, 2026-11-13: "add inputs for helping to dodge"; "Dodging inputs are good")
# DODGE_IN=1 (a PLAY_VAR: a network trained with it plays with it; off: the columns are zeros, nothing is kept, no random number is
# drawn, the simulator bit-identical) the last N_DG inputs (group "b20d dodge"), for being shot at. All from his own senses: the
# enemy as he sees him (the same old sighting and place as his other enemy inputs: opp_hist's pick), his own movement, what he feels.
# "Around the enemy" = the horizontal turn seen from the enemy, + counter-clockwise from above (to the enemy's left); the aim and the
# crossing share that sign, so "his aim on my +side and I move +" is moving into it.
#   dg_aim_lr    where the enemy's aim passes him, sideways: the miss at his distance, units / 100 (-3 .. 3; a body is 30 wide).
#                From the enemy's facing (yaw, pitch) as seen at the sighting, with a drifting error of SM_FACE_DEG (SM_FACE_TAU),
#                none while a beam of the enemy's is drawn this frame (the lightning, the rail: it shows the aim). Aimed away (the
#                aim's point is behind the enemy's eye): +-3 by the side. Only while the enemy is in view; 0 otherwise
#   dg_aim_ud    the same, up-down: the aim's height against his body's middle at that point, units / 100 (-3 .. 3)
#   dg_cross     how fast he crosses the enemy's line of fire as the enemy sees it: degrees a second around the enemy (his own
#                velocity less the enemy's as he reads it, the enemy's at the believed place) / 100, -3 .. 3. While the enemy is in
#                view or was within 5 s (as his other enemy inputs); 0 otherwise
#   dg_cross_d   dg_cross less dg_cross DG_BACK seconds ago (/ 100, -3 .. 3): a reversal reads about twice his crossing
#   dg_hurt_s    the damage he took, a sum fading with DG_TAU_S seconds (/ 50, at most 2)
#   dg_hurt_l    the same with DG_TAU_L seconds (/ 200, at most 2)
#   dg_lg_hit    the share of the enemy's lightning ticks he perceived (the enemy in view, or the tick hit him) that hit him, both
#                counts fading with DG_TAU_LG seconds; 0 while under half a tick is counted
# Every column times DODGE_G (live, 0 .. 1; unset 1; a PLAY_VAR: a save plays at its gate): 2.0d opens it over updates 30 to 60, the
# network's weights on them starting at zero (slow twice, as 2.0b's SPACE_GATE). The histories and sums run whatever the gate.
# The step books, a frame: which seats fired the lightning or the rail (dg_fire, dg_fire_lg) and the lightning ticks that hit each seat
# (dg_lghit). The plugins call observe() only: a server playing such a network must set those three (not built: no server before it).
N_DG = 7
DODGE_IN = True
DG_BACK, DG_TAU_S, DG_TAU_L, DG_TAU_LG = 0.25, 0.5, 2.0, 1.0
DG_COLS = ("dg_aim_lr", "dg_aim_ud", "dg_cross", "dg_cross_d", "dg_hurt_s", "dg_hurt_l", "dg_lg_hit")
assert len(DG_COLS) == N_DG
DODGE_G = S.DODGE_G
assert 0.0 <= DODGE_G <= 1.0, "DODGE_G must be within 0 .. 1"
# (2.2b, docs/runs/2.2/2.2b/CARD.md change 4: "the hands are told where he is headed and how eager the fight network is") the last N_FG
# inputs (group "b22b fight", the hands' only; one attention token): the fight option he is on (at him, cut off, an angle, back off: one-hot;
# none: an item, nothing, "the enemy" or a holding place of the item picker); its place to go (cmb_rt; at him: where he believes the enemy)
# and its point to look at (cmb_lk), each as its direction from his crosshair (sine and cosine of the yaw, the pitch / 90), its distance
# (/ 2000, at most 2), (the place: its height from him / 200, -3 .. 3), valid; the seconds he has been headed for his target, whatever it is
# (/ 10, at most 2); the fight network's four scores as the trainer or a plugin gives them (env.fg_score, clipped to +-5). Every column
# times FG_IN_G (a PLAY_VAR, 1 by default). Zeros with FIGHT off. From his own senses and his own networks only.
N_FG = 20
N_AH = 13                                                 # (2.2c, AHEAD_IN: see there) the brain's places ahead, group "b22c ahead"
N_24H = 54                                                # (2.4h) 30 sight rays + 16 body-wall rays + 4 step_to_cover + 4 unseen rocket splash
N_25M = 28                                                # (2.5a) kinesthetic, strafe-cone, route lookahead & ledge-sight columns
N_25B = 16                                                # (2.5b) CGaz crosshair offsets, 250u path tangent, speed, pmf_jump_held, 8 radial hazards
MOVE25 = False
MOVE25_G = S.MOVE25_G
NOWAY_FIX = S.NOWAY_FIX
assert 0.0 <= MOVE25_G <= 1.0 and 0.0 <= NOWAY_FIX <= 1.0, "MOVE25_G and NOWAY_FIX must be within 0 .. 1"
MOVE25B = False
MOVE25B_G = S.MOVE25B_G
assert 0.0 <= MOVE25B_G <= 1.0, "MOVE25B_G must be within 0 .. 1"
# FINGER_IN=1 (3.0c, owner 12-06: "for each finger: whether its key is down, and the time until it is free, as inputs"; a PLAY_VAR; off:
#                the columns are zeros, everything else as before to the bit): the last N_30C inputs, group "b30c fingers" (the hands'
#                only, read beside "own hands" in the attention token "self"). What the "own hands" group did not give him of his own
#                hands (it gives the keys held on each axis, the left hand's stamina and, per finger, whether it is free):
#   0-4  the ring, middle, index finger, the thumb and the little finger: the time until it can act again
#   5    the fire finger: the same (FIRE_HOLD)
#   6    the weapon keys: the same (WKEY_FREE: their own hold of 4 frames; without it the index finger's)
#        each: the frames to wait before his next reading can change that key (a finger acts on a reading when its hold has
#        counted its frames: limit_keys counts one on before it reads), times 25 ms, in units of 100 ms, at most 2: 0 = it can act
#        at the next reading; a finger that has just acted reads (hold - 1) / 4 (0.75 at a 100 ms hold). The key budget (stamina,
#        "own hands") is not in it.
#   7    the walk key held (the little finger's second key), 0 or 1
#   8    the fire button held, 0 or 1
# (The weapon keys have no "down": a weapon key is one press that changes the weapon, not a key held.)
N_30C = 9
# DODGE_SEEN=1 (3.0c, owner: a repair; a PLAY_VAR; off: as before to the bit): the dodge inputs' first two columns (where the enemy's aim
#                passes him) read the enemy as he sees him: the enemy's place as his other inputs read it (the sighting his place inputs are
#                read from, with the range error: `known`, the world picture), his facing as his facing input reads it (SENSE_MINOR: the
#                sighting's yaw with its drifting error, one error for both inputs), the pitch the sighting's with the dodge's own drifting
#                error; with the enemy's beam in view the line exactly, as before. Off: the enemy's true place at the sighting and his yaw
#                with an error of the dodge's own. Needs SENSE_MINOR.
DODGE_SEEN = True
assert not True or True, "DODGE_SEEN needs SENSE_MINOR (his facing input's sighting and error)"
N_FFA = 2 * 11 + 2                                     # two more enemies in view (11 each), enemies in view, players
OBS_DIM = OBS_BASE + N_EXTRA + N_FIGHT + N_MEM + N_ROUTE + N_FFA + N_PAD + N_EAR + N_MORE + N_DENSE + N_V9 + N_INTENT + N_DROP + N_V14 + N_V15 + N_V02 + N_B2 + N_B3 + N_ES + N_RAIM + N_PREF + N_EMG + N_DRIFT + N_ITEMS + N_ORD + N_YT + N_SP + N_SPT + N_INS + N_DG + N_FG + N_AH + N_24H + N_25M + N_25B + N_30C
CELL_COLS = None                                          # no learned cell table in the network any more
# Stage B, part 1 (docs/design/V02_STAGE_B.md): what the trainer's --aux lesson is made of. step() gives info["aux"], one row
# a player, as the game truly stands AFTER the step (the frame the returned inputs show) and what happened IN the step.
# Never an input, never paid; nothing in the simulator reads it. "The enemy" is the one his enemy inputs are about: the
# other player of a pair; in a group the one he attends to (in view nearest his crosshair, with nobody in view the one
# seen or heard last: self.foe).
#   en_fwd, en_left, en_up   where the enemy truly is, from him, turned to his facing (forward, left, up: units)
#   en_alive                 1: there is an enemy to place (he is alive, and the round has other players: not an item
#                            run, a jump run, a movement round, a course). Everybody is back on the map in the frame he
#                            dies, so in a game this is 1
#   en_in_view               1: he is in view (the simulator's own `visible`: inside his view cone with a clear line; not
#                            delayed by his reaction time as the inputs are)
#   mega_s, red_s            the true seconds until the mega and the red armor are back (0: lying there; AUX_ITEM_CAP:
#                            the map has none)
#   dmg_dealt, dmg_taken     in this step: the damage he did to other players; the damage he took from anything (enemies,
#                            his own splash, lava, a fall), health and armor together
#   frag, fragged            in this step: he made a frag (of another player); another player made a frag of him
#   x, y, z, yaw, pitch      his own place in the world and his view (degrees; yaw -180 to 180, pitch down is plus), so
#                            that a later place can be turned into this frame's view
#   died                     in this step: he died of anything (a frag, his own rocket, lava, the void) and is back at a
#                            spawn: his life's hindsight ends here (a round's end is `done`)
#   eye_h                    the height of his eyes above his place (crouched or not)
# (2026-10-12, the questions a pro asks himself; the trainer's --aux-heads target, strength, first)
#   en_target                what the enemy goes for, a number of INTENTS: a network's seat its own intention as the simulator
#                            holds it (self.intent: 0 nothing, an item, the enemy, a holding place; after a pickup it stays
#                            the item until his next reading); the scripted item runner and the lobber the item the rule
#                            names them, to which they walk (_runner_keys: self.intent_teach, 0 nothing). -1, nothing to
#                            say: the other scripted opponents (the strafing target, the fighter; the holder and the
#                            watcher, whose target may be a place that is no intention), and a round without other players
#   en_band                  the enemy's health and armor together, in bands (AUX_BANDS): 0 under 75, 1 from 75 to under
#                            125, 2 from 125 to 200, 3 over 200
#   en_weapon                the weapon in the enemy's hand, a number of WEAPONS
#   mega_take, red_take      in this step: who took the mega, the red armor (the items of mega_s and red_s): 0 nobody of his
#                            match, 1 he, 2 another player of his match (in a pair: the enemy)
AUX_COLS = ("en_fwd", "en_left", "en_up", "en_alive", "en_in_view", "mega_s", "red_s", "dmg_dealt", "dmg_taken", "frag", "fragged",
            "x", "y", "z", "yaw", "pitch", "died", "eye_h",
            "en_target", "en_band", "en_weapon", "mega_take", "red_take",
            "en_near")
#   en_near                  (--aux-heads near) the landmark nearest the enemy where he truly is, a number of INTENTS as
#                            en_target: of the targets with a row of the route field on this map (the items; with TARGETS
#                            the map's holding places) the one with the least seconds of way FROM his place (route.T[row,
#                            route.locate(place)]; of several items of a kind the nearest). Never 0 ("none") or "EN". -1,
#                            nothing to say: a round without other players, no walking map, no landmark he can walk to
# v0.3.11 (docs/v0.3.11/INFO_PAY.md; the owner, 2026-10-22: "keep a running estimate of position, stack, ownership of
# weapons, direction, speed, etc of the enemy in memory ... paid proportional to how accurate this is"). TRACK_TRUTH=1 (a
# training switch, off by default; off: info["aux"] has exactly the columns above) adds the truth the trainer's belief
# readout (--track) is taught and scored on (--info-pay, in the trainer). Labels only, never inputs, never read by the
# simulator itself:
#   en_vfwd, en_vleft        the enemy's horizontal velocity turned to his facing (units a second)
#   en_own_rl ... en_own_sg  1: the enemy owns the rocket launcher, railgun, lightning gun, plasma gun, grenade launcher, shotgun
#   trk_on                   1: a duel's game (a whole game or a pro start; not a jump run, a lab, a drill) with both players
#                            alive and in play: the frames the readout is taught and scored on (the same for both seats)
#   unseen_s                 seconds since the enemy was last in his view (the simulator's own `visible`); TRACK_UNSEEN_CAP
#                            from the enemy's spawn until he is seen (the counters by time unseen)
#   bel_ok, bel_fwd, bel_left, bel_up, bel_age   his hand-built belief of v0.2's inputs (v02_bel, v02_bel_ok, v02_bt_now as
#                            the last observe() left them: one frame old), turned to his facing: the bar the readout must beat
#   es_stack                 the enemy's stack as EN_STACK's belief has it (health + armor; -1 with EN_STACK off)
TRACK_TRUTH = S.TRACK_TRUTH
TRACK_OWN = ("rl", "rg", "lg", "pg", "gl", "sg")
TRACK_UNSEEN_CAP = 60.0
if TRACK_TRUTH:
    AUX_COLS = AUX_COLS + ("en_vfwd", "en_vleft") + tuple("en_own_" + w_ for w_ in TRACK_OWN) + (
        "trk_on", "unseen_s", "bel_ok", "bel_fwd", "bel_left", "bel_up", "bel_age", "es_stack")
# v0.4.0 brain, the zones and the velocity as speed and direction (the owner, 2026-10-23: "let's replace the 10+s range with
# the distribution over locations"; 2026-10-22: "speed+direction separately makes sense. Probably both can be averaged over a
# short window"). TRACK_Z=1 (a training switch, off by default, with TRACK_TRUTH only; off: info["aux"] as above) adds the
# truth of the readout's new outputs (sim/track_z.py). Labels only, never inputs, never read by the simulator itself:
#   en_zone                  the zone the enemy stands in (sim/zonemap.py: the map's sim/zones/<map>.json); -1 with no zones file
#   zone_n                   the map's number of zones (0 with no file): the readout's zone odds are masked to it
#   zone_map                 the map's number in zones.MAPS (-1: none)
#   en_spd8                  the enemy's mean horizontal speed over the last TRACK_Z_WIN frames (8: 0.2 s, the brain's tick;
#                            fewer since his spawn), units a second
#   en_mvf8, en_mvl8         the enemy's mean horizontal velocity over the same frames, turned to his facing now (units a
#                            second): its direction is the direction's truth, its size against en_spd8 how straight he went
#   zone_seen                the zone the enemy stood in when he was last in his view (this life of the enemy's; -1: not
#                            seen since the enemy's spawn): a bar for the readout's zones (the counters), never an input
TRACK_Z = S.TRACK_Z
TRACK_Z_WIN = S.TRACK_Z_WIN
if TRACK_Z:
    assert TRACK_TRUTH, "TRACK_Z needs TRACK_TRUTH=1"
    AUX_COLS = AUX_COLS + ("en_zone", "zone_n", "zone_map", "en_spd8", "en_mvf8", "en_mvl8", "zone_seen")
# v0.4.1 (docs/v0.4.0/RUN_v0.4.1.md: the item race for the mega and the red armor). TRACK_RACE=1 (a training switch, off by
# default, with TRACK_TRUTH only; off: info["aux"] as above) adds the truth of the brain's readout ahead (sim/ahead.py, the
# trainer's --ahead); labels only, never inputs, never read by the simulator itself:
#   race_me_mh, race_en_mh   the seconds of way (the walking map's route field, as en_near's) from him and from the enemy to
#                            the mega (the nearest, where a map has several), capped at RACE_CAP (no way, no mega, no map)
#   race_me_ra, race_en_ra   the same to the red armor
# With mega_s / red_s (the seconds until it is back) the trainer makes his walking-time lead (race_en - race_me) and whether
# the enemy is there when it comes back (race_en at that frame within RACE_THERE seconds; sim/ahead.py)
TRACK_RACE = S.TRACK_RACE
RACE_CAP = 30.0
if TRACK_RACE:
    assert TRACK_TRUTH, "TRACK_RACE needs TRACK_TRUTH=1"
    AUX_COLS = AUX_COLS + ("race_me_mh", "race_en_mh", "race_me_ra", "race_en_ra")
# v0.4.3 (B-280; docs/v0.4.3/RUN_v0.4.3.md, "In control"). CONTROL_TRUTH=1 (a training switch, off by default; off: info["aux"]
# as above and nothing else changes) adds the truth of the brain's readout "in control": his share of the next two spawns of
# the mega and the red armor (the two kinds together, in the order they come up; an item lying there at the frame is the
# first). Known only in hindsight, so it is given CONTROL_H seconds late: the row of frame F carries the label of frame
# F - CONTROL_D (the trainer keeps the brain's state that long). Labels only, never inputs, never paid, never read by the
# simulator itself:
#   ctl_lab   of frame F - CONTROL_D, his share of the next two spawns: each 1 taken by him, 0 by the enemy, 0.5 come up and
#             still lying there CONTROL_H seconds on; their mean. -1, no label: that frame was not a duel's game (a whole game
#             or a pro start: as trk_on without "alive"), its round ended before both were taken, or the second had not
#             come up by then (a map without the two), or F < CONTROL_D
#   ctl_one   the same for the next spawn alone (1, 0, 0.5, -1)
#   ctl_mh, ctl_ra   the same for the next spawn of the mega alone, of the red armor alone (-1 also: the map has none)
#   ctl_age   the frames since the last fresh simulator, capped at CONTROL_D + 1: the trainer's check of the alignment
#   ctl_ok    1: THIS frame will have a label CONTROL_D frames on if its spawns resolve (a duel's game; not delayed)
CONTROL_TRUTH = S.CONTROL_TRUTH
CONTROL_H = S.CONTROL_H
CONTROL_D = int(round(CONTROL_H / DT))
CONTROL_M = 16                                             # instances kept per match and item
if CONTROL_TRUTH:
    AUX_COLS = AUX_COLS + ("ctl_lab", "ctl_one", "ctl_age", "ctl_ok", "ctl_mh", "ctl_ra")
# (1.7b; docs/runs/1.7/1.7b/CARD.md part 1, sim/fightodds.py) FIGHT_TRUTH=1 (a training switch, off by default; off: info["aux"] as
# above and nothing else changes) adds the truth of the brain's readout "the fight odds": how a fight that is on ends. Known only in
# hindsight, so it is given FIGHT_H seconds late: the row of frame F carries the label of frame q = F - FIGHT_D. Labels only, never
# inputs, never paid, never read by the simulator itself:
#   fo_win    of frame q, 1: his enemy died within FIGHT_H seconds and before he did (or on the same frame); 0: not; -1: no label (q was
#             not a duel's game with both alive, there was no damage either way between the two within FIGHT_PRE seconds of q (no
#             fight on), a round ended inside the window, or F < FIGHT_D)
#   fo_lose   the same for his own death first (a trade on one frame: both 1; neither died within the window: both 0, he got away)
#   fo_age    the frames since the last fresh simulator, capped at FIGHT_D + 1: the trainer's check of the alignment
#   fo_ok     1: THIS frame is a duel's game with both alive (it may have a label FIGHT_D frames on)
FIGHT_TRUTH = S.FIGHT_TRUTH
FIGHT_H = S.FIGHT_H
FIGHT_PRE = S.FIGHT_PRE
FIGHT_D = int(round(FIGHT_H / DT))
FIGHT_PF = int(round(FIGHT_PRE / DT))
if FIGHT_TRUTH:
    AUX_COLS = AUX_COLS + ("fo_win", "fo_lose", "fo_age", "fo_ok")
KNOWN_R, KNOWN_T = 300.0, 3.0
SPAWN_MAX = 32                                             # a padding size for the brain's answer over a map's spawn points (the twelve maps have 6 to 14)
# JUDGE_ITEMS=<file.json> (1.9a; the owner, 2026-11-12: "Judge with items. As long as the head understands the value of items, we're good";
# "the judge just pays the head") the HEAD's win_raw reads the judge with the next mega's and red armor's race in it (sim/win_judge.py
# chance_items: the stack each would bring, by the judge's own value of a stack, weighted by the chance each player gets there first and
# by how soon it is back; its numbers fitted by tools/run/fit_items.py on his own games). The hands' win part (wb_raw, WIN_ADD) is the
# judge as before. Unset: win_raw is wb_raw, as before. A label, never an input; nothing of the game changes.
JUDGE_ITEMS = _paths.repo(S.JUDGE_ITEMS) if S.JUDGE_ITEMS else ""      # (a path under the data folder; empty: none)
assert not JUDGE_PAY or (JUDGE_ITEMS and WIN_JUDGE), "JUDGE_PAY: the paid win part from the judge with the items needs WIN_JUDGE and JUDGE_ITEMS"
AUX_ITEM_CAP = 40.0
AUX_BANDS = (75.0, 125.0, 200.0)
# classname -> (kind, value, respawn seconds, cap or amount, slot label)
ITEM_DEFS = {
    "item_health_small": ("hp", 5, 35, 200, None), "item_health": ("hp", 25, 35, 100, None),
    "item_health_large": ("hp", 50, 35, 100, None), "item_health_mega": ("hp", 100, 35, 200, "MH"),
    "item_armor_shard": ("ar", 5, 25, 200, None), "item_armor_jacket": ("ar", 25, 25, 200, "GA"),
    "item_armor_combat": ("ar", 50, 25, 200, "YA"), "item_armor_body": ("ar", 100, 25, 200, "RA"),
    "weapon_rocketlauncher": ("wp", RL, 5, 10, "RL"), "weapon_railgun": ("wp", RG, 5, 10, "RG"),
    "weapon_lightning": ("wp", LG, 5, 100, "LG"), "weapon_shotgun": ("wp", SG, 5, 10, "SG"),
    "weapon_grenadelauncher": ("wp", GL, 5, 10, "GL"), "weapon_plasmagun": ("wp", PG, 5, 50, "PG"),
    "weapon_hmg": ("wp", HMG, 5, 50, "HMG"),
    "ammo_rockets": ("am", RL, 40, 5, None), "ammo_slugs": ("am", RG, 40, 5, None), "ammo_lightning": ("am", LG, 40, 50, None),
    "ammo_bullets": ("am", MG, 40, 50, None), "ammo_shells": ("am", SG, 40, 5, None), "ammo_grenades": ("am", GL, 40, 5, None),
    "ammo_cells": ("am", PG, 40, 50, None), "ammo_hmg": ("am", HMG, 40, 50, None),
    "ammo_pack": ("pack", 0, 40, 0, None),
}
WEAPON_PICK_AMMO = {d[1]: float(d[3]) for d in ITEM_DEFS.values() if d[0] == "wp"}     # (WEAPON_FREE) one pickup's ammunition
PACK_AMMO = np.array([5, 5, 50, 50, 5, 5, 50, 50, 0], np.float32)
del ITEM_DEFS["ammo_pack"]


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


_NAV_JSON_CACHE = [None, None, None]


def _load_nav_json(nav_path):
    """1-entry cache for nav_<map>_sim.json so DuelEnv + RouteField parse it once per map load instead of 4-5x."""
    try:
        mt = os.stat(nav_path).st_mtime_ns
    except OSError:
        mt = None
    if _NAV_JSON_CACHE[0] != nav_path or _NAV_JSON_CACHE[1] != mt:
        with open(nav_path, encoding="utf-8") as f:
            _NAV_JSON_CACHE[:] = [nav_path, mt, json.load(f)]
    g = _NAV_JSON_CACHE[2]
    return dict(g, edges=list(g["edges"])) if "edges" in g else dict(g)


class RouteField:
    """a map's walking graph (sim/build_nav.py) -> seconds to each goal and the next step of the way, from anywhere.
    Plain numpy (the Anaconda Python's scipy is broken): the nearest graph point comes from a table over a grid."""
    CELL = 32.0

    def __init__(self, nav_path, goals, pads=(), teles=(), avoid=None, starts=None, drop=None, tele_far=None):
        """avoid: a flag per point of the walking map; no way leads into or out of a flagged point (lava, see LAVA).
        starts: the map's spawn points; the points none of them reaches are dead as well (WALK_FIX). drop: links to
        leave out, as (from, to). tele_far: a teleporter link costs the walk to its entrance, and one that starts
        further than this from the entrance is left out (WALK_FIX: the walking map has such links from 360 to 410
        units away at 0.1 s; the way then "teleported" out of Cure's pool and the walker swam at its wall)."""
        import heapq
        g = _load_nav_json(nav_path)
        self.nav_path = nav_path
        self.nodes = np.array(g["nodes"], np.float32)
        n = len(self.nodes)
        self.dead = np.zeros(n, bool) if avoid is None else np.asarray(avoid, bool).copy()
        if drop:
            g["edges"] = [e for e in g["edges"] if (e[0], e[1]) not in drop]
        tele_walk = {}
        if tele_far is not None and len(teles):
            tin0 = np.array([c for c, d in teles], np.float32).reshape(-1, 3)
            tout0 = np.array([d for c, d in teles], np.float32).reshape(-1, 3)
            keep = []
            for e in g["edges"]:
                if e[3] == "tele":
                    j = int(_norm(tout0 - self.nodes[e[1]], axis=1).argmin())
                    if _norm(tout0[j] - self.nodes[e[1]]) < 150.0:
                        d_in = float(_norm(tin0[j] - self.nodes[e[0]]))
                        if d_in > tele_far:
                            continue
                        tele_walk[(e[0], e[1])] = d_in / 320.0
                keep.append(e)
            g["edges"] = keep
        if starts is not None and len(starts):
            live_e = [e for e in g["edges"] if not (self.dead[e[0]] or self.dead[e[1]])]
            fwd = [[] for _ in range(n)]
            for a, b, t, kind in live_e:
                fwd[a].append(b)
                if kind == "walk" and abs(self.nodes[a][2] - self.nodes[b][2]) < 18:
                    fwd[b].append(a)
            for c_, d_ in pads:                               # (the pads' links, as they are added below)
                dx = np.hypot(self.nodes[:, 0] - c_[0], self.nodes[:, 1] - c_[1])
                land = int(_norm(self.nodes - np.asarray(d_, np.float32) + np.array([0, 0, 100.0], np.float32), axis=1).argmin())
                for a_ in np.nonzero((dx < 130) & (np.abs(self.nodes[:, 2] - c_[2]) < 48))[0]:
                    fwd[int(a_)].append(land)
            seen = np.zeros(n, bool)
            far_ = np.where(self.dead[:, None], 1e9, self.nodes)
            stack = [int(_norm(far_ - np.asarray(p_, np.float32), axis=1).argmin()) for p_ in starts]
            for s0 in stack:
                seen[s0] = True
            while stack:
                u_ = stack.pop()
                for v_ in fwd[u_]:
                    if not seen[v_] and not self.dead[v_]:
                        seen[v_] = True
                        stack.append(v_)
            self.dead |= ~seen
        avoid = self.dead if self.dead.any() else None
        radj, have = [[] for _ in range(n)], set()
        enter = {}                                            # a link that is entered somewhere: (from, to) -> that place
        special = set()                                       # the links that are not plain walking (a jump, a drop, a teleporter, a pad)
        tin = np.array([c for c, d in teles], np.float32).reshape(-1, 3)
        tout = np.array([d for c, d in teles], np.float32).reshape(-1, 3)
        if avoid is not None and np.any(avoid):
            g["edges"] = [e for e in g["edges"] if not (avoid[e[0]] or avoid[e[1]])]
        for a, b, t, kind in g["edges"]:
            d = float(_norm(self.nodes[a] - self.nodes[b]))
            radj[b].append((a, 0.1 + tele_walk.get((a, b), 0.0) if kind == "tele" else (d / 320.0 if kind == "walk" else max(t, d / 900.0))))
            have.add((a, b))
            if kind != "walk":
                special.add((a, b))
            if kind == "tele" and len(tin):                   # a teleporter: the entrance of the one that comes out at the link's end
                j = int(_norm(tout - self.nodes[b], axis=1).argmin())
                if _norm(tout[j] - self.nodes[b]) < 150.0:
                    enter[(a, b)] = tin[j]
        for a, b, t, kind in g["edges"]:                      # flat walking works both ways
            if kind == "walk" and (b, a) not in have and abs(self.nodes[a][2] - self.nodes[b][2]) < 18:
                radj[a].append((b, float(_norm(self.nodes[a] - self.nodes[b])) / 320.0))
        for c_, d_ in pads:                                   # jump pads: from the plate to where it throws him
            dx = np.hypot(self.nodes[:, 0] - c_[0], self.nodes[:, 1] - c_[1])      # (the builder's walkers get thrown off
            on = np.nonzero((dx < 130) & (np.abs(self.nodes[:, 2] - c_[2]) < 48))[0]  # the plate: link from the floor round it)
            land = int(_norm(self.nodes - np.asarray(d_, np.float32) + np.array([0, 0, 100.0], np.float32), axis=1).argmin())
            for a_ in on:
                radj[land].append((int(a_), 1.2 + float(dx[a_]) / 320.0))
                enter.setdefault((int(a_), land), np.asarray(c_, np.float32))      # a jump pad: its plate
                special.add((int(a_), land))
        self.radj = radj
        w = np.array([1, 1, 2.0], np.float32)                 # vertical distance counts double
        self.lo = self.nodes.min(0) - 64.0
        dims = np.ceil((self.nodes.max(0) + 64.0 - self.lo) / self.CELL).astype(int)
        self.dims = dims
        self.table = self._grid(nav_path, dims, w)
        self._lo32 = np.ascontiguousarray(self.lo, np.float32)
        self._dims32 = np.ascontiguousarray(self.dims, np.int32)
        self._dims_m1 = (self.dims - 1).astype(np.int64)
        self._table_c = np.ascontiguousarray(self.table, np.int32)
        self._table_flat = self._table_c.ravel()
        self.goals = np.array(goals, np.float32).reshape(-1, 3)
        G = len(self.goals)
        self.T = np.full((G, n), 1e9, np.float32)
        self.next = np.full((G, n), -1, np.int32)
        for gi, gp in enumerate(self.goals):
            b = int(self.locate(gp[None])[0])
            dist, pq = {b: 0.0}, [(0.0, b)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, c in radj[u]:
                    if d + c < dist.get(v, 1e18):
                        dist[v] = d + c
                        self.next[gi, v] = u
                        heapq.heappush(pq, (d + c, v))
            for v, d in dist.items():
                self.T[gi, v] = d
        # Where the step toward a goal goes through a jump pad or a teleporter, the place to head for is the plate or the
        # entrance, not the point it takes him to: until 2026-10-08 the walker (the walking teacher, the scripted item
        # runner) and the "next step" inputs aimed at the far point, through the wall or up the tower.
        self.via = np.full((G, n, 3), np.nan, np.float32)
        self.move = np.zeros((G, n), bool)                    # the step toward the goal from here is not plain walking
        self._enter, self._special = enter, special           # (kept for linked())
        for gi in range(G):
            for a_ in np.nonzero(self.next[gi] >= 0)[0]:
                k_ = (int(a_), int(self.next[gi, a_]))
                e_ = enter.get(k_)
                if e_ is not None:
                    self.via[gi, a_] = e_
                self.move[gi, a_] = k_ in special

    def add_goals(self, points):
        """more goals (TARGETS: a map's holding places): their rows of T, next, via, move, of the step to take (walk) and
        of pro_step, worked out from the walking map as the first ones' were. T_walk, a scripted walker's ways to the
        items, keeps its rows. Returns the first new row. A field made by linked() after this has the rows too."""
        import heapq
        pts = np.array(points, np.float32).reshape(-1, 3)
        g0, n = len(self.goals), len(self.nodes)
        T = np.full((len(pts), n), 1e9, np.float32)
        nxt = np.full((len(pts), n), -1, np.int32)
        via = np.full((len(pts), n, 3), np.nan, np.float32)
        move = np.zeros((len(pts), n), bool)
        jl_ = getattr(self, "_jl", None) if (getattr(self, "jlink", None) is not None and getattr(self, "jd", None) is not None) else None
        jlk_ = np.full((len(pts), n), -1, np.int32) if jl_ is not None else None
        for gi, gp in enumerate(pts):
            b = int(self.locate(gp[None])[0])
            dist, pq = {b: 0.0}, [(0.0, b)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, c in self.radj[u]:
                    if d + c < dist.get(v, 1e18):
                        dist[v] = d + c
                        nxt[gi, v] = u
                        heapq.heappush(pq, (d + c, v))
            for v, d in dist.items():
                T[gi, v] = d
            for a_ in np.nonzero(nxt[gi] >= 0)[0]:
                k_ = (int(a_), int(nxt[gi, a_]))
                if jl_ is not None and k_ in jl_:           # (a field made by linked(): its jump links, as linked() marks them)
                    jlk_[gi, a_], move[gi, a_] = jl_[k_], True
                    continue
                e_ = self._enter.get(k_)
                if e_ is not None:
                    via[gi, a_] = e_
                move[gi, a_] = k_ in self._special
        if jl_ is not None:                                  # (2.3c: a field made by linked() gets its jump look-ahead rows too; until
            self.jlink = np.concatenate([self.jlink, jlk_])  # NEAR23 no goal was ever added to one)
            la_ = [JL.look_ahead(nxt[gi], jlk_[gi], self.nodes) for gi in range(len(pts))]
            self.jd = np.concatenate([self.jd, np.stack([x[0] for x in la_]).astype(self.jd.dtype)])
            self.ji = np.concatenate([self.ji, np.stack([x[1] for x in la_]).astype(self.ji.dtype)])
        own_walk = getattr(self, "walk", None) is not None and self.walk is not self.next
        self.goals = np.concatenate([self.goals, pts])
        self.T = np.concatenate([self.T, T])                 # (a new array: T_walk, where it was this one, keeps the items' rows)
        self.next = np.concatenate([self.next, nxt])
        self.via = np.concatenate([self.via, via])
        self.move = np.concatenate([self.move, move])
        if getattr(self, "walk", None) is not None:
            self.walk = np.concatenate([self.walk, nxt]) if own_walk else self.next
        if getattr(self, "pro_step", None) is not None:
            self.pro_step = np.concatenate([self.pro_step, np.zeros(T.shape, bool)])
        return g0

    def linked(self, links, jumps):
        """a copy of this field whose ways also take the pros' jumps (sim/jump_links.py; links: from, to, seconds, jump).
        Its T, next, via and move are worked out again from the walking map and the links; jlink is the jump a point's
        next step is (-1: a plain step), jd and ji the first jump ahead on the way from every point (the units of way to
        its take-off, which jump)."""
        import copy
        import heapq
        X = copy.copy(self)
        n, G = len(self.nodes), len(self.goals)
        radj, jl = [list(l_) for l_ in self.radj], {}
        for a, b, t, k in links:
            radj[b].append((int(a), float(t)))
            jl[(int(a), int(b))] = int(k)
        X.radj, X.jumps, X._fwd, X._from = radj, list(jumps), None, {}
        X._jl = jl                                           # (WAYS: sim/ways.py reads it)
        X.T = np.full((G, n), 1e9, np.float32)
        X.next = np.full((G, n), -1, np.int32)
        for gi, gp in enumerate(self.goals):
            b = int(self.locate(gp[None])[0])
            dist, pq = {b: 0.0}, [(0.0, b)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, c in radj[u]:
                    if d + c < dist.get(v, 1e18):
                        dist[v] = d + c
                        X.next[gi, v] = u
                        heapq.heappush(pq, (d + c, v))
            for v, d in dist.items():
                X.T[gi, v] = d
        X.via = np.full((G, n, 3), np.nan, np.float32)
        X.move = np.zeros((G, n), bool)
        X.jlink = np.full((G, n), -1, np.int32)
        for gi in range(G):
            for a_ in np.nonzero(X.next[gi] >= 0)[0]:
                k_ = (int(a_), int(X.next[gi, a_]))
                if k_ in jl:
                    X.jlink[gi, a_], X.move[gi, a_] = jl[k_], True
                    continue
                e_ = self._enter.get(k_)
                if e_ is not None:
                    X.via[gi, a_] = e_
                X.move[gi, a_] = k_ in self._special
        la = [JL.look_ahead(X.next[gi], X.jlink[gi], self.nodes) for gi in range(G)]
        X.jd, X.ji = _stack([x[0] for x in la]), _stack([x[1] for x in la])
        X.pro_step = np.zeros((G, n), bool)
        return X


    def _grid(self, nav_path, dims, w):
        """nearest node for every grid cell. Cached beside the walking map, or in $ROUTE_CACHE (the game server's map
        folder is read-only): building it took minutes on a big map (2026-10-06, Blood Run froze the server for the
        duration). Built in two passes: every node claims the cells within 256 units of it, the cells left (outside
        the walkable space) by brute force in chunks."""
        idx = np.nonzero(~self.dead)[0] if self.dead.any() else np.arange(len(self.nodes))   # the dead points are never "the nearest"
        nodes = self.nodes[idx]
        n = len(nodes)
        key = "{}x{}x{}_{}_{}".format(dims[0], dims[1], dims[2], n, int(self.CELL))
        ext = ".grid.npz"
        legacy_ext = None
        if self.dead.any():                                  # its own file: the plain table is another run's
            import zlib
            crc = zlib.crc32(self.dead.tobytes()) & 0xffffffff
            key += "_live{}".format(crc)
            ext = ".grid_{:08x}.npz".format(crc)
            legacy_ext = ".grid_live.npz"
        paths = [nav_path + ext]
        read_paths = list(paths)
        if legacy_ext is not None:
            read_paths.append(nav_path + legacy_ext)
        for p in read_paths:
            try:
                with np.load(p) as z:
                    if str(z["key"]) == key:
                        return z["table"]
            except (OSError, KeyError, ValueError):
                pass
        dims = np.asarray(dims, np.int64)
        cx = [self.lo[k] + (np.arange(dims[k]) + 0.5) * self.CELL for k in range(3)]
        tf = np.full(int(np.prod(dims)), -1, np.int64)
        bf = np.full(int(np.prod(dims)), np.inf, np.float32)
        R = int(256 // self.CELL)
        off = _stack(np.meshgrid(*[np.arange(-R, R + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        base = ((nodes - self.lo) / self.CELL).astype(np.int64)
        for s0 in range(0, n, 1024):
            nd = np.arange(s0, min(n, s0 + 1024))
            cells = base[nd][:, None, :] + off[None, :, :]
            ok = ((cells >= 0) & (cells < dims)).all(2)
            ci = _clip(cells, 0, dims - 1)
            centers = _stack([cx[0][ci[..., 0]], cx[1][ci[..., 1]], cx[2][ci[..., 2]]], -1)
            d2 = np.where(ok, (((centers - nodes[nd][:, None, :]) * w) ** 2).sum(2), np.inf).astype(np.float32).ravel()
            flat = ((ci[..., 0] * dims[1] + ci[..., 1]) * dims[2] + ci[..., 2]).ravel()
            np.minimum.at(bf, flat, d2)
            hit = np.isfinite(d2) & (d2 == bf[flat])
            tf[flat[hit]] = np.repeat(nd, off.shape[0])[hit]
        rest = np.nonzero(tf < 0)[0]
        if len(rest):
            pts = _stack(np.unravel_index(rest, tuple(dims)), 1)
            P = _stack([cx[0][pts[:, 0]], cx[1][pts[:, 1]], cx[2][pts[:, 2]]], 1) * w
            nw = nodes * w
            for c0 in range(0, len(rest), 512):
                d2 = ((P[c0:c0 + 512, None, :] - nw[None, :, :]) ** 2).sum(2)
                tf[rest[c0:c0 + 512]] = d2.argmin(1)
        table = idx[tf].reshape(tuple(dims)).astype(np.int32)
        for p in paths:
            try:
                np.savez(p, table=table, key=key)
                break
            except OSError:
                continue
        return table

    def locate(self, pos):
        out = qsim.locate_grid(pos, self._lo32, self._dims32, self._table_c)
        if out is not None:
            return out
        c = _clip(((pos - self.lo) * 0.03125).astype(np.int64), 0, self._dims_m1)
        return self._table_flat[(c[:, 0] * int(self._dims32[1]) + c[:, 1]) * int(self._dims32[2]) + c[:, 2]]

    def from_node(self, a):
        """seconds from point a to every point of the walking map (worked out once per point and kept)"""
        if getattr(self, "_fwd", None) is None:
            self._fwd, self._from = [[] for _ in range(len(self.nodes))], {}
            for b_, lst in enumerate(self.radj):
                for a_, c_ in lst:
                    self._fwd[a_].append((b_, c_))
        t = self._from.get(a)
        if t is None:
            import heapq
            dist, pq = {a: 0.0}, [(0.0, a)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, c in self._fwd[u]:
                    if d + c < dist.get(v, 1e18):
                        dist[v] = d + c
                        heapq.heappush(pq, (d + c, v))
            t = np.full(len(self.nodes), 1e9, np.float32)
            t[list(dist)] = list(dist.values())
            self._from[a] = t
        return t


    def ways(self, far=15.9):
        """the seconds of way between any two points of the walking map (N_V02: the way to where he believes the enemy
        is): W[b, a] is the way from a to b in sixteenths of a second, 255 = none or more than far seconds. Worked out
        once (a search from every point: half a minute on a big map) and kept in a file beside the walking map, or in
        $ROUTE_CACHE, named by a check sum of the links: another set of switches has another file."""
        import heapq
        import zlib
        n = len(self.nodes)
        flat = np.array([(u, v, int(round(c * 1000.0))) for u, l_ in enumerate(self.radj) for v, c in l_], np.int64).reshape(-1, 3)
        key = "{}_{:08x}_{}".format(n, zlib.crc32(flat.tobytes()) & 0xffffffff, int(round(far * 16)))
        name = os.path.basename(self.nav_path) + ".ways_" + key + ".npz"
        dirs = [os.path.dirname(os.path.abspath(self.nav_path))]
        for d_ in dirs:
            try:
                z = np.load(os.path.join(d_, name))
                if str(z["key"]) == key and z["ways"].shape == (n, n):
                    return z["ways"]
            except (OSError, KeyError, ValueError):
                pass
        W = np.full((n, n), 255, np.uint8)
        radj, push, pop = self.radj, heapq.heappush, heapq.heappop
        for b in range(n):
            if self.dead[b]:
                continue
            dist, pq = {b: 0.0}, [(0.0, b)]
            while pq:
                d, u = pop(pq)
                if d > dist[u]:
                    continue
                for v, c in radj[u]:
                    nd = d + c
                    if nd <= far and nd < dist.get(v, 1e18):
                        dist[v] = nd
                        push(pq, (nd, v))
            W[b, np.fromiter(dist.keys(), np.int64, len(dist))] = np.minimum(
                np.rint(np.fromiter(dist.values(), np.float64, len(dist)) * 16.0), 254.0).astype(np.uint8)
        for d_ in dirs:
            try:
                tmp = os.path.join(d_, "{}.{}.tmp.npz".format(name, os.getpid()))
                np.savez_compressed(tmp, ways=W, key=key)
                os.replace(tmp, os.path.join(d_, name))
                break
            except OSError:
                continue
        return W



__all__ = [_k for _k in dir() if not _k.startswith("__")]      # (every global, the private ones too: the next file imports them all)
