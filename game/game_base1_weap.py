"""Weapon rules, item beliefs, legs, and jump settings (from game_base1)."""
from game_base1_aim import *  # noqa: F401,F403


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
# v15 (2026-10-10, docs/design/SCOPE_v15.md), the groups "jump ahead" (the teacher's) and "grenade arc": the jump ahead on his way (jump_links.N_JUMP: that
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
# The trainer counts the taken outputs on the frames he moved himself only, and the switch on the frames it was read.
LEGS = True
LEGS_EVERY = int(S.LEGS_EVERY)
LEGS_OFF = int(S.LEGS_OFF)    # readings of "my own movement" in a row that end a stretch on his legs (2026-10-11: with
LEGS_KEEP = min(1.0, max(0.0, S.LEGS_KEEP))
LEGS_LAB = True and (False or LEGS_KEEP < 1.0)       # the labels are worked out and given
LEGS_FAST, LEGS_GAIN_FRAMES = 400.0, 80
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
# v0.3.3, one movement network step 2: LEGS_KEYS_ADD=1 (with LEGS; a PLAY_VAR) gives five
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


__all__ = [_k for _k in dir() if not _k.startswith("__")]
