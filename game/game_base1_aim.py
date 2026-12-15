"""Aim, intents, ways, combat, contest, stack, and style constants (from game_base1)."""
from game_base1_const import *  # noqa: F401,F403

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
# Intention (2026-10-06, v8): an explicit choice of what to go for (v8: read once a second and held in between; 3.0f S0: that
# reading and the hold are deleted, intend() reads it at his keep readings, five a second, see below): nothing, the mega, the red armor, the rocket launcher, the railgun, the lightning
# gun. Changing it costs INTENT_SWITCH. (3.0g H3: the way's pay to the chosen item, env.intent_seek x env.item_reward, both
# deleted at zero with ITEM_REWARD and INTENT_SEEK; the trip to a main weapon he lacks is paid by its own potential.) The choice is an
# input back to him, with the way to it, so "follow the arrow" is easy and "which arrow" is the decision.
# (Corrected 2026-12-05: the above is v8's design. What runs now: with the trainer's held draw (--held 1, HELD_G; 2.1c on, 3.0a
# at HELD_G 1) the keep column makes every head tick (every HEAD_EVERY = 8 frames, five a second) a reading (3.0f S0: the lock
# rule of a seat with no keep column deleted: such a seat is read every frame), and the target changes there when his scores plus the
# trip's held random numbers put another first (intend()). INTENT_SWITCH is unset 0.02 but 0 since 1.5a (3.0a: 0). The
# travel pay was intent_seek x item_reward x the item's INTENT_VALUE, 0 from 3.0a on, deleted in 3.0g H3; items are paid by the
# point (ITEM_PT_LO / ITEM_PT_HI) and BIG_PICK_SEQ with its trip, BIG_TRIP_CAP.)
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
# by his own choice. With the trainer's held draw there is no hold (3.0f S0: the lock, INTENT_HOLD, deleted).)
# (v8 to 3.0e: before he had reached it the choice held as an item's did (INTENT_HOLD), and TARGETS_FREE let a place be
# left at a reading for an item; both deleted with the lock in 3.0f S0.) Nothing is paid for it: no pay for the way, none for speed on it, no
# pay for being there, and leaving it costs nothing (INTENT_SWITCH is not charged). In an item run or a jump run the
# target is given, so a place is never one there. The item rule's lesson (intent_teach, the intention's teacher): where
# the rule names no item its label is -1 with the switch on, and the trainer leaves such a frame out, so that what he
# does with no item due is his own (it taught "nothing" there); the lesson is about which item among the items, so the
# trainer also takes the places out of its sum, as the enemy.
# A game server's plugin, which does not call step(): note_holds() every frame (the place reached).
HOLD_INTENT, HOLD_SLOTS = 9, 8                             # the first place among the intentions; how many
TARGETS = True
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
#   GONE_BELIEF=1      (v0.5.0; its hold, INTENT_HOLD, deleted in 3.0f S0) a choice is ended when its item is gone and not back in time ("gone"):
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
# frames the intention is read and only on them (intend()), and held between.
# So the way is chosen with the target; at a later reading he may keep the target and change the way, which is no
# change of intention: nothing is charged (INTENT_SWITCH), nothing given back, the trip and its seconds go on (and
# the target's age does not start again). In an item run or a jump run the way is
# the shortest. A scripted player's way is the shortest.
#   What follows the way: the inputs "his way" (seconds to go, the next step: _intent), his legs (the movement
# network is shown that set's steps and seconds: copies of its own field made the same way, _move_ways), the trip's pay
# and what is counted on it (speed on his way; "the item comes back in time"). The item rule, the ways to the items
# as inputs (N_ROUTE), the way to a holding place as an input (the holding places' group) and which of two items of a kind is "nearest"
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
#   (The seven inputs of his way now and the longer ways, always 0 with the switch off, are deleted from the game: 3.0d, CARD E.)
#   A game server's plugin: intend(choice, who, way) with the network's thirteenth output; nothing else (step() is not
# needed for the inputs: _intent() and _b3() read the sets directly).
WAYS = False
WAY_HEAD, N_WAYS = 12, 3
WT_EVERY, WT_MAX, WT_MIN_S, WT_MAX_S = 4, 202, 1.0, 20.0   # a trip's path: a point every WT_EVERY frames, at most WT_MAX; the trips that count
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
# and in possible sightlines"): (3.0g H3, rule 7: its pickup pay RAIL_PICK_PAY, at zero, deleted with its code and its term "rail_pick";
# the rail's pickup is paid by BIG_PICK_SEQ and its trip, BIG_TRIP_CAP) RAIL_LINE_PAY (0.10, live) at the pre-aim pay's own event (a fresh sighting) from beyond RAIL_LINE_D (768)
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
RAIL_LINE_PAY = S.RAIL_LINE_PAY
RAIL_LINE_D = 768.0
assert 0.0 <= CONTEST_W <= 1.0 and 0.0 <= CEDE_W <= 0.5, "CONTEST_W within 0 .. 1, CEDE_W within 0 .. 0.5"
assert 0.0 <= RAIL_LINE_PAY <= 1.0, "RAIL_LINE_PAY within 0 .. 1"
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
# (12:50; its hold, INTENT_HOLD, deleted in 3.0f S0) A choice holds unless the item was taken or he died;
# Pay for keeping a stack (owner, 2026-10-07: "good players maintain stack; bad players spawn and immediately start
# fighting"). Paid every second of a normal game while alive, in frags a minute at full value. A cost, STACK_BARE, while he
# holds none of the three big weapons, growing with the time he has gone without (nothing at the spawn, the full rate after
# STACK_BARE_RAMP seconds, on up to STACK_BARE_MAX times it). (3.0g H3, rule 7: the stack's pays that sat at zero, STACK_PAY for
# health above 100 and armor, STACK_WPN for the big weapons in hand, STACK_LOW for a stack under STACK_LOW_AT, deleted with their
# code; STACK_LOW_AT stays: the walking teacher and the drills read it.)
STACK_BARE = S.STACK_BARE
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
# (3.0g H3; BUILD.md "The second build", H3; the owner 12-14, W-198: "the pickup pay of a main weapon he lacks spread over the trip to its
#           pad, as the judge already does for the mega and the red armor") THE TRIP'S PAY. A pickup of the big three by order pays W, the
#           weapon's worth for him now: the larger of its pay by order (BIG_PICK_SEQ) and the trainer's running measure of what the gift
#           copies showed that weapon to be worth (set_trip_worth; none until the critic has passed its mark), the measure capped at
#           BIG_TRIP_CAP. For each of the three he does not own in this life (alive, in a normal round), a potential: his chance to reach
#           its pad first (win_judge.race_p, the judge's own chance for the mega and the red armor, on the truth: both players' walks on
#           the route field, the pad up or the seconds until it is back; the best of the weapon's pads) x W; each frame pays the change
#           of the potential (0 where he owns it, is dead, or the round has ended: a round's end pays minus what was held), the pickup
#           itself pays W. So a trip that ends in the pickup pays W in total, a walk there and back pays 0, and the enemy taking it or the
#           pad going down takes back what the trip had paid. Zero-sum as BIG_PICK_SEQ (SMALL_ZERO: the enemy loses as much). The truth is
#           read in the pay only, never in his inputs. The term "big_trip"; counters stats["trip"] (game_pay_items._step_trip_pay).
BIG_TRIP_CAP = S.BIG_TRIP_CAP
TRIP_ORDER = (0, 2, 1)                                      # (big_got's order rocket launcher, lightning gun, railgun -> the price's: rl, rg, lg)
TRIP_COLS = ("paid toward (the potential's rises)", "paid back (its falls)", "paid at the pickup (W less the potential held before it)",
             "pickups of it while he lacked it", "of them his first of the three", "his second", "his third", "W paid at those pickups",
             "seat-frames he lacked it (alive, a normal round)", "W summed on those frames")
assert 0.0 <= BIG_TRIP_CAP <= 1.0, "BIG_TRIP_CAP within 0 .. 1"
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




__all__ = [_k for _k in dir() if not _k.startswith("__")]
