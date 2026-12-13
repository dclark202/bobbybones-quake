"""Instruction finish times, dodge, aux truth columns, and item definitions (from game_base3)."""
from game_base3_aim6 import *  # noqa: F401,F403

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
# (3.0f S4b; the card's section 4) with TRACK_TRUTH, the truth of the brain's new readouts (game/brain_truth_30f.py says what each holds):
# the enemy's nine weapons and his ammo for each, his health and armor, the lethal stack of each (the game's armor rule), the enemy's death
# in the step, "he is shooting at me", "he has me in view and is turned toward me", a clear line from his eye to the enemy (the freelook
# label's). Labels only, never inputs, never paid, never read by the simulator itself
AUX_30F = tuple("en_has_" + w_ for w_ in WEAPONS) + tuple("en_ammo_" + w_ for w_ in WEAPONS) + (
    "en_hp", "en_armor", "me_lethal", "en_lethal", "en_died", "en_shoot_me", "en_aims_me", "en_los")
if TRACK_TRUTH:
    AUX_COLS = AUX_COLS + AUX_30F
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



__all__ = [_k for _k in dir() if not _k.startswith("__")]
