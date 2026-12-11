"""Whole games, win pay, overtime, openings, and pro starts (from game_base2)."""
from game_base2_keys import *  # noqa: F401,F403

GAME_P = S.GAME_P
WIN_PAY = False
GAME_ON = GAME_P > 0
assert 0 <= GAME_P <= 1.0 + 1e-9, "GAME_P is a share of the games' time"
GAME_LEN = 600.0
GAME_FRAMES = int(round(GAME_LEN / DT))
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
#                 on; nothing is reset between periods (no done: the memory goes on).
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
#   A MOMENT (what _moment_take copies and _moment_set puts back: the trainer's frozen-moment branch, sim/branch.py) is everything
#                 the simulator keeps for the two players of a match and for the match: every array with a row a player or a
#                 row a match (bodies, stacks, weapons, rockets in the air, the items' clocks, dropped weapons, score and game
#                 clock, and what each player KNOWS), the delayed sightings on their way, and the inputs of that frame. Not
#                 kept: the network's own memory, the simulator's random numbers, the frame counters that stagger the players'
#                 readings, the hand statistics' last two seconds, and of the movement library the flags of a body in motion
#                 (jump held, the 160 ms after a teleporter, the double-jump clock): place, speed and view are exact.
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
MOMENT_P = PRO_START_P                                    # (the rounds begun from a moment: the pro starts; the mid-game, spawn and rail
MOMENTS = MOMENT_P > 0                                    #  starts, the late rounds, the fight, people's and generated starts: cut, shares 0)
assert PRO_START_P >= 0 and GAME_P + MOMENT_P <= 1.0 + 1e-9, "GAME_P and PRO_START_P are shares of the games' time"
MID_LO, MID_HI, MID_PER_GAME = 60.0, 480.0, 2               # (the bare draw at a whole game's start, _moment_game: its bounds)
# what a moment does not hold: the map's and the setup's tables (some have as many rows as there are players or matches
# in one simulator or another), the group's fixed structure, and what only reports the step just made to the trainer
MOMENT_STATIC = ("cell_n", "cell_table", "floor_off", "hand_tab", "hi", "hold_feat", "hold_node", "hold_pos", "item_pos", "jump_a",
                 "jump_b", "jump_lab_off", "lo", "long_dirs", "pad_dest", "pads", "persona_p", "shot_fire", "shot_scarce", "shot_way", "spam_places",
                 "spawn_yaw", "spawns", "spots", "t_bins", "t_goal", "t_route", "t_turn", "tele_in", "tele_out", "up_dirs", "v02_pf", "v02_pp",
                 "v02_ways", "v02_zs", "view_grid", "w_table", "wall_dirs", "xpts", "open_first", "open_rank", "open_kind", "rule_tn", "hand_buf",
                 "foe", "fidx", "others", "grp", "slot", "legs_keep_who", "react_seat", "acquire_seat", "hold_seat", "wown_seat",
                 "intent_live", "intent_changed", "intent_teach", "key_dec", "legs_live", "legs_on", "way_live", "legs_lab", "legs_wh", "win_pay",
                 "r_long", "op_lab", "pf_node", "emg_links",
                 "pro_mm", "pro_t0", "pro_s0",                     # (PRO_START_P)
                 "pa_closed", "pa_since", "pa_pos", "pa_life", "stag_first", "mix_first", "_own_eye", "_own_view_dir",    # (the pre-aim counters, STAGGER_START, MIX_FIRST, OWN_PROJ_VIEW)
                 "force_instr", "ins_drill", "ins_drill_t", "ins_drill_arm", "ins_drill_w", "force_quiet", "ins_spn", "ins_spfire")   # (2.1: a force and a drill are the seat's, not the moment's)
MOMENT_HIST = ("opp_hist", "v02_q")                          # the last frames' sightings: lists of tuples of arrays a player a row

__all__ = [_k for _k in dir() if not _k.startswith("__")]
