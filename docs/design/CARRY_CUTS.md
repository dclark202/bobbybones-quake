# The carry's cut list (stage 3)

> **2026-12-08:** the cutting tools this page names (`tests/replay/`'s `dead.py`, `fold.py`, `split.py`, `cut_names.py`, `prune_settings.py`, `make_plan.py`, `compare_moments.py`, `api_keep.txt`) were removed from the repository in the clean-up of that day; they are in git history only. The cut list itself is the record.


What was cut from the game carried over from the first repository (3.0c's simulator, `game/duel_env_ffa.py`), why it is off in 3.0c
(the setting and its value), and how many lines went. Every group was proven by the fixed-seed replay before it was committed
(`tests/replay/`; numbers in `docs/design/CARRY_REPORT.md`). The rule: decided by the settings, never by what the reference replays
happen to visit. Coverage only pointed at what to look at.

## How the cuts were made

Four tools in `tests/replay/`, run in this order and repeated until nothing changed:

| Tool | What it does |
|---|---|
| `fold.py` | An `if` or `x if T else y` whose test is decided by a setting at its 3.0c value, or by a module constant set once and never changed at run time, is replaced by the branch that runs (a true test keeps its body, a false one its `else`). The game's own build values are folded too: it plays groups of two (`self.G = 2`) and never a test-room map (`self.lab = None`). With `--literals`, every remaining read of an on/off constant becomes `True` or `False`, so the switch stops being a name |
| `cut_names.py` | Takes out the first repository's save and live bookkeeping: `PLAY_VARS` (the names a save carried; the settings file's `[player]` block replaces it) and the live-value lists `WIN_LIVE`, `AIM2_LIVE`, `AIM6_LIVE` |
| `dead.py` | Takes out every function, method and constant nothing reads any more (a name searched as a word in the game's and the tests' code, notes and docstrings left out). The names the first repository's callers use on the game (its trainer and worker, the checks' player, the teacher's helpers, the server plugins) are kept: `tests/replay/api_keep.txt`, less the ones only an off feature calls |
| `prune_settings.py` | Takes every value the game no longer reads out of `settings/game.toml` (the loader refuses an unread name) |

## What stays a setting because training and the checks differ

The first repository's checks (`tools/run/checks_arena.py`) play every name training sets except its `TRAINING_ONLY` list (the
round mix and curricula, jump practice, pays and costs, teachers and labels, the trainer's own), which they leave at the code's
default; the server plugin plays a save's `PLAY_VARS` and leaves the rest at the default. A name whose 3.0c value differs from that
default is on in training and off in the checks (or the reverse), so it was **not folded** and stays a setting, with both branches
of its code. 103 names: AWARE_LOG BIG_ONCE BIG_PICK BIG_PICK_SEQ BLIND_BRAIN BLIND_FIRE_W BLIND_PLACES BLIND_RL_DMG BLIND_RULE CEDE_W
CONTEST CONTEST_LOG CONTEST_P CONTEST_W CONTROL_TRUTH COST_FIRE_W COST_JERK_W DMG_ENEMY_ONLY FIGHT_TRUTH FREE_SEE GAME_P INTENT_SWITCH
ITEM_DECAY ITEM_FLAT ITEM_PT_HI ITEM_PT_LO ITEM_RATE_AR ITEM_RATE_HP JRUN_SPEED_BACK JUDGE_ITEMS JUDGE_PAY JUMPS JUMP_ALL JUMP_FAR_P
JUMP_FOCUS_W JUMP_KEEP_CLOSED JUMP_OVER_ANY JUMP_OVER_PAY JUMP_PAST_PICK JUMP_RUNUP JUMP_SKIP JUMP_SOLID_FIX JUMP_VARY JUMP_WEIGHT
JUMP_W_CAP JUMP_W_DROP JUMP_W_FLOOR KEY_SETS LEGS_KEEP MIX_FIRST NEAR_MISS OPENINGS OPEN_SILENT PAY_SPLIT PRO_ITEMS PRO_JSTART_MAXLEAD
PRO_JSTART_P PRO_JUMP PRO_START_P PRO_WEAPON RAIL_CHAIN RAIL_FAR_HI RAIL_FAR_LO RAIL_FAR_PAY RAIL_LINE_PAY RAIL_PICK_PAY RAIL_START_LEN
RAIL_START_YAW RAIL_STREAK_CAP RAIL_WOULD RDRILL RJ_FROM_JUMP RJ_LOOK_CLEAR RJ_LOOK_P RJ_ONLY RJ_TEACH RJ_TEACH_PITCH RULE_CONTEST
RULE_HUNT SHOT_W SMALL_ZERO SM_PASS SOLO_SELF SPAWN_TEACH SPEED_LOS SPEED_PAY_RUN STACK_BARE STACK_BARE_MAX STACK_KEYS STACK_TEACH
STAGGER_START START_GUN_W STUCK_STARTS STYLE_BAND TEACH_KEYS_ONLY TRACK_RACE TRACK_TRUTH TRACK_Z TRICK_P WIN_ADD WIN_END WIN_JUDGE
WIN_SHADOW. Plus **NO_SWITCH** (training leaves it unset and the trainer turns the legs' switch off itself; the checks' and the server's
saves carry NO_SWITCH=1), and the constants made from these names, which were not folded either: AUX_COLS GAME_ON LEGS_LAB MOMENTS
MOMENT_P PAY_TERMS PT_IX RAIL_FRAMES RAIL_KIND RAIL_MEAN RJ_ONLY_MAP. The instance values the trainer's worker sets (the round kinds'
shares, the arena's sets and rooms, the loadout) differ in the checks too (`tools/duel_eval.py` sets its own) and stay settings.

Not judged here: the server plugin's own differences (it applies a save's `PLAY_VARS`; game rules such as knockback are the real
game's there). Stage 9 reads the plugin.

## Group A: the branches the settings decide (commit 1aaf8ed)
`fold.py` without literals: 608 folds, 1953 lines. By the name in the folded test (a fold whose test names several is shared among them; "if" = the body kept, "else" = the else kept or the whole statement gone):

| Name | Value | Folds | Lines (shared) | Branch kept |
|---|---|---|---|---|
| INSTR | False | 22 | 330 | else/if |
| MOVE25 | False | 27 | 110 | else |
| MOVE25B | False | 11 | 91 | else |
| RACE | False | 35 | 84 | else/if |
| self.lab | None | 10 | 76 | else |
| NEAR23 | False | 20 | 59 | else |
| VIA24 | False | 12 | 56 | else/if |
| RACE_B | False | 9 | 48 | else/if |
| WAYS | False | 15 | 46 | else/if |
| RACE_FIX | False | 13 | 34 | else |
| ROUTE_COPY | '' | 2 | 28 | else |
| STYLE_P | 0.0 | 4 | 28 | else |
| COMBAT | False | 4 | 27 | else/if |
| HOP_PAY | 0.0 | 1 | 27 | else |
| COVER_PAY | 0.0 | 3 | 26 | else |
| KEEP_ZONE | False | 5 | 24 | else |
| BLIND_AHEAD | False | 6 | 22 | else/if |
| RAIL_STREAK_PAY | 0.0 | 1 | 20 | else |
| HEAD_EVENTS | False | 5 | 19 | else |
| STUCK_LOG | False | 3 | 18 | else |
| SHOT_COST | 0.0 | 2 | 18 | else |
| HAND_BAND | True | 4 | 17 | if |
| EVT_DELAY | True | 14 | 17 | else/if |
| LG_DEAF | True | 8 | 16 | else/if |
| PICK23 | False | 5 | 16 | else |
| RACE_LOG | False | 9 | 15 | else |
| SELF_DEBT | False | 6 | 14 | else |
| RAIL_START_P | 0.0 | 2 | 14 | else |
| PRO_ROUTES | False | 1 | 14 | else |
| SPACE_TRUTH | False | 3 | 13 | else |
| WATCH_PAY | 0.0 | 2 | 12 | else |
| RJ_COPY | False | 5 | 12 | else |
| HEAR_QL | True | 13 | 12 | else/if |
| EASY_LOG | False | 5 | 12 | else/if |
| NOWAY_FIX | 0.0 | 3 | 12 | else |
| VIA_WAY_FIX | False | 1 | 12 | else |
| FIGHT | True | 11 | 11 | else/if |
| WIN_SHAPE_K | 0.0 | 4 | 10 | else/if |
| RESPAWN_QL | 1.0 | 17 | 10 | if |
| HEAR_FIX | True | 6 | 10 | if |
| OVERTIME | True | 11 | 10 | if |
| KNOW_PAY | 0.0 | 1 | 10 | else |
| HUNT | True | 2 | 10 | if |
| WAY_MEASURE | False | 3 | 10 | else |
| EN_STACK | True | 8 | 10 | else/if |
| PRO_WAYS | False | 3 | 10 | else |
| KEEP_SIG | False | 2 | 10 | else |
| KNOWN_TRUTH | False | 3 | 10 | else |
| SPAWN_TRUTH | False | 3 | 10 | else |
| MOVE | 3 | 2 | 9 | else |
| RDRILL_ALL | False | 2 | 9 | else |
| PREAIM_PAY | 0.0 | 1 | 9 | else |
| BEL24_BRAIN | True | 3 | 9 | if |
| WAY23 | False | 3 | 8 | else |
| HAND_TEACH | False | 2 | 8 | else |
| self.G | 2 | 4 | 8 | else/if |
| OUT_LIVE | 1.5 | 2 | 8 | if |
| RUN_TARGET_W | 0 | 2 | 8 | else |
| SENSE_MINOR | True | 16 | 8 | else/if |
| ITEM_BELIEF | True | 4 | 8 | else/if |
| PICK24 | False | 5 | 7 | else |
| STACK_DIFF | 0.0 | 1 | 7 | else |
| NOWAY_MAX | 0.0 | 1 | 7 | else |
| LEGS_TURN_ADD | False | 4 | 7 | else |
| WALK_FIX | True | 12 | 7 | if |
| AIM2_SPLIT | True | 7 | 7 | if |
| DRIFT_IN | False | 4 | 7 | else/if |
| DRILL_INS_RATE | 0.0 | 1 | 7 | else |
| LEGS_STAND | False | 2 | 7 | else |
| BRAIN_READ | True | 6 | 6 | else/if |
| NEAR_FIX24 | False | 5 | 6 | else |
| EDGE_PAY | 0.0 | 3 | 6 | else |
| CLAW_ON_DEATH | False | 2 | 6 | else |
| WIN_PAY | False | 4 | 6 | else/if |
| FIRE_QL | True | 5 | 6 | if |
| AIM3 | True | 6 | 6 | if |
| INS_BIND | False | 3 | 6 | else/if |
| RULE_BLIND | 0.0 | 1 | 6 | else |
| WKEY_FREE | True | 2 | 6 | if |
| RACE_OWN | 0.0 | 3 | 6 | else/if |
| S.ROUTE_CACHE | '' | 3 | 6 | else |
| JUMP_COST | 0.0 | 1 | 6 | else |
| FOLLOW_PAY | 0.0 | 1 | 5 | else |
| MOMENT_WEIGHTED | 0 | 1 | 5 | else |
| GROUND_SENSE | True | 3 | 5 | else |
| LG_QUIET_COST | 0.0 | 2 | 4 | else |
| SURPRISE_MS | 0.0 | 1 | 4 | else |
| EN_ON | True | 3 | 4 | else/if |
| ITEM_PT_MIX | 1.0 | 2 | 4 | else |
| HOP_CHAIN | 0.0 | 2 | 4 | else |
| RJ_LOOK_FREE | 0.0 | 2 | 4 | else |
| HEAD_PAY_TRUTH | False | 2 | 4 | else |
| LEGS_IN | True | 2 | 4 | if |
| LG | 2 | 3 | 3 | else |
| RG | 1 | 3 | 3 | else |
| RL | 0 | 3 | 3 | else |
| DODGE_IN | True | 2 | 3 | else/if |
| RL_QL | True | 2 | 3 | if |
| LAVA | True | 4 | 3 | if |
| TA_HEAD | 13 | 2 | 3 | else |
| CMB_PTS | True | 3 | 3 | if |
| TRICKS | True | 3 | 3 | if |
| HAND6_ON | False | 4 | 3 | else/if |
| TARGETS_FREE | 2 | 2 | 3 | else/if |
| HB_CODIR | 1.0 | 1 | 3 | else |
| DRILL_INS_P | 0.0 | 1 | 2 | else |
| NORMAL | 0 | 1 | 2 | else |
| ARMOR_COST | 1.0 | 1 | 2 | else |
| KNOCK_NOW | True | 3 | 2 | if |
| LEGS | True | 2 | 2 | if |
| CROUCH_FIX | True | 3 | 2 | if |
| AIM2_SMOOTH_K | 1.0 | 1 | 2 | else |
| ZOOM_PERCEPT | True | 3 | 2 | if |
| TARGETS | True | 2 | 2 | if |
| WALK_NO_JUMP | True | 2 | 2 | if |
| PRO_START_LEN | 0.0 | 5 | 2 | else/if |
| PEOPLE_START_SHARE | 0.0 | 1 | 2 | else |
| GEN_START_SHARE | 0.0 | 1 | 2 | else |
| TEACH_FREE | False | 1 | 2 | else |
| EMERGE_IN | True | 1 | 2 | else |
| RAIM_BELIEF | 1.0 | 2 | 2 | if |
| RL_AIM | True | 1 | 2 | else |
| VEL_MIN | 0.0 | 1 | 2 | else |
| SPACE_IN | False | 2 | 2 | else/if |
| DODGE_G | 1.0 | 1 | 2 | else |
| FINGER_IN | True | 1 | 2 | else |
| VEL_FIX | True | 2 | 2 | if |
| OWN_PROJ_VIEW | True | 2 | 2 | if |
| WEAPON_FREE | True | 2 | 2 | if |
| AIM2_FLINCH | True | 1 | 2 | else |
| LEGS_KEYS_ADD | False | 2 | 2 | else |
| RUN_TEACHER | False | 1 | 2 | else |
| START_GUN_P | 0.0 | 2 | 2 | else |
| S.RACE | False | 1 | 2 | else |
| AIM2 | True | 5 | 2 | if |
| MOVE25B_G | 0.0 | 2 | 1 | if |
| MOVE25_G | 0.0 | 2 | 1 | if |
| DROPS | True | 1 | 1 | if |
| GL_QL | True | 1 | 1 | if |
| MISSILE_POINT | True | 5 | 1 | if |
| AUTO_SWITCH | True | 1 | 1 | if |
| TELEFRAG | True | 1 | 1 | if |
| WAY_HEAD | 12 | 1 | 1 | else |
| HOP_QUIET | True | 1 | 1 | if |
| RACE_LOG_DIR | '' | 1 | 1 | if |
| RACE_P | 0.0 | 1 | 1 | if |
| RACE_ALL | False | 1 | 1 | else |
| RACE_GHOSTS | '' | 1 | 1 | if |
| RDRILL_P | 0.0 | 1 | 1 | if |
| SPAWN_START_BEL | True | 1 | 1 | if |
| WIN_STACK | False | 1 | 1 | if |
| INS_CHUNK | 40.0 | 1 | 1 | else |
| PROJ_FIX | True | 1 | 1 | if |
| DRIFT_MIN | 2.0 | 1 | 1 | if |
| RANGE_FIX | True | 2 | 1 | if |
| S.FAST_OBS | False | 1 | 1 | if |
| DODGE_SEEN | True | 1 | 1 | if |
| SIGHT24_G | 1.0 | 1 | 1 | if |
| PROJ_SEE | True | 2 | 1 | else/if |
| SM_ITEMS | True | 1 | 1 | if |
| W24_FEAT | False | 1 | 1 | if |
| N_DENSE | 0 | 1 | 1 | if |
| LEGS_OFF | 2 | 1 | 1 | if |
| LEGS_KEY_FIX | True | 1 | 1 | if |
| JE_ON | True | 1 | 1 | if |
| NEAREST | True | 1 | 1 | if |
| ITEM_DROP | True | 1 | 1 | if |
| SPAWN_QL | True | 1 | 1 | if |
| AUTO_HOP | False | 1 | 1 | if |
| QL_JUMP | True | 1 | 1 | if |
| QL_FLOAT | True | 1 | 1 | if |
| AMMO_PACKS | False | 1 | 1 | if |
| HEAR_QL_RANGE | 0.0 | 1 | 1 | else |
| N_25B | 16 | 4 | 1 | if |
| N_30C | 9 | 4 | 1 | if |
| GONE_BELIEF | True | 1 | 0 | if |
| RACE_REF | '' | 1 | 0 | if |
| DRIFT_SIGMA | 0.0 | 1 | 0 | if |
| DRIFT_WEBER | 0.1 | 1 | 0 | if |
| PERCEPT_SPEED_MAX_LG | 0.0 | 1 | 0 | if |
| PERCEPT_SPEED_MAX_RG | 0.001 | 1 | 0 | if |
| AIM2_FOCUS | True | 2 | 0 | if |
| QL_FWD | False | 1 | 0 | if |
| QL_LAND | True | 1 | 0 | if |
| N_25M | 28 | 3 | 0 | if |
| N_24H | 54 | 2 | 0 | if |
| N_AH | 13 | 2 | 0 | if |
| N_DG | 7 | 2 | 0 | if |
| N_FG | 20 | 2 | 0 | if |
| N_INS | 48 | 2 | 0 | if |
| N_ORD | 10 | 1 | 0 | if |
| N_SP | 8 | 1 | 0 | if |
| N_SPT | 51 | 1 | 0 | if |
| N_YT | 4 | 1 | 0 | if |
| WALK_SILENT | True | 2 | 0 | if |
| RULE_WALK | False | 1 | 0 | else |
| WIN_LONG | False | 1 | 0 | else |
| WIN_PS | 300.0 | 1 | 0 | if |
| HIGH_PAY | 0.0 | 2 | 0 | else |
| TRAIL_EAR_FIX | True | 1 | 0 | if |
| KA_HEAD | 13 | 1 | 0 | else |
| TEACH_BEST | False | 2 | 0 | else |
| S.LEGS_NET | 'data/sim_runs/legs_30a.npz' | 1 | 0 | if |
| RJ_CLEARED | True | 1 | 0 | if |
| SOLIDS | True | 1 | 0 | if |
| QL_MOVE | True | 1 | 0 | if |
| SHOT_MASK | True | 1 | 0 | if |
| INS_WAY | False | 1 | 0 | else |
| DUEL_QL | True | 3 | 0 | if |
| S.DENSE_VIEW | False | 1 | 0 | else |
| HAND_TEACH_REDRAW | 4.0 | 1 | 0 | if |
| FAST_HANDS | True | 1 | 0 | if |
| MOUSE_DENSE | True | 2 | 0 | if |
| THUMB_50MS | False | 1 | 0 | else |

## Group B: the save bookkeeping, the on/off switches made literal, and what nothing reads any more
- `cut_names.py`: 50 statements, 60 lines (PLAY_VARS, WIN_LIVE, AIM2_LIVE, AIM6_LIVE).
- `fold.py --literals`: 194 reads of an always-on or always-off switch made `True` / `False`; the switches (value at 3.0c): AHEAD_IN on, AIM2 on, AIM2_FLINCH on, AIM2_FOCUS on, AIM2_SPLIT on, AIM3 on, AUTO_HOP off, AUTO_SWITCH on, BLIND_AHEAD off, BRAIN_READ on, CMB_PTS on, COMBAT off, CROUCH_FIX on, DESC_OX off, DODGE_IN on, DODGE_SEEN on, DRIFT_IN off, DROPS on, EASY_LOG off, EN_STACK on, FIGHT on, FIGHT_TARGET off, FIRE_QL on, GL_QL on, GONE_BELIEF on, HAND6_ON off, HAND_BAND on, HAND_TEACH off, HAND_TEACH_GENERAL off, HEAD_EVENTS off, HEAR_FIX on, HEAR_QL on, HUNT on, INSTR off, INS_BIND off, INS_NO_NONE off, ITEM_BELIEF on, JE_ON on, KEEP_SIG off, KEEP_ZONE off, KNOCK_NOW on, KNOCK_QL on, LAVA on, LEGS on, LEGS_IN on, LEGS_IN_CHECK off, LEGS_KEYS_ADD off, LEGS_LABEL off, LEGS_LOOK on, LEGS_TURN_ADD off, LG_DEAF on, MISSILE_POINT on, MOUSE_DENSE on, MOVE25 off, MOVE25B off, NEAR23 off, OVERTIME on, PICK23 off, PICK24 off, PREFIRE on, PROJ_FIX on, QL_FLOAT on, QL_FWD off, QL_JUMP on, QL_LAND on, QL_MOVE on, RACE off, RACE_B off, RACE_LOG off, RJ_COPY off, RL_QL on, SENSE_MINOR on, SHOT_MASK on, SM_ITEMS on, SOLIDS on, STUCK_LOG off, TARGETS on, TRICKS on, VEL_FIX on, VIA24 off, W24_FEAT off, WALK_FIX on, WALK_NO_JUMP on, WALK_SILENT on, WAYS off, WEAPON_FREE on, WEAPON_OWN on, WIN_LONG off, WIN_PAY off, WIN_STACK off, WKEY_FREE on, ZOOM_OFF on, ZOOM_PERCEPT on.
- `dead.py`: 238 definitions, 3304 lines: 92 methods (2732 lines) and 146 module functions and constants (572 lines).
  Methods: _hop_chain (44), _rg_far (16), route_copy_label (140), rj_copy_label (72), _rjc_close (10), _m25_phi (22), _rc_end (20), _rc_pay (20), _rcl_flush (20), _rcl_trips (17), _rcl_end (11), _rcl_frame (14), _rc_step (88), _rcb_leg (69), _rc_next (10), _rc_draw (12), rc_own_factor (15), _rc_init (45), _rc_rows (48), _rail_start_init (12), _wsh_pay (13), _wsh_psi (7), _way_trip (13), note_event (6), _hd_end (10), _hd_begin (15), _head_init (18), _ins_drill_step (52), instr_bind (6), instr_state (36), instr_pattern (20), _ins_clock (13), _ins_step (80), _space_pay (8), _course_phi (12), _course_ahead_3d (12), _item_block (27), keep_sig (32), order_feat (14), _shot_supply (21), _st_frame (78), _ez_dmg (16), _ez_pick (23), _ez_look (124), _ez_frame (14), _way_worth (26), _pick23 (35), w24_feat (73), via_in (35), via_pack (11), _nr_choose (12), near_pack (17), _via_frame (37), _nr_frame (21), _am_frame (10), _on_way (21), set_ways (13), _lg_quiet (26), _watch (51), _knowledge (3), _mv_in (7), _hand6 (32), _blind_fut (10), _lab_respawn (24), _lab_round (113), add_ways (38), _hop_quiet (10), _rjc_pick (30), _rcl_update (7), _rc_ghost_read (36), _rc_ref_read (31), _ins_drill_end (15), instr_pick (27), instr_feat (14), _space_true (21), _m25b_vtube (7), _ks_belief (6), _via_rows (72), _nr_rows (59), _nr_look (56), _nr_init (71), _ez_init (81), _hand7 (19), _h6_last (6), _arena_spawn (23), nearest (17), _instr_feat (29), instr_in (47), _nr_value (38), _nr_fields (9), _h6_stages (4), _am_best (7).
  Module level: AMMO_PACKS (5), FOLLOW_PAY (5), HEAD_PAY_TRUTH (7), SPAWN_TRUTH (1), KNOWN_TRUTH (11), SP_Z (1), SPACE_TRUTH (9), OWN_PROJ_VIEW (5), FINGER_IN (1), INS_DRILL_WAIT (1), INS_WAY_TOL (1), INS_WAY (14), INS_CONTEST_TG (1), INS_GO_TG (1), INS_SPAWN_SECS (1), SPAWN_K (1), INS_WAKE_GAP (1), INS_WAKE_DROP (6), BEL24_BRAIN (11), DUEL_QL (24), LEGS_KEY_FIX (1), TRAIL_EAR_FIX (1), EVT_DELAY (1), RANGE_FIX (1), SPACE_IN (1), EMERGE_IN (11), RL_AIM (22), SPAWN_QL (7), HEAR_QL_RANGE (1), CLAW_ON_DEATH (1), STYLE_BAND (1), STYLE_DMG (1), SHOT_NEAR_S (1), RUN_TEACHER (4), RAIL_STREAK_PAY (8), RACE_ALL (1), RDRILL_ALL (1), SPAWN_START_BEL (1), JC_COLS (1), HOP_QUIET (7), HOP_PAY (20), TEACH_FREE (1), TEACH_BEST (3), ROUTE_COPY_HOPX (1), RJ_LOOK_FREE (6), RJ_CLEARED (1), VIA_STATS (1), WAY23 (1), EZ_WPN_MINOR (1), NEAR_FIX24 (1), VIA_WAY_FIX (1), ST_JUMP (1), ST_COLS (3), RULE_BLIND (7), RULE_WALK (7), NEAREST (5), PRO_WAYS (7), ITEM_DROP (5), PROJ_SEE (1), LEGS_STAND (1), KNOW_PAY (5), GROUND_SENSE (6), ARMOR_COST (8), SHOT_COST (11), PRO_ROUTES (4), style_draw (5), STACK_DIFF (1), SELF_DEBT (1), FG_KINDS (1), KEEP_FEAT (13), WAY_MEASURE (1), TELEFRAG (1), EN_KNOWN (1), THUMB_50MS (1), FAST_HANDS (1), fin_rate_str (5), INS_SPAM_W (1), INS_QUIET_VERBS (1), HEAD_EVERY (1), INS_SIG_WAKE (1), INS_SIG (1), ins_bind_act (11), SHOT_REF_FIRE (1), WATCH_X_COLS (2), LGQ_COLS (2), RCL_ITEMS (1), RC_COLS (8), RACE_OWN_R (1), RACE_LIM (1), RACE_FIX (1), RAIL_START_COLS (7), WSH_COLS (2), HC_BINS (1), HOP_CHAIN_CAP (1), HOP_CHAIN_STEP (1), HOP_CHAIN_TOL (1), HOP_CHAIN_MS (1), HOP_CHAIN (1), rc_steer (9), ROUTE_COPY_SYAW (1), ROUTE_COPY_STAGE (2), ROUTE_COPY_MARGIN (1), ROUTE_COPY_GAIN (1), ROUTE_COPY_HYST (1), ROUTE_COPY_LEAD (1), ROUTE_COPY_FAR (1), ROUTE_COPY_TOL (1), RJ_COPY_DEAD (1), RJ_COPY_BIG (1), RJ_COPY_FAR (1), RJ_COPY_LATE (1), RJ_COPY_PTOL (1), RJ_COPY_YAW (1), RJ_COPY_V (1), RJ_COPY_R (1), RJ_COPY_PITCH (1), ST_TELE (1), KNOW_FADE (1), WAY_UNTESTED (1), RACE_GHOSTS (1), HOP_QUIET_NEAR (1), HOP_QUIET_HEARD (1), RJ_COPY_VW (1), RJ_COPY_H (1), EZ_COLS (1), INS_MOVED (1), SMALL_W (1), EZ_W (1), KNOCK_NOW (9), KNOCK_QL (8), SM_ITEMS (4), PREFIRE (21), HUNT (11), TRICKS (4), MISSILE_POINT (19), GL_QL (5), PICK24 (1), WKEY_FREE (1), WALK_FIX (14), LEGS_IN_CHECK (1), LEGS_LOOK (17), LEGS_LABEL (21), DROPS (10), AIM3 (18), AIM2_FOCUS (1), AIM2_SPLIT (1).
- `prune_settings.py`: 175 values out of the settings file: DUEL_QL, TELEFRAG, AMMO_PACKS, ITEM_DROP, NEAREST, SPAWN_QL, EN_KNOWN, EVT_DELAY, HEAR_QL_RANGE, PROJ_SEE, TRAIL_EAR_FIX, RANGE_FIX, FAST_HANDS, HOP_CHAIN, HOP_CHAIN_CAP, HOP_CHAIN_MS, HOP_CHAIN_STEP, HOP_CHAIN_TOL, LEGS_KEY_FIX, THUMB_50MS, BEL24_BRAIN, EMERGE_IN, FINGER_IN, GROUND_SENSE, INS_SPAWN_SECS, INS_WAKE_DROP, INS_WAY, NEAR_FIX24, OWN_PROJ_VIEW, RL_AIM, SPACE_IN, VIA_WAY_FIX, WAY23, RACE_GHOSTS, SPAWN_START_BEL, ARMOR_COST, FOLLOW_PAY, HOP_PAY, HOP_QUIET, HOP_QUIET_HEARD, HOP_QUIET_NEAR, KNOW_PAY, RAIL_STREAK_PAY, SELF_DEBT, SHOT_COST, SMALL_W, STACK_DIFF, HEAD_PAY_TRUTH, KNOWN_TRUTH, PRO_ROUTES, ROUTE_COPY_FAR, ROUTE_COPY_GAIN, ROUTE_COPY_HOPX, ROUTE_COPY_HYST, ROUTE_COPY_LEAD, ROUTE_COPY_MARGIN, ROUTE_COPY_STAGE, ROUTE_COPY_SYAW, ROUTE_COPY_TOL, RULE_BLIND, RULE_WALK, RUN_TEACHER, SPACE_TRUTH, SPAWN_TRUTH, TEACH_BEST, TEACH_FREE, LEGS_STAND, PRO_WAYS, RJ_CLEARED, RJ_COPY_BIG, RJ_COPY_DEAD, RJ_COPY_FAR, RJ_COPY_H, RJ_COPY_LATE, RJ_COPY_PITCH, RJ_COPY_PTOL, RJ_COPY_R, RJ_COPY_V, RJ_COPY_VW, RJ_COPY_YAW, RJ_LOOK_FREE, STYLE_BAND, STYLE_DMG, RACE_ALL, RACE_FIX, RDRILL_ALL, WAY_MEASURE, WAY_UNTESTED, CROUCH_FIX, KNOCK_NOW, KNOCK_QL, LAVA, QL_MOVE, SHOT_MASK, SOLIDS, WALK_FIX, AUTO_SWITCH, DROPS, FIRE_QL, GL_QL, MISSILE_POINT, RL_QL, EN_STACK, GONE_BELIEF, HEAR_FIX, HEAR_QL, ITEM_BELIEF, LG_DEAF, PROJ_FIX, SENSE_MINOR, ZOOM_OFF, AIM2, AIM2_FLINCH, AIM2_FOCUS, AIM2_SPLIT, AIM3, VEL_FIX, ZOOM_PERCEPT, HAND6_ON, HAND_BAND, MOUSE_DENSE, AUTO_HOP, WALK_NO_JUMP, WALK_SILENT, WKEY_FREE, AHEAD_IN, BLIND_AHEAD, BRAIN_READ, COMBAT, DESC_OX, DODGE_IN, DODGE_SEEN, DRIFT_IN, FIGHT, FIGHT_TARGET, HEAD_EVENTS, HUNT, INSTR, INS_BIND, INS_NO_NONE, KEEP_SIG, KEEP_ZONE, MOVE25, MOVE25B, NEAR23, PICK23, PICK24, PREFIRE, SM_ITEMS, TARGETS, VIA24, W24_FEAT, WAYS, WEAPON_FREE, WEAPON_OWN, OVERTIME, RACE, RACE_B, WIN_LONG, WIN_PAY, WIN_STACK, HAND_TEACH, HAND_TEACH_GENERAL, LEGS, LEGS_IN, LEGS_KEYS_ADD, LEGS_LABEL, LEGS_LOOK, LEGS_TURN_ADD, RJ_COPY, TRICKS, EASY_LOG, LEGS_IN_CHECK, RACE_LOG, STUCK_LOG.

## Not cut, unsure (left as they are, to be decided by reading)

- **Functions kept that no reference replay ever called** (62, 1,571 lines; the reference: 20 recordings, 10 random-policy and 10
  of 3.0c's start network, 3,000 frames each). They are still called from code the folding could not decide: a test on an instance
  value (a round's kind, a seat's script, a share held on the game object) or on a name that stays a setting because the checks
  play it differently. Why each is never reached was not read, so none was cut. By part: the scripted players (`_script_actions` 89,
  `_runner_keys`, `_walk_keys`, `_lob`, `_trick_goals`, `_new_goal`, `_enter`, `_pro_hop`; RUNNER_P 0.30 and TRICKS on), rail drills
  (`_rdr_*`; RDRILL on, RDRILL_P 0), races (`_rc_leg`, `_rc_T`, `_rc_line`, `_rc_start`, `_rc_ghost`, `_rc_close`; RACE off),
  test-room courses (`_course_*`, `_gun_place`), item runs (`_run_pick`; ITEM_RUN_P 0), jump practice (`_jump_place` 115,
  `_rj_place`, `_rj_step`, `_jump_learn`; JUMPS on, JUMP_RUN_P 0), other round starts (`_gen_moment`, `_gen_bias_now`, `_gen_place`,
  `_late_start`, `_fight_start`, `_moment_set`, `_contest_start`, `_collect_to_fight`, `_rail_place`; their shares are 0 in 3.0c),
  and the server plugin's calls (`note_hit`, `aim2_clear`, `drift_clear`, `proj_clear`, `head_events`, `note_combat`, `note_frame`),
  which stay as its interface. A cut by reading each, or a targeted replay, is the next step.
- **Input groups not in 3.0c's list are still computed.** The game builds its full list (1,248 columns) and takes the 907 of list
  30c by name at the end (`duel_env_ffa30c.py`). Thirteen groups have no column in the list (249 columns): more enemies (24, the
  free-for-all's), movement goal (7), style (4), his legs (2), v036 prefire (39), v036 emergence (8), v038 drift (4), b17 order (10),
  b20b space (8), b20b targets (51), b21 instruction (48), b25m move (28), b25b move (16); 92 more columns are cut from groups that
  keep others. Cutting them changes the column layout, the list's source columns and the dead-input counts (`_obs_dead`): not done
  (see the report's "Not what was asked").
- **aim6 and aim7's remnants** (HAND6_ON is off, its branches are folded): the four settings HAND6, HAND6_FC, HAND6_STAGES, HAND7_AVG
  are still read, only to be range-checked (`_aim6_values`), and the hand's state `self.h6`, `self.h7` is still made and set to zero
  at every new life. Cutting them was tried after the split: play and pay stay identical, but the saved moments the pros' starts are
  restored from (`mom_bank`) hold every per-seat array, so their contents change and the full-state proof fails by construction.
  Left for a cut with a proof that compares a moment's arrays by name.
- **Constants assigned more than once at module level** (e.g. `BLIND_RL_DMG`, `INTENT_HOLD`, `PAD_DEG`) and instance values set by
  the build (the round shares, `self.kind_p`) were not folded: the tool folds only a name with one value for every line that reads it.

## Kept for the teacher only

3.0c's network reads these inputs, made from data the plan says this repository does not keep. They stay until the teacher is built
(stage 5) and leave with it (stage 10):

| Inputs (list 30c's group, columns) | Built from | Files (under data/game/repo/) |
|---|---|---|
| b2 holds (56 of 64): the pros' holding places, slot by slot | the pros' holding places | `sim/pro_holds/<map>.json` |
| intention: the eight holding places as targets (part of the 16) | the same | the same |
| v02 places (72 of 96): the pros' places of blind shots and their cells | the pros' places | `sim/pro_places/<map>.json`, `<map>_cells.json`, `<map>_rl/_gl/_pg.json` |
| jump ahead (5): the next jump on his way | the pros' jumps (kept on the owner's word for 3.0c) | `sim/pro_jump/<map>.npz`, `sim/pro_gaps/<map>.json`, `sim/jump_labels.json` |
| the movement network's inputs (`legs_prep()`, 66 per seat; read by 3.0c's legs branch) | the old movement network | `data/sim_runs/legs_30a.npz` (LEGS_NET, TEACHER) |

Also opened by the game for training-only parts (labels, round starts, the judge), not inputs: `sim/pro_spawn_openings/` (OPENINGS),
`sim/pro_seed.json` (PRO_WEAPON), `sim/pro_hand.json`, `sim/pro_moments/<map>.npz` (the pros' recorded moments the 25% pro starts begin
from: allowed by rule 13), `sim/order_maps/<map>.npz` (the map's walking times and sight lines: map facts, read by the fight options),
`sim/gen_places/`, `sim/zones/`, `sim/rdrill_spots.json`, `sim/stuck_starts.json`, `sim/rj_clear.json`, `docs/pro_rocket_jumps.json`,
`sim/win_chance.json`, `data/sim_runs/judge/judge_v060_wpn.npz` and `docs/runs/2.2/2.2b/items_22b.json` (the win judge, kept in
`game/` until the run that deletes it, as the plan says).

## Part B (after the split): the inputs nothing uses, and aim6 / aim7's remnants

On the owner's word ("We should only be doing the things we need to, anything that is never used can go").

**The inputs.** The game now builds list 30c's 907 inputs and nothing else (`game/input_layout.py`): observe() computes only the
blocks with a column in the list, cuts each block to its kept columns as it is assembled, and puts them in the list's order.
`duel_env_ffa30c.py`, the wrapper that took 907 of 1,248 by name at the end, is gone; `new_game` and the list's names (`INPUT_NAMES`,
`N_BRAIN`, `N_HANDS`, `OBS_DIM` = 907) are the game module's own.

Blocks no longer computed (no column in list 30c; 249 columns): the movement goal (7, computed inline in observe), more enemies
(`_ffa`, 24), the dense view (`_dense`, 0 wide), pre-fire places (`_pref`, 39), emergence (`_emerge`, 8), drift (`_drift`, 4), the
order (`_ord`, 10), space and targets (`_sp`, 59), the instruction (`_ins`, 48), the 2.5 movement groups (`_b25m` 28, `_b25b` 16).
With them went every definition that existed only to feed them: `_pf_load`, `_emg_fwd`, `_emerge_path`, `_sp_bel`, `_fin`,
`_fin_belief`, `_ins_bel`, `_tangent_250`, `_chain_3wps`, the constants DRIFT_JUMP, DRIFT_SCALE, P_GRAV and the drift's six settings
(DRIFT_DELAY, DRIFT_MIN, DRIFT_SIGMA, DRIFT_SMOOTH, DRIFT_TAU, DRIFT_WEBER): 28 definitions, 791 lines (`tests/replay/dead.py`, with
`--force` for the ones a tool's text or a note still named, each read first).

State that held only the cut columns, gone (each listed by the replay as "attributes the game no longer has"): `emg_links`,
`emg_ok`, `emg_pt`, `emg_tick` (emergence), `pf_lists` (pre-fire places), `_rf_known0` (the drift's jump test), `ffa_hist` (more
enemies), `_in_step` (the wrapper's flag). In the saved moments (`mom_bank`) the per-seat arrays `emg_ok`, `emg_pt` are gone and the
moments' inputs are list 30c's 907 instead of 1,248 (compared by name: `tests/replay/compare_moments.py`).

Kept because something besides a cut column reads it: the partly kept blocks are still computed whole and cut as they are assembled:
walls (5 of 16 kept: all 16 rays also feed the movement network's inputs), items (49 of 54), `_extra` (99 of 111), `_more` (40 of
56), `_intent` (47 of 51), `_v15` (66 of 68), `_v02` (115 of 143: it also makes the belief the rules and labels read), `_b2` (56 of
64), `_es` (1 of 6: its enemy-stack estimate feeds the rule labels and the judge), `_sm` (105 of 112). Their 92 unused columns are not
built into the inputs, but the work inside the blocks that makes only them is not yet cut (see the report's "Not what was asked").

**aim6 and aim7's remnants.** The four settings read only to be range-checked (HAND6, HAND6_FC, HAND6_STAGES, HAND7_AVG), the
constants HAND7_MAX, HAND6_STAGES_MAX, HAND6_ON, the per-seat names in SEAT_AIM, and the hand's state `h6`, `h7` (only made and
zeroed): gone. With the moments compared by name the proof can now show it (the `h6`, `h7` arrays leave the saved moments).

Settings: 354 -> 344.

## Part 1 (after part B): the unread columns' work, and the functions no replay reaches

On the owner's word ("We should only be doing the things we need to, anything that is never used can go").

### 1a. The partly kept blocks make only list 30c's columns (commit `dd9e0b7`)

Each of the ten blocks that part B still computed whole and cut at assembly now computes only the columns list 30c holds; the
92 others are not made at all. By block (what is no longer made, and why it was never needed):

| Block | Not made | Kept because something else reads it |
|---|---|---|
| walls (16 -> 5) | the field-of-view mask of the 11 rays outside his view (67.5 to 292.5 deg) | all 16 rays are still traced: his legs' inputs (`_legs_pre`, `self.walls`) and the 2.4h sight block read every one |
| items (54 -> 49) | "the map has one" of the mega, red armor, rocket, lightning and grenade launchers (always 1 on the ten maps): `SLOT_EXISTS` | the other four slots' "exists" (some maps lack the railgun, shotgun, plasma, heavy machine gun) |
| extra (111 -> 99) | the four more items' "exists"; the rays above him up-left, up-behind, up-right (no longer traced: `up_dirs` 5 -> 2); the long level rays at 90 to 270 deg (no longer traced: `long_dirs` 8 -> 3) | the clock, sounds, place, view rays, enemy, hits, teleporters unchanged |
| more (56 -> 40) | the "deadly drop" columns (a test map's void: the duel maps have none, the branch that made them read `hurt_zones`, always empty) | the lava and slime columns (the same traces) |
| intent (51 -> 47) | the playing style's one-hot | `self.style` still picks his preferred weapon (`STYLE_W`) |
| v15 (68 -> 66) | his legs' switch and "his legs carried him" | `self.legs`, `self.legs_on` feed the legs' pay, labels and counters |
| v02 (143 -> 115) | the height above the believed enemy; the believed place's three ways (and `v02_big`, which fed only them: gone); each place's distance from the believed enemy, its "nearest to the believed enemy" flag and its "slot holds a place" (always 1) | the belief itself (`v02_bel`, `v02_bel_ok`, `v02_bt_now`: the rules, labels and the legs read it), `v02_ways` (the b2 holds' ways read it) |
| b2 (64 -> 56) | each hold's "slot holds a place" (always 1) | |
| es (6 -> 1) | the believed health, armor, both, spread and "weak" | `_es_update` and its state: the rule labels and the judge read them. The delay line `evd_hist["es"]` now holds the one kept column (the pickups' clock) |
| sm (112 -> 105) | the first seven slots' "holds a place" (always 1 on the ten maps) | the last slot's (a map with fewer than eight places leaves it 0) |

State narrowed on purpose (not gone): `up_dirs`, `long_dirs`, `_ud_ang`, `_ld_ang` (the rays' tables and their cached angles), and
`evd_hist` (its "es" line). The replay cannot match them against the reference's hash; `tests/replay/narrowed.py` names each with the
function that takes the game before to what the game after must hold, and `play.py --watch` (with `--project` on the game before,
`data/carry/partB_tree`) and `compare_watch.py` prove it frame by frame. Gone: `v02_big`. `dead.py` then took out 18 definitions
nothing read: the full list's width sums (`OBS_BASE`, `OBS_DIM` of game_base3, `N_GOAL`, `N_V14`, `N_LEGS`, `N_PAD`, `N_EAR`, `N_MORE`,
`N_DENSE`, `N_25M`, `N_25B`, `N_FFA`), `ES_WEAK`, and helpers no code calls (`movement_env.N_HAND`, `N_MOUSE`, `pvs.Vis.leaves_np`,
`Vis.sent`, `qsim.has_locate`, `World.contents`, `win_judge.items_default`); `_obs_dead` (began with `return False`) and its test in
`_b24h` (decided by SIGHT24_G 1.0 and RAIM_BELIEF 1.0) were folded. No setting and no data file fed only the cut columns.

### 1b. The functions no replay reaches (commits `33866f9` to `8be2d3d`, and the stats counters after them)

A coverage replay of all 20 recordings on `dd9e0b7` found 80 functions (1,937 lines) whose body never ran (the earlier count, 62,
was on the game before part B). Each was read. Cut where the reason it is unreachable is a share or setting that is zero or off in
3.0c and not on the list above; 32 functions (751 lines) and what only they used:

- The test map's courses: `self.lab` is loaded only from a map's `rooms.json`, which no duel map has (new_game asserts it None):
  `_course_start`, `_course_close`, `_course_back`, `_course_step`, `_gun_arm`, `_gun_place`; with them `fixed_kind` (only the first
  repository's test suite set it), the round kinds SOLO and COURSE (never assigned), the items room, run-and-gun, the arena values,
  `hurt_zones` (always empty), `lab_force`.
- `_collect_to_fight`: COLLECT_FIGHT_P 0 (the checks leave it at the code's 0; the trainer sets `collect_fight_p` only to 0). The one
  random draw made before its zero test (`rng.random() < collect_fight_p` in `_item_run_start`) is kept, as a bare draw.
- `_rail_place`: RAIL_START_P 0.
- The rail drill (`_rdr_*`, ten functions, four of which ran doing nothing): RDRILL_P 0, not on the list, left at 0 by the checks;
  `_rdr_draw` returned 0 before any of its draws. RDRILL itself is on the list but decided nothing else. **The first repository's
  trainer reads `env.rdr_m`, `env.rdr_on` when RDRILL is set (all zeros in 3.0c): a carried trainer must drop that read.**
- The races (`_rc_ghost`, `_rc_start`, `_rc_leg`, `_rc_T`, `_rc_close`): RACE folded off at stage 3 left `rck_ = 0; if rck_:`; ROUTE_COPY
  is ''.
- `drift_clear` (DRIFT_IN off, `drift_ang` never made), `_ez_game` (its caller sat under NEAR23 with a literal None), `_wb_pnext` (WIN_STACK
  off; called only after a `return`), `_late_start` (LATE_P 0), `_gen_bias_now`, `_gen_place`, `_gen_moment`, `_gen_init` (GEN_START_SHARE 0),
  `_fight_start` (FIGHT_START_P 0), `note_combat`, `note_frame`, `_hd_class`, `_hd_live`, `_hd_game`, `_hd_result` (HEAD_EVENTS off; the
  plugin calls them only with it on), `turn_sum` (LEGS_TURN_ADD off).

No cut removes a draw from the game's random streams (three streams went with their parts without ever drawing: `rdr_rng`, `rc_rng`,
and `rng_mom`'s generated-start draws); sums that lost a term lost only an exact 0.0, the order of additions kept.

Settings: 344 -> 306 (ARENA_FULL_P, ARENA_LEN, ARENA_ROOMS, ARENA_SETS, ARENA_STACK, LAB_GUN_P, LAB_ITEMS_P, RACE_A, RACE_GAMMA,
RACE_LEGS, RACE_OWN, RACE_P, RACE_REF, RACE_REPS, RACE_LOG_DIR, RACE_LOG_SAMPLE, RDRILL, RDRILL_P, RDRILL_SPOTS, ROUTE_COPY, ROUTE_COPY_P,
COLLECT_FIGHT_P, FIGHT_START_P, GEN_FAR, GEN_NEAR_S, GEN_START_SHARE, GEN_BIAS, LATE_P, MID_START_P, MOMENT_WEIGHTED, PEOPLE_START_SHARE,
PEOPLE_MOMENTS_DIR, RAIL_START_AMMO, RAIL_START_LEN, RAIL_START_P, RAIL_START_YAW, SPAWN_START_LEN, SPAWN_START_P). RDRILL, RAIL_START_LEN
and RAIL_START_YAW were on the list; they left because nothing reads them any more. MOMENT_P is now PRO_START_P. Data files no longer
opened: `sim/rdrill_spots.json`, `sim/gen_places/<map>.npz` (and `sim/gen_bias.json`, `data/people_moments/`, `maps/<map>/rooms.json`,
which never existed). `tests/replay/api_keep.txt`: 53 names only cut parts used, out.

The cut parts' counters in `stats` (arena, gun, lab_items, cf_rounds, cf_stack_kills, cf_plain_kills, turn_add, course, people_start,
gen_start, rdrill, rdr_band, rdr_shot, rdr_pt: never written, all zero) are gone too; `stats` is narrowed on purpose (narrowed.py).

**Stay** (48), each with its reason: the checks' scripted opponents (`_script_actions`, `_runner_keys`, `_walk_keys`, `_lob`, `_trick_goals`,
`_enter`; duel_eval sets script 3 and personas); `_new_goal` (MOVE rounds, by `kind_p`); item, jump and rocket-jump runs (`_run_pick`,
`_jump_place`, `_jump_learn`, `_rj_step`, `_rj_place`, `rocket_jumps.stack`: the instance values `item_run_p`, `jump_run_p`, `rj_run_p`);
`_pro_hop` (PRO_JUMP, on the list); `_contest_start`, `_spawn_at`, `_cb_value` (CONTEST_P, CONTEST, CONTEST_W on the list; unreachable in
both training, where no normal round is drawn since GAME_P + PRO_START_P = 1, and the checks, which leave CONTEST_P at 0, but both
causes are on-list settings); `_rc_line` (RAIL_CHAIN, RAIL_LINE_PAY on the list); `_teach_drop` (STACK_TEACH on the list); the callers'
interface: `fg_state`, `keep_feat` (the trainer), `head_events` (the checks; returns the zeros it always gave), `note_hit`, `aim2_clear`,
`proj_clear`, `surprise_frames`, the `level` setter (the server plugin), `_moment_set` (the trainer's frozen-moment branch,
`sim/branch.py`). With no setting behind them and no caller in the game, kept only because the rule above does not cover them:
`movement_env`'s own simulator (`arrive_points`, `MoveEnv.__init__`, `_reset`, `place`, `_c2_clear`, `_way`, `_look_draw`, `_c2_pay`,
`_c2_ep`, `limit_keys`, `mouse_turn`, `step`: the game makes a `MoveEnv` only through `__new__`, for the old movement network's inputs),
`input_list`'s command-line tools (`build`, `extend`, `show`), `win_judge`'s fitting tools (`init`, `save`), `rocket_jumps.linked_all`,
`qsim.World.items`, `World.set`.

**Not cut although nothing in the game reads it:** the moment bank (`mom_bank`, `_moment_keep`, the saving in `_moment_take`'s
callers, `g_snap`): it fed only the mid-game and spawn starts, both cut. Its counters (`stats["moments"]`) share a table with the whole
games' results, so cutting it needs that table split; not done.

## The moment bank (after part 1: commit `0e7b045`)

The paragraph above is superseded: the bank is cut. Read before cutting: nothing kept reads `mom_bank`. The 25% pro starts read the
pros' moments (`sim/pro_moments/<map>.npz`, `pro_mo`), not the bank; the trainer's frozen-moment branch (`sim/branch.py`) calls
`_moment_take` / `_moment_set` itself and never the bank. Cut: `mom_bank`, `mom_n`, `g_snap`, `_moment_keep`, the saving of the
spawn and mid-game moments (in `_moment_step`, now `_pro_start_step`: the pro starts' frame counters only), `SPAWN_BANK`,
`MID_BANK`, `MOMENT_COLS`, and `stats["moments"]` whole: none of its 15 columns counts anything of the whole games (columns 0 to 4
and 11 to 14 were never written; 5 and 6 counted frames of game kinds 3 and 4 outside pro starts, always 0; 7 to 10 counted the
bank's saving). The whole games' results are `stats["games"]`, untouched. Kept as a bare draw: the draw of a whole game's two
mid-game moment frames from `rng_mom` (`_moment_game`), because the pro starts draw from the same stream. The first repository's
trainer reads `agg["moments"]` only under `if "moments" in agg` (nothing to change there).

## The inputs declared by name (after part 1: commits `56dcbfb`, `7017dc7`)

Gone with the named groups: `game/input_layout.py` (the blocks' widths, the cut to list 30c's columns, the assembly into its
order), `game/input_list.py` (the first repository's list loader and its build tools; nothing else used it), the data row
`sim/input_list_30c.json` in `game/DATA_FILES.tsv` (the game no longer opens it: the teacher's statement holds the 907 names),
the widths no code reads (`N_EXTRA`, `N_FIGHT`, `N_MEM`, `N_INTENT`, `N_V9`, `N_V02`, `V02_GAME`, `V02_POS`, `V02_BEL`, `N_V15`,
`N_EN`, `N_B2`, `N_24H`, `N_VIEW`, `N_UP`, `N_LONG`), and the old blocks taken apart into their groups (`_extra`, `_more`,
`_fight`, `_pad_ear`, `_mem`, `_v9`, `_intent`, `_v14`, `_v15`, `_v02`, `_b24h`, and the enemy and self inputs computed inline in
observe). The dead lines inside them went too (a value computed and then overwritten: the enemy's crouch read from the truth
before the sensed one, the hand's old pad and ear stack after a `return`, the old projectile loop over an empty tuple).
