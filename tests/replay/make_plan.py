"""the split's plan for a game module (stage 4): the methods by part, from their names; the base files by line
    python make_plan.py <module.py> <out.json>"""
import ast, json, re, sys
src = open(sys.argv[1], encoding="utf-8").read()
t = ast.parse(src)
cls = t.body[-1]
ms = [m for m in cls.body if isinstance(m, ast.FunctionDef)]
RULES = [   # (part file, doc, regex on the method's name) - the first that matches
    ("game_setup", "the game's set-up (its build) and a seat's new life", r"^(__init__|_fresh|_acq_need|_spawn|_spawn_at|_counted|_clock_seats|_seats|_match_of|_mates|_slot|_others_arr|level)$"),
    ("game_step", "one frame of the game (step)", r"^step$"),
    ("game_keys", "his keys: the fingers' limits, what a locked finger allows", r"^(limit_keys|_fingers|_key_sets)$"),
    ("game_hand", "his hand and eyes: the mouse, the pad, the sight error, the flinch, the perceived speed and range", r"^(pad_turn|_hand_band|_evd|_sa|_aim2_|aim2_clear|_vel_percept|_range_percept|_drift|drift_clear|_aim_at|_eye|fov|_hand_step)"),
    ("game_senses", "what he hears and sees of the enemy, his beliefs of the enemy", r"^(hear|_hf_|_lgd_|_evt_reach|_hear|_wait_on|_death_seen|_sees|_los|_seg_box|_sm_|_sm$|_belief_update|_es|note_|_mem$|_proj|proj_clear|_v02_|_brain|brain_|set_brain_g|_bel_|_stack_src|_blind_src|_dodge|_note_close)"),
    ("game_weapons", "fire, hits, splash, missiles, knockback, dropped weapons", r"^(_hit|_kick|_knock_now|_book|_fly_point|_box_entry|_fire_launch|_snap_towards|_near_miss|_explode|_damage|_drop_weapon|_drops|_rail$|_blind_rockets)"),
    ("game_pay", "the pay and its books: the contest, the rail chain, the win judge, the pay terms", r"^(_cb_|_rc_line|_rc_pick|_free_see|_rw_frame|_pt|_ps$|_wb_|_wsh_|_win_p|item_race|_preaim|_high|_big_seq)"),
    ("game_rounds", "the rounds: whole games, overtime, the pros' starts and the other starts", r"^(_game_|_late_start|_ot_|_moment|_pro_|_gen_|_fight_start)"),
    ("game_drills", "the other rounds: rail drills, races, item runs, contests, courses", r"^(_rail_place|_rdr_|_rc_|_item_run_start|_run_|_contest_start|_collect_to_fight|_course_|_gun_)"),
    ("game_jumps", "jump and rocket-jump practice", r"^(_jump_|_rj_|rj_teach_label)"),
    ("game_scripted", "the scripted players", r"^(_script_actions|_runner_keys|_walk_keys|_lob|_trick_|_new_goal|_enter|_pro_hop)"),
    ("game_targets", "his target (the item picker's reading), the rules and teachers that label it, the fight options", r"^(_trip_goal|_alt|_goal_state|_intent|_v9|_rule_contested|intent_rule|_cmb_|_fg_|fg_state|fight_feat|_fight_feat|_order_feat|keep_feat|intend|_open_|_weapon_teach|_teach_|_teacher_hand|_move_teach|_move_ways|_run_teach|_hd_|head_events|_routes|_cell|_hold_at)"),
    ("game_legs", "the old movement network ('his legs'): its inputs and labels", r"^(_legs|legs_prep|_move_labels)"),
    ("game_inputs", "the inputs: observe() and the groups it is built from", r"^(observe|_more|_dense|_pad_ear|_ffa|_b\d|_chain_3wps|_tangent_250|_ahi|_fgo|_sp|_yt|_fin|_ins|_obs_dead|_ord|_extra|_item_blocks|_fight$|_hear$|_ez_game)"),
    ("game_inputs_belief", "the inputs made from his belief of the enemy: places, rocket aim, pre-fire, emergence, the rule-made groups", r"^(_v1\d|_v02$|_raim|_pf_load|_pref|_emg_fwd|_emerge)"),
    ("game_truth", "the truth labels the trainer learns from (aux) and the counters", r"^(aux|_trk_|_race_cols|_fight_step|_ctl_step|_aware_log)"),
]
parts = {}
for m in ms:
    for f, doc, rx in RULES:
        if re.search(rx, m.name):
            parts.setdefault(f, dict(doc=doc, methods=[]))["methods"].append(m.name)
            break
sizes = {f: sum(m.end_lineno - m.lineno + 1 for m in ms if m.name in p["methods"]) for f, p in parts.items()}
rest = [m.name for m in ms if not any(m.name in p["methods"] for p in parts.values())]
print("rest:", rest)
for f, s in sizes.items():
    print(f, s)
# the base: cut the module's head at top-level statement boundaries every ~1,300 lines
head_end = cls.lineno - 1
bounds = [n.lineno - 1 for n in t.body if n.lineno - 1 < head_end]
base, start, k = [], 0, 1
while start < head_end:
    want = start + 1300
    if want >= head_end:
        base.append(["game_base{}".format(k), head_end])
        break
    cut = max(b for b in bounds if b <= want and b > start)
    base.append(["game_base{}".format(k), cut])
    start, k = cut, k + 1
json.dump(dict(module="duel_env_ffa", base=base, parts=parts, rest="game_misc"), open(sys.argv[2], "w"), indent=1)
print(base)
