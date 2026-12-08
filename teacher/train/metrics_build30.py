"""Telemetry record builders for metrics.jsonl (game/map/head2/aux/legs/d30 blocks)."""
import numpy as np
import torch

from teacher import ahead as ahead_
from teacher import head2 as head2_
from teacher import track as track_
from teacher import track_z as trz_
from teacher.train import aux_fight30 as AF_
from teacher.train import aux_labels30 as AL_
from teacher.train import aux_track30 as AT_
from teacher.train import ctx30
from teacher.train.setup_net30 import group_lr


def build_base_rec(ctx, u, t_end):
    """Build top-level scalar, simulator, per-map, weapon, and overlap telemetry fields."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    agg, agg_map, T, DT_MIN, NP, G = u.agg, u.agg_map, ctx.T, ctx30.DT_MIN, ctx.NP, ctx.G
    sim_min = T * DT_MIN * ctx.n_groups
    LG_ = np.atleast_1d(agg.get("legs", np.zeros(8)))
    LR_ = np.atleast_1d(agg.get("legs_reads", np.zeros(2)))
    EN_ = np.atleast_1d(agg.get("en_frames", np.zeros(3)))
    HF_ = np.atleast_1d(agg.get("hold_frames", np.zeros(6)))
    WEAPONS, PERSONAS, E_ = ctx.WEAPONS, ctx.PERSONAS, ctx.E_
    rec = dict(
        update=u.update, steps=ctx.total, minutes=round(u.mins, 2), sps=int(ctx.total / (t_end - ctx.t_start)),
        lp_check=u.LP0[0], dials_played=dict(tmg=u.TMG_R, dtf=u.DTF_R),
        fire_in_view=round(float(agg.get("fire_vis", 0) / max(1, agg.get("vis_frames_h", 0))), 3),
        shot_cost_per_player_min=round(float(agg.get("shot_cost", 0.0) / max(1e-9, NP * T * DT_MIN)), 3),
        shot_price=round(float(agg.get("shot_fac", 0.0) / max(1, agg.get("shot_n", 0))), 2),
        armor_soaked_per_player_min=round(float(agg.get("soak", 0.0) / max(1e-9, NP * T * DT_MIN)), 1),
        contest=dict(rounds=int(agg.get("contest_rounds", 0)),
                     taken=round(float(agg.get("contest_taken", 0) / max(1, agg.get("contest_rounds", 0))), 2)),
        kl=round(u.kl_sum / max(1, u.kl_n), 5), clip_frac=round(u.cf_sum / max(1, u.kl_n), 4), lr=u.lr_now, lam=ctx.lam,
        know=round(float(agg.get("know", 0.0) / max(1, agg.get("know_frames", 0))), 3),
        drops=dict(per_player_min=round(float(agg.get("drops", 0) / max(1e-9, NP * T * DT_MIN)), 3),
                   taken=round(float(agg.get("pick_drop", 0) / max(1, agg.get("drops", 0))), 3),
                   new=round(float(agg.get("pick_drop_new", 0) / max(1, agg.get("pick_drop", 0))), 3)),
        pace=dict(pay_per_player_min=round(float(agg.get("pace_pay", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),
                  trip_speed=int(agg.get("trip_speed", 0.0) / max(1, agg.get("trip_frames", 0))),
                  over_320=round(float(agg.get("pace_frames", 0) / max(1, agg.get("trip_frames", 0))), 3),
                  nav_speed=round(float(agg.get("nav_speed", 0.0) / max(1, agg.get("nav_frames", 0))), 1),
                  rehop_share=round(float(agg.get("nav_rehop", 0.0) / max(1, agg.get("nav_land", 0))), 4)),
        v14=dict(
            in_hand={w_: round(float(np.atleast_1d(agg.get("hand_w", np.zeros(len(WEAPONS))))[i_]
                                     / max(1.0, float(np.sum(agg.get("hand_w", 0.0))))), 3) for i_, w_ in enumerate(WEAPONS)},
            blind_fire={w_: round(float(np.atleast_1d(agg.get("blind_w", np.zeros(len(WEAPONS))))[i_]
                                        / max(1.0, float(np.atleast_1d(agg.get("hand_w", np.zeros(len(WEAPONS))))[i_]))), 3) for i_, w_ in enumerate(WEAPONS)},
            blind_rockets=dict(
                per_player_min=round(float(agg.get("blind_rl", 0) / max(1e-9, NP * T * DT_MIN)), 3),
                how={k_: round(float(np.atleast_1d(agg.get("blind_rl_how", np.zeros(5)))[i_] / max(1, agg.get("blind_rl", 0))), 3)
                     for i_, k_ in enumerate(("wasted", "jump", "near", "way", "place", "ahead"))
                     if i_ < len(np.atleast_1d(agg.get("blind_rl_how", np.zeros(5))))},
            ),
            prefire_frames=int(agg.get("prefire_frames", 0)),
            blind_charged_frames=int(agg.get("blind_bill", 0)),
            speed_pay_per_player_min=round(float(agg.get("speed_pay", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),
            speed_pay_run_per_player_min=round(float(agg.get("speed_pay_run", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),
            teacher_frames=round(float(agg.get("move_teach_frames", 0) / max(1, NP * T)), 4),
            height=dict(
                in_view={k_: round(float(np.atleast_1d(agg.get("high", np.zeros(3)))[i_] / max(1.0, float(np.sum(agg.get("high", 0.0))))), 3)
                         for i_, k_ in enumerate(("lower", "level", "higher"))},
                damage_from={k_: round(float(np.atleast_1d(agg.get("high_dmg", np.zeros(3)))[i_] / max(1.0, float(np.sum(agg.get("high_dmg", 0.0))))), 3)
                             for i_, k_ in enumerate(("lower", "level", "higher"))},
                pay_per_player_min=round(float(agg.get("high_pay", 0.0)) / max(1e-9, NP * T * DT_MIN), 4),
            ),
        ),
        v15=dict(
            jump_run_frames=round(float(agg.get("jump_frames", 0) / max(1, NP * T)), 4),
            rj_run_frames=round(float(agg.get("rj_frames", 0) / max(1, NP * T)), 4),
            rj_tries=int(np.sum(agg.get("rj_tries", 0))),
            rj_over=round(float(np.sum(agg.get("rj_over", 0)) / max(1.0, float(np.sum(agg.get("rj_tries", 0))))), 3),
            rj_shots=round(float(agg.get("rj_shots", 0)) / max(1.0, float(np.sum(agg.get("rj_tries", 0)))), 2),
            rjs={m_: [[int(t_), round(float(o_ / max(1.0, t_)), 2)] for t_, o_ in
                      zip(np.atleast_1d(v_.get("rj_tries", np.zeros(1))), np.atleast_1d(v_.get("rj_over", np.zeros(1))))][:int(np.max(np.nonzero(np.atleast_1d(v_.get("rj_tries", np.zeros(1))))[0], initial=-1)) + 1]
                 for m_, v_ in agg_map.items() if float(np.sum(v_.get("rj_tries", 0))) > 0},
            jump_tries=int(np.sum(agg.get("jump_tries", 0))),
            jump_over=round(float(np.sum(agg.get("jump_over", 0)) / max(1.0, float(np.sum(agg.get("jump_tries", 0))))), 3),
            jump_short=round(float(np.sum(agg.get("jump_short", 0)) / max(1.0, float(np.sum(agg.get("jump_tries", 0))))), 3),
            jump_far=AL_.jump_far_rec(agg, agg_map),
            jumps={m_: [[int(t_), round(float(o_ / max(1.0, t_)), 2)] for t_, o_ in
                        zip(np.atleast_1d(v_.get("jump_tries", np.zeros(1))), np.atleast_1d(v_.get("jump_over", np.zeros(1))))][:int(np.max(np.nonzero(np.atleast_1d(v_.get("jump_tries", np.zeros(1))))[0], initial=-1)) + 1]
                   for m_, v_ in agg_map.items() if float(np.sum(v_.get("jump_tries", 0))) > 0},
            runs_by_map={m_: dict(items_per_min=round(float(v_.get("move_arrive", 0) / max(1, v_.get("move_frames", 0)) * 2400), 2),
                                  speed=int(round(float(v_.get("move_speed", 0)) / max(1, v_.get("move_frames", 0)))),
                                  fast_air=round(float(v_.get("move_fast", 0) / max(1, v_.get("move_frames", 0))), 3),
                                  lava_per_min=round(float(v_.get("hurt_dmg", 0.0) / max(1, v_.get("players", 0)) * 2400), 1),
                                  move_only=m_ in ctx.move_maps)
                         for m_, v_ in agg_map.items() if v_.get("move_frames", 0) > 0},
            start_gun_per_player_min=round(float(agg.get("start_gun", 0) / max(1e-9, NP * T * DT_MIN)), 3),
            start_gun_by={w_: int(np.atleast_1d(agg.get("start_gun_w", np.zeros(len(WEAPONS))))[i_])
                          for i_, w_ in enumerate(WEAPONS) if np.atleast_1d(agg.get("start_gun_w", np.zeros(len(WEAPONS))))[i_] > 0},
            in_hand_games={w_: round(float(np.atleast_1d(agg.get("hand_g", np.zeros(len(WEAPONS))))[i_]
                                           / max(1.0, float(np.sum(agg.get("hand_g", 0.0))))), 4) for i_, w_ in enumerate(WEAPONS)},
        ),
        legs=dict(
            share=round(float(LG_[0] / max(1.0, LG_[3])), 4), in_games=round(float(LG_[4] / max(1.0, LG_[5])), 4),
            enemy_in_view=round(float(LG_[1] / max(1.0, LG_[0])), 4), no_way=round(float(LG_[2] / max(1.0, LG_[3])), 4),
            asked=round(float(LR_[1] / max(1.0, LR_[0])), 4),
            speed=[int(LG_[6] / max(1.0, LG_[0])), int(LG_[7] / max(1.0, LG_[3] - LG_[0]))],
            by_map={m_: round(float(np.atleast_1d(v_["legs"])[4] / max(1.0, float(np.atleast_1d(v_["legs"])[5]))), 3)
                    for m_, v_ in agg_map.items() if "legs" in v_ and float(np.atleast_1d(v_["legs"])[5]) > 0},
            auto_switch_per_player_min=round(float(agg.get("auto_switch", 0)) / max(1e-9, NP * T * DT_MIN), 3),
        ),
        fight=dict(share=round(float(EN_[0] / max(1.0, LG_[3])), 4),
                   on_legs=round(float(EN_[1] / max(1.0, EN_[0])), 3),
                   in_view=round(float(EN_[2] / max(1.0, EN_[0])), 3)),
        targets=dict(
            share=round(float(HF_[0] / max(1.0, LG_[3])), 4), on_legs=round(float(HF_[1] / max(1.0, HF_[0])), 3),
            at_it=round(float(HF_[2] / max(1.0, HF_[0])), 3), in_view=round(float(HF_[3] / max(1.0, HF_[0])), 3),
            reached_per_player_min=round(float(HF_[4] / max(1e-9, NP * T * DT_MIN)), 3),
            speed_on_the_way=int(HF_[5] / max(1.0, HF_[0] - HF_[2])),
        ),
        closing=[int(v_ / max(1.0, c_)) for v_, c_ in zip(np.atleast_1d(agg.get("close_v", np.zeros(3))), np.atleast_1d(agg.get("close_n", np.zeros(3))))],
        kl_heads=[round(float(x), 5) for x in u.klh / max(1, u.kl_n)] if u.old_h is not None else None,
        by_map={m_: dict(
            bare=round(float(v_.get("stack_bare", 0) / max(1, v_.get("stack_frames", 0))), 3),
            big_weapons=round(float(v_.get("stack_big", 0) / max(1, v_.get("stack_frames", 0))), 2),
            over=round(float(v_.get("stack_over", 0) / max(1, v_.get("stack_frames", 0))), 3),
            first_weapon_s=round(float(v_["first_wp"][0] / max(1.0, v_["first_wp"][1])), 1) if "first_wp" in v_ else None,
            weapons_per_player_min=round(float(v_.get("pick_wp", 0) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
            mega_red_per_player_min=round(float((v_.get("pick_mega", 0) + v_.get("pick_ra", 0)) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
            frags_per_player_min=round(float(v_.get("frags", 0) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
            in_view=round(float(v_.get("visible", 0) / max(1, v_.get("players", 0))), 3),
            fire=round(float(v_.get("fire_frames", 0) / max(1, v_.get("play_frames", 0))), 3),
        ) for m_, v_ in agg_map.items()},
        frags_per_match_min=round(agg["frags"] / sim_min, 3),
        suicides_per_match_min=round(agg["suicides"] / sim_min, 3),
        hit_rate={w: round(float(agg[w + "_hits"] / max(1, agg[w + "_shots"])), 3) for w in WEAPONS},
        frag_share={w: round(float(agg[w + "_frags"] / max(1, sum(agg[x + "_frags"] for x in WEAPONS))), 2) for w in WEAPONS},
        pick_by={k_: [round(float(np.atleast_1d(agg["pick_by"])[i_] / (G * sim_min)), 3),
                      round(float(np.atleast_1d(agg["pick_by"])[8 + i_] / max(1.0, np.atleast_1d(agg["pick_by"])[i_])), 1)]
                 for i_, k_ in enumerate(("H5", "H25", "H50", "MH", "A5", "A25", "A50", "A100"))} if "pick_by" in agg else {},
        item_pt={k_: round(float(np.atleast_1d(agg["item_pt"])[i_] / (G * sim_min)), 2) for i_, k_ in enumerate(("to_100", "over_100", "decayed"))}
        if "item_pt" in agg and float(np.sum(agg["item_pt"])) > 0 else {},
        sm_pass={k_: [round(float(np.atleast_1d(agg["sm_pass"])[i_] / (G * sim_min)), 2),
                      round(float(np.atleast_1d(agg["sm_pass"])[5 + i_] / max(1.0, np.atleast_1d(agg["sm_pass"])[i_])), 3)]
                 for i_, k_ in enumerate(("bubbles", "H25", "H50", "shards", "green"))}
        if "sm_pass" in agg and float(np.sum(agg["sm_pass"])) > 0 else {},
        pickups_per_player_min={k[5:]: round(float(agg[k] / (G * sim_min)), 2)
                                for k in ("pick_hp", "pick_ar", "pick_mega", "pick_ra", "pick_wp", "pick_wpnew", "pick_am") if k in agg},
        acc_visible={w: round(float(agg[w + "_hits"] / max(1, agg[w + "_shots_vis"])), 3) for w in ("rl", "rg", "lg")},
        aim_err_visible=round(float(agg["aim_err"] / max(1, agg["aim_frames"])), 2),
        on_target_visible=round(float(agg["on_target"] / max(1, agg["aim_frames"])), 3),
        switches_per_min=round(float(agg["switches"] / max(1, agg["play_frames"]) * 2400), 1),
        fire=round(float(agg["fire_frames"] / max(1, agg["play_frames"])), 3),
        blind_fire=round(float(agg["blind_frames"] / max(1, agg["play_frames"])), 3),
        weapon_by_dist={b: {w: round(float(agg["w_dist"][j, i] / max(1.0, agg["w_dist"][j].sum())), 2)
                            for i, w in enumerate(WEAPONS) if agg["w_dist"][j, i] / max(1.0, agg["w_dist"][j].sum()) >= 0.05}
                        for j, b in enumerate(("close", "mid", "far"))},
        move=dict(arrive_per_min=round(float(agg["move_arrive"] / max(1, agg["move_frames"]) * 2400), 2),
                  speed=int(round(agg["move_speed"] / max(1, agg["move_frames"]))),
                  fast_air=round(float(agg["move_fast"] / max(1, agg["move_frames"])), 3)),
        vs_bot=dict(frags_per_min=round(float(agg["frags_vs_bot"] / max(1, agg["bot_frames"]) * 2400), 2),
                    deaths_per_min=round(float(agg["bot_frags"] / max(1, agg["bot_frames"]) * 2400), 2)),
        vs_persona={n_: [round(float(agg["vs_persona"][0, j] / max(1.0, agg["vs_persona"][2, j]) * 2400), 2),
                         round(float(agg["vs_persona"][1, j] / max(1.0, agg["vs_persona"][2, j]) * 2400), 2)]
                    for j, n_ in enumerate(PERSONAS)},
        yard=dict(
            mega_per_player_min=round(float(agg.get("big_taken", np.zeros(2))[0] / (G * sim_min)), 3),
            red_armor_per_player_min=round(float(agg.get("big_taken", np.zeros(2))[1] / (G * sim_min)), 3),
            mega_lay_s=round(float(agg.get("big_wait", np.zeros(2))[0] / max(1.0, agg.get("big_taken", np.zeros(2))[0])), 1),
            red_armor_lay_s=round(float(agg.get("big_wait", np.zeros(2))[1] / max(1.0, agg.get("big_taken", np.zeros(2))[1])), 1),
            first_weapon_s=round(float(agg.get("first_wp", np.zeros(2))[0] / max(1.0, agg.get("first_wp", np.zeros(2))[1])), 1),
            lives_with_a_weapon_per_min=round(float(agg.get("first_wp", np.zeros(2))[1] / (G * sim_min)), 2),
            void_deaths_per_player_min=round(float(agg.get("void_deaths", 0) / (G * sim_min)), 3),
            mega_lying=round(float(agg["big_up"][0] / max(1, agg["big_frames"])), 3),
            red_armor_lying=round(float(agg["big_up"][1] / max(1, agg["big_frames"])), 3),
            lava_dmg_per_player_min=round(float(agg.get("hurt_dmg", 0.0) / (G * sim_min)), 1),
        ),
        intent=dict(
            share={nm: round(float(agg["intent_frames"][k] / max(1.0, agg["intent_frames"].sum())), 3) for k, nm in enumerate(E_.INTENTS)},
            trips_per_player_min=round(float(agg["intent_trips"][0] / (G * sim_min)), 2),
            reached=round(float(agg["intent_trips"][1] / max(1.0, agg["intent_trips"][0])), 3),
            abandoned=round(float(agg["intent_trips"][2] / max(1.0, agg["intent_trips"][0])), 3),
            died=round(float(agg["intent_trips"][3] / max(1.0, agg["intent_trips"][0])), 3),
            reach_s=round(float(agg["intent_reach"] / max(1.0, agg["intent_trips"][1])), 1), seek=round(u.seek_now, 3),
        ),
        keys=dict(asked_per_s=round(float(agg["key_asked"] / max(1.0, G * sim_min * 60)), 2),
                  changes_per_s=round(float(agg["key_changes"] / max(1.0, G * sim_min * 60)), 2),
                  refused=round(float(agg["key_blocked"] / max(1.0, agg["key_blocked"] + agg["key_changes"])), 3)),
        teach=[round(u.kick, 3), round(float(u.kick_l), 3)],
        intent_rule_agree=[round(u.IR_AGREE[0] / max(1.0, u.IR_AGREE[1]), 4), int(u.IR_AGREE[1])],
        rule_contest=round(float(np.atleast_1d(agg.get("rule_contest", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_contest", np.zeros(2)))[-1])), 4),
        rule_hunt=round(float(np.atleast_1d(agg.get("rule_hunt", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_hunt", np.zeros(2)))[-1])), 4),
        contact=[round(float(x_), 1) for x_ in np.atleast_1d(agg.get("contact", np.zeros(5)))],
        rule_blind=round(float(np.atleast_1d(agg.get("rule_blind", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_blind", np.zeros(2)))[-1])), 4),
        weapon_teach=[round(u.wk, 3), round(float(u.wk_l), 3)],
        weapon_rule_agree=round(float(agg.get("wrule_agree", 0) / max(1, agg.get("wrule_frames", 0))), 3),
        stack=dict(over=round(float(agg.get("stack_over", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                   big_weapons=round(float(agg.get("stack_big", 0)) / max(1, agg.get("stack_frames", 0)), 2),
                   bare=round(float(agg.get("stack_bare", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                   low=round(float(agg.get("stack_low", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                   taught=round(float(agg.get("stack_teach_frames", 0)) / max(1, agg.get("stack_frames", 0)), 3)),
        style={nm_: dict(
            share=round(float(sy_[0] / max(1.0, agg["style"][:, 0].sum())), 2),
            his_weapon_in_hand=round(float(sy_[1] / max(1.0, sy_[0])), 3),
            big_weapons=round(float(sy_[7] / max(1.0, sy_[0])), 2),
            in_band=round(float(sy_[3] / max(1.0, sy_[2])), 3),
            distance=int(sy_[4] / max(1.0, sy_[2])),
            dmg_with_it=round(float(sy_[6] / max(1.0, sy_[5])), 3),
            frags_per_death=round(float(sy_[8] / max(1.0, sy_[9])), 2),
        ) for nm_, sy_ in zip(("general", "rockets", "rail", "lightning"), agg["style"])} if "style" in agg else {},
        demo=dict(weight=round(u.demo_w, 3), loss=round(float(u.demo_l), 3), keys_right=round(u.demo_acc[0], 3),
                  vertical_right=round(u.demo_acc[1], 3), turn_within_one_bin=round(u.demo_acc[2], 3)),
        crouch=round(float(agg["duck_frames"] / max(1, agg["play_frames"])), 3),
        walk=round(float(agg["walk_frames"] / max(1, agg["play_frames"])), 3),
        fall_dmg_per_min=round(float(agg["fall_dmg"] / (G * sim_min)), 2),
        target_kills_per_min=round(float(agg["target_kills"] / max(1, agg["aim_round_frames"]) * 2400), 2),
        visible=round(agg["visible"] / max(1, agg["players"]), 3),
        air_fast=round(agg["air_fast"] / max(1, agg["players"]), 3),
        jerk=round(agg["jerk"] / max(1, agg["players"]), 2),
        vs_snapshot_kill_share=round(u.lk[0] / max(1, u.lk[0] + u.lk[1]), 3) if u.R_SN and not u.R_VA else None,
        vs_anchor_kill_share=round(u.lk[0] / max(1, u.lk[0] + u.lk[1]), 3) if u.R_SN and u.R_VA else None,
        league_size=u.R_NS, entropy=round(float(u.en), 3), close_p=round(u.close_p, 2),
        time=dict(rollout=round(u.T_ROLL, 1), learn=round(t_end - u.t_learn, 1), rollout_parts=u.R.get("RP")),
        gpu=dict(peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 held_gb=round(torch.cuda.memory_reserved() / 1e9, 2)) if dev.type == "cuda" else None,
        long=dict(share=round(u.long_c, 3), gap=round(u.long_gap, 4)),
    )
    if pol.attn is not None:
        with torch.no_grad():
            xs_ = u.b_obs[:2048, T - 1].to(dev).float()
            rec["door"] = dict(w=round(float(pol.attn.door.weight.abs().mean()), 6),
                               share=round(float(pol.attn(xs_).abs().mean() / (pol.enc(xs_).abs().mean() + 1e-8)), 4))
            btok_eff = None
            if ctx.BTOK and u.B_BTOK is not None and u.BTG_R > 0:
                bs_ = u.B_BTOK[:2048, T - 1].to(dev).float()
                a0_ = pol.attn(xs_)
                btok_eff = round(float((pol.attn(xs_, bt=bs_, bg=u.BTG_R) - a0_).abs().mean() / (a0_.abs().mean() + 1e-8)), 4)
        u._btok_effect = btok_eff
    return rec


def add_head2_pull_rec(ctx, u, rec):
    """Populate head2 (with fixed h2_cpay & group_lr('h2')), weapon, held, fight, plan, pull, track, btoken, and control."""
    a, pol, dev, RM = ctx.a, ctx.pol, ctx.dev, u.RM
    if ctx.GATE_M is not None:
        rec["gate"] = dict(value=round(float(pol.attn.gate[ctx.GATE_M].min()), 4) if bool(ctx.GATE_M.any()) else 0.0,
                           tokens=int(ctx.GATE_M.sum()), start=None)
    if ctx.H2FZ is not None:
        try:
            rec["h2_freeze"] = ctx.H2FZ.record()
        except Exception as e_hz:  # noqa: BLE001
            rec["h2_freeze"] = dict(record_error=repr(e_hz)[:300])
    if ctx.H2:
        ha2_ = u.h2_acc.cpu().numpy()
        with torch.no_grad():
            pin_ = pol.head2.plan_in.weight.norm()
        rec["head2"] = dict(
            gate=round(u.H2G_R, 5), mix=round(u.H2M_R, 5), mix_learnt=round(float(pol.head2.mix), 5),
            gate_learnt=round(float(pol.head2.gate), 5),
            is_w=round(float(u.ISW2.mean()), 4) if u.ISW2 is not None else None, seek_w=round(a.intent_seek_w, 5),
            add=round(float(pol.head2.add), 3), hscale=round(float(ctx.H2_HS[0]), 5) if ctx.H2HS_ON else None,
            h2_cpay=round(float(a.h2_cpay), 5),
            raw_max=round(float(ha2_[25]), 4), hands_max=round(float(ha2_[26]), 4), hands_scaled_max=round(float(ha2_[27]), 4),
            rule13_flags=[k_ for k_, v_ in (("raw_max", ha2_[25]), ("hands_max", ha2_[26])) if v_ > 40.0],
            credit=round(min(1.0, max(0.0, ctx.H2_PG_[0] * a.h2_pg)), 4), lam=a.head2_lam,
            raw=round(float(ha2_[18] / max(1.0, ha2_[6])), 5), cos=round(float(ha2_[19] / max(1.0, ha2_[20])), 4),
            l2=dict(wd=a.h2_l2, rows_w=round(float(pol.pi.weight[ctx.HD_I0:ctx.HD_I0 + int(ctx.H2L["n_target"])].norm()), 4),
                    head_w=round(float(pol.head2.target.weight.norm()), 4)),
            sum=round(float(ha2_[21] / max(1.0, ha2_[6])), 5), norm_cap=None, cap=a.head2_cap, open_min=a.head2_open,
            pg_w=round(ctx.H2_PG_[0] * a.h2_pg, 4), plan_grad=a.h2_plan_grad,
            pg_loss=round(float(ha2_[1] / max(1.0, ha2_[6])), 5), v_loss=round(float(ha2_[2] / max(1.0, ha2_[0])), 5),
            plan=round(float(ha2_[3] / max(1.0, ha2_[0])), 4), gin_share=round(float(ha2_[9] / max(1.0, ha2_[10])), 6),
            bias=round(float(ha2_[4] / max(1.0, ha2_[6])), 5),
            bias_share=round(float(ha2_[4] / max(1e-9, ha2_[4] + ha2_[5])), 5),
            hands=round(float(ha2_[5] / max(1.0, ha2_[6])), 5), skipped=int(ctx.H2_SKIP[0]),
            clip_share=round(float(ha2_[11] / max(1.0, ha2_[6])), 4), grad=round(float(ha2_[7] / max(1.0, ha2_[8])), 5),
            plan_in_w=round(float(pin_), 6), target_w=round(float(pol.head2.target.weight.norm()), 6),
            pay_abs=[round(x_, 6) for x_ in u.H2_PAYS], v=round(float(u.B_VH[:ctx.T].mean()), 4),
            ret=round(float(u.RET_H.mean()), 4), adv_sd=round(float(u.ADV_H.std()), 4),
            lr=group_lr(ctx, "h2"), opp_open=bool(ctx.snaps and RM.get("opp_net", ctx.opp).h2_open),
        )
        for fl_13 in rec["head2"].get("rule13_flags") or ():
            print("FLAG (rule 13): head2 {} = {:.2f} is over 40.0".format(fl_13, rec["head2"][fl_13]), flush=True)
        if ctx.DGT_M is not None:
            rec["dodge_gate"] = dict(cols=float(ctx.E_.DODGE_G), token=round(float(pol.attn.gate[ctx.DGT_M].max()), 3))
        if ctx.HELD and ctx.HELD_ST[0] is not None:
            HG_R, hc_ = ctx.HELD_ST[0]
            rec["held"] = dict(g=round(HG_R, 5), g_next=round(ctx.HELD_GV[0], 5), share=round(hc_[1] / max(1.0, hc_[0]), 4),
                               readings_s=round(hc_[2] / max(1.0, hc_[1]) * 40.0, 3),
                               new_draws_min=round(hc_[3] / max(1.0, hc_[1]) * 2400.0, 3),
                               changes_min=round(hc_[4] / max(1.0, hc_[1]) * 2400.0, 3))
        if u.FGR is not None:
            try:
                rec["fight"] = AF_.fg_record(ctx, u.FGR, u.agg)
            except Exception as e_fr:  # noqa: BLE001
                rec["fight"] = dict(record_error=repr(e_fr)[:300])
        if ctx.PLAN is not None and ctx.PLAN_ST[0] is not None:
            pr_ = ctx.PLAN_ST[0]
            hk_ = sorted(pr_["hz"])
            rec["plan"] = dict(
                **({"h2s": dict(pr_["hz"][hk_[0]], ticks=hk_[0])} if hk_ else {}),
                **({"h5s": dict(pr_["hz"][hk_[1]], ticks=hk_[1])} if len(hk_) > 1 else {}),
                pull_changes_min=pr_["pull_changes_min"], held_min=pr_["held_min"], changes=pr_["changes"],
                loss=pr_["loss"], rows=pr_["rows"], secs=pr_["secs"], lr=a.plan_lr, every=int(ctx.PLAN_L["every"]),
            )
        if u.PULL_R is not None and u.B_PULL is not None:
            with torch.no_grad():
                pz_ = torch.zeros(4, dtype=torch.float64, device=dev)
                for c0_ in range(0, ctx.N, 2048):
                    bp_ = u.B_PULL[:, c0_:c0_ + 2048].float()
                    bc_ = bp_ - bp_.mean(-1, keepdim=True)
                    wm_ = (u.b_w[:, c0_:c0_ + 2048] > 0).float()
                    pz_[0] += (bc_.abs().mean(-1) * wm_).sum().double()
                    pz_[1] += (bc_.norm(dim=-1) * wm_).sum().double()
                    pz_[2] += wm_.sum().double()
                    pz_[3] = torch.maximum(pz_[3], (bc_.abs().amax(-1) * wm_).max().double())
                pz_ = pz_.cpu().numpy()
                h2r_ = rec.get("head2") or {}
                rec["pull"] = dict(
                    g=round(float(u.PULL_R["g"]), 5), g_next=round(ctx.PULL_GV[0], 5), g_opp=round(float(u.PULL_R["g_opp"]), 5),
                    h=int(u.PULL_R["h"]), ticks=int(ctx.PLAN_L["horizons"][int(u.PULL_R["h"])]), floor=float(u.PULL_R["floor"]),
                    size=round(float(pz_[0] / max(1.0, pz_[2])), 5), norm=round(float(pz_[1] / max(1.0, pz_[2])), 5),
                    max=round(float(pz_[3]), 5), frames=int(pz_[2]),
                    first_err=(float("{:.3g}".format(u.PULL_ERR[0])) if u.PULL_ERR[0] is not None else None),
                    first_err_half=(float("{:.3g}".format(u.PULL_ERR[1])) if u.PULL_ERR[1] is not None else None),
                    worst=u.PULL_WORST[0], worst_half=u.PULL_WORST[1],
                    parts=dict(hands=h2r_.get("hands"), head=h2r_.get("raw"), pull=round(float(pz_[1] / max(1.0, pz_[2])), 5)),
                    plan_w=round(float(ctx.PLAN.l3.weight.norm()), 5), decay=a.h2_l2, every=int(ctx.PLAN_L["every"]),
                )
        if ctx.WCR or ctx.WPN:
            wa_ = u.WP_ACC.cpu().numpy()
            q_ = lambda x_, y_, d_=4: round(float(x_) / max(1.0, float(y_)), d_)
            rec["weapon"] = dict(frames=int(wa_[0]), pg=q_(wa_[1], wa_[0], 6), clip_share=q_(wa_[2], wa_[0]), kl=q_(wa_[3], wa_[4], 6))
        rec["pay_of"] = dict(hands="the pay table + the win part as today", head_old="his whole pay (the table + the win part)", head_ins=None)
        if u.agg.get("ji_n"):                                # (JUDGE_ITEMS) the head's win stream a game seat-frame: its size, the judge's
            jn_ = float(u.agg["ji_n"])                       # without the items, and the items' part (|head - judge|), summed by the workers
            rec["judge_items"] = dict(head_abs=round(float(u.agg["ji_h"]) / jn_, 7), judge_abs=round(float(u.agg["ji_w"]) / jn_, 7),
                                      items_abs=round(float(u.agg["ji_d"]) / jn_, 7))


def add_aux_and_track_rec(ctx, u, rec):
    """Populate track, ahead, btoken, brain_fade, rule_fade, control, w24, legs_yaw, win_value, and aux."""
    a, pol, agg = ctx.a, ctx.pol, u.agg
    if ctx.TRK_ON:
        rec["track"] = dict(w=round(u.trk_w, 4), parts=ctx.TRK_PARTS, every=ctx.TRK_EVERY, rollout=u.R["trk"],
                            **({"src": "belief", "iso": u.BEL_ISO if u.trk_w > 0 else None} if ctx.BEL else {}))
        if u.trk_w > 0 and float(u.tk_acc[-1]) > 0:
            rec["track"]["loss"] = {p_: round(float(u.tk_acc[i_] / u.tk_acc[-1]), 4) for i_, p_ in enumerate(track_.PARTS)}
            rec["track"]["frames"] = int(u.tk_acc[-1])
        if ctx.TRZ_ON:
            rec["track"]["z_w"] = round(u.trz_w, 4)
            rec["track"]["z_parts"] = ctx.TRZ_PARTS
            if u.trz_w > 0 and float(u.tz_acc[-1]) > 0:
                rec["track"]["z_loss"] = {p_: round(float(u.tz_acc[i_] / u.tz_acc[-1]), 4) for i_, p_ in enumerate(trz_.PARTS)}
    if ctx.BTOK:
        rec["btoken"] = dict(gate=round(u.BTG_R, 5), fed=u.B_BTOK is not None, cap=a.btoken_cap, open_min=a.btoken_open,
                             belief_lr=a.belief_lr if ctx.BEL else None, iso=u.BTOK_ISO, effect=getattr(u, "_btok_effect", None))
        if u.B_BTOK is not None:
            bb_ = u.B_BTOK[:, :256].float()
            vi_ = ctx.BTOK_L["feats"].index("valid")
            rec["btoken"]["valid"] = round(float(bb_[..., vi_].mean()), 4)
            rec["btoken"]["abs_mean"] = round(float(bb_.abs().mean()), 4)
    if ctx.BF:
        rec["brain_fade"] = dict(g=round(u.BFG_R, 5), cols=len(ctx.BEL_L["fade"]["cols"]), live=False)
    if ctx.RF:
        if ctx.SF:
            rec["sfade"] = dict(g=round(float(u.R.get("sfg") or 0.0), 5), cols=len(ctx.SF_COLS))
        if ctx.CF:
            rec["clean_fade"] = dict(g=round(u.CFG_R, 5), g_next=round(float(a.clean_fade), 5), cols=len(ctx.CLEAN_COLS))
        rec["rule_fade"] = dict(g=round(u.RFG_R, 5), cap=a.rule_fade_cap, open_min=a.rule_fade_open,
                                opp_g=round(ctx.RF_OPP[0], 5), readers=True, blind=bool(ctx.RF_L["blind"]))
        if "brain_lives" in agg:
            bl_ = np.atleast_1d(agg["brain_lives"]).astype(np.float64)
            br_ = np.atleast_1d(agg.get("brain_read", np.zeros(2 * len(ctx.E_.BRAIN_READERS)))).astype(np.float64).reshape(-1, 2)
            be_ = np.atleast_1d(agg.get("brain_err", np.zeros(3 * len(ctx.E_.BRAIN_ERR_BINS)))).astype(np.float64).reshape(-1, 3)
            rec["rule_fade"].update(
                lives=int(bl_[0]), lives_on_brain=round(float(bl_[1] / max(1.0, bl_[0])), 4),
                read_on_brain={k_: [int(br_[i_, 0]), round(float(br_[i_, 1] / max(1.0, br_[i_, 0])), 4)]
                               for i_, k_ in enumerate(ctx.E_.BRAIN_READERS)},
                err_by_unseen={k_: dict(n=int(be_[i_, 0]), rule=round(float(be_[i_, 1] / max(1.0, be_[i_, 0])), 1),
                                        brain=round(float(be_[i_, 2] / max(1.0, be_[i_, 0])), 1))
                               for i_, k_ in enumerate(ctx.E_.BRAIN_ERR_BINS)},
            )
    if u.ah_w > 0 and float(u.ah_acc[u.NPA_]) > 0:
        ah_acc = u.ah_acc.cpu()
        rec["ahead"] = dict(
            w=round(u.ah_w, 4), parts=ctx.AH_PARTS, race=bool(ctx.AH_L.get("race")),
            loss={p_: round(float(ah_acc[i_] / max(1.0, float(ah_acc[u.NPA_ + i_]))), 4) for i_, p_ in enumerate(ahead_.PARTS)},
            frames=[int(ah_acc[u.NPA_ + i_]) for i_ in range(u.NPA_)],
            err_units={"{:g}s".format(h_): round(float(ah_acc[2 * u.NPA_ + i_] / max(1.0, float(ah_acc[-1]))), 1)
                       for i_, h_ in enumerate(ahead_.HORIZ)},
        )
    if u.CTL_REC is not None:
        rec["control"] = u.CTL_REC
    if ctx.W24_ON:
        rec["w24"] = dict(g=round(u.W24G_R, 5), g_next=round(float(ctx.W24_GV[0]), 5),
                          w_norm=round(float(pol.w24_mot[2].weight.norm() if ctx.W24_MOTOR else pol.w24_emb.weight.norm()), 5),
                          grad=round(float(u.W24_ACC[0]) / max(1.0, u.W24_ACC[1]), 6), l2=a.h2_l2 if ctx.H2 else 0.0, motor=int(ctx.W24_MOTOR))
    rec["legs_yaw"] = dict(g=round(u.LYG_R, 5), g_next=round(float(ctx.LEGS_YAW_G[0]), 5),
                           yaw_gate=round(u.LYGG_R, 5), yaw_gate_next=round(float(ctx.LEGS_YAW_GATE_G[0]), 5),
                           look_fade=round(u.LLFG_R, 5), look_fade_next=round(float(ctx.LEGS_LOOK_FADE_G[0]), 5))
    if u.WV_REC is not None:
        rec["win_value"] = u.WV_REC
    if ctx.AUX_W > 0 and u.ax_w > 0:
        q_ = lambda i_, d_=4: round(float(u.ax_s[i_] / max(1.0, float(u.ax_n[int(ctx.AUX_MI[i_])]))), d_)
        rec["aux"] = dict(
            w=round(u.aux_w, 4), trunk=a.aux_trunk, heads=list(ctx.AUX_HEADS), frames=list(ctx.AUX_FR),
            loss=dict(place=q_(0), appear=q_(3), fight=round(q_(8, 6) + q_(13, 6), 4), items=round(q_(16, 6) + q_(19, 6), 4)),
            parts=dict(fight_class=q_(8), fight_damage=q_(13), mega=q_(16), red=q_(19)),
            place_units=q_(1, 1), appear_deg=[q_(4, 2), q_(5, 2)], fight_right=q_(9),
            fight_base=dict(neither=q_(10), frag=q_(11), fragged=q_(12)), damage_points=q_(14, 2), items_s=[q_(17, 2), q_(20, 2)],
            zero=dict(place_units=q_(2, 1), appear_deg=[q_(6, 2), q_(7, 2)], damage_points=q_(15, 2), items_s=[q_(18, 2), q_(21, 2)]),
            labelled={k_: round(float(u.ax_n[i_] / u.ax_w), 4) for i_, k_ in enumerate(("place", "appear", "fight", "damage", "mega", "red"))},
            label_s=round(u.aux_secs, 2),
        )
        if ctx.AUX_Q:
            ra_ = rec["aux"]
            g_ = lambda i_, j_, d_=4: round(float(u.gx_s[i_] / max(1.0, float(u.gx_n[j_]))), d_)
            z_ = lambda j_: round(float(u.gx_h[j_].max() / max(1.0, float(u.gx_h[j_].sum()))), 4)
            sh_ = lambda j_: [round(float(x_), 4) for x_ in (u.gx_h[j_] / max(1.0, float(u.gx_h[j_].sum()))).tolist()]
            if "target" in ctx.AUX_Q:
                ra_["loss"]["target"] = g_(0, 0)
                ra_["target_right"], ra_["target_unseen_right"] = g_(5, 0), g_(10, 5)
                ra_["zero"].update(target_right=z_(0), target_unseen_right=z_(5))
                ra_["target_share"] = sh_(0)
            if "strength" in ctx.AUX_Q:
                ra_["loss"]["strength"] = round(g_(1, 1, 6) + g_(2, 2, 6), 4)
                ra_["parts"].update(band=g_(1, 1), weapon=g_(2, 2))
                ra_["band_right"], ra_["weapon_right"] = g_(6, 1), g_(7, 2)
                ra_["zero"].update(band_right=z_(1), weapon_right=z_(2))
                ra_["band_share"], ra_["weapon_share"] = sh_(1), sh_(2)
            if "first" in ctx.AUX_Q:
                ra_["loss"]["first"] = round(g_(3, 3, 6) + g_(4, 4, 6), 4)
                ra_["parts"].update(first_mega=g_(3, 3), first_red=g_(4, 4))
                ra_["first_right"] = [g_(8, 3), g_(9, 4)]
                ra_["zero"]["first_right"] = [z_(3), z_(4)]
                ra_["first_share"] = [sh_(3), sh_(4)]
                ra_["first_frames"] = ctx.AUX_FW
            ra_["labelled"].update({k_: round(float(u.gx_n[j_] / u.ax_w), 4)
                                    for j_, (k_, h_) in enumerate((("target", "target"), ("band", "strength"), ("weapon", "strength"),
                                                                   ("first_mega", "first"), ("first_red", "first"), ("target_unseen", "target")))
                                    if h_ in ctx.AUX_Q})
            if "near" in ctx.AUX_Q:
                n_ = lambda i_, j_, d_=4: round(float(u.nx_s[i_] / max(1.0, float(u.nx_n[j_]))), d_)
                nz_ = lambda j_: round(float(u.nx_h[j_].max() / max(1.0, float(u.nx_h[j_].sum()))), 4)
                ra_["loss"]["near"] = round(n_(0, 0, 6) + n_(1, 1, 6), 4)
                ra_["parts"].update(near_now=n_(0, 0), near_later=n_(1, 1))
                ra_["near_right"], ra_["near_unseen_right"] = [n_(2, 0), n_(3, 1)], [n_(4, 2), n_(5, 3)]
                ra_["zero"].update(near_right=[nz_(0), nz_(1)], near_unseen_right=[nz_(2), nz_(3)])
                ra_["near_share"] = [round(float(x_), 4) for x_ in (u.nx_h[0] / max(1.0, float(u.nx_h[0].sum()))).tolist()]
                ra_["near_frames"] = ctx.AUX_NW
                ra_["labelled"].update({k_: round(float(u.nx_n[j_] / u.ax_w), 4)
                                        for j_, k_ in enumerate(("near_now", "near_later", "near_now_unseen", "near_later_unseen"))})
            ra_["guess_s"] = round(u.aux_secs, 2)
        v2_ = dict(tail=True, tail_frames=u.AUX_TWN, fresh=ctx.AUX_FRESH, unseen=True)
        v2_.update(ctx.AX2_ST)
        v2_["memory_vs_belief"] = {
            k_: dict(share=round(float(u.mb_s[i_, 0]) / max(1.0, float(u.mb_s[:, 0].sum())), 4),
                     memory=round(float(u.mb_s[i_, 1]) / max(1.0, float(u.mb_s[i_, 0])), 1),
                     belief=round(float(u.mb_s[i_, 2]) / max(1.0, float(u.mb_s[i_, 0])), 1),
                     memory_nearer=round(float(u.mb_s[i_, 3]) / max(1.0, float(u.mb_s[i_, 0])), 4))
            for i_, k_ in enumerate(("none", "0-2s", "2-7.5s", "7.5-20s"))
        }
        v2_["memory_vs_belief"]["all"] = dict(
            memory=round(float(u.mb_s[:, 1].sum()) / max(1.0, float(u.mb_s[:, 0].sum())), 1),
            belief=round(float(u.mb_s[:, 2].sum()) / max(1.0, float(u.mb_s[:, 0].sum())), 1),
            memory_nearer=round(float(u.mb_s[:, 3].sum()) / max(1.0, float(u.mb_s[:, 0].sum())), 4),
        )
        rec["aux"]["v022"] = v2_
