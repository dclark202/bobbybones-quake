# 3.0g, stage G1: what a copy of one match must carry (the state inventory)

Written 2026-12-13 by a reader for stage G1 (`docs/runs/3.0g/BUILD.md`, G1; the card `docs/runs/3.0g/CARD.md`, section 1). It lists,
from the code and from a dump of a running game, everything one match of the trainer's batched game holds, everything the trainer
holds for its seats between frames, and every random stream the play reads. It recommends nothing beyond the plain statements of
section 4 and the ranking of section 5. **Check it, do not trust it** (BUILD.md G1.1).

**How it was made.** `docs/runs/3.0g/measure/state_inventory.py` builds the trainer's game (`teacher/train/game30.py` `new_game`:
every value from `settings/game.toml` with the start save's `[player]` block laid over it, as the checks' `build_jobs` makes it), sets
each side's seat block, and plays it with the checks' one player (`checks/torch_seats.py` `TorchSeats`: `data/runs/start_30f_from_30d/
policy.pt` on the even seats, its `control_30d_end.pt` on the odd ones, the trainer's draw `teacher/train/draw30.py frame` on the CPU).
It lists every attribute of the game object with its type and shape, one level into dicts and objects, and marks those whose hash
changed between frame 200 and frame 400. Two runs on Blood Run, 400 frames each: 5 matches (10 seats) in 12.2 s and 7 matches (14
seats) in 13.5 s; an attribute is called "per seat" or "per match" only where both runs agree (that removes the map's own tables whose
length happened to equal 10 or 7). `--md` turns the two dumps into the rows below, each with the first place in `game/` that assigns it.

**Caveats on the dump.** (1) The runs were made while the G0 worker was deleting the replay labels; they ran the code as it stood
before `game/cf_weapon.py`, `cf_fire.py`, `cf_dodge.py`, `cf_freelook.py`, `cf_price.py` were deleted. Rows of those parts are marked;
the aim label's and the fight's close's current state is described from `game/cf_common.py` and `game/ledger.py` as they stand now.
A run of the script against the tree as it is now fails (`game/game_step.py:85` still calls `_cf_before_flight`, removed by that
worker), so the dump was not repeated. (2) The driver was the checks' one player, not the trainer's worker (`teacher/train/worker30.py`);
the attributes the worker sets from the trainer each frame are listed by hand in 2(d) and 3. (3) "Still" (unchanged between frames 200
and 400) does not prove an attribute constant: a round's end, a game's end, a respawn or a pro start did not necessarily happen in the
window. (4) Line numbers are as read on 2026-12-13 while another worker edits `game/` and `teacher/`; they may shift.

## 1. How the batched game lays out its state

| | |
|---|---|
| Seats and matches | One `DuelEnv` holds `M` matches (`env.M`, `game/game_setup_arena.py:16`) of `G = 2` seats (`env.G`, :17); `n = G x M` seats (`env.n`, :18). One rollout worker holds one game of one map (`teacher/train/worker30.py:159` `worker`, `E_.new_game(map, matches, seed)`) |
| Seat to match and enemy | Match `m` is seats `2m, 2m+1` (`game/game_setup.py:277` `_seats`); a seat's match is `i // 2` (:274 `_match_of`); its enemy is `others[i, 0] = i ^ 1` (`game_setup_arena.py:22-26`, `foe` :26, `_mates` `game_setup.py:266`). Shells, splash and hits act only on the seat's own group (`game/game_weapons_proj.py:34` `_mates`, :183 `others`) |
| Seats in the trainer | The trainer's `N` seats are every worker's seats in order: global seat = `w_off[w] + local seat` (`teacher/train/setup_league30.py:121-124`). The league's seats (an older saved network, never learnt from) are fixed by index: in each worker, the odd seats of the second half of its matches (`setup_league30.py:124-131` `league & is_odd` -> `ctx.snap_players`, `ctx.SNAP_IDX`; the game's own copy of that layout is `legs_keep_who`, `game/duel_env_ffa.py:108-112`) |
| Arrays with a leading seat dimension | The common form: `[n, ...]` numpy arrays on the game (441 attributes, 2(a)); inside objects held by the game (`events_kept`, `item_rows`, `trend_mem`, `dg_st`, `_enemy_as_seen`, `fg_F`, `cf`); and per-seat arrays in dicts (`seat_aim`, `seat_settings`, the per-player settings, `game/game_seats.py:89`, `game/game_hand.py:205`) |
| Arrays with a leading match dimension | `[M, ...]` (41 attributes, 2(b)): the round and game clocks, the items and their timers, dropped weapons, the win pay's per-match numbers, the control labels' per-match tables |
| Rings indexed by frame | Arrays `[frames, n, ...]` whose row is a game-wide counter modulo the length: `hand_buf` [81, n] (`hand_bp`), `fo_*` [201, n] (`fo_f`), `ctl_q_ok` [3600, n] and `ctl_q_rn` [3600, M] (`ctl_f`), `trk_vh` [8, n, 2] (`trk_vi`), `_ws_on` [4, n, 9], the aim label's rings `cf.*` [256, n] and [512, n] (`cf.t`); lists of per-frame tuples of `[n, ...]` arrays, oldest first, trimmed to a length (`opp_hist`, `sm_hist`, `v02_q`, `pf_hist`, `_known2_hist`, `a2_hist`, `evd_hist`'s 18 lists, `dg_st["hist"]`, `dg_st["cross"]`); per-seat rings indexed by a per-seat count (`events_kept.rows` [n, 256, 25], `count`; `cb_*` [n, 256]) |
| Dicts keyed by frame | The aim label's `cf.cfa`, `cf.hand`, `cf.view` (frame -> per-seat or per-judged-seat entries, `game/cf_common.py:48-50`) |
| Dicts keyed by seat or by object | `kn_hit` (seat -> his frame's kicks, within one frame, `game/game_step.py:113`), `item_rows._pk` ((seat, "drop", match, k) -> perception, `game/item_rows.py:203`), `_en_way["ext"]`, `_en_ways_tables`, `_en_row_cache` (keyed by `id(field)`, 2(f)) |
| Game-wide counters | Frame counters shared by all matches (2(d) "ticks"): every match steps on the same frame, so a copy made at a frame boundary has the same values |
| Engine | One movement library per process holds one `playerState_t` per seat (468 bytes, measured by `World.state_size()` on Blood Run), in seat order (`game/engine/sim_api.c:227`). See 2(e) |

## 2. The inventory

Notation: `name`:line in the file of its row; `[a,b]` the shape after the leading seat or match dimension; `f8`, `i8`, `b`, `i1`, `i2`
the dtype (float32 not written); "(still)": unchanged between frames 200 and 400 of the dump.

### 2(a) Per-seat arrays: 441 attributes

The game's own `[n, ...]` arrays (and `load_sets`, a list of one tuple a seat). These include the shells in flight (owned by the seat that
fired them: `ra`, `rp`, `rv`, `rw`, `rage`, `rbase`, `rnew`, `rrest` [n, 8], `game/game_setup_arena.py:452-460`), the engine state as
the game last read it (`state` [n, 8]), the hand (`cmd`, `mv`, `turn_dir`, `rev_wait`, `hand_*`, `percept`, `flinch`, `focus`,
`pad`, `vf_w`, `rf_e`), the fingers (`key_hold`, `key_tok`, `key_last`, `walk_last`, `fire_last`, `mouse_hold`, `zoom`, `wkey_hold`,
`weapon`, ... `game/game_base2_keys.py:267` `_KeyState.NAMES`), the senses (`known*`, `seen*`, `vis*`, `ear*`, `snd_*`, `sm_*`,
`v02_*`, `bel_t`, `it_t`), the brain's game side (`brain_*`, `bt_cd`, `bt_shot_t`, `aw_*`, `fr_*`), the side tables made by observe()
(`wrows`, `wrows_add`, `wrows_known`, `erows`, `erows_known`, `sit`, `sit_known`, `waim`, `tabsent`, `fr_shot`), the per-seat pay
and its running sums, and what the trainer writes into the game before each step (`fg_score` [n, 4]: the lever, written only on the
item picker's tick frames and held between, `worker30.py:193-194`; `brain_bel`, `brain_ok`, `brain_band`, `brain_ztop`, `brain_fut`:
the brain's answers, `brain_in`, `worker30.py:195-196`, `game/game_senses_sight.py:39`).

**Row copy:** `x[j_seats] = x[i_seats]` for both seats, keeping the seat order (his seat to his seat). **Awkward:**

- **Values that are seat numbers** must be moved by `2 (j - i)`: `shot_src`, `pain_src` (whose shot or pain he last noted:
  `game/game_senses_hearing.py:247`, `game/game_pay.py:152`). Not checked for every array: see section 6.
- **The slot's identity, not the match's state:** `slot`, `grp`, `others`, `foe`, `fidx` (`game_setup_arena.py:19-27`) and
  `legs_keep_who` must not be overwritten. The per-seat settings `seat_aim`, `seat_settings` (dicts of `[n]` arrays, listed in 2(c)
  because they are dicts) and `script` belong to the seat's network (the league's seats carry the league save's block, set by the
  worker's `seat_block` message, `worker30.py:252-253`): copying a match into a slot whose seats are played by another network breaks rule 10.
- **Arrays made by `observe()` for the next frame** (the side tables, `legs_x`, `_input_rays`, `_own_eye`) are read by the next
  step and by the trainer from the worker's reply: see 3 and 5.

| File | Attributes (`name`:line, shape after the seat dimension, dtype) |
|---|---|
| `brain_truth_30f.py` | `bt_cd`:94 f8; `bt_shot_t`:95 f8 |
| `cf_common.py` | `_cf_enemy`:85 i8 (still) |
| `duel_env_ffa.py` | `legs_keep_who`:112 b (still) |
| `fair_records.py` | `fr_w`:53 i8; `fr_age`:54 f8; `fr_poss`:55[9] b; `fr_seen_t`:56 f8; `fr_sw_w`:57 i8 (still); `fr_sw_left`:58 f8; `fr_prev_seen_w`:59 i8; `fr_prev_elife`:60 f8; `fr_shot`:61[9]; `fr_prev_shot_age`:62 f8 |
| `game_hand.py` | `vf_w`:198 (still); `a3_e`:230[2] f8; `a3_b`:231[2]; `a3_ok`:232 b; `a3_run`:233 f8; `rf_e`:304 (still); `_rf_g`:308 (still); `hand_p0`:337[3]; `hand_a0`:338 b; `hand_lab`:384[10] (still); `hand_wp`:385 i8; `hand_quiet`:386 b; `hand_fr`:403 i8; `hand_ever`:404 b; `hand_hf`:406 i8; `hand_state`:411 i8; `hand_band`:412 i8; `hop_best`:419 (still); `hop_sum`:420 (still); `hop_gnd`:421 i8 (still); `hop_k`:422 i8 (still); `hop_sp`:423 (still); `hc_len`:424 i8 (still); `hc_best`:425 (still); `hc_gnd`:426 i8 (still); `hc_sp`:427 (still); `key_jump`:428 b (still); `view_turn`:462[2] |
| `game_inputs.py` | `_own_eye`:125[3]; `_own_view_dir`:125[3] f8; `sight_delay_frames`:164 i8; `ear_t`:168; `resp_t`:169[4]; `it_t`:170[2]; `e_life`:171[2]; `life_t`:172; `_aim_vs_world_deg`:181[2]; `_projectiles_beyond_two`:213[54] (still); `wrows`:221[9,33]; `tabsent`:223[17] b (still); `flinch`:244; `bearing_ok`:272 b (still); `percept`:273[2] |
| `game_inputs_belief.py` | `_splash_places`:112[4] |
| `game_jumps.py` | `rjrun`:268 b (still); `rjrun_k`:269 i8 (still); `rjrun_t`:270 (still); `rjrun_edge`:271 b (still); `rjrun_new`:272 b (still); `rjrun_air`:273 i8 (still); `rjrun_from`:274 b (still); `intent_phi`:404 |
| `game_jumps_plan.py` | `jrun_f`:258 i8 (still); `jrun_past`:259 b (still); `jrun`:275 b (still); `jrun_k`:276 i8 (still); `jrun_t`:277 (still); `jrun_edge`:278 b (still); `jrun_over`:279 b (still); `jrun_lift`:280[3] (still); `jrun_new`:281 b (still); `jrun_it`:282 i8 (still); `jrun_paid`:283 (still); `jrun_far`:284 b (still); `jrun_open`:285 b (still); `legs`:297 b (still); `legs_on`:298 b (still); `legs_live`:299 b; `solo_now`:300 b (still); `legs_no`:302 i8; `legs_lab`:303[4] i1 (still); `legs_wh`:304 b (still); `legs_held`:305 b (still); `legs_was`:306 b (still); `legs_run`:309 i8 (still); `legs_sp0`:310 (still) |
| `game_keys.py` | `keep_in`:179 i8; `nm_bud`:182 f8; `wkey_hold`:36 i8; `key_set`:43[6] i8 |
| `game_legs.py` | `legs_raw`:149[4] i8 (still); `legs_x`:276[66]; `legs_xok`:277 b (still) |
| `game_pay.py` | `dg_fire`:140 b (still); `dg_fire_lg`:141 b (still); `dg_lghit`:142 (still); `wb_cb`:174 f8; `khit_t`:225; `out_qt`:231; `seek_phi`:281 (still); `bare_t`:296 |
| `game_pay_combat.py` | `rw_t0`:170 i8; `rw_band`:172 i8; `rw_own`:173 i8 (still); `rw_hit`:174 b; `rw_dmg`:175 f8; `pa_since`:39 f8; `pa_pos`:40[3] f8; `pa_life`:41 f8 |
| `game_pay_items.py` | `cb_dd`:26[160] f8; `cb_dt`:26[160] f8; `cb_r1`:27[7,40]; `cb_bt`:28[256] i8; `cb_bp`:29[256,3] f8; `cb_bw`:30[256] f8; `cb_bf`:31[256] f8; `cb_bwp`:32[256] i8 (still); `cb_bnear`:33[256] i8; `cb_bfol`:34[256] b (still); `cb_bk`:35 i8; `cb_way`:36[7] f8; `cb_qi`:37[7] f8; `cb_r2`:38[7] f8; `cb_stl`:39[7] i8; `cb_chg`:41[7] f8 (still) |
| `game_pay_win.py` | `pt`:13[47] f8; `pt_sub`:14 f8 (still); `pt_last`:15 f8; `pt_gm`:17 b (still) |
| `game_rounds.py` | `g_win`:24 f8 (still); `g_flat`:25 f8; `win_pay`:26 (still); `win_shadow`:30; `ws_flat`:31 (still); `wh_raw`:64 f8; `wb_raw`:69 f8; `wb_gm`:71 b (still); `wsh_pay`:75 f8 (still) |
| `game_rounds_end.py` | `pro_s0`:19 (still) |
| `game_senses.py` | `bearing`:49[2] (still); `race_n`:54[2] i8; `e_got`:58[2,11]; `first_wp`:61 b; `big_got`:62[3] b; `self_debt`:63 (still); `last_vel`:65[3]; `walk_last`:66 b (still); `jump_held`:67 b; `m25_phi`:68 (still); `run_chain_left`:69 i8 (still); `jrun_dmin`:70 (still); `_frames_since_landing`:71 i8; `pad`:72; `pad_lift`:73 i8; `ear`:75[4]; `ear_hum`:77 i8; `ear_trend`:81; `hf_cnt`:84 i8; `hf_ev`:85 b; `hf_foot`:86 b; `lgd_fire`:87 b; `hf_hum`:90 |
| `game_senses_hearing.py` | `_eye_clusters`:144 i8; `_body_clusters`:145[9] i8 |
| `game_senses_hunt.py` | `sm_bel`:16[23]; `v02_loud`:194; `v02_by`:195; `v02_bt`:198[2]; `v02_ht`:199[2]; `v02_hp`:200[2,3]; `v02_pk`:201[2,3]; `v02_took`:202[44]; `v02_see`:262[24] b; `es_h`:289[2]; `es_a`:290[2]; `es_vh`:291[2]; `es_va`:292[2]; `es_pin`:293[2]; `es_dmg`:294[2] (still); `intent_done`:408 b; `intent_arr`:409 b (still) |
| `game_senses_sight.py` | `brain_g`:12 (still); `brain_life`:13 b (still); `brain_bel`:14[3]; `brain_ok`:15 b (still); `brain_band`:16[4]; `brain_ztop`:17 i2; `sm_face`:188; `ahead_life`:20 b (still); `pf_life`:270[8] i8 (still); `pf_run`:274[8] i8 (still); `pf_age`:275[8] (still); `_sees_last_frame`:283[8] b (still); `brain_fut`:53[3,3] |
| `game_setup.py` | `r_long`:376; `intent_fast`:377 (still); `state`:398[8]; `visible`:399 b |
| `game_setup_arena.py` | `script`:113 i8 (still); `sc_t`:114 (still); `sc_dir`:115 i8 (still); `sc_fwd`:116 i8 (still); `sc_jump`:117 b (still); `sc_stuck`:118 i8 (still); `hunt_t`:119 (still); `x_goal`:120 i8 (still); `watch_t`:121 (still); `sc_look`:122 b (still); `hold_ahead`:123 b (still); `run_k`:125 i8 (still); `run_stuck`:126 i8 (still); `intent_gone`:129 b; `sc_persona`:130 i8 (still); `sc_wpn`:131 i8 (still); `teach`:138[5] i8; `duck`:149 b (still); `frags_r`:150; `snd_t`:151[4]; `snd_pos`:152[4,3]; `snd_kind`:153 i8; `fb`:154[4]; `dmg_life`:155; `goal`:176 i8 (still); `phi`:177 (still); `walls`:178[16]; `slot`:20 i8 (still); `grp`:22[2] i8 (still); `drop_kn`:223[6] b (still); `others`:23[1] i8 (still); `sm_took`:257[11] b (still); `pt_bal`:258[2] f8; `foe`:26 i8 (still); `fidx`:27 i8 (still); `vis2`:28[1] b; `vis_run2`:29[1] i8; `bel_t`:296[7]; `acq2`:30[1] b; `known2`:31[1,3]; `seen2`:32[1]; `dmg_on`:33[2]; `shot_src`:34 i8; `pain_src`:35 i8; `rj_lab`:370 i1 (still); `rjc_lab`:371[9] i1 (still); `rjc_hp0`:372 (still); `rjc_live`:373 b (still); `rjc_up`:374 i8 (still); `rjc_ammo0`:375 (still); `rjc_go`:376 b (still); `way`:377 i8 (still); `way_was`:378 i8 (still); `way_live`:379 b (still); `way_phi0`:380[3] (still); `wt_from`:384 i8 (still); `wt_n`:385 i8 (still); `wt_t`:386 (still); `soak`:389 (still); `focus`:398; `key_last`:404[3] i8; `key_hold`:405[5] i8; `key_tok`:406; `key_req`:407[4] i8; `key_dec`:409 b (still); `pain_t`:411; `pain_b`:412 i8; `zoom`:413 b (still); `fire_last`:414 b; `mouse_hold`:415[2] i8; `shot_t`:416; `shot_w`:417 i8; `shot_seen`:418 b; `trail_t`:419; `trail_p`:420[3]; `yaw`:432; `pitch`:433 f8; `mv`:434[2] f8; `hb`:435[2]; `seat_wc`:437[9,2] f8; `_sight_delay_rows`:440 i8; `sp_hist`:441[4]; `wet`:442 i1 (still); `cmd`:443[2]; `turn_dir`:444; `rev_wait`:445; `hp`:447; `armor`:448; `has`:449[9] b; `ammo`:450[9]; `cool`:451; `fire_cd`:452; `seen_t`:453; `known`:454[3]; `style`:455 i8 (still); `rp`:456[8,3]; `rv`:457[8,3]; `ra`:458[8] b (still); `rnew`:459[8] b (still); `rbase`:460[8,3]; `rrest`:461[8] b (still); `rw`:462[8] i8 (still); `rage`:463[8]; `weapon`:464 i8; `fire_q`:465 b (still); `fire_w`:466 i8; `lava_t`:55 (still); `rsp_wait`:58 i8 (still); `rsp_born`:59 b (still); `ct_free`:84 b; `ct_in`:84 b; `vis_run`:86 i8; `acquired`:87 b; `load_sets`:92 list(14,) (still) |
| `game_step.py` | `kn_moves`:112[3] i1 |
| `game_targets.py` | `ins_cwh`:100[41] (still); `force_instr`:101[2] i8 (still); `force_quiet`:102 i8 (still); `ins_q`:103 i8 (still); `ins_cspawn`:104[41] i8 (still); `ins_spk`:105 i8 (still); `ins_dead_t`:106 (still); `ins_dw`:107 b (still); `ins_heard_t`:108 (still); `ins_noise`:109 (still); `ins_s0`:110 (still); `ins_s00`:111 (still); `ins_sok`:112 b (still); `ins_wake_f`:113 i8 (still); `ins_bind_a`:115 i8 (still); `intent_ins`:117 b (still); `ins_pain_p`:118 (still); `ins_chunk_t`:119 (still); `ins_vis_t`:120 (still); `ins_gap`:121 (still); `ins_unseen`:122 (still); `last_spawn`:123 i8; `ins_drill`:126 b (still); `ins_drill_t`:127 (still); `ins_drill_arm`:128 b (still); `ins_drill_w`:129 (still); `intent_paid`:25 (still); `intent_teach`:26 i8; `intent`:30 i8; `intent_t`:31; `intent_best`:33; `intent_phi0`:36; `pace_g`:364; `intent_live`:37 b; `intent_changed`:38 b; `_speed_run_pay_now`:385 (still); `intent_new`:39 b (still); `keep_live`:42 b; `kown`:43 b (still); `ks_b0`:44[3] (still); `ks_b0k`:45 b (still); `ks_s0`:46 (still); `ks_s0k`:47 b (still); `ks_out`:48[5] (still); `arr_t`:51 (still); `cmb_k`:54 i8 (still); `cmb_c`:55 i8 (still); `cmb_live`:56 b (still); `cmb_over`:57 b (still); `cmb_crt`:58[19,3]; `cmb_clk`:59[19,3]; `cmb_cok`:60[19] b; `cmb_citem`:61[19] b; `cmb_frt`:62[3] (still); `cmb_flk`:63[3] (still); `cmb_fitem`:64 b (still); `cmb_rt`:65[3] (still); `cmb_ok`:66 b (still); `cmb_lk`:67[3] (still); `cmb_lok`:68 b (still); `fgt_k`:69 i8 (still); `fgt_c`:70 i8 (still); `fgt_pass`:71 b (still); `fgt_live`:72 b (still); `fg_score`:74[4]; `nm_pay`:75 f8 (still); `ins_v`:79 i8 (still); `ins_tg`:80 i8 (still); `ins_p`:81[3] (still); `ins_pok`:82 b (still); `ins_o`:83[3] (still); `ins_ook`:84 b (still); `ins_w`:85 i8 (still); `ins_when`:86 (still); `ins_when0`:87 (still); `ins_t`:88 (still); `ins_st`:89 i8 (still); `ins_in`:90 b (still); `ins_cur`:91 i8 (still); `ins_b0`:92[3] (still); `ins_b0k`:93 b (still); `ins_cok`:94[41] b (still); `ins_ctg`:95[41] i8 (still); `ins_cp`:96[41,3] (still); `ins_cpk`:97[41] b (still); `ins_co`:98[41,3] (still); `ins_cog`:99[41] b (still) |
| `game_targets_intent.py` | `op_sp`:252 i8; `op_st`:253 i8; `op_lt`:254; `op_av`:255 i8 (still); `op_big`:256 b; `op_lab`:257 i8 |
| `game_targets_route.py` | `rule_big`:318 b |
| `game_truth.py` | `aw_pend`:118 b; `aw_pos`:137[3] f8; `aw_t0`:15 f8; `trk_unseen`:159 f8; `aw_last`:16 f8; `trk_life`:160 f8; `trk_vc`:169 f8 (still); `trk_zseen`:175 i8 |
| `game_weapons.py` | `trig_shoots`:357 b; `trig_weapon`:357 i8 |
| `inputs_groups_world.py` | `v02_bel`:275[3]; `v02_bel_ok`:275 b; `v02_bt_now`:276 |
| `inputs_slide.py` | `slide_eye_h`:142 f8 (still) |
| `situation.py` | `erows`:127[9,23]; `erows_known`:127[9,23]; `sit`:127[63]; `sit_known`:127[63] |
| `weapon_readouts.py` | `wsplit`:52[102] f8; `wsplit_f`:53[111] f8; `wsplit_wc`:55[9,2] f8; `_ws_alive0`:59 b (still); `_ws_int0`:59 i8 |
| `weapon_rows.py` | `wr_seen`:332 b; `waim`:333[9,5]; `wr_now`:334[3]; `wr_pitch0`:335 f8; `waim_floor`:337[5]; `wrows_add`:338[9,3]; `wrows_known`:339[9,36] |

### 2(b) Per-match arrays: 41 attributes

**Row copy:** `x[j] = x[i]`. **Awkward:** `item_t`, `item_up`, `item_up_t` [M, 44] are the match's items and their timers;
`drop_pos`, `drop_t`, `drop_w` [M, 6] its dropped weapons; the round and game clocks (`round_t`, `g_tick`, `game`, `g_ot`, `kind`,
`mode`, `round_fac`, `stag_first`, `mix_first`, `pro_mm`, `pro_t0`) decide when the copy's round or game ends and what the next one
draws (from the shared streams, section 4). `ctl_by`, `ctl_rn` [M, 2, 16] may hold seat or round numbers (not checked, section 6).
Two more per-match tables sit inside objects: `item_rows.prev_dt`, `item_rows.prev_dw` [M, 6] (`game/item_rows.py`), and the ring
`ctl_q_rn` [3600, M] (2(d)).

| File | Attributes |
|---|---|
| `game_pay_items.py` | `cb_mv`:40[7] f8 (still); `cb_rt`:42 f8 |
| `game_rounds.py` | `game`:21 i8 (still); `g_tick`:22 i8; `g_p`:23 f8 (still); `ws_p`:29 f8; `g_ot`:34 i8 (still); `wb_p`:63 f8; `wh_off`:65 f8; `wh_tick`:66 i8; `wb_left`:72 f8; `wsh_prev`:73 f8 (still); `wsh_now`:74 f8 (still) |
| `game_rounds_end.py` | `pro_mm`:17 b (still); `pro_t0`:18 i8 (still) |
| `game_senses.py` | `bel_prev`:56[7] b; `item_up_t`:64[44] |
| `game_senses_hunt.py` | `sm_prev`:28[23] b |
| `game_setup.py` | `pa_closed`:359 f8 |
| `game_setup_arena.py` | `mode`:102 i8 (still); `kind`:106 i8 (still); `drill_mix`:128 b (still); `round_t`:181; `item_up`:218[44] b; `item_t`:219[44]; `drop_pos`:220[6,3] (still); `drop_w`:221[6] i8 (still); `drop_t`:222[6] (still); `round_fac`:410 (still); `stag_first`:74 b (still); `mix_first`:75 b (still) |
| `game_step.py` | `contest_t`:182 (still) |
| `game_targets.py` | `ins_rt`:130 (still); `contest_it`:34 i8 (still) |
| `game_truth.py` | `ctl_rnd`:414 i8 (still); `ctl_sp`:415[2,16] i8; `ctl_tk`:417[2,16] i8; `ctl_by`:418[2,16] i8; `ctl_rn`:419[2,16] i8; `ctl_open`:420[2] i8; `ctl_next`:421[2] i8 |

### 2(c) Per-game values, the same for every match: 217 attributes (no copy)

The map, its tables and fields, the item list, the settings the trainer sends (`close_p`, `round_len`, `dmg_reward`, `intent_seek`:
the "curriculum" message, `worker30.py:249-251`), the network files the game reads (`teacher_w`, `wb_judge`), and two dicts of per-seat
settings (`seat_aim`, `seat_settings`: copied only if the slot's seats play other blocks, see 2(a)). None changed between frames 200
and 400. The two in `cf_common.py` and `duel_env_ffa.py` are set once.

| File | Attributes |
|---|---|
| `cf_common.py` | `_cf_on_now`:72 bool |
| `duel_env_ffa.py` | `teach_runs`:106 str; `count_even`:108 bool; `intent_seek`:115 float; `item_seek`:92 float; `item_loss`:93 float; `near_item_p`:94 float |
| `game_hand.py` | `seat_aim`:205 dict(24,); `hand_tab`:395[2,4,9] |
| `game_inputs.py` | `_delay_history_frames`:162 int |
| `game_jumps.py` | `rj_fields`:265 list(0,); `rj_g`:265 list(0,); `rj_start`:265 list(0,); `rj_open_field`:266 NoneType; `rj_run_p`:267 float; `rjs`:295 list(0,); `_replaced`:98 bool |
| `game_jumps_plan.py` | `jrunup`:176 dict(3,); `jnode_fix`:22 dict(0,); `jsolid_log`:23 list(3,); `jump_tries`:256 dict(12,); `jfields`:257 list(7,); `jump_lab_off`:260[12] b; `jump_run_p`:261 float; `run_tw`:262 dict(7,); `jw_s`:286[64] f8; `jw_n`:287[64] f8; `jfield_land`:288 set(3,); `spam_places`:292[24,3]; `jump_a`:313[12,3]; `jump_b`:313[12,3]; `route_o`:314 RouteField; `route_all`:315 NoneType; `_all_jlinks`:316 list(28,); `jump_open`:321 set(9,); `jumps`:331 list(11,); `route_j`:339 RouteField; `jstart`:359 dict(1,); `stuck_names`:360 list(1,); `jfocus`:368[12] f8; `jdrop_ok`:369[12] b; `n_real_jumps`:377 int; `jump_far`:60 dict(14,); `jrunup_log`:80 list(3,); `jrunup_line`:81 set(0,) |
| `game_keys.py` | `_ks_drawn`:44 NoneType |
| `game_legs.py` | `_legs_mode`:240 NoneType; `teacher_w`:309 tuple(8,); `t_w0`:346 tuple(2,); `t_bins`:351[9]; `t_mid`:352 int; `t_field`:354 NavField; `t_nav`:354 tuple(2,); `t_goal`:360[4] i4; `t_turn`:361[9] i8 |
| `game_pay_combat.py` | `wr_`:79 NoneType |
| `game_pay_items.py` | `cb_gi`:20[7] i8; `cb_it`:20[7] i8; `cb_lab`:20 list(7,); `cb_ix`:21 dict(7,); `cb_big`:22[7] b; `cb_int`:23[7] i8; `cb_n`:24 int; `cb_L`:25 int; `cb_LOG`:25 int; `cb_R1`:25 int |
| `game_rounds.py` | `win_scale`:27 float; `win_tab`:27 NoneType; `ws_scale`:28 float; `ws_tab`:58 tuple(3,); `wb_scale`:62 float; `ji_P`:67 dict(18,); `_ir_nodes`:68 NoneType; `wb_judge`:76 dict(26,); `wb_tab`:95 tuple(3,) |
| `game_rounds_end.py` | `pro_mo`:11 dict(23,); `pro_mean`:24 float |
| `game_scripted.py` | `x_spawns`:291 int; `xpts`:317[20,3]; `route_x`:318 RouteField |
| `game_seats.py` | `seat_settings`:89 dict(20,) |
| `game_senses.py` | `view_grid`:18[15,2]; `view_grid_24h`:21[30,2]; `up_dirs`:23[2,3]; `long_dirs`:26[3,2]; `hi`:27[3]; `lo`:27[3]; `cell_n`:28[2] i8; `cell_zmid`:29 float; `cell_table`:30[16384,16]; `percept_sigma`:48 float; `pad_on`:74 bool; `lgq_t`:88 NoneType; `stack_p`:91 float |
| `game_senses_hunt.py` | `v02_left`:193 NoneType; `v02_slots`:205 list(13,); `v02_zs`:211[1112]; `v02_ways`:212[1185,1185] u1; `v02_cell`:215 tuple(5,); `pf_map`:241 str; `v02_pp`:242[24,3]; `v02_pf`:243[24,4]; `_sm_facts_held`:72 tuple(2,) |
| `game_setup.py` | `big_ids`:385 list(2,); `_level`:46 NoneType |
| `game_setup_arena.py` | `drill_p`:100 float; `drill_weapons`:101 tuple(9,); `kind_p`:107 tuple(4,); `bot_p`:108 float; `runner_p`:109 float; `item_run_p`:110 float; `aim_weapons`:111 tuple(9,); `sg_spawn`:112 bool; `x_watch`:124 dict(6,); `drill_mix_p`:127 float; `persona_p`:132[12] f8; `persona_force`:133 NoneType; `move_len`:134 float; `w_table`:157[15,3]; `M`:16 int; `map_id`:165 int; `space`:166 NoneType; `sp_w`:167 NoneType; `sp_items`:168 NoneType; `zones`:169 Zones; `G`:17 int; `zone_map`:173 int; `sc_style`:174 int; `close_band`:175 tuple(2,); `field`:179 NavField; `n`:18 int; `round_len`:180 float; `spots`:186[1185,3]; `wall_dirs`:190[16,2]; `floor_off`:192[8,2]; `item_pos`:203[44,3]; `item_def`:216 list(44,); `nI`:217 int; `slot_items`:224 list(9,); `map_weapons`:227 list(6,); `xslots`:233 list(4,); `sm_ids`:234 list(23,); `sm_g0`:235 int; `sm_places`:236 list(11,); `sm_place_of`:254 dict(23,); `tele_in`:262[2,3]; `tele_out`:263[2,3]; `pads`:264[2,3]; `pad_dest`:265[2,3]; `intent_gi`:273 list(17,); `intent_more`:274 dict(0,); `route_goal`:275 list(7,); `route_item`:287 list(7,); `over_hazard`:334 int; `route`:336 RouteField; `rj_live`:369 bool; `way_field`:381 NoneType; `way_plan`:381 NoneType; `way_report`:381 NoneType; `way_map`:382 str; `wt_pts`:387 NoneType; `pro_air`:390 tuple(4,); `shot_scarce`:395[9]; `shot_way`:396 NoneType; `flinch_on`:397 bool; `focus_on`:399 bool; `vel_frames`:400 int; `dmg_taken_w`:401 float; `key_limits`:402 bool; `fov_sight`:403 bool; `no_walk`:421 bool; `items_len`:422 float; `new_lib`:43 bool; `seat_keys`:439 NoneType; `t_rev`:446 float; `sight`:45 int; `brain_seed`:72 int; `substeps`:76 tuple(3,); `dmg_reward`:77 float; `loadout`:78 str; `react_frames`:79 int; `acquire_frames`:80 int; `acquire_seat`:81 NoneType; `react_seat`:81 NoneType; `contact_seat`:82 NoneType; `wown_seat`:83 NoneType; `human_aim`:88 bool; `loadout_p`:91 tuple(4,); `item_reward`:93 float; `spawns`:96[10,3]; `spawn_yaw`:97[10]; `close_p`:98 float |
| `game_step.py` | `kn_hit`:112 NoneType |
| `game_targets.py` | `ins_norow`:114[3] f8; `ins_bind_n`:116[4] f8; `ins_spn`:124 NoneType; `ins_spfire`:125 NoneType; `ins_rt_ok`:131 bool; `hold_pos`:143[8,3]; `hold_feat`:144[8,2]; `hold_node`:145[8] i8; `hold_tg`:146 list(8,); `hold_g0`:165 int; `hold_n`:167 int; `nr_tg`:171 list(0,); `bsp_path`:172 str; `om`:173 dict(14,) |
| `game_targets_intent.py` | `open_first`:259[10] i8; `open_rank`:260[10,9] i8; `open_kind`:261[10] i8; `open_info`:262 list(10,) |
| `game_targets_route.py` | `t_field_o`:115 NavField; `t_route`:72[15] i4; `t_field_j`:81 NoneType |
| `inputs_groups_world.py` | `_ld_ang`:123 tuple(2,); `_route_items_table`:350 tuple(3,); `_ud_ang`:99 tuple(3,) |

### 2(d) Shared across matches, and the copy must still handle them: 75 attributes

**Rings and frame lists (21).** Every slot of the ring, not only the newest: the readers look back up to 6 frames (the delay lines),
81 (`hand_buf`), 201 (`fo_*`), 3600 (`ctl_q_*`). **Row copy:** `ring[:, j_seats] = ring[:, i_seats]`; for a list, the same on every
element (each element is a tuple of `[n, ...]` arrays). `kn_subs` and `kn_hit` live within one frame (rebuilt at `game_step.py:113`).
`dg_st` also holds a random stream (section 4). `evd_hist` is a dict of 18 delay lines, each a list of 6 `[n, ...]` arrays.

| File | Attributes |
|---|---|
| `game_hand.py` | `a2_hist`:222 list(8,); `hand_buf`:408[81,n] i8 |
| `game_inputs.py` | `_known2_hist`:139 list(6,) |
| `game_senses_hunt.py` | `sm_open`:120[11,n] b; `v02_q`:204 list(6,) |
| `game_senses_sight.py` | `sm_hist`:188 list(6,); `pf_hist`:271 list(5,) |
| `game_setup_arena.py` | `evd_hist`:436 dict(18,); `opp_hist`:467 list(6,); `dg_st`:468 dict(8,) |
| `game_step.py` | `kn_subs`:112 list(3,) |
| `game_targets_route.py` | `rule_tn`:310[7,n] |
| `game_truth.py` | `trk_vh`:168[8,14,2] f8; `fo_okq`:351[201,n] b; `fo_fc`:352[201,n] i8; `fo_md`:353[201,n] i8; `fo_fd`:354[201,n] i8; `fo_rs`:355[201,n] b (still); `ctl_q_ok`:422[3600,n] b; `ctl_q_rn`:423[3600,M] i8 |
| `weapon_readouts.py` | `_ws_on`:57[4,14,9] b |

**Objects and containers (28)** holding per-seat (and some per-match) arrays, or reports drained each frame:

- `events_kept` (`game/events.py:138-160`, class `Events`): `rows` [n, 256, 25], `count`, `t0`, `fr`, `m_row`, `m_first`, `m_last`,
  `m_seen`, `m_w`, `m_dmg`, `m_place`, `mark`, `mark_place`, `had`, `dmg_prev` per seat; `env` is the game itself (a back-reference).
- `item_rows` (`game/item_rows.py`, class `ItemRows`): per seat `dk`, `dk_pos`, `dk_t0`, `dk_time`, `dk_w` [n, 6], `know_at`,
  `taken_at`, `took_at` [n, 44], `now`; per match `prev_dt`, `prev_dw` [M, 6]; `tick`, `started`; `_pk` (a per-frame cache keyed by
  (seat, "drop", match, k)); its own random stream `rng`; `g` is the game itself.
- `trend_mem` (`game/hearing_trend.py`, `TrendMemory`): `d`, `since` [n, 2] (the second index is the source's place in the group).
- `dg_st` (`game/game_senses_hearing.py:318-330`): `face`, `hs`, `hl`, `lgn`, `lgh` per seat, `hist`, `cross` lists, its own `rng`.
- `_enemy_as_seen` (`game/game_senses_sight.py:203`): `air`, `duck`, `pos`, `weapon`, `yaw` per seat.
- `fg_F` (`game/game_targets.py:73`): the fight part's features of the frame, 13 arrays [n, ...]; shipped to the trainer on the lever's
  tick (`worker30.py:139-140`, `rollout30.py:210-211`).
- `cf` (`game/cf_common.py:27-50`, `CFState`, the aim label and the fight's close as they stand now): `t` (game-wide frame counter),
  rings [256, n] `fr_t` (per frame), `held0`, `held1`, `cool0`, `alive0`, `en_alive0`, `real_e`, `en_died`, `me_died`, `done`, `on`;
  rings [512, n] `cfa_due`, `cfa_ok` (and `lab_t` [512]); dicts keyed by frame `cfa`, `hand`, `view` (`cf_aim.py:131`, :145:
  `hand[t] = dict(seats=..., weapon=..., hand=...)` holds the judged seats only, by seat number; `cfa[t]` the judged seats' grids;
  `view[t]` full `[n, ...]` arrays); the fight's close (`game/ledger.py:28-49`): `f_open`, `f_quiet`, `lost_now` [n], `f_dmg`,
  `f_seen` [256, n]. With `_cf_s0` (the frame-start hand copy `HandState`, yaw, pitch, seen), `_cf_kept` (the hand noise drawn this
  frame), `_cf_enemy`. The frame dicts hold seat numbers and subsets of seats: a copy must add the copy's seats to each kept frame's
  entry, renumbered.
- `teacher` (`MoveEnv`, `game/game_legs.py:311`): the movement network's scratch (`state`, `yaw`, `goal`, `phi`, `key_*`, `mv`, ...)
  for the seats asked in a call, sized to them (13 rows in the dump); its `w` is the game's `World` and its `rng` is the game's `rng`
  (`game_legs.py:312`, checked: `env.teacher.rng is env.rng`).
- `w` (`World`, `game/qsim.py`): the engine (2(e)); `_out` [n, 8] a read buffer.
- `stats` (202 entries at construction, 217 after play): game-wide counters, none with a seat dimension (checked at construction).
  Read only by the readouts (`worker30.py:126-128` `_build_delta`); a copy adds its play to them.
- Frame reports: `way_trips`, `aux_take`, `_pro_put` (lists), `_wr`, `_input_rays` (5 arrays [n, ...], read by the next step's legs,
  `game_legs.py:171`), `a2_last`, `a3_last`, `_ws_pend`, `_wsplit_his`, `_wsplit_f_his`.
- Set by the trainer each frame: `legs_lg` [n, 17] (the movement network's scores, `worker30.py:197`; None in the dump's driver).
  Set by the checks and the server only: `clock_t`, `clock_game`, `clock_len`, `clock_score` (None in the trainer, `checks/arena.py:33-49`).

| File | Attributes |
|---|---|
| `events.py` | `events_kept`:92 Events |
| `cf_aim.py` (3.0f run; deleted parts) | `_cf_los`:124 tuple(3,) (the freelook label's, gone with it); `_cf_dry`: cf_weapon.py (deleted) |
| `cf_common.py` | `cf`:74 CFState; `_cf_kept`:82 dict(2,); `_cf_s0`:90 dict(7,) |
| `game_hand.py` | `a2_last`:253 tuple(3,); `a3_last`:294 tuple(3,) |
| `game_inputs.py` | `_input_rays`:122 tuple(5,); `_wr`:215 dict(5,) |
| `game_legs.py` | `legs_lg`:233 NoneType (still) |
| `game_rounds_end.py` | `_pro_put`:20 list(0,) (still) |
| `game_senses.py` | `trend_mem`:82 TrendMemory |
| `game_senses_sight.py` | `_enemy_as_seen`:203 dict(5,) |
| `game_setup.py` | `stats`:284 dict(217,); `item_rows`:76 ItemRows |
| `game_setup_arena.py` | `teacher`:137 MoveEnv; `clock_game`:185 NoneType (still); `clock_len`:185 NoneType (still); `clock_score`:185 NoneType (still); `clock_t`:185 NoneType (still); `way_trips`:383 list(0,) (still); `w`:42 World |
| `game_targets.py` | `aux_take`:243 list(0,) (still); `fg_F`:73 dict(13,) |
| `weapon_readouts.py` | `_wsplit_f_his`:54[111] f8; `_wsplit_his`:56[102] f8; `_ws_pend`:58 tuple(2,) |

**Game-wide counters (16).** The same for every match at a frame boundary; no copy. They index the rings above.

| File | Attributes |
|---|---|
| `game_hand.py` | `hand_bp`:355 int |
| `game_jumps_plan.py` | `legs_tick`:301 int |
| `game_pay_combat.py` | `rw_f`:171 int |
| `game_pay_items.py` | `cb_f`:24 int |
| `game_senses.py` | `bel_tick`:57 int |
| `game_senses_hunt.py` | `v02_tick`:203 int |
| `game_senses_sight.py` | `brain_tick`:19 int |
| `game_setup_arena.py` | `wt_tick`:388 int (still); `key_tick`:408 int |
| `game_targets.py` | `ins_dtick`:132 int (still); `ks_tick`:49 int (still) |
| `game_truth.py` | `aw_clock`:17 float; `trk_vi`:170 int; `fo_f`:350 int; `ctl_f`:413 int; `aw_tick`:48 int |

**Random streams (10).** Section 4.

| File | Attributes |
|---|---|
| `game_hand.py` | `je_rng`:430 RNG:Generator |
| `game_jumps_plan.py` | `rng_keep`:308 RNG:Generator (still) |
| `game_rounds_end.py` | `rng_mom`:10 RNG:Generator (still) |
| `game_senses.py` | `trend_rng`:83 RNG:Generator |
| `game_senses_sight.py` | `brain_rng`:18 RNG:Generator; `ahead_rng`:21 RNG:Generator (still) |
| `game_setup_arena.py` | `rng`:71 RNG:Generator; `stag_rng`:73 RNG:Generator (still); `ct_rng`:85 RNG:Generator |
| `game_targets.py` | `ins_rng`:133 RNG:Generator (still) |

### 2(e) The engine (`game/engine/sim_api.c`)

| What | Where | Per | Copy |
|---|---|---|---|
| Each player's whole movement state `playerState_t` (origin, velocity, view, flags, timers, `commandTime`, `delta_angles`, ...): 468 bytes | `players`, `sim_api.c:227`; made by `qsim_create` :253 | seat | `qsim_save_one(i, buf)` / `qsim_load_one(j, buf)` (:359-368; `World.save_one` / `load_one`, `qsim.py`) for both seats. Saves the whole struct: nothing else is kept per player |
| The frame-start copy of every player and a kept copy of one | `bak0`, `bak1`, :319-331 | seat | None between frames: `qsim_backup` refills `bak0` at every move (`game/game_step.py:112`); `keep_one` and `restore_one` are used within the frame's knockback (`game/game_weapons.py:216-251`) |
| Movement settings (`pm_*`, `bg_pmove.c:34-53`, set by `qsim_params`..`qsim_params4`), velocity snap (`sim_snap` :120), solid pieces (:137), triggers (:373), cvars (:87), the map | statics | game | None (the same for every match) |
| The trace counter `cm.checkcount` (`q3/cm_trace.c:431, 436, 1157`) | static | game | None: it only stops a brush being tested twice within one trace |
| Random numbers | none | | `Q_rand` and the `random()` macro exist (`q3/q_math.c:155`, `q3/q_shared.h:677`) and nothing calls them (grep of `game/engine`) |

After a load the game's own mirror `state` [n, 8] (2(a)) must hold the same rows (it is re-read from the engine only after a move or
a change, `game/game_step.py:44`).

### 2(f) Keyed by `id()` or by object identity: 5 attributes, and 4 shared references

| Name | What | Copy |
|---|---|---|
| `_en_row_cache` (`game/enemy_way.py:168-183`) | goal rows keyed by `(id(field), standing point)`, checked `got[0] is field`, the latest 512 kept: a cache of a pure function | None for a row copy. W-162's compare hashed it by value (`tests/branch/prove_copy.py` `BY_ID`) |
| `_en_ways_tables` (`enemy_way.py:133-138`) | per field `id(field)` -> (field, ways, links): the map's tables | None |
| `_en_way` (`enemy_way.py:79`, :193-220) | this frame's hunting seats: `seat` and `place` lists (seat numbers), `slot` (seat -> slot), `ext` keyed by `id(field)` | Rebuilt as seats hunt; the `seat` list and `slot` keys are seat numbers (renumber, or rebuild) |
| `_pvs_key` (`game/game_senses_hearing.py:141-145`) | the eye-cluster cache's key: `(id(self.state), state bytes, duck bytes)` | None if `state` is copied in place (the key's bytes change; W-162 dropped it from its compare) |
| `pvs` (`Vis`, `game_setup_arena.py:57`) | the map's visibility, with `_memo`, `_tree`, `_cache` of a pure function | None |
| References | `teacher.rng is rng`, `teacher.w is w`, `item_rows.g` and `events_kept.env` are the game | A row copy keeps them; a deep copy must keep them shared (W-162's `tests/branch/game.py:121-136` kept the world and its library by memo) |

## 3. The seat side, outside the game

The trainer's rollout (`teacher/train/rollout30.py`, `rollout_step30.py`) holds, for all `N` seats, from frame to frame (in `rs`,
unpacked from the carry `C` at `rollout_step30.py:55-248` and written back at `rollout30.py:329-336`):

| What | Where | Rows | Note |
|---|---|---|---|
| His memory `h` [N, 512] | `rs.h`, `rollout_step30.py:59`, :325 | all seats (his network's) | zeroed on `done` (`rollout30.py:242`) |
| The league network's memory `h_opp` [N, 512] | `rs.h_opp`, :59, :481-484 | `SNAP_IDX` rows used | zeroed on `done` |
| The brain's state (`teacher/belief.py` `State`) `s`, `sum`, `mx`, `cnt`, `shc` | `rs.BS_` (`C["bs"]`), :212; `belief.py:103-131` | all seats, his brain | ticks on every `BK`-th frame for all seats at once; `sum`, `mx`, `cnt`, `shc` hold the part-block between ticks |
| The item picker's state (`teacher/head2.py` `State`): `s`, `bias`, `plan`, `raw`, `valid`, `wraw` | `ctx.H2S` (his), `ctx.H2O` (the league's), :108-111, :381-384 | all seats | on `ctx`, kept across rollouts |
| The brain's token (`teacher/btoken.py` `Token`): `P`, `V`, `age`, `band`, `eta`, `fut`, `hand`, `ls`, `lsv`, `own`, `spd`, `unseen`, `valid`, `zmap`, `zone` | `rs.TOK_` (`C["tok"]`), :68, :314, :385-389 | all seats | its answers go into the game each frame (`brain_in`) |
| The held draw of his target: `g` [N, 17] (Gumbel numbers), `on`, `te`, `kf` | `rs.HD_` (`C["hd"]`), :119-126, :540-558 | all seats | `g` and `on` redrawn only on a seat's trip end or every 40 frames without a target |
| The slow plan's odds `PL_` [N, horizons, 17], and `PJ0_` (a counter) | `C["pl"]`, `C["pj"]`, :136-138, :391-411 | all seats | `PREF_`, `PCF_`, `PCF_ON`, `PROLL_`, `PBK_` are readouts |
| The fight lever: `lev`, `levadd`, `fsince`, `st`, `F`, `it`, `xo`, `x30` | `rs.FG_` (`C["fg"]`), :168-174, :412-456 | all seats | `lev` made on the tick frames and held; `levadd` goes to the game as `fg_score` |
| The one seat runner (`teacher/seat30f.py` `SeatRunner`): `price`, `price_in` [N, 3], `short`, `known`, `yaw_tick`, `ans` (the brain's last answers, a dict of [N, ...]), `trk`, `trk_x`, `sit`, `sit_known`, `map_has` | `rs.FS` (`C["f30_seats"]`), :255-257; `seat30f.py:36-87` | all seats | draws nothing (its module note) |
| The aim dice's leans `DZ_` [N, 2] float64, `DRES_` (a fresh lean next frame) | `C["dice_z"]`, `C["dice_reset"]`, :226; `rollout30.py:220` | all seats | |
| The fingers' and hand's copy (`Fingers` of the workers' `fingers_of`) | `rs.FING_` (`C["fing"]`), `rollout30.py:219`; `worker30.py:53-66`, :119-124 | all seats | the last reply's: read by the next frame's draw (`draw30.frame`, `rollout_step30.py:515`) |
| The game's outputs of the last frame, read by the next frame's networks: `obs`, `wrows`, `waim`, `tabsent`, `legs_x`, `aux`, `scr`, `rjl`, the side tables `f30_arr`, `F30_LOST`, `F30_GS`, `O22_NOW`, `HD_["kf"]`, `HD_["te"]`, `FG_["st"]`, `FG_["F"]` | `rollout30.py:199-245`, carried by `C` | all seats | from the workers' shared memory slots and replies (`worker30.py:212-240`) |
| Per-frame scratch on the networks: `net.zl`, `net.f30`, `net.legs_add` | `teacher/torch_policy.py:503-525` | all seats | overwritten each frame; `rollout30.py`'s end reads `net.zl` once |
| Game-wide dials on the networks: `net.side.wfade`, `net.turn_mid_g`, `net.rfg`, `net.attn.bgate` | `rollout_step30.py:71-76`, :264 | | the same for every seat |
| League: which seats it plays (`ctx.snap_players`, `SNAP_IDX`), its network `onet`, its held-draw share `HG_OPP`, its lever `FN_OPP`, its dice keep share `DR_[1]`, its seat block | `setup_league30.py:131-132`; `rollout_step30.py:128`, :227-229, :478-510 | league seats | fixed by seat index for the whole run |
| Learning rings (not play): `ctx.WV_ST` (the win value's stream), `ctx.TRK_RING`, `TRKC_RING`, `CTL_RING`, `TRK_HIST`, `TRK30F_HIST`, the rollout buffers `rs.b_*` | `rollout_step30.py:39-52`, :213-220 | seat columns, keyed by the global frame | a copy slot's rows before the copy belong to its earlier occupant |
| The worker | `worker30.py:159-256`: the game, `last` (stats at the last frame, readouts), `tw_` (times), its shared-memory slot (written every frame) | | |

The checks' and the server's player holds the same state per side (`checks/torch_seats.py:314-337` `TorchSide.start`: `h`, `BS`,
`gv`, `TOK`, `k_r`, `hd_g`, `hd_on`, `hd_t`, `pl_odds`, `pl_cnt`, `fg_lev`, `fut`, `last_legs_add`, `runner`, `gs`; `TorchSeats`:
`lean`, `first`, its three streams `gen`, `dgen`, `bgen`, :466-478). Not needed for G1's copy in the trainer, but the seat runner is the
same code.

Nothing in the worker's shared memory is state: the slot is rewritten every frame (`worker30.py:212-222`).

## 4. Every random stream a match's play reads

"Whole-width": one number a seat every time, in seat order, so slot `j` can be handed slot `i`'s numbers by position. "Play-dependent":
the count or the presence of the draw depends on what any match did, so the stream's later numbers shift.

### The game (numpy, one game a worker)

| Stream | Made | Scope | What draws it | By position for a copy? |
|---|---|---|---|---|
| `rng` | `game/game_setup_arena.py:71`, seed = the worker's | one for the whole game; the movement network's `teacher.rng` is the same object | Every frame, whole-width: the sight error `normal(n, 2)` (`game_inputs.py:274`, while some seat's PERCEPT_SIGMA is above 0), the speed error `normal(n)` (`game_hand.py:200`), the range error `normal(n)` (:306), the facing error `normal(n)` (`game_senses_sight.py:200`), the hand's noise `normal(n, 2)` (`game_hand.py:461` through `hand_turn` :83), the reload jitter `exponential(n)` (`game_weapons.py:363`). Only on frames where some seat of any match was hit: the flinch `normal(n, 2)` (`game_pay.py:207`, :211). Play-dependent counts: 3 scalars a machine-gun bullet (`game_weapons.py:500-503`), the hearing errors `normal(listeners, 4)` and `(heard, 3)` (`game_senses_hearing.py:42`, :96), a heard pickup's time (:197), a sound's place `normal(sources, 3)` (:301), a heard-only item belief (`game_senses_hunt.py:168`), the movement network's four choices `random(asked, 1)` each (`game_legs.py:145`), the route teacher's four (`game_targets_route.py:34`), and everything at a round's start, a respawn, a spawn and a pro start (`game_rounds.py:136`, `game_rounds_end.py:190-410`, `game_setup.py:133-233`, `game_jumps.py`, `game_drills.py`, `game_scripted.py`), a scripted holder's kill (`game_rounds.py:399`) | **No.** One stream drawn in seat order across all matches, with scalar and subset draws whose count depends on play: once any match's play differs, every later number moves for every match. The whole-width draws could be given by position only if every draw before them in the frame were also fixed in count; they are not. Needs the draw sites changed (a stream per match, or every draw made whole-width and indexed by seat) |
| `stag_rng` | `game_setup_arena.py:73` | whole game | one integer at a match's first whole game (`game_rounds.py:164`) | Play-dependent (only at a match's game start) |
| `ct_rng` | `game_setup_arena.py:85` | whole game | `random(n)` on frames with the contact rule on (`game_targets_intent.py:138`) | Whole-width while drawn every frame; whether it is drawn on every frame was not checked (section 6) |
| `trend_rng` | `game_senses.py:83` | whole game | `standard_normal(listeners)` when a listener's HEAR_TREND is on (`game_senses_hearing.py:60`) | No: subset, play-dependent |
| `brain_rng` | `game_senses_sight.py:18` | whole game | `random(seats)` for the seats whose life begins (`brain_draw` :33) | No: play-dependent |
| `ahead_rng` | `game_senses_sight.py:21` | whole game | nothing (made, never drawn) | Nothing to share |
| `rng_mom` | `game_rounds_end.py:10` | whole game | pro starts: scalars (:68-85, :175) | Play-dependent (at a match's game start) |
| `rng_keep` | `game_jumps_plan.py:308` | whole game | `random(stretch starts)` (`game_legs.py:227`) when a seat's stretch on his legs begins | No: play-dependent |
| `je_rng` | `game_hand.py:430` | whole game | `random(n)` every frame (`game_keys.py:25`, the jump read between the hand's readings) | **Yes**: whole-width, every frame, alone on its stream |
| `ins_rng` | `game_targets.py:133` | whole game | nothing (made, never drawn) | Nothing to share |
| `item_rows.rng` | `game/item_rows.py:156`, seeded from `rng`'s state at set-up | whole game | `normal(mates who only heard)` at a pickup (:244) | No: play-dependent |
| `dg_st["rng"]` | `game_senses_hearing.py:326`, seeded from `rng`'s state at the first observe() | whole game | `normal(n, 2)` every observe() (:356) | **Yes**: whole-width, every frame, alone on its stream |
| Fixed seeds at set-up | `game_scripted.py:294` (7), `game_jumps_plan.py:512` (7 + jump), `movement_nav.py:190` (the map's name), `win_judge.py:46` | local | the set-up's tables | Not play |
| The engine | | | nothing | Nothing |

### The trainer (torch)

| Stream | Made | Scope | What draws it | By position for a copy? |
|---|---|---|---|---|
| torch's global stream on the rollout's device | the process's; `torch.manual_seed(a.seed)` at `teacher/train/setup_layout30.py:299` | the whole trainer | Every output of every seat: `draw30.frame` step 1, `sample(d, None)` -> `FastCat.sample(None)` -> `torch.multinomial(p, 1, True)` (`draw30.py:122-132`, `runtime/fast_dist.py:80-87`), 13 outputs for all `N` seats (his network), then 13 for `len(SNAP_IDX)` (the league's). Also drawn by the learner, which runs at the same time in another thread: `torch.randperm(N, device=dev)` (`teacher/train/ppo_epoch30.py:213`; the rollout's thread, `pre_rollout30.py:170`) | **Needs the draw site changed.** The count per frame is fixed, but `torch.multinomial` does not promise which uniform goes to which row, and the learner's thread takes numbers from the same stream between frames. A seat's draw would have to be made from numbers it owns (uniforms by seat from a generator of the rollout's own, then the inverse of the odds) |
| `ctx.DGEN` (CPU) | `setup_heads30.py:190`, seed + 3005 | the trainer | Every frame: the leans' fresh numbers `randn(N, 2)` (`draw30.py:235`), then the fire coupling `rand(N)` (:268) when a movement-and-aim part is in the frame | **Yes**: whole-width, fixed count a frame |
| `ctx.BGEN` (CPU) | `setup_heads30.py:205`, seed + 3006 | the trainer | Every frame a version-3 block plays: `rand(N, 3)` (`draw30.py:206`) | **Yes**: whole-width, fixed count |
| `ctx.HGEN` (device) | `setup_heads30.py:155`, seed 2121 | the trainer | `rand(N, 17)` and `rand(N)` on frames where any seat's held draw renews (`rollout_step30.py:543-545`); `rand(N, 17)` once when the carry has none (:122) | Whole-width when drawn, but whether a frame draws depends on all seats: the numbers by position are the source's only on frames both draw. The held numbers `HD_["g"]`, `HD_["on"]` are state (section 3) |
| `ctx.CTL_GEN`, `ctx.WV_GEN`, `ctx.TRK_GEN` | `setup_heads30.py:44`, :57, :133 | the learner | the side lessons' minibatches (`metrics30.py:80`, :92, `aux_fight30.py`, `aux_track30.py:225`) | Not play |
| `torch.random.fork_rng` blocks | `teacher/side30f.py:243-252`, :313, `torch_policy.py:388-392` | | the networks' set-up | Not play |
| The seat runner, the fill | `teacher/seat30f.py`, `teacher/fill30f.py` | | nothing ("Nothing here draws a random number", `seat30f.py` module note) | |

**Plainly:** easy to make common by position: `je_rng`, `dg_st["rng"]`, `DGEN`, `BGEN` (whole-width, fixed count). Need the draw site
changed: the action draws (global stream through `torch.multinomial`, shared with the learner's thread), `HGEN` (drawn on some frames),
`ct_rng` if it is not drawn every frame. Cannot be made common once the two matches' play differs, as they are: the game's `rng` (one
stream, scalar and subset draws in seat order across all matches, and whole-width draws whose presence depends on any match's hits),
`trend_rng`, `brain_rng`, `rng_keep`, `item_rows.rng`, `stag_rng`, `rng_mom`. While copy and source play the same (the exactness
proof's case), the subset draws are the same seats' draws, but their position in the stream still depends on the other matches.

## 5. What is most likely to be missed, ranked

1. **The frame-boundary state outside the game.** The trainer draws each frame from the last reply's rows (`rs.obs`, `wrows`, `waim`,
   `tabsent`, `legs_x`, `aux`, `f30_arr`, `FING_`, `HD_["kf"]`, `HD_["te"]`, `FG_["st"]`, `FG_["F"]`, `O22_NOW`, `scr`, `F30_LOST`,
   `F30_GS`) and the game reads what the trainer last wrote into it (`fg_score`, held between ticks; `brain_*` from `brain_in`;
   `legs_lg`). A copy made inside the worker after its reply leaves the trainer holding the slot's old rows for one frame; a copy made
   in the trainer alone leaves the game's. Both sides, and the worker's reply of that frame, have to move together.
2. **Mid-block and held state on the seat side.** The brain's part-block (`BS_.sum`, `mx`, `cnt`, `shc`), the item picker's `H2S`
   (and `H2O`), the token, the held draw's numbers `HD_["g"]`, `HD_["on"]`, the lever held between ticks, the seat runner's fading
   averages, the dice's leans. They live in five places (`rs`, `C`, `ctx.H2S`, `ctx.H2O`, `rs.FS`), on the device and on the host.
3. **The random streams.** The game's `rng` is one stream drawn in seat order with play-dependent scalar and subset draws, and the action
   draws come from torch's global stream, shared with the learner's thread. Without changing those draw sites a copy cannot have its
   source's numbers; with them unchanged, the exactness proof can pass only if the copy is stepped in a game of its own.
4. **Seat numbers inside state, and the slot's own identity.** `shot_src`, `pain_src`, the aim label's `cf.hand[t]["seats"]` and its
   judged-seat grids, `_en_way["seat"]`, `item_rows._pk` keys hold seat or match numbers and must be renumbered; `others`, `grp`,
   `foe`, `slot`, `legs_keep_who`, the seat blocks (`seat_aim`, `seat_settings`) and the league's seat layout (`snap_players`) must
   not be copied, and a copy must land in a slot played by the same networks with the same blocks (the league's seats are fixed by
   index in the second half of each worker's matches).
5. **The rings and frame lists, whole.** 21 of them, with look-backs of 6 to 3600 frames, plus the aim label's rings and its frame
   dicts (`cf.cfa`, `cf.hand`, `cf.view`), `events_kept.rows` and the `cb_*` per-seat rings. Copying only the newest frame passes for
   a few frames and fails when a delayed sense or the aim label's settle (two frames later) reads an older one.
6. **The per-match arrays and the per-match parts of objects.** `item_t`, `item_up`, `item_up_t`, `drop_*`, the round and game clocks,
   `ctl_*`, the win pay's per-match numbers, `item_rows.prev_dt`, `prev_dw`, the ring `ctl_q_rn` [3600, M]: easy to miss because they
   are not `[n, ...]`.
7. **Objects that hold per-seat arrays behind one attribute** (`events_kept`, `item_rows`, `trend_mem`, `dg_st`, `_enemy_as_seen`,
   `fg_F`, `cf`, `_cf_s0` with its `HandState`): a loop over the game's own arrays does not reach them.
8. **The engine and its mirror.** Both seats' `playerState_t` by `qsim_save_one` / `qsim_load_one`; then the game's `state` rows (it is
   not re-read before the next move). Nothing else in the engine is per player between frames.
9. **What a copy adds to the game-wide counters** (`stats`, read by the readouts) and to the learning rings (a slot's earlier rows):
   not play, but the readouts and the side lessons read them.

## 6. What could not be determined, and the smallest check that settles each

| Open | Smallest check |
|---|---|
| Whether every per-seat array holds only its own seat's values (no seat numbers besides `shot_src`, `pain_src`), and whether `ctl_by`, `ctl_rn`, `events_kept.rows` hold seat numbers | Play two games from the same seed with the matches' order reversed (match `m` built as `M - 1 - m`): an array that holds seat numbers differs by more than the permutation. Or grep the writes of each array for a seat-valued right side |
| Whether the 217 "still" attributes of 2(c) are constant through a round's end, a game's end, a respawn and a pro start | The script run for 25,000 frames (past a game's end) on one map, comparing hashes at its start and end |
| Which attributes the trainer's worker path adds that the checks' driver did not make (the dump used `TorchSeats`) | Dump `vars(env)` from a worker of a tiny trainer run (`teacher/train/worker30.py`, 1 worker, 2 matches, 50 frames) and diff the names |
| The attribute list after the G0 deletions | Rerun the script once `game/game_step.py` no longer calls the deleted hooks |
| Whether `ct_rng` is drawn on every frame | Count its draws over 400 frames (`ct_rng.bit_generator.state` before and after, against 400 x n) |
| Whether `torch.multinomial` on the GPU gives a row the same number whatever the other rows hold | Draw twice from one generator state with two probability tables that differ only in other rows; compare the row |
| Whether `teacher.*` (the movement network's scratch) is fully rewritten before it is read in every call | Fill it with NaN before a step and compare the step with an untouched one |
| Whether the side lessons' rings (`TRK_HIST`, `TRK30F_HIST`, the win value's stream) must hold the source's history for a copy's frames to be learnt right | Read `teacher/train/aux_track30.py` and `teacher/tracker.py` `History30f` for how far back a frame's label reads |

## Counts

| Group | Count |
|---|---|
| 2(a) per seat | 441 |
| 2(b) per match | 41 |
| 2(c) per game, no copy | 217 |
| 2(d) shared, must be handled | 75 (21 rings and frame lists, 28 objects and reports, 16 game-wide counters, 10 random streams) |
| 2(e) engine | one `playerState_t` (468 bytes) a seat; two frame copies (within the frame); game-wide settings and statics |
| 2(f) by `id()` or identity | 5, and 4 shared references |
| Top-level attributes of the game in the dump | 779 |
