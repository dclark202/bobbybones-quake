"""Self-play PPO with memory (GRU) in the duel simulator, against a league of its own past versions.

    python sim/train_duel_rnn.py --map bloodrun,aerowalk,lostworld --minutes 480 --run duel_gru_v1

Model: encoder (2 x 256) -> GRU (512) -> heads for each control + a value estimate. (Corrected 2026-12-05: 3.0a's end network
has ~3.9 M weights in all: ~2.0 M the hands (encoder, attention part, GRU, heads, the movement branch), ~1.06 M the brain and its
readouts, ~0.82 M the strategy head; the old "~1.6 M" was the first version's.)
The memory is carried frame to frame and reset where the simulator's done flag is set: in games and late rounds only at
a game's or a round's start or end (a death does NOT reset it: his memory runs through the respawn wait); a death sets
it only in movement runs (MOVE25) and jump runs (sim/duel_env.py step(), "deaths, frags, respawns"). Training runs over
whole rollout sequences (--steps frames: 128 by default = 3.2 s at 40 frames a second; 384 = 9.6 s in 3.0a) so the
network learns what is worth remembering (where the opponent went, when an item was taken).
League: in half of the matches both players are the current policy; in the other half the second player is
a frozen snapshot of an earlier version (a new snapshot every --snapshot-min minutes, the last 8 kept). Only
the current policy's players are trained on.
Uses the GPU when PyTorch has CUDA (the simulator itself always runs on CPU workers).
Logs to data/sim_runs/<run>/metrics.jsonl; saves policy.pt (+ snapshots/).
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DT_MIN = 0.025 / 60.0


def wv_pack(env, pre, info, G):
    """(--win-value, WIN_SHADOW) per seat [n, 3] float32: this frame's shadow WIN_PAY, a cut (the seat's game ended, began,
    or its clock jumped: a new game in the same step), in a game after the frame"""
    g0, t0 = pre
    g1, t1 = env.game, env.g_tick
    cut_m = ((g0 > 0) != (g1 > 0)) | ((g0 > 0) & (t1 != t0 + 1))
    m_ = np.arange(env.n) // G
    ws_ = np.asarray(info.get("win_shadow", np.zeros(env.n, np.float32)), np.float32)
    return np.stack([ws_, cut_m[m_].astype(np.float32), (g1 > 0)[m_].astype(np.float32)], 1)


def target_ok(env, E_):
    """(2.1f, the outlook's trial trips) [len(INTENTS)] bool: the targets this simulator's map has: "nothing"; an item or a holding place with
    a route goal (intent_gi >= 0); the enemy where the simulator has him as a target (EN_ON). None: an older simulator without them"""
    its_ = getattr(E_, "INTENTS", None)
    gi_ = getattr(env, "intent_gi", None)
    if its_ is None or gi_ is None:
        return None
    ok_ = np.zeros(len(its_), bool)
    ok_[0] = True
    for k_ in range(1, len(its_)):
        if k_ == int(getattr(E_, "EN_INTENT", -1)):
            ok_[k_] = bool(getattr(E_, "EN_ON", False))
        else:
            ok_[k_] = k_ < len(gi_) and int(gi_[k_]) >= 0
    return ok_


def o22_pack(env):
    """(2.2a, --out22) per seat after a step [n, 8] float32 (sim/tracker.py O22): his health and armor (the truth: the facts' and the
    tracker's labels, and the enemy's from his row), the enemy's stack as the simulator's rule believes it (EN_STACK's es_h, es_a: the
    yardstick), the seconds since he last saw or heard the enemy, his target reached or taken, the judge's change in his win chance without
    the items (the hands' win part) and with them (JUDGE_ITEMS: the head's win_raw). A read of the simulator's own numbers: nothing changes"""
    n = env.n
    ar = np.arange(n)
    out = np.zeros((n, 8), np.float32)
    out[:, 0], out[:, 1] = np.asarray(env.hp[:n], np.float32), np.asarray(env.armor[:n], np.float32)
    es_h, es_a = getattr(env, "es_h", None), getattr(env, "es_a", None)
    if es_h is not None and es_h.ndim == 2 and es_h.shape[0] >= n:
        so_ = (ar ^ 1) % es_h.shape[1]
        out[:, 2], out[:, 3] = es_h[ar, so_], es_a[ar, so_]
    st_ = getattr(env, "seen_t", None)
    if st_ is not None:
        out[:, 4] = np.asarray(st_[:n], np.float32)
    if hasattr(env, "intent_arr"):
        out[:, 5] = (env.intent_done[:n] | env.intent_arr[:n]).astype(np.float32)
    wb_ = getattr(env, "wb_raw", None)
    wh_ = getattr(env, "wh_raw", None) if getattr(env, "ji_P", None) is not None else wb_
    if wb_ is not None and len(wb_) >= n:
        out[:, 6] = np.asarray(wb_, np.float32)[:n]
    if wh_ is not None and len(wh_) >= n:
        out[:, 7] = np.asarray(wh_, np.float32)[:n]
    return out


def worker(remote, bsp, matches, seed, nav, loadout, item_reward, drill_p, drill_weapons, react_frames, kind_p, bot_p,
           teacher, lab_courses, lab_p, loadout_p, lab_items_p, lab_gun_p=0.0, dmg_taken_w=2.0, no_walk=False, arena_len=30.0, arena_full=0.5,
           env_module="duel_env", group=2, intent_seek=0.0, item_loss=0.5, stack_p=0.0, near_item_p=0.0, move_only=False):
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, HERE)
    import importlib
    E_ = importlib.import_module(env_module)
    DuelEnv, WEAPONS_ = E_.DuelEnv, E_.WEAPONS
    env = DuelEnv(bsp, n_matches=matches, seed=seed, nav=nav, close_p=1.0, loadout=loadout, teacher=teacher,
                  **(dict(group=group) if group != 2 else {}))
    G = group
    env.item_reward = item_reward
    env.item_seek = float(os.environ.get("ITEM_SEEK", "0"))  # reward per second of travel gained toward a big item he can use
    env.intent_seek, env.item_loss = intent_seek, item_loss
    env.stack_p, env.near_item_p = stack_p, near_item_p
    env.drill_p = drill_p
    env.react_frames = react_frames[0]
    env.acquire_frames = react_frames[1]
    env.kind_p = kind_p
    if env.lab is not None:                                  # the test map: movement courses only (for now)
        env.lab_p = lab_p
        keys_ = [C["key"] for C in env.courses]             # a course named twice gets twice the time
        env.lab_course_ids = [keys_.index(n_) for n_ in lab_courses if n_ in keys_] or env.lab_course_ids
    env.bot_p = bot_p
    if loadout_p:
        env.loadout_p = loadout_p
    env.lab_items_p = lab_items_p
    env.lab_gun_p = lab_gun_p
    env.dmg_taken_w = dmg_taken_w
    env.no_walk = no_walk
    env.arena_len, env.arena_full_p = arena_len, arena_full
    env.arena_sets = [tuple(WEAPONS_.index(x) for x in s_.split(",")) for s_ in os.environ["ARENA_SETS"].split(";")]
    env.arena_rooms = tuple({"box": 1, "env": 2, "yard": 3}[x] for x in os.environ["ARENA_ROOMS"].split(","))
    env.arena_stack = False
    env.sg_spawn = os.environ.get("NO_SG_SPAWN") != "1"   # set NO_SG_SPAWN=1: the shotgun only comes from pickups
    WEAPONS = WEAPONS_
    env.drill_weapons = tuple(WEAPONS.index(w) for w in drill_weapons.split(","))
    if hasattr(env, "teach_runs"):                           # (--teacher-skip: the key labels of this map's runs)
        m_ = os.path.splitext(os.path.basename(bsp))[0]
        skip_ = (os.environ.get("TEACHER_SKIP") or "").split(",")
        env.teach_runs = "none" if m_ in skip_ else ("jump" if m_ + ":item" in skip_ else "all")
    if hasattr(env, "count_even"):
        env.count_even = not move_only                       # the jump counters: his seats only (in a move-only simulator every seat)
    if hasattr(env, "legs_keep_who") and not move_only:      # (LEGS_KEEP) stretches are withheld from his seats only: the odd seats of the
        i_ = np.arange(env.n)                                # second half of a simulator's players are the league's, an older self who
        env.legs_keep_who = ~((i_ >= env.n // 2) & (i_ % G % 2 == 1))      # keeps his legs (and is never learnt from)
    if hasattr(env, "rc_mine") and not move_only:            # (2.3b, RACE_B) the races' log: the league's seats (the odd seats of the second half) are
        i_ = np.arange(env.n)                                # not his; his reference times are made from his own rows only
        env.rc_mine = ~((i_ >= env.n // 2) & (i_ % G % 2 == 1))
    if move_only:                                            # a map he only learns to move on (--move-maps): every round an item
        if env.lab is not None:                              # testlab: movement courses only
            env.lab_p = (0.0, 1.0)
        else:
            pj_ = env.jump_run_p if getattr(env, "jump_tries", None) else 0.0   # run or a jump run, in the shares they have in the run
            pr_ = env.rj_run_p if getattr(env, "rj_live", False) else 0.0       # (RJ_RUN_P: or a rocket jump run)
            assert env.item_run_p > 0 and env.route is not None, "--move-maps needs ITEM_RUN_P and the map's walking map"
            if pr_ > 0:
                env.item_run_p, env.rj_run_p = env.item_run_p / (env.item_run_p + pj_ + pr_), pr_ / (env.item_run_p + pj_ + pr_)
                env.jump_run_p, env.collect_fight_p = 1.0 - env.item_run_p - env.rj_run_p, 0.0
            else:
                env.item_run_p = env.item_run_p / (env.item_run_p + pj_)
                env.jump_run_p, env.collect_fight_p = 1.0 - env.item_run_p, 0.0
    env.round_t[:] = 1e9                                     # every round starts anew at the first step: until 2026-10-08 the
    env._teach_update()                                      # first round after a (re)start was played with every weapon at spawn
    ls_check_shares(E_, "worker start", os.environ.get)      # (fix 2026-12-05) the round mix as the trainer derives it = the simulator's
    legs_in = bool(getattr(E_, "LEGS_IN", False))            # (LEGS_IN, B-253) his legs' inputs go to the branch of his network
    remote.send((env.observe(), env.teach.copy(), env.aux() if hasattr(env, "aux") else None,        # (--aux) the truth of the first frame
                 None,         # (--hand-teach) the first frame's label (none yet)
                 env.legs_prep() if legs_in else None,      # (LEGS_IN) the movement network's inputs of the frame about to be played
                 sorted(set(E_.INTENTS.index(l_) for l_ in (getattr(env, "route_goal", None) or ())     # (--item-floor) the map's big items
                            if l_ in E_.INTENTS and 1 <= E_.INTENTS.index(l_) <= 7)),                     # as intentions (MH .. YA2)
                 target_ok(env, E_),                                                                    # (2.1f) the targets this map has
                 None))                           # (2.4a) weapon timing & range inputs
    OUT_WR = os.environ.get("OUT_WINRAW") == "1"             # (2.1f, --outlook) each seat's win_raw a frame (the stream --head2-pay win pays)
    O22_ = os.environ.get("O22") == "1"                      # (2.2a, --out22) each seat's o22_pack() a frame; the description's numbers at a tick
    FG22_ = os.environ.get("FG22") == "1"                    # (2.2b, --fight22) the fight options' numbers at a tick; each seat's fight state and
    NR23_ = os.environ.get("NR23") == "1"                    # (2.3c, --near23) the nearby rows at a keep reading, the bound place a frame
    VIA24_ = os.environ.get("VIA24_PIPE") == "1"             # (2.4b, --via24) the via24 candidate pack at a keep reading, via_in before step
    if FG22_:                                                # his pay by part a frame; o22_pack() a frame
        import fight22 as fight22_w
    if O22_:
        import desc22 as desc22_w
    last = {k: np.copy(v) for k, v in env.stats.items()}
    tw_ = dict(step=0.0, legs_prep=0.0, send=0.0, idle=0.0, frames=0)      # (time.rollout_parts) this worker's seconds, since the last "times"
    t_idle = time.perf_counter()
    LSD = None        # (live_settings.env) LIVE_DEBUG=1: this worker's prints
    BR_ = None                                               # (2.1, --branch) a hold's countdown (sim/branch.py); None: no hold is on
    IW_ = False                                              # (2.1, --ins) the candidates of the next reading are wanted after this step
    INS_W = bool(getattr(E_, "INSTR", False))                # (2.1) the simulator has the instruction (off: nothing of it runs here)
    SHM_W = None                                             # (train-perf, --shm-rollout) attached ShmRollout view for this worker
    w_agg = {}                                               # ... scalar delta sums accumulated locally per rollout
    w_trips = []                                             # ... way_trips accumulated locally per rollout
    while True:
        cmd, data = remote.recv()
        t_got = time.perf_counter()
        tw_["idle"] += t_got - t_idle                        # (waiting for the trainer: its network, the other workers)
        if cmd == "shm_init":
            from shm_rollout import ShmRollout as _ShmRollout
            SHM_W = _ShmRollout.attach(data[0], data[1])
            w_agg, w_trips = {}, []
            remote.send(True)
            t_idle = time.perf_counter()
            continue
        if cmd in ("step", "shm_step"):
            is_shm = (cmd == "shm_step")
            want_ = False                                    # (1.7, COMBAT) the order's candidates after this step (a tick's frame)
            if is_shm:
                want_, _has_lgn, _has_btok, _has_bfut, _has_fsn, _has_via = data
                if _has_via:
                    env.via_in(SHM_W.in_slice("via_ch"), SHM_W.in_slice("via_mk"))
                if _has_fsn:
                    env.fg_score = np.array(SHM_W.in_slice("fsn"), np.float32, copy=True)
                if _has_btok:
                    _bd = dict(bel=SHM_W.in_slice("btok_bel"), ok=SHM_W.in_slice("btok_ok"),
                               band=SHM_W.in_slice("btok_band"), ztop=SHM_W.in_slice("btok_ztop"))
                    if _has_bfut and SHM_W.has_in("btok_fut"):
                        _bd["fut"] = SHM_W.in_slice("btok_fut")
                    env.brain_in(_bd)
                if _has_lgn:
                    env.legs_lg = SHM_W.in_slice("lgn")
                data = SHM_W.in_slice("act")
            elif isinstance(data, tuple):                    # (the actions; LEGS_IN: the branch's logits [players, 17]; v0.4.2a, --rule-fade
                if len(data) >= 4:                           # with BRAIN_READ: the brain's answer of this frame; 1.7: want_)
                    want_ = bool(data[3])
                if len(data) >= 6 and data[5] is not None:   # (2.4b) via24 choices (vchoice, mask) applied before step
                    env.via_in(*data[5])
                if len(data) >= 5 and data[4] is not None:   # (2.2b) the fight network's four scores of each seat (the hands' inputs)
                    env.fg_score = np.asarray(data[4], np.float32)
                if len(data) >= 3 and data[2] is not None:
                    env.brain_in(data[2])
                if len(data) >= 2 and data[1] is not None:
                    env.legs_lg = data[1]
                data = data[0]
            wv_pre = ((env.game.copy(), env.g_tick.copy()) if getattr(env, "ws_tab", None) is not None else None)   # (--win-value)
            obs, rew, done, info = env.step(data)
            if LSD is not None:                              # (LIVE_DEBUG=1) the matches begun since the last live settings
                ls_debug_step(LSD, env, done)
            t_st = time.perf_counter()
            tw_["step"] += t_st - t_got
            tw_["frames"] += 1
            delta = {k: env.stats[k] - last.get(k, 0) for k in env.stats}     # (a counter that begins in a running simulator: HOP_CHAIN by live.json)
            last = {k: np.copy(v) for k, v in env.stats.items()}
            s = env.state
            delta["air_fast"] = int(((np.hypot(s[:, 3], s[:, 4]) > 330) & (s[:, 6] < 0.5)).sum())
            delta["visible"] = int(env.visible.sum())
            delta["players"] = env.n
            if hasattr(env, "intent_arr"):                   # (2.1c, --held) per seat: his target ended (reached and not an arrival, gone, a spawn):
                n_ = env.n                                   # the next reading is forced (a list: per seat, not summed)
                delta["trip_end"] = [((env.intent_done[:n_] & ~env.intent_arr[:n_]) | env.intent_gone[:n_] | env.intent_new[:n_]).astype(bool)]
            if OUT_WR:                                       # (2.1f, --outlook) per seat: the win judge's change in his win chance this frame, as
                n_ = env.n                                   # the simulator's aux column win_raw makes it (a list: per seat, not summed; zeros
                wsrc_ = getattr(env, "wh_raw", None) if getattr(env, "ji_P", None) is not None else getattr(env, "wb_raw", None)   # without a judge)
                delta["win_raw"] = [np.asarray(wsrc_, np.float32)[:n_].copy() if wsrc_ is not None and len(wsrc_) >= n_ else np.zeros(n_, np.float32)]
            if O22_ or FG22_:                                # (2.2a) per seat (a list: not summed)
                delta["o22"] = [o22_pack(env)]
            if FG22_:                                        # (2.2b) per seat (lists: not summed): the fight state; his pay by part; at a tick
                delta["fg"] = [env.fg_state()]               # the fight options' numbers for the coming reading
                delta["pay4"] = [fight22_w.pay_parts(E_, info)]
                if want_:
                    delta["fgf"] = [fight22_w.pack(env)]
            if NR23_:                                        # (2.3c, --near23) per seat (lists: not summed): the bound place (-1: none) a frame;
                n_ = env.n                                   # the rows for the coming keep reading (made now, held by the simulator: a choice binds by them)
                delta["nrb"] = [np.asarray(env.near_c[:n_], np.int16).copy() if getattr(env, "nr_n", -1) == n_ else np.full(n_, -1, np.int16)]
                if want_:
                    delta["near"] = [env.near_pack(refresh=True)]
            if VIA24_ and want_:                             # (2.4b, --via24) corridor via-point candidates for the coming keep reading
                delta["via_pack"] = [env.via_pack(refresh=True)]
            delta["way_trips"] = list(getattr(env, "way_trips", ()))      # (WAYS) this step's trips between two places: [from, to, 16 points]
            rv_ = np.zeros(env.n, np.int8)
            rq_ = np.repeat(env.rdr_m, env.n // env.M)[:env.n]    # next frame played): 1 his seat in a rail drill, 2 the drill's target's seat, 0 neither
            rv_ = np.where(np.asarray(env.rdr_on[:env.n], bool), 1, np.where(rq_, 2, 0)).astype(np.int8)
            delta["rdr"] = [rv_.astype(np.int8)]
            # frags scored by even (learner) players and by odd players, for learner-vs-snapshot win tracking
            ev = info["events"]
            delta["kills_even"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 0)
            delta["kills_odd"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 1)
            # (B-247) the league count behind vs_snapshot_kill_share / vs_anchor_kill_share: kills in one-against-one normal
            # rounds and whole games only (a drill's kill is aim alone; in a group of three two seats of three are his), and
            # even so a hint, not a check: 9.6-second slices against one opponent network an update
            hint_kill = [e for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and G == 2 and int(env.kind[e["killer"] // G]) == 0]
            delta["match_of_kill"] = [e["killer"] // G for e in hint_kill]
            delta["even_kill"] = [e["killer"] % G % 2 == 0 for e in hint_kill]
            wr_ = getattr(env, "wb_raw", None)               # (1.4b, the league table) his win chance gained in the league's games
            if wr_ is not None and len(wr_) == env.n and G == 2:     # (the judge's win part at G = 1; his even seats of the second half)
                s_ = np.arange(env.n)
                delta["league_win"] = float(wr_[(s_ >= env.n // 2) & (s_ % 2 == 0) & (env.kind[s_ // G] == 0)].sum())
            if INS_W and getattr(env, "ins_drill", None) is not None and env.ins_drill.any():   # (2.1a) the drills: the drilled seats' frames by the
                st_ = env.ins_st[:env.n][env.ins_drill[:env.n]]                                # instruction's state (on the way, doing, done, failed)
                delta["idr_n"], delta["idr_doing"], delta["idr_done"], delta["idr_failed"] = (
                    float(len(st_)), float((st_ == E_.INS_DOING).sum()), float((st_ == E_.INS_DONE).sum()), float((st_ == E_.INS_FAILED).sum()))
            fp_ = env.stats.get("follow") if INS_W else None  # (1.9a, FOLLOW_PAY) seat-frames under an instruction, those "doing", the pay
            if fp_ is not None and fp_[0] > 0:
                delta["fol_n"], delta["fol_doing"], delta["fol_pay"] = (float(x_) for x_ in fp_)
                env.stats["follow"] = np.zeros(3)
            if getattr(env, "ji_P", None) is not None and getattr(env, "wh_raw", None) is not None:   # (1.9a, JUDGE_ITEMS) the head's stream
                gs_ = np.nonzero(env.wb_gm[:env.n])[0]                   # against the judge without the items, on the game seats of this frame
                if len(gs_):
                    delta["ji_n"], delta["ji_d"], delta["ji_h"], delta["ji_w"] = (float(len(gs_)), float(np.abs(env.wh_raw[gs_] - env.wb_raw[gs_]).sum()),
                                                                              float(np.abs(env.wh_raw[gs_]).sum()), float(np.abs(env.wb_raw[gs_]).sum()))
            if INS_W and getattr(env, "ins_norow", None) is not None and env.ins_norow[0] > 0:      # (2.1a, INS_NO_NONE) the readings since the last step
                delta["inr_n"], delta["inr_0"], delta["inr_map"] = (float(x_) for x_ in env.ins_norow)
                env.ins_norow = np.zeros(3, np.float64)
            delta["key_set"] = [np.asarray(env.key_set, np.int16)]
            lx_ = env.legs_prep() if legs_in else None       # (LEGS_IN) the movement network's inputs of the next frame
            t_lp = time.perf_counter()
            tw_["legs_prep"] += t_lp - t_st
            il_, it_ = env.intent_live.copy(), env.intent_teach.copy()
            kl_ = env.keep_live.copy() if hasattr(env, "keep_live") else None
            if INS_W:                                        # (2.1, INSTR) a seat under an instruction: the target it drew was not played
                import branch as branch_i
                branch_i.worker_mask(env, il_, it_, kl_)
            if BR_ is not None:                              # (2.1, --branch) a forced seat's target and keep choice were not his own
                import branch as branch_w
                BR_ = branch_w.worker_after(BR_, env, il_, it_, kl_)
            if is_shm:
                SHM_W.put_out("obs", obs)
                SHM_W.put_out("rew", rew)
                SHM_W.put_out("done", done)
                SHM_W.put_out("script", env.script > 0)
                SHM_W.put_out("teach", env.teach)
                SHM_W.put_out("il", il_)
                SHM_W.put_out("it", it_)
                SHM_W.put_out("key_dec", (env.key_dec if getattr(env, "je_rng", None) is None else (env.key_dec + 2 * env.key_jump).astype(np.int8))
                              if hasattr(env, "key_dec") else np.ones(env.n, np.int8))
                SHM_W.put_out("legs_live", env.legs_live if hasattr(env, "legs_live") else None)
                SHM_W.put_out("legs_on", env.legs_on if hasattr(env, "legs_on") else None)
                SHM_W.put_out("r_long", info.get("r_long"))
                if SHM_W.has_out("aux"):
                    SHM_W.put_out("aux", info.get("aux"))
                if SHM_W.has_out("legs_lab"):
                    SHM_W.put_out("legs_lab", np.concatenate([info["legs_lab"], info["legs_held"][:, None]], 1).astype(np.int8) if "legs_lab" in info else None)
                if SHM_W.has_out("hand_lab"):
                    SHM_W.put_out("hand_lab", info["hand_lab"].astype(np.float16) if "hand_lab" in info else None)
                if SHM_W.has_out("legs_x"):
                    SHM_W.put_out("legs_x", lx_)
                if SHM_W.has_out("legs_raw"):
                    SHM_W.put_out("legs_raw", np.asarray(env.legs_raw, np.int8) if (legs_in and getattr(env, "legs_raw", None) is not None and len(env.legs_raw) == env.n) else np.full((env.n, 4), -1, np.int8))
                SHM_W.put_out("solo_now", env.solo_now if getattr(env, "solo_now", None) is not None else None)
                if SHM_W.has_out("rj_lab"):
                    SHM_W.put_out("rj_lab", info.get("rj_lab"))
                if SHM_W.has_out("rj_copy"):
                    SHM_W.put_out("rj_copy", info.get("rj_copy"))
                if SHM_W.has_out("wv_pack"):
                    SHM_W.put_out("wv_pack", wv_pack(env, wv_pre, info, G) if wv_pre is not None else None)
                if SHM_W.has_out("win_blend"):
                    SHM_W.put_out("win_blend", ((1.0 - float(E_.WIN_W)) * info["win_blend"][:, 1] + info["win_blend"][:, 2]).astype(np.float32) if "win_blend" in info else rew)
                if SHM_W.has_out("kl"):
                    SHM_W.put_out("kl", kl_)
                if SHM_W.has_out("kf"):
                    SHM_W.put_out("kf", env.keep_feat() if hasattr(env, "keep_feat") else None)
                if SHM_W.has_out("cmb_live"):
                    SHM_W.put_out("cmb_live", (env.cmb_live.astype(np.int8) + env.cmb_over.astype(np.int8)) if getattr(env, "cmb_live", None) is not None else None)
                if SHM_W.has_out("way_live"):
                    SHM_W.put_out("way_live", env.way_live if getattr(env, "way_live", None) is not None else None)
                for _dk in ("trip_end", "win_raw", "o22", "fg", "pay4", "nrb", "w24", "rdr", "ins_bind", "key_set"):
                    if _dk in delta and SHM_W.has_out("d_" + _dk):
                        SHM_W.put_out("d_" + _dk, delta[_dk][0])
                for _k, _v in delta.items():
                    if not isinstance(_v, list):
                        w_agg[_k] = w_agg.get(_k, 0) + _v
                if delta.get("way_trips"):
                    w_trips.extend(delta["way_trips"])
                extra_ = {}
                if delta["match_of_kill"]:
                    extra_["kills"] = (delta["match_of_kill"], delta["even_kill"])
                if want_:
                    for _tk in ("fgf", "near", "via_pack"):
                        if _tk in delta:
                            extra_[_tk] = delta[_tk][0]
                    if O22_ or getattr(E_, "COMBAT", False):
                        extra_["ox"] = (tuple(v_.astype(np.float16) for v_ in env.order_feat()) if not O22_ else
                                        (desc22_w.env_ox(env)))
                if IW_:
                    extra_["ix"] = branch_i.worker_feat(env)
                remote.send(extra_ if extra_ else None)
            else:
                remote.send((obs, rew, done, delta, env.script > 0, env.teach.copy(), il_, it_,
                             (env.key_dec.copy() if getattr(env, "je_rng", None) is None else (env.key_dec + 2 * env.key_jump).astype(np.int8))   # (JUMP_EVERY: 2 = the
                             if hasattr(env, "key_dec") else np.ones(env.n, bool),                               # jump alone was read)
                             env.legs_live.copy() if hasattr(env, "legs_live") else np.zeros(env.n, bool),      # (LEGS) the switch was read,
                             env.legs_on.copy() if hasattr(env, "legs_on") else np.zeros(env.n, bool),          # his legs moved him
                             np.asarray(info.get("r_long", np.zeros(env.n, np.float32)), np.float32),           # (v0.2) the part of this frame's pay that is for items and stack
                             info.get("aux"),                                                                   # (--aux) the truth the lesson's labels are made of (None: an older simulator)
                             (np.concatenate([info["legs_lab"], info["legs_held"][:, None]], 1).astype(np.int8)    # (--legs-teach) his legs' four choices
                              if "legs_lab" in info else None),                                               # (-1: no label), the stretch withheld; None: the simulator gives none
                             (info["hand_lab"].astype(np.float16) if "hand_lab" in info else None),            # (--hand-teach) the target of his NEXT reading of the weapon key (zeros: none)
                             lx_,                                                                               # (LEGS_IN) the movement network's inputs of the next frame
                             (np.asarray(env.legs_raw, np.int8) if legs_in and getattr(env, "legs_raw", None) is not None    # (--legs-learn) the branch's own draws
                              and len(env.legs_raw) == env.n else (np.full((env.n, 4), -1, np.int8) if legs_in else None)),  # of this frame (-1: none)
                             (env.solo_now.copy() if getattr(env, "solo_now", None) is not None else np.zeros(env.n, bool)),    # (SOLO_SELF) in his runs
                             (info["rj_lab"] if "rj_lab" in info else None),                                     # (--rj-teach) "jump and fire now" for his NEXT frame
                             (info["rj_copy"] if "rj_copy" in info else None),                                   # (--rj-copy) the runner's choices for his NEXT frame
                             (wv_pack(env, wv_pre, info, G) if wv_pre is not None else None),
                             (((1.0 - float(E_.WIN_W)) * info["win_blend"][:, 1] + info["win_blend"][:, 2]).astype(np.float32)   # (--head2-pay combat_win) combat plus the win part
                              if "win_blend" in info else None),                   # (--win-value) shadow pay, cut, in a game
                             kl_,                                                                               # (1.4c) the readings his keep choice decided
                             (env.keep_feat() if hasattr(env, "keep_feat") else None),                          # (1.4c) what it reads on the next frame
                             ((env.cmb_live.astype(np.int8) + env.cmb_over.astype(np.int8))                       # (1.7) the readings the combat order counted
                              if getattr(env, "cmb_live", None) is not None else None),                          # at: 1 the target as chosen, 2 a new kind
                             ((tuple(v_.astype(np.float16) for v_ in env.order_feat()) if not O22_ else
                               (desc22_w.env_ox(env))) if (want_ and (O22_ or getattr(E_, "COMBAT", False))) else None),     # (1.7) the candidates for the next reading (2.2a: + his weapons, his weapon)
                             (env.way_live.copy() if getattr(env, "way_live", None) is not None else None))     # (1.7, WAYS) the readings his way counted at
                            + ((branch_i.worker_feat(env),) if IW_ else ()))                                   # (2.1, --ins) the next reading's candidates (the last field)
            IW_ = False
            tw_["send"] += time.perf_counter() - t_lp        # (the reply's pickling and the pipe)
        elif cmd == "brain_g":                               # (v0.4.2a, --rule-fade with BRAIN_READ) each seat's chance that a life
            env.set_brain_g(data)                            # begun from now on reads the brain's answer
            remote.send(True)
        elif cmd == "times":                                 # (time.rollout_parts) this worker's seconds since the last call, then anew
            if SHM_W is not None:
                remote.send(dict(tw_, w_agg=w_agg, w_trips=w_trips))
                w_agg, w_trips = {}, []
            else:
                remote.send(dict(tw_))
            tw_ = dict(step=0.0, legs_prep=0.0, send=0.0, idle=0.0, frames=0)
        elif cmd == "curriculum":
            env.close_p, env.round_len, env.dmg_reward, env.intent_seek = data
            remote.send(True)
        elif cmd == "live":                                  # (B-265, live.json) pay weights changed between two rollouts: the
            vals_, dtw_ = data                               # module's globals as an import with that environment makes them,
            now_ = E_.live_set(vals_)                        # and the damage-taken weight of this simulator
            if dtw_ is not None:
                env.dmg_taken_w = float(dtw_)
            remote.send(dict(now_, DMG_TAKEN_W=float(env.dmg_taken_w)))
        elif cmd == "live_settings":                         # (live_settings.env, the safe restart: see LS_SPEC) between two
            remote.send(ls_worker(E_, env, data, bsp, move_only, LSD))     # rollouts: the module's values as its import makes them
        elif cmd == "head_events":                           # (--head) the head's events since the last call, on its ticks (None: the
            remote.send(np.asarray(env.head_events(), np.float32) if hasattr(env, "head_events") else None)   # simulator has none: zeros)
        elif cmd == "spawns":                                # (2.1, --spawn-odds) once: the map's spawn points and their count
            import branch as branch_s
            remote.send(branch_s.worker_spawns(env, data))
        elif cmd == "instr":                                 # (2.1, --ins) before a step: the head's picks of this reading; no answer
            import branch as branch_i
            IW_ = branch_i.worker_instr(env, data)
        elif cmd == "branch":                                # (2.1, --branch) between two rollouts: the moments copied, the first choices forced
            import branch as branch_w
            BR_ = branch_w.worker_start(env, data)
            remote.send(True)
        elif cmd == "close":
            if SHM_W is not None:
                SHM_W.close()
            break
        t_idle = time.perf_counter()


def jump_far_rec(agg, agg_map):
    """(JUMP_FAR_P, v0.3.6) the jump runs' tries by start, near (standing, a second or two of way) and far (moving, 3 to 5 s
    of way): tries begun and over per try (an over may come in the update after its try began: a small count can read
    above 1), all maps and by map [near tries, near over, far tries, far over]"""
    def one_(v_):
        x_ = np.atleast_1d(v_.get("jump_far", np.zeros(4))).astype(np.float64)
        x_ = x_ if len(x_) == 4 else np.zeros(4)
        return x_
    a_ = one_(agg)
    return dict(near_tries=int(a_[0]), near_over=round(float(a_[1] / max(1.0, a_[0])), 3),
                far_tries=int(a_[2]), far_over=round(float(a_[3] / max(1.0, a_[2])), 3),
                by_map={m_: [int(x_[0]), round(float(x_[1] / max(1.0, x_[0])), 2), int(x_[2]), round(float(x_[3] / max(1.0, x_[2])), 2)]
                        for m_, x_ in ((m_, one_(v_)) for m_, v_ in agg_map.items()) if x_[0] + x_[2] > 0})


BRAIN_PFX = ("track.", "trackz.", "belief.", "ahead.")              # (v0.4.0) the brain's layers: the readout, its second part (--track-z), the belief
BRAIN_PFX = BRAIN_PFX + ("control.",)                               # (v0.4.3, --control) the readout "in control": a brain layer
BRAIN_PFX = BRAIN_PFX + ("passr.",)                                 # (1.7) the brain's pass readout: a brain layer
BRAIN_PFX = BRAIN_PFX + ("fight.",)                                 # (1.7b, --fight-odds) the brain's fight odds: a brain layer (its own Adam)
BRAIN_PFX = BRAIN_PFX + ("space.",)                                 # (2.0b, --space-read) the brain's readout "space": a brain layer (its own Adam)
LIVE_TRAINER = ("DMG_TAKEN_W", "DMG_REWARD", "INFO_PAY", "TRACK_W", "TRACK_TRUNK", "TRACK_Z_W", "BTOK_GATE_CAP", "BTOK_GATE_OPEN",
                "BELIEF_LR", "AHEAD_W", "RJ_TEACH_W", "FADE_CAP", "FADE_OPEN", "RJ_COPY_W",
                "INTENT_TEACH_W")   # (v0.4.3: a factor on the item rule's weight, its floor included: 0 silences it)   # (v0.4.2a: the rule fade's cap and its opening's minutes)     # (v0.4.1: the brain token's gate: its cap and its opening's minutes; the brain's rate; the ahead lesson's factor)     # (B-265) the trainer's own live names: --dmg-taken-w, --dmg-reward, --info-pay (v0.3.11), --track, --track-trunk (v0.3.11b: the readout's lesson and its share into his memory)
LIVE_TRAINER = LIVE_TRAINER + ("PFSP",)                            # (1.4b, --pfsp) matchmaking by difficulty: even (0) to full (1)
LIVE_TRAINER = LIVE_TRAINER + ("CONTROL_W",)                       # (v0.4.3, --control) a factor on the lesson "in control"   # (v0.4.2a: the rule fade's cap and its opening's minutes)     # (v0.4.1: the brain token's gate: its cap and its opening's minutes; the brain's rate; the ahead lesson's factor)     # (B-265) the trainer's own live names: --dmg-taken-w, --dmg-reward, --info-pay (v0.3.11), --track, --track-trunk (v0.3.11b: the readout's lesson and its share into his memory)
LIVE_TRAINER = LIVE_TRAINER + ("BRAIN_HUMAN_W",)                   # (brainppl, --brain-human) the people's lesson's weight beside self-play's
LIVE_TRAINER = LIVE_TRAINER + ("SFADE",)                           # (1.8, docs/design/INPUTS_CLEANUP.md change 7) the strategy inputs out of the hands: the
#                                                                   gate g of the rule fade's second group (the checkpoint's rule_fade["more"]): those
#                                                                   columns times (1 - g) in the hands; the head keeps reading them
LIVE_TRAINER = LIVE_TRAINER + ("BRAIN_FADE",)                      # (v0.6.1b, --brain-fade) the old belief's columns out of the brain: its gate g
LIVE_TRAINER = LIVE_TRAINER + ("ADV_PAY_REF",)                     # (v0.6.1c, --adv-pay-ref above 0 at the start) the advantages' target pay size

LIVE_TRAINER = LIVE_TRAINER + ("VALUE_WARM",)                      # (v0.6.1, --value-warm) the critic's warm-up: the next N updates learn the value outputs only
LIVE_TRAINER = LIVE_TRAINER + ("WIN_VALUE_W",)                     # (v0.4.3, --win-value) a factor on the shadow win value's rate
LIVE_TRAINER = LIVE_TRAINER + ("ITEM_FLOOR", "ITEM_FLOOR_W")          # (2026-10-25, --item-floor) the floor on his item intentions by map, its weight
LIVE_TRAINER = LIVE_TRAINER + ("H2_GATE_CAP", "H2_GATE_OPEN", "H2_PG", "H2_PLAN_GRAD", "H2_MIX", "H2_COPY", "INTENT_SEEK_W", "H2_L2")    # (v0.4.3, --head2) the strategy head's gate: its cap and its opening's minutes; its own lesson's factor; the plan's gradient into it
LIVE_TRAINER = LIVE_TRAINER + ("KEEP_G",)                          # (1.4c) the share of his readings the keep choice decides (the rest: the lock rule)
LIVE_TRAINER = LIVE_TRAINER + ("HELD_G",)                          # (2.1c, --held) the share of his trips whose target is the held draw (the rest: the lock rule)
LIVE_TRAINER = LIVE_TRAINER + ("ORD_GATE",)                      # (1.7) the order's attention token's gate (shut -30 .. open 0; never lowered)
LIVE_TRAINER = LIVE_TRAINER + ("FIGHT_W", "H2_OPG", "ORD_KL")              # (1.7b) the fight odds' lesson, the order's share of the head's term, its KL
LIVE_TRAINER = LIVE_TRAINER + ("CMB_G", "FADD", "PADD", "PASS_W", "H2_FPG")   # (1.7) the combat order's share, the fire push's add, the pointer's
#                                                                    adds' share on the targets and the ways, the brain's pass lesson, the fire key's credit
LIVE_TRAINER = LIVE_TRAINER + ("INS_GATE",)                        # (2.1a) the instruction's attention token's gate (shut -30 .. open 0; never lowered)
LIVE_RANGE = {"ORD_GATE": (-30.0, 0.0), "INS_GATE": (-30.0, 0.0)}   # (1.7a's false start, 11-05) a live name whose values are not 0 or more; every other: 0 .. inf.
#   The order's gate (shut -30, open 0) was refused as negative by the rule for every name, and the refusal took the whole file
#   with it: 1.7a trained 14 updates on its command's start values instead of 1.6a's end dials. A refused file at the start now
#   stops the trainer before its first rollout (LIVE_FIRST), and every read is written to <run>/live_status.json for the ramp.
LIVE_TRAINER = LIVE_TRAINER + ("H2_WPG", "HABIT_P")                 # (1.5a) the weapon key's credit on the head's clock; the league seats' weapon habits
LIVE_TRAINER = LIVE_TRAINER + ("WRULE_P",)                          # (1.7c) the share of lives under the pros' weapon table (--wrule)
LIVE_TRAINER = LIVE_TRAINER + ("SPACE_W",)                          # (2.0b) the lesson of the readout "space" (--space-read)
LIVE_TRAINER = LIVE_TRAINER + ("MAP_SENSE_W", "MAP_SENSE_PULL", "APPRAISE_W", "BRANCH_P")   # (2.1) factors on the map sense's and the
#   appraisals' lessons (0 stops one), the pull of the map sense's corrections toward zero, the share of the self-play matches a
#   rollout's frozen moments are copied into (--map-sense, --appraise, --branch)
LIVE_RANGE["BRANCH_P"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("INS_G", "INS_TEACH", "H2_INS_PG", "INS_TEMP", "INS_ENT")   # (2.1, --ins) the share of seats whose instruction is the
LIVE_RANGE["INS_G"] = (0.0, 1.0)                             # head's; the lesson toward the appraisals' order; the game's pay on its choice;
LIVE_RANGE["H2_INS_PG"] = (0.0, 1.0)                         # the lesson's temperature; the rows' entropy bonus
LIVE_RANGE["INS_TEMP"] = (0.01, 100.0)
LIVE_RANGE["INS_TEACH"] = (0.0, 100.0)
LIVE_RANGE["INS_ENT"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("INS_COPY",)                # (1.9a, --ins-copy) the copy lesson: the scorer taught toward his old head's target
LIVE_RANGE["INS_COPY"] = (0.0, 100.0)                       # and the weapon in his hand (0 stops it)
LIVE_TRAINER = LIVE_TRAINER + ("KNOWN_W", "SPAWN_W")         # (2.1, --known-odds, --spawn-odds) a factor on each of the brain's two new lessons
LIVE_RANGE["KNOWN_W"] = (0.0, 100.0)
LIVE_RANGE["SPAWN_W"] = (0.0, 100.0)
LIVE_TRAINER = LIVE_TRAINER + ("BRANCH_LONG_P", "INS_LONG_W")       # (2.1, --branch-long) the share of a rollout's branches read over the long
LIVE_RANGE["BRANCH_LONG_P"] = (0.0, 1.0)                     # window; the long window's share of the lesson's target
LIVE_RANGE["INS_LONG_W"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("KEEPQ_G", "KEEP_TEACH", "STAY_W", "BRANCH_ZONE_P")   # (2.1, owner 11-14: the lock's replacement) the share of
LIVE_RANGE["HELD_G"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("NEAR_ROWS",)                       # (2.3c, --near23) the nearby rows' share: 0 masked out, 1 open
LIVE_RANGE["NEAR_ROWS"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("PULL_G",)                          # (2.1d, --pull) the pull's strength: PULL_G x log(the plan's odds) on his target scores
LIVE_RANGE["PULL_G"] = (0.0, 5.0)
LIVE_TRAINER = LIVE_TRAINER + ("SLOW_MIX", "SLOW_BACK", "SLOW_PICK")   # (2.1e, --slow-half) the pull's source mix (0: the fast plan, 1: the picked slow
LIVE_RANGE["SLOW_MIX"] = (0.0, 1.0)                                    # half), the read-back's gate, the half that plays (0, 1, 2: a whole number)
LIVE_RANGE["SLOW_BACK"] = (0.0, 1.0)
LIVE_RANGE["SLOW_PICK"] = (0.0, 2.0)
LIVE_INT = ("SLOW_PICK",)                                    # (live names whose value must be a whole number: anything else refuses the file)
LIVE_TRAINER = LIVE_TRAINER + ("OUT_G", "OUT_PICK", "OUT_TRIAL")     # (2.1f, --outlook) the outlook's term's strength, the kind that plays (a whole
LIVE_RANGE["OUT_G"] = (0.0, 20.0)                                    # number: an index of the file's kinds), the share of his new draws on a held
LIVE_RANGE["OUT_PICK"] = (0.0, 6.0)                                  # trip that are trial trips (2.2a: seven kinds, 0 .. 6)
LIVE_RANGE["OUT_TRIAL"] = (0.0, 0.2)
LIVE_INT = LIVE_INT + ("OUT_PICK",)
LIVE_TRAINER = LIVE_TRAINER + ("OUT_SRC",)                           # (2.2a, --out22) which outlook's term plays: 0 the built one (17 outputs), 1 "desc"
LIVE_TRAINER = LIVE_TRAINER + ("FGT_G", "FGT_W", "PRACTICE_P", "FGT_BIAS", "H2_WADD", "FGT_GATE")   # (2.2b, --fight22) the share of his new trips
LIVE_RANGE["FGT_G"] = (0.0, 1.0)                                     # whose list has the fight options; their weapon scores' factor; the chance of a
LIVE_RANGE["FGT_W"] = (0.0, 5.0)                                     # practice trip; the one number on the four scores (applied once a new value comes,
LIVE_RANGE["PRACTICE_P"] = (0.0, 0.3)                                # then learnt); the item picker's weapon push; the hands' new token's gate
LIVE_RANGE["FGT_BIAS"] = (-30.0, 30.0)
LIVE_RANGE["H2_WADD"] = (0.0, 1.0)
LIVE_RANGE["FGT_GATE"] = (-30.0, 0.0)
LIVE_RANGE["OUT_SRC"] = (0.0, 1.0)
LIVE_INT = LIVE_INT + ("OUT_SRC",)
LIVE_TRAINER = LIVE_TRAINER + ("LEV_G",)                             # (2.2c, --lever) the lever's share: x the fight network's one number on "the enemy"
LIVE_RANGE["LEV_G"] = (0.0, 1.0)
LIVE_RANGE["CONTEST_W"] = (0.0, 1.0)                                 # (2.2c, the simulator's CONTEST and RAIL_CHAIN) the contest pay's share, the free
LIVE_RANGE["CEDE_W"] = (0.0, 0.5)                                    # pickup's charge; the rail's pickup and long-line pays; the far rail's pay
LIVE_RANGE["RAIL_PICK_PAY"] = (0.0, 1.0)
LIVE_RANGE["RAIL_LINE_PAY"] = (0.0, 1.0)
LIVE_RANGE["RAIL_FAR_PAY"] = (0.0, 1.0)
LIVE_RANGE["RDRILL_P"] = (0.0, 0.5)                                  # (2.2e, the simulator's RDRILL) the rail drill's share of the playing time
LIVE_RANGE["RACE_P"] = (0.0, 0.6)                                    # (2.3a, the simulator's RACE) the races' share of the playing time
LIVE_RANGE["SMALL_W"] = (0.0, 5.0)                                   # (2.3c, the simulator's PICK23) the new pickups' pay scale
LIVE_RANGE["RACE_OWN"] = (0.0, 1.0)                                  # ... his own times into the travel-time inputs (change 8)
LIVE_RANGE["KEEPQ_G"] = (0.0, 1.0)                         # his quiet seconds the keep choice's quiet layer decides (with KEEP_ZONE=1; the
LIVE_RANGE["KEEP_TEACH"] = (0.0, 100.0)                      # rest: the lock rule); the weight of the keep choice's lesson toward the stay
LIVE_RANGE["STAY_W"] = (0.0, 100.0)                          # value's sign (both layers, all run); a factor on the stay value's own lesson
LIVE_RANGE["BRANCH_ZONE_P"] = (0.0, 1.0)                     # (0 stops it); the share of the keep forks' moments taken in contact or arrived
LIVE_TRAINER = LIVE_TRAINER + ("BRANCH_WPN_P",)              # (2.1, --branch-wpn-p; the owner's pattern: rockets or the rail to break him down, the
LIVE_RANGE["BRANCH_WPN_P"] = (0.0, 1.0)                      # lightning gun to finish) the share of a rollout's frozen moments taken just after a chunk
#   hit or a pain sound, or at a fight's start with both stacks high, whose branches keep one row and differ only in the weapon
LIVE_RANGE["SFADE"] = (0.0, 1.0)                             # (2.4a) strategy-input fade out of fast hands (0: none, 1: out of hands)
LIVE_TRAINER = LIVE_TRAINER + ("CLEAN_FADE", "H2_HSCALE", "W24_IN", "READOUTS24_W", "LEGS_YAW", "LEGS_YAW_GATE", "LEGS_LOOK_FADE", "H2_CPAY", "VIA_G", "LOGIT_L2")   # (2.4a/2.4b/2.4e) legacy hands cols fade, hands target scale, w24 gate, readouts24 factor, legs yaw, legs yaw gate, legs look fade, head2 combat pay, via24 gate, logit L2
LIVE_RANGE["CLEAN_FADE"] = (0.0, 1.0)
LIVE_RANGE["H2_HSCALE"] = (0.0, 1.0)
LIVE_RANGE["W24_IN"] = (0.0, 1.0)
LIVE_RANGE["READOUTS24_W"] = (0.0, 100.0)
LIVE_RANGE["LEGS_YAW"] = (0.0, 1.0)
LIVE_RANGE["LEGS_YAW_GATE"] = (0.0, 1.0)
LIVE_RANGE["LEGS_LOOK_FADE"] = (0.0, 1.0)
LIVE_RANGE["H2_CPAY"] = (0.0, 1.0)
LIVE_RANGE["VIA_G"] = (0.0, 1.0)
LIVE_RANGE["LOGIT_L2"] = (0.0, 1.0)
LIVE_RANGE["TRAIL_RELOAD"] = (0.0, 1.0)
LIVE_RANGE["RAIM_BELIEF"] = (0.0, 1.0)
LIVE_RANGE["SIGHT24_G"] = (0.0, 1.0)
LIVE_RANGE["LEGS_RLD_G"] = (0.0, 1.0)
LIVE_RANGE["KNOW_PAY"] = (0.0, 2.0)
LIVE_RANGE["PREAIM_PAY"] = (0.0, 1.0)
LIVE_RANGE["WATCH_PAY"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("TURN_MID_G", "LEGS_SMOOTH_M", "DEAD_TOK_FADE")
LIVE_RANGE["TURN_MID_G"] = (0.0, 1.0)
LIVE_RANGE["LEGS_SMOOTH_M"] = (0.0, 1.0)
LIVE_RANGE["DEAD_TOK_FADE"] = (0.0, 1.0)
LIVE_TRAINER = LIVE_TRAINER + ("LEGS_G", "DOOR_G", "HOLD_W", "HOLD_W2")   # (3.1a, --meld-body) the fades of the movement network's adds, the hold's weights
LIVE_RANGE["LEGS_G"] = (0.0, 1.0)
LIVE_RANGE["DOOR_G"] = (0.0, 1.0)
LIVE_RANGE["HOLD_W"] = (0.0, 10.0)
LIVE_RANGE["HOLD_W2"] = (0.0, 10.0)
LIVE_TRAINER = LIVE_TRAINER + ("MID_BIAS_LEVEL", "UNMAP_FADE", "LEGS_POS_YAW", "LEGS_SOFT_FLOOR", "CGAZ_SEED_W")
LIVE_RANGE["MID_BIAS_LEVEL"] = (0.0, 1.0)
LIVE_RANGE["UNMAP_FADE"] = (0.0, 1.0)
LIVE_RANGE["LEGS_POS_YAW"] = (0.0, 1.0)
LIVE_RANGE["LEGS_SOFT_FLOOR"] = (0.0, 1.0)
LIVE_RANGE["MOVE25B_G"] = (0.0, 1.0)
LIVE_RANGE["CGAZ_SEED_W"] = (0.0, 1.0)
# (3.0a) aim6's live values (the simulator's AIM6_LIVE and the AIM2 ones 3.0a ramps): each its range
LIVE_RANGE["HAND6"] = (0.0, 1.0)
LIVE_RANGE["HAND6_FC"] = (0.5, 40.0)
LIVE_RANGE["HAND7_AVG"] = (0.0, 16.0)          # (aim7) frames, a whole number (the simulator refuses another; HAND7_MAX 16)
LIVE_RANGE["HAND6_STAGES"] = (1.0, 6.0)        # (aim7) a whole number (the simulator refuses another; HAND6_STAGES_MAX 6)
LIVE_INT = LIVE_INT + ("HAND7_AVG", "HAND6_STAGES")
LIVE_RANGE["VEL_WEBER"] = (0.0, 1.0)
LIVE_RANGE["VEL_MIN"] = (0.0, 400.0)
LIVE_RANGE["RANGE_WEBER"] = (0.0, 1.0)
LIVE_RANGE["PAD_DEG"] = (60.0, 2000.0)
LIVE_RANGE["AIM2_C_SLIP"] = (0.0, 1.0)
LIVE_RANGE["AIM2_CAP_SLIP"] = (0.0, 10.0)
LIVE_RANGE["AIM2_C_ECC"] = (0.0, 1.0)
LIVE_RANGE["AIM2_CAP_ECC"] = (0.0, 10.0)
LIVE_RANGE["AIM2_FOCUS_SIG"] = (0.0, 1.0)


def live_read(path, E_, start, trainer_start):
    """(B-265) live.json -> (vals, trainer_vals, None) or (None, None, reason). The file is one JSON object {NAME: value}; a
    name is one of the simulator's LIVE_VARS or LIVE_TRAINER, a value a number or (ITEM_FLAT) the string the environment
    variable takes. The values in force are the run's start (its environment, its arguments) with the file laid over it:
    a name left out of the file has its start value, so {} puts everything back. Anything else refuses the whole file."""
    try:
        raw_ = json.load(open(path, encoding="utf-8"))
    except Exception as e_:
        return None, None, "not JSON: {}".format(e_)
    if not isinstance(raw_, dict):
        return None, None, "not a JSON object"
    allow_ = tuple(getattr(E_, "LIVE_VARS", ())) + LIVE_TRAINER
    bad_ = sorted(k_ for k_ in raw_ if k_ not in allow_)
    if bad_:
        return None, None, "not allowed: {} (allowed: {})".format(bad_, list(allow_))
    vals, tv = dict(start), dict(trainer_start)
    for k_, x_ in raw_.items():
        if isinstance(x_, bool) or not isinstance(x_, (int, float, str)):
            return None, None, "{}: {!r} is not a number or a string".format(k_, x_)
        if k_ not in getattr(E_, "LIVE_STR", ("ITEM_FLAT",)):          # (ITEM_FLAT, BIG_PICK_SEQ: the environment's string)
            try:
                f_ = float(x_)
            except ValueError:
                return None, None, "{}: {!r} is not a number".format(k_, x_)
            lo_, hi_ = LIVE_RANGE.get(k_, (0.0, np.inf))
            if not np.isfinite(f_) or f_ < lo_ or f_ > hi_:
                return None, None, "{}: {!r} is not a number within {} .. {}".format(k_, x_, lo_, hi_)
            if k_ in LIVE_INT and f_ != round(f_):           # (2.1e: SLOW_PICK names a half)
                return None, None, "{}: {!r} is not a whole number".format(k_, x_)
        if k_ in LIVE_TRAINER:
            tv[k_] = float(x_)
        else:
            vals[k_] = str(x_)
    try:
        E_.live_values(vals.get)
    except Exception as e_:
        return None, None, "a value the simulator can not read: {}".format(e_)
    return vals, tv, None


# ---------------------------------------------------------------------------------------------------------------------
# The safe restart (live_settings.env; the owner, 2026-10-21: "you don't cut off any current games but change the ones
# that will be starting"). <run>/live_settings.env holds NAME=VALUE lines (# comments; tools/live_set.py writes it). The
# trainer reads it between two rollouts when its time stamp changes, checks every name against LS_SPEC, lays the file over
# the run's start environment (a name left out has its start value: an empty file puts everything back; a deleted file
# changes nothing) and sends the changes to every simulator. Two kinds of name:
#   "start"  read by the simulator only when a match's round, whole game or jump-run try begins (the draw of the round's
#            kind, the try's jump and its start). Set in every simulator between two rollouts, they reach exactly the
#            rounds, games and tries that begin after that: none under way sees them. The owner's safe restart.
#   "frame"  read on every frame while a game plays (the pays, the hearing). The module globals are shared by all of a
#            simulator's matches (168 in a run), stepped in one call, and with whole ten-minute games there is never a
#            moment when none of a simulator's matches is in a game: these are set between two rollouts for every match
#            at once. No game is ended or cut off; the games under way go on with the new value from their next frame.
# Each value is made as the module makes it at import (the same parse, the derived globals: HF_STEP_FRAMES, MOMENT_P,
# SHOT_W's table in place; the LIVE_VARS by the module's own live_values). Refused whole, nothing changed: a name not in
# the list or not in the simulator module, a value the module could not read, a change that would switch on or off a part
# built at the start (GAME_ON, MOMENTS; PRO_START_P, PRO_JSTART_P, JUMP_FAR_P from 0), a name that live.json sets.
# Logged: the run log ("live_settings: ..."), metrics.jsonl ("live_settings" on the next update's line),
# <run>/live_settings.history.jsonl, the checkpoint ("live_settings": the file in force; env_vars and game_vars as set).
# LIVE_DEBUG=1: every simulator prints what it set and, every 256 frames, how many of its matches have begun a round since.
# Without the file none of this runs (no message, no draw).
LS_SPEC = {                                                  # name -> (kind, parse)
    "GAME_P": ("start", "share"), "PRO_START_P": ("start", "share"), "JUMP_RUN_P": ("start", "env_share"),
    "PEOPLE_START_SHARE": ("start", "share"), "GEN_START_SHARE": ("start", "share"), "MOMENT_WEIGHTED": ("start", "int"), "RUN_TARGET_W": ("start", "int"),   # (2026-10-25: people's starts, weighted moments, targeted item runs)
    "ITEM_RUN_P": ("start", "env_share"),                     # (2026-10-25: the item runs' share, live: the simulator's attribute)
    "RJ_RUN_P": ("start", "env_share"),                      # (2026-10-23: rocket jump runs; their ways are built at the start: RJ_RUN_P > 0 or RJ_ONLY)
    "JUMP_W_FLOOR": ("start", "floor"), "JUMP_W_CAP": ("start", "pos"), "JUMP_W_DROP": ("start", "pos"),
    "JUMP_FOCUS_W": ("start", "pos"), "PRO_JSTART_P": ("start", "share"), "JUMP_FAR_P": ("start", "share"),
    "RAIL_STREAK_PAY": ("frame", "pos"), "RAIL_STREAK_CAP": ("frame", "int"), "JUMP_OVER_PAY": ("frame", "pos"),
    "SHOT_W": ("frame", "shot_w"), "PREAIM_PAY": ("frame", "pos"),
    "HF_STEP_DT": ("frame", "above0"), "HF_STEP_SPEED": ("frame", "pos"), "HF_DIR": ("frame", "pos"),
    "HF_LOUD": ("frame", "pos"), "HF_HUM_TAU": ("frame", "pos"), "HF_UP": ("frame", "pos"),
    "RJ_TEACH_PITCH": ("frame", "pos"), "RJ_TEACH_R": ("frame", "pos"), "RJ_LOOK_FREE": ("frame", "pos"),   # (RJ_TEACH, 2026-10-23)
    "RJ_COPY_PITCH": ("frame", "pos"), "RJ_COPY_R": ("frame", "pos"), "RJ_COPY_V": ("frame", "pos"),        # (RJ_COPY, 2026-10-23: the runner's
    "RJ_COPY_YAW": ("frame", "pos"), "RJ_COPY_PTOL": ("frame", "pos"),                                      # take-off condition)
}                                                            # ... and every name of the module's LIVE_VARS: ("frame", "live")
LS_FROM_ZERO = ("PRO_START_P", "PRO_JSTART_P", "JUMP_FAR_P")  # their tables are built at the start only when they are on
_LS_ORIG = {}                                                # this process's module values at import (before any change)


def ls_names(E_):
    """the names live_settings.env may set with this simulator module: {name: (kind, parse)}"""
    d_ = {k_: v_ for k_, v_ in LS_SPEC.items() if k_ in ("JUMP_RUN_P", "ITEM_RUN_P") or (hasattr(E_, k_) and
          (v_[1] != "pos" or isinstance(getattr(E_, k_), float)))}            # (PREAIM_PAY: only where it is one float)
    for k_ in getattr(E_, "LIVE_VARS", ()):
        d_.setdefault(k_, ("frame", "live"))
    return d_


def ls_orig(E_):
    """the module's values of the LS_SPEC names as the import made them (taken once a process, before anything is set)"""
    if id(E_) not in _LS_ORIG:
        _LS_ORIG[id(E_)] = {k_: (np.copy(getattr(E_, k_)) if isinstance(getattr(E_, k_), np.ndarray) else getattr(E_, k_))
                            for k_ in LS_SPEC if hasattr(E_, k_)}
    return _LS_ORIG[id(E_)]


def ls_moment_p(E_, pro_start_p=None):
    """(fix 2026-12-05) the moment starts' share of the games' time exactly as sim/duel_env.py makes MOMENT_P at import:
    MID_START_P + SPAWN_START_P + RAIL_START_P + PRO_START_P + FIGHT_START_P, the module's values (pro_start_p: PRO_START_P's
    new value in its place). FIGHT_START_P is not a live name: always the module's."""
    M_ = getattr(E_, "_B", E_)
    ps_ = float(getattr(M_, "PRO_START_P", 0.0)) if pro_start_p is None else float(pro_start_p)
    return (float(getattr(M_, "MID_START_P", 0.0)) + float(getattr(M_, "SPAWN_START_P", 0.0)) + float(getattr(M_, "RAIL_START_P", 0.0))
            + ps_ + float(getattr(M_, "FIGHT_START_P", 0.0)))


def ls_check_shares(E_, where, get=None):
    """(fix 2026-12-05, audit row 5) the trainer's and the simulator's round mix agree: the module's MOMENT_P (what the round draw
    reads: _game_rates, _moment_draw) equals the simulator's own formula over the module's values now; with get (an environment's
    lookup), also ls_derive's MOMENT_P from it. Raises RuntimeError on a difference. Called at the trainer's start and after every
    live-settings step, in the trainer and in every simulator worker. A module without MOMENT_P: nothing to check."""
    M_ = getattr(E_, "_B", E_)
    if not hasattr(M_, "MOMENT_P"):
        return
    want_ = ls_moment_p(E_)
    if abs(float(M_.MOMENT_P) - want_) > 1e-9:
        raise RuntimeError("{}: the round mix disagrees: the simulator module's MOMENT_P {} against its own formula {} (MID {} SPAWN {} RAIL {} PRO {} "
                           "FIGHT {})".format(where, M_.MOMENT_P, want_, getattr(M_, "MID_START_P", 0.0), getattr(M_, "SPAWN_START_P", 0.0),
                                              getattr(M_, "RAIL_START_P", 0.0), getattr(M_, "PRO_START_P", 0.0), getattr(M_, "FIGHT_START_P", 0.0)))
    if get is not None:
        g_, _ = ls_derive(E_, get)
        if "MOMENT_P" in g_ and abs(float(g_["MOMENT_P"]) - float(M_.MOMENT_P)) > 1e-9:
            raise RuntimeError("{}: the round mix disagrees: the trainer's ls_derive gives MOMENT_P {} where the simulator has {}".format(
                where, g_["MOMENT_P"], M_.MOMENT_P))


def ls_derive(E_, get):
    """the module globals (and the simulator's own attributes) that the environment get(name) -> string or None makes, as
    the import makes them -> (globals {name: value}, env {name: value}). Raises ValueError on a value or a change the
    module could not take."""
    o_, names = ls_orig(E_), ls_names(E_)
    g, ev = {}, {}
    for k_, (kind_, how_) in names.items():
        if how_ == "live":
            continue
        s_ = get(k_)
        if s_ is None:                                       # unset now and at the start: the import's value
            if how_ == "env_share":                          # (JUMP_RUN_P, RJ_RUN_P: the simulator's attribute, 0 unset)
                ev[k_] = 0.0
            elif k_ in o_:
                g[k_] = o_[k_]
            continue
        s_ = str(s_).strip()
        try:
            if how_ == "shot_w":                             # (as the import: ones, then NAME:value pairs)
                w_ = np.ones(len(E_.WEAPONS), np.float32)
                for part_ in s_.split(","):
                    if ":" in part_:
                        w_[E_.WEAPONS.index(part_.split(":")[0].strip())] = float(part_.split(":")[1])
                x_ = w_
            elif how_ == "int":
                x_ = int(float(s_))
            else:
                x_ = float(s_)
        except (ValueError, IndexError) as e_:
            raise ValueError("{}={!r}: the simulator can not read it ({})".format(k_, s_, e_))
        for y_ in np.atleast_1d(x_):
            if not np.isfinite(float(y_)) or float(y_) < 0:
                raise ValueError("{}={!r}: not a number of 0 or more".format(k_, s_))
        if how_ in ("share", "env_share", "floor") and x_ > 1.0:
            raise ValueError("{}={!r}: a share, at most 1".format(k_, s_))
        if how_ in ("floor", "above0") and x_ <= 0:
            raise ValueError("{}={!r}: must be above 0".format(k_, s_))
        if k_ == "RJ_RUN_P" and x_ > 0 and float(o_.get(k_, 0.0)) <= 0 and not getattr(E_, "RJ_ONLY_MAP", None):
            raise ValueError("RJ_RUN_P: 0 at the start and no RJ_ONLY (the rocket jump runs' ways were not built): it can not be switched on in a running trainer")
        if k_ in LS_FROM_ZERO and float(o_.get(k_, 0.0)) <= 0 and x_ > 0:
            raise ValueError("{}: 0 at the start (its tables were not built): it can not be switched on in a running trainer".format(k_))
        (ev if how_ == "env_share" else g)[k_] = x_
    if "HF_STEP_DT" in g:                                    # (the derived globals, as the import makes them)
        g["HF_STEP_FRAMES"] = max(1, int(round(float(g["HF_STEP_DT"]) / float(E_.DT))))
    if "GAME_P" in g or "PRO_START_P" in g:
        gp_ = float(g.get("GAME_P", getattr(E_, "GAME_P", 0.0)))
        ps_ = float(g.get("PRO_START_P", getattr(E_, "PRO_START_P", 0.0)))
        lp_ = float(getattr(E_, "LATE_P", 0.0))
        fs_ = float(getattr(E_, "FIGHT_START_P", 0.0))      # (fix 2026-12-05, audit row 5: the simulator's MOMENT_P has FIGHT_START_P too;
        mp_ = ls_moment_p(E_, ps_)                           # left out here, a live-settings step made ~16% of 3.0a's time plain rounds)
        if fs_ > 0 and ps_ <= 0:
            raise ValueError("PRO_START_P={}: FIGHT_START_P={} takes its moments from the pro starts (the simulator's import refuses it)".format(ps_, fs_))
        if hasattr(E_, "GAME_ON") and (gp_ > 0 or lp_ > 0) != bool(E_.GAME_ON):
            raise ValueError("GAME_P={}: whole games would be switched {} (built at the start)".format(gp_, "on" if gp_ > 0 else "off"))
        if hasattr(E_, "MOMENTS") and (mp_ > 0) != bool(E_.MOMENTS):
            raise ValueError("PRO_START_P={}: the moment starts (MOMENTS) would be switched {} (built at the start)".format(
                ps_, "on" if mp_ > 0 else "off"))
        if gp_ + lp_ + mp_ > 1.0 + 1e-9:
            raise ValueError("GAME_P + LATE_P + the moment starts = {:.4f}: shares of the games' time, at most 1".format(gp_ + lp_ + mp_))
        if hasattr(E_, "MOMENT_P"):
            g["MOMENT_P"] = mp_
    if any(v_[1] == "live" for v_ in names.values()):        # the module's own pay weights: its own parse (B-265)
        try:
            g.update(E_.live_values(get))
        except Exception as e_:
            raise ValueError("a value the simulator can not read: {}".format(e_))
    return g, ev


def ls_apply(E_, vals, env=None, move_only=False):
    """vals {name: the environment's string, or None = unset}: checked first (ls_derive over this process's environment),
    then the environment, the module globals and (env) the simulator's attributes set -> (the names set, the names left)"""
    names = ls_names(E_)
    bad_ = [k_ for k_ in vals if k_ not in names]
    if bad_:
        raise ValueError("not a live setting here: {}".format(bad_))
    env_ = dict(os.environ)
    for k_, x_ in vals.items():
        if x_ is None:
            env_.pop(k_, None)
        else:
            env_[k_] = str(x_)
    g, ev = ls_derive(E_, env_.get)                          # (raises before anything is set)
    for k_, x_ in vals.items():
        if x_ is None:
            os.environ.pop(k_, None)
        else:
            os.environ[k_] = str(x_)
    M_ = getattr(E_, "_B", E_)                               # (2.0d) a list's module (duel_env_ffa18, 20d, 21) is a wrapper whose simulator code
    for k_, x_ in g.items():                                 # reads the group module's globals: set them there (on the wrapper they only hid
        if isinstance(x_, np.ndarray) and isinstance(getattr(M_, k_, None), np.ndarray):   # the group module's live values from this process)
            getattr(M_, k_)[...] = x_                        # (SHOT_W: the module's own table, in place)
        else:
            setattr(M_, k_, (dict(x_) if isinstance(x_, dict) else x_))
    left = []
    if env is not None:
        if "JUMP_RUN_P" in vals:
            if move_only:                                    # (--move-maps: its shares were worked out at the start)
                left.append("JUMP_RUN_P")
            else:
                env.jump_run_p = float(ev.get("JUMP_RUN_P", 0.0))
        if "ITEM_RUN_P" in vals:
            if move_only:                                    # (--move-maps: its shares were worked out at the start)
                left.append("ITEM_RUN_P")
            else:
                env.item_run_p = float(ev.get("ITEM_RUN_P", 0.0))
        if "RJ_RUN_P" in vals:
            if move_only:                                    # (--move-maps: its shares were worked out at the start)
                left.append("RJ_RUN_P")
            elif hasattr(env, "rj_run_p"):                   # (a map without the runs' ways keeps none: rj_live)
                env.rj_run_p = float(ev.get("RJ_RUN_P", 0.0))
        if "JUMP_FOCUS_W" in vals and getattr(env, "jfocus", None) is not None and getattr(env, "jumps", None) is not None:
            mp_ = os.path.splitext(os.path.basename(getattr(env, "_ls_bsp", "")))[0]     # (as __init__ makes it)
            n_ex_ = max(0, len(getattr(env, "jump_a", ())) - len(env.jumps))
            env.jfocus = np.array([E_.JUMP_FOCUS_W if j_["id"] in getattr(E_, "JUMP_FOCUS", {}).get(mp_, ()) else 1.0
                                   for j_ in env.jumps] + [1.0] * n_ex_)
        if "JUMP_OPEN" in vals and getattr(env, "route", None) is not None:
            jo_s = os.environ.get("JUMP_OPEN") or ""
            op_map = {}
            for part_ in jo_s.split(";"):
                if ":" in part_:
                    op_map[part_.split(":")[0].strip()] = {int(x_) for x_ in part_.split(":")[1].split(",") if x_.strip()}
            bsp_p = getattr(env, "_ls_bsp", "") or getattr(env, "bsp_path", "")
            mp_ = os.path.splitext(os.path.basename(bsp_p))[0]
            open_ = op_map.get(mp_, set())
            if open_ != getattr(env, "jump_open", set()):
                env.jump_open = open_
                if getattr(env, "jumps", None) is None or (open_ - {j_["id"] for j_ in env.jumps}):
                    import jump_links as JL_
                    env.jumps = JL_.load(mp_, also=open_)
                    if env.jumps:
                        R_ = env.route
                        env._all_jlinks = JL_.links(env.jumps, R_.nodes, R_.locate, ok=~R_.dead)
                if getattr(env, "jumps", None) and getattr(env, "_all_jlinks", None) is not None:
                    R_ = env.route
                    lk_o = [l_ for l_ in env._all_jlinks if env.jumps[l_[3]]["id"] in open_]
                    if lk_o:
                        O_ = R_.linked(lk_o, env.jumps)
                        O_.walk, O_.T_walk = O_.next, R_.T_walk
                        env.route_o = O_
                        if getattr(env, "nr_n", -1) == env.n and len(getattr(env, "nr_c", [])):
                            env.nr_g0[id(O_)] = O_.add_goals(env.nr_pts)
                    else:
                        env.route_o = None
                    n_ex_ = max(0, len(getattr(env, "jump_a", ())) - len(env.jumps))
                    env.jdrop_ok = np.array([j_["id"] in open_ for j_ in env.jumps] + [True] * n_ex_, bool)
                    env.t_field_o = None
    return sorted(vals), left


def ls_worker(E_, env, data, bsp, move_only, dbg):
    """(the worker's "live_settings") set the values -> the reply: what was set, how its matches stood"""
    env._ls_bsp = bsp
    try:
        set_, left_ = ls_apply(E_, data["vals"], env, move_only)
    except Exception as e_:
        return dict(ok=False, why=str(e_))
    ls_check_shares(E_, "worker {} after live settings seq {}".format(os.path.basename(bsp), data["seq"]), os.environ.get)   # (fix 2026-12-05: raises)
    gm_ = np.asarray(getattr(env, "game", np.zeros(0)))
    rep = dict(ok=True, seq=data["seq"], set=set_, left=left_, matches=int(env.M), in_games=int(np.count_nonzero(gm_)))
    if dbg is not None:                                      # (LIVE_DEBUG=1)
        dbg.update(seq=data["seq"], fresh=np.zeros(env.M, bool), frames=0)
        now_ = {k_: (getattr(E_, k_).tolist() if isinstance(getattr(E_, k_, None), np.ndarray) else getattr(E_, k_, None))
                for k_ in set_ if hasattr(E_, k_)}
        if "JUMP_RUN_P" in set_:
            now_["env.jump_run_p"] = float(getattr(env, "jump_run_p", -1))
        if "RJ_RUN_P" in set_:
            now_["env.rj_run_p"] = float(getattr(env, "rj_run_p", -1))
            now_["env.rj_live"] = bool(getattr(env, "rj_live", False))
        print("LIVE_DEBUG {} seq {}: set {} (left {}); the module now {}; {} of {} matches in a whole game or late round".format(
            os.path.basename(bsp), data["seq"], set_, left_, now_, rep["in_games"], env.M), flush=True)
    return rep


def ls_debug_step(dbg, env, done):
    """(LIVE_DEBUG=1) after a step: the matches that have begun a new round (a game, a try) since the last settings"""
    if not dbg or "fresh" not in dbg:
        return
    dbg["fresh"] |= np.asarray(done, bool).reshape(env.M, -1).any(1)
    dbg["frames"] += 1
    if dbg["frames"] % 256 == 0:
        print("LIVE_DEBUG seq {}: {} frames on, {} of {} matches have begun a round under the new settings ({} still in the "
              "round they had)".format(dbg["seq"], dbg["frames"], int(dbg["fresh"].sum()), env.M, int((~dbg["fresh"]).sum())), flush=True)


def ls_parse(txt):
    """live_settings.env -> ({name: value string}, None) or (None, reason)"""
    vals = {}
    for n_, line_ in enumerate(txt.splitlines(), 1):
        s_ = line_.strip().lstrip("﻿")
        if not s_ or s_.startswith("#"):
            continue
        if "=" not in s_:
            return None, "line {}: {!r} is not NAME=VALUE".format(n_, s_)
        k_, x_ = (t_.strip() for t_ in s_.split("=", 1))
        if not k_ or not all(c_.isupper() or c_.isdigit() or c_ == "_" for c_ in k_):
            return None, "line {}: {!r} is not a setting's name".format(n_, k_)
        if not x_:
            return None, "line {}: {} has no value (leave the line out for its start value)".format(n_, k_)
        if k_ in vals:
            return None, "line {}: {} is named twice".format(n_, k_)
        vals[k_] = x_
    return vals, None


def live_settings_init(out, E_):
    """the safe restart's books for this trainer (see LS_SPEC): the run's start environment of every live setting"""
    ls_orig(E_)
    nm_ = ls_names(E_)
    return dict(path=os.path.join(out, "live_settings.env"), hist=os.path.join(out, "live_settings.history.jsonl"),
                start={k_: os.environ.get(k_) for k_ in nm_}, now={k_: os.environ.get(k_) for k_ in nm_},
                seen=None, text=None, seq=0, file={})


def live_settings_poll(LS, pipes, E_, update, mins, live_start, live_path):
    """between two rollouts: a new or changed live_settings.env -> into every simulator and this process -> the record for
    the update's line (None: nothing new)"""
    try:
        st_ = os.stat(LS["path"])
    except OSError:
        return None                                          # (no file: nothing, as before)
    key_ = (st_.st_mtime_ns, st_.st_size)
    if key_ == LS["seen"]:
        return None
    LS["seen"] = key_
    try:
        txt_ = open(LS["path"], encoding="utf-8").read()
    except (OSError, UnicodeDecodeError) as e_:
        LS["seen"] = None
        print("live_settings: {} could not be read ({}): tried again at the next update".format(LS["path"], e_), flush=True)
        return None
    if txt_ == LS["text"]:
        return None
    LS["text"] = txt_
    hist_ = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), update=update, minutes=round(mins, 2))
    vals, why_ = ls_parse(txt_)
    names = ls_names(E_)
    if why_ is None:
        bad_ = sorted(k_ for k_ in vals if k_ not in names)
        if bad_:
            why_ = "not a live setting: {} (allowed: {})".format(bad_, sorted(names))
    if why_ is None and os.path.exists(live_path):           # (one file a name: live.json sets its names at once)
        try:
            lj_ = json.load(open(live_path, encoding="utf-8"))
            both_ = sorted(k_ for k_ in vals if isinstance(lj_, dict) and k_ in lj_)
            if both_:
                why_ = "named in live.json too: {} (one file a name)".format(both_)
        except Exception:
            pass
    want = None
    if why_ is None:
        want = {k_: (vals[k_] if k_ in vals else LS["start"].get(k_)) for k_ in names}
        env_ = {k_: x_ for k_, x_ in os.environ.items() if k_ not in names}
        env_.update({k_: x_ for k_, x_ in want.items() if x_ is not None})
        try:
            ls_derive(E_, env_.get)
        except ValueError as e_:
            why_ = str(e_)
    if why_ is not None:
        print("live_settings: {} REFUSED at update {}, nothing changed: {}".format(LS["path"], update, why_), flush=True)
        with open(LS["hist"], "a", encoding="utf-8") as f_:
            f_.write(json.dumps(dict(hist_, refused=why_)) + "\n")
        return dict(refused=why_, from_update=update)
    ch_ = {k_: x_ for k_, x_ in want.items() if x_ != LS["now"].get(k_)}
    LS["seq"] += 1
    reps = []
    if ch_:
        for p in pipes:
            p.send(("live_settings", dict(vals=ch_, seq=LS["seq"])))
        reps = [p.recv() for p in pipes]
        ls_apply(E_, ch_)                                    # (this process too: the checkpoints' env_vars and game_vars)
        ls_check_shares(E_, "the trainer after live settings seq {}".format(LS["seq"]), os.environ.get)   # (fix 2026-12-05: raises)
        for k_ in ch_:
            if k_ in live_start:                             # (live.json's start follows: a later live.json keeps these)
                live_start[k_] = ch_[k_]
    bad_ = [r_.get("why") for r_ in reps if not r_.get("ok")]
    diff_ = {k_: [LS["now"].get(k_), ch_[k_]] for k_ in sorted(ch_)}
    LS["now"].update(ch_)
    LS["file"] = dict(vals)
    rec = dict(from_update=update, seq=LS["seq"], changed=diff_,
               at_next_round=sorted(k_ for k_ in ch_ if names[k_][0] == "start"),
               at_once=sorted(k_ for k_ in ch_ if names[k_][0] != "start"),
               matches=int(sum(r_.get("matches", 0) for r_ in reps)), in_games=int(sum(r_.get("in_games", 0) for r_ in reps)))
    left_ = sorted({k_ for r_ in reps for k_ in r_.get("left", ())})
    if left_:
        rec["left_in_move_maps"] = left_
    if bad_:
        rec["failed"] = bad_
    with open(LS["hist"], "a", encoding="utf-8") as f_:
        f_.write(json.dumps(dict(hist_, file=vals, **rec)) + "\n")
    show_ = ", ".join("{} {} -> {}".format(k_, "(unset)" if o_ is None else o_, "(unset)" if n_ is None else n_)
                      for k_, (o_, n_) in diff_.items()) or "nothing"
    print("live_settings: from update {} (seq {}): {}; at each match's next round, game or try: {}; at once (read every "
          "frame): {}; {} of {} matches are in a whole game and go on{}{}".format(
              update, LS["seq"], show_, rec["at_next_round"] or "-", rec["at_once"] or "-", rec["in_games"], rec["matches"],
              "; not in the move-only maps: {}".format(left_) if left_ else "",
              "; FAILED in {} simulators: {}".format(len(bad_), bad_[:2]) if bad_ else ""), flush=True)
    return rec


def aux_labels(A, dn, ix, frames):
    """(--aux; stage B, part 1) the labels of the things he is asked to foretell, made by hindsight inside one rollout.
      A   [T+1, n, columns] float32: row t is the simulator's info["aux"] as the game stood BEFORE step t (row T: after the
          last step). A row's event columns (damage, frag, fragged, died) are those of the step before it: step t's are in
          row t+1
      dn  [T, n]: his round ended in step t
      ix  {column name: its index} (the simulator's AUX_COLS);  frames: the windows (appear, fight, damage), in frames
    ->  Y [T, n, 8] float32: the enemy's place / 1500 (forward, left, up); the angles from his view to where the enemy next
                             appears / 90 (sideways -180 to 180 with left as plus, up-down with down as plus: the signs of
                             his crosshair inputs); the damage dealt less taken / 100; the seconds to the mega and to the
                             red armor / 40
        M [T, n, 6] bool:    the label is there: place, appear, the fight's end, its damage, mega, red
        C [T, n] int64:      the fight's end: 0 neither, 1 he makes a frag, 2 he is fragged (whichever comes first; a frag
                             of his in the frame he is fragged in counts as his)
    Where the labels are:
      place    the enemy is alive and not in view
      appear   the same, and the enemy is in view at a later frame at most `appear` frames on, the first such frame
      fight    the enemy is in view, and the whole window of `fight` (`damage`) frames lies inside the rollout: a frame
               whose window runs past the rollout's end has no label (labelled by what is seen of it, the late frames
               of every rollout would say "neither" and "little damage" for want of a future)
      mega, red   the map has one
    A step in which his round ends or he dies ends his hindsight: nothing after it counts for a frame before it.
    Whole tensors over the players and the frames; no loop over either."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    Wa, Wf, Wd = (int(x) for x in frames)
    dev_ = A.device
    S, E = A[:T], A[1:]                                      # the game before step t; what happened in step t
    BIG = 1 << 30
    tt = torch.arange(T + 1, device=dev_)[:, None]

    def nxt(flag):                                           # for every row, the first row at or after it where flag holds (BIG: none)
        c_ = torch.where(flag, tt[:flag.shape[0]].expand(flag.shape), torch.full(flag.shape, BIG, dtype=torch.long, device=dev_))
        return torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))

    t0 = tt[:T]
    vis = A[..., ix["en_in_view"]] > 0.5                     # [T+1, n]
    hid = (S[..., ix["en_alive"]] > 0.5) & ~vis[:T]          # there is an enemy and he is not in view
    nc = nxt((dn > 0.5) | (E[..., ix["died"]] > 0.5))        # the step that ends his hindsight
    Y = torch.zeros(T, n, 8, dtype=torch.float32, device=dev_)
    M = torch.zeros(T, n, 6, dtype=torch.bool, device=dev_)
    # (a) where the unseen enemy is
    Y[..., 0:3] = S[..., ix["en_fwd"]:ix["en_fwd"] + 3] / 1500.0
    M[..., 0] = hid
    # (b) where he next appears: the enemy's place in the world at the first later frame he is in view, as angles from
    #     this frame's eyes and view
    na = nxt(vis)[:T]
    M[..., 1] = hid & (na - t0 <= Wa) & (nc >= na)
    yw = torch.deg2rad(A[..., ix["yaw"]])
    c_, s_ = torch.cos(yw), torch.sin(yw)
    f_, l_ = A[..., ix["en_fwd"]], A[..., ix["en_left"]]
    ew = torch.stack([A[..., ix["x"]] + c_ * f_ - s_ * l_, A[..., ix["y"]] + s_ * f_ + c_ * l_, A[..., ix["z"]] + A[..., ix["en_up"]]], -1)
    to = torch.gather(ew, 0, na.clamp(max=T)[..., None].expand(T, n, 3)) - S[..., ix["x"]:ix["x"] + 3]
    tz = to[..., 2] + 4.0 - S[..., ix["eye_h"]]              # (to the same point of him as his crosshair inputs: 4 above his place)
    ay = torch.rad2deg(torch.atan2(to[..., 1], to[..., 0])) - S[..., ix["yaw"]]
    ap = -torch.rad2deg(torch.atan2(tz, torch.hypot(to[..., 0], to[..., 1]) + 1e-6)) - S[..., ix["pitch"]]
    Y[..., 3] = ((ay + 180.0) % 360.0 - 180.0) / 90.0 * M[..., 1]
    Y[..., 4] = ap / 90.0 * M[..., 1]
    # (c) how the next fight ends, and the damage dealt less taken
    nf, nd = nxt(E[..., ix["frag"]] > 0.5), nxt(E[..., ix["fragged"]] > 0.5)
    lim = torch.minimum(t0 + (Wf - 1), nc)
    C = (nd <= lim).long() * 2
    C = torch.where((nf <= lim) & (nf <= nd), torch.ones_like(C), C)
    M[..., 2] = vis[:T] & (t0 + Wf <= T)
    P = torch.cat([torch.zeros(1, n, dtype=torch.float64, device=dev_),
                   torch.cumsum((E[..., ix["dmg_dealt"]] - E[..., ix["dmg_taken"]]).double(), 0)])
    end = torch.minimum(t0 + (Wd - 1), nc).clamp(max=T - 1)
    Y[..., 5] = ((torch.gather(P, 0, end + 1) - P[:T]) / 100.0).float()
    M[..., 3] = vis[:T] & (t0 + Wd <= T)
    # (d) when the big items return (the simulator gives 40 for an item the map has not)
    for k_, nm_ in enumerate(("mega_s", "red_s")):
        Y[..., 6 + k_] = S[..., ix[nm_]] / 40.0
        M[..., 4 + k_] = S[..., ix[nm_]] < 39.99
    return Y, M, C


def aux_guess(A, dn, ix, window):
    """(--aux-heads target, strength, first; 2026-10-12) the labels of three more questions of the --aux lesson, from the
    simulator's five last columns of info["aux"] (en_target, en_band, en_weapon, mega_take, red_take).
      A, dn, ix   as aux_labels takes them: A [T+1, n, columns], row t the game as it stood BEFORE step t and, in its event
                  columns (the takes), what happened in step t-1: step t's are in row t+1; dn [T, n] his round ended in step t
      window      (first) frames
    ->  K [T, n, 5] int64:  the classes: what the enemy goes for (a number of the simulator's INTENTS); his stack's band (0 to
                            3); the weapon in his hand (a number of WEAPONS); who takes the mega next, who the red armor
                            (0 nobody within the window, 1 he, 2 another player of his match: in a pair the enemy)
        M [T, n, 6] bool:   the label is there: target, band, weapon, the mega's taker, the red armor's taker; the sixth is
                            the target's on the frames the enemy is not in view (for the record only)
    Where the labels are:
      target    there is an enemy alive (en_alive: a round with other players) and the simulator has a target to name for
                him (en_target is not -1: a network's seat, a scripted item runner), in view or not
      band      there is an enemy alive, in view or not
      weapon    there is an enemy alive and he is not in view (in view it is an input already)
      first     the map has the item (lying there or away), there is an enemy alive, and the whole window lies inside the
                rollout (a frame whose window runs past the rollout's end has no label: the fight's rule). The class is by
                the item's first take in the steps t to t+window-1; a step in which his round ends is the last that counts
                for the frames before it (the take of that same step counts). His death does not end it: who takes the
                item next is a fact of the same game.
    Whole tensors over the players and the frames; no loop over either."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    W = int(window)
    dev_ = A.device
    S, E = A[:T], A[1:]                                      # the game before step t; what happened in step t
    BIG = 1 << 30
    t0 = torch.arange(T, device=dev_)[:, None]

    def nxt(flag):                                           # for every row, the first row at or after it where flag holds (BIG: none)
        c_ = torch.where(flag, t0.expand(flag.shape), torch.full(flag.shape, BIG, dtype=torch.long, device=dev_))
        return torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))

    alive = S[..., ix["en_alive"]] > 0.5
    seen = S[..., ix["en_in_view"]] > 0.5
    K = torch.zeros(T, n, 5, dtype=torch.long, device=dev_)
    M = torch.zeros(T, n, 6, dtype=torch.bool, device=dev_)
    tg = S[..., ix["en_target"]].round().long()
    K[..., 0] = tg.clamp(min=0)
    M[..., 0] = alive & (tg >= 0)
    M[..., 5] = M[..., 0] & ~seen
    K[..., 1] = S[..., ix["en_band"]].round().long().clamp(0, 3)
    M[..., 1] = alive
    K[..., 2] = S[..., ix["en_weapon"]].round().long().clamp(min=0)
    M[..., 2] = alive & ~seen
    lim = torch.minimum(t0 + (W - 1), nxt(dn > 0.5))         # the last step that counts: the window's, or the one that ends his round
    for k_, (it_, tk_) in enumerate((("mega_s", "mega_take"), ("red_s", "red_take"))):
        who = E[..., ix[tk_]].round().long()                 # in step t: 0 nobody, 1 he, 2 another player took it
        nt = nxt(who > 0)
        K[..., 3 + k_] = torch.where(nt <= lim, torch.gather(who, 0, nt.clamp(max=T - 1)), torch.zeros_like(who))
        M[..., 3 + k_] = (S[..., ix[it_]] < 39.99) & alive & (t0 + W <= T)
    return K, M


def aux_near(A, dn, ix, window):
    """(--aux-heads near; 2026-10-12) near which landmark the enemy is, now and `window` frames on, from the simulator's column
    en_near of info["aux"] (a number of INTENTS; -1: nothing to say).
      A, dn, ix   as aux_labels takes them: A [T+1, n, columns], row t the game as it stood BEFORE step t; dn [T, n] his round
                  ended in step t
    ->  K [T, n, 2] int64:  the landmark nearest the enemy at frame t; at frame t+window
        M [T, n, 4] bool:   the label is there: now; later; and the same two on the frames the enemy is not in view at frame t
                            (for the record only)
    Where the labels are:
      now      there is an enemy alive (en_alive) and the simulator names a landmark (en_near is not -1)
      later    the same at frame t, the frame t+window lies inside the rollout (a frame whose window runs past the rollout's
               end has no label), the simulator names a landmark there, and his round does not end in the steps t to
               t+window-1 (the enemy of another round is nowhere for this one). His death, or the enemy's, does not end it:
               where the enemy is then is a fact of the same game.
    Whole tensors over the players and the frames; no loop over either."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    W = max(1, int(window))
    dev_ = A.device
    S = A[:T]
    BIG = 1 << 30
    t0 = torch.arange(T, device=dev_)[:, None]
    c_ = torch.where(dn > 0.5, t0.expand(dn.shape), torch.full(dn.shape, BIG, dtype=torch.long, device=dev_))
    ne = torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))      # the first step at or after t that ends his round (BIG: none)
    alive = S[..., ix["en_alive"]] > 0.5
    seen = S[..., ix["en_in_view"]] > 0.5
    nr = A[..., ix["en_near"]].round().long()                # [T+1, n]
    lt = nr[(t0[:, 0] + W).clamp(max=T)]                     # the same column `window` frames on (the last row where that is past the end)
    K = torch.zeros(T, n, 2, dtype=torch.long, device=dev_)
    M = torch.zeros(T, n, 4, dtype=torch.bool, device=dev_)
    K[..., 0] = nr[:T].clamp(min=0)
    M[..., 0] = alive & (nr[:T] >= 0)
    K[..., 1] = lt.clamp(min=0)
    M[..., 1] = alive & (lt >= 0) & (t0 + W <= T) & (ne >= t0 + W)
    M[..., 2] = M[..., 0] & ~seen
    M[..., 3] = M[..., 1] & ~seen
    return K, M


def aux_life(A, dn, ix, life0=None):
    """(--aux-fresh, --aux-tail; v0.2.2) the age of his life in frames on every row of a rollout's truth.
      A   [T+1, n, columns]: info["aux"] rows (row t: the game before step t; its `died` column: he died in step t-1)
      dn  [T, n]: his round ended in step t;  life0 [n]: the age on row 0 (the last row of the rollout before; None: 0)
    A life begins on the row after a death or a round's end. -> [T+1, n] int64"""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    rs = torch.zeros(T + 1, n, dtype=torch.bool)
    rs[1:] = (A[1:, :, ix["died"]].float() > 0.5) | (dn > 0.5)
    tt = torch.arange(T + 1)[:, None].expand(T + 1, n)
    last = torch.cummax(torch.where(rs, tt, torch.full_like(tt, -1)), 0).values
    l0 = torch.zeros(n, dtype=torch.long) if life0 is None else life0.long()
    return torch.where(last >= 0, tt - last, l0[None, :] + tt)


AUX_BEL_AGE = 3000.0 / 400.0                                 # (the v0.2 input: min(belief age x 400, 3000) / 3000: ages up to 7.5 s)


def aux_known(bel, life, secs, dt=0.025):
    """(--aux-fresh) may `place` and `near` be asked on this frame: his life is `secs` old or older, or he has seen or heard
    the enemy since it began (his belief, as his inputs have it, is not older than his life).
      bel   [rows, n, 5]: his raw inputs "believes anything", the believed place (forward, left, up) / 1500, the belief's
            age (min(age x 400, 3000) / 3000; 1 also when nothing is believed);  life [rows, n] frames -> [rows, n] bool"""
    import torch
    ok = bel[..., 0] > 0.5
    ag = bel[..., 4]
    bt = torch.where(ok & (ag < 0.99999), ag * AUX_BEL_AGE, torch.full_like(ag, 99.0))
    ls = life.float() * dt
    return (ls >= secs) | (bt <= ls + 1e-3)


def aux2_labels(A, dn, bel, ix, fr, fw, nw, guess, near, fresh, unseen, tw, tail=None, life0=None, chunk=4096):
    """(v0.2.2: --aux-tail, --aux-fresh, --aux-unseen) every label of the --aux lesson for one rollout, as aux_labels,
    aux_guess and aux_near make them, and then:
      tail   (--aux-tail) the rows of the rollout before's last `tw` frames are put in front (their truth `a`, `dn`), so
             that their windows run on into this rollout; a label there counts only where it was missing at the update
             before (its masks `m`, `km`, `nm`): the frames whose window ran past that rollout's end
      fresh  (--aux-fresh, seconds) `place` and `near` (all four of its masks) only where aux_known (his life's age by
             aux_life from `life0`; his belief from `bel`, [T+1, n, 5])
      unseen (--aux-unseen) `near` now and later only where the enemy is not in view at the frame (its masks 2 and 3)
      A [T+1, n, cols] (float16 as the trainer keeps it), dn [T, n]; fr, fw, nw the windows; guess / near: aux_guess /
      aux_near asked. -> dict: Y, M, C, K, KM, N, NM (the trainer's AUX_Y ... AUX_NM; None where not asked) over
      len(tail) + T rows; tw (the rows in front); life (the age on the last row, for the next rollout); tail (this
      rollout's last `tw` frames, for the next update; None when tw is 0); stats (numbers for the record)"""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    assert 0 <= tw <= T, (tw, T)
    TW = 0 if tail is None else int(tail["a"].shape[0])
    Ae = A if not TW else torch.cat([tail["a"], A])
    De = dn if not TW else torch.cat([tail["dn"], dn])
    out = {k_: [] for k_ in ("Y", "M", "C", "K", "KM", "N", "NM")}
    for c0_ in range(0, n, chunk):
        a_, d_ = Ae[:, c0_:c0_ + chunk].float(), De[:, c0_:c0_ + chunk]
        y_, m_, c_ = aux_labels(a_, d_, ix, fr)
        out["Y"].append(y_.half())
        out["M"].append(m_)
        out["C"].append(c_.to(torch.uint8))
        if guess:
            k_, m_ = aux_guess(a_, d_, ix, fw)
            out["K"].append(k_.to(torch.uint8))
            out["KM"].append(m_)
        if near:
            k_, m_ = aux_near(a_, d_, ix, nw)
            out["N"].append(k_.to(torch.uint8))
            out["NM"].append(m_)
    R = {k_: (torch.cat(v_, 1) if v_ else None) for k_, v_ in out.items()}
    st = {}
    life = aux_life(A, dn, ix, life0)
    keep = None
    if fresh > 0:
        keep = aux_known(bel, life, fresh)
        kc = keep[:T]
        hid = (A[:T, :, ix["en_alive"]].float() > 0.5) & (A[:T, :, ix["en_in_view"]].float() <= 0.5)
        cut = hid & ~kc
        st["fresh_cut"] = round(float(cut.sum()) / max(1.0, float(hid.sum())), 4)      # of the frames `place` would be asked on
        st["fresh_cut_old_belief"] = round(float((cut & (bel[:T, :, 0] > 0.5)).sum()) / max(1.0, float(cut.sum())), 4)    # ... of those, with a belief from before his life
        kx = kc if not TW else torch.cat([tail["keep"], kc])
        R["M"][..., 0] &= kx
        if R["NM"] is not None:
            R["NM"] &= kx[..., None]
    if unseen and R["NM"] is not None:
        R["NM"][..., 0] = R["NM"][..., 2].clone()
        R["NM"][..., 1] = R["NM"][..., 3].clone()
    if TW:
        add_ = {}
        for q_, k_ in (("M", "m"), ("KM", "km"), ("NM", "nm")):
            if R[q_] is not None:
                R[q_][:TW] &= ~tail[k_]
                add_[q_] = [round(float(x_) / max(1.0, float(y_)), 4) for x_, y_ in zip(R[q_][:TW].sum((0, 1)).tolist(), R[q_][TW:].sum((0, 1)).tolist())]
        st["tail_added"] = add_                              # per mask: the labels the tail adds / the labels of this rollout's own frames
    R["tw"], R["life"], R["stats"], R["tail"] = TW, life[T].clone(), st, None
    if tw > 0:
        s_ = slice(TW + T - tw, TW + T)
        R["tail"] = dict(a=A[T - tw:T].clone(), dn=dn[T - tw:].clone(), keep=None if keep is None else keep[T - tw:T].clone(),
                         m=R["M"][s_].clone(), km=None if R["KM"] is None else R["KM"][s_].clone(), nm=None if R["NM"] is None else R["NM"][s_].clone())
    return R


def way_measure(store, keep=50, least=30, same=200.0):
    """(WAYS) how predictable his ways are, counted as tools/pro_yardsticks.py counts the pros' (way_labels: 43% for them,
    57% for v0.1 on recorded games): of his trips between the same two places, the share on the commonest way.
      store  {map: {(from, to): [a trip's path as 48 numbers, 16 points along it; the newest last]}}
    For every pair with `least` trips or more, its newest `keep`: a trip joins the way whose first trip lies nearest,
    within `same` units on average along the path, else it opens a new way; then every trip goes to the nearest way once
    more; the pair's number is the share of its trips on the way with the most. A map's number is the mean of its
    pairs'. The number of ways found grows with the number of trips, so the count is always over the same number.
    -> {map: {"commonest": per cent, "pairs": n, "trips": n}}"""
    out = {}
    for mp_ in sorted(store):
        sh, nt = [], 0
        for key in sorted(store[mp_]):
            tr = store[mp_][key][-keep:]
            if len(tr) < least:
                continue
            P = np.asarray(tr, np.float64).reshape(len(tr), -1, 3)
            lead = [0]
            for i in range(1, len(P)):
                if np.linalg.norm(P[lead] - P[i], axis=2).mean(1).min() > same:
                    lead.append(i)
            lab = np.linalg.norm(P[:, None] - P[lead][None], axis=3).mean(2).argmin(1)
            sh.append(float(np.bincount(lab).max()) / len(P))
            nt += len(P)
        if sh:
            out[mp_] = dict(commonest=round(100.0 * float(np.mean(sh)), 1), pairs=len(sh), trips=nt)
    return out


def gru_layout(done_h, dev):
    """(--learn-nosync) gru_seq's cut of the stretches worked out on the host from the done flags done_h [T, B] (a CPU
    tensor): the same integers gru_seq works out on the card, sent over without waiting for it -> dict(reset, S, L, flat,
    nz, h0rows) (flat, nz, h0rows on dev)"""
    import torch
    T, B = done_h.shape
    dn = done_h > 0.5
    st = torch.ones(T, B, dtype=torch.bool)
    st[1:] = dn[:-1]
    if not bool(st[1:].any()):
        return dict(reset=False)
    stb = st.t().reshape(-1)
    sid = torch.cumsum(stb.long(), 0) - 1
    S = int(sid[-1]) + 1
    idx = torch.arange(B * T)
    first = idx[stb]
    pos = idx - first[sid]
    L = int(pos.max()) + 1
    flat = pos * S + sid
    from0 = (first % T) == 0
    nz = torch.nonzero(from0).squeeze(1)
    h0rows = first[from0] // T
    pin = dev.type == "cuda"

    def up(x):
        return (x.pin_memory() if pin else x).to(dev, non_blocking=pin)
    return dict(reset=True, S=S, L=L, flat=up(flat), nz=up(nz), h0rows=up(h0rows))


def gru_seq(cell, e, h0, done, lay=None):
    """(--fast-gru, B-237) his memory over whole sequences by the library's GRU (cuDNN on the card), the same numbers as
    stepping the GRUCell frame by frame with the memory reset after every frame whose done flag is set:
        h_t = cell(e_t, h_{t-1} * (1 - done_{t-1})),  h_{-1} = h0
      cell  the trainer's nn.GRUCell (its four weights are used as they are: the gradient reaches them)
      e     [T, B, In] the encoder's output (with the attention part's added)
      h0    [B, H] the memory each player starts the rollout with
      done  [T, B] 1 where the memory is reset after that frame (the simulator's done: a game's or round's start or end;
            a death only in movement and jump runs, never in a game)
    -> [T, B, H] the memory after each frame (before its reset), as the frame-by-frame loop's.
    Each player's frames are cut into stretches at his resets; a stretch starts from h0 (the rollout's first) or from
    zeros (after a reset), so the cut is exact. The stretches are laid side by side, padded at their ends to the
    longest; a GRU only looks back, so the padding changes nothing that is read out (and gets no gradient).
      lay   (--learn-nosync) gru_layout()'s cut of these players, made on the host: the same integers, no waits for the card"""
    import torch
    T, B = done.shape
    if h0.dtype != e.dtype:
        h0 = h0.to(e.dtype)
    w = [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
    if e.dtype != w[0].dtype:
        w = [p.to(e.dtype) for p in w]
    if lay is not None:
        if not lay["reset"]:
            return torch._VF.gru(e, h0[None].contiguous(), w, True, 1, 0.0, cell.training, False, False)[0]
        S, L, flat = lay["S"], lay["L"], lay["flat"]
        ef = e.transpose(0, 1).reshape(B * T, e.shape[-1])
        P = ef.new_zeros(L * S, e.shape[-1]).index_copy(0, flat, ef).view(L, S, e.shape[-1])
        hi = h0.new_zeros(S, h0.shape[-1]).index_copy(0, lay["nz"], h0[lay["h0rows"]])
        out = torch._VF.gru(P, hi[None], w, True, 1, 0.0, cell.training, False, False)[0]
        return out.reshape(L * S, -1).index_select(0, flat).view(B, T, -1).transpose(0, 1).contiguous()
    dn = done.detach() > 0.5
    st = torch.ones(T, B, dtype=torch.bool, device=e.device)       # a stretch starts here: the first frame, or after a reset
    st[1:] = dn[:-1]
    if not bool(st[1:].any()):                                     # no reset inside: the whole sequences in one go
        return torch._VF.gru(e, h0[None].contiguous(), w, True, 1, 0.0, cell.training, False, False)[0]
    stb = st.t().reshape(-1)                                       # player by player, frame by frame
    sid = torch.cumsum(stb.long(), 0) - 1                          # each frame's stretch
    S = int(sid[-1]) + 1
    idx = torch.arange(B * T, device=e.device)
    first = idx[stb]                                               # each stretch's first frame
    pos = idx - first[sid]                                         # a frame's place in its stretch
    L = int(pos.max()) + 1
    flat = pos * S + sid                                           # its row in the stretches laid side by side
    ef = e.transpose(0, 1).reshape(B * T, e.shape[-1])
    P = ef.new_zeros(L * S, e.shape[-1]).index_copy(0, flat, ef).view(L, S, e.shape[-1])
    from0 = (first % T) == 0                                       # the stretches that start the rollout carry h0, the rest zeros
    hi = h0.new_zeros(S, h0.shape[-1]).index_copy(0, torch.nonzero(from0).squeeze(1), h0[first[from0] // T])
    out = torch._VF.gru(P, hi[None], w, True, 1, 0.0, cell.training, False, False)[0]
    return out.reshape(L * S, -1).index_select(0, flat).view(B, T, -1).transpose(0, 1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun,aerowalk,lostworld")
    ap.add_argument("--slow-mem", type=int, default=0,
                    help="(v0.3 candidate, 2026-10-14; sim/slowmem.py) 1: give him the slow memory: a second GRU (--slow-size) that ticks every "
                         "--slow-every frames on his fast memory and the encoder's mean, read by every output through a door that starts at "
                         "zero, taught over the last --slow-ring ticks (minutes) from a ring of its stored inputs. A network that has the part "
                         "keeps it whatever this says; 0 and a network without it: the trainer as before")
    ap.add_argument("--slow-size", type=int, default=256, help="(--slow-mem) the slow GRU's width (a new part only)")
    ap.add_argument("--slow-in", type=int, default=128, help="(--slow-mem) the width of its input squeeze (a new part only)")
    ap.add_argument("--slow-every", type=int, default=48, help="(--slow-mem) frames from tick to tick (a new part only; --steps must be a "
                    "whole number of ticks: 48 = 1.2 s, 8 ticks a rollout of 384)")
    ap.add_argument("--slow-ring", type=int, default=-1, help="(--slow-mem) ticks before the rollout the gradient reaches (320 x 1.2 s = 6.4 min; "
                    "-1: the network's own or 320; 0: no ring, the slow state carried as the fast one is)")
    ap.add_argument("--head", default="",
                    help="(v0.4, docs/v0.4/BUILD_v0.4.md; sim/head.py) give him the head: a layout as JSON text or a JSON file of "
                         "head.layout()'s arguments, or 'default'. A slow GRU that ticks every 8 frames on his fast memory, the encoder's "
                         "mean, a read of its store of three minutes and the simulator's events; its plan enters his fast GRU through "
                         "head.plan_in and its target and way are added to his intention's and his way's logits, all at zero to begin "
                         "with. A network that has the part keeps it (and its layout) whatever this says; '' and a network without it: "
                         "the trainer as before")
    ap.add_argument("--attn-mem-query", type=int, default=0,
                    help="(v0.4, the proposal's change 4; sim/attn.py \"mem\") 1: the attention part's second block takes its query also "
                         "from his memory of the frame before (h_{t-1}, read at half precision) through a layer at zero added to the "
                         "query: he answers exactly as before. The learning step reads h_{t-1} as he played it (kept on the host at half "
                         "precision, players x steps x 512 x 2 bytes): no gradient from the query into his memory. A network whose "
                         "layout has it keeps it whatever this says")
    ap.add_argument("--ordered-heads", type=int, default=0,
                    help="(v0.4, the proposal's change 7) 1: his choices are drawn in order: the intention (his target) first, then his "
                         "way, then the switch to his legs, then the weapon key, each with the choice drawn before it through a table of "
                         "its own (a row a choice before, at zero: he answers exactly as before) added to its logits. The checkpoint "
                         "keeps the order (\"ordered\") and the tables (order.*); a network that has them keeps them")
    ap.add_argument("--head-store-half", type=int, default=0,
                    help="(--head) 1: the head's store kept at half precision on the card (each slot rounded to float16 as it is written, in "
                         "play, in the learning step and on the servers alike: the layout's store_half), half its memory")
    ap.add_argument("--head-lr-scale", type=float, default=0.25, help="(--head) the head's learning rate as a share of the rest's (its own "
                                                                      "optimiser group; plan_in is the head's)")
    ap.add_argument("--head-v", type=float, default=0.5, help="(--head) the weight of the head's two values (on its ticks: v_short against "
                                                              "his returns, v_long against the long count's at --long-gamma)")
    ap.add_argument("--head-win", type=float, default=0.1, help="(--head) the weight of the win head's lesson: the band of his final score "
                                                                "margin, from info['aux'] win_game / win_band (HEAD_EVENTS=1; BUILD_v0.4.md "
                                                                "3a): a game that ends in the rollout gives its ticks the true band, one that "
                                                                "goes on its forecast at its last tick in the rollout (a value at gamma 1)")
    ap.add_argument("--head-win-true", type=float, default=1.0, help="(--head) ... the weight of a tick with the true band beside one with a "
                                                                     "forecast for its target")
    # v0.4.3 (docs/v0.4.3/RUN_v0.4.3.md, "The strategy head"; sim/head2.py): a small slow GRU ticking with the brain; a plan into
    # his fast GRU's input and a bias on his intention's logits, both at zero to begin with; it learns from its own two-minute value
    ap.add_argument("--head2", type=int, default=0, help="v0.4.3: 1 = the strategy head (sim/head2.py; a network without one gets one that answers "
                                                         "exactly as before). A network that has one keeps it whatever this says; 0 and a network without: as before")
    ap.add_argument("--head2-size", type=int, default=256, help="(--head2, a new head) its GRU's width")
    ap.add_argument("--head2-inp", type=int, default=256, help="(--head2, a new head) the squeeze of its inputs before the GRU")
    ap.add_argument("--head2-plan", type=int, default=64, help="(--head2, a new head) the plan's width")
    ap.add_argument("--head2-ctrl", type=int, default=4, help="(--head2, a new head) the slot for the 'in control' readout (B-280; zeros without one)")
    ap.add_argument("--head2-ctrl-src", default="", help="(--head2) what the ctrl slot reads: none (zeros), belief or both (the 'in control' "
                                                        "readout of that name, --control-src; its chances - 0.5, detached). Empty: the network's "
                                                        "head's own (none for a new head); a value is written into the head's layout")
    ap.add_argument("--head2-off", default="", help="(--head2, a new head) parts of its input left out (zeros), e.g. 'hands,ctrl' "
                                                    "(of brain, trk, trz, ahead, ctrl, obs, hands)")
    ap.add_argument("--head2-gamma", type=float, default=0.9998, help="(--head2, a new head) its value's and advantage's discount (0.9998: about two minutes)")
    ap.add_argument("--head2-lr-scale", type=float, default=1.0, help="(--head2) its learning rate as a share of --lr (its own group; plan_in is in it)")
    ap.add_argument("--head2-pg", type=float, default=1.0, help="(--head2) the weight of its own policy-gradient term (the bias on his intention, "
                                                                 "its own advantage; live: H2_PG, a factor on it)")
    ap.add_argument("--opt-small-items", type=int, default=0, help="(b1.2c, SM_ITEMS) an optimizer's state saved before the network was widened (tools/items_init.py) is carried over: the new inputs' columns of the encoder and the small tokens' marks get "
                                                                   "no first moment and the median second moment of their parameter (a zero one makes Adam's first steps on them huge); their new first layer starts fresh. Does nothing to a state that fits")
    ap.add_argument("--head2-sole", type=int, default=0, help="(--head2, b1.3a) the head alone learns his target choice: the hands' target logits take no lesson (policy, entropy, teachers: nothing reaches his memory through them) "
                                                              "and their rows of pi stay as they are; the head's lesson has the target's entropy bonus. b1.2a's blowup: two learners on different pay added to one logit")
    ap.add_argument("--head2-copy", type=float, default=0.0, help="(--head2, b1.3a; owner 2026-11-02) the weight of a lesson that teaches the head's own target choice (softmax of its "
                                                                   "target layer, the gate left out) to copy his choice as the hands make it (their distribution, a number), by KL, on the "
                                                                   "frames his intention is read and the head has a state. Its gradient reaches the head only. 0: none")
    ap.add_argument("--head2-mix", type=float, default=-1.0, help="(--head2, b1.4a) his target choice moved this far from the hands' to the head's own at the start "
                                                                  "(-1: the network's own; live: H2_MIX, the value itself, played and learnt at the value of each rollout)")
    ap.add_argument("--head2-add", type=int, default=0, help="(--head2, 1.3b) the head's own target scores added to the hands' (head2.add 1): one set of "
                                                              "target logits, the hands' rows plus target(s), with target at zero for a new head (he answers exactly as "
                                                              "before). One lesson learns them: the hands' policy term (his own advantage) on a share 1 - c of the "
                                                              "target's gradient, the head's own term (its advantage) on c, c = --head2-pg x live H2_PG (0 to 1). "
                                                              "Both reach the hands' rows, the fast memory, the head's target layer and its GRU. Not with --head2-sole")
    ap.add_argument("--head2-norm-cap", type=float, default=0.0, help="(--head2-add, 1.3b) a soft cap on the size (centred length) of each part of his "
                                                                        "target scores, the hands' rows and the head's own, on read frames: above it a pull back of "
                                                                        "--head2-norm-w x (size - cap)^2; nothing below it. 0: none. The parts may oppose (the head's "
                                                                        "part is a correction); their sizes may not run away (owner, 2026-11-03)")
    ap.add_argument("--head2-norm-w", type=float, default=0.01, help="(--head2-norm-cap) the pull's weight")
    ap.add_argument("--head2-l2", type=float, default=0.0, help="(--head2-add, 1.3b; owner 2026-11-03: \"I don't see why you would use different weights for "
                                                               "the two\") decoupled weight decay (AdamW's L2) on both parts' own weights, one coefficient: the "
                                                               "hands' 17 target rows of pi and the head's target layer shrink by lr x this a step; live H2_L2 "
                                                               "(the value itself). An L2 in the loss went through Adam's scaling: dry runs of 11-03")
    ap.add_argument("--head2-lam", type=float, default=-1.0, help="(--head2, 1.3b) the lambda of the head's own advantage (-1: --lam). 0.995: about 5 s of credit")
    ap.add_argument("--cmb-g", type=float, default=-1.0, help="(1.7, a network with the combat order: tools/order_init.py; COMBAT=1) the share "
                                                               "of his readings the order is asked at (live CMB_G; -1: the file's own)")
    ap.add_argument("--padd", type=float, default=-1.0, help="(1.7) the pointer's scores added to the targets' and the ways' (live PADD; -1: the file's)")
    ap.add_argument("--pass-odds", type=float, default=0.0, help="(1.7, COMBAT) the brain's lesson of the odds that the enemy passes each "
                                                                "candidate within 1, 2, 4 s (sim/passodds.py): its weight (live PASS_W); a network that "
                                                                "has the readout keeps it; 0 and none: off")
    ap.add_argument("--pass-warm", type=float, default=30.0, help="... minutes over which its lesson rises from nothing")
    ap.add_argument("--head2-fpg", type=float, default=-1.0, help="(1.7, the fire push) the share of the fire key's credit moved from the hands' "
                                                                 "term to the head's own (live H2_FPG); -1: none (the hands' term alone)")
    ap.add_argument("--fadd", type=float, default=-1.0, help="(1.7, a network with the fire push) its scores' add on the fire key (live FADD; "
                                                            "-1: the file's own)")
    ap.add_argument("--opt-cold-ok", action="store_true", help="(1.7a) on --resume, an opt.pt that does not fit the network's groups starts the "
                                                               "optimizer cold; without it the trainer stops (1.4c's resume chain met a cold start silently)")
    ap.add_argument("--held", type=int, default=0, help="(2.1c, --head2) 1: the held draw is built in: a trip under it (a coin a trip, share --held-g, "
                    "live HELD_G) plays the highest of his target scores plus random numbers drawn once a trip (at its end: reached, gone, "
                    "a spawn; 'nothing': once a second), read five times a second; no lock, no keep choice. 0: nothing changes")
    ap.add_argument("--held-g", type=float, default=-1.0, help="(--held) the share at the start (-1: the file's own, 0 for a file without it). "
                    "Each league network plays at the share in its own file")
    ap.add_argument("--plan", type=int, default=0, help="(2.1c, sim/slowplan.py; needs --head2 and --held 1) 1: the slow plan in shadow: from the "
                    "head's state at a keep reading, his own target odds averaged over the next head ticks (--plan-horizons), refreshed every "
                    "--plan-every ticks and at a new draw, taught from his own fast odds after the reading. Nothing reads it (readouts only). "
                    "0 = off (a checkpoint that has one keeps it, unread)")
    ap.add_argument("--plan-lr", type=float, default=3e-4, help="... its own Adam's rate")
    ap.add_argument("--plan-every", type=int, default=5, help="... its refresh, in head ticks (5 = 1 s)")
    ap.add_argument("--plan-horizons", type=str, default="10,25", help="... its horizons, in head ticks (10 = 2 s, 25 = 5 s); a new plan only "
                    "(a checkpoint's plan keeps its own)")
    ap.add_argument("--pull", type=int, default=0, help="(2.1d, the pull; needs --plan 1, --held 1 and a network whose head has the slow plan inside: "
                    "tools/plan_init.py add) 1: his target logits as played = the hands' rows + the head's adds + PULL_G x log(max(the plan's odds of "
                    "the horizon --pull-h, --pull-floor)); the plan's odds made from the head's state at a keep reading every --plan-every readings "
                    "and where his numbers are drawn anew, held between; the same vector (kept a frame) added in every pass of the learner. The "
                    "plan learns on the learner's copy (its own Adam), from his odds before the pull. 0: no pull (a file's pull_g set to 0)")
    ap.add_argument("--pull-g", type=float, default=-1.0, help="(--pull) its strength at the start (-1: the file's own); live PULL_G (0 to 5). Each "
                    "league network pulls at the strength in its own file")
    ap.add_argument("--pull-h", type=int, default=-1, help="(--pull) which of the plan's horizons pulls (an index; -1: the file's own)")
    ap.add_argument("--pull-floor", type=float, default=0.01, help="(--pull) the plan's odds floored here before the log (written into the file's layout)")
    ap.add_argument("--slow-half", type=int, default=0, help="(2.1e, the head's slow halves; sim/slowhalf.py; needs --pull 1 and a network with the halves "
                    "inside its head: tools/slow_init.py add) 1: every seat's slow halves tick in the rollout (at their clock, at a trip's end, at a "
                    "change of mind; reset at a death), each learns the fast plan's lesson on the learner's copy (its own Adam, top-level slow_opt; "
                    "the decay of rule 11 on its last layer at the live H2_L2); the picked one (live SLOW_PICK) plays: the pull's source mixed "
                    "(live SLOW_MIX) and the read-back into the head's input (live SLOW_BACK). Readouts rec['slow']. 0: the halves are not "
                    "stepped (a file's mix and back set to 0)")
    ap.add_argument("--slow-clocks", type=str, default="5,10,20", help="(--slow-half) each half's clock, in head ticks (5 = 1 s); as many as the "
                    "file has halves (written into the file's layout)")
    ap.add_argument("--outlook", type=int, default=0, help="(2.1f, the outlook; sim/outlook.py; needs --pull 1 and a network whose head has the outlook "
                    "inside: tools/out_init.py add) 1: the outlook learns silently on the learner's copy (its own Adam, top-level out_opt; the labels' "
                    "statistics in out_stats; the decay of rule 11 on its last layer at the live H2_L2) from every keep reading of his on a held trip; its "
                    "term on his target scores: live OUT_G x the picked kind's (live OUT_PICK) centred outlook (standardised units); trial trips (live OUT_TRIAL: a "
                    "share of his new draws on a held trip to a target drawn evenly among those his map has, held to the trip's end, off-policy: out "
                    "of every target lesson, in the outlook's). Readouts rec['outlook']. 0: not taught or played (a file's out_g set to 0)")
    ap.add_argument("--out-kinds", type=str, default="seg,ret,all8,win8,win5", help="(--outlook) the label kinds, as the file's layout names them (in its order)")
    ap.add_argument("--out22", type=int, default=0, help="(2.2a, docs/runs/2.2/DESIGN.md; needs --outlook 1, --control, --map-sense, DESC_OX=1, "
                    "FIGHT_TRUTH=1, CONTROL_TRUTH=1 and a network with 2.2a's parts inside its head: tools/out22_init.py add) 1: the tracker "
                    "(sim/tracker.py), the desc outlooks (sim/desc22.py), the facts of both outlooks and the head's second value (the win chance with "
                    "the items) learn silently, each with its own Adam; the attack readouts; live OUT_SRC (0 the built outlook's term plays, 1 desc's). "
                    "Readouts rec['out22']. 0: none of it (a file's out_src set to 0)")
    ap.add_argument("--fight22", type=int, default=0, help="(2.2b, docs/runs/2.2/2.2b/CARD.md) the fight network (sim/fightnet.py, the checkpoint's "
                    "\"fight22\": tools/fight22_init.py) beside the item picker: its readings at each keep reading, the one list (live FGT_G), practice "
                    "trips (live PRACTICE_P), its weapon nudge (live FGT_W), its own lesson and Adam; the tracker and its pass odds learn without the "
                    "outlook. Needs FIGHT=1, NEAR_MISS=1, PAY_SPLIT=1 in the simulator, --held 1, --head2-pay items_win")
    ap.add_argument("--fight22-lr", type=float, default=1e-4, help="(--fight22) the fight network's rate (its own Adam)")
    ap.add_argument("--fgt-g", type=float, default=-1.0, help="(--fight22) the start of live FGT_G: the share of his new trips whose list has the "
                    "fight options in it (with the same share \"the enemy\" and the places shut in the item picker); -1: the file's")
    ap.add_argument("--fgt-w", type=float, default=-1.0, help="(--fight22) the start of live FGT_W: its weapon scores' factor on the hands' weapon logits; -1: the file's")
    ap.add_argument("--practice-p", type=float, default=0.0, help="(--fight22) the start of live PRACTICE_P: the chance a new trip is a practice trip")
    ap.add_argument("--h2-wadd", type=float, default=-1.0, help="(--fight22) the start of live H2_WADD: the item picker's weapon push (head2.wadd); -1: the file's")
    ap.add_argument("--fgt-gate", type=float, default=-30.0, help="(--fight22) the start of live FGT_GATE: the hands' new token 'fight22' (-30 shut .. 0 open)")
    ap.add_argument("--fgt-nudge", type=float, default=6.0, help="(--fight22) a practice trip's dealt weapon: this added to its weapon key's logit for the trip")
    ap.add_argument("--practice-secs", type=float, default=4.0, help="(--fight22) a practice trip is held until he arrives, meets the enemy or this many seconds")
    ap.add_argument("--h2-choice-warm", type=int, default=10, help="(--fight22, change 8) the item picker's first updates: its forecast learns, its "
                    "choice lesson (target and weapon terms) is off")
    ap.add_argument("--h2-freeze", type=int, default=0, help="(2.2b restart, 11-17) 1: through the run's first --h2-choice-warm updates (counted by "
                    "metrics.jsonl's lines, so a resume does not start the window again) the whole item picker (head2) is frozen except its forecast's "
                    "last layer (v, ins_vv): no gradient, no decay, no Adam movement on any other of its parameters (the tracker and the slow plan "
                    "inside it included); their largest difference to the start is logged every update (h2_freeze) and put back if it is not 0")
    ap.add_argument("--h2-wsc-freeze", type=int, default=0, help="(2.2b restart, 11-17) 1: the item picker's weapon scores (head2.wsc, head2.winp) "
                    "learn nothing for the whole run: no gradient, no decay, no Adam movement; their largest difference to the start logged every update")
    ap.add_argument("--win-scale-items", type=float, default=1.0, help="(--fight22, change 9) the item picker's win-chance part x this (measured on the start's games)")
    ap.add_argument("--win-scale-fight", type=float, default=1.0, help="(--fight22, change 9) the fight network's win-chance part x this (measured on the start's games)")
    ap.add_argument("--lever", type=int, default=0, help="(2.2c, docs/runs/2.2/2.2c/CARD.md change 2; with --fight22 1 and a fight network of the "
                    "lever's layout: tools/lever22_init.py) THE AGGRESSION LEVER: the fight network's one number x live LEV_G added to the item "
                    "picker's score of 'the enemy' (rounded to half precision, stored as played); no fight options, no practice, no weapon "
                    "nudge, nothing shut; it learns by PPO from his every target decision with its own pay; its two forecasts as 2.2b's")
    ap.add_argument("--lev-g", type=float, default=0.0, help="(--lever) the start of live LEV_G: the lever's share (0: he plays as without it)")
    ap.add_argument("--near23", type=int, default=0, help="(2.3c, docs/runs/2.3/2.3c/CARD.md change 1; the simulator's NEAR23=1, --head2, --held 1) "
                    "THE ITEM PICKER'S 8 NEARBY-PICKUP ROWS: one shared scorer (sim/near23.py, the policy's 'near', its own Adam 'nr_opt' at "
                    "--near-lr, the decay H2_L2 on its layers from the first update) on each row's numbers and the item picker's state, its "
                    "scores in the one target list beside the 17 (the action's value 17 + the row), held dice by place; its gradient only "
                    "in the item picker's own term. Live NEAR_ROWS (0: masked out exactly; above: OFF x (1 - share) on the rows' logits); the "
                    "league's seats never play them. 0: nothing of it")
    ap.add_argument("--near-rows", type=float, default=0.0, help="(--near23) the start of live NEAR_ROWS (0 .. 1)")
    ap.add_argument("--near-lr", type=float, default=1e-4, help="(--near23) the scorer's Adam's rate")
    ap.add_argument("--near-hid", type=int, default=64, help="(--near23) the scorer's width (a new scorer only; a file's keeps its own)")
    ap.add_argument("--near-base", type=float, default=0.0, help="(2.4a, --near23) base offset added to nearby-row logits at share 1 (-3.5 matches PULL_G x log(p_plan))")
    ap.add_argument("--near-slot-gumbel", type=int, default=0, help="(2.4a, --near23) 1: draw 8 per-slot Gumbels instead of 256 per-candidate Gumbels")
    ap.add_argument("--w24", type=int, default=0, help="(2.4a) 1: zero-init Linear(N_W24, 256) on W24_FEAT=1 weapon/emerge/pad features into fast GRU, gated by live W24_IN")
    ap.add_argument("--w24-motor", type=int, default=0, help="(2.4e, --w24) 1: motor-only MLP (N_W24 -> 128 -> 65) onto Heads 0..9 only, bypassing GRU and Head 10")
    ap.add_argument("--w24-in", type=float, default=-1.0, help="(2.4a, --w24) start of live W24_IN (0 .. 1; -1: checkpoint's or 0)")
    ap.add_argument("--legs-yaw", type=float, default=1.0, help="(2.4a) scale on self.legs Head 3 (mouse yaw) gate+motor output and c2 look inputs (xl[:, 61:63]); live LEGS_YAW")
    ap.add_argument("--legs-yaw-gate", type=float, default=0.0, help="(2.4e) gate legs_motor Head 3 slice by legs_gate_3 (0: off, 1: gated); live LEGS_YAW_GATE")
    ap.add_argument("--legs-look-fade", type=float, default=0.0, help="(2.4b) fade c2 look inputs (xl[:, 61:63]) out of self.legs (0: on, 1: zeroed); live LEGS_LOOK_FADE")
    ap.add_argument("--turn-mid30", type=int, default=0, help="(3.0a) the 61/35 mouse steps open by the group rule (legs_unify.mid30_offsets: "
                    "each old step's group keeps its chance at every TURN_MID_G), the movement network's turn map extended by nearest neighbour; "
                    "nothing baked into the saved bias (the checkpoint's turn_mid30 carries g); 0: 2.4h's midpoint gate as before")
    ap.add_argument("--dial-test", type=int, default=0, help="(3.0a test only) write other dials into the learner between rollout and learning")
    ap.add_argument("--learn-next-dials", type=int, default=0, help="(3.0a test only) 1: the old fault, the learner left at the next rollout's "
                    "TURN_MID_G, LEGS_SMOOTH_M and dead-token gate (for the test that shows the fix)")
    ap.add_argument("--meld-body", type=int, default=0, help="(3.1a, docs/design/MELD_BODY.md) 1: the body meld: the movement network's whole add "
                    "(legs_door into the fast GRU, the guide, the gate and the motor layer on his logits) times LEGS_G (live), its own weights "
                    "frozen; with --meld-ref the hold: HOLD_W x KL(reference || learner) on the movement outputs. 0: the trainer as before")
    ap.add_argument("--meld-ref", default="", help="(--meld-body) the reference network (a checkpoint; the start): run beside the learner on his seats, never trained, LEGS_G 1")
    ap.add_argument("--legs-g", type=float, default=1.0, help="(--meld-body) the movement network's add on his logits (guide, gate, motor) times this; live LEGS_G")
    ap.add_argument("--door-g", type=float, default=1.0, help="(--meld-body) legs_door's add into his fast GRU times this; live DOOR_G (both 0: the main network alone)")
    ap.add_argument("--hold-w", type=float, default=0.0, help="(--meld-body) the hold's weight on the movement outputs 0, 1, 2, 3, 7 (0 .. 10); live HOLD_W")
    ap.add_argument("--hold-w2", type=float, default=0.0, help="(--meld-body) the hold's weight on every other output of his hands (zoom masked: none) (0 .. 10); live HOLD_W2")
    ap.add_argument("--zoom-mask", type=int, default=0, help="(3.0a, with the simulator's ZOOM_OFF) the zoom output contributes nothing: its logits "
                    "are constants (0, -1e4) in play and learning, so no log-probability, no entropy, no gradient into its rows")
    ap.add_argument("--key-sets", type=int, default=0, help="(3.0c, with the simulator's KEY_SETS) each key output (forward/back, strafe, jump/crouch, "
                    "fire, the weapon key, walk) is scored with what was played: the log-probability of every value that would have played the same "
                    "(the simulator's key_set), so a finger that could not act records no choice (log 1: no gradient) and gets no width bonus; "
                    "a free finger his own draw as before. 0: as before")
    ap.add_argument("--turn-mid-g", type=float, default=1.0, help="(2.4h) gate on dense mouse midpoint bins in Head 3/4 (0: -29.93, 1: open); live TURN_MID_G")
    ap.add_argument("--legs-smooth-m", type=float, default=0.0, help="(2.4h) blend from exact 2.2e turn map (0) to smooth linear turn map (1); live LEGS_SMOOTH_M")
    ap.add_argument("--dead-tok-fade", type=float, default=0.0, help="(2.4h) fade dead emerge/prefire attn tokens to -30 (0: open, 1: -30); live DEAD_TOK_FADE")
    ap.add_argument("--mid-bias-level", type=float, default=0.0, help="(2.4i) restore +ln(n_sub) bias on dense mouse midpoint bins in pi & legs_motor (0..1); live MID_BIAS_LEVEL")
    ap.add_argument("--unmap-fade", type=float, default=0.0, help="(2.4i) fade -10.0 floor on unmapped crouch (H2[2]) & walk (H7[1]) in legs_unify (0..1); live UNMAP_FADE")
    ap.add_argument("--legs-pos-yaw", type=float, default=0.0, help="(2.4i) clamp legs_gate yaw weight g_3 >= 0 with 0.05 leaky grad below 0 (0..1); live LEGS_POS_YAW")
    ap.add_argument("--legs-soft-floor", type=float, default=0.0, help="(2.5a) smooth exp(-10)->0.05 gradient floor in legs_unify Heads 0..3 (0..1); live LEGS_SOFT_FLOOR")
    ap.add_argument("--move25", type=int, default=0, help="(2.5a) 1: train 3-item laps + gap jumps via vr side-critic and mask combat/item heads on course frames")
    ap.add_argument("--no-legs-branch", type=int, default=0, help="(2.5b) 1: drop legs_unify branch completely and allow --no-switch / --fight22 without LEGS_IN")
    ap.add_argument("--opp-legacy-legs", type=int, default=0, help="(2.5c) 1: allow --no-legs-branch 1 learner to play full-strength legacy pol.legs anchors in the league")
    ap.add_argument("--stage1-motor", type=int, default=0, help="(2.5b) 1: train only motor weights (enc, attn, gru, pi, vr), freeze all strategic/belief modules and pass through their ckpt dicts")
    ap.add_argument("--combat-anchor", default="", help="(2.5b) path to combat_anchor_24i.pt for combat KL anchor during Stage-1 motor training")
    ap.add_argument("--combat-kl-w", type=float, default=0.5, help="(2.5b) weight on combat KL anchor loss")
    ap.add_argument("--cgaz-seed-w", type=float, default=0.0, help="(2.5b) initial weight on closed-form Circle-Jump + CGaz seed loss (live: CGAZ_SEED_W)")
    ap.add_argument("--via24", type=int, default=0, help="(2.4b, docs/runs/2.4/2.4b/SPEC.md) 1: learned intermediate via-point bend scorer (sim/via24.py)")
    ap.add_argument("--via-g", type=float, default=0.0, help="(2.4b, --via24) start of live VIA_G (0 .. 1)")
    ap.add_argument("--via-base", type=float, default=-1.0, help="(2.4b, --via24) base offset on candidate bend slots 1..4 vs 0=straight")
    ap.add_argument("--via-lam", type=float, default=0.995, help="(2.4d, --via24) GAE lambda for via24 bend PPO credit (0.998 matches head2 trip horizon)")
    ap.add_argument("--via-h2-adv", type=int, default=0, help="(2.4e, --via24) 1: unify via24 advantage onto head2's exact reward, discount, and critic (ADV_H)")
    ap.add_argument("--via-l2-mult", type=float, default=1.0, help="(2.4f) multiplier on post-step decoupled H2_L2 weight decay for via24 (all params incl. bias) and w24_mot")
    ap.add_argument("--h2-cpay", type=float, default=-1.0, help="(2.4a, --value-parts, --head2) combat pay share into head2 reward + zero-init h2vc critic (0 .. 1; live H2_CPAY; -1: off)")
    ap.add_argument("--h2-hscale", type=float, default=-1.0, help="(2.4a, --head2-add) scale on hands' 17 target logits (1 -> 0 via head2.mix = 1 - s, head2.add = s; live H2_HSCALE; -1: off)")
    ap.add_argument("--clean-fade", type=float, default=-1.0, help="(2.4a) fade 83 legacy cols (b2 holds, pro-cell priors, b22b fight) out of fast hands (live CLEAN_FADE; -1: checkpoint's or off)")
    ap.add_argument("--wpn-med-w", type=float, default=0.0, help="(2.4a, --value-parts) share of weapon-key PPO credit on medium-horizon (--wpn-med-lam) combat+win GAE")
    ap.add_argument("--wpn-med-lam", type=float, default=0.995, help="(2.4a, --wpn-med-w) GAE lambda for medium-horizon weapon-key combat+win credit (0.995 ~ 5 s)")
    ap.add_argument("--vwm", type=int, default=0, help="(2.4e, --wpn-med-w) 1: residual lambda=0.995 critic for wpn_med on top of (v + vpw).detach()")
    ap.add_argument("--logit-l2", type=float, default=0.0, help="(2.4e) function-space logit-variance L2 penalty on via24 and fightnet.lever; live LOGIT_L2")
    ap.add_argument("--norm-sum-l2", type=int, default=0, help="(2.4e) 1: normalized Rule-13 per-update decay on FN, via24, legs_door/motor, and conditional Head 6 decay")
    ap.add_argument("--sum-l2-24g", type=int, default=0, help="(2.4g) 1: step-normalized H2_L2 on fightnet.l3[0] only (plus bias[0]) and all via24 params (no legs decay)")
    ap.add_argument("--lever-fix24", type=int, default=0, help="(2.4e/2.4g, --lever) 1: sum raw Ad_+Aw_ before norm + PPO proximal it_px; 2: keep 50/50 std_adv(Ad_)+std_adv(Aw_) + PPO proximal it_px")
    ap.add_argument("--opt-eps-fix", type=int, default=0, help="(2.4e) 1: clip h2vw/h2vc with head2, exclude h2vw/h2vc/vwm from main clip, eps=1e-5 on FN_OPT & PLAN_OPT")
    ap.add_argument("--readouts24", type=float, default=0.0, help="(2.4a) silent strategic readouts (sim/readouts24.py: fight_win_8s, danger, net_dmg, item races, win_it_8s); live READOUTS24_W")
    ap.add_argument("--readouts24-lr", type=float, default=1e-3, help="(2.4a, --readouts24) its own Adam learning rate")
    ap.add_argument("--readouts24-every", type=int, default=2, help="(2.4a, --readouts24) kept every this many brain ticks (2 = 0.4 s)")
    ap.add_argument("--readouts24-hid", type=int, default=128, help="(2.4a, --readouts24) hidden width")
    ap.add_argument("--value-parts", type=int, default=0, help="(2.3c change 4) 1: ONE VALUE ESTIMATE PER PAY PART: the hands' value = v (combat: "
                    "everything but the items and the win part) + vpi (items: the item group's pay and the way pay) + vpw (the win part); the item "
                    "picker's = its v (items) + h2vw (the win part x --win-scale-items); vpi, vpw, h2vw at zero at the start, their own Adam "
                    "('vp_opt'). Each part learns its own return (GAE of its own pay, the same gamma and lambda); the advantages are those of "
                    "the summed value (GAE is linear: the sum of the parts' advantages). Each part's explained variance in the record")
    ap.add_argument("--lev-from", type=int, default=0, help="(--lever) the rollouts of the run's updates up to this one (its own count, as --h2-choice-warm's) "
                    "play the lever at share 0 whatever LEV_G says; from the next one at LEV_G (2.2c: 10, the lever on from update 11's rollout, "
                    "with the item picker's choices taught again)")
    ap.add_argument("--fight-epochs", type=int, default=2, help="(--fight22) its lesson's passes over the rollout's rows")
    ap.add_argument("--fight-pass-every", type=int, default=4, help="(--fight22) the pass odds' rows: every this-th of his seats at a reading")
    ap.add_argument("--old-judge-replay", type=int, default=0, help="(2.2b's guard) 1: allow a win-chance pay from the item-blind judge (a replay or "
                    "evaluation of an older run's command). Without it a run whose paid win part does not read the items (JUDGE_PAY=1 with an "
                    "accepted JUDGE_ITEMS) is refused")
    ap.add_argument("--out22-lr", type=float, default=1e-3, help="(--out22) the tracker's rate (the desc outlooks and the second value: --plan-lr)")
    ap.add_argument("--keep-g", type=float, default=-1.0, help="(1.4c, a network with the keep choice: sim/head2.py, tools/keep_init.py) the share of his "
                                                               "readings it decides at the start (live KEEP_G; -1: the file's own); the rest the lock rule. "
                                                               "Each league network plays at the share in its own file (none: 0)")
    ap.add_argument("--keepq-g", type=float, default=-1.0, help="(2.1, a network with the keep choice's quiet layer: tools/keep_init.py add --quiet 1) "
                                                                 "the share of his quiet seconds (KEEP_ZONE=1: neither in contact nor arrived) its quiet layer "
                                                                 "decides, of the keep choice's (live KEEPQ_G; -1: the file's own); the rest the lock rule")
    ap.add_argument("--stay", type=float, default=0.0, help="(2.1, sim/stay.py) the stay value: keeping his target beats a new draw by this much, taught "
                                                            "from the keep forks (--branch-keep); its rate's factor (live STAY_W; 0 stops the lesson). "
                                                            "0 = off (a checkpoint that has one keeps it, unread)")
    ap.add_argument("--stay-lr", type=float, default=5e-4, help="... its own Adam's rate at weight 1")
    ap.add_argument("--stay-hid", type=int, default=128, help="... its hidden layers")
    ap.add_argument("--keep-teach", type=float, default=0.0, help="(2.1) the keep choice's lesson toward the stay value's sign: at every keep reading of "
                    "his seats (whoever decided it), both layers (the zone layer in contact and arrived, the quiet layer in quiet) are taught "
                    "p(re-decide) = sigmoid(-stay value / its scale), a cross-entropy on its own layers only (the head's state, the hands' memory "
                    "and the stay value detached). Its weight (live KEEP_TEACH). All run: what holds the choice against the drift. 0 = off")
    ap.add_argument("--branch-keep", type=int, default=0, help="(2.1, build 3) 1: the frozen moments are KEEP AGAINST A NEW DRAW (sim/branch.py "
                    "start_keep): two branches a moment, his held target forced in one, a target drawn from his own scores in the other; the "
                    "stay value's lesson (--stay) and <run>/stay_forks.jsonl (M1's data). 0: the branches as before")
    ap.add_argument("--branch-keep-long", default="quiet", help="... the kinds of moment read over the long window (comma: quiet, contact, "
                    "arrived; with --branch-long 1); the others over --branch-win")
    ap.add_argument("--branch-zone-p", type=float, default=0.5, help="... the share of the keep forks' moments taken among the seats in contact or "
                    "arrived (live BRANCH_ZONE_P); quiet moments are read over the long window (--branch-long-secs), the others over --branch-win")
    ap.add_argument("--head2-wpg", type=float, default=-1.0, help="(1.5a, part B; --head2) the share of the weapon key's credit moved from the hands' "
                                                                  "advantage to the head's own (its own clipped term, the head's advantage, on the frames "
                                                                  "his hand read the key): the main term keeps 1 - c of the key's gradient, the head's term "
                                                                  "c. Live H2_WPG (0 to 1). -1: off (the trainer as before)")
    ap.add_argument("--habit-p", type=float, default=-1.0, help="(1.5a, part C) the share of the league seats' lives played with a weapon habit (drawn per "
                                                                "life, a stream of its own; never his own seats): a push on the frozen network's weapon-key "
                                                                "logits. Live HABIT_P. -1: off (no draws: the trainer as before)")
    ap.add_argument("--habit-push", type=float, default=2.0, help="(--habit-p) the push on the leaning weapon's logit while owned with ammunition; the pros' "
                                                                  "hand: this times the pros' share of each owned weapon (rockets, rail, lightning)")
    ap.add_argument("--habit-kinds", default="pro:1,rg:1,rl:1", help="(--habit-p) the habits' weights: pro (the pros' weapon by distance in view, "
                                                                     "their travelling weapon out of view: docs/pro_tables.json, sim/pro_hand.json), "
                                                                     "rg (rail leaner), rl (rocket leaner)")
    ap.add_argument("--head2-chrono-lo", type=float, default=0.0, help="(--head2, 1.3b, a new head) its update gate's time scales evenly in log from this to "
                                                                       "--head2's chrono (300 ticks); 0: evenly from 1 to 300 (as before)")
    ap.add_argument("--head2-pay", default="all", choices=("all", "combat_win", "win", "items_win"), help="(--head2, b1.2a) what its value and advantage count: his whole pay, or combat (frags, deaths, damage) plus the win part, not the item pay; "
                    "(2.1) win: the win-chance stream alone (--ins-pay-win's stream: no entry of the pay table) for the head's OLDER parts too (its target scores, the keep choice, its weapon and fire parts)")
    ap.add_argument("--ins-pay-win", type=float, default=0.0, help="(2.1; the owner, 2026-11-11: the head is paid by the win chance only, the pay table is the hands') 1: the head's side of 2.1 "
                    "learns from the win judge's change in win chance alone (the simulator's HEAD_PAY_TRUTH=1: the aux column win_raw, times --ins-pay-gain): a value of its own inside the head "
                    "(head2.ins_vv), and from it the frozen moments' dv over 8 s and over the long window (so the appraisals' dv and the instruction lesson's target) and the advantage of the "
                    "pay on his instruction choices (H2_INS_PG). The hands' pay and the head's older parts are untouched (--head2-pay win moves those). 0: as before")
    ap.add_argument("--ins-pay-gain", type=float, default=0.0, help="... the stream's scale: win_raw times this. 0: the simulator's WIN_ADD at the start (1 if that is 0), so its size is "
                    "what the win part of the pay has today; fixed for the run: the hands' own dial of their win-chance pay stays the simulator's live WIN_ADD")
    ap.add_argument("--branch-wpn-p", type=float, default=0.0, help="(2.1, --branch-ins) the share of a rollout's frozen moments taken at the owner's pattern (just after a chunk hit or a "
                    "pain sound; a fight's start with both stacks high) whose branches keep one row and differ only in the weapon (live BRANCH_WPN_P). 0: none, the plan's draws as before")
    ap.add_argument("--head2-v", type=float, default=0.5, help="(--head2) the weight of its value's lesson")
    ap.add_argument("--head2-plan-grad", type=float, default=0.0, help="(--head2) the share of the hands' gradient that goes on into the head through the "
                                                                       "plan (0: plan_in learns from the hands' loss, the head only from its own lessons; live: H2_PLAN_GRAD)")
    ap.add_argument("--head2-delay", type=float, default=0.0, help="(--head2) minutes after --head2-start before its gate begins to open")
    ap.add_argument("--head2-open", type=float, default=0.0, help="(--head2) minutes for its gate from 0 to 1 (0: held where it is; live: H2_GATE_OPEN)")
    ap.add_argument("--head2-cap", type=float, default=1.0, help="(--head2) its gate is never above this (live: H2_GATE_CAP; 0 shuts it at once)")
    ap.add_argument("--head2-start", type=float, default=-1.0, help="(--head2) the minute the delay counts from (-1: this process's start; pass it on every resume)")
    ap.add_argument("--head2-gate", type=float, default=-1.0, help="(--head2) the gate to start this process at (-1: the network's own, 0 for a new head)")
    ap.add_argument("--run", default="duel_gru_v1")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--matches", type=int, default=128, help="matches per worker (2 players each)")
    ap.add_argument("--steps", type=int, default=128, help="rollout length = training sequence length")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--loadout", default="all")
    ap.add_argument("--item-reward", type=float, default=0.3, help="reward per 100 points of health/armor picked up")
    ap.add_argument("--item-loss", type=float, default=0.5, help="an enemy's mega or red armor costs this share of its pickup reward")
    ap.add_argument("--intent-seek", type=float, default=1.0, help="the chosen way pays this share of the item's pickup reward, spread along it")
    ap.add_argument("--lr-minutes", type=float, default=0.0, help="the learning rate decays to a tenth over this many minutes of training "
                    "in all (counted across restarts); 0 = over this run's --minutes, from the full rate again at every restart")
    ap.add_argument("--lr-end", type=float, default=0.1, help="the learning rate ends at this share of --lr (1 = constant). Note: with "
                    "--lr-minutes on a resumed run the decay counts the minutes of the whole lineage, so a long lineage sits at "
                    "this share from its first update (v8 to v12 did, at a tenth); --lr-minutes 0 decays over this run only")
    ap.add_argument("--lam", type=float, default=0.95, help="how far ahead an action gets credit in the advantage estimate: "
                    "0.95 at 40 decisions a second is about half a second, 0.98 about 1.2 s, 0.99 about 2.3 s")
    ap.add_argument("--close-floor", type=float, default=0.2, help="the share of respawns put 300 to 700 units in front of an "
                    "enemy once the near-spawn curriculum has run out (0 = none: every respawn at a spawn point)")
    ap.add_argument("--teach-trunk-move", type=float, default=-1.0, help="the same share for the movement teacher alone (keys, jump "
                    "and view in movement rounds and item runs); below 0: as --teach-trunk. Through the output layer alone "
                    "(0.05) the strafe-jumping teacher taught nothing and cost a third of his hit rate in 90 minutes "
                    "(2026-10-09, duel_gru_v14_try1); into the shared layers it had taught strafe jumping in 21 minutes "
                    "that morning (move_trial_a)")
    ap.add_argument("--teach-trunk", type=float, default=1.0, help="the teachers' losses (walking keys, weapon, intention) reach the "
                    "shared layers at this share of their weight; the output layer learns the labels in full. 1 = as before. A "
                    "teacher with new labels otherwise moves the whole network (RESULTS 2026-10-08 18:45)")
    ap.add_argument("--kl-heads", type=int, default=0, help="N = the policy's step per output head in the metrics of every N-th "
                    "update and of the first twenty (kl_heads; one more forward pass over the batch in those updates)")
    ap.add_argument("--lr-warm", type=float, default=0.0, help="the learning rate climbs from a tenth to full over this many minutes "
                    "from the teachers' start (--fade-start): new losses and labels move the network a long way in the first updates")
    ap.add_argument("--lr-warm-start", type=float, default=-1.0, help="(2.2b) the minute of training --lr-warm counts from (default: "
                    "--fade-start's): a run whose teachers' fades count from an old minute warms its optimizer from its own start")
    ap.add_argument("--fade-start", type=float, default=-1.0, help="the teachers' fades count from this minute of training "
                    "(default: where this process starts; on a restart pass the first start's, so that the fades go on)")
    ap.add_argument("--intent-seek-minutes", type=float, default=0.0, help="that reward fades to a quarter over this time (0 = constant)")
    ap.add_argument("--stack-p", type=float, default=0.0, help="share of spawns with a random stack (health 100-200, armor 0-150)")
    ap.add_argument("--intent-teach", type=float, default=0.0, help="weight of imitating the simple item rule on the intention head (env.intent_rule)")
    ap.add_argument("--intent-teach-minutes", type=float, default=240.0, help="that weight fades to zero over this time")
    ap.add_argument("--intent-teach-floor", type=float, default=0.0, help="the item rule's weight never fades below this (0: to zero)")
    ap.add_argument("--weapon-teach", type=float, default=0.0, help="weight of imitating the weapon rule on the weapon key (env._weapon_teach)")
    ap.add_argument("--weapon-teach-minutes", type=float, default=240.0, help="that weight fades to zero over this time")
    ap.add_argument("--wrule", type=float, default=-1.0, help="(1.7c, docs/runs/1.7/1.7c/TRAIN_UNDER_TABLE.md) the share of lives, every network seat's "
                                                             "(his and the league's), played under the pros' weapon table: sim/weapon_dial.py choose() sets "
                                                             "the weapon key's action in place of the network's (as !weapons pros and the checks' --wpush-form "
                                                             "replace); on those frames the weapon key gets no policy gradient and no entropy bonus. Live "
                                                             "WRULE_P. -1: off (the trainer as before)")
    ap.add_argument("--wrule-imit", type=float, default=0.0, help="(--wrule) the weapon key copies the table's choice: a cross-entropy on the frames the key "
                                                                 "was read under the rule, his seats, from the shared layers detached (the key's own layer "
                                                                 "learns it alone); standing, never faded")
    ap.add_argument("--freeze-choice", type=int, default=0, help="(2.1a, owner 11-13: 'freeze decisions') 1: the head's decisions play as the "
                    "start file has them and learn nothing: his target (the hands' rows and the head's scores), the weapon key (the hands' rows and "
                    "the head's weapon scores) and the keep choice (implies --keep-freeze). Their log-probabilities are out of every policy term "
                    "and the exploration bonus (no gradient into the trunk or the head's memory from them), the head's own policy term is off "
                    "(its value still learns), and their weights are put back after every step (Adam's moments would move them otherwise)")
    ap.add_argument("--keep-freeze", type=int, default=0, help="(1.7c) 1: the keep choice plays at its share but learns nothing (its log-probability "
                                                               "out of the policy term: it drifted into flicker in 1.7a and 1.7b)")
    ap.add_argument("--hand-teach", type=float, default=0.0,
                    help="the pros' weapon in hand with nobody in view, as a standing pull (0 = off): on the frames the simulator gives a "
                         "label (HAND_TEACH=1: the pros' shares of the weapons he owns, for his map, travelling or holding, by how long "
                         "ago an enemy was in view) and his hand reads the weapon key, cross-entropy of his weapon output against that "
                         "distribution. Not paid; no fade-out")
    ap.add_argument("--hand-teach-trunk", type=float, default=0.05, help="... the share of that lesson's gradient that reaches the shared "
                                                                         "layers (as --teach-trunk); the weapon output's layer learns it in full")
    ap.add_argument("--hand-teach-warm", type=float, default=0.0, help="... minutes over which its weight rises from nothing, counted from "
                                                                       "--fade-start")
    ap.add_argument("--rj-teach", type=float, default=0.0,
                    help="(RJ_TEACH=1, the owner 2026-10-23) the rocket jump's moment as a lesson (0 = off): on the frames the simulator "
                         "labels (a rocket jump practice try, on the floor at the take-off, the launcher ready, his view 60 degrees or more "
                         "down) his vertical key toward 'jump' on the frames its jump is read and his trigger toward 'fire'; nothing else. "
                         "Not paid. Live: RJ_TEACH_W in live.json is this weight")
    ap.add_argument("--rj-teach-trunk", type=float, default=0.05, help="... the share of that lesson's gradient that reaches the shared "
                                                                       "layers (as --teach-trunk); the two outputs' rows learn it in full")
    ap.add_argument("--rj-teach-warm", type=float, default=120.0, help="... minutes over which its weight rises from nothing, from --rj-teach-start")
    ap.add_argument("--rj-teach-start", type=float, default=-1.0, help="... the minute the warm-up counts from (-1: the first update of this "
                                                                       "process with the weight above 0: a live opening starts weak)")
    ap.add_argument("--rj-teach-done", type=float, default=0.25, help="... it fades out as he makes the jump: the weight is zero when his share of "
                                                                      "tries that arrive (the last --rj-teach-window tries) is this or more")
    ap.add_argument("--rj-teach-band", type=float, default=0.10, help="... and full at --rj-teach-done less this (linear between); 0: no fade")
    ap.add_argument("--rj-teach-window", type=int, default=100, help="... the tries the share is taken over (none: full weight until 40 tries)")
    ap.add_argument("--rj-copy", type=float, default=0.0,
                    help="(RJ_COPY=1, the owner 2026-10-23, 'option 1') the whole route of a rocket jump practice try as a lesson (0 = off): "
                         "on every frame the simulator labels (from the try's start to its landing, the scripted runner's choice for his "
                         "state) his forward, side and vertical keys, view turn and pitch, trigger, weapon key, walk and zoom toward the "
                         "label, each output on the frames its choice counts (the keys on his hand's readings, the jump bit on every frame). "
                         "Not paid. Live: RJ_COPY_W in live.json is this weight")
    ap.add_argument("--rj-copy-trunk", type=float, default=0.05, help="... the share of that lesson's gradient that reaches the shared "
                                                                      "layers (as --teach-trunk); the outputs' rows learn it in full")
    ap.add_argument("--rj-copy-warm", type=float, default=120.0, help="... minutes over which its weight rises from nothing, from --rj-copy-start")
    ap.add_argument("--rj-copy-start", type=float, default=-1.0, help="... the minute the warm-up counts from (-1: the first update of this "
                                                                      "process with the weight above 0: a live opening starts weak)")
    ap.add_argument("--near-item-p", type=float, default=0.0, help="share of spawns within 2 s of the mega or the red armor")
    ap.add_argument("--close-minutes", type=float, default=90, help="near-spawn curriculum: 100%% -> 20%% over this time")
    ap.add_argument("--snapshot-min", type=float, default=20)
    ap.add_argument("--pfsp", type=float, default=-1.0,
                    help="(1.4b, B-300) matchmaking by difficulty (sim/league.py): the dial at the start, 0 (even) to 1 (by (1 - his frag share)^2); "
                         "live: PFSP. Also keeps the league table (--league-table). Below 0 (the default): neither, the draw as before")
    ap.add_argument("--pfsp-fixed", default="", help="(1.4b) league files (names, comma) that keep the even share: the checks' opponent")
    ap.add_argument("--league-table", default="", help="(1.4b) the league table's file (default: data/sim_runs/league_table.json)")
    ap.add_argument("--anchor-p", type=float, default=0.0,
                    help="the share of rollouts whose league players are an anchor's (snapshots/anchor_*.pt: networks that never "
                         "leave the league, e.g. the run's starting network) and not one of the last eight snapshots'")
    ap.add_argument("--drill-p", type=float, default=0.0,
                    help="share of rounds where both players have one weapon only")
    ap.add_argument("--drill-weapons", default="rl,rg,lg,rl,rg,lg,sg,gl,pg,hmg,mg", help="weapons used in drill rounds (equal chance)")
    ap.add_argument("--lab-p", default="0.29,0.71", help="test map: share of playing time in aim rooms / movement courses "
                    "/ arena fights (third value optional)")
    ap.add_argument("--loadout-p", default="", help="normal rounds, share by spawn: random 1-2 weapons, real duel spawn "
                    "(machine gun and gauntlet), every weapon on the map, the same single weapon for both")
    ap.add_argument("--ent-heads", default="", help="weight of the exploration bonus per action head (forward, strafe, "
                    "vertical, turn, pitch, fire, weapon, walk, zoom); empty = 1 for all")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="exploration bonus (entropy coefficient)")
    ap.add_argument("--adv-pay-ref", type=float, default=0.0, help="v0.6.1c: 0 = off (the advantages as they are). Above 0: the "
                    "advantages (not the value targets) times ref / the pay's size a player-minute in games (win_blend.paid_size, a "
                    "running mean over --adv-pay-tau updates), so the pay's pull on his choices against the fixed entropy bonus stays "
                    "as at that size whatever the judge or WIN_GAIN (v0.6.0's flat pay: 8.5)")
    ap.add_argument("--adv-pay-tau", type=float, default=5.0, help="(--adv-pay-ref) the running mean's length in updates")
    ap.add_argument("--adv-pay-max", type=float, default=4.0, help="(--adv-pay-ref) the factor kept within 1/max .. max")
    ap.add_argument("--adv-pay-warm", type=float, default=0.0, help="(--adv-pay-ref) minutes from this process's start over which "
                    "the factor opens from 1 to its full value (0: at once)")
    ap.add_argument("--item-floor", type=float, default=0.02,
                    help="(2026-10-25, owner: keep trying every item) the floor on his item intentions: on every map, the mean "
                         "probability of each big item the map has (MH, RA, YA, YA2, RL, RG, LG) over the frames his intention is "
                         "read (his own seats) should not fall below it (live ITEM_FLOOR)")
    ap.add_argument("--item-floor-w", type=float, default=0.0,
                    help="the floor's weight: loss += w * sum over (map, item) of relu(log floor - log mean p), per learning piece "
                         "(live ITEM_FLOOR_W; 0: no term, the trainer as before; the means are logged whatever the weight)")
    ap.add_argument("--arena-len", type=float, default=30.0, help="test map: seconds per arena round")
    ap.add_argument("--obs-dump", default="", help="write a sample of raw inputs (0.5%% of the rows of the updates --obs-dump-from..to) to this "
                    "file, for sim/renorm_policy.py --sample")
    ap.add_argument("--obs-dump-from", type=int, default=8)
    ap.add_argument("--obs-dump-to", type=int, default=20)
    ap.add_argument("--arena-full", type=float, default=0.5, help="test map: share of arena rounds with the full weapon set")
    ap.add_argument("--dmg-reward", type=float, default=0.0, help="reward per point of damage (0 = the old curriculum value, 0.001 by now)")
    ap.add_argument("--dmg-taken-w", type=float, default=2.0, help="weight of damage taken against damage dealt in the reward")
    ap.add_argument("--no-walk", action="store_true", help="the walk key does nothing")
    ap.add_argument("--lab-gun", type=float, default=0.0, help="test map: chance that a course round is run-and-gun "
                    "(a weapon, a target ahead beside the path, damage paid by the runner's speed)")
    ap.add_argument("--lab-items", type=float, default=0.0, help="test map: chance that a course round is the items room")
    ap.add_argument("--lab-courses", default="speed,slalom,ramps",
                    help="movement courses of the test map (testlab) used when that map is in --map")
    ap.add_argument("--minibatches", type=int, default=8,
                    help="players are split into this many groups per training pass (more = less GPU memory)")
    ap.add_argument("--long-gamma", type=float, default=0.0,
                    help="v0.2: the pay for items and stack (the simulator's r_long) is also counted this far ahead (0.9998 = about "
                         "two minutes); 0 = off. Two more value outputs estimate that pay at --gamma and at this; his credit is "
                         "today's plus a share of their difference")
    ap.add_argument("--long-ramp", type=float, default=60.0, help="... the share rises from nothing to all of it over this many minutes "
                                                                 "from the start (--fade-start), while the two new outputs learn")
    ap.add_argument("--long-cap", type=float, default=0.5, help="... and is cut when the long count would add more than this share of the size "
                                                                "of his credit of today (the mean of the absolute values)")
    ap.add_argument("--obs-half", action="store_true", help="RETIRED (owner, 2026-11-15): the trainer refuses it; the inputs are now always rounded to half "
                                                                 "precision at their source, played and learnt alike (was v0.2: only the stored inputs)")
    ap.add_argument("--fast-gru", type=int, default=0,
                    help="(B-237) 1: in the learning step his memory is worked out over whole sequences by the library's GRU "
                         "(gru_seq: cut at his resets, exact), not frame by frame in Python; the rollout is as before. 0 (default): as before")
    ap.add_argument("--overlap", type=int, default=0,
                    help="(B-266) 1: learn while the next games play: while update n learns, the simulators play rollout n+1 in a thread "
                         "of this process with a copy of the network as it was before update n's learning (one update stale; PPO's ratio "
                         "is taken against the log-probabilities of the copy that played, as always). The rollout's inputs are kept on the "
                         "host (players x steps x inputs) and go to the card a piece at a time. Not with --head, --slow-mem or the map "
                         "cells (v8). 0 (default): the trainer exactly as before")
    ap.add_argument("--overlap-switch-ms", type=float, default=0.2,
                    help="(--overlap) Python's thread switch interval in ms (sys.setswitchinterval; Python's own is 5): how long the "
                         "rollout's thread may wait for the interpreter while the learning step holds it")
    ap.add_argument("--overlap-kl-pieces", type=int, default=8,
                    help="(--overlap) pieces of players (every --minibatches-th player, spread over every simulator) on which the "
                         "staleness is measured before the learning step: overlap.kl_stale, the KL from the network that played to the "
                         "one that learns, its share of frames outside the clip, its value error. 0: not measured")
    ap.add_argument("--overlap-ppo", choices=("decoupled", "plain"), default="decoupled",
                    help="(--overlap) decoupled (default): decoupled PPO (Hilton et al. 2021): before the learning step the learner's own "
                         "network (the proximal one: pol before this update) gives its log-probabilities and values on the whole batch; "
                         "the clip is taken around it (ratio pi / pi_prox) and the loss weighted by pi_prox / pi_played (capped at "
                         "--overlap-is-cap); the advantages' baseline and the value targets are its values (--overlap-prox-values). "
                         "plain: the ratio against the network that played, as first built (its clip, around a network one update "
                         "old, pulls the learner back towards it: the GPU dry run of 2026-10-18)")
    ap.add_argument("--step-kl-pieces", type=int, default=0,
                    help="(without --overlap; a diagnostic) pieces of players (as --overlap-kl-pieces) on which the last update's step is "
                         "measured on this rollout's fresh frames: step_kl, the mean log p(now) - log p(before the last update) of what he "
                         "did (KL(now || before)); the counterpart of --overlap's kl_stale. 0 (default): not measured, nothing kept")
    ap.add_argument("--overlap-is-cap", type=float, default=2.0,
                    help="(--overlap-ppo decoupled) the cap on the weight pi_prox / pi_played (truncated importance weights)")
    ap.add_argument("--overlap-prox-values", type=int, default=1,
                    help="(--overlap-ppo decoupled) 1 (default): the advantages and value targets with the proximal network's values "
                         "(the last frame's bootstrap stays the played network's); 0: with the played network's values")
    ap.add_argument("--overlap-prox-merge", type=int, default=1,
                    help="(--overlap-ppo decoupled) the proximal pass in --minibatches / this many pieces (it keeps no graph, so a piece "
                         "can be larger; the pass's time goes with the number of pieces). 1 (default): the learning step's pieces")
    ap.add_argument("--overlap-priority", choices=("high", "equal"), default="high",
                    help="(--overlap) the rollout's stream on the card: high (above the learning step's, as first built) or equal")
    ap.add_argument("--learn-nosync", type=int, default=0,
                    help="(2026-10-19) 1: the learning step without its waits for the card, the same numbers (bit for bit on the CPU): "
                         "Adam's step counts kept on the host (opt.pt loaded onto the card put them there: two waits a parameter "
                         "every step), torch.distributions' argument checks off (a wait a distribution and a log-probability), each "
                         "piece's players' indices taken to the host once an epoch, the host buffers' pieces sent from pinned memory "
                         "without waiting, the fast GRU's cut and the advantages' frames worked out on the host, the counters summed "
                         "on the card and read once an update, the teachers' distributions made only for the outputs they read. "
                         "0 (default): as before")
    ap.add_argument("--adam-fused", type=int, default=0,
                    help="(2026-10-19) 1: torch's fused Adam (one kernel a group, its step counts on the card as the fused kernel "
                         "wants them): rounding differs from the default (foreach) Adam's, so not the same numbers; for an A/B. "
                         "opt.pt carries over both ways. 0 (default): as before")
    ap.add_argument("--aux", type=float, default=0.0,
                    help="stage B, part 1: the weight of the things he is asked to foretell from his memory (0 = off). Four small output "
                         "layers on his memory: where the unseen enemy is, where he next appears, how the fight ends, when the big items "
                         "return; labels by hindsight inside the rollout from the simulator's info['aux']. Never an input, never paid")
    ap.add_argument("--aux-heads", default="place,appear,fight,items",
                    help="... which are in the lesson: the four, and (2026-10-12; only when named) target = what the enemy goes for (his "
                         "intention, a class), strength = his stack's band and the weapon in his hand (two classes), first = who takes the "
                         "mega and who the red armor at its next pickup (he, another player, nobody within --aux-first-frames)")
    ap.add_argument("--aux-first-frames", type=int, default=400,
                    help="... (first) the window in frames (400 = 10 s). Only a frame whose whole window lies in the rollout is labelled, "
                         "so it is cut to three quarters of the rollout as the fight's: at 384 steps 400 becomes 288")
    ap.add_argument("--aux-near-frames", type=int, default=120,
                    help="... (--aux-heads near: near which landmark the enemy is, now and later; a landmark is an item or a holding place "
                         "of the intention list) how many frames on 'later' is (120 = 3 s); cut to three quarters of the rollout")
    ap.add_argument("--aux-trunk", type=float, default=1.0, help="... the share of the lesson's gradient that reaches the shared layers (his "
                                                                 "memory and what feeds it); the four output layers learn in full. 0 = "
                                                                 "they only read his memory (a measure of what it holds)")
    ap.add_argument("--aux-frames", default="200,400,200", help="... the windows in frames: the enemy appears within, the fight ends within, "
                                                                "the damage counted over. Only a frame whose whole window lies in the "
                                                                "rollout is labelled for the last two, so they are cut to three quarters "
                                                                "of the rollout (--steps): at 384 steps 400 becomes 288, and the first "
                                                                "96 frames of a rollout carry the fight's label")
    ap.add_argument("--aux-warm", type=float, default=0.0, help="... minutes over which the weight rises from nothing, from --fade-start")
    ap.add_argument("--aux-tail", action="store_true",
                    help="v0.2.2 (F4): every question is labelled over its whole window: the last frames of a rollout, whose window runs past its "
                         "end, are labelled at the next update with the next rollout's truth, on the memory he played them with (kept on the "
                         "CPU at half precision: players x the longest window asked x 512 x 2 bytes); they teach the questions' layers only")
    ap.add_argument("--aux-fresh", type=float, default=0.0,
                    help="v0.2.2 (F5): place and near are not asked on the frames where his life is younger than this many seconds and he "
                         "has had no sighting or sound of the enemy since it began (by his own belief inputs; at most 7.5). 0 = off")
    ap.add_argument("--aux-unseen", action="store_true", help="v0.2.2: near (now and later) is asked only while the enemy is out of his sight, as place is")
    ap.add_argument("--aux-measure", action="store_true",
                    help="v0.2.2: the record's aux.v022.memory_vs_belief: where his memory puts the unseen enemy against the place his belief "
                         "inputs give, on the same frames, by the belief's age")
    # v0.3.11 (docs/v0.3.11/INFO_PAY.md): his belief of the enemy read out of his memory (sim/track.py), taught, and paid for
    # being more right than the enemy's belief of him. Off (both 0, a network without track.* layers): the trainer as it was
    ap.add_argument("--track", type=float, default=0.0,
                    help="v0.3.11: the weight of the belief readout's lesson (the enemy's place with its spread, velocity, stack band, "
                         "weapon in hand, weapons owned: sim/track.py; the truth from info['aux'] with TRACK_TRUTH=1; never an input). 0 = off")
    ap.add_argument("--track-trunk", type=float, default=0.1, help="... the share of the lesson's gradient that reaches his memory and the "
                                                                    "layers below it (as --aux-trunk)")
    ap.add_argument("--track-parts", default="pos:1,vel:0.25,band:0.5,hand:0.25,own:0.25",
                    help="... the parts' weights, in the lesson and in the pay's score alike")
    ap.add_argument("--track-start", type=float, default=-1.0,
                    help="... the run's minute the readout's lesson began (its warm-up and the pay's delay count from it; -1: this process's start)")
    ap.add_argument("--track-warm", type=float, default=30.0, help="... minutes over which the lesson's weight rises from nothing")
    ap.add_argument("--track-lr-scale", type=float, default=1.0, help="... the readout's own layers learn at this many times --lr (a group of their own)")
    ap.add_argument("--info-pay", type=float, default=0.0,
                    help="v0.3.11: the zero-sum pay for knowing where the enemy is: every --info-every frames, k * (his readout's score - "
                         "the enemy's readout's score of him), both alive in a duel's game (a live name in live.json: INFO_PAY). 0 = off")
    ap.add_argument("--info-every", type=int, default=20, help="... frames between two scorings (20: 0.5 s)")
    ap.add_argument("--info-delay", type=float, default=60.0, help="... minutes after --track-start before the pay begins (the readout learns first)")
    ap.add_argument("--info-warm", type=float, default=60.0, help="... minutes over which the pay then rises to --info-pay")
    # v0.4.0 stage A (the owner, 2026-10-22: "these two need to be separate networks"): the enemy tracked by a memory of its own
    # (sim/belief.py); the readout reads it in place of his memory, its lesson reaches the belief and the readout only.
    # Off (0, a network without belief.* layers): the trainer as it was
    ap.add_argument("--belief", type=int, default=0,
                    help="v0.4.0: the belief memory's size (256): its own input layer on the normalised inputs, a GRU that ticks every "
                         "--belief-every frames on the mean and max of the frames since the last; the readout (--track) reads it. 0 = off "
                         "(a network that has one keeps it, with the size it has)")
    ap.add_argument("--belief-every", type=int, default=8, help="... frames between two ticks (8: 0.2 s); the readout is graded on the ticks")
    ap.add_argument("--belief-lr-scale", type=float, default=-1.0,
                    help="... the belief's own layers learn at this many times --lr (a group of their own, after the readout's); "
                         "-1: as --track-lr-scale")
    # v0.4.0 brain, the readout's second part (sim/track_z.py; the owner, 2026-10-23: "let's replace the 10+s range with the
    # distribution over locations"; 2026-10-22: speed and direction apart, over a short window): odds over the map's zones, the
    # enemy's speed and way over 0.2 s, read from the belief's state; a lesson only (TRACK_Z=1 gives its truth). Off: as before
    ap.add_argument("--track-z", default="", help="v0.4.0: the second part's lesson by part, e.g. zone:0.5,spd:0.25,dir:0.25 (with --belief; "
                    "a network that has the part keeps it). '' = off")
    ap.add_argument("--track-z-warm", type=float, default=60.0, help="... minutes over which its lesson rises from nothing (from --track-z-start)")
    ap.add_argument("--track-z-start", type=float, default=-1.0, help="... the minute its lesson counts from (-1: this process's start)")
    ap.add_argument("--track-z-lr-scale", type=float, default=-1.0, help="... its layers learn at this many times --lr (-1: as --track-lr-scale)")
    # v0.4.1 (docs/v0.4.0/RUN_v0.4.1.md; sim/btoken.py): the brain's answer as one more token of the hands' attention, behind a gate
    # that is shut (exactly: the token is not there) until it opens; the answers the hands saw are kept with the rollout
    ap.add_argument("--btoken", type=int, default=0, help="v0.4.1: 1 = the brain's token in the hands' attention (a network without one gets it, "
                    "its gate shut; a network that has one keeps it). 0 = off (a network that has one plays with its gate shut)")
    ap.add_argument("--btoken-delay", type=float, default=60.0, help="... minutes after --btoken-start before the gate begins to open")
    ap.add_argument("--btoken-open", type=float, default=240.0, help="... minutes for the gate from 0 to 1 (live: BTOK_GATE_OPEN; 0 holds it)")
    ap.add_argument("--btoken-cap", type=float, default=1.0, help="... the gate is never above this (live: BTOK_GATE_CAP; 0 shuts it at once)")
    ap.add_argument("--btoken-start", type=float, default=-1.0, help="... the minute the delay counts from (-1: this process's start; pass it on every resume)")
    ap.add_argument("--btoken-gate", type=float, default=-1.0, help="... the gate to start this process at (-1: the network's own, 0 for a new token)")
    ap.add_argument("--btoken-lr-scale", type=float, default=1.0, help="... the token's own first layer and mark learn at this many times --lr")
    # v0.4.2a (docs/v0.4.0/RUN_v0.4.2a.md; sim/rule_fade.py): the rule-made input columns faded out of the hands by a gate g
    # (times 1 - g after the input scaling; the brain reads them unfaded); the simulator's readers of the old belief on the
    # brain's answer for a life drawn with chance g (BRAIN_READ=1 in the simulator); g kept with each rollout, learnt at it
    ap.add_argument("--rule-fade", type=int, default=0, help="v0.4.2a: 1 = the rule fade (a network without its entry gets it, shut; "
                    "one that has it keeps it). 0 = off (a network that has it plays at g 0)")
    ap.add_argument("--rule-fade-delay", type=float, default=60.0, help="... minutes after --rule-fade-start before g begins to rise")
    ap.add_argument("--rule-fade-open", type=float, default=240.0, help="... minutes for g from 0 to 1 (live: FADE_OPEN; 0 holds it)")
    ap.add_argument("--rule-fade-cap", type=float, default=1.0, help="... g is never above this (live: FADE_CAP; 0 shuts it at once)")
    ap.add_argument("--rule-fade-start", type=float, default=-1.0, help="... the minute the delay counts from (-1: this process's start; pass it on every resume)")
    ap.add_argument("--rule-fade-g", type=float, default=-1.0, help="... g to start this process at (-1: the network's own, 0 for a new entry)")
    ap.add_argument("--ahead", default="", help="v0.4.1: the brain's readout of what comes next (sim/ahead.py), its lesson by part, e.g. "
                    "fut:0.5,target:0.25,appear:0.25 (with --belief and --track). '' = off (a network that has it keeps it)")
    ap.add_argument("--ahead-warm", type=float, default=30.0, help="... minutes over which its lesson rises from nothing (from --ahead-start)")
    ap.add_argument("--ahead-start", type=float, default=-1.0, help="... the minute its lesson counts from (-1: this process's start)")
    ap.add_argument("--ahead-lr-scale", type=float, default=-1.0, help="... its layers learn at this many times --lr (-1: as --track-lr-scale)")
    # (brainppl, 2026-10-24; sim/brain_human.py) the brain's lesson on people's games beside self-play's: a dataset of people's
    # sessions and pro demos (sim/brain_fit.py --save-pack); each learning step of the brain's lesson adds w x the same lesson
    # on the next piece of those lanes (w: --brain-human-w, live BRAIN_HUMAN_W, times its opening). Off (''): as before
    ap.add_argument("--brain-human", default="", help="brainppl: the people's dataset folders (obs.npy, done.npy, labels.pt), comma-separated "
                    "(e.g. the pro demos' and the server sessions'). '' = off")
    ap.add_argument("--brain-human-mix", default="", help="... their shares inside the people's part, e.g. 0.6,0.4 (default: even)")
    ap.add_argument("--brain-human-w", type=float, default=0.0, help="... the people's SHARE s of the brain's lesson: (1 - s) x self-play's + s x "
                    "people's (live: BRAIN_HUMAN_W; 0: self-play's alone, as before)")
    ap.add_argument("--brain-drop", default="", help="brainppl: a JSON {cols: [...]}: the brain's input weights of these columns held at zero "
                    "(the domain-leak check's columns, as sim/brain_fit.py --drop-cols). '' = off")
    ap.add_argument("--brain-fade", type=int, default=0, help="v0.6.1b: 1 = the brain's gate g on the rule fade's columns moves (live: BRAIN_FADE, "
                    "0..1): the brain reads them times (1 - g) (sim/belief.py; the checkpoint's belief['fade']). A network without the entry "
                    "gets it at 0. 0 = not moved: a network's own g stays as it is")
    ap.add_argument("--brain-human-open", type=float, default=0.0, help="... minutes over which the weight rises from 0 (from --brain-human-start)")
    ap.add_argument("--brain-human-start", type=float, default=-1.0, help="... the minute its opening counts from (-1: this process's start; give the same on every resume)")
    ap.add_argument("--brain-human-lanes", type=int, default=1, help="... lanes of the dataset in each piece (the groups of lanes in turn: with 16 lanes and 1, each lane moves on 1/16 of the pieces)")
    ap.add_argument("--brain-human-piece", type=int, default=384, help="... frames of a piece (whole ticks)")
    ap.add_argument("--control", type=float, default=0.0, help="v0.4.3 (B-280): the brain's readout 'in control' (sim/control.py), his share "
                    "of the next two mega / red armor spawns, a lesson only; its weight (a factor on --control-lr). 0 = off (a network that has it keeps "
                    "it). With --belief and --track; the simulator's CONTROL_TRUTH=1 gives the truth")
    ap.add_argument("--control-lr", type=float, default=1e-3, help="... its own Adam's rate at weight 1")
    ap.add_argument("--control-warm", type=float, default=60.0, help="... minutes over which its lesson rises from nothing (from --control-start)")
    ap.add_argument("--control-start", type=float, default=-1.0, help="... the minute its warm-up counts from (-1: this process's start)")
    ap.add_argument("--control-every", type=int, default=5, help="... the brain's state kept every this many of its ticks (5: 1 s; the ring "
                    "holds the horizon and a rollout: about 0.5 GB on the host with 10,080 players on the belief alone, 1.6 GB with the hands' "
                    "memory (both, belief,both))")
    ap.add_argument("--control-hid", type=int, default=64, help="... its hidden layer")
    ap.add_argument("--fight-odds", type=float, default=0.0, help="(1.7b) the brain's readout 'the fight odds' (sim/fightodds.py): how a fight "
                    "that is on ends (his enemy dead first, he dead first), a lesson only on the brain's state and his hands' memory; its weight (a "
                    "factor on --fight-lr; live FIGHT_W). 0 = off (a network that has it keeps it). With --belief; the simulator's FIGHT_TRUTH=1 "
                    "gives the truth. The strategy head reads its two chances where its layout has the part 'fight' (tools/b17b_init.py)")
    ap.add_argument("--fight-lr", type=float, default=1e-3, help="... its own Adam's rate at weight 1")
    ap.add_argument("--fight-warm", type=float, default=0.0, help="... minutes over which its lesson rises from nothing (from --fight-start)")
    ap.add_argument("--fight-start", type=float, default=-1.0, help="... the minute its warm-up counts from (-1: this process's start)")
    ap.add_argument("--fight-every", type=int, default=1, help="... the brain's state kept every this many of its ticks (1: 0.2 s)")
    ap.add_argument("--fight-hid", type=int, default=64, help="... its hidden layer")
    ap.add_argument("--map-sense", type=float, default=0.0, help="(2.1) the map sense (sim/mapsense.py): what his place brings in the next 5 s with "
                    "the enemy where the brain believes him, by the weapon in hand; a shared network over the map's seeds and a correction a "
                    "place; a lesson of its own layers only, nothing reads it (a factor on --map-sense-lr; live MAP_SENSE_W). 0 = off (a "
                    "checkpoint that has one keeps it). With --belief, --btoken and the simulator's truth (TRACK_TRUTH=1)")
    ap.add_argument("--map-sense-lr", type=float, default=1e-3, help="... its own Adam's rate at weight 1")
    ap.add_argument("--map-sense-hid", type=int, default=64, help="... its hidden layers")
    ap.add_argument("--map-sense-every", type=int, default=5, help="... a sample every this many of the brain's ticks (5: a second)")
    ap.add_argument("--map-sense-pull", type=float, default=1.0, help="... the corrections' pull toward zero: after each of its steps they are "
                    "multiplied by 1 - rate x this (live MAP_SENSE_PULL; 0: none)")
    ap.add_argument("--map-sense-init", default="", help="... the shared network's start from the pros' fit (tools/run/mapsense_init.py's file); "
                    "none: its last layer at zero")
    ap.add_argument("--appraise", type=float, default=0.0, help="(2.1) the appraisals (sim/appraise.py): what a candidate instruction brings over the "
                    "next 8 s, learnt from the frozen moments' branches; a lesson of its own layers only, nothing reads it (a factor on "
                    "--appraise-lr; live APPRAISE_W). 0 = off (a checkpoint that has one keeps it). With --head2 and --belief")
    ap.add_argument("--appraise-lr", type=float, default=5e-4, help="... its own Adam's rate at weight 1")
    ap.add_argument("--appraise-hid", type=int, default=256, help="... its hidden layers")
    ap.add_argument("--branch", type=float, default=0.0, help="(2.1) the frozen-moment rounds (sim/branch.py) are on: between two rollouts moments "
                    "of self-play matches are copied into other self-play matches, a first target forced for --branch-hold frames in each. "
                    "The share is --branch-p (live BRANCH_P; it may start at 0 and be opened live). 0 and --branch-p 0 = off: nothing sent")
    ap.add_argument("--branch-p", type=float, default=0.0, help="... the share of each simulator's self-play matches that are destinations (above 0 turns the rounds on)")
    ap.add_argument("--branch-top", type=int, default=5, help="... a moment's candidates: his this many best targets")
    ap.add_argument("--branch-rand", type=int, default=3, help="... and this many drawn from the rest")
    ap.add_argument("--branch-hold", type=int, default=40, help="... frames the first choice is forced for (40: a second)")
    ap.add_argument("--branch-win", type=int, default=320, help="... frames an outcome is read over (320: 8 s; within one rollout)")
    ap.add_argument("--branch-dump", default="", help="(2.1, tools/run/branch_record.py) a folder: each rollout's INSTRUCTION branch rows as the appraisals "
                                                    "read them (the situation, the candidate, the labels and their masks), one file a rollout, for "
                                                    "tools/run/prune_inputs.py. Empty: nothing written")
    ap.add_argument("--branch-log", type=int, default=1, help="... 1: every branch as a line of <run>/branches.jsonl")
    ap.add_argument("--branch-long", type=float, default=0.0, help="(2.1, the score and the clock) 1: a share of the branches (--branch-long-p, live "
                    "BRANCH_LONG_P) is read over a long window as well, across rollouts; the appraisals' seventh output learns it. 0: none")
    ap.add_argument("--branch-long-spam", type=float, default=0.0, help="(2.1a; the owner, 2026-11-12) 1: every branch whose forced row is a spam row is read over "
                                                                       "the long window, whatever --branch-long-p draws for the others (needs --branch-long 1)")
    ap.add_argument("--branch-long-p", type=float, default=0.25, help="... that share of a rollout's branches")
    ap.add_argument("--branch-long-secs", type=float, default=30.0, help="... the long window, seconds")
    ap.add_argument("--ins-long-w", type=float, default=0.5, help="... the long window's share of the head's lesson target: (1 - w) x dV over 8 s + "
                    "w x dV over the long window (live INS_LONG_W), once --ins-long-warm long branches have been learnt from")
    ap.add_argument("--ins-long-warm", type=int, default=5000, help="... the long branches learnt from before the long forecast is read")
    ap.add_argument("--ins-quiet", type=float, default=0.0, help="(2.1, quiet movement) 1: the instruction's sixth field: the head's third choice (one "
                    "logit; the scorer from tools/head21_init.py add --quiet 1), sent with the pick; the appraisals read the bit. 0: none")
    ap.add_argument("--branch-quiet-p", type=float, default=0.25, help="... the share of the forced instruction branches that are forced quiet "
                    "(so the appraisals see both)")
    ap.add_argument("--branch-ins", type=int, default=1, help="(2.1) with --ins: the branches force INSTRUCTIONS (a row and its weapon, the simulator's "
                    "force_instr); 0: targets, as before the instruction")
    ap.add_argument("--ins", type=float, default=0.0, help="(2.1) the head's choice of an instruction (sim/head2.py: its scorer over the simulator's "
                    "candidate rows, layers of the head itself (head2.ins_*), learnt inside the head's own terms; a start from tools/head21_init.py). With "
                    "--head2, --belief, --appraise and a simulator with INSTR=1. 0 (default): nothing of it is made, sent or kept")
    ap.add_argument("--ins-bind", type=int, default=0, help="(2.1a; the owner, 2026-11-12) 1: the weapon an instruction asks for is binding. The switch is the "
                                                           "simulator's (INS_BIND=1, a play variable: it sets the weapon key's action in its step); this flag "
                                                           "only refuses a start where the two disagree. On the bound frames the weapon key gets no policy "
                                                           "gradient and no entropy bonus (1.7c's path: b_wd, head2.bound_mask)")
    ap.add_argument("--ins-g", type=float, default=-1.0, help="... the share of seats whose instruction is the head's (live INS_G; -1: the checkpoint's own)")
    ap.add_argument("--ins-lr", type=float, default=3e-4, help="(retired 2026-11-11: the scorer is inside the head and learns at the head's rate, "
                    "--head2-lr-scale, in the optimizer's group 'ins'; the value is read and not used)")
    ap.add_argument("--ins-teach", type=float, default=1.0, help="... the lesson toward the appraisals' order (live INS_TEACH)")
    ap.add_argument("--ins-copy", type=float, default=0.0, help="(1.9a) the copy lesson's weight at the start (live INS_COPY): the scorer taught toward "
                    "the rows of the target his own network chose at its last reading, and the weapon in his hand, at every kept reading played or not "
                    "(the instruction opens as the choice it stands in for); 0: off, as before")
    ap.add_argument("--ins-pg", type=float, default=0.0, help="... the game's pay on its choice, by the head's own advantage (live H2_INS_PG)")
    ap.add_argument("--ins-temp", type=float, default=0.05, help="... the lesson's temperature: softmax(the appraisals' dV / this) (live INS_TEMP)")
    ap.add_argument("--ins-ent", type=float, default=0.0, help="... an entropy bonus on the rows (live INS_ENT; 0: none)")
    ap.add_argument("--ins-ms", type=float, default=0.0, help="(2.1) the map sense at each candidate row's place (sim/mapsense.py's eight numbers against the brain's "
                    "believed place of the enemy) is read by the scorer and the appraisals after the row's own numbers (a head made with it: "
                    "tools/head21_init.py add --ms 1; with --map-sense). 0: not asked for")
    ap.add_argument("--known-odds", type=float, default=0.0, help="(2.1) the brain's question 'does the enemy know where I am' (sim/knownodds.py; the simulator's "
                    "KNOWN_TRUTH=1): its lesson's weight (live KNOWN_W). With --ins its chance is written into the candidates' rows and read by the head. 0: none")
    ap.add_argument("--known-lr", type=float, default=1e-3)
    ap.add_argument("--known-hid", type=int, default=64)
    ap.add_argument("--known-every", type=int, default=6, help="... a sample every this many ticks of the head (the rollout's kept head inputs)")
    ap.add_argument("--spawn-odds", type=float, default=0.0, help="(2.1) the brain's question 'where does he respawn' (sim/spawnodds.py; the simulator's "
                    "SPAWN_TRUTH=1 with RESPAWN_QL): its lesson's weight (live SPAWN_W). With --ins its odds are written into the spawn rows. 0: none")
    ap.add_argument("--spawn-lr", type=float, default=1e-3)
    ap.add_argument("--spawn-hid", type=int, default=128)
    ap.add_argument("--ins-warm", type=int, default=20000, help="... the appraisals' branches seen before their forecasts are read and taught toward")
    ap.add_argument("--ins-seats", type=int, default=2048, help="... the seats whose readings are kept for the lesson, a rollout")
    ap.add_argument("--space-read", type=float, default=0.0, help="(2.0b) the brain's readout 'space' (sim/spaceread.py): the threat on him, what he "
                    "puts on the enemy, the map's cover and each zone's, against the map's table at the true places (the simulator's "
                    "SPACE_TRUTH=1); a lesson of its own layers only (a factor on --space-lr; live SPACE_W). 0 = off (a network that has it "
                    "keeps it). With --belief")
    ap.add_argument("--space-lr", type=float, default=1e-3, help="... its own Adam's rate at weight 1")
    ap.add_argument("--space-warm", type=float, default=0.0, help="... minutes over which its lesson rises from nothing (from --space-start)")
    ap.add_argument("--space-start", type=float, default=-1.0, help="... the minute its warm-up counts from (-1: this process's start)")
    ap.add_argument("--space-every", type=int, default=2, help="... the brain's state kept every this many of its ticks (2: 0.4 s)")
    ap.add_argument("--space-hid", type=int, default=128, help="... its hidden layer")
    ap.add_argument("--head2-opg", type=float, default=1.0, help="(1.7b) the combat order's share of the head's own term's gradient (live "
                    "H2_OPG): 0 the order as the start has it (asked, played, never learnt), 1 as 1.7a; its value in the ratio as it is")
    ap.add_argument("--ord-kl", type=float, default=0.0, help="(1.7b, AlphaStar) the weight of a KL from the start's order (the checkpoint's "
                    "order_ref, tools/b17b_init.py: the pros' fit) to the head's, its kinds and within each its candidates, on the readings "
                    "the order is asked at (live ORD_KL; 0: none)")
    ap.add_argument("--control-src", default="belief", help="... what it reads: the brain's state (belief, 256) or the brain's "
                    "state and his hands' memory, both detached (both, 256 + 512: the probe of 2026-10-24 read more from his memory; "
                    "the ring then holds three times as much); belief,both: two readouts side by side on one ring, each scored and "
                    "taught on its own (v0.4.2b)")
    ap.add_argument("--win-value", type=float, default=0.0, help="v0.4.3 (owner, 2026-10-24): the shadow win value (sim/win_value.py): "
                    "the value of WIN_SHADOW's pay (WIN_PAY as it would pay) on the brain's state and the hands' memory, detached; its own "
                    "Adam and random stream; never pay, advantage or play. Its weight (a factor on --win-value-lr); 0 = off (needs WIN_SHADOW=1)")
    ap.add_argument("--win-value-lr", type=float, default=1e-3, help="... its own Adam's rate at weight 1")
    ap.add_argument("--win-value-warm", type=float, default=60.0, help="... minutes over which its rate rises from nothing (from --win-value-start)")
    ap.add_argument("--win-value-start", type=float, default=-1.0, help="... the minute its warm-up counts from (-1: this process's start)")
    ap.add_argument("--win-value-every", type=int, default=2, help="... the states kept every this many of the brain's ticks (2: 0.4 s)")
    ap.add_argument("--win-value-hid", type=int, default=128, help="... its hidden layer")
    ap.add_argument("--win-value-gamma", type=float, default=1.0, help="... its discount a frame (1: the game's sum, cut at its end)")
    ap.add_argument("--win-value-lam", type=float, default=0.95, help="... TD(lambda) over its kept states")
    ap.add_argument("--win-value-cal-every", type=int, default=5, help="... every this many kept states go into the calibration at a game's end")
    ap.add_argument("--value-warm", type=int, default=0,
                    help="(v0.6.1) the critic's warm-up: the first N updates of this process learn the value outputs only (pol.v, "
                         "pol.v2: their own gradient of the value loss, clipped on its own at 0.5); every other weight takes no step "
                         "and its Adam moments and step count stand still (its gradient is None, so Adam skips it): the policy, the "
                         "trunk, the brain and every lesson are bit-identical through it, and the value learns a new pay before the "
                         "policy moves. Live: VALUE_WARM=N in live.json starts a warm-up of N updates from the rollout read after "
                         "the change (an update learnt on a rollout of the old pay is not counted); set it back to 0 after, or a "
                         "restart that reads the file starts it again. 0 = off")
    ap.add_argument("--gamma", type=float, default=0.998,
                    help="how far ahead rewards count: 0.995 = about 5 s, 0.998 = about 12 s, 0.999 = about 25 s")
    ap.add_argument("--demo-dir", default="", help="pro-demo training data (sim/demo_dataset.py), folders separated by commas")
    ap.add_argument("--demo-coef", type=float, default=0.0, help="weight of the imitation loss on pro demos (0 = off)")
    ap.add_argument("--demo-minutes", type=float, default=0.0, help="the demo loss fades to zero over this time (0 = constant)")
    ap.add_argument("--demo-batch", type=int, default=64, help="demo sequences per minibatch")
    ap.add_argument("--demo-len", type=int, default=64, help="frames per demo sequence")
    ap.add_argument("--demo-pool", type=int, default=48, help="demo files held in memory (a new random set every 20 updates)")
    ap.add_argument("--demo-heads", default="1,1,1,1,1,0.5,0.5,1",
                    help="weight of each action head in the demo loss: forward, strafe, vertical, turn, pitch, fire, weapon, walk")
    ap.add_argument("--teacher", default="multimap_v1", help="movement policy run used as a teacher in movement rounds ('' = none)")
    ap.add_argument("--teacher-skip", default="", help="'toxicity,lostworld:item': a map alone = no key labels in its runs; map:item "
                    "= none in its item runs, the movement teacher's in its jump runs. Maps on which the movement teacher gives no labels: where its "
                    "pupil test fails (tools/label_check.py), e.g. lava he walks into with its labels alone")
    ap.add_argument("--move-maps", default="", help="maps (comma list) he only learns to move on: one more simulator per map "
                    "named, with item runs and jump runs only (no games, no league seats)")
    ap.add_argument("--move-matches", type=int, default=0, help="... its size in pairs of players (0 = half of --matches)")
    ap.add_argument("--teach", type=float, default=0.5, help="weight of the teacher loss at the start of this run")
    ap.add_argument("--teach-minutes", type=float, default=240, help="the teacher loss fades to zero over this time")
    ap.add_argument("--teach-warm", type=float, default=0.0, help="minutes over which that weight first rises from nothing: a new "
                    "teacher at full weight moves the whole policy in its first update (0.60 at 0.5 with the strafe-jumping "
                    "teacher, 2026-10-09; the run before started at 0.021), while its loss is still large")
    ap.add_argument("--legs-teach", type=float, default=0.0,
                    help="stage C, part 1: the weight of the lesson of his legs (0 = off). On the frames the simulator gives a label "
                         "(LEGS_LABEL=1: the movement network's four choices where his legs carried him, or would have in a withheld "
                         "stretch) his own outputs for forward and back, sideways, jump and crouch and the view's turn are pulled "
                         "toward it: cross-entropy, the keys only on the frames his hand reads them. Not paid")
    ap.add_argument("--legs-teach-trunk", type=float, default=1.0, help="... the share of that lesson's gradient that reaches the shared "
                                                                        "layers (as --teach-trunk); the output layer learns it in full")
    ap.add_argument("--legs-teach-warm", type=float, default=0.0, help="... minutes over which its weight rises from nothing, counted from "
                                                                       "--fade-start (a teacher at full weight from the first update "
                                                                       "has cost him aim before)")
    ap.add_argument("--legs-learn", type=float, default=0.0,
                    help="(LEGS_IN, B-253 stage b) his legs' branch learns from games: its learning rate is this share of the rest's "
                         "(0.25: a quarter), through the rate schedule; 0 = off (stage a: frozen). On the frames his legs moved him "
                         "the branch's log-probability of its own draw (before the hand rule; its keys only on the frames his hand "
                         "reads them) joins the PPO ratio, with the run's advantage")
    ap.add_argument("--legs-feat", type=int, default=0,
                    help="(one movement network, step 3; LEGS_IN) 1: the legs' branch's second hidden layer goes through a new "
                         "layer legs_door (256 -> 256, at zero) into his fast GRU's input on every frame (sim/legs_unify.py; "
                         "the branch's numbers detached). Saved in the checkpoint: a resume keeps it")
    ap.add_argument("--legs-guide", type=int, default=0,
                    help="(one movement network, step 4; LEGS_IN) 1: his movement outputs (LEGS_TAKES) get w * the branch's "
                         "choice mapped onto their bins as log-probabilities, w learnt per output from 0 (sim/legs_unify.py). "
                         "Saved in the checkpoint")
    ap.add_argument("--legs-ent", type=float, default=0.0,
                    help="... the exploration bonus on the branch's four choices: this times his own movement outputs' weights in "
                         "--ent-heads (forward, strafe, vertical for its jump, turn), so 1 = the same as his; 0 = none (the default: "
                         "the branch starts sharp from its own training and its draws already explore; a bonus pulls it flat)")
    ap.add_argument("--gate-open", type=float, default=0.0,
                    help="the attention part's gate (sim/attn.py): the tokens whose gate is below zero in the network he starts from "
                         "(new tokens begin shut at -30: tools/targets_init.py) are opened over this many minutes, counted from "
                         "--fade-start: before every rollout their gate is set to a value rising in a straight line from --gate-from "
                         "to 0 (never lowered: a gate already further open stays until the line passes it). At 0 it stays 0 and is "
                         "saved so; a resume goes on from the clock. 0 = off: the gate is left as the checkpoint has it. The "
                         "league's files keep their own gates")
    ap.add_argument("--turn-add-open", type=float, default=0.0,
                    help="(LEGS_TURN_ADD) his turn correction on his legs starts shut (the bias of its choice 0 at duel_env's TA_SHUT "
                         "over the others: another choice drawn with the chance e^-20, which no update finds by trying). It is opened "
                         "over this many minutes, counted from --turn-add-start: before every rollout that bias is held at or under a value "
                         "falling in a straight line from TA_SHUT to --turn-add-to (never raised: a bias already lower stays). After that "
                         "it is the network's own. 0 = off: the bias is left as the checkpoint has it. The league's files keep theirs")
    ap.add_argument("--turn-add-start", type=float, default=-1.0, help="... the minute of training the opening counts from (as "
                    "--fade-start; -1: where this process starts, so a resume must pass the first start's minute, which the trainer prints)")
    ap.add_argument("--turn-add-to", type=float, default=4.68, help="... where the line ends: the bias of 0 over the others (with the "
                                                                    "weights at 0, 4.68 draws a correction on 10%% of his frames on his legs)")
    ap.add_argument("--keys-add-open", type=float, default=0.0,
                    help="(LEGS_KEYS_ADD) his five choices 'my legs' / mine' on his legs (forward/back, sideways, jump/crouch, walk, "
                         "zoom) start shut (the bias of 'my legs' at duel_env's KA_SHUT over 'mine'). They are opened over this many "
                         "minutes counted from --keys-add-start, as --turn-add-open: before every rollout each bias is held at or "
                         "under a line falling from KA_SHUT to --keys-add-to (never raised). 0 = off: as the checkpoint has them")
    ap.add_argument("--keys-add-start", type=float, default=-1.0, help="... the minute of training the opening counts from (-1: where "
                    "this process starts; a resume must pass the first start's minute, which the trainer prints)")
    ap.add_argument("--keys-add-to", type=float, default=2.94, help="... where the line ends: the bias of 'my legs' over 'mine' (with "
                                                                    "the weights at 0, 2.94 gives 'mine' on 5%% of the frames on his legs)")
    ap.add_argument("--legs-gate", type=int, default=0,
                    help="(v0.3.4 A; LEGS_IN) 1: his own movement outputs (0, 1, 2, 3, 7, 8) get g(h) x the legs' choice mapped onto "
                         "their bins (as --legs-guide's) plus a motor layer of the legs' 256 numbers; g a linear layer of his memory, "
                         "both at zero (sim/legs_unify.py). Counts where he drives himself. Saved in the checkpoint")
    ap.add_argument("--legs-residual", type=int, default=0,
                    help="(v0.3.4 B; LEGS_IN with --legs-learn) 1: on his legs the legs' logits become (1 - a(h)) x theirs + W h, "
                         "a = clamp(linear(h), 0, 1) per choice, both at zero: the simulator draws his legs' choice from that, and "
                         "it learns from those draws as the branch does. Saved in the checkpoint")
    ap.add_argument("--legs-residual-ent", type=float, default=0.1,
                    help="(--legs-residual) the exploration bonus on his legs' four choices: this times his own movement outputs' "
                         "weights in --ent-heads")
    ap.add_argument("--solo-self-drive", type=int, default=0,
                    help="(v0.3.4 C) 1: in item runs and jump runs his legs do not carry him (duel_env's SOLO_SELF) and the switch's "
                         "lesson is silent there")
    ap.add_argument("--switch-fade", type=int, default=0,
                    help="(v0.3.4 C) 1: a bias taken off the switch's 'legs' choice, from 0 (or the checkpoint's), raised by "
                         "--switch-fade-step after each update in which his own speed in the runs is at least --switch-fade-speed, "
                         "up to --switch-fade-max. Saved in the checkpoint and in policy.npz (the plugins take it off too)")
    ap.add_argument("--no-switch", type=int, default=0,
                    help="(v0.3.5, step 6) 1: the switch to his legs retired (sets duel_env's NO_SWITCH): his own network always "
                         "drives, the switch's lesson is dropped, and the legs' branch is no longer detached in legs_door and the "
                         "gate's motor layer: it learns from his own loss through them, at --legs-learn of the rate")
    ap.add_argument("--switch-fade-step", type=float, default=0.25)
    ap.add_argument("--switch-fade-speed", type=float, default=325.0)
    ap.add_argument("--switch-fade-max", type=float, default=8.0)
    ap.add_argument("--legs-door-lr-scale", type=float, default=0.25,
                    help="(--legs-feat, --legs-guide) legs_door and the guide's weights in an optimiser group of their own at this share "
                         "of the rate (through the rate schedule)")
    ap.add_argument("--gate-from", type=float, default=-6.0, help="... where the line begins (at -6 a look at such a token weighs a "
                                                                 "four-hundredth of what it weighs at 0)")
    ap.add_argument("--gate-start", type=float, default=-1.0,
                    help="(v0.3.6) the minute of training --gate-open's line counts from (default: --fade-start, as before): a run "
                         "that gives new tokens to a network whose older ones were opened already (tools/v036_init.py) starts their "
                         "line at its own first minute, not at the teachers' fade start (which would open them at once)")
    ap.add_argument("--kind-p", default="0.40,0.15,0.10,0.35",
                    help="share of rounds: normal duel, aim (scripted strafing target), one-weapon drill, movement")
    ap.add_argument("--bot-p", type=float, default=0.5, help="share of normal rounds against the scripted fighter")
    ap.add_argument("--react-ms", type=float, default=100, help="tracking delay on an enemy already in view (100: !aim default; 50 until branch aim2)")
    ap.add_argument("--acquire-ms", type=float, default=200, help="delay before an enemy who just came into view is noticed")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--env", default="duel_env", help="simulator module (duel_env_ffa: groups of more than two players)")
    ap.add_argument("--group", default="2", help="players per group, all against all (needs --env duel_env_ffa). Several "
                    "sizes separated by commas (2,3,4): the workers take them in turn, each with about as many players")
    ap.add_argument("--max-updates", type=int, default=0, help="(checks) stop after this many updates (0: --minutes alone)")
    ap.add_argument("--seed", type=int, default=-1, help="(checks) the trainer's own random streams (torch, numpy) seeded; -1: not (as before)")
    ap.add_argument("--dump-acts", default="", help="(checks) after each update: <this>_<update>.pt with the rollout's actions, log p, "
                                                    "values and rewards (a fixed-seed identity check of two runs)")
    ap.add_argument("--fast-train", type=int, default=0, choices=(0, 1, 2),
                    help="(train-perf) throughput preset: 0=off (bit-identical default), 1=Tier-1 exact fp32 speedups "
                         "(shm-rollout, slice-opp, active-only, fast-learn, fast-obs), 2=Tier-1 + tf32 + amp-bf16 + compile")
    ap.add_argument("--shm-rollout", type=int, default=None, help="(train-perf) 1: shared-memory worker IPC (zero pipe pickling/concat)")
    ap.add_argument("--slice-opp", type=int, default=None, help="(train-perf) 1: run opponent net/head2/legs only on the 25% snap_players seats")
    ap.add_argument("--active-only", type=int, default=None, help="(train-perf) 1: skip zero-weight snap_players in prox and PPO minibatches")
    ap.add_argument("--fast-learn", type=int, default=None, help="(train-perf) 1: reusable pinned staging, cuDNN head2.seq, JIT GAE, grouped Attn, fused Adam/clip, zero inner GPU syncs")
    ap.add_argument("--fast-obs", type=int, default=None, help="(train-perf) 1: enable FAST_OBS=1 and FAST_LEGS_OBS=1 in simulator workers")
    ap.add_argument("--tf32", type=int, default=None, help="(train-perf) 1: allow TensorCore TF32 matmul & cuDNN")
    ap.add_argument("--amp-bf16", type=int, default=None, help="(train-perf) 1: bfloat16 autocast on hidden layers (fp32 weights, ratios, GAE, value loss)")
    ap.add_argument("--compile", type=int, default=None, help="(train-perf) 1: torch.compile stateless encoder/attn/legs hotspots (graceful eager fallback)")
    a = ap.parse_args()
    import judge_guard as judge_guard_                      # (2.2b's guard) a win-chance pay from the item-blind judge is refused (a replay: --old-judge-replay 1)
    lv_g_ = None
    try:
        lv_g_ = json.load(open(os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", a.run, "live.json"), encoding="utf-8"))
    except (OSError, ValueError):
        pass
    ok_g_, why_g_ = judge_guard_.check(os.environ, lv_g_, os.environ.get("QLBOT_ROOT") or ROOT)
    if not ok_g_ and not a.old_judge_replay:
        print("REFUSED (the judge's guard, 2.2b): " + why_g_, flush=True)
        sys.exit(2)
    print("the judge's guard: " + ("--old-judge-replay 1: " if not ok_g_ else "") + why_g_, flush=True)
    os.environ["FG22"] = "1"                             # part a frame, o22_pack() a frame (the tracker's truths): reads only
    os.environ["SOLO_SELF"] = "1"


    import torch
    import torch.nn as nn
    if a.seed >= 0:                                          # (--seed) checks only: the simulators are seeded as always (3000 + worker)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
    sys.path.insert(0, HERE)
    import importlib
    E_ = importlib.import_module(a.env)
    ACTION_DIMS, OBS_DIM, PERSONAS, WEAPONS = E_.ACTION_DIMS, E_.OBS_DIM, E_.PERSONAS, E_.WEAPONS
    KEY_HEADS = (0, 1, 2, 6)                                 # forward, strafe, vertical, weapon key: the left hand's outputs
    V_HEAD = 2                                               # (JUMP_EVERY) the vertical key (none, jump, crouch): its jump bit is read on every
    KS_HEADS = tuple(getattr(E_, "KEY_SET_OUTS", ()))
    I_HEAD = getattr(E_, "INTENT_HEAD", len(ACTION_DIMS) - 1)                # the intention; (LEGS) the switch to his legs and the
    L_HEAD, L_TAKES = (E_.LEGS_HEAD, tuple(E_.LEGS_TAKES))   # outputs they take
    TA_HEAD = (-1)
    KA_HEAD, KA_COLS = (-1, ())       # his five "my legs' / mine" on his legs and their columns     # (LEGS_TURN_ADD) his turn correction on his legs: counted
    #                                                          on the frames his legs moved him only
    W_HEAD = E_.WAY_HEAD     # (WAYS) his way to his target: read with the intention,

    EN_I = E_.EN_INTENT     # (FIGHT_TARGET, HUNT) the intention "the enemy"
    TG_I = (E_.HOLD_INTENT, E_.HOLD_INTENT + E_.HOLD_SLOTS)     # (TARGETS) the intentions "place 1" to "place 8"

    # (LEGS_IN=1, B-253 stage a) his legs' network is a branch of his own: legs.0, legs.2, legs.4 (61 -> 256 -> 256 -> 17,
    # tanh), its weights those of --teacher's policy.npz (or the network's own, when it has them); frozen (no gradient, not
    # in the optimiser). The simulators send its inputs with every frame (duel_env's legs_prep()); its logits go back with
    # the actions and are what the simulator samples his legs' choices from. A league file without the branch is given
    # the movement network's.
    LEGS_SD, LEGS_D, LEGS_SAID = {}, 0, []
    def _teacher_npz(t_):
        if not t_:
            return None
        if t_.endswith(".npz"):
            return t_ if (os.path.isabs(t_) or os.path.exists(t_)) else os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", t_)
        return os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", t_, "policy.npz")

    z_ = np.load(_teacher_npz(a.teacher))
    LEGS_SD = {"legs.0.weight": z_["w0"], "legs.0.bias": z_["b0"], "legs.2.weight": z_["w1"], "legs.2.bias": z_["b1"],
               "legs.4.weight": z_["wp"], "legs.4.bias": z_["bp"]}
    LEGS_D = int(z_["w0"].shape[1])
    assert int(z_["wp"].shape[0]) == 17, "the legs' network has {} outputs, the simulator samples 3 + 3 + 2 + 9".format(z_["wp"].shape[0])
    print("legs inside (LEGS_IN, B-253 stage a): the branch {} -> 256 -> 256 -> 17 from {} ({} weights), {}".format(
        LEGS_D, a.teacher, sum(v_.size for v_ in LEGS_SD.values()),
        "learning at {:g} of the rate (stage b), exploration bonus {:g}".format(a.legs_learn, a.legs_ent)), flush=True)
    # (--legs-learn, B-253 stage b) the branch learns: its log-probability of its own draw (env.legs_raw: before the turn's
    # hand rule) on the frames his legs moved him joins the ratio; its own optimiser group at --legs-learn of the rate
    LEGS_DIMS = (3, 3, 2, 9)                                 # the branch's four choices: forward, sideways, jump, turn (the simulator's order)
    LEGS_KEYS = (True, True, True, False)                    # ... the first three are keys: they count on the frames his hand reads them
    FIRE_HEAD = 5                                            # (--rj-teach) the trigger (no, fire)
    RJC_H = int(getattr(E_, "RJC_HEADS", 9))                 # ... for the outputs 0 to RJC_H - 1
    HAND_HEAD = 6                                            # ... the weapon key's output, where its choices begin among all outputs' and
    HAND_O, HAND_D = sum(ACTION_DIMS[:HAND_HEAD]), ACTION_DIMS[HAND_HEAD]      # how many they are ("keep", then a choice a weapon)

    def wkey_add(lg, w):
        """(1.5a) his logits with w [..., HAND_D] added to the weapon key's"""
        return torch.cat([lg[..., :HAND_O], lg[..., HAND_O:HAND_O + HAND_D] + w, lg[..., HAND_O + HAND_D:]], -1)

    FIRE_O = sum(ACTION_DIMS[:5])                            # (1.7) the fire key's logits (the sixth output, 2 choices)
    import head2 as head2_                                   # (numpy at the top; the strategy head's own import below binds the same module)
    import h2freeze as h2frz_                                # (2.2b restart, --h2-freeze, --h2-wsc-freeze) the item picker held still
    CMB_ROWS, CMB_F, CMB_NCTX = head2_.CMB_ROWS, head2_.CMB_F, head2_.CMB_NCTX     # (1.7) the order's numbers (the simulator's the same)
    CMB_PASS0 = getattr(E_, "CMB_PASS0", 0)

    def order_draw(kl, ps):
        """(1.7) the kind and its candidate drawn from the held logits (the keep choice's stream: his play's draws untouched)"""
        ko = torch.multinomial(torch.softmax(kl.float(), -1), 1, generator=KGEN).squeeze(1)
        co = torch.zeros_like(ko)
        for k_ in range(1, head2_.CMB_NK):
            c0_, m_ = head2_.CMB_C0[k_], head2_.CMB_SLOTS[k_]
            pk_ = torch.softmax(ps[:, c0_:c0_ + m_].float(), -1)
            ck_ = torch.multinomial(torch.nan_to_num(pk_, nan=1.0 / m_).clamp(min=1e-12), 1, generator=KGEN).squeeze(1)
            co = torch.where(ko == k_, ck_, co)
        return ko, co

    def fkey_add(lg, f):
        """(1.7) his logits with f [..., 2] added to the fire key's"""
        return torch.cat([lg[..., :FIRE_O], lg[..., FIRE_O:FIRE_O + 2] + f, lg[..., FIRE_O + 2:]], -1)

    FRZ_ = [bool(a.freeze_choice)]                           # (2.1a, --freeze-choice: read by head_masks)

    def head_masks(dc, lv, ll, lo, act=None, so=None, ent=False, lt=None, wl=None, wd=None, rd=None):
        rc = rr = None
        if isinstance(rd, tuple) and len(rd) == 3:           # (2.3b, RACE_B) (the drill's frames, the races' frames, the rocket courses' frames)
            rd, rc, rr = rd
        elif isinstance(rd, tuple):                          # (2.3a, RACE) (the drill's frames, the races' frames)
            rd, rc = rd
        """per output: the frames its choice counted on (None: every frame). dc: the left hand's outputs were read, lv: the
        intention was read, ll: the switch to his legs was read, lo: his legs moved him (their outputs were not his).
        (LEGS_KEYS_ADD) act: his choices [..., outputs]: on his legs his own output of a column counts where he chose "mine"
        for it; the five choices count on his legs (the keys' on the frames his hand reads them).
        (JUMP_EVERY) the vertical key counts on every frame (on the frames between the hand's readings its stored choice is
        the jump bit alone: JumpCat); ent=True: the masks of the exploration bonus, where it stays on the hand's frames"""
        out = []
        mine_ = {}
        for j in range(len(ACTION_DIMS)):
            m = dc if j in KEY_HEADS else ((lv if lt is None else lt) if j == I_HEAD else (ll if j == L_HEAD else None))   # (1.7: lt the target's)
            if j == HAND_HEAD and wd is not None:                # (1.7c, --wrule; 2.1a, INS_BIND) the weapon key counts only where his own
                m = head2_.bound_mask(m, wd)                     # choice stood (the one definition: sim/head2.py)
            if True and j == V_HEAD and not ent:                   # (JUMP_EVERY) the jump read on every frame
                m = None
            if j == L_HEAD and so is not None and a.solo_self_drive:     # (--solo-self-drive) not in his runs
                m = m * (1.0 - so)
            if j == L_HEAD and True:                            # (--no-switch) the switch's lesson dropped
                m = ll * 0.0
            if j == W_HEAD:                                      # (WAYS) his way: on the frames the intention was read; on none with the switch off
                m = (lv * 0.0)   # (1.7: wl, the simulators' own)
            if j in L_TAKES:
                g_ = (1.0 - lo) if j not in mine_ else (1.0 - lo) + lo * mine_[j]      # (LEGS_KEYS_ADD) and where "mine" took it
                m = g_ if m is None else m * g_
            if j == TA_HEAD:                                     # (LEGS_TURN_ADD) his correction: only where it was added to his legs' turn
                m = lo
            if FRZ_[0] and j in (I_HEAD, HAND_HEAD):             # (2.1a, --freeze-choice) his target and the weapon key learn nothing
                m = lo * 0.0
            if rd is not None and j in (I_HEAD, W_HEAD, HAND_HEAD) and j >= 0:   # (2.2e, RDRILL) a drill's frames: his target, its way and the
                m = (1.0 - rd) if m is None else m * (1.0 - rd)  # weapon key count nothing there (the rail is all he has; no item lies there)
            if rc is not None and j in (I_HEAD, W_HEAD) and j >= 0:      # (2.3a, RACE) a race's frames: his target and its way count nothing
                m = (1.0 - rc) if m is None else m * (1.0 - rc)  # there (the leg's destination is his target); the weapon key, fire, view, jump learn
            if rr is not None and (j == HAND_HEAD or j == 5):    # (2.3b/2.5b, RACE_B/MOVE25B) course frames: weapon key never; fire on rocket/gun courses only
                g_ = (1.0 - rc) if j == HAND_HEAD else (1.0 - rc + rr)
                m = g_ if m is None else m * g_
            elif MOVE25_ON and rc is not None and (j == HAND_HEAD or j == 5):   # (2.5a, --move25) course frames: no weapon switch or fire
                m = (1.0 - rc) if m is None else m * (1.0 - rc)
            if True and ent and j in KS_HEADS:                  # (3.0c, --key-sets) no width bonus where no value was his to choose
                assert act is not None, "--key-sets: head_masks needs his stored choices for the width bonus's masks"
                fr_ = (act[..., j] != KS_CODE + (1 << ACTION_DIMS[j]) - 1).to(dc.dtype)
                m = fr_ if m is None else m * fr_
            out.append(m)
        return out

    OBS_FREEZE = 2e9                                         # frames after which the input statistics stand still (they did anyway)
    groups = [int(x) for x in str(a.group).split(",")]
    G = groups[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and os.environ.get("GPU_MEM_FRACTION"):
        # PyTorch keeps freed blocks and so fills the card whatever the batch needs (15.8 GB with 8372 players and with
        # 7560 alike, 2026-10-06): this caps what the process may hold, leaving room for the desktop and a game
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRACTION"]))
    if dev.type == "cpu":
        torch.set_num_threads(6)
    out = os.environ.get("OUT_DIR") or os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", a.run)
    os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
    maps = a.map.split(",")
    os.environ["TEACHER_SKIP"] = a.teacher_skip              # (read by the simulators: the key labels of a map's runs)
    course_keys = []
    lab_json = os.path.join(ROOT, "maps", "testlab", "rooms.json")
    if os.path.exists(lab_json):
        course_keys = list(json.load(open(lab_json)).get("courses", {}))
    pipes = []
    w_group = [groups[w % len(groups)] for w in range(a.workers)]             # group size of each worker
    w_match = [max(2, (2 * a.matches // g_) // 2 * 2) for g_ in w_group]       # ... and its groups: about 2 x matches players
    w_map = [maps[w % len(maps)] for w in range(a.workers)]
    move_maps = [m_ for m_ in a.move_maps.split(",") if m_]                    # (--move-maps) one more worker a map: runs only
    w_group += [2] * len(move_maps)
    w_match += [max(2, (a.move_matches or a.matches // 2) // 2 * 2)] * len(move_maps)
    w_map += move_maps
    w_move = [w >= a.workers for w in range(len(w_map))]
    for w in range(len(w_map)):
        m = w_map[w]
        p_main, p_work = mp.Pipe()
        _nav_p = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps", "nav_{}_sim.json".format(m))
        mp.Process(target=worker, args=(p_work, os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps", m + ".bsp"), w_match[w], 3000 + w,
                                        _nav_p if os.path.exists(_nav_p) else None, a.loadout,
                                        a.item_reward, a.drill_p, a.drill_weapons, (round(a.react_ms / 25), round(a.acquire_ms / 25)),
                                        tuple(float(x) for x in a.kind_p.split(",")), a.bot_p,
                                        _teacher_npz(a.teacher) if (a.teacher and m not in a.teacher_skip.split(",")) else None,   # (the worker reads TEACH_RUNS_<map>)
                                        tuple(a.lab_courses.split(",")), tuple(float(x) for x in a.lab_p.split(",")),
                                        tuple(float(x) for x in a.loadout_p.split(",")), a.lab_items, a.lab_gun,
                                        a.dmg_taken_w, a.no_walk, a.arena_len, a.arena_full, a.env, w_group[w],
                                        a.intent_seek, a.item_loss, a.stack_p, a.near_item_p, w_move[w]),
                   daemon=True).start()
        pipes.append(p_main)
    first = [p.recv() for p in pipes]
    obs = np.concatenate([f[0] for f in first])
    teach = np.concatenate([f[1] for f in first])
    hand = None      # (--hand-teach) the label of the frame about to be played
    rjl = np.zeros(len(obs), np.int8)                    # (--rj-teach) ... the rocket jump's (none on the first frame)
    rjc = None       # (--rj-copy) ... the runner's (none on the first frame)

    def legs_cat(parts):
        """(LEGS_IN) the workers' legs inputs as one array (a simulator without the movement network gives none: zeros)"""
        return np.concatenate([p_ if p_ is not None and p_.ndim == 2 and p_.shape[1] == LEGS_D else np.zeros((len(o_), LEGS_D), np.float32)
                               for p_, o_ in parts]).astype(np.float32)
    legs_x = legs_cat([(f[4], f[0]) for f in first])
    w24_np = (None)
    N = len(obs)
    IF_MAPS = sorted(set(w_map))                                         # (--item-floor) the maps, each player's, each map's big items
    IF_PM = np.concatenate([np.full(len(f[0]), IF_MAPS.index(w_map[w]), np.int64) for w, f in enumerate(first)])
    IF_OK = np.zeros((len(IF_MAPS), len(getattr(E_, "INTENTS", ()))), bool)
    for w, f in enumerate(first):
        for k_ in (f[5] if len(f) > 5 else ()):
            IF_OK[IF_MAPS.index(w_map[w]), int(k_)] = True
    TGT_OK = np.concatenate([np.repeat((np.asarray(f[6], bool) if (len(f) > 6 and f[6] is not None) else np.ones(len(getattr(E_, "INTENTS", ())), bool))[None],
                                       len(f[0]), 0) for f in first])   # (2.1f) each seat's map's targets
    H = a.hidden


    ATT = None                                               # (v0.2) the attention part's layout: it comes with the network he resumes from
    SLOW_CK = None                                           # (--slow-mem) the slow memory's layout: comes with the network as the attention part's
    HEAD_CK = None                                           # (--head) the head's layout: comes with the network, as the slow memory's
    AUX_CK = ()                                              # (--aux) which of the layers of 2026-10-12 the network he resumes from has
    AUX_SAVE = {}                                            # (--aux) what is kept in a saved file beside the lesson's layers
    UNI_CK = None                                            # (--legs-feat, --legs-guide) the parts' layout: comes with the network
    TRK_CK = None                                            # (--track, v0.3.11) the belief readout's layout: comes with the network
    BEL_CK = None                                            # (--belief, v0.4.0 A) the belief memory's layout: comes with the network
    TRZ_CK = None                                            # (--track-z, v0.4.0) the readout's second part: comes with the network
    BTOK_CK = None                                           # (--btoken, v0.4.1) the brain's token: comes with the network
    AH_CK = None                                             # (--ahead, v0.4.1) the readout of what comes next: comes with the network
    PASS_CK = None                                           # (1.7) the brain's pass readout: comes with the network
    CTL_CK = None                                            # (--control, v0.4.3) the readout "in control": comes with the network
    FOD_CK = None                                            # (--fight-odds, 1.7b) the fight odds: comes with the network
    SPR_CK = None                                            # (--space-read, 2.0b) the readout "space": comes with the network
    ORD_REF_CK = None                                        # (--ord-kl, 1.7b) the start's order, the KL's reference: comes with the network
    H2_INP_MAP = None                                        # (1.7b) a widened head's inp: where its old columns went (the optimizer's carry-over)
    RF_CK = None                                             # (--rule-fade, v0.4.2a) the faded columns and the gate: come with the network
    INPUTS_CK = INPUT_NAMES_CK = None                        # (1.8, sim/input_list.py) the cleaned list the network reads
    H2_CK = None                                             # (--head2, v0.4.3) the strategy head's layout: comes with the network
    WV_CK = None                                             # (--win-value, v0.4.3) the shadow win value: its layout and weights
    MS_CK = APR_CK = None                                    # (2.1, --map-sense, --appraise) top-level entries too, never in "model"
    STAY_CK = None                                           # (2.1, --stay) the same
    PLAN_CK = None                                           # (2.1c, --plan) the slow plan: the same
    PLAN_OPT_CK = None                                       # (2.1d) the slow plan inside the head: its Adam (top-level "plan_opt"; its weights in "model")
    SLOW_OPT_CK = None                                       # (2.1e) the slow halves inside the head: their Adam (top-level "slow_opt"; weights in "model")
    OUT_OPT_CK = OUT_STATS_CK = None                         # (2.1f) the outlook inside the head: its Adam ("out_opt"), its labels' statistics ("out_stats")
    O22_CK = None                                            # (2.2a) the tracker's, the desc outlooks', the second value's Adam, the facts' statistics ("out22")
    FG_CK = TRK22_OPT_CK = None                              # (2.2b) the fight network ("fight22": layout, weights, its Adam); the tracker's Adam ("trk22_opt")
    INS_CK = KN_CK = SPW_CK = None
    W24_CK = R24_CK = None                                   # (2.4a) weapon timing embedding metadata ("w24"), silent strategic readouts ("readouts24")
    S1_PASSTHROUGH_MODEL = {}                                # (2.5b, --stage1-motor) unbuilt frozen weights carried through save()
    if a.resume and os.path.exists(os.path.join(out, "policy.pt")):
        ck0_ = torch.load(os.path.join(out, "policy.pt"), weights_only=False, map_location="cpu")
        NR_CK0 = ck0_                                        # (2.3c, --near23) the file's scorer layout is read from it
        VIA_CK0 = ck0_                                       # (2.4b, --via24) the file's via24 scorer layout is read from it
        W24_CK, R24_CK = ck0_.get("w24"), ck0_.get("readouts24")
        ATT = ck0_.get("attn")
        SLOW_CK = ck0_.get("slow")
        HEAD_CK = ck0_.get("head")
        UNI_CK = ck0_.get("legs_unify")
        if any(k_.startswith("aux.") for k_ in ck0_["model"]):
            AUX_SAVE = dict(aux_heads=ck0_.get("aux_heads"))
        AUX_CK = tuple(h_ for h_ in ("target", "strength", "first", "near") if "aux.{}.weight".format(h_) in ck0_["model"])
        TRK_CK = ck0_.get("track") if any(k_.startswith("track.") for k_ in ck0_["model"]) else None
        BEL_CK = ck0_.get("belief") if any(k_.startswith("belief.") for k_ in ck0_["model"]) else None
        TRZ_CK = ck0_.get("track_z") if any(k_.startswith("trackz.") for k_ in ck0_["model"]) else None
        BTOK_CK = ck0_.get("btoken") if any(k_.startswith("attn.btok_") for k_ in ck0_["model"]) else None
        AH_CK = ck0_.get("ahead") if any(k_.startswith("ahead.") for k_ in ck0_["model"]) else None
        PASS_CK = ck0_.get("passodds") if any(k_.startswith("passr.") for k_ in ck0_["model"]) else None
        CTL_CK = ck0_.get("control") if any(k_.startswith("control.") for k_ in ck0_["model"]) else None
        FOD_CK = ck0_.get("fightodds") if any(k_.startswith("fight.") for k_ in ck0_["model"]) else None
        SPR_CK = ck0_.get("spaceread") if any(k_.startswith("space.") for k_ in ck0_["model"]) else None
        ORD_REF_CK = ck0_.get("order_ref")
        H2_INP_MAP = ck0_.get("head2_inp_map")                  # (1.7b, tools/b17b_init.py) the head's inp: each old column's new place
        RF_CK = ck0_.get("rule_fade")
        INPUTS_CK = ck0_.get("inputs")                       # (1.8, sim/input_list.py) the cleaned list the network was converted to
        INPUT_NAMES_CK = ck0_.get("input_names")
        H2_CK = ck0_.get("head2") if any(k_.startswith("head2.") for k_ in ck0_["model"]) else None
        WV_CK = ck0_.get("win_value")                        # (--win-value) a top-level entry, never in "model"
        MS_CK, APR_CK = ck0_.get("map_sense"), ck0_.get("appraise")    # (2.1) the same
        STAY_CK = ck0_.get("stay")                           # (2.1, --stay) the stay value: the same
        PLAN_CK = ck0_.get("plan")                           # (2.1c, --plan) the slow plan: the same
        PLAN_OPT_CK = ck0_.get("plan_opt")                   # (2.1d) the slow plan inside the head: its Adam
        SLOW_OPT_CK = ck0_.get("slow_opt")                   # (2.1e) the slow halves inside the head: their Adam
        OUT_OPT_CK, OUT_STATS_CK = ck0_.get("out_opt"), ck0_.get("out_stats")   # (2.1f) the outlook inside the head: its Adam, its labels' statistics
        O22_CK = ck0_.get("out22")                           # (2.2a)
        FG_CK, TRK22_OPT_CK = ck0_.get("fight22"), ck0_.get("trk22_opt")     # (2.2b)
        INS_CK = ck0_.get("ins")                          # (2.1, --ins) the instruction's scorer: the same
        KN_CK, SPW_CK = ck0_.get("known"), ck0_.get("spawn")  # (2.1, --known-odds, --spawn-odds) the brain's two new readouts: the same
        del ck0_
    ATT_MEM = bool(ATT is not None and ATT.get("mem"))
    if ATT_MEM:
        assert int(ATT["mem"]) == H, "the attention part's memory query reads {} numbers, his memory has {}".format(ATT["mem"], H)
        print("attention: block 2's query also from his memory of the frame before (--attn-mem-query)", flush=True)
    if ATT is not None:
        import attn as attn_
        assert ATT["obs_dim"] == OBS_DIM, "the network's tokens are cut from {} inputs, the simulator has {}".format(ATT["obs_dim"], OBS_DIM)
        print("attention: " + attn_.describe(ATT), flush=True)
    SLOW = SLOW_CK                                           # (--slow-mem) the network's own part, or a new one with its door shut
    if SLOW is not None or a.slow_mem > 0:
        import slowmem as slowmem_
        if SLOW is None:
            SLOW = slowmem_.layout(size=a.slow_size, inp=a.slow_in, every=a.slow_every, ring=320, fast=H, enc=256)
        assert SLOW["fast"] == H and SLOW["enc"] == 256, "the slow memory's layout does not fit the network: {}".format(SLOW)
        assert a.steps % SLOW["every"] == 0, "--steps {} is not a whole number of the slow memory's ticks ({})".format(a.steps, SLOW["every"])
        print(slowmem_.describe(SLOW) + ("" if SLOW_CK is not None else " (new: its door shut)"), flush=True)
    SLOW_SAVE = {"slow": SLOW} if SLOW else {}               # (a checkpoint without the part is as it was)
    AUX_W = float(a.aux)                                     # (--aux) the lesson's weight. Its output layers are in the network when the
    AUX_HEADS = tuple(x_ for x_ in a.aux_heads.split(",") if x_)
    assert all(x_ in ("place", "appear", "fight", "items", "target", "strength", "first", "near") for x_ in AUX_HEADS), a.aux_heads
    AUX_Q = tuple(h_ for h_ in ("target", "strength", "first", "near") if AUX_W > 0 and h_ in AUX_HEADS)       # (2026-10-12) the questions asked beside the four,
    AUX_NEW = tuple(h_ for h_ in ("target", "strength", "first", "near") if h_ in AUX_Q or h_ in AUX_CK)        # and their layers in the network (asked, or come with it)
    AUX_NN = dict(target=len(getattr(E_, "INTENTS", ())), strength=4 + len(E_.WEAPONS), first=6,       # their outputs: the intentions; 4 bands + the weapons; 3 + 3;
                  near=2 * len(getattr(E_, "INTENTS", ())))                                            # the intentions twice (the landmark now, later)
    AUX_KO = (("target", 0, AUX_NN["target"]), ("strength", 0, 4), ("strength", 4, AUX_NN["strength"]), ("first", 0, 3), ("first", 3, 6))   # label j: its layer, its outputs
    AUX_KN = tuple(hi_ - lo_ for _, lo_, hi_ in AUX_KO) + (AUX_NN["target"],)                           # the classes of each label (the sixth: the target, enemy unseen)
    aux = None
    AUX_COLS = getattr(E_, "AUX_COLS", None)
    assert AUX_COLS is not None and all(len(f) > 2 and f[2] is not None for f in first), \
        "--aux: the simulator {} gives no info['aux'] (p_b1_env.py)".format(a.env)
    AUX_IX = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
    aux = np.concatenate([f[2] for f in first])
    fr_ = [int(x_) for x_ in a.aux_frames.split(",")]
    AUX_FR = (min(fr_[0], a.steps), min(fr_[1], a.steps - a.steps // 4), min(fr_[2], a.steps - a.steps // 4))
    AUX_SAVE = dict(aux_heads=dict(place=3, appear=2, fight=4, items=2, place_units=1500.0, angle_degrees=90.0, damage_points=100.0,
                                   item_seconds=40.0, fight_classes=("neither", "frag", "fragged"), frames=AUX_FR, cols=tuple(AUX_COLS)))
    AUX_MI = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5], device=dev)   # which label each measure is of
    print("aux: weight {} on {}, {} of its gradient into the shared layers; windows in frames: appears within {}, the fight within {}, "
          "damage over {} (asked: {}; a rollout is {})".format(AUX_W, "+".join(AUX_HEADS), a.aux_trunk, AUX_FR[0], AUX_FR[1], AUX_FR[2],
                                                               a.aux_frames, a.steps), flush=True)
    if AUX_NEW:
        AUX_SAVE["aux_heads"].update({h_: AUX_NN[h_] for h_ in AUX_NEW})
    if AUX_Q:
        assert all(c_ in AUX_IX for c_ in ("en_target", "en_band", "en_weapon", "mega_take", "red_take")), \
            "--aux-heads {}: the simulator {} has not the columns for them (p_g15_env.py)".format(a.aux_heads, a.env)
        AUX_FW = min(int(a.aux_first_frames), a.steps - a.steps // 4)
        AUX_SAVE["aux_heads"].update(target_classes=tuple(E_.INTENTS), band_edges=tuple(getattr(E_, "AUX_BANDS", ())), weapon_classes=tuple(E_.WEAPONS),
                                     first_classes=("nobody", "he", "another"), first_frames=AUX_FW)
        print("aux: and {}: {} outputs; who takes the big items next within {} frames (asked: {})".format(
            "+".join(AUX_Q), "+".join(str(AUX_NN[h_]) for h_ in AUX_Q), AUX_FW, a.aux_first_frames), flush=True)
    if "near" in AUX_Q:
        assert "en_near" in AUX_IX, "--aux-heads near: the simulator {} has not the column for it (p_g15_near_env.py)".format(a.env)
        AUX_NW = max(1, min(int(a.aux_near_frames), a.steps - a.steps // 4))
        AUX_SAVE["aux_heads"].update(near_classes=tuple(E_.INTENTS), near_frames=AUX_NW)
        print("aux: near: the landmark nearest the enemy now and {} frames on (asked: {})".format(AUX_NW, a.aux_near_frames), flush=True)

    AUX_TAIL, AUX_FRESH = AUX_W > 0 and a.aux_tail, (float(a.aux_fresh))      # (v0.2.2) the revised guessing game
    AUX_UNSEEN, AUX_MEAS = AUX_W > 0 and a.aux_unseen, AUX_W > 0 and a.aux_measure
    AUX_TW, AUX_TWN, AUX_TAILD, AUX_LIFE, AX2_ST = 0, 0, None, None, {}
    BEL_IX = None
    assert 0.0 <= AUX_FRESH <= AUX_BEL_AGE, "--aux-fresh: 0 to {} seconds".format(AUX_BEL_AGE)
    AUX_TW = max(([AUX_FR[0]] if "appear" in AUX_HEADS else []) + ([AUX_FR[1], AUX_FR[2]] if "fight" in AUX_HEADS else [])
                 + ([AUX_FW] if "first" in AUX_Q else []) + ([AUX_NW] if "near" in AUX_Q else []) + [0])
    BEL_IX = None
    # (v0.4: the enemy's stack, N_ES, comes last since the belief merge; until 2026-10-16 it was not subtracted here and the
    # five columns read were six to the left of the belief: only the guessing lesson's masks and measures read them)
    o_ = OBS_DIM - (getattr(E_, "N_YT", 0) + getattr(E_, "N_SP", 0) + getattr(E_, "N_SPT", 0) + getattr(E_, "N_INS", 0)) - getattr(E_, "N_ORD", 0) - getattr(E_, "N_ITEMS", 0) - getattr(E_, "N_DRIFT", 0) - getattr(E_, "N_EMG", 0) - getattr(E_, "N_PREF", 0) - getattr(E_, "N_RAIM", 0) - getattr(E_, "N_ES", 0) - getattr(E_, "N_B3", 0) - getattr(E_, "N_B2", 0) - E_.N_V02 + E_.V02_GAME + E_.V02_POS
    BEL_IX = np.array([o_, o_ + 1, o_ + 2, o_ + 3, o_ + 8], np.int64)
    if getattr(E_, "INPUT_LIST", None) is not None:   # (1.8) a cleaned list: the same five columns, by name
        BEL_IX = np.array([E_.col("v02 believed", n_) for n_ in ("a place is believed", "believed place: forward", "believed place: left",
                                                                 "believed place: up", "how far he can have got since")], np.int64)
    BEL_SEEN = [0]

    def bel_check(o):
        """(--aux-fresh, --aux-measure) the belief's columns are where the simulator puts them: "believes" is 0 or 1; with no
        belief the place reads 0 and the age 1 (checked on the first update's frames)"""
        bo_ = o[:, BEL_IX]
        nb_ = bo_[:, 0] == 0
        assert np.isin(bo_[:, 0], (0.0, 1.0)).all() and np.abs(bo_[nb_][:, 1:4]).max(initial=0.0) == 0.0 and (bo_[nb_][:, 4] == 1.0).all(), \
            "the belief's columns {} are not where the simulator puts them".format(BEL_IX.tolist())
        BEL_SEEN[0] += len(o)
    if BEL_IX is not None:
        bel_check(obs)
        print("aux (v0.2.2): tail {} ({} frames), fresh {} s, unseen {}, measure {}".format(bool(True), AUX_TW, AUX_FRESH, bool(True),
                                                                                           bool(True)), flush=True)

    # (--track, --info-pay; v0.3.11, docs/v0.3.11/INFO_PAY.md) the belief readout (sim/track.py): its layout comes with the
    # network he resumes from, or is made new when the lesson or the pay is asked for (its last layer at zero). Off: nothing here
    import track as track_
    TRK_PARTS = track_.parse_weights(a.track_parts)
    # (--belief, v0.4.0 A; sim/belief.py) the belief memory: its layout comes with the network, or is made new by --belief (its
    # own start). With it the readout reads the belief's state, never his memory
    import belief as belief_
    BEL_L = BEL_CK
    if BEL_L is None and a.belief > 0:
        BEL_L = belief_.layout(OBS_DIM, hid=a.belief, every=a.belief_every)
    BEL = BEL_L is not None
    BK = int(BEL_L["every"]) if BEL else 0
    if BEL:
        n_it_, n_or_ = getattr(E_, "N_ITEMS", 0), getattr(E_, "N_ORD", 0) + (getattr(E_, "N_YT", 0) + getattr(E_, "N_SP", 0) + getattr(E_, "N_SPT", 0))   # (the brain reads the inputs it was made with: the first
        assert int(BEL_L["obs_dim"]) in (OBS_DIM, OBS_DIM - n_or_, OBS_DIM - n_it_ - n_or_) or (getattr(E_, "INPUT_LIST", None) is not None and int(BEL_L["obs_dim"]) == int(E_.N_BRAIN)), \
            "the belief reads {} inputs, the simulator has {}".format(BEL_L["obs_dim"], OBS_DIM)                # ones; b1.2c's and 1.7's are the hands')
        assert a.belief <= 0 or (int(a.belief) == int(BEL_L["hid"]) and int(a.belief_every) == BK), \
            "--belief {} --belief-every {}: the network's belief is {} every {}".format(a.belief, a.belief_every, BEL_L["hid"], BK)
        assert a.steps % BK == 0, "--steps {} is not a whole number of the belief's ticks ({})".format(a.steps, BK)
        assert TRK_CK is None or TRK_CK.get("src") == "belief", \
            "the network's readout reads his memory: give it a fresh one on the belief (tools/belief_init.py add --replace-track)"
        print(belief_.describe(BEL_L) + (" (from the network)" if BEL_CK is not None else " (new)"), flush=True)
    else:
        assert TRK_CK is None or TRK_CK.get("src") != "belief", "the network's readout reads a belief memory it does not have"
    BEL_SAVE = {"belief": BEL_L} if BEL else {}
    BEL_LR = float(a.belief_lr_scale)
    TRK_L = TRK_CK if TRK_CK is not None else (track_.layout(weights=TRK_PARTS))
    TRK = TRK_L is not None                                  # the readout's layers are in the network (kept as they are while off)
    TRK_ON = TRK and (a.track > 0 or a.info_pay > 0)         # the truth is read from the simulators (TRACK_TRUTH=1)
    if TRK:
        TRK_L = dict(TRK_L, weights=TRK_PARTS)
    if BEL:                                                  # (the layout says what the readout reads: tools and checks can tell)
        TRK_L = dict(TRK_L, src="belief", inp=int(BEL_L["hid"]))
        print("track: --track-trunk {} is not used with --belief (the lesson reaches the belief and the readout only)".format(a.track_trunk), flush=True)
    TRK_IN = int(BEL_L["hid"]) if BEL else H                 # what the readout reads: the belief's state, or his memory
    TRK_EVERY = BK if BEL else a.info_every                  # the frames the readout is scored on in the rollout (the counters)
    TRK_SAVE = {"track": TRK_L} if TRK else {}
    import track_z as trz_
    import zonemap as zonemap_
    TRZ_PARTS = trz_.parse_weights(a.track_z)
    TRZ_L = TRZ_CK if TRZ_CK is not None else (trz_.layout(weights=TRZ_PARTS, inp=int(BEL_L["hid"])) if (a.track_z and BEL) else None)
    assert TRZ_L is None or BEL, "--track-z: with --belief (it reads the belief's state)"
    TRZ = TRZ_L is not None                                  # the part's layers are in the network
    if TRZ and TRZ_PARTS is None:
        TRZ_PARTS = dict(TRZ_L["weights"])
    TRZ_ON = TRZ and TRK_ON and bool(a.track_z)              # its lesson and counters (the truth: TRACK_Z=1)
    if TRZ:
        TRZ_L = dict(TRZ_L, weights=TRZ_PARTS)
        TRK_SAVE["track_z"] = TRZ_L
    TRZ_LR = float(a.track_lr_scale)
    import btoken as btoken_                                 # (v0.4.1) the brain's token (sim/btoken.py) and the readout ahead (sim/ahead.py)
    import ahead as ahead_
    import passodds as passodds_                             # (1.7) the brain's lesson of the odds he passes the order's candidates
    import control as control_                               # (v0.4.3) the readout "in control" (sim/control.py)
    import fightodds as fightodds_                           # (1.7b) the readout "the fight odds" (sim/fightodds.py)
    import spaceread as spaceread_                           # (2.0b) the readout "space" (sim/spaceread.py)
    BTOK_L = BTOK_CK
    if BTOK_L is None and a.btoken:
        assert BEL and TRK, "--btoken: with --belief and its readout (--track)"
        BTOK_L = btoken_.layout(TRK_L, TRZ_L, BK, btoken_.seen_col(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "INPUTS.csv")))
    BTOK = BTOK_L is not None                                # the token's layers are in the network
    BTOK_ON = BTOK and bool(a.btoken)                        # it is made and fed in this run's rollouts
    if BTOK:
        assert ATT is not None, "--btoken: the network has no attention part"
        ATT = dict(ATT, btok=int(BTOK_L["dim"]))
        BTOK_G = [float(BTOK_L.get("gate", 0.0))]
        if not BTOK_ON:
            BTOK_G[0] = 0.0
        print(btoken_.describe(dict(BTOK_L, gate=BTOK_G[0])) + (" (from the network)" if BTOK_CK is not None else " (new: shut)")
              + ("" if BTOK_ON else ": NOT fed in this run (--btoken 0): the gate stays shut"), flush=True)
    else:
        BTOK_G = [0.0]
    import rule_fade as rfade_                               # (v0.4.2a) the rule fade (sim/rule_fade.py)
    RF_L = RF_CK
    if RF_L is None and a.rule_fade:
        RF_L = rfade_.layout(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "INPUTS.csv"),
                             readers=True, blind=bool(getattr(E_, "BLIND_BRAIN", False)))
    RF = RF_L is not None                                    # the network has the entry
    RF_ON = RF and bool(a.rule_fade)                         # the gate moves in this run (off: g 0, the network without the fade)
    if RF:
        assert max(RF_L["cols"]) < OBS_DIM, "--rule-fade: the columns are past the network's inputs"
        RF_L = dict(RF_L, readers=True, blind=bool(getattr(E_, "BLIND_BRAIN", False)))    # (what this run's simulator does)
        RF_G = [float(RF_L.get("g", 0.0))]
        if not RF_ON:
            RF_G[0] = 0.0
        print(rfade_.describe(dict(RF_L, g=RF_G[0])) + (" (from the network)" if RF_CK is not None else " (new: shut)")
              + ("" if RF_ON else ": NOT moved in this run (--rule-fade 0): g stays 0"), flush=True)
        assert RF_ON and BTOK_ON, "BRAIN_READ=1: with --rule-fade 1 and the brain's token fed (--btoken 1): the answer the simulators read is the token's"
    else:
        RF_G = [0.0]
        assert not True, "BRAIN_READ=1 without --rule-fade: no brain's answer goes to the simulators"
    SF_COLS = [int(c_) for c_ in ((RF_L or {}).get("more") or {}).get("cols", ())] if RF else []   # (1.8) the rule fade's second group: the
    SF = bool(SF_COLS)                                       # strategy inputs, out of the hands by the live SFADE (0: as without it)
    SF_G = [float(((RF_L or {}).get("more") or {}).get("g", 0.0)) if SF else 0.0]
    if SF:
        print("strategy fade (1.8): {} columns of the hands' inputs times (1 - g), g {:.4f} now (live: SFADE); the head reads them unfaded".format(len(SF_COLS), SF_G[0]), flush=True)
    CLEAN_COLS = [int(c_) for c_ in ((RF_L or {}).get("clean") or {}).get("cols", ())] if RF else []   # (2.4a) clean-slate fade out of fast hands
    CF = bool(CLEAN_COLS)
    CF_G = [(float(((RF_L or {}).get("clean") or {}).get("g", 0.0)) if CF else 0.0)]
    if CF:
        print("clean-slate fade (2.4a): {} legacy columns of the hands' inputs times (1 - g), g {:.4f} now (live: CLEAN_FADE); brain & head2 keep them".format(
            len(CLEAN_COLS), CF_G[0]), flush=True)
    BF = BEL and bool((BEL_L.get("fade") or {}).get("cols"))  # the network's brain has the entry (its own g applies, moved or not)
    BF_G = [float(BEL_L["fade"]["g"]) if BF else 0.0]
    if BF:
        assert sorted(BEL_L["fade"]["cols"]) == sorted(RF_L["cols"]) if RF else True, "--brain-fade: the brain's columns are not the rule fade's"
        BEL_SAVE = {"belief": BEL_L}
        print("brain fade (v0.6.1b): the brain reads {} rule-made columns times (1 - g), g {:.4f} now{}".format(
            len(BEL_L["fade"]["cols"]), BF_G[0], ": NOT moved in this run (--brain-fade 0)"), flush=True)
    AH_PARTS = ahead_.parse_weights(a.ahead)
    AH_L = AH_CK
    if AH_L is None and a.ahead:
        assert BEL, "--ahead: with --belief (it reads the belief's state)"
        AH_L = ahead_.layout(ACTION_DIMS[I_HEAD], inp=int(BEL_L["hid"]), weights=AH_PARTS,
                             race="race_me_mh" in tuple(getattr(E_, "AUX_COLS", ())))      # (the item race: TRACK_RACE=1)
    AH = AH_L is not None
    if AH and AH_PARTS is None:
        AH_PARTS = dict(AH_L["weights"])
    AH_ON = AH and TRK_ON and bool(a.ahead)
    AH_LR = float(a.track_lr_scale)
    if AH:
        AH_L = dict(AH_L, weights=AH_PARTS)
        TRK_SAVE["ahead"] = AH_L
        print("ahead (v0.4.1): the brain's readout of the enemy in {} s, what he goes for ({}), when he appears; {}; lesson {} rising over {} min, "
              "its layers at {} times --lr".format(AH_L["horiz"], AH_L["n_target"], "from the network" if AH_CK is not None else "new (its last layer at zero)",
                                                    AH_PARTS if AH_ON else "off", a.ahead_warm, AH_LR), flush=True)
    PASS_L = PASS_CK                                         # (1.7) the brain's pass readout: from the network, or new with --pass-odds
    PASS = PASS_L is not None
    PASS_ON = PASS and TRK_ON and a.pass_odds > 0
    PASS_LIVE = [float(a.pass_odds)]
    if PASS:
        TRK_SAVE["passodds"] = PASS_L
        print("pass odds (1.7): the brain's readout of the odds he passes each candidate within {} s; {}; lesson {} rising over {} min, its "
              "layers at {} times --lr".format(PASS_L["horiz"], "from the network" if PASS_CK is not None else "new (its last layer at zero)",
                                               a.pass_odds if PASS_ON else "off", a.pass_warm, AH_LR), flush=True)
    if CTL_CK is not None and int(CTL_CK.get("version", 1)) != 2:  # (v0.4.2b) a one-readout layout of branch v043-control: not carried over
        print("control: the network's readout (layout version {}) is left out; new readouts are made".format(CTL_CK.get("version", 1)), flush=True)
        CTL_CK = None
    CTL_L = CTL_CK                                           # (--control, v0.4.3) the readouts "in control": their layout, from the network or new
    if CTL_L is None and a.control > 0:
        assert BEL and TRK_ON, "--control: with --belief and --track (it reads the belief's state)"
        assert all(c_ in tuple(getattr(E_, "AUX_COLS", ())) for c_ in control_.COLS), "--control: the simulator gives no ctl_ columns (CONTROL_TRUTH=1)"
        CTL_L = control_.layout(srcs=a.control_src, bel=int(BEL_L["hid"]), mem=H, hid=a.control_hid, every=a.control_every,
                                horizon_frames=int(E_.CONTROL_D), tick=int(BEL_L["every"]))
    CTL = CTL_L is not None
    CTL_ON = CTL and a.control > 0
    if CTL_ON:
        assert int(CTL_L["horizon"]) == int(E_.CONTROL_D) and int(CTL_L["tick"]) == int(BEL_L["every"]), \
            "--control: the readout was made for a horizon of {} frames and ticks of {}; the simulator's CONTROL_D is {}".format(
                CTL_L["horizon"], CTL_L["tick"], E_.CONTROL_D)
        assert tuple(control_.names(CTL_L)) == control_.parse_srcs(a.control_src), \
            "--control-src {}: the network's readouts are {}".format(a.control_src, control_.names(CTL_L))
        assert int(CTL_L["bel"]) == int(BEL_L["hid"]) and int(CTL_L["mem"]) in (0, H), "--control: the readouts' widths do not fit the network"
    FOD_L = FOD_CK                                           # (--fight-odds, 1.7b) the fight odds: its layout, from the network or new
    FOD = FOD_L is not None
    FOD_ON = FOD and a.fight_odds > 0
    if FOD_ON:
        assert int(FOD_L["horizon"]) == int(E_.FIGHT_D) and int(FOD_L["tick"]) == int(BEL_L["every"]), \
            "--fight-odds: the readout was made for a horizon of {} frames and ticks of {}; the simulator's FIGHT_D is {}".format(
                FOD_L["horizon"], FOD_L["tick"], getattr(E_, "FIGHT_D", None))
        assert int(FOD_L["bel"]) == int(BEL_L["hid"]) and int(FOD_L["mem"]) == H, "--fight-odds: the readout's widths do not fit the network"
    if FOD:
        TRK_SAVE["fightodds"] = FOD_L
        print("fight odds (1.7b): the brain's readout of how a fight that is on ends (his enemy dead first, he dead first) within {} frames, "
              "on the brain's state and his hands' memory ({} -> {} -> 2), {}; lesson {} (rate {} x weight, rising over {} min); its ring "
              "every {} tick(s)".format(FOD_L["horizon"], FOD_L["width"], FOD_L["readouts"][0]["hid"],
                                        "from the network" if FOD_CK is not None else "new (its last layer at zero)",
                                        a.fight_odds if FOD_ON else "off", a.fight_lr, a.fight_warm, FOD_L["every"]), flush=True)
    SPR_L = SPR_CK                                           # (--space-read, 2.0b) the readout "space": its layout, from the network or new
    SPR = SPR_L is not None
    SPR_ON = SPR and a.space_read > 0
    if SPR_ON:
        assert all(c_ in tuple(getattr(E_, "AUX_COLS", ())) for c_ in spaceread_.COLS), "--space-read: the simulator gives no sp_ columns (SPACE_TRUTH=1)"
        assert int(SPR_L["tick"]) == int(BEL_L["every"]) and int(SPR_L["bel"]) == int(BEL_L["hid"]) and int(SPR_L["mem"]) == H, \
            "--space-read: the readout's widths or tick do not fit the network"
    if SPR:
        TRK_SAVE["spaceread"] = SPR_L
        print("space (2.0b): the brain's readout of the threat on him, what he puts on the enemy, the map's cover and {} zones', on the brain's "
              "state and his hands' memory ({} -> {} -> {}), {}; lesson {} (rate {} x weight, rising over {} min); its ring every {} tick(s)".format(
                  spaceread_.SP_Z, SPR_L["width"], SPR_L["readouts"][0]["hid"], SPR_L["d"],
                  "from the network" if SPR_CK is not None else "new (its last layer at zero)",
                  a.space_read if SPR_ON else "off", a.space_lr, a.space_warm, SPR_L["every"]), flush=True)
    if ORD_REF_CK is not None:
        TRK_SAVE["order_ref"] = ORD_REF_CK                   # (--ord-kl) carried from file to file
    if CTL:
        TRK_SAVE["control"] = CTL_L
        print("control (v0.4.3/v0.4.2b): the brain's readouts 'in control' ({}), {}; lesson {} (rate {} x weight, rising over {} min "
              "from minute {}), states every {} ticks over {} frames ({} wide)".format(
                  ", ".join("{} {} -> {} -> {}".format(r_["name"], r_["inp"], r_["hid"], r_["d"]) for r_ in CTL_L["readouts"]),
                  "from the network" if CTL_CK is not None else "new (their last layers at zero)", a.control if CTL_ON else "off",
                  a.control_lr, a.control_warm, a.control_start,
                  CTL_L["every"], CTL_L["horizon"], CTL_L["width"]), flush=True)
    BA_SEND = bool(getattr(E_, "BLIND_AHEAD", False)) or bool(getattr(E_, "COMBAT", False))   # (v0.4.3, BLIND_AHEAD; 1.7, COMBAT: the cut-off's
    BA_SEND = BA_SEND or True
    assert True and AH, "AHEAD_IN=1: with BRAIN_READ=1 and the readout ahead (--ahead): its places are the hands' new inputs"
    print("2.2c (AHEAD_IN): the readout ahead's places (1, 2, 4 s) go to the simulators with the brain's answer: the hands' inputs of "
          "group 'b22c ahead'", flush=True)
    TRZ_TC, TRZ_MAPI = None, None
    TRZ_PRIOR = np.zeros((len(zonemap_.MAPS), trz_.MAX_Z))    # (the counters' map prior: how often the enemy stood in each zone, so far)
    TRK_IX, TRK_TC, TRK_K = None, None, [0.0, 0.0]           # (the truth's columns; the pay's k and the lesson's weight of this rollout)
    if TRK_ON:
        assert groups == [2], "--track / --info-pay: duels only (--group 2): the pay pairs seat i with seat i ^ 1"
        cols_ = tuple(getattr(E_, "AUX_COLS", ()))
        need_ = track_.COLS + ("trk_on", "en_in_view", "unseen_s", "bel_ok", "bel_fwd", "bel_left", "bel_up", "bel_age", "es_stack")
        assert all(c_ in cols_ for c_ in need_) and all(len(f) > 2 and f[2] is not None for f in first), \
            "--track / --info-pay: the simulator {} gives no TRACK_TRUTH columns (set TRACK_TRUTH=1)".format(a.env)
        TRK_IX = {k_: i_ for i_, k_ in enumerate(cols_)}
        TRK_TC = [TRK_IX[c_] for c_ in track_.COLS]
        if TRZ_ON:                                           # (--track-z) its truth: TRACK_Z=1
            assert all(c_ in cols_ for c_ in trz_.COLS + ("zone_map", "zone_seen", "x", "y", "z", "yaw")), \
                "--track-z: the simulator {} gives no TRACK_Z columns (set TRACK_Z=1)".format(a.env)
            TRZ_TC = [TRK_IX[c_] for c_ in trz_.COLS]
            print("track_z (v0.4.0): the readout's second part {} ({} -> {} -> {}: zones over at most {}, speed, direction over 0.2 s); "
                  "lesson parts {} rising over {} min, its layers at {} times --lr".format(
                      "from the network" if TRZ_CK is not None else "new (its last layer at zero)", TRZ_L["inp"], TRZ_L["hid"], TRZ_L["d"],
                      trz_.MAX_Z, TRZ_PARTS, a.track_z_warm, TRZ_LR), flush=True)
        if aux is None:
            aux = np.concatenate([f[2] for f in first])
        print("track (v0.3.11): the belief readout {} ({} -> {} -> {}); lesson {} (memory share {}, warm {} min), parts {}; info pay {} "
              "every {} frames (after {} min, rising over {} min){}".format(
                  "from the network" if TRK_CK is not None else "new (its last layer at zero)", TRK_IN, TRK_L["hid"], TRK_L["d"], a.track,
                  a.track_trunk if not BEL else "none (--belief)", a.track_warm, TRK_PARTS, a.info_pay, a.info_every, a.info_delay, a.info_warm,
                  ""), flush=True)
        if BEL:
            print("track (v0.4.0 A): the readout reads the belief memory's state ({}); lesson and counters on its ticks (every {} frames); "
                  "the belief's and the readout's layers learn at {} and {} times --lr".format(TRK_IN, BK, BEL_LR, a.track_lr_scale), flush=True)
    elif TRK:
        print("track (v0.3.11): the network's belief readout is kept as it is (no lesson, no pay)", flush=True)

    HEADL = HEAD_CK                                          # (--head) the network's own head, or a new one with its links at zero
    if HEADL is not None or a.head:
        import head as head_
        if HEADL is None:
            HA_ = head_.as_layout(a.head)
            HA_ = {k_: v_ for k_, v_ in HA_.items() if k_ != "version"}
            HA_.update(fast=H, enc=256, n_target=ACTION_DIMS[I_HEAD], n_way=ACTION_DIMS[W_HEAD],
                       aux=(dict(place=3, appear=2, fight=4, items=2, **{h_: AUX_NN[h_] for h_ in AUX_NEW})))
            HEADL = head_.layout(**HA_)
        assert HEADL["fast"] == H and HEADL["enc"] == 256, "the head's layout does not fit the network: {}".format(HEADL)
        assert HEADL["n_target"] == ACTION_DIMS[I_HEAD] and (W_HEAD < 0 or HEADL["n_way"] == ACTION_DIMS[W_HEAD]), \
            "the head's target and way ({}, {}) do not fit the outputs {}".format(HEADL["n_target"], HEADL["n_way"], ACTION_DIMS)
        assert a.steps % HEADL["every"] == 0, "--steps {} is not a whole number of the head's ticks ({})".format(a.steps, HEADL["every"])
        assert not SLOW, "the head and the slow memory together: not built"
        print(head_.describe(HEADL) + ("" if HEAD_CK is not None else " (new: its links at zero)"), flush=True)
    HEAD_SAVE = {"head": HEADL} if HEADL else {}             # (a checkpoint without the part is as it was)
    H2L = H2_CK                                              # (--head2, v0.4.3) the network's own strategy head, or a new one at zero
    if H2L is None and a.head2:
        import head2 as head2_
        assert BEL and TRK, "--head2: with the brain (--belief) and its readout (--track)"
        H2L = head2_.layout(brain=int(BEL_L["hid"]), trk=int(TRK_L["d"]), trz=int(TRZ_L["d"]) if TRZ else 0, ahead=int(AH_L["d"]) if AH else 0,
                            ctrl=a.head2_ctrl, hands=H, enc=256, size=a.head2_size, inp=a.head2_inp, plan=a.head2_plan,
                            n_target=ACTION_DIMS[I_HEAD], every=BK, gamma=a.head2_gamma, on={p_: 0 for p_ in a.head2_off.split(",") if p_},
                            chrono_lo=a.head2_chrono_lo)
    H2 = H2L is not None
    if H2:
        import head2 as head2_
        assert BEL and TRK, "the strategy head reads the brain (--belief) and its readout (--track)"
        w_ = H2L["widths"]
        assert int(H2L["every"]) == BK and a.steps % BK == 0, "the strategy head ticks with the brain ({} frames; --steps a whole number of them)".format(BK)
        assert w_["brain"] == int(BEL_L["hid"]) and w_["trk"] == int(TRK_L["d"]) and w_["hands"] == H and int(H2L["enc"]) == 256, \
            "the strategy head's inputs do not fit the network: {}".format(w_)
        assert w_["trz"] == (int(TRZ_L["d"]) if TRZ else 0) and w_["ahead"] == (int(AH_L["d"]) if AH else 0), \
            "the strategy head reads the readouts {} / {}, the network has {} / {}".format(w_["trz"], w_["ahead"], TRZ_L and TRZ_L["d"], AH_L and AH_L["d"])
        assert int(H2L["n_target"]) == ACTION_DIMS[I_HEAD], "the strategy head's bias ({}) does not fit the intention ({})".format(H2L["n_target"], ACTION_DIMS[I_HEAD])
        assert not HEADL and not SLOW and not False, "the strategy head with --head, --slow-mem or map cells: not built"
        print(head2_.describe(H2L) + ("" if H2_CK is not None else " (new: its plan_in and target at zero)"), flush=True)
    if H2 and a.head2_ctrl_src:                              # (--head2-ctrl-src) the ctrl slot's source, kept in the head's layout
        assert a.head2_ctrl_src in head2_.CTRL_SRCS, "--head2-ctrl-src: one of {}".format(head2_.CTRL_SRCS)
        H2L = dict(H2L, ctrl_src=a.head2_ctrl_src)
    if H2 and head2_.ctrl_src(H2L) != "none":
        assert CTL and head2_.ctrl_src(H2L) in control_.names(CTL_L),             "the strategy head's ctrl slot reads the 'in control' readout {!r}: the network has {}".format(
                head2_.ctrl_src(H2L), control_.names(CTL_L) if CTL else "none (--control 1 --control-src ...)")
        assert int(H2L["widths"]["ctrl"]) == len(control_.OUTS), "the ctrl slot is {} wide; the readouts give {}".format(H2L["widths"]["ctrl"], len(control_.OUTS))
    if H2:
        print("head2: its ctrl slot reads {}".format("zeros" if head2_.ctrl_src(H2L) == "none" else
                                                   "the 'in control' readout {!r} (chances - 0.5, detached)".format(head2_.ctrl_src(H2L))), flush=True)
    H2_SAVE = {"head2": H2L} if H2 else {}                   # (a checkpoint without the part is as it was)
    H2_PG_ = [a.head2_pg, a.head2_plan_grad, 1.0]            # (--head2) its lesson's weight, the plan's gradient into it, live H2_PG's factor
    H2_L2_ = [a.head2_l2]                                    # (--head2-l2, 1.3b) the L2 on the head's own part; live H2_L2
    # (--legs-feat, --legs-guide; one movement network, steps 3 and 4: sim/legs_unify.py) the network's own parts, or new
    # ones at zero; a flag adds its part to a network that has none, a resume keeps what the network has
    import legs_unify as LU_
    UNI = LU_.as_layout(UNI_CK)
    import movement_env as M_
    UNI = LU_.layout(ACTION_DIMS, E_.TURN, M_.TURN_BINS, (UNI or {}).get("feat", 0) or a.legs_feat,
                     (UNI or {}).get("guide", 0) or a.legs_guide, gate=(UNI or {}).get("gate", 0) or a.legs_gate,
                     residual=(UNI or {}).get("residual", 0) or a.legs_residual, mem=H)
    UNI["M"][3] = LU_.mid30_turn_map(np.asarray(LU_.layout(list(ACTION_DIMS[:3]) + [23, 15] + list(ACTION_DIMS[5:]), E_.TURN_23,
                                                            M_.TURN_BINS, 0, 1)["M"][3], np.float32)).tolist()
    if UNI_CK is not None and np.asarray(UNI_CK["M"][3]).shape == (61, 9):
        assert np.array_equal(np.asarray(UNI_CK["M"][3], np.float32), np.asarray(UNI["M"][3], np.float32)), "the checkpoint's turn map is not 3.0a's"
    assert tuple(UNI["outs"]) == tuple(L_TAKES), (UNI["outs"], L_TAKES)
    print(LU_.describe(UNI) + ("" if UNI_CK is not None else " (new: at zero)"), flush=True)
    UNI_FEAT, UNI_GUIDE = bool(UNI and UNI["feat"]), bool(UNI and UNI["guide"])
    UNI_GATE, UNI_RES = bool(UNI and UNI.get("gate")), bool(UNI and UNI.get("residual"))      # (v0.3.4 A, B)
    UNI_ON = (not False) and (UNI_FEAT or UNI_GUIDE or UNI_GATE or UNI_RES)
    #                                                          set off for his seats and the league's snapshots (an anchor, the control, keeps
    #                                                          its own); the simulators are not told (NO_SWITCH there would take the control's
    #                                                          legs too); the checkpoint's env_vars carry NO_SWITCH=1 for the checks and plugins
    assert not True or False or (a.legs_learn > 0 and (UNI_FEAT or UNI_GATE)), \
        "--no-switch: with --legs-learn and --legs-feat or --legs-gate (the branch learns only through them then)"
    UNI_SAVE = {"legs_unify": UNI} if UNI_ON else {}
    UNI_PFX = ("legs_door.", "legs_guide", "legs_gate.", "legs_motor.", "legs_res_a.", "legs_res.")                  # (their names: in the main optimiser group, clipped on their own)
    UGM = None                                               # (--legs-guide) the mapping matrices on the device (made with the network)
    FADE = [0.0]                                             # (--switch-fade) the bias taken off the switch's "legs" choice now
    SW_ON = (int(np.sum(ACTION_DIMS[:L_HEAD])) + 1)
    HD_I0 = sum(ACTION_DIMS[:I_HEAD])                        # (--head) where the intention's and the way's logits begin
    HD_W0 = sum(ACTION_DIMS[:W_HEAD])
    _OFFS0 = np.concatenate([[0], np.cumsum(ACTION_DIMS)]).astype(int)
    MID_IDX = []
    if getattr(E_, "MOUSE_DENSE", False) and hasattr(E_, "TURN_23") and hasattr(E_, "PITCH_15"):
        _t23s = set(float(x_) for x_ in E_.TURN_23)
        _p15s = set(float(x_) for x_ in E_.PITCH_15)
        MID_IDX = ([int(_OFFS0[3]) + j_ for j_, v_ in enumerate(E_.TURN) if float(v_) not in _t23s] +
                   [int(_OFFS0[4]) + j_ for j_, v_ in enumerate(E_.PITCH) if float(v_) not in _p15s])
    assert tuple(ACTION_DIMS[3:5]) == (61, 35), "--turn-mid30: the 61/35 steps (MOUSE_DENSE=1)"
    MID_IDX = []
    MID_IDX_T = torch.tensor(MID_IDX, dtype=torch.long, device=dev) if MID_IDX else None
    MID30_CACHE = {}

    def mid30_off(g_, dev_, dt_):
        """(3.0a) legs_unify.mid30_offsets(g) as a tensor (cached by g, device, dtype)"""
        k_ = (round(float(g_), 9), str(dev_), str(dt_))
        if k_ not in MID30_CACHE:
            if len(MID30_CACHE) > 64:
                MID30_CACHE.clear()
            MID30_CACHE[k_] = torch.from_numpy(LU_.mid30_offsets(ACTION_DIMS, float(g_))).to(device=dev_, dtype=dt_)
        return MID30_CACHE[k_]
    assert ACTION_DIMS[8] == 2
    ZM_O = int(_OFFS0[8])                                    # (--zoom-mask) where the zoom output's two logits are
    # (2.2e, the simulator's RDRILL: the owner's rail drill, docs/runs/2.2/2.2e/CARD.md) WHO LEARNS FROM A DRILL'S FRAMES: only the hands. The
    # hands are told a frame is a drill by a learned vector of their own (rdr_emb, 256, zeros at the start) added to their fast GRU's input on
    # that frame (none is added on any other frame: off, or no drill frame in a piece, is the network as it was). On a drill's frames: the
    # hands' PPO terms (every output but the target, its way and the weapon key: head_masks' rd), their value and entropy; the item picker's
    # plan into the hands' GRU is a number there (no gradient into the head); every other lesson (the item picker's, the fight network's and
    # the lever's, the brain's forecasts, the hands' own forecasts --aux, the teachers) leaves the drill's frames out. Off: nothing of it runs.
    LOGIT_L2_ = [min(1.0, max(0.0, float(a.logit_l2)))]      # (2.4e, live LOGIT_L2) function-space logit-variance L2 penalty
    NR_L = None
    VIA_L = None
    W24_ON = bool(a.w24 or (W24_CK is not None))             # (2.4a, --w24) weapon reload/switch/range/emerge/pad embedding into fast GRU
    W24_MOTOR = bool(W24_ON and (a.w24_motor or (W24_CK or {}).get("motor")))   # (2.4e, --w24-motor) motor-only MLP on Heads 0..9
    W24_N = int((W24_CK or {}).get("n", getattr(E_, "N_W24", 20)))
    W24_GV = [float((W24_CK or {}).get("g", 0.0))]
    if not a.w24 and W24_CK is None:
        W24_GV[0] = 0.0
    # (2.3a, the simulator's RACE: docs/runs/2.3/2.3a/CARD.md) WHO LEARNS FROM A RACE'S FRAMES: only the hands, as the drill's (the same channel,
    # code 3 a racing seat). On a race's frames: the hands' PPO terms (every output but the target and its way: head_masks' rc; the weapon key,
    # fire, the view and the jump learn there), their value and entropy; the item picker's plan into the hands' GRU a number there; every other
    # lesson (the item picker's, the fight network's and the lever's, the brain's forecasts, the hands' own forecasts --aux, the teachers)
    # leaves the race's frames out (b_rdx: any seat of a match in a drill or a race). The hands are told nothing of a race (no vector). Off:
    # nothing of it runs.
    # (2.3b, the simulator's RACE_B: docs/runs/2.3/2.3b/CARD.md changes 8 and 9) WHO LEARNS FROM A RACE'S FRAMES in 2.3b: the hands' keys, jump and
    # view (every output but the target, its way, the weapon key and fire) on every course; FIRE ON A ROCKET COURSE ONLY (the simulators' code 4);
    # THE WEAPON KEY NEVER. A VALUE OUTPUT OF ITS OWN for the race's frames (vr: zeros at the start, made without a draw, its own Adam at the hands'
    # rate, its state in policy.pt "vr_opt"): on a race's frames the hands' value is vr's, on every other frame v's as before (v never learns from a
    # race's frame, vr never from a game's; the long values v2 neither learn nor add to the advantage on a race's frame), and the advantages are
    # scaled (mean and spread) separately over the race's frames and the other frames of each piece. The reference times (sim/race_ref.py) are
    # made from the races' log at each rollout's start (RACE_REF). Off (RACE_B unset): 2.3a's code, as it was.
    MOVE25_ON = bool(int(getattr(a, "move25", 0)))

    def head_logits(lg, ta, wa):
        """(--head) his logits with the head's target and way added to the intention's and the way's"""
        parts = [lg[..., :HD_I0], lg[..., HD_I0:HD_I0 + ta.shape[-1]] + ta]
        if HD_W0 >= 0:
            parts += [lg[..., HD_I0 + ta.shape[-1]:HD_W0], lg[..., HD_W0:HD_W0 + wa.shape[-1]] + wa, lg[..., HD_W0 + wa.shape[-1]:]]
        else:
            parts += [lg[..., HD_I0 + ta.shape[-1]:]]
        return torch.cat(parts, -1)

    class Policy(nn.Module):
        def __init__(self, legs_in=None, uni=None, ugm=None):
            super().__init__()
            _legs_in = True if legs_in is None else bool(legs_in)
            _uni = UNI if uni is None else uni
            self._uni = _uni
            self._ugm = ugm
            self._uni_feat = bool(_uni and _uni.get("feat"))
            self._uni_guide = bool(_uni and _uni.get("guide"))
            self._uni_gate = bool(_uni and _uni.get("gate"))
            self._uni_res = bool(_uni and _uni.get("residual"))
            self._uni_on = bool(self._uni_feat or self._uni_guide or self._uni_gate or self._uni_res)
            self.attn = attn_.make_module(ATT, 256) if ATT is not None else None
            self.door_open = True                                # (a league opponent whose door is shut skips the attention part)
            self.v2 = nn.Linear(H, 2)
            nn.init.zeros_(self.v2.weight)
            nn.init.zeros_(self.v2.bias)
            class PrefixLinear(nn.Linear):                       # (1.8, a cleaned list) the layer reads the first in_features of what it is given
                def forward(self, x_):
                    return nn.functional.linear(x_[..., :self.in_features], self.weight, self.bias)
            n_ord_ = 0 if INPUTS_CK else int(getattr(E_, "N_ORD", 0)) + int((getattr(E_, "N_YT", 0) + getattr(E_, "N_SP", 0) + getattr(E_, "N_SPT", 0)))   # (1.7) the order's inputs (1.7b: and the timers): their columns made at zero after the rest's start,
            e0_ = PrefixLinear(int(INPUTS_CK["n_hands"]), 256) if INPUTS_CK else nn.Linear((OBS_DIM) - n_ord_, 256)   # so the random stream after is the one
            if n_ord_:                                           # without them (a fixed seed's check against 1.6a's code)
                e0_.weight = nn.Parameter(torch.cat([e0_.weight.data, e0_.weight.data.new_zeros(256, n_ord_)], 1))
                e0_.in_features += n_ord_
            self.enc = nn.Sequential(e0_, nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
            self.gru = nn.GRUCell(256, H)
            self.pi = nn.Linear(H, sum(ACTION_DIMS))
            if _legs_in:                                         # (LEGS_IN) his legs' branch: its own inputs, no memory
                self.legs = nn.Sequential(nn.Linear(LEGS_D, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 17))
            self.v = nn.Linear(H, 1)
            self.slow = slowmem_.make_module(SLOW) if SLOW else None     # (--slow-mem) sim/slowmem.py: inp, gru, door (zeros)
            self.aux = nn.Module()                           # where he next appears (2), the fight's end (3 classes) and its damage
            self.aux.place, self.aux.appear = nn.Linear(H, 3), nn.Linear(H, 2)     # (1), the seconds to the mega and the red armor
            self.aux.fight, self.aux.items = nn.Linear(H, 4), nn.Linear(H, 2)      # (2). (Not a ModuleDict: "items" is a name of its own there.)
            for l_ in self.aux.children():                   # They start at nothing: until they have learnt something the lesson
                nn.init.zeros_(l_.weight)                    # does not move his memory
                nn.init.zeros_(l_.bias)
            for h_ in AUX_NEW:                               # (2026-10-12) what the enemy goes for (the intentions), his stack's band
                l_ = nn.Linear(H, AUX_NN[h_])                # and weapon (4 + 9), who takes the mega and the red armor next (3 + 3):
                nn.init.zeros_(l_.weight)                    # only the ones named in --aux-heads or in the network he resumes from
                nn.init.zeros_(l_.bias)
                setattr(self.aux, h_, l_)
            if TRK:                                              # (--track, v0.3.11) the belief readout from his memory (sim/track.py):
                self.track = track_.make_module(TRK_IN, TRK_L)   # its last layer at zero, made without a draw of the random stream
            if BEL:                                              # (--belief, v0.4.0 A) the belief memory: its own random stream
                self.belief = belief_.make_module(BEL_L)
            if TRZ:                                              # (--track-z) the readout's second part: its own random stream,
                self.trackz = trz_.make_module(int(TRZ_L["inp"]), TRZ_L)    # its last layer at zero
            if AH:                                               # (--ahead, v0.4.1) the readout of what comes next: its own stream, last layer at zero
                self.ahead = ahead_.make_module(int(AH_L["inp"]), AH_L)
            if PASS:                                             # (1.7) the brain's pass readout: its own stream, its last layer at zero
                self.passr = passodds_.make_module(PASS_L)
            if CTL:                                              # (--control, v0.4.3) the readout "in control": its own stream, last layer at zero
                self.control = control_.make_module(CTL_L)
            if FOD:                                              # (--fight-odds, 1.7b) the fight odds: its own stream, last layer at zero
                self.fight = fightodds_.make_module(FOD_L)
            if SPR:                                              # (--space-read, 2.0b) the readout "space": its own stream, last layer at zero
                self.space = spaceread_.make_module(SPR_L)
            if ORDER:                                            # (--ordered-heads) a table a link: a row for each choice before, at zero
                self.order = nn.Module()
                for p_, c_ in ORDER:
                    t_ = nn.Embedding(ACTION_DIMS[p_], ACTION_DIMS[c_])
                    nn.init.zeros_(t_.weight)
                    setattr(self.order, "t{}".format(c_), t_)
            if HEADL:                                            # (--head) sim/head.py; plan_in, target, way, win, aux at zero
                self.head = head_.make_module(HEADL)
                self.head_open = True                            # (a league opponent whose head is shut skips it)
            if self._uni_feat:                                   # (--legs-feat) the legs' features into his fast GRU, at zero
                with torch.random.fork_rng(devices=[]):          # (made without a draw: the random stream after it is the one without)
                    self.legs_door = nn.Linear(_uni["hid"], _uni["enc"])
                nn.init.zeros_(self.legs_door.weight)
                nn.init.zeros_(self.legs_door.bias)
            if self._uni_guide:                                  # (--legs-guide) a weight per guided output, at zero
                self.legs_guide = nn.Parameter(torch.zeros(len(_uni["outs"])))
            with torch.random.fork_rng(devices=[]):              # (v0.3.4 A, B: made without a draw)
                if self._uni_gate:                               # (--legs-gate) g(h) per guided output, the motor layer
                    self.legs_gate = nn.Linear(H, len(_uni["outs"]))
                    self.legs_motor = nn.Linear(_uni["hid"], _uni["motor"])
                if self._uni_res:                                # (--legs-residual) a(h) per choice of the legs, W h on their 17
                    self.legs_res_a = nn.Linear(H, len(_uni["bdims"]))
                    self.legs_res = nn.Linear(H, int(sum(_uni["bdims"])))
            for n_ in ("legs_gate", "legs_motor", "legs_res_a", "legs_res"):
                if getattr(self, n_, None) is not None:
                    nn.init.zeros_(getattr(self, n_).weight)
                    nn.init.zeros_(getattr(self, n_).bias)
            self.fade = None                                     # (--switch-fade) the learner's: set after it is made
            self.rfg = 0.0                                       # (--rule-fade, v0.4.2a) the gate: a plain number, not a weight (the
            self.rf_m = None                                     # checkpoint's "rule_fade" carries it); the mask made for it
            self.h2_open = H2                                    # (--head2) a league network whose head is shut (or none) skips it
            if H2:                                               # (--head2, v0.4.3) sim/head2.py: plan_in and target at zero, the gate a buffer
                self.head2 = head2_.make_module(H2L)
            self.rdr_emb = nn.Parameter(torch.zeros(256))
            if False or MOVE25_ON:                              # (2.3b/2.5a) the race/course value output: zeros, made without a draw
                with torch.random.fork_rng(devices=[]):
                    self.vr = nn.Linear(H, 1)
                nn.init.zeros_(self.vr.weight)
                nn.init.zeros_(self.vr.bias)
            self.legs_yaw_g = 1.0
            self.legs_yaw_gate = 0.0
            self.legs_look_fade = 0.0
            self.legs_smooth_m = 0.0
            self.turn_mid_g = 1.0
            self.legs_g = 1.0                                    # (3.1a, --meld-body: LEGS_G) the movement network's add on his logits times this
            self.door_g = 1.0                                    # (3.1a, --meld-body: DOOR_G) legs_door's add into his fast GRU times this
            self._use_mid_g = False
            self._mid_mask = None
            self.mid_bias_level = 0.0
            self.unmap_fade = 0.0
            self.legs_pos_yaw = 0.0
            self.legs_soft_floor = 0.0
            _pi_ml, _mot_ml = LU_.dense_mid_lifts(ACTION_DIMS)
            self.register_buffer("_pi_mid_lift", torch.from_numpy(_pi_ml), persistent=False)
            self.register_buffer("_mot_mid_lift", torch.from_numpy(_mot_ml), persistent=False)
            self.w24_g = 0.0
            self.w24_emb = None
            self.w24_mot = None
            if W24_ON and W24_MOTOR:                             # (2.4e, --w24-motor) motor-only MLP on Heads 0..9, zero output
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(2405)
                    self.w24_mot = nn.Sequential(nn.Linear(W24_N, 128), nn.Tanh(), nn.Linear(128, HD_I0, bias=False))
                nn.init.zeros_(self.w24_mot[2].weight)
            elif W24_ON:                                         # (2.4a, --w24) weapon reload/switch/range/LG-margin into fast GRU: zero-init, own stream
                with torch.random.fork_rng(devices=[]):
                    self.w24_emb = nn.Linear(W24_N, 256, bias=False)
                nn.init.zeros_(self.w24_emb.weight)

        def hx(self, x):
            """(--rule-fade) the inputs as the hands read them: the rule-made columns times (1 - rfg); x itself at 0"""
            g_ = float(self.rfg)
            g2_ = float(getattr(self, "rfg2", 0.0)) if SF else 0.0     # (1.8) the second group's gate
            g3_ = float(getattr(self, "rfg3", 0.0)) if CF else 0.0     # (2.4a) the clean-slate legacy group's gate
            if not RF or not (g_ > 0 or g2_ > 0 or g3_ > 0):
                return x
            if self.rf_m is None or self.rf_m[0] != (g_, g2_, g3_) or self.rf_m[1].device != x.device:
                m_ = torch.ones(x.shape[-1], dtype=torch.float32)
                m_[torch.as_tensor(RF_L["cols"], dtype=torch.long)] = float(np.float32(1.0 - g_))
                if g2_ > 0:
                    m_[torch.as_tensor(SF_COLS, dtype=torch.long)] = float(np.float32(1.0 - g2_))
                if g3_ > 0:
                    m_[torch.as_tensor(CLEAN_COLS, dtype=torch.long)] = float(np.float32(1.0 - g3_))
                self.rf_m = ((g_, g2_, g3_), m_.to(x.device))
            return x * self.rf_m[1].to(x.dtype)

        def legs_comb(self, lgl, z):
            """(--legs-residual) the legs' logits his legs draw from: (1 - a(z)) x the branch's + W z; the branch's alone without"""
            return LU_.t_residual(self.legs_res_a, self.legs_res, lgl, z) if self._uni_res else lgl

        def out_(self, lg, z, gfn):
            """his logits: the parts that read his memory (--legs-guide, --legs-gate) and the switch's fade added"""
            mbl_ = float(getattr(self, "mid_bias_level", 0.0))
            if mbl_ != 0.0:
                lg = lg + mbl_ * self._pi_mid_lift.to(lg.dtype)
            if gfn is not None:
                lg = lg + gfn(z)
            if self.fade is not None:
                lg = lg - self.fade
            if getattr(self, "_use_mid_g", False) and MID_IDX_T is not None:
                tmg_ = float(getattr(self, "turn_mid_g", 1.0))
                if tmg_ < 1.0:
                    off_ = float(np.log(max(tmg_, 1e-13)))
                    if self._mid_mask is None or self._mid_mask.device != lg.device or self._mid_mask.dtype != lg.dtype:
                        m_ = torch.zeros(lg.shape[-1], dtype=lg.dtype, device=lg.device)
                        m_[MID_IDX_T.to(lg.device)] = 1.0
                        self._mid_mask = m_
                    else:
                        m_ = self._mid_mask
                    lg = lg + m_ * off_
            if True and getattr(self, "_use_mid_g", False):     # (3.0a) the group rule, after every add (test_suite.Policy, netpass: the same)
                lg = lg + mid30_off(getattr(self, "turn_mid_g", 0.0), lg.device, lg.dtype)
            zc_ = torch.tensor([0.0, -1e4], device=lg.device, dtype=lg.dtype).expand(lg.shape[:-1] + (2,))
            lg = torch.cat([lg[..., :ZM_O], zc_, lg[..., ZM_O + 2:]], -1)
            return lg

        def legs_x(self, xl):
            """(2.4a/2.4b, LEGS_LOOK_FADE & LEGS_YAW) scale c2 look inputs (xl[..., 61:63]) by (1 - legs_look_fade) * legs_yaw_g"""
            ly_ = float(getattr(self, "legs_yaw_g", 1.0))
            llf_ = float(getattr(self, "legs_look_fade", 0.0))
            look_s_ = (1.0 - llf_) * ly_
            if xl is not None and xl.shape[-1] >= 63 and look_s_ < 1.0:
                xl = xl.clone()
                xl[..., 61:63] = xl[..., 61:63] * look_s_
            return xl

        def uni_parts(self, xl):
            """(--legs-feat, --legs-guide) for the branch's inputs xl [..., its inputs]: (what legs_door adds to his fast
            GRU's input or None, what the guide adds to his logits or None); the branch's numbers detached"""
            if not self._uni_on or xl is None or getattr(self, "legs", None) is None:
                return None, None
            lgg_ = float(getattr(self, "legs_g", 1.0))           # (3.1a, LEGS_G) the add on his logits (guide, gate, motor) times this
            dgg_ = float(getattr(self, "door_g", 1.0))           # (3.1a, DOOR_G) legs_door's add into his fast GRU times this
            if lgg_ >= 1.0 and dgg_ >= 1.0:                      # (both 1: uni_parts as it was, to the bit)
                return self.uni_parts_full(xl)
            if lgg_ <= 0.0 and dgg_ <= 0.0:                      # (both 0: the main network alone)
                return None, None
            d1_, g1_ = self.uni_parts_full(xl)
            if d1_ is not None:
                d1_ = None if dgg_ <= 0.0 else (d1_ if dgg_ >= 1.0 else d1_ * dgg_)
            if g1_ is not None and lgg_ < 1.0:
                g0_ = g1_
                g1_ = None if lgg_ <= 0.0 else (lambda z_: (lambda a_: a_ * lgg_ if a_ is not None else None)(g0_(z_)))
            return d1_, g1_

        def uni_parts_full(self, xl):
            """(the movement network's parts at LEGS_G 1: uni_parts as it was)"""
            ugm_ = self._ugm if self._ugm is not None else UGM
            uni_ = self._uni
            ly_ = float(getattr(self, "legs_yaw_g", 1.0))
            h2, lgl = LU_.t_branch(self.legs, self.legs_x(xl), grad=True)  # (--no-switch: under the gradient, the branch learns through them)
            ok = LU_.t_way(xl)
            dadd = self.legs_door(h2) * ok[..., None] if self._uni_feat else None
            if not (self._uni_guide or self._uni_gate) or ugm_ is None:
                return dadd, None

            def gfn(z):                                          # (what the guide and the gate add to his logits, from his memory z)
                lsm_ = float(getattr(self, "legs_smooth_m", 0.0))
                uf_ = float(getattr(self, "unmap_fade", 0.0))
                py_ = float(getattr(self, "legs_pos_yaw", 0.0))
                sf_ = float(getattr(self, "legs_soft_floor", 0.0))
                mbl_ = float(getattr(self, "mid_bias_level", 0.0))
                add = ugm_.add(self.legs_guide, lgl, ok, smooth_s=lsm_, unmap_fade=uf_, pos_yaw=py_, soft_floor=sf_) if self._uni_guide else None
                if self._uni_gate:
                    gv_ = self.legs_gate(z)
                    mv_ = self.legs_motor(h2)
                    if mbl_ != 0.0:
                        mv_ = mv_ + mbl_ * self._mot_mid_lift.to(mv_.dtype)
                    mv_ = mv_ * ok[..., None]
                    yg_ = float(getattr(self, "legs_yaw_gate", 0.0))
                    if yg_ > 0.0:
                        m3_0 = int(sum(ACTION_DIMS[o_] for o_ in uni_["outs"][:3]))
                        m3_1 = m3_0 + int(ACTION_DIMS[uni_["outs"][3]])
                        scale3_ = (1.0 - yg_) + yg_ * gv_[..., 3:4].clamp(0.0, 2.0)
                        mv_ = torch.cat([mv_[..., :m3_0], mv_[..., m3_0:m3_1] * scale3_, mv_[..., m3_1:]], -1)
                    g_ = ugm_.add(gv_, lgl, ok, smooth_s=lsm_, unmap_fade=uf_, pos_yaw=py_, soft_floor=sf_) + ugm_.place(mv_)
                    add = g_ if add is None else add + g_
                if add is not None and ly_ < 1.0:
                    i0_, i1_ = int(ugm_.off[3]), int(ugm_.off[4])
                    add = torch.cat([add[..., :i0_], add[..., i0_:i1_] * ly_, add[..., i1_:]], -1)
                return add
            return dadd, gfn

        def step(self, x, h, f=None, sm=None, hd=None, ev=None, xl=None, bt=None, g2=None, rd=None, w24=None):
            dadd, gadd = self.uni_parts(xl)                      # (--legs-feat, --legs-guide; xl: the branch's inputs of this frame)
            x = self.hx(x)                                       # (--rule-fade) the hands' inputs (the brain is given its own, unfaded)
            e = self.enc(x)
            if self.attn is not None and (f is not None or self.door_open):
                e = e + ((self.attn(x, hm=h, bt=bt) if ATT_MEM else self.attn(x, bt=bt)) if f is None else f)   # what the door lets through, added to
                #                                                  the old encoder's (--attn-mem-query: h is his memory of the frame before)
            if hd is not None:                                   # (--head) his fast GRU reads the plan; the head ticks on its frames
                h = self.gru(e + self.head.plan_in(hd.plan) if dadd is None else e + self.head.plan_in(hd.plan) + dadd, h)
                _, ta_, wa_ = head_.live(self.head, hd, e, h, ev)
                self.zl = h
                lg_ = head_logits(self.pi(h), ta_, wa_)
                return self.out_(lg_, h, gadd), self.v(h).squeeze(-1), h
            ein_ = e if dadd is None else e + dadd               # (--legs-feat: only his fast GRU reads the legs' features)
            if g2 is not None:                                   # (--head2) the strategy head's plan into his fast GRU's input
                ein_ = ein_ + g2[0]
            if rd is not None and getattr(self, "rdr_emb", None) is not None:   # (2.2e, RDRILL) a drill's frame, told (rd [n] 0/1; None: none)
                ein_ = ein_ + self.rdr_emb.to(ein_.dtype) * rd.to(ein_.dtype)[:, None]
            if w24 is not None and getattr(self, "w24_emb", None) is not None and float(getattr(self, "w24_g", 0.0)) > 0.0:   # (2.4a, --w24)
                ein_ = ein_ + float(self.w24_g) * self.w24_emb(w24.to(ein_.dtype))
            h = self.gru(ein_, h)
            if sm is None or self.slow is None:
                self.zl = h                                      # (what the outputs read: his memory, or with the slow one)
                lg_ = self.pi(h)
                if g2 is not None:                               # (--head2) ... and its bias on his intention's logits
                    lg_ = head2_.mix_in(lg_, g2, HD_I0)          # (b1.4a: and the mix)
                    if len(g2) > 5 and g2[5] is not None:        # (1.5a) ... and its weapon scores on the weapon key's
                        lg_ = wkey_add(lg_, g2[5])
                    if len(g2) > 6 and g2[6] is not None:        # (1.7) ... and its fire scores on the fire key's
                        lg_ = fkey_add(lg_, g2[6])
                    if len(g2) > 8 and g2[7] is not None:        # (1.7) ... and the pointer's scores on the targets' and the way's (padd x)
                        nt_ = g2[7].shape[-1]
                        lg_ = torch.cat([lg_[..., :HD_I0], lg_[..., HD_I0:HD_I0 + nt_] + g2[7], lg_[..., HD_I0 + nt_:]], -1)
                        if HD_W0 >= 0:
                            lg_ = torch.cat([lg_[..., :HD_W0], lg_[..., HD_W0:HD_W0 + 3] + g2[8], lg_[..., HD_W0 + 3:]], -1)
                if w24 is not None and getattr(self, "w24_mot", None) is not None and float(getattr(self, "w24_g", 0.0)) > 0.0:   # (2.4e, --w24-motor)
                    w_add_ = float(self.w24_g) * self.w24_mot(w24.to(lg_.dtype))
                    lg_ = torch.cat([lg_[..., :HD_I0] + w_add_, lg_[..., HD_I0:]], -1)
                return self.out_(lg_, h, gadd), self.v(h).squeeze(-1), h
            z = slowmem_.live(self.slow, sm, e, h)               # (--slow-mem) z = h + door(s); the slow GRU ticks on its frames
            self.zl = z
            lg_ = self.pi(z)
            if w24 is not None and getattr(self, "w24_mot", None) is not None and float(getattr(self, "w24_g", 0.0)) > 0.0:
                w_add_ = float(self.w24_g) * self.w24_mot(w24.to(lg_.dtype))
                lg_ = torch.cat([lg_[..., :HD_I0] + w_add_, lg_[..., HD_I0:]], -1)
            return self.out_(lg_, z, gadd), self.v(z).squeeze(-1), h

    ORDER = None                                             # (--ordered-heads) [(the output before, the output), ...] in the order drawn
    if a.resume and os.path.exists(os.path.join(out, "policy.pt")):
        ORDER = torch.load(os.path.join(out, "policy.pt"), weights_only=False, map_location="cpu").get("ordered")
    ORDER = [tuple(int(v_) for v_ in p_) for p_ in ORDER] if ORDER else None
    OFFS = np.concatenate([[0], np.cumsum(ACTION_DIMS)]).astype(int)
    assert not (True and ORDER and any(V_HEAD in p_ for p_ in ORDER)), "JUMP_EVERY: the vertical key's stored choice can be 3 (not jump): it cannot be in --ordered-heads"
    if ORDER:
        print("ordered heads: " + " -> ".join(str(c_) for c_ in [ORDER[0][0]] + [c_ for _, c_ in ORDER]) + " (each read with the one drawn before)", flush=True)
    ORDER_SAVE = {"ordered": [list(p_) for p_ in ORDER]} if ORDER else {}

    def ord_lg(net, lg, act):
        """(--ordered-heads) his logits with each ordered output's table row of the choice drawn before it added"""
        add = torch.zeros_like(lg)
        for p_, c_ in ORDER:
            add[..., OFFS[c_]:OFFS[c_ + 1]] = getattr(net.order, "t{}".format(c_))(act[..., p_].long())
        return lg + add

    def draw(net, lg):
        """(--ordered-heads) his choices drawn in order -> (the choices, the distributions they were drawn from)"""
        act = torch.stack([d.sample() for d in dists(lg)], -1)
        for p_, c_ in ORDER:
            l_ = lg[..., OFFS[c_]:OFFS[c_ + 1]] + getattr(net.order, "t{}".format(c_))(act[..., p_])
            act[..., c_] = torch.distributions.Categorical(logits=l_).sample()
        return act, dists(ord_lg(net, lg, act))

    class JumpCat(torch.distributions.Categorical):
        """(JUMP_EVERY) the vertical key's distribution (none, jump, crouch) with two more values to score: 3 = "not jump"
        (none or crouch), his choice on a frame where only its jump bit was read; 4 = nothing of it was read (log 1).
        Sampling and entropy are the plain three. (3.0c, --key-sets) and KS_CODE + a set's bits, as KeyCat."""

        def log_prob(self, value):
            v_ = value.long()
            lp_ = self.logits.gather(-1, v_.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
            lp_ = torch.where(v_ == 3, torch.logsumexp(self.logits[..., [0, 2]], -1), lp_)
            lp_ = torch.where(v_ == 4, torch.zeros_like(lp_), lp_)
            return ks_lp(self.logits, v_, lp_)

    KS_CODE = 64                                             # (3.0c, --key-sets) a stored key choice of KS_CODE + bits: the set of values that

    def ks_lp(lg, v_, lp_):                                  # would have played as his draw did (sim/duel_env.py KEY_SETS)
        """(--key-sets) lg the normalised logits [..., K], v_ the stored values, lp_ their plain log-probabilities: where v_ >= KS_CODE
        the log of the summed probability of the set's values (bit j: value j; every value: 0 exactly, no gradient); elsewhere lp_"""
        K_ = lg.shape[-1]
        code_ = v_ >= KS_CODE
        bits_ = torch.where(code_, v_ - KS_CODE, torch.full_like(v_, (1 << K_) - 1))   # (a plain value: all bits, so nothing is -inf)
        on_ = ((bits_.unsqueeze(-1) >> torch.arange(K_, device=lg.device)) & 1).bool()
        lse_ = torch.logsumexp(lg.masked_fill(~on_, float("-inf")), -1)
        full_ = bits_ == (1 << K_) - 1
        return torch.where(code_, torch.where(full_, torch.zeros_like(lse_), lse_), lp_)

    def ks_has(v_, j_):
        """(--key-sets) is value j_ his stored choice v_: v_ itself, or (a set: KS_CODE + bits) one of the set's"""
        v_, j_ = v_.long(), j_.long()
        return torch.where(v_ >= KS_CODE, (((v_ - KS_CODE).clamp(min=0) >> j_) & 1) == 1, v_ == j_)

    class KeyCat(torch.distributions.Categorical):
        """(3.0c, --key-sets) a key output's distribution: a value KS_CODE + bits scores the set (ks_lp); sampling and entropy the plain"""

        def log_prob(self, value):
            v_ = value.long()
            lp_ = self.logits.gather(-1, v_.clamp(0, self.logits.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
            return ks_lp(self.logits, v_, lp_)

    import threading as threading_nr                         # (2.3c, --near23) the rows' logits the next dists() reads with the intention's: [..., SLOTS];
    NRH_T = threading_nr.local()                             # one holder a thread (--overlap: the next rollout plays in a thread of its own while

    class NrHold:                                            # this update learns)
        def __getitem__(self, i_):
            return getattr(NRH_T, "v", None)

        def __setitem__(self, i_, v_):
            NRH_T.v = v_
    NRH_ = NrHold()

    def cat_of(j_):
        """the distribution class of output j_: the vertical key's under JUMP_EVERY (JumpCat), a key output's under --key-sets (KeyCat)"""
        if True and j_ == V_HEAD:
            return JumpCat
        if True and j_ in KS_HEADS:
            return KeyCat
        return torch.distributions.Categorical

    def dists(logits):
        return [cat_of(j_)(logits=l) for j_, l in enumerate(logits.split(ACTION_DIMS, -1))]
        return [torch.distributions.Categorical(logits=l) for l in logits.split(ACTION_DIMS, -1)]

    def jump_only(act_v, code_):
        """(JUMP_EVERY) the vertical key's stored choice by the frame's code (1: the hand read it, 2: the jump alone, 0: nothing):
        as drawn, its jump bit (1, or 3 = not jump), or 4 (not read)"""
        return torch.where(code_ == 1, act_v, torch.where(code_ == 2, torch.where(act_v == 1, act_v, torch.full_like(act_v, 3)),
                                                          torch.full_like(act_v, 4)))

    def legs_fwd(net, xl):
        """(LEGS_IN) the branch's logits in full float32 (never under the attention part's half precision, no TF32: a rounded
        sum would change a draw now and then)"""
        with torch.autocast(device_type=dev.type, enabled=False):
            return net.legs(net.legs_x(xl).float())

    def legs_lp(lg, raw, dc, lo):
        """(--legs-learn) the branch's log-probability of its own draws raw [..., 4] (-1: it drew nothing) under its logits
        lg [..., 17], counted on the frames his legs moved him (lo) and the branch drew; its three keys only on the frames
        his hand read them (dc), as his own keys. -> (the sum [...], the four distributions, the four masks)"""
        on = lo * (raw[..., 0] >= 0).float()
        ms = [on * dc if k_ else on for k_ in LEGS_KEYS]     # (JUMP_EVERY: its jump between the hand's readings is not counted)
        ds = [torch.distributions.Categorical(logits=l_) for l_ in lg.float().split(LEGS_DIMS, -1)]
        rl = raw.long().clamp(min=0)
        return sum(d_.log_prob(rl[..., j_]) * ms[j_] for j_, d_ in enumerate(ds)), ds, ms

    def load_net(net, sd):
        """a network's weights. Only the layers of --aux may be missing (they stay as they are: fresh in the learner) or
        left over (the lesson is off and they are not in this network)"""
        own_ = net.state_dict()                              # (v0.4.0: a league file's readout of another shape, e.g. v0.3.11's on his
        if any(k_.startswith(BRAIN_PFX) and k_ in own_ and tuple(v_.shape) != tuple(own_[k_].shape) for k_, v_ in sd.items()):
            sd = {k_: v_ for k_, v_ in sd.items() if not k_.startswith(BRAIN_PFX)}   # memory beside one on the belief: left out;
        if getattr(net, "w24_emb", None) is not None and "w24_emb.weight" not in sd:   # (2.4a) an older anchor / checkpoint without w24_emb: zero
            sd = dict(sd, **{"w24_emb.weight": torch.zeros_like(net.w24_emb.weight)})
        if getattr(net, "w24_mot", None) is not None and "w24_mot.0.weight" not in sd:   # (2.4e) an older anchor / checkpoint without w24_mot: seeded hidden, zero out
            msd_ = net.w24_mot.state_dict()
            sd = dict(sd, **{"w24_mot.0.weight": msd_["0.weight"], "w24_mot.0.bias": msd_["0.bias"],
                             "w24_mot.2.weight": torch.zeros_like(msd_["2.weight"])})
        if getattr(net, "w24_emb", None) is None and "w24_emb.weight" in sd:   # (2.4e) 2.4b/2.4d anchor loaded into w24_mot policy
            sd = {k_: v_ for k_, v_ in sd.items() if k_ != "w24_emb.weight"}
        if getattr(net, "w24_mot", None) is None and any(k_.startswith("w24_mot.") for k_ in sd):
            sd = {k_: v_ for k_, v_ in sd.items() if not k_.startswith("w24_mot.")}
        if getattr(net, "vwm", None) is not None and "vwm.weight" not in sd:         # (2.4e) older checkpoint / anchor without vwm: zero
            sd = dict(sd, **{"vwm.weight": torch.zeros_like(net.vwm.weight), "vwm.bias": torch.zeros_like(net.vwm.bias)})
        if getattr(net, "h2vc", None) is not None and "h2vc.weight" not in sd:       # (2.4a) older checkpoint / snap without h2vc: zero
            sd = dict(sd, **{"h2vc.weight": torch.zeros_like(net.h2vc.weight), "h2vc.bias": torch.zeros_like(net.h2vc.bias)})
        if getattr(net, "vr", None) is not None and "vr.weight" not in sd:           # (2.5a) older checkpoint / anchor without vr: zero
            sd = dict(sd, **{"vr.weight": torch.zeros_like(net.vr.weight), "vr.bias": torch.zeros_like(net.vr.bias)})
        bad = net.load_state_dict(sd, strict=False)          # the learner's own readout reads every seat)
        odd = [k_ for k_ in list(bad.missing_keys) + list(bad.unexpected_keys) if not k_.startswith("aux.") and not k_.startswith("head.aux.")
               and not k_.startswith(BRAIN_PFX) and not k_.startswith("attn.btok_")      # (v0.4.1: a file without the brain's token plays it shut)
               and k_ != "rdr_emb" and k_ not in ("vr.weight", "vr.bias") and not k_.startswith(("near.", "via.", "vpi.", "vpw.", "h2vw.", "h2vc.", "w24_emb.", "w24_mot.", "vwm."))]   # (2.2e: a file without the drill's vector: zeros, never added outside a drill; 2.3b: without the race's value: zeros, read on a race's frames only)     # (v0.3.11: the belief readout, as the aux layers; v0.4.0: the belief)
        assert not odd, "the network does not fit: {}".format(odd)

    HEAD_SHUT = ("plan_in.", "target.", "way.", "win.", "aux.")      # (--head) the links of a new head: zeros

    if ORDER:                                                # (--ordered-heads) a network without the tables gets them at zero
        load_net4_ = load_net

        def load_net(net, sd):
            if getattr(net, "order", None) is not None and not any(k_.startswith("order.") for k_ in sd):
                sd = dict(sd)
                sd.update({"order." + k_: torch.zeros_like(v_) for k_, v_ in net.order.state_dict().items()})
            load_net4_(net, sd)

    if ATT_MEM:                                              # (--attn-mem-query) a network without the query's layer gets it at zero
        load_net3_ = load_net

        def load_net(net, sd):
            if getattr(net.attn, "mq", None) is not None and "attn.mq.weight" not in sd:
                sd = dict(sd)
                sd["attn.mq.weight"] = torch.zeros_like(net.attn.mq.weight)
                sd["attn.mq.bias"] = torch.zeros_like(net.attn.mq.bias)
            load_net3_(net, sd)

    if HEADL:                                                # (--head) a network without the part (the control, older league files, the
        load_net2_ = load_net                                # start before conversion) gets one with its links at zero: it answers as it did

        def load_net(net, sd):
            if getattr(net, "head", None) is not None and "head.plan_in.weight" not in sd:
                sd = dict(sd)
                for k_, v_ in net.head.state_dict().items():
                    sd["head." + k_] = torch.zeros_like(v_) if k_.startswith(HEAD_SHUT) else v_
            load_net2_(net, sd)
            if getattr(net, "head", None) is not None:       # its head counts only if a link of it is open
                net.head_open = any(float(p_.abs().sum()) > 0 for n_, p_ in net.head.named_parameters()
                                    if n_.startswith(("plan_in.", "target.", "way.")))

    if H2:                                                   # (--head2) a network without the strategy head (the control, older league files,
        load_net9_ = load_net                                # the start before conversion) gets one shut: plan_in, target and the gate at zero

        def load_net(net, sd):
            if head2_.has_plan(getattr(net, "head2", None)) and "head2.plan.l3.weight" not in sd:   # (2.1d) a file without the slow plan inside
                sd = dict(sd)                                # the head (an anchor, a league file of before): its last layer at zero (even odds),
                for k_, v_ in net.head2.state_dict().items():    # no pull (strength 0): it plays as it did
                    if k_.startswith("plan.") or k_ in ("pull_g", "pull_h"):
                        sd["head2." + k_] = torch.zeros_like(v_) if (k_.startswith("plan.l3.") or k_ in ("pull_g", "pull_h")) else v_
            if head2_.has_slow(getattr(net, "head2", None)) and "head2.slow.0.l3.weight" not in sd:   # (2.1e) a file without the slow halves (an
                sd = dict(sd)                                # anchor, a league file of before): the network's own layers, their last layers at
                for k_, v_ in net.head2.state_dict().items():    # zero (even odds), never pulling (mix 0), the read-back shut (back 0, its
                    if k_.startswith("slow.") or k_ in ("slow_mix", "slow_back", "slow_pick"):   # columns at zero): it plays as it did
                        sd["head2." + k_] = (torch.zeros_like(v_) if (".l3." in k_ or k_ in ("slow_mix", "slow_back")) else
                                             (torch.ones_like(v_) if k_ == "slow_pick" else v_))
                wi_ = sd.get("head2.inp.weight")
                if wi_ is not None and wi_.shape[1] < net.head2.inp.weight.shape[1]:
                    o_ = head2_._offs(H2L)["slowback"]
                    assert wi_.shape[1] == o_[0] and net.head2.inp.weight.shape[1] == o_[1], "a league file's head input of {} columns".format(wi_.shape[1])
                    sd["head2.inp.weight"] = torch.cat([wi_, torch.zeros(wi_.shape[0], o_[1] - o_[0], dtype=wi_.dtype)], 1)
            if head2_.has_out(getattr(net, "head2", None)) and "head2.out.l3.weight" not in sd:   # (2.1f) a file without the outlook (an anchor, a
                sd = dict(sd)                                # league file of before, the control): the network's own layers, the last at zero, no
                for k_, v_ in net.head2.state_dict().items():    # term (out_g 0), the first kind: it plays as it did
                    if k_.startswith("out.") or k_ in ("out_g", "out_pick"):
                        sd["head2." + k_] = torch.zeros_like(v_) if (k_.startswith(("out.l3.", "out.l3f.")) or k_ in ("out_g", "out_pick")) else v_
            if getattr(getattr(net, "head2", None), "trk", None) is not None and "head2.trk.l3.weight" not in sd:   # (2.2a) a file without 2.2a's
                sd = dict(sd)                                # parts: the network's own layers, the last ones at zero, out_src 0 (the built outlook):
                for k_, v_ in net.head2.state_dict().items():    # it plays as it did
                    if k_.startswith(("trk.", "dsc.", "vw.")) or k_ == "out_src":
                        last_ = k_.startswith("trk.l3.") or (k_.startswith("dsc.") and ".l3." in k_) or k_.startswith("vw.l2.") or k_ == "out_src"
                        sd["head2." + k_] = torch.zeros_like(v_) if last_ else v_
            if getattr(getattr(net, "head2", None), "out", None) is not None and getattr(net.head2.out, "nf", 0) and "head2.out.l3f.weight" not in sd:
                sd = dict(sd)                                # (2.2a) a 2.1f file: the facts' last layer at zero (silent)
                for k_ in ("out.l3f.weight", "out.l3f.bias"):
                    sd["head2." + k_] = torch.zeros_like(net.head2.state_dict()[k_])
            if getattr(net, "head2", None) is not None and "head2.gate" not in sd:
                sd = dict(sd)
                for k_, v_ in net.head2.state_dict().items():
                    sd["head2." + k_] = torch.zeros_like(v_) if k_.startswith(("plan_in.", "target.", "gate")) else v_
            if getattr(net, "passr", None) is not None and "passr.l1.weight" not in sd:                # (1.7) a file without the brain's
                sd = dict(sd)                                                                           # pass readout: the network's own
                for k_, v_ in net.passr.state_dict().items():                                           # (the league plays its seats with
                    sd["passr." + k_] = v_                                                              # the learner's odds)
            for has_, key_, pfx_ in ((head2_.has_cmb, "head2.op_v.weight", ("ok_", "op_", "cmb_g", "padd")),   # (1.7) a file without the combat
                                     (head2_.has_fire, "head2.fsc.weight", ("fsc.", "fadd"))):        # order or the fire push (1.6a's end,
                if has_(getattr(net, "head2", None)) and key_ not in sd:                              # the anchors): zeros, share and add 0
                    sd = dict(sd)
                    for k_, v_ in net.head2.state_dict().items():
                        if k_.startswith(pfx_):
                            sd["head2." + k_] = torch.zeros_like(v_)
            if head2_.has_keep(getattr(net, "head2", None)) and "head2.keep.weight" not in sd:   # (1.4c) a file without the keep
                sd = dict(sd)                                # choice (1.4b's end, the anchors): zeros, its share 0 (the lock rule)
                for k_, v_ in net.head2.state_dict().items():
                    if k_.startswith(("keep.", "keep_g")):
                        sd["head2." + k_] = torch.zeros_like(v_)
            if head2_.has_keepq(getattr(net, "head2", None)) and "head2.keepq.weight" not in sd:   # (2.1) a file without the quiet
                sd = dict(sd)                                # layer (the anchors, 2.0e's end): zeros, its share 0 (the lock in quiet:
                for k_, v_ in net.head2.state_dict().items():    # BUILD.md decision 7; 2.1b's crash at update 10, 11-14)
                    if k_.startswith(("keepq.", "keepq_g")):
                        sd["head2." + k_] = torch.zeros_like(v_)
            if head2_.has_ins_layers(getattr(net, "head2", None)) and "head2.ins_iv.weight" not in sd:   # (2.1) a file without the
                sd = dict(sd)                                # instruction's scorer (a league file, an anchor): the network's own layers, its
                for k_, v_ in net.head2.state_dict().items():    # share 0 (a league seat is under no instruction: nothing reads them)
                    if k_.startswith("ins_"):
                        sd["head2." + k_] = torch.zeros_like(v_) if k_ == "ins_g" else v_
            if head2_.has_weapon(getattr(net, "head2", None)) and "head2.wsc.weight" not in sd:   # (1.5a) a file without the weapon
                sd = dict(sd)                                # part (1.4c's end, the anchors): zeros, its add 0 (the hands' choice alone)
                for k_, v_ in net.head2.state_dict().items():
                    if k_.startswith(("winp.", "wsc.", "wadd")):
                        sd["head2." + k_] = torch.zeros_like(v_)
            load_net9_(net, sd)
            if getattr(net, "head2", None) is not None:      # its head counts only if its gate is open and a link of it is not zero
                net.h2_open = bool((float(net.head2.gate) > 0 and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters()
                                                                      if n_.startswith(("plan_in.", "target."))))
                                   or ((float(net.head2.mix) > 0 or float(net.head2.add) > 0)          # (1.3b: or its add)
                                       and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters() if n_.startswith("target.")))
                                   or (head2_.has_weapon(net.head2) and float(net.head2.wadd) > 0               # (1.5a: or its weapon scores)
                                       and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters() if n_.startswith("wsc."))))

    if SLOW:                                                 # (--slow-mem) a network without the part (the control, older league files, the
        load_net0_ = load_net                                # start before conversion) gets one with its door shut: it answers as it did

        def load_net(net, sd):
            if net.slow is not None and "slow.door.weight" not in sd:
                sd = dict(sd)
                for k_, v_ in net.slow.state_dict().items():
                    sd["slow." + k_] = torch.zeros_like(v_) if k_ == "door.weight" else v_
            load_net0_(net, sd)

    load_net1_ = load_net                                # league file) is given the movement network's

    def load_net(net, sd):
        if getattr(net, "legs", None) is not None and "legs.0.weight" not in sd:
            sd = dict(sd)
            sd.update({k_: torch.from_numpy(np.asarray(v_)) for k_, v_ in LEGS_SD.items()})
        load_net1_(net, sd)

    if UNI_ON or False:                                 # (--legs-feat, --legs-guide) a network without the parts (the control, older
        load_net7_ = load_net                                # league files, the start before the flag) gets them at zero: it answers as it did

        def load_net(net, sd):
            add_ = {}
            if getattr(net, "legs_door", None) is not None and "legs_door.weight" not in sd:
                add_.update({"legs_door." + k_: torch.zeros_like(v_) for k_, v_ in net.legs_door.state_dict().items()})
            if getattr(net, "legs_guide", None) is not None and "legs_guide" not in sd:
                add_["legs_guide"] = torch.zeros_like(net.legs_guide)
            add_.update({k_: torch.zeros_like(v_) for k_, v_ in net.state_dict().items()        # (v0.3.4 A, B)
                         if k_.startswith(("legs_gate.", "legs_motor.", "legs_res_a.", "legs_res.")) and k_ not in sd})
            load_net7_(net, dict(sd, **add_) if add_ else sd)

    if UNI_GUIDE or UNI_GATE:                                # (--legs-gate maps the legs' choice as the guide does)
        UGM = LU_.GuideMaps(UNI, dev)



    load_net6_ = load_net                                # of v0.3.1 beside legs with the inputs of a look point, movement_env.N_C2): the
    #                                                      new inputs at zero weight, so it answers as its own legs (tools/legs_look_init.py
    #                                                      also folds the change of the input statistics in; this does not)

    def load_net(net, sd):
        if getattr(net, "legs", None) is not None and "legs.0.weight" in sd and sd["legs.0.weight"].shape[1] < LEGS_D:
            sd = dict(sd)
            w_ = sd["legs.0.weight"]
            sd["legs.0.weight"] = torch.cat([w_, w_.new_zeros(w_.shape[0], LEGS_D - w_.shape[1])], 1)
        load_net6_(net, sd)

    load_net22b_ = load_net

    def load_net(net, sd):                                   # (2.2b) a league file with the rater of options inside its head (2.2a's) into a
        h2n_ = getattr(net, "head2", None)                   # network without it (tools/fight22_init.py layout): those parts left out (they
        if h2n_ is not None and getattr(h2n_, "out", None) is None and any(str(k_).startswith("head2.out.") for k_ in sd):   # never played)
            sd = {k_: v_ for k_, v_ in sd.items() if not (str(k_).startswith(("head2.out.", "head2.dsc.", "head2.vw."))
                                                         or k_ in ("head2.out_g", "head2.out_pick", "head2.out_src"))}
        load_net22b_(net, sd)

    pol = Policy().to(dev)
    with torch.no_grad():
        for k_, v_ in LEGS_SD.items():
            pol.state_dict()[k_].copy_(torch.from_numpy(np.asarray(v_)))
    pol.legs.requires_grad_(True)                  # stage (a): frozen; (b, --legs-learn): its own optimiser group
    # cuDNN's GRU takes TF32 (10-bit products) when allowed, and torch allows it for cuDNN by default: 0.7% off the
    # frame-by-frame step in his memory, 0.5% in the gradients (2026-10-15). Off, it is the old step's to float32
    # rounding. The trainer has no other cuDNN work (the GRUCell and the linear layers are plain matrix products).
    torch.backends.cudnn.allow_tf32 = False
    import warnings
    warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")   # (GRUCell's own four)
    print("fast GRU (B-237): the learning step's memory by the library's GRU over whole sequences{}".format(
        ""), flush=True)
    with torch.no_grad():                                   # start out mostly keeping the current weapon
        pol.pi.bias[sum(ACTION_DIMS[:6])] += 3.0
    _fused_kw = {}
    opt = torch.optim.Adam([p_ for n_, p_ in pol.named_parameters() if not n_.startswith("legs.") and not (HEADL and n_.startswith("head."))
                            and not (UNI_ON and n_.startswith(UNI_PFX)) and not n_.startswith(BRAIN_PFX) and not n_.startswith("attn.btok_")
                            and not (H2 and n_.startswith("head2.")) and n_ != "rdr_emb" and not n_.startswith("vr.")
                            and not n_.startswith(("near.", "via.", "vpi.", "vpw.", "h2vw.", "h2vc.", "w24_emb.", "w24_mot.", "vwm."))],
                           lr=a.lr, eps=1e-5, **_fused_kw)   # (LEGS_IN: not the branch; --head: not the head)
    VR_OPT = torch.optim.Adam(list(pol.vr.parameters()), lr=a.lr, eps=1e-5, **_fused_kw) if (False or MOVE25_ON) else None   # (2.3b/2.5a) the race/course value: its own Adam
    NR_OPT = None   # (2.3c) the nearby rows' scorer: its own Adam
    VIA_OPT = None     # (2.4b) via24 scorer: its own Adam
    VP_OPT = (None)                            # (2.3c) the value parts: their own Adam at the hands' rate
    W24_OPT = torch.optim.Adam(list((pol.w24_mot if W24_MOTOR else pol.w24_emb).parameters()), lr=a.lr, eps=1e-5, **_fused_kw) if (W24_ON and not False) else None   # (2.4a/2.4e) weapon timing: own Adam at hands' rate
    RDR_OPT = torch.optim.Adam([pol.rdr_emb], lr=a.lr, eps=1e-5, **_fused_kw)   # (2.2e, RDRILL) the drill's vector: its own Adam at the
    #                                                          hands' rate (the main optimizer's groups and their saved state untouched; its state in policy.pt "rdr_opt")
    if HEADL:                                                # (--head) the head in a group of its own at --head-lr-scale of the rate
        opt.add_param_group({"params": list(pol.head.parameters()), "lr": a.lr * a.head_lr_scale, "lr_scale": a.head_lr_scale})
    if UNI_ON:                                               # (--legs-door-lr-scale) legs_door and the guide's weights in a group of their own
        opt.add_param_group({"params": [p_ for n_, p_ in pol.named_parameters() if n_.startswith(UNI_PFX)],
                             "lr": a.lr * a.legs_door_lr_scale, "lr_scale": a.legs_door_lr_scale})
    if True and dev.type == "cuda":                    # (--legs-learn) the branch's sums in full float32 (torch's default; said, so
        torch.backends.cuda.matmul.allow_tf32 = False        # nothing elsewhere turns it on: its draws are the simulator's from these logits)
    opt.add_param_group({"params": list(pol.legs.parameters()), "lr": a.lr * a.legs_learn, "lr_scale": a.legs_learn})   # keeps its share
    LEGS_GROUP = len(opt.param_groups) - 1                   # (the record's legs_learn rate: the branch's group, whatever comes after it)
    GROUP_NAMES = []                                         # (1.7) the groups added after these, by name in their order: saved with opt.pt, so a
    #                                                          resume adds them back in that order (a save without names: by their sizes, below)

    def group_lr(name):
        """(1.7) the rate of a group added by name (GROUP_NAMES, after LEGS_GROUP)"""
        return opt.param_groups[LEGS_GROUP + 1 + GROUP_NAMES.index(name)]["lr"]
    TRK_GROUP = [False]

    def trk_group():
        """(--track) the belief readout in a group of its own, the last: an optimizer saved without it loads into the groups
        before it, and one saved with it loads whole"""
        if TRK and not TRK_GROUP[0]:
            opt.add_param_group({"params": list(pol.track.parameters()), "lr": a.lr * a.track_lr_scale, "lr_scale": a.track_lr_scale})
            GROUP_NAMES.append("trk")
            if BEL:                                          # (--belief, v0.4.0 A) the belief's own group, after the readout's
                opt.add_param_group({"params": list(pol.belief.parameters()), "lr": a.lr * BEL_LR, "lr_scale": BEL_LR})
                GROUP_NAMES.append("bel")
            TRK_GROUP[0] = True

    TRZ_GROUP = [False]

    def trz_group():
        """(--track-z) the readout's second part in a group of its own, after the belief's: an optimizer saved without it
        (v0.4.0's) loads into the groups before it"""
        if TRZ and not TRZ_GROUP[0]:
            opt.add_param_group({"params": list(pol.trackz.parameters()), "lr": a.lr * TRZ_LR, "lr_scale": TRZ_LR})
            GROUP_NAMES.append("trz")
            TRZ_GROUP[0] = True
    V41_GROUP = [False]
    N_V41 = int(BTOK) + int(AH)

    def v41_group():
        """(v0.4.1) the brain token's first layer and mark, then the readout ahead, in groups of their own after the others: an
        optimizer saved without them (v0.4.0's) loads into the groups before them"""
        if N_V41 and not V41_GROUP[0]:
            if BTOK:
                opt.add_param_group({"params": [p_ for n_, p_ in pol.named_parameters() if n_.startswith("attn.btok_")],
                                     "lr": a.lr * a.btoken_lr_scale, "lr_scale": a.btoken_lr_scale})
                GROUP_NAMES.append("btok")
            if AH:
                opt.add_param_group({"params": list(pol.ahead.parameters()), "lr": a.lr * AH_LR, "lr_scale": AH_LR})
                GROUP_NAMES.append("ahead")
            V41_GROUP[0] = True
    H2_GROUP = [False]

    def h2_group():
        """(--head2) the strategy head in a group of its own after all the others: an optimizer saved without it loads into the
        groups before it"""
        if H2 and not H2_GROUP[0]:
            opt.add_param_group({"params": [p_ for n_, p_ in pol.head2.named_parameters() if not n_.startswith(("keep.", "keepq.", "winp.", "wsc.", "ok_", "op_", "fsc.", "ins_", "plan.", "slow.", "out.", "trk.", "dsc.", "vw."))],
                                 "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})     # (1.4c: the keep choice in its own; 1.5a: the weapon part too;
            #                                                  2.1d: the slow plan inside the head in NO group: its own Adam steps it, the main loss never reaches it;
            #                                                  2.1e: the slow halves the same; the read-back's columns are head2.inp's: in this group;
            #                                                  2.1f: the outlook the same: its own Adam)
            GROUP_NAMES.append("h2")
            H2_GROUP[0] = True
    KEEP = H2 and head2_.has_keep(pol.head2)                 # (1.4c) the keep choice (a file from tools/keep_init.py)
    KEEP_GROUP = [False]

    def keep_group():
        """(1.4c) the keep choice in a group of its own after the head's, at the head's rate: an optimizer saved without it
        (1.4b's) loads into the groups before it"""
        if KEEP and not KEEP_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.keep.parameters()), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            GROUP_NAMES.append("keep")
            KEEP_GROUP[0] = True
    KQ = KEEP and head2_.has_keepq(pol.head2)               # (2.1) the keep choice's quiet layer (tools/keep_init.py add --quiet 1)
    KQ_GROUP = [False]
    assert not KQ or (bool(getattr(E_, "KEEP_ZONE", False)) and bool(getattr(E_, "KEEP_SIG", False))),         "the keep choice's quiet layer: with the simulator's KEEP_ZONE=1 and KEEP_SIG=1 (it decides in quiet only, on the change signals)"

    def keepq_group():
        """(2.1) the quiet layer in a group of its own after every other, at the head's rate"""
        if KQ and not KQ_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.keepq.parameters()), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            GROUP_NAMES.append("keepq")
            KQ_GROUP[0] = True
    CMB = H2 and head2_.has_cmb(pol.head2)                   # (1.7) the combat order (a file from tools/cmb_init.py)
    FIRE = H2 and head2_.has_fire(pol.head2)                 # (1.7) the fire push
    assert not CMB or (KEEP and bool(getattr(E_, "COMBAT", False))), "the combat order: with the keep choice and COMBAT=1 (its column rides on the keep's)"
    CMB_GROUP = [False]

    def cmb_group():
        """(1.7) the combat order's and the fire push's layers in a group of their own, at the head's rate"""
        if (CMB or FIRE) and not CMB_GROUP[0]:
            ps_ = ([p_ for n_, p_ in pol.head2.named_parameters() if n_.startswith(("ok_", "op_"))] if CMB else []) + \
                  (list(pol.head2.fsc.parameters()) if FIRE else [])
            opt.add_param_group({"params": ps_, "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            GROUP_NAMES.append("cmb")
            CMB_GROUP[0] = True
    PASS_GROUP = [False]

    def pass_group():
        """(1.7) the brain's pass readout in a group of its own, at the readouts' rate"""
        if PASS and not PASS_GROUP[0]:
            opt.add_param_group({"params": list(pol.passr.parameters()), "lr": a.lr * AH_LR, "lr_scale": AH_LR})
            GROUP_NAMES.append("pass")
            PASS_GROUP[0] = True
    INSL = H2 and head2_.has_ins_layers(pol.head2)           # (2.1) the instruction's scorer inside the head (a file from tools/head21_init.py)
    INS_GROUP = [False]

    def ins_group():
        """(2.1) the instruction's scorer (head2.ins_*) in a group of its own after every other, at the head's rate: an optimizer
        saved without it (1.8's end) loads into the groups before it and Adam starts these fresh"""
        if INSL and not INS_GROUP[0]:
            opt.add_param_group({"params": head2_.ins_params(pol.head2), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            GROUP_NAMES.append("ins")
            INS_GROUP[0] = True
    WPN = H2 and head2_.has_weapon(pol.head2)               # (1.5a) the head's weapon part (a file from tools/weapon_init.py)
    WPN_GROUP = [False]
    FCR = H2 and head2_.has_fire(pol.head2) and a.head2_fpg >= 0    # (1.7, S6) the fire key's credit split (the hands' term, the head's)
    H2_FPG = [min(1.0, max(0.0, float(a.head2_fpg)))]        # ... its share in the head's term (live H2_FPG)
    WCR = H2 and a.head2_wpg >= 0                            # (1.5a, part B) the weapon key's credit split (the hands' term, the head's)
    H2_WPG = [min(1.0, max(0.0, float(a.head2_wpg)))]        # ... its share in the head's term (live H2_WPG)
    assert not WPN or WCR, "the weapon part (1.5a) with --head2-wpg (its credit, 0 to 1): the head's own term needs it"

    def wpn_group():
        """(1.5a) the head's weapon part (winp, wsc) in a group of its own after the keep choice's, at the head's rate: an optimizer
        saved without it (1.4c's) loads into the groups before it"""
        if WPN and not WPN_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.winp.parameters()) + list(pol.head2.wsc.parameters()),
                                 "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            GROUP_NAMES.append("wpn")
            WPN_GROUP[0] = True
    obs_mean, obs_var, obs_count = np.zeros(OBS_DIM), np.ones(OBS_DIM), 1e-4
    LEGS_YAW_G = [min(1.0, max(0.0, float(a.legs_yaw)))]     # (2.4a, live LEGS_YAW)
    LEGS_YAW_GATE_G = [min(1.0, max(0.0, float(a.legs_yaw_gate)))]   # (2.4e, live LEGS_YAW_GATE)
    LEGS_LOOK_FADE_G = [min(1.0, max(0.0, float(a.legs_look_fade)))]   # (2.4b, live LEGS_LOOK_FADE)
    TURN_MID_G = [min(1.0, max(0.0, float(a.turn_mid_g)))]             # (2.4h, live TURN_MID_G)
    LEGS_SMOOTH_M = [min(1.0, max(0.0, float(a.legs_smooth_m)))]       # (2.4h, live LEGS_SMOOTH_M)
    DEAD_TOK_FADE_G = [min(1.0, max(0.0, float(a.dead_tok_fade)))]     # (2.4h, live DEAD_TOK_FADE)
    MID_BIAS_LEVEL_G = [min(1.0, max(0.0, float(a.mid_bias_level)))]   # (2.4i, live MID_BIAS_LEVEL)
    UNMAP_FADE_G = [min(1.0, max(0.0, float(a.unmap_fade)))]           # (2.4i, live UNMAP_FADE)
    LEGS_POS_YAW_G = [min(1.0, max(0.0, float(a.legs_pos_yaw)))]       # (2.4i, live LEGS_POS_YAW)
    LEGS_SOFT_FLOOR_G = [min(1.0, max(0.0, float(a.legs_soft_floor)))] # (2.5a, live LEGS_SOFT_FLOOR)
    CGAZ_SEED_V = [min(1.0, max(0.0, float(a.cgaz_seed_w)))]           # (2.5b, live CGAZ_SEED_W)
    LEGS_G_ = [1.0]   # (live LEGS_G) the add on his logits
    DOOR_G_ = [1.0]   # (live DOOR_G) legs_door's add into his fast GRU
    HOLD_W_ = [0.0]  # (live HOLD_W) the hold on the movement outputs
    HOLD_W2_ = [0.0]   # (live HOLD_W2) the hold on his hands' other outputs
    assert False or not (a.meld_ref or "--legs-g" in sys.argv or "--door-g" in sys.argv or "--hold-w" in sys.argv or "--hold-w2" in sys.argv), \
        "--meld-ref, --legs-g, --door-g, --hold-w, --hold-w2: with --meld-body 1"
    pol.legs_g, pol.door_g = LEGS_G_[0], DOOR_G_[0]
    pol.legs_yaw_g = LEGS_YAW_G[0]
    pol.legs_yaw_gate = LEGS_YAW_GATE_G[0]
    pol.legs_look_fade = LEGS_LOOK_FADE_G[0]
    pol._use_mid_g = True
    pol.turn_mid_g = TURN_MID_G[0]
    pol.legs_smooth_m = LEGS_SMOOTH_M[0]
    pol.mid_bias_level = MID_BIAS_LEVEL_G[0]
    pol.unmap_fade = UNMAP_FADE_G[0]
    pol.legs_pos_yaw = LEGS_POS_YAW_G[0]
    pol.legs_soft_floor = LEGS_SOFT_FLOOR_G[0]
    elapsed0 = 0.0
    if a.resume and os.path.exists(os.path.join(out, "policy.pt")):
        ck = torch.load(os.path.join(out, "policy.pt"), weights_only=False, map_location=dev)
        load_net(pol, ck["model"])
        if True and "--turn-mid-g" not in sys.argv:          # (3.0a) the opening's g from the file (nothing baked into the bias)
            assert "turn_mid30" in ck, "--turn-mid30 1: a checkpoint made by tools/init_30a.py convert (or saved by this mode)"
            TURN_MID_G[0] = min(1.0, max(0.0, float(dict(ck["turn_mid30"]).get("g", 0.0))))
            pol.turn_mid_g = TURN_MID_G[0]
        if MID_IDX_T is not None and "turn_mid_g" in ck:
            saved_tmg_ = min(1.0, max(0.0, float(ck["turn_mid_g"])))
            if saved_tmg_ < 1.0:
                with torch.no_grad():
                    pol.pi.bias[MID_IDX_T] -= float(np.log(max(saved_tmg_, 1e-13)))
            if "--turn-mid-g" not in sys.argv:
                TURN_MID_G[0] = saved_tmg_
                pol.turn_mid_g = TURN_MID_G[0]
        if "--legs-smooth-m" not in sys.argv and "legs_smooth_m" in ck:
            LEGS_SMOOTH_M[0] = min(1.0, max(0.0, float(ck["legs_smooth_m"])))
            pol.legs_smooth_m = LEGS_SMOOTH_M[0]
        if "--dead-tok-fade" not in sys.argv and "dead_tok_fade" in ck:
            DEAD_TOK_FADE_G[0] = min(1.0, max(0.0, float(ck["dead_tok_fade"])))
        if "--mid-bias-level" not in sys.argv and "mid_bias_level" in ck:
            MID_BIAS_LEVEL_G[0] = min(1.0, max(0.0, float(ck["mid_bias_level"])))
            pol.mid_bias_level = MID_BIAS_LEVEL_G[0]
        if "--unmap-fade" not in sys.argv and "unmap_fade" in ck:
            UNMAP_FADE_G[0] = min(1.0, max(0.0, float(ck["unmap_fade"])))
            pol.unmap_fade = UNMAP_FADE_G[0]
        if "--legs-pos-yaw" not in sys.argv and "legs_pos_yaw" in ck:
            LEGS_POS_YAW_G[0] = min(1.0, max(0.0, float(ck["legs_pos_yaw"])))
            pol.legs_pos_yaw = LEGS_POS_YAW_G[0]
        if "--legs-soft-floor" not in sys.argv and "legs_soft_floor" in ck:
            LEGS_SOFT_FLOOR_G[0] = min(1.0, max(0.0, float(ck["legs_soft_floor"])))
            pol.legs_soft_floor = LEGS_SOFT_FLOOR_G[0]
        if "--legs-yaw" not in sys.argv and "legs_yaw_g" in ck:
            LEGS_YAW_G[0] = min(1.0, max(0.0, float(ck["legs_yaw_g"])))
            pol.legs_yaw_g = LEGS_YAW_G[0]
        if "--legs-yaw-gate" not in sys.argv and "legs_yaw_gate" in ck:
            LEGS_YAW_GATE_G[0] = min(1.0, max(0.0, float(ck["legs_yaw_gate"])))
            pol.legs_yaw_gate = LEGS_YAW_GATE_G[0]
        if "--legs-look-fade" not in sys.argv and "legs_look_fade" in ck:
            LEGS_LOOK_FADE_G[0] = min(1.0, max(0.0, float(ck["legs_look_fade"])))
            pol.legs_look_fade = LEGS_LOOK_FADE_G[0]
        d_ = max(float((pol.state_dict()[k_].cpu() - torch.from_numpy(np.asarray(v_))).abs().max()) for k_, v_ in LEGS_SD.items())
        print("legs inside: the branch {} the movement network's file (largest difference {:.3g})".format(
            "is" if d_ == 0 else "differs from", d_), flush=True)
        obs_mean, obs_var, obs_count = ck["obs_mean"], ck["obs_var"], ck["obs_count"]
        elapsed0 = ck.get("minutes", 0.0)
        def _fix_fused_opt(o_):
            return
            for g_ in o_.param_groups:
                g_["fused"], g_["foreach"] = True, None
            for st_ in o_.state.values():
                if torch.is_tensor(st_.get("step")):
                    st_["step"] = st_["step"].to(device=dev, dtype=torch.float32)
                for k_ in ("exp_avg", "exp_avg_sq"):
                    if torch.is_tensor(st_.get(k_)):
                        st_[k_] = st_[k_].to(device=dev, dtype=torch.float32).contiguous()
        if RDR_OPT is not None and ck.get("rdr_opt") is not None:   # (2.2e) the drill vector's Adam, as saved (a start without it: cold)
            RDR_OPT.load_state_dict(ck["rdr_opt"])
            print("rail drill: the drill vector's Adam loaded from policy.pt (|vector| {:.4g})".format(float(pol.rdr_emb.norm())), flush=True)
        elif RDR_OPT is not None:
            print("rail drill: the drill vector ({}) and its Adam start at zero (|vector| {:.4g})".format(
                "in the file" if "rdr_emb" in ck["model"] else "not in the file", float(pol.rdr_emb.norm())), flush=True)
        if W24_OPT is not None and ck.get("w24_opt") is not None:   # (2.4a) weapon timing embedding's Adam
            W24_OPT.load_state_dict(ck["w24_opt"])
        if W24_ON:
            _w24_k = "w24_mot.2.weight" if W24_MOTOR else "w24_emb.weight"
            _w24_n = float(pol.w24_mot[2].weight.norm() if W24_MOTOR else pol.w24_emb.weight.norm())
            print("w24 ({}): {} {} (|w| {:.4g}), gate {:.4f} (live W24_IN), its Adam {}".format(
                "2.4e motor" if W24_MOTOR else "2.4a",
                "motor MLP" if W24_MOTOR else "weapon timing embedding",
                "from the file" if _w24_k in ck["model"] else "at zero (new)", _w24_n, W24_GV[0],
                "from the file" if ck.get("w24_opt") is not None else "cold"), flush=True)
        if VR_OPT is not None and ck.get("vr_opt") is not None:     # (2.3b) the race value's Adam, as saved (a start without it: cold)
            VR_OPT.load_state_dict(ck["vr_opt"])
            print("races (2.3b): the race's value output and its Adam loaded from policy.pt (|weight| {:.4g})".format(float(pol.vr.weight.norm())), flush=True)
        elif VR_OPT is not None:
            print("races (2.3b): the race's value output {} and its Adam starts cold (|weight| {:.4g}, bias {:.4g})".format(
                "from the file" if "vr.weight" in ck["model"] else "at zero (not in the file)", float(pol.vr.weight.norm()), float(pol.vr.bias.sum())), flush=True)
        op_ = os.path.join(out, "opt.pt")                     # (2026-10-18) the optimizer's state from the last save, if it fits
        if os.path.exists(op_):
            try:
                os_ = torch.load(op_, weights_only=False, map_location=dev)
                vo_ = os_.pop("via_opt", None) if isinstance(os_, dict) else None
                pgl_ = [len(g_["params"]) for g_ in os_["param_groups"]]    # (1.7a) the saved groups' sizes: the keep choice's 2, the weapon part's 4
                names_ = os_.pop("names", None) if isinstance(os_, dict) else None
                if names_ is not None:                        # (1.7) saved with its groups' names: added back in that order
                    fn_ = dict(trk=trk_group, bel=trk_group, trz=trz_group, btok=v41_group, ahead=v41_group, h2=h2_group, keep=keep_group,
                               wpn=wpn_group, cmb=cmb_group)
                    fn_["pass"] = pass_group
                    fn_["ins"] = ins_group
                    fn_["keepq"] = keepq_group
                    for nm_ in names_:
                        fn_[nm_]()
                    assert GROUP_NAMES == list(names_), "the optimizer's groups {} are not the save's {}".format(GROUP_NAMES, list(names_))
                elif WPN and KEEP and N_V41 and TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41 + 3:
                    trk_group()                               # (1.5a: saved with the weapon part's group, after the keep choice's;
                    trz_group()                               # 1.7a: given the keep choice after the weapon part's, saved so)
                    v41_group()
                    h2_group()
                    if pgl_[-1] == 2 and pgl_[-2] == 4:
                        wpn_group()
                        keep_group()
                    else:
                        keep_group()
                        wpn_group()
                elif WPN and KEEP and N_V41 and TRK and pgl_[-1] == 4 and                         len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41 + 2:
                    trk_group()                               # (1.7a's start: 1.5a's or 1.6a's save, the weapon part's group after the head's,
                    trz_group()                               # no keep choice: its group is added after the load, the last)
                    v41_group()
                    h2_group()
                    wpn_group()
                elif WPN and not KEEP and N_V41 and TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41 + 2:
                    trk_group()                               # (1.5a from 1.3b's end: saved with the weapon part's group after the head's, no keep choice)
                    trz_group()
                    v41_group()
                    h2_group()
                    wpn_group()
                elif KEEP and N_V41 and TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41 + 2:
                    trk_group()                               # (1.4c: saved with the keep choice's group, after the head's)
                    trz_group()
                    v41_group()
                    h2_group()
                    keep_group()
                elif H2 and N_V41 and TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41 + 1:
                    trk_group()                               # (v0.4.3: saved with the strategy head's group, the last)
                    trz_group()
                    v41_group()
                    h2_group()
                elif N_V41 and TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ) + N_V41:
                    trk_group()                               # (v0.4.1: saved with the token's and the ahead's groups, after the others)
                    trz_group()
                    v41_group()
                elif TRK and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL) + int(TRZ):
                    trk_group()                               # (--track: saved with the readout's group; --belief: and the belief's;
                    trz_group()                               # --track-z: and the second part's)
                elif TRK and TRZ and len(os_["param_groups"]) == len(opt.param_groups) + 1 + int(BEL):
                    trk_group()                               # (--track-z added to a save without it: its group after the load)
                nm_ = {id(p_): n_ for n_, p_ in pol.named_parameters()}
                nx_ = max(i_ for g_ in os_["param_groups"] for i_ in g_["params"]) + 1
                for g_, s_ in zip(opt.param_groups, os_["param_groups"]):
                    d_ = len(g_["params"]) - len(s_["params"])    # (2.0b: two new tokens at once; before: one)
                    new_k_ = ["attn.emb.{}.weight".format(len(ATT["kinds"]) - 1 - j_) for j_ in range(max(d_, 1))]
                    ks_ = sorted(k_ for k_, p_ in enumerate(g_["params"]) if nm_.get(id(p_)) in new_k_)
                    if d_ >= 1 and len(ks_) == d_:
                        for k_ in ks_:
                            s_["params"] = s_["params"][:k_] + [nx_] + s_["params"][k_:]      # (no state: Adam starts it)
                            nx_ += 1
                        print("optimizer: the {} new token(s)' first layer starts fresh".format(d_) if d_ > 1 else
                              "optimizer: the small tokens' first layer starts fresh", flush=True)
                    for p_, i_ in zip(g_["params"], s_["params"]):
                        m_ = os_["state"].get(i_)
                        n_ = nm_.get(id(p_))
                        if m_ is None or tuple(m_["exp_avg"].shape) == tuple(p_.shape) or \
                                n_ not in ("enc.0.weight", "attn.mark", "head2.inp.weight", "head2.winp.weight"):
                            continue
                        old_ = tuple(m_["exp_avg"].shape)
                        for k2_ in ("exp_avg", "exp_avg_sq"):
                            v_ = m_[k2_]
                            new_ = torch.zeros(tuple(p_.shape), dtype=v_.dtype, device=v_.device)
                            fill_ = float(v_.median()) if k2_ == "exp_avg_sq" else 0.0
                            new_.fill_(fill_)
                            if n_ in ("enc.0.weight", "head2.winp.weight"):     # (1.7: the weapon part's inputs, the order's at the end)
                                new_[:, :old_[1]] = v_
                            elif n_ == "head2.inp.weight" and H2_INP_MAP is not None and len(H2_INP_MAP) == old_[1]:
                                new_[:, torch.as_tensor(H2_INP_MAP, dtype=torch.long)] = v_     # (1.7b: the file's map, two places widened)
                            elif n_ == "head2.inp.weight":        # (1.7, tools/order_init.py) the order's columns at the end of the obs part
                                ex_ = int(p_.shape[1]) - old_[1]
                                o1_ = head2_._offs(H2L)["obs"][1] - ex_
                                new_[:, :o1_] = v_[:, :o1_]
                                new_[:, o1_ + ex_:] = v_[:, o1_:]
                            else:                         # (the summary token's mark stays the last)
                                new_[:old_[0] - 1] = v_[:-1]
                                new_[-1] = v_[-1]
                            m_[k2_] = new_
                        print("optimizer: {} carried over, {} -> {}".format(n_, old_, tuple(p_.shape)), flush=True)
                sc_ = [g_.get("lr_scale", 1.0) for g_ in opt.param_groups]      # (this run's scales: loading puts the saved ones back)
                for g_, s_ in zip(opt.param_groups, os_["param_groups"]):   # (torch checks the groups' sizes only: a moment of
                    for p_, i_ in zip(g_["params"], s_["params"]):           # another shape, or of another parameter, is refused here)
                        m_ = os_["state"].get(i_)
                        if m_ is not None and tuple(m_["exp_avg"].shape) != tuple(p_.shape):
                            raise ValueError("a saved moment of shape {} for a parameter of shape {} (tools/v036_init.py opt "
                                             "converts a widened network's)".format(tuple(m_["exp_avg"].shape), tuple(p_.shape)))
                opt.load_state_dict(os_)
                for g_, c_ in zip(opt.param_groups, sc_):     # (the rates are this run's, not the saved ones)
                    g_["lr_scale"], g_["lr"] = c_, a.lr * c_
                _fix_fused_opt(opt)
                n_st_ = 0
                for st_ in opt.state.values():            # (a step count loaded onto the card: the default Adam reads it with
                    if torch.is_tensor(st_.get("step")) and a.learn_nosync and st_["step"].device.type != "cpu":
                        st_["step"] = st_["step"].cpu()
                        n_st_ += 1
                print("optimizer: its state loaded from opt.pt{}".format(
                    " (--learn-nosync: {} step counts moved to the host)".format(n_st_)), flush=True)
            except Exception as e_:                           # noqa: BLE001  (another layout of groups: a cold start)
                raise SystemExit("optimizer: opt.pt does not fit ({}): NOT STARTED (--opt-cold-ok starts it cold on purpose)".format(str(e_)[:300]))
                print("optimizer: opt.pt does not fit ({}): a cold start (--opt-cold-ok)".format(str(e_)[:120]), flush=True)
        else:
            print("optimizer: no opt.pt, a cold start", flush=True)
        for _sub_o in (RDR_OPT, NR_OPT, VIA_OPT, VP_OPT, W24_OPT, VR_OPT):
            _fix_fused_opt(_sub_o)
    trk_group()                                              # (--track) the readout's group, if the optimizer's state did not bring it
    trz_group()                                              # (--track-z) the second part's, after it
    v41_group()                                              # (v0.4.1) the token's and the ahead's, after them
    S1_FROZEN_SNAP = {}
    ANC_DATA = None
    ANC_GEN = torch.Generator().manual_seed(2502)
    ANC_W_VIS = torch.ones(len(ACTION_DIMS), dtype=torch.float32, device=dev)
    ANC_W_QUIET = (torch.tensor([0.0, 0.0, 0.0, 0.0, 0.20, 0.20, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev))
    CG_SPEC = [None]

    def get_cg_spec():
        if CG_SPEC[0] is not None:
            return CG_SPEC[0]
        if hasattr(E_, "col"):
            col_fn = E_.col
        else:
            _tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
            if _tdir not in sys.path:
                sys.path.insert(0, _tdir)
            import list_inputs as _LI  # noqa: E402
            _rows = _LI.full_rows()
            _cmap = {(r_["group"], r_["input"]): int(r_["index"]) for r_ in _rows}
            col_fn = lambda g_, n_: _cmap[(g_, n_)]  # noqa: E731
        _keys = [("b25b move", "cgaz: sin_wa"), ("b25b move", "cgaz: cos_wa"),
                 ("b25b move", "cgaz: sin_wd"), ("b25b move", "cgaz: cos_wd"),
                 ("b25b move", "tangent: forward"), ("b25b move", "tangent: left"),
                 ("b25b move", "speedometer"), ("b25m move", "jump_armed"),
                 ("b25m move", "next_is_jump"), ("b25m move", "low_ceiling"),
                 ("self", "on the ground"), ("walls", "wall distance at 0.0 deg")]
        _idx_cpu = torch.tensor([col_fn(g_, n_) for g_, n_ in _keys], dtype=torch.long)
        _idx = _idx_cpu.to(dev)
        _turn = torch.tensor(E_.TURN, dtype=torch.float32, device=dev)
        _zero = int(torch.argmin(_turn.abs()).item())
        CG_SPEC[0] = (_idx, _idx_cpu, _turn, _zero)
        return CG_SPEC[0]
    CTL_OPT = ({n_: torch.optim.Adam(pol.control[n_].parameters(), lr=a.control_lr) for n_ in control_.names(CTL_L)}
               if CTL_ON else None)                          # (--control) each readout's own, cold at a start
    CTL_GEN = torch.Generator().manual_seed(4046)            # ... the order of their minibatches: a stream of their own (his play's untouched)
    CTL_RING = [None]                                        # ... the brain's states as played, by global row (made at the first rollout)
    CTL_G = [0]                                              # ... the global row of the next rollout's first frame
    CTL_G0 = {}                                              # ... each rollout's first row, by its update
    CTL_T0 = float(a.control_start)
    CTL_LIVE = [1.0]                                         # (live.json's CONTROL_W: a factor on the lesson)
    FOD_OPT = ({n_: torch.optim.Adam(pol.fight[n_].parameters(), lr=a.fight_lr) for n_ in fightodds_.names(FOD_L)}
               if FOD_ON else None)                          # (--fight-odds, 1.7b) its own Adam, cold at a start
    FOD_GEN = torch.Generator().manual_seed(4048)            # ... the order of its minibatches: a stream of its own (his play's untouched)
    FOD_RING, FOD_G, FOD_G0 = [None], [0], {}                # ... the states as played by global row; the next rollout's first row; each rollout's
    FOD_LIVE = [1.0]                                         # (live.json's FIGHT_W: a factor on the lesson)
    SPR_OPT = ({n_: torch.optim.Adam(pol.space[n_].parameters(), lr=a.space_lr) for n_ in spaceread_.names(SPR_L)}
               if SPR_ON else None)                          # (--space-read, 2.0b) its own Adam, cold at a start
    SPR_GEN = torch.Generator().manual_seed(4052)            # ... the order of its minibatches: a stream of its own (his play's untouched)
    SPR_RING, SPR_G, SPR_G0 = [None], [0], {}                # ... the states as played by global row; the next rollout's first row; each rollout's
    SPR_LIVE = [1.0]                                         # (live.json's SPACE_W: a factor on the lesson)
    import readouts24 as readouts24_                         # (2.4a, --readouts24) silent strategic readouts (top-level "readouts24", own Adam)
    R24 = R24_OPT = R24_L = R24_IX = None
    R24_RING, R24_HIST, R24_G, R24_G0 = [None], [None], [0], {}
    R24_GEN = torch.Generator().manual_seed(readouts24_.SEED + 1)
    if R24_CK is not None and not False:
        print("readouts24 (2.4a): the checkpoint's strategic readouts kept as they are (--readouts24 0)", flush=True)
    H2_OPG_ = [min(1.0, max(0.0, float(a.head2_opg)))]       # (1.7b) the order's share of the head's term (live H2_OPG)
    ORD_KL_ = [max(0.0, float(a.ord_kl))]                    # (1.7b) the KL to the start's order (live ORD_KL)
    ORD_REF = None
    if ORD_REF_CK is not None and H2 and head2_.has_cmb(pol.head2):
        ORD_REF = {k_: torch.as_tensor(np.asarray(v_, np.float32)).to(dev) for k_, v_ in ORD_REF_CK.items()}
        print("order KL (1.7b): the reference is the start's order ({}); weight {} (live ORD_KL); the order's share of the head's term {} "
              "(live H2_OPG)".format(", ".join(sorted(ORD_REF)), ORD_KL_[0], H2_OPG_[0]), flush=True)
    ORDKL_ACC = torch.zeros(6, dtype=torch.float64, device=dev)   # (1.7b) frames, KL summed, the KL's and the term's gradients on the kinds, pieces
    import win_value as wv_                                  # (v0.4.3, --win-value) the shadow win value (sim/win_value.py)
    WV = WV_ACT = WV_OPT = WV_L = None
    assert BEL, "--win-value: with --belief (it reads the brain's state)"
    assert set(groups) == {2}, "--win-value: duels only (--group 2)"
    assert a.steps % (BK * a.win_value_every) == 0, "--win-value: --steps a whole number of its kept ticks"
    WV_L = WV_CK["layout"] if WV_CK is not None else wv_.layout(bel=int(BEL_L["hid"]), mem=H, hid=a.win_value_hid, every=a.win_value_every,
                                                                tick=BK, gamma=a.win_value_gamma, lam=a.win_value_lam,
                                                                cal_every=a.win_value_cal_every)
    assert int(WV_L["bel"]) == int(BEL_L["hid"]) and int(WV_L["mem"]) == H and int(WV_L["tick"]) == BK, "--win-value: its widths do not fit"
    WV = wv_.make_module(WV_L).to(dev)
    if WV_CK is not None:
        WV.load_state_dict(WV_CK["model"])
    WV_ACT = copy.deepcopy(WV)      # (--overlap: the copy the rollout's thread plays with)
    WV_OPT = torch.optim.Adam(WV.parameters(), lr=a.win_value_lr)    # (cold at a start, as the readouts')
    print("win value (v0.4.3, shadow): {} -> {} -> 1 on the brain's state and the hands' memory every {} ticks, gamma {} (cut at "
          "the game's end), TD({}); {}; lesson {} (rate {} x weight, rising over {} min from {}); host {:.2f} GB a rollout of states".format(
              WV_L["width"], WV_L["hid"], WV_L["every"], WV_L["gamma"], WV_L["lam"], "from the network" if WV_CK is not None else
              "new (its last layer at zero)", a.win_value, a.win_value_lr, a.win_value_warm,
              a.win_value_start,
              wv_.n_kept(WV_L, a.steps) * N * WV_L["width"] * 2 / 1e9), flush=True)
    WV_GEN = torch.Generator().manual_seed(4048)             # (--win-value) its minibatch order: a stream of its own
    WV_T0 = float(a.win_value_start)
    WV_LIVE = [1.0]                                          # (live.json's WIN_VALUE_W)
    VW_ = [1, int(a.value_warm)]                             # (v0.6.1, --value-warm; live VALUE_WARM) the critic's warm-up: from update, updates
    WV_PREV = [None]                                         # (the last rollout's kept states: learnt one rollout late)
    WV_ST = [None]                                           # (the per-seat stream, made at the first rollout)
    import mapsense as mapsense_                             # (2.1) the map sense (sim/mapsense.py), the appraisals (sim/appraise.py), the
    import appraise as appraise_                             # frozen-moment rounds (sim/branch.py): none of them a part of `pol`
    import stay as stay_                                     # (2.1, --stay) the stay value (sim/stay.py): not a part of `pol` either
    import branch as branch_
    MS_ON, APR_ON = a.map_sense > 0, a.appraise > 0
    MS = MS_OPT = MS_L = APR = APR_OPT = APR_L = None
    MS_TAB, MS_MISS, SEAT_MAP, BR_IX = {}, [], None, None
    if (MS_CK is not None and not False) or (APR_CK is not None and not False):
        print("2.1: the checkpoint's {} kept as {} (not learnt in this run)".format(
            " and ".join(n_ for n_, c_, o_ in (("map sense", MS_CK, False), ("appraisals", APR_CK, False)) if c_ is not None and not o_), "they are"), flush=True)
    MS_GEN = torch.Generator().manual_seed(4063)             # (the order of its minibatches: a stream of its own)
    MS_LIVE = [1.0, max(0.0, float(a.map_sense_pull))]       # (live MAP_SENSE_W, MAP_SENSE_PULL)
    APR_GEN = torch.Generator().manual_seed(4064)
    STAY = STAY_OPT = STAY_L = None                          # (2.1, --stay) the stay value (sim/stay.py): its own module and Adam
    STAY_GEN = torch.Generator().manual_seed(4072)
    STAY_ACT = [None]                                        # (the rollout's own copy of the stay value)
    STAY_LIVE = [1.0]                                        # (live STAY_W)
    KT_LIVE = [max(0.0, float(a.keep_teach))]                # (live KEEP_TEACH)
    BR_ZP = [min(1.0, max(0.0, float(a.branch_zone_p)))]     # (live BRANCH_ZONE_P)
    STAY_LONG, STAY_SEEN = [], [0]                           # (the keep forks read over the long window: across rollouts)
    APR_LIVE = [1.0]                                         # (live APPRAISE_W)
    BR_P = [min(1.0, max(0.0, float(a.branch_p)))]           # (live BRANCH_P)
    BR_RNG = np.random.default_rng(4065)                     # (the frozen moments' own stream: which matches, which candidates)
    BR_META = {}                                             # (a rollout's plan, by its update, until its buffers are read)
    BR_LONG, BR_LFIN = [], []
    BR_WP = [min(1.0, max(0.0, float(a.branch_wpn_p)))]      # (live BRANCH_WPN_P) the pattern's weapon-only moments
    # (2.1, --ins-pay-win) THE HEAD'S PAY: the win chance alone. HW_ON: the stream is kept (b_hw [T, N]: win_raw x HW_G); HW_INS: 2.1's
    # parts learn from it (the value head2.ins_vv, the branches' dv, the long window, the pay on his instruction choices)
    HW_IX, HW_G = -1, 1.0
    #                                                          scorer is in the network that plays: net.head2)
    INS_LIVE = dict(g=0.0, teach=0.0, pg=0.0, temp=1.0, ent=0.0, copy=0.0)
    INS_SEEN = [int((INS_CK or {}).get("seen", 0))]          # the appraisals' branches seen so far (the warm-up's count)
    INS_VCOL, INS_NONE, INS_Q, INS_BLK = None, -1, False, None
    if INSL and not False:
        print("the head has the instruction's scorer (head2.ins_*); --ins is off: it is kept as it is, nothing reads it", flush=True)
    # (2.1, the brain's questions; docs/runs/2.1/TRAINER_PARTS.md, the third build) "does the enemy know where I am" (sim/knownodds.py,
    # --known-odds) and "where does he respawn" (sim/spawnodds.py, --spawn-odds): readouts on the brain's state and the hands' memory,
    # each a module of its own beside the network with its own Adam (top-level "known" / "spawn" of the checkpoint), learnt after the
    # PPO epochs from the rollout's kept head inputs and the simulator's truth. With --ins their answers, how sure the brain is (from
    # its own readouts: no lesson) and, with --ins-ms, the map sense at each row's place are written into the candidates' rows as
    # they come from the simulators (ins_prep), and three numbers go to the head's inputs. Off: nothing is made.
    import knownodds as knownodds_
    import spawnodds as spawnodds_
    KN_ON, SPW_ON = a.known_odds > 0, a.spawn_odds > 0
    KN = KN_OPT = KN_L = KN_GEN = SPW = SPW_OPT = SPW_L = SPW_GEN = None
    KN_LIVE, SPW_LIVE = [1.0], [1.0]                         # (live KNOWN_W, SPAWN_W: a factor on each lesson; 0 stops it)
    Q_ACT = [None, None, None]                               # (the rollout's own copies: it plays while these learn: known, spawn, the map sense)
    KQ_IX = {k_: i_ for i_, k_ in enumerate(tuple(getattr(E_, "AUX_COLS", ())))}
    INS_MS = INS_BQ = False
    INS_FILL = {}
    for nm_, ck_, on_ in (("'does the enemy know where I am'", KN_CK, False), ("'where does he respawn'", SPW_CK, False)):
        if ck_ is not None and not on_:
            print("2.1: the checkpoint's readout {} is kept as it is (not learnt in this run)".format(nm_), flush=True)

    def ins_prep(ix, sb, hh, tok, net_):
        """(2.1) the candidates as the scorer and the appraisals read them: the simulators' rows with the brain's answers written in
        (the chance the enemy knows where he is; how spread its zone odds are; its odds of each spawn row's point) and the map sense
        at each row's place after them -> (the reply with its rows filled, the head's three numbers [N, INS_BQ])"""
        ok_ = np.asarray(ix[1], bool)
        known = spo = ms = None
        bq = np.zeros((N, head2_.INS_BQ), np.float32)
        with torch.no_grad():
            if Q_ACT[0] is not None:
                known = knownodds_.chance(Q_ACT[0], sb, hh)[:, 0].float().cpu().numpy()
                bq[:, 0] = known - 0.5
            zn_ = getattr(tok, "zone", None) if tok is not None else None
            uz, us = head2_.np_brain_unsure(zn_, net_.ahead(sb).float().cpu().numpy() if AH else None, N)
            bq[:, 1], bq[:, 2] = uz, us
            if Q_ACT[1] is not None and len(ix) > 11:
                spo = spawnodds_.odds(Q_ACT[1], sb, hh, torch.from_numpy(np.asarray(ix[11], np.int64)).to(dev)).float().cpu().numpy()
            if INS_MS:
                ms = np.zeros(ok_.shape + (head2_.INS_MS,), np.float32)
                if Q_ACT[2] is not None and tok is not None and len(ix) > 10:
                    ms = mapsense_.rows_at(mapsense_.torch_fwd(Q_ACT[2], dev), MS_L, MS_TAB, SEAT_MAP, ix[8], np.asarray(ix[9], bool) & ok_,
                                           tok.P, tok.valid, ix[10], tok.hand.argmax(1))
        X = head2_.np_ins_fill(ix[0], ok_, INS_FILL, known=known, unsure=uz, spodds=spo, cspawn=ix[7] if len(ix) > 7 else None, ms=ms)
        return (X,) + tuple(ix[1:]), bq
    h2_group()                                               # (v0.4.3) the strategy head's, the last
    keep_group()                                             # (1.4c) ... then the keep choice's
    wpn_group()                                              # (1.5a) ... then the head's weapon part's
    cmb_group()                                              # (1.7) ... then the combat order's and the fire push's
    pass_group()                                             # (1.7) ... then the brain's pass readout's
    ins_group()                                              # (2.1) ... then the instruction's scorer's (inside the head)
    keepq_group()                                            # (2.1) ... then the keep choice's quiet layer's
    if WPN:
        print("weapon part (1.5a): the head's scores (wsc on its state, {} choices) added x wadd {:g} to the weapon key's; its {} inputs by winp; "
              "|wsc| {:.4g} |winp| {:.4g}".format(HAND_D, float(pol.head2.wadd), int(H2L["widths"].get("wobs", 0)),
                                                  float(pol.head2.wsc.weight.norm()), float(pol.head2.winp.weight.norm())), flush=True)
        assert int(H2L["weapon"]) == HAND_D, "the head's weapon part has {} scores, the weapon key {}".format(H2L["weapon"], HAND_D)
    if WCR:
        print("weapon key's credit (1.5a, part B): the head's own term at c = {:.4f} (live H2_WPG), the hands' 1 - c".format(H2_WPG[0]), flush=True)
    if FCR:
        print("fire key's credit (1.7, S6): the head's own term at c = {:.4f} (live H2_FPG), the hands' 1 - c".format(H2_FPG[0]), flush=True)
    if KEEP:
        print("keep choice (1.4c): z = keep(cat[head state, hands' memory (a number), {} numbers]); its share from --keep-g {} (live KEEP_G); "
              "its weights: bias {:.3f}, on its own numbers {}".format(head2_.KEEP_F, a.keep_g, float(pol.head2.keep.bias),
                                                                     [round(float(x_), 3) for x_ in pol.head2.keep.weight[0, -head2_.KEEP_F:]]), flush=True)
    TRZ_LIVE = [1.0]                                         # (live.json's TRACK_Z_W: a factor on the part's lesson, 1 at the start)

    def trz_lesson_w(mins):
        """(--track-z) the factor of the part's lesson at this minute: rising from nothing over --track-z-warm"""
        if not TRZ_ON:
            return 0.0
        return TRZ_LIVE[0] * (1.0)
    BEL_LR_NOW = [float(BEL_LR) if BEL else 0.0]             # (v0.4.1, live.json's BELIEF_LR) the brain's rate as a share of --lr
    AH_LIVE = [1.0]                                          # (live.json's AHEAD_W: a factor on the ahead lesson)
    RJ_LIVE = [float(a.rj_teach)]                            # (--rj-teach; live.json's RJ_TEACH_W: the lesson's weight)
    RJ_T0 = [None]     # ... the minute its warm-up counts from
    RJ_WIN = []                                              # ... [tries, arrived] of the last updates (the fade)
    if True and a.resume and os.path.exists(os.path.join(out, "metrics.jsonl")):     # ... carried over a restart: the last update's window
        try:
            for ln_ in open(os.path.join(out, "metrics.jsonl"), encoding="utf-8").readlines()[-50:]:
                if '"rj_teach"' in ln_:
                    rw_ = json.loads(ln_).get("rj_teach", {})
                    if rw_.get("window"):
                        RJ_WIN[:] = [list(rw_["window"])]
                    if RJ_T0[0] is None and rw_.get("start") is not None:
                        RJ_T0[0] = float(rw_["start"])
        except Exception as e_:
            print("rj_teach: the last window not read from metrics.jsonl: {}".format(e_), flush=True)

    def rj_teach_w(mins):
        """(--rj-teach) the lesson's weight at this minute: the live weight, rising over --rj-teach-warm from its start, times
        the fade by his share of tries that arrive (full at --rj-teach-done less --rj-teach-band, nothing at --rj-teach-done)"""
        if not True or RJ_LIVE[0] <= 0:
            return 0.0, 1.0
        if RJ_T0[0] is None:
            RJ_T0[0] = float(mins)
        w_ = RJ_LIVE[0] * (min(1.0, max(0.0, mins - RJ_T0[0]) / a.rj_teach_warm))
        tr_, ov_ = (sum(x_[0] for x_ in RJ_WIN), sum(x_[1] for x_ in RJ_WIN))
        f_ = 1.0
        if tr_ >= 40 and a.rj_teach_band > 0:
            f_ = float(np.clip((a.rj_teach_done - ov_ / tr_) / a.rj_teach_band, 0.0, 1.0))
        return w_ * f_, f_
    RJC_LIVE = [float(a.rj_copy)]                            # (--rj-copy; live.json's RJ_COPY_W: the lesson's weight)
    IT_LIVE = [1.0]                                          # (v0.4.3; live.json's INTENT_TEACH_W: a factor on the item rule's weight, floor included)
    IF_LIVE = [float(a.item_floor_w), float(a.item_floor)]   # (--item-floor; live.json's ITEM_FLOOR_W, ITEM_FLOOR)
    IF_PMT = torch.from_numpy(IF_PM).to(dev)
    IF_OKT = torch.from_numpy(IF_OK).to(dev)
    IF_ONE = torch.nn.functional.one_hot(IF_PMT, len(IF_MAPS)).float()      # [N, maps]
    print("item floor: {} maps, their big items {}; floor {} weight {} (live ITEM_FLOOR, ITEM_FLOOR_W)".format(
        len(IF_MAPS), {m_: [E_.INTENTS[k_] for k_ in np.nonzero(IF_OK[j_])[0]] for j_, m_ in enumerate(IF_MAPS)}, a.item_floor, a.item_floor_w), flush=True)
    RJC_T0 = [None]     # ... the minute its warm-up counts from

    def rj_copy_w(mins):
        """(--rj-copy) the lesson's weight at this minute: the live weight, rising over --rj-copy-warm from its start"""
        return 0.0
        if RJC_T0[0] is None:
            RJC_T0[0] = float(mins)
        return RJC_LIVE[0] * (min(1.0, max(0.0, mins - RJC_T0[0]) / a.rj_copy_warm))
    AH_T0 = float(a.ahead_start)
    BTOK_T0 = float(a.btoken_start)
    BTOK_LAST = [None]                                       # (the minute of the gate's last step)
    if BTOK_ON:
        print("btoken: gate {:.4f} now; shut until minute {:.1f} (--btoken-start {:.1f} + --btoken-delay {:g}), then 0 -> 1 over {:g} min, "
              "never above {:g} (live: BTOK_GATE_CAP, BTOK_GATE_OPEN; BELIEF_LR the brain's rate, now {:g})".format(
                  BTOK_G[0], BTOK_T0 + a.btoken_delay, BTOK_T0, a.btoken_delay, a.btoken_open, a.btoken_cap, BEL_LR_NOW[0]), flush=True)

    PASS_T0 = float(elapsed0)

    def pass_lesson_w(mins):
        """(1.7) the brain's pass lesson's factor at this minute: rising from nothing over --pass-warm"""
        if not PASS_ON:
            return 0.0
        return PASS_LIVE[0] * (min(1.0, max(0.0, mins - PASS_T0) / a.pass_warm))

    def ah_lesson_w(mins):
        """(--ahead) the factor of its lesson at this minute: rising from nothing over --ahead-warm"""
        if not AH_ON:
            return 0.0
        return AH_LIVE[0] * (min(1.0, max(0.0, mins - AH_T0) / a.ahead_warm))
    BH_LIVE = [float(a.brain_human_w)]
    H2_SKIP = [0]                                            # (--head2-sole) pieces of an update left out: their loss was not finite
    TRK_T0 = float(elapsed0)    # (--track) the minute its lesson and pay count from

    BEL_PAYNOTE = [False]

    def trk_pay_k(mins):
        """(--info-pay) k at this minute: nothing until --info-delay minutes after the lesson's start, then rising over --info-warm"""
        return 0.0
        if BEL:                                                  # (--belief: not built; a live INFO_PAY is not taken)
            if not BEL_PAYNOTE[0]:
                print("track: INFO_PAY {} with --belief is not built: the pay stays 0".format(a.info_pay), flush=True)
                BEL_PAYNOTE[0] = True
            return 0.0
        x_ = mins - TRK_T0 - a.info_delay
        if x_ <= 0:
            return 0.0
        return float(a.info_pay) * (min(1.0, x_ / a.info_warm))


    def bh_lesson_w(mins):
        """(--brain-human) the people's lesson's weight at this minute: the live factor, rising from 0 over --brain-human-open"""
        return 0.0
        return BH_LIVE[0] * (1.0)

    def trk_lesson_w(mins):
        """(--track) the lesson's weight at this minute: rising from nothing over --track-warm from the lesson's start"""
        if not TRK_ON or a.track <= 0:
            return 0.0
        return float(a.track) * (1.0)
    LEGS_W0 = ([p_.detach().clone() for p_ in pol.legs.parameters()])    # (--legs-learn) where the branch starts in this process
    UNI_W0 = {n_: p_.detach().clone() for n_, p_ in pol.named_parameters() if n_.startswith(UNI_PFX)}
    MELD_FROZEN = {}                                         # (3.1a, --meld-body) the movement network's own weights: frozen, asserted unchanged each update
    REF = None                                               # (3.1a, --meld-ref) the reference: the start network, never trained, LEGS_G = DOOR_G = 1
    HELD1 = HELD2 = None                                     # (3.1a) the hold's outputs: the movement network's (1), every other of his hands' (2)
    HOLD_SL = None                                           # ... their logits' columns in the reference's stored log-probabilities

    def hands_logits(net_, z_, gfn_):
        """(3.1a, the hold) his hands' own scores: the output layer on his memory with the movement network's add (as out_ adds it), no
        item picker's, fight network's or pull's add: the reference does not run its own item picker"""
        return net_.out_(net_.pi(z_), z_, gfn_)

    def hold_lsm(lg_, sl_=None):
        """(3.1a) the held outputs' log-probabilities, side by side [..., sum of their widths] (sl_: these outputs only; default all)"""
        return torch.cat([torch.log_softmax(lg_[..., o0_:o1_].float(), -1) for _, o0_, o1_ in (HOLD_SL if sl_ is None else sl_)], -1)
    HOLD_REF_DT = torch.float16                              # (3.1a) the reference's stored log-probabilities: half precision (cut at -1e4, renormalised
    #                                                          per output when read); the hold's KL at identity with it 1.7e-7 / 2.0e-7 (movement /
    #                                                          others; float32 6e-9 / 4e-9), under the 1e-4 mark (12-04, scratch_31a_t7f16)

    def norm(o):
        x = np.clip((o - obs_mean) / np.sqrt(obs_var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)   # (owner, 2026-11-15) rounded to
        return x

    # ---- pro demos: sequences of (inputs, what the player did), imitated alongside the self-play loss
    import glob as _glob
    demo_files = [f for d_ in a.demo_dir.split(",") if d_ for f in sorted(_glob.glob(os.path.join(d_, "*.npz")))]
    demo_heads = [float(x) for x in a.demo_heads.split(",")]
    demo_rng = np.random.default_rng(77)
    demo_pool = []

    def demo_refill():
        demo_pool.clear()
        demo_files[:] = [f for d_ in a.demo_dir.split(",") if d_ for f in sorted(_glob.glob(os.path.join(d_, "*.npz")))]   # new conversions join in
        for k in demo_rng.choice(len(demo_files), min(a.demo_pool, len(demo_files)), replace=False):
            z = np.load(demo_files[k])
            if len(z["act"]) > a.demo_len + 1 and z["obs"].shape[1] == OBS_DIM:
                demo_pool.append((z["obs"], z["act"], z["first"]))

    def demo_batch():
        """(T, B, obs), (T, B, 8) actions, (T, B) first-frame flags"""
        T_, B_ = a.demo_len, a.demo_batch
        o = np.zeros((T_, B_, OBS_DIM), np.float32)
        ac = np.zeros((T_, B_, len(ACTION_DIMS)), np.int64)
        fi = np.zeros((T_, B_), np.float32)
        for b in range(B_):
            ob, act_, first_ = demo_pool[int(demo_rng.integers(len(demo_pool)))]
            s0 = int(demo_rng.integers(0, len(act_) - T_))
            o[:, b], ac[:, b], fi[:, b] = norm(ob[s0:s0 + T_].astype(np.float32)), act_[s0:s0 + T_], first_[s0:s0 + T_]
        return torch.from_numpy(o).to(dev), torch.from_numpy(ac).to(dev), torch.from_numpy(fi).to(dev)


    # what a checkpoint says of his clock (the checks' tools and the export read it): 600 when the games' time is all whole
    # games and mid-game starts (v0.2.2: one clock, one score, one memory a game), 120 otherwise (two-minute rounds)
    # (2026-10-22: every game-clock kind counts: whole games, late rounds and every moment start, the pros' starts too;
    # GAME_P + MID_START_P alone labelled v0.3.7 to v0.3.10 two-minute rounds)
    ROUND_SECS_CK = 600.0

    LS = live_settings_init(out, E_)                                     # (the safe restart) <run>/live_settings.env: see LS_SPEC
    ls_check_shares(E_, "the trainer's start", os.environ.get)           # (fix 2026-12-05, audit row 5) the round mix: trainer = simulator
    LIVE_KEPT = None                                                     # (B-265) the live values in force, once a live.json is applied
    def _export_sd(net, to_cpu=True):
        sd_ = {k_: (v_.detach().cpu().clone() if to_cpu else v_.detach().clone()) for k_, v_ in net.state_dict().items()}
        if MID_IDX_T is not None and TURN_MID_G[0] < 1.0 and "pi.bias" in sd_:
            idx_ = MID_IDX_T.cpu() if to_cpu else MID_IDX_T
            sd_["pi.bias"] = sd_["pi.bias"].clone()
            sd_["pi.bias"][idx_] += float(np.log(max(TURN_MID_G[0], 1e-13)))
        return sd_

    def save(path, minutes):
        uni_sv_ = UNI_SAVE
        if UNI_SAVE:
            u_ = dict(UNI_SAVE["legs_unify"])
            if UGM is not None and UGM.M3_exact is not None:
                u_["M"] = list(u_["M"])
                u_["M"][3] = UGM.m3_of(LEGS_SMOOTH_M[0]).detach().cpu().tolist()
            u_["unmap_fade"] = float(UNMAP_FADE_G[0])
            u_["pos_yaw"] = float(LEGS_POS_YAW_G[0])
            u_["soft_floor"] = float(LEGS_SOFT_FLOOR_G[0])
            uni_sv_ = {"legs_unify": u_}
        torch.save(dict(model=_export_sd(pol, to_cpu=True), obs_mean=obs_mean, obs_var=obs_var, obs_count=obs_count, map=a.map,
                        obs_dim=OBS_DIM, action_dims=ACTION_DIMS, env="duel", arch="gru" if ATT is None else "gru+attn", attn=ATT,
                        hidden=H, minutes=minutes, **SLOW_SAVE, **HEAD_SAVE, **H2_SAVE, **ORDER_SAVE, **uni_sv_, **TRK_SAVE,
                        **({"belief": dict(BEL_L, fade=dict(BEL_L["fade"], g=float(BF_G[0])))} if BF else BEL_SAVE),   # (v0.6.1b: the gate as it is now)
                        **({"btoken": dict(BTOK_L, gate=float(BTOK_G[0]))} if BTOK else {}),     # (v0.4.1: the gate as it is now)
                        **({"rule_fade": dict(RF_L, g=float(RF_G[0]),
                                              **({"more": dict(RF_L["more"], g=float(SF_G[0]))} if SF else {}),
                                              **({"clean": dict(name="clean24", cols=CLEAN_COLS, g=float(CF_G[0]))} if CF else {}))} if RF else {}),   # (v0.4.2a; 1.8: more; 2.4a: clean)
                        **({"win_value": dict(layout=WV_L, model={k_: v_.detach().cpu() for k_, v_ in WV.state_dict().items()})} if WV is not None
                           else ({"win_value": WV_CK} if WV_CK is not None else {})),         # (v0.4.3, --win-value: never in "model")
                        **({"map_sense": dict(layout=MS_L, model={k_: v_.detach().cpu() for k_, v_ in MS.state_dict().items()})} if MS is not None
                           else ({"map_sense": MS_CK} if MS_CK is not None else {})),         # (2.1, --map-sense: never in "model")
                        **({"appraise": dict(layout=APR_L, model={k_: v_.detach().cpu() for k_, v_ in APR.state_dict().items()})} if APR is not None
                           else ({"appraise": APR_CK} if APR_CK is not None else {})),        # (2.1, --appraise: never in "model")
                        **({"stay": dict(layout=STAY_L, model={k_: v_.detach().cpu() for k_, v_ in STAY.state_dict().items()}, opt=STAY_OPT.state_dict())}
                           if STAY is not None else ({"stay": STAY_CK} if STAY_CK is not None else {})),   # (2.1, --stay: never in "model"; its Adam with it)
                        **({"plan": plan_save()} if (PLAN is not None and not PIH) else ({"plan": PLAN_CK} if PLAN_CK is not None else {})),   # (2.1c, --plan: the same)
                        **(({"slow_opt": SLOW_OPT_CK} if SLOW_OPT_CK is not None else {})),   # (2.1e: their Adam)
                        **(({"out22": O22_CK} if O22_CK is not None else {})),   # (2.2a)
                        **({"fight22": fg_save(), "trk22_opt": trk22_save()}),   # (2.2b)
                        **(dict(**({"out_opt": OUT_OPT_CK} if OUT_OPT_CK is not None else {}),
                                **({"out_stats": OUT_STATS_CK} if OUT_STATS_CK is not None else {}))),   # (2.1f: its Adam and its labels' statistics)
                        **({"plan_opt": plan_save()} if (PLAN is not None and PIH) else ({"plan_opt": PLAN_OPT_CK} if PLAN_OPT_CK is not None else {})),   # (2.1d:
                        #                                      the plan inside the head: its weights in "model" (head2.plan.*), its Adam here)
                        **(({"ins": INS_CK} if INS_CK is not None else {})),   # (2.1, --ins: what is not a weight: the branches
                        #                                      seen, the warm-up, the row "none", the filled columns; the scorer is in "model": head2.ins_*)
                        **({"known": dict(layout=KN_L, model={k_: v_.detach().cpu() for k_, v_ in KN.state_dict().items()})} if KN is not None
                           else ({"known": KN_CK} if KN_CK is not None else {})),             # (2.1, --known-odds: never in "model")
                        **({"spawn": dict(layout=SPW_L, model={k_: v_.detach().cpu() for k_, v_ in SPW.state_dict().items()})} if SPW is not None
                           else ({"spawn": SPW_CK} if SPW_CK is not None else {})),           # (2.1, --spawn-odds: the same)
                        **({}),
                        **({"rdr_opt": RDR_OPT.state_dict()} if RDR_OPT is not None else {}),
                        **({"vr_opt": VR_OPT.state_dict()} if VR_OPT is not None else {}),
                        **(({})),   # (2.3c: the scorer is in "model": near.*)
                        **(({})),   # (2.4b: via.* in "model")
                        **({}),           # (2.3c: vpi, vpw, h2vw, h2vc are in "model")     # (2.3b, RACE_B: the race value's Adam; vr in "model")   # (2.2e, RDRILL: the drill vector's Adam; the vector is in "model")
                        **({"w24": (dict(version=2, n=W24_N, g=float(W24_GV[0]), motor=1, hd=HD_I0) if W24_MOTOR else dict(n=W24_N, g=float(W24_GV[0]))),
                            "w24_opt": W24_OPT.state_dict()} if W24_OPT is not None
                           else ({"w24": W24_CK} if W24_CK is not None else {})),                    # (2.4a/2.4e: w24_emb/w24_mot is in "model")
                        legs_yaw_g=float(LEGS_YAW_G[0]),                                             # (2.4a: live LEGS_YAW)
                        legs_yaw_gate=float(LEGS_YAW_GATE_G[0]),                                     # (2.4e: live LEGS_YAW_GATE)
                        legs_look_fade=float(LEGS_LOOK_FADE_G[0]),                                   # (2.4b: live LEGS_LOOK_FADE)
                        turn_mid_g=float(TURN_MID_G[0]),                                             # (2.4h: live TURN_MID_G)
                        **({"turn_mid30": dict(g=float(TURN_MID_G[0]), fixed=False)}),   # (3.0a: the group rule's g; the bias raw)
                        **({}),   # (3.1a: the fades every player of the file plays at)
                        legs_smooth_m=float(LEGS_SMOOTH_M[0]),                                       # (2.4h: live LEGS_SMOOTH_M)
                        dead_tok_fade=float(DEAD_TOK_FADE_G[0]),                                     # (2.4h: live DEAD_TOK_FADE)
                        mid_bias_level=float(MID_BIAS_LEVEL_G[0]),                                   # (2.4i: live MID_BIAS_LEVEL)
                        unmap_fade=float(UNMAP_FADE_G[0]),                                           # (2.4i: live UNMAP_FADE)
                        legs_pos_yaw=float(LEGS_POS_YAW_G[0]),                                       # (2.4i: live LEGS_POS_YAW)
                        legs_soft_floor=float(LEGS_SOFT_FLOOR_G[0]),                                 # (2.5a: live LEGS_SOFT_FLOOR)
                        **({}),                    # (2.4a: live H2_CPAY)
                        **({"readouts24": dict(layout=R24_L, model={k_: v_.detach().cpu() for k_, v_ in R24.state_dict().items()},
                                               opt=R24_OPT.state_dict())} if R24 is not None
                           else ({"readouts24": R24_CK} if R24_CK is not None else {})),             # (2.4a: silent readouts, never in "model")
                        env_module=a.env, group=groups[0], groups=groups,
                        **({"inputs": INPUTS_CK, "input_names": INPUT_NAMES_CK} if INPUTS_CK else {}),   # (1.8) the cleaned list it reads, by name
                        **({}),      # (1.7c) trained under the pros' weapon table: the checks play the save under it
                        react_ms=a.react_ms, acquire_ms=a.acquire_ms, no_walk=bool(a.no_walk),
                        env_vars=dict({k_: os.environ[k_] for k_ in getattr(E_, "PLAY_VARS", ()) if os.environ.get(k_)}, **({"NO_SWITCH": "1"}),
                                      **({"AUTO_HOP": "0"} if hasattr(E_, "AUTO_HOP") else {}),
                                      **({})),    # (v0.3.7: always said; 2.5c: standalone LEGS=0)
                        round_secs=ROUND_SECS_CK, arena_secs=float(a.arena_len),
                        game_secs=float(getattr(E_, "GAME_LEN", 0.0)),      # (GAME_P, LATE_P) he has played whole
                        game_vars={k_: os.environ[k_] for k_ in ("GAME_P", "LATE_P", "WIN_PAY", "MID_START_P", "SPAWN_START_P", "SPAWN_START_LEN", "OPENINGS", "OVERTIME", "STYLE_P") if os.environ.get(k_)},   # games: their clock and score
                        cells=0, cell_dim=0, **AUX_SAVE,
                        **({"live": LIVE_KEPT} if LIVE_KEPT is not None else {}),
                        **({"live_settings": dict(LS["file"])} if LS["file"] else {})),   # (live_settings.env: the file in force)   # (B-265) once a live.json is applied: the values in force
                   path)
        if os.path.basename(path) == "policy.pt":       # (2026-10-18) the optimizer's state beside it, for a resume
            osd_ = opt.state_dict()
            osd_["names"] = list(GROUP_NAMES)                # (1.7) the groups' names: a resume adds them back in this order
            torch.save(osd_, os.path.join(os.path.dirname(path), "opt.pt.tmp"))
            os.replace(os.path.join(os.path.dirname(path), "opt.pt.tmp"), os.path.join(os.path.dirname(path), "opt.pt"))

    # league: odd players of the second half of every worker's matches are played by a frozen snapshot
    # (groups of more than two: every second member)
    w_n = [g_ * m_ for g_, m_ in zip(w_group, w_match)]                      # players of each worker
    w_off = np.concatenate([[0], np.cumsum(w_n)]).astype(int)
    assert w_off[-1] == N, (w_off[-1], N)
    is_odd = np.concatenate([np.arange(n_) % g_ % 2 == 1 for n_, g_ in zip(w_n, w_group)])
    league = np.zeros(N, bool)
    for w in range(a.workers):                                             # (not in a move-only simulator: all its players are his)
        league[w_off[w] + w_n[w] // 2:w_off[w + 1]] = True
    n_groups = int(sum(w_match[:a.workers]))                               # the games' groups and players: what the game numbers
    NP = int(w_off[a.workers])                                             # are counted over (a move-only simulator has its own, by map)
    snap_players = torch.from_numpy(league & is_odd).to(dev)          # controlled by the snapshot
    SNAP_IDX = torch.nonzero(snap_players, as_tuple=True)[0]         # (train-perf, --slice-opp) indices of the 25% league opponent seats
    SHM = None                                                       # (train-perf, --shm-rollout) packed shared-memory worker transport
    HB_SEAT = league & is_odd                                          # (the league's seats, numpy)
    HB_KIND = np.zeros(N, np.int64)                                    # each seat's habit this life: 0 none, 1 the pros' hand, 2 rail, 3 rockets
    HB_P = [min(1.0, max(0.0, float(a.habit_p)))]                      # (live HABIT_P)
    HB_RNG = np.random.default_rng(4051)                               # (its own stream: his play's draws untouched)
    HB_NAMES = ("none", "pro", "rg", "rl")
    HB_FIRST = [True]                                                  # (the league seats' first lives drawn at the first call)
    assert all(int(g_) == 2 for g_ in w_group[:a.workers]), "--habit-p: duels only (the kills are told by the match's odd seat)"
    kw_ = dict((k_.split(":")[0], float(k_.split(":")[1])) for k_ in a.habit_kinds.split(",") if k_)
    HB_W = np.array([kw_.get(n_, 0.0) for n_ in HB_NAMES[1:]], np.float64)
    assert HB_W.sum() > 0, "--habit-kinds: no weight"
    HB_W = HB_W / HB_W.sum()
    import csv as csv_
    IC_ = {r_["input"]: int(r_["index"]) for r_ in csv_.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8"))}
    if getattr(E_, "INPUT_LIST", None) is not None:       # (1.8, a cleaned list) the same inputs where the list has them
        IC_ = {n_: j_ for j_, (g_, n_) in enumerate(E_.INPUT_NAMES)}
    HB_C = dict(dead=IC_["dead"], inv=IC_["noticed in view"], pos=[IC_["last known position: " + d_] for d_ in ("forward", "left", "up")],
                own=[IC_["owns " + n_] for n_ in ("rocket launcher", "railgun", "lightning gun")],
                ammo=[IC_["ammo: " + n_] for n_ in ("rocket launcher", "railgun", "lightning gun")])
    assert tuple(WEAPONS[:3]) == ("rl", "rg", "lg"), WEAPONS
    pt_ = json.load(open(os.path.join(ROOT, "docs", "pro_tables.json"), encoding="utf-8"))["all"]
    HB_IN = np.stack([np.asarray(pt_["in_hand_by_distance"][w_], np.float64) for w_ in ("rl", "rg", "lg")], 1)   # [bins of 50 units, 3]
    ph_ = json.load(open(os.path.join(HERE, "pro_hand.json"), encoding="utf-8"))
    sh_ = np.asarray(ph_["maps"]["all"]["share"][0], np.float64)[:, :3]   # travelling, by band since seen: rockets, rail, lightning
    mn_ = np.asarray(ph_["maps"]["all"]["minutes"][0], np.float64)
    HB_OUT = (sh_ * mn_[:, None]).sum(0) / mn_.sum()
    print("habits (1.5a, part C): share {:.3f} of the league seats' lives (live HABIT_P), push {:g}; kinds pro / rail / rockets {}; the pros' "
          "travelling hand (rockets, rail, lightning) {}".format(HB_P[0], a.habit_push, [round(float(x_), 3) for x_ in HB_W],
                                                               [round(float(x_), 3) for x_ in HB_OUT / HB_OUT.sum()]), flush=True)

    WR_P = [min(1.0, max(0.0, float(a.wrule)))]                        # (live WRULE_P) the share of lives under it

    def wrule_act(obs_raw):
        """(1.7c) [N] the weapon key's action under the pros' table this frame (sim/weapon_dial.py choose()), -1 where the network's own stands:
        a seat not under the table this life, or none of rockets, rail, lightning owned with ammunition. A seat's life is drawn at the first
        call and again on every frame it is dead (so once a life, at its last dead frame), with chance WR_P"""
        dead_ = obs_raw[:, WR_DEAD] > 0.5
        if WR_FIRST[0]:
            dead_, WR_FIRST[0] = np.ones(N, bool), False
        if dead_.any():
            WR_LIFE[dead_] = WR_RNG.random(int(dead_.sum())) < WR_P[0]
        a_ = WDIAL_.choose(obs_raw, WR_STATE, WR_RNG)
        a_ = np.where(WR_LIFE, a_, -1)
        WR_ACC[:] = WR_ACC + np.array((N, float(WR_LIFE.sum()), float((a_ >= 0).sum())))     # (in place: the name stays the outer one)
        return a_

    def habit_push(obs_raw, acc):
        """(1.5a, part C) [N, HAND_D] the push on the weapon key's logits of the league seats with a habit this frame (zeros elsewhere);
        a seat's habit is drawn at the first call (its first life) and again on every frame it is dead (so once a life, at its last dead
        frame); acc [4, 3] gets each kind's league frames"""
        dead_ = (obs_raw[:, HB_C["dead"]] > 0.5) & HB_SEAT
        if HB_FIRST[0]:
            dead_, HB_FIRST[0] = HB_SEAT.copy(), False
        if dead_.any():
            n_ = int(dead_.sum())
            k_ = np.where(HB_RNG.random(n_) < HB_P[0], 1 + HB_RNG.choice(3, size=n_, p=HB_W), 0)
            HB_KIND[dead_] = k_
        HB_KIND[~HB_SEAT] = 0
        acc[:, 0] += np.bincount(HB_KIND[HB_SEAT], minlength=4)
        b_ = np.zeros((N, HAND_D), np.float32)
        own_ = (obs_raw[:, HB_C["own"]] > 0.5) & (obs_raw[:, HB_C["ammo"]] > 0.0)       # [N, 3] rockets, rail, lightning
        m_ = (HB_KIND == 2) & own_[:, 1]
        b_[m_, 2] = a.habit_push                                       # (the key: 0 keep, then 1 + the weapon's index)
        m_ = (HB_KIND == 3) & own_[:, 0]
        b_[m_, 1] = a.habit_push
        pm_ = HB_KIND == 1
        if pm_.any():
            d_ = 1000.0 * np.sqrt((obs_raw[:, HB_C["pos"]].astype(np.float64) ** 2).sum(1))
            bin_ = np.clip((d_ // 50.0).astype(np.int64), 0, len(HB_IN) - 1)
            sh_ = np.where((obs_raw[:, HB_C["inv"]] > 0.5)[:, None], HB_IN[bin_], HB_OUT[None, :]) * own_
            tot_ = sh_.sum(1)
            ok_ = pm_ & (tot_ > 0)
            b_[ok_, 1:4] = (a.habit_push * sh_[ok_] / tot_[ok_, None]).astype(np.float32)
        return b_
    learn = (~snap_players).float()                                    # trained on
    snaps = []                                                         # frozen past policies (state dicts)
    SNAP_G = {}                                                        # (v0.4.1) a league file's own gate of the brain token
    SNAP_FG = {}                                                       # (v0.4.2a) ... and of the rule fade
    SNAP_SG = {}                                                       # (1.8) ... and of its second group (the strategy inputs)
    SNAP_CG = {}                                                       # (2.4a) ... and of its clean-slate group
    SNAP_WG = {}                                                       # (2.4a) ... and of w24_emb/w24_mot's gate
    SNAP_LYG = {}                                                      # (2.4a) ... and of LEGS_YAW
    SNAP_LYG_GATE = {}                                                 # (2.4e) ... and of LEGS_YAW_GATE
    SNAP_LLF = {}                                                      # (2.4b) ... and of LEGS_LOOK_FADE
    SNAP_LSM = {}                                                      # (2.4h) ... and of LEGS_SMOOTH_M
    SNAP_MBL = {}                                                      # (2.4i) ... and of MID_BIAS_LEVEL
    SNAP_UF = {}                                                       # (2.4i) ... and of UNMAP_FADE
    SNAP_LPY = {}                                                      # (2.4i) ... and of LEGS_POS_YAW
    SNAP_LSF = {}                                                      # (2.5a) ... and of LEGS_SOFT_FLOOR
    SNAP_MELD = {}                                                     # (3.1a, --meld-body) ... and of the fades LEGS_G, DOOR_G (a file without them: 1, 1)
    SNAP_TMG = {}                                                      # (3.0a, --turn-mid30) ... and of the 61/35 steps' opening (an anchor: its file's, 0)
    SNAP_VG = {}                                                       # (2.4b) ... and of VIA_G
    SNAP_NS = {}                                                       # (--no-switch) id(state dict) -> its switch is retired (a step-6 network)
    LG_NAME = {}                                                       # (1.4b, --pfsp) id(state dict) -> its league file's name
    PFSP_D = [min(1.0, max(0.0, float(a.pfsp)))]                       # (live PFSP) the dial
    OPP_NAME = [None]                                                  # (--pfsp) this rollout's league file
    OPP_NS = [False]                                                   # ... the league network of this rollout's
    OPP_VG = [0.0]                                                     # (2.4b) ... and its VIA_G dial
    SNAP_HAS_LEGS = {}                                                 # (2.5c) whether a snapshot/anchor carries legacy legs.* weights
    OPP_UNI_LAYOUT = [None]                                            # (2.5c) richest legs_unify layout seen among legacy anchors/snaps
    def _note_snap_legs(sd_s_, ck_s_):
        has_l_ = "legs.0.weight" in sd_s_
        SNAP_HAS_LEGS[id(sd_s_)] = has_l_
        if has_l_ and ck_s_.get("legs_unify") is not None:
            lu_ = LU_.as_layout(ck_s_["legs_unify"])
            if lu_ is not None and (OPP_UNI_LAYOUT[0] is None or (lu_.get("gate") and not OPP_UNI_LAYOUT[0].get("gate"))):
                OPP_UNI_LAYOUT[0] = dict(lu_)
    import glob
    import re as re_                                               # (by the minute in the name: from minute 10,000 the names have five
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "snap_*.pt")),          # digits and sort before the four-digit ones as text)
                    key=lambda f_: (int((re_.findall(r"\d+", os.path.basename(f_)) or ["0"])[0]), f_))[-8:]:
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        snaps.append(ck_["model"])
        _note_snap_legs(snaps[-1], ck_)
        LG_NAME[id(snaps[-1])] = a.run + "/" + os.path.basename(f)
        SNAP_G[id(snaps[-1])] = float((ck_.get("btoken") or {}).get("gate", 0.0)) if any(k_.startswith("attn.btok_") for k_ in ck_["model"]) else 0.0
        SNAP_FG[id(snaps[-1])] = float((ck_.get("rule_fade") or {}).get("g", 0.0))
        SNAP_SG[id(snaps[-1])] = float(((ck_.get("rule_fade") or {}).get("more") or {}).get("g", 0.0))
        SNAP_CG[id(snaps[-1])] = float(((ck_.get("rule_fade") or {}).get("clean") or {}).get("g", 0.0))
        SNAP_WG[id(snaps[-1])] = float((ck_.get("w24") or {}).get("g", 0.0)) if (("w24_mot.2.weight" if W24_MOTOR else "w24_emb.weight") in ck_["model"]) else 0.0
        SNAP_LYG[id(snaps[-1])] = float(ck_.get("legs_yaw_g", 1.0))
        SNAP_LYG_GATE[id(snaps[-1])] = float(ck_.get("legs_yaw_gate", 0.0))
        SNAP_LLF[id(snaps[-1])] = float(ck_.get("legs_look_fade", 0.0))
        SNAP_LSM[id(snaps[-1])] = float(ck_.get("legs_smooth_m", 0.0))
        SNAP_MBL[id(snaps[-1])] = float(ck_.get("mid_bias_level", 0.0))
        SNAP_TMG[id(snaps[-1])] = float((ck_.get("turn_mid30") or {}).get("g", 0.0))
        SNAP_MELD[id(snaps[-1])] = (float((ck_.get("meld") or {}).get("legs_g", 1.0)), float((ck_.get("meld") or {}).get("door_g", 1.0)))   # (3.1a: its own fades; none: 1)
        SNAP_UF[id(snaps[-1])] = float(ck_.get("unmap_fade", (ck_.get("legs_unify") or {}).get("unmap_fade", 0.0)))
        SNAP_LPY[id(snaps[-1])] = float(ck_.get("legs_pos_yaw", (ck_.get("legs_unify") or {}).get("pos_yaw", 0.0)))
        SNAP_LSF[id(snaps[-1])] = float(ck_.get("legs_soft_floor", (ck_.get("legs_unify") or {}).get("soft_floor", 0.0)))
        SNAP_VG[id(snaps[-1])] = float(ck_.get("via_g", 0.0)) if "via.v.weight" in ck_["model"] else 0.0
        SNAP_NS[id(snaps[-1])] = str((ck_.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")   # (--no-switch) a step-6 file
    anchors, vs_anchor = [], False                                     # ... and opponents that never leave it (--anchor-p)
    import glob
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "anchor_*.pt"))):
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        anchors.append(ck_["model"])
        _note_snap_legs(anchors[-1], ck_)
        LG_NAME[id(anchors[-1])] = os.path.basename(f)
        SNAP_G[id(anchors[-1])] = float((ck_.get("btoken") or {}).get("gate", 0.0)) if any(k_.startswith("attn.btok_") for k_ in ck_["model"]) else 0.0
        SNAP_FG[id(anchors[-1])] = float((ck_.get("rule_fade") or {}).get("g", 0.0))
        SNAP_SG[id(anchors[-1])] = float(((ck_.get("rule_fade") or {}).get("more") or {}).get("g", 0.0))
        SNAP_CG[id(anchors[-1])] = float(((ck_.get("rule_fade") or {}).get("clean") or {}).get("g", 0.0))
        SNAP_WG[id(anchors[-1])] = float((ck_.get("w24") or {}).get("g", 0.0)) if (("w24_mot.2.weight" if W24_MOTOR else "w24_emb.weight") in ck_["model"]) else 0.0
        SNAP_LYG[id(anchors[-1])] = float(ck_.get("legs_yaw_g", 1.0))
        SNAP_LYG_GATE[id(anchors[-1])] = float(ck_.get("legs_yaw_gate", 0.0))
        SNAP_LLF[id(anchors[-1])] = float(ck_.get("legs_look_fade", 0.0))
        SNAP_LSM[id(anchors[-1])] = float(ck_.get("legs_smooth_m", 0.0))
        SNAP_MBL[id(anchors[-1])] = float(ck_.get("mid_bias_level", 0.0))
        SNAP_TMG[id(anchors[-1])] = float((ck_.get("turn_mid30") or {}).get("g", 0.0))
        SNAP_MELD[id(anchors[-1])] = (float((ck_.get("meld") or {}).get("legs_g", 1.0)), float((ck_.get("meld") or {}).get("door_g", 1.0)))   # (3.1a)
        assert "turn_mid30" in ck_, "--turn-mid30 1: a league file not converted by tools/init_30a.py: {}".format(f)
        SNAP_UF[id(anchors[-1])] = float(ck_.get("unmap_fade", (ck_.get("legs_unify") or {}).get("unmap_fade", 0.0)))
        SNAP_LPY[id(anchors[-1])] = float(ck_.get("legs_pos_yaw", (ck_.get("legs_unify") or {}).get("pos_yaw", 0.0)))
        SNAP_LSF[id(anchors[-1])] = float(ck_.get("legs_soft_floor", (ck_.get("legs_unify") or {}).get("soft_floor", 0.0)))
        SNAP_VG[id(anchors[-1])] = float(ck_.get("via_g", 0.0)) if "via.v.weight" in ck_["model"] else 0.0
        SNAP_NS[id(anchors[-1])] = str((ck_.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")
    print("league anchors: {} (in {:.0%} of the rollouts)".format(len(anchors), a.anchor_p), flush=True)
    opp = copy.deepcopy(pol).eval()
    opp.fade = None                                          # (--switch-fade: the learner's alone)
    opp._use_mid_g = False                                   # (2.4h: anchors/snaps already bake midpoint offset)
    OPP_CUR = [opp]
    last_snap = time.time()
    h = torch.zeros(N, H, device=dev)
    h_opp = torch.zeros(N, H, device=dev)
    SM = SM_O = RING = None                                  # (--slow-mem) the slow state of his seats and of the league's, the ring
    if SLOW:
        SM, SM_O = slowmem_.State(N, SLOW, dev), slowmem_.State(N, SLOW, dev)
        RING = slowmem_.Ring(N, SLOW, a.steps // SLOW["every"], dev)
        print("slow memory: a ring of {} ticks x {} players x {} inputs at half precision on the host ({:.2f} GB)".format(
            RING.cap, N, SLOW["fast"] + SLOW["enc"], RING.u.numel() * 2 / 1e9), flush=True)
    H2S = H2O = None                                         # (--head2) the strategy head's state of his seats and of the league's
    H2_G, H2_LAST, H2_T0 = [0.0], [None], 0.0
    H2_M, H2_CW, SEEK_W = [0.0], [1.0], [1.0]                # (b1.4a) the mix, a factor on the copy lesson, a factor on the way pay (all live)
    KEEP_GV = [0.0]                                          # (1.4c) the keep choice's share (live KEEP_G)
    HELD_GV = [0.0]                                          # (2.1c) the held draw's share of his trips (live HELD_G)
    HELD = bool(H2 and a.held)
    assert not a.held or H2, "--held: only with --head2"
    assert not (HELD and (KEEP or ORDER)), "--held: not with a keep choice in the network or --ordered-heads (the held draw is the only decider)"
    HGEN = None
    HELD_ST = [None]                                         # (the last rollout's share as played and its counts, for the record)
    import slowplan as slowplan_                             # (2.1c, --plan) the slow plan (sim/slowplan.py), in shadow: not a part of `pol`
    PLAN = PLAN_OPT = PLAN_L = PLAN_GEN = None
    PLAN_ST = [None]                                         # (the plan readouts of the update's own rollout (R["plan"]), for the record)
    import threading as threading_p
    PLAN_LOCK = threading_p.Lock()                           # (--overlap: its lesson runs in the rollout's thread, the save in the main one)
    PIH = bool(H2 and head2_.has_slowplan(H2L))              # (2.1d) the slow plan INSIDE the head (tools/plan_init.py add): every reader plays it
    PULL_GV = [0.0]                                          # ... the pull's strength (live PULL_G)
    PLAY_SD = {}                                             # ... (--overlap) the weights each rollout was played with, on the host: the
    #                                                          pull's proof (pull_first_err) re-runs the network that played
    assert not True or (a.plan and HELD and PIH), "--pull 1: with --plan 1, --held 1 and a network whose head has the slow plan inside (tools/plan_init.py add)"
    if PIH:
        with torch.no_grad():                                # (a run without --pull plays no pull: the file it saves says so)
            pass
    if a.plan and PIH:                                       # (2.1d) the plan is the head's own layers (pol.head2.plan): taught on the learner's copy by
        assert H2 and HELD and not HEADL, "--plan: with --head2 and --held 1"   # its own Adam (never the main optimizer), the rollout's copy plays it
        if PLAN_CK is not None:
            print("slow plan: the file has a top-level 'plan' entry beside the plan inside its head: the entry is left as it is, unread", flush=True)
        H2L["slowplan"] = dict(H2L["slowplan"], every=int(a.plan_every), floor=float(a.pull_floor))   # (the refresh and the floor are the command's)
        PLAN_L = head2_.slowplan_layout(H2L)
        assert int(PLAN_L["head"]) == int(H2L["size"]) and int(PLAN_L["n_target"]) == ACTION_DIMS[I_HEAD], "--plan: its widths do not fit the network"
        PLAN = pol.head2.plan
        PLAN_OPT = torch.optim.Adam(PLAN.parameters(), lr=a.plan_lr, eps=(1e-8))
        if PLAN_OPT_CK is not None:
            PLAN_OPT.load_state_dict(PLAN_OPT_CK)
        PLAN_GEN = slowplan_.generator()
        with torch.no_grad():
            pol.head2.pull_g.fill_(min(5.0, float(a.pull_g)))
            pol.head2.pull_h.fill_(float(a.pull_h))
        PULL_GV[0] = float(pol.head2.pull_g)
        assert 0 <= int(round(float(pol.head2.pull_h))) < len(PLAN_L["horizons"]), "--pull-h: the plan has horizons {}".format(PLAN_L["horizons"])
        assert not KEEP and not ORDER and not HEADL, "--pull: not with a keep choice, an order or --ordered-heads (the held draw is the only decider)"
        print("slow plan INSIDE the head (2.1d): head state {} -> {} -> {} -> {} horizons x {} targets (horizons {} head ticks, refresh every {} keep "
              "readings and at a new draw); its Adam {} ({}); lesson: his own odds BEFORE the pull; {}".format(
                  PLAN_L["head"], PLAN_L["hid"], PLAN_L["hid"], len(PLAN_L["horizons"]), PLAN_L["n_target"], PLAN_L["horizons"], PLAN_L["every"],
                  a.plan_lr, "from the checkpoint" if PLAN_OPT_CK is not None else "new",
                  "THE PULL: his target scores + PULL_G x log(max(odds of horizon {} ({} ticks), {})), strength {:.4f} now (live PULL_G); the plan's "
                  "last layer decayed at the live H2_L2 (rule 11)".format(int(round(float(pol.head2.pull_h))), PLAN_L["horizons"][int(round(float(pol.head2.pull_h)))],
                                                                         a.pull_floor, PULL_GV[0])), flush=True)
    else:  # (a.plan: always)
        assert H2 and HELD and not HEADL, "--plan: with --head2 and --held 1"
        PLAN_L = PLAN_CK["layout"] if PLAN_CK is not None else slowplan_.layout(
            head=int(H2L["size"]), n_target=ACTION_DIMS[I_HEAD], horizons=tuple(int(x_) for x_ in a.plan_horizons.split(",") if x_.strip()),
            every=a.plan_every)
        PLAN_L = dict(PLAN_L, every=int(a.plan_every))       # (the refresh is the command's: a setting, not a weight)
        assert int(PLAN_L["head"]) == int(H2L["size"]) and int(PLAN_L["n_target"]) == ACTION_DIMS[I_HEAD], "--plan: its widths do not fit the network"
        PLAN = slowplan_.make_module(PLAN_L).to(dev)
        if PLAN_CK is not None:
            PLAN.load_state_dict(PLAN_CK["model"])
        PLAN_OPT = torch.optim.Adam(PLAN.parameters(), lr=a.plan_lr, eps=(1e-8))
        if PLAN_CK is not None and PLAN_CK.get("opt") is not None:
            PLAN_OPT.load_state_dict(PLAN_CK["opt"])
        PLAN_GEN = slowplan_.generator()
        print("slow plan (2.1c, shadow): head state {} -> {} -> {} -> {} horizons x {} targets (horizons {} head ticks, refresh every {} "
              "and at a new draw); {}; lesson: his own odds after the reading, Adam {}; nothing reads it".format(
                  PLAN_L["head"], PLAN_L["hid"], PLAN_L["hid"], len(PLAN_L["horizons"]), PLAN_L["n_target"], PLAN_L["horizons"],
                  PLAN_L["every"], "from the checkpoint" if PLAN_CK is not None else "new (its last layer at zero)", a.plan_lr), flush=True)

    PLAN_OFF = [False]                                       # (a failure in the shadow plan: off for the rest of the run, the run goes on)

    def plan_fail():
        import traceback
        PLAN_OFF[0] = True
        print("MAJOR PROBLEM: the slow plan (shadow) failed and is off for the rest of the run; the run goes on: "
              + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    import change_kinds as chgk_                             # (b22r) the kinds of his changes mid-trip: readouts only, own guard (a failure
    CK_OFF = [False]                                         # turns them off for the rest of the run; the plan, its lesson and the run go on)

    def ck_fail():
        import traceback
        CK_OFF[0] = True
        print("PROBLEM (a readout only): the kinds of his changes mid-trip (sim/change_kinds.py) failed and are off for the rest of the run; "
              "nothing played or learnt is touched: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def plan_save():
        """(2.1c, --plan) the checkpoint's entry: the layout, the weights, its Adam (copied under the lock); (2.1d, the plan inside the head)
        its Adam alone (the weights are the head's, in "model")"""
        with PLAN_LOCK:
            if PIH:
                return copy.deepcopy(PLAN_OPT.state_dict())
            return dict(layout=PLAN_L, model={k_: v_.detach().cpu().clone() for k_, v_ in PLAN.state_dict().items()},
                        opt=copy.deepcopy(PLAN_OPT.state_dict()))
    import slowhalf as slowhalf_                             # (2.1e, --slow-half) the head's slow halves (sim/slowhalf.py), inside the head
    SH_HAS = bool(H2 and head2_.has_slowhalf(H2L))           # ... the network has them (tools/slow_init.py add)
    SH_L = SH_OPT = SH_GEN = SHS = None
    SH_MIX, SH_BACK, SH_PICK = [0.0], [0.0], [1]             # ... the pull's source mix, the read-back's gate, the half that plays (live)
    SH_OFF = [False]                                         # ... a failure in their readouts or lesson: off for the rest of the run (they play on)
    if SH_HAS and not False:
        with torch.no_grad():                                # (a run without --slow-half plays none of them: the file it saves says so)
            pol.head2.slow_mix.fill_(0.0)
            pol.head2.slow_back.fill_(0.0)
        print("slow halves inside the head (2.1e): --slow-half 0: not stepped, taught or read; mix and back set to 0", flush=True)

    def slow_fail():
        import traceback
        SH_OFF[0] = True
        print("MAJOR PROBLEM: the slow halves' readouts or lesson failed and are off for the rest of the run (the picked half plays on with "
              "its weights as they are); the run goes on: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def slow_save():
        """(2.1e) the checkpoint's top-level "slow_opt": the halves' Adam (their weights are the head's, in "model")"""
        with PLAN_LOCK:
            return copy.deepcopy(SH_OPT.state_dict())
    import outlook as outlook_                               # (2.1f, --outlook) the outlook inside the head (sim/outlook.py)
    OUT_HAS = bool(H2 and head2_.has_outlook(H2L))           # ... the network has it (tools/out_init.py add)
    OUT_L = OUT_OPT = OUT_GEN = OUT_STATS = OTGEN = None
    OUT_GV, OUT_PK, OUT_TR = [0.0], [0], [0.0]               # ... live OUT_G, OUT_PICK, OUT_TRIAL
    OUT_OFF = [False]                                        # ... a failure in its lesson or readouts: off for the rest of the run (its term plays on)
    OUT_ST = [None]                                          # ... the readouts of the update's own rollout (R["out"]), for the record
    OUT_WG = 1.0                                             # ... the gain on win_raw: the one --head2-pay win and --ins-pay-win use
    if OUT_HAS and not False:
        with torch.no_grad():                                # (a run without --outlook plays no term: the file it saves says so)
            pol.head2.out_g.fill_(0.0)
        print("the outlook inside the head (2.1f): --outlook 0: not taught or played; its strength set to 0", flush=True)

    def out_fail():
        import traceback
        OUT_OFF[0] = True
        print("MAJOR PROBLEM: the outlook's lesson or readouts failed and are off for the rest of the run (its term plays on with its weights as "
              "they are); the run goes on: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def out_save():
        """(2.1f) the checkpoint's top-level "out_opt": the outlook's Adam (its weights are the head's, in "model")"""
        with PLAN_LOCK:
            return copy.deepcopy(OUT_OPT.state_dict())
    import tracker as tracker_                               # (2.2a, --out22) the tracker, the desc outlooks, the facts, the second value
    import desc22 as desc22_
    O22_HAS = bool(H2 and head2_.has_parts22(H2L))
    TRK_L = DSC_L = TRK_OPT = DSC_OPT = VW_OPT = FSTATS = TRK_GEN = DSC_GEN = None
    O22_PARTOFF = set()                                      # ... (the review) the parts turned off by an out-of-memory, by name
    PART_DESC, PART_VW, PART_FACTS, PART_TRK, PART_PASS = "the desc outlook {}", "the second value", "the facts", "the tracker", "the pass odds"
    O22_OFF = [False]                                        # ... a failure in its lessons or readouts: off for the rest of the run (a desc term plays on)
    O22_ST = [None]                                          # ... the update's readouts, for the record
    TRK_RING, TRKC_RING, TRK_HIST, TRK_G, TRK_G0 = [None], [None], [None], [0], {}   # ... the near ring, the in-control ring (his columns), the history
    TRK_PEND = {}                                            # ... near rows scored, waiting for their in-control truth (by frame)
    TRK_CTLT = {}                                            # ... the in-control truths come in (by frame)
    MS_ACT = [None]                                          # ... the map sense the rollout reads (a copy: it learns while the rollout plays)
    if O22_HAS and not False:
        with torch.no_grad():
            pol.head2.out_src.fill_(0.0)
        print("2.2a's parts inside the head: --out22 0: not taught; the built outlook's term (out_src 0)", flush=True)

    def o22_fail():
        import traceback
        O22_OFF[0] = True
        print("MAJOR PROBLEM: 2.2a's silent lessons or readouts failed and are off for the rest of the run (a desc term plays on with its "
              "weights as they are); the run goes on: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def o22_save():
        """(2.2a) the checkpoint's top-level "out22": the Adams of the tracker, the desc outlooks, the second value; the facts' statistics"""
        with PLAN_LOCK:
            return dict(trk_opt=copy.deepcopy(TRK_OPT.state_dict()), dsc_opt={s_: copy.deepcopy(o_.state_dict()) for s_, o_ in DSC_OPT.items()},
                        vw_opt=copy.deepcopy(VW_OPT.state_dict()), fstats=FSTATS.to_dict())

    import fightnet as fightnet_                             # (2.2b, --fight22; docs/runs/2.2/2.2b/CARD.md) the fight network beside the item picker
    import fight22 as fight22_
    FN = FN_ACT = FN_OPP = FN_OPT = FGEN = FL = SHUT_ = None
    FN_OPP_ON = [False]                                      # ... this rollout's league network has a fight network of its own
    FN_OPP_D = [0.0, 0.0]                                    # ... its FGT_G and FGT_W as it was saved
    SNAP_FN = {}                                             # ... a snapshot's fight network and dials, by the snapshot's id
    FGT_GV, FGT_WV, PRACT_V, H2_WADD_V, FGT_GATE_V = [0.0], [0.0], [0.0], [1.0], [-30.0]   # ... live FGT_G, FGT_W, PRACTICE_P, H2_WADD, FGT_GATE
    FGT_BV = [None]                                          # ... live FGT_BIAS (None: never set), applied to the four scores' bias once a new value comes
    FGT_BIAS_APPLIED = [None]                                # ... the last value applied (kept in the checkpoint: a resume does not apply it again)
    FG_ST = [None]                                           # ... the update's record (its lesson's)
    off_ = {k_: v_ for k_, v_ in dict(head=bool(HEADL), slow_mem=bool(SLOW), keep=bool(KEEP), combat=bool(CMB), ins=bool(False), outlook=bool(False),
                                      out22=bool(False), slow_half=bool(False), fight_odds=bool(FOD_ON),
                                      map_sense=MS is not None, appraise=APR is not None, stay=STAY is not None, known=KN is not None,
                                      spawn=SPW is not None, wrule=bool(False), branch=bool(False), fight22_not_lever=bool(True and not True),
                                      demo=a.demo_coef > 0, head2_copy=a.head2_copy > 0).items() if v_}
    assert not off_, "RDRILL: these learners are not built to leave a drill's frames out: {}".format(sorted(off_))
    LEV_GV = [float(a.lev_g)]                                # ... live LEV_G: its share
    assert FG_CK is not None and FG_CK["layout"].get("norm") is not None, \
        "--fight22: a network with the fight network and its measured norm (tools/fight22_init.py layout, then norm)"
    assert HELD and H2 and BEL and BTOK_ON and True and PIH, "--fight22: with --held 1, --pull 1, the strategy head, the brain and its token"
    assert H2L.get("trk22") and H2L["trk22"].get("pass"), "--fight22: the tracker with its pass odds inside the head"
    assert set(groups) == {2} and CTL_ON, "--fight22: duels, with --control (the tracker's in-control rows ride on its ring)"
    miss_ = [c_ for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "x", "y", "z", "yaw", "en_fwd", "en_left", "en_up",
                           "frag", "fragged", "trk_on") if c_ not in E_.AUX_COLS]
    assert not miss_, "--fight22: the simulator's truth lacks {} (FIGHT_TRUTH=1, CONTROL_TRUTH=1, TRACK_TRUTH=1)".format(miss_)
    FL = FG_CK["layout"]
    assert (fightnet_.EN_INTENT, fightnet_.HOLD_INTENT, fightnet_.FG_ASK, fightnet_.FG_KIND, fightnet_.FG_CAND) ==             (int(E_.EN_INTENT), int(E_.HOLD_INTENT), int(E_.FG_ASK), int(E_.FG_KIND), int(E_.FG_CAND)), "sim/fightnet.py's numbers are not the simulator's"
    assert fightnet_.is_lever(FL) == True, "--lever {} with a fight network of layout version {}: the lever's layout (tools/lever22_init.py) " \
        "goes with --lever 1, 2.2b's with --lever 0".format(int(a.lever), FL.get("version"))
    assert int(FL["n_target"]) == ACTION_DIMS[I_HEAD] and (True or int(FL["nw_key"]) == HAND_D), "the fight network's layout does not fit the network"
    FN = fightnet_.make_module(FL).to(dev)
    FN.load_state_dict({k_: torch.as_tensor(np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_)) for k_, v_ in FG_CK["model"].items()})
    FN_ACT = copy.deepcopy(FN).eval()                    # (the copy that plays: in step with FN before every rollout)
    FN_OPP = copy.deepcopy(FN).eval()                    # (the league network's own, when it has one)
    FN_OPT = torch.optim.Adam(FN.parameters(), lr=a.fight22_lr, eps=(1e-8))
    if FG_CK.get("opt") is not None:
        FN_OPT.load_state_dict(FG_CK["opt"])
    FGEN = torch.Generator(device=dev)                   # (its coins and draws: a stream of its own; his play's draws untouched)
    FGEN.manual_seed(2222)
    dl_ = FG_CK.get("dials") or {}
    FGT_GV[0] = a.fgt_g
    FGT_WV[0] = a.fgt_w
    PRACT_V[0] = float(a.practice_p)
    H2_WADD_V[0] = a.h2_wadd
    FGT_GATE_V[0] = float(a.fgt_gate)
    FGT_BIAS_APPLIED[0] = FG_CK.get("applied_bias")
    SHUT_ = torch.zeros(ACTION_DIMS[I_HEAD], dtype=torch.bool, device=dev)   # ("the enemy" and the places: shut in the item picker where
    SHUT_[int(E_.EN_INTENT)] = True                                           # the fight options are in his list)
    SHUT_[int(E_.HOLD_INTENT):] = True
    TRK_L = H2L["trk22"]
    assert int(TRK_L["ctl_d"]) == int(E_.CONTROL_D) and int(TRK_L["fight_d"]) == int(E_.FIGHT_D) and int(TRK_L["tick"]) == BK, \
        "the tracker's layout: its horizons or tick are not the simulator's"
    assert int(TRK_L["every_ctl"]) == int(CTL_L["every"]) and int(CTL_L["horizon"]) == int(TRK_L["ctl_d"]), \
        "the tracker's in-control rows ride on the control ring's: the same every and horizon"
    TRK_OPT = torch.optim.Adam(pol.head2.trk.parameters(), lr=a.out22_lr)
    if TRK22_OPT_CK is not None:
        TRK_OPT.load_state_dict(TRK22_OPT_CK)
    TRK_GEN = torch.Generator().manual_seed(2203)
    LEV_GV[0] = float(a.lev_g)
    FGT_GV[0] = FGT_WV[0] = PRACT_V[0] = 0.0
    print("2.2c (--lever): THE AGGRESSION LEVER {} inputs ({}) -> {} -> {} -> 1 number on 'the enemy' x LEV_G {:.3f}, 2 values; its Adam {} at {}; "
          "H2_WADD {:.3f}, the hands' token gate {:.1f}; its decay H2_L2 from the first update; the win part x {:.3f} (items) and x {:.3f} "
          "(fight)".format(FL["width"], ", ".join("{} {}".format(k_, w_) for k_, w_ in FL["parts"]), FL["hid"], FL["hid"], LEV_GV[0],
                           "from the checkpoint" if FG_CK.get("opt") is not None else "new", a.fight22_lr, H2_WADD_V[0], FGT_GATE_V[0],
                           a.win_scale_items, a.win_scale_fight), flush=True)
    n_fn_ = 0                                            # (a resume, an anchor of a 2.2b run) the league files loaded above with a fight network of
    for sd_ in snaps + anchors:                          # their own play it, as the snapshots made in this process do
        nm_ = LG_NAME.get(id(sd_))
        if not nm_:
            continue
        f_ = os.path.join(out, "snapshots", os.path.basename(nm_))
        fk_ = torch.load(f_, weights_only=False, map_location="cpu").get("fight22") if os.path.exists(f_) else None
        if fk_ is not None and fk_.get("model") is not None:
            dl_ = fk_.get("dials") or {}
            if fightnet_.is_lever(fk_.get("layout")) != True:   # (a league file of the other kind: no fight network of its own here)
                continue
            SNAP_FN[id(sd_)] = ({k_: torch.as_tensor(np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_)).to(dev)
                                 for k_, v_ in fk_["model"].items()}, float(dl_.get("LEV_G", 0.0)), float(dl_.get("FGT_W", 0.0)))
            n_fn_ += 1
    print("2.2b: league files with a fight network of their own: {} of {}".format(n_fn_, len(snaps) + len(anchors)), flush=True)

    def fg_save():
        """(2.2b) the checkpoint's top-level "fight22": its layout, weights, Adam, the dials in force, the bias applied"""
        with PLAN_LOCK:
            return dict(layout=FL, model={k_: v_.detach().cpu().clone() for k_, v_ in FN.state_dict().items()}, opt=copy.deepcopy(FN_OPT.state_dict()),
                        applied_bias=FGT_BIAS_APPLIED[0], dials=dict(FGT_G=float(FGT_GV[0]), FGT_W=float(FGT_WV[0]), PRACTICE_P=float(PRACT_V[0]),
                                                                     H2_WADD=float(H2_WADD_V[0]), **({"LEV_G": float(LEV_GV[0])})))

    def fg_learn(FGR, update):
        """(2.2b) THE FIGHT NETWORK'S LESSON on the learner's copy (FN), its own Adam: its two forecasts (the damage and frags part; the win part x
        --win-scale-fight) on every reading of his seats, by GAE on the ticks (the head's gamma and lambda to the tick's power); its scores and its
        weapon scores on his decisions: the practice trips' (the mixture: practice's chance x (half even, half its own softmax) + the rest x his
        list where it was on) and the one list's (its pick, the item picker's scores numbers), each event's advantage the two parts' brought to the
        same size and added; the clipped term around the probability as played. Decay on its first and last layers (H2_L2, rule 11). -> its record"""
        return fg_learn_lever(FGR, update)
        t0_ = time.time()
        X, V0, pay, dn = FGR["X"], FGR["V"].to(dev), FGR["pay"].to(dev), FGR["done"].to(dev)
        J_, NMf = X.shape[0], X.shape[1]
        T_ = J_ * BK
        payJ = pay[:T_].reshape(J_, BK, NMf, 3).sum(1)
        dJ = (dn[:T_].reshape(J_, BK, NMf).sum(1) > 0).float()
        gam_ = float(H2L["gamma"]) ** BK
        lam_ = (a.head2_lam) ** BK
        pd_, pw_ = payJ[..., 1], payJ[..., 2] * float(a.win_scale_fight)
        Ad_, Rd_ = fightnet_.gae_ticks(pd_, V0[..., 0], dJ, gam_, lam_)
        Aw_, Rw_ = fightnet_.gae_ticks(pw_, V0[..., 1], dJ, gam_, lam_)
        ones_ = torch.ones_like(Ad_)
        As_ = fightnet_.std_adv(Ad_, ones_) + fightnet_.std_adv(Aw_, ones_)       # (each part brought to spread 1, then added)
        err_ = dict(dmg=round(float(((V0[:J_, :, 0] - Rd_) ** 2).mean()), 6), win=round(float(((V0[:J_, :, 1] - Rw_) ** 2).mean()), 6),
                    dmg_var=round(float(Rd_.var()), 6), win_var=round(float(Rw_.var()), 6))
        ev_ = FGR["ev"]
        NE_ = int(len(ev_["t"])) if ev_ else 0
        PR_ = float(FGR["dials"]["PRACTICE_P"])
        rec_ = dict(rows=int(J_ * NMf), events=NE_, forecast_err_before=err_)
        if NE_:
            jE_ = (ev_["t"] // BK).clamp(max=J_ - 1).to(dev)
            sE_ = ev_["seat"].long().to(dev)
            AE_ = As_[jE_, sE_]
            pr_e = ev_["prac"].to(dev)
            ow_ = ev_["own"].to(dev).clone()
            ow_[:, int(E_.G)] = False
            ow_[:, int(E_.MG)] = ow_[:, int(E_.MG)] | ~ow_.any(1)
            wk_ = torch.zeros(NE_, HAND_D, dtype=torch.bool, device=dev)
            wk_[:, 1:1 + ow_.shape[1]] = ow_
            wv_ = pr_e & (ev_["w"].to(dev) >= 0)
            lpw0_ = -torch.log(wk_.float().sum(1).clamp(min=1.0))
            rec_["by_option"] = {fightnet_.OPTS[k_]: dict(practice=int((pr_e & (ev_["opt"].to(dev) == k_)).sum()),
                                                          own=int((~pr_e & (ev_["opt"].to(dev) == k_)).sum()),
                                                          adv_practice=round(float(AE_[pr_e & (ev_["opt"].to(dev) == k_)].mean()), 4)
                                                          if bool((pr_e & (ev_["opt"].to(dev) == k_)).any()) else None) for k_ in range(4)}
            rec_["list_items"] = int((~pr_e & (ev_["opt"].to(dev) < 0)).sum())
        L_ = dict(v=0.0, pg=0.0, pgw=0.0, clip=0.0, n=0)
        SH_ = None
        with PLAN_LOCK, torch.enable_grad():
            for g_ in FN_OPT.param_groups:
                g_["lr"] = float(a.fight22_lr)
            Xf_ = X.reshape(J_ * NMf, -1)
            Rdf_, Rwf_ = Rd_.reshape(-1), Rw_.reshape(-1)
            for ep_ in range(max(1, int(a.fight_epochs))):
                pm_ = torch.randperm(J_ * NMf, generator=TRK_GEN)
                nb_ = max(1, (J_ * NMf) // 16384)
                eb_ = torch.randperm(NE_, generator=TRK_GEN).chunk(nb_) if NE_ else [None] * nb_
                for b_, rr_ in enumerate(pm_.chunk(nb_)):
                    xb_ = Xf_[rr_].to(dev).float()
                    _, _, Vb_ = FN(xb_)
                    lv_ = 0.5 * ((Vb_[:, 0] - Rdf_[rr_.to(dev)]) ** 2).mean() + 0.5 * ((Vb_[:, 1] - Rwf_[rr_.to(dev)]) ** 2).mean()
                    loss_ = lv_
                    e_ = eb_[b_] if b_ < len(eb_) else None
                    if e_ is not None and len(e_):
                        e_ = e_.to(dev)
                        xe_ = X[jE_[e_].cpu(), sE_[e_].cpu()].to(dev).float()
                        S_, W_, _ = FN(xe_)
                        it_ = ev_["it"].to(dev)[e_].float()
                        vl_, vp_ = ev_["vl"].to(dev)[e_], ev_["vp"].to(dev)[e_]
                        jls_ = fightnet_.joint_lsm(it_, S_, vl_, SHUT_, torch)
                        pk_ = ev_["pick"].to(dev)[e_].long()
                        dr_ = ev_["draw"].to(dev)[e_]
                        on_ = ev_["on"].to(dev)[e_]
                        pre_ = pr_e[e_]
                        lp_prac = fightnet_.mix_logp(S_, vp_, ev_["opt"].to(dev)[e_].long(), PR_, torch.ones_like(pre_), on_, jls_[:, ACTION_DIMS[I_HEAD]:])
                        kp_ = fightnet_.list_keep(S_, vp_, PR_, dr_)
                        lp_list = torch.log((kp_ * jls_.gather(1, pk_[:, None]).squeeze(1).exp()).clamp(min=1e-12))
                        lp_ = torch.where(pre_, lp_prac, lp_list)
                        ae_ = fightnet_.std_adv(AE_[e_], torch.ones_like(AE_[e_]))
                        pg_, cf_ = fightnet_.ppo_term(lp_, ev_["lp"].to(dev)[e_].float(), ae_, torch.ones_like(ae_), clip)
                        loss_ = loss_ + pg_
                        L_["pg"] += float(pg_)
                        L_["clip"] += cf_
                        wm_ = wv_[e_]
                        if bool(wm_.any()):                      # (the weapon scores: the practice trips' dealt weapon, dealt evenly among his)
                            lw_ = torch.log_softmax(torch.where(wk_[e_], W_.float(), torch.full_like(W_.float(), fightnet_.NEG)), -1)
                            lpw_ = lw_.gather(1, (ev_["w"].to(dev)[e_].clamp(min=0) + 1).clamp(max=HAND_D - 1)[:, None]).squeeze(1)
                            pgw_, _ = fightnet_.ppo_term(lpw_, lpw0_[e_], ae_, wm_.float(), clip)
                            loss_ = loss_ + pgw_
                            L_["pgw"] += float(pgw_)
                    FN_OPT.zero_grad(set_to_none=True)
                    loss_.backward()
                    torch.nn.utils.clip_grad_norm_(FN.parameters(), 1.0)
                    FN_OPT.step()
                    fightnet_.l2_decay(FN, H2_L2_[0], a.fight22_lr)
                    L_["v"] += float(lv_)
                    L_["n"] += 1
            with torch.no_grad():                                # (its scores' spread on a sample of rows: rule 11's size, flagged over 40)
                xs_ = Xf_[torch.randperm(J_ * NMf, generator=TRK_GEN)[:8192]].to(dev).float()
                S2_, W2_, V2_ = FN(xs_)
                SH_ = dict(scores=round(fightnet_.size_of(S2_), 4), weapon=round(fightnet_.size_of(W2_), 4),
                           scores_mean=[round(float(x_), 4) for x_ in S2_.mean(0)], **fightnet_.sizes(FN))
        for p_ in FN.parameters():
            p_.grad = None
        n_ = max(1, L_["n"])
        fl_ = float(pay[..., 1].abs().sum())                     # (the win scale: the scaled win part's size against the flat part's)
        wl_ = float(pay[..., 2].abs().sum())
        il_ = float(pay[..., 0].abs().sum())
        rec_.update(loss_value=round(L_["v"] / n_, 6), loss_pg=round(L_["pg"] / n_, 6), loss_weapon=round(L_["pgw"] / n_, 6),
                    clip_share=round(L_["clip"] / n_, 4), sizes=SH_, secs=round(time.time() - t0_, 2),
                    win_scale=dict(fight=float(a.win_scale_fight), items=float(a.win_scale_items),
                                   fight_ratio=round(float(a.win_scale_fight) * wl_ / max(fl_, 1e-9), 4),
                                   items_ratio=round(float(a.win_scale_items) * wl_ / max(il_, 1e-9), 4),
                                   flat_fight=round(fl_, 4), flat_items=round(il_, 4), win=round(wl_, 4)))
        return rec_

    def fg_learn_lever(FGR, update):
        """(2.2c, --lever) THE LEVER'S LESSON on the learner's copy (FN), its own Adam: its two forecasts as 2.2b's (the damage and frags part,
        the win part x --win-scale-fight; GAE on the ticks), and its one number by the clipped term on his every target decision: the
        probability of what he picked from his target logits as played less the lever's add, plus LEV_G (as played) x the lever now, against
        the probability as played; the advantage the two parts' brought to the same size and added. At LEV_G 0 the term's gradient is 0 (it
        learns from update 10, the card). Decay (H2_L2) on its first and last layers from the first update (rule 13) -> its record"""
        t0_ = time.time()
        X, V0, pay, dn = FGR["X"], FGR["V"].to(dev), FGR["pay"].to(dev), FGR["done"].to(dev)
        J_, NMf = X.shape[0], X.shape[1]
        T_ = J_ * BK
        payJ = pay[:T_].reshape(J_, BK, NMf, 3).sum(1)
        dJ = (dn[:T_].reshape(J_, BK, NMf).sum(1) > 0).float()
        gam_ = float(H2L["gamma"]) ** BK
        lam_ = (a.head2_lam) ** BK
        pd_, pw_ = payJ[..., 1], payJ[..., 2] * float(a.win_scale_fight)
        Ad_, Rd_ = fightnet_.gae_ticks(pd_, V0[..., 0], dJ, gam_, lam_)
        Aw_, Rw_ = fightnet_.gae_ticks(pw_, V0[..., 1], dJ, gam_, lam_)
        ones_ = torch.ones_like(Ad_)
        As_ = (fightnet_.std_adv(Ad_, ones_) + fightnet_.std_adv(Aw_, ones_))
        err_ = dict(dmg=round(float(((V0[:J_, :, 0] - Rd_) ** 2).mean()), 6), win=round(float(((V0[:J_, :, 1] - Rw_) ** 2).mean()), 6),
                    dmg_var=round(float(Rd_.var()), 6), win_var=round(float(Rw_.var()), 6))
        ev_ = FGR["ev"]
        NE_ = int(len(ev_["t"])) if ev_ else 0
        rec_ = dict(rows=int(J_ * NMf), events=NE_, forecast_err_before=err_)
        EN_ = int(E_.EN_INTENT)
        if NE_:
            jE_ = (ev_["t"] // BK).clamp(max=J_ - 1).to(dev)
            sE_ = ev_["seat"].long().to(dev)
            AE_ = As_[jE_, sE_]
            pk_e = ev_["pick"].to(dev).long()
            rec_.update(picked_enemy=round(float((pk_e == EN_).float().mean()), 4), g_played=round(float(ev_["g"].float().mean()), 4),
                        add_abs_played=round(float(ev_["la"].float().abs().mean()), 5),
                        adv_enemy=round(float(AE_[pk_e == EN_].mean()), 4) if bool((pk_e == EN_).any()) else None,
                        adv_item=round(float(AE_[pk_e != EN_].mean()), 4) if bool((pk_e != EN_).any()) else None)
        fl_ = float(pay[..., 1].abs().sum())
        wl_ = float(pay[..., 2].abs().sum())
        il_ = float(pay[..., 0].abs().sum())
        ws_rec = dict(fight=float(a.win_scale_fight), items=float(a.win_scale_items),
                      fight_ratio=round(float(a.win_scale_fight) * wl_ / max(fl_, 1e-9), 4),
                      items_ratio=round(float(a.win_scale_items) * wl_ / max(il_, 1e-9), 4),
                      flat_fight=round(fl_, 4), flat_items=round(il_, 4), win=round(wl_, 4))
        if (UPD_DONE0 + update) >= int(a.lev_from) and float(LEV_GV[0]) == 0.0 and float((FGR.get("dials") or {}).get("LEV_G", LEV_GV[0])) == 0.0:
            rec_.update(skipped_zero_lev_g=True, lev_g=0.0, loss_value=0.0, loss_pg=0.0, clip_share=0.0,
                        approx_kl=0.0, sizes=None, secs=round(time.time() - t0_, 2), decay=float(H2_L2_[0]),
                        win_scale=ws_rec)
            return rec_
        L_ = dict(v=0.0, pg=0.0, clip=0.0, n=0, kl=0.0)
        SH_ = None
        it_px_all = lp_px_all = isw_all = None
        with PLAN_LOCK, torch.enable_grad():
            for g_ in FN_OPT.param_groups:
                g_["lr"] = float(a.fight22_lr)
            Xf_ = X.reshape(J_ * NMf, -1)
            Rdf_, Rwf_ = Rd_.reshape(-1), Rw_.reshape(-1)
            rk_ = None                                           # (2.2e, RDRILL) the readings in a drill: left out of the forecasts' lesson
            if FGR.get("rdr") is not None and bool(FGR["rdr"].any()):
                rk_ = ~FGR["rdr"][:J_].reshape(-1)
                rec_["drill_rows_out"] = int((~rk_).sum())
            for ep_ in range(max(1, int(a.fight_epochs))):
                pm_ = torch.randperm(J_ * NMf, generator=TRK_GEN)
                nb_ = max(1, (J_ * NMf) // 16384)
                eb_ = torch.randperm(NE_, generator=TRK_GEN).chunk(nb_) if NE_ else [None] * nb_
                if rk_ is not None:
                    pm_ = pm_[rk_[pm_]]
                for b_, rr_ in enumerate(pm_.chunk(nb_)):
                    if rr_.numel() == 0:                         # (2.2e: every reading of a piece in a drill: no lesson)
                        continue
                    xb_ = Xf_[rr_].to(dev).float()
                    _, Vb_ = FN(xb_)
                    lv_ = 0.5 * ((Vb_[:, 0] - Rdf_[rr_.to(dev)]) ** 2).mean() + 0.5 * ((Vb_[:, 1] - Rwf_[rr_.to(dev)]) ** 2).mean()
                    loss_ = lv_
                    e_ = eb_[b_] if b_ < len(eb_) else None
                    if e_ is not None and len(e_):
                        e_ = e_.to(dev)
                        xe_ = X[jE_[e_].cpu(), sE_[e_].cpu()].to(dev).float()
                        Le_, _ = FN(xe_)
                        lvv_ = fightnet_.lever_vec(ev_["g"].to(dev)[e_].float() * Le_, ACTION_DIMS[I_HEAD], torch)
                        if it_px_all is not None:
                            it_l = it_px_all[e_]
                            lp0_ = lp_px_all[e_]
                            isw_e = isw_all[e_]
                        else:
                            it_l = ev_["it"].to(dev)[e_].float()
                            lp0_ = ev_["lp"].to(dev)[e_].float()
                            isw_e = torch.ones_like(AE_[e_])
                        if it_l.shape[-1] > lvv_.shape[-1]:              # (2.3c) the nearby rows beside the 17: the lever adds nothing there
                            lvv_ = torch.cat([lvv_, torch.zeros(lvv_.shape[0], it_l.shape[-1] - lvv_.shape[-1], device=lvv_.device)], -1)
                        z_ = it_l + lvv_
                        lp_ = torch.log_softmax(z_, -1).gather(1, pk_e[e_][:, None]).squeeze(1)
                        ae_ = fightnet_.std_adv(AE_[e_], torch.ones_like(AE_[e_]))
                        pg_, cf_ = fightnet_.ppo_term(lp_, lp0_, ae_, isw_e, clip)
                        loss_ = loss_ + pg_
                        if float(LOGIT_L2_[0]) > 0.0:
                            loss_ = loss_ + 0.5 * float(LOGIT_L2_[0]) * Le_.float().pow(2).mean()
                        L_["pg"] += float(pg_)
                        L_["clip"] += cf_
                        L_["kl"] += float((lp0_ - lp_).mean())
                    FN_OPT.zero_grad(set_to_none=True)
                    loss_.backward()
                    torch.nn.utils.clip_grad_norm_(FN.parameters(), 1.0)
                    FN_OPT.step()
                    _fn_mult = 1.0
                    _fn_lrm = 1.0
                    fightnet_.l2_decay(FN, H2_L2_[0], a.fight22_lr, step_mult=_fn_mult, all_layers=bool(a.norm_sum_l2), lever_row_mult=_fn_lrm)
                    L_["v"] += float(lv_)
                    L_["n"] += 1
            with torch.no_grad():                                # (the lever's size on a sample of rows: rule 13, flagged over 40)
                xs_ = Xf_[torch.randperm(J_ * NMf, generator=TRK_GEN)[:8192]].to(dev).float()
                Ls_, _ = FN(xs_)
                SH_ = dict(lever_mean=round(float(Ls_.mean()), 5), lever_abs=round(float(Ls_.abs().mean()), 5), lever_max=round(float(Ls_.abs().max()), 5),
                           lever_sd=round(float(Ls_.std()), 5), **fightnet_.sizes(FN))
        for p_ in FN.parameters():
            p_.grad = None
        n_ = max(1, L_["n"])
        fl_ = float(pay[..., 1].abs().sum())
        wl_ = float(pay[..., 2].abs().sum())
        il_ = float(pay[..., 0].abs().sum())
        rec_.update(loss_value=round(L_["v"] / n_, 6), loss_pg=round(L_["pg"] / n_, 6), clip_share=round(L_["clip"] / n_, 4),
                    approx_kl=round(L_["kl"] / n_, 6), sizes=SH_, secs=round(time.time() - t0_, 2), decay=float(H2_L2_[0]),
                    win_scale=dict(fight=float(a.win_scale_fight), items=float(a.win_scale_items),
                                   fight_ratio=round(float(a.win_scale_fight) * wl_ / max(fl_, 1e-9), 4),
                                   items_ratio=round(float(a.win_scale_items) * wl_ / max(il_, 1e-9), 4),
                                   flat_fight=round(fl_, 4), flat_items=round(il_, 4), win=round(wl_, 4)))
        return rec_

    def fg_record_lever(FGR, update):
        """(2.2c, --lever) the update's "fight" block (the card's "Reported every update"): what played; the lever's size and its average when he
        is ahead, level and behind on stack (his effective stack less the enemy's true: over 25, within 25, under -25) and in the 5 s after his
        frag, and how often he is headed for the enemy in each; his frags and damage a minute; the contest pay (the enemy's big pickups under
        pressure, steals, free pickups and his distance then, the pay's size), his shells at items (in and out of view, by weapon), the rail
        (in hand, shots and far hits a minute, the rail chain's pays); every new pay term's size and share of his pay; its lesson"""
        dr_ = float(a.dmg_reward)
        lvc_ = np.asarray(FGR["lvc"], np.float64)
        lvf_ = np.asarray(FGR["lvf"], np.float64)
        sz_ = np.asarray(FGR["sz"], np.float64)
        ag_ = agg if isinstance(agg, dict) else {}
        by_ = {}
        for s_, nm_ in enumerate(("ahead", "level", "behind", "after_frag_5s", "all")):
            n_ = lvc_[s_, 0]
            by_[nm_] = dict(readings=int(n_), lever_mean=round(lvc_[s_, 1] / n_, 5) if n_ else None, lever_abs=round(lvc_[s_, 2] / n_, 5) if n_ else None,
                            headed_for_enemy=round(lvc_[s_, 3] / n_, 4) if n_ else None, add_mean=round(lvc_[s_, 4] / n_, 5) if n_ else None)
        rd_ = max(1.0, sz_[4])
        sizes_ = dict(items=round(sz_[0] / rd_, 4), lever_add_abs=round(sz_[1] / rd_, 5), lever_abs=round(sz_[5] / rd_, 5), lever_mean=round(sz_[7] / rd_, 5),
                      lever_max=round(float(FGR.get("lvmax", 0.0)), 5))
        mins_ = max(1e-9, lvf_[0] * 0.025 / 60.0)
        play_ = dict(seat_minutes=round(mins_, 2), frags_min=round(lvf_[1] / mins_, 4), damage_min=round(lvf_[2] / dr_ / mins_, 2),
                     headed_for_enemy=round(lvf_[3] / max(1.0, lvf_[0]), 4))
        pm_ = max(1e-9, float(ag_.get("players_min", 0.0)) or mins_)
        proj_ = {}
        for w_ in ("rl", "gl", "pg"):
            sh_, sv_, hi_ = float(ag_.get(w_ + "_shots", 0)), float(ag_.get(w_ + "_shots_vis", 0)), float(ag_.get(w_ + "_hits", 0))
            proj_[w_] = dict(fired_min_in_view=round(sv_ / mins_, 3), fired_min_out_of_view=round((sh_ - sv_) / mins_, 3), hits_min=round(hi_ / mins_, 3))
        C_ = np.asarray(ag_.get("contest", np.zeros(len(getattr(E_, "CB_COLS", ())) or 24)), np.float64)
        CB_ = np.asarray(ag_.get("contest_burst", np.zeros((3, 2, 3))), np.float64).reshape(3, 2, 3)
        con_ = None
        if len(C_) >= 24:
            nb_ = max(1.0, C_[0])
            con_ = dict(enemy_big_pickups=int(C_[0]), under_pressure_share=round(C_[1] / nb_, 4), pressure_mean=round(C_[2] / nb_, 4),
                        rung1_mean=round(C_[3] / nb_, 4), rung2_mean=round(C_[4] / nb_, 4), rung3_mean=round(C_[5] / nb_, 4), taken_off_mean=round(C_[6] / nb_, 4),
                        free_pickups=int(C_[7]), free_distance_mean=round(C_[8] / max(1.0, C_[7]), 1),
                        free_distance_bins=dict(under_1000=int(C_[21]), d1000_2000=int(C_[22]), over_2000=int(C_[23])),
                        enemy_weapon_pickups=int(C_[9]), weapon_under_pressure_share=round(C_[10] / max(1.0, C_[9]), 4), steals=int(C_[11]),
                        pickup_pay_to_him=round(C_[12], 4), pickup_pay_from_him=round(C_[13], 4), by_second_to_him=round(C_[14], 4),
                        by_second_from_him=round(C_[15], 4), by_second_frames=int(C_[16]), cap_reached=int(C_[17]),
                        bursts_near_item_nobody_took=int(C_[18]), bursts_4_to_8s_before_pickup=int(C_[19]), his_big_pickups=int(C_[20]),
                        his_big_pickups_min=round(C_[20] / mins_, 4),
                        shells_at_items={w_: {v_: dict(up=int(CB_[j_, k_, 0]), coming_4s=int(CB_[j_, k_, 1]), taken_4s=int(CB_[j_, k_, 2]))
                                              for k_, v_ in enumerate(("in_view", "out_of_view"))} for j_, w_ in enumerate(("rl", "gl", "pg"))})
        R_ = np.asarray(ag_.get("rail", np.zeros(15)), np.float64)
        RC_ = np.asarray(ag_.get("rail_chain", np.zeros(6)), np.float64)
        rmin_ = max(1e-9, R_[0] * 0.025 / 60.0) if len(R_) > 0 else 1e-9
        rail_ = dict(in_hand_share=round(float(R_[7:10].sum()) / max(1.0, R_[0]), 5) if len(R_) >= 10 else None,
                     shots_min=round(float(R_[1:4].sum()) / rmin_, 4) if len(R_) >= 4 else None,
                     far_hits_min=round(float(R_[5] + R_[6]) / rmin_, 4) if len(R_) >= 7 else None,
                     far_pay_got=round(float(R_[13]), 4) if len(R_) >= 15 else None, far_pay_lost=round(float(R_[14]), 4) if len(R_) >= 15 else None,
                     pickup_pays=int(RC_[0]), far_sightings=int(RC_[1]), far_sightings_rail_in_hand=int(RC_[2]),
                     long_line_pay_net=round(float(RC_[3]), 5), long_line_pay_size=round(float(RC_[4]), 5))
        PT_ = np.asarray(ag_.get("pay_terms", np.zeros((3, len(E_.PAY_TERMS)))), np.float64)
        terms_ = {}
        if PT_.ndim == 2 and PT_.shape[1] == len(E_.PAY_TERMS):
            tot_ = max(1e-12, float(PT_[2].sum()))
            for k_ in ("contest", "contest_sec", "rail_pick", "rail_line", "rail", "near_miss", "win_part", "dmg_dealt", "item_MH", "item_RA", "item_YA"):
                if k_ in E_.PAY_TERMS:
                    j_ = list(E_.PAY_TERMS).index(k_)
                    terms_[k_] = dict(sum=round(float(PT_[0, j_]), 4), size=round(float(PT_[2, j_]), 4), share=round(float(PT_[2, j_]) / tot_, 5))
        nm_ = np.asarray(ag_.get("near_miss", np.zeros(6)), np.float64)
        rw_ = None                                                       # (2.2d, RAIL_WOULD) what a rail would have dealt against what he dealt
        if "rail_would" in ag_:
            RW_ = np.asarray(ag_["rail_would"], np.float64).reshape(4, 2, 3)
            rw_ = {b_: {o_: dict(windows=int(RW_[j_, k_, 0]), rail_possible=round(float(RW_[j_, k_, 1]), 1), dealt=round(float(RW_[j_, k_, 2]), 1))
                        for k_, o_ in enumerate(("no_rail", "rail_owned"))}
                   for j_, b_ in enumerate(("under_500", "d500_768", "d768_1200", "over_1200"))}
        fs_ = None                                                       # (2.2d, FREE_SEE) his line to the item at the enemy's free big pickups
        if "free_see" in ag_:
            FS_ = np.asarray(ag_["free_see"], np.float64)
            fs_ = dict(with_line=int(FS_[0]), with_line_distance=round(float(FS_[1] / max(1.0, FS_[0])), 1), without_line=int(FS_[2]),
                       without_line_distance=round(float(FS_[3] / max(1.0, FS_[2])), 1), dead=int(FS_[4]))
        out_ = dict(played=dict(FGR["dials"], h2_wadd=float(H2_WADD_V[0]), gate=float(FGT_GATE_V[0])), lever=dict(by_state=by_, sizes=sizes_),
                    play=play_, contest=con_, rail=rail_, pay_terms=terms_, projectiles=proj_,
                    near_miss=dict(bursts_near_unhurt=int(nm_[0]), paid=int(nm_[1]), pay_sum=round(float(nm_[3]), 5)),
                    nonfinite=int(np.asarray(FGR["cnt"])[46]), lesson=FG_ST[0], tracker_pass=(O22_ST[0] or {}).get("pass"),
                    **({}))
        if rw_ is not None:
            out_["rail_would"] = rw_
        if fs_ is not None:
            out_["free_see"] = fs_
        ls_ = (FG_ST[0] or {}).get("sizes") or {}
        out_["flags"] = [k_ for k_ in ("lever_abs", "lever_max", "l1", "l3") if float(ls_.get(k_, 0.0) or 0.0) > 40.0] + \
            [k_ for k_ in ("items", "lever_abs", "lever_max") if float(sizes_.get(k_, 0.0) or 0.0) > 40.0]
        ws_ = (FG_ST[0] or {}).get("win_scale") or {}
        out_["win_scale_below_flat"] = [k_ for k_ in ("fight_ratio", "items_ratio") if ws_.get(k_) is not None and ws_[k_] < 1.0]
        return out_

    def fg_pass_learn(FGR, b_aux_, b_done_, T_):
        """(2.2b) the tracker's pass odds on the fight network's rows (cut off's candidates at its readings, a share of his seats): the same labels
        and lesson as 2.2a's (o22_pass_learn), scored before"""
        t0_ = time.time()
        P_ = FGR["pas"]
        if P_ is None or P_.get("t") is None or not len(P_["t"]):
            O22_ST[0]["pass"] = dict(skipped="no rows")
            return
        cn_ = ("x", "y", "z", "yaw", "en_fwd", "en_left", "en_up", "frag", "fragged", "trk_on", "en_in_view")
        Cc = {c_: k_ for k_, c_ in enumerate(cn_)}
        ax_ = b_aux_[:T_ + 1][..., [list(E_.AUX_COLS).index(c_) for c_ in cn_]].float()
        ew_ = tracker_.enemy_world(ax_, Cc)
        evn_ = (ax_[..., Cc["frag"]] > 0.5) | (ax_[..., Cc["fragged"]] > 0.5)
        on_ = ax_[..., Cc["trk_on"]] > 0.5
        rt_, ri_ = P_["t"].long(), P_["i"].long()
        Y_, M_ = tracker_.pass_labels_rows(ew_, b_done_[:T_].cpu(), evn_, on_, rt_, ri_, P_["pts"].float(), T_)
        Mq_ = P_["ok"].float()[..., None] * M_[:, None, :]
        acc_ = tracker_.PassAcc()
        with torch.no_grad():
            Pp_ = torch.cat([torch.sigmoid(pol.head2.trk.pass_logits(pol.head2.trk.trunk(P_["tin"][i_:i_ + 8192].to(dev)), P_["G"][i_:i_ + 8192].to(dev))).float().cpu()
                             for i_ in range(0, len(rt_), 8192)])
        evw_ = ax_[rt_, ri_, Cc["en_in_view"]] > 0.5
        for sp_, sel_ in (("all", torch.ones(len(rt_), dtype=torch.bool)), ("in_view", evw_), ("out_view", ~evw_)):
            for h_ in range(3):
                q_ = Mq_[sel_][..., h_] > 0.5
                if bool(q_.any()):
                    acc_.add_h(sp_, h_, Pp_[sel_][..., h_][q_].numpy(), Y_[sel_][..., h_][q_].numpy())
        l_ = None
        hz_ = H2FZ is not None and H2FZ.own_adam_frozen("trk.")         # (2.2b restart) the item picker held: scored, not taught
        with PLAN_LOCK, torch.enable_grad():
            for g_ in TRK_OPT.param_groups:
                g_["lr"] = float(a.out22_lr)
            pm_ = torch.randperm(len(rt_), generator=TRK_GEN)
            for i_ in (range(0, len(rt_), 4096) if not hz_ else ()):
                j_ = pm_[i_:i_ + 4096]
                mq_ = Mq_[j_].to(dev)
                if float(mq_.sum()) == 0:
                    continue
                lg_ = pol.head2.trk.pass_logits(pol.head2.trk.trunk(P_["tin"][j_].to(dev).float()), P_["G"][j_].to(dev).float())
                ls_ = (torch.nn.functional.binary_cross_entropy_with_logits(lg_.float(), Y_[j_].to(dev), reduction="none") * mq_).sum() / mq_.sum()
                TRK_OPT.zero_grad(set_to_none=True)
                ls_.backward()
                torch.nn.utils.clip_grad_norm_(pol.head2.trk.parameters(), 1.0)
                TRK_OPT.step()
                l_ = float(ls_)
        for p_ in pol.head2.trk.parameters():
            p_.grad = None
        O22_ST[0]["pass"] = dict(acc_.record(), rows=int(len(rt_)), questions=int(Mq_.sum()), loss=round(l_, 5) if l_ is not None else None,
                                 p2=round(float(pol.head2.trk.p2.weight.norm()), 5), secs=round(time.time() - t0_, 3))

    def fg_record(FGR, update):
        """(2.2b) the update's "fight" block from its rollout (FGR) and its lesson (FG_ST)"""
        return fg_record_lever(FGR, update)
        c_ = np.asarray(FGR["cnt"], np.float64)
        dr_ = float(a.dmg_reward)
        OP = fightnet_.OPTS
        trips_ = {OP[k_]: dict(dealt=int(c_[k_]), own_picked=int(c_[4 + k_]), arrived=int(c_[20 + k_]), met=int(c_[24 + k_]), died=int(c_[28 + k_]),
                                timed_out=int(c_[32 + k_]), enemy_passed=int(c_[36 + k_]), league_dealt=int(c_[40 + k_])) for k_ in range(4)}
        for j_, k_ in enumerate(OP):
            T_ = trips_[k_]
            T_["attempted"] = int(c_[47 + j_])
            e_ = T_["arrived"] + T_["met"] + T_["died"] + T_["timed_out"]
            rch_ = T_["arrived"] + T_["met"] + (int(c_[55]) if k_ == "angle" else 0)    # (an angle trip that arrived and held to 4 s or death: reached)
            T_["reached_or_met"] = round(rch_ / e_, 4) if e_ else None
        trips_["angle"].update(arrived_trips=int(c_[52]), held_s_after_arrival=round(float(c_[53]) * 0.025, 1),
                               held_s_per_arrival=round(float(c_[53]) * 0.025 / max(1.0, float(c_[52])), 2), sighted_while_holding=int(c_[54]),
                               held_to_the_end=int(c_[55]))
        dl_ = sum(int(c_[k_]) for k_ in range(4))
        trips_["share"] = dict(attempted=int(sum(c_[47:51])), dealt=dl_, his_decisions=int(c_[51]),
                               practice_of_his_decisions=round(dl_ / max(1.0, float(c_[51])), 4),
                               dealt_by_kind={OP[k_]: round(int(c_[k_]) / max(1, dl_), 4) for k_ in range(4)})
        dmg_ = dict(practice=dict(dealt_s=round(c_[15] / dr_ / max(c_[17] * 0.025, 1e-9), 3), taken_s=round(-c_[16] / dr_ / max(c_[17] * 0.025, 1e-9), 3),
                                  seconds=round(c_[17] * 0.025, 1)),
                    own=dict(dealt_s=round(c_[18] / dr_ / max(c_[44] * 0.025, 1e-9), 3), taken_s=round(-c_[19] / dr_ / max(c_[44] * 0.025, 1e-9), 3),
                             seconds=round(c_[44] * 0.025, 1)))
        for k_ in ("practice", "own"):
            d_ = dmg_[k_]
            d_["dealt_per_taken"] = round(d_["dealt_s"] / d_["taken_s"], 3) if d_["taken_s"] > 0 else None
        live_ = (b_live > 0) & (b_w > 0)                         # (his decisions: the destination each won; the one list's sides)
        tg_ = torch.where(B_JL > 0, B_JP, b_act[..., I_HEAD]) if B_JL is not None else b_act[..., I_HEAD]
        cnt_ = torch.bincount(tg_[live_].long().clamp(0, ACTION_DIMS[I_HEAD] + 3), minlength=ACTION_DIMS[I_HEAD] + 4).double().cpu().numpy()
        names_ = list(getattr(E_, "INTENTS", [str(j_) for j_ in range(ACTION_DIMS[I_HEAD])])) + ["fight " + o_ for o_ in OP]
        tot_ = max(1.0, float(cnt_.sum()))
        jl_n = float(((B_JL > 0) & live_).sum()) if B_JL is not None else 0.0
        jf_n = float(((B_JL > 0) & live_ & (B_JP >= ACTION_DIMS[I_HEAD])).sum()) if B_JL is not None else 0.0
        en_pl = float(cnt_[int(E_.EN_INTENT)] + cnt_[int(E_.HOLD_INTENT):ACTION_DIMS[I_HEAD]].sum()) / tot_
        bias_ = None
        if FGR.get("lse") is not None and len(FGR["lse"]) and 0.0 < en_pl < 1.0:
            d_b = fightnet_.bias_for_share(FGR["lse"][:, 0].numpy(), FGR["lse"][:, 1].numpy(), en_pl)
            bias_ = round(float(d_b), 4) if d_b is not None else None
        ag_ = agg if isinstance(agg, dict) else {}
        pm_ = max(1e-9, float(c_[8]) / 2400.0)
        proj_ = {}
        for w_ in ("rl", "gl", "pg"):
            sh_, sv_, hi_ = float(ag_.get(w_ + "_shots", 0)), float(ag_.get(w_ + "_shots_vis", 0)), float(ag_.get(w_ + "_hits", 0))
            proj_[w_] = dict(fired_min_in_view=round(sv_ / pm_, 3), fired_min_out_of_view=round((sh_ - sv_) / pm_, 3), hits_min=round(hi_ / pm_, 3))
        nm_ = np.asarray(ag_.get("near_miss", np.zeros(6)), np.float64)
        wo_ = np.asarray(FGR["wout"], np.float64)
        wn_ = ["keep"] + list(getattr(E_, "WEAPONS", ()))
        wout_ = {(["none"] + list(OP))[k_] if k_ < 4 else str(k_): {wn_[j_]: round(float(wo_[k_, j_] / max(1.0, wo_[k_].sum())), 3) for j_ in range(1, wo_.shape[1])
                                                                 if wo_[k_, j_] > 0} for k_ in range(wo_.shape[0])}
        out_ = dict(played=dict(FGR["dials"], h2_wadd=float(H2_WADD_V[0]), gate=float(FGT_GATE_V[0]), bias_applied=FGT_BIAS_APPLIED[0]),
                    practice=trips_, damage=dmg_,
                    decisions=dict(n=int(tot_), share={names_[j_]: round(float(cnt_[j_]) / tot_, 4) for j_ in range(len(names_)) if cnt_[j_] > 0},
                                   enemy_and_places=round(en_pl, 4), list_decisions=int(jl_n),
                                   fight_side_wins=round(jf_n / jl_n, 4) if jl_n else None, item_side_wins=round(1.0 - jf_n / jl_n, 4) if jl_n else None,
                                   bias_for_share_delta=bias_, bias_now=round(float(FN.sbias), 4),
                                   bias_to_set=round(float(FN.sbias) + bias_, 4) if bias_ is not None else None),
                    seat_frames=dict(alive=int(c_[8]), **{OP[k_]: int(c_[9 + k_]) for k_ in range(4)}, practice=int(c_[13])),
                    near_miss=dict(bursts_near_unhurt=int(nm_[0]), paid=int(nm_[1]), f_sum=round(float(nm_[2]), 3), pay_sum=round(float(nm_[3]), 5),
                                   f_capped=round(float(nm_[4]), 3), projectiles_burst=int(nm_[5]), pay_his_seats=round(float(c_[45]), 5)),
                    projectiles=proj_, weapon_out_of_fights=wout_, nonfinite=int(c_[46]),
                    sizes_sums=(lambda z_: dict(items=round(z_[0] / max(1.0, z_[4]), 4), fight=round(z_[1] / max(1.0, z_[4]), 4),
                                                weapon_hands=round(z_[2] / max(1.0, z_[4]), 4), weapon_fight=round(z_[3] / max(1.0, z_[4]), 4)))(
                        np.asarray(FGR["sz"], np.float64)),
                    lesson=FG_ST[0], tracker_pass=(O22_ST[0] or {}).get("pass"), tracker=(O22_ST[0] or {}).get("tracker"))
        sz_ = (FG_ST[0] or {}).get("sizes") or {}
        out_["flags"] = [k_ for k_ in ("scores", "weapon", "l1", "l3") if float(sz_.get(k_, 0.0) or 0.0) > 40.0] +             [k_ for k_, v_ in out_["sizes_sums"].items() if v_ > 40.0]
        ws_ = (FG_ST[0] or {}).get("win_scale") or {}
        out_["win_scale_below_flat"] = [k_ for k_ in ("fight_ratio", "items_ratio") if ws_.get(k_) is not None and ws_[k_] < 1.0]
        return out_

    def trk22_save():
        """(2.2b) the tracker's Adam (its weights are the head's, in "model")"""
        with PLAN_LOCK:
            return copy.deepcopy(TRK_OPT.state_dict()) if TRK_OPT is not None else None

    TRK_IXD = {c_: list(E_.AUX_COLS).index(c_) for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")
               if c_ in E_.AUX_COLS}
    EB_EDGES = np.array([-75.0, -25.0, 25.0, 75.0])          # (2.2a, the attack readouts) the stack edge's bins: under -75, -75..-25, -25..25, 25..75, over 75
    EB_NAMES = ("<-75", "-75..-25", "-25..25", "25..75", ">75")

    def o22_edge_bin(o22, foe):
        """(2.2a) each seat's bin of his effective stack less the enemy's TRUE effective stack (effective: min(health + armor, 3 x health))"""
        h_, a_ = np.maximum(o22[:, 0], 0.0), np.maximum(o22[:, 1], 0.0)
        eff_ = np.minimum(h_ + a_, 3.0 * h_)
        return np.digitize(eff_ - eff_[foe], EB_EDGES).astype(np.int64)

    def o22_inputs(net_, sb_, x_, tok_, dox_):
        """(2.2a) at a keep reading, every seat: the desc outlooks' inputs (normalised, rounded at their source) and the tracker's readable
        outputs: the tracker on the brain's state and his inputs of this frame; the brain's chances of the enemy's weapons; the map sense (the
        rollout's copy) at each target's place and his own against where the brain believes the enemy"""
        desc22_.check_blank(dox_[0])                         # (the review: a blank description, the simulator without its map numbers: raise)
        tin_ = tracker_.inp(TRK_L, sb_, x_)
        h_ = net_.head2.trk.trunk(tin_)
        trr_ = tracker_.readable(net_.head2.trk.l3(h_))
        pfn_ = ((lambda g_: torch.sigmoid(net_.head2.trk.pass_logits(h_, torch.from_numpy(g_).to(dev))).float().cpu().numpy())
                if TRK_L.get("pass") else None)               # (2.2a: the odds the enemy passes each place, the tracker's scorer)
        eo_ = torch.sigmoid(net_.track(sb_)[:, desc22_.TRK_OWN].float())
        sr_, tr_ = desc22_.raw_inputs(DSC_L, dox_[0], dox_[1], dox_[2], dox_[3], dox_[4], eo_.cpu().numpy(), trr_.cpu().numpy(),
                                      np.asarray(tok_.P, np.float32), np.asarray(tok_.valid, bool), np.asarray(tok_.hand).argmax(1),
                                      mapsense_.torch_fwd(MS_ACT[0], dev), MS_L, MS_TAB, SEAT_MAP, pass_fn=pfn_)
        si_, tg_ = desc22_.inputs(DSC_L, torch.from_numpy(sr_).to(dev), torch.from_numpy(tr_).to(dev))
        return si_, tg_, trr_, tin_

    def o22_league_sit(onet_, sb_, x_, sit_, dox_):
        """(2.2a) a league network's own situation: its tracker's outputs in place of the learner's (the rest is the same seats' numbers)"""
        trr_ = tracker_.readable(onet_.head2.trk(tracker_.inp(TRK_L, sb_, x_)))
        c_ = [i_ for i_, n_ in enumerate(DSC_L["sit"]) if n_.startswith("trk ")]
        N_ = DSC_L["norm"]
        mu_ = torch.as_tensor([N_["sit_mean"][i_] for i_ in c_], dtype=torch.float32, device=dev)
        sd_ = torch.as_tensor([N_["sit_sd"][i_] for i_ in c_], dtype=torch.float32, device=dev)
        out_ = sit_.clone()
        out_[:, c_] = ((trr_.float() - mu_) / sd_).half().float()
        return out_

    def o22_tracker_rows(g0, b_aux_, b_done_, T_, IX):
        """(2.2a, the rollout's end) this rollout's frames into the history; the near rows whose 10 s window closed in it (labels from the
        history, the stack's truth kept with the row); the in-control rows whose label came in (the brain's state from the control ring, his
        columns from the tracker's own); the in-control truths of the near rows' frames, for the split"""
        H_ = TRK_HIST[0]
        W_ = int(TRK_L["width"])
        foe_ = torch.from_numpy(np.arange(N) ^ 1)
        dn_ = (b_done_[:T_].cpu() > 0)
        died_ = b_aux_[1:T_ + 1, :, IX["died"]].float() > 0.5
        con_ = b_aux_[1:T_ + 1, :, IX["en_in_view"]].float() > 0.5
        ev_ = died_.to(torch.uint8) | (died_[:, foe_].to(torch.uint8) << 1) | (con_.to(torch.uint8) << 2) | ((dn_ & ~died_).to(torch.uint8) << 3)
        fo_ = torch.stack([b_aux_[:T_, :, IX["fo_win"]], b_aux_[:T_, :, IX["fo_lose"]]], -1).float().round().clamp(-1, 1).to(torch.int8)
        ct_ = b_aux_[:T_, :, IX["ctl_lab"]].half()
        for t_ in range(T_):
            H_.put(g0 + t_, ev_[t_], fo_[t_], ct_[t_])
        hn_ = int(TRK_L["h_near"])
        X_, Y_, M_, RU_, SE_, Q_, I_ = [], [], [], [], [], [], []
        for q_ in range(g0 - hn_, g0 + T_ - hn_):
            if not TRK_RING[0].kept(q_) or q_ < 0 or not H_.has(q_, q_ + hn_):
                continue
            row_ = TRK_RING[0].get(q_)
            if row_ is None:
                continue
            row_ = row_.float()
            yb_, mb_ = tracker_.near_labels(H_, q_, TRK_L["win_f"], int(TRK_L["fight_d"]))
            me_al_, en_al_ = row_[:, W_ + 5] > 0.5, row_[:, W_ + 6] > 0.5
            y_ = torch.zeros(N, len(tracker_.OUTS))
            m_ = torch.zeros(N, len(tracker_.OUTS), dtype=torch.bool)
            y_[:, :tracker_.NB] = yb_
            m_[:, :tracker_.NB] = mb_ & me_al_[:, None]
            y_[:, tracker_.ENH] = row_[:, W_:W_ + 1]
            y_[:, tracker_.ENA] = row_[:, W_ + 1:W_ + 2]
            m_[:, tracker_.ENH] = (me_al_ & en_al_)[:, None]
            m_[:, tracker_.ENA] = (me_al_ & en_al_)[:, None]
            k_ = m_.any(1)
            if not bool(k_.any()):
                continue
            X_.append(row_[k_, :W_].half())
            Y_.append(y_[k_])
            M_.append(m_[k_])
            RU_.append(row_[k_, W_ + 2:W_ + 4])
            SE_.append(row_[k_, W_ + 4])
            Q_.append(torch.full((int(k_.sum()),), q_, dtype=torch.long))
            I_.append(torch.nonzero(k_, as_tuple=True)[0])
        nb_ = dict(X=torch.cat(X_), Y=torch.cat(Y_), M=torch.cat(M_), rule=torch.cat(RU_), seen=torch.cat(SE_), q=torch.cat(Q_), i=torch.cat(I_)) if X_ else None
        cd_ = int(TRK_L["ctl_d"])
        XC_, YC_, MC_ = [], [], []
        ctt_ = {}
        for t_ in range(T_):
            g_ = g0 + t_ - cd_
            if g_ < 0:
                continue
            if TRK_RING[0].kept(g_):
                ctt_[g_] = b_aux_[t_, :, IX["ctl_lab"]].half().clone()
            oc_ = TRKC_RING[0].get(g_)
            br_ = CTL_RING[0].get(g_) if CTL_RING[0] is not None else None
            if oc_ is None or br_ is None:
                continue
            yc_ = torch.stack([b_aux_[t_, :, IX[c_]] for c_ in ("ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")], -1).float()
            k_ = (yc_ >= 0).any(1)
            if not bool(k_.any()):
                continue
            y_ = torch.zeros(N, len(tracker_.OUTS))
            m_ = torch.zeros(N, len(tracker_.OUTS), dtype=torch.bool)
            y_[:, tracker_.CTL] = yc_.clamp(min=0.0)
            m_[:, tracker_.CTL] = yc_ >= 0
            XC_.append(torch.cat([br_[k_, :int(TRK_L["bel"])].float(), oc_[k_].float()], 1).half())
            YC_.append(y_[k_])
            MC_.append(m_[k_])
        cb_ = dict(X=torch.cat(XC_), Y=torch.cat(YC_), M=torch.cat(MC_)) if XC_ else None
        return nb_, cb_, ctt_

    def o22_part(name):
        """(the review) a failure in one of 2.2a's lessons: an out-of-memory turns that part off alone (MAJOR, named); anything else turns
        2.2a's silent parts off (o22_fail). Never the built outlook, never the run"""
        e_ = sys.exc_info()[1]
        if isinstance(e_, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e_).lower():
            O22_PARTOFF.add(name)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print("MAJOR PROBLEM: OUT OF MEMORY in 2.2a's {}: that part is OFF for the rest of the run (the others go on): {}".format(name, str(e_)[:300]),
                  flush=True)
        else:
            o22_fail()

    def o22_learn(R, T_o, I_o, S_o, G_o, B_o, D_o, TR_o, C_o, Zp_, Zn_, OK_o, FZp_, FZn_, FM_o, out_now, b_done_, T_):
        """(2.2a, the learner) the desc outlooks (scored before, then each its lesson, one after another; their rows stay on the host and go to
        the card a minibatch at a time), the head's second value, the attack readouts. A desc lesson that cannot run is recorded with its reason"""
        t0_ = time.time()
        st_ = O22_ST[0]
        rw_ = R.get("o22_rows")
        EN_ = int(E_.EN_INTENT)
        pick_ = int((OUT_ST[0] or {}).get("pick") or 0)
        st_["desc"] = {}
        eb_ = None
        if rw_ is None:
            st_["desc_skipped"] = "no desc rows from the rollout ({})".format("its rows failed" if (R.get("o22") or {}).get("rows_failed") else "none made")
        elif len(rw_["sit"]) != len(G_o):
            st_["desc_skipped"] = "the desc rows ({}) do not line up with the outlook's ({})".format(len(rw_["sit"]), len(G_o))
        else:
            SIT_, TGT_ = rw_["sit"], rw_["tgt"]                  # (host, half precision)
            okd_ = rw_["ok"].bool()
            eb_ = rw_["eb"].long()
            G_c, D_c, B_c, Zp_c = G_o.cpu(), D_o.cpu(), B_o.cpu(), Zp_.cpu()
            OKd_c = OK_o.cpu() & okd_[:, None]
            FMd_c = (FM_o.cpu() & okd_[:, None]) if FM_o is not None else None
            FZp_c = FZp_.cpu() if FZp_ is not None else None
            ctrl_c = C_o.cpu() if bool((OUT_ST[0] or {}).get("ctrl")) else None
            trial_c = TR_o.cpu() if bool(TR_o.any()) else None
            OKd_ = OKd_c.to(dev)
            FMd_ = FMd_c.to(dev) if FMd_c is not None else None
            for sib_ in DSC_L["sibs"]:
                if PART_DESC.format(sib_) in O22_PARTOFF:
                    st_["desc"][sib_] = dict(off="out of memory earlier")
                    continue
                try:
                    with torch.no_grad():
                        od_, fd_ = [], []
                        for i_ in range(0, len(S_o), 4096):
                            o1_, f1_ = desc22_.forward(pol.head2.dsc, DSC_L, sib_, S_o[i_:i_ + 4096], SIT_[i_:i_ + 4096].to(dev), TGT_[i_:i_ + 4096].to(dev))
                            od_.append(o1_.cpu())
                            fd_.append(f1_.cpu())
                        od_, fd_ = torch.cat(od_), torch.cat(fd_)
                        ro_ = outlook_.readouts(od_, G_c, Zp_c, OKd_c, dec=D_c, ctrl=ctrl_c, trial=trial_c, base=B_c, clip=float(DSC_L["clip"]))
                        rf_ = outlook_.facts_readouts(fd_, G_c, FZp_c, FMd_c, dec=D_c) if FZp_c is not None else None
                        if sib_ == "desc":
                            st_["atk_desc"] = o22_atk_out(od_, pick_, EN_, eb_)
                        od_ = fd_ = None
                    with PLAN_LOCK, torch.enable_grad():
                        l_ = outlook_.learn2(list(pol.head2.dsc[sib_].parameters()), DSC_OPT[sib_],
                                             lambda j_, s__=sib_: desc22_.forward(pol.head2.dsc, DSC_L, s__, S_o[j_.to(dev)], SIT_[j_].to(dev), TGT_[j_].to(dev)),
                                             len(G_o), G_o, Zn_, OKd_, FZn_, FMd_, epochs=2, mb=4096, gen=DSC_GEN, clip=1.0, decay=H2_L2_[0],
                                             decay_w=[pol.head2.dsc[sib_].l3.weight])
                    st_["desc"][sib_] = dict(kind={k_: ro_[i_] for i_, k_ in enumerate(DSC_L["kinds"])}, facts=rf_,
                                             loss=round(l_, 5) if l_ is not None else None, rows=int(okd_.sum()),
                                             l3=round(float(pol.head2.dsc[sib_].l3.weight.norm()), 5))
                except Exception:
                    st_["desc"][sib_] = dict(off="failed")
                    o22_part(PART_DESC.format(sib_))
                    if O22_OFF[0]:
                        raise
                finally:
                    for p_ in pol.head2.dsc[sib_].parameters():
                        p_.grad = None
            SIT_ = TGT_ = OKd_ = FMd_ = None
            if "desc" not in st_["desc"] or "kind" not in st_["desc"].get("desc", {}):
                st_["desc_skipped"] = "the desc sibling's lesson did not run ({})".format(st_["desc"].get("desc"))
        if eb_ is not None:
            st_["atk_built"] = o22_atk_out(out_now.cpu() if out_now is not None else None, pick_, EN_, eb_) if out_now is not None else None
        bowi_, bvwi_ = R.get("b_owi"), R.get("b_vwi")             # the head's second value: the return of the win chance with the items
        if bowi_ is not None and bvwi_ is not None and PART_VW not in O22_PARTOFF:
            try:
                _, rw2_ = head2_.gae(bowi_, bvwi_, b_done_[:T_].float(), float(H2L["gamma"]), a.head2_lam)
                with PLAN_LOCK, torch.enable_grad():
                    l0_, l1_ = outlook_.value_learn(pol.head2.vw, VW_OPT, S_o, rw2_[T_o, I_o].detach(), epochs=2, mb=4096, gen=DSC_GEN)
                yv_ = rw2_[T_o, I_o].double()
                st_["vw"] = dict(loss_before=round(l0_, 6) if l0_ is not None else None, loss_after=round(l1_, 6) if l1_ is not None else None,
                                 ret_mean=round(float(yv_.mean()), 5), ret_sd=round(float(yv_.std()), 5), l2=round(float(pol.head2.vw.l2.weight.norm()), 5))
            except Exception:
                o22_part(PART_VW)
                if O22_OFF[0]:
                    raise
            finally:
                for p_ in pol.head2.vw.parameters():
                    p_.grad = None
        st_["secs_outlooks"] = round(time.time() - t0_, 3)

    def o22_pass_learn(R, T_o, I_o, C_o, b_aux_, b_done_, T_):
        """(2.2a, the owner's go of 11-16) the tracker's odds the enemy passes each place, on the outlook's rows: labels by sim/passodds.py's rule
        from the rollout's truth (the enemy within 192 across and 128 up or down at the reading's frame or within 1, 2, 4 s), the places items
        and holding places there; scored before (all; the enemy in view / out of view; in control / out by his own readout at the head's tick),
        then one pass of the lesson with the tracker's Adam (its trunk and its scorer: nothing into the brain)"""
        t0_ = time.time()
        st_ = O22_ST[0]
        rw_ = R.get("o22_rows")
        if rw_ is None or "tin" not in rw_ or len(rw_["tin"]) != len(T_o):
            st_["pass"] = dict(skipped="no rows from the rollout" if rw_ is None or "tin" not in rw_ else "the rows do not line up")
            return
        cn_ = ("x", "y", "z", "yaw", "en_fwd", "en_left", "en_up", "frag", "fragged", "trk_on", "en_in_view")
        C = {c_: k_ for k_, c_ in enumerate(cn_)}                # (only these columns of the truth, at full precision: [T + 1, N, 11])
        ax_ = b_aux_[:T_ + 1][..., [list(E_.AUX_COLS).index(c_) for c_ in cn_]].float()
        ew_ = tracker_.enemy_world(ax_, C)
        ev_ = (ax_[..., C["frag"]] > 0.5) | (ax_[..., C["fragged"]] > 0.5)
        on_ = ax_[..., C["trk_on"]] > 0.5
        rt_, ri_ = T_o.cpu().long(), I_o.cpu().long()
        okr_ = rw_["ok"].bool()
        G19_ = rw_["tgt"][..., :desc22_.N_ORDER]
        pk_ = (G19_[..., 0].float() > -0.5) & torch.isin(torch.arange(G19_.shape[1]), torch.tensor(tracker_.PASS_TARGETS))[None, :] & okr_[:, None]
        Y_, M_ = tracker_.pass_labels_rows(ew_, b_done_[:T_].cpu(), ev_, on_, rt_, ri_, rw_["pts"].float(), T_)
        Mq_ = pk_[..., None].float() * M_[:, None, :]                         # [R, P, 3]: the questions that count
        acc_ = tracker_.PassAcc()
        P_ = []
        with torch.no_grad():
            for i_ in range(0, len(rt_), 8192):
                h_ = pol.head2.trk.trunk(rw_["tin"][i_:i_ + 8192].to(dev))
                P_.append(torch.sigmoid(pol.head2.trk.pass_logits(h_, G19_[i_:i_ + 8192].to(dev))).float().cpu())
        P_ = torch.cat(P_) if P_ else torch.zeros(0, G19_.shape[1], 3)
        inv_ = ax_[rt_, ri_, C["en_in_view"]] > 0.5
        ctl_ = C_o.cpu().bool()
        t_r = time.time()
        for sp_, sel_ in (("all", torch.ones(len(rt_), dtype=torch.bool)), ("in_view", inv_), ("out_view", ~inv_), ("in_ctl", ctl_), ("out_ctl", ~ctl_)):
            for h_ in range(3):
                q_ = (Mq_[sel_][..., h_] > 0.5)
                if bool(q_.any()):
                    acc_.add_h(sp_, h_, P_[sel_][..., h_][q_].numpy(), Y_[sel_][..., h_][q_].numpy())   # (capped: PassAcc's cap)
        secs_r = round(time.time() - t_r, 3)
        l_ = None
        hz_ = H2FZ is not None and H2FZ.own_adam_frozen("trk.")         # (2.2b restart) the item picker held: scored, not taught
        with PLAN_LOCK, torch.enable_grad():
            for g_ in TRK_OPT.param_groups:
                g_["lr"] = float(a.out22_lr)
            pm_ = torch.randperm(len(rt_), generator=TRK_GEN)
            for i_ in (range(0, len(rt_), 4096) if not hz_ else ()):
                j_ = pm_[i_:i_ + 4096]
                mq_ = Mq_[j_].to(dev)
                if float(mq_.sum()) == 0:
                    continue
                lg_ = pol.head2.trk.pass_logits(pol.head2.trk.trunk(rw_["tin"][j_].to(dev)), G19_[j_].to(dev))
                ls_ = (torch.nn.functional.binary_cross_entropy_with_logits(lg_.float(), Y_[j_].to(dev), reduction="none") * mq_).sum() / mq_.sum()
                TRK_OPT.zero_grad(set_to_none=True)
                ls_.backward()
                torch.nn.utils.clip_grad_norm_(pol.head2.trk.parameters(), 1.0)
                TRK_OPT.step()
                l_ = float(ls_)
        for p_ in pol.head2.trk.parameters():
            p_.grad = None
        t_r = time.time()
        rec_p = acc_.record()
        secs_r = round(secs_r + time.time() - t_r, 3)
        st_["pass"] = dict(rec_p, rows=int(len(rt_)), questions=int(Mq_.sum()), loss=round(l_, 5) if l_ is not None else None, secs_readouts=secs_r,
                           p2=round(float(pol.head2.trk.p2.weight.norm()), 5), secs=round(time.time() - t0_, 3))

    def o22_atk_out(o_, pick_, EN_, eb_):
        """(2.2a, the attack readout 2) the played kind's centred outlook of the enemy target, by the stack edge's bin"""
        z_ = outlook_.zed(o_[:, pick_].float(), float(OUT_L["clip"]))[:, EN_].double()
        eb_ = eb_.to(z_.device)
        n_ = torch.bincount(eb_, minlength=5)[:5].double()
        s_ = torch.zeros(5, dtype=torch.float64, device=z_.device).index_add_(0, eb_, z_)
        return {EB_NAMES[k_]: (round(float(s_[k_] / n_[k_]), 4) if float(n_[k_]) > 0 else None) for k_ in range(5)}

    def o22_tracker_learn(R):
        """(2.2a, the learner) the tracker's rows scored (prequential), the near rows held until their in-control truth comes in (the split),
        then its lesson"""
        t0_ = time.time()
        st_ = O22_ST[0] if O22_ST[0] is not None else {}
        nb_, cb_, ct_ = R.get("trk_nb"), R.get("trk_cb"), R.get("trk_ct")
        acc_ = tracker_.Acc()
        if ct_:
            TRK_CTLT.update(ct_)
        Xs_, Ys_, Ms_ = [], [], []

        def add_q(split_, P_, Y_, M_, RU_, SE_):
            for wh_, c_, sl_ in (("health", 0, tracker_.ENH), ("armor", 1, tracker_.ENA)):
                m_ = M_[:, sl_.start]
                if bool(m_.any()):
                    acc_.add_q(split_, wh_, P_[m_][:, sl_].numpy(), Y_[m_, sl_.start].numpy(), RU_[m_, c_].numpy(), SE_[m_].numpy())
        if nb_ is not None:
            P_ = tracker_.predict(pol.head2.trk, nb_["X"], dev)
            acc_.add_b("all", P_[:, :tracker_.NB].numpy(), nb_["Y"][:, :tracker_.NB].numpy(), nb_["M"][:, :tracker_.NB].numpy())
            add_q("all", P_, nb_["Y"], nb_["M"], nb_["rule"], nb_["seen"])
            for q_ in torch.unique(nb_["q"]).tolist():
                s_ = nb_["q"] == q_
                TRK_PEND[int(q_)] = dict(i=nb_["i"][s_], P=P_[s_].half(), Y=nb_["Y"][s_].half(), M=nb_["M"][s_], rule=nb_["rule"][s_].half(),
                                         seen=nb_["seen"][s_].half())     # (held until the in-control truth comes in: half precision, a readout)
            Xs_.append(nb_["X"])
            Ys_.append(nb_["Y"])
            Ms_.append(nb_["M"])
        if cb_ is not None:
            P_ = tracker_.predict(pol.head2.trk, cb_["X"], dev)
            acc_.add_b("all", P_[:, :tracker_.NB].numpy(), cb_["Y"][:, :tracker_.NB].numpy(), cb_["M"][:, :tracker_.NB].numpy())
            kn_ = cb_["M"][:, 0]
            for sp_, m_ in (("in", kn_ & (cb_["Y"][:, 0] > 0.5)), ("out", kn_ & (cb_["Y"][:, 0] < 0.5))):
                acc_.add_b(sp_, P_[m_, :tracker_.NB].numpy(), cb_["Y"][m_, :tracker_.NB].numpy(), cb_["M"][m_, :tracker_.NB].numpy())
            Xs_.append(cb_["X"])
            Ys_.append(cb_["Y"])
            Ms_.append(cb_["M"])
        res_, gone_ = 0, 0
        top_ = max(TRK_CTLT) if TRK_CTLT else None
        for q_ in sorted(TRK_PEND):
            pd_ = TRK_PEND[q_]
            if q_ in TRK_CTLT:
                lab_ = TRK_CTLT[q_][pd_["i"]].float()
                kn_ = lab_ >= 0
                for sp_, m_ in (("in", kn_ & (lab_ > 0.5)), ("out", kn_ & (lab_ < 0.5))):
                    if bool(m_.any()):
                        acc_.add_b(sp_, pd_["P"][m_, :tracker_.NB].float().numpy(), pd_["Y"][m_, :tracker_.NB].float().numpy(), pd_["M"][m_, :tracker_.NB].numpy())
                        add_q(sp_, pd_["P"][m_].float(), pd_["Y"][m_].float(), pd_["M"][m_], pd_["rule"][m_].float(), pd_["seen"][m_].float())
                del TRK_PEND[q_]
                res_ += 1
            elif top_ is not None and q_ < top_ - 2 * T:
                del TRK_PEND[q_]
                gone_ += 1
        lo_ = min(TRK_PEND) if TRK_PEND else (top_ + 1 if top_ is not None else None)
        for g_ in [g_ for g_ in TRK_CTLT if lo_ is not None and g_ < lo_]:
            del TRK_CTLT[g_]
        loss_ = None
        if Xs_ and (H2FZ is None or not H2FZ.own_adam_frozen("trk.")):   # (2.2b restart) held: scored above, not taught
            with PLAN_LOCK:
                loss_ = tracker_.learn(pol.head2.trk, TRK_OPT, torch.cat(Xs_), torch.cat(Ys_), torch.cat(Ms_), a.out22_lr, dev, TRK_GEN)
            for p_ in pol.head2.trk.parameters():
                p_.grad = None
        st_["tracker"] = dict(acc_.record(), rows_near=int(len(nb_["X"])) if nb_ is not None else 0, rows_ctl=int(len(cb_["X"])) if cb_ is not None else 0,
                              pending=len(TRK_PEND), split_resolved=res_, split_dropped=gone_, loss=round(loss_, 5) if loss_ is not None else None,
                              l3=round(float(pol.head2.trk.l3.weight.norm()), 5), secs=round(time.time() - t0_, 3))
        O22_ST[0] = st_
    KEEPQ_GV = [0.0]                                         # (2.1) its quiet layer's share of his quiet seconds (live KEEPQ_G)
    CMB_GV, FADD_V = [0.0], [0.0]                            # (1.7) the combat order's share (live CMB_G), the fire push's add (live FADD)
    PADD_V = [0.0]                                           # (1.7) the pointer's adds on the targets and the way (live PADD)
    HB_ACC = [None]                                          # (1.5a, part C) the last rollout's habit counts: [kind, league frames / his frags / its frags]
    H2HS_ON, H2_HS = False, [1.0]                            # (2.4a) Stage 2 H2_HSCALE: mix=1-hscale, add=hscale
    if H2:
        H2S, H2O = head2_.State(N, H2L, dev), head2_.State(N, H2L, dev)
        if KEEP:                                             # (1.4c) the keep choice's draws: a stream of their own (his play's untouched)
            KGEN = torch.Generator(device=dev)
            KGEN.manual_seed(1414)
        H2_G[0] = float(a.head2_gate)
        with torch.no_grad():
            pol.head2.gate.fill_(min(H2_G[0], a.head2_cap))
        H2_G[0] = float(pol.head2.gate)
        with torch.no_grad():                                # (b1.4a) the mix: the network's own unless set; live H2_MIX
            pass
        H2_M[0] = float(pol.head2.mix)
        if HELD:                                             # (2.1c) the held draw's share: the file's own unless set; live HELD_G; its own stream
            with torch.no_grad():
                pol.head2.held_g.fill_(min(1.0, float(a.held_g)))
            HELD_GV[0] = float(pol.head2.held_g)
            HGEN = torch.Generator(device=dev)
            HGEN.manual_seed(2121)
            print("held draw (2.1c): share {:.4f} of his trips (the rest: the lock rule, INTENT_HOLD)".format(HELD_GV[0]), flush=True)
        if KEEP:                                             # (1.4c) the keep choice's share: the file's own unless set; live KEEP_G
            with torch.no_grad():
                pass
            KEEP_GV[0] = float(pol.head2.keep_g)
            print("keep choice: share {:.4f} of his readings not forced (the rest: the lock rule, INTENT_HOLD)".format(KEEP_GV[0]), flush=True)
        if KQ:                                               # (2.1) the quiet layer's share: the file's own unless set; live KEEPQ_G
            with torch.no_grad():
                pass
            KEEPQ_GV[0] = float(pol.head2.keepq_g)
            print("keep choice (2.1, KEEP_ZONE): the zone layer in contact and arrived; in quiet its quiet layer at share {:.4f} of the keep "
                  "choice's seconds (the rest: the lock rule); its weights {} bias {:.3f}".format(
                      KEEPQ_GV[0], [round(float(x_), 3) for x_ in pol.head2.keepq.weight[0]], float(pol.head2.keepq.bias)), flush=True)
        if CMB:                                              # (1.7) the combat order's share: the file's own unless set; live CMB_G
            with torch.no_grad():
                pass
            CMB_GV[0] = float(pol.head2.cmb_g)
            with torch.no_grad():
                pass
            PADD_V[0] = float(pol.head2.padd)
            print("combat order (1.7): asked at a share {:.4f} of his readings ({}); the pointer's adds on the targets and the way x {:.4f}; "
                  "the kinds' bias {}, |op_v| {:.4g}".format(CMB_GV[0], ", ".join(head2_.CMB_KINDS), PADD_V[0],
                                                            [round(float(x_), 3) for x_ in pol.head2.ok_c.bias], float(pol.head2.op_v.weight.norm())), flush=True)
        if FIRE:                                             # (1.7) the fire push's add: the file's own unless set; live FADD
            with torch.no_grad():
                pass
            FADD_V[0] = float(pol.head2.fadd)
            print("fire push (1.7): the head's 2 fire scores x {:.4f} on the fire key's".format(FADD_V[0]), flush=True)
        H2HS_ON = a.h2_hscale >= 0.0
        if H2HS_ON:
            assert H2_M[0] == 0.0 or abs(float(pol.head2.mix) + float(pol.head2.add) - 1.0) < 1e-4, \
                "--head2-add with --h2-hscale: mix + add must equal 1"
            H2_HS[0] = (min(1.0, max(0.0, 1.0 - float(pol.head2.mix)))
                        if (a.resume and os.path.exists(os.path.join(out, "policy.pt")) and float(pol.head2.mix) > 0.0)
                        else min(1.0, max(0.0, float(a.h2_hscale))))
            with torch.no_grad():
                pol.head2.mix.fill_(1.0 - H2_HS[0])
                pol.head2.add.fill_(H2_HS[0])
            H2_M[0] = float(pol.head2.mix)
        else:
            assert H2_M[0] == 0.0, "--head2-add with a mix above 0: not built"
            with torch.no_grad():
                pol.head2.add.fill_(1.0)
        print("head2: add {:.4f} (mix {:.4f}): his target logits = mix x head2_raw + add x hands_rows (|target| {:.4g}); the target's gradient "
              "split by c = --head2-pg x live H2_PG: the hands' term 1 - c, the head's own c".format(
                  float(pol.head2.add), H2_M[0], float(pol.head2.target.weight.abs().sum())), flush=True)
        print("head2: mix {:.4f} (his target choice: (1 - mix) x the hands' + mix x the head's own where it has a state; live H2_MIX)".format(H2_M[0]), flush=True)
        H2_T0 = float(elapsed0)
        print("head2: gate {:.4f} now{}; lr x {}, its lesson x {}, value x {}, the plan's gradient into it x {}; ticks: u at half precision on "
              "the host ({:.2f} GB a rollout)".format(H2_G[0], " (held: --head2-open 0)",
              a.head2_lr_scale, a.head2_pg, a.head2_v, a.head2_plan_grad, (a.steps // BK) * N * head2_.u_width(H2L) * 2 / 1e9), flush=True)
    HS = HS_O = RINGH = None                                 # (--head) the head's state of his seats and of the league's, its ring
    HD_K = HD_J = 0
    HD_WG = HD_WB = -1                                       # (--head) the win label's columns in info["aux"] (-1: none: never taught)
    if HEADL:
        HD_K = int(HEADL["every"])
        HD_J = a.steps // HD_K
        HS, HS_O = head_.State(N, HEADL, dev), head_.State(N, HEADL, dev)
        if HEADL["ring"] > 0:
            RINGH = head_.Ring(N, HEADL, HD_J, dev)
            print("head: a ring of {} ticks x {} players x {} inputs at half precision on the host ({:.2f} GB)".format(
                RINGH.cap, N, head_.u_width(HEADL), RINGH.u.numel() * 2 / 1e9), flush=True)
        print("head: its store {} players x {} slots x {} on the {} ({:.2f} GB a state, two states)".format(
            N, HEADL["slots"], HEADL["slot"], dev.type, HS.slots.numel() * HS.slots.element_size() / 1e9), flush=True)
        AC_ = tuple(getattr(E_, "AUX_COLS", ()) or ())
        HE_ = bool(getattr(E_, "HEAD_EVENTS", False))
        print("head: events {}; the win head's labels {}".format(
            "ZEROS (the simulator {} has HEAD_EVENTS off or none)".format(a.env),
            "from info['aux'] win_game / win_band (columns {}, {})".format(HD_WG, HD_WB) if HD_WG >= 0 else "NONE: never taught"), flush=True)
        print("head: lr x {}, values x {}, win x {} (true bands x {})".format(a.head_lr_scale, a.head_v, a.head_win, a.head_win_true), flush=True)

    def head_events():
        """(--head) the simulators' events of the head's tick about to come [N, ev] (zeros from a simulator without them)"""
        for p in pipes:
            p.send(("head_events", None))
        evs_ = []
        for w_, p in enumerate(pipes):
            r_ = p.recv()
            n_ = int(w_off[w_ + 1] - w_off[w_])
            evs_.append(np.zeros((n_, HEADL["ev"]), np.float32) if r_ is None else np.asarray(r_, np.float32).reshape(n_, HEADL["ev"]))
        return torch.from_numpy(np.concatenate(evs_)).to(dev)
    scr = torch.zeros(N, device=dev)                                   # scripted players (not trained on)

    T = a.steps
    b_hand = None     # (--hand-teach) the target of the weapon
    B_HAND = b_hand
    #                                                                  output on that frame (zeros: no label)
    gamma, lam, clip, ent_coef = a.gamma, a.lam, 0.2, a.ent_coef
    ent_heads = ([float(x) for x in a.ent_heads.split(",")])
    ent_heads += [1.0] * (len(ACTION_DIMS) - len(ent_heads))
    t_start, total, update = time.time(), 0, 0
    dump = []
    try:                                                                 # (2.2b restart) the run's updates done before this process: metrics.jsonl's
        with open(os.path.join(out, "metrics.jsonl"), encoding="utf-8") as f_:    # lines (a --resume restarts `update` at 1; the run's own
            UPD_DONE0 = sum(1 for x_ in f_ if x_.strip())                # windows count from the run's start)
    except OSError:
        UPD_DONE0 = 0
    H2FZ = h2frz_.Freeze(pol.head2, window=a.h2_choice_warm, done0=UPD_DONE0, freeze=bool(a.h2_freeze), wfreeze=bool(a.h2_wsc_freeze),
                         seed=4057) if (H2 and (a.h2_freeze or a.h2_wsc_freeze)) else None
    if H2FZ is not None:
        print(H2FZ.describe(), flush=True)
    log = open(os.path.join(out, "metrics.jsonl"), "a")
    print("recurrent self-play on {}: {} players, {} weights, device {}, {} min".format(
        a.map, N, sum(p.numel() for p in pol.parameters()), dev, a.minutes), flush=True)
    fade0 = a.fade_start             # the minute of training the teachers' fades count from
    GATE_M = None                                                        # (--gate-open) the tokens whose gate is below zero in the network
    DEAD_ROWS = []
    if pol.attn is not None and getattr(pol.attn, "gate", None) is not None:   # he starts from: the ones the opening is for
        GATE_M = pol.attn.gate < 0
        r_d_ = 0
        for k_ in ATT["kinds"]:
            nr_d_ = len(k_["idx"])
            if k_["name"] in ("emerge", "prefire"):
                DEAD_ROWS.extend(range(r_d_, r_d_ + nr_d_))
            r_d_ += nr_d_
        if DEAD_ROWS:
            GATE_M[DEAD_ROWS] = False
    DEAD_ROWS_T = torch.tensor(DEAD_ROWS, dtype=torch.long, device=dev) if DEAD_ROWS else None
    ORD_M, ORD_GV = None, [None]                                         # (1.7) the order's token (kind "order"): its gate by live ORD_GATE
    if GATE_M is not None and any(k_["name"] == "order" for k_ in ATT["kinds"]):
        ORD_M = torch.zeros_like(GATE_M)
        r_ = 0
        for k_ in ATT["kinds"]:
            if k_["name"] == "order":
                ORD_M[r_:r_ + len(k_["idx"])] = True
            r_ += len(k_["idx"])
        GATE_M = GATE_M & ~ORD_M                                         # (--gate-open's line never opens it: 1.6a's command carries one, long done)
        print("the order's token (1.7): gate {:.2f} now (live ORD_GATE opens it, never lowered; --gate-open leaves it)".format(
            float(pol.attn.gate[ORD_M].max())), flush=True)
    INSG_M, INSG_V = None, [None]                                        # (2.1a) the instruction's token (kind "instr"): its gate by live INS_GATE alone
    if GATE_M is not None and any(k_["name"] == "instr" for k_ in ATT["kinds"]):
        INSG_M = torch.zeros_like(GATE_M)
        r_ = 0
        for k_ in ATT["kinds"]:
            if k_["name"] == "instr":
                INSG_M[r_:r_ + len(k_["idx"])] = True
            r_ += len(k_["idx"])
        GATE_M = GATE_M & ~INSG_M                                        # (--gate-open's line never opens it, nor the others with it)
        print("the instruction's token (2.1a): gate {:.2f} now (live INS_GATE opens it, never lowered; --gate-open leaves it)".format(
            float(pol.attn.gate[INSG_M].max())), flush=True)
    FGTK_M = None                                                        # (2.2b) the hands' new token (kind "fight22"): its gate by live FGT_GATE alone
    if GATE_M is not None and any(k_["name"] == "fight22" for k_ in ATT["kinds"]):
        FGTK_M = torch.zeros_like(GATE_M)
        r_ = 0
        for k_ in ATT["kinds"]:
            if k_["name"] == "fight22":
                FGTK_M[r_:r_ + len(k_["idx"])] = True
            r_ += len(k_["idx"])
        GATE_M = GATE_M & ~FGTK_M                                        # (--gate-open's line never opens it)
        print("the hands' fight token (2.2b): gate {:.2f} now (live FGT_GATE: from it, both ways)".format(float(pol.attn.gate[FGTK_M].max())), flush=True)
    DGT_M = None                                                         # (2.0d) the dodge token (kind "dodge"): its gate follows the simulator's
    if GATE_M is not None and any(k_["name"] == "dodge" for k_ in ATT["kinds"]):   # live DODGE_G (the columns' own gate): log(DODGE_G), shut (left
        DGT_M = torch.zeros_like(GATE_M)                                 # out) at 0; both ways, as the dial goes
        r_ = 0
        for k_ in ATT["kinds"]:
            if k_["name"] == "dodge":
                DGT_M[r_:r_ + len(k_["idx"])] = True
            r_ += len(k_["idx"])
        GATE_M = GATE_M & ~DGT_M                                         # (--gate-open's line never opens it)
        print("the dodge token (2.0d): gate {:.2f} now (follows live DODGE_G = {:g}: log of it, shut at 0)".format(
            float(pol.attn.gate[DGT_M].max()), float(E_.DODGE_G)), flush=True)
    WAY_STORE = {}                                                       # (WAYS) his trips between two places: {map: {(from, to): [paths]}}
    WAY_KEEP, WAY_MIN = 50, int(os.environ.get("WAY_TRIPS_MIN") or 30)   # ... the newest kept a pair; a pair counts from this many
    MAP_KEYS = ("players", "visible", "frags", "suicides", "pick_wp", "pick_mega", "pick_ra", "pick_ar", "stack_frames",
                "stack_bare", "stack_big", "stack_over", "first_wp", "fire_frames", "play_frames",
                "jump_tries", "jump_over", "jump_short", "jump_far", "jump_frames", "move_frames", "move_arrive", "move_speed", "move_fast",
                "rj_tries", "rj_over", "rj_frames", "rj_shots",
                "hurt_dmg", "legs", "games", "open", "moments", "overtime", "rail_start", "pro_start", "people_start", "gen_start", "run_item")
    MAP_KEYS = MAP_KEYS + ("st_stuck", "ez_pass", "st_jump", "nr")      # (2.3c) the stuck counter, the easy items, take-offs, the rows: by map too
    LIVE_PATH = os.path.join(out, "live.json")                         # (B-265) pay weights changed while the run trains
    LIVE_ON = hasattr(E_, "live_set")
    LIVE_START = {k_: os.environ.get(k_) for k_ in getattr(E_, "LIVE_VARS", ())}      # the run's start: its environment
    LIVE_TSTART = dict(DMG_TAKEN_W=float(a.dmg_taken_w), DMG_REWARD=float(a.dmg_reward),
                       **({"INFO_PAY": float(a.info_pay), "TRACK_W": float(a.track), "TRACK_TRUNK": float(a.track_trunk)} if TRK_ON else {}),
                       **({"TRACK_Z_W": 1.0} if TRZ_ON else {}),
                       **({"BTOK_GATE_CAP": float(a.btoken_cap), "BTOK_GATE_OPEN": float(a.btoken_open)} if BTOK_ON else {}),
                       **({"BELIEF_LR": float(BEL_LR)} if BEL else {}), **({"AHEAD_W": 1.0} if AH_ON else {}),
                       **({"RJ_TEACH_W": float(a.rj_teach)}),
                       **({}),
                       **({}),
                       **({}),
                       **({}),
                       ITEM_FLOOR=float(a.item_floor), ITEM_FLOOR_W=float(a.item_floor_w), VALUE_WARM=float(a.value_warm),
                       **({"FADE_CAP": float(a.rule_fade_cap), "FADE_OPEN": float(a.rule_fade_open)} if RF_ON else {}),
                       **({"SFADE": float(SF_G[0])} if SF else {}),
                       **({"CLEAN_FADE": float(CF_G[0])} if CF else {}),
                       **({"H2_HSCALE": float(H2_HS[0])} if H2HS_ON else {}),
                       **({"W24_IN": float(W24_GV[0])} if W24_ON else {}),
                       **({}),
                       LEGS_YAW=float(LEGS_YAW_G[0]),
                       LEGS_YAW_GATE=float(LEGS_YAW_GATE_G[0]),
                       LOGIT_L2=float(LOGIT_L2_[0]),
                       **({}),
                       **({}))   # ... and its arguments (v0.3.11: --info-pay with the readout on; v0.3.11b: --track, --track-trunk)
    LIVE_SEEN = None                                                     # the file as last read (LIVE_KEPT: the values in force, None: the start's)
    LIVE_FIRST = [bool(LIVE_ON and os.path.exists(LIVE_PATH))]          # (1.7a's false start) a file there at the start, not yet read
    if LIVE_FIRST[0]:
        print("live: {} is there at the start: it is read before the first rollout".format(LIVE_PATH), flush=True)

    def live_status_(upd_, why_):
        """(1.7a's false start) every read of live.json: <run>/live_status.json, read by the ramp each update"""
        try:
            with open(os.path.join(out, "live_status.json"), "w", encoding="utf-8") as f_:
                json.dump(dict(update=upd_, status="refused" if why_ else "applied", reason=why_,
                               time=time.strftime("%Y-%m-%d %H:%M:%S")), f_)
        except OSError:
            pass
    ACT = RS = STOP = None
    OBS_POOL = [None, None]                                              # (--overlap) the host's two input buffers [players, steps, inputs]
    assert not HEADL and not SLOW and not False, "--overlap: not with --head, --slow-mem or the map cells (not built)"
    import threading
    sys.setswitchinterval(max(1e-5, a.overlap_switch_ms / 1000.0))
    ACT = copy.deepcopy(pol)                                         # the network that plays: pol as it was before each learning step
    ACT.requires_grad_(False)
    RS = (torch.cuda.Stream(priority=(-1))    # the rollout's own stream on the card
          if dev.type == "cuda" else None)
    STOP = threading.Event()
    print("overlap: PPO {}{}; the rollout's stream priority {}".format(
        a.overlap_ppo, " (clip around the learner before the update, weights pi_prox/pi_played capped at {:g}, the baseline {})".format(
            a.overlap_is_cap, "the learner's values"),
        a.overlap_priority), flush=True)
    print("overlap (B-266): the rollout of update n+1 plays while update n learns, with the network of before update n (one update "
          "stale); the rollout's thread {}, switch interval {:g} ms; its inputs on the host ({:.2f} GB a buffer, two)".format(
              "on its own stream of the card" if RS is not None else "on the CPU", a.overlap_switch_ms,
              N * T * OBS_DIM * 2 / 1e9), flush=True)
    CHK_ = [None, None]                                                  # ... the piece's players on the host, and the card's index they are
    XL_ = [None, None]                                                   # ... the card's index and the legs' inputs sent over for it
    PIN = True and dev.type == "cuda"
    ADEV = dev                                       # ... where the learning step's counters are summed (None: the host)
    torch.distributions.Distribution.set_default_validate_args(False)    # (the checks only raise on bad numbers: each waits for the card)
    print("learn-nosync: the learning step's waits for the card taken out (the same numbers)", flush=True)

    def FV_(t_):
        """a counter's number: float(t_) (a wait for the card), or with --learn-nosync the number left on the card in float64"""
        return t_.detach().double()

    def up_(x_):
        """(--learn-nosync) a host tensor to the card from pinned memory, without waiting"""
        return (x_.pin_memory() if PIN else x_).to(dev, non_blocking=PIN)

    def BC_(y_, w_, n_):
        """a counter of the classes y_ weighted by w_ (float64), n_ classes, on the host: torch.bincount(...).cpu(); with
        --learn-nosync summed on the card by index_add_ (bincount waits for the card to learn its length)"""
        return torch.zeros(n_, dtype=torch.float64, device=y_.device).index_add_(0, y_, w_)

    def HC_(t_):
        """a counter's numbers into a host counter: t_.cpu(), or with --learn-nosync left on the card (the counters are there)"""
        return t_

    def hchunk(chunk):
        """the piece's players' indices on the host: chunk.cpu(), or (--learn-nosync) the host copy made once an epoch"""
        return CHK_[0] if (True and CHK_[1] is chunk) else chunk.cpu()

    PIN_RING = {}                                                    # (train-perf, --fast-learn) 2-slot reusable pinned host staging buffers
    ISO_CACHE = {}                                                   # (train-perf, --fast-learn) update-1 verified isolation probe results

    def hsel(src, dim, chunk, ih_=None):
        """the rows of these players (axis dim) of src, on the card: as src[:, ih_].to(dev) (dim 1) and
        src.index_select(0, ih_).to(dev) (dim 0), ih_ the players on the host (chunk.cpu() if not given); with --learn-nosync
        gathered into pinned memory and sent without waiting"""
        if src.device == dev:
            return src.index_select(dim, chunk)
        ih_ = hchunk(chunk) if ih_ is None else ih_
        sh_ = list(src.shape)
        sh_[dim] = len(ih_)
        b_ = torch.empty(sh_, dtype=src.dtype, pin_memory=PIN)
        torch.index_select(src, dim, ih_, out=b_)
        return b_.to(dev, non_blocking=PIN)

    COMPILED = {}                                                    # (train-perf, --compile 1) compiled callables kept off pol so state_dict() is untouched

    def legs_x_of(chunk):
        """(LEGS_IN) the legs' inputs of these players on the card (--learn-nosync: sent once a piece, kept for its other reads)"""
        if True and XL_[0] is chunk:
            return XL_[1]
        x_ = hsel(b_lx, 1, chunk)
        XL_[:] = [chunk, x_]
        return x_

    class LazyDists:
        """(--learn-nosync) dists(logits), each output's distribution made when it is first read (a teacher reads one or two)"""

        def __init__(self, lg_):
            self.parts, self.d = lg_.split(ACTION_DIMS, -1), {}

        def __getitem__(self, j_):
            if j_ not in self.d:
                nh_ = None              # (2.3c) the intention's list with the rows, as dists()
                if nh_ is not None and j_ == I_HEAD and tuple(nh_.shape[:-1]) == tuple(self.parts[j_].shape[:-1]):
                    self.d[j_] = torch.distributions.Categorical(logits=torch.cat([self.parts[j_], nh_.to(self.parts[j_].dtype)], -1))
                else:
                    self.d[j_] = (JumpCat if (True and j_ == V_HEAD) else torch.distributions.Categorical)(logits=self.parts[j_])
            return self.d[j_]

        def __len__(self):
            return len(self.parts)

        def __iter__(self):
            return (self[j_] for j_ in range(len(self.parts)))
    CARRY = dict(obs=obs, teach=teach, hand=hand, aux=aux, legs_x=legs_x, scr=scr, h=h, h_opp=h_opp, rjl=rjl, rjc=rjc)    # from rollout to rollout
    if BTOK_ON:                                                          # (v0.4.1) the brain token's state of every seat (numpy, on the host)
        assert TRK_ON, "--btoken: with the readout's truth (TRACK_TRUTH=1): his own place and yaw come from info['aux']"
        CARRY["tok"] = btoken_.Token(N, BTOK_L)
        CARRY["btg"] = BTOK_G[0]
    CARRY["rfg"] = RF_G[0]                                               # (v0.4.2a) the rule fade's gate of the coming rollout
    CARRY["sfg"] = SF_G[0]                                               # (1.8) ... and its second group's
    CARRY["cfg"] = CF_G[0]                                               # (2.4a) ... and its clean-slate group's
    CARRY["bfg"] = BF_G[0]                                               # (v0.6.1b) the brain's gate of the coming rollout
    if W24_ON:
        CARRY["w24"] = w24_np
        CARRY["w24g"] = W24_GV[0]
    CARRY["lyg"] = LEGS_YAW_G[0]
    CARRY["lygg"] = LEGS_YAW_GATE_G[0]
    CARRY["llf"] = LEGS_LOOK_FADE_G[0]
    CARRY["tmg"] = TURN_MID_G[0]
    CARRY["lsm"] = LEGS_SMOOTH_M[0]
    CARRY["mbl"] = MID_BIAS_LEVEL_G[0]
    CARRY["uf"] = UNMAP_FADE_G[0]
    CARRY["lpy"] = LEGS_POS_YAW_G[0]
    CARRY["lsf"] = LEGS_SOFT_FLOOR_G[0]
    RF_T0 = float(a.rule_fade_start)
    RF_LAST = [None]                                                     # (the minute of the gate's last step)
    RF_OPP = [0.0]                                                       # (the league network's own g in this rollout)
    if RF_ON:
        print("rule fade: g {:.4f} now; held until minute {:.1f} (--rule-fade-start {:.1f} + --rule-fade-delay {:g}), then 0 -> 1 over {:g} min, "
              "never above {:g} (live: FADE_CAP, FADE_OPEN); the simulators' readers {}".format(
                  RF_G[0], RF_T0 + a.rule_fade_delay, RF_T0, a.rule_fade_delay, a.rule_fade_open, a.rule_fade_cap,
                  "on the brain's answer for a life drawn with chance g (BRAIN_READ=1{})".format(", the blind-fire exemption too (BLIND_BRAIN=1)" if RF_L["blind"] else "")), flush=True)
    if BEL:                                                              # (--belief) the belief's live state of every seat (the learner's
        CARRY["bs"] = belief_.State(N, BEL_L, dev)                       # network on every seat, as the readout's counters read it)

    def pre_rollout(upd):
        """what happens between two rollouts, before rollout `upd`: live.json, the gate's line, the biases' openings, the
        simulators' curriculum, a new league member, the league's network of this rollout (all on `pol` and in the
        simulators, never while a rollout plays) -> the numbers of that rollout for its update's record"""
        nonlocal LIVE_SEEN, LIVE_KEPT, snaps, last_snap, vs_anchor
        update = upd
        mins = elapsed0 + (time.time() - t_start) / 60
        LIVE_REC = None
        if os.path.exists(LIVE_PATH):                                    # (B-265) between two rollouts: a new or changed live.json
            try:
                st_ = os.stat(LIVE_PATH)
                txt_ = open(LIVE_PATH, encoding="utf-8").read()
            except OSError:
                st_, txt_ = None, None
            if txt_ is not None and (st_.st_mtime_ns, txt_) != LIVE_SEEN:
                LIVE_SEEN = (st_.st_mtime_ns, txt_)
                if not LIVE_ON:
                    lv_, lt_, why_ = None, None, "the simulator module {} has no live names".format(a.env)
                else:
                    lv_, lt_, why_ = live_read(LIVE_PATH, E_, LIVE_START, LIVE_TSTART)
                live_status_(update, why_)
                if why_ is not None:
                    LIVE_REC = dict(refused=why_, from_update=update)
                    print("live: {} REFUSED, nothing applied: {}".format(LIVE_PATH, why_), flush=True)
                    if LIVE_FIRST[0]:                                    # (1.7a's false start) the run's dials refused before it trains:
                        print("live: the run's live.json is refused before the first rollout: NOT TRAINING on the start's "
                              "values in its place. Fix the file (or the trainer's LIVE_RANGE) and start again.", flush=True)
                        for p in pipes:
                            p.send(("close", None))
                        sys.exit(3)
                else:
                    old_ = LIVE_KEPT or dict(sim=dict(LIVE_START), trainer=dict(LIVE_TSTART))
                    ch_ = {k_: v_ for k_, v_ in lv_.items() if old_["sim"].get(k_) != v_}
                    cht_ = {k_: v_ for k_, v_ in lt_.items() if old_["trainer"].get(k_) != v_}
                    for p in pipes:                                      # every simulator, then this process: the same values
                        p.send(("live", (lv_, lt_["DMG_TAKEN_W"])))
                    now_ = [p.recv() for p in pipes]
                    E_.live_set(lv_)                                     # (the environment too: the checkpoints' env_vars)
                    a.dmg_taken_w, a.dmg_reward = lt_["DMG_TAKEN_W"], lt_["DMG_REWARD"]
                    a.info_pay = lt_.get("INFO_PAY", a.info_pay)         # (v0.3.11: read before each rollout)
                    a.track = lt_.get("TRACK_W", a.track)                # (v0.3.11b: the lesson's weight, its warm-up as started)
                    a.track_trunk = min(1.0, lt_.get("TRACK_TRUNK", a.track_trunk))   # (v0.3.11b: its share into his memory, at the next learning step)
                    TRZ_LIVE[0] = float(lt_.get("TRACK_Z_W", TRZ_LIVE[0]))   # (--track-z: a factor on its lesson; 0 pauses it)
                    a.btoken_cap = float(lt_.get("BTOK_GATE_CAP", a.btoken_cap))     # (v0.4.1: the gate's cap: 0 shuts it at once)
                    a.btoken_open = float(lt_.get("BTOK_GATE_OPEN", a.btoken_open))  # (... the minutes of its opening: 0 holds it)
                    BEL_LR_NOW[0] = float(lt_.get("BELIEF_LR", BEL_LR_NOW[0]))       # (... the brain's rate, at the next learning step)
                    AH_LIVE[0] = float(lt_.get("AHEAD_W", AH_LIVE[0]))               # (... a factor on the ahead lesson)
                    RJ_LIVE[0] = float(lt_.get("RJ_TEACH_W", RJ_LIVE[0]))            # (--rj-teach: the lesson's weight; its warm-up from the first minute above 0)
                    RJC_LIVE[0] = float(lt_.get("RJ_COPY_W", RJC_LIVE[0]))           # (--rj-copy: the lesson's weight; its warm-up from the first minute above 0)
                    CTL_LIVE[0] = float(lt_.get("CONTROL_W", CTL_LIVE[0]))           # (--control: a factor on its lesson; 0 stops it)
                    FOD_LIVE[0] = max(0.0, float(lt_.get("FIGHT_W", FOD_LIVE[0])))     # (1.7b, --fight-odds: a factor on its lesson; 0 stops it)
                    SPR_LIVE[0] = max(0.0, float(lt_.get("SPACE_W", SPR_LIVE[0])))     # (2.0b, --space-read: a factor on its lesson; 0 stops it)
                    MS_LIVE[0] = max(0.0, float(lt_.get("MAP_SENSE_W", MS_LIVE[0])))   # (2.1, --map-sense: a factor on its lesson; 0 stops it)
                    MS_LIVE[1] = max(0.0, float(lt_.get("MAP_SENSE_PULL", MS_LIVE[1])))  # ... the corrections' pull toward zero
                    APR_LIVE[0] = max(0.0, float(lt_.get("APPRAISE_W", APR_LIVE[0])))  # (2.1, --appraise: a factor on its lesson; 0 stops it)
                    STAY_LIVE[0] = max(0.0, float(lt_.get("STAY_W", STAY_LIVE[0])))    # (2.1, --stay: a factor on its lesson; 0 stops it)
                    KT_LIVE[0] = max(0.0, float(lt_.get("KEEP_TEACH", KT_LIVE[0])))    # (2.1, --keep-teach: the keep choice's lesson's weight)
                    BR_ZP[0] = min(1.0, max(0.0, float(lt_.get("BRANCH_ZONE_P", BR_ZP[0]))))   # (2.1, --branch-keep: the zone moments' share)
                    KN_LIVE[0] = max(0.0, float(lt_.get("KNOWN_W", KN_LIVE[0])))       # (2.1, --known-odds: a factor on its lesson; 0 stops it)
                    SPW_LIVE[0] = max(0.0, float(lt_.get("SPAWN_W", SPW_LIVE[0])))     # (2.1, --spawn-odds: the same)
                    BR_P[0] = min(1.0, max(0.0, float(lt_.get("BRANCH_P", BR_P[0]))))  # (2.1, --branch: the share of destinations; 0: none)
                    BR_WP[0] = min(1.0, max(0.0, float(lt_.get("BRANCH_WPN_P", BR_WP[0]))))   # (2.1: the pattern's weapon-only moments)
                    H2_OPG_[0] = min(1.0, max(0.0, float(lt_.get("H2_OPG", H2_OPG_[0]))))   # (1.7b) the order's share of the head's term
                    ORD_KL_[0] = max(0.0, float(lt_.get("ORD_KL", ORD_KL_[0])))       # (1.7b) the KL to the start's order
                    if "PFSP" in lt_:
                        print("live: PFSP ignored (--pfsp below 0: no matchmaking by difficulty)", flush=True)
                    WV_LIVE[0] = float(lt_.get("WIN_VALUE_W", WV_LIVE[0]))           # (--win-value: a factor on its rate; 0 stops it)
                    if "VALUE_WARM" in cht_:                                         # (v0.6.1) a new critic warm-up: from this rollout's update
                        VW_[:] = [update, int(round(float(cht_["VALUE_WARM"])))]
                    IT_LIVE[0] = float(lt_.get("INTENT_TEACH_W", IT_LIVE[0]))        # (v0.4.3: the item rule's factor, at the next learning step)
                    BH_LIVE[0] = float(lt_.get("BRAIN_HUMAN_W", BH_LIVE[0]))         # (--brain-human: the people's lesson's weight; 0 stops it)
                    if SF:                                                           # (1.8: the strategy inputs' gate in the hands, from the next rollout)
                        SF_G[0] = min(1.0, max(0.0, float(lt_.get("SFADE", SF_G[0]))))
                    if CF:                                                           # (2.4a: the clean-slate inputs' gate in the hands, from the next rollout)
                        CF_G[0] = min(1.0, max(0.0, float(lt_.get("CLEAN_FADE", CF_G[0]))))
                    if "H2_HSCALE" in lt_ and H2HS_ON:                               # (2.4a: Stage 2 mix=1-hscale, add=hscale)
                        H2_HS[0] = min(1.0, max(0.0, float(lt_["H2_HSCALE"])))
                        H2_M[0] = 1.0 - H2_HS[0]
                    if "W24_IN" in lt_:                                              # (2.4a: weapon timing embedding gate, from the next rollout)
                        if W24_ON:
                            W24_GV[0] = min(1.0, max(0.0, float(lt_["W24_IN"])))
                        else:
                            print("live: W24_IN ignored (the run has no --w24 1)", flush=True)
                    if "LEGS_YAW" in lt_:                                            # (2.4a: decouple Head 3 + c2 look from self.legs)
                        LEGS_YAW_G[0] = min(1.0, max(0.0, float(lt_["LEGS_YAW"])))
                    if "LEGS_YAW_GATE" in lt_:                                       # (2.4e: gate legs_motor Head 3 slice by legs_gate_3)
                        LEGS_YAW_GATE_G[0] = min(1.0, max(0.0, float(lt_["LEGS_YAW_GATE"])))
                    if "LOGIT_L2" in lt_:                                            # (2.4e: function-space logit-variance L2 penalty)
                        LOGIT_L2_[0] = min(1.0, max(0.0, float(lt_["LOGIT_L2"])))
                    if "LEGS_LOOK_FADE" in lt_:                                      # (2.4b: fade c2 look inputs from self.legs)
                        LEGS_LOOK_FADE_G[0] = min(1.0, max(0.0, float(lt_["LEGS_LOOK_FADE"])))
                    if "TURN_MID_G" in lt_:                                          # (2.4h: midpoint bins gate in Head 3/4)
                        TURN_MID_G[0] = min(1.0, max(0.0, float(lt_["TURN_MID_G"])))
                    for n_m, h_m, hi_m in (("LEGS_G", LEGS_G_, 1.0), ("DOOR_G", DOOR_G_, 1.0), ("HOLD_W", HOLD_W_, 10.0), ("HOLD_W2", HOLD_W2_, 10.0)):
                        if n_m in lt_:                                               # (3.1a, --meld-body: from the next rollout)
                            print("live: {} ignored (the run has no --meld-body 1)".format(n_m), flush=True)
                    if "LEGS_SMOOTH_M" in lt_:                                       # (2.4h: smooth legs turn map blend)
                        LEGS_SMOOTH_M[0] = min(1.0, max(0.0, float(lt_["LEGS_SMOOTH_M"])))
                    if "DEAD_TOK_FADE" in lt_:                                       # (2.4h: dead emerge/prefire token fade)
                        DEAD_TOK_FADE_G[0] = min(1.0, max(0.0, float(lt_["DEAD_TOK_FADE"])))
                    if "MID_BIAS_LEVEL" in lt_:                                      # (2.4i: dense midpoint bias restore)
                        MID_BIAS_LEVEL_G[0] = min(1.0, max(0.0, float(lt_["MID_BIAS_LEVEL"])))
                    if "UNMAP_FADE" in lt_:                                          # (2.4i: fade -10 floor on unmapped crouch/walk)
                        UNMAP_FADE_G[0] = min(1.0, max(0.0, float(lt_["UNMAP_FADE"])))
                    if "LEGS_POS_YAW" in lt_:                                        # (2.4i: non-negative legs_gate yaw weight)
                        LEGS_POS_YAW_G[0] = min(1.0, max(0.0, float(lt_["LEGS_POS_YAW"])))
                    if "LEGS_SOFT_FLOOR" in lt_:                                     # (2.5a: smooth exp(-10)->0.05 floor in legs_unify)
                        LEGS_SOFT_FLOOR_G[0] = min(1.0, max(0.0, float(lt_["LEGS_SOFT_FLOOR"])))
                    if "CGAZ_SEED_W" in lt_:                                         # (2.5b: Stage-1 CGaz + Circle-Jump seed weight)
                        CGAZ_SEED_V[0] = min(1.0, max(0.0, float(lt_["CGAZ_SEED_W"])))
                    if "VIA_G" in lt_:                                               # (2.4b: via24 bend gate)
                        print("live: VIA_G ignored (the run has no --via24 1)", flush=True)
                    if "H2_CPAY" in lt_:                                             # (2.4a: combat pay share into head2)
                        print("live: H2_CPAY ignored (needs --value-parts 1 --head2 --h2-cpay >= 0)", flush=True)
                    if "BRAIN_FADE" in lt_:
                        print("live: BRAIN_FADE ignored (--brain-fade 0: the network's own g {:.4f} stays)".format(BF_G[0]), flush=True)
                    if "ADV_PAY_REF" in lt_:
                        print("live: ADV_PAY_REF ignored (--adv-pay-ref 0: the advantages as they are)", flush=True)
                    IF_LIVE[0] = float(lt_.get("ITEM_FLOOR_W", IF_LIVE[0]))          # (--item-floor: its weight, 0 stops it; the floor)
                    IF_LIVE[1] = float(lt_.get("ITEM_FLOOR", IF_LIVE[1]))
                    a.rule_fade_cap = float(lt_.get("FADE_CAP", a.rule_fade_cap))    # (v0.4.2a: the rule fade's cap: 0 shuts it at once)
                    a.rule_fade_open = float(lt_.get("FADE_OPEN", a.rule_fade_open)) # (... the minutes of its opening: 0 holds it)
                    a.head2_cap = float(lt_.get("H2_GATE_CAP", a.head2_cap))         # (v0.4.3: the strategy head's gate: its cap, 0 shuts it at once)
                    a.head2_open = float(lt_.get("H2_GATE_OPEN", a.head2_open))      # (... the minutes of its opening: 0 holds it)
                    H2_PG_[2] = float(lt_.get("H2_PG", H2_PG_[2]))                   # (... a factor on its own lesson)
                    H2_L2_[0] = float(lt_.get("H2_L2", H2_L2_[0]))                   # (1.3b: the L2 on its own part)
                    H2_PG_[1] = float(lt_.get("H2_PLAN_GRAD", H2_PG_[1]))            # (... the plan's gradient into it)
                    if "H2_MIX" in lt_:                                                # (b1.4a) the mix itself, from the next rollout
                        H2_M[0] = min(1.0, max(0.0, float(lt_["H2_MIX"])))
                    if "CMB_G" in lt_ and CMB:                                         # (1.7) the combat order's share, from the next rollout
                        CMB_GV[0] = min(1.0, max(0.0, float(lt_["CMB_G"])))
                    if "FADD" in lt_ and FIRE:                                         # (1.7) the fire push's add, from the next rollout
                        FADD_V[0] = max(0.0, float(lt_["FADD"]))
                    if "KEEPQ_G" in lt_:                                               # (2.1) the quiet layer's share, from the next rollout
                        if KQ:
                            KEEPQ_GV[0] = min(1.0, max(0.0, float(lt_["KEEPQ_G"])))
                        else:
                            print("live: KEEPQ_G ignored (the network has no quiet layer)", flush=True)
                    if "NEAR_ROWS" in lt_:                                             # (2.3c) the nearby rows' share, from the next rollout
                        print("live: NEAR_ROWS ignored (the run has no --near23 1)", flush=True)
                    if "HELD_G" in lt_:                                                # (2.1c) the held draw's share, from the next rollout
                        if HELD:
                            HELD_GV[0] = min(1.0, max(0.0, float(lt_["HELD_G"])))
                        else:
                            print("live: HELD_G ignored (the run has no --held 1)", flush=True)
                    if "PULL_G" in lt_:                                                # (2.1d) the pull's strength, from the next rollout
                        PULL_GV[0] = min(5.0, max(0.0, float(lt_["PULL_G"])))
                    for n_s, h_s in (("SLOW_MIX", SH_MIX), ("SLOW_BACK", SH_BACK), ("SLOW_PICK", SH_PICK)):   # (2.1e) the slow halves' dials,
                        if n_s in lt_:                                                 # from the next rollout
                            print("live: {} ignored (the run has no --slow-half 1)".format(n_s), flush=True)
                    if "OUT_SRC" in lt_:                                               # (2.2a) which outlook's term plays, from the next rollout
                        print("live: OUT_SRC ignored (the run has no --out22 1)", flush=True)
                    for n_o, h_o in (("OUT_G", OUT_GV), ("OUT_PICK", OUT_PK), ("OUT_TRIAL", OUT_TR)):   # (2.1f) the outlook's dials, from the next rollout
                        if n_o in lt_:
                            print("live: {} ignored (the run has no --outlook 1)".format(n_o), flush=True)
                    if "KEEP_G" in lt_:                                                # (1.4c) the keep choice's share, from the next rollout
                        if KEEP:
                            KEEP_GV[0] = min(1.0, max(0.0, float(lt_["KEEP_G"])))
                        else:
                            print("live: KEEP_G ignored (the network has no keep choice)", flush=True)
                    if "H2_FPG" in lt_ and FCR:                                        # (1.7, S6) the fire key's credit on the head's clock
                        H2_FPG[0] = min(1.0, max(0.0, float(lt_["H2_FPG"])))
                    if "PADD" in lt_ and CMB:                                          # (1.7) the pointer's adds on the targets and the way
                        PADD_V[0] = max(0.0, float(lt_["PADD"]))
                    if "PASS_W" in lt_:                                                # (1.7) the brain's pass lesson
                        PASS_LIVE[0] = max(0.0, float(lt_["PASS_W"]))
                    if "ORD_GATE" in lt_:                                              # (1.7) the order's token's gate, from the next rollout
                        if ORD_M is not None:
                            ORD_GV[0] = min(0.0, float(lt_["ORD_GATE"]))
                        else:
                            print("live: ORD_GATE ignored (no token of kind 'order')", flush=True)
                    if "INS_GATE" in lt_:                                              # (2.1a) the instruction's token's gate, from the next rollout
                        if INSG_M is not None:
                            INSG_V[0] = min(0.0, float(lt_["INS_GATE"]))
                        else:
                            print("live: INS_GATE ignored (no token of kind 'instr')", flush=True)
                    if "LEV_G" in lt_:                                                 # (2.2c, --lever) the lever's share, from the next rollout
                        LEV_GV[0] = min(1.0, max(0.0, float(lt_["LEV_G"])))
                    for n_f, h_f in (("FGT_G", FGT_GV), ("FGT_W", FGT_WV), ("PRACTICE_P", PRACT_V), ("H2_WADD", H2_WADD_V), ("FGT_GATE", FGT_GATE_V)):
                        if n_f in lt_:                                                 # (2.2b, --fight22) its dials, from the next rollout
                            if True and n_f in ("FGT_G", "FGT_W", "PRACTICE_P"):     # (2.2c: no options, no nudge, no practice)
                                print("live: {} ignored (--lever: no fight options)".format(n_f), flush=True)
                            else:  # (FGT: always)
                                h_f[0] = min(LIVE_RANGE[n_f][1], max(LIVE_RANGE[n_f][0], float(lt_[n_f])))
                    if "FGT_BIAS" in lt_:                                              # (2.2b) the one number on the four scores: set once a
                        FGT_BV[0] = min(30.0, max(-30.0, float(lt_["FGT_BIAS"])))
                    if "H2_WPG" in lt_:                                                # (1.5a, B) the weapon key's credit on the head's clock, from the next update
                        if WCR and not False:
                            H2_WPG[0] = min(1.0, max(0.0, float(lt_["H2_WPG"])))
                        else:
                            print("live: H2_WPG ignored (--head2-wpg off)", flush=True)
                    if "HABIT_P" in lt_:                                               # (1.5a, C) the habits' share of league lives, from the next draw
                        HB_P[0] = min(1.0, max(0.0, float(lt_["HABIT_P"])))
                    if "WRULE_P" in lt_:                                               # (1.7c) the share of lives under the pros' weapon table, from the next draw
                        print("live: WRULE_P ignored (--wrule off)", flush=True)
                    H2_CW[0] = max(0.0, float(lt_.get("H2_COPY", H2_CW[0])))         # (... a factor on the copy lesson)
                    SEEK_W[0] = max(0.0, float(lt_.get("INTENT_SEEK_W", SEEK_W[0]))) # (... a factor on the way pay)
                    assert all(n_ == now_[0] for n_ in now_), "live: the simulators disagree"
                    LIVE_KEPT = dict(sim=dict(lv_), trainer=dict(lt_), from_update=update)
                    force_ = dict(now_[0], DMG_REWARD=a.dmg_reward, **({"INFO_PAY": a.info_pay, "TRACK_W": a.track, "TRACK_TRUNK": a.track_trunk} if TRK_ON else {}),
                                  **({"TRACK_Z_W": TRZ_LIVE[0]} if TRZ_ON else {}),
                                  **({"BTOK_GATE_CAP": a.btoken_cap, "BTOK_GATE_OPEN": a.btoken_open} if BTOK_ON else {}),
                                  **({"BELIEF_LR": BEL_LR_NOW[0]} if BEL else {}), **({"AHEAD_W": AH_LIVE[0]} if AH_ON else {}),
                                  **({"RJ_TEACH_W": RJ_LIVE[0]}),
                                  **({}),
                                  **({"CONTROL_W": CTL_LIVE[0]} if CTL_ON else {}),
                                  **({"FIGHT_W": FOD_LIVE[0]} if FOD_ON else {}),
                                  **({"SPACE_W": SPR_LIVE[0]} if SPR_ON else {}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({"KEEP_TEACH": KT_LIVE[0]} if KEEP else {}),
                                  **({}),
                                  **({"KEEPQ_G": KEEPQ_GV[0]} if KQ else {}),
                                  **({"HELD_G": HELD_GV[0]} if HELD else {}),
                                  **({}),
                                  **({"PULL_G": PULL_GV[0]}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  **({"H2_OPG": H2_OPG_[0], "ORD_KL": ORD_KL_[0]} if CMB else {}),
                                  **({}),
                                  **({"WIN_VALUE_W": WV_LIVE[0]}),
                                  **({}),
                                  **({}),
                                  **({}),
                                  ITEM_FLOOR=IF_LIVE[1], ITEM_FLOOR_W=IF_LIVE[0], VALUE_WARM=float(VW_[1]),
                                  **({"FADE_CAP": a.rule_fade_cap, "FADE_OPEN": a.rule_fade_open} if RF_ON else {}),
                                  **({"SFADE": SF_G[0]} if SF else {}),
                                  **({"CLEAN_FADE": CF_G[0]} if CF else {}),
                                  **({"H2_HSCALE": H2_HS[0]} if H2HS_ON else {}),
                                  **({"W24_IN": W24_GV[0]} if W24_ON else {}),
                                  **({}),
                                  LEGS_YAW=LEGS_YAW_G[0],
                                  LEGS_YAW_GATE=LEGS_YAW_GATE_G[0],
                                  LOGIT_L2=LOGIT_L2_[0],
                                  LEGS_LOOK_FADE=LEGS_LOOK_FADE_G[0],
                                  TURN_MID_G=TURN_MID_G[0],
                                  **({}),
                                  LEGS_SMOOTH_M=LEGS_SMOOTH_M[0],
                                  DEAD_TOK_FADE=DEAD_TOK_FADE_G[0],
                                  MID_BIAS_LEVEL=MID_BIAS_LEVEL_G[0],
                                  UNMAP_FADE=UNMAP_FADE_G[0],
                                  LEGS_POS_YAW=LEGS_POS_YAW_G[0],
                                  LEGS_SOFT_FLOOR=LEGS_SOFT_FLOOR_G[0],
                                  CGAZ_SEED_W=CGAZ_SEED_V[0],
                                  **({}),
                                  **({}),
                                  **({"H2_GATE_CAP": a.head2_cap, "H2_GATE_OPEN": a.head2_open, "H2_PG": H2_PG_[2], "H2_PLAN_GRAD": H2_PG_[1], "H2_MIX": H2_M[0], "H2_COPY": H2_CW[0], "H2_L2": H2_L2_[0]} if H2 else {}),
                                  **({"KEEP_G": KEEP_GV[0]} if KEEP else {}), **({"CMB_G": CMB_GV[0]} if CMB else {}),
                                  **({"FADD": FADD_V[0]} if FIRE else {}),
                                  **({"H2_WPG": H2_WPG[0]} if WCR else {}), **({"HABIT_P": HB_P[0]}),
                                  **({}),
                                  **({"H2_FPG": H2_FPG[0]} if FCR else {}), **({"PADD": PADD_V[0]} if CMB else {}),
                                  **({"PASS_W": PASS_LIVE[0]} if PASS else {}),
                                  **({"ORD_GATE": ORD_GV[0]} if ORD_GV[0] is not None else {}),
                                  **({"INS_GATE": INSG_V[0]} if INSG_V[0] is not None else {}),
                                  **({"FGT_G": FGT_GV[0], "FGT_W": FGT_WV[0], "PRACTICE_P": PRACT_V[0], "H2_WADD": H2_WADD_V[0], "FGT_GATE": FGT_GATE_V[0],
                                      **({"FGT_BIAS": FGT_BV[0]} if FGT_BV[0] is not None else {}), **({"LEV_G": LEV_GV[0]})}),
                                  INTENT_SEEK_W=SEEK_W[0])
                    LIVE_REC = dict(applied=dict(ch_, **cht_), from_update=update, in_force=force_)
                    with open(os.path.join(out, "live_applied.json.tmp"), "w", encoding="utf-8") as f_:
                        json.dump(dict(from_update=update, minutes=round(mins, 2), file=json.loads(txt_), in_force=force_), f_, indent=1)
                    os.replace(os.path.join(out, "live_applied.json.tmp"), os.path.join(out, "live_applied.json"))
                    print("live: from update {} (before its rollout) in every simulator: changed {}; in force {}".format(
                        update, dict(ch_, **cht_) or "nothing", force_), flush=True)
        LIVE_FIRST[0] = False                                            # (1.7a's false start) from here a refusal keeps the values in force
        LS_REC = live_settings_poll(LS, pipes, E_, update, mins, LIVE_START, LIVE_PATH)   # (the safe restart: live_settings.env)
        if TRK_ON:                                                       # (--info-pay) the pay's k of this rollout (live.json's INFO_PAY, the delay, the ramp)
            TRK_K[0] = trk_pay_k(mins)
        if BTOK_ON:                                                      # (v0.4.1) the brain token's gate of this rollout: played and learnt at it
            BTOK_G[0] = btoken_.gate_step(BTOK_G[0], mins, BTOK_LAST[0], BTOK_T0, a.btoken_delay, a.btoken_open, a.btoken_cap)
            BTOK_LAST[0] = mins
            pol.attn.bgate = BTOK_G[0]
            CARRY["btg"] = BTOK_G[0]
        if H2:                                                           # (v0.4.3) the strategy head's gate of this rollout: played and learnt at it
            H2_G[0] = btoken_.gate_step(H2_G[0], mins, H2_LAST[0], H2_T0, a.head2_delay, a.head2_open, a.head2_cap)
            H2_LAST[0] = mins
            with torch.no_grad():
                pol.head2.gate.fill_(H2_G[0])
                if H2HS_ON:
                    pol.head2.mix.fill_(1.0 - H2_HS[0])
                    pol.head2.add.fill_(H2_HS[0])
                    H2_M[0] = float(pol.head2.mix)
                else:
                    pol.head2.mix.fill_(H2_M[0])                             # (b1.4a) the mix of this rollout: played and learnt at it
                if HELD:
                    pol.head2.held_g.fill_(HELD_GV[0])                   # (2.1c) the held draw's share of this rollout (the file's too)
                pol.head2.pull_g.fill_(PULL_GV[0])                   # (2.1d) the pull's strength of this rollout (the file's too)
                if KEEP:
                    pol.head2.keep_g.fill_(KEEP_GV[0])                   # (1.4c) the keep choice's share of this rollout (the file's too)
                if KQ:
                    pol.head2.keepq_g.fill_(KEEPQ_GV[0])                 # (2.1) the quiet layer's share of this rollout (the file's too)
                if CMB:
                    pol.head2.cmb_g.fill_(CMB_GV[0])                     # (1.7) the combat order's share of this rollout (the file's too)
                    pol.head2.padd.fill_(PADD_V[0])                      # ... the pointer's adds
                if FIRE:
                    pol.head2.fadd.fill_(FADD_V[0])                      # (1.7) the fire push's add of this rollout (the file's too)
        if RF_ON:                                                        # (v0.4.2a) the rule fade's gate of this rollout: played and learnt at it
            RF_G[0] = btoken_.gate_step(RF_G[0], mins, RF_LAST[0], RF_T0, a.rule_fade_delay, a.rule_fade_open, a.rule_fade_cap)
            RF_LAST[0] = mins
            pol.rfg = RF_G[0]
            CARRY["rfg"] = RF_G[0]
        if SF:                                                           # (1.8) the second group's gate of this rollout: played and learnt at it
            pol.rfg2 = SF_G[0]
            CARRY["sfg"] = SF_G[0]
        if CF:                                                           # (2.4a) the clean-slate group's gate of this rollout: played and learnt at it
            pol.rfg3 = CF_G[0]
            CARRY["cfg"] = CF_G[0]
        if W24_ON:                                                       # (2.4a) weapon timing embedding's gate of this rollout: played and learnt at it
            pol.w24_g = W24_GV[0]
            CARRY["w24g"] = W24_GV[0]
        pol.legs_yaw_g = LEGS_YAW_G[0]                                   # (2.4a) LEGS_YAW of this rollout: played and learnt at it
        CARRY["lyg"] = LEGS_YAW_G[0]
        pol.legs_yaw_gate = LEGS_YAW_GATE_G[0]                           # (2.4e) LEGS_YAW_GATE of this rollout: played and learnt at it
        CARRY["lygg"] = LEGS_YAW_GATE_G[0]
        pol.legs_look_fade = LEGS_LOOK_FADE_G[0]                         # (2.4b) LEGS_LOOK_FADE of this rollout: played and learnt at it
        CARRY["llf"] = LEGS_LOOK_FADE_G[0]
        pol.turn_mid_g = TURN_MID_G[0]
        CARRY["tmg"] = TURN_MID_G[0]
        pol.legs_smooth_m = LEGS_SMOOTH_M[0]
        CARRY["lsm"] = LEGS_SMOOTH_M[0]
        pol.mid_bias_level = MID_BIAS_LEVEL_G[0]
        CARRY["mbl"] = MID_BIAS_LEVEL_G[0]
        pol.unmap_fade = UNMAP_FADE_G[0]
        CARRY["uf"] = UNMAP_FADE_G[0]
        pol.legs_pos_yaw = LEGS_POS_YAW_G[0]
        CARRY["lpy"] = LEGS_POS_YAW_G[0]
        pol.legs_soft_floor = LEGS_SOFT_FLOOR_G[0]
        CARRY["lsf"] = LEGS_SOFT_FLOOR_G[0]
        if DEAD_ROWS_T is not None:
            with torch.no_grad():
                pol.attn.gate[DEAD_ROWS_T] = -30.0 * float(DEAD_TOK_FADE_G[0])
            CARRY["dtf"] = float(DEAD_TOK_FADE_G[0])                     # (3.0a, card row 12: the rollout carries it to its learning)
        if BF:                                                           # (v0.6.1b) the brain's gate of this rollout (live BRAIN_FADE): played
            CARRY["bfg"] = BF_G[0]                                       # and learnt at it
        if ORD_GV[0] is not None:                                        # (1.7, live ORD_GATE) the order's token, played and learnt at it
            with torch.no_grad():
                pol.attn.gate[ORD_M] = pol.attn.gate[ORD_M].clamp(min=ORD_GV[0])
        if INSG_V[0] is not None:                                        # (2.1a, live INS_GATE) the instruction's token, played and learnt at it
            with torch.no_grad():
                pol.attn.gate[INSG_M] = pol.attn.gate[INSG_M].clamp(min=INSG_V[0])
        with torch.no_grad():                                        # FGT_GATE (both ways: a ramp sets it), the item picker's weapon push
            if FGTK_M is not None:
                pol.attn.gate[FGTK_M] = float(FGT_GATE_V[0])
            pol.head2.wadd.fill_(float(H2_WADD_V[0]))
            if FGT_BV[0] is not None and FGT_BV[0] != FGT_BIAS_APPLIED[0] and True:
                print("2.2c: live FGT_BIAS ignored (--lever: no options, no bias)", flush=True)
                FGT_BIAS_APPLIED[0] = float(FGT_BV[0])
            if FGT_BV[0] is not None and FGT_BV[0] != FGT_BIAS_APPLIED[0]:     # (the one number: written once a new value comes, then learnt)
                FN.sbias.fill_(float(FGT_BV[0]))
                FGT_BIAS_APPLIED[0] = float(FGT_BV[0])
                print("2.2b: the four fight options' bias set to {:.4f} (live FGT_BIAS), learnt from here".format(FGT_BIAS_APPLIED[0]), flush=True)
            for p_, q_ in zip(FN_ACT.parameters(), FN.parameters()):  # (the copy that plays, in step with the learner)
                p_.copy_(q_)
        if DGT_M is not None:                                            # (2.0d) the dodge token at the columns' gate of this rollout
            import math as math_
            dgv_ = float(E_.DODGE_G)
            with torch.no_grad():
                pol.attn.gate[DGT_M] = max(float(attn_.GATE_SHUT), math_.log(dgv_)) if dgv_ > 0.0 else float(attn_.GATE_SHUT)
        close_p = max(a.close_floor, 1.0 - 0.8 * mins / a.close_minutes)
        round_len = 15.0 + 105.0 * (1.0 - (max(close_p, 0.2) - 0.2) / 0.8)
        dmg_reward = 0.004 * max(0.25, close_p)                         # damage shaping fades with the curriculum
        dmg_reward = a.dmg_reward
        seek_now = SEEK_W[0] * a.intent_seek * (1.0)
        for p in pipes:
            p.send(("curriculum", (close_p, round_len, dmg_reward, seek_now)))
        for p in pipes:
            p.recv()
        if time.time() - last_snap > a.snapshot_min * 60:                # new league member
            last_snap = time.time()
            snaps.append(_export_sd(pol, to_cpu=False))
            SNAP_HAS_LEGS[id(snaps[-1])] = ("legs.0.weight" in snaps[-1])
            SNAP_G[id(snaps[-1])] = float(BTOK_G[0])                     # (v0.4.1: the gate it played at)
            SNAP_FG[id(snaps[-1])] = float(RF_G[0])                      # (v0.4.2a: the fade it played at)
            SNAP_SG[id(snaps[-1])] = float(SF_G[0])                      # (1.8: and its second group's)
            SNAP_CG[id(snaps[-1])] = float(CF_G[0])                      # (2.4a: and its clean-slate group's)
            SNAP_WG[id(snaps[-1])] = float(W24_GV[0])                    # (2.4a: and its weapon timing embedding gate)
            SNAP_LYG[id(snaps[-1])] = float(LEGS_YAW_G[0])               # (2.4a: and its LEGS_YAW dial)
            SNAP_LYG_GATE[id(snaps[-1])] = float(LEGS_YAW_GATE_G[0])     # (2.4e: and its LEGS_YAW_GATE dial)
            SNAP_LLF[id(snaps[-1])] = float(LEGS_LOOK_FADE_G[0])         # (2.4b: and its LEGS_LOOK_FADE dial)
            SNAP_LSM[id(snaps[-1])] = float(LEGS_SMOOTH_M[0])            # (2.4h: and its LEGS_SMOOTH_M dial)
            SNAP_MBL[id(snaps[-1])] = float(MID_BIAS_LEVEL_G[0])         # (2.4i: and its MID_BIAS_LEVEL dial)
            SNAP_TMG[id(snaps[-1])] = float(TURN_MID_G[0])               # (3.0a: and its opening of the 61/35 steps)
            SNAP_MELD[id(snaps[-1])] = (float(LEGS_G_[0]), float(DOOR_G_[0]))   # (3.1a: and the fades it played at)
            SNAP_UF[id(snaps[-1])] = float(UNMAP_FADE_G[0])              # (2.4i: and its UNMAP_FADE dial)
            SNAP_LPY[id(snaps[-1])] = float(LEGS_POS_YAW_G[0])           # (2.4i: and its LEGS_POS_YAW dial)
            SNAP_LSF[id(snaps[-1])] = float(LEGS_SOFT_FLOOR_G[0])        # (2.5a: and its LEGS_SOFT_FLOOR dial)
            SNAP_VG[id(snaps[-1])] = 0.0 # (2.4b: and its VIA_G dial)
            SNAP_NS[id(snaps[-1])] = True                               # (--no-switch: his own new snapshots are step-6 networks)
            SNAP_FN[id(snaps[-1])] = ({k_: v_.detach().clone() for k_, v_ in FN.state_dict().items()}, float(LEV_GV[0]),
                                      float(FGT_WV[0]))
            snaps = snaps[-8:]
            save(os.path.join(out, "snapshots", "snap_{:04d}.pt".format(int(mins))), mins)
            LG_NAME[id(snaps[-1])] = a.run + "/snap_{:04d}.pt".format(int(mins))
        if snaps:                                                        # pick this rollout's opponent
            vs_anchor = bool(anchors) and np.random.random() < a.anchor_p
            pool_ = anchors if vs_anchor else snaps
            sd_o_ = pool_[np.random.randint(len(pool_))]
            OPP_NAME[0] = LG_NAME.get(id(sd_o_))
            _opp_t = opp
            OPP_CUR[0] = _opp_t
            load_net(_opp_t, sd_o_)
            if BTOK:                                                     # (v0.4.1) the file's own gate (0: no token, or shut)
                _opp_t.attn.bgate = float(SNAP_G.get(id(sd_o_), 0.0)) if BTOK_ON else 0.0
            if RF:                                                       # (v0.4.2a) the file's own fade (0: none)
                _opp_t.rfg = RF_OPP[0] = float(SNAP_FG.get(id(sd_o_), 0.0)) if RF_ON else 0.0
                _opp_t.rfg2 = float(SNAP_SG.get(id(sd_o_), 0.0))         # (1.8) the file's own second gate (an anchor: 0)
                _opp_t.rfg3 = float(SNAP_CG.get(id(sd_o_), 0.0))         # (2.4a) the file's own clean-slate gate (an anchor: 0)
            if W24_ON:
                _opp_t.w24_g = float(SNAP_WG.get(id(sd_o_), 0.0))        # (2.4a) the file's own weapon timing embedding gate (an anchor: 0)
            _opp_t.legs_yaw_g = float(SNAP_LYG.get(id(sd_o_), 1.0))      # (2.4a) the file's own LEGS_YAW dial (anchors/older snaps: 1.0)
            _opp_t.legs_yaw_gate = float(SNAP_LYG_GATE.get(id(sd_o_), 0.0))  # (2.4e) the file's own LEGS_YAW_GATE dial (anchors/older snaps: 0.0)
            _opp_t.legs_look_fade = float(SNAP_LLF.get(id(sd_o_), 0.0))  # (2.4b) the file's own LEGS_LOOK_FADE dial (anchors/older snaps: 0.0)
            _opp_t.legs_smooth_m = float(SNAP_LSM.get(id(sd_o_), 0.0))   # (2.4h) the file's own LEGS_SMOOTH_M dial (anchors: 0.0)
            _opp_t.mid_bias_level = float(SNAP_MBL.get(id(sd_o_), 0.0))  # (2.4i) the file's own MID_BIAS_LEVEL dial
            _opp_t._use_mid_g = True
            _opp_t.turn_mid_g = float(SNAP_TMG.get(id(sd_o_), 0.0))
            _opp_t.legs_g, _opp_t.door_g = SNAP_MELD.get(id(sd_o_), (1.0, 1.0))   # (3.1a) the file's own fades (a file without them: 1, 1)
            _opp_t.unmap_fade = float(SNAP_UF.get(id(sd_o_), 0.0))       # (2.4i) the file's own UNMAP_FADE dial
            _opp_t.legs_pos_yaw = float(SNAP_LPY.get(id(sd_o_), 0.0))    # (2.4i) the file's own LEGS_POS_YAW dial
            _opp_t.legs_soft_floor = float(SNAP_LSF.get(id(sd_o_), 0.0)) # (2.5a) the file's own LEGS_SOFT_FLOOR dial
            OPP_VG[0] = 0.0
            OPP_NS[0] = bool(SNAP_NS.get(id(sd_o_), False))
            fo_ = SNAP_FN.get(id(sd_o_))                             # none: its seats play no fight options and read zeros for its scores)
            FN_OPP_ON[0] = fo_ is not None
            if fo_ is not None:
                FN_OPP.load_state_dict(fo_[0])
                FN_OPP_D[:] = [fo_[1], fo_[2]]
            else:
                FN_OPP_D[:] = [0.0, 0.0]
            _opp_t.door_open = bool(_opp_t.attn is not None and float(_opp_t.attn.door.weight.abs().sum()) > 0)
        gs_ = np.where(league & is_odd, RF_OPP[0] if snaps else RF_G[0], RF_G[0]).astype(np.float32)   # g, the league's at its file's
        for w_, p in enumerate(pipes):
            p.send(("brain_g", gs_[w_off[w_]:w_off[w_ + 1]]))
        for p in pipes:
            p.recv()
        lg_sh_ = None                                                    # (1.4b, --pfsp) the draw's chances this rollout, by file
        if STAY is not None:                                             # (2.1, --stay) the rollout's own copy of the stay value: it plays while
            import copy as copy_s                                        # the stay value learns (--overlap)
            STAY_ACT[0] = copy_s.deepcopy(STAY).eval()
        return dict(mins=mins, live_rec=LIVE_REC, live_settings=LS_REC, close_p=close_p, seek_now=seek_now, vs_anchor=vs_anchor,
                    has_snaps=bool(snaps), n_snaps=len(snaps), opp_ns=bool(OPP_NS[0]), opp_vg=float(OPP_VG[0]), opp_name=OPP_NAME[0],
                    opp_net=OPP_CUR[0], pfsp=PFSP_D[0], lg_shares=lg_sh_)

    TRK_BINS = ("in_view", "0-2s", "2-5s", "5-10s", "10s+", "unseen_since_spawn")   # (--track) the counters by time unseen

    def trk_stats_new():
        """(--track) a rollout's counters of the readout: his seats (the learner's), on the frames it is scored"""
        nb_ = len(TRK_BINS)
        return dict(err=[[] for _ in range(nb_)], bel=[[] for _ in range(nb_)], n=np.zeros(nb_), ll=np.zeros((nb_, len(track_.PARTS))),
                    band=np.zeros(nb_), hand=np.zeros(nb_), own=np.zeros(nb_), sd=np.zeros(nb_), bel_ok=np.zeros(nb_), score=np.zeros(nb_),
                    pay_sum=0.0, pay_abs=0.0, pay_hidden=0.0, pay_mine=0.0, scorings=0, seats=0, pairs_on=0,
                    z=trz_stats_new(nb_) if TRZ_ON else None)

    TRZ_FAR = 600.0                                          # (--track-z) "far": the readout's place this far or more from the truth
    TRZ_RB = 10                                              # ... the calibration's bins of the zones' odds

    def trz_stats_new(nb_):
        """(--track-z) a rollout's counters of the second part: by time unseen (nb_ bins) and by map (zonemap.MAPS)"""
        nm_ = len(zonemap_.MAPS)
        Z_ = {k_: np.zeros(nb_) for k_ in ("nv", "spd_nll", "polar", "vel_old", "vel_old_win", "dir_nll", "dir_n",
                                            "n", "top1", "top2", "nll", "pt", "seen", "seen_n", "pr1", "prnll", "far_n", "far_top2", "far_pt")}
        Z_.update(spd_err=[[] for _ in range(nb_)], dir_err=[[] for _ in range(nb_)],
                  rel_n=np.zeros((nb_, TRZ_RB)), rel_p=np.zeros((nb_, TRZ_RB)), rel_hit=np.zeros((nb_, TRZ_RB)),
                  map={k_: np.zeros(nm_) for k_ in ("n", "top1", "top2", "nll", "pt", "seen", "seen_n", "pr1", "prnll")})
        return Z_

    def trz_frame(TS, net, z, aux_np, ix_, b_, mu_, er_):
        """(--track-z) the second part's counters on a scoring frame, his seats ix_ in their bins b_ (time unseen): zone right
        (first, first two), its nll; three bars: the zone of the readout's own place (mu_, from him turned to his facing), the
        zone he last saw the enemy in, the map's commonest zone so far (and that prior's nll); the calibration (every zone's
        odds in TRZ_RB bins against how often it is the zone); where the place is far off (er_ >= TRZ_FAR), the first two
        zones right against the place's zone; the same by map. The speed's error and nll, the direction's error (degrees,
        where he moved 160 u/s or more on the mean) and nll; the polar density's nll (speed x direction / speed) beside the
        old velocity part's, against the instantaneous velocity (its own truth) and the 0.2 s mean"""
        Z_ = TS["z"]
        with torch.no_grad():
            iz_ = torch.from_numpy(ix_).to(z.device)
            o_ = net.trackz(z.float()[iz_]).float()
            y_ = torch.from_numpy(np.ascontiguousarray(aux_np[ix_][:, TRZ_TC], dtype=np.float32)).to(o_.device)
            ll_, wd_, hz_ = trz_.parts(o_, y_)
            pz_, sp_, _, ang_, _ = trz_.readable(o_, y_[:, 1].round().long())
            ll_, hz_, pz_, sp_, ang_ = (x_.cpu().numpy() for x_ in (ll_, hz_, pz_, sp_, ang_))
            yo_ = torch.from_numpy(np.ascontiguousarray(aux_np[ix_][:, TRK_TC], dtype=np.float32)).to(o_.device)
            to_ = net.track(z.float()[iz_]).float()
            v_old = track_.loglik(to_, yo_, floor=False)[:, 1].cpu().numpy()
            yw_ = yo_.clone()
            yw_[:, 3:5] = y_[:, 3:5]
            v_win = track_.loglik(to_, yw_, floor=False)[:, 1].cpu().numpy()
        A_ = aux_np[ix_].astype(np.float64)
        zt_ = np.round(A_[:, TRZ_TC[0]]).astype(np.int64)
        zm_ = np.round(A_[:, TRK_IX["zone_map"]]).astype(np.int64)
        zs_ = np.round(A_[:, TRK_IX["zone_seen"]]).astype(np.int64)
        yr_ = np.radians(A_[:, TRK_IX["yaw"]])
        c_, s_ = np.cos(yr_), np.sin(yr_)
        wx_ = A_[:, TRK_IX["x"]] + c_ * mu_[:, 0] - s_ * mu_[:, 1]
        wy_ = A_[:, TRK_IX["y"]] + s_ * mu_[:, 0] + c_ * mu_[:, 1]
        wz_ = A_[:, TRK_IX["z"]] + mu_[:, 2]
        top_ = np.argsort(-pz_, 1)[:, :2]
        spd_ = A_[:, TRZ_TC[2]]
        mv_ = A_[:, [TRZ_TC[3], TRZ_TC[4]]]
        mn_ = np.linalg.norm(mv_, axis=1)
        dth_ = np.degrees(np.abs((ang_ - np.arctan2(mv_[:, 1], mv_[:, 0]) + np.pi) % (2 * np.pi) - np.pi))
        polar_ = -(ll_[:, 1] + ll_[:, 2]) + np.log(np.maximum(spd_, 10.0))
        nb_ = len(TRK_BINS)
        ad_ = lambda k_, m_, v_: np.add.at(Z_[k_], b_[m_], v_)
        al_ = np.ones(len(ix_), bool)
        ad_("nv", al_, 1.0)
        ad_("spd_nll", al_, -ll_[:, 1])
        ad_("polar", al_, polar_)
        ad_("vel_old", al_, -v_old)
        ad_("vel_old_win", al_, -v_win)
        dm_ = mn_ >= 160.0
        ad_("dir_nll", dm_, -ll_[dm_, 2])
        ad_("dir_n", dm_, 1.0)
        se_ = np.abs(sp_ - spd_)
        for j_ in range(nb_):
            if (b_ == j_).any():
                Z_["spd_err"][j_].append(se_[b_ == j_].astype(np.float32))
            if (dm_ & (b_ == j_)).any():
                Z_["dir_err"][j_].append(dth_[dm_ & (b_ == j_)].astype(np.float32))
        zk_ = hz_.astype(bool) & (zm_ >= 0)
        pt_ = np.zeros(len(ix_), bool)
        pr1_ = np.zeros(len(ix_), bool)
        prn_ = np.zeros(len(ix_))
        zn_ = np.zeros(len(ix_), np.int64)
        for q_ in np.unique(zm_[zk_]):                                # (a map at a time: its lookup and prior)
            mq_ = zk_ & (zm_ == q_)
            Zm_ = zonemap_.load(zonemap_.MAPS[q_])
            if Zm_ is None:
                zk_ &= ~mq_
                continue
            zn_[mq_] = Zm_.k
            pt_[mq_] = Zm_.locate(np.stack([wx_[mq_], wy_[mq_], wz_[mq_]], 1)) == zt_[mq_]
            cnt_ = TRZ_PRIOR[q_, :Zm_.k]
            pr1_[mq_] = (int(cnt_.argmax()) == zt_[mq_]) & (cnt_.sum() > 0)
            prn_[mq_] = -np.log((cnt_[np.minimum(zt_[mq_], Zm_.k - 1)] + 1.0) / (cnt_.sum() + Zm_.k))
        t1_ = (top_[:, 0] == zt_).astype(np.float64)
        t2_ = ((top_[:, 0] == zt_) | (top_[:, 1] == zt_)).astype(np.float64)
        sk_ = zk_ & (zs_ >= 0)
        sh_ = (zs_ == zt_).astype(np.float64)
        ad_("n", zk_, 1.0)
        ad_("top1", zk_, t1_[zk_])
        ad_("top2", zk_, t2_[zk_])
        ad_("nll", zk_, -ll_[zk_, 0])
        ad_("pt", zk_, pt_[zk_].astype(np.float64))
        ad_("seen_n", sk_, 1.0)
        ad_("seen", sk_, sh_[sk_])
        ad_("pr1", zk_, pr1_[zk_].astype(np.float64))
        ad_("prnll", zk_, prn_[zk_])
        fk_ = zk_ & (er_ >= TRZ_FAR)
        ad_("far_n", fk_, 1.0)
        ad_("far_top2", fk_, t2_[fk_])
        ad_("far_pt", fk_, pt_[fk_].astype(np.float64))
        M_ = Z_["map"]                                                # (by map)
        for k_, m_, v_ in (("n", zk_, 1.0), ("top1", zk_, t1_[zk_]), ("top2", zk_, t2_[zk_]), ("nll", zk_, -ll_[zk_, 0]),
                           ("pt", zk_, pt_[zk_].astype(np.float64)), ("seen_n", sk_, 1.0), ("seen", sk_, sh_[sk_]),
                           ("pr1", zk_, pr1_[zk_].astype(np.float64)), ("prnll", zk_, prn_[zk_])):
            np.add.at(M_[k_], zm_[m_], v_)
        if zk_.any():                                                 # (the calibration: every zone of the map, its odds and whether it is the one)
            P_ = pz_[zk_]
            live_ = np.arange(trz_.MAX_Z)[None, :] < zn_[zk_][:, None]
            hit_ = (np.arange(trz_.MAX_Z)[None, :] == zt_[zk_][:, None]).astype(np.float64)
            rb_ = np.minimum((P_ * TRZ_RB).astype(np.int64), TRZ_RB - 1)
            bb_ = np.broadcast_to(b_[zk_][:, None], P_.shape)
            np.add.at(Z_["rel_n"], (bb_[live_], rb_[live_]), 1.0)
            np.add.at(Z_["rel_p"], (bb_[live_], rb_[live_]), P_[live_])
            np.add.at(Z_["rel_hit"], (bb_[live_], rb_[live_]), hit_[live_])
        np.add.at(TRZ_PRIOR, (zm_[zk_], zt_[zk_]), 1.0)              # (the prior learns after it is scored)

    def trz_stats_end(Z_):
        """(--track-z) the rollout's counters -> the record's numbers"""
        r3 = lambda x_, d_=4: round(float(x_), d_)
        out_ = {}
        for j_, nm_ in enumerate(TRK_BINS):
            n_, nv_ = Z_["n"][j_], Z_["nv"][j_]
            if nv_ <= 0:
                continue
            r_ = dict(frames=int(nv_), spd_err_med=r3(np.median(np.concatenate(Z_["spd_err"][j_])), 1), spd_nll=r3(Z_["spd_nll"][j_] / nv_, 3),
                      polar_nll=r3(Z_["polar"][j_] / nv_, 3), vel_old_nll=r3(Z_["vel_old"][j_] / nv_, 3),
                      vel_old_nll_win=r3(Z_["vel_old_win"][j_] / nv_, 3))
            if Z_["dir_n"][j_] > 0:
                r_.update(dir_err_med=r3(np.median(np.concatenate(Z_["dir_err"][j_])), 1), dir_nll=r3(Z_["dir_nll"][j_] / Z_["dir_n"][j_], 3),
                          dir_frames=int(Z_["dir_n"][j_]))
            if n_ > 0:
                rn_ = Z_["rel_n"][j_]
                r_.update(zone_frames=int(n_), zone_top1=r3(Z_["top1"][j_] / n_), zone_top2=r3(Z_["top2"][j_] / n_),
                          zone_nll=r3(Z_["nll"][j_] / n_, 3), point_zone=r3(Z_["pt"][j_] / n_),
                          seen_zone=r3(Z_["seen"][j_] / max(1.0, Z_["seen_n"][j_])), seen_frames=int(Z_["seen_n"][j_]),
                          prior_top1=r3(Z_["pr1"][j_] / n_), prior_nll=r3(Z_["prnll"][j_] / n_, 3),
                          calib_gap=r3((np.abs(Z_["rel_p"][j_] - Z_["rel_hit"][j_])).sum() / max(1.0, rn_.sum())))
                if Z_["far_n"][j_] > 0:
                    r_.update(far_frames=int(Z_["far_n"][j_]), far_top2=r3(Z_["far_top2"][j_] / Z_["far_n"][j_]),
                              far_point_zone=r3(Z_["far_pt"][j_] / Z_["far_n"][j_]))
            out_[nm_] = r_
        rn_, rp_, rh_ = Z_["rel_n"].sum(0), Z_["rel_p"].sum(0), Z_["rel_hit"].sum(0)
        out_["calib"] = dict(n=[int(x_) for x_ in rn_], p=[r3(p_ / max(1.0, n_)) for p_, n_ in zip(rp_, rn_)],
                             hit=[r3(h_ / max(1.0, n_)) for h_, n_ in zip(rh_, rn_)], gap=r3(np.abs(rp_ - rh_).sum() / max(1.0, rn_.sum())))
        M_ = Z_["map"]
        out_["by_map"] = {zonemap_.MAPS[q_]: dict(frames=int(M_["n"][q_]), top1=r3(M_["top1"][q_] / M_["n"][q_]), top2=r3(M_["top2"][q_] / M_["n"][q_]),
                                                  nll=r3(M_["nll"][q_] / M_["n"][q_], 3), point_zone=r3(M_["pt"][q_] / M_["n"][q_]),
                                                  seen_zone=r3(M_["seen"][q_] / max(1.0, M_["seen_n"][q_])), prior_top1=r3(M_["pr1"][q_] / M_["n"][q_]),
                                                  prior_nll=r3(M_["prnll"][q_] / M_["n"][q_], 3))
                          for q_ in range(len(zonemap_.MAPS)) if M_["n"][q_] > 0}
        return out_

    def trk_frame(net, aux_np, w_t, TS, k, z=None):
        """(--track, --info-pay) a scoring frame: every seat's readout (the learner's network on every seat's own memory: the
        league's seats are read by it too, so that both sides of a pair are judged by the same reader) against the truth of
        aux_np (info["aux"] of the frame the network has just read); the pay k * (his score - the enemy's) where both are on
        (zero-sum over each pair; nothing with k = 0); the counters into TS. -> the pay [N] on the card, or None"""
        with torch.no_grad():
            o_ = net.track((net.zl if z is None else z).float()).float()       # (--belief: z the belief's state)
            y_ = torch.from_numpy(np.ascontiguousarray(aux_np[:, TRK_TC], dtype=np.float32)).to(o_.device)
            on_np = aux_np[:, TRK_IX["trk_on"]] > 0.5
            on_ = torch.from_numpy(on_np).to(o_.device)
            ll_ = track_.loglik(o_, y_, floor=True)
            sc_ = (ll_ * track_.wvec(TRK_PARTS, o_)).sum(-1)
            pay_ = track_.pair_pay(sc_, on_, k) if k > 0 else None
            llp_ = track_.loglik(o_, y_, floor=False).cpu().numpy()
            mu_, sd_, bd_, hd_, ow_ = (x_.cpu().numpy() for x_ in track_.readable(o_))
        sc_ = sc_.cpu().numpy()
        en_ = np.arange(len(on_np)) ^ 1
        both_ = on_np & on_np[en_]
        me_ = both_ & (w_t.cpu().numpy() > 0)
        TS["scorings"] += 1
        TS["pairs_on"] += int(both_.sum()) // 2
        TS["seats"] += int(me_.sum())
        if pay_ is not None:
            pn_ = pay_.cpu().numpy()
            hid_ = (aux_np[:, TRK_IX["en_in_view"]] < 0.5) & (aux_np[en_, TRK_IX["en_in_view"]] < 0.5)
            TS["pay_sum"] += float(pn_[both_].sum())
            TS["pay_abs"] += float(np.abs(pn_[me_]).sum())
            TS["pay_hidden"] += float(np.abs(pn_[me_ & hid_]).sum())
            TS["pay_mine"] += float(pn_[me_].sum())
        if not me_.any():
            return pay_
        ix_ = np.nonzero(me_)[0]
        A_ = aux_np[ix_]
        us_ = A_[:, TRK_IX["unseen_s"]]
        b_ = np.where(A_[:, TRK_IX["en_in_view"]] > 0.5, 0, np.where(us_ >= E_.TRACK_UNSEEN_CAP - 1e-3, 5,
                      1 + np.digitize(us_, (2.0, 5.0, 10.0))))
        tr_ = A_[:, [TRK_IX["en_fwd"], TRK_IX["en_left"], TRK_IX["en_up"]]].astype(np.float64)
        er_ = np.linalg.norm(mu_[ix_] - tr_, axis=1)
        bok_ = A_[:, TRK_IX["bel_ok"]] > 0.5
        bp_ = np.where(bok_[:, None], A_[:, [TRK_IX["bel_fwd"], TRK_IX["bel_left"], TRK_IX["bel_up"]]], 0.0)
        be_ = np.linalg.norm(bp_ - tr_, axis=1)
        y_ = A_[:, TRK_TC]
        own_t = y_[:, 7:7 + len(track_.OWN)] > 0.5
        for j_ in range(len(TRK_BINS)):
            m_ = b_ == j_
            if not m_.any():
                continue
            TS["err"][j_].append(er_[m_].astype(np.float32))
            TS["bel"][j_].append(be_[m_].astype(np.float32))
            TS["n"][j_] += m_.sum()
            TS["ll"][j_] += llp_[ix_][m_].sum(0)
            TS["band"][j_] += (bd_[ix_][m_] == np.round(y_[m_, 5])).sum()
            TS["hand"][j_] += (hd_[ix_][m_] == np.round(y_[m_, 6])).sum()
            TS["own"][j_] += ((ow_[ix_][m_] > 0.5) == own_t[m_]).all(1).sum()
            TS["sd"][j_] += sd_[ix_][m_, 0].sum()
            TS["bel_ok"][j_] += bok_[m_].sum()
            TS["score"][j_] += sc_[ix_][m_].sum()
        if TS.get("z") is not None and z is not None:                 # (--track-z) the second part's counters
            trz_frame(TS, net, z, aux_np, ix_, b_, mu_[ix_], er_)
        return pay_

    def trk_stats_end(TS, k):
        """(--track) a rollout's counters -> the record's numbers (medians of the place's error by time unseen, the belief
        inputs' beside them; the mean plain log-likelihood of each part; called right; the pay)"""
        if TS is None:
            return None
        mins_ = TS["seats"] * TRK_EVERY * E_.DT / 60.0            # his seats' minutes of game time scored (a scoring stands for info_every frames)
        out_ = dict(k=round(k, 5), scorings=TS["scorings"], seat_minutes=round(mins_, 1), by=dict())
        for j_, nm_ in enumerate(TRK_BINS):
            n_ = TS["n"][j_]
            if n_ <= 0:
                continue
            e_, be_ = np.concatenate(TS["err"][j_]), np.concatenate(TS["bel"][j_])
            out_["by"][nm_] = dict(share=round(float(n_ / max(1.0, TS["n"].sum())), 4), err_med=round(float(np.median(e_)), 1),
                                   bel_med=round(float(np.median(be_)), 1), nearer=round(float((e_ < be_).mean()), 4),
                                   bel_ok=round(float(TS["bel_ok"][j_] / n_), 4), sd_xy=round(float(TS["sd"][j_] / n_), 1),
                                   nll={p_: round(float(-TS["ll"][j_, i_] / n_), 3) for i_, p_ in enumerate(track_.PARTS)},
                                   band_right=round(float(TS["band"][j_] / n_), 4), hand_right=round(float(TS["hand"][j_] / n_), 4),
                                   own_right=round(float(TS["own"][j_] / n_), 4), score=round(float(TS["score"][j_] / n_), 3))
        if TS.get("z") is not None:                                   # (--track-z)
            out_["z"] = trz_stats_end(TS["z"])
        if mins_ > 0:
            out_["pay"] = dict(abs_per_player_min=round(TS["pay_abs"] / mins_, 4), net_per_player_min=round(TS["pay_mine"] / mins_, 4),
                               hidden_share=round(TS["pay_hidden"] / max(1e-9, TS["pay_abs"]), 4), pairs_sum=float(TS["pay_sum"]))
        return out_

    def rollout(net, onet, C, upd, keep_raw, has_snaps, opp_ns, stop=None, opp_vg=0.0):
        """one rollout of T frames: his seats played by `net`, the league's by `onet` (off: pol and opp; --overlap: the copy
        ACT, in the rollout's thread); C the carry from rollout to rollout (the simulators' last frame, the memories),
        updated at the end -> the rollout's buffers and counts (None: stopped by `stop`)"""
        obs, teach, hand, aux, legs_x, scr, h, h_opp = (C[k_] for k_ in ("obs", "teach", "hand", "aux", "legs_x", "scr", "h", "h_opp"))
        rdr_np = C.get("rdr") if C.get("rdr") is not None else np.zeros(N, np.int8)   # (2.2e, RDRILL) each seat's frame about to be played: 1 his in
        b_rdr = torch.zeros(T, N, dtype=torch.bool, device=dev)   # ... his drill frames (the hands are told; the hands' lessons)
        b_rdx = torch.zeros(T, N, dtype=torch.bool, device=dev)   # ... any seat of a match in a drill/course (every other lesson leaves it out)
        b_rce = torch.zeros(T, N, dtype=torch.bool, device=dev) if (False or MOVE25_ON) else None   # (2.3a/2.5a) ... his racing/course frames (the hands' lessons; masks)
        b_rcr = torch.zeros(T, N, dtype=torch.bool, device=dev) if (False or MOVE25_ON) else None   # (2.3b/2.5b, RACE_B/MOVE25) ... of them on a rocket/gun course (fire learns there)
        b_hand = torch.zeros_like(B_HAND) if (True and B_HAND is not None) else B_HAND   # (--overlap: one a rollout)
        rjl = C.get("rjl")
        b_rj = torch.zeros(T, N, dtype=torch.int8, device=dev)     # (--rj-teach) the label of each frame's action
        rjc = C.get("rjc")
        b_rjc = None     # (--rj-copy) the runner's labels of each frame's action
        b_rl = b_val2 = b_lx = b_lr = b_llp = b_aux = b_ht = b_bel = b_ev = b_wg = b_wb = None
        HD_RS0 = HD_PEND = HD0 = hd_secs = SL_RS0 = SL_PEND = SL_S0 = sl_secs = None
        b_obs = OBS_POOL[upd % 2]                                    # inputs]; two buffers in turn (the learning step reads the other)
        if b_obs is None:
            b_obs = OBS_POOL[upd % 2] = torch.empty(N, T, OBS_DIM, dtype=torch.float16)   # (lossless: norm() rounds at the source)
        b_hq = torch.zeros(T, N, H, dtype=torch.float16) if ATT_MEM else None   # (--attn-mem-query) his memory of the frame before, as played
        TOK_ = C.get("tok")                                              # (v0.4.1) the brain token: its state, the numbers each frame as played
        b_btok, btg_ = None, float(C.get("btg", 0.0))
        rfg_ = float(C.get("rfg", 0.0))                                  # (v0.4.2a) the rule fade's gate of this rollout
        cfg_ = float(C.get("cfg", 0.0))                                  # (2.4a) the clean-slate group's gate of this rollout
        w24g_ = float(C.get("w24g", 0.0))                                # (2.4a) weapon timing embedding's gate of this rollout
        lyg_ = float(C.get("lyg", 1.0))                                  # (2.4a) LEGS_YAW dial of this rollout
        lygg_ = float(C.get("lygg", 0.0))                                # (2.4e) LEGS_YAW_GATE dial of this rollout
        llfg_ = float(C.get("llf", 0.0))                                 # (2.4b) LEGS_LOOK_FADE dial of this rollout
        h2cpg_ = 0.0  # (2.4a) H2_CPAY dial of this rollout
        w24_np = C.get("w24")
        b_w24 = torch.zeros(T, N, W24_N, dtype=torch.float16, device=dev) if W24_ON else None
        if RF:
            net.rfg = rfg_                                               # (--overlap: the copy that plays has no gate of its own)
            net.rfg2 = float(C.get("sfg", 0.0))                          # (1.8)
            net.rfg3 = cfg_                                              # (2.4a)
        if W24_ON:
            net.w24_g = w24g_
        net.legs_yaw_g = lyg_
        net.legs_yaw_gate = lygg_
        net.legs_look_fade = llfg_
        net.turn_mid_g = float(C.get("tmg", 1.0))
        h_ref = b_ref = REF_SL_ = None
        net.legs_smooth_m = float(C.get("lsm", 0.0))
        net.mid_bias_level = float(C.get("mbl", 0.0))
        net.unmap_fade = float(C.get("uf", 0.0))
        net.legs_pos_yaw = float(C.get("lpy", 0.0))
        net.legs_soft_floor = float(C.get("lsf", 0.0))
        bfg_ = float(C.get("bfg", 0.0))                                  # (v0.6.1b) the brain's gate of this rollout (every seat's brain is his)
        if BF:
            net.belief.fade_g = bfg_
        if TOK_ is not None:
            net.attn.bgate = btg_                                        # (--overlap: the copy that plays has no gate of its own)
            b_btok = torch.zeros(N, T, BTOK_L["dim"], dtype=torch.float16)
            AUXC_ = tuple(E_.AUX_COLS)
        b_rl = torch.zeros(T, N, device=dev)                             # the pay for items and stack, frame by frame
        b_val2 = torch.zeros(T + 1, N, 2, device=dev)                    # ... as he estimates it at --gamma and at --long-gamma
        b_act = torch.zeros(T, N, len(ACTION_DIMS), dtype=torch.long, device=dev)
        KS_N = torch.zeros(len(KS_HEADS), 3, dtype=torch.float64, device=dev)   # (--key-sets) his frames by output: free, locked, all
        KS_BAD = torch.zeros(2, dtype=torch.long, device=dev)        # (--key-sets) sets without his draw; frames not a reading
        b_logp = torch.zeros(T, N, device=dev)
        b_val = torch.zeros(T + 1, N, device=dev)
        b_rew = torch.zeros(T, N, device=dev)
        b_hr = torch.zeros(T, N, device=dev)   # (--head2-pay) the head's own pay
        b_rpi = b_rpw = b_vpi = b_vpw = b_hrw = b_vhw = None             # (2.3c, --value-parts) the pay parts and their values
        b_hrc = b_vhc = b_vwm = None
        b_done = torch.zeros(T, N, device=dev)
        b_w = torch.zeros(T, N, device=dev)
        b_live = torch.zeros(T, N, device=dev)                           # the intention head was read on that frame
        b_dec = torch.zeros(T, N, device=dev)                            # the left hand's outputs (keys, weapon key) were read on that frame
        b_ll = torch.zeros(T, N, device=dev)                             # (LEGS) the switch to his legs was read on that frame
        b_so = torch.zeros(T, N, device=dev)                             # (--solo-self-drive) in his runs: the switch's lesson silent
        b_lo = torch.zeros(T, N, device=dev)                             # ... his legs moved him on that frame
        b_lx = torch.zeros(T, N, LEGS_D)                             # players), its own draws and their log-probability as it played
        b_lr = torch.full((T, N, 4), -1, dtype=torch.int8, device=dev)
        b_llp = torch.zeros(T, N, device=dev)
        b_lab = torch.full((T, N, 5), -1, dtype=torch.int8, device=dev)   # (--legs-teach) his legs' four choices on that frame
        #                                                                  (-1: no label), and that the stretch was withheld (LEGS_KEEP)
        b_iteach = torch.zeros(T, N, dtype=torch.long, device=dev)       # what the item rule would have chosen
        b_teach = torch.zeros(T, N, 5, dtype=torch.long, device=dev)
        b_aux = torch.zeros(T + 1, N, len(AUX_COLS), dtype=torch.float16)    # (--aux) the simulator's truth, frame by frame
        TS_ = trk_stats_new() if TRK_ON else None                         # (--track) the readout's counters of this rollout
        TK_ = float(TRK_K[0]) if TRK_ON else 0.0                          # (--info-pay) the pay's k in this rollout
        b_ht = torch.zeros(AUX_TW, N, H, dtype=torch.float16) if AUX_TW else None      # (--aux-tail) his memory on the last frames
        b_bel = torch.zeros(T + 1, N, 5)                       # (--aux-fresh, --aux-measure) his belief inputs, raw
        h0 = h.clone()
        b_u2 = b_vh = b_lpi = h2s0 = None
        ms_bel = None    # (2.1, --map-sense) the brain's belief at its
        #                                                                  ticks: the enemy's place (map), valid, the weapon believed in his hand
        b_ws = None          # (2.1, --branch) the judge's shadow pay of each frame (host)
        b_hw = None          # (2.1, --ins-pay-win) the head's pay of each frame: the win chance's change
        b_vw = None    # ... and its own value of it (head2.ins_vv)
        IB_ = IX_ = IU_ = None                                           # (2.1, --ins) the kept readings; the candidates of the next reading; the part of u
        b_lpw = torch.zeros(T, N, device=dev) if (WCR or False) else None # (1.5a, B / 2.4a WMED) the weapon key's log-probability as played
        b_lpf = torch.zeros(T, N, device=dev) if FCR else None          # (1.7, S6) the fire key's
        hb_acc = np.zeros((4, 3), np.float64)         # (1.5a, C) each habit's league frames, his frags and its against it
        b_wd = None     # (1.7c) the table's weapon key action, -1 where his own; (2.1a) the binding's
        if H2:                                                           # (--head2) its ticks' inputs (host, half precision), its value, the
            b_u2 = torch.zeros(T // BK, N, head2_.u_width(H2L), dtype=torch.float16)      # intention's log-probability as played; the
            b_vh = torch.zeros(T + 1, N, device=dev)                     # held outputs made again with the weights it plays with; its start
            b_lpi = torch.zeros(T, N, device=dev)
            H2S.refresh(net.head2)
            if has_snaps and onet.h2_open:
                H2O.refresh(onet.head2)
            h2s0 = H2S.snap()
        b_kd = b_kx = b_kl = b_lpk = None
        b_kqd = b_kqx = b_kql = b_lpq = b_sv = b_km = SV_ = None         # (2.1) the quiet layer as played; the stay value; the keep readings
        KQG_PLAY = 0.0
        b_ok = b_oc = b_ol = b_oon = b_lpo = b_x = b_c = b_p = b_xm = OX_ = None
        b_wl = None    # (1.7, WAYS) the readings his way counted at (the simulators')
        b_lpwy = None  # ... and its log-probability as played
        if KEEP:                                                         # (1.4c) the keep choice: drawn (1 re-decide), what it read, the
            b_kd = torch.zeros(T, N, device=dev)                         # readings it decided (the simulators' keep_live, his seats), its
            b_kx = torch.zeros(T, N, head2_.KEEP_F, device=dev)          # log-probability as played; the simulators' numbers for the next
            b_kl = torch.zeros(T, N, device=dev)                         # frame carried from rollout to rollout
            b_lpk = torch.zeros(T, N, device=dev)
            KF_ = C.get("kf")
            if KF_ is None:
                KF_ = torch.zeros(N, head2_.KEEP_FEAT + (0), device=dev)
            KG_PLAY = float(net.head2.keep_g)                            # (each network's share, read once a rollout)
            if STAY is not None or KQ or False:                          # (2.1) the stay value at each keep reading (held between), what the
                b_sv = torch.zeros(T, N, device=dev)                     # keep choice's lesson reads; the keep readings of his seats with a
                b_km = torch.zeros(T, N, device=dev)                     # target (whoever decided them: the lesson is silent)
            if KQ:                                                       # (2.1) the quiet layer: drawn (1 re-decide), what it read, the readings
                b_kqd = torch.zeros(T, N, device=dev)                    # it decided (keep_live 2, his seats), its log-probability as played
                b_kqx = torch.zeros(T, N, head2_.KEEPQ_F, device=dev)
                b_kql = torch.zeros(T, N, device=dev)
                b_lpq = torch.zeros(T, N, device=dev)
                KQG_PLAY = float(net.head2.keepq_g)
            if CMB:                                                      # (1.7) the combat order: its kind and candidate drawn, where it was asked
                JK_ = T // BK                                            # and counted (his seats), where a new kind took the target's place, its
                b_ok = torch.zeros(T, N, dtype=torch.long, device=dev)   # log-probability as played; the candidates of each keep reading (on the
                b_oc = torch.zeros(T, N, dtype=torch.long, device=dev)   # host: their numbers, the situation's, their places)
                b_ol = torch.zeros(T, N, device=dev)
                b_oon = torch.zeros(T, N, device=dev)
                b_lpo = torch.zeros(T, N, device=dev)
                b_x = torch.zeros(JK_, N, CMB_ROWS, CMB_F, dtype=torch.float16)
                b_c = torch.zeros(JK_, N, CMB_NCTX, dtype=torch.float16)
                b_p = torch.zeros(JK_, N, CMB_ROWS, 3, dtype=torch.float16)
                b_xm = torch.zeros(JK_, dtype=torch.bool)               # (the readings that had them)
                OX_ = C.get("ox")                                        # (made after the tick's frame: carried over to the next rollout)
            CG_PLAY = float(net.head2.cmb_g) if CMB else 0.0
            CG_OPP = (float(onet.head2.cmb_g) if CMB and has_snaps and not HEADL and onet.h2_open and head2_.has_cmb(onet.head2) else 0.0)
            KG_OPP = (float(onet.head2.keep_g) if has_snaps and not HEADL and onet.h2_open and head2_.has_keep(onet.head2) else 0.0)
        if HELD:                                                         # (2.1c) the held draw: each seat's random numbers (held for its trip), its
            NI_H = ACTION_DIMS[I_HEAD]                                   # trip's coin, whether its target ended (the simulators', after the last
            HD_ = C.get("hd")                                            # frame), what the keep choice would read (his target: column 2)
            if HD_ is None:
                HD_ = dict(g=-torch.log(-torch.log(torch.rand(N, NI_H, generator=HGEN, device=dev).clamp(1e-12, 1.0 - 1e-7))),
                           on=torch.zeros(N, dtype=torch.bool, device=dev), te=torch.ones(N, dtype=torch.bool, device=dev),
                           kf=torch.zeros(N, head2_.KEEP_FEAT + (0), device=dev))
            HG_PLAY = float(net.head2.held_g)
            HG_OPP = float(onet.head2.held_g) if (has_snaps and not HEADL and onet.h2_open) else 0.0
            b_hfr = torch.zeros(T, N, dtype=torch.bool, device=dev)      # the frames a seat's numbers were drawn anew; the frames it was on the held draw
            b_hchg = torch.zeros(T, N, dtype=torch.bool, device=dev)     # (a readout: the proof's worst frame) a change of target mid-trip on the frame
            b_hon = torch.zeros(T, N, dtype=torch.bool, device=dev)
            HD_CNT = torch.zeros(5, device=dev)                          # his seat-frames; on the held draw; readings applied there; of them a new draw; a change mid-trip
        NR_ = NRP_ = None                                                # (2.3c, --near23) THE NEARBY ROWS: their logits as played (held from a keep
            #                                                              row on a held trip, of the 17; his seat-frames bound; readings; -; -)
        VIA_ = VIAP_ = None                                              # (2.4b, --via24) learned via-point waypoint bend
        b_prf = b_stk = None                                             # (readouts: the proof's worst frame) the plan's refreshes, the slow halves' ticks
        PIH_PLAY = bool(PIH and PLAN is not None)                        # (2.1d) the plan inside the head is played: its odds of every seat made and
        b_pull = TL0_ = b_xp = None                                      # held here, OUTSIDE the readouts' guard (with the pull they are part of play:
        if PIH_PLAY:                                                     # a failure stops the run). The odds carried over; the run's count of keep
            NHP_ = len(PLAN_L["horizons"])                               # readings (its refresh every `every`); the pull's strength and horizon of
            PEV_ = int(PLAN_L["every"])                                  # his seats (this rollout's network) and the league's (its own file's; none
            PJ0_ = int(C.get("pj", 0))                                   # without the plan or with its head shut)
            PU_ = torch.full((N, NHP_, NI_H), 1.0 / NI_H, device=dev)    # (even odds: a reset, a seat without a plan)
            PL_ = C.get("pl")
            if PL_ is None:
                PL_ = PU_.clone()
            PREF_ = torch.zeros(N, dtype=torch.bool, device=dev)         # (refreshed since the last reading: the plan's rows)
            PO_ON = bool(True and has_snaps and onet.h2_open and head2_.has_plan(onet.head2))
            PG_PLAY = float(net.head2.pull_g)
            PG_OPP = float(onet.head2.pull_g) if PO_ON else 0.0
            PH_ = int(round(float(net.head2.pull_h)))
            PHO_ = int(round(float(onet.head2.pull_h))) if PO_ON else 0
            PFL_ = float(H2L["slowplan"]["floor"])
            if has_snaps:                                                # (a new league network: its seats' odds from its own plan now, or even)
                PL_ = torch.where(snap_players[:, None, None], head2_.plan_odds(onet.head2, H2O.s) if PO_ON else PU_, PL_)
            MINE_P = ((~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)).float()
            PGS_ = (MINE_P * PG_PLAY + (1.0 - MINE_P) * PG_OPP)[:, None]  # [N, 1] each seat's strength
            PHS_ = torch.where(MINE_P > 0, torch.full((N,), PH_, dtype=torch.long, device=dev), torch.full((N,), PHO_, dtype=torch.long, device=dev))
            b_pull = torch.zeros(T, N, NI_H, dtype=torch.float16, device=dev)    # the pull on his seats' target logits a frame, as played
            PRF_ = torch.arange(0, N, max(1, a.minibatches), device=dev)  # (the pull's proof: these players' inputs at full precision as
            b_xp = torch.zeros(T, len(PRF_), OBS_DIM, device=dev)          # played; the stored float16 rest equal them: rounded at the source)
        SH_PLAY = bool(False and PIH_PLAY)                               # (2.1e) the slow halves of every seat, stepped here OUTSIDE the readouts'
        SH_R = SH_ROWS = SH_RNOW = None                                  # guard (they are part of play: a failure stops the run); his network's dials
        if SH_PLAY:                                                      # (this rollout's), a league network's from its own file (none: no halves, or
            MINE_S = (~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)   # its head shut: its seats' halves stand still,
            SO_ON = bool(has_snaps and onet.h2_open and head2_.has_slow(onet.head2))                  # mix 0, back 0)
            MX_P, BK_P, PK_P = head2_.slow_dials(net.head2)
            MX_O, BK_O, PK_O = head2_.slow_dials(onet.head2) if SO_ON else (0.0, 0.0, 1)
            MXS_ = (MINE_S.float() * MX_P + (~MINE_S).float() * MX_O)[:, None]    # [N, 1] each seat's mix of the pull's source
            SH_MIXED = bool(MX_P > 0 or MX_O > 0)                        # (none: the pull is 2.1d's own sums, to the bit)
            SH_HV = (net.head2.slow, onet.head2.slow if SO_ON else None)
            NM_S = int(MINE_S.sum())
            SH_IDX = torch.full((N,), -1, dtype=torch.long, device=dev)  # (his seats' index among his seats: the lesson's sequences)
            SH_IDX[MINE_S] = torch.arange(NM_S, device=dev)
            SH_S0 = SHS.s[:, MINE_S].clone()                             # (his seats' halves at the rollout's start: the lesson's start, detached)
            SH_ACC = torch.zeros(SHS.K, 6, dtype=torch.float64, device=dev)   # (his ticks by cause: clock, trip end, change; all; the odds' moves:
            SH_FTV = torch.zeros(2, dtype=torch.float64, device=dev)     # the sum of the total variation, ticks counted; the fast plan's the same)
            SH_RT, SH_RG, SH_RX, SH_RC, SH_RZ, SH_RPF = [], [], [], [], [], []   # (his ticks' rows: frame, seat, inputs, causes, resets, the fast plan's odds)
            PLF_ = C.get("plf")                                          # (the fast plan refreshed since the seat's last reset: its moves counted)
            if PLF_ is None:
                PLF_ = torch.zeros(N, dtype=torch.bool, device=dev)
            PCFS_ = torch.full((SHS.K, 4, N), -1, dtype=torch.long, device=dev)   # (each half's replayed pull at k 0, 0.5, 1, 2: the pick at the last
            PCFS_N = torch.zeros(SHS.K, 4, device=dev)                   # reading, the changes mid-trip)
        OUT_PLAY = bool(False and PIH_PLAY and True)                      # (2.1f) the outlook: its term on the target scores of every seat whose network
        b_out = b_ow = OUT_R = OUT_ROWS = None                           # plays one (his: this rollout's dials; a league network: its own file's), made
        OTR_ = None                                                      # from the head's state this frame's outputs read, OUTSIDE the readouts' guard
        if OUT_PLAY:                                                     # (part of play: a failure stops the run); the trial trips; the win stream;
            OG_P, OK_P = head2_.out_dials(net.head2)               # his decision readings' rows for the lesson (inside its guard)
            OO_ON = bool(has_snaps and onet.h2_open and head2_.has_out(onet.head2))
            OG_O, OK_O = head2_.out_dials(onet.head2) if OO_ON else (0.0, 0)
            OO_ON = OO_ON and OG_O > 0
            OT_ON = bool(OG_P > 0 or OO_ON)                              # (a term is played this rollout: none at strength 0, to the bit)
            OCL_ = float(OUT_L["clip"])
            MINE_O = ((~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev))
            if OT_ON:
                b_out = torch.zeros(T, N, NI_H, dtype=torch.float16, device=dev)   # the term on his seats' target logits a frame, as played
            b_ow = torch.zeros(T, N, device=dev)                         # the win-chance part of the pay a frame (win_raw x the gain): the win labels
            TR_PLAY = float(OUT_TR[0])                                   # the trial trips' share of this rollout
            OTR_ = C.get("otr")                                          # (a trial trip carried over from the last rollout: held to its end)
            TR_ON = bool(TR_PLAY > 0 or (OTR_ is not None and bool(OTR_["any"])))
            if TR_ON and OTR_ is None:
                OTR_ = dict(trial=torch.zeros(N, dtype=torch.bool, device=dev), goal=torch.zeros(N, dtype=torch.long, device=dev), any=False)
            TGT_T = torch.from_numpy(TGT_OK).to(dev).float() if TR_ON else None    # (the targets each seat's map has: a trial goal among them)
            OCHG_ = None                                                 # (this frame's first-order readout: the held draw's pick without the term differs)
            OCNT_ = torch.zeros(7, dtype=torch.float64, device=dev)      # his readings on held trips (the rows); decisions among them; on trial trips;
            #                                                              trial trips begun; his own readings with a term played; the pick changed by it;
            #                                                              frames of a trial trip left in a target lesson after the mask (must be 0)
            OCT_ = None                                                  # (each seat's "in control" by his own readout at its head's last tick: the split)
            OCO_ = head2_._offs(H2L).get("ctrl", (0, 0))
            if OCO_[1] > OCO_[0] and head2_.ctrl_src(H2L) != "none":
                OCT_ = C.get("octl")
                if OCT_ is None:
                    OCT_ = torch.zeros(N, dtype=torch.bool, device=dev)
            OR_T, OR_I, OR_S, OR_G, OR_D, OR_TR, OR_C, OR_B = [], [], [], [], [], [], [], []   # (the rows: frame, seat, state, goal, decision, trial,
            OG_R, OND_R, OHFA_ = [], [], None                            # control, base scores; per reading: the goals, a new draw since the last)
        O22_PLAY = bool(False and OUT_PLAY)                                # (2.2a, --out22) the description's numbers asked of the simulators at each
        TRKP = bool(O22_PLAY or True)                                     # (2.2b) the tracker's rows and rings (its truths a frame) with or without the outlook
        WOX_ = bool(CMB or O22_PLAY or True or False)                    # tick's frame; the desc term (made at a keep reading, held to the next); his
        DOX_ = DSC_ = b_o22 = b_owi = b_vwi = O22_R = O22_ROWS = O22_NOW = TRK_NB = TRK_CB = TRK_CT = None   # seats' rows' desc inputs; the truths a frame;
        NF_B, NF_D, DR_FAIL = [0], [0], [False]                         # (the review: the seats with a non-finite outlook a reading; 2.2a's rows failed)
        if O22_PLAY:                                                     # the rings of the tracker; the attack readouts
            DOX_ = C.get("dox")
            DSC_ = C.get("dsc") or dict(term=torch.zeros(N, NI_H, device=dev), term_o=torch.zeros(N, NI_H, device=dev), sit=None, tgt=None, trk=None)
            OS_P = head2_.out_src(net.head2)
            OS_O = head2_.out_src(onet.head2) if OO_ON else 0
            O22_NOW = C.get("o22now")
            if O22_NOW is None:
                O22_NOW = np.zeros((N, len(tracker_.O22)), np.float32)
            b_o22 = torch.zeros(T, N, len(tracker_.O22), dtype=torch.float16)   # (host, half precision: each seat's numbers after each step; the
            #                                                              two win streams at full precision in b_ow, b_owi)
            b_owi = torch.zeros(T, N, device=dev)                        # the win chance with the items x the gain (segw, winit8)
            b_vwi = torch.zeros(T + 1, N, device=dev)                    # the head's second value a frame (segw's bootstrap; its own lesson's GAE)
            DR_SIT, DR_TGT, DR_EB, DR_OK = [], [], [], []                # (aligned with OR_*: the desc inputs of each row, its stack edge's bin, inputs or not)
            DR_TIN, DR_PTS = [], []                                      # (2.2a, the pass odds' rows: the tracker's input, the places)
            ATK_ = torch.zeros(5, 6, dtype=torch.float64, device=dev)    # by stack edge bin: his readings, on the enemy target, the tracker's he-dies-first
            #                                                              sum, I-die-first sum, the readings with them, (spare)
            O22_IX = {c_: list(E_.AUX_COLS).index(c_) for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")}
            DPLAY_ = bool((OG_P > 0 and OS_P == 1) or (OO_ON and OS_O == 1))     # (desc's term plays this rollout: its inputs are part of play)
            FOE_ = np.arange(N) ^ 1
            TRK_G0[upd] = TRK_G[0]
            if TRK_RING[0] is None:
                TRK_RING[0] = control_.Ring(dict(tick=BK, every=int(TRK_L["every_near"]), horizon=int(TRK_L["h_near"]), width=int(TRK_L["width"]) + 7), N, T)
                TRKC_RING[0] = control_.Ring(dict(tick=BK, every=int(CTL_L["every"]), horizon=int(CTL_L["horizon"]), width=len(TRK_L["obs_cols"])), N, T)
                TRK_HIST[0] = tracker_.History(N, int(TRK_L["h_near"]) + T + 4 * BK)
                print("2.2a tracker: the near ring {} slots x {} x {} ({:.2f} GB), the in-control ring's own columns {} slots x {} ({:.2f} GB), the history "
                      "{} frames ({:.2f} GB), on the host".format(TRK_RING[0].S, N, TRK_RING[0].L["width"], TRK_RING[0].nbytes() / 1e9, TRKC_RING[0].S,
                                                                 TRKC_RING[0].L["width"], TRKC_RING[0].nbytes() / 1e9, TRK_HIST[0].F,
                                                                 TRK_HIST[0].nbytes() / 1e9), flush=True)
        if True and not O22_PLAY:                                         # (2.2b) the tracker's own rows and rings, as 2.2a's (its truths a frame: o22)
            O22_NOW = C.get("o22now")
            if O22_NOW is None:
                O22_NOW = np.zeros((N, len(tracker_.O22)), np.float32)
            O22_IX = {c_: list(E_.AUX_COLS).index(c_) for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")}
            FOE_ = np.arange(N) ^ 1
            TRK_G0[upd] = TRK_G[0]
            if TRK_RING[0] is None:
                TRK_RING[0] = control_.Ring(dict(tick=BK, every=int(TRK_L["every_near"]), horizon=int(TRK_L["h_near"]), width=int(TRK_L["width"]) + 7), N, T)
                TRKC_RING[0] = control_.Ring(dict(tick=BK, every=int(CTL_L["every"]), horizon=int(CTL_L["horizon"]), width=len(TRK_L["obs_cols"])), N, T)
                TRK_HIST[0] = tracker_.History(N, int(TRK_L["h_near"]) + T + 4 * BK)
                print("2.2b tracker: the near ring {} slots x {} x {} ({:.2f} GB), the in-control ring's own columns {} slots x {} ({:.2f} GB), the "
                      "history {} frames ({:.2f} GB), on the host".format(TRK_RING[0].S, N, TRK_RING[0].L["width"], TRK_RING[0].nbytes() / 1e9,
                                                                       TRKC_RING[0].S, TRKC_RING[0].L["width"], TRKC_RING[0].nbytes() / 1e9,
                                                                       TRK_HIST[0].F, TRK_HIST[0].nbytes() / 1e9), flush=True)
        FG_ = FGR_ = None                                                # (2.2b, --fight22) THE FIGHT NETWORK'S PLAY: its readings at each keep reading, the
        fnet_ = FN_ACT
        MINE_F = (~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)
        MI_F = torch.nonzero(MINE_F, as_tuple=True)[0]                # (his seats' indices: the rows kept for the lesson)
        NM_F = int(len(MI_F))
        SI_F = torch.full((N,), -1, dtype=torch.long, device=dev)
        SI_F[MI_F] = torch.arange(NM_F, device=dev)
        FGO_ = bool(has_snaps and FN_OPP_ON[0])                       # (the league network's own fight network this rollout)
        FG_ = C.get("fg")
        if FG_ is None:
            gfn_ = lambda: -torch.log(-torch.log(torch.rand(N, 4, generator=FGEN, device=dev).clamp(1e-12, 1.0 - 1e-7)))   # noqa: E731
            FG_ = dict(S=torch.zeros(N, 4, device=dev), W=torch.zeros(N, HAND_D, device=dev), V=torch.zeros(N, 2, device=dev),
                       valid=torch.zeros(N, 4, dtype=torch.bool, device=dev), cand=torch.zeros(N, dtype=torch.long, device=dev),
                       gf=gfn_(), on=torch.zeros(N, dtype=torch.bool, device=dev), prac=torch.zeros(N, dtype=torch.bool, device=dev),
                       pk=torch.zeros(N, dtype=torch.long, device=dev), pc=torch.zeros(N, dtype=torch.long, device=dev),
                       pt=torch.zeros(N, dtype=torch.long, device=dev), pw=torch.full((N,), -1, dtype=torch.long, device=dev),
                       pout=torch.zeros(N, dtype=torch.bool, device=dev), met=torch.zeros(N, dtype=torch.bool, device=dev),
                       st=torch.zeros(N, 7, device=dev), F=None, japp=torch.full((N,), -1, dtype=torch.long, device=dev),
                       pe=torch.full((N,), -1, dtype=torch.long, device=dev), has=torch.zeros(N, 9, dtype=torch.bool, device=dev),
                       pvp=torch.zeros(N, 4, dtype=torch.bool, device=dev), parr=torch.zeros(N, dtype=torch.bool, device=dev),
                       ph=torch.zeros(N, dtype=torch.long, device=dev))
        GG_F = torch.where(MINE_F, torch.full((N,), float(FGT_GV[0]), device=dev), torch.full((N,), float(FN_OPP_D[0] if FGO_ else 0.0), device=dev))
        GW_F = torch.where(MINE_F, torch.full((N,), float(FGT_WV[0]), device=dev), torch.full((N,), float(FN_OPP_D[1] if FGO_ else 0.0), device=dev))
        PR_F = float(PRACT_V[0])
        PFR_F = int(round(a.practice_secs / 0.025))
        J_F = T // BK
        FX_ = torch.zeros(J_F, NM_F, int(FL["width"]), dtype=torch.float16)          # (host) his seats' inputs at each reading
        FV_ = torch.zeros(J_F + 1, NM_F, 2, device=dev)                             # ... the two forecasts as played (the last: the frame after)
        FVAL_ = torch.zeros(J_F, NM_F, 4, dtype=torch.bool, device=dev)            # ... the valid options
        FPAY_ = torch.zeros(T, NM_F, 3, device=dev)                                  # ... his pay a frame: items, fight, win (the paid win part)
        FDN_ = torch.zeros(T, NM_F, device=dev)
        FRD_ = torch.zeros(J_F, NM_F, dtype=torch.bool)         # (2.2e/2.5a) ... a reading in a drill/course (left out of every lesson)
        FLSE_ = []                                                                  # ... at his readings: the items left in the list and the four (log-sum-exps)
        FEV_ = []                                                                   # ... his decisions: (t, seat, opt, pick, at_draw, prac, on, lp,
        #                                                                             valid list, valid practice, items row, dealt weapon, owned)
        FPS_ = dict(t=[], i=[], tin=[], G=[], pts=[], ok=[])                         # ... the pass odds' rows (every --fight-pass-every of his seats)
        b_jl = torch.zeros(T, N, dtype=torch.bool, device=dev)        # the frames his target came from the one list with the fight options
        b_jx = torch.zeros(T, N, 4, dtype=torch.float16, device=dev)  # ... the four scores as played there (shut: NEG)
        b_jp = torch.zeros(T, N, dtype=torch.long, device=dev)        # ... the list's pick (0 .. 16 a target, 17 .. 20 a fight option)
        b_fw = torch.zeros(T, N, HAND_D, dtype=torch.float16, device=dev)   # what was added to the weapon key's logits (FGT_W x its scores, a dealt weapon)
        b_fpr = torch.zeros(T, N, dtype=torch.bool, device=dev)       # the frames of a practice trip
        FC_ = torch.zeros(64, dtype=torch.float64, device=dev)        # (counters: see the record)
        FCW_ = torch.zeros(4, HAND_D, dtype=torch.float64, device=dev)   # (the weapon in hand out of fights, by the fight option he is on)
        FSZ_ = torch.zeros(8, dtype=torch.float64, device=dev)        # (sizes: the list's two parts, the weapon's two parts, frames)
        b_lev = None
        b_lev = torch.zeros(T, N, dtype=torch.float16, device=dev)   # network's on his seats; a league file's own on its seats, x its own share),
        if FG_.get("lev") is None:                               # held between readings; what it added to "the enemy" a frame, as played
            FG_["lev"] = torch.zeros(N, device=dev)              # (his seats: the learner adds it again, to the bit)
            FG_["levadd"] = torch.zeros(N, device=dev)
            FG_["fsince"] = torch.full((N,), 1e9, device=dev)    # (readouts: frames since his last frag)
        LV_G = float(LEV_GV[0]) if (UPD_DONE0 + upd) > int(a.lev_from) else 0.0   # (--lev-from: 0 on the rollouts of the run's first updates, by its own count)
        LVC_ = torch.zeros(5, 6, dtype=torch.float64, device=dev)   # (readouts at his readings, by state: ahead, level, behind, after a frag, all,
        #                                                           any: n, the lever summed, |lever| summed, heads for the enemy, its share summed)
        LVF_ = torch.zeros(4, dtype=torch.float64, device=dev)   # (his living seat-frames; his frags; his damage dealt's pay; on "the enemy")
        LVMAX_ = torch.zeros((), dtype=torch.float64, device=dev)   # (the largest |lever| at his readings)
        if PLAN is not None and not PLAN_OFF[0]:                                             # (2.1c, --plan) the slow plan in shadow: at each keep reading the head's
            try:
                JP_ = T // BK                                                # state and his fast target odds (all seats; his rows marked), the rows
                b_ps = torch.zeros(JP_, N, int(PLAN_L["head"]), device=dev)  # where his plan was refreshed; its held odds per seat (carried over); the
                b_pf = torch.zeros(JP_, N, NI_H, device=dev)                 # pull's counterfactual picks at each strength; the actual changes'
                b_prow = torch.zeros(JP_, N, dtype=torch.bool, device=dev)   # kinds (the ones still waiting for their 2 s: a list)
                if not PIH:                                                  # (2.1d: the odds above, outside this guard)
                    NHP_ = len(PLAN_L["horizons"])
                    PEV_ = int(PLAN_L["every"])
                    PL_ = C.get("pl")
                    if PL_ is None:
                        PL_ = torch.full((N, NHP_, NI_H), 1.0 / NI_H, device=dev)
                    PREF_ = torch.zeros(N, dtype=torch.bool, device=dev)     # (refreshed since the last reading)
                PK_ = (0.0, 0.5, 1.0, 2.0)
                PCF_ = torch.full((len(PK_), N), -1, dtype=torch.long, device=dev)   # (each strength's pick at the last reading, -1: none)
                PCF_ON = torch.zeros(N, dtype=torch.bool, device=dev)        # (on the held draw at the last reading)
                PROLL_ = torch.zeros(N, dtype=torch.bool, device=dev)        # (numbers drawn anew since the last reading)
                PCF_N = torch.zeros(len(PK_), device=dev)                    # (the counterfactual changes mid-trip)
                PCH_ = torch.zeros(4, device=dev)                            # actual changes: n; news; against the plan; (back within 2 s: below)
                PBK_ = dict(seat=torch.zeros(0, dtype=torch.long, device=dev), old=torch.zeros(0, dtype=torch.long, device=dev),
                            t0=torch.zeros(0, dtype=torch.long, device=dev), back=torch.zeros(0, dtype=torch.bool, device=dev),
                            alive=torch.zeros(0, dtype=torch.bool, device=dev))
            except Exception:
                plan_fail()
            if not CK_OFF[0]:                                    # (b22r) the change kinds' list beside PBK_ and their counts (readouts)
                try:
                    CK_S, CK_NB = chgk_.new_state(dev)
                except Exception:
                    ck_fail()
        BS_ = C.get("bs")                                                # (--belief) its live state; kept at the start for the update
        if True and WV_ST[0] is None:                                   # (--win-value) the per-seat stream, carried from rollout to rollout
            WV_ST[0] = wv_.Stream(WV_L, N, "cpu", group=2)            # (on the host: a few vectors a frame)
        if FOD_ON:                                                       # (--fight-odds, 1.7b) this rollout's first global row; the ring
            FOD_G0[upd] = FOD_G[0]
            if FOD_RING[0] is None:
                FOD_RING[0] = fightodds_.Ring(FOD_L, N, T)
                print("fight odds: the ring of states, {} slots of {} x {} ({:.2f} GB on the host)".format(
                    FOD_RING[0].S, N, FOD_L["width"], FOD_RING[0].nbytes() / 1e9), flush=True)
        if SPR_ON:                                                       # (--space-read, 2.0b) this rollout's first global row; the ring
            SPR_G0[upd] = SPR_G[0]
            if SPR_RING[0] is None:
                SPR_RING[0] = spaceread_.Ring(SPR_L, N, T)
                print("space: the ring of states, {} slots of {} x {} ({:.2f} GB on the host)".format(
                    SPR_RING[0].S, N, SPR_L["width"], SPR_RING[0].nbytes() / 1e9), flush=True)
        if CTL_ON:                                                       # (--control) this rollout's first global row; the ring
            CTL_G0[upd] = CTL_G[0]
            if CTL_RING[0] is None:
                CTL_RING[0] = control_.Ring(CTL_L, N, T)
                print("control: the ring of states, {} slots of {} x {} ({:.2f} GB on the host)".format(
                    CTL_RING[0].S, N, CTL_L["width"], CTL_RING[0].nbytes() / 1e9), flush=True)
        bs0 = None
        if BS_ is not None:
            assert float(BS_.cnt.abs().max()) == 0.0, "the belief's rollout must start on a tick's boundary"
            bs0 = BS_.s.clone()
        if HEADL:                                                        # (--head) the rollout's events, win labels; the ring folded and
            t_hd = time.time()                                           # re-run as the slow memory's; he plays from the state the update
            b_ev = torch.zeros(HD_J, N, HEADL["ev"], device=dev)         # re-runs; its start kept for the update
            b_wg = torch.full((T, N), -1.0, device=dev)                  # (win_game, win_band of each frame: none until read)
            b_wb = torch.full((T, N), -1.0, device=dev)
            HS_O.g = HS.g                                                # (a league network whose head is shut skipped the frames)
            if RINGH is not None:
                RINGH.trim(net.head)
                head_.refresh(net.head, HS, RINGH.state_all(net.head))
            HD_RS0, HD_PEND, HD0 = HS.rs.clone(), [], HS.snap()
            hd_secs = [time.time() - t_hd, 0.0]
        if SLOW:                                                         # (--slow-mem) the ring's ticks beyond its length folded into its
            t_sl = time.time()                                           # stored state; he plays from the state the update re-runs
            RING.trim(net.slow)
            SM.s = RING.state_all(net.slow) * (1.0 - SM.rs)[:, None]
            SL_RS0, SL_PEND, SL_S0 = SM.rs.clone(), [], SM.s.clone()
            sl_secs = [time.time() - t_sl, 0.0]
        raw, agg, agg_map = [], {}, {}
        trips = []                                                       # (WAYS) his finished trips: they join WAY_STORE after the rollout
        lk = [0, 0]                                                      # league matches: learner kills, snapshot kills
        t_roll = time.time()                                             # (the record's "time": the rollout's seconds, the learning step's)
        RP_ = dict(net=0.0, legs_net=0.0, send=0.0, wait=0.0, gather=0.0)   # (time.rollout_parts) the trainer's seconds of the rollout by part
        for t in range(T):
            if stop is not None and stop.is_set():                       # (--overlap) the run is over: the rollout is let go
                return None
            tp0_ = time.perf_counter()
            if keep_raw:
                raw.append((obs) if obs_count < OBS_FREEZE else obs[np.random.rand(len(obs)) < 0.005].copy())
            xh_gpu_ = None
            xc_ = torch.from_numpy(norm(obs))
            x = xc_.to(dev)
            w24_t = torch.from_numpy(w24_np).to(dev) if (W24_ON and w24_np is not None) else None
            if b_w24 is not None and w24_t is not None:
                b_w24[t] = w24_t.half()
            rd_t = None                                                  # (2.2e, RDRILL) this frame's drill seats: told to the hands, kept for the learner
            b_rdx[t] = torch.from_numpy(np.asarray(rdr_np) > 0).to(dev)
            rdh_ = np.asarray(rdr_np) == 1
            rdt_ = torch.from_numpy(rdh_).to(dev)
            b_rdr[t] = rdt_
            rd_t = rdt_.float() if bool(rdh_.any()) else None
            if False or MOVE25_ON:                                  # (2.3b/2.5b) 3 and 4 course; 4 a rocket/gun course
                b_rce[t] = torch.from_numpy((np.asarray(rdr_np) == 3) | (np.asarray(rdr_np) == 4)).to(dev)
                b_rcr[t] = torch.from_numpy(np.asarray(rdr_np) == 4).to(dev)
            if ATT_MEM:
                b_hq[t] = h.half().cpu()
            ev_ = None
            TRNEW_ = OBASE_ = OCHG_ = None                               # (2.1f) this frame's trial draws, base scores, first-order change
            bt_t = None
            if TOK_ is not None:                                         # (v0.4.1) the last tick's answer turned to his pose now
                pose_, zm_ = btoken_.pose_from_aux(aux, AUXC_)
                TOK_.see(obs)
                bt16_ = torch.from_numpy(TOK_.features(pose_, zm_))
                b_btok[:, t] = bt16_
                bt_t = bt16_.to(dev).float()
            xlu_ = torch.from_numpy(legs_x).to(dev) if UNI_ON else None  # (--legs-feat, --legs-guide) the branch's inputs of this frame
            xlu_o_ = xlu_ if xlu_ is not None else (torch.from_numpy(legs_x).to(dev) if (has_snaps and getattr(onet, "_uni_on", False) and legs_x is not None) else None)
            if HEADL and (HS.g + 1) % HD_K == 0:                         # (--head) a tick: the simulators' events since the last
                ev_ = head_events()
                b_ev[t // HD_K] = ev_
            O22_FR = O22_NOW if TRKP else None                           # (2.2a) the truths at this frame (after the step before)
            with torch.no_grad():
                if O22_PLAY and t % BK == 0 and DOX_ is not None and (DPLAY_ or not O22_OFF[0]):   # (2.2a) A KEEP READING: the description of every
                    try:                                                 # seat's 17 targets and the situation (the simulators' numbers after the tick's
                        sit_, tgt_, trr_, tin_ = o22_inputs(net, BS_.s, x, TOK_, DOX_)   # frame, the brain's state and token of that tick, his inputs of
                        DSC_ = dict(DSC_, sit=sit_, tgt=tgt_, trk=trr_, tin=tin_, pts=DOX_[2][:, :NI_H])   # this frame), the desc term of the seats whose
                        #                                                  network plays it (2.2a, the pass odds' rows: the tracker's input, the places)
                        if OG_P > 0 and OS_P == 1:                                   # held to the next reading
                            DSC_["term"] = desc22_.term(net.head2.dsc, DSC_L, H2S.s, sit_, tgt_, OG_P, OK_P, nonfinite=NF_D)
                        if OO_ON and OS_O == 1:
                            sio_ = o22_league_sit(onet, BS_.s, x, sit_, DOX_)
                            DSC_["term_o"] = desc22_.term(onet.head2.dsc, DSC_L, H2O.s, sio_, tgt_, OG_O, OK_O, nonfinite=NF_D)
                    except Exception:
                        if DPLAY_:                                       # (desc's term plays: part of play, a failure stops the run as the built
                            raise                                        # outlook's would)
                        DSC_ = dict(DSC_, sit=None, tgt=None, trk=None, tin=None, pts=None)
                        o22_fail()
                if OUT_PLAY and OT_ON and t % BK == 0 and not (O22_PLAY and OS_P == 1) and OG_P > 0:   # (the review: the built term's seats whose
                    NF_B[0] += outlook_.nonfinite_rows(outlook_.outlook(net.head2.out, H2S.s)[:, OK_P])   # outlook is not finite: 0, counted)
                OT_ = CMB and t % BK == 0 and OX_ is not None            # (1.7) a keep reading (the frame after the head's tick): the order made
                if OT_:                                                  # before the frame's step from the candidates the simulators made after
                    X_ = torch.from_numpy(OX_[0]).to(dev).float()       # the tick's frame, the brain's odds written in (its state is the tick's),
                    Cc_ = torch.from_numpy(OX_[1]).to(dev).float()      # held to the next reading: its adds on the targets and the way play from
                    if PASS:                                             # this frame on, as the learning step reads them (segment j: reading j)
                        X_[..., CMB_PASS0:CMB_PASS0 + 3] = torch.sigmoid(net.passr(BS_.s, X_)).to(X_.dtype)
                    j_ = t // BK
                    b_x[j_], b_c[j_], b_p[j_], b_xm[j_] = X_.half().cpu(), Cc_.half().cpu(), torch.from_numpy(OX_[2]), True
                    H2S.order_tick(net.head2, X_, Cc_)
                    if has_snaps and onet.h2_open and head2_.has_cmb(onet.head2):
                        H2O.order_tick(onet.head2, X_, Cc_)
                if HEADL:
                    t_hd = time.time()
                    logits, val, h = net.step(x, h, hd=HS, ev=ev_, xl=xlu_)
                    if RINGH is not None and HS.ticked:                  # (--head) the tick's input, for the ring
                        HD_PEND.append((HS.u.half().cpu(), HS.r_tick.cpu()))
                    hd_secs[0] += time.time() - t_hd
                elif b_ref is not None:                                  # (3.1a, the hold) the learner, then the reference on the same inputs (the
                    g2_m = H2S.adds(net.head2) if H2 else None           # item picker's plan as the learner's own made it) and its own memory
                    logits, val, h = net.step(x, h, sm=SM, xl=xlu_, bt=bt_t, g2=g2_m, rd=rd_t, w24=w24_t)
                    zl_m = net.zl
                    tr0_ = time.perf_counter()
                    _, _, h_ref = REF.step(x, h_ref, sm=SM, xl=xlu_, bt=bt_t, g2=g2_m, rd=rd_t, w24=w24_t)
                    b_ref[t] = hold_lsm(hands_logits(REF, REF.zl, REF.uni_parts(xlu_)[1]), REF_SL_).clamp(min=-1e4).to(HOLD_REF_DT).cpu()
                    RP_["ref_net"] += time.perf_counter() - tr0_
                    net.zl = zl_m
                    if False or MOVE25_ON:
                        val = torch.where(b_rce[t], net.vr(net.zl).squeeze(-1), val)
                    if H2:                                               # (the same as below)
                        b_vh[t] = head2_.value(net.head2, H2S.s, h)
                        if b_vhw is not None:
                            b_vhw[t] = net.h2vw(torch.cat([H2S.s, h], -1)).squeeze(-1).float()
                            b_vh[t] = b_vh[t] + b_vhw[t]
                        if b_vhc is not None:
                            b_vhc[t] = net.h2vc(torch.cat([H2S.s, h], -1)).squeeze(-1).float()
                            b_vh[t] = b_vh[t] + b_vhc[t]
                        if b_vw is not None:
                            b_vw[t] = head2_.value_w(net.head2, H2S.s, h)
                        s_keep_ = H2S.s
                        s_keep_o_ = H2O.s
                else:
                    logits, val, h = net.step(x, h, sm=SM, xl=xlu_, bt=bt_t, g2=H2S.adds(net.head2) if H2 else None, rd=rd_t, w24=w24_t)
                    if False or MOVE25_ON:                              # (2.3b/2.5a) on a race/course frame its own value output
                        val = torch.where(b_rce[t], net.vr(net.zl).squeeze(-1), val)
                    if H2:                                               # (--head2) its value of this frame (before its tick)
                        b_vh[t] = head2_.value(net.head2, H2S.s, h)
                        if b_vhw is not None:                            # (2.3c, --value-parts) the item picker's win part's value: the sum in b_vh
                            b_vhw[t] = net.h2vw(torch.cat([H2S.s, h], -1)).squeeze(-1).float()
                            b_vh[t] = b_vh[t] + b_vhw[t]
                        if b_vhc is not None:                            # (2.4a, --h2-cpay) zero-init combat value part for head2
                            b_vhc[t] = net.h2vc(torch.cat([H2S.s, h], -1)).squeeze(-1).float()
                            b_vh[t] = b_vh[t] + b_vhc[t]
                        if b_vw is not None:                             # (2.1, --ins-pay-win) its value of the win-chance pay
                            b_vw[t] = head2_.value_w(net.head2, H2S.s, h)
                        s_keep_ = H2S.s                                  # (1.4c) the state this frame's outputs read (before its tick)
                        s_keep_o_ = H2O.s                                # (2.1d) ... and the league's head's (the plan of a league seat reads it)
                if SH_PLAY:                                              # (2.1e) the slow halves' ticks of this frame, before the head's tick reads the
                    fr_s = HD_["te"] | ((HD_["kf"][:, 2].long() == 0) & (t % 40 == 0) & (True))    # read-back and before the pull: at its clock (keep readings
                    tk_s, cb_s = SHS.causes(t % BK == 0, fr_s)
                    if b_stk is None:
                        b_stk = torch.zeros(T, N, dtype=torch.bool, device=dev)
                    b_stk[t] = tk_s.any(0)
                    #                                                             # counted), at the roll moment (a trip's end: the held draw's own rule below),
                    SH_RNOW = None                                       # at a change of mind on the frame before; each seat by its own network's halves
                    if bool(tk_s.any()):                                 # on its own head's state (before its tick) and the goal it holds
                        xs_ = torch.cat([torch.where(MINE_S[:, None], s_keep_, s_keep_o_) if has_snaps else s_keep_,
                                         head2_.goal_u(H2L, HD_["kf"], HD_["on"])], 1)
                        rf_pre_ = SHS.rf.clone()
                        sh_new_ = SHS.tick(SH_HV[0], SH_HV[1], xs_, tk_s, MINE_S)
                        if not SH_OFF[0]:
                            try:                                         # (the readouts and the lesson's rows: his seats)
                                am_ = tk_s.any(0) & MINE_S
                                SH_RNOW = torch.nonzero(am_, as_tuple=True)[0]
                                SH_RT.append(torch.full((len(SH_RNOW),), t, dtype=torch.int16, device=dev))
                                SH_RG.append(SH_RNOW.int())
                                SH_RX.append(xs_[SH_RNOW].half())
                                SH_RC.append(cb_s[SH_RNOW])
                                SH_RZ.append(sum(((rf_pre_[k_] & tk_s[k_]).to(torch.uint8) << k_) for k_ in range(SHS.K))[SH_RNOW].to(torch.uint8))
                                for k_, (r_k, old_k, rf_k) in enumerate(sh_new_):
                                    tm_ = tk_s[k_] & MINE_S
                                    SH_ACC[k_, 0] += (tm_ & (((cb_s >> k_) & 1) > 0)).sum()
                                    SH_ACC[k_, 1] += (tm_ & ((cb_s & slowhalf_.CB_TE) > 0)).sum()
                                    SH_ACC[k_, 2] += (tm_ & ((cb_s & slowhalf_.CB_CH) > 0)).sum()
                                    SH_ACC[k_, 3] += tm_.sum()
                                    sl_k = MINE_S[r_k] & ~rf_k
                                    if bool(sl_k.any()):
                                        SH_ACC[k_, 4] += (0.5 * (SHS.odds[k_, r_k[sl_k], PH_] - old_k[sl_k, PH_]).abs().sum(-1)).sum().double()
                                        SH_ACC[k_, 5] += float(sl_k.sum())
                            except Exception:
                                slow_fail()
                if SM is not None and SM.ticked:                         # (--slow-mem) the tick's input, for the ring
                    SL_PEND.append((SM.u.half().cpu(), SM.r_tick.cpu()))
                bt_ = BS_ is not None and BS_.frame(net.belief, x, (t + 1) % BK == 0)
                if bt_ and FOD_ON and FOD_RING[0].kept(FOD_G0[upd] + t):  # (--fight-odds) the state of this tick, kept every --fight-every ticks
                    FOD_RING[0].push(FOD_G0[upd] + t, torch.cat([BS_.s.float(), h[:, :H].float()], 1))
                if bt_ and SPR_ON and SPR_RING[0].kept(SPR_G0[upd] + t):  # (--space-read) the state of this tick, kept every --space-every ticks
                    SPR_RING[0].push(SPR_G0[upd] + t, torch.cat([BS_.s.float(), h[:, :H].float()], 1))
                if bt_ and TRKP and not O22_OFF[0]:                      # (2.2a) the tracker's rows: its input at this tick and the truths of this frame
                  try:                                                   # (its own guard: a failure turns 2.2a's silent parts off, never the run)
                    if TRK_RING[0].kept(TRK_G0[upd] + t):                # (the enemy's health and armor, the rule's belief of them, the seconds
                        o_f_ = torch.from_numpy(O22_FR)                  # since he saw him, he alive, the enemy alive)
                        al_ = torch.from_numpy(np.asarray(aux[:, O22_IX["en_alive"]], np.float32))
                        tr_ = torch.stack([o_f_[FOE_, 0] / 100.0, o_f_[FOE_, 1] / 100.0, o_f_[:, 2] / 100.0, o_f_[:, 3] / 100.0, o_f_[:, 4],
                                           al_[FOE_], al_], 1)
                        if (True or MOVE25_ON) and bool(b_rdx[t].any()):              # (2.2e/2.5a) a drill/course seat: both "alive" columns 0, so none of its
                            tr_[b_rdx[t].cpu(), 5:7] = 0.0               # rows has a label (the tracker's near and stack lessons leave it out)
                        TRK_RING[0].push(TRK_G0[upd] + t, torch.cat([tracker_.inp(TRK_L, BS_.s, x).cpu(), tr_], 1))
                    if TRKC_RING[0].kept(TRK_G0[upd] + t):              # (the in-control rows: his columns; the brain's state is the control ring's)
                        TRKC_RING[0].push(TRK_G0[upd] + t, x[:, torch.as_tensor(TRK_L["obs_cols"], dtype=torch.long, device=dev)])
                  except Exception:
                    o22_fail()
                if bt_ and CTL_ON and CTL_RING[0].kept(CTL_G0[upd] + t):  # (--control) the state of this tick, kept every --control-every ticks
                    CTL_RING[0].push(CTL_G0[upd] + t, BS_.s if int(CTL_L["mem"]) == 0 else torch.cat([BS_.s.float(), h[:, :H].float()], 1))
                if H2 and bt_:                                           # (--head2) a tick with the brain's: what it knows, his stack, the hands' memory
                    sb_ = BS_.s
                    rd_ = dict(brain=sb_, trk=net.track(sb_), trz=net.trackz(sb_) if TRZ else None, ahead=net.ahead(sb_) if AH else None,
                               obs=x)
                    GU_ = head2_.goal_u(H2L, HD_["kf"], HD_["on"]) if (HELD and head2_.has_goal(H2L)) else None   # (2.1c) the goal he holds
                    u2_ = head2_.feats(H2L, hands=h, ctrl=head2_.control_t(net, sb_, h, head2_.ctrl_src(H2L)),
                                       fight=head2_.fight_t(net, sb_, h, H2L), ins=None,
                                       wv=head2_.wv_t(WV_ACT if WV_ACT is not None else WV, sb_, h, H2L),   # (1.9a: his shadow win value)
                                       goal=GU_, slowback=(BK_P * SHS.s[PK_P] if (SH_PLAY and BK_P > 0) else None),   # (2.1e: the read-back,
                                       **rd_)                    # the gate x the picked half's state after this frame's ticks; stored as played)
                    b_u2[t // BK] = u2_.half().cpu()
                    if OUT_PLAY and OCT_ is not None:                    # (2.1f, a split of the readouts) in control by his own readout (the next two
                        OCT_ = u2_[:, OCO_[0]] > 0                       # spawns' chance above a half) at this tick
                    H2S.tick(net.head2, u2_)
                    if has_snaps and onet.h2_open:                       # (the league's own head on the same brain's answer, its own hands)
                        H2O.tick(onet.head2, head2_.feats(H2L, hands=h_opp, ctrl=head2_.control_t(net, sb_, h_opp, head2_.ctrl_src(H2L)),
                                                          fight=head2_.fight_t(onet, sb_, h_opp, H2L), goal=GU_,
                                                          slowback=(BK_O * SHS.s[PK_O] if (SH_PLAY and SO_ON and BK_O > 0) else None), **rd_))
                if bt_ and TOK_ is not None:                             # (v0.4.1) a tick: the readouts' answer, kept in map coordinates
                    TOK_.answer(None, net.track(BS_.s).float().cpu().numpy(), net.trackz(BS_.s).float().cpu().numpy() if TRZ else None, pose_, zm_)
                    if ms_bel is not None:                               # (2.1, --map-sense) this tick's belief, for the seeds
                        ms_bel[t // BK, :, :3], ms_bel[t // BK, :, 3], ms_bel[t // BK, :, 4] = TOK_.P, TOK_.valid, TOK_.hand.argmax(1)
                    if BA_SEND:                                          # (v0.4.3, BLIND_AHEAD) ... and the readout ahead's places, kept so too
                        TOK_.answer_fut(net.ahead(BS_.s).float().cpu().numpy(), pose_)
                #                                                          (--belief) every seat at once: the inputs as the update re-reads them
                if PIH_PLAY:                                             # (2.1d) the plan's odds of every seat, made from the head's state this
                    fr_pre_ = HD_["te"] | ((HD_["kf"][:, 2].long() == 0) & (t % 40 == 0) & (True))    # frame's outputs read (before its tick) at a keep
                    rfp_ = fr_pre_ | bool(t % BK == 0 and (PJ0_ + t // BK) % PEV_ == 0)      # reading every `every` of the run's and where
                    if b_prf is None:
                        b_prf = torch.zeros(T, N, dtype=torch.bool, device=dev)
                    b_prf[t] = rfp_
                    if bool(rfp_.any()):                                 # the seat's numbers are drawn anew this frame (the held draw's rule
                        od_ = head2_.plan_odds(net.head2, s_keep_)       # below, the same numbers), held between; a league seat by its own
                        if has_snaps:                                    # network's plan, or even odds
                            od_ = torch.where(snap_players[:, None, None], head2_.plan_odds(onet.head2, s_keep_o_) if PO_ON else PU_, od_)
                        if SH_PLAY and not SH_OFF[0]:                    # (2.1e, a readout) how far the fast plan's odds move at its refreshes (his
                            try:                                         # seats, not the first after a reset), beside the slow halves'
                                sf_ = rfp_ & MINE_S & PLF_
                                SH_FTV[0] += (0.5 * (od_[:, PH_] - PL_[:, PH_]).abs().sum(-1))[sf_].sum().double()
                                SH_FTV[1] += float(sf_.sum())
                            except Exception:
                                slow_fail()
                        PL_ = torch.where(rfp_[:, None, None], od_, PL_)
                    PREF_ = PREF_ | rfp_
                    if SH_PLAY:
                        PLF_ = PLF_ | rfp_
                        if SH_RNOW is not None and not SH_OFF[0]:        # (2.1e) the fast plan's held odds at the slow ticks' rows (the readouts'
                            SH_RPF.append(PL_[SH_RNOW].half())           # comparison: what each would pull with at that moment)
                    TL0_ = logits[:, HD_I0:HD_I0 + NI_H].float().clone()   # (his target logits BEFORE the pull: the plan's labels and readouts)
                    if True and SH_PLAY and SH_MIXED:                    # (2.1e, channel 2) THE PULL with its source mixed: strength x ((1 - mix) x
                        PLH_ = PL_.gather(1, PHS_[:, None, None].expand(-1, 1, NI_H)).squeeze(1)   # log(max(the fast plan's odds, floor)) + mix x
                        OSH_ = SHS.pick_rows(SHS.odds, PK_P, PK_O, MINE_S)                         # log(max(the picked slow half's, floor))), the same
                        pv_ = slowhalf_.pull_mix(PLH_, OSH_.gather(1, PHS_[:, None, None].expand(-1, 1, NI_H)).squeeze(1), PGS_, PFL_, MXS_)   # horizon
                    else:  # (PULL: always)
                        pv_ = head2_.pull_vec(PL_.gather(1, PHS_[:, None, None].expand(-1, 1, NI_H)).squeeze(1), PGS_, PFL_)    # half precision,
                    logits = head2_.add_bias(logits, pv_ * MINE_P[:, None], HD_I0)  # on his seats' target logits before anything reads them
                    b_pull[t] = (pv_ * MINE_P[:, None]).half()       # (the draw, the held draw's pick, the log-probabilities); the league
                    b_xp[t] = x[PRF_].float()
                    PVO_ = pv_ * (1.0 - MINE_P)[:, None]             # seats' on their network's logits below
                    if OUT_PLAY and OT_ON:                               # (2.1f) THE OUTLOOK'S TERM: strength x clip((the picked kind's outlook per target -
                        ovp_ = ((DSC_["term"] if (O22_PLAY and OS_P == 1) else outlook_.term(outlook_.outlook(net.head2.out, s_keep_)[:, OK_P], OG_P, OCL_))
                                if OG_P > 0 else torch.zeros(N, NI_H, device=dev))  # (2.2a: desc's, held from the keep reading, with OUT_SRC 1)
                        if OO_ON:                                        # head's state this frame's outputs read; after the pull, before anything
                            ov_ = torch.where(MINE_O[:, None], ovp_, DSC_["term_o"] if (O22_PLAY and OS_O == 1) else
                                              outlook_.term(outlook_.outlook(onet.head2.out, s_keep_o_)[:, OK_O], OG_O,
                                                            OCL_))  # reads the scores; a league seat by its own network's
                        else:
                            ov_ = ovp_ * MINE_P[:, None]
                        logits = head2_.add_bias(logits, ov_ * MINE_P[:, None], HD_I0)
                        b_out[t] = (ov_ * MINE_P[:, None]).half()        # (stored as played: every pass of the learner adds it again, to the bit)
                        OVO_ = ov_ * (1.0 - MINE_P)[:, None]
                if O22_PLAY:                                             # (2.2a) the head's second value of this frame (silent)
                    b_vwi[t] = net.head2.vw(H2S.s).float()
                if True and t % BK == 0 and FG_["F"] is not None:       # (2.2c) A KEEP READING OF THE LEVER: its one number on every seat (his
                    j_f = t // BK                                        # network's; a league seat's by its own below), from the brain's state of
                    Fd_ = {k_: torch.from_numpy(np.asarray(v_)).to(dev) for k_, v_ in FG_["F"].items()}   # that tick, the tracker, his inputs, his
                    tin_f = tracker_.inp(TRK_L, BS_.s, x)                 # target scores before the pull, the head's state his outputs read, his
                    htr_f = net.head2.trk.trunk(tin_f)                    # memory after this frame, his target and its seconds
                    trr_f = tracker_.readable(net.head2.trk.l3(htr_f))
                    kfp_ = HD_["kf"]
                    xr_f = fightnet_.raw_lever(FL, BS_.s, trr_f, x, torch.log_softmax(TL0_, -1), s_keep_, h[:, :H], kfp_[:, 2].long(), kfp_[:, 0], torch)
                    xn_f = fightnet_.norm_in(FL, xr_f, torch)
                    L_f, V_f = fnet_(xn_f)
                    FC_[46] += float((~torch.isfinite(L_f)).sum() + (~torch.isfinite(V_f)).sum())
                    if not bool(torch.isfinite(L_f).all()):              # (a non-finite lever: counted and loud; 0 for those seats)
                        print("MAJOR PROBLEM: the lever is not finite on {} seats".format(int((~torch.isfinite(L_f)).sum())), flush=True)
                        L_f, V_f = torch.nan_to_num(L_f), torch.nan_to_num(V_f)
                    FG_["lev"] = torch.where(MINE_F, L_f.float(), torch.zeros_like(FG_["lev"]))   # (a league seat's: below, by its own network)
                    FG_["V"] = V_f.float()
                    FG_["xo"] = (xr_f, None, None, trr_f)                 # (a league network's own inputs are made from these)
                    FX_[j_f] = xn_f[MI_F].half().cpu()
                    FV_[j_f] = V_f[MI_F].float()
                    pe_f = MI_F[(torch.arange(NM_F, device=dev) % max(1, int(a.fight_pass_every))) == (j_f % max(1, int(a.fight_pass_every)))]
                    if FRD_ is not None:                                 # (2.2e, RDRILL) a drill's reading: none of its rows in a lesson
                        FRD_[j_f] = b_rdx[t][MI_F].cpu()
                        if bool(b_rdx[t].any()):
                            pe_f = pe_f[~b_rdx[t][pe_f]]
                    if len(pe_f):                                        # (the tracker's pass odds' rows: they keep learning, as in 2.2b)
                        FPS_["t"].append(torch.full((len(pe_f),), t, dtype=torch.int16))
                        FPS_["i"].append(pe_f.int().cpu())
                        FPS_["tin"].append(tin_f[pe_f].half().cpu())
                        FPS_["G"].append(fightnet_.pass_in(FL, Fd_["Xc"][pe_f], torch).half().cpu())
                        FPS_["pts"].append(Fd_["Pc"][pe_f].half().cpu())
                        FPS_["ok"].append(Fd_["vc"][pe_f].cpu())
                    lr_ = MINE_F & (FG_["st"][:, 5] > 0)                 # (readouts at his readings: the lever by his state, how often he heads for the enemy)
                    if bool(lr_.any()) and O22_NOW is not None:
                        eb_l = torch.from_numpy(o22_edge_bin(O22_NOW, FOE_)).to(dev)
                        st_l = torch.stack([eb_l >= 3, eb_l == 2, eb_l <= 1, FG_["fsince"] <= 200, torch.ones_like(lr_)], 0) & lr_[None, :]
                        en_l = (kfp_[:, 2].long() == int(E_.EN_INTENT)).double()
                        ad_l = LV_G * L_f.double()
                        for s_l in range(5):
                            m_l = st_l[s_l]
                            LVC_[s_l] += torch.stack([m_l.sum().double(), (L_f.double() * m_l).sum(), (L_f.double().abs() * m_l).sum(), (en_l * m_l).sum(),
                                                      (ad_l * m_l).sum(), (ad_l.abs() * m_l).sum()])
                FG_["levadd"] = torch.where(MINE_F, fightnet_.lever_add(FG_["lev"], LV_G, torch), FG_["levadd"])   # reading), rounded to half
                lva_ = FG_["levadd"] * MINE_F.float()                # precision, on his seats' target logits after the pull, before anything
                logits = head2_.add_bias(logits, fightnet_.lever_vec(lva_, ACTION_DIMS[I_HEAD], torch), HD_I0)   # reads them; stored as played
                b_lev[t] = lva_.half()
                if t % BK == 0:                                      # (rule 13: the lever's size beside the item picker's target scores)
                    sm_ = MINE_F & (FG_["st"][:, 5] > 0)
                    if bool(sm_.any()):
                        cz_ = lambda z_: (z_.float() - z_.float().mean(-1, keepdim=True)).norm(dim=-1)[sm_].sum().double()   # noqa: E731
                        FSZ_ += torch.stack([cz_(logits[:, HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]]), lva_[sm_].abs().sum().double(),
                                             torch.zeros((), dtype=torch.float64, device=dev), torch.zeros((), dtype=torch.float64, device=dev),
                                             sm_.sum().double(), FG_["lev"][sm_].abs().sum().double(), torch.zeros((), dtype=torch.float64, device=dev),
                                             FG_["lev"][sm_].sum().double()])
                        LVMAX_ = torch.maximum(LVMAX_, FG_["lev"][sm_].abs().max().double())
                b_val2[t] = net.v2(net.zl)
                if ORDER:                                                # (--ordered-heads) drawn in order
                    act, ds = draw(net, logits)
                else:
                    NRH_[0] = None   # (2.3c) the intention's distribution over the 17 and the rows (at share 0
                    #                                                      the 17's alone: a draw from the list with the rows at -inf is not the same
                    #                                                      draw under one seed, near_ident.py; the log-probabilities are, to the bit)
                    ds = dists(logits)
                    act = torch.stack([d.sample() for d in ds], -1)
                lps = [d.log_prob(act[:, i]) for i, d in enumerate(ds)]
                if H2:                                                   # (--head2) the intention as played, for its own ratio
                    b_lpi[t] = lps[I_HEAD]
                if WCR or False:                                          # (1.5a, B / 2.4a WMED) the weapon key as played, for the head's own ratio
                    b_lpw[t] = lps[HAND_HEAD]
                if FCR:                                                  # (1.7, S6) the fire key as played, so
                    b_lpf[t] = lps[5]
                ozl_s_ = None
                if has_snaps and HEADL:                                      # (--head) the league's network with its own head, if open
                    lo, _, h_opp = onet.step(x, h_opp, hd=HS_O if onet.head_open else None, ev=ev_, xl=xlu_o_)
                    act_o = draw(onet, lo)[0] if ORDER else torch.stack([d.sample() for d in dists(lo)], -1)
                    act = torch.where(snap_players[:, None], act_o, act)
                elif has_snaps:
                    ozl_s_ = None
                    lo, _, h_opp = onet.step(x, h_opp, sm=SM_O, xl=xlu_o_, bt=bt_t, g2=H2O.adds(onet.head2) if (H2 and onet.h2_open) else None, w24=w24_t)
                    if PIH_PLAY and PO_ON:                               # (2.1d) a league network's own pull on its seats' target logits
                        lo = head2_.add_bias(lo, PVO_, HD_I0)
                    if OUT_PLAY and OO_ON:                               # (2.1f) ... and its own outlook's term
                        lo = head2_.add_bias(lo, OVO_, HD_I0)
                    lo = wkey_add(lo, torch.from_numpy(habit_push(obs, hb_acc)).to(lo.device))
                    nm_l = ~MINE_F                                  # keep reading, on its own target scores (before its pull), head and memory,
                    if FGO_ and t % BK == 0 and FG_.get("xo") is not None:   # x its file's own share; held between readings
                        xr_o = FG_["xo"][0].clone()
                        NT_ = ACTION_DIMS[I_HEAD]
                        o0_ = sum(w_ for k_, w_ in FL["parts"][:3])
                        xr_o[:, o0_:o0_ + NT_] = torch.log_softmax(lo[:, HD_I0:HD_I0 + NT_].float() - (PVO_ if PO_ON else 0.0), -1)
                        o1_ = o0_ + NT_
                        xr_o[:, o1_:o1_ + int(H2L["size"])] = s_keep_o_.float()
                        o2_ = o1_ + int(H2L["size"])
                        xr_o[:, o2_:o2_ + H] = h_opp[:, :H].float()
                        Lo_, _ = FN_OPP(fightnet_.norm_in(FL, xr_o, torch))
                        FG_["lev"] = torch.where(nm_l, torch.nan_to_num(Lo_.float()), FG_["lev"])
                    if not FGO_:
                        FG_["lev"] = torch.where(nm_l, torch.zeros_like(FG_["lev"]), FG_["lev"])
                    FG_["levadd"] = torch.where(nm_l, fightnet_.lever_add(FG_["lev"], float(FN_OPP_D[0]) if FGO_ else 0.0, torch), FG_["levadd"])
                    lo = head2_.add_bias(lo, fightnet_.lever_vec(FG_["levadd"] * nm_l.float(), ACTION_DIMS[I_HEAD], torch), HD_I0)
                    if ozl_s_ is not None and not ORDER:
                        act_o_s_ = torch.stack([d.sample() for d in dists(lo.index_select(0, SNAP_IDX))], -1)
                        act.index_copy_(0, SNAP_IDX, act_o_s_)
                    else:
                        act_o = draw(onet, lo)[0] if ORDER else torch.stack([d.sample() for d in dists(lo)], -1)
                        act = torch.where(snap_players[:, None], act_o, act)
                if HELD:                                                 # (2.1c) the held draw. A seat whose target ended (or is "nothing", once a
                    cur_h = HD_["kf"][:, 2].long()                       # second) gets new random numbers and a new coin for the trip; under the
                    fr_ = HD_["te"] | ((cur_h == 0) & (t % 40 == 0) & (True))     # coin its target is the highest of its scores plus its numbers, at every
                    if fr_.any():                                        # keep reading (five a second; the simulator's keep column: d 1, c 1), and
                        gn_ = -torch.log(-torch.log(torch.rand(N, NI_H, generator=HGEN, device=dev).clamp(1e-12, 1.0 - 1e-7)))
                        cn_h = torch.rand(N, generator=HGEN, device=dev) < ((snap_players.float() * HG_OPP + (~snap_players).float() * HG_PLAY) if has_snaps else HG_PLAY)
                        HD_["g"] = torch.where(fr_[:, None], gn_, HD_["g"])   # changes only when his scores cross. The numbers are Gumbel's: a new
                        HD_["on"] = torch.where(fr_, cn_h, HD_["on"])    # draw is exactly a draw from his choice's probabilities
                        if OUT_PLAY and TR_ON:                           # (2.1f) TRIAL TRIPS: with its share, his new draw on a held trip goes to a
                            trn_ = (torch.rand(N, generator=OTGEN, device=dev) < TR_PLAY) & MINE_O & HD_["on"]   # target drawn evenly among those his
                            gln_ = torch.multinomial(TGT_T, 1, generator=OTGEN).squeeze(1)                          # map has (its own stream); the trip then
                            OTR_["trial"] = torch.where(fr_, trn_, OTR_["trial"])                                   # runs as any held trip (below)
                            OTR_["goal"] = torch.where(fr_, gln_, OTR_["goal"])
                            TRNEW_ = fr_ & trn_
                    li_ = logits[:, HD_I0:HD_I0 + NI_H].float()
                    if has_snaps:
                        li_ = torch.where(snap_players[:, None], lo[:, HD_I0:HD_I0 + NI_H].float(), li_)
                    via_ch_np = via_mk_np = None
                    if OUT_PLAY and TRNEW_ is not None:                  # (2.1f) a trial trip's numbers: drawn from the Gumbel law GIVEN that the pick is
                        HD_["g"] = torch.where(TRNEW_[:, None], outlook_.gumbel_given_top(torch.log_softmax(li_, -1), OTR_["goal"], OTGEN), HD_["g"])
                    ah_ = (torch.log_softmax(li_, -1) + HD_["g"]).argmax(-1)    # the trial's target: the trip then runs as any held trip, its
                    if OUT_PLAY and TRNEW_ is not None:                  # mid-trip changes when his scores cross; the pick at the draw set exactly
                        ah_ = torch.where(TRNEW_, OTR_["goal"], ah_)
                    FQ_F = None
                    FG_["it"] = li_
                    if OUT_PLAY and (t % BK == 0):                       # (2.1f, readouts) at a keep reading: his scores without the term + the held
                        OBASE_ = torch.log_softmax(li_ - ov_ if OT_ON else li_, -1) + HD_["g"]    # numbers (the replay); the pick
                        OCHG_ = (OBASE_.argmax(-1) != ah_) if OT_ON else None                   # the term changed (first order)
                    act[:, I_HEAD] = torch.where(HD_["on"], ah_, act[:, I_HEAD])
                    lps[I_HEAD] = ds[I_HEAD].log_prob(act[:, I_HEAD])    # (as played: his seats' ratio reads it)
                    if H2:
                        b_lpi[t] = lps[I_HEAD]
                    b_hfr[t], b_hon[t] = fr_, HD_["on"]
                    kcol_ = HD_["on"].long() * 3 + 4 * int(t % BK == 0)  # (d + 2 c + 4 r; not under the coin: no draw, no coin: the lock rule)
                    if FQ_F is not None:                                 # (2.2b) a fight option asked: + FG_ASK + FG_KIND x kind + FG_CAND x candidate
                        kcol_ = kcol_ + torch.where(FQ_F[0], int(E_.FG_ASK) + int(E_.FG_KIND) * FQ_F[1] + int(E_.FG_CAND) * FQ_F[2],
                                                    torch.zeros_like(kcol_))
                if PLAN is not None and not PLAN_OFF[0]:                                     # (2.1c, --plan) the slow plan, in shadow (nothing here changes a choice):
                    try:
                        mine_p = (~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)
                        rd_p = t % BK == 0                                   # refreshed at a keep reading every --plan-every ticks and where a seat's
                        if not PIH:                                          # numbers were drawn anew; held between (2.1d: made above, before the draw)
                            rf_p = b_hfr[t] | bool(rd_p and (t // BK) % PEV_ == 0)
                            if rf_p.any():
                                PL_ = torch.where(rf_p[:, None, None], slowplan_.odds(PLAN, s_keep_), PL_)
                            PREF_ |= rf_p
                        PROLL_ |= b_hfr[t]
                        if rd_p:                                             # a keep reading: the head's state, his fast odds (before the held
                            j_p = t // BK                                    # numbers; 2.1d: and before the pull), the rows; the pull's counterfactual
                            lsm_p = torch.log_softmax(TL0_ if PIH else logits[:, HD_I0:HD_I0 + NI_H].float(), -1)    # picks (first order)
                            b_ps[j_p], b_pf[j_p] = s_keep_.float(), lsm_p.exp()
                            b_prow[j_p] = mine_p & PREF_
                            b_prow[j_p] = b_prow[j_p] & ~b_rdx[t]
                            PREF_ = torch.zeros_like(PREF_)
                            on_p = HD_["on"] & mine_p
                            lpl_p = torch.log(PL_[:, 0].clamp(min=1e-6))
                            for k_i, k_p in enumerate(PK_):
                                pk_p = (lsm_p + HD_["g"] + k_p * lpl_p).argmax(-1)
                                PCF_N[k_i] += (on_p & PCF_ON & ~PROLL_ & (PCF_[k_i] >= 0) & (pk_p != PCF_[k_i])).sum().float()
                                PCF_[k_i] = torch.where(on_p, pk_p, torch.full_like(pk_p, -1))
                            if SH_PLAY and not SH_OFF[0]:                    # (2.1e) the same replayed pull with each slow half's odds (horizon
                                try:                                         # 0, as the fast plan's above): its changes mid-trip at each strength
                                    for k_s in range(SHS.K):
                                        lps_ = torch.log(SHS.odds[k_s, :, 0].clamp(min=1e-6))
                                        for k_i, k_p in enumerate(PK_):
                                            pk_s = (lsm_p + HD_["g"] + k_p * lps_).argmax(-1)
                                            PCFS_N[k_s, k_i] += (on_p & PCF_ON & ~PROLL_ & (PCFS_[k_s, k_i] >= 0) & (pk_s != PCFS_[k_s, k_i])).sum().float()
                                            PCFS_[k_s, k_i] = torch.where(on_p, pk_s, torch.full_like(pk_s, -1))
                                except Exception:
                                    slow_fail()
                            PCF_ON = on_p
                            PROLL_ = torch.zeros_like(PROLL_)
                    except Exception:
                        plan_fail()
                if KEEP:                                                 # (1.4c) the keep choice of every seat: drawn with its own stream
                    NI_ = ACTION_DIMS[I_HEAD]                            # (his play's draws untouched); each network at the share in its file
                    cur_ = KF_[:, 2].long().clamp(0, NI_ - 1)
                    lph_ = torch.log_softmax(logits[:, HD_I0:HD_I0 + NI_].float(), -1).gather(1, cur_[:, None]).squeeze(1)
                    kx_ = head2_.keep_x(KF_, lph_)
                    kz_ = head2_.keep_logit(net.head2, s_keep_, h, kx_)
                    kd_ = (torch.rand(N, generator=KGEN, device=dev) < torch.sigmoid(kz_)).float()
                    kc_ = torch.rand(N, generator=KGEN, device=dev) < KG_PLAY
                    kr_ = 4 * int(t % BK == 0)                           # (1.7a) a keep reading: the frame after the head's tick (s_keep_ is that tick's)
                    kcol_ = kd_.long() + 2 * kc_.long() + kr_            # (1.7a) d + 2 c + 4 r: the simulator takes the coin at his lock readings
                    if CMB:                                              # (1.7) the combat order at the keep reading (the frame after the tick):
                        ko_ = torch.zeros(N, dtype=torch.long, device=dev)   # the candidates the simulators made after the tick's frame, the brain's
                        co_ = torch.zeros(N, dtype=torch.long, device=dev)   # odds written in, the head's order made and held, its kind and
                        oq_ = torch.zeros(N, dtype=torch.bool, device=dev)   # candidate drawn on the keep choice's stream, asked with its share
                        if OT_:                                          # where the head has a state; + 8 kind + 32 candidate + 256 q
                            okl_, ops_, ov_ = H2S.order(net.head2)       # (made before the step: OT_)
                            ko_, co_ = order_draw(okl_, ops_)
                            b_lpo[t] = head2_.order_logp(okl_, ops_, ko_, co_)[0]
                            oq_ = (torch.rand(N, generator=KGEN, device=dev) < CG_PLAY) & ov_
                        b_ok[t], b_oc[t] = ko_, co_
                        kcol_ = kcol_ + (8 * ko_ + 32 * co_ + 256) * oq_.long()
                    if b_sv is not None:                                 # (2.1) the stay value, made at each keep reading (the head's tick's state)
                        if t % BK == 0 or SV_ is None:
                            SV_ = (stay_.value(STAY_ACT[0], stay_.x_of(BS_.s, h[:, :H], s_keep_, kx_, KF_[:, head2_.KEEP_FEAT:head2_.KEEP_FEAT + head2_.KSIG]))
                                   if STAY_ACT[0] is not None else torch.zeros(N, device=dev))
                        b_sv[t] = SV_
                        b_km[t] = float(t % BK == 0) * (KF_[:, 2] > 0).float() * ((~snap_players).float() if has_snaps else 1.0)
                    if KQ:                                               # (2.1) the quiet layer's draw and its coin: + 512 d + 1024 c (the simulator
                        kqx_ = head2_.keepq_x(KF_, SV_)                  # takes the coin at his lock readings, the draw at a quiet keep reading)
                        kqz_ = head2_.keepq_logit(net.head2, kqx_)
                        kqd_ = (torch.rand(N, generator=KGEN, device=dev) < torch.sigmoid(kqz_)).float()
                        kqc_ = torch.rand(N, generator=KGEN, device=dev) < KQG_PLAY
                        kcol_ = kcol_ + 512 * kqd_.long() + 1024 * kqc_.long()
                        b_kqd[t], b_kqx[t] = kqd_, kqx_
                        b_lpq[t] = torch.nn.functional.logsigmoid(torch.where(kqd_ > 0, kqz_, -kqz_))
                    b_kd[t], b_kx[t] = kd_, kx_
                    b_lpk[t] = torch.nn.functional.logsigmoid(torch.where(kd_ > 0, kz_, -kz_))
                    if has_snaps:
                        if KG_OPP > 0:
                            lpo_ = torch.log_softmax(lo[:, HD_I0:HD_I0 + NI_].float(), -1).gather(1, cur_[:, None]).squeeze(1)
                            kzo_ = head2_.keep_logit(onet.head2, H2O.s, h_opp, head2_.keep_x(KF_, lpo_))
                            kdo_ = (torch.rand(N, generator=KGEN, device=dev) < torch.sigmoid(kzo_)).long()
                            kco_ = torch.rand(N, generator=KGEN, device=dev) < KG_OPP
                            kcolo_ = kdo_ + 2 * kco_.long() + kr_
                            if CMB and CG_OPP > 0 and OT_:               # (1.7) the league network's own order, at its share
                                oklo_, opso_, ovo_ = H2O.order(onet.head2)
                                koo_, coo_ = order_draw(oklo_, opso_)
                                oqo_ = (torch.rand(N, generator=KGEN, device=dev) < CG_OPP) & ovo_
                                kcolo_ = kcolo_ + (8 * koo_ + 32 * coo_ + 256) * oqo_.long()
                        else:
                            kcolo_ = torch.full_like(cur_, -1)           # (a league file without it: the lock rule)
                        kcol_ = torch.where(snap_players, kcolo_, kcol_)
            if True and bt_ and wv_.kept(WV_L, t):                      # (--win-value) a kept tick: the brain's state, each seat's own hands' memory
                with torch.no_grad():
                    hm_ = torch.where(snap_players[:, None], h_opp, h) if has_snaps else h
                    wx_ = torch.cat([BS_.s.float(), hm_[:, :H].float()], 1).half()
                    WV_ST[0].keep(wx_, WV_ACT(wx_.float()).squeeze(-1))
            act[:, L_HEAD] = torch.where(snap_players & has_snaps & (not opp_ns), act[:, L_HEAD], torch.zeros_like(act[:, L_HEAD]))
                #                                                          is a step-6 one (its file's env_vars: NO_SWITCH=1); v0.3.4's snapshots and
                #                                                          the control keep their own switch and legs, as they were trained
            if xh_gpu_ is not None:
                b_obs[:, t].copy_(xh_gpu_, non_blocking=True)
            else:
                b_obs[:, t] = xc_
            b_act[t], b_val[t] = act, val
            if AUX_TW and t >= T - AUX_TW:                               # (--aux-tail) his memory as he played the rollout's last frames
                b_ht[t - (T - AUX_TW)] = net.zl.half().cpu()             # (--slow-mem: what the outputs read; h with it off)
            b_bel[t] = torch.from_numpy(np.ascontiguousarray(obs[:, BEL_IX], dtype=np.float32))
            if upd == 1:
                bel_check(obs)
            b_w[t] = learn * (1.0 - scr)
            b_teach[t] = torch.from_numpy(teach).to(dev)
            b_rj[t] = torch.from_numpy(rjl).to(dev)
            if b_aux is not None:                                        # (--aux; --track)
                b_aux[t] = torch.from_numpy(aux)
            tpay_ = None
            if TS_ is not None and (bt_ if BS_ is not None else t % a.info_every == 0):    # (--track, --info-pay) his readout scored, the pay
                tpay_ = trk_frame(net, aux, b_w[t], TS_, TK_, z=BS_.s if BS_ is not None else None)    # (added to the reward of this
                #                                                          frame's action, below; --belief: on its ticks, from its state)
            an = act.cpu().numpy()
            if KEEP or HELD:                                             # (1.4c) the keep column beside the actions (the simulator takes it off)
                an = np.concatenate([an, kcol_.cpu().numpy()[:, None].astype(an.dtype)], 1)
            tp1_ = time.perf_counter()
            RP_["net"] += tp1_ - tp0_                                    # (his network on the card and its draws, the frame's buffers)
            fsn_ = None    # (2.2b) the four scores: the hands' inputs
            if True and t % BK == 0:                                # (2.2c) the hands are shown the lever (what it adds to "the enemy") in the
                fsn_ = torch.nn.functional.pad(FG_["levadd"].clamp(-5.0, 5.0)[:, None], (0, 3)).cpu().numpy()   # first score's column
            with torch.no_grad():
                xl_ = torch.from_numpy(legs_x).to(dev)
                if getattr(net, "legs", None) is not None:
                    lgl_ = net.legs_comb(legs_fwd(net, xl_), net.zl)        # (--legs-residual: from his memory of this frame)
                else:
                    lgl_ = torch.zeros((N, 17), dtype=torch.float32, device=dev)
                if has_snaps and getattr(onet, "legs", None) is not None:
                    lgl_ = torch.where(snap_players[:, None], onet.legs_comb(legs_fwd(onet, xl_), onet.zl), lgl_)
            b_lx[t] = torch.from_numpy(legs_x)
            lgn_ = lgl_.float().cpu().numpy()
            tp2_ = time.perf_counter()
            RP_["legs_net"] += tp2_ - tp1_
            for w_, p in enumerate(pipes):
                p.send(("step", (an[w_off[w_]:w_off[w_ + 1]], lgn_[w_off[w_]:w_off[w_ + 1]])
                        + ((TOK_.answer_rows(w_off[w_], w_off[w_ + 1]),))
                        + ((WOX_ and (t + 1) % BK == 0,))
                        + ((fsn_[w_off[w_]:w_off[w_ + 1]] if (True and fsn_ is not None) else None,))
                        + (())))
            tp3_ = time.perf_counter()
            RP_["send"] += tp3_ - tp2_
            res = [p.recv() for p in pipes]
            extras = None
            tp4_ = time.perf_counter()
            RP_["wait"] += tp4_ - tp3_                                   # (the slowest worker's step and its reply: pickling, the pipe)
            obs = np.concatenate([r[0] for r in res])
            legs_x = legs_cat([(r[15], r[0]) for r in res])
            rdr_np = np.concatenate([r[3]["rdr"][0] for r in res]).astype(np.int8)
            if W24_ON:                                                   # (2.4a) next frame's 4 weapon timing numbers for all seats
                w24_np = (np.concatenate([r[3]["w24"][0] for r in res]) if "w24" in res[0][3] else np.zeros((N, W24_N), np.float16))
            b_rew[t] = torch.from_numpy(np.concatenate([r[1] for r in res])).to(dev)
            if b_ow is not None:                                         # (2.1f) the win-chance part of the pay (win_raw x the gain): the win labels
                b_ow[t] = torch.from_numpy(np.concatenate([r[3]["win_raw"][0] if "win_raw" in r[3] else np.zeros(len(r[1]), np.float32)
                                                           for r in res])).to(dev) * OUT_WG
            FG_["st"] = torch.from_numpy(np.concatenate([r[3]["fg"][0] for r in res])).to(dev)
            pay4_ = torch.from_numpy(np.concatenate([r[3]["pay4"][0] for r in res])).to(dev)
            FPAY_[t] = pay4_[MI_F][:, :3]
            LVF_[2] += float(pay4_[MI_F][:, 4].sum())
            if (SHM is not None and extras[0] is not None and "fgf" in extras[0]) or (SHM is None and "fgf" in res[0][3]):
                FG_["F"] = fight22_.cat(([r[3]["fgf"][0] for r in res]))
                FG_["has"] = torch.from_numpy(FG_["F"]["has"][:, :9]).to(dev)
            if not O22_PLAY:
                O22_NOW = np.concatenate([r[3]["o22"][0] for r in res])
            fd_ = torch.from_numpy((np.concatenate([r[2] for r in res])).astype(np.float32)).to(dev)
            FDN_[t] = fd_[MI_F]
            st_f = FG_["st"]
            mv_ = MINE_F & (st_f[:, 5] > 0)
            FC_[8] += float(mv_.sum())                               # (his living seat-frames; on each fight option; practice frames)
            FC_[9:13] += torch.bincount(st_f[:, 0].long()[mv_].clamp(0, 4), minlength=5)[1:5].double()
            FC_[13] += float((mv_ & FG_["prac"]).sum())
            outv_ = mv_ & (st_f[:, 2] <= 0)                          # (the weapon in hand out of fights, by the fight option he is on: 0 none)
            kk_ = st_f[:, 0].long().clamp(0, 4)
            FCW_.index_put_((kk_[outv_].clamp(max=3), (st_f[:, 6].long()[outv_] + 1).clamp(0, HAND_D - 1)),
                            torch.ones(int(outv_.sum()), dtype=torch.float64, device=dev), accumulate=True)
            pr_ = FG_["prac"]                                        # (the practice trips: their frames, their ends)
            if bool(pr_.any()):
                FG_["pt"] = torch.where(pr_, FG_["pt"] + 1, FG_["pt"])
                vis_n = st_f[:, 2] > 0
                FG_["met"] = FG_["met"] | (pr_ & vis_n & FG_["pout"])
                FG_["pout"] = FG_["pout"] | (pr_ & ~vis_n)
                arr_n = pr_ & (st_f[:, 1] > 0) & (st_f[:, 0].long() == FG_["pk"] + 1)
                ang_ = pr_ & (FG_["pk"] == 2)                    # (fix B: an angle trip holds: arrival does not end it; a sighting, 4 s or death do)
                na_ = ang_ & arr_n & ~FG_["parr"] & ~FG_["met"]
                FC_[52] += float((na_ & MINE_F).sum())
                FG_["ph"] = torch.where(ang_ & FG_["parr"] & ~FG_["met"], FG_["ph"] + 1, FG_["ph"])
                FG_["parr"] = FG_["parr"] | na_
                arr_n = arr_n & ~ang_
                died_n = pr_ & ((fd_ > 0) | (st_f[:, 5] <= 0))
                to_n = pr_ & (FG_["pt"] >= PFR_F)
                end_n = (arr_n | FG_["met"] | died_n | to_n) & pr_
                mn_ = MINE_F & pr_
                FC_[14] += float((mn_ & (pay4_[:, 4] > 0)).sum())
                FC_[15] += float(pay4_[:, 4][mn_].sum())             # (damage's pay dealt and taken on practice frames: points by --dmg-reward)
                FC_[16] += float(pay4_[:, 5][mn_].sum())
                FC_[17] += float(mn_.sum())
                if bool(end_n.any()):
                    me_ = end_n & MINE_F
                    mt_e = FG_["met"] & pr_
                    for o_, m_e in ((20, arr_n & ~mt_e), (24, mt_e), (28, died_n & ~arr_n & ~mt_e), (32, to_n & ~arr_n & ~mt_e & ~died_n)):
                        FC_[o_:o_ + 4] += torch.bincount(FG_["pk"][me_ & m_e], minlength=4)[:4].double()
                    FC_[36:40] += torch.bincount(FG_["pk"][me_ & (st_f[:, 3] > 0)], minlength=4)[:4].double()   # (the enemy passed its place)
                    ae_ = me_ & (FG_["pk"] == 2)                    # (the angle trips that ended: held seconds after arriving, a sighting while
                    FC_[53] += float(FG_["ph"][ae_].sum())          # holding; those that arrived and held to the end: reached)
                    FC_[54] += float((ae_ & FG_["parr"] & mt_e).sum())
                    FC_[55] += float((ae_ & FG_["parr"] & ~mt_e).sum())
                    FG_["prac"] = FG_["prac"] & ~end_n
                    FG_["met"] = FG_["met"] & ~end_n
                    FG_["pw"] = torch.where(end_n, torch.full_like(FG_["pw"], -1), FG_["pw"])
                    FG_["pend"] = end_n
                else:
                    FG_["pend"] = torch.zeros_like(pr_)
            else:
                FG_["pend"] = torch.zeros_like(pr_)
            mo_ = MINE_F & ~FG_["prac"]                              # (his own choices' frames: damage's pay)
            FC_[18] += float(pay4_[:, 4][mo_].sum())
            FC_[19] += float(pay4_[:, 5][mo_].sum())
            FC_[44] += float(mo_.sum())
            FC_[45] += float(pay4_[:, 6][MINE_F].sum())              # (the near misses' pay, his seats)
            if O22_PLAY:                                                 # (2.2a) each seat's numbers after the step; the two win streams (win8 and
                O22_NOW = np.concatenate([r[3]["o22"][0] for r in res])  # win5 on the judge without the items, segw and winit8 with them)
                b_o22[t] = torch.from_numpy(O22_NOW)
                b_ow[t] = torch.from_numpy(O22_NOW[:, 6]).to(dev) * OUT_WG
                b_owi[t] = torch.from_numpy(O22_NOW[:, 7]).to(dev) * OUT_WG
                if len(res[0]) > 25 and res[0][25] is not None and len(res[0][25]) >= 5:   # (after a tick's frame: for the coming keep reading)
                    DOX_ = tuple(np.concatenate([r[25][i_] for r in res]) for i_ in range(5))
            if b_hr is not None:                                         # (a frame with no blend: his pay as it is)
                if b_hrc is not None:
                    b_hrc[t] = float(h2cpg_) * pay4_[:, 1].float()
                    b_hr[t] = pay4_[:, 0].float() + b_hrc[t] + float(a.win_scale_items) * pay4_[:, 2].float()
                else:
                    b_hr[t] = pay4_[:, 0].float() + float(a.win_scale_items) * pay4_[:, 2].float()
            if tpay_ is not None:                                        # (--info-pay) zero-sum over each pair of seats
                b_rew[t] += tpay_
            b_rl[t] = torch.from_numpy(np.concatenate([r[11] for r in res])).to(dev)
            d = torch.from_numpy((np.concatenate([r[2] for r in res])).astype(np.float32)).to(dev)
            b_done[t] = d
            wp_ = torch.from_numpy(np.concatenate([r[20] if r[20] is not None else np.zeros((len(r[2]), 3), np.float32) for r in res]))
            WV_ST[0].frame(wp_[:, 0], wp_[:, 1], wp_[:, 2] > 0)
            if b_ws is not None:                                     # (2.1, --branch) kept for the branches' "what the judge saw"
                b_ws[t] = wp_[:, 0]
            if HEADL and HD_WG >= 0:                                     # (--head) the frame's game and, on its last frame, its band (BUILD 3a:
                wl_ = np.concatenate([r[12][:, [HD_WG, HD_WB]] if r[12] is not None else np.full((len(r[2]), 2), -1.0) for r in res])
                wl_ = wl_.astype(np.float32)
                b_wg[t] = torch.from_numpy(wl_[:, 0]).to(dev)
                b_wb[t] = torch.from_numpy(wl_[:, 1]).to(dev)
            live = torch.from_numpy((np.concatenate([r[6] for r in res])).astype(np.float32)).to(dev)
            if HELD:                                                     # (2.1c) a seat on the held draw learns its target where it was a decision:
                kf_n = torch.from_numpy((np.concatenate([r[23] for r in res])).astype(np.float32)).to(dev)   # a new draw applied, or a change
                chg_ = kf_n[:, 2] != HD_["kf"][:, 2]                     # mid-trip (his scores crossed); a reading that kept the target is none
                b_hchg[t] = chg_ & ~b_hfr[t]
                dec_h = b_hfr[t] | chg_
                if SH_PLAY:                                              # (2.1e, channel 4) a change of mind: his target changed on this frame without
                    SHS.chg = chg_ & ~b_hfr[t] & ~(d > 0)                # a new roll and not by a death: the slow halves tick at the next frame
                mine_h = (~snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)
                HD_CNT += torch.stack([mine_h.sum(), (mine_h & b_hon[t]).sum(), (mine_h & b_hon[t] & (live > 0)).sum(),
                                       (mine_h & b_hon[t] & (live > 0) & b_hfr[t]).sum(), (mine_h & b_hon[t] & (live > 0) & chg_ & ~b_hfr[t]).sum()]).float()
                if PLAN is not None and not PLAN_OFF[0]:                                     # (2.1c, --plan) the kinds of his changes mid-trip: back to the old target
                    try:
                        tg_n = kf_n[:, 2].long().clamp(0, NI_H - 1)          # within 2 s (no new draw between), news (contact, a sound, a hit unseen:
                        if len(PBK_["seat"]):                                # the rows the choice read), against the plan (its odds, horizon 0)
                            al_ = PBK_["alive"]
                            cut_ = b_hfr[t][PBK_["seat"]]
                            bk_ = al_ & ~cut_ & (tg_n[PBK_["seat"]] == PBK_["old"])
                            PBK_["back"] = PBK_["back"] | bk_
                            PBK_["alive"] = al_ & ~cut_ & ~bk_ & ((t - PBK_["t0"]) < 80)
                        ev_p = mine_h & b_hon[t] & (live > 0) & chg_ & ~b_hfr[t]
                        if ev_p.any():
                            se_ = torch.nonzero(ev_p, as_tuple=True)[0]
                            old_ = HD_["kf"][se_, 2].long().clamp(0, NI_H - 1)
                            kfo_ = HD_["kf"][se_]
                            nws_ = (kfo_[:, 1] > 0) | (kfo_[:, 5] < 1.0) | (kfo_[:, 6] < 1.0)
                            agp_ = PL_[se_, 0].gather(1, tg_n[se_][:, None]).squeeze(1) < PL_[se_, 0].gather(1, old_[:, None]).squeeze(1)
                            PCH_ += torch.stack([torch.tensor(float(len(se_)), device=dev), nws_.sum().float(), agp_.sum().float(),
                                                 torch.zeros((), device=dev)])
                            PBK_ = dict(seat=torch.cat([PBK_["seat"], se_]), old=torch.cat([PBK_["old"], old_]),
                                        t0=torch.cat([PBK_["t0"], torch.full_like(se_, t)]),
                                        back=torch.cat([PBK_["back"], torch.zeros_like(se_, dtype=torch.bool)]),
                                        alive=torch.cat([PBK_["alive"], torch.ones_like(se_, dtype=torch.bool)]))
                    except Exception:
                        plan_fail()
                    if not PLAN_OFF[0] and not CK_OFF[0]:                # (b22r) the kinds of his changes (readouts only): the backs' frames, news's
                        try:                                             # base rate over his keep readings on held trips, each change's kinds of
                            ck_mx_ = bool(True and SH_PLAY and SH_MIXED and MX_P > 0)    # news and the plan's top target as it pulled (horizon 0)
                            CK_S = chgk_.frame(CK_S, CK_NB, PBK_, t, t % BK == 0, HD_["kf"], kf_n[:, 2].long().clamp(0, NI_H - 1),
                                               mine_h & b_hon[t] & (live > 0) & chg_ & ~b_hfr[t], mine_h & b_hon[t] & (live > 0) & ~b_hfr[t],
                                               lambda s_: chgk_.plan_top(PL_[s_, 0], SHS.odds[int(PK_P), s_, 0] if ck_mx_ else None,
                                                                         MX_P if ck_mx_ else 0.0, PFL_ if ck_mx_ else 0.0))
                        except Exception:
                            ck_fail()
                if OUT_PLAY:                                             # (2.1f) the outlook's rows: EVERY keep reading of his seats on a held trip,
                    trn_now_ = (OTR_["trial"] & b_hon[t]) if TR_ON else None    # alive (the goal he is on after it; a decision: a new draw applied
                    OHFA_ = b_hfr[t] if OHFA_ is None else (OHFA_ | b_hfr[t])  # or a change mid-trip; else a stay), the trial trips' marks
                    if t % BK == 0:
                        rmk_ = mine_h & b_hon[t] & (live > 0)
                        gon_ = kf_n[:, 2].long().clamp(0, NI_H - 1)
                        OCNT_[0] += rmk_.sum()
                        OCNT_[1] += (rmk_ & dec_h).sum()
                        if trn_now_ is not None:
                            OCNT_[2] += (rmk_ & trn_now_).sum()
                            OCNT_[3] += (rmk_ & trn_now_ & OHFA_).sum()
                        if OCHG_ is not None:
                            own_ = rmk_ if trn_now_ is None else (rmk_ & ~trn_now_)
                            OCNT_[4] += own_.sum()
                            OCNT_[5] += (own_ & OCHG_).sum()
                        if not OUT_OFF[0]:
                            try:
                                OG_R.append(torch.where(rmk_, gon_, torch.full_like(gon_, -1)))
                                OND_R.append(OHFA_.clone())
                                rw_ = torch.nonzero(rmk_, as_tuple=True)[0]
                                OR_T.append(torch.full((len(rw_),), t, dtype=torch.int16, device=dev))
                                OR_I.append(rw_.int())
                                OR_S.append(s_keep_[rw_].half())
                                OR_G.append(gon_[rw_].to(torch.int8))
                                OR_D.append(dec_h[rw_])
                                OR_TR.append(trn_now_[rw_] if trn_now_ is not None else torch.zeros(len(rw_), dtype=torch.bool, device=dev))
                                OR_C.append(OCT_[rw_] if OCT_ is not None else torch.zeros(len(rw_), dtype=torch.bool, device=dev))
                                OR_B.append(OBASE_[rw_].half())
                            except Exception:
                                out_fail()
                        if O22_PLAY and not OUT_OFF[0] and not O22_OFF[0] and not DR_FAIL[0]:   # (2.2a) its own guard (the review): a failure here
                            try:                                         # turns 2.2a's parts off, never the built outlook (and the other way round)
                                ok_d = DSC_.get("sit") is not None
                                DR_OK.append(torch.full((len(rw_),), ok_d, dtype=torch.bool, device=dev))
                                DR_SIT.append(DSC_["sit"][rw_].half().cpu() if ok_d else torch.zeros(len(rw_), len(DSC_L["sit"]), dtype=torch.float16))
                                DR_TGT.append(DSC_["tgt"][rw_].half().cpu() if ok_d else torch.zeros(len(rw_), NI_H, len(DSC_L["tgt"]), dtype=torch.float16))   # (on the
                                #                                      host as they are made: the card holds only the reading's own)
                                if TRK_L.get("pass"):
                                    DR_TIN.append(DSC_["tin"][rw_].half().cpu() if ok_d else torch.zeros(len(rw_), int(TRK_L["width"]), dtype=torch.float16))
                                    DR_PTS.append(torch.from_numpy(np.asarray(DSC_["pts"], np.float16))[rw_.cpu()] if ok_d
                                                  else torch.zeros(len(rw_), NI_H, 3, dtype=torch.float16))
                                eb_ = torch.from_numpy(o22_edge_bin(O22_FR, FOE_)).to(dev)
                                DR_EB.append(eb_[rw_].to(torch.int8))
                                ATK_[:, 0] += torch.bincount(eb_[rmk_].long(), minlength=5)[:5].double()
                                ATK_[:, 1] += torch.bincount(eb_[rmk_ & (gon_ == int(E_.EN_INTENT))].long(), minlength=5)[:5].double()
                                if ok_d and DSC_.get("trk") is not None:
                                    tk_ = DSC_["trk"]
                                    ATK_[:, 2] += torch.zeros(5, dtype=torch.float64, device=dev).index_add_(0, eb_[rmk_].long(), tk_[rmk_, 4].double())
                                    ATK_[:, 3] += torch.zeros(5, dtype=torch.float64, device=dev).index_add_(0, eb_[rmk_].long(), tk_[rmk_, 5].double())
                                    ATK_[:, 4] += torch.bincount(eb_[rmk_].long(), minlength=5)[:5].double()
                            except Exception:
                                DR_FAIL[0] = True                        # (the rows would no longer line up with the outlook's: none this rollout)
                                o22_fail()
                        OHFA_ = None
                ev_f = b_hon[t] & (live > 0) & dec_h & MINE_F        # mid-trip): the pick, its log-probability as played, his target logits as played
                ev_f = ev_f & ~b_rdx[t]
                if bool(ev_f.any()):                                 # less the lever's add, the add and its share as played
                    em_ = torch.nonzero(ev_f, as_tuple=True)[0]
                    la_e = FG_["levadd"][em_]
                    it_e = FG_["it"][em_].float().clone()
                    it_e[:, int(E_.EN_INTENT)] = it_e[:, int(E_.EN_INTENT)] - la_e
                    FEV_.append(dict(t=t, i=em_, pick=b_act[t, em_, I_HEAD].long(), lp=b_lpi[t][em_].float(), it=it_e,
                                     la=la_e, g=torch.full((len(em_),), LV_G, device=dev), draw=b_hfr[t][em_]))
                live = torch.where(b_hon[t], live * dec_h.float(), live)
                live = torch.where(b_fpr[t], torch.zeros_like(live), live)    # none of its frames in a target lesson
                if OUT_PLAY and trn_now_ is not None:                    # (2.1f) a trial trip is off-policy: none of its frames in any target lesson
                    live = torch.where(trn_now_, torch.zeros_like(live), live)    # (his hands' and the head's: the held draw's own mask, b_live)
                    OCNT_[6] += (trn_now_ & (live > 0)).sum()
                HD_["kf"] = kf_n
                HD_["te"] = torch.from_numpy(np.concatenate([r[3]["trip_end"][0] for r in res])).to(dev)
                HD_["te"] = HD_["te"] | FG_["pend"]
            b_live[t] = live
            if KEEP:                                                     # (1.4c) the readings his keep choice decided (his seats), the numbers
                kl_ = torch.from_numpy((np.concatenate([r[22] if r[22] is not None else np.zeros(len(r[2]), bool) for r in res])).astype(np.float32)).to(dev)
                kl2_ = (kl_ > 1.5).float()                               # (2.1, KEEP_ZONE) 2: the quiet layer decided; 1: the zone layer (1.7a's)
                kl_ = (kl_ > 0.5).float() - kl2_
                b_kl[t] = kl_ * (~snap_players).float() if has_snaps else kl_    # it reads on the next frame
                if KQ:
                    b_kql[t] = kl2_ * (~snap_players).float() if has_snaps else kl2_
                KF_ = torch.from_numpy((np.concatenate([r[23] for r in res])).astype(np.float32)).to(dev)
                if CMB:                                                  # (1.7) the readings the combat order counted at (his seats), where a new
                    oc_ = torch.from_numpy((np.concatenate([r[24] if r[24] is not None else np.zeros(len(r[2]), np.int8) for r in res])).astype(np.float32)).to(dev)
                    mine_ = (~snap_players).float() if has_snaps else 1.0   # kind took the target's place; the candidates after a tick's frame
                    b_ol[t] = (oc_ > 0.5).float() * mine_
                    b_oon[t] = (oc_ > 1.5).float()
                    if res[0][25] is not None:
                        OX_ = tuple(np.concatenate([r[25][i_] for r in res]) for i_ in range(3))
                    if b_wl is not None:
                        b_wl[t] = torch.from_numpy((np.concatenate([r[26] if r[26] is not None else np.zeros(len(r[2]), bool) for r in res])).astype(np.float32)).to(dev)
            b_iteach[t] = torch.from_numpy(np.concatenate([r[7] for r in res])).to(dev)
            dec = torch.from_numpy((np.concatenate([r[8] for r in res])).astype(np.float32)).to(dev)
                #                                                          does not count there (head_masks, here and in every pass of the learner)
            jcode = dec.long()
            dec = (jcode == 1).float()
            b_dec[t] = dec
            ll = torch.from_numpy((np.concatenate([r[9] for r in res])).astype(np.float32)).to(dev)
            lo = torch.from_numpy((np.concatenate([r[10] for r in res])).astype(np.float32)).to(dev)
            b_ll[t], b_lo[t] = ll, lo
            b_so[t] = torch.from_numpy((np.concatenate([r[17] for r in res])).astype(np.float32)).to(dev)   # (--solo-self-drive)
            b_lab[t] = torch.from_numpy(np.concatenate([r[13] for r in res])).to(dev)
            # an output's part counts only on the frames its choice was read: the intention's when it was read, the left
            # hand's (keys, weapon key) on the one frame in four it decides on (until 2026-10-08 all four were counted and
            # three were noise), the switch to his legs when it was read, what his legs take only while he moves himself
            av_ = jump_only(act[:, V_HEAD], jcode)
            b_act[t, :, V_HEAD] = av_.to(b_act.device)
            lps[V_HEAD] = ds[V_HEAD].log_prob(av_)
            ks_ = torch.from_numpy((np.concatenate([r[3]["key_set"][0] for r in res]))
                                   .astype(np.int64)).to(dev)        # played as his draw did; his draw alone: his draw as before
            for c_, j_ in enumerate(KS_HEADS):
                v_ = b_act[t, :, j_].to(dev)
                if True and j_ == V_HEAD:                              # (every frame a reading of the left hand: KEY_EVERY 1)
                    KS_BAD[1] += (jcode != 1).sum()
                one_ = ks_[:, c_] == (torch.ones_like(v_) << v_.clamp(0, ACTION_DIMS[j_] - 1))
                KS_BAD[0] += (((ks_[:, c_] >> v_.clamp(0, ACTION_DIMS[j_] - 1)) & 1) == 0).sum()    # (his own draw is in its set, always)
                cv_ = torch.where(one_, v_, KS_CODE + ks_[:, c_])
                b_act[t, :, j_] = cv_.to(b_act.device)
                lps[j_] = ds[j_].log_prob(cv_)
                lm_ = (~snap_players) if has_snaps else torch.ones_like(one_)
                KS_N[c_] += torch.stack([(lm_ & one_).sum(), (lm_ & (ks_[:, c_] == (1 << ACTION_DIMS[j_]) - 1)).sum(), lm_.sum()]).double()
            if WCR or False:                                          # (the head's own ratio of the weapon key, as played)
                b_lpw[t] = lps[HAND_HEAD]
            if FCR:
                b_lpf[t] = lps[5]
            _rd_t0 = b_rdr[t].float() if b_rdr is not None else None
            _rd_hm = (_rd_t0, b_rce[t].float(), b_rcr[t].float()) if (False or MOVE25_ON) else (
                (_rd_t0))
            b_logp[t] = sum(lp_ if m_ is None else lp_ * m_ for lp_, m_ in zip(lps, head_masks(
                dec, live, ll, lo, act, b_so[t], lt=live * (1.0 - b_oon[t]) if CMB else ((live * (1.0 - b_jl[t].float()))),
                wl=b_wl[t] if b_wl is not None else None,
                wd=b_wd[t] if b_wd is not None else None,
                rd=_rd_hm)))   # (2.2e/2.3b/2.5a/2.5b)
            if KEEP:                                                     # (1.4c) the keep choice joins what he did, where it decided
                b_logp[t] = b_logp[t] + b_lpk[t] * b_kl[t]
                if KQ:                                                   # (2.1) the quiet layer too, where it decided
                    b_logp[t] = b_logp[t] + b_lpq[t] * b_kql[t]
            if CMB:                                                      # (1.7) the combat order too, where it was asked and counted
                b_logp[t] = b_logp[t] + b_lpo[t] * b_ol[t]
                if b_wl is not None:                                     # (WAYS) and the way's log-probability as played, for the head's term
                    b_lpwy[t] = lps[W_HEAD]
            b_lr[t] = torch.from_numpy(np.concatenate([r[16] for r in res])).to(dev)        # what he did on the frames his legs moved him
            with torch.no_grad():
                b_llp[t] = legs_lp(lgl_, b_lr[t], dec, lo)[0]
            b_logp[t] = b_logp[t] + b_llp[t]
            scr = torch.from_numpy((np.concatenate([r[4] for r in res])).astype(np.float32)).to(dev)
            teach = np.concatenate([r[5] for r in res])
            rjl = np.concatenate([r[18] if r[18] is not None else np.zeros(len(r[2]), np.int8) for r in res]).astype(np.int8)
            aux = np.concatenate([r[12] for r in res])
            if b_hw is not None:                                     # (2.1, --ins-pay-win) this step's change in win chance, at full precision
                b_hw[t] = torch.from_numpy(np.ascontiguousarray(aux[:, HW_IX], dtype=np.float32)).to(dev) * HW_G
            fr_l = torch.from_numpy(np.ascontiguousarray(aux[:, list(E_.AUX_COLS).index("frag")] > 0.5)).to(dev)
            FG_["fsince"] = torch.where(fr_l, torch.zeros_like(FG_["fsince"]), FG_["fsince"] + 1.0)
            LVF_[0] += float((MINE_F & (FG_["st"][:, 5] > 0)).sum())
            LVF_[1] += float((MINE_F & fr_l).sum())
            LVF_[3] += float((MINE_F & (FG_["st"][:, 5] > 0) & (HD_["kf"][:, 2].long() == int(E_.EN_INTENT))).sum())
            h = h * (1.0 - d)[:, None]                                   # memory resets where done is set (a game's / round's start or end; a death only in movement and jump runs)
            h_opp = h_opp * (1.0 - d)[:, None]
            if h_ref is not None:                                        # (3.1a) ... and the reference's, where his own resets
                h_ref = h_ref * (1.0 - d)[:, None]
            if BS_ is not None:                                          # (--belief) ... and the belief's, by the same flag
                BS_.reset(d)
            if TOK_ is not None:                                         # (v0.4.1) ... and the token's answer
                TOK_.reset(d.cpu().numpy())
            if SM is not None:                                           # (--slow-mem) ... and the slow memory's
                SM.reset(d)
                SM_O.reset(d)
            if HS is not None:                                           # (--head) ... and the head's
                HS.reset(d)
                HS_O.reset(d)
            if H2S is not None:                                          # (--head2) ... and the strategy head's
                H2S.reset(d)
                H2O.reset(d)
            if PIH_PLAY:                                                 # (2.1d) ... and the plan's held odds: even (no pull until its next refresh:
                PL_ = torch.where((d > 0)[:, None, None], PU_, PL_)      # the spawn's new draw, the next frame)
            if SH_PLAY:                                                  # (2.1e) ... and the slow halves: zeros, even odds, their clocks from naught
                SHS.reset(d)
                PLF_ = PLF_ & ~(d > 0)
            for w_, r in enumerate(res):
                for k, v in r[3].items():
                    if isinstance(v, list):
                        continue
                    if not w_move[w_]:                               # (a move-only simulator: by map only)
                        agg[k] = agg.get(k, 0) + v
                    if k in MAP_KEYS:
                        am_ = agg_map.setdefault(w_map[w_], {})
                        am_[k] = am_.get(k, 0) + v
                for tr_ in r[3].get("way_trips", ()):                # (WAYS) his finished trips between two places, by map and pair
                    trips.append((w_map[w_], int(tr_[0]), int(tr_[1]), tr_[2:]))
                for mk, ek in zip(r[3]["match_of_kill"], r[3]["even_kill"]):
                    if mk >= w_match[w_] // 2:                       # second half of the worker = league matches
                        lk[0 if ek else 1] += 1
                        if hb_acc is not None and has_snaps:         # (1.5a, C) by the league seat's habit (the match's odd seat)
                            hb_acc[HB_KIND[w_off[w_] + 2 * int(mk) + 1], 1 if ek else 2] += 1
            RP_["gather"] += time.perf_counter() - tp4_                  # (the replies put together and onto the card, the counters)
        for p in pipes:                                                  # (time.rollout_parts) the workers' own seconds of this rollout
            p.send(("times", None))
        tw_all_ = [p.recv() for p in pipes]
        RP_ = {k_: round(v_, 2) for k_, v_ in RP_.items()}
        for k_ in ("step", "legs_prep", "send", "idle"):                 # (the workers': mean and slowest, seconds of the rollout)
            v_ = [float(x_.get(k_, 0.0)) for x_ in tw_all_]
            RP_["worker_" + k_] = [round(float(np.mean(v_)), 2), round(float(np.max(v_)), 2)] if v_ else None
        with torch.no_grad():
            if HEADL:                                                    # (--head) the frame after the rollout: never a tick (T is whole ticks)
                _, vT_, hT_ = net.step(torch.from_numpy(norm(obs)).to(dev), h, hd=HS.peek(),
                                       xl=torch.from_numpy(legs_x).to(dev) if UNI_ON else None)
            else:
                btT_ = None
                if TOK_ is not None:                                     # (v0.4.1) the frame after: the token on a copy (the next rollout's first
                    st_ = TOK_.state()                                   # frame makes it again from the same state)
                    TOK_.see(obs)
                    btT_ = torch.from_numpy(TOK_.features(*btoken_.pose_from_aux(aux, AUXC_))).to(dev).float()
                    TOK_.load(st_)
                xT_ = torch.from_numpy(norm(obs)).to(dev)
                lgT_, vT_, hT_ = net.step(xT_, h, sm=SM.peek() if SM is not None else None,
                                          xl=torch.from_numpy(legs_x).to(dev) if UNI_ON else None, bt=btT_,
                                          g2=H2S.adds(net.head2) if H2 else None,
                                          w24=(torch.from_numpy(w24_np).to(dev) if (W24_ON and w24_np is not None) else None))
                if True and FG_["F"] is not None:                       # (2.2c) the lever's two forecasts at the frame after (the bootstrap)
                    htr_f = net.head2.trk.trunk(tracker_.inp(TRK_L, BS_.s, xT_))
                    xr_f = fightnet_.raw_lever(FL, BS_.s, tracker_.readable(net.head2.trk.l3(htr_f)), xT_,
                                               torch.log_softmax(lgT_[:, HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]].float(), -1), H2S.s, hT_[:, :H],
                                               HD_["kf"][:, 2].long(), HD_["kf"][:, 0], torch)
                    FV_[J_F] = fnet_(fightnet_.norm_in(FL, xr_f, torch))[1][MI_F].float()
                elif True and FG_["F"] is not None:                       # (2.2b) the fight network's two forecasts at the frame after (the bootstrap)
                    Fd_ = {k_: torch.from_numpy(np.asarray(v_)).to(dev) for k_, v_ in FG_["F"].items()}
                    htr_f = net.head2.trk.trunk(tracker_.inp(TRK_L, BS_.s, xT_))
                    p3_f = torch.sigmoid(net.head2.trk.pass_logits(htr_f, fightnet_.pass_in(FL, Fd_["Xc"], torch))).float()
                    rows_f, ps_f, _, _ = fightnet_.options(Fd_, p3_f, torch)
                    xr_f = fightnet_.raw(FL, BS_.s, tracker_.readable(net.head2.trk.l3(htr_f)), xT_,
                                         torch.log_softmax(lgT_[:, HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]].float(), -1), H2S.s, hT_[:, :H], rows_f, ps_f,
                                         HD_["kf"][:, 2].long(), FG_["st"][:, 0].long(), HD_["kf"][:, 0], torch)
                    FV_[J_F] = fnet_(fightnet_.norm_in(FL, xr_f, torch))[2][MI_F].float()
                else:  # (FGT: always)
                    FV_[J_F] = FV_[J_F - 1]
                if H2:
                    b_vh[T] = head2_.value(net.head2, H2S.s, hT_)
                    if b_vhw is not None:                                # (2.3c, --value-parts) the bootstrap's win part
                        b_vhw[T] = net.h2vw(torch.cat([H2S.s, hT_], -1)).squeeze(-1).float()
                        b_vh[T] = b_vh[T] + b_vhw[T]
                    if b_vhc is not None:                                # (2.4a, --h2-cpay) bootstrap combat part
                        b_vhc[T] = net.h2vc(torch.cat([H2S.s, hT_], -1)).squeeze(-1).float()
                        b_vh[T] = b_vh[T] + b_vhc[T]
                    if b_vw is not None:
                        b_vw[T] = head2_.value_w(net.head2, H2S.s, hT_)
            if False or MOVE25_ON:                                      # (2.3b/2.5a) the bootstrap on a race/course frame: vr (AFTER VP_ON!)
                rT_ = torch.from_numpy((np.asarray(rdr_np) == 3) | (np.asarray(rdr_np) == 4)).to(dev)
                vT_ = torch.where(rT_, net.vr(net.zl).squeeze(-1), vT_)
            b_val[T] = vT_
            if b_vwm is not None:
                b_vwm[T] = (b_val[T] - b_vpi[T]).detach() + net.vwm(net.zl).squeeze(-1).float()
            b_val2[T] = net.v2(net.zl)
        if b_aux is not None:                                            # (--aux; --track)
            b_aux[T] = torch.from_numpy(aux)
        b_bel[T] = torch.from_numpy(np.ascontiguousarray(obs[:, BEL_IX], dtype=np.float32))
        fod_b = None
        if FOD_ON:
            FOD_G[0] = FOD_G0[upd] + T                                   # (--fight-odds) the next rollout's rows follow on
            if b_aux is not None:                                        # ... the rows whose label came in this rollout, taken out now
                fod_b = fightodds_.batch(FOD_RING[0], FOD_G0[upd], b_aux, TRK_IX, int(FOD_L["horizon"]))
            FOD_G0.pop(upd, None)
        spr_b = None
        if SPR_ON:
            SPR_G[0] = SPR_G0[upd] + T                                   # (--space-read) the next rollout's rows follow on
            if b_aux is not None:                                        # ... this rollout's kept rows with their own frame's truth (drill frames out)
                spr_b = spaceread_.batch(SPR_RING[0], SPR_G0[upd], b_aux, TRK_IX, rdx=b_rdx)
            SPR_G0.pop(upd, None)
        if True and not O22_PLAY:                                         # (2.2b) the tracker's rows whose labels came in (its lesson without the outlook)
            TRK_G[0] = TRK_G0[upd] + T
            if not O22_OFF[0]:
                try:
                    TRK_NB, TRK_CB, TRK_CT = o22_tracker_rows(TRK_G0[upd], b_aux, b_done, T, O22_IX)
                except Exception:
                    TRK_NB = TRK_CB = TRK_CT = None
                    o22_fail()
            TRK_G0.pop(upd, None)
            C["o22now"] = O22_NOW
        C["fg"] = FG_
        ev_ = {}
        if FEV_:
            for k_ in FEV_[0]:
                if k_ == "t":
                    ev_["t"] = torch.cat([torch.full((len(e_["i"]),), e_["t"], dtype=torch.long) for e_ in FEV_])
                else:
                    ev_[k_] = torch.cat([e_[k_] for e_ in FEV_]).cpu()
            ev_["seat"] = SI_F[torch.cat([e_["i"] for e_ in FEV_])].cpu()
        FGR_ = dict(X=FX_, V=FV_.cpu(), pay=FPAY_.cpu(), done=FDN_.cpu(), ev=ev_, mine=MI_F.cpu(), nm=NM_F, lever=True, rdr=FRD_,
                    pas={k_: (torch.cat(v_) if v_ else None) for k_, v_ in FPS_.items()}, cnt=FC_.cpu().numpy(), sz=FSZ_.cpu().numpy(),
                    lvc=LVC_.cpu().numpy(), lvf=LVF_.cpu().numpy(), lvmax=float(LVMAX_),
                    dials=dict(LEV_G=LV_G, league_fight=bool(FGO_), league_lev_g=float(FN_OPP_D[0]) if FGO_ else 0.0),
                    b_lev=b_lev)
        if O22_PLAY:                                                     # (2.2a) the second value's bootstrap; the tracker's rows whose labels came in
            with torch.no_grad():
                b_vwi[T] = net.head2.vw(H2S.s).float()
            TRK_G[0] = TRK_G0[upd] + T
            if not O22_OFF[0]:
                try:
                    TRK_NB, TRK_CB, TRK_CT = o22_tracker_rows(TRK_G0[upd], b_aux, b_done, T, O22_IX)
                except Exception:
                    TRK_NB = TRK_CB = TRK_CT = None
                    o22_fail()
            TRK_G0.pop(upd, None)
        ctl_b = None
        if CTL_ON:
            CTL_G[0] = CTL_G0[upd] + T                                   # (--control) the next rollout's rows follow on
            if b_aux is not None:                                        # ... the rows whose label came in this rollout, taken out
                ctl_b = control_.batch(CTL_RING[0], CTL_G0[upd], b_aux, TRK_IX, int(CTL_L["horizon"]))   # now, before the next
            CTL_G0.pop(upd, None)                                        # rollout writes over the ring (with --overlap too)
        r24_b = None
        t_done = time.time()
        PLAN_R = None                                                    # (2.1c, --plan) this rollout's readouts, handed to its own update
        HELD_R = None
        C.update(obs=obs, teach=teach, hand=hand, aux=aux, legs_x=legs_x, scr=scr, h=h, h_opp=h_opp, rjl=rjl, rjc=rjc)
        MELD_R = None
        C["rdr"] = rdr_np
        if W24_ON:
            C["w24"] = w24_np
        if HELD:
            HELD_R = (HG_PLAY, [float(x_) for x_ in HD_CNT.cpu()])   # (handed to its own update through R: --overlap)
            C["hd"] = HD_                                                # (2.1c) the held draw's numbers, coins and ends, carried to the next rollout
        PULL_R = PLAN_ROWS = None                                        # (2.1d) the pull as played; the plan's rows for its lesson in the learner
        if PIH_PLAY:
            C["pl"], C["pj"] = PL_, PJ0_ + T // BK                       # (the odds held and the run's count of keep readings, carried over)
            PULL_R = dict(g=PG_PLAY, h=PH_, g_opp=PG_OPP, floor=PFL_)
        if PIH_PLAY and not PLAN_OFF[0]:                                 # (2.1d) the plan's labels and rows here (his odds before the pull), its
            try:                                                         # readouts and its lesson in the learner, on the learner's copy (rows on the
                t_pl = time.time()                                       # host, half precision); the readouts of play (the pull's counterfactual,
                with torch.no_grad():                                    # the kinds of his changes) below
                    lab_p = slowplan_.labels(b_pf, b_done[:T], b_prow, PLAN_L["horizons"], BK)
                S_l, P_l, Y_l, H_l = [], [], [], []
                for h_i, (jj_p, ii_p, yy_p) in enumerate(lab_p):
                    S_l.append(b_ps[jj_p, ii_p].half().cpu())
                    P_l.append(b_pf[jj_p, ii_p].half().cpu())
                    Y_l.append(yy_p.half().cpu())
                    H_l.append(torch.full((len(yy_p),), h_i, dtype=torch.int8))
                PLAN_ROWS = dict(S=torch.cat(S_l), P=torch.cat(P_l), Y=torch.cat(Y_l), H=torch.cat(H_l), secs=time.time() - t_pl)
                sm_p = float(HD_CNT[1]) / 2400.0                         # (his held seat-minutes)
                full_ = PBK_["t0"] <= (T - 1 - 80)
                PLAN_R = dict(
                    hz={}, loss=None, rows=int(len(PLAN_ROWS["Y"])), secs=None,
                    pull_changes_min={str(k_p): round(float(PCF_N[k_i]) / max(sm_p, 1e-9), 3) if sm_p > 0 else None for k_i, k_p in enumerate(PK_)},
                    held_min=round(sm_p, 3),
                    changes=dict(n=int(PCH_[0]), back_2s=round(float((PBK_["back"] & full_).sum()) / max(1.0, float(full_.sum())), 4),
                                 n_2s=int(full_.sum()), news=round(float(PCH_[1]) / max(1.0, float(PCH_[0])), 4),
                                 against_plan=round(float(PCH_[2]) / max(1.0, float(PCH_[0])), 4)))
            except Exception:
                plan_fail()
        elif PLAN is not None and not PLAN_OFF[0]:                                           # (2.1c, --plan) the slow plan's labels, its readouts BEFORE the lesson
            try:
                t_pl = time.time()                                           # (held out), the lesson (its own Adam and stream), the loss after
                C["pl"] = PL_
                with torch.no_grad():
                    lab_p = slowplan_.labels(b_pf, b_done[:T], b_prow, PLAN_L["horizons"], BK)
                hz_p, S_l, Y_l, H_l = {}, [], [], []
                for h_i, (jj_p, ii_p, yy_p) in enumerate(lab_p):
                    S_h, P_h = b_ps[jj_p, ii_p], b_pf[jj_p, ii_p]
                    hz_p[h_i] = slowplan_.readouts(PLAN, S_h, P_h, yy_p.to(dev), h_i)
                    S_l.append(S_h)
                    Y_l.append(yy_p.to(dev))
                    H_l.append(torch.full((len(yy_p),), h_i, dtype=torch.long, device=dev))
                S_a, Y_a, H_a = torch.cat(S_l), torch.cat(Y_l), torch.cat(H_l)
                with PLAN_LOCK, torch.enable_grad():
                    slowplan_.learn(PLAN, PLAN_OPT, S_a, Y_a, H_a, epochs=2, mb=1024, gen=PLAN_GEN, clip=1.0)
                    loss_p = slowplan_.loss_of(PLAN, S_a, Y_a, H_a)
                sm_p = float(HD_CNT[1]) / 2400.0                             # (his held seat-minutes)
                full_ = PBK_["t0"] <= (T - 1 - 80)
                PLAN_R = dict(
                    hz={int(PLAN_L["horizons"][h_i]): r_ for h_i, r_ in hz_p.items()},
                    loss=round(loss_p, 5) if loss_p is not None else None, rows=int(len(Y_a)), secs=round(time.time() - t_pl, 3),
                    pull_changes_min={str(k_p): round(float(PCF_N[k_i]) / max(sm_p, 1e-9), 3) if sm_p > 0 else None for k_i, k_p in enumerate(PK_)},
                    held_min=round(sm_p, 3),
                    changes=dict(n=int(PCH_[0]), back_2s=round(float((PBK_["back"] & full_).sum()) / max(1.0, float(full_.sum())), 4),
                                 n_2s=int(full_.sum()), news=round(float(PCH_[1]) / max(1.0, float(PCH_[0])), 4),
                                 against_plan=round(float(PCH_[2]) / max(1.0, float(PCH_[0])), 4)))
            except Exception:
                plan_fail()
        if PLAN_R is not None and isinstance(PLAN_R.get("changes"), dict) and not PLAN_OFF[0]:   # (b22r) the kinds of his changes: the record's
            if CK_OFF[0]:                                                # new keys (readouts only; the keys above unchanged)
                PLAN_R["changes"]["kinds_off"] = True
            else:
                try:
                    ck_mx_ = bool(True and SH_PLAY and SH_MIXED and MX_P > 0)
                    PLAN_R["changes"].update(chgk_.summary(CK_S, CK_NB, PBK_, PCH_, T, BK, float(HD_CNT[1]) / 2400.0,
                                                           "mixed {}".format(round(float(MX_P), 4)) if ck_mx_ else "fast"))
                except Exception:
                    ck_fail()
                    PLAN_R["changes"]["kinds_off"] = True
        if SH_PLAY:                                                      # (2.1e) the slow halves as played (the dials of his network and the league's)
            C["plf"] = PLF_
            SH_R = dict(mix=MX_P, back=BK_P, pick=PK_P, mix_opp=MX_O, back_opp=BK_O, pick_opp=PK_O, opp_has=SO_ON, off=bool(SH_OFF[0]))
        if SH_PLAY and not SH_OFF[0] and not PLAN_OFF[0]:                # (2.1e) the halves' rows for their lesson in the learner (his seats' ticks:
            try:                                                         # the inputs, the causes, the resets before; the labels: his fast odds
                t_sh = time.time()                                       # before the pull over the next h readings; the fast plan's held odds and his
                assert len(SH_RPF) == len(SH_RT), "the slow rows and the fast plan's odds at them: {} and {}".format(len(SH_RT), len(SH_RPF))
                sm_s = float(NM_S) * T / 2400.0                          # odds at the reading beside them, for the readouts); on the host, half
                if SH_RT:                                                # precision; the readouts of play (ticks by cause, the odds' moves, the
                    rt_ = torch.cat(SH_RT).long()                        # replayed pull with each half's odds)
                    rg_ = torch.cat(SH_RG).long()
                    with torch.no_grad():
                        Y_s, OK_s = slowhalf_.labels_at(b_pf, b_done[:T], rt_ // BK, rg_, SH_L["horizons"], BK)
                        PN_s = b_pf[rt_ // BK, rg_]
                    SH_ROWS = dict(t=rt_.int().cpu(), i=SH_IDX[rg_].int().cpu(), x=torch.cat(SH_RX).cpu(), c=torch.cat(SH_RC).cpu(),
                                   z=torch.cat(SH_RZ).cpu(), pf=torch.cat(SH_RPF).cpu(), y=Y_s.half().cpu(), ok=OK_s.cpu(), pn=PN_s.half().cpu(),
                                   s0=SH_S0.cpu(), nseat=NM_S)
                acc_ = SH_ACC.cpu().numpy()
                sm_h = float(HD_CNT[1]) / 2400.0                         # (his held seat-minutes: the replayed pull's unit, as the plan's)
                SH_R.update(
                    rows=int(len(SH_ROWS["t"])) if SH_ROWS is not None else 0, seat_min=round(sm_s, 3), secs=time.time() - t_sh,
                    halves=[dict(clock=int(SH_L["clocks"][k_]),
                                 ticks_min=dict(all=round(acc_[k_, 3] / max(sm_s, 1e-9), 3), clock=round(acc_[k_, 0] / max(sm_s, 1e-9), 3),
                                                trip_end=round(acc_[k_, 1] / max(sm_s, 1e-9), 3), change=round(acc_[k_, 2] / max(sm_s, 1e-9), 3)),
                                 tv=round(acc_[k_, 4] / max(1.0, acc_[k_, 5]), 5), tv_n=int(acc_[k_, 5]),
                                 pull_changes_min={str(k_p): round(float(PCFS_N[k_, k_i]) / max(sm_h, 1e-9), 3) if sm_h > 0 else None
                                                   for k_i, k_p in enumerate((0.0, 0.5, 1.0, 2.0))}) for k_ in range(SHS.K)],
                    fast=dict(tv=round(float(SH_FTV[0]) / max(1.0, float(SH_FTV[1])), 5), tv_n=int(SH_FTV[1]), every=int(PLAN_L["every"])),
                    tv_h=int(PLAN_L["horizons"][PH_]))
            except Exception:
                SH_ROWS = None
                slow_fail()
        if OUT_PLAY:                                                     # (2.1f) the outlook as played, its rows for the lesson in the learner (host)
            C["otr"] = dict(OTR_, any=bool(OTR_["trial"].any())) if OTR_ is not None else None
            if OCT_ is not None:
                C["octl"] = OCT_
            OUT_R = dict(g=OG_P, pick=OK_P, g_opp=OG_O, pick_opp=OK_O, opp_has=bool(OO_ON), trial=TR_PLAY, term_on=bool(OT_ON),
                         cnt=[float(x_) for x_ in OCNT_.cpu()], ctrl=OCT_ is not None)
            if not OUT_OFF[0]:
                try:
                    OUT_ROWS = dict(t=torch.cat(OR_T).cpu(), i=torch.cat(OR_I).cpu(), s=torch.cat(OR_S).cpu(), g=torch.cat(OR_G).cpu(),
                                    d=torch.cat(OR_D).cpu(), tr=torch.cat(OR_TR).cpu(), c=torch.cat(OR_C).cpu(), b=torch.cat(OR_B).cpu(),
                                    gr=torch.stack(OG_R).to(torch.int8).cpu(), nd=torch.stack(OND_R).cpu()) if OR_T else None
                except Exception:
                    OUT_ROWS = None
                    out_fail()
            OR_T = OR_I = OR_S = OR_G = OR_D = OR_TR = OR_C = OR_B = OG_R = OND_R = None
        if O22_PLAY:                                                     # (2.2a) carried to the next rollout: the description's numbers of the coming
            C["dox"], C["dsc"], C["o22now"] = DOX_, DSC_, O22_NOW        # reading, the held desc terms, the truths
            O22_R = dict(src=OS_P, src_opp=OS_O, atk=ATK_.cpu().numpy().tolist(), nonfinite_built=int(NF_B[0]), nonfinite_desc=int(NF_D[0]),
                         rows_failed=bool(DR_FAIL[0]))
            if not O22_OFF[0] and not DR_FAIL[0] and OUT_ROWS is not None and DR_SIT:
                try:
                    O22_ROWS = dict(sit=torch.cat(DR_SIT).cpu(), tgt=torch.cat(DR_TGT).cpu(), eb=torch.cat(DR_EB).cpu(), ok=torch.cat(DR_OK).cpu(),
                                    **(dict(tin=torch.cat(DR_TIN), pts=torch.cat(DR_PTS)) if DR_TIN else {}))
                except Exception:
                    O22_ROWS = None
                    o22_fail()
            DR_SIT = DR_TGT = DR_EB = DR_OK = DR_TIN = DR_PTS = None
        if KEEP:
            C["kf"] = KF_                                                # (1.4c) what the keep choice reads on the next rollout's first frame
        if CMB:
            C["ox"] = OX_                                                # (1.7) the candidates for the next rollout's first keep reading
        agg["key_sets"] = KS_N.cpu().numpy().reshape(-1)             # value (a finger that could not act), all
        kb_ = KS_BAD.cpu().numpy()
        assert kb_[0] == 0 and kb_[1] == 0, "--key-sets: {} key sets without his own draw, {} frames not a reading of the left hand".format(*kb_)
        return dict(b_hr=b_hr, b_obs=b_obs, b_hq=b_hq, b_rl=b_rl, b_val2=b_val2, b_act=b_act, b_logp=b_logp, b_val=b_val, b_rew=b_rew,
                    b_done=b_done, b_w=b_w, b_live=b_live, b_dec=b_dec, b_ll=b_ll, b_so=b_so, b_lo=b_lo, b_lx=b_lx, b_lr=b_lr, b_rdr=b_rdr, b_rce=b_rce, b_rcr=b_rcr,
                    b_llp=b_llp, b_lab=b_lab, b_iteach=b_iteach, b_teach=b_teach, b_aux=b_aux, b_ht=b_ht, b_bel=b_bel, b_ev=b_ev,
                    b_wg=b_wg, b_wb=b_wb, b_hand=b_hand, b_rj=b_rj, b_rjc=b_rjc, ctl_b=ctl_b, fod_b=fod_b, spr_b=spr_b, h0=h0, raw=raw, agg=agg, agg_map=agg_map, lk=lk, trips=trips,
                    b_wd=b_wd,
                    keep_raw=keep_raw, t_roll=t_roll, t_done=t_done, HD_RS0=HD_RS0, HD_PEND=HD_PEND, HD0=HD0, hd_secs=hd_secs,
                    SL_RS0=SL_RS0, SL_PEND=SL_PEND, SL_S0=SL_S0, sl_secs=sl_secs, RP=RP_, trk=trk_stats_end(TS_, TK_), bs0=bs0,
                    b_btok=b_btok, btg=btg_, rfg=rfg_, sfg=float(C.get("sfg", 0.0)), bfg=bfg_, b_u2=b_u2, b_vh=b_vh, b_lpi=b_lpi, h2s0=h2s0, b_lpw=b_lpw, b_lpf=b_lpf, hb_acc=hb_acc,
                    b_kd=b_kd, b_kx=b_kx, b_kl=b_kl, b_lpk=b_lpk, kg=KG_PLAY if KEEP else 0.0,
                    b_kqd=b_kqd, b_kqx=b_kqx, b_kql=b_kql, b_lpq=b_lpq, b_sv=b_sv, b_km=b_km, kqg=KQG_PLAY,
                    b_ok=b_ok, b_oc=b_oc, b_ol=b_ol, b_oon=b_oon, b_lpo=b_lpo, b_x=b_x, b_c=b_c, b_p=b_p, b_xm=b_xm, b_wl=b_wl, b_lpwy=b_lpwy,
                    cg=CG_PLAY if CMB else 0.0,
                    h2g=float(net.head2.gate) if H2 else 0.0, h2m=float(net.head2.mix) if H2 else 0.0, wv=WV_ST[0].take(),
                    ms_bel=ms_bel, b_ws=b_ws, ins=IB_, b_hw=b_hw, b_vw=b_vw, plan=PLAN_R, held=HELD_R,
                    b_pull=b_pull, pull=PULL_R, plan_rows=PLAN_ROWS, b_xp=b_xp, slow=SH_R, slow_rows=SH_ROWS,
                    b_out=b_out, b_ow=b_ow, out=OUT_R, out_rows=OUT_ROWS,
                    b_o22=b_o22, b_owi=b_owi, b_vwi=b_vwi, o22=O22_R, o22_rows=O22_ROWS, trk_nb=TRK_NB, trk_cb=TRK_CB, trk_ct=TRK_CT,
                    b_hfr=b_hfr if HELD else None, b_hchg=b_hchg if HELD else None, b_prf=b_prf, b_stk=b_stk, fg=FGR_,
                    b_nrx=None, b_nrv=None, b_nrp=None, b_nrl=None,
                    nr_sh=None, nrs=None,
                    b_viax=None, b_viav=None, b_viap=None,
                    b_viac=None, b_vialp=None, b_viam=None,
                    via_g=0.0, vias=None,
                    b_rpi=b_rpi, b_rpw=b_rpw, b_vpi=b_vpi, b_vpw=b_vpw, b_hrw=b_hrw, b_vhw=b_vhw, b_hrc=b_hrc, b_vhc=b_vhc, b_vwm=b_vwm,
                    b_w24=b_w24, cfg=cfg_, w24g=w24g_, lyg=lyg_, lygg=lygg_, llf=llfg_, h2cpg=h2cpg_, h2a=float(net.head2.add) if H2 else 0.0, r24_b=r24_b,
                    mbl=float(C.get("mbl", 0.0)), uf=float(C.get("uf", 0.0)), lpy=float(C.get("lpy", 0.0)), lsf=float(C.get("lsf", 0.0)),
                    tmg=float(C.get("tmg", 1.0)), lsm=float(C.get("lsm", 0.0)), dtf=C.get("dtf"),   # (3.0a, card row 12: every trainer dial on his logits, as played)
                    meld=MELD_R)                                         # (3.1a)

    def launch(upd):
        """(--overlap) between two rollouts: what comes before rollout `upd`, pol copied into ACT, the rollout started in a thread"""
        RM_ = pre_rollout(upd)
        kr_ = obs_count < OBS_FREEZE or (bool(a.obs_dump) and a.obs_dump_from <= upd <= a.obs_dump_to)
        with torch.no_grad():
            sp_ = pol.state_dict()
            for k_, v_ in ACT.state_dict().items():
                v_.copy_(sp_[k_])
            PLAY_SD[upd] = {k_: v_.detach().to("cpu", copy=True) for k_, v_ in ACT.state_dict().items()}   # pull's proof
            for k_ in [k_ for k_ in PLAY_SD if k_ < upd - 2]:
                PLAY_SD.pop(k_, None)
        ACT.fade = pol.fade
        ACT._use_mid_g = True
        ACT.turn_mid_g = pol.turn_mid_g
        ACT.legs_g, ACT.door_g = pol.legs_g, pol.door_g                  # (3.1a)
        ACT.legs_smooth_m = pol.legs_smooth_m
        ACT.mid_bias_level = pol.mid_bias_level
        ACT.unmap_fade = pol.unmap_fade
        ACT.legs_pos_yaw = pol.legs_pos_yaw
        ACT.legs_soft_floor = pol.legs_soft_floor
        if True and WV_ACT is not WV:                                   # (--win-value) the copy the rollout's values come from
            with torch.no_grad():
                for p_, q_ in zip(WV_ACT.parameters(), WV.parameters()):
                    p_.copy_(q_)
        if dev.type == "cuda":
            torch.cuda.synchronize()                                     # (the copies and the league's network are in place)
        box = dict(meta=RM_, R=None, err=None, upd=upd)

        def run_():
            try:
                if RS is not None:
                    with torch.cuda.stream(RS):
                        box["R"] = rollout(ACT, RM_.get("opp_net", opp), CARRY, upd, kr_, RM_["has_snaps"], RM_["opp_ns"], STOP, opp_vg=RM_.get("opp_vg", 0.0))
                        RS.synchronize()
                else:
                    box["R"] = rollout(ACT, RM_.get("opp_net", opp), CARRY, upd, kr_, RM_["has_snaps"], RM_["opp_ns"], STOP, opp_vg=RM_.get("opp_vg", 0.0))
            except BaseException:                                        # noqa: BLE001  (raised again in the main thread)
                import traceback
                box["err"] = traceback.format_exc()
        box["th"] = threading.Thread(target=run_, name="rollout {}".format(upd), daemon=True)
        box["th"].start()
        return box

    def join(box):
        """(--overlap) the rollout started by launch(), once it is over"""
        box["th"].join()
        if box["err"] is not None:
            raise RuntimeError("the rollout's thread (update {}) failed:\n{}".format(box["upd"], box["err"]))
        return box["R"]

    PEND, R, t_prev = None, None, None                                   # (--overlap) the rollout in flight; the last rollout's buffers
    upd0_ = update
    VW_IDS = VW_PS = None                                                # (v0.6.1, --value-warm) the value outputs' tensors
    while time.time() - t_start < a.minutes * 60 and not (a.max_updates > 0 and update - upd0_ >= a.max_updates):
        update += 1
        if H2FZ is not None:                                             # (2.2b restart) the item picker held in this update's learning?
            H2FZ.set_update(update)
        ovl_wait = 0.0
        if PEND is None:                                             # (the first rollout: started and waited for)
            PEND = launch(update)
        t_w = time.time()
        R_new = join(PEND)
        ovl_wait = time.time() - t_w                                 # the main thread's wait for the rollout
        RM, PEND = PEND["meta"], None
        if dev.type == "cuda":
            torch.cuda.synchronize()                                 # (the last learning step is over before its buffers go)
        R = None
        # the last rollout's buffers are let go before the new ones are made: the input buffer alone is 4.7 GiB with
        # 6,800 players, and two of them alive at once is what filled the card (15.8 GB) and broke the cap (2026-10-06)
        b_obs = b_act = b_logp = b_val = b_rew = b_done = b_w = b_live = b_dec = b_ll = b_lo = b_iteach = b_teach = b_rl = b_val2 = None
        b_lx = b_lr = b_llp = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        R, R_new = R_new, None
        b_obs, b_hq, b_rl, b_val2, b_act, b_logp, b_val, b_rew = (R[k_] for k_ in ("b_obs", "b_hq", "b_rl", "b_val2", "b_act", "b_logp", "b_val", "b_rew"))
        b_done, b_w, b_live, b_dec, b_ll, b_so, b_lo, b_lx = (R[k_] for k_ in ("b_done", "b_w", "b_live", "b_dec", "b_ll", "b_so", "b_lo", "b_lx"))
        b_lr, b_llp, b_lab, b_iteach, b_teach, b_aux, b_ht, b_bel = (R[k_] for k_ in ("b_lr", "b_llp", "b_lab", "b_iteach", "b_teach", "b_aux", "b_ht", "b_bel"))
        b_ev, b_wg, b_wb, b_hand, h0, raw, agg, agg_map, lk = (R[k_] for k_ in ("b_ev", "b_wg", "b_wb", "b_hand", "h0", "raw", "agg", "agg_map", "lk"))
        keep_raw, t_roll = R["keep_raw"], R["t_roll"]
        B_RDR = R.get("b_rdr")                      # (2.2e, RDRILL) the drill's frames [T, N] (his seats)
        B_RDRF = B_RDR.float() if B_RDR is not None else None
        RDR_FR = ([float((B_RDRF * (b_w > 0).float()).sum()), float((b_w > 0).float().sum())] if B_RDRF is not None else None)   # (his learner frames: in drills, all)
        B_RCE = R.get("b_rce") if (False or MOVE25_ON) else None        # (2.3a/2.5a) his racing/course frames [T, N]
        B_RCEF = B_RCE.float() if B_RCE is not None else None
        B_RCR = R.get("b_rcr") if (False or MOVE25_ON) else None         # (2.3b/2.5b) course frames on a rocket/gun course [T, N]
        B_RCRF = B_RCR.float() if B_RCR is not None else None
        RCE_FR = ([float((B_RCEF * (b_w > 0).float()).sum()), float((b_w > 0).float().sum())] if B_RCEF is not None else None)   # (his learner frames: in races, all)
        RCR_FR = (float((B_RCRF * (b_w > 0).float()).sum()) if B_RCRF is not None else None)   # (2.3b: ... of them on a rocket course)
        B_HO = ((B_RDR | B_RCE) if B_RDR is not None else B_RCE) if B_RCE is not None else B_RDR          # (2.2e, 2.3a, 2.5a) the frames only the hands learn from: a drill's, a race's, a course's
        B_HOF = B_HO.float() if B_HO is not None else None
        RDR_ACC = [0.0, 0.0]                         # (2.2e) the drill vector's gradient: its size summed, the steps
        VR_ACC = [0.0, 0.0] if (False or MOVE25_ON) else None           # (2.3b/2.5a) the race/course value's gradient: its size summed, the steps
        VEV = None                                                       # (2.3b) the hands' value error (explained variance) on game and race frames
        VSEL_CHK = [0.0, 0]                                              # (2.3b) the game value's proof: |value read - v| on game frames (max), frames checked
        RDR_NF = None                                                    # (2.2e) non-finite numbers in the learning's inputs
        RDR_SKIP = [0]                                                   # (2.2e) pieces without a learner frame, skipped
        RDR_PH = None                                                    # (2.2e, RDR_PROBE: a TEST only, never in a run) the gradient each parameter

        def rd_of(chunk_):
            """(2.2e/2.5a) the drill/course frames of these players [T, n] 0/1 for head_masks (None: off)"""
            if B_RCRF is not None:                                       # (2.3b/2.5b, RACE_B/MOVE25) and the rocket/gun courses' frames: head_masks' rr
                return (B_RDRF[:, chunk_] if B_RDRF is not None else None, B_RCEF[:, chunk_], B_RCRF[:, chunk_])
            if B_RCEF is not None:                                       # (2.3a/2.5a) with course frames: head_masks' rc
                return (B_RDRF[:, chunk_] if B_RDRF is not None else None, B_RCEF[:, chunk_])
            return B_RDRF[:, chunk_] if B_RDRF is not None else None
        B_WD = R.get("b_wd")                                             # (1.7c) the table's weapon key action, -1 where his own stood
        with torch.no_grad():                                            # (v0.6.1, record only) his target against the item rule's: on the frames the
            ir_m_ = (b_iteach >= 0) & (b_live > 0) & (b_w > 0)           # intention was read on his own seats and the rule names an item, the share
            IR_AGREE = [float(((b_act[..., I_HEAD] == b_iteach) & ir_m_).sum()), float(ir_m_.sum())]   # where he chose that item
        b_rj = R.get("b_rj")                                             # (--rj-teach)
        b_rjc = R.get("b_rjc")                                           # (--rj-copy)
        CTL_B = R.pop("ctl_b", None)                                     # (--control) this rollout's labelled states
        FOD_B = R.pop("fod_b", None)                                     # (--fight-odds) this rollout's labelled states
        SPR_B = R.pop("spr_b", None)                                     # (--space-read) this rollout's states and their truth
        MS_B = BR_O = None
        STAY_B, BR_REC_K = [], None                                      # (2.1, --branch-keep) this update's keep forks' labels, their record
        KT_ACC = None                                                    # (2.1) the keep lesson's sums (made in the head's learning)
        KN_B = SPW_B = None
        INS_B = R.pop("ins", None)                                       # (2.1, --ins) this rollout's kept readings
        WV_B = R.pop("wv", None)                                         # (--win-value) this rollout's kept states, segments and counters
        BS0 = R.get("bs0")                                               # (--belief) its state at the rollout's start
        if H2:                                                           # (--head2) its ticks' inputs, values and the intention as played; learnt
            B_U2, B_VH, B_LPI, H2_S0V0, H2G_R = R["b_u2"], R["b_vh"], R["b_lpi"], R["h2s0"], float(R["h2g"])    # at the gate it was played at
            H2M_R = float(R.get("h2m") or 0.0)                           # (b1.4a) ... and the mix
        B_NRX, B_NRV, B_NRP, B_NRL, NR_SHL = R.get("b_nrx"), R.get("b_nrv"), R.get("b_nrp"), R.get("b_nrl"), R.get("nr_sh")   # (2.3c) the rows as played
        B_VIAX, B_VIAV, B_VIAP, B_VIAC, B_VIALP, B_VIAM = (R.get(k_) for k_ in ("b_viax", "b_viav", "b_viap", "b_viac", "b_vialp", "b_viam"))
        VIA_G_R = float(R.get("via_g") or 0.0)
        VIAS_R = R.get("vias")
        B_W24, CFG_R, W24G_R, H2A_R, R24_B = R.get("b_w24"), float(R.get("cfg") or 0.0), float(R.get("w24g") or 0.0), (float(R["h2a"]) if R.get("h2a") is not None else 1.0), R.pop("r24_b", None)
        LYG_R = float(R["lyg"]) if R.get("lyg") is not None else 1.0
        LYGG_R = float(R["lygg"]) if R.get("lygg") is not None else 0.0
        LLFG_R = float(R["llf"]) if R.get("llf") is not None else 0.0
        MBL_R = float(R.get("mbl") or 0.0)
        UF_R = float(R.get("uf") or 0.0)
        LPY_R = float(R.get("lpy") or 0.0)
        LSF_R = float(R.get("lsf") or 0.0)
        TMG_R = float(R["tmg"]) if R.get("tmg") is not None else float(TURN_MID_G[0])   # (3.0a, card row 12) the dials his logits were played with
        LSM_R = float(R["lsm"]) if R.get("lsm") is not None else float(LEGS_SMOOTH_M[0])
        DTF_R = R.get("dtf")
        MELD_RR = R.get("meld") or {}                                    # (3.1a) the fades and the hold's weights as played, the reference's scores
        LGG_R, DGG_R = float(MELD_RR.get("lgg", 1.0)), float(MELD_RR.get("dgg", 1.0))
        HW_R, HW2_R = float(MELD_RR.get("hw", 0.0)), float(MELD_RR.get("hw2", 0.0))
        B_REF = MELD_RR.get("b_ref")
        H2CP_R = float(R.get("h2cpg") or 0.0)
        SGI_ = torch.arange(T, device=dev) // BK                         # (each frame's keep reading)
        NR_ACC = torch.zeros(8, dtype=torch.float64, device=dev)          # (2.3c, first pass) the rows' term: frames, clipped share; size sum, its readings
        NR_RAW_MAX = [0.0]
        W24_ACC = [0.0, 0.0]
        B_KD, B_KX, B_KL, B_LPK = (R.get(k_) for k_ in ("b_kd", "b_kx", "b_kl", "b_lpk"))      # (1.4c) the keep choice as played
        KG_R = float(R.get("kg") or 0.0)                                 # ... at the share it was played at
        B_KQD, B_KQX, B_KQL, B_LPQ, B_SV, B_KM = (R.get(k_) for k_ in ("b_kqd", "b_kqx", "b_kql", "b_lpq", "b_sv", "b_km"))   # (2.1) the quiet
        if HELD:                                                         # (2.1c) the held draw's record of this update's own rollout
            HELD_ST[0] = R.get("held")
        if PLAN is not None:                                             # (2.1c, --plan) the slow plan's readouts of this update's own rollout
            PLAN_ST[0] = R.get("plan")                                   # (for the record: a main-scope holder)
        B_PULL = R.get("b_pull")                       # (2.1d, --pull) the pull on his target logits a frame, as played: added in
        PULL_R = R.get("pull")                         # every pass of the learner that forms the target's distribution
        B_OUT = None                         # (2.1f, --outlook) the outlook's term on his target logits a frame, as played
        PULL_WORST = [None, None]                                        # (readouts) each reading's worst frame, its 99.9th percentile, the frames over 0.003 / 0.01
        PULL_ERR = [None, None]                                          # ... its proof: the target's log p re-made against the rollout's (pull_first_err:
        #                                                                  the inputs at full precision as played; and at half precision as stored)
        KQG_R = float(R.get("kqg") or 0.0)                               # layer as played, the stay value, the keep readings; its share
        B_LPW = R.get("b_lpw")                                           # (1.5a, B) the weapon key as played
        B_LPF = R.get("b_lpf")                                           # (1.7, S6) the fire key as played
        HB_ACC[0] = R.get("hb_acc")                                      # (1.5a, C) the habits' counts
        B_OK, B_OC, B_OL, B_OON, B_LPO = (R.get(k_) for k_ in ("b_ok", "b_oc", "b_ol", "b_oon", "b_lpo"))   # (1.7) the combat order as played,
        B_X, B_C, B_P, B_XM, B_WL, B_LPWY = (R.get(k_) for k_ in ("b_x", "b_c", "b_p", "b_xm", "b_wl", "b_lpwy"))   # its candidates (host)
        CG_R = float(R.get("cg") or 0.0)
        FGR = R.get("fg")                               # (2.2b) the fight network's rollout: the one list as played, the weapon's add
        B_JL = B_JX = B_JP = B_FW = B_LEV = None
        if FGR is not None and FGR.get("lever"):                     # (2.2c) the lever's add on "the enemy" as played [T, N]: every pass adds it again
            B_LEV = FGR["b_lev"]
        elif FGR is not None:
            B_JL, B_JX, B_JP, B_FW = FGR["b_jl"].float(), FGR["b_jx"], FGR["b_jp"], FGR["b_fw"]
        B_LT = b_live * (1.0 - B_OON) if CMB else (b_live * (1.0 - B_JL) if B_JL is not None else b_live)   # (1.7) the target's readings: not where a new
        #                                                                  kind took its place (2.2b: nor where the one list made it: the head's own term)

        def jlp_(lgi_, chunk):
            """(2.2b) the one list's log-probability of its pick [T, n] from his target logits lgi_ [T, n, 17] (the enemy and the places shut) and the
            four scores as played (numbers); where the list did not play: his target's own"""
            jz_ = torch.cat([torch.where(SHUT_, torch.full_like(lgi_.float(), fightnet_.NEG), lgi_.float()), B_JX[:, chunk].float()], -1)
            return torch.log_softmax(jz_, -1).gather(-1, B_JP[:, chunk][..., None]).squeeze(-1)
        if KEEP:                                                         # ... his target's and its log-probability together, where each
            B_LPI = B_LPI * B_LT + B_LPK * B_KL                          # counted: the head's term's reference (the target where it was
            if KQ:                                                       # (2.1) ... the quiet layer where it decided
                B_LPI = B_LPI + B_LPQ * B_KQL
            #                                                              read, the keep choice where it decided)
        if CMB:                                                          # (1.7) ... the combat order where it was asked and counted, the way
            B_LPI = B_LPI + B_LPO * B_OL                                 # where it was read (WAYS)
            if B_WL is not None:
                B_LPI = B_LPI + B_LPWY * B_WL

        def order_lp(ho2, chunk):
            """(1.7) the combat order's log-probability of what he drew [T, n], counted where it was asked (zeros elsewhere); the kinds'
            log-probabilities [T, n, CMB_NK]"""
            lo, lk = head2_.order_logp(ho2["okl"], ho2["ops"], B_OK[:, chunk], B_OC[:, chunk])
            return lo * B_OL[:, chunk], lk

        # (2.1, inside the head on the owner's word, 2026-11-11) the instruction's choice at this rollout's kept readings: the head is
        # re-run over the sequence (head2_.seq, as for his target) and the kept readings are scored again from the re-run state, with
        # the same functions the rollout drew from. Its three terms (the lesson toward the appraisals' order, the game's pay on his own
        # readings, the entropy bonus) are added to the head's loss: their gradient goes into the scorer and through the state into
        # the head's memory and input layer, is clipped and held aside with the head's other gradients, and is stepped by the main
        # optimizer (the group "ins" and the head's own).
        INS_K = None
        INS_ACC = torch.zeros(20, dtype=torch.float64)                   # (the record's sums: see where they are added)

        def ins_piece(ho2, chunk, adv=None):
            """(2.1) this piece's kept readings -> (the batch of sim/head2.py ins_loss on the card, the re-run head's state at the
            readings [readings, seats, size] WITH its gradient, which kept seats) or None where the piece has none. adv: the head's
            advantage [T, N] (None: not wanted: the proximal pass)"""
            K_ = INS_K
            K_["pos"].fill_(-1)
            K_["pos"][chunk] = torch.arange(len(chunk), device=dev)
            ps_ = K_["pos"][K_["seats"]]
            kk_ = torch.nonzero(ps_ >= 0).squeeze(1)
            if not len(kk_):
                return None
            kh_ = kk_.cpu()
            g_ = lambda k_: INS_B[k_][K_["js"]][:, kh_].to(dev)          # noqa: E731  ([ticks, kept seats, ..] -> [readings, this piece's, ..])
            s_ = ho2["s_held"][K_["fr"]][:, ps_[kk_]]
            ok_, wok_, A_ = g_("ok"), g_("wok"), g_("A").float()
            tm_ = g_("tm")
            B_ = dict(X=g_("X").float(), A=A_, ok=ok_, wok=wok_, xw=g_("xw").float(), c=g_("c"), w=g_("w"), lp=g_("lp"), own=g_("own"),
                      tq=head2_.ins_target(head2_.ins_dv(A_, INS_B["lw"]), ok_, INS_LIVE["temp"]), tm=tm_ & K_["warm"],
                      tw=head2_.ins_target(g_("dvw"), wok_, INS_LIVE["temp"]), twm=tm_ & K_["warm"] & wok_.any(-1), em=tm_)
            if "q" in INS_B:
                B_["q"], B_["tqq"] = g_("q"), torch.sigmoid(g_("dq") / INS_LIVE["temp"])
            if "cq" in INS_B:                                            # (1.9a, the copy lesson: every kept reading of a live seat, not a drill's nor a forced one)
                B_["cq"], B_["cw"], B_["tm_c"] = g_("cq"), g_("cw"), tm_
            if adv is not None:
                st_ = K_["seats"][kk_]
                B_["adv"] = adv[K_["fr"].to(adv.device)][:, st_.to(adv.device)].float().to(dev)
            if K_["px"] is not None:                                     # (decoupled) the learner's own log p before the update, its capped weights
                B_["ref"] = K_["px"][:, kk_]
                B_["isw"] = (B_["ref"] - B_["lp"]).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap)
            return B_, s_, kk_

        def keep_lp(ho2, hs, chunk):
            """(1.4c) the keep choice's log-probability of what he drew [T, n], counted where it decided (zeros elsewhere); its logit"""
            kz = head2_.keep_logit(pol.head2, ho2["s_held"], hs, B_KX[:, chunk])
            lk = torch.nn.functional.logsigmoid(torch.where(B_KD[:, chunk] > 0, kz, -kz)) * B_KL[:, chunk]
            if KQ:                                                       # (2.1) the quiet layer's where it decided (its own numbers as played)
                kq = head2_.keepq_logit(pol.head2, B_KQX[:, chunk])
                lk = lk + torch.nn.functional.logsigmoid(torch.where(B_KQD[:, chunk] > 0, kq, -kq)) * B_KQL[:, chunk]
            return lk, kz

        def keep_teach(ho2, hs, chunk):
            """(2.1, --keep-teach) the keep choice's lesson toward the stay value's sign at every keep reading of his seats with a target
            (whoever decided it): p(re-decide) = sigmoid(-stay / scale); the zone layer where he was in contact or arrived, the quiet
            layer in quiet. Its own layers only: the head's state, the hands' memory and the stay value detached. -> (the loss summed
            over the readings, readings, [zone n, zone p, zone target, quiet n, quiet p, quiet target] sums for the record)"""
            km = B_KM[:, chunk] * b_w[:, chunk]
            sc = float(STAY.scale) if STAY is not None else 1.0
            tgt = torch.sigmoid(-B_SV[:, chunk].float() / max(sc, 1e-6)).detach()
            zone = ((B_KX[:, chunk, 1] + B_KX[:, chunk, 3]) > 0).float()
            kz = head2_.keep_logit(pol.head2, ho2["s_held"].detach(), hs.detach(), B_KX[:, chunk])
            bz = torch.nn.functional.binary_cross_entropy_with_logits(kz.float(), tgt, reduction="none")
            loss = (bz * km * zone).sum()
            with torch.no_grad():
                acc = [(km * zone).sum(), (torch.sigmoid(kz) * km * zone).sum(), (tgt * km * zone).sum()]
            if KQ:
                kq = head2_.keepq_logit(pol.head2, B_KQX[:, chunk])     # (its numbers as played: the stay value of that reading among them)
                bq = torch.nn.functional.binary_cross_entropy_with_logits(kq.float(), tgt, reduction="none")
                loss = loss + (bq * km * (1.0 - zone)).sum()
                with torch.no_grad():
                    acc += [(km * (1.0 - zone)).sum(), (torch.sigmoid(kq) * km * (1.0 - zone)).sum(), (tgt * km * (1.0 - zone)).sum()]
            else:
                acc += [km.new_zeros(()), km.new_zeros(()), km.new_zeros(())]
            return loss, km.sum(), torch.stack([x_.double() for x_ in acc])

        def keep_parts(ho2, hs, chunk):
            """(1.7a, the record) its logit's parts [T, n]: from the head's state, from the hands' memory, from its own numbers
            (the bias aside): whose decision it is"""
            w_ = pol.head2.keep.weight[0].detach().float()
            S_ = int(H2L["size"])
            hw_ = hs.shape[-1]
            return (ho2["s_held"].detach().float() @ w_[:S_], hs.detach().float() @ w_[S_:S_ + hw_],
                    B_KX[:, chunk].float() @ w_[S_ + hw_:])
        B_BTOK, BTG_R = R.get("b_btok"), float(R.get("btg") or 0.0)      # (v0.4.1) the token as he saw it, the gate he played at
        RFG_R = float(R.get("rfg") or 0.0)                               # (v0.4.2a) the rule fade's gate he played at: learnt at it
        BFG_R = float(R.get("bfg") or 0.0)                               # (v0.6.1b) the brain's gate he played at: learnt at it (the people's
                                                                         # lesson too: it runs the same brain)

        def proof_worst(ltp_, R, ch_d_, wpm_):
            """(a readout) the pull's proof's worst frame: the step, a keep reading or not, the seat's marks on that frame and the one before (a
            reset, a new draw, a change mid-trip, the plan's refresh, a slow half's tick), the played and the learner's log-probabilities, the target,
            the largest pull (and outlook term) on it, at a sequence's edge (the first or last head segment); the 99.9th percentile; frames over
            0.003 and 0.01"""
            with torch.no_grad():
                e_ = (ltp_ - R["b_lpi"][:, ch_d_]).abs() * wpm_
                ev_ = e_[wpm_ > 0].float()
                fl_ = int(torch.argmax(e_.reshape(-1)))
                t_, j_ = fl_ // e_.shape[1], fl_ % e_.shape[1]
                i_ = int(ch_d_[j_])
                tp_ = max(t_ - 1, 0)

                def mk(b_):
                    if b_ is None:
                        return None
                    return [bool(b_[tp_, i_]) if t_ > 0 else None, bool(b_[t_, i_])]
                bp_ = R.get("b_pull")
                bo_ = R.get("b_out")
                q_ = (lambda x_: float(x_)) if len(ev_) else (lambda x_: None)
                return dict(t=int(t_), reading=bool(t_ % BK == 0), seat=i_, err=round(float(e_[t_, j_]), 6),
                            lp_played=round(float(R["b_lpi"][t_, i_]), 5), lp_learner=round(float(ltp_[t_, j_]), 5),
                            target=int(b_act[t_, i_, I_HEAD]), reset=[bool(b_done[tp_, i_] > 0) if t_ > 0 else None, bool(b_done[t_, i_] > 0)],
                            new_draw=mk(R.get("b_hfr")), change=mk(R.get("b_hchg")), plan_refresh=mk(R.get("b_prf")), slow_tick=mk(R.get("b_stk")),
                            pull_max=round(float(bp_[t_, i_].float().abs().max()), 5) if bp_ is not None else None,
                            out_max=round(float(bo_[t_, i_].float().abs().max()), 5) if bo_ is not None else None,
                            edge=bool(t_ < BK or t_ >= T - BK), p999=q_(outlook_._qt(ev_, 0.999)) if len(ev_) else None,
                            over_003=int((ev_ > 0.003).sum()), over_01=int((ev_ > 0.01).sum()), frames=int(len(ev_)))

        def played_at():
            """the gates and the mix this rollout was played at, into pol: learnt at them. Called again after --overlap's launch, whose
            pre_rollout writes the next rollout's into pol (review of 2026-11-03, B1: until then each update learnt at the next one's)"""
            if H2:
                with torch.no_grad():
                    pol.head2.gate.fill_(H2G_R)
                    pol.head2.mix.fill_(H2M_R)
                    if H2HS_ON:
                        pol.head2.add.fill_(H2A_R)
            if BTOK:
                pol.attn.bgate = BTG_R if B_BTOK is not None else 0.0
            if RF:
                pol.rfg = RFG_R
                pol.rfg2 = float(R.get("sfg") or 0.0)                    # (1.8) learnt at the gate he played at
                pol.rfg3 = CFG_R                                         # (2.4a) clean-slate group's gate
            if W24_ON:
                pol.w24_g = W24G_R                                       # (2.4a) weapon timing embedding gate
            pol.legs_yaw_g = LYG_R                                       # (2.4a) LEGS_YAW dial
            pol.legs_yaw_gate = LYGG_R                                   # (2.4e) LEGS_YAW_GATE dial
            pol.legs_look_fade = LLFG_R                                  # (2.4b) LEGS_LOOK_FADE dial
            pol.mid_bias_level = MBL_R                                   # (2.4i) MID_BIAS_LEVEL dial
            pol.unmap_fade = UF_R                                        # (2.4i) UNMAP_FADE dial
            pol.legs_pos_yaw = LPY_R                                     # (2.4i) LEGS_POS_YAW dial
            pol.legs_soft_floor = LSF_R                                  # (2.5a) LEGS_SOFT_FLOOR dial
            pol.turn_mid_g = TMG_R                                   # TURN_MID_G dial
            pol.legs_smooth_m = LSM_R                                # LEGS_SMOOTH_M dial
            if DEAD_ROWS_T is not None and DTF_R is not None:        # the dead tokens' gate
                with torch.no_grad():
                    pol.attn.gate[DEAD_ROWS_T] = -30.0 * float(DTF_R)
            if BF:
                pol.belief.fade_g = BFG_R
        played_at()
        if HEADL:
            HD_RS0, HD_PEND, HD0, hd_secs = R["HD_RS0"], R["HD_PEND"], R["HD0"], R["hd_secs"]
        if SLOW:
            SL_RS0, SL_PEND, SL_S0, sl_secs = R["SL_RS0"], R["SL_PEND"], R["SL_S0"], R["sl_secs"]
        for m_, f_, t_, p_ in R["trips"]:                                # (WAYS) his finished trips between two places, by map and pair
            l_ = WAY_STORE.setdefault(m_, {}).setdefault((f_, t_), [])
            l_.append(p_)
            del l_[:-WAY_KEEP]
        mins, LIVE_REC, close_p, seek_now = RM["mins"], RM["live_rec"], RM["close_p"], RM["seek_now"]
        LS_REC = RM.get("live_settings")                                # (live_settings.env) read before this rollout
        R_VA, R_SN, R_NS = RM["vs_anchor"], RM["has_snaps"], RM["n_snaps"]    # (the league of this rollout: --overlap changes it before the record)
        R_LG = (RM.get("opp_name"), RM.get("pfsp"), RM.get("lg_shares"))     # (1.4b, --pfsp) its league file, the dial, the draw's chances
        if obs_count < OBS_FREEZE:
            flat = np.concatenate(raw)
            bm, bv, bc = flat.mean(0), flat.var(0), len(flat)
            delta, tot = bm - obs_mean, obs_count + bc
            obs_mean = obs_mean + delta * bc / tot
            obs_var = (obs_var * obs_count + bv * bc + delta ** 2 * obs_count * bc / tot) / tot
            obs_count = tot
        elif keep_raw:                                                   # a sample of raw inputs for sim/renorm_policy.py
            dump.append(np.concatenate(raw).astype(np.float32))
            if update == a.obs_dump_to:
                np.save(a.obs_dump, np.concatenate(dump))
                print("wrote {} rows of raw inputs to {}".format(sum(len(d_) for d_ in dump), a.obs_dump), flush=True)
                dump = []
        if True and time.time() - t_start < a.minutes * 60 and not (a.max_updates > 0 and update - upd0_ >= a.max_updates):   # (--overlap) the next rollout plays while this update learns
            PEND = launch(update + 1)
            played_at()                                                  # (B1) launch copied the next rollout's gates and mix into ACT; pol learns at this one's
        t_learn = time.time()
        VW_ON = VW_[1] > 0 and VW_[0] <= update < VW_[0] + VW_[1]       # (v0.6.1, --value-warm) this update learns the value outputs only
        VL_ACC = [None, 0, None, 0]                                      # (--value-warm) the value loss summed over this update's pieces: first pass, last pass
        if VW_ON and VW_IDS is None:
            VW_IDS = {id(p_) for n_, p_ in pol.named_parameters() if n_.startswith(("v.", "v2."))}
            VW_PS = [p_ for n_, p_ in pol.named_parameters() if n_.startswith(("v.", "v2."))]
            print("value warm-up: {} tensors learn ({}), every other weight stands still".format(
                len(VW_PS), [n_ for n_, p_ in pol.named_parameters() if n_.startswith(("v.", "v2."))]), flush=True)
        T_ROLL = (R["t_done"] - t_roll)   # the rollout's seconds (--overlap: its thread's own)
        if True and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        def gae_():
            """the advantages and value targets from b_val (b_val2) -> (adv, ret, ret2, long_c, long_gap)"""
            ret2 = None
            adv = torch.zeros(T, N, device=dev)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                dl = b_rew[t] + gamma * b_val[t + 1] * nonterm - b_val[t]
                last = dl + gamma * lam * nonterm * last
                adv[t] = last
            ret = adv + b_val[:T]
            long_c, long_gap = 0.0, 0.0
            long_c = 1.0
            adv2 = torch.zeros(T, N, 2, device=dev)
            last2 = torch.zeros(N, 2, device=dev)
            g2 = torch.tensor([gamma, a.long_gamma], device=dev)
            for t in reversed(range(T)):
                nt2 = (1.0 - b_done[t])[:, None]
                dl2 = b_rl[t][:, None] + g2 * b_val2[t + 1] * nt2 - b_val2[t]
                last2 = dl2 + g2 * lam * nt2 * last2
                adv2[t] = last2
            ret2 = adv2 + b_val2[:T]
            long_gap = float((adv2[..., 1] - adv2[..., 0]).abs().mean() / (adv.abs().mean() + 1e-8))
            if a.long_cap > 0 and long_c * long_gap > a.long_cap:
                long_c = a.long_cap / long_gap
            if B_RCRF is not None or (MOVE25_ON and B_RCEF is not None):   # (2.3b/2.5a) the long values add nothing on a race/course frame
                adv = adv + long_c * (adv2[..., 1] - adv2[..., 0]) * (1.0 - B_RCEF)
            else:
                adv = adv + long_c * (adv2[..., 1] - adv2[..., 0])
            return adv, ret, ret2, long_c, long_gap
        ret2 = None
        frac = min(1.0, mins / a.lr_minutes)
        if BEL:                                                          # (v0.4.1, live.json's BELIEF_LR) the brain's group's share
            for g in opt.param_groups:
                if any(p_ is pol.belief.inp.weight for p_ in g["params"]):
                    g["lr_scale"] = BEL_LR_NOW[0]
        for g in opt.param_groups:                                       # (--legs-learn: the branch's group keeps its share, lr_scale)
            g["lr"] = a.lr * (1.0 - (1.0 - a.lr_end) * frac) * g.get("lr_scale", 1.0)
        lr_now = a.lr * (1.0 - (1.0 - a.lr_end) * frac)
        lr_now *= min(1.0, 0.1 + 0.9 * max(0.0, mins - (a.lr_warm_start)) / a.lr_warm)
        for g in opt.param_groups:
            g["lr"] = lr_now * g.get("lr_scale", 1.0)
        n_mb = a.minibatches
        DN_H = b_done.cpu()                          # (--learn-nosync) the done flags and the learner's frames on the
        WP_H = (b_w > 0).cpu()                       # host, once an update (gru_layout, the advantages' frames)
        kick = a.teach * max(0.0, 1.0 - (mins - fade0) / a.teach_minutes)
        kick_l = torch.zeros(())
        ik = a.intent_teach * max(0.0, 1.0 - (mins - fade0) / a.intent_teach_minutes)
        ik = max(a.intent_teach_floor, ik)
        if IT_LIVE[0] != 1.0:                                # (v0.4.3, live.json's INTENT_TEACH_W) the floor faded with it (1: as before)
            ik = ik * IT_LIVE[0]
        if True and ik > 0:                                  # (2.1d) the item rule's lesson on his target is not wired with the pull (a rule's
            raise RuntimeError("--pull 1 with the item rule's lesson on (weight {:.4f}: live INTENT_TEACH_W {}): refused, not built "   # lesson;
                               "(the pull is not in what it reads)".format(ik, IT_LIVE[0]))                                             # rule 13)
        ik_l = torch.zeros(())
        wk = a.weapon_teach * max(0.0, 1.0 - (mins - fade0) / a.weapon_teach_minutes)
        wk_l = torch.zeros(())
        WR_LACC = [0.0, 0.0, 0.0]                                        # (1.7c) the copy loss this update: its frames, the loss's sum, agreements
        lt_w = a.legs_teach * (1.0)   # (--legs-teach)
        lt_acc = torch.zeros(4, 6, dtype=torch.float64, device=dev)      # ... per output: its frames, the sum of its loss, his likeliest choice is the label's,
        #                                                                  the chance he gives the label; its frames in withheld stretches, his likeliest right there
        lt_fr = torch.zeros(3, dtype=torch.float64, device=dev)          # ... the learner's frames, of them with a label, of those in withheld stretches
        hd_w = a.hand_teach * (1.0)   # (--hand-teach)
        rj_w, rj_fade = rj_teach_w(mins)                                 # (--rj-teach)
        rjc_w = rj_copy_w(mins)                                          # (--rj-copy)
        rjc_acc = torch.zeros(RJC_H + 1, 4, dtype=torch.float64, device=dev)    # ... per output: the frames it counts on, the sum of his chance of the
        #                                                                  label, he chose it, the loss; the last row: labelled frames, of them with every
        #                                                                  key output read, all those agreeing, the lesson's loss
        rj_acc = torch.zeros(12, dtype=torch.float64, device=dev)        # ... the learner's labelled frames; [jump, fire]: read, the sum of his chance of
        #                                                                  the label, he chose it, the loss; the loss of both, its frames
        hd_acc = torch.zeros(7, dtype=torch.float64, device=dev)         # ... the learner's frames, of them with a label, of those read by his hand; over the
        #                                                                  last: the sums of the loss, of the target's own entropy, of his chance of a choice
        #                                                                  other than "keep", of the target's
        demo_w = a.demo_coef * (1.0)
        demo_l, demo_acc = torch.zeros(()), [0.0, 0.0, 0.0]
        def slow_z(chunk, e_, hs_a):
            """(--slow-mem) what the outputs read over the rollout: the slow state re-run from the ring (the gradient reaches its
            ticks, minutes back), then the rollout's own ticks from these players' encoder and fast memory"""
            t_ = time.time()
            if torch.is_grad_enabled():
                s0_ = RING.state(pol.slow, chunk.cpu()) * (1.0 - SL_RS0[chunk])[:, None]
            else:                                                        # (the pass before the update's steps, --kl-heads: the weights
                s0_ = SL_S0[chunk]                                       # the rollout was played with, the state it started from)
            z_ = slowmem_.seq_z(pol.slow, SLOW, e_, hs_a, 1.0 - b_done[:, chunk], s0_)
            sl_secs[1] += time.time() - t_
            return z_

        HO_ = [None, [], False]                                          # (--head) the last seq_pass's head outputs; the read's numbers (first pass)
        HO2_ = [None]                                                    # (--head2) the last seq_pass's strategy head outputs
        H2ADD = bool(H2 and a.head2_add)                                 # (1.3b) the head's own scores added to the hands'

        def sole_(lg_):
            """(--head2-sole) his logits with the target's cut off from what the hands learn"""
            return lg_
            n_ = int(H2L["n_target"])
            return torch.cat([lg_[..., :HD_I0], lg_[..., HD_I0:HD_I0 + n_].detach(), lg_[..., HD_I0 + n_:]], -1)

        def h2pi_(hs_):
            """his logits from his memory, the strategy head's bias added as a number (the hands' loss never moves the head)"""
            lg_ = sole_(pol.pi(hs_))
            if H2:
                HO2_[0]["hands_int"] = lg_[..., HD_I0:HD_I0 + int(H2L["n_target"])].detach()
                if H2ADD:                                        # (1.3b) one set of target logits: the rows and the head's part keep their gradient
                    HO2_[0]["hands_g"] = lg_[..., HD_I0:HD_I0 + int(H2L["n_target"])]
                lg_ = head2_.mix_in(lg_, (None, HO2_[0]["bias"].detach(), HO2_[0]["k"], HO2_[0]["raw"] if H2ADD else HO2_[0]["raw"].detach(),
                                          HO2_[0]["a"]), HD_I0)    # (b1.4a: and the mix; 1.3b: and the add)
                if WPN and HO2_[0].get("w") is not None:         # (1.5a, D) its weapon scores on the weapon key's, with their gradient
                    HO2_[0]["hands_w"] = lg_[..., HAND_O:HAND_O + HAND_D]
                    lg_ = wkey_add(lg_, HO2_[0]["w"])
                if FIRE and HO2_[0].get("f") is not None:        # (1.7) its fire scores on the fire key's (the head's state a number)
                    HO2_[0]["hands_f"] = lg_[..., FIRE_O:FIRE_O + 2].detach()
                    lg_ = fkey_add(lg_, HO2_[0]["f"])
                if CMB and HO2_[0].get("tadd") is not None:      # (1.7) the pointer's scores on the targets' (with H2ADD: one set of
                    nt_ = int(H2L["n_target"])                    # target logits, as the head's own; its credit as the target's) and on the
                    ta_ = HO2_[0]["tadd"] if H2ADD else HO2_[0]["tadd"].detach()   # way's (a number here: the head's term learns it)
                    lg_ = torch.cat([lg_[..., :HD_I0], lg_[..., HD_I0:HD_I0 + nt_] + ta_, lg_[..., HD_I0 + nt_:]], -1)
                    HO2_[0]["hands_way"] = lg_[..., HD_W0:HD_W0 + 3].detach()
                    lg_ = torch.cat([lg_[..., :HD_W0], lg_[..., HD_W0:HD_W0 + 3] + HO2_[0]["yadd"].detach(), lg_[..., HD_W0 + 3:]], -1)
                if HO2_[0].get("fw") is not None:                # (2.2b) FGT_W x the fight network's weapon scores and a practice trip's dealt
                    lg_ = wkey_add(lg_, HO2_[0]["fw"])           # weapon, as played: a number every pass adds again
                if HO2_[0].get("pull") is not None:              # (2.1d, --pull) the pull as it was played, a number, on the target's logits
                    lg_ = head2_.add_bias(lg_, HO2_[0]["pull"], HD_I0)    # (after every other part, as in the rollout): every pass reads it
                if HO2_[0].get("out") is not None:               # (2.1f, --outlook) the outlook's term as played, a number, after the pull (as
                    lg_ = head2_.add_bias(lg_, HO2_[0]["out"], HD_I0)     # in the rollout)
                if HO2_[0].get("lev") is not None:               # (2.2c, --lever) the lever on "the enemy" as played, a number, after the pull
                    lg_ = head2_.add_bias(lg_, HO2_[0]["lev"], HD_I0)     # (as in the rollout): every pass reads it
            return lg_
        HOLD_ON = bool(False and B_REF is not None)                       # (3.1a) the hold: the reference's scores of this rollout are here
        HOLD_SL_R = []   # (the outputs stored: the movement ones, the others if HOLD_W2 > 0)
        HOLD_O2 = bool(False and len(HOLD_SL_R) > len(HELD1))          # (the others' KL measured in this rollout)
        HOLD_NH = 0
        HOLD_ACC = None   # KL summed (way, no way), frames (way, no way)
        HOLD_MAX = [0.0, 0.0, None]                                      # the largest per-frame KL, movement outputs and the others; when measured
        HOLD_LOSS = [0.0, 0.0, 0]                                        # the hold's two terms summed over the pieces of the first pass, pieces
        HOLD_AFTER = None                                                # (MELD_KL_AFTER=1, the trial) the KL after the update's steps, same rollout

        def hold_kl(hs_, chunk):
            """(3.1a) KL(reference || learner) of his hands' own scores per held output [T, n, outputs]: the learner's from his memory hs_ and
            the movement network's add of the last seq_pass (UG_[0], at the LEGS_G played), the reference's as stored in the rollout"""
            lsm_ = hold_lsm(hands_logits(pol, hs_, (lambda _: UG_[0]) if UG_[0] is not None else None), HOLD_SL_R)
            rf_ = hsel(B_REF, 1, chunk).float()
            out_, j_ = [], 0
            for _, o0_, o1_ in HOLD_SL_R:
                w_ = o1_ - o0_
                r_ = torch.log_softmax(rf_[..., j_:j_ + w_], -1)        # (stored in half precision: renormalised per output)
                out_.append((r_.exp() * (r_ - lsm_[..., j_:j_ + w_])).sum(-1))
                j_ += w_
            return torch.stack(out_, -1)

        def hold_read(kl_, chunk):
            """(3.1a, the record) the KL on his learner frames, apart where the movement network has a way and where it has not"""
            with torch.no_grad():
                m_ = (b_w[:, chunk] > 0).double()
                wy_ = LU_.t_way(legs_x_of(chunk)).double()
                k_ = kl_.double()
                HOLD_ACC[0] += (k_ * (m_ * wy_)[..., None]).sum((0, 1)).cpu()
                HOLD_ACC[1] += (k_ * (m_ * (1.0 - wy_))[..., None]).sum((0, 1)).cpu()
                HOLD_ACC[2] += float((m_ * wy_).sum())
                HOLD_ACC[3] += float((m_ * (1.0 - wy_)).sum())
                n1_ = len(HELD1)
                if bool((m_ > 0).any()):
                    HOLD_MAX[0] = max(HOLD_MAX[0], float((k_[..., :n1_].sum(-1) * m_).max()))
                    HOLD_MAX[1] = max(HOLD_MAX[1], float((k_[..., n1_:].sum(-1) * m_).max()))
        UG_ = [None, None, None]                                         # (--legs-feat, --legs-guide) the last seq_pass's guide addition, the
        #                                                                  branch's logits and its "has a way" (for pi_t and the counters)

        XS_ = [None]                                                     # (--belief) the last seq_pass's inputs [T, players, inputs]

        def b_btok_of(chunk):
            """(v0.4.1) the token of these players [T, players, F] on the card, from the rollout's buffer"""
            return hsel(B_BTOK, 0, chunk).transpose(0, 1).contiguous()

        def race_norm_(ad_, wgt_, rc_):
            """(2.3b, RACE_B) the advantages of a piece scaled apart over the race's frames (rc_ 1) and the others: within each, minus its
            mean (weighted by wgt_, as the plain scaling) and over its spread (unbiased, over its learner frames wgt_ > 0; 1 under two frames)"""
            out_ = ad_.clone()
            for m_ in (rc_, 1.0 - rc_):
                lw_ = (wgt_ > 0).float() * m_
                n_ = lw_.sum()
                if float(n_) < 1.0:
                    continue
                mu_ = (ad_ * wgt_ * m_).sum() / (wgt_ * m_).sum().clamp(min=1.0)
                ml_ = (ad_ * lw_).sum() / n_
                sd_ = (((ad_ - ml_) ** 2) * lw_).sum() / (n_ - 1.0).clamp(min=1.0)
                sd_ = sd_.sqrt() if float(n_) >= 2.0 else torch.ones((), device=ad_.device)
                out_ = torch.where(m_ > 0, (ad_ - mu_) / (sd_ + 1e-8), out_)
            return out_

        VPP_ = [None]                                                    # (2.3c, --value-parts) the last vsel_'s parts

        def nrg_(s_held_, chunk_):
            """(2.3c, --near23) the rows' logits of these players a frame [T, players, SLOTS], WITH the scorer's gradient: the scorer on the
            item picker's state at each keep reading (s_held every BK frames) and the rows as played (their numbers, valid, the seats that played
            them, the share of the rollout)"""
            ci_ = chunk_.cpu()
            Xc_ = B_NRX[:, ci_].to(dev).float()
            sc_ = near23_.scores(pol.near, s_held_[::BK], Xc_)
            return near23_.row_logits(sc_, B_NRV[:, ci_].to(dev), B_NRP[:, ci_].to(dev), float(NR_SHL), base=float(NR_L.get("base", 0.0)))[SGI_], sc_, B_NRV[:, ci_].to(dev) & B_NRP[:, ci_].to(dev)[..., None]

        def vsel_(hs_, chunk_):
            """the hands' value over these players' frames: v's; (2.3b/2.5a) on a race/course frame vr's (v/vpi/vpw get no gradient there, vr none elsewhere)"""
            v_ = pol.v(hs_).squeeze(-1)
            VPP_[0] = None
            vs_ = v_
            if (B_RCRF is not None or (MOVE25_ON and B_RCE is not None)) and bool(B_RCE[:, chunk_].any()):
                vr_ = pol.vr(hs_).squeeze(-1)
                vs_ = torch.where(B_RCE[:, chunk_], vr_, vs_)
                if B_RCRF is not None:
                    with torch.no_grad():                        # (the proof, every pass: on a game's frame the value is v's, to the bit)
                        VSEL_CHK[0] = max(VSEL_CHK[0], float((vs_ - (v_)).abs().masked_fill(B_RCE[:, chunk_], 0.0).max()))
                        VSEL_CHK[1] += int((~B_RCE[:, chunk_]).sum())
            return vs_

        B_RDR_S = None
        B_HO_S = None
        B_KL_S = None
        B_OL_S = None
        _amp_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(False and dev.type == "cuda"))   # noqa: E731
        _enc_fn = COMPILED.get("enc", pol.enc)
        _attn_fn = COMPILED.get("attn", pol.attn)

        def seq_pass(chunk, hh, xs_over=None):
            """his outputs over the rollout's whole sequences for these players: the encoder, the attention part and the output
            layers in one go each, only his memory frame by frame -> (logits, value, memories, the two long values or None).
            (2.1d) xs_over: these players' inputs [T, players, inputs] in place of the stored ones (the pull's proof: at full precision)"""
            xs_ = hsel(b_obs, 0, chunk).float().transpose(0, 1).contiguous()
            if xs_over is not None:
                xs_ = xs_over.float()
            if BEL or False or CGAZ_SEED_V[0] > 0.0:
                XS_[0] = xs_                                             # (--belief / 2.5b CGaz) the same inputs, unfaded on dev
            with _amp_ctx():
                xs_ = pol.hx(xs_)                                        # (--rule-fade) the hands' inputs
                e_ = _enc_fn(xs_)
                if pol.attn is not None:
                    if ATT_MEM:                                          # (--attn-mem-query) the query reads h_{t-1} as he played it
                        btm_ = b_btok_of(chunk).reshape(-1, B_BTOK.shape[-1]).float() if (B_BTOK is not None and BTG_R > 0) else None
                        e_ = e_ + _attn_fn(xs_.reshape(-1, OBS_DIM), hm=hsel(b_hq, 1, chunk).float().reshape(-1, H), bt=btm_, bg=BTG_R).view(T, len(chunk), -1)
                    else:
                        btc_ = None
                        if B_BTOK is not None and BTG_R > 0:             # (v0.4.1) the token's numbers as he saw them (none: shut, not there)
                            btc_ = (b_btok_of(chunk)).reshape(-1, B_BTOK.shape[-1]).float()
                        e_ = e_ + _attn_fn(xs_.reshape(-1, OBS_DIM), bt=btc_, bg=BTG_R).view(T, len(chunk), -1)
                dadd_ = gadd_ = None
                if UNI_ON:                                               # (--legs-feat, --legs-guide) the branch on this piece's inputs
                    xlc_ = legs_x_of(chunk)
                    dadd_, gadd_ = pol.uni_parts(xlc_)
                    if UNI_GUIDE:
                        UG_[1], UG_[2] = LU_.t_branch(pol.legs, pol.legs_x(xlc_))[1], LU_.t_way(xlc_)
                eg_ = e_ if dadd_ is None else e_ + dadd_                # (only his fast GRU reads the legs' features)
                if W24_ON and not W24_MOTOR and B_W24 is not None and float(getattr(pol, "w24_g", 0.0)) > 0.0:   # (2.4a, --w24)
                    eg_ = eg_ + float(pol.w24_g) * pol.w24_emb(B_W24[:, chunk].to(eg_.dtype))

                def gd_(lg_, z_):                                # (the parts that read his memory, the fade; UG_[0] for pi_t)
                    UG_[0] = gadd_(z_) if gadd_ is not None else None
                    return pol.out_(lg_, z_, (lambda _: UG_[0]) if UG_[0] is not None else None)
                if HEADL:                                                # (--head) the fast GRU in segments of the head's ticks, the head between
                    t_ = time.time()
                    st0_ = {k_: v_[chunk] for k_, v_ in HD0.items()}     # (no ring; or the pass before the update's steps: the state played from)
                    if RINGH is not None and torch.is_grad_enabled():    # the slow state re-run from the ring (the gradient reaches its ticks)
                        k_ = (1.0 - HD_RS0[chunk])[:, None]
                        s0_ = RINGH.state(pol.head, chunk.cpu()) * k_
                        st0_.update(s=s0_, plan=torch.tanh(pol.head.plan_out(s0_)) * k_)
                    ho_ = head_.seq(pol.head, HEADL, e_, 1.0 - b_done[:, chunk], st0_, pol.gru, hh, b_ev[:, chunk],
                                    stats=HO_[1] if HO_[2] else None, xg=dadd_)
                    hs_a = ho_["hs"]
                    lg_h = pol.pi(hs_a)
                    ho_["hand_int"] = lg_h[..., HD_I0:HD_I0 + HEADL["n_target"]].detach()
                    HO_[0] = ho_
                    hd_secs[1] += time.time() - t_
                    lg_ho_ = head_logits(lg_h, ho_["tadd"], ho_["wadd"])
                    if W24_MOTOR and B_W24 is not None and float(getattr(pol, "w24_g", 0.0)) > 0.0:
                        w_add_ = float(pol.w24_g) * pol.w24_mot(B_W24[:, chunk].to(lg_ho_.dtype))
                        lg_ho_ = torch.cat([lg_ho_[..., :HD_I0] + w_add_, lg_ho_[..., HD_I0:]], -1)
                    return gd_(lg_ho_, hs_a).float(), vsel_(hs_a, chunk).float(), hs_a.float(), (pol.v2(hs_a).float())
                if H2:                                                   # (--head2) its sequence from the stored ticks, its plan into his fast GRU
                    with torch.set_grad_enabled(not False):
                        ho2_ = head2_.seq(pol.head2, H2L, hsel(B_U2, 1, chunk).float(), 1.0 - b_done[:, chunk], H2_S0V0[0][chunk], H2_S0V0[1][chunk],
                                          plan_grad=H2_PG_[1])
                        if HO_[2]:
                            with torch.no_grad():
                                ho2_["gin_share"] = ho2_["gin"].float().norm(dim=-1).mean() / (eg_.float().norm(dim=-1).mean() + 1e-8)
                        _has_ho = (bool(B_HO[:, chunk].any())) if B_HOF is not None else False
                        if _has_ho:                                          # (2.2e, RDRILL; 2.3a, RACE) on a drill's or a race's frames the item picker's plan is a number:
                            rdm_ = B_HO[:, chunk][..., None]                 # the hands' gradient there never reaches the head
                            eg_ = eg_ + torch.where(rdm_, ho2_["gin"].detach(), ho2_["gin"])
                        else:
                            eg_ = eg_ + ho2_["gin"]
                        if CMB:                                              # (1.7) the order's numbers at each keep reading (frame j K: the state of its
                            ci_ = hchunk(chunk)                              # segment) from the stored candidates, held over the segment's frames
                            xo_ = hsel(B_X, 1, chunk, ci_).float()
                            co_ = hsel(B_C, 1, chunk, ci_).float()
                            okl_, ops_, ta_, ya_ = head2_.order_scores(pol.head2, ho2_["s_held"][::BK], xo_, co_)
                            sg_ = torch.arange(T, device=dev) // BK
                            al_ = ho2_["alive"][..., None]
                            ho2_["okl"], ho2_["ops"] = okl_[sg_], ops_[sg_]
                            ho2_["tadd"] = pol.head2.padd * ta_[sg_] * al_
                            ho2_["yadd"] = pol.head2.padd * ya_[sg_] * al_
                            ho2_["xo"], ho2_["ci"], ho2_["co"] = xo_, ci_, co_
                        ho2_["pull"] = B_PULL[:, chunk].float() if B_PULL is not None else None    # (2.1d) the pull of these players a frame, as played
                        ho2_["fw"] = B_FW[:, chunk].float() if B_FW is not None else None          # (2.2b) the weapon key's add, as played
                        ho2_["out"] = None       # (2.1f) the outlook's term of these players, as played
                        ho2_["lev"] = (fightnet_.lever_vec(B_LEV[:, chunk].float(), ACTION_DIMS[I_HEAD], torch) if B_LEV is not None else None)   # (2.2c) the lever, as played
                        HO2_[0] = ho2_
                _has_rdr = (bool(B_RDR[:, chunk].any())) if B_RDRF is not None else False
                if _has_rdr:                                             # (2.2e, RDRILL) the hands told "a drill" on its frames (as played)
                    eg_ = eg_ + pol.rdr_emb.to(eg_.dtype) * B_RDRF[:, chunk][..., None].to(eg_.dtype)
                hs_a = gru_seq(pol.gru, eg_, hh, b_done[:, chunk], lay=gru_layout(DN_H[:, hchunk(chunk)], dev))
                if SLOW:                                                 # (--slow-mem) every output (the guessing game's too) reads z
                    hs_a = slow_z(chunk, e_, hs_a)
                lg_in_ = h2pi_(hs_a)
                if W24_MOTOR and B_W24 is not None and float(getattr(pol, "w24_g", 0.0)) > 0.0:   # (2.4e, --w24-motor)
                    w_add_ = float(pol.w24_g) * pol.w24_mot(B_W24[:, chunk].to(lg_in_.dtype))
                    lg_in_ = torch.cat([lg_in_[..., :HD_I0] + w_add_, lg_in_[..., HD_I0:]], -1)
                lg_out_ = gd_(lg_in_, hs_a)
                v_out_ = vsel_(hs_a, chunk)
                v2_out_ = pol.v2(hs_a)
            return lg_out_.float(), v_out_.float(), hs_a.float(), (v2_out_.float() if v2_out_ is not None else None)

        kl_sum, cf_sum, kl_n = 0.0, 0.0, 0                             # the policy's step, measured in the last pass
        OVK_ = [0.0]                                                     # (decoupled) KL(played || now) in the last pass
        klh = torch.zeros(len(ACTION_DIMS), dtype=torch.float64, device=dev)
        old_h = None
        trk_w = (trk_lesson_w(mins) if TRK_ON else 0.0)                    # (--track) the readout's lesson of this update: its truth and mask
        trz_w = trz_lesson_w(mins) if (TRZ_ON and trk_w > 0) else 0.0     # (--track-z) the second part's, with it (TRACK_W 0 stops both)
        bh_w = 0.0   # (--brain-human) the people's lesson's weight, with it
        if trz_w > 0:
            TRZ_Y = b_aux[:T][..., TRZ_TC][torch.arange(BK - 1, T, BK)].contiguous()
            tz_acc = torch.zeros(len(trz_.PARTS) + 1, dtype=torch.float64, device=ADEV)
        ah_w = ah_lesson_w(mins) if (AH_ON and trk_w > 0) else 0.0      # (--ahead) its lesson, with the readout's (TRACK_W 0 stops it too)
        if ah_w > 0:
            AHC_ = tuple(AH_L["cols"])
            assert all(c_ in TRK_IX for c_ in AHC_), "--ahead: the simulator gives no {} (TRACK_RACE=1 for the race)".format(
                [c_ for c_ in AHC_ if c_ not in TRK_IX])
            AH_C = [TRK_IX[c_] for c_ in AHC_]
            ys_ = [ahead_.labels(b_aux[:, c0_:c0_ + 2048][..., AH_C].float(), b_done[:, c0_:c0_ + 2048].cpu(), AHC_, BK, AH_L["n_target"],
                                 race=bool(AH_L.get("race"))) for c0_ in range(0, N, 2048)]
            AH_Y = [torch.cat([y_[i_] for y_ in ys_], 1) for i_ in range(len(ys_[0]))]   # (off the card: a piece goes over with its minibatch)
            ys_ = None
            NPA_ = len(ahead_.PARTS)
            ah_acc = torch.zeros(2 * NPA_ + 4, dtype=torch.float64, device=ADEV)  # the parts' loss sums, their frames, the place's error at 1, 2, 4 s, frames
        ps_w = pass_lesson_w(mins) if (PASS_ON and trk_w > 0 and CMB and R.get("b_p") is not None) else 0.0
        if ps_w > 0:                                                     # (1.7) the brain's pass lesson: its truth at each keep reading, on the card
            PSC_ = [TRK_IX[c_] for c_ in passodds_.COLS]                 # a piece at a time, kept off it
            pys_, pms_ = [], []
            for c0_ in range(0, N, 2048):
                y_, m_ = passodds_.labels(b_aux[:, c0_:c0_ + 2048][..., PSC_].float().to(dev), b_done[:, c0_:c0_ + 2048].to(dev),
                                          passodds_.COLS, BK, R["b_p"][:, c0_:c0_ + 2048].float().to(dev))
                pys_.append(y_.to(torch.uint8).cpu())
                pms_.append((m_ * R["b_xm"][:, None, None, None].to(dev).float()).to(torch.uint8).cpu())
            PASS_Y, PASS_M = torch.cat(pys_, 1), torch.cat(pms_, 1)
            pys_ = pms_ = None
        BTOK_ISO = None
        if trk_w > 0:
            TRK_Y = b_aux[:T][..., TRK_TC]                               # [T, N, 13] float16, off the card (a piece goes over with its minibatch)
            TRK_M = b_aux[:T][..., TRK_IX["trk_on"]] > 0.5
            if BEL:                                                      # (--belief) the ticks' frames only: what the belief's readout is graded on
                TRK_TF = torch.arange(BK - 1, T, BK)
                TRK_TFD = TRK_TF.to(dev)
                TRK_Y, TRK_M = TRK_Y[TRK_TF].contiguous(), TRK_M[TRK_TF].contiguous()
                BEL_ISO = None
                BH_ISO = None                                            # (--brain-human) the same proof for the people's lesson
            tk_acc = torch.zeros(len(track_.PARTS) + 1, dtype=torch.float64, device=ADEV)    # first pass: the parts' loss sums, weights
        aux_w = 0.0
        aux_w = AUX_W * (1.0)
        t_aux = time.time()
        dn_ = b_done.cpu()
        ys_, ms_, cs_ = [], [], []
        for c0_ in range(0, N, 4096):                                # (a few thousand players at a time: whole tensors, no loop over players)
            y_, m_, c_ = aux_labels(b_aux[:, c0_:c0_ + 4096].float(), dn_[:, c0_:c0_ + 4096], AUX_IX, AUX_FR)
            ys_.append(y_.half())
            ms_.append(m_)
            cs_.append(c_.to(torch.uint8))
        AUX_Y, AUX_M, AUX_C = torch.cat(ys_, 1), torch.cat(ms_, 1), torch.cat(cs_, 1)      # (off the card: a piece goes over with its minibatch)
        ys_ = ms_ = cs_ = None
        aux_secs = time.time() - t_aux
        ax_s, ax_n, ax_w = torch.zeros(len(AUX_MI), dtype=torch.float64, device=ADEV), torch.zeros(6, dtype=torch.float64, device=ADEV), 0.0
        if AUX_Q:                                                    # (2026-10-12) the labels of the questions beside the four, the same way
            t_aux = time.time()
            ks_, ms_ = [], []
            for c0_ in range(0, N, 4096):
                k_, m_ = aux_guess(b_aux[:, c0_:c0_ + 4096].float(), dn_[:, c0_:c0_ + 4096], AUX_IX, AUX_FW)
                ks_.append(k_.to(torch.uint8))
                ms_.append(m_)
            AUX_K, AUX_KM = torch.cat(ks_, 1), torch.cat(ms_, 1)     # (off the card, as the four's)
            ks_ = ms_ = None
            if "near" in AUX_Q:                                      # (near) the landmark nearest the enemy, now and later
                ks_, ms_ = [], []
                for c0_ in range(0, N, 4096):
                    k_, m_ = aux_near(b_aux[:, c0_:c0_ + 4096].float(), dn_[:, c0_:c0_ + 4096], AUX_IX, AUX_NW)
                    ks_.append(k_.to(torch.uint8))
                    ms_.append(m_)
                AUX_N, AUX_NM = torch.cat(ks_, 1), torch.cat(ms_, 1)
                ks_ = ms_ = None
                nx_s, nx_n = torch.zeros(6, dtype=torch.float64, device=ADEV), torch.zeros(4, dtype=torch.float64, device=ADEV)      # sums: 2 losses, 4 x called right; weights
                nx_h = [torch.zeros(AUX_NN["target"], dtype=torch.float64, device=ADEV) for _ in range(4)]             # how often each landmark is the true one
            guess_secs = time.time() - t_aux
            gx_s, gx_n = torch.zeros(11, dtype=torch.float64, device=ADEV), torch.zeros(6, dtype=torch.float64, device=ADEV)      # sums: 5 losses, 5 x called right, the target
            gx_h = [torch.zeros(n_, dtype=torch.float64, device=ADEV) for n_ in AUX_KN]                              # unseen; weights; how often each answer is true
        AX2_ = aux2_labels(b_aux, b_done.cpu(), b_bel, AUX_IX, AUX_FR, AUX_FW if AUX_Q else 0,   # his life's first seconds, the enemy unseen
                           AUX_NW if "near" in AUX_Q else 0, bool(AUX_Q), "near" in AUX_Q, AUX_FRESH, True, AUX_TW, AUX_TAILD, AUX_LIFE)
        AUX_Y, AUX_M, AUX_C = AX2_["Y"], AX2_["M"], AX2_["C"]
        if AUX_Q:
            AUX_K, AUX_KM = AX2_["K"], AX2_["KM"]
        if "near" in AUX_Q:
            AUX_N, AUX_NM = AX2_["N"], AX2_["NM"]
        AUX_TWN = AX2_["tw"]                                         # the rows in front: the rollout before's last frames
        AUX_TH, AUX_TWG = (AUX_TAILD["h"], AUX_TAILD["w"]) if AUX_TWN else (None, None)
        AUX_LIFE, AX2_ST, AUX_TAILD = AX2_["life"], AX2_["stats"], AX2_["tail"]
        if AUX_TAILD is not None:
            AUX_TAILD.update(h=b_ht, w=(b_w[T - AUX_TW:] * (1.0 - B_HOF[T - AUX_TW:]) if B_HOF is not None else b_w[T - AUX_TW:]).cpu())   # (2.2e: never a drill's frame; 2.3a: nor a race's)
        AX2_ = None
        mb_s = torch.zeros(4, 4, dtype=torch.float64, device=ADEV)                # frames, his memory's error, the belief's (nothing believed: the zero
        AUX_BL = b_bel[:T]                                           # answer's), frames his memory was nearer
        ll_acc = torch.zeros(8, dtype=torch.float64, device=ADEV)                     # (--legs-learn) the learner's frames, of them the branch's (turn), its
        #                                                                  KL in the last pass (sum, pieces), the first piece's largest |log p - log p
        #                                                                  at play| before any step, its entropy (sum), the gradient's size (sum, count)
        ll_first = [True]
        ug_acc = torch.zeros(len(L_TAKES), 3, dtype=torch.float64, device=ADEV)      # (--legs-guide) by guided output, the first pass: the frames his own
        #                                                                  output counted with the branch having a way, of them his choice the
        #                                                                  branch's likeliest, the chance a draw of the branch's equals his
        ug_first = [None]                                                # (--legs-feat, --legs-guide) the first piece's largest |log p - log p
        #                                                                  at play| before any step (the rollout's step and the pass agree)
        wy_acc = torch.zeros(8, dtype=torch.float64, device=dev)         # (WAYS) the learner's readings of his way: how many, the sum of the
        #                                                                  entropy, of the chance given to each way, the readings on each way
        hd_acc = torch.zeros(16, dtype=torch.float64)                   # (--head) the first pass's sums: tick weights, the plan's size, the values'
        #                                                                  loss (sum, pieces), the win head's (loss sum, labelled, game ends, the
        #                                                                  chance of the true band there, called right), the target's part of the
        #                                                                  intention's logits (head, hands, readings), its gradient (sum, count), its
        #                                                                  confidence at the game ends

        def pi_t(z_):
            """what the teachers' losses read: his logits from z_, the head's part added as it is but taught by them never (--head)"""
            lg_ = sole_(pol.pi(z_))
            if H2 and not H2ADD:                                         # (--head2) its bias as it is, taught by them never (1.3b, the add: the
                lg_ = head2_.mix_in(lg_, (None, HO2_[0]["bias"].detach(), HO2_[0]["k"], HO2_[0]["raw"].detach(), HO2_[0]["a"]), HD_I0)    # (b1.4a: and the mix)
            #                                                              teachers judge the hands' part alone: the head's correction on top of it
            #                                                              does not make the rule push harder, an arms race of two sizes)
            lg_ = lg_ if not HEADL else head_logits(lg_, HO_[0]["tadd"].detach(), HO_[0]["wadd"].detach())
            return lg_ if UG_[0] is None else lg_ + UG_[0].detach()     # (--legs-guide: its part as it is, taught by them never)

        def aux_o(name, hx_):
            """(--aux) his answer to a question from hx_; with the head its own answer added (none on the tail's rows in front)"""
            o_ = getattr(pol.aux, name)(hx_)
            if HEADL and name in HO_[0]["aux"]:
                ad_ = HO_[0]["aux"][name]
                if ad_.shape[0] < o_.shape[0]:
                    ad_ = torch.cat([ad_.new_zeros((o_.shape[0] - ad_.shape[0],) + tuple(ad_.shape[1:])), ad_])
                o_ = o_ + ad_
            return o_

        SK_ = None
        OV_ = None                                                       # (--overlap) the staleness: the network that played (ACT, one update
        LP_PX = ISW = IS_ = None                                         # (decoupled) the learner's log p before the update, the capped weights
        LPI_PX = ISW2 = None                                             # (--head2) ... of his target alone: the head's own term clips around it
        INS_PX = [None]                                                  # (2.1) ... of his kept instruction choices [readings, kept seats]
        LPW_PX = ISWW = None                                             # (1.5a, B) ... of his weapon key alone: the head's weapon term clips around it
        LPF_PX = ISWF = None                                             # (1.7, S6) ... of his fire key alone
        LPV_PX = ISWV = None                                             # (2.4b) ... of via24 bend choices
        with torch.no_grad():                                        # this update on the whole batch: its log p of what he did (as the
            LP_PX = torch.zeros(T, N, device=dev)                    # learning passes count it), its values; per head for kl_heads
            LPI_PX = torch.zeros(T, N, device=dev) if H2 else None
            LPW_PX = torch.zeros(T, N, device=dev) if (WCR or False) else None
            LPF_PX = torch.zeros(T, N, device=dev) if FCR else None
            LPV_PX = None
            _lev_px_ev = bool(a.lever_fix24 and True and FGR is not None and FGR.get("ev") and len(FGR["ev"].get("t", ())) > 0)
            IT_PX_FULL = None
            V_PX = torch.zeros(T, N, device=dev)
            V2_PX = torch.zeros(T, N, 2, device=dev)
            ACT_SEATS = None
            ACT_SEATS_H = None
            _use_act = ACT_SEATS is not None and len(ACT_SEATS) > 0
            VPI_PX = None    # (2.3c, --value-parts) the parts' values of the learner before the update
            VPW_PX = None
            VWM_PX = None
            if a.kl_heads and (update % a.kl_heads == 0 or update <= 20):
                old_h = torch.zeros(T, N, len(ACTION_DIMS), device=dev)
            t_px = time.time()
            _px_d = torch.arange(N, device=dev)
            _px_h = torch.arange(N)
            for chunk, ch_h in zip(_px_d.chunk(max(1, n_mb // max(1, a.overlap_prox_merge))),
                                   _px_h.chunk(max(1, n_mb // max(1, a.overlap_prox_merge)))):
                CHK_[:] = [ch_h, chunk]                              # (--learn-nosync: the piece's players on the host)
                lg_, v_, hs_, v2_ = seq_pass(chunk, h0[chunk])
                if IT_PX_FULL is not None:
                    _it_px_c = lg_[..., HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]].float()
                    if B_LEV is not None:
                        _it_px_c = _it_px_c - fightnet_.lever_vec(B_LEV[:, chunk].float(), ACTION_DIMS[I_HEAD], torch)
                    IT_PX_FULL[:, chunk] = _it_px_c.half()
                if ORDER:
                    lg_ = ord_lg(pol, lg_, b_act[:, chunk])
                hm_ = head_masks(b_dec[:, chunk], b_live[:, chunk], b_ll[:, chunk], b_lo[:, chunk], b_act[:, chunk], b_so[:, chunk],
                                 lt=B_LT[:, chunk] if (CMB or B_JL is not None) else None, wl=B_WL[:, chunk] if B_WL is not None else None,
                                 wd=B_WD[:, chunk] if B_WD is not None else None, rd=rd_of(chunk))   # (1.7c: the same mask as the learner's, or the ratio lies)
                lp_ = 0
                for j, dd in enumerate(dists(lg_)):
                    l_ = dd.log_prob(b_act[:, chunk, j])
                    if old_h is not None:
                        old_h[:, chunk, j] = l_
                    if LPI_PX is not None and j == I_HEAD:
                        LPI_PX[:, chunk] = l_ if B_JL is None else torch.where(B_JL[:, chunk] > 0, jlp_(lg_[..., HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]], chunk), l_)   # (2.2b: the list's)
                    if LPW_PX is not None and j == HAND_HEAD:
                        LPW_PX[:, chunk] = l_
                    if LPF_PX is not None and j == 5:
                        LPF_PX[:, chunk] = l_
                    lp_ = lp_ + l_ * (1.0 if hm_[j] is None else hm_[j])
                if KEEP:                                             # (1.4c) the keep choice where it decided: in his whole log p, and
                    lk_px_, _ = keep_lp(HO2_[0], hs_, chunk)         # beside his target's in the head's own (as B_LPI)
                    lp_ = lp_ + lk_px_
                    LPI_PX[:, chunk] = LPI_PX[:, chunk] * B_LT[:, chunk] + lk_px_
                if CMB:                                              # (1.7) the combat order where it was asked, so; the way where read
                    lo_px_, _ = order_lp(HO2_[0], chunk)
                    lp_ = lp_ + lo_px_
                    LPI_PX[:, chunk] = LPI_PX[:, chunk] + lo_px_
                    if B_WL is not None:
                        lyw_px_ = torch.log_softmax(HO2_[0]["hands_way"] + HO2_[0]["yadd"], -1).gather(-1, b_act[:, chunk][..., W_HEAD:W_HEAD + 1].to(dev)).squeeze(-1)
                        LPI_PX[:, chunk] = LPI_PX[:, chunk] + lyw_px_ * B_WL[:, chunk]
                lgl_ = pol.legs_comb(legs_fwd(pol, legs_x_of(chunk)), hs_)
                lp_ = lp_ + legs_lp(lgl_, b_lr[:, chunk], b_dec[:, chunk], b_lo[:, chunk])[0]
                LP_PX[:, chunk] = lp_.float()
                V_PX[:, chunk] = v_.float()
                if LPV_PX is not None:
                    ch_vp_ = hchunk(chunk)
                    ctx_vp_ = torch.cat([HO2_[0]["s_held"][::BK].detach(), hs_[::BK, :, :H].detach()], -1)
                    sc_vp_ = via24_.scores(pol.via, ctx_vp_, B_VIAX[:, ch_vp_].to(dev))
                    lg_vp_ = via24_.via_logits(sc_vp_, B_VIAV[:, ch_vp_].to(dev), B_VIAP[:, ch_vp_].to(dev), VIA_G_R, base=float(VIA_L.get("base", -1.0)))
                    LPV_PX[:, chunk] = torch.log_softmax(lg_vp_.float(), -1).gather(-1, B_VIAC[:, ch_vp_].to(dev)[..., None]).squeeze(-1)
                V2_PX[:, chunk] = v2_.float()
            lg_ = v_ = hs_ = v2_ = lp_ = None
            w_ = b_w
            d_ = b_logp - LP_PX                                      # log p(played) - log p(learner before the update)
            r_ = (-d_).clamp(max=30.0).exp()                         # pi_prox / pi_played
            ISW = r_.clamp(max=a.overlap_is_cap)
            if LPI_PX is not None:                                   # (--head2) the same weight for his target alone
                ISW2 = (LPI_PX - B_LPI).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap)
            if LPW_PX is not None:                                   # (1.5a, B) ... and for his weapon key alone
                ISWW = (LPW_PX - B_LPW).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap)
            if LPF_PX is not None:                                   # (1.7, S6) ... and for his fire key alone
                ISWF = (LPF_PX - B_LPF).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap)
            if LPV_PX is not None:                                   # (2.4b) ... and for via24 bend choices
                ISWV = (LPV_PX - B_VIALP).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap)
            if IT_PX_FULL is not None:
                tE_ = FGR["ev"]["t"].long().to(dev)
                gE_ = FGR["mine"].long().to(dev)[FGR["ev"]["seat"].long().to(dev)]
                FGR["it_px"] = IT_PX_FULL[tE_, gE_].cpu()
                IT_PX_FULL = None
            OV_ = torch.stack([w_.sum(), (d_ * w_).sum(), (((r_ - 1.0).abs() > clip).float() * w_).sum(), ((r_ - 1.0).abs() * w_).sum(),
                               ((V_PX - b_val[:T]).abs() * w_).sum(), (r_.clamp(max=1e3) * w_).sum()]).double().cpu()
            IS_ = [float((ISW * w_).sum() / w_.sum().clamp(min=1.0)), float((r_ * (w_ > 0)).max()),
                   float(((r_ > a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0)),
                   float(((r_ < 1.0 / a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0))]
            d_ = r_ = None
            b_val[:T] = V_PX                                     # frame's bootstrap, b_val[T], stays the played network's)
            b_val2[:T] = V2_PX
            V_PX = V2_PX = VWM_PX = None
            IS_.append(time.time() - t_px)
        adv, ret, ret2, long_c, long_gap = gae_()
        RET_PC = RET_PI = RET_PW = RET_HW = RET_HC = None                # (2.3c, --value-parts) each part's return: GAE of its own pay from its own value
        VP_EV = None                                                     # (the same gamma and lambda: their advantages sum to the advantage above)
        if (False or MOVE25_ON) and B_RCE is not None:                    # (2.3b/2.5a) the hands' value error before the update: 1 - var(ret - value) / var(ret)
            with torch.no_grad():                                        # on his learner frames, in games and in races apart
                VEV = {}
                for nm_v, m_v in (("games", (b_w > 0) & ~B_RCE), ("races", (b_w > 0) & B_RCE)):
                    if int(m_v.sum()) > 1:
                        r_v, e_v = ret[m_v], (ret - b_val[:T])[m_v]
                        VEV[nm_v] = dict(explained=round(float(1.0 - e_v.var() / r_v.var().clamp(min=1e-12)), 4), ret_sd=round(float(r_v.std()), 5),
                                         err_sd=round(float(e_v.std()), 5), frames=int(m_v.sum()))
        with torch.no_grad():                                        # or the rest (his learner frames): counted, said in the log, in the record
            lw_ = b_w > 0
            rx_ = B_RDR if B_RDR is not None else torch.zeros_like(lw_)
            RDR_NF = {}
            for nm_x, x_ in (("logp", b_logp), ("logp_prox", LP_PX), ("adv", adv), ("ret", ret), ("rew", b_rew), ("val", b_val[:T])):
                if x_ is None:
                    continue
                bad_x = ~torch.isfinite(x_) & lw_
                if bool(bad_x.any()):
                    RDR_NF[nm_x] = [int((bad_x & rx_).sum()), int((bad_x & ~rx_).sum())]
            if RDR_NF:
                print("MAJOR PROBLEM: non-finite numbers in the learning's inputs (drill frames, other frames): {}".format(RDR_NF), flush=True)
        if H2:                                                           # (--head2) its own advantage: GAE of his whole pay at its gamma, from its value
            B_HR = R.get("b_hr") if R.get("b_hr") is not None else b_rew
            B_HW, B_VW = R.get("b_hw"), R.get("b_vw")                    # (2.1, --ins-pay-win) the win chance's stream and the head's value of it
            H2_PAYS = [float(B_HR.abs().mean()), float(b_rew.abs().mean())]   # (a frame's |pay|: the head's, his)
            ADV_H, RET_H = head2_.gae(B_HR, B_VH, b_done, float(H2L["gamma"]), a.head2_lam)    # (1.3b: --head2-lam)
            ADV_W = RET_W = None
            HW_ACC = torch.zeros(2, dtype=torch.float64, device=dev)     # (its value's loss, summed; the weights)
            CMB_ACC = torch.zeros(2 + 2 * head2_.CMB_NK + 4 + 3, dtype=torch.float64, device=dev)   # (1.7) the combat order: asked, p(an order),
            #                                                              drawn by kind, p by kind; the brain's pass lesson: loss sum, questions, Brier,
            #                                                              base rate; the fire key on the head's clock: frames, its term, clipped
            KT_ACC = torch.zeros(8, dtype=torch.float64, device=dev)    # (2.1) the keep lesson: zone n, p, target; quiet n, p, target; loss; readings
            KEEP_ACC = torch.zeros(16, dtype=torch.float64, device=dev)  # (1.4c) the keep choice: its readings (his, weighted), p(re-decide) there,
            SUM_ACC = torch.zeros(12, dtype=torch.float64, device=dev)   # (1.7) the two new sums' parts: [frames, hands, head's, cosine sum, its frames]
            #                                                                  for the fire key (0..4), the targets with the pointer's add (5..9; 10, 11:
            #                                                                  the way's add: its frames, its size)
            WP_ACC = torch.zeros(12, dtype=torch.float64, device=dev)    # (1.5a) the weapon key on the head's clock: its frames, its term, clipped; (the last
            #                                                              pass) log p played - now, frames; the parts' sizes, cosine, the head's top = his
            #                                                              in contact and p there, re-decisions drawn; (the last pass) log p played - now, its readings
            h2_acc = torch.zeros(28, dtype=torch.float64, device=dev)    # first pass: frames, the lesson's loss, the value's, the plan's size, the
            #                                                              bias's (centred, on read frames), the hands' intention logits' (same), read
            #                                                              frames, grad norm (sum, count), |gin| / |e| (sum, pieces), the ratio's clip share; 25..27: max abs raw, hands, hands_scaled
        ADV_WMED = RET_WMED = None
        WMED_ACC = None   # [frames, pg_med, clip_med, kl_med, n_kl]
        ADV_VIA = None
        VIA_ACC = None   # [size_sum, size_n, size_max, grad_sum, grad_n]
        IF_ACC = torch.zeros(len(IF_MAPS), IF_OK.shape[1], device=dev)   # (--item-floor) epoch 0: sum of p over read frames, by map and item
        IF_CNT = torch.zeros(len(IF_MAPS), device=dev)                     # ... the read frames by map
        IF_LS = torch.zeros(4, dtype=torch.float64, device=dev)            # ... the term (sum), |grad| on the intention logits: the floor's, the bonus's, the pg's
        if True and H2 and B_PULL is not None:                           # (2.1d) THE PULL'S PROOF, before any step of this update: on one piece (every
            ch_h_ = torch.arange(0, N, max(1, n_mb))                     # n_mb-th player: every simulator) the network that PLAYED the rollout re-run
            ch_d_ = ch_h_.to(dev)                                        # by the learner's own pass (seq_pass: the stored pull added) -> his target's
            CHK_[:] = [ch_h_, ch_d_]                                 # learner frames: the largest difference. --overlap: the weights it was
            psd_ = PLAY_SD.pop(update, None)            # played with put in for this pass (pol has learnt since); without them
            if not True or psd_ is not None:                              # (none kept): not measured (None)
                with torch.no_grad():
                    now_sd_ = None
                    if psd_ is not None:
                        now_sd_ = {k_: v_.detach().clone() for k_, v_ in pol.state_dict().items()}
                        pol.load_state_dict(psd_)
                        played_at()                                      # (the gates and the mix as played: they are in the state too)
                    try:                                                 # (the inputs as played, at full precision: R["b_xp"]; and as the learner
                        wpm_ = (b_w[:, ch_d_] > 0).float()               # trains on them, the same: rounded to half at the source;
                        for k_, xo_ in ((0, R.get("b_xp")), (1, None)):  # not the pull's)
                            if k_ == 0 and xo_ is None:
                                continue
                            lgp_ = seq_pass(ch_d_, h0[ch_d_], xs_over=xo_)[0]
                            dIp_ = dists(lgp_)[I_HEAD]
                            ltp_ = dIp_.log_prob(b_act[:, ch_d_, I_HEAD])
                            if B_JL is not None:                         # (2.2b) on the one list: its pick's log-probability, as played
                                ltp_ = torch.where(B_JL[:, ch_d_] > 0, jlp_(lgp_[..., HD_I0:HD_I0 + ACTION_DIMS[I_HEAD]], ch_d_), ltp_)
                            PULL_ERR[k_] = float(((ltp_ - R["b_lpi"][:, ch_d_]).abs() * wpm_).max())
                            try:                                         # (a readout only: never stops the run or touches the numbers above)
                                PULL_WORST[k_] = proof_worst(ltp_, R, ch_d_, wpm_)
                            except Exception as e_pw:                    # noqa: BLE001
                                PULL_WORST[k_] = dict(error=repr(e_pw)[:300])
                    finally:
                        if now_sd_ is not None:
                            pol.load_state_dict(now_sd_)
                            played_at()
                    lgp_ = ltp_ = now_sd_ = None
        S1_ACC = [0.0, 0, 0.0, 0, 0.0, 0]                                 # (2.5b) combat_kl sum/n, cgaz_seed sum/n, frozen max_abs_diff, cgaz_frames
        _obs_mu_t = torch.as_tensor(obs_mean, dtype=torch.float32, device=dev) if (CGAZ_SEED_V[0] > 0) else None
        _obs_sd_t = torch.as_tensor(np.sqrt(obs_var + 1e-8), dtype=torch.float32, device=dev) if (CGAZ_SEED_V[0] > 0) else None
        LP0 = [None]                                                     # (3.0a, card row 12) the first minibatch's |log p learner - log p played|
        for epoch in range(3):
            HO_[2] = epoch == 0
            perm = torch.randperm(N, device=dev)
            perm_h = perm.cpu().chunk(n_mb)          # (--learn-nosync) the pieces' players on the host, once an epoch
            for k_mb, chunk in enumerate(perm.chunk(n_mb)):              # whole sequences per player
                CHK_[:] = [perm_h[k_mb], chunk]
                hh = h0[chunk]
                lgs, vals, hs = [], [], []
                lg, v, hs_all, v2_all = seq_pass(chunk, hh)
                if ORDER:                                                # (--ordered-heads) each ordered output read with what he drew before it
                    lg = ord_lg(pol, lg, b_act[:, chunk])
                ds = dists(lg)
                dst = ds                                                 # what the teachers' losses read
                if UNI_GUIDE and epoch == 0:                             # (--legs-guide) his own choice against the branch's (switch off)
                    with torch.no_grad():
                        hmu_ = head_masks(b_dec[:, chunk], b_live[:, chunk], b_ll[:, chunk], b_lo[:, chunk], b_act[:, chunk], b_so[:, chunk],
                                          lt=B_LT[:, chunk] if (CMB or B_JL is not None) else None, wl=B_WL[:, chunk] if B_WL is not None else None,
                                          wd=B_WD[:, chunk] if B_WD is not None else None, rd=rd_of(chunk))
                        for i_, (o_, mp_) in enumerate(UGM.mapped(UG_[1], smooth_s=float(getattr(pol, "legs_smooth_m", 0.0)),
                                                                 unmap_fade=float(getattr(pol, "unmap_fade", 0.0)),
                                                                 soft_floor=float(getattr(pol, "legs_soft_floor", 0.0)))):
                            m_ = (1.0 if hmu_[o_] is None else hmu_[o_]) * UG_[2] * b_w[:, chunk]
                            ug_acc[i_] += HC_(torch.stack([m_.sum(), ((mp_.argmax(-1) == b_act[:, chunk, o_]).float() * m_).sum(),
                                                       ((ds[o_].probs * mp_.exp()).sum(-1) * m_).sum()]).double())
                if a.teach_trunk < 1.0 and (kick > 0 or wk > 0 or ik > 0):
                    hs_ = hs_all                                         # the same outputs, the shared layers held back
                    dst = (LazyDists)(pi_t(a.teach_trunk * hs_ + (1.0 - a.teach_trunk) * hs_.detach()))
                dstm = dst                                               # ... and what the movement teacher's loss reads (--teach-trunk-move)
                if kick > 0 and a.teach_trunk_move >= 0 and a.teach_trunk_move != a.teach_trunk:
                    tm_ = a.teach_trunk_move
                    dstm = ds if tm_ >= 1.0 else (LazyDists)(pi_t(tm_ * hs_all + (1.0 - tm_) * hs_all.detach()))
                A = b_act[:, chunk]
                lv = b_live[:, chunk]
                dc = b_dec[:, chunk]
                hm = head_masks(dc, lv, b_ll[:, chunk], b_lo[:, chunk], A, b_so[:, chunk],
                                lt=B_LT[:, chunk] if (CMB or B_JL is not None) else None, wl=B_WL[:, chunk] if B_WL is not None else None,
                                wd=B_WD[:, chunk] if B_WD is not None else None, rd=rd_of(chunk))
                lp = sum(dd.log_prob(A[..., j]) * (1.0 if hm[j] is None else hm[j]) for j, dd in enumerate(ds))
                if H2ADD and not False:                             # (1.3b) the target's share of this term's gradient: 1 - c (its value as it is)
                    c_ = min(1.0, max(0.0, H2_PG_[0] * H2_PG_[2]))
                    lt_ = ds[I_HEAD].log_prob(A[..., I_HEAD]) * (1.0 if hm[I_HEAD] is None else hm[I_HEAD])
                    lp = lp - c_ * (lt_ - lt_.detach())
                cw_ = min(1.0, max(0.0, H2_WPG[0])) if (WCR and not False and not False) else 0.0      # (2.1a, --freeze-choice: off)
                if WCR and cw_ > 0:                                      # (1.5a, B) the weapon key's share of this term's gradient: 1 - cw (its value as it is)
                    lw_ = ds[HAND_HEAD].log_prob(A[..., HAND_HEAD]) * (1.0 if hm[HAND_HEAD] is None else hm[HAND_HEAD])
                    lp = lp - cw_ * (lw_ - lw_.detach())
                wmw_ = 0.0
                cf_ = min(1.0, max(0.0, H2_FPG[0])) if (FCR and not False) else 0.0
                if FCR and cf_ > 0:                                      # (1.7, S6) the fire key's share of this term's gradient: 1 - cf
                    lf_ = ds[5].log_prob(A[..., 5]) * (1.0 if hm[5] is None else hm[5])
                    lp = lp - cf_ * (lf_ - lf_.detach())
                lo_ = None
                if CMB and not False:                             # (1.7) the combat order where it was asked: in his whole log p, its
                    lo_, lop_ = order_lp(HO2_[0], chunk)                 # gradient only in the head's own term (as the keep choice's)
                    lp = lp + lo_
                    if H2ADD:
                        lp = lp - c_ * (lo_ - lo_.detach())
                    if epoch == 0:
                        with torch.no_grad():
                            om_ = B_OL[:, chunk] * b_w[:, chunk]
                            CMB_ACC[0] += om_.sum().double()
                            CMB_ACC[1] += ((1.0 - lop_[..., 0].exp()) * om_).sum().double()
                            for j_ in range(head2_.CMB_NK):
                                CMB_ACC[2 + j_] += ((B_OK[:, chunk] == j_).float() * om_).sum().double()
                                CMB_ACC[2 + head2_.CMB_NK + j_] += (lop_[..., j_].exp() * om_).sum().double()
                lk_ = kz_l_ = None
                if KEEP and not False:                            # (1.4c) the keep choice where it decided: in his whole log p (its
                    lk_, kz_l_ = keep_lp(HO2_[0], hs_all, chunk)         # value; its gradient only in the head's own term at c = 1, as
                    lp = lp + lk_                                        # the target's)
                    if H2ADD:
                        lp = lp - c_ * (lk_ - lk_.detach())
                    if epoch == 0 or epoch == 2:
                        with torch.no_grad():
                            km_ = B_KL[:, chunk] * b_w[:, chunk]
                            ct_ = B_KX[:, chunk, 1]
                            pk_ = torch.sigmoid(kz_l_)
                            if epoch == 0:
                                KEEP_ACC[0] += (km_).sum().double()
                                KEEP_ACC[1] += (pk_ * km_).sum().double()
                                KEEP_ACC[2] += (km_ * ct_).sum().double()
                                KEEP_ACC[3] += (pk_ * km_ * ct_).sum().double()
                                KEEP_ACC[4] += (km_ * B_KD[:, chunk]).sum().double()
                                kps_ = keep_parts(HO2_[0], hs_all, chunk)          # (1.7a) whose decision: the parts' sizes, where it decided
                                KEEP_ACC[7] += (km_ * kps_[0].abs()).sum().double()
                                KEEP_ACC[8] += (km_ * kps_[1].abs()).sum().double()
                                KEEP_ACC[9] += (km_ * kps_[2].abs()).sum().double()
                                ar_ = B_KX[:, chunk, 3]                            # (1.7a) arrivals out of contact
                                KEEP_ACC[10] += (km_ * ar_).sum().double()
                                KEEP_ACC[11] += (pk_ * km_ * ar_).sum().double()
                                KEEP_ACC[12] += (km_ * ar_ * B_KD[:, chunk]).sum().double()
                            else:
                                KEEP_ACC[5] += ((B_LPK[:, chunk] * B_KL[:, chunk] + (B_LPQ[:, chunk] * B_KQL[:, chunk] if KQ else 0.0) - lk_) * km_).sum().double()
                                KEEP_ACC[6] += km_.sum().double()
                hme = head_masks(dc, lv, b_ll[:, chunk], b_lo[:, chunk], A, b_so[:, chunk], ent=True,
                                 lt=B_LT[:, chunk] if (CMB or B_JL is not None) else None, wl=B_WL[:, chunk] if B_WL is not None else None,
                                 wd=B_WD[:, chunk] if B_WD is not None else None, rd=rd_of(chunk))    # (JUMP_EVERY: the bonus on the hand's frames)
                ent = sum(w_ * dd.entropy() * (1.0 if hme[j] is None else hme[j]) for j, (w_, dd) in enumerate(zip(ent_heads, ds)))
                wgt = b_w[:, chunk]
                lgl_ = pol.legs_comb(legs_fwd(pol, legs_x_of(chunk)), hs_all)    # (--legs-residual)
                lpl_, dsl_, msl_ = legs_lp(lgl_, b_lr[:, chunk], dc, b_lo[:, chunk])
                if UNI_RES and a.legs_residual_ent > 0:              # (--legs-residual-ent) on his legs, at his own outputs' weights
                    ent = ent + a.legs_residual_ent * sum(w_ * d_.entropy() * m_ for w_, d_, m_ in zip(ent_heads[:4], dsl_, msl_))
                lp = lp + lpl_
                enl_ = sum(d_.entropy() * m_ for d_, m_ in zip(dsl_, msl_))        # (its entropy, for the record)
                    #                                                  sideways, jump as his vertical key, turn) times --legs-ent
                with torch.no_grad():
                    if epoch == 0:
                        ll_acc[0] += FV_(wgt.sum())
                        ll_acc[1] += FV_((msl_[3] * wgt).sum())
                        ll_acc[5] += FV_((enl_ * wgt).sum())
                    if ll_first[0]:                                  # (before any step: the ratio's legs part is 1 to rounding)
                        ll_acc[4] = FV_(((lpl_ - b_llp[:, chunk]).abs() * (wgt > 0)).max())
                        ll_first[0] = False
                    if epoch == 2:
                        ll_acc[2] += FV_(((b_llp[:, chunk] - lpl_) * wgt).sum() / wgt.sum().clamp(min=1.0))
                        ll_acc[3] += 1.0
                if UNI_ON and ug_first[0] is None:                       # (before any step: the pass's log p is the rollout's to rounding)
                    with torch.no_grad():
                        ug_first[0] = FV_(((lp - (LP_PX[:, chunk])).abs() * (wgt > 0)).max())   # (decoupled: the proximal pass's)
                wsum = wgt.sum().clamp(min=1.0)
                if (True or MOVE25_ON) and not bool((WP_H[:, hchunk(chunk)]).any()):   # (2.2e/2.5a) a piece without one learner frame (his
                    RDR_SKIP[0] += 1                                     # seats all a drill's targets or the league's: a small run's chance): no step
                    continue                                             # (its advantages' spread would be that of no frame: NaN)
                ad = adv[:, chunk]
                if (B_RCRF is not None or (MOVE25_ON and B_RCE is not None)) and bool(B_RCE[:, chunk].any()):  # (2.3b/2.5a) the race/course frames and the others scaled apart (each its own
                    ad = race_norm_(ad, wgt, B_RCEF[:, chunk])         # mean, weighted as below, and spread over its learner frames)
                else:
                    ad = (ad - (ad * wgt).sum() / wsum) / ((ad.reshape(-1).index_select(0, up_(WP_H[:, hchunk(chunk)].reshape(-1).nonzero().squeeze(1)))).std() + 1e-8)
                ratio = (lp - LP_PX[:, chunk]).exp()                 # the frames weighted by pi_prox / pi_played (capped)
                isw = ISW[:, chunk]
                if epoch == 2:                                       # (the measures on the played frames: weighted by isw, they are
                    with torch.no_grad():                            # the learner's own step, KL(prox || now), per head too)
                        iw_ = isw * wgt
                        iws_ = iw_.sum().clamp(min=1e-6)
                        kl_sum += FV_(((LP_PX[:, chunk] - lp) * iw_).sum() / iws_)
                        cf_sum += FV_((((ratio - 1.0).abs() > clip).float() * iw_).sum() / iws_)
                        kl_n += 1
                        OVK_[0] += FV_(((b_logp[:, chunk] - lp) * wgt).sum() / wsum)     # KL(played || now), as plain PPO's kl
                        if old_h is not None:
                            for j, dd in enumerate(ds):
                                mk_ = 1.0 if hm[j] is None else hm[j]
                                klh[j] += FV_(((old_h[:, chunk, j] - dd.log_prob(A[..., j])) * mk_ * iw_).sum() / iws_)
                pg = -(isw * torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad) * wgt).sum() / wsum
                vl = (0.5 * (v - ret[:, chunk]).pow(2) * wgt).sum() / wsum
                _lw_m = (wgt * (1.0 - B_RCEF[:, chunk])) if (B_RCRF is not None or (MOVE25_ON and B_RCEF is not None)) else wgt
                vl = vl + (0.5 * (v2_all - ret2[:, chunk]).pow(2).sum(-1) * _lw_m).sum() / wsum   # (2.3b/2.5a: not on a race/course frame)
                en = (ent * wgt).sum() / wsum
                loss = pg + 0.5 * vl - ent_coef * en
                if B_HOF is not None and bool(B_HO[:, chunk].any()):     # (2.2e, RDRILL; 2.3a, RACE) the hands' PPO terms above are the only ones a drill's
                    wgt = wgt * (1.0 - B_HOF[:, chunk])                  # (or a race's) frames reach: every lesson below (the item picker's, the brain's, the
                    wsum = wgt.sum().clamp(min=1.0)                      # hands' own forecasts, the teachers) counts the learner's other frames
                if not False and I_HEAD >= 0 and (IF_LIVE[0] > 0 or epoch == 0):      # (--item-floor) his item intentions' mean p by map, read frames
                    pi_ = ds[I_HEAD].probs[..., :ACTION_DIMS[I_HEAD]]    # [T, n, intentions] (2.3c: the 17 targets', not the nearby rows')
                    mr_ = lv * wgt                                       # (his own seats, the frames his intention was read)
                    oh_ = IF_ONE[chunk]                                  # [n, maps]
                    sp_ = torch.einsum("tn,tnk,nm->mk", mr_, pi_, oh_)
                    cn_ = torch.einsum("tn,nm->m", mr_, oh_)
                    if epoch == 0:
                        IF_ACC += sp_.detach()
                        IF_CNT += cn_.detach()
                    if IF_LIVE[0] > 0:
                        mp_ = sp_ / cn_.clamp(min=1.0)[:, None]
                        ok_ = IF_OKT & (cn_ > 0)[:, None]
                        fl_ = (torch.relu(float(np.log(max(IF_LIVE[1], 1e-6))) - torch.log(mp_ + 1e-6)) * ok_.float()).sum()   # (the log form:
                        #                                                  its pull does not die with p as relu(floor - p)'s does, dp/dz = p (1 - p))
                        loss = loss + IF_LIVE[0] * fl_
                        if epoch == 0:
                            IF_LS[0] += fl_.detach().double()
                            if k_mb == 0:                                # (the sizing: the two gradients on this piece's intention logits)
                                lgi_ = ds[I_HEAD].logits
                                g1_ = torch.autograd.grad(IF_LIVE[0] * fl_, lgi_, retain_graph=True)[0]
                                ei_ = (ent_heads[I_HEAD] * ds[I_HEAD].entropy() * (1.0 if hme[I_HEAD] is None else hme[I_HEAD]) * wgt).sum() / wsum
                                g2_ = torch.autograd.grad(ent_coef * ei_, lgi_, retain_graph=True)[0]
                                g3_ = torch.autograd.grad(pg, lgi_, retain_graph=True)[0]
                                IF_LS[1] += g1_.norm().double()
                                IF_LS[2] += g2_.norm().double()
                                IF_LS[3] += g3_.norm().double()
                if H2 and not False:                                # (--head2) its own lessons: the bias by its advantage (the hands' logits
                    ho2_ = HO2_[0]                                       # as numbers), its value on every learner frame
                    m2_ = lv * wgt if not KEEP else (lv + B_KL[:, chunk] + (B_OL[:, chunk] if CMB else 0.0)
                                                     + (B_WL[:, chunk] if B_WL is not None else 0.0)).clamp(max=1.0) * wgt     # (1.4c: and where the keep choice decided; 1.7: the order asked, the way read)
                    ms2_ = m2_.sum().clamp(min=1.0)
                    if H2ADD:                                            # (1.3b / 2.4a Stage 2) the logits as played: (1 - k) * hands_g + (k + a) * raw + bias
                        lmx_ = (1.0 - ho2_["k"]) * ho2_["hands_g"] + (ho2_["k"] + ho2_["a"]) * ho2_["raw"] + ho2_["bias"]
                        if CMB:                                          # (1.7) and the pointer's scores on the targets
                            lmx_ = lmx_ + ho2_["tadd"]
                    else:
                        lmx_ = (1.0 - ho2_["k"]) * ho2_["hands_int"] + ho2_["k"] * ho2_["raw"] + ho2_["bias"]     # (b1.4a: the mix; k 0: as before)
                    if ho2_.get("pull") is not None:                     # (2.1d, --pull) the pull as played, a number: its ratio is the target's as played
                        lmx_ = lmx_ + ho2_["pull"]
                    if ho2_.get("out") is not None:                      # (2.1f) the outlook's term as played, a number, the same way
                        lmx_ = lmx_ + ho2_["out"]
                    if ho2_.get("lev") is not None:                      # (2.2c) the lever as played, a number, the same way
                        lmx_ = lmx_ + ho2_["lev"]
                    NRG_ = None
                    lpi_ = torch.log_softmax(lmx_, -1).gather(-1, A[..., I_HEAD:I_HEAD + 1]).squeeze(-1)
                    if B_JL is not None:                                 # (2.2b) on the one list: the list's (the four scores as played, numbers)
                        lpi_ = torch.where(B_JL[:, chunk] > 0, jlp_(lmx_, chunk), lpi_)
                    if KEEP:                                             # (1.4c) his target where it was read, the keep choice where it decided
                        lpi_ = lpi_ * (B_LT[:, chunk] if CMB else lv) + lk_
                    if CMB:                                              # (1.7) and the combat order where it was asked, the way where read
                        og_ = H2_OPG_[0]                                 # (1.7b) its share of this term's gradient (its value as it is)
                        lpi_ = lpi_ + (lo_ if og_ >= 1.0 else og_ * lo_ + (1.0 - og_) * lo_.detach())   # (the hands' way scores a number, the pointer's with their gradient)
                        if B_WL is not None:
                            lyw_ = torch.log_softmax(ho2_["hands_way"] + ho2_["yadd"], -1).gather(-1, A[..., W_HEAD:W_HEAD + 1]).squeeze(-1)
                            lpi_ = lpi_ + lyw_ * B_WL[:, chunk]
                    r2_ = (lpi_ - (LPI_PX)[:, chunk]).clamp(max=30.0).exp()     # (decoupled: around the learner before the
                    #                                                  update, as the hands' (review of 2026-11-03, B5); capped: b1.2a's overflow)
                    ah_ = ADV_H[:, chunk]
                    mu2_ = (ah_ * m2_).sum() / ms2_
                    ah_ = (ah_ - mu2_) / (((ah_ - mu2_).pow(2) * m2_).sum() / ms2_).sqrt().clamp(min=1e-8)
                    pg2t_ = torch.min(r2_ * ah_, r2_.clamp(1 - clip, 1 + clip) * ah_)
                    pg2t_ = torch.where(ah_ < 0, torch.max(pg2t_, 3.0 * ah_), pg2t_)     # (the second clip: a bad choice's ratio counts at most 3)
                    pg2_ = -((ISW2[:, chunk]) * pg2t_ * m2_).sum() / ms2_
                    pgn_ = 0.0
                    pgv_ = 0.0
                    if CMB and ORD_REF is not None:                      # (1.7b, --ord-kl) the KL from the start's order to the head's, where asked
                        klo_ = head2_.order_kl(ORD_REF, ho2_["okl"], ho2_["ops"], ho2_["xo"], ho2_["co"], torch.arange(T, device=dev) // BK)
                        mo_ = B_OL[:, chunk] * wgt
                        mso_ = mo_.sum().clamp(min=1.0)
                        klm_ = (klo_ * mo_).sum() / mso_
                        if ORD_KL_[0] > 0:
                            loss = loss + ORD_KL_[0] * klm_
                        if epoch == 0:
                            with torch.no_grad():
                                ORDKL_ACC[0] += mo_.sum().double()
                                ORDKL_ACC[1] += (klo_ * mo_).sum().double()
                            if k_mb == 0 and float(mo_.sum()) > 0 and ho2_["okl"].requires_grad:   # (the sizing: the two pulls on the kinds' logits)
                                g1_ = torch.autograd.grad(klm_, ho2_["okl"], retain_graph=True, allow_unused=True)[0]
                                g2_ = torch.autograd.grad(pg2_, ho2_["okl"], retain_graph=True, allow_unused=True)[0]
                                ORDKL_ACC[2] += (g1_.norm().double() if g1_ is not None else 0.0)
                                ORDKL_ACC[3] += (g2_.norm().double() if g2_ is not None else 0.0)
                                ORDKL_ACC[4] += 1.0
                    if H2ADD:                                            # (1.3b / 2.4a Stage 2) the two parts' sizes, their cosine, the soft cap
                        hs2_ = (1.0 - ho2_["k"]) * ho2_["hands_g"]
                        hc2_ = hs2_ - hs2_.mean(-1, keepdim=True)
                        rr2_ = (ho2_["k"] + ho2_["a"]) * ho2_["raw"]
                        rc2_ = rr2_ - rr2_.mean(-1, keepdim=True)
                        hn2_, rn2_ = hc2_.norm(dim=-1), rc2_.norm(dim=-1)
                        if epoch == 0:
                            with torch.no_grad():
                                mv2_ = m2_ * (rn2_ > 1e-6).float()
                                h2_acc[19] += ((hc2_ * rc2_).sum(-1) / (hn2_ * rn2_).clamp(min=1e-9) * mv2_).sum()
                                h2_acc[20] += mv2_.sum()
                                h2_acc[21] += ((hc2_ + rc2_).norm(dim=-1) * m2_).sum()
                    if WCR and cw_ > 0:                                  # (1.5a, B) the weapon key on the head's clock: its own clipped term with the
                        mw_ = (1.0 if hm[HAND_HEAD] is None else hm[HAND_HEAD]) * wgt   # head's advantage, on the frames his hand read the key
                        msw_ = mw_.sum().clamp(min=1.0)
                        lw2_ = ds[HAND_HEAD].log_prob(A[..., HAND_HEAD])
                        rw_ = (lw2_ - (LPW_PX)[:, chunk]).clamp(max=30.0).exp()
                        aw_ = ADV_H[:, chunk]
                        muw_ = (aw_ * mw_).sum() / msw_
                        aw_ = (aw_ - muw_) / (((aw_ - muw_).pow(2) * mw_).sum() / msw_).sqrt().clamp(min=1e-8)
                        pgwt_ = torch.min(rw_ * aw_, rw_.clamp(1 - clip, 1 + clip) * aw_)
                        pgwt_ = torch.where(aw_ < 0, torch.max(pgwt_, 3.0 * aw_), pgwt_)     # (the second clip, as the target's)
                        pgw_ = -((ISWW[:, chunk]) * pgwt_ * mw_).sum() / msw_
                        loss = loss + cw_ * pgw_ * (0.0 if (True and UPD_DONE0 + update <= a.h2_choice_warm) else 1.0)   # (2.2b: its first updates: off;
                        #                                                  the restart: counted from the run's start, metrics.jsonl's lines)
                        if epoch == 0:
                            with torch.no_grad():
                                WP_ACC[0] += msw_.double()
                                WP_ACC[1] += pgw_.detach().double() * msw_
                                WP_ACC[2] += ((((rw_ - 1.0).abs() > clip).float()) * mw_).sum().double()
                        if epoch == 2:
                            with torch.no_grad():
                                WP_ACC[3] += (((LPW_PX)[:, chunk] - lw2_) * mw_).sum().double()
                                WP_ACC[4] += mw_.sum().double()
                    if FCR and cf_ > 0:                                  # (1.7, S6) the fire key on the head's clock: its own clipped term with the
                        mf_ = (1.0 if hm[5] is None else hm[5]) * wgt     # head's advantage (a lob pays 1 to 3 s after it leaves), as the weapon key's
                        msf_ = mf_.sum().clamp(min=1.0)
                        lf2_ = ds[5].log_prob(A[..., 5])
                        rf_ = (lf2_ - (LPF_PX)[:, chunk]).clamp(max=30.0).exp()
                        af_ = ADV_H[:, chunk]
                        muf_ = (af_ * mf_).sum() / msf_
                        af_ = (af_ - muf_) / (((af_ - muf_).pow(2) * mf_).sum() / msf_).sqrt().clamp(min=1e-8)
                        pgft_ = torch.min(rf_ * af_, rf_.clamp(1 - clip, 1 + clip) * af_)
                        pgft_ = torch.where(af_ < 0, torch.max(pgft_, 3.0 * af_), pgft_)
                        pgf_ = -((ISWF[:, chunk]) * pgft_ * mf_).sum() / msf_
                        loss = loss + cf_ * pgf_
                        if epoch == 0:
                            with torch.no_grad():
                                CMB_ACC[14] += msf_.double()
                                CMB_ACC[15] += pgf_.detach().double() * msf_
                                CMB_ACC[16] += ((((rf_ - 1.0).abs() > clip).float()) * mf_).sum().double()
                    if (FIRE or CMB) and epoch == 0:                     # (1.7) the two new sums' parts, on the frames each output is read: centred
                        def two_(o_, hp_, ap_, mk_):                     # sizes and cosine (the ramp flags a part over 40)
                            hc_ = hp_ - hp_.mean(-1, keepdim=True)
                            ac_ = ap_ - ap_.mean(-1, keepdim=True)
                            hn_, an_ = hc_.norm(dim=-1), ac_.norm(dim=-1)
                            mv_ = mk_ * (an_ > 1e-6).float()
                            SUM_ACC[o_] += mk_.sum().double()
                            SUM_ACC[o_ + 1] += (hn_ * mk_).sum().double()
                            SUM_ACC[o_ + 2] += (an_ * mk_).sum().double()
                            SUM_ACC[o_ + 3] += ((hc_ * ac_).sum(-1) / (hn_ * an_).clamp(min=1e-9) * mv_).sum().double()
                            SUM_ACC[o_ + 4] += mv_.sum().double()
                        with torch.no_grad():
                            if FIRE and ho2_.get("hands_f") is not None and ho2_.get("f") is not None:
                                two_(0, ho2_["hands_f"], ho2_["f"], (1.0 if hm[5] is None else hm[5]) * wgt * ho2_["alive"])
                            if CMB and ho2_.get("tadd") is not None:
                                two_(5, ho2_["hands_int"], ho2_["tadd"], (1.0 if hm[I_HEAD] is None else hm[I_HEAD]) * wgt * ho2_["alive"])
                                if W_HEAD >= 0 and ho2_.get("hands_way") is not None:
                                    mw_ = (1.0 if hm[W_HEAD] is None else hm[W_HEAD]) * wgt * ho2_["alive"]
                                    yc_ = ho2_["yadd"] - ho2_["yadd"].mean(-1, keepdim=True)
                                    SUM_ACC[10] += mw_.sum().double()
                                    SUM_ACC[11] += (yc_.norm(dim=-1) * mw_).sum().double()
                    if WPN and epoch == 0 and ho2_.get("hands_w") is not None:   # (1.5a, D) the two parts of the weapon key's logits, on
                        with torch.no_grad():                            # the frames his hand read it: sizes (centred), cosine, the head's top
                            mk2_ = (1.0 if hm[HAND_HEAD] is None else hm[HAND_HEAD]) * wgt * ho2_["alive"]     # choice his
                            hw_ = ho2_["hands_w"] - ho2_["hands_w"].mean(-1, keepdim=True)
                            ww_ = ho2_["w"] - ho2_["w"].mean(-1, keepdim=True)
                            hn_, wn_ = hw_.norm(dim=-1), ww_.norm(dim=-1)
                            WP_ACC[5] += mk2_.sum().double()
                            WP_ACC[6] += (hn_ * mk2_).sum().double()
                            WP_ACC[7] += (wn_ * mk2_).sum().double()
                            mv_ = mk2_ * (wn_ > 1e-6).float()
                            WP_ACC[8] += ((hw_ * ww_).sum(-1) / (hn_ * wn_).clamp(min=1e-9) * mv_).sum().double()
                            WP_ACC[9] += mv_.sum().double()
                            WP_ACC[10] += (ks_has(A[..., HAND_HEAD], ho2_["w"].argmax(-1)).float() * mv_).sum().double()
                            WP_ACC[11] += (ks_has(A[..., HAND_HEAD], ds[HAND_HEAD].probs.argmax(-1)).float() * mk2_).sum().double()
                    vh_ = head2_.value(pol.head2, ho2_["s_held"], hs_all.detach())
                    vl2_ = (0.5 * (vh_ - RET_H[:, chunk]).pow(2) * wgt).sum() / wsum
                    loss = loss + (0.0 if (False or (True and UPD_DONE0 + update <= a.h2_choice_warm)) else (min(1.0, max(0.0, H2_PG_[0] * H2_PG_[2])) if H2ADD else H2_PG_[0] * H2_PG_[2])) * pg2_ + a.head2_v * vl2_ + pgn_ + pgv_   # (2.1a, --freeze-choice: the policy term off; 2.2b: the item picker's first updates: its forecast alone)
                    if RET_W is not None:                                # (2.1, --ins-pay-win) the head's value of the win-chance pay: its own
                        vw_ = head2_.value_w(pol.head2, ho2_["s_held"], hs_all.detach())     # layer on the same state, the same weight
                        vlw_ = (0.5 * (vw_ - RET_W[:, chunk]).pow(2) * wgt).sum() / wsum
                        loss = loss + a.head2_v * vlw_
                        if epoch == 0:
                            HW_ACC += torch.stack([vlw_.detach() * wsum, wsum]).double()
                    if epoch == 0:
                        with torch.no_grad():
                            bc_ = ho2_["bias"] - ho2_["bias"].mean(-1, keepdim=True)
                            hc_ = ho2_["hands_int"] - ho2_["hands_int"].mean(-1, keepdim=True)
                            h2_acc[0] += wgt.sum()
                            h2_acc[1] += pg2_.detach() * ms2_
                            h2_acc[2] += vl2_.detach() * wsum
                            h2_acc[3] += ho2_["plan"][1:].norm(dim=-1).mean() * wsum
                            h2_acc[4] += (bc_.norm(dim=-1) * m2_).sum()
                            h2_acc[5] += (hc_.norm(dim=-1) * m2_).sum()
                            rc_ = ho2_["raw"] * (ho2_["k"] + ho2_["a"]) if H2ADD else ho2_["raw"]
                            h2_acc[18] += ((rc_ - rc_.mean(-1, keepdim=True)).norm(dim=-1) * m2_).sum()
                            h2_acc[6] += m2_.sum()
                            if bool((m2_ > 0).any()):
                                mm2_ = m2_ > 0
                                h2_acc[25] = torch.maximum(h2_acc[25], ho2_["raw"][mm2_].abs().max().double())
                                h2_acc[26] = torch.maximum(h2_acc[26], ho2_["hands_int"][mm2_].abs().max().double())
                                h2_acc[27] = torch.maximum(h2_acc[27], ((1.0 - ho2_["k"]) * ho2_["hands_int"])[mm2_].abs().max().double())
                            if "gin_share" in ho2_:
                                h2_acc[9] += ho2_["gin_share"]
                                h2_acc[10] += 1.0
                            h2_acc[11] += (((r2_ - 1.0).abs() > clip).float() * m2_).sum()
                if HEADL and not False:                             # (--head) its values on its ticks; the win head's lesson
                    ho_ = HO_[0]
                    tf_ = torch.arange(HD_K - 1, T, HD_K, device=dev)
                    wt_ = wgt[tf_]
                    wts_ = wt_.sum().clamp(min=1.0)
                    hv_ = (0.5 * (ho_["v_short"] - ret[tf_][:, chunk]).pow(2) * wt_).sum() / wts_
                    hv_ = hv_ + (0.5 * (ho_["v_long"] - ret2[tf_][:, chunk, 1]).pow(2) * wt_).sum() / wts_
                    loss = loss + a.head_v * hv_
                    if HD_WG >= 0:
                        with torch.no_grad():
                            pw_ = torch.softmax(ho_["win"].detach(), -1)
                            G_, M_, TM_ = head_.win_targets(pw_, b_wg[:, chunk], b_wb[:, chunk], HD_K, wgt)
                        ce_w = -(G_ * torch.log_softmax(ho_["win"], -1)).sum(-1)
                        wl_ = (ce_w * M_).sum() / M_.sum().clamp(min=1.0)
                        loss = loss + a.head_win * wl_
                    if epoch == 0:
                        with torch.no_grad():
                            hd_acc[0] += float(wt_.sum())
                            hd_acc[1] += float((ho_["plan"].norm(dim=-1) * wt_).sum())
                            hd_acc[2] += float(hv_)
                            hd_acc[3] += 1.0
                            if HD_WG >= 0:                                # (loss and calibration: the true bands' ticks only)
                                te_ = TM_.float() * wt_
                                hd_acc[4] += float((ce_w * te_).sum())
                                hd_acc[5] += float((M_ > 0).float().sum())
                                hd_acc[6] += float(te_.sum())
                                hd_acc[7] += float(((pw_ * G_).sum(-1) * te_).sum())
                                hd_acc[8] += float(((pw_.argmax(-1) == G_.argmax(-1)).float() * te_).sum())
                                hd_acc[15] += float((pw_.max(-1).values * te_).sum())
                            ir_ = lv * wgt                                # the frames his intention was read
                            ta_c = ho_["tadd"] - ho_["tadd"].mean(-1, keepdim=True)
                            hi_c = ho_["hand_int"] - ho_["hand_int"].mean(-1, keepdim=True)
                            hd_acc[9] += float((ta_c.norm(dim=-1) * ir_).sum())
                            hd_acc[10] += float((hi_c.norm(dim=-1) * ir_).sum())
                            hd_acc[11] += float(ir_.sum())
                ci_ = hchunk(chunk)
                ay_, am_, ac_ = hsel(AUX_Y, 1, chunk, ci_).float(), hsel(AUX_M, 1, chunk, ci_), hsel(AUX_C, 1, chunk, ci_).long()
                hx_ = (a.aux_trunk * hs_all + (1.0 - a.aux_trunk) * hs_all.detach())   # (as --teach-trunk)
                wa_ = wgt                                            # (the learner's frames; --aux-tail: the rollout before's last frames in front)
                if AUX_TWN:
                    hx_ = torch.cat([hsel(AUX_TH, 1, chunk, ci_).float(), hx_])
                    wa_ = torch.cat([hsel(AUX_TWG, 1, chunk, ci_), wgt])
                wm_ = am_.float() * wa_[..., None]                   # a label is there, on the learner's frames
                wn_ = wm_.sum((0, 1)).clamp(min=1.0)
                o_fi = aux_o("fight", hx_)
                e_pl = aux_o("place", hx_) - ay_[..., 0:3]
                e_ap = aux_o("appear", hx_) - ay_[..., 3:5]
                e_sd = e_ap[..., 0] - 4.0 * torch.round(e_ap[..., 0] / 4.0)      # sideways the short way round (a whole turn is 4 x 90)
                ce_ = nn.functional.cross_entropy(o_fi[..., :3].reshape(-1, 3), ac_.reshape(-1), reduction="none").view(ac_.shape)
                e_dm = o_fi[..., 3] - ay_[..., 5]
                e_it = aux_o("items", hx_) - ay_[..., 6:8]
                al_ = dict(place=(e_pl.pow(2).sum(-1) * wm_[..., 0]).sum() / wn_[0],
                           appear=((e_sd.pow(2) + e_ap[..., 1].pow(2)) * wm_[..., 1]).sum() / wn_[1],
                           fight=(ce_ * wm_[..., 2]).sum() / wn_[2] + (e_dm.pow(2) * wm_[..., 3]).sum() / wn_[3],
                           items=(e_it[..., 0].pow(2) * wm_[..., 4]).sum() / wn_[4] + (e_it[..., 1].pow(2) * wm_[..., 5]).sum() / wn_[5])
                if AUX_Q:                                            # (2026-10-12) what the enemy goes for, how strong he is, who takes the big items
                    ak_ = hsel(AUX_K, 1, chunk, ci_).long()
                    wk_ = hsel(AUX_KM, 1, chunk, ci_).float() * wa_[..., None]        # a label is there, on the learner's frames
                    wkn_ = wk_.sum((0, 1)).clamp(min=1.0)
                    og_ = {h_: aux_o(h_, hx_) for h_ in AUX_Q}
                    cg_ = {}                                         # label j: its outputs, its loss frame by frame, the true answer
                    for j_, (h_, lo_, hi_) in enumerate(AUX_KO):
                        if h_ in og_:
                            o_, y_ = og_[h_][..., lo_:hi_], ak_[..., j_].clamp(max=hi_ - lo_ - 1)
                            cg_[j_] = (o_, nn.functional.cross_entropy(o_.reshape(-1, hi_ - lo_), y_.reshape(-1), reduction="none").view(y_.shape), y_)
                    for h_ in AUX_Q:
                        al_[h_] = sum((cg_[j_][1] * wk_[..., j_]).sum() / wkn_[j_] for j_ in range(5) if AUX_KO[j_][0] == h_)
                if "near" in AUX_Q:                                  # (near) two answers over the intentions: now, later
                    an_ = hsel(AUX_N, 1, chunk, ci_).long().clamp(max=AUX_NN["target"] - 1)
                    wr_ = hsel(AUX_NM, 1, chunk, ci_).float() * wa_[..., None]
                    wrn_ = wr_.sum((0, 1)).clamp(min=1.0)
                    on_ = og_["near"].view(og_["near"].shape[0], og_["near"].shape[1], 2, AUX_NN["target"])
                    cn_ = nn.functional.cross_entropy(on_.reshape(-1, AUX_NN["target"]), an_.reshape(-1), reduction="none").view(an_.shape)
                    al_["near"] = (cn_[..., 0] * wr_[..., 0]).sum() / wrn_[0] + (cn_[..., 1] * wr_[..., 1]).sum() / wrn_[1]
                loss = loss + aux_w * sum(al_[k_] for k_ in AUX_HEADS)
                if epoch == 0:                                       # his errors on frames this update has not yet learnt from
                    with torch.no_grad():
                        mv_ = torch.stack([e_pl.pow(2).sum(-1), e_pl.norm(dim=-1) * 1500.0, ay_[..., 0:3].norm(dim=-1) * 1500.0,
                                           e_sd.pow(2) + e_ap[..., 1].pow(2), e_sd.abs() * 90.0, e_ap[..., 1].abs() * 90.0,
                                           ay_[..., 3].abs() * 90.0, ay_[..., 4].abs() * 90.0,
                                           ce_, (o_fi[..., :3].argmax(-1) == ac_).float(), (ac_ == 0).float(), (ac_ == 1).float(), (ac_ == 2).float(),
                                           e_dm.pow(2), e_dm.abs() * 100.0, ay_[..., 5].abs() * 100.0,
                                           e_it[..., 0].pow(2), e_it[..., 0].abs() * 40.0, ay_[..., 6].abs() * 40.0,
                                           e_it[..., 1].pow(2), e_it[..., 1].abs() * 40.0, ay_[..., 7].abs() * 40.0], -1)
                        ax_s += HC_((mv_ * wm_[..., AUX_MI]).sum((0, 1)).double())
                        ax_n += HC_(wm_.sum((0, 1)).double())
                        ax_w += FV_(wgt.sum())
                        bl_ = hsel(AUX_BL, 1, chunk, ci_)
                        wp_ = wm_[AUX_TWN:, :, 0]
                        tr_ = ay_[AUX_TWN:, :, 0:3] * 1500.0
                        hd_ = e_pl[AUX_TWN:].norm(dim=-1) * 1500.0
                        ok_ = bl_[..., 0] > 0.5
                        be_ = torch.where(ok_, (bl_[..., 1:4] * 1500.0 - tr_).norm(dim=-1), tr_.norm(dim=-1))
                        bd_ = torch.full(ok_.shape, 3, dtype=torch.long, device=dev)
                        bd_.masked_fill_(bl_[..., 4] < 0.99999, 2)
                        bd_.masked_fill_(bl_[..., 4] * AUX_BEL_AGE < 2.0, 1)
                        bd_.masked_fill_(~ok_, 0)
                        for b_ in range(4):
                            w_ = wp_ * (bd_ == b_).float()
                            mb_s[b_] += HC_(torch.stack([w_.sum(), (hd_ * w_).sum(), (be_ * w_).sum(), ((hd_ < be_).float() * w_).sum()]).double())
                        if AUX_Q:
                            for j_, (o_, c_, y_) in cg_.items():
                                r_ = (o_.argmax(-1) == y_).float()
                                gx_s[j_] += FV_((c_ * wk_[..., j_]).sum())
                                gx_s[5 + j_] += FV_((r_ * wk_[..., j_]).sum())
                                gx_h[j_] += BC_(y_.reshape(-1), wk_[..., j_].reshape(-1).double(), AUX_KN[j_])
                                if j_ == 0:                          # ... the target on the frames the enemy is not in view
                                    gx_s[10] += FV_((r_ * wk_[..., 5]).sum())
                                    gx_h[5] += BC_(y_.reshape(-1), wk_[..., 5].reshape(-1).double(), AUX_KN[5])
                            gx_n += HC_(wk_.sum((0, 1)).double())
                            if "near" in AUX_Q:
                                rn_ = (on_.argmax(-1) == an_).float()        # [T, players, 2]
                                for j_ in range(4):                          # now, later; the same with the enemy not in view
                                    nx_s[2 + j_] += FV_((rn_[..., j_ % 2] * wr_[..., j_]).sum())
                                    nx_h[j_] += BC_(an_[..., j_ % 2].reshape(-1), wr_[..., j_].reshape(-1).double(), AUX_NN["target"])
                                nx_s[0] += FV_((cn_[..., 0] * wr_[..., 0]).sum())
                                nx_s[1] += FV_((cn_[..., 1] * wr_[..., 1]).sum())
                                nx_n += HC_(wr_.sum((0, 1)).double())
                if BTOK and BTOK_ISO is None and BEL and torch.is_tensor(loss) and loss.requires_grad:   # (v0.4.1) the proof, every update: the
                    bp_ = [(n_, p_) for n_, p_ in pol.named_parameters() if n_.startswith(BRAIN_PFX) and p_.requires_grad]      # game's losses
                    gb_ = torch.autograd.grad(loss, [p_ for _, p_ in bp_], allow_unused=True, retain_graph=True) if bp_ else ()               # reach no weight
                    br_ = [n_ for (n_, _), g_ in zip(bp_, gb_) if g_ is not None and float(g_.abs().sum()) != 0.0]            # of the brain
                    BTOK_ISO = dict(brain_params=len(bp_), brain_reached=len(br_), gate=BTG_R)
                    assert not br_, "the game's losses reached the brain: {}".format(br_[:5])
                    ISO_CACHE["btok"] = BTOK_ISO
                    gb_ = None
                if trk_w > 0 and BEL and not False:               # (--belief, v0.4.0 A) the readout's lesson on the belief's state at its
                    ci_ = hchunk(chunk)                                  # ticks, re-run from the rollout's start over the same inputs; nothing of
                    ty_ = hsel(TRK_Y, 1, chunk, ci_).float()             # the policy is in its graph (the inputs are numbers, not outputs)
                    tm_ = hsel(TRK_M, 1, chunk, ci_).float() * wgt.index_select(0, TRK_TFD)
                    lay_ = gru_layout(belief_.tick_resets(DN_H[:, ci_], BK)[1], dev)
                    with _amp_ctx():
                        bs_ = belief_.seq(pol.belief, XS_[0], b_done[:, chunk], BS0[chunk], BK,
                                          gru_fn=(lambda c_, e_, h_, d_: gru_seq(c_, e_, h_, d_, lay=lay_)))
                    bs_ = bs_.float()
                    tl_, tp_ = track_.loss(pol.track(bs_), ty_, TRK_PARTS, tm_)
                    if ah_w > 0:                                         # (--ahead) on the same state and ticks (the learner's frames)
                        ay_ = tuple(hsel(y_, 1, chunk, ci_) for y_ in AH_Y)
                        am_ = wgt.index_select(0, TRK_TFD)
                        ao_ = pol.ahead(bs_)
                        al_, ap_, an_ = ahead_.loss(ao_, AH_L, ay_, AH_PARTS, am_)
                        tl_ = tl_ + (ah_w / trk_w) * al_
                        if epoch == 0:
                            with torch.no_grad():
                                ah_acc += HC_(torch.cat([ap_ * an_.clamp(min=1.0), an_, ahead_.errors(ao_, ay_, am_) * an_[0], an_[0:1]]).double())
                    if ps_w > 0:                                         # (1.7) the brain's pass lesson: on its state at each keep reading (the tick
                        bsk_ = torch.cat([BS0[chunk][None].to(bs_.dtype), bs_[:-1]], 0)    # before it; the rollout's start for the first) and
                        xo_ = HO2_[0]["xo"] if HO2_[0] is not None and HO2_[0].get("xo") is not None else hsel(B_X, 1, chunk, ci_).float()
                        py_ = hsel(PASS_Y, 1, chunk, ci_).float()        # the stored candidates; their truth; valid candidates of the learner's frames
                        pm_ = hsel(PASS_M, 1, chunk, ci_).float() * xo_[..., head2_.CMB_VALID:head2_.CMB_VALID + 1] * \
                            wgt.index_select(0, torch.arange(0, T, BK, device=dev))[..., None, None]
                        plo_ = pol.passr(bsk_, xo_)
                        pl_, pn_ = passodds_.loss(plo_, py_, pm_)
                        tl_ = tl_ + (ps_w / trk_w) * pl_
                        if epoch == 0:
                            with torch.no_grad():
                                pp_ = torch.sigmoid(plo_)
                                CMB_ACC[10] += (pl_ * pn_).double()
                                CMB_ACC[11] += pn_.double()
                                CMB_ACC[12] += (((pp_ - py_) ** 2) * pm_).sum().double()
                                CMB_ACC[13] += (py_ * pm_).sum().double()
                    if trz_w > 0:                                        # (--track-z) the second part's lesson on the same state and frames
                        zl_, zp_ = trz_.loss(pol.trackz(bs_), hsel(TRZ_Y, 1, chunk, ci_).float(), TRZ_PARTS, tm_)
                        tl_ = tl_ + (trz_w / trk_w) * zl_                # (so that trk_w * tl_ is both lessons)
                        if epoch == 0:
                            with torch.no_grad():
                                tz_acc += HC_(torch.cat([zp_ * tm_.sum(), tm_.sum()[None]]).double())
                    if BEL_ISO is None:                                  # (the proof, every update: the lesson alone reaches no weight of the policy)
                        nm_ = [n_ for n_, p_ in pol.named_parameters() if p_.requires_grad]
                        gr_ = torch.autograd.grad(trk_w * tl_, [p_ for _, p_ in pol.named_parameters() if p_.requires_grad],
                                                  allow_unused=True, retain_graph=True)
                        pr_ = [n_ for n_, g_ in zip(nm_, gr_) if not n_.startswith(BRAIN_PFX) and g_ is not None
                               and float(g_.abs().sum()) != 0.0]
                        bn_ = [float(g_.norm()) for n_, g_ in zip(nm_, gr_) if n_.startswith("belief.") and g_ is not None]
                        tn_ = [float(g_.norm()) for n_, g_ in zip(nm_, gr_) if n_.startswith(("track.", "trackz.")) and g_ is not None]
                        BEL_ISO = dict(policy_params=sum(not n_.startswith(BRAIN_PFX) for n_ in nm_), policy_reached=len(pr_),
                                       belief_grad=round(float(np.sqrt(np.sum(np.square(bn_)))), 6) if bn_ else 0.0,
                                       track_grad=round(float(np.sqrt(np.sum(np.square(tn_)))), 6) if tn_ else 0.0)
                        assert not pr_, "the belief's lesson reached the policy's weights: {}".format(pr_[:5])
                        if trz_w > 0:
                            BEL_ISO["trackz_grad"] = round(float(np.sqrt(sum(float(g_.norm()) ** 2 for n_, g_ in zip(nm_, gr_)
                                                                                 if n_.startswith("trackz.") and g_ is not None))), 6)
                        ISO_CACHE["bel"] = BEL_ISO
                        gr_ = None
                    loss = loss + trk_w * tl_
                    if epoch == 0:
                        with torch.no_grad():
                            n_ = tm_.sum()
                            tk_acc += HC_(torch.cat([tp_ * n_, n_[None]]).double())
                elif trk_w > 0 and not False:                     # (--track) the readout's lesson: the enemy as the truth has him
                    ci_ = hchunk(chunk)
                    ty_ = hsel(TRK_Y, 1, chunk, ci_).float()
                    tm_ = hsel(TRK_M, 1, chunk, ci_).float() * wgt       # (a duel's game, both alive, the learner's frames)
                    hx_ = (a.track_trunk * hs_all + (1.0 - a.track_trunk) * hs_all.detach())
                    tl_, tp_ = track_.loss(pol.track(hx_.float()), ty_, TRK_PARTS, tm_)
                    loss = loss + trk_w * tl_
                    if epoch == 0:
                        with torch.no_grad():
                            n_ = tm_.sum()
                            tk_acc += HC_(torch.cat([tp_ * n_, n_[None]]).double())
                if kick > 0 and not False:                            # imitate the movement teacher in movement rounds
                    tl = b_teach[:, chunk]
                    tm = (tl[..., 0] >= 0).float() * wgt
                    lt = sum(dstm[j].log_prob(tl[..., j].clamp(min=0)) * (tl[..., j] >= 0).float() for j in range(4))   # (a head can go unlabelled)
                    kick_l = -(lt * tm).sum() / tm.sum().clamp(min=1.0)
                    loss = loss + kick * kick_l
                if wk > 0 and not False:                              # the weapon key leans on the weapon rule (rockets close, ...)
                    wl_ = b_teach[:, chunk][..., 4]
                    wm_ = (wl_ >= 0).float() * wgt
                    wk_l = -(dst[6].log_prob(wl_.clamp(min=0)) * wm_).sum() / wm_.sum().clamp(min=1.0)
                    loss = loss + wk * wk_l
                if ik > 0 and not False:                              # the intention head leans on the item rule at first
                    it_ = b_iteach[:, chunk]
                    im_ = b_live[:, chunk] * wgt * (it_ >= 0).float()    # (TARGETS: a negative label: the rule names no item, the lesson is silent)
                    lpi_ = dst[I_HEAD].log_prob(it_.clamp(min=0))
                    out_ = dst[I_HEAD].probs[..., EN_I]       # the enemy as a target is not the item rule's to judge,
                    pl_ = dst[I_HEAD].probs[..., TG_I[0]:TG_I[1]].sum(-1)
                    out_ = pl_ if out_ is None else out_ + pl_
                    if out_ is not None:
                        lpi_ = lpi_ - torch.log1p(-out_.clamp(max=0.999))
                    ik_l = -(lpi_ * im_).sum() / im_.sum().clamp(min=1.0)
                    loss = loss + ik * ik_l
                if True and (lt_w > 0 or epoch == 0) and not False:               # (--legs-teach) his own movement outputs toward what his legs chose
                    L_ = b_lab[:, chunk].long()
                    lm_ = (L_[..., 0] >= 0).float() * wgt                # a label is there, on the learner's frames
                    lms_ = [lm_ * dc, lm_ * dc, lm_ * dc, lm_]           # the keys on the frames his hand reads them, the view's turn on every one
                    lj_ = [L_[..., j].clamp(min=0) for j in range(4)]
                    if epoch == 0:                                       # how near he is, on frames this update has not yet learnt from
                        with torch.no_grad():
                            hd_ = (L_[..., 4] > 0).float()
                            for j in range(4):
                                lpj_ = ds[j].log_prob(lj_[j])
                                hit_ = (ds[j].logits.argmax(-1) == lj_[j]).float()
                                lt_acc[j] += torch.stack([lms_[j].sum(), (-lpj_ * lms_[j]).sum(), (hit_ * lms_[j]).sum(), (lpj_.exp() * lms_[j]).sum(),
                                                          (lms_[j] * hd_).sum(), (hit_ * lms_[j] * hd_).sum()]).double()
                            lt_fr += torch.stack([wgt.sum(), lm_.sum(), (lm_ * hd_).sum()]).double()
                if True and b_rj is not None and (rj_w > 0 or epoch == 0) and not False:    # (--rj-teach) "jump and fire now" on the frames labelled
                    yr_ = (b_rj[:, chunk] > 0).float() * wgt             # a label, on the learner's frames (zeros elsewhere: no sync with the card)
                    Av_, Af_ = A[..., V_HEAD], A[..., FIRE_HEAD]
                    mj_ = yr_ * (1.0 if hm[V_HEAD] is None else hm[V_HEAD])          # the jump: where his vertical key's jump was read
                    mj_ = mj_ * (Av_ != 4).float()
                    mf_ = yr_ * (1.0 if hm[FIRE_HEAD] is None else hm[FIRE_HEAD])    # the trigger: where it counts
                    one_ = torch.ones_like(Av_)
                    if rj_w > 0:
                        tr_ = a.rj_teach_trunk                       # (as --teach-trunk: the two outputs, the shared layers held back)
                        dsr_ = ds if tr_ >= 1.0 else dists(pi_t(tr_ * hs_all + (1.0 - tr_) * hs_all.detach()))
                        rj_l = (-(dsr_[V_HEAD].log_prob(one_) * mj_).sum() / mj_.sum().clamp(min=1.0)
                                - (dsr_[FIRE_HEAD].log_prob(one_) * mf_).sum() / mf_.sum().clamp(min=1.0))
                        loss = loss + rj_w * rj_l
                    if epoch == 0:                                   # how near he is, on frames this update has not yet learnt from
                        with torch.no_grad():
                            pj_ = ds[V_HEAD].log_prob(one_)
                            pf_ = ds[FIRE_HEAD].log_prob(one_)
                            rj_acc += torch.stack([yr_.sum(), mj_.sum(), (pj_.exp() * mj_).sum(), ((Av_ == 1).float() * mj_).sum(), (-pj_ * mj_).sum(),
                                                   mf_.sum(), (pf_.exp() * mf_).sum(), ((Af_ == 1).float() * mf_).sum(), (-pf_ * mf_).sum(),
                                                   ((Av_ == 1).float() * (Af_ == 1).float() * mj_ * mf_).sum(), (mj_ * mf_).sum(),
                                                   torch.zeros((), device=yr_.device)]).double()
                if CGAZ_SEED_V[0] > 0.0 and B_RCEF is not None:          # (2.5b) Closed-form bg_pmove Circle-Jump + CGaz seed on open rd==3 runways
                    _cg_idx, _cg_idx_cpu, _cg_turn, _cg_zero = get_cg_spec()
                    _rd3_m = (B_RCEF[:, chunk] > 0.5) & (b_w[:, chunk] > 0)
                    if B_RCRF is not None:
                        _rd3_m = _rd3_m & (B_RCRF[:, chunk] < 0.5)
                    if bool(_rd3_m.any()):
                        _x_cg = XS_[0][..., _cg_idx] if XS_[0] is not None else (
                            hsel(b_obs[..., _cg_idx_cpu], 0, chunk).transpose(0, 1))
                        _raw = _x_cg.float() * _obs_sd_t[_cg_idx] + _obs_mu_t[_cg_idx]
                        _m25bg = float(getattr(E_, "MOVE25B_G", 1.0))
                        _tfwd, _tlft = _raw[..., 4], _raw[..., 5]
                        _cg_m = _rd3_m & (_tfwd > 0.82) & (_raw[..., 11] > 0.35) & (_raw[..., 9] < 0.5)
                        if bool(_cg_m.any()):
                            _gnd = _raw[..., 10] > 0.5
                            _spd = _raw[..., 6] * 320.0 + 320.0
                            _ang = torch.atan2(_tlft, _tfwd)
                            _ang_d = torch.rad2deg(_ang)
                            _j_arm = _raw[..., 7] > 0.5
                            _njump = _raw[..., 8] > 0.5
                            _t0 = torch.full_like(_spd, 2, dtype=torch.long)
                            _t1_cj = torch.where(_ang <= 0.0, 0, 2)
                            _t1_ld = torch.where(_tlft >= 0.0, 0, 2)
                            _deg_cj = torch.clamp(_ang_d * 0.45, -10.0, 10.0)
                            _j_cj = _j_arm & ((_spd >= 340.0) | _njump | (_ang_d.abs() < 18.0))
                            _t2_cj = torch.where(_j_cj, 1, 0)
                            _t2_ld = torch.where(_j_arm, 1, 0)
                            _d_wa = torch.atan2(_raw[..., 0], _raw[..., 1])
                            _d_wd = torch.atan2(_raw[..., 2], _raw[..., 3])
                            _use_wa = torch.where(_tlft > 0.14, True, torch.where(_tlft < -0.14, False, _d_wa.abs() <= _d_wd.abs()))
                            _t1_air = torch.where(_use_wa, 0, 2)
                            _deg_air = torch.clamp(torch.rad2deg(torch.where(_use_wa, _d_wa, _d_wd)) * 0.55, -12.0, 12.0)
                            _t1 = torch.where(_gnd, torch.where(_spd < 355.0, _t1_cj, _t1_ld), _t1_air)
                            _t2 = torch.where(_gnd, torch.where(_spd < 355.0, _t2_cj, _t2_ld), torch.zeros_like(_t2_cj))
                            _deg_t = torch.where(_gnd, torch.where(_spd < 355.0, _deg_cj, torch.zeros_like(_ang_d)), _deg_air)
                            _t3 = (_deg_t[..., None] - _cg_turn).abs().argmin(-1)
                            _cg_mf = _cg_m.float()
                            _cg_ms = _cg_mf.sum().clamp(min=1.0)
                            _ce0 = -(torch.log_softmax(ds[0].logits, -1).gather(-1, _t0[..., None]).squeeze(-1) * _cg_mf).sum() / _cg_ms
                            _ce1 = -(torch.log_softmax(ds[1].logits, -1).gather(-1, _t1[..., None]).squeeze(-1) * _cg_mf).sum() / _cg_ms
                            _ce2 = -(torch.log_softmax(ds[2].logits, -1).gather(-1, _t2[..., None]).squeeze(-1) * _cg_mf).sum() / _cg_ms
                            _ce3 = -(torch.log_softmax(ds[3].logits, -1).gather(-1, _t3[..., None]).squeeze(-1) * _cg_mf).sum() / _cg_ms
                            _cg_l = 0.25 * (_ce0 + _ce1 + _ce2 + _ce3)
                            loss = loss + CGAZ_SEED_V[0] * _cg_l
                            if epoch == 0:
                                S1_ACC[2] += FV_(_cg_l.detach())
                                S1_ACC[3] += 1
                                S1_ACC[5] += int(_cg_m.sum().item())
                opt.zero_grad()
                if RDR_OPT is not None:                                  # (2.2e) the drill's vector is not in opt: its gradient cleared here
                    pol.rdr_emb.grad = None
                if W24_OPT is not None:                                  # (2.4a) weapon timing embedding is not in opt: its gradient cleared here
                    W24_OPT.zero_grad(set_to_none=True)
                if VR_OPT is not None:                                   # (2.3b) the race's value is not in opt: its gradient cleared here
                    VR_OPT.zero_grad(set_to_none=True)
                if VW_[1] > 0 and epoch in (0, 2):                       # (--value-warm) the value loss, recorded while a warm-up is set
                    j_ = 0 if epoch == 0 else 2                          # (the first pass's and the last's, on the same frames)
                    VL_ACC[j_] = vl.detach() if VL_ACC[j_] is None else VL_ACC[j_] + vl.detach()
                    VL_ACC[j_ + 1] += 1
                if VW_ON:                                                # (v0.6.1, --value-warm) the value loss alone, the value outputs only:
                    loss = 0.5 * vl                                      # every other tensor's gradient is None (no step, no Adam moment)
                loss.backward()
                if VW_ON:
                    for g_ in opt.param_groups:
                        for p_ in g_["params"]:
                            if id(p_) not in VW_IDS:
                                p_.grad = None
                    nn.utils.clip_grad_norm_(VW_PS, 0.5)
                _ckw = {}
                H2GR_ = None
                if H2 and not False:                              # (--head2) its gradient clipped on its own and kept out of the rest's clip
                    _has_kl = (bool(B_KL[:, chunk].any())) if KEEP else True
                    if KEEP and not _has_kl:                             # (1.7a) a piece where the keep choice decided nothing: no gradient of its
                        for p_ in pol.head2.keep.parameters():           # own (its zeros in the clip's sum moved the rest by rounding: share 0 is
                            p_.grad = None                               # 1.6a's learning to the bit)
                    _has_ol = (bool(B_OL[:, chunk].any())) if CMB else True
                    if CMB and not _has_ol:                              # (1.7) so the order's kind where it was asked at no reading, and its
                        for n_, p_ in pol.head2.named_parameters():      # pointer too where nothing added it to the targets or the way
                            if n_.startswith("ok_") or (n_.startswith("op_") and not float(pol.head2.padd) > 0):
                                p_.grad = None
                    if FIRE and not float(pol.head2.fadd) > 0:           # (1.7) and the fire push at add 0
                        for p_ in pol.head2.fsc.parameters():
                            p_.grad = None
                    if H2FZ is not None:                                 # (2.2b restart) the held parameters: no gradient (no step, no moment)
                        H2FZ.drop_grads()
                    _h2_clip_ps = list(pol.head2.parameters())
                    h2_acc[7] += nn.utils.clip_grad_norm_(_h2_clip_ps, 0.5, **_ckw).detach().double()
                    h2_acc[8] += 1.0
                    H2GR_ = [p_.grad for p_ in pol.head2.parameters()]
                    for p_ in pol.head2.parameters():
                        p_.grad = None
                W24GR_ = None
                _w24_m = (pol.w24_mot if W24_MOTOR else pol.w24_emb) if W24_OPT is not None else None
                if _w24_m is not None and any(p_.grad is not None for p_ in _w24_m.parameters()):   # (2.4a/2.4e) clipped on its own, out of main pol clip
                    _w24_gn = nn.utils.clip_grad_norm_(_w24_m.parameters(), 0.5, **_ckw)
                    W24GR_ = [p_.grad for p_ in _w24_m.parameters()]
                    for p_ in _w24_m.parameters():
                        p_.grad = None
                VIAGR_ = None
                if True and not LEGS_SAID:                # (LEGS_IN, stage a) said once: the frozen branch takes no gradient
                    LEGS_SAID.append(sum(int(p_.grad is not None and bool(p_.grad.abs().sum() > 0)) for p_ in pol.legs.parameters()))
                    print("legs inside: the first backward reached {} of the branch's {} tensors ({})".format(
                        LEGS_SAID[0], len(list(pol.legs.parameters())), "learning: all"), flush=True)
                ll_acc[6] += FV_(nn.utils.clip_grad_norm_(pol.legs.parameters(), 0.5, **_ckw))    # rest's step is as without it
                ll_acc[7] += 1.0
                if HEADL:                                                # (--head) the head's gradient is clipped on its own: the rest's
                    hd_acc[12] += float(nn.utils.clip_grad_norm_(pol.head.parameters(), 0.5, **_ckw))       # step is as without it
                    hd_acc[13] += 1.0
                if UNI_ON:                                               # (--legs-feat, --legs-guide) their gradient clipped on its own: the
                    nn.utils.clip_grad_norm_([p_ for n_, p_ in pol.named_parameters() if n_.startswith(UNI_PFX)], 0.5, **_ckw)    # rest's step is as without them
                if TRK:                                                  # (--track) the readout's gradient clipped on its own: the rest's
                    nn.utils.clip_grad_norm_(pol.track.parameters(), 0.5, **_ckw)    # step is as without it
                if BEL:                                                  # (--belief) the belief's on its own, as the readout's
                    nn.utils.clip_grad_norm_(pol.belief.parameters(), 0.5, **_ckw)
                if TRZ:                                                  # (--track-z) the second part's on its own
                    nn.utils.clip_grad_norm_(pol.trackz.parameters(), 0.5, **_ckw)
                if AH:                                                   # (--ahead) on its own, as the readout's
                    nn.utils.clip_grad_norm_(pol.ahead.parameters(), 0.5, **_ckw)
                if PASS:                                                 # (1.7) the brain's pass readout: on its own, as the other readouts
                    nn.utils.clip_grad_norm_(pol.passr.parameters(), 0.5, **_ckw)
                _main_excl = ("w24_mot.",)
                _main_ps = [p_ for n_, p_ in pol.named_parameters()
                            if not n_.startswith(_main_excl)
                            and not (True and n_.startswith("aux."))
                            and not (UNI_ON and n_.startswith(UNI_PFX))
                            and not (True and n_.startswith("legs."))
                            and not (HEADL and n_.startswith("head."))
                            and not ((True or True or HEADL or UNI_ON or TRK) and n_.startswith(BRAIN_PFX))]
                nn.utils.clip_grad_norm_(_main_ps, 0.5, **_ckw)
                nn.utils.clip_grad_norm_(pol.aux.parameters(), 0.5, **_ckw)
                if H2GR_ is not None and not VW_ON and not False:   # (--head2) its gradient back for the step
                    for p_, g_ in zip(pol.head2.parameters(), H2GR_):
                        p_.grad = g_
                opt.step()
                if RDR_OPT is not None and pol.rdr_emb.grad is not None and not VW_ON:   # (2.2e) the drill's vector: a step at the hands' rate
                    if RDR_ACC is not None:
                        RDR_ACC[0] += float(pol.rdr_emb.grad.norm())
                        RDR_ACC[1] += 1.0
                    for g_ in RDR_OPT.param_groups:
                        g_["lr"] = opt.param_groups[0]["lr"]
                    RDR_OPT.step()
                    pol.rdr_emb.grad = None
                if W24_OPT is not None and not VW_ON:                    # (2.4a/2.4e) weapon timing: a step at the hands' rate + H2_L2 decay
                    _w24_m = pol.w24_mot if W24_MOTOR else pol.w24_emb
                    if W24GR_ is not None:
                        for p_, g_ in zip(_w24_m.parameters(), W24GR_):
                            p_.grad = g_
                        if any(p_.grad is not None for p_ in _w24_m.parameters()):
                            _w24_gn_r = torch.stack([p_.grad.detach().norm().double().pow(2) for p_ in _w24_m.parameters() if p_.grad is not None]).sum().sqrt()
                            W24_ACC[0] += float(_w24_gn_r)
                            W24_ACC[1] += 1.0
                            for g_ in W24_OPT.param_groups:
                                g_["lr"] = opt.param_groups[0]["lr"]
                            W24_OPT.step()
                    W24_OPT.zero_grad(set_to_none=True)
                    if H2_L2_[0] > 0 and W24G_R > 0:
                        with torch.no_grad():
                            _w24_mult = float(a.via_l2_mult) if W24_MOTOR else 1.0
                            for p_ in _w24_m.parameters():
                                p_.mul_(1.0 - float(opt.param_groups[0]["lr"]) * float(H2_L2_[0]) * _w24_mult)
                if VR_OPT is not None and pol.vr.weight.grad is not None and not VW_ON:   # (2.3b) the race's value: a step at the hands' rate
                    if VR_ACC is not None:
                        VR_ACC[0] += float(pol.vr.weight.grad.norm())
                        VR_ACC[1] += 1.0
                    for g_ in VR_OPT.param_groups:
                        g_["lr"] = opt.param_groups[0]["lr"]
                    VR_OPT.step()
                    VR_OPT.zero_grad(set_to_none=True)
                if H2ADD and H2_L2_[0] > 0:                          # (--head2-l2, 1.3b) decoupled weight decay (AdamW's L2) on both parts'
                    with torch.no_grad():                            # own weights, one coefficient: the hands' 17 target rows and the head's
                        n2_ = int(H2L["n_target"])                   # target layer shrink by lr x wd a step. (An L2 in the loss went through
                        pol.pi.weight[HD_I0:HD_I0 + n2_] *= 1.0 - opt.param_groups[0]["lr"] * H2_L2_[0]    # Adam's scaling: the rows' size
                        if H2FZ is None or not H2FZ.frozen("target.weight"):    # (2.2b restart: not while held)
                            pol.head2.target.weight *= 1.0 - group_lr("h2") * H2_L2_[0]                 # 22 -> 14 in one update, dry run 4;
                        #                                              1.7: the head's group's rate by name, 1.6a's last group was the weapon part's at the same rate)
                if WPN and H2_L2_[0] > 0:                            # (1.5a, D) the same on the weapon key's two parts: the hands' rows and
                    with torch.no_grad():                            # the head's weapon scores (the owner's one coefficient for both, 11-03)
                        pol.pi.weight[HAND_O:HAND_O + HAND_D] *= 1.0 - opt.param_groups[0]["lr"] * H2_L2_[0]
                        if H2FZ is None or not H2FZ.frozen("wsc.weight"):       # (2.2b restart: the hands' rows keep their decay)
                            pol.head2.wsc.weight *= 1.0 - group_lr("wpn") * H2_L2_[0]
                if FIRE and H2_L2_[0] > 0 and FADD_V[0] > 0:         # (1.7, owner 11-05: a sum of two outputs is regularized) the same on the
                    with torch.no_grad():                            # fire key's two parts, the hands' rows and the head's push, once it is live
                        pol.pi.weight[FIRE_O:FIRE_O + 2] *= 1.0 - opt.param_groups[0]["lr"] * H2_L2_[0]
                        if H2FZ is None or not H2FZ.frozen("fsc.weight"):
                            pol.head2.fsc.weight *= 1.0 - group_lr("cmb") * H2_L2_[0]
                if CMB and H2_L2_[0] > 0 and PADD_V[0] > 0:          # (1.7) ... and on the pointer's scores added to the targets and the way
                    with torch.no_grad():                            # (its last layer), the way's rows, and the target rows where 1.3b's
                        if H2FZ is None or not H2FZ.frozen("op_v.weight"):
                            pol.head2.op_v.weight *= 1.0 - group_lr("cmb") * H2_L2_[0]      # decay above does not run
                        pol.pi.weight[HD_W0:HD_W0 + 3] *= 1.0 - opt.param_groups[0]["lr"] * H2_L2_[0]
                        if not H2ADD:
                            pol.pi.weight[HD_I0:HD_I0 + int(H2L["n_target"])] *= 1.0 - opt.param_groups[0]["lr"] * H2_L2_[0]
        if PIH and PLAN is not None and not PLAN_OFF[0] and R.get("plan_rows") is not None and not False:   # (2.1d) the slow plan's lesson on the learner's copy
            try:                                                         # (pol.head2.plan): its readouts BEFORE the lesson (held out), the lesson
                t_pl = time.time()                                       # (its own Adam and stream; with the pull, the decay of its last layer at
                pr_ = R["plan_rows"]                                     # the live H2_L2, rule 11), the loss after. Its gradient never comes from
                S_a, P_a, Y_a = pr_["S"].to(dev).float(), pr_["P"].to(dev).float(), pr_["Y"].to(dev).float()    # the main loss; the main
                H_a = pr_["H"].to(dev).long()                            # optimizer never steps it
                hz_p = {}
                for h_i in range(len(PLAN_L["horizons"])):
                    m_ = H_a == h_i
                    hz_p[int(PLAN_L["horizons"][h_i])] = slowplan_.readouts(PLAN, S_a[m_], P_a[m_], Y_a[m_], h_i)
                with PLAN_LOCK, torch.enable_grad():
                    if H2FZ is None or not H2FZ.own_adam_frozen("plan."):     # (2.2b restart) held: its readouts and loss, no lesson
                        slowplan_.learn(PLAN, PLAN_OPT, S_a, Y_a, H_a, epochs=2, mb=1024, gen=PLAN_GEN, clip=1.0, decay=H2_L2_[0])
                    loss_p = slowplan_.loss_of(PLAN, S_a, Y_a, H_a)
                for p_ in PLAN.parameters():                             # (nothing of its lesson left for any other clip or step)
                    p_.grad = None
                if PLAN_ST[0] is not None:
                    PLAN_ST[0] = dict(PLAN_ST[0], hz=hz_p, loss=round(loss_p, 5) if loss_p is not None else None,
                                      secs=round(time.time() - t_pl + float(pr_.get("secs") or 0.0), 3))
                S_a = P_a = Y_a = H_a = None
            except Exception:
                plan_fail()
        O22_ST[0] = {}
        try:
            FG_ST[0] = fg_learn(FGR, update)
        except Exception:                                            # (a failure stops the run: the fight network plays)
            raise
        if not O22_OFF[0] and PART_PASS not in O22_PARTOFF:
            try:
                fg_pass_learn(FGR, b_aux, b_done, T)
            except Exception:
                o22_fail()
        if (False or True) and not O22_OFF[0] and PART_TRK not in O22_PARTOFF and not False:   # (2.2a) the tracker: its rows scored, then learnt; the in-control split
            try:
                o22_tracker_learn(R)
            except Exception:
                o22_part(PART_TRK)
        CHK_[:] = [None, None]
        XL_[:] = [None, None]
        kl_sum, cf_sum, OVK_[0] = float(kl_sum), float(cf_sum), float(OVK_[0])
        klh = klh.cpu().numpy()
        ll_acc, ug_acc = ll_acc.cpu(), ug_acc.cpu()
        if torch.is_tensor(ug_first[0]):
            ug_first[0] = float(ug_first[0])
        if trk_w > 0:
            tk_acc = tk_acc.cpu()
        if trz_w > 0:
            tz_acc = tz_acc.cpu()
        ax_s, ax_n, ax_w = ax_s.cpu(), ax_n.cpu(), float(ax_w)
        mb_s = mb_s.cpu()
        if AUX_Q:
            gx_s, gx_n, gx_h = gx_s.cpu(), gx_n.cpu(), [x_.cpu() for x_ in gx_h]
            if "near" in AUX_Q:
                nx_s, nx_n, nx_h = nx_s.cpu(), nx_n.cpu(), [x_.cpu() for x_ in nx_h]
        if SLOW:                                                         # (--slow-mem) the rollout's ticks join the ring
            RING.push(SL_PEND)
            SL_PEND = []
        if RINGH is not None:                                            # (--head) the rollout's ticks join its ring
            RINGH.push(HD_PEND)
            HD_PEND = []
        FOD_REC = None
        if FOD_ON and not False:                                  # (--fight-odds) the labels of this rollout: of frames FIGHT_D rows back
            t_fod = time.time()
            fw_ = FOD_LIVE[0] * float(a.fight_odds) * (1.0)
            if FOD_B is not None:
                FOD_REC = fightodds_.record(fightodds_.learn(pol.fight, FOD_OPT, FOD_L, *FOD_B, lr=a.fight_lr * fw_, dev=dev, gen=FOD_GEN),
                                            fw_, FOD_L, ring_gb=FOD_RING[0].nbytes() / 1e9 if FOD_RING[0] is not None else None)
            else:
                FOD_REC = dict(w=round(float(fw_), 4), frames=0)        # (none yet: the first FIGHT_D rows of a process)
            FOD_REC["secs"] = round(time.time() - t_fod, 3)
            FOD_B = None
        SPR_REC = None
        if SPR_ON and not False:                                  # (--space-read) this rollout's kept rows against their frame's truth
            t_spr = time.time()
            sw_ = SPR_LIVE[0] * float(a.space_read) * (1.0)
            if SPR_B is not None:
                SPR_REC = spaceread_.record(spaceread_.learn(pol.space, SPR_OPT, SPR_L, *SPR_B, lr=a.space_lr * sw_, dev=dev, gen=SPR_GEN),
                                            sw_, SPR_L, ring_gb=SPR_RING[0].nbytes() / 1e9 if SPR_RING[0] is not None else None)
            else:
                SPR_REC = dict(w=round(float(sw_), 4), frames=0)
            SPR_REC["secs"] = round(time.time() - t_spr, 3)
            SPR_B = None
        MS_REC = APR_REC = BR_REC = STAY_REC = None
        KN_REC = SPW_REC = None
        INS_REC = None
        CTL_REC = None
        if CTL_ON and not False:                                  # (--control) the labels of this rollout: of frames CONTROL_D rows back
            t_ctl = time.time()
            cw_ = CTL_LIVE[0] * float(a.control) * (min(1.0, max(0.0, mins - CTL_T0) / a.control_warm))
            if CTL_B is not None:
                CTL_REC = control_.record(control_.learn(pol.control, CTL_OPT, CTL_L, *CTL_B, lr=a.control_lr * cw_, dev=dev, gen=CTL_GEN),
                                          cw_, CTL_L, ring_gb=CTL_RING[0].nbytes() / 1e9 if CTL_RING[0] is not None else None)
            else:
                CTL_REC = dict(w=round(float(cw_), 4), frames=0)        # (none yet: the first CONTROL_D rows of a process)
            CTL_REC["secs"] = round(time.time() - t_ctl, 3)
            CTL_B = None
        if H2HS_ON:                                                      # (2.4a) restore live dials on pol after update (save/next rollout consistency)
            with torch.no_grad():
                pol.head2.mix.fill_(1.0 - H2_HS[0])
                pol.head2.add.fill_(H2_HS[0])
            H2_M[0] = float(pol.head2.mix)
        elif H2:
            with torch.no_grad():
                pol.head2.mix.fill_(H2_M[0])
        if RF:
            pol.rfg3 = CF_G[0]
        if W24_ON:
            pol.w24_g = W24_GV[0]
        pol.legs_yaw_g = LEGS_YAW_G[0]
        pol.legs_yaw_gate = LEGS_YAW_GATE_G[0]
        pol.legs_look_fade = LEGS_LOOK_FADE_G[0]
        pol.turn_mid_g = TURN_MID_G[0]
        pol.legs_g, pol.door_g = LEGS_G_[0], DOOR_G_[0]                 # (3.1a; both 1 without --meld-body)
        pol.legs_smooth_m = LEGS_SMOOTH_M[0]
        pol.mid_bias_level = MID_BIAS_LEVEL_G[0]
        pol.unmap_fade = UNMAP_FADE_G[0]
        pol.legs_pos_yaw = LEGS_POS_YAW_G[0]
        pol.legs_soft_floor = LEGS_SOFT_FLOOR_G[0]
        R24_REC = None
        WV_REC = None
        if True and WV_B is not None and not False:              # (--win-value) the last rollout's states, learnt now (one rollout late)
            t_wv = time.time()
            wvw_ = WV_LIVE[0] * float(a.win_value) * (min(1.0, max(0.0, mins - WV_T0) / a.win_value_warm))
            td_ = wv_.learn(WV, WV_OPT, WV_L, WV_PREV[0], WV_B, lr=a.win_value_lr * wvw_, dev=dev, gen=WV_GEN)
            WV_REC = wv_.record(td_, WV_B["cal"], wvw_, WV_L, gb=(WV_B["X"].numel() * 2 / 1e9) if WV_B["X"] is not None else None)
            WV_REC["secs"] = round(time.time() - t_wv, 3)
            WV_PREV[0] = dict(WV_B, cal=None)
            WV_B = None
        MELD_REC = None
        t_end = time.time()
        total += T * N
        sim_min = T * DT_MIN * n_groups                                  # minutes of play, summed over the groups
        G = NP / n_groups                                                # mean players per group (for the per-player numbers)
        LG_ = np.atleast_1d(agg.get("legs", np.zeros(8)))              # (LEGS: the simulator's counters, see duel_env's stats)
        LR_ = np.atleast_1d(agg.get("legs_reads", np.zeros(2)))
        EN_ = np.atleast_1d(agg.get("en_frames", np.zeros(3)))
        HF_ = np.atleast_1d(agg.get("hold_frames", np.zeros(6)))
        rec = dict(update=update, steps=total, minutes=round(mins, 2), sps=int(total / (time.time() - t_start)),
                   lp_check=LP0[0], dials_played=dict(tmg=TMG_R, dtf=DTF_R), **({}),
                   fire_in_view=round(float(agg.get("fire_vis", 0) / max(1, agg.get("vis_frames_h", 0))), 3),
                   shot_cost_per_player_min=round(float(agg.get("shot_cost", 0.0) / max(1e-9, NP * T * DT_MIN)), 3),
                   shot_price=round(float(agg.get("shot_fac", 0.0) / max(1, agg.get("shot_n", 0))), 2),
                   armor_soaked_per_player_min=round(float(agg.get("soak", 0.0) / max(1e-9, NP * T * DT_MIN)), 1),
                   contest=dict(rounds=int(agg.get("contest_rounds", 0)),      # rounds begun as a race for a big item, and the
                                taken=round(float(agg.get("contest_taken", 0) / max(1, agg.get("contest_rounds", 0))), 2)),   # share a learner took it in
                   kl=round(kl_sum / max(1, kl_n), 5), clip_frac=round(cf_sum / max(1, kl_n), 4), lr=lr_now, lam=lam,
                   know=round(float(agg.get("know", 0.0) / max(1, agg.get("know_frames", 0))), 3),      # how well he knows where his enemy is, 0 to 1 (KNOW_PAY)
                   drops=dict(per_player_min=round(float(agg.get("drops", 0) / max(1e-9, NP * T * DT_MIN)), 3),            # weapons dead players left (DROPS)
                              taken=round(float(agg.get("pick_drop", 0) / max(1, agg.get("drops", 0))), 3),              # the share somebody took
                              new=round(float(agg.get("pick_drop_new", 0) / max(1, agg.get("pick_drop", 0))), 3)),       # ... of those, a weapon he did not have
                   pace=dict(pay_per_player_min=round(float(agg.get("pace_pay", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),     # (PACE_PAY)
                             trip_speed=int(agg.get("trip_speed", 0.0) / max(1, agg.get("trip_frames", 0))),               # on his way, nobody about
                             over_320=round(float(agg.get("pace_frames", 0) / max(1, agg.get("trip_frames", 0))), 3),
                             nav_speed=round(float(agg.get("nav_speed", 0.0) / max(1, agg.get("nav_frames", 0))), 1),
                             rehop_share=round(float(agg.get("nav_rehop", 0.0) / max(1, agg.get("nav_land", 0))), 4)),
                   v14=dict(in_hand={w_: round(float(np.atleast_1d(agg.get("hand_w", np.zeros(len(WEAPONS))))[i_]              # the share of his playing time with each weapon in hand
                                                     / max(1.0, float(np.sum(agg.get("hand_w", 0.0))))), 3) for i_, w_ in enumerate(WEAPONS)},
                            blind_fire={w_: round(float(np.atleast_1d(agg.get("blind_w", np.zeros(len(WEAPONS))))[i_]          # ... of that time, firing it with no enemy seen for a second
                                                        / max(1.0, float(np.atleast_1d(agg.get("hand_w", np.zeros(len(WEAPONS))))[i_]))), 3) for i_, w_ in enumerate(WEAPONS)},
                            blind_rockets=dict(per_player_min=round(float(agg.get("blind_rl", 0) / max(1e-9, NP * T * DT_MIN)), 3),          # (BLIND_RULE)
                                               how={k_: round(float(np.atleast_1d(agg.get("blind_rl_how", np.zeros(5)))[i_] / max(1, agg.get("blind_rl", 0))), 3)
                                                    for i_, k_ in enumerate(("wasted", "jump", "near", "way", "place", "ahead")) if i_ < len(np.atleast_1d(agg.get("blind_rl_how", np.zeros(5))))}),
                            prefire_frames=int(agg.get("prefire_frames", 0)), **({"prefire_ahead": int(agg["prefire_ahead"])} if "prefire_ahead" in agg else {}),
                            **({"ahead_lives": round(float(np.atleast_1d(agg["ahead_lives"])[1] / max(1.0, float(np.atleast_1d(agg["ahead_lives"])[0]))), 4),
                                "ahead_p": float(getattr(E_, "BLIND_AHEAD_P", 0.0))} if "ahead_lives" in agg else {}),     # (BLIND_AHEAD_P) his lives begun with the waiver
                            blind_charged_frames=int(agg.get("blind_bill", 0)),
                            speed_pay_per_player_min=round(float(agg.get("speed_pay", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),             # (SPEED_PAY: on his way in games)
                            speed_pay_run_per_player_min=round(float(agg.get("speed_pay_run", 0.0) / max(1e-9, NP * T * DT_MIN)), 4),     # ... in item runs
                            teacher_frames=round(float(agg.get("move_teach_frames", 0) / max(1, NP * T)), 4),                             # (RUN_TEACHER) the share of all frames it labels
                            height=dict(in_view={k_: round(float(np.atleast_1d(agg.get("high", np.zeros(3)))[i_] / max(1.0, float(np.sum(agg.get("high", 0.0))))), 3)       # B-160: with his enemy in view he stands lower by 48 units or more, level, higher
                                                 for i_, k_ in enumerate(("lower", "level", "higher"))},
                                        damage_from={k_: round(float(np.atleast_1d(agg.get("high_dmg", np.zeros(3)))[i_] / max(1.0, float(np.sum(agg.get("high_dmg", 0.0))))), 3)  # ... the damage he deals, by where he stands
                                                     for i_, k_ in enumerate(("lower", "level", "higher"))},
                                        pay_per_player_min=round(float(agg.get("high_pay", 0.0)) / max(1e-9, NP * T * DT_MIN), 4))),                 # (HIGH_PAY) what height added to his pay
                   v15=dict(jump_run_frames=round(float(agg.get("jump_frames", 0) / max(1, NP * T)), 4),                                   # (JUMPS) the share of all frames in jump runs
                            rj_run_frames=round(float(agg.get("rj_frames", 0) / max(1, NP * T)), 4),                                       # (RJ_RUN_P) rocket jump runs: the share of frames,
                            rj_tries=int(np.sum(agg.get("rj_tries", 0))),                                                                 # ... tries, the share that arrived, rockets a try
                            rj_over=round(float(np.sum(agg.get("rj_over", 0)) / max(1.0, float(np.sum(agg.get("rj_tries", 0))))), 3),
                            rj_shots=round(float(agg.get("rj_shots", 0)) / max(1.0, float(np.sum(agg.get("rj_tries", 0)))), 2),
                            rjs={m_: [[int(t_), round(float(o_ / max(1.0, t_)), 2)] for t_, o_ in                                         # ... per map and link (its place in the map's list of the links in use): tries, arrived
                                      zip(np.atleast_1d(v_.get("rj_tries", np.zeros(1))), np.atleast_1d(v_.get("rj_over", np.zeros(1))))][:int(np.max(np.nonzero(np.atleast_1d(v_.get("rj_tries", np.zeros(1))))[0], initial=-1)) + 1]
                                 for m_, v_ in agg_map.items() if float(np.sum(v_.get("rj_tries", 0))) > 0},
                            jump_tries=int(np.sum(agg.get("jump_tries", 0))),                                                             # ... tries begun, the share that got over, that fell short
                            jump_over=round(float(np.sum(agg.get("jump_over", 0)) / max(1.0, float(np.sum(agg.get("jump_tries", 0))))), 3),
                            jump_short=round(float(np.sum(agg.get("jump_short", 0)) / max(1.0, float(np.sum(agg.get("jump_tries", 0))))), 3),
                            jump_far=jump_far_rec(agg, agg_map),                                                                         # (JUMP_FAR_P) tries and over by start
                            jumps={m_: [[int(t_), round(float(o_ / max(1.0, t_)), 2)] for t_, o_ in                                       # ... per map and jump (its place in the map's list): tries, over
                                        zip(np.atleast_1d(v_.get("jump_tries", np.zeros(1))), np.atleast_1d(v_.get("jump_over", np.zeros(1))))][:int(np.max(np.nonzero(np.atleast_1d(v_.get("jump_tries", np.zeros(1))))[0], initial=-1)) + 1]
                                   for m_, v_ in agg_map.items() if float(np.sum(v_.get("jump_tries", 0))) > 0},
                            runs_by_map={m_: dict(items_per_min=round(float(v_.get("move_arrive", 0) / max(1, v_.get("move_frames", 0)) * 2400), 2),   # item runs and jump runs
                                                  speed=int(round(float(v_.get("move_speed", 0)) / max(1, v_.get("move_frames", 0)))),                       # by map: items a minute,
                                                  fast_air=round(float(v_.get("move_fast", 0) / max(1, v_.get("move_frames", 0))), 3),                      # speed, time fast in the air,
                                                  lava_per_min=round(float(v_.get("hurt_dmg", 0.0) / max(1, v_.get("players", 0)) * 2400), 1),             # lava and slime damage (all his time there)
                                                  move_only=m_ in move_maps)
                                         for m_, v_ in agg_map.items() if v_.get("move_frames", 0) > 0},
                            start_gun_per_player_min=round(float(agg.get("start_gun", 0) / max(1e-9, NP * T * DT_MIN)), 3),
                            start_gun_by={w_: int(np.atleast_1d(agg.get("start_gun_w", np.zeros(len(WEAPONS))))[i_])                     # ... by the weapon in hand (START_GUN_W)
                                          for i_, w_ in enumerate(WEAPONS) if np.atleast_1d(agg.get("start_gun_w", np.zeros(len(WEAPONS))))[i_] > 0},
                            in_hand_games={w_: round(float(np.atleast_1d(agg.get("hand_g", np.zeros(len(WEAPONS))))[i_]                # the share of his time in games (not in
                                                           / max(1.0, float(np.sum(agg.get("hand_g", 0.0))))), 4) for i_, w_ in enumerate(WEAPONS)}),   # one-weapon rounds) with each weapon in hand               # (START_GUN_P) lives begun with grenades or plasma in hand
                   legs=dict(share=round(float(LG_[0] / max(1.0, LG_[3])), 4),                 # (LEGS) the share of his time alive that his legs carried him,
                             in_games=round(float(LG_[4] / max(1.0, LG_[5])), 4),              # ... in games alone,
                             enemy_in_view=round(float(LG_[1] / max(1.0, LG_[0])), 4),         # ... of the legs' frames those with an enemy in view,
                             no_way=round(float(LG_[2] / max(1.0, LG_[3])), 4),                # ... his time with the switch on and no way to go,
                             asked=round(float(LR_[1] / max(1.0, LR_[0])), 4),                 # ... the share of the switch's readings that said "legs",
                             speed=[int(LG_[6] / max(1.0, LG_[0])), int(LG_[7] / max(1.0, LG_[3] - LG_[0]))],   # his speed on his legs, on his own
                             by_map={m_: round(float(np.atleast_1d(v_["legs"])[4] / max(1.0, float(np.atleast_1d(v_["legs"])[5]))), 3)        # in games, by map
                                     for m_, v_ in agg_map.items() if "legs" in v_ and float(np.atleast_1d(v_["legs"])[5]) > 0},
                             auto_switch_per_player_min=round(float(agg.get("auto_switch", 0)) / max(1e-9, NP * T * DT_MIN), 3)),   # (AUTO_SWITCH)
                   fight=dict(share=round(float(EN_[0] / max(1.0, LG_[3])), 4),                 # (FIGHT_TARGET) the share of his time alive with the enemy as his intention,
                              on_legs=round(float(EN_[1] / max(1.0, EN_[0])), 3),               # ... of it on his legs,
                              in_view=round(float(EN_[2] / max(1.0, EN_[0])), 3)),              # ... of it with the enemy in view
                   targets=dict(share=round(float(HF_[0] / max(1.0, LG_[3])), 4),               # (TARGETS) the share of his time alive with a holding place as his intention,
                                on_legs=round(float(HF_[1] / max(1.0, HF_[0])), 3),             # ... of it on his legs,
                                at_it=round(float(HF_[2] / max(1.0, HF_[0])), 3),               # ... standing at the place,
                                in_view=round(float(HF_[3] / max(1.0, HF_[0])), 3),             # ... with the enemy in view;
                                reached_per_player_min=round(float(HF_[4] / max(1e-9, NP * T * DT_MIN)), 3),      # places reached,
                                speed_on_the_way=int(HF_[5] / max(1.0, HF_[0] - HF_[2]))),     # his speed while not yet at it
                   closing=[int(v_ / max(1.0, c_)) for v_, c_ in zip(np.atleast_1d(agg.get("close_v", np.zeros(3))),       # his speed toward an enemy in view
                                                                    np.atleast_1d(agg.get("close_n", np.zeros(3))))],     # (health plus armor under 60, to 125, over)
                   kl_heads=[round(float(x), 5) for x in klh / max(1, kl_n)] if old_h is not None else None,
                   by_map={m_: dict(bare=round(float(v_.get("stack_bare", 0) / max(1, v_.get("stack_frames", 0))), 3),
                                    big_weapons=round(float(v_.get("stack_big", 0) / max(1, v_.get("stack_frames", 0))), 2),
                                    over=round(float(v_.get("stack_over", 0) / max(1, v_.get("stack_frames", 0))), 3),
                                    first_weapon_s=round(float(v_["first_wp"][0] / max(1.0, v_["first_wp"][1])), 1) if "first_wp" in v_ else None,
                                    weapons_per_player_min=round(float(v_.get("pick_wp", 0) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
                                    mega_red_per_player_min=round(float((v_.get("pick_mega", 0) + v_.get("pick_ra", 0)) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
                                    frags_per_player_min=round(float(v_.get("frags", 0) / max(1e-9, v_.get("players", 0) * DT_MIN)), 2),
                                    in_view=round(float(v_.get("visible", 0) / max(1, v_.get("players", 0))), 3),
                                    fire=round(float(v_.get("fire_frames", 0) / max(1, v_.get("play_frames", 0))), 3))
                           for m_, v_ in agg_map.items()},
                   frags_per_match_min=round(agg["frags"] / sim_min, 3),
                   suicides_per_match_min=round(agg["suicides"] / sim_min, 3),
                   hit_rate={w: round(float(agg[w + "_hits"] / max(1, agg[w + "_shots"])), 3) for w in WEAPONS},
                   frag_share={w: round(float(agg[w + "_frags"] / max(1, sum(agg[x + "_frags"] for x in WEAPONS))), 2) for w in WEAPONS},
                   pick_by={k_: [round(float(np.atleast_1d(agg["pick_by"])[i_] / (G * sim_min)), 3), round(float(np.atleast_1d(agg["pick_by"])[8 + i_] / max(1.0, np.atleast_1d(agg["pick_by"])[i_])), 1)]
                            for i_, k_ in enumerate(("H5", "H25", "H50", "MH", "A5", "A25", "A50", "A100"))} if "pick_by" in agg else {},     # (ITEM_RATE) a player-minute's pickups, points a pickup
                   item_pt={k_: round(float(np.atleast_1d(agg["item_pt"])[i_] / (G * sim_min)), 2) for i_, k_ in enumerate(("to_100", "over_100", "decayed"))}
                   if "item_pt" in agg and float(np.sum(agg["item_pt"])) > 0 else {},       # (ITEM_PT_LO) points a player-minute
                   sm_pass={k_: [round(float(np.atleast_1d(agg["sm_pass"])[i_] / (G * sim_min)), 2),
                                 round(float(np.atleast_1d(agg["sm_pass"])[5 + i_] / max(1.0, np.atleast_1d(agg["sm_pass"])[i_])), 3)]
                            for i_, k_ in enumerate(("bubbles", "H25", "H50", "shards", "green"))}
                   if "sm_pass" in agg and float(np.sum(agg["sm_pass"])) > 0 else {},       # (SM_PASS) passes a player-minute, share taken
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
                   course={key: dict(speed=int(agg["course"][k_, 5] / max(1.0, agg["course"][k_, 6])),
                                     finishes_per_min=round(float(agg["course"][k_, 1] / max(1.0, agg["course"][k_, 6]) * 2400), 2),
                                     falls_per_min=round(float(agg["course"][k_, 7] / max(1.0, agg["course"][k_, 6]) * 2400), 2))
                           for k_, key in enumerate(course_keys) if agg["course"][k_, 6] > 0},
                   arena=dict(frags_per_min=round(float(agg["arena"][0] / max(1.0, agg["arena"][1]) * 2400 * G), 2),
                              speed=int(agg["arena"][2] / max(1.0, agg["arena"][1])),
                              in_view=round(float(agg["arena"][3] / max(1.0, agg["arena"][1])), 3),
                              damage_per_min=round(float(agg["arena"][4] / max(1.0, agg["arena"][1]) * 2400), 1),
                              standing=round(float(agg["arena"][5] / max(1.0, agg["arena"][1])), 3),
                              looking_up_or_down=round(float(agg["arena"][6] / max(1.0, agg["arena"][1])), 3),
                              crouched=round(float(agg["arena"][7] / max(1.0, agg["arena"][1])), 3),
                              zoomed=round(float(agg["zoom_frames"] / max(1.0, agg["arena"][1])), 3)),
                   yard=dict(mega_per_player_min=round(float(agg.get("big_taken", np.zeros(2))[0] / (G * sim_min)), 3),
                             red_armor_per_player_min=round(float(agg.get("big_taken", np.zeros(2))[1] / (G * sim_min)), 3),
                             mega_lay_s=round(float(agg.get("big_wait", np.zeros(2))[0] / max(1.0, agg.get("big_taken", np.zeros(2))[0])), 1),
                             red_armor_lay_s=round(float(agg.get("big_wait", np.zeros(2))[1] / max(1.0, agg.get("big_taken", np.zeros(2))[1])), 1),
                             first_weapon_s=round(float(agg.get("first_wp", np.zeros(2))[0] / max(1.0, agg.get("first_wp", np.zeros(2))[1])), 1),
                             lives_with_a_weapon_per_min=round(float(agg.get("first_wp", np.zeros(2))[1] / (G * sim_min)), 2),
                             void_deaths_per_player_min=round(float(agg.get("void_deaths", 0) / (G * sim_min)), 3),
                             mega_lying=round(float(agg["big_up"][0] / max(1, agg["big_frames"])), 3),
                             red_armor_lying=round(float(agg["big_up"][1] / max(1, agg["big_frames"])), 3),
                             lava_dmg_per_player_min=round(float(agg.get("hurt_dmg", 0.0) / (G * sim_min)), 1)),
                   intent=dict(share={nm: round(float(agg["intent_frames"][k] / max(1.0, agg["intent_frames"].sum())), 3)
                                      for k, nm in enumerate(E_.INTENTS)},
                               trips_per_player_min=round(float(agg["intent_trips"][0] / (G * sim_min)), 2),
                               reached=round(float(agg["intent_trips"][1] / max(1.0, agg["intent_trips"][0])), 3),
                               abandoned=round(float(agg["intent_trips"][2] / max(1.0, agg["intent_trips"][0])), 3),
                               died=round(float(agg["intent_trips"][3] / max(1.0, agg["intent_trips"][0])), 3),
                               reach_s=round(float(agg["intent_reach"] / max(1.0, agg["intent_trips"][1])), 1),
                               seek=round(seek_now, 3)),
                   run_and_gun=dict(damage_per_min=round(float(agg["gun"][0] / max(1.0, agg["gun"][1]) * 2400), 1),
                                    speed=int(agg["gun"][2] / max(1.0, agg["gun"][1]))),
                   keys=dict(asked_per_s=round(float(agg["key_asked"] / max(1.0, G * sim_min * 60)), 2),
                             changes_per_s=round(float(agg["key_changes"] / max(1.0, G * sim_min * 60)), 2),
                             refused=round(float(agg["key_blocked"] / max(1.0, agg["key_blocked"] + agg["key_changes"])), 3)),
                   teach=[round(kick, 3), round(float(kick_l), 3)],
                   intent_teach=[round(ik, 3), round(float(ik_l), 3)],
                   intent_rule_agree=[round(IR_AGREE[0] / max(1.0, IR_AGREE[1]), 4), int(IR_AGREE[1])],   # (v0.6.1) agreement with the item rule, frames
                   rule_contest=round(float(np.atleast_1d(agg.get("rule_contest", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_contest", np.zeros(2)))[-1])), 4),
                   rule_hunt=round(float(np.atleast_1d(agg.get("rule_hunt", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_hunt", np.zeros(2)))[-1])), 4),      # (RULE_HUNT) the share of the rule's item frames silenced where hunting is reasonable
                   contact=[round(float(x_), 1) for x_ in np.atleast_1d(agg.get("contact", np.zeros(5)))],     # (CONTACT_FREE) begun, free, readings, changes, to the enemy
                   rule_blind=round(float(np.atleast_1d(agg.get("rule_blind", np.zeros(2)))[0]) / max(1.0, float(np.atleast_1d(agg.get("rule_blind", np.zeros(2)))[-1])), 4),      # (RULE_BLIND) the share of the rule's frames silenced by a fresh belief   # (RULE_CONTEST) the share of the rule's item frames silenced
                   weapon_teach=[round(wk, 3), round(float(wk_l), 3)],
                   **({}),
                   weapon_rule_agree=round(float(agg.get("wrule_agree", 0) / max(1, agg.get("wrule_frames", 0))), 3),
                   stack=dict(over=round(float(agg.get("stack_over", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                              big_weapons=round(float(agg.get("stack_big", 0)) / max(1, agg.get("stack_frames", 0)), 2),
                              bare=round(float(agg.get("stack_bare", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                              low=round(float(agg.get("stack_low", 0)) / max(1, agg.get("stack_frames", 0)), 3),
                              taught=round(float(agg.get("stack_teach_frames", 0)) / max(1, agg.get("stack_frames", 0)), 3)),
                   style={nm_: dict(share=round(float(sy_[0] / max(1.0, agg["style"][:, 0].sum())), 2),
                                    his_weapon_in_hand=round(float(sy_[1] / max(1.0, sy_[0])), 3),
                                    big_weapons=round(float(sy_[7] / max(1.0, sy_[0])), 2),
                                    in_band=round(float(sy_[3] / max(1.0, sy_[2])), 3),
                                    distance=int(sy_[4] / max(1.0, sy_[2])),
                                    dmg_with_it=round(float(sy_[6] / max(1.0, sy_[5])), 3),
                                    frags_per_death=round(float(sy_[8] / max(1.0, sy_[9])), 2))
                          for nm_, sy_ in zip(("general", "rockets", "rail", "lightning"), agg["style"])} if "style" in agg else {},
                   collect_fight=dict(rounds=int(agg.get("cf_rounds", 0)), stack_kills=int(agg.get("cf_stack_kills", 0)),
                                      plain_kills=int(agg.get("cf_plain_kills", 0))),
                   items_room=dict(mega_per_2min=round(float(agg["lab_items"][0] / max(1.0, agg["lab_items"][2]) * 4800), 2),
                                   red_armor_per_2min=round(float(agg["lab_items"][1] / max(1.0, agg["lab_items"][2]) * 4800), 2)),
                   demo=dict(weight=round(demo_w, 3), loss=round(float(demo_l), 3), keys_right=round(demo_acc[0], 3),
                             vertical_right=round(demo_acc[1], 3), turn_within_one_bin=round(demo_acc[2], 3)),
                   crouch=round(float(agg["duck_frames"] / max(1, agg["play_frames"])), 3),
                   walk=round(float(agg["walk_frames"] / max(1, agg["play_frames"])), 3),
                   fall_dmg_per_min=round(float(agg["fall_dmg"] / (G * sim_min)), 2),
                   target_kills_per_min=round(float(agg["target_kills"] / max(1, agg["aim_round_frames"]) * 2400), 2),
                   visible=round(agg["visible"] / max(1, agg["players"]), 3),
                   air_fast=round(agg["air_fast"] / max(1, agg["players"]), 3),
                   jerk=round(agg["jerk"] / max(1, agg["players"]), 2),
                   vs_snapshot_kill_share=round(lk[0] / max(1, lk[0] + lk[1]), 3) if R_SN and not R_VA else None,
                   vs_anchor_kill_share=round(lk[0] / max(1, lk[0] + lk[1]), 3) if R_SN and R_VA else None,
                   league_size=R_NS, entropy=round(float(en), 3), close_p=round(close_p, 2),
                   time=dict(rollout=round(T_ROLL, 1), learn=round(t_end - t_learn, 1),                 # seconds of this update
                             rollout_parts=R.get("RP")),                                                              # ... the rollout's by part
                   gpu=dict(peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), held_gb=round(torch.cuda.memory_reserved() / 1e9, 2))
                   if dev.type == "cuda" else None)                    # the card's memory at its peak in this update
        if SLOW:                                                         # (--slow-mem) its door, what comes through it beside his fast memory,
            with torch.no_grad():                                        # the ring's ticks, the seconds of its parts (fold + re-run before the
                ds_ = pol.slow.door(SM.s[:2048])                         # rollout; the passes of the update)
                rec["slow"] = dict(w=round(float(pol.slow.door.weight.abs().mean()), 6),
                                   share=round(float(ds_.abs().mean() / (CARRY["h"][:2048].abs().mean() + 1e-8)), 4),
                                   s=round(float(SM.s[:2048].abs().mean()), 4), ring=RING.L,
                                   ring_min=round(RING.L * SLOW["every"] * 0.025 / 60.0, 2),
                                   fold_s=round(sl_secs[0], 2), pass_s=round(sl_secs[1], 2))
        BTOK_EFFECT = None                                               # (v0.4.1) the token's change to the door's output, below
        if pol.attn is not None:                                         # the door: its weights, and what comes through it beside the old encoder's
            with torch.no_grad():
                xs_ = b_obs[:2048, T - 1].to(dev).float()
                rec["door"] = dict(w=round(float(pol.attn.door.weight.abs().mean()), 6),
                                   share=round(float(pol.attn(xs_).abs().mean() / (pol.enc(xs_).abs().mean() + 1e-8)), 4))
                if BTOK and B_BTOK is not None and BTG_R > 0:            # (v0.4.1) what the brain's token changes in what comes through the
                    bs_ = (B_BTOK[:2048, T - 1]).to(dev).float()      # door, against the door's
                    a0_ = pol.attn(xs_)                                  # own size (the last frame's first 2048 players)
                    BTOK_EFFECT = round(float((pol.attn(xs_, bt=bs_, bg=BTG_R) - a0_).abs().mean() / (a0_.abs().mean() + 1e-8)), 4)
        if UNI_ON:                                                       # (--legs-feat, --legs-guide) the parts: legs_door's size and the share
            with torch.no_grad():                                        # of his fast GRU's input variance that comes through it; the guide's
                rec_u = dict(first_err=ug_first[0])                      # weights and how often his own choice is the branch's (switch off)
                if UNI_FEAT:
                    xs_ = b_obs[:2048, T - 1].to(dev).float()
                    e_ = pol.enc(xs_) + (pol.attn(xs_) if pol.attn is not None else 0.0)
                    xl_ = b_lx[T - 1, :2048].to(dev)
                    d_ = pol.uni_parts(xl_)[0]
                    vd_, vt_ = float(d_.var(0).sum()), float((e_ + d_).var(0).sum())
                    rec_u.update(door_norm=round(float(pol.legs_door.weight.norm()), 6), door_bias=round(float(pol.legs_door.bias.norm()), 6),
                                 door_share=round(vd_ / max(vt_, 1e-12), 6), way=round(float(LU_.t_way(xl_).mean()), 4))
                if UNI_GUIDE:
                    ua_ = ug_acc.numpy()
                    rec_u.update(w=[round(float(x_), 5) for x_ in pol.legs_guide], outs=list(L_TAKES),
                                 frames=[int(x_) for x_ in ua_[:, 0]], agree=[round(float(x_), 4) for x_ in ua_[:, 1] / np.maximum(1.0, ua_[:, 0])],
                                 p_same=[round(float(x_), 4) for x_ in ua_[:, 2] / np.maximum(1.0, ua_[:, 0])])
                rec_u["moved"] = round(max(float((p_ - UNI_W0[n_]).abs().max()) for n_, p_ in pol.named_parameters() if n_ in UNI_W0), 7)
                rec["unify"] = rec_u
        if GATE_M is not None:                                           # (--gate-open) the gate of the tokens that began below zero: the
            rec["gate"] = dict(value=round(float(pol.attn.gate[GATE_M].min()), 4) if bool(GATE_M.any()) else 0.0,   # lowest now, how many
                               tokens=int(GATE_M.sum()), over=a.gate_open,                                           # they are, the opening asked
                               start=None)                                       # for (0 minutes: none)
        rec["long"] = dict(share=round(long_c, 3), gap=round(long_gap, 4))
        if H2FZ is not None:                                             # (2.2b restart) THE FREEZE'S PROOF: every held parameter's largest
            try:                                                         # difference to the start (0 is the pass; one that moved is put back),
                rec["h2_freeze"] = H2FZ.record()                         # the forecast's last layer, the outputs on a fixed batch
            except Exception as e_hz:
                rec["h2_freeze"] = dict(record_error=repr(e_hz)[:300])
        if H2:                                                           # (--head2) the strategy head: its gate, lessons, size of its outputs, step
            ha2_ = h2_acc.cpu().numpy()
            with torch.no_grad():
                pin_ = pol.head2.plan_in.weight.norm()
            rec["head2"] = dict(
                gate=round(H2G_R, 5), mix=round(H2M_R, 5), mix_learnt=round(float(pol.head2.mix), 5), gate_learnt=round(float(pol.head2.gate), 5),   # (B1: the same)
                is_w=round(float(ISW2.mean()), 4) if ISW2 is not None else None, seek_w=round(SEEK_W[0], 5),
                add=round(float(pol.head2.add), 3), hscale=round(float(H2_HS[0]), 5) if H2HS_ON else None,
                h2_cpay=None,
                raw_max=round(float(ha2_[25]), 4), hands_max=round(float(ha2_[26]), 4), hands_scaled_max=round(float(ha2_[27]), 4),
                rule13_flags=[k_ for k_, v_ in (("raw_max", ha2_[25]), ("hands_max", ha2_[26])) if v_ > 40.0],
                credit=round(min(1.0, max(0.0, H2_PG_[0] * H2_PG_[2])), 4),
                lam=a.head2_lam,
                raw=round(float(ha2_[18] / max(1.0, ha2_[6])), 5),                                     # (1.3b) the head's own scores' centred length on read frames
                cos=round(float(ha2_[19] / max(1.0, ha2_[20])), 4),
                l2=dict(wd=H2_L2_[0], rows_w=round(float(pol.pi.weight[HD_I0:HD_I0 + int(H2L["n_target"])].norm()), 4),
                        head_w=round(float(pol.head2.target.weight.norm()), 4)),      # ... the decay, both parts' weight norms           # ... the cosine of the two parts (where the head has a part)
                sum=round(float(ha2_[21] / max(1.0, ha2_[6])), 5),            # ... the sum's centred length
                norm_cap=None, cap=a.head2_cap, open_min=a.head2_open, pg_w=round(H2_PG_[0] * H2_PG_[2], 4), plan_grad=H2_PG_[1],
                pg_loss=round(float(ha2_[1] / max(1.0, ha2_[6])), 5), v_loss=round(float(ha2_[2] / max(1.0, ha2_[0])), 5),
                plan=round(float(ha2_[3] / max(1.0, ha2_[0])), 4),                                   # the plan's mean length (before the gate)
                gin_share=round(float(ha2_[9] / max(1.0, ha2_[10])), 6),                              # |gate x plan_in(plan)| beside his fast GRU's input
                bias=round(float(ha2_[4] / max(1.0, ha2_[6])), 5),                                    # the bias's centred length on read frames
                bias_share=round(float(ha2_[4] / max(1e-9, ha2_[4] + ha2_[5])), 5),                   # ... beside the hands' own intention logits
                hands=round(float(ha2_[5] / max(1.0, ha2_[6])), 5),                                   # the hands' own intention logits' centred length (b1.3a's tripwire, with bias)
                sole=int(a.head2_sole), skipped=int(H2_SKIP[0]),
                clip_share=round(float(ha2_[11] / max(1.0, ha2_[6])), 4),
                grad=round(float(ha2_[7] / max(1.0, ha2_[8])), 5),                                    # its gradient's norm before its clip (0.5)
                plan_in_w=round(float(pin_), 6), target_w=round(float(pol.head2.target.weight.norm()), 6),
                pay=a.head2_pay, pay_abs=[round(x_, 6) for x_ in H2_PAYS], v=round(float(B_VH[:T].mean()), 4), ret=round(float(RET_H.mean()), 4), adv_sd=round(float(ADV_H.std()), 4),
                lr=opt.param_groups[-1]["lr"], opp_open=bool(snaps and RM.get("opp_net", opp).h2_open))
            rec["head2"]["lr"] = rec["head2"]["lr"]                      # Rule 13 check on head2 raw & hands_g logit abs max
            for fl_13 in rec["head2"].get("rule13_flags") or ():
                print("FLAG (rule 13): head2 {} = {:.2f} is over 40.0".format(fl_13, rec["head2"][fl_13]), flush=True)
            if DGT_M is not None:                                        # (2.0d) the dodge inputs' gate: the columns' (live DODGE_G) and the token's
                rec["dodge_gate"] = dict(cols=float(E_.DODGE_G), token=round(float(pol.attn.gate[DGT_M].max()), 3))
            if CMB or FIRE:                                              # (1.7) the combat order: its share, readings asked, p(an order), drawn and
                K_ = head2_.CMB_KINDS                                    # p by kind (the learner's pass); the simulators' count (stats["cmb"]); the
                NK_ = len(K_)                                            # brain's pass lesson; the pointer's sizes; the fire push and its credit
                ca_ = CMB_ACC.cpu().numpy() if (CMB or FCR) else np.zeros(2 + 2 * NK_ + 7)
                c_ = np.atleast_1d(agg.get("cmb", np.zeros(1 + 4 * NK_))).astype(np.float64)
                c_ = c_ if len(c_) == 1 + 4 * NK_ else np.zeros(1 + 4 * NK_)
                q_ = lambda x_, y_, d_=4: round(float(x_) / max(1.0, float(y_)), d_)
                rec["cmb"] = dict(
                    g=round(CG_R, 5), g_next=round(CMB_GV[0], 5), padd=round(PADD_V[0], 5), asked=int(ca_[0]), p_order=q_(ca_[1], ca_[0]),
                    drawn={k_: q_(ca_[2 + j_], ca_[0]) for j_, k_ in enumerate(K_)}, p={k_: q_(ca_[2 + NK_ + j_], ca_[0]) for j_, k_ in enumerate(K_)},
                    sim=dict(asked=int(c_[0]), chosen={k_: int(c_[1 + j_]) for j_, k_ in enumerate(K_)},
                             frames={k_: int(c_[1 + NK_ + j_]) for j_, k_ in enumerate(K_)},
                             arrived={k_: int(c_[1 + 2 * NK_ + j_]) for j_, k_ in enumerate(K_)},
                             dealt={k_: round(float(c_[1 + 3 * NK_ + j_]), 1) for j_, k_ in enumerate(K_)}),
                    passodds=dict(w=round(PASS_LIVE[0], 4), loss=q_(ca_[10], ca_[11], 5), brier=q_(ca_[12], ca_[11], 5), base=q_(ca_[13], ca_[11]),
                                  questions=int(ca_[11])) if PASS else None,
                    w=dict(ok_s=round(float(pol.head2.ok_s.weight.norm()), 5), ok_c=round(float(pol.head2.ok_c.weight.norm()), 5),
                           op_s=round(float(pol.head2.op_s.weight.norm()), 5), op_x=round(float(pol.head2.op_x.weight.norm()), 5),
                           op_v=round(float(pol.head2.op_v.weight.norm()), 5)) if CMB else None,
                    token_gate=round(float(pol.attn.gate[ORD_M].max()), 3) if ORD_M is not None else None,     # (live ORD_GATE)
                    sums=dict(l2=H2_L2_[0], fire=dict(hands=q_(SUM_ACC[1], SUM_ACC[0]), head=q_(SUM_ACC[2], SUM_ACC[0]),
                                                      cos=q_(SUM_ACC[3], SUM_ACC[4]), rows=round(float(pol.pi.weight[FIRE_O:FIRE_O + 2].norm()), 4))
                              if FIRE else None,
                              targets=dict(hands=q_(SUM_ACC[6], SUM_ACC[5]), add=q_(SUM_ACC[7], SUM_ACC[5]), cos=q_(SUM_ACC[8], SUM_ACC[9]),
                                           way_add=q_(SUM_ACC[11], SUM_ACC[10])) if CMB else None),
                    fire=dict(add=round(FADD_V[0], 5), fsc=round(float(pol.head2.fsc.weight.norm()), 5), credit=round(H2_FPG[0], 4) if FCR else None,
                              frames=int(ca_[14]), pg=q_(ca_[15], ca_[14], 6), clip_share=q_(ca_[16], ca_[14])) if FIRE else None)
            if False or False or ("ez_pass" in agg) or ("st_stuck" in agg):   # (2.3c, the card's "Reported every update") the easy items, the rows,
                try:                                                    # the pickup pay, stuck, take-offs, the value parts (a readout: never stops the run)
                    import near23 as near23_r
                    rec["c23"] = near23_r.record(agg, agg_map, None, list(E_.EZ_KINDS), list(E_.EZ_VARS), list(getattr(E_, "NR_STATS", ())),
                                                 nrs=(R.get("nrs").cpu().numpy() if R.get("nrs") is not None else None),
                                                 nr_acc=(None), vp_ev=VP_EV, pick23=bool(getattr(E_, "PICK23", False)))
                    rec["c23"]["near_rows_share"] = None
                    rec["c23"]["readouts_cal"] = (O22_ST[0] or {}).get("readouts_cal")   # (fight odds, danger: by tenths [rows, predicted, observed])
                    for ln_ in near23_r.flags(rec["c23"]):
                        print(ln_, flush=True)
                except Exception as e_c23:                               # noqa: BLE001
                    rec["c23"] = dict(record_error=repr(e_c23)[:300])
            if HELD and HELD_ST[0] is not None:                          # (2.1c) the held draw of his seats this rollout: the share played, the share
                HG_R, hc_ = HELD_ST[0]                 # of seat-frames on it, its readings a seat-second, the share that were new
                rec["held"] = dict(g=round(HG_R, 5), g_next=round(HELD_GV[0], 5), share=round(hc_[1] / max(1.0, hc_[0]), 4),   # draws, changes mid-trip a
                                   readings_s=round(hc_[2] / max(1.0, hc_[1]) * 40.0, 3), new_draws_min=round(hc_[3] / max(1.0, hc_[1]) * 2400.0, 3),   # seat-minute
                                   changes_min=round(hc_[4] / max(1.0, hc_[1]) * 2400.0, 3))
            if True and FGR is not None:                                  # (2.2b) THE FIGHT BLOCK (CARD.md; the monitoring brief): what played, practice
                try:                                                     # trips by option and how they ended, damage on them against his own choices,
                    rec["fight"] = fg_record(FGR, update)                # the share of his decisions each destination wins, near misses, projectiles,
                except Exception as e_fr:                                # the forecasts, the win scale, the sizes (rule 11), non-finite counts
                    rec["fight"] = dict(record_error=repr(e_fr)[:300])
            if PLAN is not None and PLAN_ST[0] is not None:              # (2.1c, --plan) the slow plan in shadow: each horizon's skill against his
                pr_ = PLAN_ST[0]                                         # own odds at the reading (held out), the pull that would have been, the
                hk_ = sorted(pr_["hz"])                                  # kinds of his changes mid-trip
                rec["plan"] = dict(**({"h2s":dict(pr_["hz"][hk_[0]], ticks=hk_[0])} if hk_ else {}),
                                   **({"h5s": dict(pr_["hz"][hk_[1]], ticks=hk_[1])} if len(hk_) > 1 else {}),
                                   pull_changes_min=pr_["pull_changes_min"], held_min=pr_["held_min"], changes=pr_["changes"],
                                   loss=pr_["loss"], rows=pr_["rows"], secs=pr_["secs"], lr=a.plan_lr, every=int(PLAN_L["every"]))
            if True and PULL_R is not None and B_PULL is not None:       # (2.1d) the pull as played on his learner frames: its size (rule 11: the
                with torch.no_grad():                                    # sum's second part; the mean absolute of its centred values, its centred
                    pz_ = torch.zeros(4, dtype=torch.float64, device=dev)    # length beside the head's "hands" and "raw", its largest centred value),
                    for c0_ in range(0, N, 2048):                        # the strength played and next, its proof (pull_first_err: about 1e-4 or
                        bp_ = B_PULL[:, c0_:c0_ + 2048].float()          # less with the pull on; None: not measured), the plan's last layer
                        bc_ = bp_ - bp_.mean(-1, keepdim=True)
                        wm_ = (b_w[:, c0_:c0_ + 2048] > 0).float()
                        pz_[0] += (bc_.abs().mean(-1) * wm_).sum().double()
                        pz_[1] += (bc_.norm(dim=-1) * wm_).sum().double()
                        pz_[2] += wm_.sum().double()
                        pz_[3] = torch.maximum(pz_[3], (bc_.abs().amax(-1) * wm_).max().double())
                    pz_ = pz_.cpu().numpy()
                    h2r_ = rec.get("head2") or {}
                    rec["pull"] = dict(g=round(float(PULL_R["g"]), 5), g_next=round(PULL_GV[0], 5), g_opp=round(float(PULL_R["g_opp"]), 5),
                                       h=int(PULL_R["h"]), ticks=int(PLAN_L["horizons"][int(PULL_R["h"])]), floor=float(PULL_R["floor"]),
                                       size=round(float(pz_[0] / max(1.0, pz_[2])), 5), norm=round(float(pz_[1] / max(1.0, pz_[2])), 5),
                                       max=round(float(pz_[3]), 5), frames=int(pz_[2]),
                                       first_err=(float("{:.3g}".format(PULL_ERR[0])) if PULL_ERR[0] is not None else None),
                                       first_err_half=(float("{:.3g}".format(PULL_ERR[1])) if PULL_ERR[1] is not None else None),
                                       worst=PULL_WORST[0], worst_half=PULL_WORST[1],
                                       parts=dict(hands=h2r_.get("hands"), head=h2r_.get("raw"), pull=round(float(pz_[1] / max(1.0, pz_[2])), 5)),
                                       plan_w=round(float(PLAN.l3.weight.norm()), 5), decay=H2_L2_[0], every=int(PLAN_L["every"]))
            if KEEP:                                                     # (1.4c) the keep choice: its share, its readings and choices (the learner's
                ka_ = KEEP_ACC.cpu().numpy()                             # pass), what the simulators counted (stats["keep"]), its weights
                kp_ = np.atleast_1d(agg.get("keep", np.zeros(16))).astype(np.float64)
                kp_ = kp_ if len(kp_) == 16 else np.zeros(16)
                kw_ = pol.head2.keep.weight[0].detach()
                S_ = int(H2L["size"])
                q_ = lambda x_, y_, d_=4: round(float(x_) / max(1.0, float(y_)), d_)
                rec["keep"] = dict(
                    g=round(KG_R, 5), g_next=round(KEEP_GV[0], 5), readings=int(ka_[0]), p=q_(ka_[1], ka_[0]), contact_share=q_(ka_[2], ka_[0]),
                    p_contact=q_(ka_[3], ka_[2]), p_out=q_(ka_[1] - ka_[3], ka_[0] - ka_[2]), redecide_drawn=q_(ka_[4], ka_[0]),
                    kl=q_(ka_[5], ka_[6], 6),
                    w=dict(s=round(float(kw_[:S_].norm()), 4), hands=round(float(kw_[S_:S_ + H].norm()), 4),
                           own=[round(float(x_), 4) for x_ in kw_[-head2_.KEEP_F:]], bias=round(float(pol.head2.keep.bias), 4)),
                    sim=dict(rule_readings=int(kp_[0]), rule_held=q_(kp_[1], kp_[0]), rule_held_draw_differs=q_(kp_[2], kp_[1]),
                             his_readings=int(kp_[3]), his_redecide=q_(kp_[4], kp_[3]), his_changed=q_(kp_[5], kp_[3]),
                             his_kept_draw_differs=q_(kp_[6], kp_[3] - kp_[4]), his_contact=int(kp_[7]), his_redecide_contact=q_(kp_[8], kp_[7]),
                             forced=int(kp_[9])),
                    blinders=dict(held_after_sound=int(kp_[10]), held_after_sound_draw_differs=q_(kp_[11], kp_[10]),
                                  held_quiet=int(kp_[12]), held_quiet_draw_differs=q_(kp_[13], kp_[12]),
                                  after_sound=int(kp_[15]), after_sound_changed=q_(kp_[14], kp_[15])),
                    pull=dict(s=q_(ka_[7], ka_[0]), hands=q_(ka_[8], ka_[0]), own=q_(ka_[9], ka_[0])),    # (1.7a) the logit's parts, mean size where it decided
                    arrived=dict(share=q_(ka_[10], ka_[0]), p=q_(ka_[11], ka_[10]), redecide_drawn=q_(ka_[12], ka_[10])))
                k3_ = np.atleast_1d(agg.get("keep3", np.zeros(10))).astype(np.float64)    # (2.1, KEEP_ZONE) by zone: the guards' numbers
                if len(k3_) == 10 and (k3_[0] + k3_[3]) > 0:
                    rec["keep"]["zone"] = dict(
                        share_zone=q_(k3_[0], k3_[0] + k3_[3]), zone_readings=int(k3_[1]), zone_changed=q_(k3_[2], k3_[1]),
                        quiet_readings=int(k3_[4]), quiet_changed=q_(k3_[5], k3_[4]),     # (the guard: quiet re-decisions a reading)
                        quiet_changes_a_player_min=round(float(k3_[5]) / max(1e-9, float(k3_[3]) * E_.DT / 60.0), 3),
                        zone_layer=dict(decided=int(k3_[6]), redecide=q_(k3_[7], k3_[6])),
                        quiet_layer=dict(decided=int(k3_[8]), redecide=q_(k3_[9], k3_[8])))
                if KQ:                                                   # (2.1) the quiet layer: its share, its weights (the stay value, the age, the signals)
                    rec["keep"]["quiet"] = dict(g=round(KQG_R, 5), g_next=round(KEEPQ_GV[0], 5),
                                                w=[round(float(x_), 4) for x_ in pol.head2.keepq.weight[0]], bias=round(float(pol.head2.keepq.bias), 4))
                k2_ = np.atleast_1d(agg.get("keep2", np.zeros(14))).astype(np.float64)    # (1.7a) the simulators' count of its seconds and readings
                if len(k2_) == 14 and k2_[0] > 0:
                    rec["keep"]["sim2"] = dict(
                        seconds=round(float(k2_[0]) * E_.DT, 1), readings_a_second=q_(k2_[1], k2_[0] * E_.DT, 3), forced=q_(k2_[2], k2_[1]),
                        decided=int(k2_[3]), redecide=q_(k2_[4], k2_[3]), changed=q_(k2_[5], k2_[3]), arrived=int(k2_[6]),
                        redecide_arrived=q_(k2_[7], k2_[6]), contact=int(k2_[8]), redecide_contact=q_(k2_[9], k2_[8]),
                        heard=int(k2_[10]), redecide_heard=q_(k2_[11], k2_[10]), quiet=int(k2_[12]), redecide_quiet=q_(k2_[13], k2_[12]))
            if WCR or WPN:                                               # (1.5a) the weapon key on the head's clock (B) and the head's weapon scores (D)
                wa_ = WP_ACC.cpu().numpy()
                q_ = lambda x_, y_, d_=4: round(float(x_) / max(1.0, float(y_)), d_)
                rec["weapon"] = dict(
                    credit=round(H2_WPG[0], 4) if WCR else None, frames=int(wa_[0]), pg=q_(wa_[1], wa_[0], 6), clip_share=q_(wa_[2], wa_[0]),
                    kl=q_(wa_[3], wa_[4], 6),
                    **(dict(wadd=round(float(pol.head2.wadd), 3), hands=q_(wa_[6], wa_[5]), head=q_(wa_[7], wa_[5]), cos=q_(wa_[8], wa_[9]),
                            head_top_his=q_(wa_[10], wa_[9]), his_top_his=q_(wa_[11], wa_[5]),
                            w=dict(wsc=round(float(pol.head2.wsc.weight.norm()), 5), winp=round(float(pol.head2.winp.weight.norm()), 5),
                                   rows=round(float(pol.pi.weight[HAND_O:HAND_O + HAND_D].norm()), 4))) if WPN else {}))
            if True and HB_ACC[0] is not None:                          # (1.5a, C) the habits: their share of league frames, his frag share against each
                ha_ = HB_ACC[0]
                rec["habit"] = dict(p=round(HB_P[0], 4), push=a.habit_push,
                                    frames={n_: int(ha_[i_, 0]) for i_, n_ in enumerate(HB_NAMES)},
                                    frags={n_: [int(ha_[i_, 1]), int(ha_[i_, 2])] for i_, n_ in enumerate(HB_NAMES)},
                                    share={n_: (round(float(ha_[i_, 1] / (ha_[i_, 1] + ha_[i_, 2])), 3) if ha_[i_, 1] + ha_[i_, 2] > 0 else None)
                                           for i_, n_ in enumerate(HB_NAMES)})
        if HEADL:                                                        # (--head) the plan's size, plan_in, the head's part of his target, its
            ha_ = hd_acc.numpy()                                         # values' and win head's losses, the read, its step (first pass)
            rs_ = torch.stack(HO_[1]).sum(0).cpu().numpy() if HO_[1] else np.zeros(3)
            with torch.no_grad():
                pi_o = pol.head.plan_in(HS.plan[:2048]).abs().mean()
                en_o = pol.enc(b_obs[T - 1, :2048].float()).abs().mean()
            te_n = max(1.0, float(ha_[6]))
            rec["head"] = dict(
                plan=round(float(ha_[1] / max(1.0, ha_[0])), 4),                                    # the plan's mean length on his ticks
                plan_in=dict(w=round(float(pol.head.plan_in.weight.norm()), 6), b=round(float(pol.head.plan_in.bias.norm()), 6),
                             share=round(float(pi_o / (en_o + 1e-8)), 5)),                         # what it adds to his fast GRU's input, beside e
                target_share=round(float(ha_[9] / max(1e-9, ha_[9] + ha_[10])), 5),                 # the head's part of his intention's logits (centred)
                target_w=round(float(pol.head.target.weight.abs().mean()), 6), way_w=round(float(pol.head.way.weight.abs().mean()), 6),
                v_loss=round(float(ha_[2] / max(1.0, ha_[3])), 4),
                win=dict(on=HD_WG >= 0, loss=round(float(ha_[4] / te_n), 4),                       # the loss on the true bands' ticks, the share of ticks
                         labelled=round(float(ha_[5] / max(1.0, ha_[0])), 4), ends=int(ha_[6]),     # with a target, those with the true band; there: the chance of the
                         p_true=round(float(ha_[7] / te_n), 4), right=round(float(ha_[8] / te_n), 4),          # true band, called right, and
                         confidence=round(float(ha_[15] / te_n), 4)),                                         # the chance given its own call
                read=dict(entropy=round(float(rs_[0] / max(1.0, rs_[1])), 4),                       # the read's attention entropy (nats, a head)
                          slots=round(float(rs_[2] / max(1.0, rs_[1] / HEADL["read_heads"])), 1),   # the slots it read from
                          full=round(float(rs_[2] / max(1.0, rs_[1] / HEADL["read_heads"])) / HEADL["slots"], 4)),
                kl=dict(target=round(float(klh[I_HEAD] / max(1, kl_n)), 6), way=round(float(klh[W_HEAD] / max(1, kl_n)), 6))
                if old_h is not None else None,
                grad=round(float(ha_[12] / max(1.0, ha_[13])), 4), lr=opt.param_groups[1]["lr"],
                events=round(float((b_ev != 0).float().mean()), 4),                                 # the share of event numbers not zero
                win_games=round(float((b_wg > -0.5).float().mean()), 4) if HD_WG >= 0 else 0.0,    # the share of frames in labelled games
                opp_open=bool(snaps and RM.get("opp_net", opp).head_open),                                           # the league's network has an open head
                ring=RINGH.L if RINGH is not None else 0, secs=[round(hd_secs[0], 2), round(hd_secs[1], 2)])
        if TRK_ON:                                                       # (--track, --info-pay) the readout's lesson and its counters (the rollout's)
            rec["track"] = dict(w=round(trk_w, 4), trunk=a.track_trunk if not BEL else 0.0, parts=TRK_PARTS, every=TRK_EVERY, rollout=R["trk"],
                                **({"src": "belief", "iso": BEL_ISO if trk_w > 0 else None} if BEL else {}))
            if trk_w > 0 and float(tk_acc[-1]) > 0:
                rec["track"]["loss"] = {p_: round(float(tk_acc[i_] / tk_acc[-1]), 4) for i_, p_ in enumerate(track_.PARTS)}
                rec["track"]["frames"] = int(tk_acc[-1])
            if TRZ_ON:
                rec["track"]["z_w"] = round(trz_w, 4)
                rec["track"]["z_parts"] = TRZ_PARTS
                if trz_w > 0 and float(tz_acc[-1]) > 0:
                    rec["track"]["z_loss"] = {p_: round(float(tz_acc[i_] / tz_acc[-1]), 4) for i_, p_ in enumerate(trz_.PARTS)}
        if BTOK:                                                         # (v0.4.1) the brain token: the gate it was played and learnt at, the proof
            rec["btoken"] = dict(gate=round(BTG_R, 5), fed=B_BTOK is not None, cap=a.btoken_cap, open_min=a.btoken_open,
                                 belief_lr=BEL_LR_NOW[0] if BEL else None, iso=BTOK_ISO, effect=BTOK_EFFECT)
            if B_BTOK is not None:
                bb_ = B_BTOK[:, :256].float()
                vi_ = BTOK_L["feats"].index("valid")
                rec["btoken"]["valid"] = round(float(bb_[..., vi_].mean()), 4)
                rec["btoken"]["abs_mean"] = round(float(bb_.abs().mean()), 4)
        if BF:                                                           # (v0.6.1b) the brain's gate it was played and learnt at
            rec["brain_fade"] = dict(g=round(BFG_R, 5), cols=len(BEL_L["fade"]["cols"]), live=False)
        if RF:                                                           # (v0.4.2a) the rule fade: the gate it was played and learnt at; the
            if SF:
                rec["sfade"] = dict(g=round(float(R.get("sfg") or 0.0), 5), cols=len(SF_COLS))   # (1.8) the strategy inputs' gate he played at
            if CF:
                rec["clean_fade"] = dict(g=round(CFG_R, 5), g_next=round(float(CF_G[0]), 5), cols=len(CLEAN_COLS))   # (2.4a) clean-slate inputs' fade
            rec["rule_fade"] = dict(g=round(RFG_R, 5), cap=a.rule_fade_cap, open_min=a.rule_fade_open, opp_g=round(RF_OPP[0], 5),
                                    readers=True, blind=bool(RF_L["blind"]))      # simulators' readers: lives begun on the brain, each reader's
            if True and "brain_lives" in agg:                         # frames on the brain, the place error of the answer each read
                bl_ = np.atleast_1d(agg["brain_lives"]).astype(np.float64)
                br_ = np.atleast_1d(agg.get("brain_read", np.zeros(2 * len(E_.BRAIN_READERS)))).astype(np.float64).reshape(-1, 2)
                be_ = np.atleast_1d(agg.get("brain_err", np.zeros(3 * len(E_.BRAIN_ERR_BINS)))).astype(np.float64).reshape(-1, 3)
                rec["rule_fade"].update(lives=int(bl_[0]), lives_on_brain=round(float(bl_[1] / max(1.0, bl_[0])), 4),
                                        read_on_brain={k_: [int(br_[i_, 0]), round(float(br_[i_, 1] / max(1.0, br_[i_, 0])), 4)]
                                                       for i_, k_ in enumerate(E_.BRAIN_READERS)},
                                        err_by_unseen={k_: dict(n=int(be_[i_, 0]), rule=round(float(be_[i_, 1] / max(1.0, be_[i_, 0])), 1),
                                                                brain=round(float(be_[i_, 2] / max(1.0, be_[i_, 0])), 1))
                                                       for i_, k_ in enumerate(E_.BRAIN_ERR_BINS)})
        if ah_w > 0 and float(ah_acc[NPA_]) > 0:                         # (--ahead) its lesson's parts and the place's error by horizon
            ah_acc = ah_acc.cpu()
            rec["ahead"] = dict(w=round(ah_w, 4), parts=AH_PARTS, race=bool(AH_L.get("race")),
                                loss={p_: round(float(ah_acc[i_] / max(1.0, float(ah_acc[NPA_ + i_]))), 4) for i_, p_ in enumerate(ahead_.PARTS)},
                                frames=[int(ah_acc[NPA_ + i_]) for i_ in range(NPA_)],
                                err_units={"{:g}s".format(h_): round(float(ah_acc[2 * NPA_ + i_] / max(1.0, float(ah_acc[-1]))), 1)
                                           for i_, h_ in enumerate(ahead_.HORIZ)})
        if CTL_REC is not None:                                          # (--control) scored on each label before it is learnt from
            rec["control"] = CTL_REC
        if W24_ON:
            rec["w24"] = dict(g=round(W24G_R, 5), g_next=round(float(W24_GV[0]), 5),
                              w_norm=round(float(pol.w24_mot[2].weight.norm() if W24_MOTOR else pol.w24_emb.weight.norm()), 5),
                              grad=round(float(W24_ACC[0]) / max(1.0, W24_ACC[1]), 6),
                              l2=H2_L2_[0] if H2 else 0.0, motor=int(W24_MOTOR))
        rec["legs_yaw"] = dict(g=round(LYG_R, 5), g_next=round(float(LEGS_YAW_G[0]), 5),
                               yaw_gate=round(LYGG_R, 5), yaw_gate_next=round(float(LEGS_YAW_GATE_G[0]), 5),
                               look_fade=round(LLFG_R, 5), look_fade_next=round(float(LEGS_LOOK_FADE_G[0]), 5))
        if FOD_REC is not None:                                          # (--fight-odds) scored on each label before it is learnt from
            rec["fight"] = FOD_REC
        if SPR_REC is not None:                                          # (--space-read) scored on each row before it is learnt from
            rec["space"] = SPR_REC
        if MS_REC is not None:                                           # (2.1, --map-sense) scored on each sample before it is learnt from
            rec["map_sense"] = MS_REC
        if KN_REC is not None:                                           # (2.1, --known-odds) "does the enemy know where I am"
            rec["known"] = KN_REC
        if SPW_REC is not None:                                          # (2.1, --spawn-odds) "where does he respawn"
            rec["spawn"] = SPW_REC
        if APR_REC is not None:                                          # (2.1, --appraise) scored on each branch before it is learnt from
            rec["appraise"] = APR_REC
        if BR_REC is not None:                                           # (2.1, --branch) this rollout's frozen moments
            rec["branch"] = BR_REC
        if STAY_REC is not None:                                         # (2.1, --stay / --branch-keep) the keep forks: M1's numbers, the stay value's skill
            rec["stay"] = STAY_REC
        if H2:                                                           # (2.1) which pay each network learns from, every update
            rec["pay_of"] = dict(
                hands="the pay table + the win part as today",
                head_old=(("his whole pay (the table + the win part)")),
                head_ins=None,
                **({}))
        if agg.get("fol_n"):                                             # (1.9a, FOLLOW_PAY) of the seat-frames under an instruction: "doing", the pay
            fn_ = float(agg["fol_n"])
            rec["follow"] = dict(seat_secs=round(fn_ * float(E_.DT), 1), doing=round(float(agg.get("fol_doing", 0.0)) / fn_, 4),
                                 pay_per_seat_min=round(float(agg.get("fol_pay", 0.0)) / fn_ / float(E_.DT) * 60.0, 5))
        if agg.get("ji_n"):                                              # (1.9a, JUDGE_ITEMS) the head's stream: its size, the judge's without the
            jn_ = float(agg["ji_n"])                                     # items, and the items' part's (a frame's |change|, the game seats)
            rec["judge_items"] = dict(head_abs=round(float(agg["ji_h"]) / jn_, 7), judge_abs=round(float(agg["ji_w"]) / jn_, 7),
                                      items_abs=round(float(agg["ji_d"]) / jn_, 7))
        if CMB:                                                          # (1.7b) the order's share of the head's term, its KL to the start's
            oa_ = ORDKL_ACC.cpu().numpy()
            rec["ordkl"] = dict(opg=round(H2_OPG_[0], 5), w=round(ORD_KL_[0], 5), ref=ORD_REF is not None, frames=int(oa_[0]),
                                kl=round(float(oa_[1] / max(1.0, oa_[0])), 6), g_kl=round(float(oa_[2] / max(1.0, oa_[4])), 6),
                                g_pg=round(float(oa_[3] / max(1.0, oa_[4])), 6))
            ORDKL_ACC.zero_()
        if WV_REC is not None:                                           # (--win-value) the shadow win value: its lesson, its calibration
            rec["win_value"] = WV_REC
        if AUX_W > 0 and ax_w > 0:                                       # (--aux) each loss, and how well he foretells (first pass of the update)
            def q_(i_, d_=4):
                return round(float(ax_s[i_] / max(1.0, float(ax_n[int(AUX_MI[i_])]))), d_)
            rec["aux"] = dict(w=round(aux_w, 4), trunk=a.aux_trunk, heads=list(AUX_HEADS), frames=list(AUX_FR),
                              loss=dict(place=q_(0), appear=q_(3), fight=round(q_(8, 6) + q_(13, 6), 4), items=round(q_(16, 6) + q_(19, 6), 4)),
                              parts=dict(fight_class=q_(8), fight_damage=q_(13), mega=q_(16), red=q_(19)),
                              place_units=q_(1, 1),                      # (a) the mean distance between where he puts the unseen enemy and where he is
                              appear_deg=[q_(4, 2), q_(5, 2)],           # (b) the mean absolute error of the angle: sideways, up-down
                              fight_right=q_(9),                         # (c) the share of fights called right ...
                              fight_base=dict(neither=q_(10), frag=q_(11), fragged=q_(12)),      # ... and how the labelled fights end
                              damage_points=q_(14, 2),                   # ... the mean error of the damage dealt less taken
                              items_s=[q_(17, 2), q_(20, 2)],            # (d) the mean error in seconds: mega, red armor
                              zero=dict(place_units=q_(2, 1), appear_deg=[q_(6, 2), q_(7, 2)], damage_points=q_(15, 2),      # the same errors had he
                                        items_s=[q_(18, 2), q_(21, 2)]),                                                  # answered nothing (zeros)
                              labelled={k_: round(float(ax_n[i_] / ax_w), 4)       # the share of the learner's frames with each label
                                        for i_, k_ in enumerate(("place", "appear", "fight", "damage", "mega", "red"))},
                              label_s=round(aux_secs, 2))
            if AUX_Q:                                                    # (2026-10-12) each answer as the share called right, beside the share of
                ra_ = rec["aux"]                                         # the commonest true answer ("zero": had he always given that one)

                def g_(i_, j_, d_=4):
                    return round(float(gx_s[i_] / max(1.0, float(gx_n[j_]))), d_)

                def z_(j_):
                    return round(float(gx_h[j_].max() / max(1.0, float(gx_h[j_].sum()))), 4)

                def sh_(j_):
                    return [round(float(x_), 4) for x_ in (gx_h[j_] / max(1.0, float(gx_h[j_].sum()))).tolist()]

                if "target" in AUX_Q:                                    # what the enemy goes for: overall, and with the enemy not in view
                    ra_["loss"]["target"] = g_(0, 0)
                    ra_["target_right"], ra_["target_unseen_right"] = g_(5, 0), g_(10, 5)
                    ra_["zero"].update(target_right=z_(0), target_unseen_right=z_(5))
                    ra_["target_share"] = sh_(0)                         # how often each intention is the true answer (the simulator's INTENTS)
                if "strength" in AUX_Q:                                  # his stack's band; the weapon in his hand (enemy not in view)
                    ra_["loss"]["strength"] = round(g_(1, 1, 6) + g_(2, 2, 6), 4)
                    ra_["parts"].update(band=g_(1, 1), weapon=g_(2, 2))
                    ra_["band_right"], ra_["weapon_right"] = g_(6, 1), g_(7, 2)
                    ra_["zero"].update(band_right=z_(1), weapon_right=z_(2))
                    ra_["band_share"], ra_["weapon_share"] = sh_(1), sh_(2)      # under 75, 75-125, 125-200, over 200; the simulator's WEAPONS
                if "first" in AUX_Q:                                     # who takes the mega, the red armor next: [mega, red]
                    ra_["loss"]["first"] = round(g_(3, 3, 6) + g_(4, 4, 6), 4)
                    ra_["parts"].update(first_mega=g_(3, 3), first_red=g_(4, 4))
                    ra_["first_right"] = [g_(8, 3), g_(9, 4)]
                    ra_["zero"]["first_right"] = [z_(3), z_(4)]
                    ra_["first_share"] = [sh_(3), sh_(4)]                # nobody within the window, he, another player
                    ra_["first_frames"] = AUX_FW
                ra_["labelled"].update({k_: round(float(gx_n[j_] / ax_w), 4)     # the share of the learner's frames with each label
                                        for j_, (k_, h_) in enumerate((("target", "target"), ("band", "strength"), ("weapon", "strength"),
                                                                       ("first_mega", "first"), ("first_red", "first"), ("target_unseen", "target")))
                                        if h_ in AUX_Q})
                if "near" in AUX_Q:                                      # near which landmark the enemy is: [now, later], overall and unseen
                    def n_(i_, j_, d_=4):
                        return round(float(nx_s[i_] / max(1.0, float(nx_n[j_]))), d_)

                    def nz_(j_):
                        return round(float(nx_h[j_].max() / max(1.0, float(nx_h[j_].sum()))), 4)

                    ra_["loss"]["near"] = round(n_(0, 0, 6) + n_(1, 1, 6), 4)
                    ra_["parts"].update(near_now=n_(0, 0), near_later=n_(1, 1))
                    ra_["near_right"], ra_["near_unseen_right"] = [n_(2, 0), n_(3, 1)], [n_(4, 2), n_(5, 3)]
                    ra_["zero"].update(near_right=[nz_(0), nz_(1)], near_unseen_right=[nz_(2), nz_(3)])
                    ra_["near_share"] = [round(float(x_), 4) for x_ in (nx_h[0] / max(1.0, float(nx_h[0].sum()))).tolist()]    # how often each landmark is the nearest now
                    ra_["near_frames"] = AUX_NW
                    ra_["labelled"].update({k_: round(float(nx_n[j_] / ax_w), 4) for j_, k_ in enumerate(("near_now", "near_later", "near_now_unseen", "near_later_unseen"))})
                ra_["guess_s"] = round(guess_secs, 2)                    # the seconds the new labels took (label_s: the four's)
        if AUX_W > 0 and ax_w > 0 and (True or True):               # (v0.2.2) the revised guessing game
            v2_ = dict(tail=bool(True), tail_frames=AUX_TWN, fresh=AUX_FRESH, unseen=bool(True))
            v2_.update(AX2_ST)
            v2_["memory_vs_belief"] = {k_: dict(share=round(float(mb_s[i_, 0]) / max(1.0, float(mb_s[:, 0].sum())), 4),
                                                memory=round(float(mb_s[i_, 1]) / max(1.0, float(mb_s[i_, 0])), 1),
                                                belief=round(float(mb_s[i_, 2]) / max(1.0, float(mb_s[i_, 0])), 1),
                                                memory_nearer=round(float(mb_s[i_, 3]) / max(1.0, float(mb_s[i_, 0])), 4))
                                       for i_, k_ in enumerate(("none", "0-2s", "2-7.5s", "7.5-20s"))}
            v2_["memory_vs_belief"]["all"] = dict(memory=round(float(mb_s[:, 1].sum()) / max(1.0, float(mb_s[:, 0].sum())), 1),
                                                  belief=round(float(mb_s[:, 2].sum()) / max(1.0, float(mb_s[:, 0].sum())), 1),
                                                  memory_nearer=round(float(mb_s[:, 3].sum()) / max(1.0, float(mb_s[:, 0].sum())), 4))
            rec["aux"]["v022"] = v2_
        tr_n_, ov_n_ = float(np.sum(agg.get("rj_tries", 0))), float(np.sum(agg.get("rj_over", 0)))
        RJ_WIN.append([tr_n_, ov_n_])
        while len(RJ_WIN) > 1 and sum(x_[0] for x_ in RJ_WIN[1:]) >= a.rj_teach_window:
            RJ_WIN.pop(0)
        ra_ = rj_acc.cpu().numpy()
        rn_ = np.zeros(7)
        if np.size(agg.get("rj_near", 0)) == 7:
            rn_ = np.asarray(agg["rj_near"], np.float64)
        rec["rj_teach"] = dict(
            w=round(float(rj_w), 5), live=RJ_LIVE[0], fade=round(float(rj_fade), 3), trunk=a.rj_teach_trunk,
            start=None if RJ_T0[0] is None else round(RJ_T0[0], 2), warm=a.rj_teach_warm,
            labelled=int(ra_[0]),                                                                       # the learner's labelled frames (first pass)
            jump=dict(read=int(ra_[1]), p=round(float(ra_[2] / max(1.0, ra_[1])), 4), chose=round(float(ra_[3] / max(1.0, ra_[1])), 4),
                      loss=round(float(ra_[4] / max(1.0, ra_[1])), 4)),                                   # his chance of the jump there, his choices
            fire=dict(read=int(ra_[5]), p=round(float(ra_[6] / max(1.0, ra_[5])), 4), chose=round(float(ra_[7] / max(1.0, ra_[5])), 4),
                      loss=round(float(ra_[8] / max(1.0, ra_[5])), 4)),
            both=round(float(ra_[9] / max(1.0, ra_[10])), 4),                                            # jump and fire both, where both were read
            tries=int(tr_n_), over=round(ov_n_ / max(1.0, tr_n_), 3), shots=int(agg.get("rj_shots", 0)),
            near=dict(zip(("frames", "floor_edge", "floor_reach", "ready", "labelled"), (int(x_) for x_ in rn_[:5]))),   # (the simulators: his
            pitch_reach=round(float(rn_[5] / max(1.0, rn_[2])), 1), pitch_edge=round(float(rn_[6] / max(1.0, rn_[1])), 1),   # frames in the
            #                                                          tries; on the floor within 120 u of the take-off, within the label's
            #                                                          reach, the launcher ready there, labelled; his mean view pitch there)
            window=[float(sum(x_[0] for x_ in RJ_WIN)), float(sum(x_[1] for x_ in RJ_WIN))])
        if "qhand" in agg:                                               # (--hand-teach) the weapon in his hand with nobody in view for 1 s or more:
            QH_ = np.asarray(agg["qhand"], np.float64).reshape(3, 4, -1)      # the simulators' counters (his counted seats, in games), also with the lesson off
            QM_, QS_ = np.asarray(agg["qhand_meet"], np.float64), np.asarray(agg["qhand_sw"], np.float64)
            QO_, QP_ = (np.asarray(agg[k_], np.float64).reshape(2, 4, -1) for k_ in ("qhand_on", "qhand_pro"))
            ha_ = hd_acc.cpu().numpy()
            WI_ = {w_: i_ for i_, w_ in enumerate(WEAPONS)}

            def sh_(x_, ws_=None, d_=4):                                 # the share of the frames x_ (by weapon) with one of ws_ in hand; None: no frames
                return (round(float(sum(x_[WI_[w_]] for w_ in ws_) / x_.sum()), d_) if ws_ else
                        {w_: round(float(x_[i_] / x_.sum()), d_) for w_, i_ in WI_.items() if x_[i_] > 0}) if x_.sum() > 0 else None

            def tv_(a_, b_):                                             # half the sum of the differences of two rows of shares (0: the same)
                return round(float(0.5 * np.abs(a_ / a_.sum() - b_ / b_.sum()).sum()), 4) if a_.sum() > 0 and b_.sum() > 0 else None
            rec["hand_teach"] = dict(
                w=round(hd_w, 4), trunk=a.hand_teach_trunk, on=False,
                redraw_s=float(getattr(E_, "HAND_TEACH_REDRAW", 0.0)),
                loss=None,                    # cross-entropy against the target, a labelled reading
                kl=None,            # ... less the target's own entropy: 0 = he chooses as the target
                labelled=None,                 # the share of the learner's frames with a label,
                read=None,                     # ... and with a label his hand reads (the lesson's frames)
                p_change=None,   # a choice other than "keep" at such a reading: his chance, the target's
                # THE MEASURES (the simulators' count; bands: an enemy in view under 5 s ago, 5 to 15 s, over 15 s, nobody seen yet in this round)
                unseen_min=round(float(QH_.sum() * DT_MIN), 2),                                            # player-minutes with nobody in view for 1 s or more
                time=dict(travelling=round(float(QH_[0].sum() / max(1.0, QH_.sum())), 4), holding=round(float(QH_[1].sum() / max(1.0, QH_.sum())), 4),
                          neither=round(float(QH_[2].sum() / max(1.0, QH_.sum())), 4)),                    # of that time: at 200 or more and not in a hold; in a hold; neither
                humming=[sh_(QH_[:, b_].sum(0), ("rg", "lg")) for b_ in range(4)],                       # rail or lightning in hand, by band: all of that time
                humming_travelling=[sh_(QH_[0, b_], ("rg", "lg")) for b_ in range(4)],                   # ... travelling alone (the pros: 0.28, 0.12, 0.09)
                rockets=dict(travelling=sh_(QH_[0].sum(0), ("rl",)), holding=sh_(QH_[1].sum(0), ("rl",)), neither=sh_(QH_[2].sum(0), ("rl",))),   # rockets in hand (the pros holding: 0.82)
                in_hand=sh_(QH_.sum((0, 1))),                                                              # every weapon's share of that time
                meet=sh_(QM_), meets=int(QM_.sum()),                                                       # the weapon in his hand as an enemy comes into view after 1 s or more out of it
                changes_a_minute=round(float(QS_[0] / max(1e-9, QS_[1] * DT_MIN)), 2),                    # changes of the weapon in his hand a minute of that time
                on_label=dict(frames=int(QO_.sum()),                                                       # the frames the lesson would label (he owns two or more of the row's weapons):
                              share=round(float(QO_.sum() / max(1.0, QH_.sum())), 4),                      # ... their share of the time with nobody in view,
                              his=dict(travelling=sh_(QO_[0].sum(0)), holding=sh_(QO_[1].sum(0))),         # ... his hand on them,
                              pros=dict(travelling=sh_(QP_[0].sum(0)), holding=sh_(QP_[1].sum(0))),        # ... the pros' shares of what he owned there,
                              gap=dict(travelling=tv_(QO_[0].sum(0), QP_[0].sum(0)), holding=tv_(QO_[1].sum(0), QP_[1].sum(0)))))    # ... and how far apart (0 to 1)
        if "hop_pay" in agg:                                             # (HOP_PAY) speed gained from hop to hop: what it paid, how often
            pm_ = max(1e-9, NP * T * DT_MIN)
            rec["hop"] = dict(pay_per_player_min=round(float(agg["hop_pay"] / pm_), 4), paying_per_min=round(float(agg.get("hop_n", 0) / pm_), 2),
                              takeoffs_per_min=round(float(agg.get("hop_takeoffs", 0) / pm_), 2), chains_per_min=round(float(agg.get("hop_chains", 0) / pm_), 2))
        if "rg_far" in agg:                                              # (RG_FAR_PRICE) the far rail's fixed price
            rf_ = np.atleast_1d(agg["rg_far"]).astype(np.float64)
            pm_ = max(1e-9, NP * T * DT_MIN)
            rec["rg_far"] = dict(price=float(getattr(E_, "RG_FAR_PRICE", 0.0)), dist=float(getattr(E_, "RG_FAR_DIST", 0.0)),
                                 rail_shots_per_player_min=round(float(rf_[0] / pm_), 3), far_share=round(float(rf_[1] / max(1.0, rf_[0])), 3),
                                 far_price_mean=round(float(rf_[2] / max(1.0, rf_[1])), 4),          # what a far shot cost
                                 base_price_mean=round(float(rf_[3] / max(1.0, rf_[1])), 4))         # ... and what SHOT_COST would have asked
        if "big_seq" in agg:                                             # (BIG_PICK_SEQ) the big three by order a life: pickups and pay a player-minute
            bs_ = np.atleast_1d(agg["big_seq"]).astype(np.float64)
            pm_ = max(1e-9, NP * T * DT_MIN)
            rec["big_seq"] = dict(sizes=list(getattr(E_, "BIG_PICK_SEQ", ())),
                                  pickups_per_player_min=[round(float(x_ / pm_), 4) for x_ in bs_[:3]],     # first, second, third
                                  pay_per_player_min=round(float(bs_[3:].sum() / pm_), 4),
                                  pay_by_order_per_player_min=[round(float(x_ / pm_), 4) for x_ in bs_[3:]])
        if "hop_chain" in agg:                                           # (HOP_CHAIN) chains of hops: how many, how long, what they paid
            hc_ = np.atleast_1d(agg["hop_chain"]).astype(np.float64)
            C_ = {k_: i_ for i_, k_ in enumerate(E_.HC_COLS)}
            hh_ = hc_[len(E_.HC_COLS):]                                  # ended chains by length 1 .. HC_BINS (and over)
            ln_ = np.arange(1, len(hh_) + 1)
            n2_ = hh_[1:].sum()                                          # (a chain: two hops or more)
            cs_ = np.cumsum(hh_[1:]) / max(1.0, n2_)
            ch_ = max(1.0, hc_[C_["gained"]] + hc_[C_["kept"]] + hc_[C_["lost"]])
            pm_ = max(1e-9, NP * T * DT_MIN)
            rec["hop_chain"] = dict(chains_per_min=round(float(n2_ / pm_), 3), mean_len=round(float((hh_[1:] * ln_[1:]).sum() / max(1.0, n2_)), 2),
                                    p95_len=int(ln_[1:][min(len(cs_) - 1, int(np.searchsorted(cs_, 0.95)))]) if n2_ > 0 else 0,
                                    pay_per_player_min=round(float(hc_[C_["pay"]] / pm_), 4), paid_per_min=round(float(hc_[C_["paid"]] / pm_), 2),
                                    takeoffs_per_min=round(float(hc_[C_["takeoffs"]] / pm_), 2),
                                    gained=round(float(hc_[C_["gained"]] / ch_), 3), kept=round(float(hc_[C_["kept"]] / ch_), 3),
                                    lost=round(float(hc_[C_["lost"]] / ch_), 3), unpaid=round(float(hc_[C_["kept_unpaid"]] / max(1.0, hc_[C_["gained"]] + hc_[C_["kept"]])), 3),
                                    in_view=dict(takeoffs_per_min=round(float(hc_[C_["takeoffs_view"]] / max(1e-9, hc_[C_["frames_view"]] * DT_MIN)), 2),   # (the owner, 2026-10-19:
                                                 unseen_takeoffs_per_min=round(float(hc_[C_["takeoffs"]] / max(1e-9, (hc_[C_["frames"]] - hc_[C_["frames_view"]]) * DT_MIN)), 2),   # no jumping in fights)
                                                 share_of_time=round(float(hc_[C_["frames_view"]] / max(1.0, hc_[C_["frames"]])), 3),
                                                 chains_ended=int(hc_[C_["ended_view"]])))
        if "jump_every" in agg:                                          # (JUMP_EVERY) the thumb between the hand's readings and on them
            je_ = np.atleast_1d(agg["jump_every"]).astype(np.float64)
            pm_ = max(1e-9, NP * T * DT_MIN)
            rec["jump_every"] = dict(presses_per_min=round(float((je_[1] + je_[2]) / pm_), 2),
                                     presses_between=round(float(je_[1] / max(1.0, je_[1] + je_[2])), 3),
                                     releases_between=round(float(je_[3] / max(1.0, je_[3] + je_[4])), 3))
        if "key_sets" in agg:                                            # (3.0c, --key-sets) his key outputs' frames: the share where his draw alone would
            ksa_ = np.asarray(agg["key_sets"], np.float64).reshape(len(KS_HEADS), 3)     # have played so (free), where every value would (no choice:
            rec["key_sets"] = {nm_: dict(free=round(float(x_[0] / max(1.0, x_[2])), 4), locked=round(float(x_[1] / max(1.0, x_[2])), 4),   # a locked
                                         partly=round(float((x_[2] - x_[0] - x_[1]) / max(1.0, x_[2])), 4), frames=int(x_[2]))    # finger), the rest
                               for nm_, x_ in zip(("forward", "strafe", "vertical", "fire", "weapon", "walk"), ksa_)}
        if "games" in agg:                                               # (GAME_P, LATE_P, WIN_PAY) the whole games and late rounds that ended in this rollout
            g_ = np.atleast_1d(agg["games"]).astype(np.float64)        # (the simulator's GAMES_COLS)
            n_, l_ = max(1.0, g_[0] + g_[1]), max(1.0, g_[4])
            rec["games"] = dict(whole=int(g_[0]), late=int(g_[1]), begun=int(g_[15]), level_at_the_limit=int(g_[2]),
                                frags_a_whole_game=round(float(g_[3] / max(1.0, g_[0])), 1),
                                time_share=dict(whole=round(float(g_[13] / max(1.0, T * n_groups)), 4),             # of all the groups' time
                                                late=round(float(g_[14] / max(1.0, T * n_groups)), 4)),
                                league=dict(games=int(g_[4]), won=int(g_[5]), drawn=int(g_[6]), lost=int(g_[7]),     # his seat against the league's, in the
                                            frag_diff=round(float(g_[8] / l_), 2),                                 # league half of the matches (the league's
                                            win_pay_a_game=round(float(g_[9] / l_), 3),                            # network changes with every rollout)
                                            flat_pay_a_game=round(float(g_[10] / l_), 3),
                                            opponent_now="anchor" if (R_SN and R_VA) else "snapshot" if R_SN else "himself"),
                                pay_size=dict(win=round(float(g_[11] / n_), 3), flat=round(float(g_[12] / n_), 3)),  # the first seat's pay a game, without its sign
                                by_map={m_: [int(x_) for x_ in np.atleast_1d(v_["games"])[[0, 1, 4, 5, 6, 7]]]       # whole, late; league: games, won, level, lost
                                        for m_, v_ in agg_map.items() if "games" in v_ and float(np.atleast_1d(v_["games"])[[0, 1]].sum()) > 0})
        if "pay_terms" in agg and hasattr(E_, "PAY_TERMS"):              # (PAY_SPLIT, record only) his pay by term, his counted seats: a
            PT_ = np.asarray(agg["pay_terms"], np.float64).reshape(3, -1)  # player-minute's worth in every round and in whole games, and the
            pmh_ = max(1e-9, 0.5 * NP * T * DT_MIN)                      # share of the pay's size (|x| summed) by term
            sz_ = max(1e-12, float(PT_[2].sum()))
            rec["pay_terms"] = dict(per_player_min={k_: round(float(PT_[0, i_] / pmh_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[2, i_] > 0},
                                    games={k_: round(float(PT_[1, i_] / pmh_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[1, i_] != 0},
                                    size_share={k_: round(float(PT_[2, i_] / sz_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[2, i_] > 0},
                                    total_per_player_min=round(float(PT_[0].sum() / pmh_), 4))
        if "win_shadow" in agg:                                          # (WIN_SHADOW, record only) what WIN_PAY would have paid him in
            WS_ = np.atleast_1d(agg["win_shadow"]).astype(np.float64)    # whole games beside the flat frag pay it would take out (WS_COLS)
            wm_ = max(1e-9, float(WS_[4]) * DT_MIN)
            rec["win_shadow"] = dict(minutes=round(float(WS_[4]) * DT_MIN, 1), win_per_player_min=round(float(WS_[0] / wm_), 4),
                                     win_size_per_player_min=round(float(WS_[1] / wm_), 4), flat_per_player_min=round(float(WS_[2] / wm_), 4),
                                     flat_size_per_player_min=round(float(WS_[3] / wm_), 4),
                                     size_ratio_win_to_flat=round(float(WS_[1] / max(1e-9, WS_[3])), 4))
        if VW_[1] > 0:                                                   # (v0.6.1, --value-warm) the critic's warm-up: on in this update, its span
            rec["value_warm"] = dict(on=bool(VW_ON), start=int(VW_[0]), n=int(VW_[1]), left=max(0, int(VW_[0] + VW_[1] - update - 1)),
                                     v_loss=round(float(VL_ACC[0]) / max(1, VL_ACC[1]), 6) if VL_ACC[0] is not None else None,
                                     v_loss_last=round(float(VL_ACC[2]) / max(1, VL_ACC[3]), 6) if VL_ACC[2] is not None else None)
        if "win_shape" in agg:                                           # (v0.6.1, WIN_SHAPE_K) the shaping's sizes a player-minute in games
            WH_ = np.atleast_1d(agg["win_shape"]).astype(np.float64)     # (the simulator's WSH_COLS)
            hm_ = max(1e-9, float(WH_[0]) * DT_MIN)
            rec["win_shape"] = dict(minutes=round(float(WH_[0]) * DT_MIN, 1), per_player_min=round(float(WH_[1] / hm_), 4),
                                    size=round(float(WH_[2] / hm_), 4), cut_sum=round(float(WH_[3]), 4), cuts=int(WH_[4]))
        if "win_blend" in agg:                                           # (v0.5.1, WIN_W / FADE_V) the blend's sizes a player-minute in games
            WB_ = np.atleast_1d(agg["win_blend"]).astype(np.float64)     # (the simulator's WB_COLS): for sizing WIN_GAIN, the win part at
            bm_ = max(1e-9, float(WB_[0]) * DT_MIN)                      # G = 1 against the combat pay it replaces
            rec["win_blend"] = dict(minutes=round(float(WB_[0]) * DT_MIN, 1), win_g1_per_player_min=round(float(WB_[1] / bm_), 4),
                                    win_g1_size=round(float(WB_[2] / bm_), 4), combat_per_player_min=round(float(WB_[3] / bm_), 4),
                                    combat_size=round(float(WB_[4] / bm_), 4), other_size=round(float(WB_[5] / bm_), 4),
                                    paid_size=round(float(WB_[6] / bm_), 4), blend_frames=int(WB_[7]),
                                    combat_to_win_g1=round(float(WB_[4] / max(1e-9, WB_[2])), 3))
        if "win_end" in agg:                                             # (WIN_END, v0.6.2) the games paid their result on their last frame
            WE_ = np.atleast_1d(agg["win_end"]).astype(np.float64)
            rec["win_end"] = dict(games=int(WE_[0]), term_mean_abs=round(float(WE_[1] / max(1.0, WE_[0])), 4),
                                  over_tenth=round(float(WE_[2] / max(1.0, WE_[0])), 4))
        if "open" in agg:                                               # (OPENINGS) the pros' spawn openings as the item rule's label, his seats
            def open_(o_):                                               # (the simulator's OPEN_COLS)
                o_ = np.atleast_1d(o_).astype(np.float64)
                at_ = max(1.0, o_[1] + o_[2])
                return dict(lives=int(o_[0]),                                                        # his lives begun in games
                            with_opening=round(float((o_[1] + o_[2]) / max(1.0, o_[0])), 4),         # ... the share at a spawn point (an opening's label),
                            general_rule=round(float(o_[2] / at_), 4),                               # of them by the general rule (too little data),
                            avoid_changed=round(float(o_[3] / at_), 4),                              # with the second pickup changed by the believed enemy,
                            avoid_left_none=round(float(o_[4] / at_), 4),                            # ... to nothing (the normal rule spoke)
                            label_readings=int(o_[5]),                                               # readings of his intention with an opening's label
                            agree=round(float(o_[6] / max(1.0, o_[5])), 4),                          # ... his choice was the label
                            first_taken=round(float(o_[7] / at_), 4),                                # lives that took the first pickup named in the window,
                            second_taken=round(float(o_[8] / at_), 4),                               # ... and a second one of the opening
                            first_big_s=round(float(o_[9] / max(1.0, o_[10])), 2),                   # seconds to the first big pickup of a life
                            lives_with_a_big_pickup=round(float(o_[10] / max(1.0, o_[0])), 4))
            rec["openings"] = dict(open_(agg["open"]), by_map={m_: open_(v_["open"]) for m_, v_ in agg_map.items() if "open" in v_})
        if "moments" in agg:                                             # (MID_START_P, SPAWN_START_P) rounds begun from saved moments of whole games
            mo_ = np.atleast_1d(agg["moments"]).astype(np.float64)       # (the simulator's MOMENT_COLS)
            rec["moments"] = dict(mid_begun=int(mo_[0]), spawn_begun=int(mo_[1]), mid_ended=int(mo_[2]), spawn_ended=int(mo_[3]),
                                  no_moment_yet=int(mo_[4]),                                           # asked for with none saved: a whole game or a drill instead
                                  time_share=dict(mid=round(float(mo_[5] / max(1.0, T * n_groups)), 4),  # of all the groups' time
                                                  spawn=round(float(mo_[6] / max(1.0, T * n_groups)), 4)),
                                  saved=dict(spawn=int(mo_[7]), mid=int(mo_[8])),
                                  respawns=int(mo_[9]), with_a_believed_enemy=round(float(mo_[10] / max(1.0, mo_[9])), 4),
                                  league_mid=dict(games=int(mo_[11]), won=int(mo_[12]), drawn=int(mo_[13]), lost=int(mo_[14])),
                                  by_map={k_: [int(x_) for x_ in np.atleast_1d(v_["moments"])[[0, 1, 4, 7, 8]]]     # mid begun, spawn begun, none saved, saved spawn, saved mid
                                          for k_, v_ in agg_map.items() if "moments" in v_})
        if "rail_start" in agg:                                          # (RAIL_START_P) rail range starts: both at long range, the rail in hand
            rs_ = np.atleast_1d(agg["rail_start"]).astype(np.float64)    # (the simulator's RAIL_START_COLS)
            bd_ = ("near", "mid", "far")

            def rs_rec(x_):
                return dict(begun=int(x_[0]), ended=int(x_[2]), no_moment_yet=int(x_[1]),
                            time_share=round(float(x_[3] / max(1.0, T * n_groups)), 4),                    # of all the groups' time
                            early_share=round(float(x_[4] / max(1.0, T * n_groups)), 4),                   # ... in a start's first 10 s
                            shots={b_: int(x_[5 + k_]) for k_, b_ in enumerate(bd_)}, hits={b_: int(x_[8 + k_]) for k_, b_ in enumerate(bd_)},
                            frags={b_: int(x_[11 + k_]) for k_, b_ in enumerate(bd_)},
                            hit_rate={b_: round(float(x_[8 + k_] / max(1.0, x_[5 + k_])), 3) for k_, b_ in enumerate(bd_)},
                            first_shot_10s=round(float(x_[15] / max(1.0, x_[14])), 3),                     # counted seats with a rail shot within 10 s,
                            first_shot_s=round(float(x_[16] / max(1.0, x_[15])), 2),                       # ... and the seconds to it
                            start_distance=int(x_[18] / max(1.0, x_[0])), other_pair=int(x_[17]),
                            league=dict(games=int(x_[19]), won=int(x_[20]), drawn=int(x_[21]), lost=int(x_[22])))
            rec["rail_start"] = dict(rs_rec(rs_), p=float(getattr(E_, "RAIL_START_P", 0.0)), secs=float(getattr(E_, "RAIL_START_LEN", 0.0)),
                                     by_map={k_: rs_rec(np.atleast_1d(v_["rail_start"]).astype(np.float64))
                                             for k_, v_ in agg_map.items() if "rail_start" in v_})
        if "pro_start" in agg:                                           # (PRO_START_P) pro starts: rounds begun at moments of the pros' duels
            ps_ = np.atleast_1d(agg["pro_start"]).astype(np.float64)     # (the simulator's PRO_START_COLS)

            def ps_rec(x_):
                return dict(begun=int(x_[0]), ended=int(x_[1]),
                            time_share=round(float(x_[2] / max(1.0, T * n_groups)), 4),                    # of all the groups' time
                            early_share=round(float(x_[3] / max(1.0, T * n_groups)), 4),                   # ... in a start's first 10 s
                            frags=int(x_[8]), frags_counted=int(x_[9]), big_pickups=int(x_[10]), big_pickups_counted=int(x_[11]),
                            pickups=int(x_[12]), start_lead=round(float(x_[13] / max(1.0, x_[0])), 2),
                            start_clock=round(float(x_[16] / max(1.0, x_[0])), 1),
                            counted_seats=int(x_[14]), worked_out_stack=round(float(x_[15] / max(1.0, x_[14])), 3),
                            frag_share_counted=round(float(x_[17] / max(1.0, x_[18])), 3),
                            league=dict(games=int(x_[4]), won=int(x_[5]), drawn=int(x_[6]), lost=int(x_[7])))
            rec["pro_start"] = dict(ps_rec(ps_), p=float(getattr(E_, "PRO_START_P", 0.0)), secs=float(getattr(E_, "PRO_START_LEN", 0.0)),
                                    by_map={k_: ps_rec(np.atleast_1d(v_["pro_start"]).astype(np.float64))
                                            for k_, v_ in agg_map.items() if "pro_start" in v_})
        if "gen_start" in agg:                                           # (GEN_START_SHARE) the generated starts
            gs_ = np.atleast_1d(agg["gen_start"]).astype(np.float64)
            rec["gen_start"] = dict(begun=int(gs_[0]), near=int(gs_[1]), owned_per_seat=round(float(gs_[2] / max(1.0, 2 * gs_[0])), 3),
                                    big_in_hand=round(float(gs_[3] / max(1.0, 2 * gs_[0])), 3), bias_reads=int(gs_[4]),
                                    share=float(getattr(E_, "GEN_START_SHARE", 0.0)))
        if "people_start" in agg:                                        # (PEOPLE_START_SHARE, MOMENT_WEIGHTED) the pro starts from people's games
            pp_ = np.atleast_1d(agg["people_start"]).astype(np.float64)   # (the simulator's PEOPLE_START_COLS)
            rec["people_start"] = dict(begun=int(pp_[0]), counted_seats=int(pp_[1]), as_the_person=int(pp_[2]), weighted_draws=int(pp_[3]),
                                       share=float(getattr(E_, "PEOPLE_START_SHARE", 0.0)), weighted=int(getattr(E_, "MOMENT_WEIGHTED", 0)))
        if "run_item" in agg:                                            # (RUN_TARGET_W) item runs to the map's weighted targets
            ri_ = np.atleast_1d(agg["run_item"]).astype(np.float64)
            rec["run_item"] = dict(begun=int(ri_[0]), weighted=int(getattr(E_, "RUN_TARGET_W", 0)),
                                   targets={E_.INTENTS[j_]: int(ri_[1 + j_]) for j_ in range(len(E_.INTENTS)) if ri_[1 + j_] > 0},
                                   by_map={k_: int(np.atleast_1d(v_["run_item"])[0]) for k_, v_ in agg_map.items() if "run_item" in v_})
        ia_, ic_ = IF_ACC.cpu().numpy(), IF_CNT.cpu().numpy()
        by_ = {}
        un_ = {}
        for j_, m_ in enumerate(IF_MAPS):
            if ic_[j_] <= 0:
                continue
            mp_ = {E_.INTENTS[k_]: round(float(ia_[j_, k_] / ic_[j_]), 4) for k_ in np.nonzero(IF_OK[j_])[0]}
            by_[m_] = mp_
            lo_ = {k_: v_ for k_, v_ in mp_.items() if v_ < IF_LIVE[1]}
            if lo_:
                un_[m_] = lo_
        ls_ = IF_LS.cpu().numpy()
        rec["item_floor"] = dict(w=IF_LIVE[0], floor=IF_LIVE[1], under=un_, by_map=by_, term=round(float(ls_[0]), 5),
                                 grad_floor=round(float(ls_[1]), 6), grad_bonus=round(float(ls_[2]), 6), grad_pg=round(float(ls_[3]), 6))
        if "overtime" in agg:                                            # (OVERTIME) games level at the limit played on, 120 s a period
            ot_ = np.atleast_1d(agg["overtime"]).astype(np.float64)      # (the simulator's OT_COLS)
            rec["overtime"] = dict(games=int(ot_[0]), periods=int(ot_[1]), ended_with_a_lead=int(ot_[2]), level_at_the_cap=int(ot_[3]),
                                   time_share=round(float(ot_[4] / max(1.0, T * n_groups)), 4),          # of all the groups' time
                                   league=dict(games=int(ot_[5]), won=int(ot_[6]), drawn=int(ot_[7]), lost=int(ot_[8])),
                                   by_map={k_: [int(x_) for x_ in np.atleast_1d(v_["overtime"])[[0, 1, 3]]]     # to overtime, periods, level at the cap
                                           for k_, v_ in agg_map.items() if "overtime" in v_})
        wa_ = wy_acc.cpu().numpy()
        WR_, WD_, WF_ = (np.atleast_1d(agg.get(k_, np.zeros(z_))).astype(np.float64) for k_, z_ in (("way_reads", 3), ("way_done", 3), ("way_frames", 4)))
        wm_ = way_measure(WAY_STORE, WAY_KEEP, WAY_MIN)
        rec["ways"] = dict(on=False,
                           reads=[round(float(x_), 4) for x_ in wa_[5:8] / max(1.0, wa_[0])],        # the learner's readings of his way: the share on the shortest, the second, the third (what he drew),
                           p=[round(float(x_), 4) for x_ in wa_[2:5] / max(1.0, wa_[0])],            # ... the chance his network gave each,
                           entropy=round(float(wa_[1] / max(1.0, wa_[0])), 4),                       # ... its entropy (all alike: 1.0986),
                           read_frames=round(float(wa_[0] / max(1.0, float(b_w.sum()))), 5),         # ... the share of his frames it was read on
                           reads_sim=[round(float(x_), 4) for x_ in WR_ / max(1.0, WR_.sum())],      # the same by the simulators' count (his seats, every reading)
                           trips=[round(float(x_), 4) for x_ in WD_ / max(1.0, WD_.sum())],          # his finished trips (an item taken, a place reached) by the way he was on
                           time=[round(float(x_), 4) for x_ in WF_[:3] / max(1.0, WF_[:3].sum())],   # his time in games with a target and a way to it, by way
                           differs=round(float(WF_[3] / max(1.0, WF_[1] + WF_[2])), 4),              # of his time on the second or third: where it differs from the shortest from there
                           changes_per_player_min=round(float(agg.get("way_changes", 0)) / max(1e-9, NP * T * DT_MIN), 3),   # changes of the way alone
                           pay_per_player_min=[round(float(x_) / max(1e-9, NP * T * DT_MIN), 4)                    # what the ways of his trips paid, and what
                                               for x_ in np.atleast_1d(agg.get("way_pay", np.zeros(2)))],          # trips given up gave back
                           commonest=round(float(np.mean([v_["commonest"] for v_ in wm_.values()])), 1) if wm_ else None,   # THE MEASURE: of his trips between the same
                           by_map={m_: v_["commonest"] for m_, v_ in wm_.items()},                   # two places, the share on the commonest way, per cent (the pros 43, v0.1 57);
                           pairs=sum(v_["pairs"] for v_ in wm_.values()),                            # by map; the pairs and trips it is counted over
                           counted=sum(v_["trips"] for v_ in wm_.values()),                          # (the newest WAY_KEEP of a pair with WAY_MIN or more);
                           trips_per_player_min=round(float(agg.get("way_trips_n", 0)) / max(1e-9, NP * T * DT_MIN), 3))     # the trips between two places that came in
        la_, lf_ = lt_acc.cpu().numpy(), lt_fr.cpu().numpy()
        KP_ = np.asarray(agg.get("legs_keep", np.zeros((2, 7))), np.float64).reshape(2, 7)   # (the simulator's counters: carried, withheld)

        def kp_(r_):
            k_ = KP_[r_]
            return dict(stretches=int(k_[0]),                                       # stretches begun (his switch turned on), his seats only
                        frames=int(k_[1]),                                          # frames with a label,
                        fast=round(float(k_[2] / max(1.0, k_[1])), 4),              # ... the share of them at 400 units a second or more,
                        speed=int(k_[3] / max(1.0, k_[1])),                         # ... his mean speed on them,
                        runs=int(k_[4]), runs_2s=int(k_[5]),                        # runs of such frames begun, runs that lasted two seconds,
                        gain_2s=round(float(k_[6] / max(1.0, k_[5])), 1))           # ... the mean speed gained in their first two seconds
        rec["legs_teach"] = dict(w=round(lt_w, 4), trunk=a.legs_teach_trunk,
                                 loss=round(float((la_[:, 1] / np.maximum(1.0, la_[:, 0])).sum()), 4),                 # the four outputs' losses added,
                                 loss_by=[round(float(x_), 4) for x_ in la_[:, 1] / np.maximum(1.0, la_[:, 0])],       # ... and apart: forward, sideways, jump, turn
                                 labelled=round(float(lf_[1] / max(1.0, lf_[0])), 4),                                  # the share of the learner's frames with a label
                                 agree=[round(float(x_), 4) for x_ in la_[:, 2] / np.maximum(1.0, la_[:, 0])],         # his likeliest choice is the label's, by output
                                 p_label=[round(float(x_), 4) for x_ in la_[:, 3] / np.maximum(1.0, la_[:, 0])],       # the chance he gives the label, by output
                                 withheld=round(float(lf_[2] / max(1.0, lf_[1])), 4),                                  # the share of the labelled frames in withheld stretches
                                 agree_withheld=[round(float(x_), 4) for x_ in la_[:, 5] / np.maximum(1.0, la_[:, 4])] if lf_[2] > 0 else None,
                                 carried=kp_(0), held=kp_(1))
        with torch.no_grad():                                        # it has moved in this process (largest, and the sum against its size)
            mv_ = [float((p_ - p0_).abs().max()) for p_, p0_ in zip(pol.legs.parameters(), LEGS_W0)]
            mr_ = float(sum(float((p_ - p0_).abs().sum()) for p_, p0_ in zip(pol.legs.parameters(), LEGS_W0))
                        / max(1e-12, sum(float(p0_.abs().sum()) for p0_ in LEGS_W0)))
        rec["legs_learn"] = dict(rate=a.legs_learn, lr=opt.param_groups[LEGS_GROUP]["lr"], lr_rest=opt.param_groups[0]["lr"], ent_w=a.legs_ent,
                                 share=round(float(ll_acc[1] / max(1.0, float(ll_acc[0]))), 4),
                                 kl=round(float(ll_acc[2] / max(1.0, float(ll_acc[3]))), 6),
                                 first_err=float(ll_acc[4]), entropy=round(float(ll_acc[5] / max(1.0, float(ll_acc[1]))), 4),
                                 grad=round(float(ll_acc[6] / max(1.0, float(ll_acc[7]))), 4),
                                 moved_max=round(max(mv_), 7), moved_rel=round(mr_, 8))
        SO_ = np.atleast_1d(agg.get("solo", np.zeros(2)))
        sp_ = float(SO_[1] / SO_[0]) if SO_[0] > 0 else None
        f0_ = FADE[0]
        rec["solo"] = dict(frames=int(SO_[0]), speed=round(sp_, 1) if sp_ is not None else None,
                           switch_games=round(float(np.atleast_1d(agg.get("legs", np.zeros(8)))[4] / max(1.0, float(np.atleast_1d(agg.get("legs", np.zeros(8)))[5]))), 4),
                           fade=round(f0_, 3), fade_next=round(FADE[0], 3))
        if "aw_bel" in agg and float(np.atleast_1d(agg["aw_bel"])[0]) > 0:   # (AWARE_LOG) the awareness counters, his seats in games
            B_, U_, V_, O_, S_ = (np.atleast_1d(agg[k_]) for k_ in ("aw_bel", "aw_tru", "aw_speed", "aw_off", "aw_snd"))
            ns_ = float(S_[:21].sum())
            cs_ = np.cumsum(S_[:21])
            med_ = (float(np.searchsorted(cs_, ns_ / 2.0)) + 0.5) * 0.1 if ns_ > 0 else None
            M_ = np.atleast_1d(agg.get("aw_emg", np.zeros(4)))
            rec["aware"] = dict(look_on_belief=round(float(B_[1] / max(1.0, B_[0])), 4), look_on_truth=round(float(U_[1] / max(1.0, U_[0])), 4),
                                look_on_emergence=dict(share=round(float(M_[1] / max(1.0, M_[0])), 4), frames=int(M_[0]), no_way=int(M_[2]),
                                                       at_belief=round(float(M_[3] / max(1.0, M_[0])), 3)),
                                sound_turn=dict(n=int(ns_), median_s=(round(med_, 2) if med_ is not None and med_ <= 2.0 else "never"),
                                                within_1s=round(float(S_[:10].sum() / max(1.0, ns_)), 4), never=round(float(S_[20] / max(1.0, ns_)), 4),
                                                already_facing=int(S_[21])),
                                speed=dict(in_view=int(V_[1] / max(1.0, V_[0])), unseen_near=int(V_[3] / max(1.0, V_[2])), unseen_far=int(V_[5] / max(1.0, V_[4]))),
                                share=dict(in_view=round(float(V_[0] / max(1.0, V_[0] + V_[2] + V_[4])), 3), unseen_near=round(float(V_[2] / max(1.0, V_[0] + V_[2] + V_[4])), 3)),
                                takeoffs_per_min=dict(in_view=round(float(O_[0] / max(1e-9, V_[0] * DT_MIN)), 1), unseen_near=round(float(O_[1] / max(1e-9, V_[2] * DT_MIN)), 1),
                                                      unseen_far=round(float(O_[2] / max(1e-9, V_[4] * DT_MIN)), 1)))
        if "rail" in agg and float(np.atleast_1d(agg["rail"])[0]) > 0:   # (RAIL_FAR_PAY) the rail by range to the enemy, his counted seats in games
            RR_ = np.atleast_1d(agg["rail"]).astype(np.float64)          # (the simulator's RAIL_COLS)
            lm_ = max(1e-9, float(RR_[0]) * DT_MIN)                      # his minutes alive in games (the counted seats)
            bd_ = ("near", "mid", "far")
            rec["rail"] = dict(pay=float(getattr(E_, "RAIL_FAR_PAY", 0.0)), band=[float(getattr(E_, "RAIL_FAR_LO", 600.0)), float(getattr(E_, "RAIL_FAR_HI", 900.0))],
                               minutes=round(float(RR_[0]) * DT_MIN, 1),
                               shots={b_: int(RR_[1 + k_]) for k_, b_ in enumerate(bd_)}, hits={b_: int(RR_[4 + k_]) for k_, b_ in enumerate(bd_)},
                               hit_rate={b_: round(float(RR_[4 + k_] / max(1.0, RR_[1 + k_])), 3) for k_, b_ in enumerate(bd_)},
                               shots_per_min=round(float(RR_[1:4].sum() / lm_), 3),
                               in_hand={b_: round(float(RR_[7 + k_] / max(1.0, RR_[0])), 4) for k_, b_ in enumerate(bd_)},        # share of his time: the rail in hand, the enemy at that range
                               in_hand_in_view={b_: round(float(RR_[10 + k_] / max(1.0, RR_[0])), 4) for k_, b_ in enumerate(bd_)},   # ... and in view
                               pay_got_per_min=round(float(RR_[13] / lm_), 4), pay_lost_per_min=round(float(RR_[14] / lm_), 4))
        if True and "rdrill" in agg:                                   # (2.2e, RDRILL) the rail drill: its share, his shots by the true distance, the pay terms
            RD_ = np.atleast_1d(agg["rdrill"]).astype(np.float64)        # on his drill frames (every term but dmg_dealt and rail must be exactly 0),
            RB_ = np.atleast_1d(agg.get("rdr_band", np.zeros(len(E_.RDR_BANDS)))).astype(np.float64)   # who learnt from them
            RS_ = np.asarray(agg.get("rdr_shot", np.zeros((len(E_.RDR_SB), 3))), np.float64).reshape(len(E_.RDR_SB), 3)
            RP_t = np.asarray(agg.get("rdr_pt", np.zeros((2, len(E_.PAY_TERMS)))), np.float64).reshape(2, -1)
            sbn_ = ["<500", "500-750", "750-1000", "1000-1250", "1250+"]
            keep_t = ("dmg_dealt", "rail")
            rec["rdrill"] = dict(
                share_live=float(getattr(E_, "RDRILL_P", 0.0)),
                learner_frames_in_drills=(round(RDR_FR[0] / max(1.0, RDR_FR[1]), 4) if RDR_FR is not None else None),
                his_minutes=round(float(RD_[4]) * DT_MIN, 2), begun=int(RD_[0]), ended=int(RD_[1]), placements=int(RD_[2]),
                placements_after_death=int(RD_[3]), deaths=int(RD_[7]), mean_placement_dist=round(float(RD_[6] / max(1.0, RD_[2])), 1),
                rail_in_hand=round(float(RD_[11] / max(1.0, RD_[4])), 4), items_touched=int(RD_[12]), weapons_taken_away=int(RD_[13]),
                target_reversals_per_min=round(float(RD_[10] / max(1e-9, float(RD_[5]) * DT_MIN)), 1),
                shots=int(RS_[:, 0].sum()), hits=int(RS_[:, 1].sum()), hit_rate=round(float(RS_[:, 1].sum() / max(1.0, RS_[:, 0].sum())), 4),
                shots_per_min=round(float(RS_[:, 0].sum() / max(1e-9, float(RD_[4]) * DT_MIN)), 2),
                off_body=round(float(RS_[:, 2].sum() / max(1.0, RS_[:, 0].sum())), 4),
                by_band={b_: dict(shots=int(RS_[k_, 0]), hit_rate=round(float(RS_[k_, 1] / max(1.0, RS_[k_, 0])), 4),
                                  off_body=round(float(RS_[k_, 2] / max(1.0, RS_[k_, 0])), 4)) for k_, b_ in enumerate(sbn_)},
                placements_by_band={str(d_): int(RB_[k_]) for k_, d_ in enumerate(E_.RDR_BANDS) if RB_[k_] > 0},
                pay_terms={t_: dict(sum=float(RP_t[0, k_]), size=float(RP_t[1, k_])) for k_, t_ in enumerate(E_.PAY_TERMS) if t_ in keep_t},
                pay_other_size=float(sum(RP_t[1, k_] for k_, t_ in enumerate(E_.PAY_TERMS) if t_ not in keep_t)),
                pay_other_terms_nonzero=[t_ for k_, t_ in enumerate(E_.PAY_TERMS) if t_ not in keep_t and RP_t[1, k_] != 0.0],
                vector_norm=round(float(pol.rdr_emb.norm()), 6), vector_grad=(round(float(RDR_ACC[0]) / max(1.0, RDR_ACC[1]), 6) if RDR_ACC else None),
                vector_steps=(int(RDR_ACC[1]) if RDR_ACC else None), nonfinite_inputs=RDR_NF or {}, pieces_skipped=int(RDR_SKIP[0]))
        if MOVE25_ON:
            rec["move25"] = dict(
                value=VEV, frames_course=RCE_FR,
                vr=dict(weight_norm=round(float(pol.vr.weight.norm()), 6), bias=round(float(pol.vr.bias.sum()), 6),
                        grad=(round(float(VR_ACC[0]) / max(1.0, float(VR_ACC[1])), 6) if VR_ACC else None), steps=(int(VR_ACC[1]) if VR_ACC else None)))
        if False or ANC_DATA is not None or CGAZ_SEED_V[0] > 0.0:
            rec["stage1"] = dict(
                combat_kl=(round(float(S1_ACC[0]) / max(1, int(S1_ACC[1])), 6) if S1_ACC[1] > 0 else None),
                combat_kl_w=0.0,
                cgaz_seed_w=float(CGAZ_SEED_V[0]),
                cgaz_seed_loss=(round(float(S1_ACC[2]) / max(1, int(S1_ACC[3])), 6) if S1_ACC[3] > 0 else None),
                cgaz_frames=int(S1_ACC[5]),
                frozen_max_diff=float(S1_ACC[4]))
        if RDR_PH is not None:                                           # (2.2e, RDR_PROBE: a test) the gradient by part of the network, this update
            for hk_ in RDR_PH[1]:
                hk_.remove()
            grp_ = {}
            for n_p, p_p in list(pol.named_parameters()) + [("FN." + k_, v_) for k_, v_ in (FN.named_parameters())] + \
                    [("WV." + k_, v_) for k_, v_ in (WV.named_parameters() if WV is not None else ())]:
                k_p = n_p.split(".")[0] if not n_p.startswith(("FN.", "WV.", "attn.btok_")) else (n_p.split(".")[0] if not n_p.startswith("attn.btok_") else "attn.btok")
                if n_p.startswith("head2."):
                    k_p = "head2." + n_p.split(".")[1]
                g_p = grp_.setdefault(k_p, [0, 0, 0.0])
                g_p[0] += 1
                g_p[1] += int(RDR_PH[0].get(n_p, 0.0) > 0.0)
                g_p[2] += float(RDR_PH[0].get(n_p, 0.0))
            rec["rdr_probe"] = dict(mode=os.environ.get("RDR_PROBE"), frames_drill=RDR_FR, frames_race=RCE_FR, frames_rocket=RCR_FR,
                                    by_part={k_: dict(tensors=v_[0], reached=v_[1], grad_abs_sum=v_[2]) for k_, v_ in sorted(grp_.items())},
                                    pi_by_output={str(j_): float(RDR_PH[0].get("pi.weight#{}".format(j_), 0.0) + RDR_PH[0].get("pi.bias#{}".format(j_), 0.0))
                                                  for j_ in range(len(ACTION_DIMS))})
            print("RDR_PROBE ({}): the gradient by part (tensors reached of all, |gradient| summed): {}".format(
                os.environ.get("RDR_PROBE"), json.dumps(rec["rdr_probe"]["by_part"])), flush=True)
            RDR_PH = None
        if "preaim" in agg and "preaim_x" in agg:                      # (PREAIM_PAY) fresh sightings by the weapon in hand, his counted seats in games
            PA_ = np.asarray(agg["preaim"], np.float64).reshape(4, -1)   # (the simulator's stats["preaim"]: n, error summed, within 15 deg, q summed)
            PX_ = np.atleast_1d(agg["preaim_x"]).astype(np.float64)      # (PREAIM_X_COLS)
            wn_ = [(w_, k_) for k_, w_ in enumerate(E_.WEAPONS) if w_ != "hmg"]
            pa_ = lambda r_, k_=None: float(PA_[r_].sum() if k_ is None else PA_[r_, k_])
            rec["preaim"] = dict(pay=float(getattr(E_, "PREAIM_PAY", 0.0)), minutes=round(float(PX_[0]) * DT_MIN, 1),
                                 per_min=round(pa_(0) / max(1e-9, float(PX_[0]) * DT_MIN), 3),
                                 n=dict({w_: int(pa_(0, k_)) for w_, k_ in wn_}, all=int(pa_(0))),
                                 err_mean=dict({w_: round(pa_(1, k_) / max(1.0, pa_(0, k_)), 2) for w_, k_ in wn_}, all=round(pa_(1) / max(1.0, pa_(0)), 2)),
                                 within15=dict({w_: round(pa_(2, k_) / max(1.0, pa_(0, k_)), 3) for w_, k_ in wn_}, all=round(pa_(2) / max(1.0, pa_(0)), 3)),
                                 q_mean=dict({w_: round(pa_(3, k_) / max(1.0, pa_(0, k_)), 3) for w_, k_ in wn_}, all=round(pa_(3) / max(1.0, pa_(0)), 3)),
                                 pay_sum=round(float(PX_[1]), 6), pay_got_per_min=round(float(PX_[2]) / max(1e-9, float(PX_[0]) * DT_MIN), 4))
        if "stagger" in agg:                                             # (STAGGER_START) the first whole games begun at a drawn point of the clock
            SG_ = np.atleast_1d(agg["stagger"]).astype(np.float64)
            rec["stagger"] = dict(games=int(SG_[0]), start_s_mean=round(float(SG_[1] / max(1.0, SG_[0])), 1))
        if "jump_cost" in agg:                                           # (JUMP_COST) take-offs costed: per minute of a counted seat where it applies
            JC_ = np.atleast_1d(agg["jump_cost"]).astype(np.float64)     # (the simulator's JC_COLS; alive, nobody in view, games and item runs)
            jm_ = max(1e-9, float(JC_[0]) * DT_MIN)
            rec["jump_cost"] = dict(cost=float(getattr(E_, "JUMP_COST", 0.0)), minutes=round(float(JC_[0]) * DT_MIN, 1),
                                    takeoffs_per_player_min=round(float(JC_[1]) / jm_, 2), cost_per_player_min=round(float(JC_[2]) / jm_, 4))
        if "watch" in agg and "watch_x" in agg:                          # (WATCH_PAY) the look-back score at a fresh sighting by the weapon in hand
            WA_ = np.asarray(agg["watch"], np.float64).reshape(2, -1)    # (the simulator's stats["watch"]: sightings, score summed; WATCH_X_COLS)
            WX_ = np.atleast_1d(agg["watch_x"]).astype(np.float64)
            wn_ = [(w_, k_) for k_, w_ in enumerate(E_.WEAPONS) if w_ != "hmg"]
            rec["watch"] = dict(pay=float(getattr(E_, "WATCH_PAY", 0.0)), n=dict({w_: int(WA_[0, k_]) for w_, k_ in wn_}, all=int(WA_[0].sum())),
                                score=dict({w_: round(float(WA_[1, k_] / max(1.0, WA_[0, k_])), 3) for w_, k_ in wn_},
                                           all=round(float(WA_[1].sum() / max(1.0, WA_[0].sum())), 3)),
                                pay_sum=round(float(WX_[1]), 6), pay_counted=round(float(WX_[2]), 5), pay_abs=round(float(WX_[3]), 5))
        if "lg_quiet" in agg:                                            # (LG_QUIET_COST) the LG carried while the enemy is away, by his own senses
            LQ_ = np.atleast_1d(agg["lg_quiet"]).astype(np.float64)      # (the simulator's LGQ_COLS; counted seats, alive, games)
            LW_ = np.atleast_1d(agg.get("lg_quiet_w", np.zeros(len(E_.WEAPONS)))).astype(np.float64)
            lqm_ = max(1e-9, float(LQ_[0]) * DT_MIN)
            ws_ = LW_ / max(1.0, float(LW_.sum()))
            ix_ = {w_: k_ for k_, w_ in enumerate(E_.WEAPONS)}
            rec["lg_quiet"] = dict(cost=float(getattr(E_, "LG_QUIET_COST", 0.0)), minutes=round(float(LQ_[0]) * DT_MIN, 1),
                                   cost_per_player_min=round(float(LQ_[3]) / lqm_, 4), quiet_share=round(float(LQ_[1] / max(1.0, LQ_[0])), 4),
                                   lg_quiet_share=round(float(LQ_[2] / max(1.0, LQ_[0])), 4),     # of his time in games: the LG in hand while quiet
                                   in_hand_quiet=dict(lg=round(float(ws_[ix_["lg"]]), 4), rl=round(float(ws_[ix_["rl"]]), 4), rg=round(float(ws_[ix_["rg"]]), 4),
                                                      other=round(float(1.0 - ws_[ix_["lg"]] - ws_[ix_["rl"]] - ws_[ix_["rg"]]), 4)))
        if "lg_late" in agg and "lg_late_n" in agg:                      # (LG_QUIET_COST) weapon changes in the 2 s before a fresh sighting
            LL_ = np.asarray(agg["lg_late"], np.float64).reshape(len(E_.WEAPONS), -1)
            ln_ = float(np.atleast_1d(agg["lg_late_n"])[0])
            pr_ = sorted(((float(LL_[a_, b_]), E_.WEAPONS[a_] + ">" + E_.WEAPONS[b_]) for a_ in range(LL_.shape[0]) for b_ in range(LL_.shape[1])
                          if LL_[a_, b_] > 0), reverse=True)[:8]
            rec.setdefault("lg_quiet", {})["late"] = dict(sightings=int(ln_), per_sighting=round(float(LL_.sum()) / max(1.0, ln_), 4),
                                                          top={k_: int(v_) for v_, k_ in pr_})
        if UNI_GATE or UNI_RES:                                          # (v0.3.4 A, B) the parts' sizes
            with torch.no_grad():
                rec["gate"] = {n_: round(float(sum(p_.abs().max() for p_ in getattr(pol, n_).parameters())), 6)
                               for n_ in ("legs_gate", "legs_motor", "legs_res_a", "legs_res") if getattr(pol, n_, None) is not None}
        if UNI_ON:                                                       # (3.0a, the owner's decision 3 on rule 13: log only) the movement
            mva_ = dict(door=(rec.get("unify") or {}).get("door_norm"),  # network's add, each part's size; FLAG over 40 (no decay)
                        gate=(rec.get("gate") or {}).get("legs_gate"), motor=(rec.get("gate") or {}).get("legs_motor"))
            rec["mvadd"] = dict(mva_, flags=[k_ for k_, v_ in mva_.items() if v_ is not None and v_ > 40.0])
            for k_ in rec["mvadd"]["flags"]:
                print("FLAG (rule 13): the movement network's add, {} = {:.2f}, is over 40.0".format(k_, mva_[k_]), flush=True)
        if LIVE_REC is not None:                                         # (B-265) live.json applied or refused before this rollout
            rec["live"] = LIVE_REC
        if LS_REC is not None:                                           # (the safe restart) live_settings.env read before this rollout
            rec["live_settings"] = LS_REC
        ow_ = max(1.0, float(OV_[0])) if OV_ is not None else 1.0
        rec["overlap"] = dict(
            ppo=a.overlap_ppo,
            kl_stale=round(float(OV_[1]) / ow_, 6) if OV_ is not None else None,      # mean log p(played) - log p(learner before this update)
            clip_stale=round(float(OV_[2]) / ow_, 4) if OV_ is not None else None,    # the share of frames already outside the clip
            ratio_dev=round(float(OV_[3]) / ow_, 4) if OV_ is not None else None,     # mean |ratio - 1| before any step
            ratio_mean=round(float(OV_[5]) / ow_, 4) if OV_ is not None else None,    # mean ratio (1 to sampling noise)
            v_stale=round(float(OV_[4]) / ow_, 4) if OV_ is not None else None,       # mean |value now - value as played|
            frames=int(OV_[0]) if OV_ is not None else 0,
            wait=round(ovl_wait, 1),                                                   # the main thread's wait for this rollout
            update_s=round(t_end - t_prev, 1) if t_prev is not None else None,         # seconds from the last update's end to this one's
            switch_ms=a.overlap_switch_ms, priority=a.overlap_priority, next_in_flight=PEND is not None)
        rec["overlap"].update(                                   # cap, the largest before it, the shares above the cap and below 1/cap;
            is_mean=round(IS_[0], 4), is_max=round(IS_[1], 3), is_capped=round(IS_[2], 4), is_low=round(IS_[3], 4),
            is_cap=a.overlap_is_cap, prox_values=bool(a.overlap_prox_values), prox_s=round(IS_[4], 1),
            kl_played=round(OVK_[0] / max(1, kl_n), 5))          # KL(played || after the update) (kl is the learner's own step)
        t_prev = t_end
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if update % 5 == 1:
            print(" ".join("{}={}".format(k, v) for k, v in rec.items()), flush=True)
        if update % 10 == 0:
            save(os.path.join(out, "policy.pt"), mins)
    if PEND is not None:                                                 # (--overlap) the rollout in flight when the time is up: stopped at
        STOP.set()                                                       # its next frame and not learnt from (policy.pt and opt.pt are the
        PEND["th"].join()                                                # last update's, as without --overlap)
        print("overlap: the rollout of update {} was stopped unlearnt at the end".format(PEND["upd"]), flush=True)
    save(os.path.join(out, "policy.pt"), elapsed0 + (time.time() - t_start) / 60)
    for p in pipes:
        p.send(("close", None))


if __name__ == "__main__":
    main()
