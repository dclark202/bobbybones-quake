"""A rollout worker: one simulator process running `matches` games on one map (worker()), and the numpy packers of what it sends.

Protocol (setup_layout30._setup_workers, rollout30.rollout): the first message is a dict of the first frame (obs, wrows, tabsent, aux, legs_x,
route_items, fingers); the trainer answers with its shared-memory slot ("shm"). Each "step" message is (actions, the movement
network's scores, the brain's answers, a tick's frame?, the lever's add); the worker steps the game, writes its large arrays (obs,
wrows (3.0e: the weapon rows), tabsent (3.0e, change 19), legs_x, rew, done, aux) into its slot and replies with a dict of the small ones by name (rollout30.REPLY_FIELDS) and its record of the
frame ("delta": counters and per-seat lists). Never imports torch at module level."""
import os
import sys
import time

import numpy as np

from runtime.shm_pool import ShmPool

HERE = os.path.dirname(os.path.abspath(__file__))


def wv_pack(env, pre, info, G):
    """(--win-value, WIN_SHADOW) per seat [n, 3] float32: shadow WIN_PAY, cut flag, in-game flag."""
    g0, t0 = pre
    g1, t1 = env.game, env.g_tick
    cut_m = ((g0 > 0) != (g1 > 0)) | ((g0 > 0) & (t1 != t0 + 1))
    m_ = np.arange(env.n) // G
    ws_ = np.asarray(info.get("win_shadow", np.zeros(env.n, np.float32)), np.float32)
    return np.stack([ws_, cut_m[m_].astype(np.float32), (g1 > 0)[m_].astype(np.float32)], 1)


def o22_pack(env):
    """(2.2a) per seat after a step [n, 8] float32."""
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


def fingers_of(env):
    """(3.0d, B2) copy of the fingers' state game/keys_will_play.py reads; (W-128) and the hand's state game_hand.HandState reads
    (game_hand.hand_shipped: its arrays, its per-seat settings, the game's one values as arrays a seat)"""
    from game_base2 import _KeyState
    from game_hand import hand_shipped
    out = {nm_: (None if getattr(env, nm_, None) is None else np.array(getattr(env, nm_), copy=True)) for nm_ in _KeyState.NAMES}
    out["script"] = np.array(env.script, copy=True)
    out.update({k_: v_ for k_, v_ in hand_shipped(env).items() if k_ not in out})
    return out


F30_SHM = ("wrows_add", "wrows_known", "erows", "erows_known", "sit", "sit_known", "fr_shot")   # (3.0f, stage S5) the side tables
#   (game/weapon_rows.py, enemy_rows.py, situation.py: docs/runs/3.0f/TABLES_BUILT.md) and the enemy's shots he perceived this frame by
#   weapon (game/fair_records.py fr_shot, the brain's shot count); made by observe() while a seat's SIDE_TABLES is on (None otherwise)


def f30_arrays(env):
    """(3.0f, stage S5) {name: array} of F30_SHM as observe() made them, or None while the game makes no side tables"""
    if any(getattr(env, k_, None) is None for k_ in F30_SHM):
        return None
    return {k_: np.asarray(getattr(env, k_), np.float32) for k_ in F30_SHM}


def f30_lost_now(env):
    """(3.0f, stage S5) [n] bool: a fight he lost closed on the step just made (game/ledger.py: its close's result "lost"), for the
    stack he was short by (teacher/fill30f.py short_step: a fact he knows, his own death); all False while no label is made"""
    out = np.zeros(env.n, bool)
    C = getattr(env, "cf", None)
    if C is None or not hasattr(C, "fights_closed"):
        return out
    for F in list(C.fights_closed) + list(C.ledger[-64:]):
        if F["t_close"] == C.t and F["result"] == "lost":
            out[F["seat"]] = True
    return out


def f30_map_has(env):
    """(3.0f, stage S5) [3] bool: the map has a pad of the rocket launcher, the railgun, the lightning gun (teacher/fill30f.py map_has)"""
    ws = {int(d[1]) for d in env.item_def if d[0] == "wp"}
    return np.array([w in ws for w in (0, 1, 2)], bool)


def f30_labels(env, T, last_ledger):
    """(3.0f, stage S5) the finished counterfactual labels of the last T steps (env.cf_take; docs/runs/3.0f/LABELS_BUILT.md) as the
    trainer stores them, with the judged frames' aim and freelook entries flattened to rows (frame index in the rollout 0 .. T-1, seat),
    and the fight ledger's rows booked since the last call. None while no label is made"""
    C = getattr(env, "cf", None)
    if C is None:
        return None, last_ledger
    t1 = int(C.t) + 1
    t0 = t1 - int(T)
    L = env.cf_take(t0, t1)
    out = {k_: L[k_] for k_ in ("cfw", "cfw_ok", "cfw_real", "cff", "cff_ok", "cfd", "cfd_mask", "cfd_ok") if k_ in L}   # (cfd: the dodge,
    #                                                          2e, where the game makes it: its arrays [seats, frames, 27], cfd_mask the playable ones, cfd_ok [seats, frames]: game/cf_dodge.py)
    if "cfp_price" in L:
        out["cfp"], out["cfp_ok"] = L["cfp_price"], L["cfp_ok"]
    out["cfa_ok"] = L["cfa_ok"]
    out["cfl_ok"] = L.get("cfl_ok")

    def rows(d, okn, keys):
        fr, se, cols = [], [], {k_: [] for k_ in keys}
        ok = L.get(okn)
        for t_, e_ in sorted(d.items()):
            i_ = int(t_) - t0
            s_ = np.asarray(e_["seats"], np.int64)
            keep = ok[s_, i_] if ok is not None else np.ones(len(s_), bool)
            if not keep.any():
                continue
            fr.append(np.full(int(keep.sum()), i_, np.int16))
            se.append(s_[keep].astype(np.int16))
            for k_ in keys:
                v_ = np.asarray(e_[k_])
                cols[k_].append(v_[keep] if v_.ndim >= 1 and len(v_) == len(s_) else np.full(int(keep.sum()), v_))
        if not fr:
            return None
        return dict(t=np.concatenate(fr), seat=np.concatenate(se), **{k_: np.concatenate(v_) for k_, v_ in cols.items()})
    out["cfa_rows"] = rows(L.get("cfa", {}), "cfa_ok", ("hits", "err_turn", "err_pitch", "weapon"))
    out["cfl_rows"] = rows(L.get("cfl", {}), "cfl_ok", ("err_turn", "err_pitch", "w", "turn"))
    led = list(getattr(C, "ledger", []))
    n_new = len(led) - last_ledger if len(led) >= last_ledger else len(led)
    out["ledger"] = led[-n_new:] if n_new > 0 else []
    return out, len(led)


class Fingers:
    """(3.0d, B2) concatenated per-worker finger states for keys_will_play; (W-128) and hand states for game_hand.HandState"""

    def __init__(self, parts):
        for nm_ in parts[0]:
            vs_ = [p_[nm_] for p_ in parts]
            setattr(self, nm_, None if any(v_ is None for v_ in vs_) else np.concatenate(vs_, 0))


def _build_delta(env, E_, fight22_w, last, info, want_, G):
    delta = {k: env.stats[k] - last.get(k, 0) for k in env.stats}
    next_last = {k: np.copy(v) for k, v in env.stats.items()}
    s = env.state
    delta["air_fast"] = int(((np.hypot(s[:, 3], s[:, 4]) > 330) & (s[:, 6] < 0.5)).sum())
    delta["visible"] = int(env.visible.sum())
    delta["players"] = env.n
    if hasattr(env, "intent_arr"):
        n_ = env.n
        delta["trip_end"] = [((env.intent_done[:n_] & ~env.intent_arr[:n_]) | env.intent_gone[:n_] | env.intent_new[:n_]).astype(bool)]
    delta["o22"] = [o22_pack(env)]
    delta["fg"] = [env.fg_state()]
    delta["pay4"] = [fight22_w.pay_parts(E_, info)]
    if want_:
        delta["fgf"] = [fight22_w.pack(env)]
    delta["way_trips"] = list(getattr(env, "way_trips", ()))
    ev = info["events"]
    delta["kills_even"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 0)
    delta["kills_odd"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 1)
    hint_kill = [e for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and int(env.kind[e["killer"] // G]) == 0]
    delta["match_of_kill"] = [e["killer"] // G for e in hint_kill]
    delta["even_kill"] = [e["killer"] % G % 2 == 0 for e in hint_kill]
    if getattr(env, "ji_P", None) is not None and getattr(env, "wh_raw", None) is not None:
        gs_ = np.nonzero(env.wb_gm[:env.n])[0]
        if len(gs_):
            delta["ji_n"], delta["ji_d"], delta["ji_h"], delta["ji_w"] = (
                float(len(gs_)), float(np.abs(env.wh_raw[gs_] - env.wb_raw[gs_]).sum()),
                float(np.abs(env.wh_raw[gs_]).sum()), float(np.abs(env.wb_raw[gs_]).sum()))
    delta["key_set"] = [np.asarray(env.key_set, np.int16)]
    delta["fingers"] = [fingers_of(env)]
    return delta, next_last


def worker(remote, map_name, matches, seed):
    """Rollout worker process using ShmSlot for large per-frame arrays."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import game30 as E_
    from teacher import fight22 as fight22_w
    env = E_.new_game(map_name, matches, seed)
    G = 2
    shm_slot = None
    try:
        remote.send(dict(                                     # (the first frame: the shared memory's shapes are read from it)
            obs=E_.flatten(env.observe()), wrows=np.array(env.wrows, np.float32, copy=True), waim=np.array(env.waim, np.float32, copy=True),
            tabsent=np.array(env.tabsent, bool, copy=True),   # (3.0e, change 19: the targets that lead nowhere for each seat this round)
            aux=env.aux(), legs_x=env.legs_prep(),
            route_items=sorted(set(E_.INTENTS.index(l_) for l_ in (getattr(env, "route_goal", None) or ())
                                   if l_ in E_.INTENTS and 1 <= E_.INTENTS.index(l_) <= 7)),
            fingers=fingers_of(env),
            f30=f30_arrays(env),                              # (3.0f, stage S5: the side tables and the perceived shots, or None)
            f30_map_has=f30_map_has(env),
        ))
        n_ledger = 0
        last = {k: np.copy(v) for k, v in env.stats.items()}
        tw_ = dict(step=0.0, legs_prep=0.0, send=0.0, idle=0.0, frames=0)
        t_idle = time.perf_counter()
        while True:
            cmd, data = remote.recv()
            t_got = time.perf_counter()
            tw_["idle"] += t_got - t_idle
            if cmd == "shm":
                if shm_slot is not None:
                    shm_slot.close()
                shm_slot = ShmPool.attach(data)
                remote.send(True)
            elif cmd == "step":
                acts, legs_logits, brain_rows, want_, lever = data   # (rollout30: his actions, the movement net's scores, the
                if lever is not None:                                 # brain's answers, a tick's frame, the lever's add on a tick)
                    env.fg_score = np.asarray(lever, np.float32)
                if brain_rows is not None:
                    env.brain_in(brain_rows)
                env.legs_lg = legs_logits
                data = acts
                wv_pre = ((env.game.copy(), env.g_tick.copy()) if getattr(env, "ws_tab", None) is not None else None)
                obs, rew, done, info = env.step(data)
                obs = E_.flatten(obs)
                t_st = time.perf_counter()
                tw_["step"] += t_st - t_got
                tw_["frames"] += 1
                delta, last = _build_delta(env, E_, fight22_w, last, info, want_, G)
                lx_ = env.legs_prep()
                t_lp = time.perf_counter()
                tw_["legs_prep"] += t_lp - t_st
                aux_arr = info.get("aux")
                if shm_slot is None or aux_arr is None:
                    raise RuntimeError("worker: a step before the shared memory was attached, or a game without info['aux']")
                shm_slot["obs"][:] = obs
                shm_slot["wrows"][:] = env.wrows                # (3.0e, card 18: the nine weapon rows a seat, made by observe(),
                shm_slot["waim"][:] = env.waim                  # and the aim points' raw numbers)
                shm_slot["tabsent"][:] = env.tabsent            # (3.0e, change 19: the targets that lead nowhere, made by observe())
                shm_slot["legs_x"][:] = lx_
                shm_slot["rew"][:] = rew
                shm_slot["done"][:] = done
                shm_slot["aux"][:] = aux_arr
                f30_ = f30_arrays(env)                          # (3.0f, stage S5: the side tables, the perceived shots)
                if f30_ is not None and "sit" in shm_slot.arrays:
                    for k_, v_ in f30_.items():
                        shm_slot[k_][:] = v_
                remote.send(dict(
                    delta=delta,
                    script=env.script > 0,
                    intent_live=env.intent_live.copy(),
                    intent_teach=env.intent_teach.copy(),
                    key_dec=(env.key_dec.copy() if getattr(env, "je_rng", None) is None
                             else (env.key_dec + 2 * env.key_jump).astype(np.int8)),
                    legs_on=env.legs_on.copy(),
                    r_long=np.asarray(info.get("r_long", np.zeros(env.n, np.float32)), np.float32),
                    legs_lab=np.concatenate([info["legs_lab"], info["legs_held"][:, None]], 1).astype(np.int8),
                    legs_raw=np.asarray(env.legs_raw, np.int8),
                    rj_lab=(np.asarray(info["rj_lab"], np.int8) if "rj_lab" in info else np.zeros(env.n, np.int8)),
                    win_pack=(wv_pack(env, wv_pre, info, G) if wv_pre is not None else np.zeros((env.n, 3), np.float32)),
                    keep_feat=env.keep_feat(),
                    f30_lost=f30_lost_now(env),                  # (3.0f, stage S5: a fight he lost closed on this step)
                ))
                tw_["send"] += time.perf_counter() - t_lp
            elif cmd == "brain_g":
                env.set_brain_g(data)
                remote.send(True)
            elif cmd == "cf_labels":                         # (3.0f, stage S5: the rollout's finished labels, at its end)
                lab_, n_ledger = f30_labels(env, int(data), n_ledger)
                remote.send(lab_)
            elif cmd == "times":
                remote.send(dict(tw_))
                tw_ = dict(step=0.0, legs_prep=0.0, send=0.0, idle=0.0, frames=0)
            elif cmd == "curriculum":                        # (3.0e: and the chance of a round without lightning and plasma, and
                env.close_p, env.round_len, env.dmg_reward, env.intent_seek, env.no_lgpg_p, env.lg_dmg_pay = data   # lightning's damage pay)
                remote.send(True)
            elif cmd == "seat_block":
                remote.send(env.set_seat_block(np.asarray(data[0], np.int64), data[1]))
            elif cmd == "close":
                break
            else:
                raise ValueError("worker: unknown message {!r}".format(cmd))
            t_idle = time.perf_counter()
    finally:
        if shm_slot is not None:
            shm_slot.close()
