"""Rollout worker subprocess loop and numpy environment packers (never imports torch at module top level)."""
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


def target_ok(env, E_):
    """[len(INTENTS)] bool: valid targets on this map."""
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
    """(3.0d, B2) copy of the fingers' state game/keys_will_play.py reads."""
    from game_base2 import _KeyState
    out = {nm_: (None if getattr(env, nm_, None) is None else np.array(getattr(env, nm_), copy=True)) for nm_ in _KeyState.NAMES}
    out["script"] = np.array(env.script, copy=True)
    return out


class Fingers:
    """(3.0d, B2) concatenated per-worker finger states for keys_will_play."""

    def __init__(self, parts):
        from game_base2 import _KeyState
        for nm_ in tuple(_KeyState.NAMES) + ("script",):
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
    delta["rdr"] = [np.zeros(env.n, np.int8)]
    ev = info["events"]
    delta["kills_even"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 0)
    delta["kills_odd"] = sum(1 for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and e["killer"] % G % 2 == 1)
    hint_kill = [e for e in ev if e["killer"] >= 0 and e["killer"] != e["victim"] and int(env.kind[e["killer"] // G]) == 0]
    delta["match_of_kill"] = [e["killer"] // G for e in hint_kill]
    delta["even_kill"] = [e["killer"] % G % 2 == 0 for e in hint_kill]
    wr_ = getattr(env, "wb_raw", None)
    if wr_ is not None and len(wr_) == env.n:
        s_ = np.arange(env.n)
        delta["league_win"] = float(wr_[(s_ >= env.n // 2) & (s_ % 2 == 0) & (env.kind[s_ // G] == 0)].sum())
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
        remote.send((
            E_.flatten(env.observe()), env.teach.copy(), env.aux(), None,
            env.legs_prep(),
            sorted(set(E_.INTENTS.index(l_) for l_ in (getattr(env, "route_goal", None) or ())
                       if l_ in E_.INTENTS and 1 <= E_.INTENTS.index(l_) <= 7)),
            target_ok(env, E_), None, fingers_of(env),
        ))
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
                want_ = False
                if isinstance(data, tuple):
                    if len(data) >= 4:
                        want_ = bool(data[3])
                    if len(data) >= 5 and data[4] is not None:
                        env.fg_score = np.asarray(data[4], np.float32)
                    if len(data) >= 3 and data[2] is not None:
                        env.brain_in(data[2])
                    if len(data) >= 2 and data[1] is not None:
                        env.legs_lg = data[1]
                    data = data[0]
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
                il_, it_ = env.intent_live.copy(), env.intent_teach.copy()
                kl_ = env.keep_live.copy() if hasattr(env, "keep_live") else None
                aux_arr = info.get("aux")
                teach_arr = env.teach
                if shm_slot is not None:
                    shm_slot["obs"][:] = obs
                    shm_slot["legs_x"][:] = lx_
                    shm_slot["rew"][:] = rew
                    shm_slot["done"][:] = done
                    shm_slot["teach"][:] = teach_arr
                    if aux_arr is not None:
                        shm_slot["aux"][:] = aux_arr
                        aux_msg = None
                    else:
                        aux_msg = False
                    obs_msg = rew_msg = done_msg = teach_msg = lx_msg = None
                else:
                    obs_msg, rew_msg, done_msg = obs, rew, done
                    teach_msg, aux_msg, lx_msg = teach_arr.copy(), aux_arr, lx_
                remote.send((
                    obs_msg, rew_msg, done_msg, delta, env.script > 0, teach_msg, il_, it_,
                    (env.key_dec.copy() if getattr(env, "je_rng", None) is None else (env.key_dec + 2 * env.key_jump).astype(np.int8))
                    if hasattr(env, "key_dec") else np.ones(env.n, bool),
                    env.legs_live.copy() if hasattr(env, "legs_live") else np.zeros(env.n, bool),
                    env.legs_on.copy() if hasattr(env, "legs_on") else np.zeros(env.n, bool),
                    np.asarray(info.get("r_long", np.zeros(env.n, np.float32)), np.float32),
                    aux_msg,
                    (np.concatenate([info["legs_lab"], info["legs_held"][:, None]], 1).astype(np.int8) if "legs_lab" in info else None),
                    (info["hand_lab"].astype(np.float16) if "hand_lab" in info else None),
                    lx_msg,
                    (np.asarray(env.legs_raw, np.int8) if getattr(env, "legs_raw", None) is not None and len(env.legs_raw) == env.n
                     else np.full((env.n, 4), -1, np.int8)),
                    (env.solo_now.copy() if getattr(env, "solo_now", None) is not None else np.zeros(env.n, bool)),
                    (info["rj_lab"] if "rj_lab" in info else None),
                    (info["rj_copy"] if "rj_copy" in info else None),
                    (wv_pack(env, wv_pre, info, G) if wv_pre is not None else None),
                    (((1.0 - float(E_.WIN_W)) * info["win_blend"][:, 1] + info["win_blend"][:, 2]).astype(np.float32) if "win_blend" in info else None),
                    kl_,
                    (env.keep_feat() if hasattr(env, "keep_feat") else None),
                    ((env.cmb_live.astype(np.int8) + env.cmb_over.astype(np.int8)) if getattr(env, "cmb_live", None) is not None else None),
                    None,
                    (env.way_live.copy() if getattr(env, "way_live", None) is not None else None),
                ))
                tw_["send"] += time.perf_counter() - t_lp
            elif cmd == "brain_g":
                env.set_brain_g(data)
                remote.send(True)
            elif cmd == "times":
                remote.send(dict(tw_))
                tw_ = dict(step=0.0, legs_prep=0.0, send=0.0, idle=0.0, frames=0)
            elif cmd == "curriculum":
                env.close_p, env.round_len, env.dmg_reward, env.intent_seek = data
                remote.send(True)
            elif cmd == "seat_block":
                remote.send(env.set_seat_block(np.asarray(data[0], np.int64), data[1]))
            elif cmd == "head_events":
                remote.send(np.asarray(env.head_events(), np.float32))
            elif cmd == "close":
                break
            else:
                raise ValueError("worker: unknown message {!r}".format(cmd))
            t_idle = time.perf_counter()
    finally:
        if shm_slot is not None:
            shm_slot.close()
