"""3.0c: a test for what each new name does (CLAUDE.md "every name has a test"; BUILD.md "The names' tests"). The simulator under 3.0c's
command (train.cmd + aim2_env.cmd) with the ramp's held values (clock 25), the group module (sim/duel_env_ffa.py), random actions; each case
its own hidden process (the switches are read at import).

    QLBOT_ROOT=<checkout with data/> OPENBLAS_NUM_THREADS=1 python docs/runs/3.0/3.0c/names_test_30c.py [<case> ...]
cases:
  fingers      FINGER_IN: every finger's "time until free" says when it can act: a finger that acts reads 0 just before and (hold-1)/4 just
               after, it counts down a quarter a frame, it never acts while it reads above 0, and asked to change while it reads 0 it does;
               "walk key held" and "fire button held" are the keys his fingers hold (the played request where the finger acted, else as before)
  fire_hold    FIRE_HOLD 4: the fire button changes at most every 4 frames (100 ms), and does change 4 frames after when asked
  keysets      KEY_SETS: his own draw is in every set; a finger that cannot act gives the whole set (fire, the weapon keys, forward/back:
               one finger each); a free one his draw alone (fire, forward/back when no reversal is asked)
  ownproj      OWN_PROJ_VIEW: every own projectile he is given is one he sees (cone, 1500 units, a clear line), nearest first among those;
               off (3.0b): the ones he does not see are given too (the count)
  dodge        DODGE_SEEN: the dodge's first two columns from the enemy's place as his other inputs read it and his facing as his facing
               input reads it (recomputed here from those; and against the true place: they differ where the range error is not 0)
  sight        the sight error at aim_1.0's values: the error's spread over the enemy's apparent half width (atan(15 / distance)), per axis,
               on frames the enemy is in view, no flinch: 0.25 asked
  mix          MIX_FIRST: the first rounds of 400 matches: whole games' share 0.75 (the share of time), pro starts' time left that of a pro
               start in progress; off: by count
  routes       PRO_WAYS out: on each map, for the big items, the share of the walking map's points with a way, with the pros' ways and
               without (his ways with the open jumps, as his travel-time inputs read them); the jumps (route_o) and the jump-ahead inputs kept
  keycat       the trainer's --key-sets scoring (ks_lp, KeyCat, JumpCat, ks_has, taken from sim/train_duel_rnn.py's own text): a set of every
               value scores 0 with no gradient, a value alone its log-probability, a set the log of its summed probability"""
import ast
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAPS10 = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")


def cmd_env(clock=25.0, **over):
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    sys.path.insert(0, HERE)
    import check_settings as CS
    import ramp_30c as R
    env, _ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
    root = os.environ.get("QLBOT_ROOT") or ROOT
    env = {k: (os.path.join(root, v) if v.startswith(("data\\", "docs\\")) else v) for k, v in env.items()
           if k not in ("GPU_MEM_FRACTION", "LEARN") and v != ""}
    for k, v in R.sched(clock).items():
        if k not in ("TURN_MID_G", "DEAD_TOK_FADE"):
            env[k] = repr(float(v))
    for k, v in over.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    env.update(OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", QLBOT_ROOT=root, NO_SWITCH="1")   # (the trainer's --no-switch 1: his legs never drive)
    return env


def make(E, mp, matches, seed):
    nav_ = os.path.join(DATA, "maps", "nav_{}_sim.json".format(mp))
    env = E.DuelEnv(os.path.join(DATA, "maps", mp + ".bsp"), n_matches=matches, seed=seed, loadout="all", nav=nav_ if os.path.exists(nav_) else None)
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    return env


def rand_act(E, env, rng, p_keep=0.0):
    act = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
    act[:, 5] = rng.random(env.n) < 0.5
    s_ = env.state
    to_ = s_[np.arange(env.n) ^ 1, :3] - s_[:, :3]
    ey_ = (np.degrees(np.arctan2(to_[:, 1], to_[:, 0])) - env.yaw + 180.0) % 360.0 - 180.0
    ep_ = -np.degrees(np.arctan2(to_[:, 2], np.hypot(to_[:, 0], to_[:, 1]) + 1e-6)) - env.pitch
    aim_ = rng.random(env.n) < 0.7
    act[:, 3] = np.where(aim_, np.abs(E.TURN[None, :] - np.clip(ey_, -20, 20)[:, None]).argmin(1), act[:, 3])
    act[:, 4] = np.where(aim_, np.abs(E.PITCH[None, :] - np.clip(ep_, -10, 10)[:, None]).argmin(1), act[:, 4])
    return act


def cols(E, group):
    import csv
    R = list(csv.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8")))
    # (the full module's order: the group block of duel_env_ffa sits inside; docs/INPUTS.csv is that order)
    return [int(r["index"]) for r in R if r["group"] == group], [r["input"] for r in R if r["group"] == group]


# ------------------------------------------------------------------------------------------------------------------------ the cases
def case_fingers(E, out):
    env = make(E, "bloodrun", 8, 11)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(5)
    ix, nm = cols(E, "b30c fingers")
    assert len(ix) == 9, nm
    o = env.observe()
    H = [4, 4, 4, 4, 4]
    bad, n_act, n_ask0, n_ask0_made, steps, minbud = {}, np.zeros(7), np.zeros(7), np.zeros(7), 0, 1e9
    seq_bad = 0
    walk_bad = fire_bad = 0
    prev_col = np.asarray(o)[:, ix].copy()
    for t in range(1500):
        a = rand_act(E, env, rng)
        a[:, 6] = np.where(rng.random(env.n) < 0.3, rng.integers(1, E.ACTION_DIMS[6], env.n), 0)
        a[:, 7] = rng.random(env.n) < 0.3
        n = env.n
        kh0, mh0, wk0 = env.key_hold[:n].copy(), env.mouse_hold[:n].copy(), np.asarray(getattr(env, 'wkey_hold', np.full(env.n, 4))[:n]).copy()
        last0, fire0, walk0, wpn0 = env.key_last[:n].copy(), env.fire_last[:n].copy(), env.walk_last[:n].copy(), env.weapon[:n].copy()
        minbud = min(minbud, float(env.key_tok[:n].min()) + E.KEY_RATE * E.DT)
        req = a.copy()
        E.walk_no_jump(req)
        o, r, d, info = env.step(a)
        oc = np.asarray(o)[:, ix]
        fr_ = (env.key_hold[:n] >= 99).any(1)                # (a new life this frame: _fresh lets every key go, every finger free)
        acted = np.concatenate([env.key_hold[:n] == 0, (env.mouse_hold[:n, 0] == 0)[:, None], (np.asarray(env.wkey_hold[:n]) == 0)[:, None]], 1)
        # (i) a finger that acted read 0 before; (ii) one that read above 0 did not act; just after acting it reads (hold-1)/4
        for f in range(7):
            pc = prev_col[:, f]
            bad.setdefault(f, 0)
            bad[f] += int((acted[:, f] & (pc > 1e-6) & ~fr_).sum())
            n_act[f] += int((acted[:, f] & ~fr_).sum())
            hold_ = 4
            seq_bad += int((acted[:, f] & ~fr_ & (np.abs(oc[:, f] - (hold_ - 1) / 4.0) > 1e-6)).sum())
            cd_ = ~acted[:, f] & (pc > 1e-6) & ~fr_
            seq_bad += int((cd_ & (np.abs(oc[:, f] - (pc - 0.25)) > 1e-6)).sum())
        # (iii) asked while it read 0: it acted (the budget never short here: minbud)
        jn, jw = last0[:, 2] == 1, req[:, 2] == 1
        asks = {3: jn != jw}
        fn, fw = last0[:, 0], req[:, 0].copy()
        fw = np.where((fn != 1) & (fw != 1) & (fn != fw), 1, fw)
        asks[1] = fn != fw
        asks[0] = (last0[:, 1] == 0) != (req[:, 1] == 0)
        asks[2] = (last0[:, 1] == 2) != (req[:, 1] == 2)
        asks[4] = (last0[:, 2] == 2) != (req[:, 2] == 2)
        asks[5] = fire0 != (req[:, 5] == 1)
        asks[6] = (req[:, 6] > 0) & (req[:, 6] - 1 != wpn0)
        for f, ak in asks.items():
            m_ = ak & (prev_col[:, f] < 1e-6) & ~fr_
            n_ask0[f] += int(m_.sum())
            n_ask0_made[f] += int((m_ & acted[:, f]).sum())
        # walk and fire held
        lit_free = prev_col[:, 4] < 1e-6
        crouch_used = asks[4] & lit_free
        want_w = req[:, 7] == 1
        exp_w = np.where(lit_free & ~crouch_used & (want_w != walk0), want_w, walk0)
        walk_bad += int(((oc[:, 7] != exp_w.astype(np.float32)) & ~fr_).sum())
        exp_f = np.where(prev_col[:, 5] < 1e-6, req[:, 5] == 1, fire0)
        fire_bad += int(((oc[:, 8] != exp_f.astype(np.float32)) & ~fr_).sum())
        prev_col = oc.copy()
        steps += 1
    names = ("ring", "middle", "index", "thumb", "little", "fire", "weapon keys")
    res = dict(steps=steps, seats=int(env.n), min_budget_before_acts=round(minbud, 2),
               acted={names[f]: int(n_act[f]) for f in range(7)},
               acted_while_reading_above_0={names[f]: bad[f] for f in range(7)},
               countdown_errors=seq_bad,
               asked_while_reading_0={names[f]: int(n_ask0[f]) for f in n_ask0.nonzero()[0]},
               of_those_acted={names[f]: int(n_ask0_made[f]) for f in n_ask0.nonzero()[0]},
               walk_held_errors=walk_bad, fire_held_errors=fire_bad)
    ok = (sum(bad.values()) == 0 and seq_bad == 0 and walk_bad == 0 and fire_bad == 0 and minbud >= 1.0
          and all(n_ask0_made[f] == n_ask0[f] for f in range(7)) and all(n_act[f] > 100 for f in range(7)))
    res["PASS"] = bool(ok)
    out.update(res)


def case_fire_hold(E, out):
    env = make(E, "campgrounds", 8, 12)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(6)
    last_change = np.full(env.n, -100)
    gaps, prev = [], env.fire_last[:env.n].copy()
    for t in range(1200):
        a = rand_act(E, env, rng)
        a[:, 5] = ~prev                                      # always asks for a change
        env.step(a)
        cur = env.fire_last[:env.n].copy()
        ch = cur != prev
        for i in np.nonzero(ch)[0]:
            if last_change[i] >= 0:
                gaps.append(t - last_change[i])
            last_change[i] = t
        prev = cur
    g = np.array(gaps)
    out.update(FIRE_HOLD=int(E.MOUSE_HOLD[0]), changes=len(g), min_gap_frames=int(g.min()), max_gap_frames=int(g.max()),
               PASS=bool(len(g) > 100 and g.min() == 4 and g.max() == 4))


def case_keysets(E, out):
    env = make(E, "hektik", 8, 13)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(7)
    KO = list(E.KEY_SET_OUTS)
    full = [(1 << E.ACTION_DIMS[j]) - 1 for j in KO]
    miss = 0
    c = dict(fire_locked=0, fire_locked_full=0, fire_free=0, fire_free_single=0, wkey_locked=0, wkey_locked_ok=0, fwd_locked=0, fwd_locked_full=0,
             fwd_free_norev=0, fwd_free_norev_single=0, frames=0)
    share = np.zeros((len(KO), 3))
    for t in range(1500):
        a = rand_act(E, env, rng)
        a[:, 6] = np.where(rng.random(env.n) < 0.3, rng.integers(1, E.ACTION_DIMS[6], env.n), 0)
        n = env.n
        mh = env.mouse_hold[:n, 0] + 1                       # (the holds as the fingers will read them this frame; a new life's frame
        #                                                      lets everything go after the fingers acted: counted as it comes)
        kh = env.key_hold[:n] + 1
        wk = np.asarray(getattr(env, 'wkey_hold', np.full(env.n, 4))[:n]) + 1
        last0 = env.key_last[:n].copy()
        env.step(a)
        ks = np.asarray(env.key_set)
        fr_ = (env.key_hold[:n] >= 99).any(1)               # (a new life this frame: everything let go after the fingers acted)
        for c_, j in enumerate(KO):
            miss += int((((ks[:, c_] >> a[:, j]) & 1) == 0).sum())
            share[c_] += ((ks[:, c_] == (1 << a[:, j])).sum(), (ks[:, c_] == full[c_]).sum(), n)
        f_ = KO.index(5)
        lk = mh < E.MOUSE_HOLD[0]
        c["fire_locked"] += int(lk.sum())
        c["fire_locked_full"] += int((lk & ((ks[:, f_] == full[f_]) | fr_)).sum())
        c["fire_free"] += int((~lk).sum())
        c["fire_free_single"] += int((~lk & (ks[:, f_] == (1 << a[:, 5]))).sum())
        w_ = KO.index(6)
        lw = wk < 4
        c["wkey_locked"] += int(lw.sum())
        c["wkey_locked_ok"] += int((lw & ((ks[:, w_] == full[w_]) | fr_)).sum())     # (a locked weapon key: every draw presses nothing)
        m_ = KO.index(0)
        lm = kh[:, E.MIDDLE] < E.FINGER_HOLD[E.MIDDLE]
        c["fwd_locked"] += int(lm.sum())
        c["fwd_locked_full"] += int((lm & (ks[:, m_] == full[m_])).sum())
        norev = ~lm & ((last0[:, 0] == 1))                   # (from no key: every value plays itself)
        c["fwd_free_norev"] += int(norev.sum())
        c["fwd_free_norev_single"] += int((norev & (ks[:, m_] == (1 << a[:, 0]))).sum())
        c["frames"] += n
    out.update(own_draw_missing=miss, **c, by_output={nm: dict(free=round(float(s_[0] / s_[2]), 3), locked=round(float(s_[1] / s_[2]), 3))
                                                       for nm, s_ in zip(("forward", "strafe", "vertical", "fire", "weapon", "walk"), share)})
    out["PASS"] = bool(miss == 0 and c["fire_locked"] == c["fire_locked_full"] and c["fire_free"] == c["fire_free_single"]
                       and c["wkey_locked"] == c["wkey_locked_ok"] and c["fwd_locked"] == c["fwd_locked_full"]
                       and c["fwd_free_norev"] == c["fwd_free_norev_single"] and min(c["fire_locked"], c["wkey_locked"], c["fwd_locked"]) > 100)


def case_ownproj(E, out):
    env = make(E, "bloodrun", 8, 14)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(8)
    ix, nm = cols(E, "projectiles")
    own = [ix[k] for k, x in enumerate(nm) if x.startswith("his own")]
    assert len(own) == 18
    given = given_unseen = given_wrong = 0
    for t in range(1500):
        a = rand_act(E, env, rng)
        a[:, 6] = E.RL + 1                                   # the rocket launcher in hand, firing, the view swung about
        a[:, 5] = 1
        a[:, 3] = rng.integers(0, len(E.TURN), env.n)
        o, r, d, info = env.step(a)
        n = env.n
        ob = np.asarray(o)[:, own].reshape(n, 2, 9)
        s = env.state
        eye = env._eye(s)[:n]
        yaw, pit = np.radians(env.yaw[:n]), np.radians(env.pitch[:n])
        fd = np.stack([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), -np.sin(pit)], 1)
        cosc = env.fov()[2][:n]
        for i in range(n):
            act_ = np.nonzero(env.ra[i])[0]
            seen = []
            for k in act_:
                v = env.rp[i, k] - eye[i]
                dd = float(np.linalg.norm(v)) + 1e-6
                ok = dd < E.PROJ_FAR and float(v @ fd[i]) / dd > cosc[i]
                if ok:
                    ok = float((env.w.lines(eye[i:i + 1], env.rp[i:i + 1, k], mask=env.sight) if env.sight is not None
                                else env.w.lines(eye[i:i + 1], env.rp[i:i + 1, k]))[0]) >= 0.999
                seen.append((float(np.linalg.norm(env.rp[i, k] - s[i, :3])), k, ok))
            for j in range(2):
                if ob[i, j, 6:9].any():
                    given += 1
                    c_, si_ = math.cos(yaw[i]), math.sin(yaw[i])
                    best = None
                    for dd, k, ok in seen:
                        v = env.rp[i, k] - s[i, :3]
                        rv = np.clip(np.array([c_ * v[0] + si_ * v[1], -si_ * v[0] + c_ * v[1], v[2]]) / 1000.0, -3, 3)
                        if np.abs(rv - ob[i, j, :3]).max() < 2e-3:
                            best = ok
                    if best is None:
                        given_wrong += 1
                    elif not best:
                        given_unseen += 1
    out.update(OWN_PROJ_VIEW=bool(E.OWN_PROJ_VIEW), given=given, given_not_seen=given_unseen, not_matched=given_wrong)
    out["PASS"] = bool(given > 200 and given_wrong == 0 and ((given_unseen == 0) if E.OWN_PROJ_VIEW else (given_unseen > 0)))


def case_dodge(E, out):
    env = make(E, "campgrounds", 8, 15)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(9)
    ix, nm = cols(E, "b20d dodge")
    got, d_known, d_true, n = 0, 0.0, 0.0, 0
    cap = {}
    f0 = env._dodge

    def spy(pos, vel, known, opp_vel, visible, seen_t, opp, rf_, pick):
        r_ = f0(pos, vel, known, opp_vel, visible, seen_t, opp, rf_, pick)
        cap.update(known=np.asarray(known, np.float32).copy(), vis=np.asarray(visible, bool).copy(), out=r_.copy(),
                   yaw=np.asarray(env._sm_e["yaw"], np.float32).copy(), pick=None if pick is None else np.asarray(pick, np.int64).copy(),
                   rf=np.asarray(rf_, np.int64).copy())
        return r_
    env._dodge = spy
    worst = 0.0
    for t in range(1200):
        a = rand_act(E, env, rng)
        a[:, 5] = 0                                          # (no shots: no beam in view, whose line is read exactly)
        env.step(a)
        g = env.dg_st
        nn = env.n
        L_ = len(g["hist"])
        o_ = np.arange(nn) ^ 1
        pk = cap["pick"] if cap["pick"] is not None else np.broadcast_to(np.maximum(0, L_ - 1 - cap["rf"]), (nn,))
        pk = np.clip(np.asarray(pk, np.int64), 0, L_ - 1)                    # (the sighting his other enemy inputs are read from, as _dodge)
        H = [np.stack([h_[k_] for h_ in g["hist"]]) for k_ in range(3)]
        vis = cap["vis"][:nn] & (env.hp[:nn] > 0) & (env.hp[o_] > 0)
        if not vis.any():
            continue
        ey_ = np.radians(cap["yaw"][:nn])                    # (no beam in view counted here: frames with a beam excluded below)
        ep_ = np.radians(H[1][pk, o_] + g["face"][:, 1])
        fd = np.stack([np.cos(ep_) * np.cos(ey_), np.cos(ep_) * np.sin(ey_), -np.sin(ep_)], 1)
        for ep_src, acc in (("known", None), ("true", None)):
            epos = cap["known"][:nn] if ep_src == "known" else H[2][pk, o_]
            eeye = epos + np.array([0, 0, E.VIEW_H], np.float32)
            me = env.state[:nn, :3] + np.array([0, 0, 4.0], np.float32)
            rr = me - eeye
            rh = np.hypot(rr[:, 0], rr[:, 1]) + 1e-6
            u = np.stack([-rr[:, 1] / rh, rr[:, 0] / rh], 1)
            tt = (rr * fd).sum(1)
            miss = eeye + fd * np.maximum(tt, 0.0)[:, None] - me
            lr = np.clip(np.where(tt > 0, (miss[:, :2] * u).sum(1) / 100.0, 3.0 * np.sign((fd[:, :2] * u).sum(1) + 1e-9)), -3, 3)
            m_ = vis & (np.abs(cap["out"][:nn, 0]) > 0)
            dif = np.abs(lr[m_] - cap["out"][:nn, 0][m_])
            if ep_src == "known":
                d_known += float(dif.sum())
                worst = max(worst, float(dif.max()) if len(dif) else 0.0)
                n += int(m_.sum())
            else:
                d_true += float(dif.sum())
    out.update(DODGE_SEEN=bool(E.DODGE_SEEN), RANGE_WEBER=float(E.RANGE_WEBER), frames_in_view=n,
               mean_abs_diff_from_seen_enemy=round(d_known / max(n, 1), 6), largest=round(worst, 6),
               mean_abs_diff_from_true_place=round(d_true / max(n, 1), 6))
    out["PASS"] = bool(n > 500 and worst < 1e-4 and d_true / max(n, 1) > 1e-3)


def case_sight(E, out):
    env = make(E, "toxicity", 8, 16)
    env.round_t[:] = 1e9
    rng = np.random.default_rng(10)
    Z = []
    for t in range(3000):
        a = rand_act(E, env, rng)
        a[:, 5] = 0                                          # (no shots: no flinch)
        env.step(a)
        n = env.n
        o_ = np.arange(n) ^ 1
        vis = np.asarray(env.visible[:n], bool) & (env.flinch[:n] == 0)
        if t < 20 or not vis.any():
            continue
        eye = env._eye(env.state)[:n]
        dist = np.linalg.norm(env.state[o_, :3] - eye, axis=1)
        hw = np.minimum(np.degrees(np.arctan2(15.0, dist + 1e-6)), E.AIM3_SIZE_MAX)
        Z.append(np.asarray(env.percept[:n], np.float64)[vis] / hw[vis, None])
    Z = np.concatenate(Z)
    sd = np.sqrt((Z ** 2).mean(0))
    out.update(PERCEPT_SIGMA=float(E.PERCEPT_SIGMA), AIM3_SIZE_A=float(E.AIM3_SIZE_A), AIM3_SIZE_B=float(E.AIM3_SIZE_B),
               product=round(float(E.PERCEPT_SIGMA) * float(E.AIM3_SIZE_B), 6), frames=int(len(Z)),
               error_over_half_width_rms_yaw=round(float(sd[0]), 4), pitch=round(float(sd[1]), 4))
    out["PASS"] = bool(len(Z) > 2000 and abs(sd[0] - 0.25) < 0.025 and abs(sd[1] - 0.25) < 0.025)


def case_mix(E, out):
    res = dict(games=0, pros=0, left_pro=[], left_game=[])
    for mp, seed in (("bloodrun", 21), ("aerowalk", 22), ("hektik", 23), ("cure", 24), ("sinister", 25)):
        env = make(E, mp, 80, seed)
        env.round_t[:] = 1e9
        rng = np.random.default_rng(seed)
        env.step(rand_act(E, env, rng))
        g = np.asarray(env.game[:env.M])
        pm = np.asarray(env.pro_mm[:env.M], bool)
        res["pros"] += int(pm.sum())
        res["games"] += int(((g == 1) & ~pm).sum())
        left = (E.GAME_FRAMES - np.asarray(env.g_tick[:env.M])) * E.DT
        res["left_pro"] += list(left[pm])
        res["left_game"] += list(left[(g == 1) & ~pm])
    tot = res["games"] + res["pros"]
    out.update(MIX_FIRST=bool(E.MIX_FIRST), GAME_P=float(E.GAME_P), PRO_START_P=float(E.PRO_START_P), matches=tot,
               share_whole_games=round(res["games"] / max(tot, 1), 3),
               time_left_mean_s=dict(whole=round(float(np.mean(res["left_game"])), 1), pro=round(float(np.mean(res["left_pro"])), 1)))
    if E.MIX_FIRST:
        out["PASS"] = bool(tot == 400 and abs(res["games"] / tot - 0.75) < 0.05 and 260 < np.mean(res["left_game"]) < 340
                           and 170 < np.mean(res["left_pro"]) < 240)
    else:
        out["PASS"] = True


def case_routes(E, out):
    rows = {}
    for mp in MAPS10:
        env = make(E, mp, 1, 31)
        R = env.route
        G = [g for g, l in enumerate(env.route_goal) if l in ("MH", "RA", "YA", "RL", "RG", "LG")]
        ok = ~R.dead
        T = (env.route_o if env.route_o is not None else R).T[:len(env.route_goal)]     # (his travel-time inputs' ways: _routes, _alt)
        reach = {env.route_goal[g]: round(float(((T[g] < 1e8) & ok).sum() / ok.sum()), 3) for g in G}
        rows[mp] = dict(reach=reach, route_o=env.route_o is not None, jumps=len(getattr(env, "jumps", None) or ()),
                        open_jumps=len(env.jump_open or ()))
    out.update(PRO_WAYS=bool(E.PRO_WAYS), maps=rows)
    out["PASS"] = all(v["route_o"] == (v["open_jumps"] > 0) for v in rows.values())


def case_keycat(out):
    import torch
    src = open(os.path.join(ROOT, "sim", "train_duel_rnn.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    want = {"ks_lp", "ks_has", "KeyCat", "JumpCat"}
    got = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in want and node.name not in got:
            got[node.name] = ast.get_source_segment(src, node)
    assert set(got) == want, set(got)
    import textwrap
    ns = dict(torch=torch, KS_ON=True, KS_CODE=64)
    for k in ("ks_lp", "ks_has", "KeyCat", "JumpCat"):
        exec(textwrap.dedent(got[k]), ns)
    torch.manual_seed(0)
    lg = torch.randn(5, 10, requires_grad=True)
    d = ns["KeyCat"](logits=lg)
    p = torch.softmax(lg, -1)
    v = torch.tensor([3, 64 + 1023, 64 + (1 << 2) + (1 << 5), 64 + (1 << 7), 0])
    lp = d.log_prob(v)
    exp = torch.stack([torch.log(p[0, 3]), torch.tensor(0.0), torch.log(p[2, 2] + p[2, 5]), torch.log(p[3, 7]), torch.log(p[4, 0])])
    e1 = float((lp - exp).abs().max())
    lp[1].backward(retain_graph=True)
    g1 = float(lg.grad.abs().max())
    lg.grad = None
    lp.sum().backward()
    finite = bool(torch.isfinite(lg.grad).all())
    lgj = torch.randn(4, 3)
    dj = ns["JumpCat"](logits=lgj)
    vj = torch.tensor([1, 3, 4, 64 + 7])
    pj = torch.softmax(lgj, -1)
    expj = torch.stack([torch.log(pj[0, 1]), torch.log(pj[1, 0] + pj[1, 2]), torch.tensor(0.0), torch.tensor(0.0)])
    e2 = float((dj.log_prob(vj) - expj).abs().max())
    hs = ns["ks_has"](torch.tensor([64 + 5, 64 + 5, 3, 3]), torch.tensor([0, 1, 3, 2]))
    out.update(keycat_max_error=e1, full_set_gradient=g1, gradients_finite=finite, jumpcat_max_error=e2, ks_has=hs.tolist())
    out["PASS"] = bool(e1 < 1e-5 and g1 == 0.0 and finite and e2 < 1e-5 and hs.tolist() == [True, False, True, False])


CASES = {"fingers": (case_fingers, {}), "fire_hold": (case_fire_hold, {}), "keysets": (case_keysets, {}),
         "ownproj": (case_ownproj, {}), "ownproj_off": (case_ownproj, {"OWN_PROJ_VIEW": None}),
         "dodge": (case_dodge, {"RANGE_WEBER": "0.17"}), "sight": (case_sight, {"FLINCH_PER_DMG": "0", "FLINCH_MAX": "0"}),
         "mix": (case_mix, {}), "mix_off": (case_mix, {"MIX_FIRST": None}),
         "routes": (case_routes, {}), "routes_prow": (case_routes, {"PRO_WAYS": "1"}), "keycat": (None, {})}


def child(name):
    fn, over = CASES[name]
    out = {}
    if fn is None:
        case_keycat(out)
    else:
        os.environ.update(cmd_env(**over))
        sys.path.insert(0, os.path.join(ROOT, "sim"))
        import duel_env_ffa as E
        fn(E, out)
    print("RESULT " + json.dumps(out, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "child":
        child(sys.argv[2])
        return
    names = sys.argv[1:] or list(CASES)
    procs = [(nm, subprocess.Popen([sys.executable, os.path.abspath(__file__), "child", nm], creationflags=NOWIN, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)) for nm in names]
    allok = True
    for nm, p in procs:
        txt, _ = p.communicate()
        r_ = [x for x in txt.splitlines() if x.startswith("RESULT ")]
        if p.returncode != 0 or not r_:
            print("{}: FAILED TO RUN (exit {})\n{}".format(nm, p.returncode, txt[-3000:]))
            allok = False
            continue
        d_ = json.loads(r_[-1][7:])
        allok &= bool(d_.get("PASS"))
        print("{}: {}".format(nm, json.dumps(d_)))
    print("NAMES' TESTS: " + ("ALL PASS" if allok else "FAIL"))
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
