"""2.3c, change 2's farm tests (the card's equilibrium (b) to (d)): the simulator under 2.3c's command (PICK23=1, SMALL_W 1), one match, the
enemy parked far away, seat 0 placed and held still on the spot (all keys off), its stack and weapons set by hand. Each test counts seat 0's
pickups and new pay (stats["pick23"], the pay terms pick_small / pick_weapon / pick_ammo) against what the spawns allow:
  A  standing on a weapon's place he already holds (the rocket launcher, full of rockets after the first pickup): every respawn (5 s) of 60 s;
     allowed: the rounds above his best once (the first pickup that fills him), then 0
  B  fire then refill: he holds the rocket launcher at its cap, his ammo set down to 0 (as if fired) on the spot every 5 s; allowed: 0 (his
     best is the cap: refilling to it is never new)
  C  a weapon he lacks on its place, his life restarted (the weapon taken away) every 10 s: allowed 0.10 each life (every one, every life) and
     the respawn's rounds above his best within the life (10 rockets, 2 boxes: 0.08)
  D  a bubble loop above 100: health 150, standing on a health bubble's place for 120 s; allowed: each spawn's points at ITEM_PT_HI (5 x 0.002 =
     0.010 a bubble), and no charge-back as it decays
    CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/farm_test.py [map]"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))


def cmd_env(path):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", ROOT)
    return out


def main():
    mp = sys.argv[1] if len(sys.argv) > 1 else "bloodrun"
    ev = cmd_env(os.path.join(HERE, "train.cmd"))
    ev.update(cmd_env(os.path.join(HERE, "aim2_env.cmd")))
    ev.update(RDRILL_P="0", PRO_START_P="0", FIGHT_START_P="0", CONTEST_P="0", STAGGER_START="0")
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(mp))
    terms = list(E.PAY_TERMS)
    ok_all = True

    def run(name, item_pred, setup, every_s, secs, allowed_fn):
        nonlocal ok_all
        env = E.DuelEnv(os.path.join(ROOT, "data", "maps", mp + ".bsp"), n_matches=1, seed=4, loadout="all", nav=nav)
        env.kind_p = (1.0, 0.0, 0.0, 0.0)
        env.round_t[:] = 0.0
        env.round_len = env.arena_len = 1e9
        z = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
        env.step(z)
        env.round_t[:] = 0.0
        k_ = [k for k, d in enumerate(env.item_def) if item_pred(d)][0]
        far_ = env.spawns[int(np.argmax(np.linalg.norm(env.spawns - env.item_pos[k_], axis=1)))]
        pay = {t_: 0.0 for t_ in ("pick_small", "pick_weapon", "pick_ammo")}
        picks = 0
        st0 = np.array(env.stats.get("pick23", np.zeros((3, 3))), np.float64).copy()
        frames = int(secs / E.DT)
        for f_ in range(frames):
            if f_ % int(every_s / E.DT) == 0:
                p_ = env.item_pos[k_]
                env.w.reset(0, (float(p_[0]), float(p_[1]), float(p_[2]) + 20.0), (0.0, 0.0, 0.0), 0.0)
                env.w.reset(1, (float(far_[0]), float(far_[1]), float(far_[2]) + 20.0), (0.0, 0.0, 0.0), 0.0)
                env.state = env.w.state()
                setup(env, f_)
            o, r, d, info = env.step(z)
            pt_ = np.asarray(info["pay_terms"], np.float64)
            for t_ in pay:
                if t_ in terms:
                    pay[t_] += float(pt_[0, terms.index(t_)])
        st1 = np.array(env.stats.get("pick23", np.zeros((3, 3))), np.float64)
        d_ = st1 - st0
        tot = pay["pick_small"] if "bubble" in name else pay["pick_weapon"] + pay["pick_ammo"]   # (his own pickups' kinds: the other's charges aside)
        allowed = allowed_fn(env, k_, secs)
        ok = tot <= allowed + 1e-6
        ok_all &= ok
        print("{}: {} s on {} ({}): seat 0's new pay {:.4f} (small {:.4f}, weapon {:.4f}, ammo {:.4f}); pickups counted {}; allowed at most {:.4f}: {}".format(
            name, secs, env.item_def[k_][4] or env.item_def[k_][0], mp, tot, pay["pick_small"], pay["pick_weapon"], pay["pick_ammo"],
            d_[:, 0].astype(int).tolist(), allowed, "OK" if ok else "OVER"), flush=True)

    def hold_rl(env, f_):
        env.has[0, E.RL] = True
        if f_ == 0:
            env.ammo[0, E.RL] = 5.0

    def fire_refill(env, f_):
        env.has[0, E.RL] = True
        if f_ == 0:
            env.ammo[0, E.RL] = float(E.AMMO_MAX[E.RL])
            env._am_frame()
        env.ammo[0, E.RL] = 0.0

    def lack_rl(env, f_):
        env.has[0, E.RL] = False
        env.ammo[0, E.RL] = 0.0
        env.life_t[0] = 0.0                                  # (a new life: his best of every ammo starts again)

    def bubbles(env, f_):
        if f_ == 0:
            env.hp[0], env.armor[0] = 150.0, 0.0

    rl_ = lambda d: d[0] == "wp" and int(d[1]) == E.RL          # noqa: E731
    run("A standing on the rocket launcher held", rl_, hold_rl, 5.0, 60.0,
        lambda env, k, s: E.SMALL_W * E.ITEM_PT_LO * E.EZ_AMMO_PT * (float(E.AMMO_MAX[E.RL]) - 5.0) / 5.0)
    run("B fire then refill at the rocket launcher", rl_, fire_refill, 5.0, 60.0, lambda env, k, s: 0.0)
    run("C a weapon he lacks, a new life every 10 s", rl_, lack_rl, 10.0, 60.0,    # (each life: the weapon, 0.10, then its respawn's rounds above his best)
        lambda env, k, s: (s / 10.0) * E.SMALL_W * E.ITEM_PT_LO * (E.EZ_WPN + E.EZ_AMMO_PT * (min(float(E.AMMO_MAX[E.RL]), 20.0) - 10.0) / 5.0))
    bb_ = lambda d: d[0] == "hp" and int(d[1]) == 5              # noqa: E731
    run("D a bubble loop above 100", bb_, bubbles, 1e9, 120.0,
        lambda env, k, s: E.SMALL_W * E.ITEM_PT_HI * 5.0 * (1 + int(s // float(env.item_def[k][2]))))
    print("FARM TESTS PASSED" if ok_all else "FARM TESTS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
