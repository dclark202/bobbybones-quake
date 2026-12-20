"""(ex_3.0_3; docs/exploiters/ex_3.0_3.md section 1; CLAUDE.md rule 8) ex_3.0_3's pay pays what its names say: DMG_W weighs each point of
damage he deals by the weapon that dealt it (rockets 1.5, rail 1, the lightning gun 0), RAIL_FAR_PAY 0 gives him no far-rail bonus and takes
nothing from him, each player by his own value. (UNOWNED_IN_PAY "lg" is ex_3.0_2's unchanged: tests/ex302/test_pay_ex302.py.) Feeds the
decision: may ex_3.0_3 train with this pay?

    python -m tests.ex303.test_pay_ex303 [--map campgrounds] [--frames 4000] [--seed 10]

1. DMG_W in real games (8 matches of the trainer's set-up through the checks' player, tests/g30/drive.py): ex_3.0_3's start on the even
   seats under its own block, 3.0d's end on the odd (every weapon 1). On every frame the damage pay booked to each seat (the pay split's
   "dmg_dealt") equals DMG_REWARD x the points it dealt, each by the weight of the weapon that dealt it, from the step's damage book, worked
   out here (to 1e-6). In the second half of the frames every seat is handed the rail and the rockets with full ammo, the one in hand one of
   them, every other frame. The even seats' points must include the rockets', the rail's and one other weapon's.
2. The far-rail bonus in the same games: on every frame with a rail hit, what the rail step adds to each seat's pay equals, worked out here
   from the positions, +(the shooter's own value) x share and -(the one hit's own value) x share, share = (distance - 500) / 300 within 0 to
   1. The even seats' value is 0, the odd seats' 0.2: an even seat's is 0 on every one, as shooter and as the one hit; the odd seats' is
   above 0 on their far hits and below 0 when hit from afar. Nothing here waits for the games' luck: after the games the same eight
   matches play a staged stretch, the two of each match put 600 to 900 units apart on an open line, one firing a real rail at the other (the
   game's own shot, trace, damage and pay steps), the even seat and the odd in turn, then rockets from 300 units; at least 10 far hits each way.
3. The same in a made scene, the two 900 units apart: with the values (0, 0.2), (0.2, 0), (0.2, 0.2), (0, 0) the shooter gets his own
   value, the one hit loses his own.
4. An own value below 0 or not a number is refused."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

EX303_DMG_W = "rl 1.5, rg 1, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"


def part1(mp, frames, seed):
    import numpy as np
    from tests.g30.drive import CheckGame
    he = os.path.join(C.main_checkout(), "data", "runs", "start_ex303_from_30d", "policy.pt")
    op = os.path.join(C.main_checkout(), "data", "runs", "start_ex303_from_30d", "control_30d_end.pt")
    G = CheckGame(mp, 8, seed, he, op)                       # (the trainer's game set-up; his save's own block on the even seats: its DMG_W
    env, E = G.env, G.E                                      # ex_3.0_3's; 3.0d's end's on the odd: every weapon 1)
    n = env.n
    import game_pay_win as GW
    from weapon_tables import weapon_weights
    C.check(np.allclose(np.asarray(env.seat("DMG_W"))[0::2], weapon_weights(EX303_DMG_W)) and np.all(np.asarray(env.seat("DMG_W"))[1::2] == 1.0),
            "1. the even seats play under the start save's own DMG_W (ex_3.0_3's), the odd under 3.0d's end's (every weapon 1)")
    W_even = np.asarray(weapon_weights(EX303_DMG_W), np.float64)
    ix = GW.PT_IX["dmg_dealt"]
    res = dict(frames=0, seat_frames=0, bad=0, worst=0.0, odd_bit=0, odd_n=0, book_bad=0, by_w={})
    orig = env._step_damage_pay

    def hook(rec):
        before = np.array(env.pt[:, ix], np.float64)
        by = dict(rec.damage_book["by"])
        by_w = dict(rec.damage_book.get("by_w") or {})
        out = orig(rec)
        got = np.array(env.pt[:, ix], np.float64) - before
        want = np.zeros(n)
        plain = np.zeros(n)
        pair = {}
        for (i, v, w), d in by_w.items():
            if i != v and i < n:
                pair[(i, v)] = pair.get((i, v), 0.0) + float(d)
                wgt = W_even[w] if i % 2 == 0 else 1.0
                want[i] += wgt * float(d)
                if i % 2 == 0:
                    res["by_w"][w] = res["by_w"].get(w, 0.0) + float(d)
        for (i, v), d in by.items():
            if i < n:
                plain[i] += float(d)
            if i != v and abs(pair.get((i, v), 0.0) - float(d)) > 1e-4:
                res["book_bad"] += 1
            if i == v and i < n:                             # (his own splash: in the book's points as the pay's dealt has them, weight 1)
                want[i] += float(d)
        want *= float(env.dmg_reward)
        diff = np.abs(got - want)
        res["worst"] = max(res["worst"], float(diff.max()))
        res["bad"] += int((diff > 1e-6).sum())
        odd = np.arange(1, n, 2)
        res["odd_n"] += len(odd)
        res["odd_bit"] += int((np.abs(got[odd] - float(env.dmg_reward) * plain[odd]) <= 1e-6).sum())
        res["frames"] += 1
        res["seat_frames"] += n
        return out
    env._step_damage_pay = hook
    C.check(np.all(np.asarray(env.seat("RAIL_FAR_PAY"))[0::2] == 0.0) and np.all(np.asarray(env.seat("RAIL_FAR_PAY"))[1::2] == 0.2),
            "2. the even seats' RAIL_FAR_PAY is 0 (the start save's own), the odd seats' 0.2 (3.0d's end's)")
    far = res["far"] = dict(hits=0, far_he=0, far_his=0, bad=0, worst=0.0, even_moved=0, odd_got=0.0, odd_lost=0.0)
    rail = env._rail

    def rail_hook(s, st, do_fire, do_w, reward):
        before = np.array(reward, np.float64)
        out = rail(s, st, do_fire, do_w, reward)
        got = np.array(reward, np.float64) - before
        want = np.zeros(len(before))
        for i, v in st.get("rail", ()):
            share = min(1.0, max(0.0, (float(np.linalg.norm(np.asarray(s[i, :3], np.float64) - s[v, :3])) - 500.0) / 300.0))
            want[i] += (0.2 if i % 2 else 0.0) * share
            want[v] -= (0.2 if v % 2 else 0.0) * share
            far["hits"] += 1
            if share > 0:
                far["far_he" if i % 2 == 0 else "far_his"] += 1
        far["worst"] = max(far["worst"], float(np.abs(got - want).max()))
        far["bad"] += int((np.abs(got - want) > 1e-6).sum())
        far["even_moved"] += int((got[0::2] != 0).sum())
        far["odd_got"] += float(got[1::2].clip(0).sum())
        far["odd_lost"] += float(got[1::2].clip(None, 0).sum())
        return out
    env._rail = rail_hook
    for t in range(frames):
        if t >= frames // 2 and t % 2 == 0:                  # (the second half: the rail and the rockets in every hand)
            env.has[:, [E.RG, E.RL]] = True
            env.ammo[:, E.RG] = E.AMMO_MAX[E.RG]
            env.ammo[:, E.RL] = E.AMMO_MAX[E.RL]
            env.weapon[:] = np.where(np.isin(env.weapon, [E.RG, E.RL]), env.weapon, E.RL if (t // 200) % 2 else E.RG)
        G.step()
    res["staged"] = staged(env, E)
    return res, E


def staged(env, E, shots=4):
    """(1, 2) the hits the two checks need, made and not waited for: in every match one player fires at the other on an open line, through the
    game's own step (part1's hooks on it), the two taking turns: the rail from afar, then the rockets from 300 units -> (the rail's distance,
    rails fired, rockets fired)"""
    import numpy as np
    from tests.f30.test_side_tables import _line, null
    n = env.n

    def turn(wpn, line, k, after):
        A, B = line
        who = np.arange(0, n, 2) + (np.arange(n // 2) + k) % 2
        foe = who ^ 1
        for f in range(80 + after):                          # (the weapon up and reloaded, one shot, its flight)
            for i, v in zip(who, foe):
                env.w.reset(int(i), A, (0, 0, 0), 0.0)
                env.w.reset(int(v), B, (0, 0, 0), 0.0)
            env.state = env.w.state()
            env.hp[:], env.armor[:] = 200.0, 0.0
            env.has[:, [wpn, E.G]] = True
            env.ammo[:, wpn] = E.AMMO_MAX[wpn]
            env.weapon[who], env.weapon[foe] = wpn, E.G
            d = env.state[foe, :3] + np.array([0.0, 0.0, 4.0]) - env._eye(env.state)[who]
            env.yaw[who] = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
            env.pitch[who] = -np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
            a = null(E, n)
            a[who, 5] = int(f == 79)
            env.step(a)
        return len(who)
    for dist in (900.0, 800.0, 700.0, 600.0):                # (the farthest open line this map has)
        far = _line(E, env, dist)
        if far is not None:
            break
    rails = sum(turn(E.RG, far, k, 0) for k in range(2 * shots))
    return dist, rails, sum(turn(E.RL, _line(E, env, 300.0), k, 20) for k in range(2))


def part3():
    import numpy as np
    import duel_env_ffa as E
    g = E.new_game("campgrounds", 1, 3)
    g.step(np.zeros((g.n, len(E.ACTION_DIMS)), np.int64))
    s = np.array(g.state if hasattr(g, "state") else g.s, np.float64)
    s[0, :3] = (0.0, 0.0, 0.0)
    s[1, :3] = (900.0, 0.0, 0.0)
    out = []
    for he, other in ((0.0, 0.2), (0.2, 0.0), (0.2, 0.2), (0.0, 0.0)):
        g.set_seat_values(np.array([0]), {"RAIL_FAR_PAY": he})
        g.set_seat_values(np.array([1]), {"RAIL_FAR_PAY": other})
        r = np.zeros(g.n)
        g._rail(s, {"rail": [(0, 1)]}, np.array([True, False]), np.array([E.RG, E.RG]), r)
        r2 = np.zeros(g.n)
        g._rail(s, {"rail": [(1, 0)]}, np.array([False, True]), np.array([E.RG, E.RG]), r2)
        out.append(np.allclose(r, [he, -other]) and np.allclose(r2, [-he, other]))
    C.check(all(out), "3. 900 units apart: the shooter gets his own value, the one hit loses his own, for (0, 0.2), (0.2, 0), (0.2, 0.2), "
                      "(0, 0), both ways: {}".format(out))
    ref = []
    for bad in (-0.1, float("nan")):
        try:
            g.set_seat_values(np.array([0]), {"RAIL_FAR_PAY": bad})
            ref.append(False)
        except (ValueError, SystemExit, AssertionError):
            ref.append(True)
    C.check(all(ref), "4. an own RAIL_FAR_PAY below 0 or not a number is refused: {}".format(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--frames", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    C.setup()
    import torch
    torch.set_num_threads(2)                                 # (small networks: more threads only wait on each other)
    res, E = part1(a.map, a.frames, a.seed)
    names = list(E.WEAPONS)
    print("== {} {} frames: points dealt by the even seats by weapon {}".format(a.map, res["frames"], {names[w]: round(v, 1) for w, v in sorted(res["by_w"].items())}))
    C.check(res["bad"] == 0 and res["book_bad"] == 0 and res["odd_bit"] == res["odd_n"] and len(res["by_w"]) >= 3
            and E.RL in res["by_w"] and E.RG in res["by_w"],
            "1. DMG_W: the damage pay booked on {} seat-frames equals DMG_REWARD x each point dealt by its weapon's weight (ex_3.0_3's on the "
            "even seats, 1 on the odd) on every one (largest difference {:.1e}); the odd seats' equal to DMG_REWARD x the points on "
            "{} of {}; the book's points by weapon sum to its points by pair (differ {}); weapons that dealt damage on the even seats: {}".format(
                res["seat_frames"], res["worst"], res["odd_bit"], res["odd_n"], res["book_bad"], len(res["by_w"])))
    f = res["far"]
    print("      the staged stretch: {1} rails fired {0:.0f} units apart, {2} rockets 300 apart".format(*res["staged"]))
    C.check(f["bad"] == 0 and f["even_moved"] == 0 and f["far_he"] >= 10 and f["far_his"] >= 10 and f["odd_got"] > 0 and f["odd_lost"] < 0,
            "2. the far-rail bonus on {hits} rail hits ({far_he} of his and {far_his} of the odd seats' beyond 500 units): as worked out here on "
            "every seat (largest difference {worst:.1e}); his seats' pay moved by it on {even_moved}; the odd seats got {odd_got:.2f}, lost "
            "{odd_lost:.2f}".format(**f))
    part3()
    C.finish()


if __name__ == "__main__":
    main()
