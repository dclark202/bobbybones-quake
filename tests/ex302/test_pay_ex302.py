"""(ex_3.0_2; docs/exploiters/ex_3.0_2.md section 4; CLAUDE.md rule 8) ex_3.0_2's pay pays what its names say: DMG_W weighs each point of
damage he deals by the weapon that dealt it, UNOWNED_IN_PAY "lg" takes the lightning gun out of the big three's order pay and out of what
the win judge counts his. Feeds the decision: may ex_3.0_2 train with this pay?

    python -m tests.ex302.test_pay_ex302 [--map campgrounds] [--frames 2000] [--seed 7]

1. DMG_W in real games (8 matches of the trainer's set-up through the checks' player, tests/g30/drive.py): ex_3.0_2's start on the even
   seats under its own block's DMG_W "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1", 3.0d's end on the odd (every weapon 1). On
   every frame, the damage pay booked to each seat (the pay split's "dmg_dealt") against DMG_REWARD x the points it dealt to others,
   each by the weight of the weapon that dealt it, read from the step's damage book (by weapon), worked out here: equal on every seat-frame
   (to 1e-6: the book's points are float32's; a weight's smallest step, 0.25 of a point, is 1.25e-3 of pay); the odd seats' DMG_REWARD x
   the points (to 1e-6; to the bit by tests/f30/test_cf_identical.py); the book's points by weapon sum to its points by pair. The first
   half of the frames as played; in the second half every seat is handed the rail and the rocket launcher with full ammo, the one in hand
   one of them, every other frame (as tests/ex302/test_lessons_ex302.py's pass "rr"), so that the even seats deal damage with the rockets
   (1.25) and the rail (1.75) beside the played weapons (the lightning gun 0, the machine gun 1). The even seats' points by weapon are
   printed; the rockets', the rail's and at least one other weapon's must be among them.
2. The order pay (BIG_PICK_SEQ 0.12, 0.16, 0.20 by the big three he had): a seat whose UNOWNED_IN_PAY is "lg" picks up the lightning gun
   first (paid 0, not counted), then the rockets (0.12: his first) and the rail (0.16: his second); holding the lightning gun before does
   not count it; a seat without it: the lightning gun 0.12, the rockets 0.16, the rail 0.20.
3. The win judge (WIN_JUDGE): the chance of a match's first seat owning the lightning gun under UNOWNED_IN_PAY "lg" equals its chance
   not owning it without the name, and differs from its chance owning it without the name (so the gun moves the judge, and the name
   takes it out)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

EX302_DMG_W = "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"


def part1(mp, frames, seed):
    import numpy as np
    from tests.g30.drive import CheckGame
    he = os.path.join(C.main_checkout(), "data", "runs", "start_ex302_from_30d", "policy.pt")
    op = os.path.join(C.main_checkout(), "data", "runs", "start_ex302_from_30d", "control_30d_end.pt")
    G = CheckGame(mp, 8, seed, he, op)                       # (the trainer's game set-up; his save's own block on the even seats: its DMG_W
    env, E = G.env, G.E                                      # ex_3.0_2's; 3.0d's end's on the odd: every weapon 1)
    n = env.n
    import game_pay_win as GW
    from weapon_tables import weapon_weights
    C.check(np.allclose(np.asarray(env.seat("DMG_W"))[0::2], weapon_weights(EX302_DMG_W)) and np.all(np.asarray(env.seat("DMG_W"))[1::2] == 1.0),
            "1. the even seats play under the start save's own DMG_W (ex_3.0_2's), the odd under 3.0d's end's (every weapon 1)")
    W_even = np.asarray(weapon_weights(EX302_DMG_W), np.float64)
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
    for t in range(frames):
        if t >= frames // 2 and t % 2 == 0:                  # (the second half: the rail and the rockets in every hand)
            env.has[:, [E.RG, E.RL]] = True
            env.ammo[:, E.RG] = E.AMMO_MAX[E.RG]
            env.ammo[:, E.RL] = E.AMMO_MAX[E.RL]
            env.weapon[:] = np.where(np.isin(env.weapon, [E.RG, E.RL]), env.weapon, E.RL if (t // 200) % 2 else E.RG)
        G.step()
    return res, E


def part2():
    import numpy as np
    import duel_env_ffa as E
    g = E.new_game("campgrounds", 1, 3)
    g.step(np.zeros((g.n, len(E.ACTION_DIMS)), np.int64))
    g.set_seat_values(np.array([0]), {"UNOWNED_IN_PAY": "lg"})
    g.set_seat_values(np.array([1]), {"UNOWNED_IN_PAY": ""})   # (explicit: part 1's checks player set the settings' player block to his save's)
    g.big_got[:] = False
    g.has[:, [E.RL, E.LG, E.RG]] = False
    seq = []
    for i, b_ in ((0, 1), (0, 0), (0, 2), (1, 1), (1, 0), (1, 2)):      # (b_: 0 rockets, 1 lightning, 2 rail)
        seq.append(round(g._big_seq(i, b_, False), 6))
    g.big_got[:] = False
    g.has[:, [E.RL, E.LG, E.RG]] = False
    g.has[0, E.LG] = True                                    # (holding the lightning gun before: not counted)
    first_rl = round(g._big_seq(0, 0, False), 6)
    C.check(seq == [0.0, 0.12, 0.16, 0.12, 0.16, 0.2] and first_rl == 0.12 and not g.big_got[0, 1],
            "2. the order pay: under UNOWNED_IN_PAY lg the lightning gun, the rockets, the rail pay {}; without it {}; holding the lightning "
            "gun before, his first rockets pay {}".format(seq[:3], seq[3:], first_rl))


def part3():
    import numpy as np
    import duel_env_ffa as E
    g = E.new_game("campgrounds", 1, 3)
    g.step(np.zeros((g.n, len(E.ACTION_DIMS)), np.int64))
    if g.wb_judge is None:
        C.check(False, "3. the win judge is loaded (WIN_JUDGE)")
        return
    g.hp[:] = 100.0
    g.armor[:] = 0.0
    g.rsp_wait[:] = 0.0
    g.has[:, [E.RL, E.LG, E.RG]] = False
    g.has[1, E.RL] = True
    m = np.array([0])

    def chance(owns_lg, unowned):
        g.set_seat_values(np.array([0]), {"UNOWNED_IN_PAY": "lg" if unowned else ""})
        g.has[0, E.LG] = owns_lg
        return float(g._wb_chance(m, 300.0)[0]), float(g._wb_items_off(m, 300.0)[0])
    a, b, c = chance(True, True), chance(False, False), chance(True, False)
    C.check(a == b and a[0] != c[0], "3. the win judge's chance of his seat owning the lightning gun under UNOWNED_IN_PAY lg {:.6f} (the items' "
            "part {:.6f}) equals not owning it without the name {:.6f} ({:.6f}); owning it without the name {:.6f}".format(a[0], a[1], b[0], b[1], c[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    C.setup()
    res, E = part1(a.map, a.frames, a.seed)
    names = list(E.WEAPONS)
    print("== {} {} frames: points dealt by the even seats by weapon {}".format(a.map, res["frames"], {names[w]: round(v, 1) for w, v in sorted(res["by_w"].items())}))
    C.check(res["bad"] == 0 and res["book_bad"] == 0 and res["odd_bit"] == res["odd_n"] and len(res["by_w"]) >= 3
            and E.RL in res["by_w"] and E.RG in res["by_w"],
            "1. DMG_W: the damage pay booked on {} seat-frames equals DMG_REWARD x each point dealt by its weapon's weight (ex_3.0_2's on the "
            "even seats, 1 on the odd) on every one (largest difference {:.1e}); the odd seats' equal to DMG_REWARD x the points on "
            "{} of {}; the book's points by weapon sum to its points by pair (differ {}); weapons that dealt damage on the even seats: {}".format(
                res["seat_frames"], res["worst"], res["odd_bit"], res["odd_n"], res["book_bad"], len(res["by_w"])))
    part2()
    part3()
    C.finish()


if __name__ == "__main__":
    main()
