"""(3.0f S2; CLAUDE.md rule 8) The labels' arithmetic on hand-made numbers (seconds): the window's value (the stack's cap by the game's
armor rule, the faster kill's edge, his own splash at 0.9, the cut at the enemy's death), a fight's lethal stack, the price's fading.
Feeds the decision: do the sums say what their names say?

    python -m tests.f30.test_cf_units"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    import cf_common as CC
    from ledger import lethal
    from inputs_weapon_choice import would_kill
    from game_base3 import ARMOR_ABSORB
    wv = CC.window_value
    one = lambda e, s, land, t0, hp, ar, cut=1 << 60: wv(np.array([e], np.float64), np.array([s], np.float64), np.array([land]),  # noqa: E731
                                                       np.ones((1, len(e)), bool), np.array([t0]), np.array([hp]), np.array([ar]),
                                                       np.array([cut]))
    v, c, k, o = one([80.0], [0.0], [10], 10, 125.0, 0.0)
    C.check(abs(v[0] - 80.0) < 1e-9 and k[0] == -1, "a rail hit of 80 on 125 health, no armor: 80, no kill ({})".format(v[0]))
    v, c, k, o = one([80.0], [0.0], [12], 10, 70.0, 0.0)
    want = 70.0 + 30.0 * (1.0 - 2 * 0.025 / 1.5)
    C.check(abs(v[0] - want) < 1e-9 and k[0] == 12, "a kill of a 70 stack at 0.05 s: 70 + 30 x (1 - 0.05 / 1.5) = {:.4f} ({:.4f})".format(
        want, v[0]))
    v2, _, _, _ = one([6.0] * 12, [0.0] * 12, list(range(10, 34, 2)), 10, 70.0, 0.0)
    C.check(abs(v2[0] - (70.0 + 30.0 * (1.0 - 22 * 0.025 / 1.5))) < 1e-9, "lightning's 12 ticks killing 70 at 0.55 s: the edge smaller "
            "({:.3f} against the rail's {:.3f})".format(v2[0], v[0]))
    hp, ar = 100.0, 50.0
    v, c, k, o = one([100.0, 100.0], [0.0, 0.0], [10, 20], 10, hp, ar)
    save1 = min(ar, math.ceil(100 * ARMOR_ABSORB))
    hp1, ar1 = hp - (100 - save1), ar - save1
    save2 = min(ar1, math.ceil(100 * ARMOR_ABSORB))
    hp2 = hp1 - (100 - save2)
    C.check(abs(c[0] - (200.0 - max(0.0, -hp2))) < 1e-9 and k[0] == 20, "two rockets on 100 health and 50 armor: counted {} (the overkill "
            "{} not counted), kill on the second".format(c[0], -hp2))
    v, c, k, o = one([84.0], [42.0], [10], 10, 200.0, 0.0)
    C.check(abs(v[0] - (84.0 - 0.9 * 42.0)) < 1e-9, "a rocket's splash 84 on him, 42 on himself: 84 - 0.9 x 42 ({})".format(v[0]))
    v, c, k, o = one([80.0, 80.0], [0.0, 0.0], [10, 70], 10, 300.0, 0.0, cut=40)
    C.check(abs(v[0] - 80.0) < 1e-9, "the enemy's real death at frame 40 cuts the hit at 70 ({})".format(v[0]))
    for h_, a_ in ((100.0, 0.0), (125.0, 100.0), (20.0, 150.0), (1.0, 0.0)):
        L = lethal(h_, a_)
        ok = bool(would_kill(np.array([h_]), np.array([a_]), np.array([L]), ARMOR_ABSORB)[0]) and not bool(
            would_kill(np.array([h_]), np.array([a_]), np.array([L - 1.0]), ARMOR_ABSORB)[0])
        C.check(ok, "lethal({}, {}) = {}: the least hit the game's armor rule kills with".format(h_, a_, L))
    rho = math.exp(-0.025 / 60.0)
    p = 0.0
    for _ in range(2400):
        p = rho * p + (1.0 - rho) * 50.0
    C.check(abs(p - 50.0 * (1.0 - math.exp(-1.0))) < 1e-6, "the price fed 50 a frame for one minute reads 50 x (1 - 1/e) ({:.4f})".format(p))
    C.check(abs(CC.JITTER_MEAN - 0.05 * (1 - math.exp(-0.12 / 0.05))) < 1e-12, "the reload spread's mean: E min(Exp(0.05 s), 0.12 s) = "
            "{:.5f} s".format(CC.JITTER_MEAN))
    C.finish()


if __name__ == "__main__":
    main()
