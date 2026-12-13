"""(3.0f S1) The added cost of the side tables per frame of observe(), as a share. Feeds the decision: can the trainer's workers make the
side tables on every frame without slowing a rollout noticeably (the brief asks the share on 336 seats, 400 frames)?

    python -m tests.f30.measure_tables_cost [--seats 336] [--frames 400] [--map bloodrun]

Two games of the same seed and the same random actions, one with every seat's SIDE_TABLES off and one with it on. Timed on every frame:
observe() whole (step() calls it), and inside it the weapon rows (_weapon_rows) and the side tables' call (_side_tables). The added cost:
(the weapon rows on - off) + the side tables' call, against observe() off; and observe() on against off whole. One process, below
normal priority; the machine's other load is not controlled (another worker's tests may run beside it)."""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def run(E, mp, matches, frames, on):
    import numpy as np
    env = E.new_game(mp, matches, 555)
    env.set_seat_values(np.arange(env.n), {"SIDE_TABLES": bool(on)})
    T = dict(observe=[], rows=[], side=[])
    for name, key in (("observe", "observe"), ("_weapon_rows", "rows"), ("_side_tables", "side")):
        real = getattr(env, name)

        def timed(*a, _real=real, _key=key, **k):
            t0 = time.perf_counter()
            r = _real(*a, **k)
            T[_key].append(time.perf_counter() - t0)
            return r
        setattr(env, name, timed)
    env.observe()
    for k in T:
        T[k].clear()
    rng = np.random.default_rng(9)
    for _ in range(frames):
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
        a[:, 6] = np.where(rng.random(env.n) < 0.1, a[:, 6], 0)
        env.step(a)
    return {k: np.asarray(v) for k, v in T.items()}, env.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seats", type=int, default=336)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--map", default="bloodrun")
    o = ap.parse_args()
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    off, n = run(E, o.map, o.seats // 2, o.frames, False)
    on, _ = run(E, o.map, o.seats // 2, o.frames, True)
    ms = lambda x: 1000.0 * float(np.median(x))              # noqa: E731
    added = ms(on["rows"]) - ms(off["rows"]) + ms(on["side"])
    print("{} seats, {} frames, {}: observe() median off {:.1f} ms, on {:.1f} ms (whole: {:+.1%}); the weapon rows off {:.2f} ms, on {:.2f} "
          "ms; the side tables' call {:.2f} ms; added {:.2f} ms = {:.1%} of observe() off (means: observe off {:.1f}, on {:.1f} ms)".format(
              n, o.frames, o.map, ms(off["observe"]), ms(on["observe"]), ms(on["observe"]) / ms(off["observe"]) - 1.0, ms(off["rows"]),
              ms(on["rows"]), ms(on["side"]), added, added / ms(off["observe"]), 1000 * off["observe"].mean(), 1000 * on["observe"].mean()),
          flush=True)


if __name__ == "__main__":
    main()
