"""(3.0d, CARD C3) Hearing's "coming or going" and "no trend yet" (game/hearing_trend.py), each against its name. Feeds the decision:
may the hearing group's 'coming or going' column go live with this value, and the flag join it?

    python -m tests.d30.test_hearing_trend

- a player coming: 600 units at one sound, 500 at the next 0.3 s later, no error drawn: +333.3 units a second; going: -333.3;
- the first sound from a player: no trend (value 0, flag 1); a second one 1.5 s later: still no trend; 1.0 s later: a trend;
- the error: 100,000 sounds of a player standing still give closing speeds of average 0 and spread 80 (to 1);
- a player walking toward him at 320 units a second with a footstep every 0.3 s (the game's step clock): the average is 320, with
  the 80's spread; a weapon's hum (a sound every frame, 25 ms apart) at 320 gives a trend on every frame;
- two players are kept apart (a sound from one does not give the other's trend);
- a new life forgets: after `forget`, the next sound has no trend, both ways;
- the column: / 400, clipped at +-1.5;
- the declarations: 'coming or going' and 'no trend yet' declared by name in the hearing sense."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    import hearing_trend as H
    m = H.TrendMemory(2, 2, 80.0, 1.0)
    c, nt = m.heard([0], [1], [600.0], [0.0])
    C.check(c[0] == 0.0 and nt[0], "the first sound from a player: no trend (value {:.1f}, flag {})".format(c[0], int(nt[0])))
    for _ in range(12):
        m.tick(0.025)
    c, nt = m.heard([0], [1], [500.0], [0.0])
    C.check(abs(c[0] - 100.0 / 0.3) < 1e-6 and not nt[0], "coming: 600 then 500 units 0.3 s later: {:+.1f} units a second (want +333.3), flag {}".format(c[0], int(nt[0])))
    for _ in range(12):
        m.tick(0.025)
    c, _ = m.heard([0], [1], [600.0], [0.0])
    C.check(abs(c[0] + 100.0 / 0.3) < 1e-6, "going: 500 then 600: {:+.1f} (want -333.3)".format(c[0]))
    for _ in range(60):
        m.tick(0.025)
    c, nt = m.heard([0], [1], [600.0], [0.0])
    C.check(c[0] == 0.0 and nt[0], "a second sound 1.5 s after the one before: no trend (value {:.1f}, flag {})".format(c[0], int(nt[0])))
    for _ in range(40):
        m.tick(0.025)
    c, nt = m.heard([0], [1], [600.0], [0.0])
    C.check(not nt[0], "a sound 1.0 s after the one before: a trend (flag {})".format(int(nt[0])))
    rng = np.random.default_rng(3)
    c, nt = H.coming_or_going(np.full(100000, 500.0), np.full(100000, 500.0), np.full(100000, 0.3), rng.standard_normal(100000), 80.0, 1.0)
    C.check(abs(c.mean()) < 1.0 and abs(c.std() - 80.0) < 1.0, "a player standing still, 100,000 sounds: average {:+.2f}, spread {:.2f} (80)".format(c.mean(), c.std()))
    out = []
    m = H.TrendMemory(1, 2, 80.0, 1.0)
    d, t = 3000.0, 0
    for f in range(4000):                                    # 100 s of a player walking at him at 320 (back to 3,000 when he arrives)
        m.tick(0.025)
        d -= 320.0 * 0.025
        if d < 100:
            d = 3000.0
            m.since[:] = H.NO_SOUND
        if f % 12 == 0:
            c, nt = m.heard([0], [1], [d], rng.standard_normal(1))
            if not nt[0]:
                out.append(c[0])
    out = np.array(out)
    C.check(abs(out.mean() - 320.0) < 80.0 * 4 / np.sqrt(len(out)) and abs(out.std() - 80) < 10,
            "walking at him at 320 with a step every 0.3 s: average {:.1f} over {} steps, spread {:.1f}".format(out.mean(), len(out), out.std()))
    m = H.TrendMemory(1, 2, 80.0, 1.0)
    hum, d = [], 800.0
    for f in range(400):
        m.tick(0.025)
        d -= 320.0 * 0.025
        c, nt = m.heard([0], [1], [d], rng.standard_normal(1))
        hum.append((c[0], nt[0]))
    C.check(not any(n_ for _, n_ in hum[1:]) and abs(np.mean([c_ for c_, _ in hum[1:]]) - 320.0) < 10.0,
            "a weapon's hum every frame at 320: a trend on every frame after the first ({:.1f} on average)".format(np.mean([c_ for c_, _ in hum[1:]])))
    m = H.TrendMemory(3, 3, 80.0, 1.0)
    m.heard([0], [1], [500.0], [0.0])
    m.tick(0.3)
    c, nt = m.heard([0], [2], [400.0], [0.0])
    C.check(nt[0] and c[0] == 0.0, "two players kept apart: a sound from the second after one from the first has no trend")
    m.tick(0.3)
    m.forget(0, 0, [1, 2])
    c, nt = m.heard([0], [1], [450.0], [0.0])
    m.heard([1], [0], [450.0], [0.0])
    C.check(nt[0], "a new life forgets: his memory of the others' sounds gone (flag {})".format(int(nt[0])))
    m2 = H.TrendMemory(3, 3, 80.0, 1.0)
    m2.heard([1], [0], [500.0], [0.0])
    m2.tick(0.3)
    m2.forget(0, 0, [1, 2])
    c, nt = m2.heard([1], [0], [450.0], [0.0])
    C.check(nt[0], "... and the others' memory of his sounds gone (flag {})".format(int(nt[0])))
    col = H.column([0.0, 400.0, -400.0, 2000.0, -2000.0])
    C.check(np.allclose(col, [0, 1, -1, 1.5, -1.5]), "the column: / 400, clipped at +-1.5 ({})".format(col.tolist()))
    C.check(H.COMING_OR_GOING.name == "coming or going" and H.TREND_KNOWN.name == "trend known" and H.COMING_OR_GOING.sense == "hearing"
            and H.TREND_KNOWN.sense == "hearing", "declared by name: 'coming or going' and 'trend known', sense hearing")
    C.finish()


if __name__ == "__main__":
    main()
