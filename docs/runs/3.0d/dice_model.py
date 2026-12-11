"""3.0d card, the model behind DETAILS.md section 1: what a spread of turn odds does to the view through aim_1.0's two filters,
with fresh dice and with a lean of a given memory. Fixed bell-shaped odds; no enemy, no feedback, no learning. It is a model of
the hand only (branch carry, game/game_hand.py 8-18 and 325-345): the view's speed keeps 75% of its last value (20% for steps up
to 1 degree), is capped at 30 degrees a frame, then a low-pass of 4 Hz + 0.5 Hz per degree a frame while view and command go the
same way. Run: python dice_model.py"""
import numpy as np

DT_MS, N = 25.0, 400000


def run(memory_ms, spread, mean=2.0, seed=0):
    rng = np.random.default_rng(seed)
    r = 0.0 if memory_ms <= 0 else float(np.exp(-DT_MS / memory_ms))
    z = np.empty(N)
    z[0] = rng.normal()
    e = rng.normal(size=N) * np.sqrt(1.0 - r * r)
    for t in range(1, N):
        z[t] = r * z[t - 1] + e[t]
    cmd = mean + spread * z                                  # the step played, degrees a frame
    mv = hb = 0.0
    out = np.empty(N)
    for t in range(N):
        c = cmd[t]
        s = 0.2 if abs(c) <= 1.0 else 0.75                   # MOUSE_SMOOTH_FINE / MOUSE_SMOOTH
        mv = max(-30.0, min(30.0, s * mv + (1.0 - s) * c))   # TURN_CAP
        eff = abs(hb) if hb * mv >= 0 else 0.0               # HB_CODIR 1
        k = 1.0 - np.exp(-2.0 * np.pi * (4.0 + 0.5 * eff) * DT_MS / 1000.0)   # HB_FC 4, HB_BETA 0.5
        hb += k * (mv - hb)
        out[t] = hb
    dv = np.abs(np.diff(out))
    return np.percentile(dv, 50), np.percentile(dv, 90), out.std()


if __name__ == "__main__":
    print("memory ms | spread deg/frame | view's change of speed p50 / p90 | wobble of the view's speed (sd)")
    for memory in (0, 50, 100, 127, 150, 250):
        for spread in (4.65, 2.0, 1.0):
            a, b, c = run(memory, spread)
            print("{:9d} | {:16.2f} | {:.2f} / {:.2f} | {:.2f}".format(memory, spread, a, b, c))
    print("the hand's lag at rest: {:.0f} ms + {:.0f} ms".format(-DT_MS / np.log(0.75), -DT_MS / np.log(np.exp(-2 * np.pi * 4.0 * DT_MS / 1000.0))))
