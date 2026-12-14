"""(3.0f S6; CLAUDE.md rule 8) The weapon readouts' second set (game/weapon_readouts.py WF_*, wsplit_f) counts what its names say, on real
frames: "owning loaded" the frames alive with the weapon owned and a round or more (rockets, lightning, all three with the rail); "in hand
by distance" the frames alive with the enemy noticed in view, by his weapon in hand and the enemy's true distance in the band (close under
300 units, middle to 768, far beyond); "in hand by the enemy's weapon" the same frames by the weapon his eyes give him in the enemy's hand
(the game's as-seen record). And the first set (wsplit) is unchanged by the second. Feeds the decision: may the monitoring session read
3.0f's "more varied across the main three, more appropriate" from these numbers? Minutes.

    python -m tests.f30.test_weapon_readouts_30f [--frames 600] [--map bloodrun]"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--map", default="bloodrun")
    o = ap.parse_args()
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import weapon_readouts as WR
    from tests.f30.test_side_tables import rand_actions
    env = E.new_game(o.map, 4, 51)
    n = env.n
    rng = np.random.default_rng(52)
    env.observe()
    NW = len(E.WEAPONS)
    tot = dict(bad=0, seen=0)
    real = env._weapon_split

    def spy(rec):                                            # (the readout's own moment in the step: what it reads, read beside it)
        seats = np.arange(n)
        alive = (env.hp[:n] > 0) & (env.rsp_wait[:n] <= 0) & (env.kind[seats // env.G] == E.NORMAL)
        exp = np.zeros((n, WR.WF_N))
        own = lambda w: env.has[:n, w] & (env.ammo[:n, w] >= 1.0)   # noqa: E731
        exp[:, WR.WF_OWN_RL] = alive & own(E.RL)
        exp[:, WR.WF_OWN_LG] = alive & own(E.LG)
        exp[:, WR.WF_OWN_ALL3] = alive & own(E.RL) & own(E.LG) & own(E.RG)
        enemy = env._others_arr()[:n, 0]
        vis = alive & np.asarray(env.visible, bool)[:n]
        d = np.linalg.norm(env.state[enemy, :3] - env.state[:n, :3], axis=1)
        sw = getattr(env, "_enemy_as_seen", None)
        for s in np.nonzero(vis)[0]:
            band = 0 if d[s] < 300.0 else (1 if d[s] < 768.0 else 2)
            exp[s, WR.WF_DIST + band * NW + env.weapon[s]] += 1
            if sw is not None and int(sw["weapon"][s]) >= 0:
                exp[s, WR.WF_VSW + int(sw["weapon"][s]) * NW + env.weapon[s]] += 1
            tot["seen"] += 1
        dd = np.asarray(env.seat_wc, np.float64) - env.wsplit_wc   # (3.0g G3: this frame's shots, the readout's own reading)
        exp[:, WR.WF_LG_DRY] = alive & env.has[:n, E.LG] & (env.ammo[:n, E.LG] < 1.0)
        r_ = vis & (d <= 768.0) & (env.weapon[:n] == E.LG) & own(E.LG)
        exp[:, WR.WF_REACH_LG] = r_
        exp[:, WR.WF_REACH_LG_SHOTS] = np.where(r_, dd[:, E.LG, 0], 0.0)
        on_ = alive & (env.weapon[enemy] == E.LG) & np.asarray(env.visible, bool)[enemy] & (dd[enemy, E.LG, 0] > 0)
        exp[:, WR.WF_LGON] = on_
        exp[:, WR.WF_LGON_DMG] = np.where(on_, np.asarray(rec.damage_book["dmg_taken"], np.float64)[:n], 0.0)
        tot["lgon"] = tot.get("lgon", 0) + int(on_.sum())
        tot["reach"] = tot.get("reach", 0) + int(r_.sum())
        before = env.wsplit_f.copy()
        real(rec)
        tot["bad"] += int((np.abs((env.wsplit_f - before) - exp) > 0).any(1).sum())
    env._weapon_split = spy
    for t in range(o.frames):
        a = rand_actions(E, n, rng)
        a[:, 6] = np.where(rng.random(n) < 0.1, a[:, 6], 0)
        env.step(a)
    bad, seen_frames = tot["bad"], tot["seen"]
    C.check(bad == 0 and seen_frames > 50, "the second set's counters equal what their names say on {} seat-frames ({} with the enemy in view): "
            "{} seat-frames differ (3.0g G3's: {} frames in the lightning gun's reach, {} under the enemy's lightning)".format(
                n * o.frames, seen_frames, bad, tot.get("reach"), tot.get("lgon")))
    rec = WR.weapon_split_f_record(env.wsplit.sum(0), env.wsplit_f.sum(0), tuple(E.WEAPONS))
    shares_ok = all(abs(sum(v for k, v in b.items() if k != "frames") - 1.0) < 1e-3 for b in rec["in_hand_by_distance"].values() if b["frames"])
    C.check(shares_ok and rec["owning_loaded"] is not None, "the record: shares by distance sum to 1 in each band with frames ({}), owning "
            "loaded {}".format({k: v["frames"] for k, v in rec["in_hand_by_distance"].items()}, rec["owning_loaded"]))
    C.check(env.wsplit.shape[1] == WR.WS_N and WR.WS_N == WR.WS_LIVE_T + len(E.INTENTS),
            "the first set (wsplit) keeps 3.0e's {} columns: the second set is apart".format(WR.WS_N))
    C.finish()


if __name__ == "__main__":
    main()
