"""(W-081) The server's game side does what its names say (CLAUDE.md rule 8): server/seat.py's game clock and ServerGame, on Blood Run with
frames made here (no game server). Feeds the decision: may 3.0d's server go to the owner and the public server as "3.0d as trained"?

    python -m tests.server.test_seat [--save data/runs/duel_gru_3_0d/policy.pt]

  the block      he plays the save's own per-player block, whole (one aim: no level lays anything over it); the version name of his run
  GameClock      a real game's clock as he is shown it (a ten-minute game, a shorter one shown as a game's last minutes, overtime folded),
                 outside a game a clock that holds at ten minutes, the score counted from the clock's start outside a real game
  ServerGame     the game under the save's block (served(): every name as the save holds it, the dice's memory 127 ms); a forced
                 action row becomes the command (forward and jump keys through the fingers, fire, a turn to the right side); an item
                 taken next to him is his pickup (note_take) and is in the frame's "pickups" as his; a death of the other seat is noted
                 (his knowledge of the death, the respawn wait) and its respawn ends the wait; the person's seat plays no network (its
                 row is the row of no keys); the frame's "ms_inputs" and "ms_network" are the times of observe() and of the network; the
                 mind view's meta line names the version of his run"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    root = C.setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.join(root, "data", "runs", "duel_gru_3_0d", "policy.pt"))
    a = ap.parse_args()
    import numpy as np
    from server import seat as SE
    # ---- the block
    block, ck = SE.save_block(a.save)
    C.check(not any(hasattr(SE, n) for n in ("AIM_LEVELS", "AIM_MAX", "aim_block")), "no aim level is left in server/seat.py")
    C.check(SE.version_of("duel_gru_3_0d") == "3.0d", "the version name of duel_gru_3_0d is 3.0d (got {})".format(SE.version_of("duel_gru_3_0d")))
    # ---- GameClock
    c = SE.GameClock(("game", 0.0), 0.0, 600.0, True, 120.0)
    C.check(abs(c.fed(c.elapsed(30.0)) - 30.0) < 1e-9, "a ten-minute game at 30 s is shown 30 s")
    c5 = SE.GameClock(("game", 0.0), 0.0, 300.0, True, 0.0)
    C.check(abs(c5.fed(c5.elapsed(30.0)) - 330.0) < 1e-9, "a five-minute game at 30 s is shown as a game's 330 s")
    C.check(abs(c.fed(650.0, True) - (600.0 - 120.0 + 50.0)) < 1e-9, "overtime: 50 s past the limit is shown 50 s into the last 120 s")
    cf = SE.GameClock(("free",), 0.0)
    C.check(cf.fed(cf.elapsed(900.0)) == 600.0, "outside a game the clock holds at ten minutes")
    cf.score(7, 3)
    C.check(cf.score(7, 5) == 2.0, "outside a real game the score is counted from the clock's start")
    # ---- ServerGame
    import torch
    g = SE.ServerGame(a.save, "bloodrun", seed=5, run="duel_gru_3_0d")
    C.check(g.block == block, "the game's block is the save's own, whole ({} names)".format(sum(len(v) for v in block.values())))
    C.check("aim" not in g.describe() and "aim" not in g.served(), "describe() and served() name no aim level")
    C.check(g.mind_meta()["version"] == "3.0d", "the mind view's meta line names version 3.0d (got {})".format(g.mind_meta()["version"]))
    sv = g.served()
    flat = {k: v for p in block.values() for k, v in p.items()}
    bad = [k for k, v in flat.items() if sv["settings"].get(k) != v]
    C.check(not bad, "served(): every name of the block as the save holds it ({} names; differ: {})".format(len(flat), bad))
    C.check(sv["network"]["aim_dice_memory_ms"] == 127.0 and abs(sv["dice_keep_share"] - math.exp(-25.0 / 127.0)) < 1e-12,
            "the dice's memory 127 ms, keep share exp(-25/127) = {:.6f}".format(sv["dice_keep_share"]))
    env, E = g.env, g.E
    names = g.weapons
    p0, p1 = env.state[0, :3].copy(), env.state[1, :3].copy()
    kills = [0, 0]
    alive1 = [True]

    def seat(i, pos):
        return dict(id=i, alive=True if i == 0 else alive1[0], pos=[float(v) for v in pos], vel=[0.0, 0.0, 0.0], view=[0.0, 90.0 * i],
                    health=125 if (i == 0 or alive1[0]) else -20, armor=0, weapon=5,
                    has={n: n in ("rl", "mg", "g") for n in names}, ammo={n: (10 if n == "rl" else 100 if n == "mg" else 0) for n in names},
                    ducked=False, buttons=0, up=0, score=kills[i], kills=kills[i], deaths=0, dmg_dealt=0, dmg_taken=0, ground=True)
    near = int(np.argmin(np.linalg.norm(env.item_pos - p0[None], axis=1)))
    cls_of = {v: k for k, v in E.ITEM_DEFS.items()}              # (each map item as the game names its class)
    items = [[100 + k, cls_of[tuple(env.item_def[k])], *[float(v) for v in env.item_pos[k]], True, 0, False] for k in range(env.nI)]
    t = [1000.0]

    def frame(forced=None, item_down=None):
        t[0] += 0.025
        its = [list(x) for x in items]
        if item_down is not None:
            its[item_down][5] = False
            its[item_down][6] = int(t[0] * 1000) + 25000
        snap = dict(t=t[0], seats=[seat(0, p0), seat(1, p1)], missiles=[], items_now_ms=int(t[0] * 1000), items=[tuple(x) for x in its],
                    game=dict(t0=None, timelimit_s=600.0, overtime_s=0.0, level_s=None, scoreboard=False))
        with torch.inference_mode():                         # (as the brain plays a frame: server/brain.py; its load's trace is made so)
            return g.frame(snap, forced=forced)
    out = frame()
    C.check(out["ms_inputs"] > 0.0 and out["ms_network"] > 0.0,
            "the frame's times: inputs {:.2f} ms, network {:.2f} ms".format(out["ms_inputs"], out["ms_network"]))
    C.check(out["a"][1].tolist()[:5] == [1, 1, 0, len(E.TURN) // 2, len(E.PITCH) // 2], "the person's seat plays no network: its row is no keys, no turn")
    row = np.zeros((2, len(E.ACTION_DIMS) + 1), np.int64)
    row[:, 0], row[:, 1], row[:, 3], row[:, 4], row[:, -1] = 1, 1, len(E.TURN) // 2, len(E.PITCH) // 2, -1
    fwd = row.copy()
    fwd[0, 0], fwd[0, 2], fwd[0, 5], fwd[0, 3] = 2, 1, 1, len(E.TURN) - 1
    cmds = [frame(forced=fwd)["cmd"] for _ in range(8)]
    C.check(any(c[0] == 127 for c in cmds) and any(c[2] == 127 for c in cmds),
            "forced forward and jump reach the command through the fingers (forward {}, up {})".format([c[0] for c in cmds], [c[2] for c in cmds]))
    C.check(any(c[3] == 1 for c in cmds), "forced fire reaches the command (buttons {})".format([c[3] for c in cmds]))
    dy = ((cmds[-1][6] - 0.0 + 180.0) % 360.0) - 180.0
    C.check((dy > 0) == (float(E.TURN[-1]) > 0) and abs(dy) > 0.5, "the last turn step turns his view its way ({:.2f} degrees after 8 frames)".format(dy))
    frame(forced=row)
    took_before = float(env.v02_took[0, near])
    p0[:] = env.item_pos[near]
    before = frame(forced=row)
    took = frame(forced=row, item_down=near)
    C.check(float(env.v02_took[0, near]) < 0.1 and took_before > 1.0,
            "an item taken next to him is his pickup: since he took it {:.2f} s (was {:.0f})".format(float(env.v02_took[0, near]), took_before))
    C.check(before["pickups"] == [] and took["pickups"] == [(0, items[near][1])],
            "the frame's pickups: none before, his own of the item then ({} / {})".format(before["pickups"], took["pickups"]))
    alive1[0] = False
    kills[0] = 1
    frame(forced=row)
    C.check(float(env.e_life[0, env.slot[1]]) < 0.1 and int(env.rsp_wait[1]) > 0,
            "the other's death is noted: his knowledge of it {:.2f} s old, the respawn wait {} frames".format(float(env.e_life[0, env.slot[1]]), int(env.rsp_wait[1])))
    alive1[0] = True
    frame(forced=row)
    C.check(int(env.rsp_wait[1]) == 0, "the other's respawn ends the wait")
    C.finish()


if __name__ == "__main__":
    main()
