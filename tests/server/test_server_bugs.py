"""(W-S07) The server's game side reads the real game as the simulator books it, where W-S06 found it did not (CLAUDE.md rules 8, 9):
server/seat.py's damage taken, the game's own ground flag, the dropped weapons and the weapon he chose, on Blood Run with frames made
here (no game server; the real game's numbers are the probe's of WORKLOG W-S07: two bots under full control on Lost World, the counters
read every frame). Feeds the decision: may the image with these fixes go to the public server?

    python -m tests.server.test_server_bugs [--save data/runs/duel_gru_3_0d/policy.pt]

  taken()        the damage a seat took this frame, as the simulator's damage book: the tick-down above 100 is none (150/150 to 149/149,
                 the counter +0); a rail on 100 armor is 80 (the counter +80, health 100 to 73, armor 100 to 47); the rail that kills a
                 player of 30 health is 80 (the game's counter of damage taken +30, the other's of damage dealt +80); a lightning hit
                 with the tick-down on the same frame is 6 (health 139 to 132, both counters +6); his own rocket's splash is 42 (health
                 100 to 58, the counter +0), with 100 armor too (100/100 to 86/72); a fall is none (the counter +10, not in lava or
                 slime); lava is 30 (the counter +30, his feet in Blood Run's lava); a telefrag is his whole stack and one, the other's;
                 his own splash that kills him at 30 health is 30 (his deaths counter +1); the game's reset at a match's countdown (110
                 health to 0, the deaths counter not risen) is none
  a frame        the tick-down gives no pain sound to the other in earshot and no hit feedback; the rail on armor gives the pain sound
                 and the feedback 0.8 with the hit's direction; his own splash gives the feedback 0.42, the pain sound, and no direction
                 and no flinch (not the enemy's hit); a telefrag is the arriver's damage dealt
  ground         fill() takes the game's own flag (groundEntityNum): off the ground standing still is off, on the ground at 250 units a
                 second up is on
  dropped        a weapon a dead player left (the game's dropped flag) lying 10 units from a map's weapon is a dropped weapon of his
                 game (drop_w) and is never bound to the map's item: the item stays up, and when the dropped one is taken (down on its
                 last frame) nothing of the map's item changes and nobody took an item; a map's item binds only to an item of its own
                 class (bind_item: a mega's class at a weapon's place binds to nothing)
  weapon want    chose() and held(): the game disagreeing with his choice is counted from the choice; a new choice starts the count
                 again, and the game's own weapon is taken after 80 frames (2 s) of disagreement with that choice"""
import argparse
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
    g = SE.ServerGame(a.save, "bloodrun", seed=7, run="duel_gru_3_0d")
    env, E = g.env, g.E
    names = g.weapons
    # ---- taken(), with the probe's numbers
    here = [float(v) for v in env.state[0, :3]]
    lava = [-529.0, -385.0, 15.0 - float(E.MINS[2]) - 1.0]  # (his feet one unit into Blood Run's lava)

    def sd(h, a_, dt, pos=None, deaths=0):
        return dict(health=h, armor=a_, dmg_taken=dt, pos=pos or here, alive=h > 0, deaths=deaths)
    cases = [("the tick-down above 100", sd(150, 150, 0), sd(149, 149, 0), 0.0, False, (0.0, False)),
             ("a rail on 100 armor", sd(100, 100, 0), sd(73, 47, 80), 80.0, False, (80.0, False)),
             ("the rail that kills at 30 health", sd(30, 0, 0), sd(-50, 0, 30, deaths=1), 80.0, False, (80.0, False)),
             ("a lightning hit on a tick-down's frame", sd(139, 0, 0), sd(132, 0, 6), 6.0, False, (6.0, False)),
             ("his own rocket's splash", sd(100, 0, 0), sd(58, 0, 0), 0.0, False, (42.0, False)),
             ("his own rocket's splash on 100 armor", sd(100, 100, 0), sd(86, 72, 0), 0.0, False, (42.0, False)),
             ("a fall", sd(100, 0, 0), sd(90, 0, 10), 0.0, False, (0.0, False)),
             ("a fall on 100 armor", sd(100, 100, 0), sd(97, 93, 10), 0.0, False, (0.0, False)),
             ("lava", sd(200, 0, 0, lava), sd(170, 0, 30, lava), 0.0, False, (30.0, False)),
             ("a telefrag", sd(100, 100, 0), sd(-999, 0, 200, deaths=1), 0.0, True, (201.0, True)),
             ("his own rocket's splash that kills him", sd(30, 0, 0), sd(-12, 0, 0, deaths=1), 0.0, False, (30.0, False)),
             ("the game's reset at a match's countdown (110 health to 0, no death counted)", sd(110, 0, 0), sd(0, 0, 0), 0.0, False, (0.0, False))]
    C.check(g.in_liquid(lava) and not g.in_liquid(here), "lava: Blood Run's lava place is in lava, his own place is not")
    for name, q, p, enemy, tele, want in cases:
        got = g.taken(p, q, enemy, tele)
        C.check(got == want, "taken(): {}: {} (want {})".format(name, got, want))
    # ---- frames
    p0, p1 = env.state[0, :3].copy(), env.state[1, :3].copy()
    p1[:] = p0 + np.array([150.0, 0.0, 0.0], np.float32)        # (the other within earshot)
    cls_of = {v: k for k, v in E.ITEM_DEFS.items()}
    items = [[100 + k, cls_of[tuple(env.item_def[k])], *[float(v) for v in env.item_pos[k]], True, 0, False] for k in range(env.nI)]
    st = [dict(h=100, a=0, dt=0, dd=0, alive=True, ground=True, vz=0.0, pos=p0), dict(h=100, a=0, dt=0, dd=0, alive=True, ground=True,
                                                                                         vz=0.0, pos=p1)]
    t = [1000.0]
    extra = []

    def seat(i):
        s_ = st[i]
        return dict(id=i, alive=s_["alive"], pos=[float(v) for v in s_["pos"]], vel=[0.0, 0.0, float(s_["vz"])], view=[0.0, 0.0 if i == 0 else 180.0],
                    ground=s_["ground"], health=s_["h"], armor=s_["a"], weapon=5, has={n: n in ("rl", "lg", "mg", "g") for n in names},
                    ammo={n: (10 if n == "rl" else 100 if n in ("mg", "lg") else 0) for n in names}, ducked=False, buttons=0, up=0, score=0,
                    kills=0, deaths=s_.get("deaths", 0), dmg_dealt=s_["dd"], dmg_taken=s_["dt"])
    row = np.zeros((2, len(E.ACTION_DIMS) + 1), np.int64)
    row[:, 0], row[:, 1], row[:, 3], row[:, 4], row[:, -1] = 1, 1, len(E.TURN) // 2, len(E.PITCH) // 2, -1

    def frame():
        t[0] += 0.025
        snap = dict(t=t[0], seats=[seat(0), seat(1)], missiles=[], items_now_ms=int(t[0] * 1000),
                    items=[tuple(x) for x in items] + [tuple(x) for x in extra],
                    game=dict(t0=None, timelimit_s=600.0, overtime_s=0.0, level_s=None, scoreboard=False))
        return g.frame(snap, forced=row)
    for _ in range(3):
        frame()
    st[0].update(h=150, a=150)
    frame()
    st[0].update(h=149, a=149)
    frame()
    C.check(float(env.fb[0, 1]) == 0.0 and float(env.pain_t[1]) > 0.0,
            "a frame of the tick-down: no hit feedback ({:.2f}) and no pain heard by the other (its clock {:.3f} s)".format(float(env.fb[0, 1]), float(env.pain_t[1])))
    st[0].update(h=100, a=100)
    frame()
    frame()
    st[0].update(h=73, a=47, dt=80)
    st[1].update(dd=80)
    frame()
    C.check(abs(float(env.fb[0, 1]) - 0.8) < 1e-6 and float(env.pain_t[1]) == 0.0 and abs(float(env.fb[0, 2])) + abs(float(env.fb[0, 3])) > 0.5,
            "a rail on armor: the feedback {:.2f}, the pain heard (its clock {:.3f}), the hit's direction ({:.2f}, {:.2f})".format(
                float(env.fb[0, 1]), float(env.pain_t[1]), float(env.fb[0, 2]), float(env.fb[0, 3])))
    frame()
    st[0].update(h=100, a=0)
    frame()
    fl0 = float(env.flinch[0])
    st[0].update(h=58)
    frame()
    C.check(abs(float(env.fb[0, 1]) - 0.42) < 1e-6 and float(env.fb[0, 2]) == 0.0 and float(env.fb[0, 3]) == 0.0
            and float(env.pain_t[1]) == 0.0 and float(env.flinch[0]) <= fl0,
            "his own splash: the feedback {:.2f}, no direction ({:.2f}, {:.2f}), the pain heard (its clock {:.3f}), no flinch ({:.4f} after {:.4f})".format(
                float(env.fb[0, 1]), float(env.fb[0, 2]), float(env.fb[0, 3]), float(env.pain_t[1]), float(env.flinch[0]), fl0))
    st[0].update(h=100, a=100)
    frame()
    # a telefrag: the other arrives on him from far, he dies; the game counts his stack in his counter and nothing in the other's
    st[1].update(pos=p0 + np.array([600.0, 0.0, 0.0], np.float32))
    frame()
    st[1].update(pos=p0 + np.array([10.0, 0.0, 0.0], np.float32))
    st[0].update(h=-999, a=0, dt=st[0]["dt"] + 200, alive=False, deaths=1)
    dealt_before = float(env.dmg_life[1])
    frame()
    C.check(abs(float(env.dmg_life[1]) - dealt_before - 201.0) < 1e-4 and abs(float(env.fb[1, 0]) - 2.0) < 1e-6,
            "a telefrag is the arriver's damage dealt: {:.0f} (want 201), its feedback {:.2f}".format(float(env.dmg_life[1]) - dealt_before, float(env.fb[1, 0])))
    st[0].update(h=125, a=0, alive=True)
    st[1].update(pos=p1)
    frame()
    frame()
    # ---- ground
    st[0].update(ground=False, vz=0.0)
    frame()
    off = float(env.state[0, 6])
    st[0].update(ground=True, vz=250.0)
    frame()
    on = float(env.state[0, 6])
    C.check(off == 0.0 and on == 1.0, "ground: the game's flag off standing still is off ({}), on at 250 units a second up is on ({})".format(off, on))
    st[0].update(vz=0.0)
    frame()
    # ---- dropped weapons
    k_w = next(k for k in range(env.nI) if env.item_def[k][0] == "wp")
    pos_w = env.item_pos[k_w] + np.array([10.0, 0.0, 0.0], np.float32)
    extra[:] = [[900, "weapon_railgun", *[float(v) for v in pos_w], True, int(t[0] * 1000) + 20000, True]]
    out = frame()
    C.check(int(env.drop_w[0, 0]) == E.RG and 900 not in g.item_ent and bool(env.item_up[0, k_w]),
            "a dropped railgun 10 units from the map's {}: a dropped weapon of his game ({}), never bound, the map's item up".format(
                env.item_def[k_w][4], int(env.drop_w[0, 0])))
    extra[0][5] = False
    out = frame()
    C.check(bool(env.item_up[0, k_w]) and out["pickups"] == [] and 900 not in g.item_ent and int(env.drop_w[0, 0]) == -1,
            "the dropped railgun taken: the map's item still up, no pickup ({}), gone from the dropped weapons".format(out["pickups"]))
    extra[:] = []
    far_mega = all(np.linalg.norm(env.item_pos[k] - env.item_pos[k_w]) > 40 for k in range(env.nI) if env.item_def[k][4] == "MH")
    C.check(far_mega and g.bind_item("item_health_mega", env.item_pos[k_w]) == -1,
            "a mega's class at the {}'s place binds to nothing".format(env.item_def[k_w][4]))
    C.check(g.bind_item(cls_of[tuple(env.item_def[k_w])], env.item_pos[k_w] + 5.0) == k_w, "the {}'s own class 5 units off binds to it".format(env.item_def[k_w][4]))
    # ---- the weapon he chose
    RL, LG, MG = names.index("rl"), names.index("lg"), names.index("mg")
    env.has[0, [RL, LG, MG]] = True
    g.want_w = (RL, 0)
    for _ in range(50):
        g.held(MG)
    n50 = g.want_w[1]
    g.chose(LG)
    after = g.want_w
    kept = [g.held(MG) for _ in range(80)]
    C.check(n50 == 50 and after == (LG, 0), "a new choice starts the count again: {} frames of disagreement, then {} after the choice".format(n50, after))
    C.check(all(k == LG for k in kept) and g.held(MG) == MG,
            "the new choice is held for 80 frames (2 s at 40 a second) of disagreement, then the game's own weapon")
    g.want_w = (MG, 5)
    g.chose(MG)
    C.check(g.want_w == (MG, 5), "the same choice again keeps the count ({})".format(g.want_w))
    C.finish()


if __name__ == "__main__":
    main()
