"""(W-162) Fight or leave, played both ways from the same moment: is the difference between the two branches steady enough to teach
from? (docs/runs/3.0f/CARD.md, "The stretch item"; docs/runs/3.0f/measure/fight_or_leave.md.)

One worker process plays one game of 3.0d's end against itself (tests/branch/game.py: the checks' seats and arena set-up, one match,
seat 0 his) and at each moment (his item picker's reading, both alive, the enemy in his view now or within the last second, at least
3 s after the last moment, not in the game's last 10 s) copies the game and plays, from the copy, two branches with K seed sets each:
  F: his target (the game reads it from column 10 of his action, game/game_targets.py) held at "the enemy" (EN) for 2.0 s (80 frames);
  L: held at his highest-scoring target at the moment that is not the enemy and not masked;
everything else his own draws, the enemy free, then 160 more frames free (6 s in all). Both branches of a seed set reseed every
random stream of the game and both sides alike (common random numbers). Read per branch at 4 s and 6 s:
  pay: his pay a frame (the game's reward for seat 0, under the trainer's DMG_REWARD / DMG_TAKEN_W / LG_DMG_PAY), discounted by gamma
  trainer: pay + gamma^H v(H) + [the long head's return - the short head's] on r_long (ppo_prep30._gae with long_c 1)
  dmg: the damage he dealt minus the damage he took (the game's pay terms dmg_dealt and dmg_taken over the pay's own factors)

    python -m tests.branch.fight_or_leave <map> <seed> <out.jsonl> <stop at, unix seconds> [K]"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

HOLD = 80                                                     # 2.0 s at 40 frames a second
HORIZONS = (160, 240)
GAP = 120                                                     # 3 s between moments
SEEN = 40                                                     # the enemy seen within the last 1 s
GAMMA, LONG_GAMMA = 0.999, 0.9998                             # settings/train30.toml gamma, long_gamma


def read_train():
    """gamma and long_gamma as the trainer reads them (settings/train30.toml)"""
    try:
        from teacher.train import settings30
        T = settings30.load()
        return float(T.gamma), float(T.long_gamma)
    except Exception:                                         # noqa: BLE001 - the file's values, as written above
        return GAMMA, LONG_GAMMA


def facts(G):
    env, E = G.env, G.E
    st = env.state
    d = float(np.linalg.norm(st[0, :3] - st[1, :3]))
    return dict(hp=[float(env.hp[0]), float(env.hp[1])], armor=[float(env.armor[0]), float(env.armor[1])], dist=d,
                weapon=[E.WEAPONS[int(env.weapon[0])], E.WEAPONS[int(env.weapon[1])]], dz=float(st[0, 2] - st[1, 2]),
                vis=[bool(env.visible[0]), bool(env.visible[1])], t=int(G.t))


def play_branch(B, force, gam, lgam, ix):
    """one branch: HOLD frames with his target forced, then free, to the last horizon -> its numbers at each horizon"""
    E, env = B.E, B.env
    d0 = float(np.linalg.norm(env.state[0, :3] - env.state[1, :3]))
    pay = rl_s = rl_l = 0.0
    dealt = taken = 0.0
    away_dist = away_los = False
    died = killed = False
    held = 0
    out = {}
    H = max(HORIZONS)
    for i in range(H + 1):
        r, info, a = B.step(force=force if i < HOLD else None)
        if i in HORIZONS:                                     # the value of the state at i: his network's step of frame i (B.v_at)
            v, v2 = B.v_at
            out[i] = dict(pay=pay, trainer=pay + gam ** i * v + (rl_l + lgam ** i * v2[1]) - (rl_s + gam ** i * v2[0]),
                          dmg=dealt - taken, v=v, v2=v2, dealt=dealt, taken=taken, died=died, killed=killed)
            if i == H:
                break
        pt = np.asarray(info["pay_terms"], np.float64)
        pay += gam ** i * float(r[0])
        rl = float(np.asarray(info["r_long"])[0])
        rl_s += gam ** i * rl
        rl_l += lgam ** i * rl
        dealt += pt[0, ix["dmg_dealt"]] / env.dmg_reward
        taken += -pt[0, ix["dmg_taken"]] / (env.dmg_reward * env.dmg_taken_w)
        for e in info["events"]:
            if int(e["victim"]) == 0:
                died = True
            elif int(e["victim"]) == 1 and int(e["killer"]) == 0:
                killed = True
        if i < HOLD:
            held += int(env.intent[0] == force)
            if i == HOLD - 1 and float(np.linalg.norm(env.state[0, :3] - env.state[1, :3])) > d0:
                away_dist = True
            if not env.visible[0] and not env.visible[1] and env.hp[0] > 0:
                away_los = True
        if bool(np.asarray(B.prev_done).any()):
            raise RuntimeError("the game ended inside a branch")
    out["away"] = dict(dist=away_dist, los=away_los)
    out["held"] = held / HOLD                                 # (the share of the hold's frames his target in the game was the forced one)
    return out


def main():
    mp, seed, out_path, stop_at = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    from checks.run import lower_priority
    lower_priority()
    from tests.branch.game import Game, SAVE
    gam, lgam = read_train()
    game_no = 0
    G = Game(SAVE, mp, seed)
    E = G.E
    EN = int(E.EN_INTENT)
    ix = {k: E.PAY_TERMS.index(k) for k in ("dmg_dealt", "dmg_taken")}
    last_seen, last_m, n_m = -10 ** 9, -10 ** 9, 0
    end_ok = int(E.GAME_FRAMES) - max(HORIZONS) - 400
    fh = open(out_path, "a")
    every = int(G.pol.BEL_L["every"])
    while time.time() < stop_at:
        if G.t >= end_ok:                                    # (one game a process: the engine keeps state between worlds of a process;
            break                                            # the launcher starts the next game in a new process)
        env = G.env
        due = (G.pol.gv + 1) % every == 0                   # (his item picker reads on the coming frame: the moment is taken before it)
        cand = due and env.hp[0] > 0 and env.hp[1] > 0 and G.t + 1 - last_seen <= SEEN and G.t + 1 - last_m >= GAP and G.t >= 200
        Hc = G.copy() if cand else None
        r, info, a = G.step()
        if env.visible[0] and env.hp[0] > 0 and env.hp[1] > 0:
            last_seen = G.t
        if Hc is None:
            continue
        assert bool(G.pol.k_r[0]), "the item picker did not read on the frame foreseen"
        lg = np.asarray(G.pol.last_target_logits[0], np.float64)
        ab = np.asarray(Hc.env.tabsent, bool)[0]
        ok = (lg > -1e4) & ~ab
        ok[EN] = False
        if not ok.any() or ab[EN] or lg[EN] <= -1e4:
            continue
        L = int(np.argmax(np.where(ok, lg, -np.inf)))
        last_m = G.t
        t0 = time.time()
        row = dict(map=mp, seed=seed, game=game_no, moment=n_m, at=facts(Hc), drawn=int(G.drawn), held=bool(G.pol.held_pick[0][0]),
                   intent=int(Hc.env.intent[0]), F=EN, L=L, L_name=E.INTENTS[L], drawn_name=E.INTENTS[int(G.drawn)],
                   logit_F=float(lg[EN]), logit_L=float(lg[L]), p_F=float(np.exp(lg[EN] - np.logaddexp.reduce(lg[lg > -1e4]))),
                   runs=[])
        H0 = Hc
        for k in range(K):
            pair = {}
            for nm, force in (("F", EN), ("L", L)):
                B = H0.copy()
                B.reseed(seed * 100003 + n_m * 101 + k)
                pair[nm] = play_branch(B, force, gam, lgam, ix)
                del B
            row["runs"].append(pair)
        row["secs"] = time.time() - t0
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        n_m += 1
    fh.close()


if __name__ == "__main__":
    main()
