"""2.3c M2: are the teleporters in the route field? For each map, under the measurement's settings (<settings.json> of run_m23c.py): the
map's teleporters (trigger brushes), the walking map's teleporter links (sim/build_nav.py: a walker run that came out far away), those the
route field keeps (WALK_FIX drops a link whose entrance is over TELE_FAR from its start or whose straight line to the entrance is shut), and
for every route goal (the items, the holding places) the share of the walking map's points whose shortest way to it takes a teleporter.
    C:\\Users\\<you>\\anaconda3\\python.exe docs/runs/2.3/2.3c/measure/tele_check.py <settings.json> [maps]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")


def main():
    S = json.load(open(sys.argv[1]))
    os.environ.update({k: str(v) for k, v in S["sets"].items()})
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    maps = sys.argv[2].split(",") if len(sys.argv) > 2 else MAPS
    out = {}
    for mp in maps:
        nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(mp))
        env = E.DuelEnv(os.path.join(ROOT, "data", "maps", mp + ".bsp"), n_matches=1, seed=1, loadout="all", nav=nav)
        R = env.route
        g = json.load(open(nav))
        tin = np.asarray(env.tele_in, np.float64).reshape(-1, 3)
        tl = [(int(a), int(b)) for a, b, t, k in g["edges"] if k == "tele"]
        kept = []
        for (a, b), p in R._enter.items():
            if len(tin) and np.linalg.norm(tin - np.asarray(p, np.float64), axis=1).min() < 1.0:
                kept.append((a, b))
        ks = set(kept)
        names = list(env.route_goal) + ["H{}".format(k + 1) for k in range(len(R.goals) - len(env.route_goal))]
        use = {}
        live = ~R.dead
        for gi in range(len(R.goals)):
            nx = R.next[gi]
            via = np.array([(int(a), int(nx[a])) in ks for a in range(len(nx))], bool)
            # the points whose way to the goal takes a teleporter somewhere along it: follow the steps (at most 400)
            through = np.zeros(len(nx), bool)
            for a in np.nonzero(live & (nx >= 0))[0]:
                u, k = int(a), 0
                while u >= 0 and k < 400:
                    v = int(nx[u])
                    if v < 0:
                        break
                    if (u, v) in ks:
                        through[a] = True
                        break
                    u, k = v, k + 1
            use[names[gi] if gi < len(names) else str(gi)] = dict(first_step=int(via.sum()), through=int(through.sum()),
                                                                 share=round(float(through[live].mean()), 4))
        out[mp] = dict(teleporters=len(tin), tele_in=tin.round(0).tolist(), tele_out=np.asarray(env.tele_out).round(0).tolist(),
                       nav_tele_links=len(tl), kept_in_route=len(ks), points=int(live.sum()), goals=use)
        print(mp, "teleporters", len(tin), "| walking map's teleporter links", len(tl), "| kept in the route field", len(ks),
              "| goals whose way takes one from some point:", sum(1 for v in use.values() if v["through"] > 0), "of", len(use), flush=True)
        for k, v in use.items():
            if v["through"]:
                print("    {:4s} {:5d} points ({:.1%}) go through a teleporter".format(k, v["through"], v["share"]))
    json.dump(out, open(os.path.join(HERE, "tele_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
