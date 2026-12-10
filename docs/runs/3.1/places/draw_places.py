"""(3.1, W-104) Pictures of each map's places (game/places.py) and of its old zones (sim/zones/<map>.json), top-down, for the owner.

Two steps, because the pinned interpreter's matplotlib does not load:

    <pinned python> docs/runs/3.1/places/draw_places.py export DIR     # each map's points, places, old zones, items: DIR/<map>.npz
    <system python> docs/runs/3.1/places/draw_places.py draw DIR       # docs/runs/3.1/places/<map>.png, <map>_old_zones.png
    <pinned python> docs/runs/3.1/places/draw_places.py export DIR [places folder]
    <system python> docs/runs/3.1/places/draw_places.py draw-setting DIR final        # <map>_final.png (the version-4 places)
(<map>_fine.png and <map>_finer.png were drawn by version 3's two settings, which have left the module.)

The export runs one map a process (B-17), hidden, below-normal priority, at most 4 at once, and reads the places' and spot facts'
files from the data folder (it makes none: run tests/tables/test_places.py first).

The pictures: the live standing points seen from above, coloured by place (neighbouring places get different colours), the place's
number at its centre's standing point, the big items (mega, red armor, yellow armors, rocket, rail and lightning pads) marked and
labelled, dead points left out. Floors: where a map's floors lie over each other (more than STACKED_SHARE of the occupied 64 x 64-unit
columns hold live points more than STACKED_Z apart in height), the picture has one panel a band of height. A band is a range of height;
each place (each old zone) goes whole into the band of its members' median height, so no place is cut between panels; the bands' limits
are the ones (two bands, else three) that leave the fewest stacked columns inside a band, the limits taken between the places' median
heights. The other bands' points are drawn faint in each panel for context. An item goes into its place's band."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
MAPS = ("aerowalk", "battleforged", "bloodrun", "campgrounds", "cure", "furiousheights", "hektik", "lostworld", "sinister", "toxicity")
BIG = ("MH", "RA", "YA", "RL", "RG", "LG")
COLUMN = 64.0                                   # the stacked-floor test's column (units)
STACKED_Z = 96.0                                # two live points in one column this far apart in height: floors over each other
JUMP_RISE = 275.0 ** 2 / (2.0 * 800.0)          # one jump's rise (game/places.py JUMP_RISE): a place spanning more is labelled
#                                                 "number (span u)" at its centre
STACKED_SHARE = 0.03                            # more stacked columns than this share of the occupied ones: panels by height


def export_one(name, out, folder=""):
    sys.path.insert(0, ROOT)
    from tests.d30 import common as C
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import ways_between as WB
    import places as PL
    import zonemap
    g = E.new_game(name, 1, 1)
    F = WB.game_field(g)
    P = PL.Places(F, None, name, make=False, folder=folder or None)
    Z = zonemap.load(name)
    lab = [d[4] for d in g.item_def]
    keep = [k for k, x in enumerate(lab) if x in BIG]
    item_pos = np.asarray(g.item_pos, np.float32)[keep]
    np.savez(out, nodes=np.asarray(F.nodes, np.float32), dead=np.asarray(F.dead, bool), place=P.of_point, centre=P.centre,
             adjacent=P.adjacent, within=P.seen_within, zone=np.asarray(Z.node_zone, np.int64), zone_k=int(Z.k),
             item_label=np.array([lab[k] for k in keep]), item_pos=item_pos, item_place=P.place_of(item_pos),
             item_zone=Z.locate(item_pos))


def export(folder, places_folder=""):
    os.makedirs(folder, exist_ok=True)
    flags = (0x08000000 | 0x00004000) if os.name == "nt" else 0
    todo, run = list(MAPS), []
    while todo or run:
        while todo and len(run) < 4:
            m = todo.pop(0)
            run.append((m, subprocess.Popen([sys.executable, os.path.abspath(__file__), "one", m, os.path.join(folder, m + ".npz"), places_folder],
                                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)))
        time.sleep(0.5)
        for r in list(run):
            if r[1].poll() is not None:
                run.remove(r)
                err = r[1].stderr.read().decode(errors="replace")
                print(r[0], "exported" if r[1].returncode == 0 else "FAILED " + err[-1500:], flush=True)


def stacked(xy, z):
    """the number of occupied columns, and of those holding points more than STACKED_Z apart in height"""
    import numpy as np
    c = np.floor(xy / COLUMN).astype(np.int64)
    key = c[:, 0] * 100003 + c[:, 1]
    order = np.argsort(key, kind="stable")
    k, zz = key[order], z[order]
    starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    lo = np.minimum.reduceat(zz, starts)
    hi = np.maximum.reduceat(zz, starts)
    return len(starts), int((hi - lo > STACKED_Z).sum())


def bands(nodes, groups):
    """the height limits of the panels -> sorted list of limits (empty: one panel). groups: each live point's group"""
    import numpy as np
    import itertools
    xy, z = nodes[:, :2], nodes[:, 2]
    occupied, st = stacked(xy, z)
    if st <= STACKED_SHARE * occupied:
        return []
    med = {g: float(np.median(z[groups == g])) for g in np.unique(groups)}
    cuts = sorted(set(med.values()))
    cand = [(a + b) / 2.0 for a, b in zip(cuts[:-1], cuts[1:])]
    gz = np.array([med[g] for g in groups])
    best = None
    for nb in (1, 2):
        for lims in itertools.combinations(cand, nb):
            band = np.searchsorted(np.array(lims), gz)
            tot = sum(stacked(xy[band == b], z[band == b])[1] for b in range(nb + 1) if (band == b).any())
            if best is None or tot < best[0]:
                best = (tot, list(lims))
        if best[0] <= STACKED_SHARE * occupied:
            break
    return best[1]


def colours(groups, nodes, k):
    """a colour index per group so that groups with members within 72 units of each other differ (greedy, largest first)"""
    import numpy as np
    near = np.zeros((k, k), bool)
    for s in range(0, len(nodes), 256):
        d = np.linalg.norm(nodes[s:s + 256, None, :] - nodes[None, :, :], axis=2) < 72.0
        a, b = np.nonzero(d)
        near[groups[s:s + 256][a], groups[b]] = True
    np.fill_diagonal(near, False)
    col = -np.ones(k, np.int64)
    count = np.zeros(len(PALETTE), np.int64)
    for g in np.argsort(-near.sum(1), kind="stable"):
        used = set(col[near[g]].tolist())
        free = [c for c in range(len(PALETTE)) if c not in used] or list(range(len(PALETTE)))
        c = min(free, key=lambda x: (count[x], x))                  # the least used colour its near groups do not have
        col[g] = c
        count[c] += 1
    return col


PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#393b79",
           "#ad494a", "#637939", "#7b4173", "#e7ba52", "#3182bd"]
ITEM_STYLE = {"MH": ("*", "#0000ff", 260), "RA": ("s", "#ff0000", 140), "YA": ("s", "#ffcc00", 140), "RL": ("^", "#000000", 120),
              "RG": ("D", "#00aa00", 110), "LG": ("v", "#00bbbb", 120)}


def picture(path, title, nodes, groups, centres, k, limits, items, item_group):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gz = np.array([float(np.median(nodes[groups == g, 2])) if (groups == g).any() else 0.0 for g in range(k)])
    gband = np.searchsorted(np.array(limits), gz) if limits else np.zeros(k, np.int64)
    nb = len(limits) + 1
    col = colours(groups, nodes, k)
    lo, hi = nodes[:, :2].min(0) - 64, nodes[:, :2].max(0) + 64
    asp = (hi[1] - lo[1]) / max(hi[0] - lo[0], 1.0)
    fig, axes = plt.subplots(1, nb, figsize=(9 * nb, 9 * asp + 1.2), squeeze=False)
    for b in range(nb):
        ax = axes[0, b]
        inb = gband[groups] == b
        ax.scatter(nodes[~inb, 0], nodes[~inb, 1], s=6, c="#dddddd", marker="s", linewidths=0)
        ax.scatter(nodes[inb, 0], nodes[inb, 1], s=20, c=[PALETTE[col[g] % len(PALETTE)] for g in groups[inb]], marker="s", linewidths=0)
        for g in range(k):
            if gband[g] != b or centres[g] is None:
                continue
            span = float(np.ptp(nodes[groups == g, 2])) if (groups == g).any() else 0.0
            ax.text(centres[g][0], centres[g][1], str(g) if span <= JUMP_RISE else "{} ({:.0f}u)".format(g, span), fontsize=11, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.6, alpha=0.85))
        for (lab, p), g in zip(items, item_group):
            if g < 0 or gband[g] != b:
                continue
            mk, cc, sz = ITEM_STYLE[lab]
            ax.scatter([p[0]], [p[1]], marker=mk, s=sz, c=cc, edgecolors="black", linewidths=1.0, zorder=5)
            ax.annotate(lab, (p[0], p[1]), xytext=(7, 7), textcoords="offset points", fontsize=10, fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="#ffffe0", ec="none", alpha=0.85))
        rng = ("height of the place's median: " + ("below {:.0f}".format(limits[0]) if b == 0 else
               ("{:.0f} and above".format(limits[-1]) if b == nb - 1 else "{:.0f} to {:.0f}".format(limits[b - 1], limits[b])))) if nb > 1 else "all heights"
        ax.set_title("{} ({})".format(title if nb == 1 else "{}, panel {} of {}".format(title, b + 1, nb), rng), fontsize=11)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def draw(folder, suffix="", old=True):
    import numpy as np
    if old:                                       # the version-1 command: its pictures (<map>.png, <map>_old_zones.png) are kept as they are
        kept = [m for m in MAPS if os.path.exists(os.path.join(HERE, m + ".png")) or os.path.exists(os.path.join(HERE, m + "_old_zones.png"))]
        if kept:
            raise SystemExit("not drawn: the version-1 pictures of {} exist and are kept (use draw-setting for the live places)".format(", ".join(kept)))
    rows = []
    for m in MAPS:
        z = np.load(os.path.join(folder, m + ".npz"))
        live = ~z["dead"]
        nodes = z["nodes"][live]
        place = z["place"][live]
        k = int(place.max()) + 1
        limits = bands(nodes, place)
        items = list(zip([str(x) for x in z["item_label"]], z["item_pos"]))
        pts = z["nodes"]
        cen = [pts[c] for c in z["centre"]]
        picture(os.path.join(HERE, m + suffix + ".png"), "{}: {} places{}".format(m, k, " (" + suffix[1:] + ")" if suffix else " (new)"), nodes, place, cen, k, limits, items,
                z["item_place"].tolist())
        if not old:
            rows.append((m, k, len(limits) + 1, limits))
            print(m, "drawn,", len(limits) + 1, "panel(s)", [round(x) for x in limits], flush=True)
            continue
        # old zones: only the zones with live points, numbered as in the zones file; centre = the member nearest the zone's mean
        zone = z["zone"][live]
        zk = int(z["zone_k"])
        zc = []
        for g in range(zk):
            mm = nodes[zone == g]
            zc.append(None if not len(mm) else mm[int(np.argmin(np.linalg.norm(mm - mm.mean(0), axis=1)))])
        zone_ok = np.where(zone >= 0, zone, zk)
        picture(os.path.join(HERE, m + "_old_zones.png"), "{}: {} old zones ({} with live points)".format(m, zk, sum(c is not None for c in zc)),
                nodes, zone_ok, zc + [None], zk + 1, limits, items, [int(x) if x >= 0 else -1 for x in z["item_zone"]])
        rows.append((m, k, len(limits) + 1, limits))
        print(m, "drawn,", len(limits) + 1, "panel(s)", [round(x) for x in limits], flush=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "export":                   # export DIR [places folder]: the places of the module as it is
        export(sys.argv[2], *(sys.argv[3:4]))
    elif sys.argv[1] == "one":
        export_one(*sys.argv[2:5])
    elif sys.argv[1] == "draw-setting":           # draw-setting DIR NAME: <map>_<NAME>.png, no old zones
        draw(sys.argv[2], "_" + sys.argv[3], old=False)
    else:
        draw(sys.argv[2])
