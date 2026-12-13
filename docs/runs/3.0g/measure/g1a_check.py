"""(3.0g G1a item 6) 3.0d's end against itself before and after the dice belong to the match: the record, frags, hit rates by weapon,
speed and damage a minute of each seat, side by side, from two check folders (checks/run.py, 40 games over the ten maps, both seats the
same save). Read from each folder's chk_<map>.json; pooled over the maps by counts (shots and hits by weapon from shots a minute x the
games' minutes and the hit rate; frags from kills a game; speed the maps' mean of the seat's speed). Damage a minute: his from the check's
own count (dmg_dealt, the "he" seat only); each seat's from its hits (hits a minute by weapon x the weapon's damage a hit, splash not
counted), the same for both seats.

    python docs/runs/3.0g/measure/g1a_check.py <before folder> <after folder> [--md out.md]"""
import json
import os
import sys

MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
W_DMG = dict(rl=100.0, rg=80.0, lg=6.0, mg=5.0, sg=5.0, gl=100.0, pg=20.0, hmg=8.0, g=50.0)   # (a hit's damage: the game's W_DMG, game_base1)


def pooled(folder):
    out = {}
    games = minutes = 0
    for mp in MAPS:
        with open(os.path.join(folder, "chk_{}.json".format(mp)), encoding="utf-8") as fh:
            d = json.load(fh)
        G, mins = d["games"], d["minutes"]
        games += G
        minutes += G * mins
        for who in ("he", "opponent"):
            s = out.setdefault(who, dict(kills=0.0, shots={}, hits={}, speed=[], dmg=0.0))
            r = d[who]
            s["kills"] += r["kills"] * G
            s["speed"].append(r["speed"])
            for w, spm in (r.get("shots_per_min_seat") or {}).items():
                n = spm * G * mins
                s["shots"][w] = s["shots"].get(w, 0.0) + n
                s["hits"][w] = s["hits"].get(w, 0.0) + n * (r.get("hit_rate_seat") or {}).get(w, 0.0)
            if who == "he":
                s["dmg"] += float(r.get("dmg_dealt") or 0.0) * G
        out.setdefault("record", [0, 0, 0])
        out["record"][0] += d["won"]
        out["record"][1] += d["drawn"]
        out["record"][2] += d["lost"]
    res = dict(record="{}-{}-{}".format(*out["record"]), games=games, minutes=minutes)
    for who in ("he", "opponent"):
        s = out[who]
        res[who] = dict(frags_a_game=round(s["kills"] / games, 2),
                        hit_rate={w: round(s["hits"][w] / s["shots"][w], 3) for w in sorted(s["shots"]) if s["shots"][w] >= 20},
                        shots={w: int(round(s["shots"][w])) for w in sorted(s["shots"])},
                        speed=round(sum(s["speed"]) / len(s["speed"]), 1),
                        dmg_a_minute_from_hits=round(sum(s["hits"][w] * W_DMG.get(w, 0) for w in s["hits"]) / minutes, 1),
                        dmg_a_minute_counted=(round(s["dmg"] / minutes, 1) if who == "he" else None))
    return res


def main():
    b, a = pooled(sys.argv[1]), pooled(sys.argv[2])
    L = ["| | before (838aed6) | after (G1a) |", "|---|---|---|",
         "| record (his seat: won-drawn-lost), games | {} ({}) | {} ({}) |".format(b["record"], b["games"], a["record"], a["games"])]
    for who in ("he", "opponent"):
        x, y = b[who], a[who]
        L.append("| {}: frags a game | {} | {} |".format(who, x["frags_a_game"], y["frags_a_game"]))
        L.append("| {}: speed | {} | {} |".format(who, x["speed"], y["speed"]))
        L.append("| {}: damage a minute from hits | {} | {} |".format(who, x["dmg_a_minute_from_hits"], y["dmg_a_minute_from_hits"]))
        if who == "he":
            L.append("| he: damage a minute, the check's count | {} | {} |".format(x["dmg_a_minute_counted"], y["dmg_a_minute_counted"]))
        for w in sorted(set(x["hit_rate"]) | set(y["hit_rate"])):
            L.append("| {}: hit rate {} (shots) | {} ({}) | {} ({}) |".format(who, w, x["hit_rate"].get(w, "-"), x["shots"].get(w, 0),
                                                                            y["hit_rate"].get(w, "-"), y["shots"].get(w, 0)))
    text = "\n".join(L)
    print(text)
    if "--md" in sys.argv:
        with open(sys.argv[sys.argv.index("--md") + 1], "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
