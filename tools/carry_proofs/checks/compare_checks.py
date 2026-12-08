"""Compare two checks map by map, number by number: this repository's (checks/run.py's chk_<map>.json) and the first repository's
(tools/duel_eval.py's json: its "maps"[map]). Every key both hold is compared; a key one side lacks is listed.

    python -m tools.carry_proofs.checks.compare_checks <here folder> <ref folder or file pattern with {map}> [--maps a,b]
"""
import argparse
import json
import os

MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
NOT_COMPARED = ("delays_ms",)                                 # (this repository's per-map copy of the job's delays: duel_eval's is at the top)


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in NOT_COMPARED:
                continue
            if k not in a or k not in b:
                out["only"].append("{}.{} only {}".format(path, k, "here" if k in a else "in the reference"))
            else:
                walk(a[k], b[k], path + "." + str(k), out)
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "{}[{}]".format(path, i), out)
        return
    out["n"] += 1
    if a != b:
        d = abs(a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        out["diff"].append((path, a, b, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("here")
    ap.add_argument("ref")
    ap.add_argument("--maps", default=",".join(MAPS))
    a = ap.parse_args()
    tot = dict(n=0, diff=[], only=[])
    for mp in a.maps.split(","):
        with open(os.path.join(a.here, "chk_{}.json".format(mp))) as fh:
            h = json.load(fh)
        rp = a.ref.format(map=mp) if "{map}" in a.ref else os.path.join(a.ref, "chk_{}.json".format(mp))
        with open(rp) as fh:
            r = json.load(fh)["maps"][mp]
        out = dict(n=0, diff=[], only=[])
        walk(h, r, mp, out)
        print("{}: {} numbers compared, {} differ, {} keys on one side only".format(mp, out["n"], len(out["diff"]), len(out["only"])))
        for p, x, y, d in out["diff"][:20]:
            print("   ", p, "here", x, "reference", y, "" if d is None else "(by {:.6g})".format(d))
        for p in out["only"][:10]:
            print("   ", p)
        for k in tot:
            tot[k] = tot[k] + out[k]
    print("all maps: {} numbers compared, {} differ".format(tot["n"], len(tot["diff"])))


if __name__ == "__main__":
    main()
