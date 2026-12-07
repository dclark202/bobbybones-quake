"""The two saves through Teacher: their [player] blocks against settings/game.toml's, value by value, with each value's source; their
network-side settings; the config checks; and a save refused when its input names are not its statement's.

    python teacher/proof/blocks.py --end <policy_end_30c.pt> --control <control_22e.pt> --zones <folder> [--out <json>]"""
import argparse
import json
import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(1, os.path.join(REPO, "game"))              # (the statements read the game's declarations: inputs_declared)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from teacher.teacher import Teacher, check_config, _load
    doc = tomllib.load(open(os.path.join(REPO, "settings", "game.toml"), "rb"))["player"]
    out = {}
    blocks = {}
    for nm, p in (("end", a.end), ("control", a.control)):
        t = Teacher(p, 1, a.zones)
        b, src = t.player_block()
        blocks[nm] = b
        diff = {k: (doc[part][k], v) for part in b for k, v in b[part].items() if doc[part][k] != v}
        print("== {}: list {}, {} inputs; player block: {} names, {} differ from the file".format(nm, t.list_name, len(t.mean), sum(len(x) for x in b.values()), len(diff)))
        for k, (f, v) in sorted(diff.items()):
            print("   {:22s} file {!r:10} save {!r:10} ({})".format(k, f, v, src[k]))
        notrec = sorted(k for k, s in src.items() if "not in the save's record" in s or "PLAYED" in s)
        print("   not from the save's record:", ", ".join("{} ({})".format(k, src[k]) for k in notrec))
        ns = t.net_settings()
        print("   network-side:", json.dumps({k: v for k, v in ns.items() if k not in ("legs_unify",)}, default=str))
        out[nm] = dict(block=b, sources=src, differs_from_file={k: list(v) for k, v in diff.items()}, net=ns)
    print("== the control against 3.0c's end, by name:")
    for part in blocks["end"]:
        for k, v in blocks["end"][part].items():
            if blocks["control"][part][k] != v:
                print("   {:22s} end {!r:10} control {!r}".format(k, v, blocks["control"][part][k]))
    ck = _load(a.end)
    ck["input_names"] = list(reversed(ck["input_names"]))
    import teacher.teacher as TT
    TT._load = lambda p: ck                       # (the save read with its names reversed; no file written)
    try:
        Teacher(a.end, 1, a.zones)
        print("REFUSAL TEST FAILED: a save with its names reversed was taken")
    except ValueError as e:
        print("refused as it should: " + str(e)[:160])
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
