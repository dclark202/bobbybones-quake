"""Stage 1: copy the data files the reference game opened (the recordings' file-open logs) into the game's data folder, at the
relative paths the first repository kept them at, and write a manifest (path, size, sha256) of what was copied.

    python -m tests.replay.copy_data --ref <the archived tree> --opens <folder of *_opens.json> --to <data/game> --manifest <file>"""
import argparse
import glob
import hashlib
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--opens", required=True)
    ap.add_argument("--to", required=True)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    ref = os.path.normcase(os.path.abspath(a.ref))
    want = set()
    for f in glob.glob(os.path.join(a.opens, "*_opens.json")):
        for p, modes in json.load(open(f)).items():
            p = os.path.normcase(os.path.abspath(p))
            if not p.startswith(ref + os.sep):
                continue
            rel = os.path.relpath(p, ref)
            if rel.endswith(".py") or any(m_ != "r" and m_ != "rb" for m_ in modes) or not os.path.exists(p):
                continue                                     # (code; a file written; a cache looked for and not there: built then)
            want.add(rel)
    real = {}                                                # (the logs hold paths in lower case: the files' own names)
    for d, _, fs in os.walk(a.ref):
        for f in fs:
            r_ = os.path.relpath(os.path.join(d, f), a.ref)
            real[os.path.normcase(r_)] = r_
    want = {real[os.path.normcase(r_)] for r_ in want}
    rows = []
    for rel in sorted(want):
        src = os.path.join(a.ref, rel)
        dst = os.path.join(a.to, "repo", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        rows.append((rel.replace(os.sep, "/"), os.path.getsize(dst), h))
    with open(a.manifest, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("path\tbytes\tsha256\n")
        for r in rows:
            fh.write("{}\t{}\t{}\n".format(*r))
    print("{} files, {:.1f} MB".format(len(rows), sum(r[1] for r in rows) / 1e6))


if __name__ == "__main__":
    main()
