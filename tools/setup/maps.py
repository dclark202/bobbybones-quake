"""The ten duel maps for the simulator, copied out of your own Quake Live install, then every game data file checked.

    python tools/setup/maps.py [--ql "<Quake Live folder>"]

The maps are id Software's and are not in this repository or its downloads: they come from Quake Live's baseq3/pak00.pk3 (a zip).
Without --ql the Quake Live folder is looked for in every Steam library on this machine. Each map is written to
data/game/repo/data/maps/<map>.bsp (where the game reads it, settings.repo) and must match game/DATA_FILES.tsv's sha256: a different
map would be a different game. Then every file the manifest lists is checked under data/game/repo (the rest comes from the
data/game download, see docs/guide/). Exit 0 only when all are there and equal. Reads only, except the maps it writes.
"""
import argparse
import csv
import glob
import hashlib
import os
import re
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import settings  # noqa: E402  (where the data folder is: data/game, or QLBOT2_DATA)

MANIFEST = os.path.join(ROOT, "game", "DATA_FILES.tsv")


def steam_libraries():
    """every Steam library folder on this machine (Steam's own libraryfolders.vdf), the default install first"""
    roots = [os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Steam"),
             os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Steam"),
             os.path.expanduser("~/.steam/steam"), os.path.expanduser("~/.local/share/Steam")]
    libs = []
    for r in roots:
        vdf = os.path.join(r, "steamapps", "libraryfolders.vdf")
        if os.path.isfile(vdf):
            libs.append(r)
            with open(vdf, encoding="utf-8", errors="replace") as f:
                libs += [p.replace("\\\\", "\\") for p in re.findall(r'"path"\s+"([^"]+)"', f.read())]
    return list(dict.fromkeys(libs))


def find_pak(ql):
    cands = [ql] if ql else [os.path.join(lib, "steamapps", "common", "Quake Live") for lib in steam_libraries()]
    for c in cands:
        p = os.path.join(c, "baseq3", "pak00.pk3")
        if os.path.isfile(p):
            return p
    raise SystemExit("Quake Live's baseq3/pak00.pk3 not found (looked in: {}). Install Quake Live from Steam, or pass --ql "
                     "\"<its folder>\"".format("; ".join(cands) or "no Steam library found"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ql", help="the Quake Live folder (the one holding baseq3/)")
    a = ap.parse_args()
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    maps = {r["path"]: r["sha256"] for r in rows if r["path"].endswith(".bsp")}
    pak = find_pak(a.ql)
    print("Quake Live's maps: {}".format(pak))
    with zipfile.ZipFile(pak) as z:
        inside = {n.split("/")[-1].lower(): n for n in z.namelist() if n.lower().endswith(".bsp")}
        for rel, want in sorted(maps.items()):
            name = rel.split("/")[-1]
            if name.lower() not in inside:
                raise SystemExit("{} is not in {}".format(name, pak))
            body = z.read(inside[name.lower()])
            if hashlib.sha256(body).hexdigest() != want:
                raise SystemExit("{} in {} differs from the map the game was trained on (sha256 {}): not copied".format(
                    name, pak, want[:16]))
            dst = settings.repo(rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + ".tmp", "wb") as f:
                f.write(body)
            os.replace(dst + ".tmp", dst)
            print("  {} ({:,} bytes): copied, equal to the training map".format(name, len(body)))
    bad = []
    for r in rows:
        p = settings.repo(r["path"])
        if not os.path.isfile(p):
            bad.append("missing " + r["path"])
        elif os.path.getsize(p) != int(r["bytes"]) or sha256(p) != r["sha256"]:
            bad.append("different " + r["path"])
    extra = [d for d in ("ways_between",) if not glob.glob(os.path.join(settings.DATA, d, "*"))]
    print("game data files (game/DATA_FILES.tsv): {} of {} present and equal".format(len(rows) - len(bad), len(rows)))
    for b in bad[:20]:
        print("  " + b)
    if extra:
        print("  no {} under {} (the data/game download holds it)".format(", ".join(extra), settings.DATA))
    if not os.path.isfile(settings.QSIM_DLL):
        print("  no engine library {} yet: build it with game\\engine\\build.bat".format(settings.QSIM_DLL))
    if bad or extra:
        raise SystemExit("not ready: unpack the data/game download at the repository's root (docs/guide/TRAIN.md), then run this again")
    print("ready: the maps and the game's data files are in place")


if __name__ == "__main__":
    main()
