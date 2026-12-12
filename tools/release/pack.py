"""The two downloads a public release of one run carries, made from this machine's data folder (the owner's; nothing is changed in it).

    python tools/release/pack.py --run <run> [--out <folder>]          (e.g. --run 3.0d; default out data/release)

The run is its folder docs/runs/<run>/; its own file run.toml names the run's data folder ([run] name: data/runs/<name>/) and the
control its checks play against ([checks] control). Only a run the owner named for a public release is packed (not every run is
released): .claude/skills/release-weights/SKILL.md.

  bobbybones-game-data.zip  data/game/ as the game reads it, without id Software's maps (tools/setup/maps.py copies them from the
                            user's own Quake Live) and without anything built here (the engine library, its objects, a test's
                            folder): repo/ (the files game/DATA_FILES.tsv lists, maps left out), ways_between/, spot_facts/, places/
  bobbybones-<run>.zip      data/runs/<name>/: the run's end, the save the local server plays (policy.pt) and a start a run can
                            continue from as a new run (policy.pt without its run-update count; teacher/train/start30.py:
                            policy.pt, opt.pt, metrics.jsonl, snapshots/ with only the league
                            files the trainer loads: the last 8 snap_*.pt and every anchor_*.pt), and the control its checks play
                            against (data/runs/<name>/<the control's file name>). 3.0d: bobbybones-3.0d.zip, data/runs/duel_gru_3_0d/,
                            control_30c_end.pt

Unpacked at the repository's root, each lands where the code looks. Every member is listed with its sha256 in <zip>.sha256.txt.
"""
import argparse
import hashlib
import os
import re
import sys
import tomllib
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GAME = os.path.join(ROOT, "data", "game")
GAME_PARTS = ("repo", "ways_between", "spot_facts", "places")


def snap_number(name):
    return int((re.findall(r"\d+", name) or ["0"])[0])


HOME = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"']+[\\/]+Documents[\\/]+gh[\\/]+")   # (the owner's folders: rule 29)


def _swap(o):
    """every string in a save's records with the owner's folders written relative (..\\<repository>\\...); tensors untouched"""
    if isinstance(o, str):
        return HOME.sub(lambda m: "..\\", o)
    if isinstance(o, dict):
        return type(o)((_swap(k), _swap(v)) for k, v in o.items()) if type(o) is dict else o.__class__(
            {_swap(k): _swap(v) for k, v in o.items()})
    if isinstance(o, list):
        return [_swap(v) for v in o]
    if isinstance(o, tuple) and not hasattr(o, "_fields"):
        return tuple(_swap(v) for v in o)
    return o


def _same_tensors(a, b, path=""):
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and len(a) == len(b) and all(_same_tensors(v, b[_swap(k)]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same_tensors(x, y) for x, y in zip(a, b))
    return True


def scrubbed(src, tmp, as_start=False):
    """src, or a copy in tmp with the owner's folders taken out of it (proved: every tensor equal, no folder left).
    as_start: the save made a run's start: without its run-update count (teacher/train/settings30.py run_clock: a start's copy holds
    none, so a new run's clock begins at 0; a finished run's end holds its own count and the trainer refuses it as a start)"""
    if src.endswith(".pt"):
        with open(src, "rb") as f:
            if not HOME.search(f.read().decode("latin-1")) and not as_start:
                return src
        import torch
        ck = torch.load(src, weights_only=False, map_location="cpu")
        new = _swap(ck)
        if as_start and isinstance(new, dict):
            new.pop("run_updates", None)
        dst = os.path.join(tmp, hashlib.sha256(src.encode()).hexdigest()[:16] + ".pt")
        torch.save(new, dst)
        back = torch.load(dst, weights_only=False, map_location="cpu")
        ref = {k: v for k, v in ck.items() if k != "run_updates"} if as_start and isinstance(ck, dict) else ck
        assert _same_tensors(ref, back), "{}: a tensor changed in the scrub".format(src)
        with open(dst, "rb") as f:
            assert not HOME.search(f.read().decode("latin-1")), "{}: the owner's folder still in it".format(src)
        return dst
    if src.endswith((".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".toml")):
        with open(src, encoding="utf-8", errors="surrogateescape", newline="") as f:
            t = f.read()
        if not HOME.search(t):
            return src
        dst = os.path.join(tmp, hashlib.sha256(src.encode()).hexdigest()[:16] + os.path.splitext(src)[1])
        with open(dst, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(HOME.sub(lambda m: "..\\\\" if "\\\\" in m.group(0) else "../", t))
        return dst
    with open(src, "rb") as f:
        if HOME.search(f.read().decode("latin-1")):
            raise SystemExit("{}: names the owner's folders and is not a kind this script can rewrite".format(src))
    return src


def write(zip_path, members, start=None):
    """members: [(file on disk, path inside the zip)] -> the zip (stored: the saves do not compress) and its sha256 list.
    start: the member made a run's start (scrubbed's as_start), by its path inside the zip"""
    lines, n_scrub = [], 0
    tmp = zip_path + ".scrub"
    os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(zip_path + ".tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src0, arc in members:
            src = scrubbed(src0, tmp, as_start=arc == start)
            n_scrub += src != src0
            h = hashlib.sha256()
            with open(src, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            kind = zipfile.ZIP_STORED if arc.endswith(".pt") else zipfile.ZIP_DEFLATED
            z.write(src, arc, compress_type=kind)
            lines.append("{}  {}".format(h.hexdigest(), arc))
    os.replace(zip_path + ".tmp", zip_path)
    for fn in os.listdir(tmp):                                # (only this script's own copies, made above)
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    with open(zip_path + ".sha256.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("{}: {} files ({} with the owner's folders taken out, tensors proved equal), {:,} bytes".format(
        zip_path, len(members), n_scrub, os.path.getsize(zip_path)))


def run_files(run):
    """docs/runs/<run>/run.toml -> (the run's data folder's name, the control's file on disk)"""
    path = os.path.join(ROOT, "docs", "runs", run, "run.toml")
    if not os.path.isfile(path):
        sys.exit("no {}".format(path))
    with open(path, "rb") as f:
        t = tomllib.load(f)
    name = t.get("run", {}).get("name")
    control = t.get("checks", {}).get("control")
    if not name or not control:
        sys.exit("{}: needs [run] name and [checks] control".format(path))
    return name, os.path.join(ROOT, *control.split("/"))


def game_members():
    """[(file on disk, path inside bobbybones-game-data.zip)], sorted by the path inside"""
    game = []
    for part in GAME_PARTS:
        base = os.path.join(GAME, part)
        if not os.path.isdir(base):
            sys.exit("no {}".format(base))
        for d, _, files in os.walk(base):
            for fn in sorted(files):
                if fn.lower().endswith(".bsp") or fn.endswith((".pyc", ".tmp")):
                    continue                                  # (id's maps: from the user's own Quake Live)
                src = os.path.join(d, fn)
                game.append((src, "data/game/" + os.path.relpath(src, GAME).replace(os.sep, "/")))
    return sorted(game, key=lambda m: m[1])


def run_members(run):
    """-> (the zip's file name, [(file on disk, path inside it)], the path inside it of the save made a run's start)"""
    name, control = run_files(run)
    rdir = os.path.join(ROOT, "data", "runs", name)
    arc = "data/runs/{}/".format(name)
    members = [(os.path.join(rdir, f), arc + f) for f in ("policy.pt", "opt.pt", "metrics.jsonl")]
    snaps = sorted((f for f in os.listdir(os.path.join(rdir, "snapshots")) if f.startswith("snap_") and f.endswith(".pt")),
                   key=lambda f: (snap_number(f), f))[-8:]
    anchors = sorted(f for f in os.listdir(os.path.join(rdir, "snapshots")) if f.startswith("anchor_") and f.endswith(".pt"))
    members += [(os.path.join(rdir, "snapshots", f), arc + "snapshots/" + f) for f in snaps + anchors]
    members.append((control, arc + os.path.basename(control)))
    for src, _ in members:
        if not os.path.isfile(src):
            sys.exit("no {}".format(src))
    return "bobbybones-{}.zip".format(run), members, arc + "policy.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs/ (e.g. 3.0d)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "release"))
    a = ap.parse_args()
    zip_name, run, start = run_members(a.run)                 # (refuses before anything is written)
    os.makedirs(a.out, exist_ok=True)
    write(os.path.join(a.out, "bobbybones-game-data.zip"), game_members())
    write(os.path.join(a.out, zip_name), run, start=start)


if __name__ == "__main__":
    main()
