---
name: release-weights
description: Publish one named run's trained network (and the game data) as a GitHub release of the public repository, the way 3.0d was released. Use only when the owner names a version and says to release its weights; not every version is released, and a question about releasing is not a go.
---

# A weights release

A fixed checklist around `tools/release/pack.py`, as 3.0d's release was made (`WORKLOG.csv` W-112, W-113b). It decides nothing;
it acts only on the owner's word for the one version he names. The public repository is the one
`README.md` links (`origin`); every push there is public.

**It never** releases a version he did not name; pushes, tags or uploads without his word for that step; packs anything of
`private/`, `data/owner.env`, a server's address, key or id; packs id Software's maps (`.bsp`: `pack.py` leaves them out, the user
copies them by `tools/setup/maps.py`) or data the licence (`WEIGHTS_LICENSE.md`: networks and game data, CC BY 4.0) does not cover;
deletes or replaces an earlier release or its assets.

## Steps

1. **His word**, quoted, for version `<run>` (the folder `docs/runs/<run>/`). Its `run.toml` must name `[run] name` (the data
   folder `data/runs/<name>/`) and `[checks] control`; the save is that folder's `policy.pt` (the run's end). A run going
   (`STATE.md` "Running"): packing reads hundreds of MB; ask before step 2. Write the `WORKLOG.csv` row now (kind `build`, with `tools/sync/worklog.py` (skill `sync`)).
2. **Pack**: `python tools/release/pack.py --run <run>` (into `data/release/`, outside git): `bobbybones-game-data.zip` (`data/game/`
   without maps or built files) and `bobbybones-<run>.zip` (`policy.pt` as a run's start, `opt.pt`, `metrics.jsonl`, the last 8
   `snap_*.pt` and every `anchor_*.pt`, the control), each with `<zip>.sha256.txt`. Unchanged for 3.0d (`tests/release/test_pack.py`).
3. **Privacy before anything leaves**. What exists: `pack.py` rewrites the owner's user folders in every save and text
   member (tensors proved equal) and refuses a member of another kind that names them. What does not exist: no check for a server's
   address, a key or a Steam id in the members. Do it by hand: list the members (`<zip>.sha256.txt`) and confirm none is from
   `private/`, `owner.env` or `server.env`; search the text members (json, jsonl, csv, tsv, txt, md, toml) for the values in
   `private/server.env` and `data/owner.env` and for 17-digit ids starting `7656119`, without printing the values. Anything found:
   stop and tell the owner.
4. **Docs** in one commit: `docs/guide/SERVE.md` and `docs/guide/TRAIN.md` where they name the release to download;
   `README.md` only if a line names the release (none does today); `WEIGHTS_LICENSE.md` names the zip only as an example. A
   `docs/guide/continue_<run>.toml` as `continue_3_0d.toml` is, if TRAIN.md is to continue the new run (step 5's training uses it).
5. **Fresh-clone test** of that commit (`git clone` of this folder) in a scratch folder, by `README.md` and `docs/guide/` only (W-112): clone, unpack both zips at the root,
   `tools/setup/maps.py`, `game/engine/build.sh` (Windows: `build.bat`), `python -m tests.server.test_seat`, `bash server/start.sh` against the game's
   bot (a container with `RM=1` is the clone's own), and training continued 2 updates from the released save. Heavy: only with the
   owner's word for the machine. Report each step's numbers.
6. **Publish, on his word for the push**: the commit pushed to `origin` `main`; tag `<run>` at that commit, pushed; the release
   `gh release create <run> --title <run> --latest` with the four assets (both zips and both `.sha256.txt`), its notes from the
   run's card. Confirm each asset's size on the release equals the local file's.
7. **Record**: the `WORKLOG.csv` row's result (assets, sizes, tag, commit, the fresh-clone numbers), `STATE.md` "Hosting" row (the
   release and its assets), commit; push only on his word.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: tools/release/pack.py, tools/setup/maps.py, docs/guide/SERVE.md, docs/guide/TRAIN.md, WEIGHTS_LICENSE.md
Checked: 2026-12-20 20:24
