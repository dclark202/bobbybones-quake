"""The brain process of the server (WORKLOG W-081): server/seat.py's game and network for one map, under the pinned interpreter
(settings/interpreter.toml; in the image /usr/local/bin/python3.12). He plays with the save's own per-player block, whole. The plugin
(server/plugin/duelbot.py, in minqlx's own Python) starts one per map and speaks to it over its standard input and output:

    python server/brain.py --save <policy.pt> [--run <name>] --map <name> --data <folder> [--record] [--mind]

A message is 4 bytes of length (big-endian) and a pickle of plain Python values. The brain writes ("ready", describe()) once everything of
its load is done (2026-12-19: nothing of it is left to a played frame): its game built, its network's trace made and checked and every
first call of a frame made (server/seat.py ServerGame.warm_up, on a game of its own, thrown away), the map file check (the real game's
maps/<map>.bsp in /ql/baseq3/pak00.pk3 against his game's: describe()'s map_check, which the plugin logs), served_<map>.json written, the
mind view's log opened and the collector's settle (below); then for each ("frame", snapshot) it answers ("cmd", {cmd, ...}) or ("error",
text); ("mind", on) turns the mind view's log
(mind.jsonl in the data folder) on or off; ("close", None) ends it. It ends by itself when its input closes (the plugin, or the server,
is gone). Its own log: brain_<map>.log in the data folder (the plugin opens it as the process's standard error). A frame's answer carries
the items taken that frame (pickups: [seat, item class]), the time of his inputs (observe) and of the network, in ms, and the frame's
wall time (ms) and this thread's CPU time over it (ms_cpu: time.thread_time; their difference is time the brain was off the processor,
not slow code) (timing.txt).

The mind view's log is written as the first repository's servers wrote it (plugins/mindlog.py Writer at c4a9827): a frame only queues its
line; a thread writes it (a stuck disk drops lines, never a frame), and a file over 64 MB is renamed mind.<date-time>.jsonl and kept (the
owner: keep everything), a new mind.jsonl begun with the meta line. The games site's reports read mind*.jsonl.

Every frame (and the mind view's line) runs under torch.inference_mode: torch keeps no record for gradients and no version counts; no
number he computes changes (server/check_inputs.py replays under it too).

Once the game is built, what is alive is moved out of the garbage collector's sight (gc.freeze: as the first repository's servers did with
DUEL_GC_FREEZE=1 since 2026-10-30): a full collection then looks only at what was made since, not at the game's and the network's tens of
thousands of objects, inside a frame the game waits for. It changes no number he computes. Its log line every 2,400 frames gives the
collections since (by generation), the longest and the total.

--record: every frame's snapshot, the actions played, his 907 inputs as the network read them (before the norm) and his output scores, into
record/<start>_<map>_<k>.pkl in the data folder (2,000 frames a file): what server/check_inputs.py replays."""
import argparse
import gc
import json
import os
import pickle
import queue
import struct
import sys
import threading
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def read_msg(f):
    head = f.read(4)
    if len(head) < 4:
        return None
    n = struct.unpack(">I", head)[0]
    body = f.read(n)
    if len(body) < n:
        return None
    return pickle.loads(body)


def write_msg(f, obj):
    """one message (4 bytes of length, the pickle), written whole: a write that takes only part of it is followed by the rest (a raw
    or non-blocking file may write less than it is given; a buffered one writes all of it in one call, as before)"""
    body = pickle.dumps(obj, protocol=4)
    data = memoryview(struct.pack(">I", len(body)) + body)
    while len(data):
        n = f.write(data)
        if n is None:                                        # (a non-blocking file that could take nothing now: the same bytes again)
            time.sleep(0.001)
            continue
        data = data[n:]
    f.flush()


def log(msg):
    sys.stderr.write("{} {}\n".format(time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


MIND_ROTATE = 64 * 1024 * 1024                               # bytes: a full mind log is renamed mind.<date-time>.jsonl and kept


class MindLog:
    """the mind view's log (mind.jsonl in the data folder): write() queues a line (plain values) and returns at once; a thread writes it,
    flushes every fifth line and the meta line, and renames a file over MIND_ROTATE bytes to mind.<date-time>.jsonl (a rename that fails,
    a reader holding the file: written on in the same file, the limit doubled). A write that fails turns it off, said once in the log."""

    def __init__(self, folder, meta, rotate=MIND_ROTATE):
        self.path, self.meta, self.rotate = os.path.join(folder, "mind.jsonl"), meta, int(rotate)
        self.fh, self.dead, self.n = None, False, 0
        self.q = queue.Queue(maxsize=2000)                  # (about 7 minutes of lines: a stuck disk drops lines, never a frame)
        self.th = threading.Thread(target=self._run, name="mind-log", daemon=True)
        self.th.start()
        self.write(meta)

    def write(self, rec):
        if self.dead:
            return False
        try:
            self.q.put_nowait(rec)
            return True
        except queue.Full:
            return False

    def close(self):
        """the queued lines are written, then the file closed, by the thread (nothing waited for here)"""
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass

    def _run(self):
        while True:
            rec = self.q.get()
            if rec is None:
                if self.fh is not None:
                    self.fh.close()
                    self.fh = None
                return
            self._write(rec)

    def _write(self, rec):
        if self.dead:
            return
        try:
            if self.fh is None:
                new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
                self.fh = open(self.path, "a", encoding="utf-8")
                if new and rec is not self.meta:             # (a file begun after a rotation opens with the meta line)
                    self.fh.write(json.dumps(self.meta) + "\n")
            self.fh.write(json.dumps(rec) + "\n")
            self.n += 1
            if rec.get("k") == "meta" or self.n % 5 == 0:
                self.fh.flush()
            if self.fh.tell() > self.rotate:
                self.fh.close()
                self.fh = None
                base, ext = os.path.splitext(self.path)
                to, i = "{}.{}{}".format(base, time.strftime("%Y%m%d-%H%M%S"), ext), 1
                while os.path.exists(to):
                    to, i = "{}.{}-{}{}".format(base, time.strftime("%Y%m%d-%H%M%S"), i, ext), i + 1
                try:
                    os.replace(self.path, to)
                    log("mind view: {} kept as {}".format(os.path.basename(self.path), os.path.basename(to)))
                except OSError as e:
                    self.rotate *= 2
                    log("mind view: could not rename {} ({!r}); writing on in it".format(self.path, e))
        except Exception as e:                               # noqa: BLE001 - never in the way of play
            self.dead = True
            log("mind view: writing {} failed ({!r}); the mind log is off".format(self.path, e))


def plain(o):
    """numpy values as plain Python ones (the plugin's Python has another numpy: nothing of numpy crosses the pipe)"""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, str):                                   # (a str of another type, torch's version: a plain one)
        return str.__str__(o)
    return o


GAME_PAK = "/ql/baseq3/pak00.pk3"                           # (the real game's maps, in the image)


def map_check(pak, mapname, his):
    """(the map file check, in the brain's load: nothing of it in a played frame) the real game's map file (maps/<map>.bsp in its pak)
    against the one his game is built from (his: its sha256) -> dict(game, his, same) or dict(error)"""
    import hashlib
    import zipfile
    try:
        h = hashlib.sha256(zipfile.ZipFile(pak).read("maps/{}.bsp".format(mapname))).hexdigest()
        return dict(game=h, his=his, same=h == his)
    except Exception as e:                                   # noqa: BLE001 - said in the plugin's log
        return dict(error=repr(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    ap.add_argument("--run", default=None, help="the run's name (its folder's)")
    ap.add_argument("--map", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--mind", action="store_true")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    ap.add_argument("--pak", default=GAME_PAK, help="the real game's pak holding maps/<map>.bsp (the map file check)")
    a = ap.parse_args()
    fin, fout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                  # (nothing but messages on the pipe)
    import torch
    torch.set_num_threads(1)
    from server.seat import ServerGame
    t0 = time.time()
    try:
        g = ServerGame(a.save, a.map, seed=a.seed, run=a.run)
        desc = plain(g.describe())
    except Exception:                                        # noqa: BLE001
        log("could not build the game: " + traceback.format_exc())
        write_msg(fout, ("failed", traceback.format_exc()[-2000:]))
        return
    desc["build_s"] = round(time.time() - t0, 2)
    desc["seed"] = a.seed
    desc["warm"] = plain(g.warm)                             # (the warm-up: its frames, the trace's state and checked calls, its ms)
    desc["map_check"] = map_check(a.pak, a.map, desc.get("bsp_sha256"))
    try:                                                     # (what this brain plays under, for server/check_settings.py)
        with open(os.path.join(a.data, "served_{}.json".format(a.map)), "w") as f:
            json.dump(plain(dict(g.served(), t=round(time.time(), 2), desc=desc)), f, indent=1)
    except Exception:                                        # noqa: BLE001 - never in the way of play
        log("served settings not written: " + traceback.format_exc())
    mind = MindLog(a.data, plain(g.mind_meta())) if a.mind else None
    rec_dir = os.path.join(a.data, "record")
    rec, rec_k, rec_tag = [], 0, "{}_{}".format(time.strftime("%Y%m%d-%H%M%S"), a.map)
    if a.record:
        os.makedirs(rec_dir, exist_ok=True)

    def flush_rec():
        nonlocal rec, rec_k
        if rec:
            with open(os.path.join(rec_dir, "{}_{:03d}.pkl".format(rec_tag, rec_k)), "wb") as f:
                pickle.dump(dict(rec=rec, desc=desc, save=g.save, map=a.map, seed=a.seed), f, protocol=4)
            rec_k += 1
            rec = []
    gcs = [0.0, [0, 0, 0], 0.0, 0.0]                         # (a collection's start, collections by generation, the longest and the total ms)

    def gc_cb(phase, info):
        if phase == "start":
            gcs[0] = time.perf_counter()
        else:
            ms = (time.perf_counter() - gcs[0]) * 1000.0
            gcs[1][info["generation"]] += 1
            gcs[2], gcs[3] = max(gcs[2], ms), gcs[3] + ms
    t_ = time.perf_counter()
    gc.collect()
    gc.freeze()
    log("gc: {} objects frozen after the build ({:.0f} ms)".format(gc.get_freeze_count(), (time.perf_counter() - t_) * 1000.0))
    gc.callbacks.append(gc_cb)                               # (after the load's own collection: the log's gc figures are the played frames')
    desc["ready_s"] = round(time.time() - t0, 2)
    log("ready: {}".format(json.dumps(desc)))
    write_msg(fout, ("ready", desc))                         # (last: everything of the load done before, nothing of it in a played frame)
    times, nf, errs = [], 0, 0
    every = int(g.side.BEL_L["every"])
    while True:
        msg = read_msg(fin)
        if msg is None or msg[0] == "close":
            break
        kind, body = msg
        if kind == "mind":
            if body and mind is None:
                mind = MindLog(a.data, plain(g.mind_meta()))
            elif not body and mind is not None:
                mind.close()
                mind = None
            write_msg(fout, ("ok", mind is not None))
            continue
        if kind != "frame":
            write_msg(fout, ("error", "unknown message {}".format(kind)))
            continue
        ts, tc = time.perf_counter(), time.thread_time()
        try:
            with torch.inference_mode():                     # (no number changes: torch keeps no record for gradients)
                out = g.frame(body)
        except Exception:                                    # noqa: BLE001 - the frame is lost, the game goes on
            errs += 1
            tb = traceback.format_exc()
            if errs <= 20 or errs % 400 == 0:
                log("frame error {}: {}".format(errs, tb))
            write_msg(fout, ("error", tb[-1500:]))
            continue
        dt, dc = time.perf_counter() - ts, time.thread_time() - tc
        reply = dict(cmd=list(out["cmd"]), visible=out["visible"], intent=out["intent"], events=plain(out["events"]), ms=round(1000 * dt, 2),
                     ms_cpu=round(1000 * dc, 2),
                     pickups=plain(out["pickups"]), ms_inputs=round(float(out["ms_inputs"]), 3), ms_network=round(float(out["ms_network"]), 3))
        write_msg(fout, ("cmd", reply))
        nf += 1
        times.append(dt)
        if a.record:
            obs = g.side.statement.flatten(out["groups"])[0].astype(np.float32)
            rec.append(dict(snap=body, a=np.asarray(out["a"], np.int64), obs=obs,
                            logits=None if out["logits"] is None else np.asarray(out["logits"], np.float32)))
            if len(rec) >= 2000:
                flush_rec()
        if mind is not None and g.side.gv % every == 0:
            try:
                with torch.inference_mode():
                    line = g.mind_line(body["t"], out)
                mind.write(plain(line))
            except Exception as e:                           # noqa: BLE001 - never in the way of play
                log("mind view: {!r}; off".format(e))
                mind.close()
                mind = None
        if len(times) >= 2400:
            t_ = np.array(times) * 1000.0
            log("frames {}: the brain's time a frame median {:.2f} ms, p99 {:.2f}, max {:.2f}; errors {} | gc {}/{}/{} max {:.1f} total {:.0f} ms frozen".format(
                nf, float(np.median(t_)), float(np.percentile(t_, 99)), float(t_.max()), errs, *gcs[1], gcs[2], gcs[3]))
            times = []
            gcs[1], gcs[2], gcs[3] = [0, 0, 0], 0.0, 0.0
    if a.record:
        flush_rec()
    if mind is not None:
        mind.close()
    log("closed after {} frames, {} errors".format(nf, errs))


if __name__ == "__main__":
    main()
