"""(2.3b, RACE_B; docs/runs/2.3/2.3b/CARD.md change 3) THE REFERENCE TIMES of the races' courses, made from the training races' own log.

The simulators write every finished course's row (RACE_LOG: <dir>/train_<map>_<pid>.jsonl, every 60 s or 500 rows; sim/duel_env.py). At
each rollout's start the trainer calls RefBook.refresh(update): the lines added to those files since the last call are read (each file
from where it was left; a restart reads them all again, so a restarted run has its references back), and for every course (map, course
number) his own finished runs ("mine": his seat, not the league's; "won" or "lost": he reached the destination) are kept in the order read,
the last WINDOW (32) of them. A course with at least MIN_N (8) runs in its window gets R = their median; the file RACE_REF is written
(atomically) with {"version": the update, "window", "min", "maps": {map: {course: R}}} and only those courses: a course without one runs
on the walker's time (the simulator's rule). Every simulator process reads the file again when its version changes.

RefBook.last: what the rows read in this refresh say (the per-update readout of the card's "Checks and readouts", from the log): by map and
by course kind his time over the walker's (finished, his own), courses lost by death, lava or time, the long open courses' top speed, the
named jumps made, the rocket courses made with a rocket fired and the health spent (the simulators' own counter, "by_rocket" in the record's "courses", counts his own rocket's splash); and the reference's state (courses with one, their
median over the walker's)."""
import collections
import json
import os

import numpy as np

KINDS = ("item", "floor", "rocket", "long", "named")


class RefBook:
    def __init__(self, log_dir, out_path, window=32, min_n=8):
        self.dir, self.out, self.window, self.min_n = log_dir, out_path, int(window), int(min_n)
        self.pos = {}                                         # file -> byte offset read to
        self.runs = collections.defaultdict(lambda: collections.deque(maxlen=self.window))   # (map, course) -> his finished times
        self.wb = {}                                          # (map, course) -> the course's walking time (Wb)
        self.kind = {}
        self.last = None
        self.version = -1

    def _rows(self):
        """the new complete lines of every train_*.jsonl (a line not yet ended is left for the next call)"""
        out = []
        try:
            names = sorted(f_ for f_ in os.listdir(self.dir) if f_.startswith("train_") and f_.endswith(".jsonl"))
        except OSError:
            return out
        for f_ in names:
            p_ = os.path.join(self.dir, f_)
            try:
                with open(p_, "rb") as fh_:
                    fh_.seek(self.pos.get(p_, 0))
                    data_ = fh_.read()
            except OSError:
                continue
            end_ = data_.rfind(b"\n")
            if end_ < 0:
                continue
            self.pos[p_] = self.pos.get(p_, 0) + end_ + 1
            for ln_ in data_[:end_].split(b"\n"):
                if not ln_.strip():
                    continue
                try:
                    r_ = json.loads(ln_)
                except ValueError:
                    continue
                if "leg" in r_ and "how" in r_:
                    out.append(r_)
        return out

    def refresh(self, version):
        """read the new rows, update the windows, write the file; -> the readout of these rows"""
        rows = self._rows()
        by_map, by_kind = {}, {}
        named, rocket = collections.Counter(), collections.Counter()
        lost = collections.Counter()
        vmax_long = []
        n_mine = 0
        for r_ in rows:
            mp_, l_ = str(r_.get("map")), int(r_["leg"])
            k_ = int(r_.get("kind", 0))
            wb_ = r_.get("Wb")
            if wb_ is not None:
                self.wb[(mp_, l_)] = float(wb_)
            self.kind[(mp_, l_)] = k_
            mine_ = bool(r_.get("mine", True))
            if not mine_:
                continue
            n_mine += 1
            how_ = r_["how"]
            kn_ = KINDS[k_] if 0 <= k_ < len(KINDS) else str(k_)
            fin_ = how_ in ("won", "lost")
            if fin_:
                self.runs[(mp_, l_)].append(float(r_["t"]))
                if wb_ is not None:
                    for d_, key_ in ((by_map, mp_), (by_kind, kn_)):
                        a_ = d_.setdefault(key_, [0, 0.0, 0.0])
                        a_[0] += 1
                        a_[1] += float(r_["t"])
                        a_[2] += float(wb_)
            else:
                lost[(kn_, how_)] += 1
            if k_ == 3 and fin_:
                vmax_long.append(float(r_.get("vmax", 0.0)))
            if k_ == 4:
                named[(mp_, "made" if fin_ else "not")] += 1
            if k_ == 2:
                rocket["begun"] += 1
                if fin_:
                    rocket["made"] += 1
                    if int(r_.get("rockets", 0)) > 0:
                        rocket["made_with_rocket"] += 1
                        rocket["spent_with_rocket"] += float(r_.get("spent", 0.0))
        maps_ = {}
        ratios_ = []
        for (mp_, l_), dq_ in self.runs.items():
            if len(dq_) >= self.min_n:
                R_ = float(np.median(np.asarray(dq_, np.float64)))
                maps_.setdefault(mp_, {})[str(l_)] = round(R_, 4)
                if (mp_, l_) in self.wb and self.wb[(mp_, l_)] > 0:
                    ratios_.append(R_ / self.wb[(mp_, l_)])
        self.version = int(version)
        doc_ = dict(version=self.version, window=self.window, min=self.min_n, maps=maps_)
        try:
            tmp_ = self.out + ".tmp"
            with open(tmp_, "w", encoding="utf-8") as fh_:
                json.dump(doc_, fh_)
            os.replace(tmp_, self.out)
        except OSError:
            pass
        ov_ = lambda a_: round(a_[1] / a_[2], 4) if a_[2] > 0 else None   # noqa: E731
        self.last = dict(
            version=self.version, rows=len(rows), rows_mine=n_mine,
            over_walker_by_map={k_: dict(n=a_[0], ratio=ov_(a_)) for k_, a_ in sorted(by_map.items())},
            over_walker_by_kind={k_: dict(n=a_[0], ratio=ov_(a_)) for k_, a_ in sorted(by_kind.items())},
            lost={"{}:{}".format(k_, h_): n_ for (k_, h_), n_ in sorted(lost.items())},
            long_top_speed=(dict(n=len(vmax_long), mean=round(float(np.mean(vmax_long)), 1), p90=round(float(np.percentile(vmax_long, 90)), 1))
                            if vmax_long else None),
            named={"{}:{}".format(m_, h_): n_ for (m_, h_), n_ in sorted(named.items())},
            rocket=dict(begun=rocket["begun"], made=rocket["made"], made_with_a_rocket_fired=rocket["made_with_rocket"],
                        spent_per_finish_with_a_rocket_fired=(round(rocket["spent_with_rocket"] / rocket["made_with_rocket"], 1) if rocket["made_with_rocket"] else None)),
            reference=dict(courses=sum(len(v_) for v_ in maps_.values()), courses_seen=len(self.runs),
                           median_over_walker=(round(float(np.median(ratios_)), 4) if ratios_ else None)))
        return self.last
