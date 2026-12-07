"""Proof 5a's numbers: every ref_replay.py report of a folder pooled, by save and in all: frames, seat-frames, and per output the largest
absolute difference (for the hash rows: the frames whose hash differs).

    python teacher/proof/summarize_5a.py <folder>"""
import glob
import json
import os
import sys


def main():
    reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.json")))]
    pool = {}
    for r in reps:
        for s in r["sides"]:
            for key in (s["save"], "all"):
                P = pool.setdefault(key, dict(frames=0, seat_frames=0, largest={}, records=0))
                P["frames"] += s["counts"]["frames"]
                P["seat_frames"] += s["counts"]["seat_frames"]
                P["records"] += 1
                for k, v in s["largest"].items():
                    P["largest"][k] = max(P["largest"].get(k, 0.0), v)
    print("{} reports: {}".format(len(reps), ", ".join("{} ({})".format(r["record"], "all zero" if r["all_zero"] else "DIFFERENCES")
                                                     for r in reps)))
    print("inputs differing from the recording's (beside mode): " + ", ".join("{} {}".format(r["record"], r["meta"].get("obs_differ_frames"))
                                                                          for r in reps if r["meta"].get("recording")))
    for key, P in pool.items():
        print("== {}: {} side-records, {} frames, {} seat-frames".format(key, P["records"], P["frames"], P["seat_frames"]))
        for k, v in P["largest"].items():
            print("    {:58s} {}".format(k, v))


if __name__ == "__main__":
    main()
