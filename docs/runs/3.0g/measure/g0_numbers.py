"""(3.0g, stage G0 item 4; docs/runs/3.0g/BUILD.md) The numbers stage G3's budget and cap are set from, re-derived from the run folder's own
record (data/runs/duel_gru_3_0f/metrics.jsonl: read only), written to numbers.md beside this file.

    python docs/runs/3.0g/measure/g0_numbers.py [--metrics data/runs/duel_gru_3_0f/metrics.jsonl]

(Named g0_numbers.py, not numbers.py: run from this folder, a numbers.py would stand in for the standard library's module of that name,
which numpy imports.)

The file holds three runs one after the other: records 0 .. 144 are 3.0c's (the first repository's), 145 .. 244 3.0d's 100 updates
(run_update 0 .. 99), 245 .. 282 3.0f's 38 (run_update 0 .. 37). Each slice is checked by its own fields before it is read.

1. The move of the turn and the pitch outputs per update in 3.0d: kl_heads[3] and kl_heads[4] (the per-output KL between the rollout's
   odds and the learnt odds, the trainer's "kl_heads", the outputs in the hands' order: forward/back, strafe, jump/crouch, turn, pitch,
   ...), over 3.0d's 100 updates: the 90th percentile (numpy's default, linear between the two nearest), the median and the largest;
   twice the 90th percentile is the card's budget.
2. The usual pay's push on his memory against the labels' in 3.0f's updates 1 to 8: d30f.memory.{usual,signals,ratio}.{gru,enc,attn}
   (one minibatch an update: the gradient norm on his memory's GRU, encoder and attention from the usual pay's PPO term, and from all
   six of 3.0f's signals together; 3.0f did not record the aim's alone).
3. d30.move_aim_rms at 3.0d's end (record 244, update 100) and 3.0f's end (record 282, update 38): aim (the aim's whole add: the shared
   final layer's and the weapon's own), aim_weapon (the weapon's own layer's add alone; 3.0f only), keys, fire, fire_weapon."""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=os.path.join(ROOT, "data", "runs", "duel_gru_3_0f", "metrics.jsonl"))
    a = ap.parse_args()
    recs = [json.loads(ln) for ln in open(a.metrics, encoding="utf-8")]
    d, f = recs[145:245], recs[245:283]
    assert len(recs) == 283, len(recs)
    assert [r["run_update"] for r in d] == list(range(100)) and [r["update"] for r in d] == list(range(1, 101))
    assert all("d30f" not in r for r in d), "3.0d's records hold no d30f"
    assert [r["run_update"] for r in f] == list(range(38)) and all("d30f" in r for r in f)
    assert all(r.get("run_update") is None for r in recs[:145])
    L = ["# 3.0g: the numbers stage G3's budget and cap are set from", "",
         "Written by `docs/runs/3.0g/measure/g0_numbers.py` (3.0g stage G0, item 4) from `{}` (read only): records 145 to 244 are 3.0d's "
         "100 updates (run_update 0 to 99), 245 to 282 3.0f's 38 (run_update 0 to 37); each slice checked by its own fields.".format(
             os.path.relpath(a.metrics, ROOT)), ""]
    # ---- 1
    L += ["## 1. The turn's and the pitch's move per update in 3.0d (`kl_heads[3]`, `kl_heads[4]`)", "",
          "| Output | 90th percentile | Twice it (the card's budget) | Median | Largest | Updates |", "|---|---|---|---|---|---|"]
    out = {}
    for j, nm in ((3, "turn"), (4, "pitch")):
        x = np.array([r["kl_heads"][j] for r in d], np.float64)
        p90 = float(np.percentile(x, 90))
        out[nm] = p90
        L.append("| {} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {} |".format(nm, p90, 2 * p90, float(np.median(x)), float(x.max()), len(x)))
    xf = {nm: [r["kl_heads"][j] for r in f] for j, nm in ((3, "turn"), (4, "pitch"))}
    L += ["", "Against it, 3.0f's own updates (the same field): turn {}; pitch {}.".format(
        ", ".join("{:.4f}".format(v) for v in xf["turn"]), ", ".join("{:.4f}".format(v) for v in xf["pitch"])),
          "3.0f's updates over twice 3.0d's 90th percentile: turn {} of {}, pitch {} of {}.".format(
              sum(v > 2 * out["turn"] for v in xf["turn"]), len(f), sum(v > 2 * out["pitch"] for v in xf["pitch"]), len(f)), ""]
    # ---- 2
    L += ["## 2. The push on his memory in 3.0f's updates 1 to 8 (`d30f.memory`)", "",
          "One minibatch an update; 'signals' is all six of 3.0f's signals together (the aim's alone was not recorded).", "",
          "| Update | usual gru | usual enc | usual attn | signals gru | signals enc | signals attn | ratio gru | ratio enc | ratio attn |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in f[:8]:
        m = r["d30f"]["memory"]
        L.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} | {} |".format(
            r["update"], m["usual"]["gru"], m["usual"]["enc"], m["usual"]["attn"], m["signals"]["gru"], m["signals"]["enc"],
            m["signals"]["attn"], m["ratio"]["gru"], m["ratio"]["enc"], m["ratio"]["attn"]))
    mu = {k: float(np.mean([r["d30f"]["memory"]["usual"][k] for r in f[:8]])) for k in ("gru", "enc", "attn")}
    ms = {k: float(np.mean([r["d30f"]["memory"]["signals"][k] for r in f[:8]])) for k in ("gru", "enc", "attn")}
    L += ["| mean 1-8 | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
        mu["gru"], mu["enc"], mu["attn"], ms["gru"], ms["enc"], ms["attn"], ms["gru"] / mu["gru"], ms["enc"] / mu["enc"],
        ms["attn"] / mu["attn"]), "",
          "Half the usual pay's push (the card's cap on the aim label's push on his memory), the mean of updates 1 to 8: gru {:.4f}, enc "
          "{:.4f}, attn {:.4f}.".format(mu["gru"] / 2, mu["enc"] / 2, mu["attn"] / 2), ""]
    # ---- 3
    L += ["## 3. The movement-and-aim part's adds (`d30.move_aim_rms`)", "",
          "| | Record | Update | aim | aim_weapon | keys | fire | fire_weapon |", "|---|---|---|---|---|---|---|---|"]
    for lab, i in (("3.0d's start", 145), ("3.0d's end", 244), ("3.0f's start", 245), ("3.0f's end", 282)):
        m = recs[i]["d30"]["move_aim_rms"]
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(lab, i, recs[i]["update"], m.get("aim"), m.get("aim_weapon", "(none)"),
                                                                 m.get("keys"), m.get("fire"), m.get("fire_weapon", "(none)")))
    L += ["", "'aim' is the aim's whole add (teacher/train/ppo_loss30.py: move_aim.aim_add, the shared final layer's add and the weapon's "
          "own layer's); 'aim_weapon' the weapon's own layer's add alone (version 2 and 3 parts only).", ""]
    p = os.path.join(HERE, "numbers.md")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print("wrote", p)


if __name__ == "__main__":
    main()
