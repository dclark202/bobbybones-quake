"""2.3c: why did the timed check lose 0-200? A short check (watch.py's games(), the check's settings as check_time.py, 10 games a map on four
maps) of one variant against 2.2e's end. The variants:
  smoked0   the CPU smoke's save (2 updates on 2 simulators x 8 matches, 4 minibatches) played at NEAR_ROWS 0 (NET_NEAR_ROWS=0)
  smoked1   the same at its own NEAR_ROWS (1)
  zero1     2.2e's end with the scorer at zero (as the run starts) at NEAR_ROWS 1: the rows open, nothing learnt
  zero0     the same at NEAR_ROWS 0 (= 2.2e's end, the baseline under the check's settings)
  full1     the full-size trial's save (2 updates on the GPU at NEAR_ROWS 1) at NEAR_ROWS 1
  full0     the same at NEAR_ROWS 0
  ten1      the full-size trial resumed to 10 updates (NEAR_ROWS 1 throughout) at NEAR_ROWS 1
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3c/diag_rows.py <variant>"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import check_time as CT  # noqa: E402

SR = os.path.join(ROOT, "data", "sim_runs")
END = os.path.join(SR, "duel_gru_2_2e", "keep", "policy_end_22e.pt")


def zero_file(D):
    import torch
    import near23
    os.makedirs(D, exist_ok=True)
    f_ = os.path.join(D, "end22e_zero_scorer.pt")
    if not os.path.exists(f_):
        ck = torch.load(END, map_location="cpu", weights_only=False)
        L = near23.layout(24, int(ck["head2"]["size"]))
        mod = near23.make_module(L)
        for k_, v_ in mod.state_dict().items():
            ck["model"]["near." + k_] = v_.clone()
        ck["near23"] = L
        lv = dict(ck.get("live") or {})
        tr = dict(lv.get("trainer") or {}, NEAR_ROWS=1.0)
        lv["trainer"] = tr
        ck["live"] = lv
        torch.save(ck, f_)
    return f_


def main():
    var = sys.argv[1]
    run = "scratch_23c_diag_" + var
    D = os.path.join(SR, run)
    os.makedirs(os.path.join(D, "watch"), exist_ok=True)
    save = {"smoked": os.path.join(SR, "scratch_23c_smoked", "policy.pt"), "full": os.path.join(SR, "scratch_23c_diag_full", "policy_full2.pt"), "ten": os.path.join(SR, "scratch_23c_diag_full", "policy_full10.pt"),
            "zero": None}[var[:-1]]
    if var.startswith("zero"):
        save = zero_file(os.path.join(SR, "scratch_23c_diag_zero"))
    if var.endswith("0"):
        os.environ["NET_NEAR_ROWS"] = "0"
    import shutil
    shutil.copy2(os.path.join(SR, "duel_gru_2_2e", "live.json"), os.path.join(D, "live.json"))
    pn = CT.panel()
    os.environ.update(PANEL_SETS=pn, CHECK_DELAYS="100,175", CHECK_ALARMS="1", CTRL_PREV=END, CTRL_PREV_LABEL="the control (2.2e's end)", PANEL_RUN=run,
                      PANEL_CTRL=END, CHECK_RULE="0", CHECK_GAMES="10", CHECK_BATCH="4", PANEL_PAR="2", PANEL_PAR_BUSY="1", QLBOT_ROOT=ROOT)
    sys.argv = ["watch.py", run]
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import watch as W
    W.MAPS = ["bloodrun", "hektik", "campgrounds", "toxicity"]
    t0 = time.time()
    W.games(save, 0, END, "the control (2.2e's end)", W.live_ps())
    rows = [json.loads(x) for x in open(os.path.join(D, "watch", "checks_prev.jsonl")) if x.strip()]
    r = rows[-1]
    out = dict(variant=var, save=save, minutes=round((time.time() - t0) / 60.0, 1), record="{}-{}".format(r["won"], r["lost"]), mean=r.get("mean"),
               maps={m: dict(won=v.get("won"), lost=v.get("lost"), share=v.get("share"), stuck=v.get("stuck"), easy=(v.get("easy") or {}).get("taken_05"))
                     for m, v in r["maps"].items()})
    json.dump(out, open(os.path.join(D, "diag.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
