"""(ex_3.0_2; CLAUDE.md rules 6, 8 and 10) ex_3.0_2's run file, its trainer settings and its start folder say what the card says, and the
trainer refuses a start save whose own pay values are not the run's. Feeds the decision: may ex_3.0_2 start from its start folder with its
run file?

    python -m tests.ex302.test_runfile_ex302

1. settings/train30.toml declares dmg_w (every weapon 1) and unowned_in_pay ("") at the values before ex_3.0_2, f30_click_pull 0.01.
2. docs/runs/ex_3.0_2/run.toml: 300 updates (100, and 100 twice more at its resumes: W-223, W-224) from data/runs/start_ex302_from_30d; league_share 1, anchor_p 1, steps 480; dmg_w "rl 1.25,
   rg 1.75, lg 0, ...", unowned_in_pay "lg", f30_click_pull 0.001; no no_lg (default false); checks against the start folder's
   control_30d_end.pt with the baseline and early checks at 5 and 10 (10 games a map).
3. The start folder's league: one file, anchor_30d_end.pt, the control's bytes; no snapshot.
4. The start save's own player block: DMG_W and UNOWNED_IN_PAY the run's, NO_LG false; the trainer's check (setup_league30.his_seats_no_lg)
   passes with the run's values, hands every worker exactly those values for every seat, and refuses (NOT STARTED) a run whose dmg_w,
   unowned_in_pay or no_lg differ from the save's; the block the trainer writes into his saves (learner_block) carries the run's values."""
import argparse
import filecmp
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_ex302_from_30d")
EX302_DMG_W = "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"


class Pipe:
    def __init__(self):
        self.sent = []

    def send(self, m):
        self.sent.append(m)

    def recv(self):
        return True


def main():
    argparse.ArgumentParser().parse_args()
    main_root = C.setup()
    import numpy as np
    import tomllib
    from types import SimpleNamespace
    import weapon_tables as WT
    with open(os.path.join(ROOT, "settings", "train30.toml"), "rb") as fh:
        tr = tomllib.load(fh)
    flat = {}
    for v in tr.values():
        if isinstance(v, dict):
            flat.update(v)
    flat.update({k: v for k, v in tr.items() if not isinstance(v, dict)})
    C.check(WT.same_value("DMG_W", flat.get("dmg_w"), "rl 1, rg 1, lg 1, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1") and flat.get("unowned_in_pay") == ""
            and flat.get("f30_click_pull") == 0.01,
            "1. settings/train30.toml: dmg_w {!r}, unowned_in_pay {!r}, f30_click_pull {}".format(flat.get("dmg_w"), flat.get("unowned_in_pay"),
                                                                                          flat.get("f30_click_pull")))
    with open(os.path.join(ROOT, "docs", "runs", "ex_3.0_2", "run.toml"), "rb") as fh:
        rr = tomllib.load(fh)
    s_ = rr["settings"]
    ck = rr["checks"]
    C.check(s_.get("league_share") == 1.0 and s_.get("anchor_p") == 1.0 and s_.get("steps") == 480 and "no_lg" not in s_
            and WT.same_value("DMG_W", s_.get("dmg_w"), EX302_DMG_W) and s_.get("unowned_in_pay") == "lg" and s_.get("f30_click_pull") == 0.001
            and rr["run"]["updates"] == 300 and rr["run"]["start"] == START.replace(os.sep, "/"),
            "2. docs/runs/ex_3.0_2/run.toml: league_share {}, anchor_p {}, steps {}, dmg_w {!r}, unowned_in_pay {!r}, f30_click_pull {}, no_lg "
            "not named: {}, updates {}, start {}".format(s_.get("league_share"), s_.get("anchor_p"), s_.get("steps"), s_.get("dmg_w"),
                                                         s_.get("unowned_in_pay"), s_.get("f30_click_pull"), "no_lg" not in s_,
                                                         rr["run"]["updates"], rr["run"]["start"]))
    C.check(ck.get("control") == os.path.join(START, "control_30d_end.pt").replace(os.sep, "/") and ck.get("baseline") is True
            and ck.get("early") == [5, 10] and ck.get("early_games") == 10,
            "2. its checks: control {}, baseline {}, early {} with {} games a map".format(ck.get("control"), ck.get("baseline"), ck.get("early"),
                                                                                      ck.get("early_games")))
    import settings as gset
    snaps = sorted(os.path.basename(f) for f in glob.glob(os.path.join(main_root, START, "snapshots", "*.pt")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(main_root, START, "snapshots", "anchor_30d_end.pt"),
                                                         os.path.join(main_root, START, "control_30d_end.pt"), shallow=False),
            "3. the start folder's league: {} (the control's bytes)".format(snaps))
    # 4. the trainer's check of the start save's own values
    from teacher.train import setup_league30 as SL
    from teacher.train import save30
    import torch
    pk = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu")
    _, lst = save30.statement_of(pk, "policy.pt")
    own = save30.player_flat(save30.player_block(save30.record_of(pk), lst)[0])
    C.check(WT.same_value("DMG_W", own["DMG_W"], EX302_DMG_W) and own["UNOWNED_IN_PAY"] == "lg" and own["NO_LG"] is False,
            "4. the start save's block: DMG_W {!r}, UNOWNED_IN_PAY {!r}, NO_LG {}".format(own["DMG_W"], own["UNOWNED_IN_PAY"], own["NO_LG"]))

    def ctx_of(dmg_w, unowned, no_lg):
        return SimpleNamespace(a=SimpleNamespace(dmg_w=dmg_w, unowned_in_pay=unowned, no_lg=no_lg, rail_far_pay=flat["rail_far_pay"], predicts_enemy_right=flat["predicts_enemy_right"],
                                                 sees_enemy_right=flat["sees_enemy_right"]), out=os.path.join(main_root, START),
                               pipes=[Pipe(), Pipe()], w_off=[0, 6, 10])
    good = ctx_of(EX302_DMG_W, "lg", False)
    SL.his_seats_no_lg(good)
    sent = [p.sent for p in good.pipes]
    ok_sent = all(len(m) == 1 and m[0][0] == "seat_values" and np.array_equal(m[0][1][0], np.arange(k)) and m[0][1][1] ==
                  dict(NO_LG=False, DMG_W=EX302_DMG_W, UNOWNED_IN_PAY="lg", RAIL_FAR_PAY=0.2, PREDICTS_ENEMY_RIGHT=False, SEES_ENEMY_RIGHT=False) for m, k in zip(sent, (6, 4)))
    C.check(ok_sent, "4. the run's values pass and are handed to every worker for every seat: {}".format([m[0][1][1] for m in sent]))
    refused = {}
    for name, c_ in (("dmg_w", ctx_of("rl 1, rg 1, lg 1, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1", "lg", False)),
                     ("unowned_in_pay", ctx_of(EX302_DMG_W, "", False)), ("no_lg", ctx_of(EX302_DMG_W, "lg", True))):
        try:
            SL.his_seats_no_lg(c_)
            refused[name] = False
        except SystemExit as e:
            refused[name] = "NOT STARTED" in str(e) and not any(p.sent for p in c_.pipes)
    C.check(all(refused.values()), "4. a run whose value differs from the save's is refused before anything is handed to a worker: {}".format(refused))
    lb = SL.learner_block(SimpleNamespace(S=gset.game(), DICE_IN_FORCE=[127.0], HOLD_T=True, a=good.a))
    C.check(lb["DMG_W"] == EX302_DMG_W and lb["UNOWNED_IN_PAY"] == "lg" and lb["NO_LG"] is False,
            "4. the block written into his saves: DMG_W {!r}, UNOWNED_IN_PAY {!r}, NO_LG {}".format(lb["DMG_W"], lb["UNOWNED_IN_PAY"], lb["NO_LG"]))
    C.finish()


if __name__ == "__main__":
    main()
