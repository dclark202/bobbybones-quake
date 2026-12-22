"""(ex_3.0_3; CLAUDE.md rules 6, 8 and 10) ex_3.0_3's run file, its small replay file, its trainer settings and its start folder say what the
card says, and the trainer refuses a start save whose own pay values are not the run's. Feeds the decision: may ex_3.0_3 start from its
start folder with its run file?

    python -m tests.ex303.test_runfile_ex303

1. settings/train30.toml declares ex_3.0_3's names at the values before it: rail_far_pay the game's 0.2, predicts_enemy_right and sees_enemy_right off, the lessons' weapons ex_3.0_2's
   ("rg, mg, sg, hmg, g"; "rg, sg"; "rg, rl"), the lessons for a hidden enemy off, rocket_fire_ent 0; g30_chooser_pull is gone, chooser_cost is the card's 0.01.
2. docs/runs/ex_3.0_3/run.toml: 300 updates (the card's 250, W-279) from data/runs/start_ex303_from_30d, until a placeholder in the past; every [settings] value the
   card's, no other name; checks every 20 of 200 against the start folder's control_30d_end.pt, the baseline, 100 games at 5 and 10.
3. docs/runs/ex_3.0_3/replay_small.toml: the same start and the same [settings] but the machine's size (the tests that use it test the
   run's own values).
4. The start folder's league: one file, anchor_30d_end.pt, the control's bytes.
5. The start save's own player block: DMG_W, UNOWNED_IN_PAY, RAIL_FAR_PAY, PREDICTS_ENEMY_RIGHT, SEES_ENEMY_RIGHT the run's, NO_LG false; the trainer's check passes with the run's
   values, hands every worker exactly those for every seat, and refuses (NOT STARTED) a run where one of the six differs; the block the
   trainer writes into his saves carries the run's values.
6. The lessons' weapons go to every worker as the run file names them, with the lessons for a hidden enemy on, and the game's side refuses a weapon a lesson cannot judge and the lessons for a hidden enemy without the rockets'."""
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

START = os.path.join("data", "runs", "start_ex303_from_30d")
EX303_DMG_W = "rl 1.5, rg 1, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"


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
    import datetime
    import numpy as np
    import tomllib
    from types import SimpleNamespace
    import weapon_tables as WT

    def toml(*p):
        with open(os.path.join(ROOT, *p), "rb") as fh:
            return tomllib.load(fh)
    flat = {}
    for k, v in toml("settings", "train30.toml").items():
        flat.update(v if isinstance(v, dict) else {k: v})
    want1 = dict(rail_far_pay=0.2, predicts_enemy_right=False, sees_enemy_right=False, lesson_aim_weapons="rg, mg, sg, hmg, g", lesson_click_weapons="rg, sg", lesson_preaim_weapons="rg, rl",
                 lesson_hidden_rockets=False, lesson_hidden_level=1.0,
                 rocket_fire_ent=0.0, chooser_cost=0.01)
    C.check(all(flat.get(k) == v for k, v in want1.items()) and "g30_chooser_pull" not in flat,
            "1. settings/train30.toml: {}; g30_chooser_pull gone".format({k: flat.get(k) for k in want1}))
    rr = toml("docs", "runs", "ex_3.0_3", "run.toml")
    s_, ck = rr["settings"], rr["checks"]
    want2 = dict(move_aim=True, move_aim_cost=0.01, aim_dice_memory_ms=127.0, h2_cpay=1.0, h2_choice_warm=0, lr_warm_start=28635.88381752173,
                 pull_floor=0.05, dmg_w=EX303_DMG_W, unowned_in_pay="lg", rail_far_pay=0.0, predicts_enemy_right=True, sees_enemy_right=True, lesson_aim_weapons="rl, mg, sg, hmg, g",
                 lesson_click_weapons="rl, sg", lesson_preaim_weapons="rl", lesson_hidden_rockets=True, lesson_hidden_level=1.0, rocket_fire_ent=0.5, f30_click_pull=0.001, league_share=1.0,
                 anchor_p=1.0, steps=480)
    differ = {k: (s_.get(k), want2.get(k)) for k in set(s_) | set(want2) if s_.get(k) != want2.get(k)}
    past = datetime.datetime.strptime(rr["run"]["until"], "%Y-%m-%d %H:%M") < datetime.datetime.now()
    C.check(not differ and rr["run"]["updates"] == 300 and rr["run"]["start"] == START.replace(os.sep, "/"),
            "2. run.toml: {} updates from {}, {} settings as the card (differ: {})".format(rr["run"]["updates"], rr["run"]["start"], len(s_), differ))
    print("      until {} ({})".format(rr["run"]["until"], "the placeholder, in the past: the start script refuses it" if past else "set"))
    C.check(ck.get("control") == os.path.join(START, "control_30d_end.pt").replace(os.sep, "/") and ck.get("baseline") is True
            and ck.get("early") == [5, 10] and ck.get("early_games") == 10 and flat.get("check_every") == 20 and "check_every" not in s_,
            "2. its checks: control {}, baseline {}, every {}, early {} with {} games a map".format(
                ck.get("control"), ck.get("baseline"), flat.get("check_every"), ck.get("early"), ck.get("early_games")))
    sm = toml("docs", "runs", "ex_3.0_3", "replay_small.toml")
    size = {k for k in set(sm["settings"]) | set(s_) if sm["settings"].get(k) != s_.get(k)}
    C.check(size == {"steps", "workers", "matches", "minibatches"}
            and sm["run"]["start"] == rr["run"]["start"],
            "3. replay_small.toml: the run's start and settings but for the machine's size {}".format(sorted(size)))
    import settings as gset
    snaps = sorted(os.path.basename(f) for f in glob.glob(os.path.join(main_root, START, "snapshots", "*.pt")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(main_root, START, "snapshots", "anchor_30d_end.pt"),
                                                         os.path.join(main_root, START, "control_30d_end.pt"), shallow=False),
            "4. the start folder's league: {} (the control's bytes)".format(snaps))
    from teacher.train import setup_league30 as SL
    from teacher.train import save30
    import torch
    pk = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu")
    _, lst = save30.statement_of(pk, "policy.pt")
    own = save30.player_flat(save30.player_block(save30.record_of(pk), lst)[0])
    run_vals = dict(NO_LG=False, DMG_W=EX303_DMG_W, UNOWNED_IN_PAY="lg", RAIL_FAR_PAY=0.0, PREDICTS_ENEMY_RIGHT=True, SEES_ENEMY_RIGHT=True)
    C.check(all(WT.same_value(k, own[k], v) for k, v in run_vals.items()),
            "5. the start save's block: {}".format({k: own[k] for k in run_vals}))
    names = ("lesson_aim_weapons", "lesson_click_weapons", "lesson_preaim_weapons")

    def ctx_of(**kw):
        val = dict(dmg_w=s_["dmg_w"], unowned_in_pay=s_["unowned_in_pay"], no_lg=False, rail_far_pay=s_["rail_far_pay"], predicts_enemy_right=s_["predicts_enemy_right"], sees_enemy_right=s_["sees_enemy_right"],
                   lesson_hidden_rockets=s_["lesson_hidden_rockets"], lesson_hidden_level=s_["lesson_hidden_level"], **{k: s_[k] for k in names})
        val.update(kw)
        return SimpleNamespace(a=SimpleNamespace(**val), out=os.path.join(main_root, START), pipes=[Pipe(), Pipe()], w_off=[0, 6, 10])
    good = ctx_of()
    SL.his_seats_no_lg(good)
    sent = [p.sent for p in good.pipes]
    C.check(all(len(m) == 1 and m[0][0] == "seat_values" and np.array_equal(m[0][1][0], np.arange(k)) and m[0][1][1] == run_vals
                for m, k in zip(sent, (6, 4))),
            "5. the run's values pass and are handed to every worker for every seat: {}".format([m[0][1][1] for m in sent]))
    refused = {}
    for name, v in (("dmg_w", "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"), ("unowned_in_pay", ""), ("no_lg", True),
                    ("rail_far_pay", 0.2), ("predicts_enemy_right", False), ("sees_enemy_right", False)):
        c_ = ctx_of(**{name: v})
        try:
            SL.his_seats_no_lg(c_)
            refused[name] = False
        except SystemExit as e:
            refused[name] = "NOT STARTED" in str(e) and not any(p.sent for p in c_.pipes)
    C.check(all(refused.values()), "5. a run whose value differs from the save's is refused before anything is handed to a worker: {}".format(refused))
    lb = SL.learner_block(SimpleNamespace(S=gset.game(), DICE_IN_FORCE=[127.0], HOLD_T=True, a=good.a))
    C.check(all(lb[k] == v for k, v in run_vals.items()), "5. the block written into his saves: {}".format({k: lb[k] for k in run_vals}))
    ls = ctx_of()
    SL.send_lessons(ls)
    want6 = (["rl", "mg", "sg", "hmg", "g"], ["rl", "sg"], ["rl"], True)
    import duel_env_ffa as E
    g = E.new_game("bloodrun", 1, 3)
    ref = []
    for bad in ((["lg"], [], []), ([], ["mg"], []), ([], [], ["sg"]), (["rg"], ["rl"], [], True), (["rl"], ["rg"], [], True)):
        try:
            g.set_lessons(*bad)
            ref.append(False)
        except (ValueError, SystemExit, AssertionError, KeyError):
            ref.append(True)
    g.set_lessons(*want6)
    C.check(all(p.sent == [("lessons", want6)] for p in ls.pipes) and all(ref),
            "6. every worker is told {}; a weapon a lesson cannot judge is refused: {}".format(want6, ref))
    C.finish()


if __name__ == "__main__":
    main()
