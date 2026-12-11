"""(3.0e, cards 1, 2, 3, 5; CLAUDE.md rule 8) The trainer's parts of 3.0e, each against what its name says. Feeds the decision: may 3.0e's
trainer start (do its clock, its fixed opponents and its decay do what the card says)?

    python -m tests.e30.test_trainer_30e

1. the run's schedules (docs/runs/3.0e/run.toml, teacher/train/settings30.py value_at): no_lgpg_p 0.5 and lg_dmg_pay 0.25 (owner 12-11)
   held over run-updates 0 to 60, a straight line to 0 and to 1 over 60 to 80, then held (W-125): the values at 0, 20, 59, 60, 65, 70, 80,
   119; the run file loads with 120 updates and every value 3.0d ended at in its [settings];
2. the values reach the games: the trainer's curriculum message carries this update's no_lgpg_p and lg_dmg_pay and the worker sets them
   on its game (pre_rollout30, worker30: read from the source), and a game given them plays them (lgpg's draw, the damage pay's factor);
3. the fixed opponents (teacher/train/setup_league30.py): nolgpg_anchor_at "20,40" names run-updates 20 and 40; keep_nolgpg_anchor
   writes snapshots/anchor_nolgpg_u<n>.pt at those run-updates only, once, through save_checkpoint with LG_PG_IN_GAME false over his
   block (save_checkpoint stubbed: what it is asked to write), and the league's pool of them grows; the league's loader puts a file of
   that prefix in that pool, apart from the anchors; the opponent's draw takes one of them with the chance nolgpg_anchor_p (10,000 draws);
4. the decays (cards 5 and 16): the learner's step shrinks none of the hands' output rows (the weapon key's, the targets') nor the item
   picker's target scores; h2_l2 still decays the fight lever's net and the slow plan;
5. the readouts' arithmetic on made-up counters (3.0e's card 18: the target readings' shares, target changes a minute, the trigger off
   the point, the shots on a crossing)."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    from teacher.train import settings30
    T = settings30.load()
    R = settings30.run_file(os.path.join(ROOT, "docs", "runs", "3.0e", "run.toml"), T)
    S = {s["name"]: s for s in R["schedules"]}
    want = {0: (0.5, 0.25), 20: (0.5, 0.25), 59: (0.5, 0.25), 60: (0.5, 0.25), 65: (0.375, 0.4375), 70: (0.25, 0.625), 80: (0.0, 1.0),
            119: (0.0, 1.0)}
    got = {u: (settings30.value_at(S["no_lgpg_p"], u), settings30.value_at(S["lg_dmg_pay"], u)) for u in want}
    C.check(all(abs(got[u][0] - want[u][0]) < 1e-12 and abs(got[u][1] - want[u][1]) < 1e-12 for u in want),
            "the schedules: (no_lgpg_p, lg_dmg_pay) at run-updates {}".format(got))
    C.check(R["settings"].get("move_aim") is True and R["settings"].get("move_aim_cost") == 0.01 and R["settings"].get("aim_dice_memory_ms") == 127.0
            and R["settings"].get("h2_cpay") == 1.0 and R["settings"].get("h2_choice_warm") == 0 and int(R["run"]["updates"]) == 120,
            "the run file: 120 updates, 3.0d's end values in [settings]: {}".format(R["settings"]))
    # 2. the values reach the games
    src_pre = open(os.path.join(ROOT, "teacher", "train", "pre_rollout30.py"), encoding="utf-8").read()
    src_w = open(os.path.join(ROOT, "teacher", "train", "worker30.py"), encoding="utf-8").read()
    C.check("float(a.no_lgpg_p), float(a.lg_dmg_pay)" in src_pre and "seek_now, no_lgpg_p, lg_dmg_pay)))" in src_pre
            and "env.no_lgpg_p, env.lg_dmg_pay = data" in src_w,
            "the curriculum message carries this update's no_lgpg_p and lg_dmg_pay to every game, the worker sets them")
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    env = E.new_game("toxicity", 2, 4)
    C.check(env.no_lgpg_p == 0.0 and env.lg_dmg_pay == 1.0, "a game outside a run plays the settings file's NO_LG_PG_P {} and LG_DMG_PAY {}".format(
        env.no_lgpg_p, env.lg_dmg_pay))
    # 3. the fixed opponents
    from teacher.train import setup_league30 as SL
    C.check(SL.nolgpg_anchor_at(types.SimpleNamespace(nolgpg_anchor_at="20,40")) == [20, 40]
            and SL.nolgpg_anchor_at(types.SimpleNamespace(nolgpg_anchor_at="")) == [], "nolgpg_anchor_at: '20,40' is [20, 40], '' none")
    import tempfile
    out = tempfile.mkdtemp(prefix="anchor30e_")
    os.makedirs(os.path.join(out, "snapshots"))
    asked = []
    real_save, real_meta, real_load = SL.save_checkpoint, SL._record_snap_meta, torch.load

    def fake_save(ctx, path, minutes, run_updates=None, player=None):
        asked.append((os.path.basename(path), dict(player or {})))
        torch.save(dict(model={}, player=dict(player or {})), path)
    SL.save_checkpoint = fake_save
    SL._record_snap_meta = lambda ctx, sd, ck, name, path: ctx.LG_NAME.__setitem__(id(sd), name)
    ctx = types.SimpleNamespace(a=types.SimpleNamespace(nolgpg_anchor_at="20,40"), out=out, dev="cpu", nolgpg_anchors=[], LG_NAME={})
    try:
        wrote = [SL.keep_nolgpg_anchor(ctx, u, 1.0) for u in (19, 20, 20, 21, 40, 41)]
    finally:
        SL.save_checkpoint, SL._record_snap_meta = real_save, real_meta
    C.check([os.path.basename(w) if w else None for w in wrote] == [None, "anchor_nolgpg_u20.pt", None, None, "anchor_nolgpg_u40.pt", None]
            and asked == [("anchor_nolgpg_u20.pt", dict(LG_PG_IN_GAME=False)), ("anchor_nolgpg_u40.pt", dict(LG_PG_IN_GAME=False))]
            and len(ctx.nolgpg_anchors) == 2,
            "keep_nolgpg_anchor: at run-updates 20 and 40 only, once each, his save with LG_PG_IN_GAME false, into the league's pool ({}; {})".format(
                [os.path.basename(w) if w else None for w in wrote], asked))
    src_l = open(os.path.join(ROOT, "teacher", "train", "setup_league30.py"), encoding="utf-8").read()
    C.check("pool_ = ctx.nolgpg_anchors if os.path.basename(f).startswith(NOLGPG_PREFIX) else ctx.anchors" in src_l and SL.NOLGPG_PREFIX == "anchor_nolgpg_",
            "the league's loader: a file named anchor_nolgpg_* goes to the pool of fixed opponents without the two, apart from the anchors")
    rng = np.random.default_rng(1)
    p, n = 0.4, 10000
    picks = sum(1 for _ in range(n) if rng.random() < p)        # (pre_rollout30's draw: np.random.random() < a.nolgpg_anchor_p)
    C.check("ctx.vs_nolgpg = bool(ctx.nolgpg_anchors) and np.random.random() < a.nolgpg_anchor_p" in open(
        os.path.join(ROOT, "teacher", "train", "pre_rollout30.py"), encoding="utf-8").read() and abs(picks / n - p) < 4 * (p * (1 - p) / n) ** 0.5,
        "the opponent's draw: a fixed one without the two with the chance nolgpg_anchor_p once one is kept ({:.3f} of {} at 0.4)".format(picks / n, n))
    # 5. the readouts' arithmetic (game/lgpg.py weapon_split_record, rail_by_map; metrics_tail30 d30e_record)
    import lgpg as LP
    from teacher.train.metrics_tail30 import d30e_record
    W = np.zeros((2, LP.WS_N))
    W[1, LP.WS_ALIVE] = 4800                                 # (two minutes alive in rounds without the two)
    W[1, LP.WS_SHOTS + 1], W[1, LP.WS_HITS + 1], W[1, LP.WS_OWN_RG] = 6, 3, 2400
    W[1, LP.WS_FRAGS + 1], W[1, LP.WS_FRAGS + 0] = 3, 1
    W[1, LP.WS_HAND + 1] = 1200
    W[1, LP.WS_FAR], W[1, LP.WS_FAR_LG] = 100, 25
    W[1, LP.WS_TGT_LG], W[1, LP.WS_TGT_RG] = 480, 960
    W[1, LP.WS_CHOICE], W[1, LP.WS_CHOICE_LG], W[1, LP.WS_CHOICE_RG] = 40, 4, 10
    W[1, LP.WS_LIVE], W[1, LP.WS_LIVE_LG], W[1, LP.WS_LIVE_RG], W[1, LP.WS_TCHG] = 200, 10, 30, 12
    W[1, LP.WS_TRIG + 1], W[1, LP.WS_TRIG_OFF + 1], W[1, LP.WS_XSHOT + 1], W[1, LP.WS_XCROSS + 1] = 8, 2, 6, 3
    r = d30e_record(W, ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g"), dict(no_lgpg_p=0.5, lg_dmg_pay=0.25, vs_nolgpg=True),
                    np.array([[30.0, 40.0], [9.0, 10.0]]), {"campgrounds": W})["without lightning and plasma"]
    full = d30e_record(W, ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g"), dict(), np.array([[30.0, 40.0], [9.0, 10.0]]),
                       {"campgrounds": W})
    C.check(r["minutes"] == 2.0 and r["shots_a_minute"]["rg"] == 3.0 and r["hit_rate"]["rg"] == 0.5 and r["frag_share"]["rg"] == 0.75
            and r["in_hand"]["rg"] == 0.25 and r["rail_shots_a_minute_owning_rail"] == 6.0 and r["lightning_far_owning_rail_or_rockets"] == 0.25
            and r["target_lightning_time"] == 0.1 and r["target_lightning_of_readings"] == 0.05 and r["target_rail_of_readings"] == 0.15
            and r["target_changes_a_minute"] == 6.0 and r["trigger_off_the_point"] == {"rg": 0.25} and r["shots_on_crossing"] == {"rg": 0.5}
            and r["target_rail_time"] == 0.2
            and r["target_rail_of_choices"] == 0.25 and r["owning_loaded_rail"] == 0.5
            and full["weapon_key_no_switch"] == {"real game": 0.75, "without lightning and plasma": 0.9}
            and full["rail_by_map"]["campgrounds"]["without lightning and plasma"]["owning_loaded_rail"] == 0.5,
            "the readouts' arithmetic on made-up counters: {}; the weapon key's no-switch share {}".format(r, full["weapon_key_no_switch"]))
    # 4. the decay (cards 5 and 16): none of his target rows, the item picker's target scores or the weapon key's rows; h2_l2 still decays
    # the fight lever's net and the slow plan
    src_e = open(os.path.join(ROOT, "teacher", "train", "ppo_epoch30.py"), encoding="utf-8").read()
    from teacher.train import ppo_epoch30 as PE
    C.check(not hasattr(PE, "target_rows_decay") and "pol.pi.weight[" not in src_e and "head2.target.weight" not in src_e
            and "a.h2_l2" not in src_e,
            "the learner's step decays none of the hands' output rows nor the item picker's target scores (ppo_epoch30.py)")
    src_f = open(os.path.join(ROOT, "teacher", "train", "aux_fight30.py"), encoding="utf-8").read()
    src_m = open(os.path.join(ROOT, "teacher", "train", "metrics30.py"), encoding="utf-8").read()
    C.check("l2_decay(FN, a.h2_l2" in src_f and "decay=a.h2_l2" in src_m,
            "h2_l2 still decays the fight lever's net (aux_fight30) and the slow plan (metrics30): it is not dead")
    C.finish()


if __name__ == "__main__":
    main()
