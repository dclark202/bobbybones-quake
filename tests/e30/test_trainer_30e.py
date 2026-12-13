"""(3.0e, card 5; CLAUDE.md rule 8) The trainer's parts of 3.0e that 3.0f keeps, each against what its name says. Feeds the decision: may
the trainer start (do its decay and its readouts do what the card says)? (3.0f S0: cards 1 to 3's schedules, the curriculum's two values
and the fixed opponents without lightning and plasma deleted, their parts of this test with them.)

    python -m tests.e30.test_trainer_30e

4. the decays (cards 5 and 16): the learner's step shrinks none of the hands' output rows (the weapon key's, the targets') nor the item
   picker's target scores; h2_l2 still decays the fight lever's net and the slow plan;
5. the readouts' arithmetic on made-up counters (3.0e's card 18: the target readings' shares, target changes a minute, the trigger off
   the point, the shots on a crossing; game/weapon_readouts.py weapon_split_record, rail_by_map; metrics_tail30 d30e_record)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    sys.path.insert(0, os.path.join(ROOT, "game"))
    # 5. the readouts' arithmetic (game/weapon_readouts.py weapon_split_record, rail_by_map; metrics_tail30 d30e_record)
    import weapon_readouts as LP
    from teacher.train.metrics_tail30 import d30e_record
    W = np.zeros(LP.WS_N)
    W[LP.WS_ALIVE] = 4800                                    # (two minutes alive)
    W[LP.WS_SHOTS + 1], W[LP.WS_HITS + 1], W[LP.WS_OWN_RG] = 6, 3, 2400
    W[LP.WS_FRAGS + 1], W[LP.WS_FRAGS + 0] = 3, 1
    W[LP.WS_HAND + 1] = 1200
    W[LP.WS_FAR], W[LP.WS_FAR_LG] = 100, 25
    W[LP.WS_TGT_LG], W[LP.WS_TGT_RG] = 480, 960
    W[LP.WS_CHOICE], W[LP.WS_CHOICE_LG], W[LP.WS_CHOICE_RG] = 40, 4, 10
    W[LP.WS_LIVE], W[LP.WS_LIVE_LG], W[LP.WS_LIVE_RG], W[LP.WS_TCHG] = 200, 10, 30, 12
    W[LP.WS_TRIG + 1], W[LP.WS_TRIG_OFF + 1], W[LP.WS_XSHOT + 1], W[LP.WS_XCROSS + 1] = 8, 2, 6, 3
    r = d30e_record(W, ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g"), np.array([39.0, 50.0]), {"campgrounds": W})   # (3.0f S6: the readout [sum, seat-frames], its split by kind of round gone)
    C.check(r["minutes"] == 2.0 and r["shots_a_minute"]["rg"] == 3.0 and r["hit_rate"]["rg"] == 0.5 and r["frag_share"]["rg"] == 0.75
            and r["in_hand"]["rg"] == 0.25 and r["rail_shots_a_minute_owning_rail"] == 6.0 and r["lightning_far_owning_rail_or_rockets"] == 0.25
            and r["target_lightning_time"] == 0.1 and r["target_lightning_of_readings"] == 0.05 and r["target_rail_of_readings"] == 0.15
            and r["target_changes_a_minute"] == 6.0 and r["trigger_off_the_point"] == {"rg": 0.25} and r["shots_on_crossing"] == {"rg": 0.5}
            and r["target_rail_time"] == 0.2
            and r["target_rail_of_choices"] == 0.25 and r["owning_loaded_rail"] == 0.5
            and r["weapon_key_no_switch"] == round(39.0 / 50.0, 4)
            and r["rail_by_map"]["campgrounds"]["owning_loaded_rail"] == 0.5,
            "the readouts' arithmetic on made-up counters: {}".format(r))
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
