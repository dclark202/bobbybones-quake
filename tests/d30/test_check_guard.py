"""(3.0d, W-059 stage 2c) The guard: the numpy player (teacher/policy.py through teacher.teacher.Teacher) refuses a 3.0d save. Feeds the
decision: can a check, a play test or the meld's teacher silently play a 3.0d save without the pieces it trained with?

    python -m tests.d30.test_check_guard

- 3.0c's end (data/runs/start_30c_end/policy.pt) passes every condition of check_config: the guard refuses nothing it played;
- the same save with each of the three 3.0d pieces put in (the movement-and-aim part's weights, a dice memory above 0 in the player
  block, HOLD_TARGETS false) fails exactly that one condition, and the numpy Teacher refuses it with an error that names the reason;
- the 3.0d-shaped save stage 2a's proof d wrote (data/carry/proof/w059/d: the part, the mask, a dice memory) is refused by the Teacher;
- the torch path (check_config without numpy_player, as teacher.torch_policy, the trainer and start30.py call it) refuses none of the
  three: it plays them."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

REASONS = dict(part="no movement-and-aim part", dice="fresh aim dice", hold="the holding places among the targets")


def main():
    main_ = C.setup()
    import copy
    import torch
    from teacher import teacher as T
    from teacher import torch_policy as TP
    end_p = os.path.join(main_, "data", "runs", "start_30c_end", "policy.pt")
    d_p = os.path.join(main_, "data", "carry", "proof", "w059", "d", "runs", "duel_gru_3_0c", "policy.pt")
    zones = os.path.join(main_, "data", "game", "repo", "sim", "zones")
    ck = torch.load(end_p, weights_only=False, map_location="cpu")
    bad0 = [w for w, ok in T.check_config(ck, numpy_player=True) if not ok]
    C.check(not bad0, "3.0c's end passes every condition of check_config ({} conditions; failing: {})".format(len(T.check_config(ck, numpy_player=True)), bad0))

    def with_(kind):
        c = copy.copy(ck)
        c["model"] = dict(ck["model"])
        c["player"] = dict(ck.get("player") or {})
        if kind == "part":
            from teacher.train import move_aim as MA
            c["model"].update({"move_aim." + k: v for k, v in MA.MoveAim().state_dict().items()})
            c["move_aim"] = MA.MoveAim().config()
        elif kind == "dice":
            c["player"]["AIM_DICE_MEMORY_MS"] = 127.0
        elif kind == "hold":
            c["player"]["HOLD_TARGETS"] = False
        return c

    orig_load = T._load
    try:
        for kind, why in REASONS.items():
            c = with_(kind)
            bad = [w for w, ok in T.check_config(c, numpy_player=True) if not ok]
            C.check(len(bad) == 1 and bad[0].startswith(why), "{}: check_config fails exactly one condition, '{}' (fails: {})".format(kind, why, bad))
            T._load = lambda p, c_=c: c_                     # (the Teacher reads this dict in place of a file)
            try:
                T.Teacher("in-memory", 1, zones)
                C.check(False, "{}: the numpy Teacher refused it".format(kind))
            except ValueError as e:
                C.check(why in str(e), "{}: the numpy Teacher refuses it, naming the reason: {}".format(kind, str(e)[-160:]))
            finally:
                T._load = orig_load
    finally:
        T._load = orig_load
    if os.path.exists(d_p):
        ckd = torch.load(d_p, weights_only=False, map_location="cpu")
        badd = [w for w, ok in T.check_config(ckd, numpy_player=True) if not ok]
        C.check(set(w.split(" (")[0].split(":")[0] for w in badd) >= {"no movement-and-aim part", "fresh aim dice"} and
                any(w.startswith("the holding places") for w in badd),
                "proof d's 3.0d-shaped save fails the three conditions (player block: dice {}, holding places {}): {}".format(
                    (ckd.get("player") or {}).get("AIM_DICE_MEMORY_MS"), (ckd.get("player") or {}).get("HOLD_TARGETS"), badd))
        try:
            T.Teacher(d_p, 1, zones)
            C.check(False, "proof d's save refused by the numpy Teacher")
        except ValueError as e:
            C.check("no movement-and-aim part" in str(e), "proof d's save refused by the numpy Teacher: {}".format(str(e)[-200:]))
        TORCH_D = [ckd]
    else:
        C.check(False, "proof d's save is there ({})".format(d_p))
        TORCH_D = []
    for nm, c in [("3.0c's end with all three pieces", with_all(with_, ck))] + [("proof d's save", x) for x in TORCH_D]:
        badt = [w for w, ok in list(T.check_config(c)) + list(TP.check_torch(c)) if not ok]
        C.check(not badt, "the torch path's checks (check_config, check_torch) pass {} (failing: {})".format(nm, badt))
    C.finish()


def with_all(with_, ck):
    """the save with the three pieces together"""
    c = with_("part")
    c["player"]["AIM_DICE_MEMORY_MS"] = 127.0
    c["player"]["HOLD_TARGETS"] = False
    return c


if __name__ == "__main__":
    main()
