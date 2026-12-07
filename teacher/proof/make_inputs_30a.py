"""Writes teacher/inputs_30a.py: the control's statement (2.2e's end converted to 3.0c's game: list 30a, 898 inputs), made from the
save's own input names through list 30c's pairing of run-era names and declared names (teacher/inputs_30c.py). Also says whether
3.0c's end's own names equal list 30c's run-era names, in order.

    python teacher/proof/make_inputs_30a.py --control <control_22e.pt> --end <policy_end_30c.pt> [--write]"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    import torch
    from teacher import inputs_30c as S
    end = torch.load(a.end, weights_only=False, map_location="cpu")
    ctl = torch.load(a.control, weights_only=False, map_location="cpu")
    en = [tuple(x) for x in end["input_names"]]
    print("3.0c's end: {} names; equal to list 30c's run-era names in order: {}".format(len(en), en == [tuple(x) for x in S.TEACHER_NAMES]))
    print("3.0c's end: inputs entry", {k: v for k, v in end["inputs"].items() if not isinstance(v, (list, dict))})
    cn = [tuple(x) for x in ctl["input_names"]]
    pair = {tuple(r): tuple(d) for r, d in zip(S.TEACHER_NAMES, S.STATEMENT)}
    missing = [x for x in cn if x not in pair]
    print("the control: {} names; not among list 30c's run-era names: {}".format(len(cn), missing))
    ci = ctl["inputs"]
    print("the control: inputs entry", {k: v for k, v in ci.items() if not isinstance(v, (list, dict))})
    order = [S.TEACHER_NAMES.index(x) for x in cn]
    print("the control's names in list 30c's order: {}; list 30c's names not in the control: {}".format(
        order == sorted(order), [tuple(x) for x in S.TEACHER_NAMES if tuple(x) not in set(cn)]))
    if missing or not a.write:
        return
    out = ['"""The control\'s statement: the 898 inputs of 2.2e\'s end converted to 3.0c\'s game (its list 30a), in that list\'s order, by the',
           'names the game declares (game/inputs_declared.py). Made by teacher/proof/make_inputs_30a.py from the save\'s own input names',
           '(TEACHER_NAMES, its run-era names) through list 30c\'s pairing of run-era and declared names (teacher/inputs_30c.py): every one of',
           'the 898 is among list 30c\'s 907. The network reads the first N_BRAIN columns with its brain and the first N_HANDS with its hands\'',
           'encoder (the save\'s "inputs" entry). This module leaves with the teacher: nothing in game/ imports it."""',
           "from teacher.inputs_30c import Statement",
           "",
           "N_BRAIN, N_HANDS = {}, {}".format(int(ci["n_brain"]), int(ci["n_hands"])),
           "",
           "STATEMENT = (                                                # (group, input) as declared, in list 30a's order"]
    out += ["    {!r},".format(pair[x]) for x in cn]
    out += [")", "", "TEACHER_NAMES = (                                            # list 30a's own (group, input), position by position"]
    out += ["    {!r},".format(x) for x in cn]
    out += [")", "OBS_DIM = len(STATEMENT)", "", "_S = []", "", "",
            "def statement():", '    """list 30a\'s statement (made once)"""', "    if not _S:", "        _S.append(Statement(STATEMENT))", "    return _S[0]",
            "", "", "def flatten(groups):", '    """the game\'s named groups -> list 30a\'s 898 inputs a seat, in its order"""', "    return statement().flatten(groups)", ""]
    p = os.path.join(REPO, "teacher", "inputs_30a.py")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    print("wrote", p, len(out), "lines")


if __name__ == "__main__":
    main()
