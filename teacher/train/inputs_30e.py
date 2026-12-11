"""(3.0e, cards 7, 11, 13, 14; the owner's "nearest lightning gun: exists" of 12-11) 3.0e's input list by name: list 30d's 907
(teacher/train/inputs_30d.py) with the eleven inputs of the group "weapon choice" (game/inputs_weapon_choice.py) read by the hands,
and the function that makes 3.0e's saves from list 30d's (every column read by name); (card 18) the movement-and-aim part made version 2
in a save (part_v2_from_v1) and its optimiser's state widened with it (opt_part_v2).

The order, stated. 3.0c's network reads its row in three parts: the brain's first N_BRAIN columns, the hands' encoder the first N_HANDS
(teacher/torch_policy.py PrefixLinear), and four last columns no first layer reads (the believed place). List 30e keeps those parts and
their order, as list 30d did with its own new inputs:
    1. list 30d's first 903 columns (its brain's 684 and the hands' own 219), in list 30d's order;
    2. the eleven "weapon choice" inputs (the hands' own: N_HANDS = 903 + 11 = 914), in the group's order;
    3. list 30d's last four columns (903 to 906 there, 914 to 917 here), unchanged.
918 inputs in all. The brief's "907 to 918" counts them so; their places are 903 to 913, inside the hands' part, since a column past the
hands' part would be read by no first layer (the encoder reads a prefix). Their averages are measured; their spreads at least STD_FLOOR."""
import numpy as np

from teacher.train import inputs_30d as I30D

GROUP = "weapon choice"
NEW = tuple((GROUP, n) for n in (
    "the enemy within the lightning gun's reach", "the enemy's believed health", "the enemy's believed armor",
    "rocket launcher: seconds until it could fire", "railgun: seconds until it could fire", "lightning gun: seconds until it could fire",
    "a rail would kill him", "a direct rocket would kill him", "his view's final turn on the frame before: left-right",
    "his view's final turn on the frame before: up-down", "nearest lightning gun: exists"))
OLD = tuple(tuple(x) for x in I30D.STATEMENT)                # list 30d's 907, the game's declared names
STATEMENT = OLD[:I30D.N_HANDS] + NEW + OLD[I30D.N_HANDS:]
TEACHER_NAMES = tuple(I30D.TEACHER_NAMES[:I30D.N_HANDS]) + NEW + tuple(I30D.TEACHER_NAMES[I30D.N_HANDS:])
N_BRAIN = I30D.N_BRAIN
N_HANDS = I30D.N_HANDS + len(NEW)
OBS_DIM = len(STATEMENT)
assert OBS_DIM == 918 and N_HANDS == 914 and STATEMENT[N_HANDS:] == OLD[I30D.N_HANDS:]
STD_FLOOR = 0.125                                            # the least spread a new input is scaled by: a 0-to-1 input stays within 8 of its
#                                                              average after scaling, so a rare flag never meets the normaliser's clip of 10


def old_to_new():
    """list 30d's column -> list 30e's column [907]"""
    c = np.arange(I30D.OBS_DIM, dtype=np.int64)
    return np.where(c < I30D.N_HANDS, c, c + len(NEW))


def new_cols():
    """list 30e's columns of the eleven new inputs [10]"""
    return np.arange(I30D.N_HANDS, N_HANDS, dtype=np.int64)


_S = []


def statement():
    """3.0e's statement (made once)"""
    if not _S:
        from teacher import inputs_30c as I30C
        _S.append(I30C.Statement(STATEMENT))
    return _S[0]


def flatten(groups):
    """the game's named groups -> 3.0e's 917 inputs a seat, in its order"""
    return statement().flatten(groups)


def measured_from_declarations():
    """{(group, input): (average, spread)} of the eleven new inputs as game/inputs_declared.py declares them (measured on 3.0d's end playing
    in this game: tests/e30/measure_new_inputs_30e.py --write)"""
    import inputs_declared as D
    out = {}
    for x in D.BY_NAME[GROUP].inputs:
        assert x.mean is not None and x.spread is not None, "not measured: {} / {}".format(GROUP, x.name)
        out[(GROUP, x.name)] = (float(x.mean), float(x.spread))
    assert set(out) == set(NEW)
    return out


def _remap(c, M):
    return int(M[int(c)]) if int(c) >= 0 else int(c)


def start_from_30d(ck, measured):
    """a list 30d checkpoint -> list 30e's (a new dict; ck is not changed): every reader of the row reads the same columns by name, the
    hands' encoder (enc.0) has eleven more columns, at weight 0 (an older save reads none of the new inputs: card 7), the eleven new inputs'
    averages and spreads the measured ones. Nothing else of the save changes (its player block, its gates, its weights). -> new"""
    import copy
    import torch
    assert ck["inputs"]["list"] == "30d" and len(ck["obs_mean"]) == I30D.OBS_DIM
    assert [tuple(x) for x in ck["input_names"]] == list(I30D.TEACHER_NAMES)
    M = old_to_new()
    new = copy.deepcopy({k: v for k, v in ck.items() if k != "model"})
    sd = {k: (v.clone() if hasattr(v, "clone") else copy.deepcopy(v)) for k, v in ck["model"].items()}
    W = sd["enc.0.weight"]
    assert W.shape[1] == I30D.N_HANDS
    sd["enc.0.weight"] = torch.cat([W, torch.zeros(W.shape[0], len(NEW), dtype=W.dtype)], 1)
    # the attention part's tokens: their columns by name (-1: none)
    att = new["attn"]
    for k in att["kinds"]:
        k["idx"] = [[_remap(c, M) for c in r] for r in k["idx"]]
    att["obs_dim"] = OBS_DIM
    # the item picker's columns, its tracker's, the fight lever's
    h2 = new.get("head2") or {}
    for key in ("obs_cols", "wobs_cols"):
        if h2.get(key) is not None:
            h2[key] = [_remap(c, M) for c in h2[key]]
    if (h2.get("trk22") or {}).get("obs_cols") is not None:
        h2["trk22"]["obs_cols"] = [_remap(c, M) for c in h2["trk22"]["obs_cols"]]
    fl = (new.get("fight22") or {}).get("layout")
    if fl is not None:
        fl["obs_cols"] = [_remap(c, M) for c in fl["obs_cols"]]
        if fl.get("obs_names"):
            fl["obs_names"] = [str(_remap(int(nm), M)) if str(nm).isdigit() else nm for nm in fl["obs_names"]]
        if (fl.get("norm") or {}).get("const"):
            fl["norm"]["const"] = [("obs {}".format(_remap(int(str(x)[4:]), M)) if str(x).startswith("obs ") else x)
                                   for x in fl["norm"]["const"]]
    # the rule fade's columns, the brain's token's column, the input ranges
    rf = new.get("rule_fade")
    if rf:
        rf["cols"] = [_remap(c, M) for c in rf["cols"]]
        if (rf.get("more") or {}).get("cols"):
            rf["more"]["cols"] = [_remap(c, M) for c in rf["more"]["cols"]]
    if (new.get("btoken") or {}).get("seen_col") is not None:
        new["btoken"]["seen_col"] = _remap(new["btoken"]["seen_col"], M)
    inp = new["inputs"]
    for k in ("dodge", "ahead", "timers", "b24h", "fingers"):
        if isinstance(inp.get(k), (list, tuple)) and len(inp[k]) == 2:
            lo, hi = int(inp[k][0]), int(inp[k][1])
            assert (lo >= I30D.N_HANDS) == (hi - 1 >= I30D.N_HANDS), "an input range across the new columns: " + k
            inp[k] = [int(M[lo]), int(M[hi - 1]) + 1]
    inp.update(list="30e", n=OBS_DIM, n_brain=N_BRAIN, n_hands=N_HANDS,
               measured_30e=dict(inputs=[list(x) for x in NEW]))
    new["input_names"] = [list(x) for x in TEACHER_NAMES]
    new["statement"] = [list(x) for x in STATEMENT]
    m_old, v_old = np.asarray(ck["obs_mean"], np.float64), np.asarray(ck["obs_var"], np.float64)
    m_new, v_new = np.zeros(OBS_DIM), np.ones(OBS_DIM)
    m_new[M], v_new[M] = m_old, v_old
    for j, x in enumerate(NEW):
        mu, spread = measured[x]
        c = int(new_cols()[j])
        sd_ = max(float(spread), STD_FLOOR)                  # (the floor: no new input's rare value meets the clip)
        m_new[c], v_new[c] = float(mu), sd_ ** 2 - 1e-8
    new["obs_mean"], new["obs_var"], new["obs_dim"] = m_new, v_new, OBS_DIM
    new["model"] = sd
    return new


def opt_from_30d(osd, ck_old):
    """list 30d's optimiser state (opt.pt) -> list 30e's: the hands' encoder's first weight's moments with eleven more columns at 0 (the
    only weight whose shape changes; found by its shape, which must be its alone). -> (new state, what moved)"""
    import copy
    import torch
    new = copy.deepcopy(osd)
    shp = tuple(ck_old["model"]["enc.0.weight"].shape)
    ids = [i for i, st in new["state"].items() if "exp_avg" in st and tuple(st["exp_avg"].shape) == shp]
    assert len(ids) == 1, "the optimiser holds {} weights of the encoder's shape {}".format(len(ids), shp)
    st = new["state"][ids[0]]
    for mk in ("exp_avg", "exp_avg_sq"):
        m_ = st[mk]
        st[mk] = torch.cat([m_, torch.zeros(m_.shape[0], len(NEW), dtype=m_.dtype)], 1)
    return new, ["enc.0.weight (state {}): {} -> {}".format(ids[0], shp, tuple(st["exp_avg"].shape))]


def part_v2_from_v1(ck, row, after):
    """(card 18) a save's version-1 movement-and-aim part made version 2 in place: its "move_aim" config says version 2 and names the
    weapon row's columns (row: game/weapon_rows.py COLUMNS) and the trigger's facts after the turn (after: AFTER_COLUMNS); its weights gain the weapon-row weights (move_aim.wrow.*: the hidden layers'
    weight on the row, the aim's and the fire's per-weapon final layers), every one at zero, so it plays as the version-1 part did.
    Nothing else of the save changes -> [(name, shape)] of the weights added"""
    import torch
    from teacher.train import move_aim as MA
    cfg = dict(ck["move_aim"])
    assert int(cfg.get("version", 1)) == 1, "the save's part is already version {}".format(cfg.get("version"))
    cfg.update(version=2, row=[str(x) for x in row], after=[str(x) for x in after])
    part = MA.make(cfg)
    added = []
    for k, v in part.state_dict().items():
        if k.startswith(MA.ROW_PFX):
            name = "move_aim." + k
            assert name not in ck["model"]
            ck["model"][name] = torch.zeros_like(v)
            added.append((name, tuple(v.shape)))
    ck["move_aim"] = cfg
    return added


def opt_part_v2(osd, ck_v2):
    """(card 18) the optimiser's state (opt.pt) for a save whose part was made version 2 (part_v2_from_v1): the group "move_aim" gains the
    six weapon-row weights, in the order the part's parameters come (after its twelve version-1 weights), each with moments of zero and a
    step count of 0 (a new parameter's own Adam state, as torch starts one). Nothing else changes -> (new state, what was added)"""
    import copy
    import torch
    from teacher.train import move_aim as MA
    new = copy.deepcopy(osd)
    names = list(new["names"])
    gi = 3 + names.index("move_aim")                         # (the main group, the legs' door, the legs, then the named groups in order)
    grp = new["param_groups"][gi]
    part = MA.make(ck_v2["move_aim"])
    plist = [(k, v) for k, v in part.state_dict().items()]
    old = [(k, v) for k, v in plist if not k.startswith(MA.ROW_PFX)]
    add = [(k, v) for k, v in plist if k.startswith(MA.ROW_PFX)]
    assert [k for k, _ in plist] == [k for k, _ in old] + [k for k, _ in add], "the part's row weights do not come last"
    assert len(grp["params"]) == len(old), "the optimiser's group move_aim holds {} weights, the version-1 part {}".format(
        len(grp["params"]), len(old))
    for pid, (k, v) in zip(grp["params"], old):
        assert tuple(new["state"][pid]["exp_avg"].shape) == tuple(v.shape), "the moments of {} are not its shape".format(k)
    nxt = 1 + max(int(i) for g in new["param_groups"] for i in g["params"])
    out = []
    for j, (k, v) in enumerate(add):
        pid = nxt + j
        grp["params"].append(pid)
        new["state"][pid] = dict(step=torch.tensor(0.0), exp_avg=torch.zeros_like(v), exp_avg_sq=torch.zeros_like(v))
        out.append("move_aim.{} (state {}): {} at zero moments, step 0".format(k, pid, tuple(v.shape)))
    return new, out
