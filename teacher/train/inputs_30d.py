"""(3.0d, W-059 stage 2b edit 5) 3.0d's input list by name: 3.0c's 907 (teacher/inputs_30c.py) without the seven "ways" inputs and the
gauntlet's ammo (constant 0: deleted, CARD E), with the seven slide inputs (game/inputs_slide.py) and hearing's "trend known"
(game/hearing_trend.py), and the function that makes 3.0d's start from 3.0c's save (every column read by name).

The order, stated. 3.0c's network reads its row in three parts: the brain's first N_BRAIN columns (its belief part), the hands' encoder
the first N_HANDS, and four last columns no first layer reads (the believed place, for the trainer's guessing lesson and the rule
fade). 3.0d keeps those parts and their order:
    1. 3.0c's brain columns (its first 691) without the eight deleted (all eight lie there): 683 columns, in 3.0c's order;
    2. hearing's "trend known" (a hearing input: the brain reads it, as it reads the rest of hearing): N_BRAIN = 684;
    3. 3.0c's columns 691 to 902 (the hands' own: 212 columns), in 3.0c's order;
    4. the seven slide inputs (the hands' own): N_HANDS = 684 + 212 + 7 = 903;
    5. 3.0c's last four columns (903 to 906), unchanged in place.
907 inputs in all, as 3.0c's (8 deleted, 8 new)."""
import numpy as np

from teacher import inputs_30c as I30C

DELETED = tuple([("weapons", "ammo: gauntlet")] + [("ways", n) for n in (
    "his way: the shortest", "his way: the second", "his way: the third", "the second way: longer", "the third way: longer",
    "the second way: differs", "the third way: differs")])
TREND = ("hearing", "trend known")
SLIDE = tuple(("slide", n) for n in (
    "slide left-right: the enemy's part", "slide left-right: his own part", "slide up-down: the enemy's part",
    "slide up-down: his own part", "his sideways speed to the line", "his closing speed", "time until he lands"))
NEW = (TREND,) + SLIDE

# Three of 3.0c's inputs were misnamed (CARD E; tests/names/test_claims.py claim a): their names said "own splash included", and the
# damage book never counts his own splash. The game declares them under the corrected names; 3.0c's list (teacher/inputs_30c.py, its
# saves' "statement") keeps the old ones. List 30d reads them by the game's names.
RENAMED = {
    ("enemy", "damage he dealt since the enemy's spawn, own splash included"):
        ("enemy", "damage he dealt the enemy since the enemy's spawn"),
    ("hits", "damage dealt this frame, own splash included"):
        ("hits", "damage he dealt the enemy this frame"),
    ("what he knows of the enemy", "damage he dealt since the enemy's spawn, own splash included (second copy)"):
        ("what he knows of the enemy", "damage he dealt the enemy since the enemy's spawn (second copy)"),
}
_OLD = tuple(tuple(x) for x in I30C.STATEMENT)               # 3.0c's 907 under the names its saves hold
assert all(x in _OLD for x in RENAMED)
OLD_NOW = tuple(RENAMED.get(x, x) for x in _OLD)             # 3.0c's 907 in its order, under the names the game declares now (the eight
#                                                              DELETED: the names they had; the game no longer makes them)
assert all(x in OLD_NOW and OLD_NOW.index(x) < I30C.N_BRAIN for x in DELETED), "a deleted input outside 3.0c's brain columns"
STATEMENT = (tuple(x for x in OLD_NOW[:I30C.N_BRAIN] if x not in DELETED) + (TREND,)
             + OLD_NOW[I30C.N_BRAIN:I30C.N_HANDS] + SLIDE + OLD_NOW[I30C.N_HANDS:])
# list 30d's own names beside the declared ones, position by position (as teacher/inputs_30c.py's TEACHER_NAMES: the loader and the trainer
# read a save's input_names in them): 3.0c's own words for its inputs, the declared names for the eight new
TEACHER_NAMES = tuple(I30C.TEACHER_NAMES[OLD_NOW.index(x)] if x in OLD_NOW else x for x in STATEMENT)
N_BRAIN = I30C.N_BRAIN - len(DELETED) + 1
N_HANDS = N_BRAIN + (I30C.N_HANDS - I30C.N_BRAIN) + len(SLIDE)
OBS_DIM = len(STATEMENT)
assert OBS_DIM == 907 and N_HANDS == I30C.N_HANDS and STATEMENT[N_HANDS:] == OLD_NOW[I30C.N_HANDS:]
KEPT_30C = np.array([c for c, x in enumerate(OLD_NOW) if x not in DELETED], np.int64)   # 3.0c's columns the game still makes (899)


def old_to_new():
    """3.0c's column -> 3.0d's column (-1: deleted) [907]"""
    at = {x: k for k, x in enumerate(STATEMENT)}
    return np.array([at.get(x, -1) for x in OLD_NOW], np.int64)


_S = []


def statement():
    """3.0d's statement (made once)"""
    if not _S:
        _S.append(I30C.Statement(STATEMENT))
    return _S[0]


def flatten(groups):
    """the game's named groups -> 3.0d's 907 inputs a seat, in its order"""
    return statement().flatten(groups)


_S30C = []


def flatten_30c_kept(groups):
    """the game's named groups -> 3.0c's columns the game still makes [seats, 899] (KEPT_30C: 3.0c's 907 without the eight DELETED, in
    3.0c's order): what a replay of a 3.0c-era recording compares, column for column, with the recording's own row[:, KEPT_30C]"""
    if not _S30C:
        _S30C.append(I30C.Statement([OLD_NOW[c] for c in KEPT_30C]))
    return _S30C[0].flatten(groups)


# ---- 3.0d's start from 3.0c's save -----------------------------------------------------------------------------------------------------
# Every part of 3.0c's network that reads its normalised input row reads it by column: the hands' encoder (enc.0, the first N_HANDS), the
# brain (belief.inp, the first N_BRAIN), the attention part's tokens (attn.kinds' idx, a column -1 reads 0), the item picker (head2's
# obs_cols and wobs_cols: head2.inp and head2.winp), its tracker (head2.trk22.obs_cols: head2.trk.l1), the fight lever (fight22's
# obs_cols, its own norm, its l1), the rule fade (rule_fade.cols, .more.cols), the brain's token (btoken.seen_col). Each is carried by name.
# - A deleted column (DELETED) is removed only when its normalised value is shown to be one number on every frame (`deleted_values`, the
#   proof's): that number times its weight goes into the reader's bias (into the token's own mark for an attention token, which reads -1 =
#   0 in its place; into fight22's l1 bias after its own norm).
# - A column whose average and spread are measured anew (`measured`, here the 54 3.0a added: 3.0c holds them at 0 and 1) changes its
#   normalised value from x = (raw - m) / s to x' = (raw - m') / s'; every weight on it is multiplied by s' / s and (m' - m) / s times
#   the weight goes into the reader's bias (the token's mark), so the sums are the same to the half precision the row is rounded to.
# - The eight new columns (NEW) are read by the encoders only, at weight 0 (enc.0; belief.inp for "trend known"); their averages and
#   spreads are the measured ones.
# - A column made live in 3.0d that 3.0c held (STARTS_AT_ZERO) keeps its place and its readers but every weight on it is set to 0 (its
#   average and spread the measured ones), as the new ones.

REMEASURED = (("hearing", "coming or going"),) + OLD_NOW[840:894]
# (CARD C: "All start at zero weight") the inputs 3.0d makes live that 3.0c's list already held: their column was 0 on every frame in
# 3.0c's game (tests/known_faults.py "coming or going constant 0"), so 3.0c's weights on it were never learnt from it. The conversion
# sets every reader's weights on such a column to 0 (the hands' encoder, the brain, an attention token; the item picker, its tracker
# and the fight lever do not read it, asserted), as the eight NEW columns; its average and spread are the measured ones.
STARTS_AT_ZERO = (("hearing", "coming or going"),)
CARD_C = NEW + STARTS_AT_ZERO                                # (every input of the card's C: the columns a built start holds at 0)
# (made live in 3.0d: its 0.0 and 0.68 in 3.0c's save were not of a live input; and the 54 3.0a added, held at 0 and 1 in 3.0c's save:
# its inputs "b24h", 840 to 893: the sight rays, close walls and cover, and the splash places)


def measured_from_declarations():
    """{(group, input): (average, spread)} as game/inputs_declared.py declares them, for the new inputs and the ones measured anew
    (tests/d30/measure_new_inputs.py --write puts them there)"""
    import inputs_declared as D
    out = {}
    for g in D.GROUPS:
        for x in g.inputs:
            if (g.name, x.name) in NEW + REMEASURED:
                assert x.mean is not None and x.spread is not None, "not measured: {} / {}".format(g.name, x.name)
                out[(g.name, x.name)] = (float(x.mean), float(x.spread))
    assert len(out) == len(NEW) + len(REMEASURED)
    return out


def _sd(var):
    return np.sqrt(np.asarray(var, np.float64) + 1e-8)      # (the trainer's norm(): (o - mean) / sqrt(var + 1e-8))


def start_from_30c(ck, measured, deleted_values, keep=()):
    """3.0c's checkpoint dict -> 3.0d's (a new dict; ck is not changed). measured: {(group, input): (mean, spread)} for the new inputs and
    the inputs whose average is measured anew; deleted_values: {(group, input): its normalised value, one number on every frame} for each
    deleted input (the proof shows it); keep: the inputs measured anew whose save averages stay 3.0c's (their measured spread would put
    values past the normaliser's clip of 10 that 3.0c's did not: the network could not be the same on those frames). -> (new
    checkpoint, a report of what was moved)"""
    import copy
    import torch
    M = old_to_new()
    old_names = list(OLD_NOW)
    assert len(ck["obs_mean"]) == len(old_names) == 907
    for x in DELETED:
        assert x in deleted_values, "no number shown for the deleted input {}".format(x)
    for x in NEW:
        assert x in measured, "no average and spread measured for the new input {}".format(x)
    new = copy.deepcopy({k: v for k, v in ck.items() if k != "model"})
    sd = {k: (v.clone() if hasattr(v, "clone") else copy.deepcopy(v)) for k, v in ck["model"].items()}
    m_old, s_old = np.asarray(ck["obs_mean"], np.float64), _sd(ck["obs_var"])
    m_new, v_new = np.zeros(907), np.ones(907)
    for c in range(907):
        if M[c] >= 0:
            m_new[M[c]], v_new[M[c]] = m_old[c], np.asarray(ck["obs_var"], np.float64)[c]
    for x, (mu, spread) in measured.items():
        if tuple(x) in set(tuple(y) for y in keep):
            continue
        k = STATEMENT.index(tuple(x))
        m_new[k], v_new[k] = float(mu), max(float(spread) ** 2 - 1e-8, 0.0) if spread > 0 else 1.0
    s_new = _sd(v_new)
    # per 3.0c column: its scale a and offset b (x_old = a x_new + b); a deleted column's value d (x_old = d always)
    a = np.ones(907)
    b = np.zeros(907)
    d = np.zeros(907)
    for c in range(907):
        if M[c] >= 0:
            a[c] = s_new[M[c]] / s_old[c]
            b[c] = (m_new[M[c]] - m_old[c]) / s_old[c]
        else:
            d[c] = float(deleted_values[old_names[c]])
    for x in STARTS_AT_ZERO:                                 # (CARD C) an input made live: its old weights were never learnt; every
        c = old_names.index(x)                               # reader's weights on it start at 0 (scale 0, nothing into a bias)
        a[c], b[c] = 0.0, 0.0
    rep = dict(kept=[tuple(y) for y in keep], rescaled=[old_names[c] for c in range(907) if M[c] >= 0 and (a[c] != 1.0 or b[c] != 0.0)
                                                         and old_names[c] not in STARTS_AT_ZERO],
               deleted=[old_names[c] for c in range(907) if M[c] < 0], new=list(NEW), zeroed=list(STARTS_AT_ZERO), moved=[])

    def T(x_):
        return torch.as_tensor(x_, dtype=torch.float64)

    def linear(wk, bk, cols_old, n_new_cols, cols_new):
        """a Linear reading 3.0c's columns cols_old (its input j reads column cols_old[j]) -> it reads 3.0d's cols_new (j' reads column
        cols_new[j']); n_new_cols its new width"""
        W, B = sd[wk].double(), sd[bk].double()
        W2 = torch.zeros(W.shape[0], n_new_cols, dtype=torch.float64)
        B2 = B.clone()
        pos = {c: j for j, c in enumerate(cols_new)}
        for j, c in enumerate(cols_old):
            if M[c] < 0:
                B2 += W[:, j] * d[c]
            else:
                W2[:, pos[int(M[c])]] = W[:, j] * a[c]
                B2 += W[:, j] * b[c]
        sd[wk] = W2.to(sd[wk].dtype)
        sd[bk] = B2.to(sd[bk].dtype)
        rep["moved"].append("{}: {} -> {} columns".format(wk, len(cols_old), n_new_cols))

    # the hands' encoder and the brain: their first columns
    linear("enc.0.weight", "enc.0.bias", list(range(I30C.N_HANDS)), N_HANDS, list(range(N_HANDS)))
    linear("belief.inp.weight", "belief.inp.bias", list(range(I30C.N_BRAIN)), N_BRAIN, list(range(N_BRAIN)))
    new["belief"]["obs_dim"] = N_BRAIN
    # the attention part: each token's columns by name; a deleted one reads -1 (0) and its constant goes into the token's mark
    att = new["attn"]
    mark = sd["attn.mark"].double()
    tok = 0
    for i, k in enumerate(att["kinds"]):
        Wk = sd["attn.emb.{}.weight".format(i)].double()
        rows = [list(r) for r in k["idx"]]
        scale = None
        for r in rows:
            sc = np.array([a[c] if (c >= 0 and M[c] >= 0) else 1.0 for c in r])
            if scale is None:
                scale = sc
            assert np.allclose(scale, sc), "a kind's tokens share their weights over columns of different scales: " + k["name"]
        for r in rows:
            for j, c in enumerate(r):
                if c < 0:
                    continue
                mark[tok] += Wk[:, j] * (d[c] if M[c] < 0 else b[c])
            tok += 1
        sd["attn.emb.{}.weight".format(i)] = (Wk * T(scale)[None, :]).to(sd["attn.emb.{}.weight".format(i)].dtype)
        k["idx"] = [[int(M[c]) if c >= 0 else -1 for c in r] for r in rows]
    sd["attn.mark"] = mark.to(sd["attn.mark"].dtype)
    att["obs_dim"] = OBS_DIM
    # the item picker: head2.inp's obs part and head2.winp's wobs part (each where the save has it: an anchor of an older run may lack
    # the item picker, its weapon part, its tracker or the fight lever, which the trainer plays at zero: load_net)
    h2 = new.get("head2") or {}
    if "head2.inp.weight" in sd:
        PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")
        off = sum(int(h2["widths"].get(p, 0)) for p in PARTS[:PARTS.index("obs")])
        oc = [int(c) for c in h2["obs_cols"]]
        oc_new = [int(M[c]) for c in oc if M[c] >= 0]
        W = sd["head2.inp.weight"]
        n_in = W.shape[1]
        keep = list(range(off)) + [off + j for j, c in enumerate(oc) if M[c] >= 0] + list(range(off + len(oc), n_in))
        sd["head2.inp.bias"] = (sd["head2.inp.bias"].double() + sum((W[:, off + j].double() * d[c] for j, c in enumerate(oc) if M[c] < 0),
                                                                    torch.zeros(W.shape[0], dtype=torch.float64))).to(W.dtype)
        sc = torch.ones(n_in, dtype=torch.float64)
        bb = torch.zeros(W.shape[0], dtype=torch.float64)
        for j, c in enumerate(oc):
            if M[c] >= 0:
                sc[off + j] = a[c]
                bb += W[:, off + j].double() * b[c]
        sd["head2.inp.bias"] = (sd["head2.inp.bias"].double() + bb).to(W.dtype)
        sd["head2.inp.weight"] = (W.double() * sc[None, :])[:, keep].to(W.dtype)
        h2["obs_cols"], h2["widths"]["obs"] = oc_new, len(oc_new)
        rep["moved"].append("head2.inp: obs part {} -> {} columns".format(len(oc), len(oc_new)))
    if "head2.winp.weight" in sd:
        wc = [int(c) for c in h2["wobs_cols"]]
        assert all(M[c] >= 0 for c in wc), "the weapon part reads a deleted input"
        Ww = sd["head2.winp.weight"].double()
        sd["head2.winp.bias"] = (sd["head2.winp.bias"].double() + sum((Ww[:, j] * b[c] for j, c in enumerate(wc)),
                                                                      torch.zeros(Ww.shape[0], dtype=torch.float64))).to(sd["head2.winp.bias"].dtype)
        sd["head2.winp.weight"] = (Ww * T([a[c] for c in wc])[None, :]).to(sd["head2.winp.weight"].dtype)
        h2["wobs_cols"] = [int(M[c]) for c in wc]
    # its tracker: head2.trk.l1 reads [brain (bel), obs_cols]
    if "head2.trk.l1.weight" in sd:
        tk = h2["trk22"]
        oc = [int(c) for c in tk["obs_cols"]]
        off = int(tk["bel"])
        W = sd["head2.trk.l1.weight"].double()
        B = sd["head2.trk.l1.bias"].double()
        for j, c in enumerate(oc):
            B = B + W[:, off + j] * (d[c] if M[c] < 0 else b[c])
        sc = torch.ones(W.shape[1], dtype=torch.float64)
        for j, c in enumerate(oc):
            if M[c] >= 0:
                sc[off + j] = a[c]
        keep = list(range(off)) + [off + j for j, c in enumerate(oc) if M[c] >= 0] + list(range(off + len(oc), W.shape[1]))
        sd["head2.trk.l1.weight"] = (W * sc[None, :])[:, keep].to(sd["head2.trk.l1.weight"].dtype)
        sd["head2.trk.l1.bias"] = B.to(sd["head2.trk.l1.bias"].dtype)
        names_ = list(tk.get("obs_names") or [])
        tk["obs_cols"] = [int(M[c]) for c in oc if M[c] >= 0]
        if names_:
            tk["obs_names"] = [nm for nm, c in zip(names_, oc) if M[c] >= 0]
        tk["width"] = int(tk["width"]) - sum(1 for c in oc if M[c] < 0)
        rep["moved"].append("head2.trk.l1: obs part {} -> {} columns".format(len(oc), len(tk["obs_cols"])))
    # the fight lever: l1 reads its own norm of [brain, trk, obs_cols, ...]
    if (new.get("fight22") or {}).get("model") is not None:
        fl = new["fight22"]["layout"]
        fm = new["fight22"]["model"]
        parts = [list(p) for p in fl["parts"]]
        off = 0
        for p, w in parts:
            if p == "obs":
                break
            off += int(w)
        oc = [int(c) for c in fl["obs_cols"]]
        mean_f, sd_f = np.asarray(fl["norm"]["mean"], np.float64), np.asarray(fl["norm"]["sd"], np.float64)
        W = torch.as_tensor(np.asarray(fm["l1.weight"].float() if hasattr(fm["l1.weight"], "float") else fm["l1.weight"]), dtype=torch.float64)
        B = torch.as_tensor(np.asarray(fm["l1.bias"].float() if hasattr(fm["l1.bias"], "float") else fm["l1.bias"]), dtype=torch.float64)
        from teacher import fightnet as _FN
        for j, c in enumerate(oc):
            f = off + j
            if M[c] < 0:                                         # (its feature is the deleted value d through the lever's own norm, one number)
                z = np.float32(np.clip((np.float32(d[c]) - np.float32(mean_f[f])) / np.float32(sd_f[f]), -_FN.IN_CLIP, _FN.IN_CLIP))
                B = B + W[:, f] * float(np.float16(z))
            else:                                                # (x_old = a x' + b: its norm's mean and spread follow)
                assert a[c] != 0.0, "the fight lever reads an input that starts at zero weight: {}".format(old_names[c])
                mean_f[f] = (mean_f[f] - b[c]) / a[c]
                sd_f[f] = sd_f[f] / a[c]
        keepf = [f for f in range(W.shape[1]) if not (off <= f < off + len(oc) and M[oc[f - off]] < 0)]
        dt = fm["l1.weight"].dtype
        fm["l1.weight"] = W[:, keepf].to(dt)
        fm["l1.bias"] = B.to(fm["l1.bias"].dtype)
        fl["norm"]["mean"] = [float(mean_f[f]) for f in keepf]
        fl["norm"]["sd"] = [float(sd_f[f]) for f in keepf]
        if fl["norm"].get("const"):
            fl["norm"]["const"] = [x for x in fl["norm"]["const"] if not (str(x).startswith("obs ") and M[int(str(x)[4:])] < 0)]
        names_ = list(fl.get("obs_names") or [])
        fl["obs_cols"] = [int(M[c]) for c in oc if M[c] >= 0]
        if names_:
            fl["obs_names"] = [str(int(M[int(nm)])) if str(nm).isdigit() else nm for nm, c in zip(names_, oc) if M[c] >= 0]
        fl["parts"] = [[p, (len(fl["obs_cols"]) if p == "obs" else int(w))] for p, w in parts]
        fl["width"] = int(fl["width"]) - sum(1 for c in oc if M[c] < 0)
        rep["moved"].append("fight22.l1: obs part {} -> {} columns".format(len(oc), len(fl["obs_cols"])))
    # the rule fade's columns, the brain's token's column, the input ranges
    rf = new.get("rule_fade")
    if rf:
        rf["cols"] = [int(M[c]) for c in rf["cols"]]
        if rf.get("more") and rf["more"].get("cols"):
            assert all(M[c] >= 0 for c in rf["more"]["cols"])
            rf["more"]["cols"] = [int(M[c]) for c in rf["more"]["cols"]]
    if (new.get("btoken") or {}).get("seen_col") is not None:
        new["btoken"]["seen_col"] = int(M[int(new["btoken"]["seen_col"])])
    inp = new["inputs"]
    for k in ("dodge", "ahead", "timers", "b24h", "fingers"):
        if isinstance(inp.get(k), (list, tuple)) and len(inp[k]) == 2:
            lo, hi = int(inp[k][0]), int(inp[k][1])
            assert all(M[c] >= 0 for c in range(lo, hi)) and M[hi - 1] - M[lo] == hi - 1 - lo
            inp[k] = [int(M[lo]), int(M[hi - 1]) + 1]
    inp.update(list="30d", n=OBS_DIM, n_brain=N_BRAIN, n_hands=N_HANDS,
               measured_30d=dict(inputs=[list(x) for x in measured], deleted=[list(x) for x in DELETED]))
    new["input_names"] = [list(x) for x in TEACHER_NAMES]
    new["statement"] = [list(x) for x in STATEMENT]
    new["obs_mean"], new["obs_var"], new["obs_dim"] = m_new, v_new, OBS_DIM
    new["model"] = sd
    return new, rep


def opt_from_30c(osd, ck_old, ck_new, trk=False):
    """3.0c's optimiser state (opt.pt; trk: the tracker's own, the checkpoint's trk22_opt) -> 3.0d's: the moments of every weight whose
    shape changed or whose columns moved, carried column by column (a deleted column's dropped, a new column's 0); a rescaled column's
    moments are carried as they were (not exact: its gradient's scale changes by about its factor). The weights are found by their
    shape, which must be one weight's alone. -> (new state, the weights moved)"""
    import copy
    import torch
    M = old_to_new()
    new = copy.deepcopy(osd)
    o_sd, n_sd = ck_old["model"], ck_new["model"]
    jobs = []
    if trk:
        jobs.append(("head2.trk.l1.weight", tuple(o_sd["head2.trk.l1.weight"].shape)))
    for key in (() if trk else ("enc.0.weight", "belief.inp.weight", "head2.inp.weight")):     # (head2.trk.l1's: in the tracker's own, trk=True)
        jobs.append((key, tuple(o_sd[key].shape)))
    shapes = {}
    for i, st in new["state"].items():
        if "exp_avg" in st:
            shapes.setdefault(tuple(st["exp_avg"].shape), []).append(i)
    moved = []

    def colmap(key):
        """for the weight key: 3.0d's column j' -> 3.0c's column (-1: new)"""
        if key == "enc.0.weight":
            back = {int(M[c]): c for c in range(I30C.N_HANDS) if M[c] >= 0}
            return [back.get(j, -1) for j in range(N_HANDS)]
        if key == "belief.inp.weight":
            back = {int(M[c]): c for c in range(I30C.N_BRAIN) if M[c] >= 0}
            return [back.get(j, -1) for j in range(N_BRAIN)]
        h2o = ck_old["head2"]
        if key == "head2.inp.weight":
            PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")
            off = sum(int(h2o["widths"].get(p, 0)) for p in PARTS[:PARTS.index("obs")])
            oc = h2o["obs_cols"]
            n = o_sd[key].shape[1]
            return list(range(off)) + [off + j for j, c in enumerate(oc) if M[c] >= 0] + list(range(off + len(oc), n))
        oc = h2o["trk22"]["obs_cols"]
        off = int(h2o["trk22"]["bel"])
        n = o_sd[key].shape[1]
        return list(range(off)) + [off + j for j, c in enumerate(oc) if M[c] >= 0] + list(range(off + len(oc), n))
    for key, shp in jobs:
        ids = shapes.get(shp, [])
        assert len(ids) == 1, "the optimiser holds {} weights of {}'s shape {}".format(len(ids), key, shp)
        st = new["state"][ids[0]]
        cm = colmap(key)
        for mk in ("exp_avg", "exp_avg_sq"):
            m_ = st[mk]
            out = torch.zeros(m_.shape[0], len(cm), dtype=m_.dtype)
            for j, c in enumerate(cm):
                if c >= 0:
                    out[:, j] = m_[:, c]
            st[mk] = out
        assert tuple(st["exp_avg"].shape) == tuple(n_sd[key].shape)
        moved.append("{} (state {}): {} -> {}".format(key, ids[0], shp, tuple(n_sd[key].shape)))
    return new, moved


def fight_opt_from_30c(ck_old, ck_new):
    """the fight lever's own optimiser (the checkpoint's fight22.opt): l1's moments column by column, as its weight moved"""
    import copy
    M = old_to_new()
    fo = copy.deepcopy(ck_old["fight22"]["opt"])
    fl = ck_old["fight22"]["layout"]
    off = 0
    for p, w in fl["parts"]:
        if p == "obs":
            break
        off += int(w)
    oc = fl["obs_cols"]
    n = int(fl["width"])
    keepf = [f for f in range(n) if not (off <= f < off + len(oc) and M[oc[f - off]] < 0)]
    st = fo["state"][0]
    assert tuple(st["exp_avg"].shape) == (int(fl["hid"]), n)
    for mk in ("exp_avg", "exp_avg_sq"):
        st[mk] = st[mk][:, keepf].clone()
    return fo
