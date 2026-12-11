"""(3.0d, CARD C: "All start at zero weight"; CLAUDE.md rule 8) Every input of the card's C (teacher/train/inputs_30d.py CARD_C: the eight
new columns, "trend known" and the seven slide inputs, and "coming or going", made live in 3.0d on a column 3.0c held at 0) is read with
weight exactly 0 by every part of a built start that reads the input row. Feeds the decision: may 3.0d start from this save (do the
card's new inputs start silent)?

    python -m tests.d30.test_start_card_c [<policy.pt> ...]

Default: the start's learner, data/runs/start_30d_from_30c/policy.pt (of the main checkout). For each save and each CARD_C input, at its
column in list 30d: the hands' encoder's first layer (enc.0) and the brain's (belief.inp) where they read that column; every attention
token that reads it (its kind's embedding column at the token's place); and that the item picker (head2 obs_cols, wobs_cols), its
tracker (trk22 obs_cols) and the fight lever (fight22 obs_cols) do not read it. Also: the save reads 907 inputs, list 30d, and its
average and spread for each CARD_C input are the declared (measured) ones."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def check_save(path):
    import numpy as np
    import torch
    from teacher.train import inputs_30d as I
    ck = torch.load(path, weights_only=False, map_location="cpu")
    name = os.path.basename(path)
    st = [tuple(x) for x in ck["statement"]]
    C.check(st == list(I.STATEMENT) and int(ck["obs_dim"]) == 907 and (ck.get("inputs") or {}).get("list") == "30d",
            "{}: list 30d's 907 inputs in order".format(name))
    sd = ck["model"]
    meas = I.measured_from_declarations()
    for x in I.CARD_C:
        k = st.index(x)
        enc = sd["enc.0.weight"]
        bel = sd["belief.inp.weight"]
        e_ = float(enc[:, k].abs().max()) if k < enc.shape[1] else None
        b_ = float(bel[:, k].abs().max()) if k < bel.shape[1] else None
        att = []
        for i, kind in enumerate(ck["attn"]["kinds"]):
            for r in kind["idx"]:
                if k in r:
                    att.append(float(sd["attn.emb.{}.weight".format(i)][:, list(r).index(k)].abs().max()))
        h2 = ck.get("head2") or {}
        others = [k in [int(c) for c in h2.get("obs_cols", [])], k in [int(c) for c in h2.get("wobs_cols", [])],
                  k in [int(c) for c in (h2.get("trk22") or {}).get("obs_cols", [])],
                  k in [int(c) for c in ((ck.get("fight22") or {}).get("layout") or {}).get("obs_cols", [])]]
        mu, spread = meas[x]
        C.check(e_ in (None, 0.0) and b_ in (None, 0.0) and all(a == 0.0 for a in att) and not any(others),
                "{}: {} / {} (column {}): largest weight on it: hands' encoder {}, brain {}, attention tokens {}; read by the item picker, "
                "its weapon part, its tracker, the fight lever: {}".format(name, x[0], x[1], k, e_, b_, att, others))
        C.check(abs(float(ck["obs_mean"][k]) - mu) < 1e-6 and abs(float(np.sqrt(ck["obs_var"][k] + 1e-8)) - spread) < 1e-4,
                "{}: {} / {}: average {:.6g} and spread {:.6g} the declared {:.6g}, {:.6g}".format(
                    name, x[0], x[1], float(ck["obs_mean"][k]), float(np.sqrt(ck["obs_var"][k] + 1e-8)), mu, spread))


def main():
    root = C.setup()
    paths = sys.argv[1:] or [os.path.join(root, "data", "runs", "start_30d_from_30c", "policy.pt")]
    for p in paths:
        check_save(p)
    C.finish()


if __name__ == "__main__":
    main()
