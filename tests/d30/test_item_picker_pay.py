"""(3.0d, CARD F; CLAUDE.md rule 8) The item picker's pay: items + h2_cpay x the fight part + win_scale_items x the win part
(teacher/train/rollout30.py _item_picker_pay on the pay parts of teacher/fight22.py pay_parts), the fight part being the card's
"damage dealt and taken, frags and deaths". Feeds the decision: may 3.0d's item picker be paid his fights through h2_cpay (is the pay
line what its name says, and does the schedule move it as run.toml says)?

    python -m tests.d30.test_item_picker_pay

- the game's pay terms (game PAY_TERMS) booked as the fight part are the card's: damage dealt and taken, frags and deaths (dmg_dealt,
  dmg_taken, frag, death, deaths_other), and the high ground's (high, at 0 in 3.0c's pay); none of them in the items' or the win part;
- on 10,000 frames of random pay terms: pay_parts' items, fight and win columns are the sums of their terms (to float32);
- the item picker's pay from those columns, at h2_cpay 0, 0.1, 0.5 and 1 and win_scale_items 1 and 0.5, is items + h2_cpay x fight +
  win_scale_items x win (to 1e-6), and its fight line (b_hrc) h2_cpay x fight;
- docs/runs/3.0d/run.toml's schedule: h2_cpay 0 at run-update 0, rising by 0.1 an update, 1 from run-update 10 on."""
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

CARD_FIGHT = ("dmg_dealt", "dmg_taken", "frag", "death", "deaths_other")


def main():
    C.setup()
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    import numpy as np
    import torch
    from teacher import fight22 as F
    from teacher.train import rollout30 as R
    from teacher.train import settings30
    import game_base3 as B
    terms = list(B.PAY_TERMS)
    g = F.groups(terms)
    fight = sorted(terms[i] for i in g["fight"])
    C.check(set(CARD_FIGHT) <= set(fight) and set(fight) - set(CARD_FIGHT) <= {"high"},
            "the fight part's terms: {} (the card's: damage dealt and taken, frags, deaths)".format(fight))
    C.check(not (set(g["fight"]) & (set(g["items"]) | set(g["win"]))), "no fight term in the items' or the win part")
    rng = np.random.default_rng(5)
    n = 10_000
    pt = rng.normal(0.0, 0.05, (n, len(terms)))
    E = SimpleNamespace(PAY_TERMS=terms)
    parts = F.pay_parts(E, dict(pay_terms=pt))
    for j, k in enumerate(("items", "fight", "win")):
        want = pt[:, g[k]].sum(1).astype(np.float32)
        C.check(np.allclose(parts[:, j], want, atol=1e-6), "pay_parts' {} column is the sum of its {} terms".format(k, len(g[k])))
    pay4 = torch.from_numpy(parts)
    for cpay in (0.0, 0.1, 0.5, 1.0):
        for wsi in (1.0, 0.5):
            ctx = SimpleNamespace(a=SimpleNamespace(win_scale_items=wsi))
            rs = SimpleNamespace(h2cpg_=cpay, b_hrc=torch.zeros(1, n), b_hr=torch.zeros(1, n))
            R._item_picker_pay(ctx, rs, pay4, 0)
            want = parts[:, 0] + cpay * parts[:, 1] + wsi * parts[:, 2]
            C.check(np.allclose(rs.b_hr[0].numpy(), want, atol=1e-6) and np.allclose(rs.b_hrc[0].numpy(), cpay * parts[:, 1], atol=1e-6),
                    "h2_cpay {}, win_scale_items {}: the item picker's pay is items + h2_cpay x fight + win_scale_items x win".format(cpay, wsi))
    T = settings30.load()
    run = settings30.run_file(os.path.join(C.ROOT, "docs", "runs", "3.0d", "run.toml"), T)
    vals = [settings30.schedules_at(run, u)["h2_cpay"] for u in range(13)]
    C.check(all(abs(v - min(1.0, u / 10.0)) < 1e-12 for u, v in enumerate(vals)),
            "run.toml's h2_cpay at run-updates 0 to 12: {}".format([round(v, 3) for v in vals]))
    C.finish()


if __name__ == "__main__":
    main()
