"""The body of the played-game tests (test_ranges_<map>.py set MAP and MATCHES and import this): 2,000 frames of a fixed-seed random
player on every seat, then
- every declared input stays inside its declared range (one test per input; an 'about' or 'not clipped' range asserts only the
  hard part it states) and is finite;
- the pay's books balance: on every seat-frame the pay equals the sum of its named terms (no pay without a name);
- the survey of which pay terms paid is written to $QLBOT2_NAMES_OUT/pay_terms_<map>.json when that folder is given.
Feeds: whether the declared ranges hold in play and every pay is named (CARRY_PLAN stage 7)."""
import json
import os

import pytest

from tests.names import played as P

FRAMES = 2000


@pytest.fixture(scope="module")
def run(env, request):
    out = P.play(env, FRAMES)
    dest = os.environ.get("QLBOT2_NAMES_OUT")
    if dest:
        os.makedirs(dest, exist_ok=True)
        mp = getattr(request.module, "MAP", "aerowalk")
        with open(os.path.join(dest, "pay_terms_{}.json".format(mp)), "w", encoding="utf-8") as fh:
            json.dump(dict(map=mp, frames=FRAMES, seats=int(env.n), books=out["books"], terms=out["terms"],
                           ranges={g: dict(lo=out["lo"][g].tolist(), hi=out["hi"][g].tolist()) for g in out["lo"]}),
                      fh, indent=1, sort_keys=True)
    return out


@pytest.mark.parametrize("group,k,decl", P.decl_list(), ids=lambda x: x if isinstance(x, str) else None)
def test_input_within_declared_range(run, group, k, decl):
    lo, hi = float(run["lo"][group][k]), float(run["hi"][group][k])
    assert P.within(lo, hi, decl.range), "{} / {}: seen {} to {}, declared {!r}".format(group, decl.name, lo, hi, decl.range)


def test_inputs_finite(run):
    assert run["finite"]


def test_pay_books_balance(run):
    """the pay of every seat-frame equals the sum of its named terms (to float32's rounding)"""
    assert run["books"] < 1e-5, run["books"]
