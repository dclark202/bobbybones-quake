"""A played stretch of a game for the names' suite: every seat driven by a fixed-seed random player (each output drawn uniformly;
the turn and pitch toward the enemy on 70% of the frames, fire on half), the inputs' smallest and largest value per input, the
pay's books (the pay against the sum of its named terms) and which pay terms paid. And the declared ranges read as bounds."""
import math
import re

import numpy as np

from tests.names import game as T


def random_actions(env, rng):
    G = T.E()
    n = env.n
    a = np.stack([rng.integers(0, d, n) for d in G.ACTION_DIMS], 1).astype(np.int64)
    eye = env._eye(env.state)
    to = env.state[env.foe, :3] - eye
    want_y = (np.degrees(np.arctan2(to[:, 1], to[:, 0])) - env.yaw + 180) % 360 - 180
    want_p = -np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1]))) - env.pitch
    aim = rng.random(n) < 0.7
    a[:, 3] = np.where(aim, np.abs(G.TURN[None, :] - np.clip(want_y, -60, 60)[:, None]).argmin(1), a[:, 3])
    a[:, 4] = np.where(aim, np.abs(G.PITCH[None, :] - np.clip(want_p, -20, 20)[:, None]).argmin(1), a[:, 4])
    a[:, 5] = rng.random(n) < 0.5
    return a


def play(env, frames, seed=11):
    """-> dict(lo={group: [inputs]}, hi=..., finite=bool, books=largest |pay - sum of terms|, terms={term: (frames paid, sum)})"""
    G = T.E()
    rng = np.random.default_rng(seed)
    lo, hi, fin = {}, {}, True
    books = 0.0
    terms = {k: [0, 0.0] for k in G.PAY_TERMS}
    for _ in range(frames):
        o, r, d, info = env.step(random_actions(env, rng))
        for g, x in o.items():
            fin = fin and bool(np.isfinite(x).all())
            lo[g] = np.minimum(lo.get(g, x.min(0)), x.min(0))
            hi[g] = np.maximum(hi.get(g, x.max(0)), x.max(0))
        pt = info["pay_terms"]
        books = max(books, float(np.abs(pt.sum(1) - r[:len(pt)]).max()))
        for k, j in G.PT_IX.items():
            nz = np.abs(pt[:, j]) > 1e-6                    # (a mark (_ps) also catches float32 rounding: below 1e-6)
            terms[k][0] += int(nz.sum())
            terms[k][1] += float(pt[:, j].sum())
    return dict(lo=lo, hi=hi, finite=fin, books=books, terms=terms)


NUM = r"-?\d+(?:\.\d+)?"


def bounds(rng_text):
    """a declared range -> (allowed values or None, low or None, high or None, hard): hard bounds are asserted; 'about' and 'not
    clipped' ranges assert only a hard part they state ('0 to about 2': the 0)"""
    t = rng_text.strip()
    if t == "0":
        return {0.0}, None, None, True
    m = re.fullmatch(r"(-?\d+), (-?\d+) or (-?\d+)", t)
    if m:
        return {float(x) for x in m.groups()}, None, None, True
    m = re.fullmatch(r"(-?\d+) or (-?\d+)", t)
    if m:
        return {float(x) for x in m.groups()}, None, None, True
    m = re.fullmatch(r"-1, or ({0}) to ({0})".format(NUM), t)
    if m:
        return {-1.0}, float(m.group(1)), float(m.group(2)), True
    m = re.fullmatch(r"({0}) to ({0}) \(clipped at ({0})\)".format(NUM), t)
    if m:
        return None, -float(m.group(3)), float(m.group(3)), True
    m = re.fullmatch(r"({0})(?: \(lowest\))? to ({0})(?: \(highest\))?".format(NUM), t)
    if m:
        return None, float(m.group(1)), float(m.group(2)), True
    m = re.fullmatch(r"({0}) to about ({0})(?: \(not clipped\))?".format(NUM), t)
    if m:
        return None, float(m.group(1)), None, True
    m = re.fullmatch(r"up to ({0}); .*".format(NUM), t)
    if m:
        return None, None, float(m.group(1)), True
    if t.startswith("about") or "not clipped" in t:
        return None, None, None, False
    raise ValueError("a range the suite cannot read: " + t)


def within(lo_v, hi_v, rng_text, tol=1e-5):
    """is the observed [lo_v, hi_v] inside the declared range? (a set of values: lo and hi each in it, every value between is
    not seen here; the per-frame check of sets is the constructed tests')"""
    allowed, lo, hi, hard = bounds(rng_text)
    if allowed is not None and lo is None and hi is None:
        return all(any(abs(x - a) <= tol for a in allowed) for x in (lo_v, hi_v))
    ok = True
    if lo is not None:
        ok &= lo_v >= lo - tol or (allowed is not None and any(abs(lo_v - a) <= tol for a in allowed))
    if hi is not None:
        ok &= hi_v <= hi + tol
    return bool(ok)


def decl_list():
    from tests.names.game import D
    return [(g.name, k, x) for g in D.GROUPS for k, x in enumerate(g.inputs)]


def nan_free(x):
    return x if math.isfinite(x) else float("nan")
