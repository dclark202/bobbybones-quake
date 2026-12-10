"""(W-S04; CLAUDE.md rules 8 and 9) The movement network's field's nearest standing point (game/movement_nav.py NearestPoint) answers
what the pinned interpreter's game answered in training, on every platform and processor. Feeds the decision: may the server (Linux,
whose scipy loads) and training (the pinned Anaconda interpreter, whose scipy does not) share one nearest-point search, with
training's answers kept to the bit?

    python -m tests.d30.test_nearest_point [--maps a,b]

- the fused multiply-add written in numpy (_fma32) equals a * b + c computed exactly (fractions) and rounded once to float32, to the bit,
  on 40,000 random float32 triples, 20,000 of them near halfway cases;
- on each map's walking map (its points with height counted double, as the field holds them): NearestPoint's index and distance equal
  those of the search training took (the squared distance with numpy's matrix product, the code the pinned interpreter fell back to)
  to the bit, for one query at a time (2,000 queries: every point's own place, places near points, places anywhere in the map's box)
  and for batches of 2, 3, 5, 8, 17, 255, 256, 257 and all of the 7,000 at once. On the training PC's pinned interpreter that search is
  training's own; elsewhere the comparison says whether that machine's matrix product happens to agree (the server needs no BLAS);
- NavField takes its nearest points from NearestPoint, and scipy is not imported by the game's movement module."""
import argparse
import json
import os
import platform
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def exact_fma32(a, b, c):
    """a * b + c exactly, rounded once to the nearest float32 (ties to even)"""
    import numpy as np
    v = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    f = np.float32(float(v))                                 # (within a step of the answer; the neighbours decide)
    cands = [np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))]
    best = min(cands, key=lambda x: (abs(Fraction(float(x)) - v), int(np.array(x, np.float32).view(np.int32)) & 1))
    return best


def reference(pts, x):
    """the search training took: movement_nav's old fallback, verbatim"""
    import numpy as np
    x = np.asarray(x, np.float32)
    sq = (pts ** 2).sum(1)
    d2 = (x ** 2).sum(1)[:, None] - 2.0 * x @ pts.T + sq[None, :]
    k = d2.argmin(1)
    return np.sqrt(np.maximum(d2[np.arange(len(x)), k], 0.0)), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    a = ap.parse_args()
    C.setup()
    import numpy as np
    import settings
    import movement_nav as MN
    print("interpreter", platform.system(), sys.version.split()[0], "numpy", np.__version__)
    # 1. the fused multiply-add
    rng = np.random.default_rng(7)
    A = (rng.standard_normal(20000) * 10.0 ** rng.integers(-3, 4, 20000)).astype(np.float32)
    B = (rng.standard_normal(20000) * 10.0 ** rng.integers(-3, 4, 20000)).astype(np.float32)
    Cc = (rng.standard_normal(20000) * 10.0 ** rng.integers(-3, 4, 20000)).astype(np.float32)
    # near halfway: c is minus the product rounded, plus a small part, so the exact sum sits near a float32 rounding boundary
    A2 = (rng.random(20000) * 4000.0 + 1.0).astype(np.float32)
    B2 = (rng.random(20000) * 4000.0 + 1.0).astype(np.float32)
    C2 = (-(A2.astype(np.float64) * B2.astype(np.float64)) + rng.standard_normal(20000) * 1e-3).astype(np.float32)
    A, B, Cc = np.concatenate([A, A2]), np.concatenate([B, B2]), np.concatenate([Cc, C2])
    got = MN._fma32(A, B, Cc)
    want = np.array([exact_fma32(x, y, z) for x, y, z in zip(A, B, Cc)], np.float32)
    C.check(np.array_equal(got.view(np.int32), want.view(np.int32)),
            "_fma32 equals the exactly rounded a * b + c on {:,} triples ({} differ)".format(len(A), int((got != want).sum())))
    # 2. every map's points
    W = np.array([1, 1, 2.0], np.float32)
    for m in a.maps.split(","):
        nodes = np.array(json.load(open(settings.repo("data/maps/nav_{}_sim.json".format(m))))["nodes"], np.float32)
        pts = np.asarray(nodes * W, np.float32)
        NP = MN.NearestPoint(pts)
        r = np.random.default_rng(abs(hash(m)) % (2 ** 32))
        lo, hi = nodes.min(0) - 200.0, nodes.max(0) + 200.0
        Q = np.concatenate([nodes[r.choice(len(nodes), min(len(nodes), 2000), replace=False)],
                            nodes[r.integers(0, len(nodes), 2500)] + r.normal(0, 40, (2500, 3)),
                            lo + (hi - lo) * r.random((7000 - min(len(nodes), 2000) - 2500, 3))]).astype(np.float32) * W
        bad_single = 0
        for i in range(2000):
            d0, k0 = reference(pts, Q[i:i + 1])
            d1, k1 = NP.query(Q[i:i + 1])
            bad_single += int(not (np.array_equal(k0, k1) and np.array_equal(d0.view(np.int32), d1.view(np.int32))))
        bad_batch = {}
        for size in (2, 3, 5, 8, 17, 255, 256, 257, len(Q)):
            bad = 0
            for i in range(0, len(Q) - size + 1, size) if size < len(Q) else (0,):
                d0, k0 = reference(pts, Q[i:i + size])
                d1, k1 = NP.query(Q[i:i + size])
                bad += int((k0 != k1).sum() + (d0.view(np.int32) != d1.view(np.int32)).sum())
                if size <= 17 and i > 1200:
                    break
            bad_batch[size] = bad
        C.check(bad_single == 0 and not any(bad_batch.values()),
                "{}: {} points; one query at a time 2,000 queries, {} differ; batches {}".format(
                    m, len(nodes), bad_single, ", ".join("{}: {} differ".format(k, v) for k, v in bad_batch.items())))
    # 3. the field uses it, and no scipy
    src = open(MN.__file__, encoding="utf-8").read()
    C.check("NearestPoint(self.nodes[self.kd_idx]" in src and "import scipy" not in src and "from scipy" not in src,
            "NavField's nearest points come from NearestPoint; the movement module imports no scipy")
    C.finish()


if __name__ == "__main__":
    main()
