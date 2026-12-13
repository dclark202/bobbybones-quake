"""(3.0f; card 2e) "On changes nothing in the game" for the dodge's label (CLAUDE.md rule 20): its replays move his body in the engine and
load his real state back; its shells and bursts run on a copy. Feeds the decision: may the dodge run in 3.0f's game: with COUNTERFACTUALS
on (every label, the dodge's replays among them), are the game's states, actions, pay, inputs and random streams the same to the bit as
with it off?

    python -m tests.f30.test_cf_dodge_identical [--tree <a tree>] [--maps bloodrun,lostworld] [--frames 2000]

Each map: 3.0d's end playing itself (tests/f30/test_cf_identical.py's child, from the tree given: this one by default), seeded, twice in
processes of their own (below normal, no window): the name off, the name on. Every frame: every input group, the actions drawn, the pay,
the done flags, the info; every attribute of the game (771, its random streams with them) every tenth frame and on the last: equal but
the labels' own attributes. And on: the dodge's replays ran (jobs, combinations replayed), its ring exists."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.f30.test_cf_identical import compare, LEAVE, LABEL_ATTRS, BY_ID  # noqa: E402

DODGE_ATTRS = ("_cfd_dry_copy",)                             # (the dodge's own attribute on the game: the copy that changes nothing)


def child(tree, map_name, seed, frames, out_path, mode):
    """test_cf_identical.child's game and digests, and with the name on the dodge's counts (its jobs, the combinations replayed)"""
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, os.path.join(tree, "tests", "f30"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(tree, "tests", "replay", "common.py"))
    Dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Dg)
    import cf_drive
    G = cf_drive.CFGame(cf_drive.main_data(), map_name, seed, labels={"off": False, "on": True}[mode])
    env = G.env
    slow = set()
    rows = []
    counts = None
    for t in range(frames):
        r, info, a = G.step()
        cf = getattr(env, "cf", None)
        if cf is not None and getattr(cf, "dg", None) is not None and cf.dodge_cost is None:
            counts = cf.dodge_cost = {}                      # (the counts: read only by this test)
        groups = {k: Dg.digest(v) for k, v in sorted(G.groups.items())}
        st = Dg.state_digest(env, slow=slow, full=(t % 100 == 0)) if (t % 10 == 0 or t == frames - 1) else {}
        for x in LEAVE:
            st.pop(x, None)
        for x, f_ in BY_ID.items():
            if x in st and st[x] != Dg.SKIPPED and getattr(env, x, None) is not None:
                st[x] = Dg.digest(f_(getattr(env, x)))
        if st and isinstance(getattr(env, "seat_settings", None), dict):
            st["seat_settings"] = Dg.digest({k_: v_ for k_, v_ in env.seat_settings.items() if k_ != "COUNTERFACTUALS"})
        rows.append(dict(groups=groups, act=Dg.digest(a), pay=Dg.digest(r), done=Dg.digest(G.prev_done), info=Dg.digest(info), state=st))
    with open(out_path, "w") as fh:
        json.dump(dict(rows=rows, counts={k: v for k, v in (counts or {}).items()}), fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=ROOT)
    ap.add_argument("--maps", default="bloodrun,lostworld")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--child", nargs=4)
    a = ap.parse_args()
    C.setup()
    if a.child:
        tree, mp, mode, out = a.child
        child(tree, mp, a.seed, a.frames, out, mode)
        return
    work = tempfile.mkdtemp(prefix="cfd_ident_")
    for mp in a.maps.split(","):
        out = {}
        for mode in ("off", "on"):
            out[mode] = os.path.join(work, "{}_{}.json".format(mp, mode))
            p = subprocess.run([sys.executable, "-m", "tests.f30.test_cf_dodge_identical", "--frames", str(a.frames), "--seed",
                                str(a.seed), "--child", a.tree, mp, mode, out[mode]], cwd=ROOT, creationflags=C.child_flags(),
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stdout[-2000:], p.stderr[-4000:])
                C.check(False, "{} {}: the game ran".format(mp, mode))
        if not all(os.path.isfile(x) for x in out.values()):
            continue
        J = {m: json.load(open(out[m])) for m in out}
        R = {m: J[m]["rows"] for m in J}
        bad, only = compare(R["off"], R["on"], skip=LABEL_ATTRS + DODGE_ATTRS + LEAVE)
        C.check(not bad and len(R["on"]) == a.frames, "on changes nothing, {}, {} frames: every input group, action, pay, done flag, info "
                "and attribute but the labels' own equal to the name off, the random streams with them{}".format(
                    mp, len(R["on"]), "" if not bad else ": " + str(bad[:8])))
        print("      attributes only one game has (on against off):", only)
        cnt = J["on"]["counts"]
        C.check(cnt.get("jobs", 0) > 0, "on, {}: the dodge's replays ran: {} jobs, {} combinations replayed, {} seats skipped by the reach "
                "test".format(mp, cnt.get("jobs", 0), cnt.get("combos", 0), cnt.get("skipped", 0)))
    C.finish()


if __name__ == "__main__":
    main()
