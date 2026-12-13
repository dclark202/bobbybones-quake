"""(3.0f; card 2e) The dodge label's name test (CLAUDE.md rule 8): the played combination's replay is his real path, and its damage is the
damage he really took. Feeds the decision: may the learner (S5) move his body keys by cfd: does the replay the alternatives are judged by
reproduce what really happens when it is given what really happened?

    python -m tests.f30.test_cf_dodge [--maps bloodrun,toxicity] [--frames 2400] [--save <a save: 3.0d's end by default>]

Each map: 3.0d's end playing itself through the checks' set-up (tests/f30/cf_drive.py), seeded, COUNTERFACTUALS on, in a process of its
own (below normal, no window). The test reads the label's own record of each replayed job (cf.dodge_log: the played combination's damage
by frame and part, its path) and his state after each frame's move (the dodge's ring, ps_move: set only here). It also logs the game's
real kicks and instant hits by wrapping the game's _hit and the world's knockback calls (logging only; this game is a test's).

The played combination is held over the four frames like every alternative, and no replay has knockback (ANSWERS 8c), while his real
path has both. So each window is compared exactly where the replay must equal the truth:
  - the keys: on frames where his real body keys and walk key are still those of frame t, the replay's moves equal the game's moves;
  - his path: his whole movement state (468 bytes) after each frame's move equal to the byte, on frames before any real kick reaches
    his position (an instant hit's kick moves the same frame again, game_weapons._knock_now; every other kick, from the next frame) and
    with his keys unchanged;
  - his damage, by part and frame: the enemy's instant shots (the hits on the box at the frame's start: compared while that box is the
    replay's), the enemy's shells and his own splash (compared while his place at the frame's end is the replay's); a frame with a
    telefrag on him is not compared (the label does not count telefrags).
Counted and printed: the windows with a real kick on him and the frames left out for it; due, ok, skipped, keys not answered."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

TOL = 1e-3


def child(mp, seed, frames, out_path, save=None):
    sys.path.insert(0, os.path.join(ROOT, "tests", "f30"))
    import cf_drive
    G = cf_drive.CFGame(save or cf_drive.main_data(), mp, seed, labels=True)
    env = G.env
    import cf_dodge as D
    from cf_common import SHOT_RING
    kicks, inst_dmg, tele = {}, {}, set()
    orig_hit = env._hit

    def hit(i, v, wpn, dmg, kdir, st):
        t = env.cf.t if getattr(env, "cf", None) is not None else -1
        nonzero = bool(np.any(np.asarray(kdir) != 0))
        waiting = bool(getattr(env, "rsp_wait", np.zeros(env.n))[v] > 0)
        if not waiting:
            if not nonzero:
                tele.add((t, int(v)))
            elif int(i) != int(v):
                inst_dmg[(t, int(v))] = inst_dmg.get((t, int(v)), 0.0) + float(dmg)
            if nonzero and getattr(env, "kn_hit", None) is not None:
                kicks.setdefault(t, []).append((int(v), True))     # (moves the same frame again: _knock_now)
        return orig_hit(i, v, wpn, dmg, kdir, st)
    env._hit = hit
    w = env.w
    ow_kb, ow_kbt = w.knockback, w.knockback_t

    def kb(i, kick, knockback):
        kicks.setdefault(env.cf.t, []).append((int(i), False))
        return ow_kb(i, kick, knockback)

    def kbt(i, kick, t_):
        kicks.setdefault(env.cf.t, []).append((int(i), False))
        return ow_kbt(i, kick, t_)
    w.knockback, w.knockback_t = kb, kbt
    reach_said = {}                                          # (t0, seat) -> the reach test's answer; every seat is replayed here, so
    orig_reach = env._cfd_reach                              # a seat it would skip shows whether all its costs are equal

    def reach(i, e, t0, nc):
        reach_said[(int(t0), int(i))] = bool(orig_reach(i, e, t0, nc))
        return True
    env._cfd_reach = reach
    R = dict(jobs=0, windows_kicked=0, frames_left_for_kicks=0, frames_left_for_keys=0, frames_left_for_tele=0,
             moves_cmp=0, moves_eq=0, path_cmp=0, path_eq=0, inst_cmp=0, inst_eq=0, inst_hit=0, shell_cmp=0, shell_eq=0, shell_hit=0,
             own_cmp=0, own_eq=0, own_hit=0, bad=[], due=0, ok=0, skipped=0, keys_not=0, played_in_mask=0, ok_checked=0,
             real_inst_total=0.0, real_shell_total=0.0, real_own_total=0.0, nonzero_labels=0, would_skip=0, would_skip_equal=0,
             replayed_not_skip=0)
    seen = 0
    first_logged = None
    for t in range(frames):
        G.step()
        Cf = env.cf
        if Cf is None:
            continue
        dg = getattr(Cf, "dg", None)
        if dg is not None and dg.ps_move is None:
            dg.ps_move = np.zeros_like(dg.ps)
            Cf.dodge_log = []
            first_logged = Cf.t + 1                          # (the jobs whose frames all have ps_move)
        if dg is None or Cf.dodge_log is None:
            continue
        L = Cf.dodge_log
        while seen < len(L):
            x = L[seen]
            seen += 1
            t0, i, nc, kp = x["t0"], x["seat"], x["nc"], x["kp"]
            if t0 < first_logged:
                continue
            R["jobs"] += 1
            d0 = t0 % D.DR
            walk0 = bool(dg.walk[d0, i])
            const = []
            ok_ = True
            for j in range(nc):
                dj = (t0 + j) % D.DR
                ok_ = ok_ and int(dg.played[dj, i]) == kp and bool(dg.walk[dj, i]) == walk0
                const.append(ok_)
            first_eff = nc
            kicked = False
            for m in range(nc):
                for (v, same) in kicks.get(t0 + m, ()):
                    if v == i:
                        kicked = True
                        first_eff = min(first_eff, m if same else m + 1)
            R["windows_kicked"] += int(kicked)
            tele_at = min([m for m in range(nc) if (t0 + m, i) in tele] or [nc])
            valid_end = [j < first_eff and const[j] and j < tele_at for j in range(nc)]
            valid_inst = [(j == 0 or valid_end[j - 1]) and j < tele_at for j in range(nc)]
            for j in range(nc):
                if not (j < first_eff):
                    R["frames_left_for_kicks"] += 1
                elif not const[j]:
                    R["frames_left_for_keys"] += 1
                elif not j < tele_at:
                    R["frames_left_for_tele"] += 1
            for j in range(nc):
                dj = (t0 + j) % D.DR
                rj = (t0 + j) % SHOT_RING
                if const[j]:
                    R["moves_cmp"] += 1
                    R["moves_eq"] += int(np.array_equal(D.body_moves(D.COMBOS[kp], walk0), dg.moves[dj, i]))
                ie = inst_dmg.get((t0 + j, i), 0.0)
                re_ = float(Cf.real_e[rj, int(np.asarray(env._others_arr())[i, 0])])    # (real_e: what the enemy dealt him)
                rs = float(Cf.real_s[rj, i])
                if valid_end[j]:
                    R["path_cmp"] += 1
                    same = bool(np.array_equal(x["bytes"][j], dg.ps_move[dj, i]))
                    R["path_eq"] += int(same)
                    if not same and len(R["bad"]) < 10:
                        R["bad"].append(("path", t0, i, j))
                    sh_real = re_ - ie
                    R["shell_cmp"] += 1
                    R["shell_hit"] += int(sh_real > 0 or x["shell"][j] > 0)
                    R["real_shell_total"] += sh_real
                    eq = abs(float(x["shell"][j]) - sh_real) <= TOL
                    R["shell_eq"] += int(eq)
                    if not eq and len(R["bad"]) < 10:
                        R["bad"].append(("shell", t0, i, j, float(x["shell"][j]), sh_real))
                    R["own_cmp"] += 1
                    R["own_hit"] += int(rs > 0 or x["own"][j] > 0)
                    R["real_own_total"] += rs
                    eq = abs(float(x["own"][j]) - rs) <= TOL
                    R["own_eq"] += int(eq)
                    if not eq and len(R["bad"]) < 10:
                        R["bad"].append(("own", t0, i, j, float(x["own"][j]), rs))
                if valid_inst[j]:
                    R["inst_cmp"] += 1
                    R["inst_hit"] += int(ie > 0 or x["inst"][j] > 0)
                    R["real_inst_total"] += ie
                    eq = abs(float(x["inst"][j]) - ie) <= TOL
                    R["inst_eq"] += int(eq)
                    if not eq and len(R["bad"]) < 10:
                        R["bad"].append(("inst", t0, i, j, float(x["inst"][j]), ie))
        for k in [k for k in kicks if k < Cf.t - 16]:
            kicks.pop(k)
        for (t0_, i_) in [x for x in reach_said if x[0] <= Cf.t - 3]:
            said = reach_said.pop((t0_, i_))
            if first_logged is None or t0_ < first_logged:
                continue
            l0 = t0_ % len(Cf.cfd_ok)
            if not Cf.cfd_ok[l0, i_]:
                continue
            if said:
                R["replayed_not_skip"] += 1
            else:
                R["would_skip"] += 1
                R["would_skip_equal"] += int(not np.any(Cf.cfd[l0, i_] != 0))
    out = env.cf_take(max(first_logged, env.cf.t - 380), env.cf.t + 1)
    due, ok, skip = out["cfd_due"], out["cfd_ok"], out["cfd_skip"]
    R["due"], R["ok"], R["skipped"] = int(due.sum()), int(ok.sum()), int(skip.sum())
    R["keys_not"] = int((due & ~ok & (np.arange(due.shape[1])[None] < due.shape[1] - 3)).sum())
    pl = out["cfd_played"].astype(np.int64)
    s_, f_ = np.nonzero(ok)
    R["ok_checked"] = len(s_)
    R["played_in_mask"] = int(out["cfd_mask"][s_, f_, pl[s_, f_]].sum())
    R["nonzero_labels"] = int((np.abs(out["cfd"]).sum(2) > 0).sum())
    with open(out_path, "w") as fh:
        json.dump(R, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--save", default=None, help="a save other than 3.0d's end (3.0e's end fires more rockets)")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    C.setup()
    if a.child:
        child(a.child[0], a.seed, a.frames, a.child[1], a.save)
        return
    work = tempfile.mkdtemp(prefix="cfd_name_")
    for mp in a.maps.split(","):
        out = os.path.join(work, mp + ".json")
        p = subprocess.run([sys.executable, "-m", "tests.f30.test_cf_dodge", "--frames", str(a.frames), "--seed", str(a.seed),
                            "--child", mp, out] + (["--save", a.save] if a.save else []), cwd=ROOT, creationflags=C.child_flags(), capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-4000:])
            C.check(False, "{}: the game ran".format(mp))
            continue
        R = json.load(open(out))
        print("   {}: {} replayed jobs; due {} (the last 380 frames), ok {}, skipped by the reach test {}, keys not answered {}; "
              "windows with a real kick on him {}, frames left out for kicks {}, for changed keys {}, for a telefrag {}; labels "
              "not all zero {} (in the test every seat is replayed: the reach test's answer is only recorded)".format(mp, R["jobs"], R["due"], R["ok"], R["skipped"], R["keys_not"], R["windows_kicked"],
                                       R["frames_left_for_kicks"], R["frames_left_for_keys"], R["frames_left_for_tele"],
                                       R["nonzero_labels"]))
        print("      real damage on the compared frames: instant {:.0f}, shells {:.0f}, own splash {:.0f}".format(
            R["real_inst_total"], R["real_shell_total"], R["real_own_total"]))
        if R["bad"]:
            print("      first differences:", R["bad"])
        C.check(R["moves_cmp"] > 0 and R["moves_eq"] == R["moves_cmp"], "{}: the played combination's moves are the game's on {} of {} "
                "frames with his keys unchanged".format(mp, R["moves_eq"], R["moves_cmp"]))
        C.check(R["path_cmp"] > 0 and R["path_eq"] == R["path_cmp"], "{}: the played combination's path is his real path to the byte "
                "after each frame's move: {} of {} frames".format(mp, R["path_eq"], R["path_cmp"]))
        C.check(R["inst_eq"] == R["inst_cmp"], "{}: the enemy's instant shots on him, replay against the truth: {} of {} frames equal "
                "({} with a hit either way)".format(mp, R["inst_eq"], R["inst_cmp"], R["inst_hit"]))
        C.check(R["shell_eq"] == R["shell_cmp"], "{}: the enemy's shells on him: {} of {} frames equal ({} with damage either way)".format(
            mp, R["shell_eq"], R["shell_cmp"], R["shell_hit"]))
        C.check(R["own_eq"] == R["own_cmp"], "{}: his own splash: {} of {} frames equal ({} with damage either way)".format(
            mp, R["own_eq"], R["own_cmp"], R["own_hit"]))
        C.check(R["would_skip_equal"] == R["would_skip"], "{}: the reach test is exact: the seat-frames it would skip, replayed: every "
                "combination's cost equal on {} of {} (and {} it lets through)".format(mp, R["would_skip_equal"], R["would_skip"],
                                                                                    R["replayed_not_skip"]))
        C.check(R["played_in_mask"] == R["ok_checked"], "{}: the played combination is playable on every finished frame: {} of {}".format(
            mp, R["played_in_mask"], R["ok_checked"]))
    C.finish()


if __name__ == "__main__":
    main()
