"""(ex_3.0_3; CLAUDE.md rules 8, 10 and 20) ex_3.0_3's start folder (teacher/train/make_start_ex303.py) holds what its maker's note says.
Feeds the decision: may ex_3.0_3 start from data/runs/start_ex303_from_30d (is his network ex_3.0_2's start with only the weapon-row readers
and the triggers' facts after the turn widened by zeros and the chooser bounded, his block carrying the run's pay and the corrected meeting
point, does he play as 3.0d's end to the bit with that point off, and does it, on, change the aim columns it is for and nothing else)?

    python -m tests.ex303.test_start_ex303 [--dst <folder>] [--frames 2000] [--maps bloodrun,campgrounds] [--no-play]

1. policy.pt: every entry but the model, the side config, the movement-and-aim config and the player block ex_3.0_2's start's to the bit;
   every weight but the seven row readers and the six trigger weights on the facts after the turn equal to the bit, and one new one, the
   chooser's bound 1.5; each widened weight its old columns in their names' places to the bit, every new column zero; the names the game's
   66 and 8; it loads strictly and through the checks' player with its side part on.
2. The block: ex_3.0_2's start's with DMG_W "rl 1.5, rg 1, lg 0, ...", RAIL_FAR_PAY 0 and LEAD_FALL true, nothing else changed; the checks' reader reads so.
3. opt.pt: ex_3.0_2's start's but for two states of zeros padded to the widened weights' shapes; the copied files its bytes; snapshots/
   holds anchor_30d_end.pt alone, the control's bytes.
4. Play with LEAD_FALL off (tests/f30/test_part_v3_replay.py --save): under 3.0d's end's own block with the side tables and the labels on,
   through the checks' player, on two maps: equal to 3.0d's end to the bit (the click trigger's forced-off frames aside, with the forcing
   off none).
5. LEAD_FALL on: the start on the even seats against 3.0d's end plays a game with it off; its actions and the networks' answers to the game are
   played again in two games, off (everything equal to the first: the replay is exact) and on. On against off, every input, side table and
   attribute of the game, every frame: what differs is the aim columns of his rocket's and plasma's rows, their raw errors, and the group
   "lead" (AIM_COLS), on his own seats, where the enemy is seen in the air; nothing else of the game."""
import argparse
import filecmp
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.rr.test_start_30drr import same  # noqa: E402


AIM_COLS = ("aim error left-right, coarse", "aim error left-right, fine", "aim error up-down, coarse", "aim error up-down, fine",
            "flight time to him now", "the floor under the meeting point", "crosshair on the point")
LEAD_FRAMES = 800
KEEP = ("wrows", "waim")                                     # (compared column by column; every other attribute whole)


def lead_child(main_root, dst, mp, mode, work):
    """(5) one game of LEAD_FRAMES frames: "record" plays it (LEAD_FALL off on every seat) and keeps what the networks gave the game; "off" and
    "on" are given the same, his seats' LEAD_FALL as named -> the frames' inputs, tables and attributes"""
    import pickle
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from tests.g30.drive import CheckGame
    from tests.replay import common as Dg
    from teacher.train import draw30
    G = CheckGame(mp, 8, 9, os.path.join(dst, "policy.pt"), os.path.join(dst, "control_30d_end.pt"))
    env = G.env
    n, his = env.n, np.arange(0, env.n, 2)
    env.set_seat_values(his, {"LEAD_FALL": mode == "on"})
    tape_p = os.path.join(work, mp + "_tape.pkl")
    tape = [] if mode == "record" else pickle.load(open(tape_p, "rb"))
    names = ("brain_in", "brain_next_in")
    real = {k: getattr(env, k) for k in names}
    frame_ = draw30.frame
    out, slow = [], set()
    if mode == "record":
        for k in names:
            setattr(env, k, lambda ans, k=k: (tape[-1].__setitem__(k, pickle.dumps(ans)), real[k](ans))[1])
    G.groups, _, G.done, G.info = G.groups, None, G.done, G.info
    for t in range(LEAD_FRAMES):
        if mode == "record":
            tape.append({})
            act = G.drv.frame(env, G.groups, done=G.done, died=G.died)
            tape[-1].update(act=act.copy(), legs_lg=np.array(env.legs_lg), fg_score=np.array(env.fg_score))
        else:                                                # (the driver's own calls into the game, with the first game's answers)
            T = tape[t]
            play = [0]

            def given(grp, env_, *a, **k):
                raise AssertionError("the networks are not asked")
            draw30.frame = given
            env.legs_prep()
            env.fg_score = T["fg_score"].copy()
            env.brain_in(pickle.loads(T["brain_in"]))
            if "brain_next_in" in T:
                env.brain_next_in(pickle.loads(T["brain_next_in"]))
            env.legs_prep()
            env.legs_lg = T["legs_lg"].copy()
            act = T["act"]
        G.groups, pay, G.done, G.info = env.step(act)
        G.died = G.seat30f.died_of(G.info)
        st = Dg.state_digest(env, slow=slow, full=(t % 100 == 0)) if t % 10 == 0 else {}
        F = env._rk_F
        out.append(dict(groups={k: np.array(v) for k, v in G.groups.items()}, pay=np.array(pay), st=st,
                        air=np.asarray(F.visible, bool)[:n] & np.asarray(env._enemy_as_seen["air"], bool)[:n],
                        **{k: np.array(getattr(env, k)) for k in KEEP},
                        **{k: np.array(getattr(env, k)) for k in ("wrows_add", "wrows_known", "waim_floor", "erows", "erows_known", "sit", "sit_known")}))
    draw30.frame = frame_
    if mode == "record":
        for k in names:
            delattr(env, k)
        pickle.dump(tape, open(tape_p, "wb"))
    pickle.dump(out, open(os.path.join(work, "{}_{}.pkl".format(mp, mode)), "wb"))


def lead_games(mp, dst):
    """(5) the three games of one map and what differs"""
    import pickle
    import tempfile
    import numpy as np
    import weapon_rows as WR
    from weapon_tables import WEAPON_ORDER
    from inputs_declared import GROUPS
    work = tempfile.mkdtemp(prefix="startex303_lead_")
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def go(mode):
        fh = open(os.path.join(work, mp + "_" + mode + ".log"), "w")
        return subprocess.Popen([sys.executable, "-m", "tests.ex303.test_start_ex303", "--dst", dst, "--lead-child", mp, mode, work], cwd=ROOT,
                                env=env_, stdout=fh, stderr=subprocess.STDOUT, creationflags=C.child_flags())
    codes = [go("record").wait()]
    ps = [go("off"), go("on")]
    codes += [p.wait() for p in ps]
    C.check(codes == [0, 0, 0], "5. {}: the three games played (logs: {})".format(mp, work))
    if codes != [0, 0, 0]:
        return
    A, B, N = (pickle.load(open(os.path.join(work, "{}_{}.pkl".format(mp, m)), "rb")) for m in ("record", "off", "on"))
    names = {g.name: [x.name for x in g.inputs] for g in GROUPS}

    def differ(X, Y):
        """{what differs: [frames, seats]}"""
        out = {}
        for t, (x, y) in enumerate(zip(X, Y)):
            for g in x["groups"]:
                d = x["groups"][g] != y["groups"][g]
                for s, j in zip(*np.nonzero(d.reshape(len(d), -1))):
                    out.setdefault(("group", g, names.get(g, {j: j})[j] if d.ndim == 2 else j), []).append((t, int(s)))
            for k, cols in (("wrows", WR.COLUMNS), ("waim", WR.AIM_RAW)):
                for s, w, j in zip(*np.nonzero(x[k] != y[k])):
                    out.setdefault((k, WEAPON_ORDER[w], cols[j]), []).append((t, int(s)))
            for k in ("wrows_add", "wrows_known", "waim_floor", "erows", "erows_known", "sit", "sit_known", "pay"):
                if not np.array_equal(x[k], y[k]):
                    out.setdefault((k,), []).append((t, -1))
            for k in set(x["st"]) | set(y["st"]):
                if x["st"].get(k) != y["st"].get(k) and "<skipped>" not in (x["st"].get(k), y["st"].get(k)):
                    out.setdefault(("attribute", k), []).append((t, -1))
        return out
    d0, d1 = differ(A, B), differ(B, N)
    LEAVE = {"events_kept", "item_rows", "_pvs_key", "_en_ways_tables", "_en_row_cache", "_en_way"}   # (held by identity: tests/f30/test_cf_identical.py)
    OWN = {"brain_in", "brain_next_in",                      # (the first game's recorders)
           "cmb_clk", "cmb_citem", "cmb_cok", "cmb_crt", "fg_F"}   # (the choosers' candidates, worked out when the driver reads them for the
    #                                                        networks (game_targets_fight.py): the second and third games do not ask the networks)
    left0 = {k: v for k, v in d0.items() if k[-1] not in LEAVE | OWN}
    C.check(not left0, "5. {}: the second game, LEAD_FALL off, is the first to the bit, {} frames (differing: {})".format(mp, len(A), list(left0)[:8]))
    intended = {k: v for k, v in d1.items() if (k[0] == "wrows" and k[1] in ("rl", "pg") and k[2] in AIM_COLS)
                or (k[0] == "waim" and k[1] in ("rl", "pg")) or k[:2] == ("group", "lead")}
    holds = {"wrows", "waim", "wr_seen", "_wr", "seat_settings", "_rk_F",   # (the attributes that hold those columns, and the setting;
             "_ws_on"}                                       # the readouts' ring of the crosshair on each weapon's point, weapon_readouts.py)
    other = {k: len(v) for k, v in d1.items() if k not in intended and not (k[0] == "attribute" and k[1] in holds | LEAVE)}
    print("      {}: on against off, columns and the seat-frames they differ on: {}".format(mp, {"{} {}".format(k[1], k[2]): len(v) for k, v in
                                                                                                  sorted(intended.items(), key=str)}))
    where = [(t, s) for v in intended.values() for t, s in v]
    bad = [(t, s) for t, s in where if s % 2 or not N[t]["air"][s]]
    ups = [k for k in intended if k[0] == "wrows" and k[2].startswith("aim error up-down")]
    C.check(not other and len(ups) == 4 and not bad and len(set(where)) >= 50, "5. {}: on, only the rocket's and plasma's aim columns, their raw errors "
            "and the group \"lead\" differ, on {} seat-frames, every one his own seat with the enemy seen in the air (elsewhere {}; other things differing: "
            "{})".format(mp, len(set(where)), len(bad), other))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_ex302_from_30d")
    ap.add_argument("--dst", default="data/runs/start_ex303_from_30d")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--lead-child", nargs=3, help="(5) the map, record / off / on, the work folder")
    o = ap.parse_args()
    main_root = C.setup()
    if o.lead_child:
        return lead_child(main_root, os.path.join(main_root, o.dst), *o.lead_child)
    import torch
    import weapon_rows as WR
    import weapon_tables as WT
    from checks import torch_seats as TS
    from teacher import policy_check as PC
    from teacher.train import make_start_ex302 as MK2
    from teacher.train import make_start_ex303 as MK
    from teacher.train import save30
    src, dst = (p if os.path.isabs(p) else os.path.join(main_root, p) for p in (o.src, o.dst))
    a = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    b = torch.load(os.path.join(dst, "policy.pt"), weights_only=False, map_location="cpu")

    # ---- 1. policy.pt
    own = ("model", "side", "move_aim", "player")
    C.check(a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k not in own),
            "1. policy.pt: every entry but {} equal to ex_3.0_2's start's ({} entries)".format(own, len(a)))
    ma_a, ma_b = dict(a["move_aim"]), dict(b["move_aim"])
    v3a, v3b = dict(ma_a.pop("v3")), dict(ma_b.pop("v3"))
    af_a, af_b = list(ma_a.pop("after")), list(ma_b.pop("after"))
    C.check(same(ma_a, ma_b) and v3a.pop("row") == 106 and v3b.pop("row") == 132 and v3b.pop("chooser_bound") == 1.5 and same(v3a, v3b)
            and af_b == list(WR.AFTER_COLUMNS) and af_b[:5] == af_a and len(af_b) == 8,
            "1. the movement-and-aim config: the row width 106 -> 132, the facts after the turn 5 -> 8, the chooser's bound 1.5, nothing else")
    sa, sb = dict(a["side"]), dict(b["side"])
    ta, tb = dict(sa.pop("tables")), dict(sb.pop("tables"))
    old, new = ta.pop("row"), tb.pop("row")
    C.check(same(sa, sb) and same(ta, tb) and list(new) == list(WR.TABLE_COLUMNS) and len(new) == 66 and set(old) <= set(new),
            "1. the side config: the row names the game's {} (the start's {} among them), nothing else changed".format(len(new), len(old)))
    ma, mb = a["model"], b["model"]
    wide = MK2.ROW_READERS + MK.AFTER_READERS
    other_bad = [k for k in ma if k not in wide and not same(ma[k], mb.get(k))]
    C.check(set(mb) - set(ma) == {"move_aim.v3.ch_bound"} and set(ma) <= set(mb) and not other_bad and float(mb["move_aim.v3.ch_bound"]) == 1.5,
            "1. every model weight but the {} widened equal to the bit ({} weights; differing {}); one new, the chooser's bound".format(
                len(wide), len(ma), other_bad))
    no, nn_ = len(old), len(new)
    to_new = [list(new).index(nm) for nm in old] + [nn_ + list(new).index(nm) for nm in old]
    for k in MK2.ROW_READERS:
        off = MK2.row_offset(k, a["side"])
        wa, wb = ma[k], mb[k]
        keep = list(range(off)) + [off + j for j in to_new] + list(range(off + 2 * nn_, wb.shape[1]))
        fresh = sorted(set(range(wb.shape[1])) - set(keep))
        C.check(len(fresh) == 2 * (nn_ - no) and torch.equal(wb[:, keep], wa) and float(wb[:, fresh].abs().max()) == 0.0,
                "1. {}: {} -> {}; its old columns in their names' places to the bit, the {} new ones zero".format(
                    k, tuple(wa.shape), tuple(wb.shape), len(fresh)))
    for k in MK.AFTER_READERS:
        wa, wb = ma[k], mb[k]
        C.check(wb.shape[-1] == wa.shape[-1] + 3 and torch.equal(wb[..., :-3], wa) and float(wb[..., -3:].abs().max()) == 0.0,
                "1. {}: {} -> {}; the rocket's three facts after the turn at zero".format(k, tuple(wa.shape), tuple(wb.shape)))
    net, _, _ = PC.load(b)
    C.check(net.plays_f30() and net.move_aim.v3.bound == 1.5,
            "1. policy.pt loads strictly into its own network (policy_check.load); its 3.0f parts play, its chooser bounded at 1.5")
    side = TS.TorchSide(os.path.join(dst, "policy.pt"))
    C.check(side.f30, "1. policy.pt plays through the checks' player (TorchSide, strict load) with its side part on")

    # ---- 2. the block
    diff = {k: (a["player"].get(k), b["player"].get(k)) for k in set(a["player"]) | set(b["player"]) if a["player"].get(k) != b["player"].get(k)}
    C.check(diff == {"DMG_W": (a["player"]["DMG_W"], MK.DMG_W), "RAIL_FAR_PAY": (None, 0.0), "LEAD_FALL": (None, True)},
            "2. the block's differences from ex_3.0_2's start's: {}".format(diff))
    _, lst = save30.statement_of(b, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(b), lst)[0])
    W = WT.weapon_weights(blk["DMG_W"])
    C.check(list(W) == [1.5, 1, 0, 1, 1, 1, 1, 1, 1] and float(blk["RAIL_FAR_PAY"]) == 0.0 and blk["NO_LG"] is False
            and blk["LEAD_FALL"] is True
            and list(WT.weapon_set(blk["UNOWNED_IN_PAY"])) == [False, False, True] + [False] * 6,
            "2. the checks' reader: DMG_W {} (the game's weapon order), RAIL_FAR_PAY {}, UNOWNED_IN_PAY {!r}, NO_LG {}, LEAD_FALL {}".format(
                list(W), blk["RAIL_FAR_PAY"], blk["UNOWNED_IN_PAY"], blk["NO_LG"], blk["LEAD_FALL"]))
    _, lst = save30.statement_of(a, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(a), lst)[0])
    C.check(float(blk["RAIL_FAR_PAY"]) == 0.2 and blk["LEAD_FALL"] is False, "2. a save made before them (ex_3.0_2's start) is read with "
            "RAIL_FAR_PAY 0.2 and LEAD_FALL false, the game it had")

    # ---- 3. the files
    oa, ob = (torch.load(os.path.join(d, "opt.pt"), weights_only=False, map_location="cpu") for d in (src, dst))
    moved = [i for i in oa["state"] if not same(oa["state"][i], ob["state"].get(i))]
    ok = all(tuple(ob["state"][i][k].shape) == tuple(oa["state"][i][k].shape)[:-1] + (oa["state"][i][k].shape[-1] + 3,)
             and float(ob["state"][i][k].abs().sum()) == 0.0 for i in moved for k in ("exp_avg", "exp_avg_sq"))
    C.check(len(moved) == 2 and ok and oa["state"].keys() == ob["state"].keys() and same(oa["param_groups"], ob["param_groups"])
            and oa["names"] == ob["names"], "3. opt.pt: ex_3.0_2's start's but for {} states of zeros, 3 wider".format(len(moved)))
    for f in MK.COPIED:
        C.check(filecmp.cmp(os.path.join(src, f), os.path.join(dst, f), shallow=False), "3. {}: ex_3.0_2's start's bytes".format(f))
    snaps = sorted(os.listdir(os.path.join(dst, "snapshots")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(dst, "snapshots", snaps[0]),
                                                          os.path.join(dst, "control_30d_end.pt"), shallow=False),
            "3. snapshots/: {} (the control's bytes)".format(snaps))

    # ---- 4. play
    if not o.no_play:
        import tempfile
        ctl = torch.load(os.path.join(dst, "control_30d_end.pt"), weights_only=False, map_location="cpu")
        cp = os.path.join(tempfile.mkdtemp(prefix="startex303_"), "policy_3_0d_block.pt")
        torch.save(dict(b, player=dict(ctl["player"], SIDE_TABLES=True, AIM_LABEL=True, LEAD_FALL=False)), cp)
        r = subprocess.run([sys.executable, "-m", "tests.f30.test_part_v3_replay", "--save", cp, "--frames", str(o.frames),
                            "--maps", o.maps], cwd=ROOT, creationflags=C.child_flags(), capture_output=True, text=True)
        print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
        C.check(r.returncode == 0, "4. tests/f30/test_part_v3_replay.py --save (the widened policy.pt, 3.0d's block, side tables and labels "
                "on, LEAD_FALL off; {} frames, {}): exit {}".format(o.frames, o.maps, r.returncode))
        for mp in o.maps.split(","):
            lead_games(mp, o.dst)
    C.finish()


if __name__ == "__main__":
    main()
