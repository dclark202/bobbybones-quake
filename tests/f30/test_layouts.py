"""(3.0f, stage S3, the review's F-04) Every network holds its own layouts, so saves of other layouts load and play side by side in one
process, and the loader still refuses what is truly outside the configuration. Feeds the decision: can the checks load 3.0f's network
beside 3.0d's end (the control), and can 3.0f's parts (stage S4) be registered without loosening the refusals?

    python -m tests.f30.test_layouts

On the CPU, seconds. In one process:
  1. 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt) and 3.0e's end (data/runs/duel_gru_3_0e/policy.pt) loaded, and a
     third network made from 3.0e's end whose tracker readout is wider (its hidden layer 320 wide, not 256: other layouts, other
     shapes) loaded beside them without a refusal; each holds its own layouts (net.layouts), its own legs guide's maps (net.ugm);
  2. each steps the same random inputs: 3.0e's end gives, to the bit, the scores and memory it gave when it was the only network
     loaded; the third network's step runs (its own wider readout) and its brain readout is 320 wide inside;
  3. the checks' player (checks/torch_seats.py TorchSide) takes each side's item picker and brain layouts from its own network;
  4. the refusals stand: a key outside the network and every part of policy_shape.PARTS refused; a key of the network missing from the
     file refused; a brain token whose width is not its own feature list's refused (check_torch); a version-2 or -3 file into a lower
     network refused; a list other than 30d, 30e, 30f refused;
  5. the movement-and-aim part's version 3 (version 2's shape and its block, stage S4a's teacher/side30f.py V3Block): its config carries
     "v3" and makes the same part again; without the block's reading layers given it adds exactly what version 2 adds with the same
     weights; a config without the block, and version 4, refused; a 3.0f save (side30f.convert_30f) is read as version 3, refused by a
     version-2 network, and a version-2 file loaded into the version-3 network plays as itself (the block out of play);
  6. list 30f: a save naming it is read as list 30e's names and widths."""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

CONTROL = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")
END_30E = os.path.join("data", "runs", "duel_gru_3_0e", "policy.pt")


def bits_equal(a, b):
    import torch
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def inputs(ck, n, seed):
    """random normalised inputs of a save's widths: x [n, inputs], h [n, 512], xl [n, 66], bt [n, token], absent [n, 17]"""
    import torch
    from teacher import torch_policy as TP
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, len(ck["input_names"]), generator=g) * 0.7).half().float()
    return (x, torch.randn(n, TP.H, generator=g) * 0.3, torch.randn(n, TP.LEGS_D, generator=g), torch.randn(n, int(ck["btoken"]["dim"]), generator=g),
            torch.rand(n, TP.N_TARGET, generator=g) < 0.2)


def step(net, args):
    import torch
    from teacher import head2 as head2_
    x, h, xl, bt, ab = args
    with torch.no_grad():
        S = head2_.State(len(x), net.layouts["H2L"], "cpu")
        lg, v, h2 = net.step(x, h, xl=xl, bt=bt, g2=S.adds(net.head2), absent=ab)
    return lg, h2


def wider_tracker(ck, hid=320, seed=5):
    """3.0e's end with its tracker readout's hidden layer hid wide (its layout's "hid" and the readout's weights, at random)"""
    import torch
    c = dict(ck)
    c["track"] = dict(ck["track"], hid=hid)
    sd = dict(ck["model"])
    g = torch.Generator().manual_seed(seed)
    inp, out = sd["track.0.weight"].shape[1], sd["track.2.weight"].shape[0]
    sd["track.0.weight"] = torch.randn(hid, inp, generator=g) * 0.05
    sd["track.0.bias"] = torch.zeros(hid)
    sd["track.2.weight"] = torch.randn(out, hid, generator=g) * 0.05
    c["model"] = sd
    return c


def part1_to_3(main_root):
    import torch
    from teacher import torch_policy as TP
    ck_e = torch.load(os.path.join(main_root, END_30E), weights_only=False, map_location="cpu")
    ck_d = torch.load(os.path.join(main_root, CONTROL), weights_only=False, map_location="cpu")
    net_e, _, _ = TP.load(ck_e)
    net_e.eval()
    args = inputs(ck_e, 6, 3)
    lg0, h0 = step(net_e, args)                              # (alone in the process)
    net_d, _, _ = TP.load(ck_d)
    ck_w = wider_tracker(ck_e)
    refused = None
    try:
        net_w, _, _ = TP.load(ck_w)
    except (ValueError, AssertionError) as e:
        refused = repr(e)
    C.check(refused is None, "1. 3.0d's end, 3.0e's end and a third network whose tracker readout is 320 wide loaded in one process: "
            "refusal {}".format(refused or "none"))
    if refused is not None:
        return None
    for n in (net_d, net_w):
        n.eval()
    hids = [int(n.layouts["TRK_L"]["hid"]) for n in (net_d, net_e, net_w)]
    own = all(a.layouts is not b.layouts and a.ugm is not b.ugm for a, b in ((net_d, net_e), (net_e, net_w), (net_d, net_w)))
    C.check(hids == [256, 256, 320] and tuple(net_w.track[0].weight.shape) == (320, 256) and own and not hasattr(TP, "TRK_L")
            and not hasattr(TP, "OBS_DIM"),
            "1. each network's own layouts: tracker readout widths {} (3.0d, 3.0e, the third), the third's first readout layer {}; "
            "layouts and guide maps each network's own: {}; no layout and no input width left on the module: {}".format(
                hids, tuple(net_w.track[0].weight.shape), own, not hasattr(TP, "TRK_L") and not hasattr(TP, "OBS_DIM")))
    lg_d, h_d = step(net_d, inputs(ck_d, 6, 3))
    lg_w, h_w = step(net_w, args)
    lg1, h1 = step(net_e, args)
    with torch.no_grad():
        o_w = net_w.track(torch.randn(6, int(ck_w["belief"]["hid"])))
        hid_w = net_w.track[1](net_w.track[0](torch.randn(6, int(ck_w["belief"]["hid"]))))
    C.check(bits_equal(lg0, lg1) and bits_equal(h0, h1) and lg_d.shape == lg0.shape and bool(torch.isfinite(lg_d).all())
            and bool(torch.isfinite(lg_w).all()) and tuple(hid_w.shape) == (6, 320) and tuple(o_w.shape) == (6, 27),
            "2. each steps in the same process: 3.0e's end's scores and memory with the other two loaded equal to the bit its own alone "
            "({} scores, {} memory numbers); 3.0d's end steps ({} finite scores); the third steps, its readout's hidden layer {} wide "
            "inside, its output {}".format(lg0.numel(), h0.numel(), int(torch.isfinite(lg_d).sum()), tuple(hid_w.shape)[1], tuple(o_w.shape)))
    from checks import torch_seats as TS
    sides = [TS.TorchSide(os.path.join(main_root, p)) for p in (CONTROL, END_30E)]
    ok = all(s.H2L is s.net.layouts["H2L"] and s.BEL_L is s.net.layouts["BEL_L"] for s in sides) and sides[0].net is not sides[1].net
    floors = [s.pull_floor for s in sides]
    C.check(ok and floors == [0.01, 0.1] and sides[0].H2L["slowplan"]["floor"] == 0.01 and sides[1].H2L["slowplan"]["floor"] == 0.1,
            "3. the checks' player loads both saves in one process, each side's item picker and brain layouts its own network's: {}; "
            "pull floors {} (each its own; the layouts' floors {}, {})".format(ok, floors, sides[0].H2L["slowplan"]["floor"],
                                                                                sides[1].H2L["slowplan"]["floor"]))
    return ck_e, ck_d, net_e, net_d


def refused(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return True
    return False


def part4(ck_e, ck_d, net_e, net_d):
    import torch
    from teacher import torch_policy as TP
    from teacher.train import save30
    sd = ck_e["model"]
    extra = dict(sd, **{"head2.newthing.weight": torch.zeros(3)})
    short = {k: v for k, v in sd.items() if k != "track.0.bias"}
    tok = dict(ck_e, btoken=dict(ck_e["btoken"], dim=70))
    lst = dict(ck_e, inputs=dict(ck_e["inputs"], list="30g"))
    r = dict(extra=refused(lambda: TP.load_net(copy.deepcopy(net_e), extra)),
             short=refused(lambda: TP.load_net(copy.deepcopy(net_e), short)),
             token=refused(lambda: TP.load(tok)) and not dict(TP.check_torch(tok))[[w for w, _ in TP.check_torch(tok) if "token" in w][0]],
             v2_into_v1=refused(lambda: TP.load_net(copy.deepcopy(net_d), sd)),
             list=refused(lambda: save30.statement_of(lst, "x")))
    keep = dict(v1_into_v2=not refused(lambda: TP.load_net(copy.deepcopy(net_e), ck_d["model"])),
                own=not refused(lambda: TP.load_net(copy.deepcopy(net_e), sd)))
    C.check(all(r.values()) and all(keep.values()),
            "4. refused: a key outside the network and PARTS, a key of the network missing, a token wider than its feature list, a "
            "version-2 file into a version-1 network, list 30g: {}; still loaded: a version-1 file into a version-2 network, its own "
            "file: {}".format(r, keep))


def part5(ck_e):
    import torch
    from teacher import side30f as SF
    from teacher import torch_policy as TP
    from teacher.train import move_aim as MA
    import weapon_rows as WR
    c2 = dict(ck_e["move_aim"])
    c3 = dict(c2, version=3, v3=SF.config_v3(SF.config(int(ck_e["btoken"]["dim"]), input_names=ck_e["input_names"])))
    p2, p3 = MA.make(c2), MA.make(c3)
    sd2 = p2.state_dict()
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for k, v in sd2.items():
            v.copy_(torch.randn(v.shape, generator=g) * 0.1)
    miss, extra = p3.load_state_dict(sd2, strict=False)
    N = 512
    z = torch.randn(N, 512, generator=g)
    p11 = MA.eleven(torch.stack([torch.randint(0, 3, (N,), generator=g), torch.randint(0, 3, (N,), generator=g),
                                 torch.randint(0, 3, (N,), generator=g), torch.randint(0, 2, (N,), generator=g)], -1))
    td, pd = torch.randn(N, generator=g) * 5, torch.randn(N, generator=g) * 3
    row, aft = torch.randn(N, WR.WIDTH, generator=g), torch.randn(N, len(c2["after"]), generator=g)
    wpn = torch.randint(0, 9, (N,), generator=g)
    with torch.no_grad():
        eq = (torch.equal(p2.keys_add(z), p3.keys_add(z)) and torch.equal(p2.aim_add(z, p11, row, wpn), p3.aim_add(z, p11, row, wpn))
              and torch.equal(p2.fire_add(z, p11, td, pd, row, wpn, aft), p3.fire_add(z, p11, td, pd, row, wpn, aft)))
    cfg_ok = p3.config() == dict(c3) and MA.make(p3.config()).config() == p3.config() and p3.reads_row and p3.v3 is not None
    bad = dict(no_block=refused(lambda: MA.make(dict(c2, version=3))), v4=refused(lambda: MA.make(dict(c2, version=4))))
    names_ok = not extra and miss and all(k.startswith(MA.V3_PFX) for k in miss)
    C.check(eq and cfg_ok and all(bad.values()) and names_ok,
            "5a. version 3 (version 2's shape and its block, teacher/side30f.py V3Block, S4a): config {} carries v3 and remakes itself: {}; "
            "without the block's reading layers given it adds what version 2 adds with the same weights to the bit ({} cases): {}; "
            "version 2's weights' names its own, the block's under {}: {}; refused: {}".format(
                sorted(p3.config()), cfg_ok, N, eq, MA.V3_PFX, names_ok, bad))
    # a 3.0f save (3.0e's end made 3.0f-shaped, side30f.convert_30f): loads; read as version 3; refused by a version-2 network; a version-2
    # file loaded into the version-3 network plays as itself (the block out of play)
    ck3 = SF.convert_30f(ck_e)
    net3, _, _ = TP.load(ck3)
    net2, _, _ = TP.load(ck_e)
    v3_read = TP.move_aim_version(ck3["model"]) == 3 and TP.move_aim_version(ck_e["model"]) == 2 and net3.f30_on and net3.move_aim.v3_on
    r3 = refused(lambda: TP.load_net(copy.deepcopy(net2), ck3["model"]))
    TP.load_net(net3, ck_e["model"])
    with torch.no_grad():
        eq3 = (torch.equal(net3.move_aim.fire_add(z, p11, td, pd, row, wpn, aft), net2.move_aim.fire_add(z, p11, td, pd, row, wpn, aft))
               and torch.equal(net3.move_aim.aim_add(z, p11, row, wpn), net2.move_aim.aim_add(z, p11, row, wpn)))
    C.check(net3.move_aim.version == 3 and eq3 and v3_read and r3 and not net3.f30_on and not net3.move_aim.v3_on,
            "5b. a 3.0f save loads with its block in play and is read as version 3: {}; refused by a version-2 network: {}; a version-2 file "
            "loaded into the version-3 network plays as itself (the block out of play, f30_on {}; its adds those of the version-2 "
            "network to the bit: {})".format(v3_read, r3, net3.f30_on, eq3))


def part6(ck_e):
    from teacher.train import save30
    ck = dict(ck_e, inputs=dict(ck_e["inputs"], list="30f"))
    st_f, lst_f = save30.statement_of(ck, "x")
    st_e, lst_e = save30.statement_of(ck_e, "x")
    C.check(lst_f == "30f" and lst_e == "30e" and list(st_f.names) == list(st_e.names),
            "6. a save naming list 30f is read as list 30f with list 30e's {} names (until stage S6 gives it its own)".format(len(st_f.names)))


def main():
    main_root = C.setup()
    import torch
    torch.set_num_threads(2)
    r = part1_to_3(main_root)
    if r is not None:
        ck_e, ck_d, net_e, net_d = r
        part4(ck_e, ck_d, net_e, net_d)
        part5(ck_e)
        part6(ck_e)
    C.finish()


if __name__ == "__main__":
    main()
