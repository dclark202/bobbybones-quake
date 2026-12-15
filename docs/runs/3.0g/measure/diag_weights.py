"""3.0g, the diagnosis after update 20 (WORKLOG W-197), item 5: how far each named layer group of his network moved from the start to
update 20 and from update 20 to update 40.

    .venv/bin/python docs/runs/3.0g/measure/diag_weights.py

Reads data/runs/start_30g_from_30d/policy.pt (the start), data/runs/duel_gru_3_0g/checks/u265/he.pt (update 20; equal weight for weight to
snapshots/snap_28818.pt) and data/runs/duel_gru_3_0g/policy.pt (update 40); opened for reading only. A group's numbers: the norm of its
weights at the start, at 20 and at 40 (all its tensors as one vector), the norm of the change start->20 and 20->40, each change over the
larger of the start's and update 20's norm (rel), and the ratio of the 20->40 change to the start->20 change. The policy's last layer
(pi, 145 rows) is split by output (SPEC.md "Outputs"). Groups starting at zero have rel over update 20's norm."""
import os

import torch

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
P0 = os.path.join(HERE, "data", "runs", "start_30g_from_30d", "policy.pt")
P20 = os.path.join(HERE, "data", "runs", "duel_gru_3_0g", "checks", "u265", "he.pt")
P40 = os.path.join(HERE, "data", "runs", "duel_gru_3_0g", "policy.pt")
DIMS = (3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3)
OUTS = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk", "zoom", "lift the mouse", "intention (target)",
        "his legs", "his way")
GROUPS = [  # (name, prefixes)
    ("aim, shared layers (move_aim.aim.*)", ("move_aim.aim.",)),
    ("aim, per-weapon: hidden's weight on the weapon row (move_aim.wrow.aim_in)", ("move_aim.wrow.aim_in",)),
    ("aim, per-weapon final layers (move_aim.wrow.aim_w, aim_b)", ("move_aim.wrow.aim_w", "move_aim.wrow.aim_b")),
    ("aim, version-3 reading layer (move_aim.v3.read_aim)", ("move_aim.v3.read_aim.",)),
    ("fire add, shared (move_aim.fire.*)", ("move_aim.fire.",)),
    ("fire add, per-weapon (move_aim.wrow.fire_*)", ("move_aim.wrow.fire_",)),
    ("click trigger (move_aim.v3.click.*)", ("move_aim.v3.click.",)),
    ("keys add (move_aim.keys.*)", ("move_aim.keys.",)),
    ("v3 reading layers keys, hold, click (move_aim.v3.read_keys/hold/click)", ("move_aim.v3.read_keys.", "move_aim.v3.read_hold.",
                                                                                 "move_aim.v3.read_click.")),
    ("weapon chooser, hidden (move_aim.v3.ch_z, ch_w, ch_read)", ("move_aim.v3.ch_z.", "move_aim.v3.ch_w.", "move_aim.v3.ch_read.")),
    ("weapon chooser, last layer (move_aim.v3.ch_out; pulled to zero)", ("move_aim.v3.ch_out.",)),
    ("old weapon scores (head2.winp, head2.wsc)", ("head2.winp.", "head2.wsc.")),
    ("item picker's target output (head2.target)", ("head2.target.",)),
    ("item picker's value (head2.v)", ("head2.v.",)),
    ("item picker, the rest (head2.inp, gru, plan*, trk, xinp)", ("head2.inp.", "head2.gru.", "head2.plan", "head2.trk.", "head2.xinp.")),
    ("his memory: gru", ("gru.",)),
    ("his memory: enc", ("enc.",)),
    ("his memory: attn", ("attn.",)),
    ("side part (side.*)", ("side.",)),
    ("his value outputs (v, v2)", ("v.", "v2.")),
    ("brain (track, trackz, belief, ahead, control)", ("track.", "trackz.", "belief.", "ahead.", "control.")),
    ("legs, legs_door, legs_gate, legs_motor", ("legs.", "legs_door.", "legs_gate.", "legs_motor.")),
    ("aux readouts (aux.*)", ("aux.",)),
]


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)["model"]


def vec(sd, keys, rows=None):
    xs = []
    for k in keys:
        t = sd[k].float()
        if rows is not None:
            t = t[rows[0]:rows[1]]
        xs.append(t.reshape(-1))
    return torch.cat(xs) if xs else torch.zeros(0)


def line(name, a, b, c):
    n0, n20, n40 = float(a.norm()), float(b.norm()), float(c.norm())
    d1, d2 = float((b - a).norm()), float((c - b).norm())
    ref = max(n0, n20, 1e-12)
    ratio = d2 / d1 if d1 > 0 else float("inf") if d2 > 0 else 0.0
    flag = " **20->40 larger**" if d2 > d1 else ""
    return "| {} | {:.4g} | {:.4g} | {:.4g} | {:.4g} | {:.4g} | {:.4f} | {:.4f} | {:.2f}{} |".format(
        name, n0, n20, n40, d1, d2, d1 / ref, d2 / ref, ratio, flag)


def main():
    s0, s20, s40 = load(P0), load(P20), load(P40)
    keys = [k for k in s0 if k in s20 and k in s40 and s0[k].is_floating_point() and s0[k].dim() > 0]
    print("| group | norm start | norm u20 | norm u40 | change start->20 | change 20->40 | rel start->20 | rel 20->40 | ratio |")
    print("|---|---|---|---|---|---|---|---|---|")
    used = set()
    for name, pfx in GROUPS:
        ks = [k for k in keys if k.startswith(pfx)]
        used.update(ks)
        if not ks:
            print("| {} | (no weights) |".format(name))
            continue
        print(line(name, vec(s0, ks), vec(s20, ks), vec(s40, ks)))
    o = 0
    for d, nm in zip(DIMS, OUTS):
        r = (o, o + d)
        ks = ["pi.weight", "pi.bias"]
        print(line("policy's last layer, {} rows {}-{} (pi)".format(nm, o, o + d - 1), vec(s0, ks, r), vec(s20, ks, r), vec(s40, ks, r)))
        o += d
    used.update(["pi.weight", "pi.bias"])
    rest = [k for k in keys if k not in used]
    if rest:
        print(line("everything else ({} tensors: {})".format(len(rest), ", ".join(sorted(set(k.split(".")[0] for k in rest)))),
                   vec(s0, rest), vec(s20, rest), vec(s40, rest)))
    # each tensor of the aim's and the chooser's and the fire's parts, by itself
    print("\n| tensor | norm start | norm u20 | norm u40 | change start->20 | change 20->40 | rel start->20 | rel 20->40 | ratio |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        if k.startswith(("move_aim.wrow.", "move_aim.v3.ch", "move_aim.fire.", "move_aim.aim.", "head2.target.", "head2.wsc.", "side.efp_out",
                         "side.mem", "v2.", "v.")):
            print(line(k, vec(s0, [k]), vec(s20, [k]), vec(s40, [k])))


if __name__ == "__main__":
    main()
