"""(3.0d, W-059 stage 2c) The edit that makes the trainer's rollout call teacher/train/draw30.py instead of its inline lines, as exact text
(EDITS: each an original block of trainer30.py at 8c7fb26, found whole and once, and its replacement), and a run of the trainer with the
edit applied to a copy of it, so the rollout with the module can be compared with the rollout as written (compare.py on the two probes).

    python draw30_swap.py <run_here.py's arguments, --probe among them>          (the copy's trainer gets EDITS, then the probe's lines)
    python draw30_swap.py --print                                                 (the edit as a list: line numbers at 8c7fb26 and text)

The probe's line on the dice's steps (patch.py's feed, the QLBOT2_FEED replay) sits inside the replaced lines; it is not patched here (its
environment is unset in this proof: it would return the dice's steps as they are)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

E_IMPORT = ("    from teacher.train import move_aim as MA_                # (3.0d, B) the movement-and-aim part\n",
            "    from teacher.train import move_aim as MA_                # (3.0d, B) the movement-and-aim part\n"
            "    from teacher.train import draw30 as DRAW30_              # (3.0d) the frame's draw: one body for the rollout and the checks\n")

E_COUPLE = ('''    def fire_couple(f0, p0, p1, u):
        """(3.0d, B3) fire drawn from its final odds p1 given the draw f0 made from its odds before the part's add p0 (the maximal coupling:
        f0 is kept wherever it can be; where the odds rose a "hold" becomes "fire" with chance (p1 - p0) / (1 - p0), where they fell a "fire"
        becomes "hold" with chance (p0 - p1) / p0; u a uniform per seat). An exact draw from p1; f0 itself wherever p1 equals p0"""
        up_ = (f0 == 0) & (p1 > p0) & (u < (p1 - p0) / (1.0 - p0).clamp(min=1e-300))
        dn_ = (f0 == 1) & (p1 < p0) & (u < (p0 - p1) / p0.clamp(min=1e-300))
        return torch.where(up_, torch.ones_like(f0), torch.where(dn_, torch.zeros_like(f0), f0))

''', "")

E_ALL = ("        TMU_ = None                                                      # ... his turn odds' average of the frame before, and its lean\n",
         "        TMU_ = None                                                      # ... his turn odds' average of the frame before, and its lean\n"
         "        ALLN_ = torch.arange(N, device=dev)                              # (3.0d, the frame's draw) both networks on every seat, in order\n"
         "        ALLT_ = torch.ones(N, dtype=torch.bool, device=dev)\n")


def _orig_draw():
    """lines 4642-4722 of trainer30.py at 8c7fb26 (read from git: the text this edit replaces)"""
    import subprocess
    src = subprocess.run(["git", "-C", HERE, "show", "8c7fb26:teacher/train/trainer30.py"], capture_output=True, text=True, encoding="utf-8",
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    return "\n".join(src.split("\n")[4641:4722]) + "\n"


def _league(orig):
    """the league's lines kept as they are (4663-4680 at 8c7fb26: its pull, its lever reading, its lever's add)"""
    L = orig.split("\n")
    return "\n".join(L[4662 - 4641:4680 - 4641]) + "\n"


def draw_new(orig):
    return ('''                NRH_[0] = None   # (2.3c) the intention's distribution over the 17 and the rows (at share 0
                #                                                      the 17's alone: a draw from the list with the rows at -inf is not the same
                #                                                      draw under one seed, near_ident.py; the log-probabilities are, to the bit)
                assert not ORDER and not HEADL, "the frame's draw (teacher/train/draw30.py) is 3.0c's network's: no ordered outputs, no v0.4 head"
                if has_snaps:                                            # the league file's network on every seat (it plays the league's seats)
                    lo, _, h_opp = onet.step(x, h_opp, xl=xlu_o_, bt=bt_t, g2=H2O.adds(onet.head2) if (H2 and onet.h2_open) else None)
''' + _league(orig) + '''                # (3.0d, DETAILS 2 steps 2 to 5: teacher/train/draw30.py, the one draw of the rollout and the checks) each network's part adds to
                # its keys' scores, every output drawn (his network on every seat, then the league file's), the keys that will play, the part's
                # add to turn and pitch, turn and pitch through the dice with a memory (his seats at the schedule's memory, a league file's at its
                # own), the part's add to fire and fire from its final odds; his log-probabilities of his own draws under his final odds (on a
                # league seat his own draws, as before: weightless there)
                G30_ = [DRAW30_.Group(logits, net.zl, net.move_aim if MA_ON else None, ALLN_, ~snap_players if has_snaps else ALLT_, DR_[0])]
                if has_snaps:
                    G30_.append(DRAW30_.Group(lo, onet.zl, onet.move_aim if MA_ON else None, ALLN_, snap_players, DR_[1]))
                D30O_ = DRAW30_.frame(G30_, FING_, np.asarray(FING_.script) == 0, DZ_, DRES_, DGEN, TURN_T, PITCH_T)
                act, DZ_ = D30O_["act"], D30O_["lean"]
                if MA_ON:
                    b_kp[t] = torch.from_numpy(D30O_["keys"]).to(device=dev, dtype=torch.int8)
                logits, ds, lps = G30_[0].logits, G30_[0].ds, G30_[0].lps
                if has_snaps:
                    lo = G30_[1].logits
''')


def edits():
    orig = _orig_draw()
    return [("the imports (line 583)", E_IMPORT), ("fire_couple (lines 3941-3947): now draw30.fire_couple", E_COUPLE),
            ("the rollout's start (after line 4412)", E_ALL), ("the frame's draw (lines 4642-4722)", (orig, draw_new(orig)))]


def apply(path):
    s = open(path, encoding="utf-8").read()
    for nm, (old, new) in edits():
        if s.count(old) != 1:
            raise SystemExit("draw30_swap: {}: the original text occurs {} times".format(nm, s.count(old)))
        s = s.replace(old, new)
        print("applied:", nm)
    open(path, "w", encoding="utf-8", newline="\n").write(s)


def main():
    sys.path.insert(0, HERE)
    if "--print" in sys.argv:
        for nm, (old, new) in edits():
            print("=" * 20, nm, "\n--- old\n" + old + "--- new\n" + new)
        return
    import patch
    import run_here
    orig = patch.patch

    def swapped(path):
        apply(path)
        keep = patch.ANCHORS
        patch.ANCHORS = tuple(x for x in keep if "_W45.feed(" not in x[1])
        try:
            orig(path)
        finally:
            patch.ANCHORS = keep
    patch.patch = swapped
    run_here.patch = patch
    if "--probe" not in sys.argv:
        raise SystemExit("draw30_swap: give --probe")
    run_here.main()


if __name__ == "__main__":
    main()
