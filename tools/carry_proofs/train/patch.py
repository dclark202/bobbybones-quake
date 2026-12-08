"""The probe's lines patched into a copy of a trainer (W-045 P1), each on an existing line so every line keeps its number (the
coverage of the patched copy is the original's).

    python patch.py <trainer.py copy>

Each anchor is a line's exact text (stripped); it must occur once. The same anchors are patched into the first repository's trainer
and the carried one, so both write the same files at the same points."""
import sys

ANCHORS = (
    ("import numpy as np", "import numpy as np; import probe as _W45"),
    ('b_obs, b_hq, b_rl, b_val2, b_act, b_logp, b_val, b_rew = (R[k_] for k_ in ("b_obs", "b_hq", "b_rl", "b_val2", "b_act", "b_logp", "b_val", "b_rew"))',
     '_W45.roll(update, R); b_obs, b_hq, b_rl, b_val2, b_act, b_logp, b_val, b_rew = (R[k_] for k_ in ("b_obs", "b_hq", "b_rl", "b_val2", "b_act", "b_logp", "b_val", "b_rew"))'),
    ("loss.backward()", "_W45.loss(update, locals()); loss.backward(); _W45.grad(update, pol)"),
    ("update += 1", "update += 1; _W45.params(update - 1, locals())"),
    ('save(os.path.join(out, "policy.pt"), elapsed0 + (time.time() - t_start) / 60)',
     '_W45.params(update, locals()); save(os.path.join(out, "policy.pt"), elapsed0 + (time.time() - t_start) / 60)'),
    # (--overlap) the next rollout's thread is waited for where it starts: the rollout plays with the same weights as when it overlaps
    # the learning step, but its draws from torch's shared random stream all come before the learning step's (overlapped, the two
    # threads' draws interleave by timing, and two runs of the same code differ: W-045's seeded ref-against-ref run)
    ('box["th"].start()', 'box["th"].start(); box["th"].join()'),
    # (3.0d, W-059) the reference's recorded turn and pitch steps in place of the dice's (QLBOT2_FEED: the reference's probe folder; unset:
    # the dice's own): the replay follows the reference's game, so every other quantity can be compared (DEVIATIONS.md row 2)
    # (d30i: the draw is teacher/train/draw30.py's, so the feed is handed to it for the frame: DRAW_ANCHORS below)
    ('D30O_ = DRAW30_.frame(G30_, FING_, np.asarray(FING_.script) == 0, DZ_, DRES_, DGEN, TURN_T, PITCH_T)',
     'DRAW30_._FEED = (lambda t_i, p_i, upd_=upd, t_=t: _W45.feed(upd_, t_, t_i, p_i)); '
     'D30O_ = DRAW30_.frame(G30_, FING_, np.asarray(FING_.script) == 0, DZ_, DRES_, DGEN, TURN_T, PITCH_T)'),
    # (3.0d, W-059) the played log-probabilities of every output, the leans and their resets, kept by the probe: the learner's odds
    # against the played ones, the lean's frame-to-frame link
    ('b_logp[t] = sum(lp_ if m_ is None else lp_ * m_ for lp_, m_ in zip(lps, head_masks(',
     '_W45.lps(upd, t, lps, DZ_, DRES_, b_w[t]); b_logp[t] = sum(lp_ if m_ is None else lp_ * m_ for lp_, m_ in zip(lps, head_masks('),
)


# (d30i) the copy's frame draw (teacher/train/draw30.py beside the trainer's copy): the turn and pitch steps through the frame's feed (the
# trainer's line above sets it; none set: the dice's own)
DRAW_ANCHORS = (
    ("act[:, 3], act[:, 4] = t_i, p_i",
     't_i, p_i = globals().get("_FEED", lambda x_, y_: (x_, y_))(t_i, p_i); act[:, 3], act[:, 4] = t_i, p_i'),
)


def patch(path):
    import os
    _patch(path, ANCHORS)
    draw = os.path.join(os.path.dirname(path), "draw30.py")
    if os.path.exists(draw):
        _patch(draw, DRAW_ANCHORS)


def _patch(path, anchors):
    lines = open(path, encoding="utf-8").read().split("\n")
    for old, new in anchors:
        if any(ln.strip() == new for ln in lines):
            continue                                          # (applied already)
        hits = [i for i, ln in enumerate(lines) if ln.strip() == old]
        if len(hits) != 1:
            raise SystemExit("anchor {!r}: {} lines".format(old[:60], len(hits)))
        i = hits[0]
        ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        lines[i] = ind + new
        print("line {}: {}".format(i + 1, new[:90]))
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))


if __name__ == "__main__":
    patch(sys.argv[1])
