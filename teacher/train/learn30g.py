"""(3.0g G3; docs/runs/3.0g/CARD.md sections 1 and 2; BUILD.md stage G3, "Changes after Gemini's review" and "The owner's answers") The
learner's side of the copies of the game (teacher/train/copies30g.py): what makes a copy's frames ordinary learnt frames, and the
pieces of the update that read the moments.

THE MEMORIES AT A COPY'S START. A copy slot's frames are learnt as any frame. The rollout marks a copy's first frame with a break (the
slot's done flag on the frame before) and keeps, at each copy's start, what its seats' recurrent parts held there (the copy's source's:
his memory, the brain's state with its part-gathered tick, the item picker's state). The learner restarts each recurrent part there from
those rows, not from zero (restarts / chunk_restarts): his memory (torch_policy.gru_seq restart), the item picker (head2_torch.seq
restart), the brain (belief.seq restart) and the every-frame part's "memory before the frame". So the learner's log-chance of a copy's
frames equals the played one as on real frames (the readout d30g.copies_logp).

THE GIVEN OUTPUT. On the real match's frame of a moment (b_gmark MOMENT), on each copy's first frame (GIVEN) and (3.0g H2) on each weapon copy's
frame with the given weapon kept (KEPT: the weapon key), the output concerned
(b_gout: the weapon key, fire or strafe) is left out of the frame's joint log-chance, the played one (played_logp: the rollout's b_logp
less the output's own term b_glp) and the learner's (head_mask) alike, so the usual pay's term on that output is left out there and no ratio of the frame reads it. On a
copy's given frame his value outputs' lesson is left out too (value_mask): the frame's choice was not his.

THE CUT AT A COPY'S END. A copy's last frame (b_gmark CUT) whose game did not end there is a cut: the advantage's trace stops there and
its next frame's value is the critic that sees the truth's (teacher/train/critic30g.py), not his value output's (gae_cut)."""
import numpy as np
import torch

from teacher.train import copy30

START, GIVEN, CUT, MOMENT, KEPT = 8, 1, 2, 4, 16            # (copies30g's b_gmark bits)
ST_REAL, ST_COPY, ST_IDLE = 0, 1, 2


# ---------------------------------------------------------------------------------------------------------- the restarts
def restarts(R):
    """the memories at the copies' starts of a rollout (R["g30"]["starts"]: copies30g's records) joined -> dict(t [k] long, seat [k] long,
    h [k, H], bs {name: [k, ...]}, h2 {s, valid}) on the host, or None (no copy started in the rollout)"""
    G = R.get("g30") if R is not None else None
    st = (G or {}).get("starts") or []
    if not st:
        return None
    t = torch.cat([torch.full((len(e["seats"]),), int(e["t"]), dtype=torch.long) for e in st])
    seat = torch.cat([torch.as_tensor(e["seats"]).long() for e in st])
    h = torch.cat([e["h"].float() for e in st])
    out = dict(t=t, seat=seat, h=h, bs=None, h2=None)
    if st[0].get("bs"):
        out["bs"] = {k: torch.cat([torch.as_tensor(e["bs"][k]).float() for e in st]) for k in ("s", "sum", "mx", "cnt", "shc")
                     if k in st[0]["bs"]}
    if st[0].get("h2s"):
        out["h2"] = {k: torch.cat([torch.as_tensor(e["h2s"][k]).float() for e in st]) for k in ("s", "valid")}
    if len(torch.unique(t * 1_000_000 + seat)) != len(t):
        raise ValueError("two copies start on the same seat and frame")
    return out


def chunk_restarts(ctx, u, chunk):
    """the restarts of the seats of a minibatch `chunk` (their place in it as b) -> dict(t, b, h, bs, h2) on the card, or None"""
    RS = getattr(u, "G30_RS", None)
    if RS is None:
        return None
    from teacher.train import ctx30
    ch = ctx30.hchunk(ctx, chunk)
    pos = torch.full((ctx.N,), -1, dtype=torch.long)
    pos[ch] = torch.arange(len(ch))
    b = pos[RS["seat"]]
    k = torch.nonzero(b >= 0, as_tuple=True)[0]
    if not len(k):
        return None
    dev = ctx.dev
    out = dict(t=RS["t"][k], b=b[k], h=RS["h"][k].to(dev))
    kb = latest_in_window(RS["t"][k], b[k], int(ctx.BK))    # (G4: the brain's tick reads the latest copy's part and state alone)
    out["bs"] = None if RS["bs"] is None else dict({n: v[k][kb].to(dev) for n, v in RS["bs"].items()}, t=RS["t"][k][kb], b=b[k][kb])
    out["h2"] = None if RS["h2"] is None else (RS["t"][k], b[k], RS["h2"]["s"][k].to(dev), RS["h2"]["valid"][k].to(dev))
    return out


def latest_in_window(t, b, K):
    """bool [k]: the restarts (frame t, seat b) that are the latest of their seat inside their tick's window of K frames. Two copies can
    start on one seat inside one window (the first ended, the slot was free a frame, the next landed); the window's tick then reads the
    later copy's stored part and state alone (3.0g G4: the brain's summaries added both parts, and the repeated row's state was taken
    from either)"""
    keep = torch.ones(len(t), dtype=torch.bool)
    key = (t.long() // K) * 1_000_000 + b.long()
    for i in range(len(t)):
        same = (key == key[i]) & (t.long() > t[i].long())
        if bool(same.any()):
            keep[i] = False
    return keep


def gru_restart(rc):
    """torch_policy.gru_seq's restart argument of a chunk's restarts (None: none)"""
    return None if rc is None else (rc["t"], rc["b"], rc["h"])


def h_before(hh, hs, done, rc):
    """his memory before each frame [T, n, H] (the every-frame part reads it): the rollout's first frame's from hh, then the frame before's
    after its reset; on a copy's first frame the stored memory (rc)"""
    hp = torch.cat([hh[None].to(hs.dtype), hs[:-1] * (1.0 - done[:-1])[..., None]], 0)
    if rc is not None:
        hp = hp.index_put((rc["t"].to(hp.device), rc["b"].to(hp.device)), rc["h"].to(hp.dtype))
    return hp


# ---------------------------------------------------------------------------------------------------------- the masks
def learn_weight(gst):
    """[N] float: 1 on a real match's seat's frame and on a copy's frame (both learnt as any frame); 0 on a copy slot's frame that holds no
    copy (free, a spare, the frame valuing a copy's end)"""
    return (gst != ST_IDLE).float()


def given_at(gmark, gout):
    """bool [T, N]: the frames on which the output gout is given (a copy's first frame), concerned (the real match's frame of a moment) or
    (3.0g H2) kept (a weapon copy's frame with the given weapon kept: the weapon key not his)"""
    gm = gmark.long()
    return (gout.long() >= 0) & ((gm & (GIVEN | MOMENT | KEPT)) > 0)


def head_mask(hm, gmark, gout, n_out):
    """the head masks hm (per output [T, n] or None) with each output left out on the frames it is given or concerned (gmark, gout [T, n]
    of the same frames and seats; the rollout's masks of one frame: [n])"""
    g = given_at(gmark, gout)
    if not bool(g.any()):
        return hm
    hm = list(hm)
    go = gout.long()
    for j in range(n_out):
        off = g & (go == j)
        if not bool(off.any()):
            continue
        keep = (~off).to(torch.float32)
        keep = keep.to(hm[j].device) if hm[j] is not None else keep
        hm[j] = keep if hm[j] is None else hm[j] * keep.to(hm[j].dtype)
    return hm


def played_logp(logp, glp, gmark, gout):
    """the played frames' joint log-chance as the learner reads it [T, N]: the rollout's whole frame's (b_logp) less the given or concerned
    output's own term (b_glp) where the frame is marked (a copy's given frame, a credited moment's frame)"""
    g = given_at(gmark, gout).to(logp.device)
    return torch.where(g, logp - glp.to(logp.device, logp.dtype), logp)


def value_mask(gmark, gout):
    """[T, n] float: 0 on a copy's given frame (his value outputs' lesson is left out there), else 1"""
    gm = gmark.long()
    return 1.0 - (((gm & GIVEN) > 0) & (gout.long() >= 0)).float()


def cut_frames(gmark, dgame):
    """[T, N] float: 1 on a copy's last frame whose game did not end there (a cut: the trace stops, the next frame valued by the critic)"""
    return (((gmark.long() & CUT) > 0) & (dgame.to(gmark.device) < 0.5)).float()


# ---------------------------------------------------------------------------------------------------------- (3.0g H1) real matches only
# BUILD.md "The second build", H1: the head (the target output, the item picker, the fight lever) and the learners that read whole rollouts
# of rows (the slow plan, the pass odds, the tracker's near rows, the control readouts, the win value) learn on real matches only: a copy
# slot's frames (a copy's or a frame nobody learns from) feed none of them. A copy slot holds no game of its own for the whole run
# (copies30g: the slots are marked once), so its seats are never a real match's.
def real_frames(gst):
    """[T, N] float: 1 on a real match's seat's frame (b_gst ST_REAL), 0 on a copy slot's frame (a copy's, or one nobody learns from)"""
    return (gst == ST_REAL).float()


def real_seats(ctx):
    """bool [N] on the host: the seats of real matches (not a copy slot's), or None where no match is a copy slot"""
    G = getattr(ctx, "G30", None)
    if G is None:
        return None
    return ~torch.from_numpy(np.repeat(G.slot, 2))


def done_or_cut(done, cut):
    """the breaks a trace or a look-ahead label stops at: a round's end (done) or a copy's cut (cut; None: no copies) [T, N]"""
    if cut is None:
        return done
    return torch.maximum(done, cut.to(done.device, done.dtype))


def target_logp_out(logp, lpi, mask_i, real):
    """the played joint log-chance [T, N] with the target output's own term (lpi: its log-chance as played, b_lpi; mask_i its mask as the
    learner's head_masks has it) taken out where the frame is not a real match's (real [T, N] float 1/0): the learner leaves the target
    output out of a copy slot's frames, the played one alike"""
    m = (1.0 if mask_i is None else mask_i.to(logp.device, logp.dtype))
    return torch.where(real.to(logp.device) > 0.5, logp, logp - lpi.to(logp.device, logp.dtype) * m)
