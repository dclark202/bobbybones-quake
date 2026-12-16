"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md section 4 "Per update") The update's fight readouts by side (rec["d30rr"]): his seats (the even ones,
always his) and the odd seats (in a league match the league's opponent, which does not learn; in a self-play match his own), from the game's
stats["wsplit_rr"] and stats["wsplit_side"] (game/fight_readouts.py), summed over the rollout's frames:
    d30rr.his / d30rr.odd     fight_record: deaths by the killing weapon; damage dealt and taken a minute by weapon and distance band; the
                              share of each weapon's damage dealt inside 768; rockets, rail, lightning, plasma, grenades: time in hand, shots
                              a minute, hit rate, direct and splash hits; mega and red shares; the lightning gun taken (pad, dropped, as his or
                              under NO_LG); contacts begun ahead per behind; deaths in contact and the stack at the contact's start; fights
                              begun (first damage) and their distance; owning and holding the lightning gun
    d30rr.his_owns_lg_frames  his seats' frames owning the lightning gun (3.0d-rr: must be 0; MONITOR.md's alarm)
    d30rr.league_matches      the matches whose odd seat is the league's (league_share x the matches)
    d30rr.league_opponent     the league's opponent this rollout (its file's name: anchor_30d_end.pt), None when none was drawn"""
import os
import sys

import numpy as np


def record(ctx, u, rec):
    """rec["d30rr"] from the update's summed stats (u.agg); nothing when the game made none (a game before 3.0d-rr)"""
    F, W = u.agg.get("wsplit_rr"), u.agg.get("wsplit_side")
    if F is None or W is None:
        return
    gd_ = os.path.join(ctx.ROOT, "game")
    if gd_ not in sys.path:
        sys.path.append(gd_)
    import fight_readouts as FR
    F, W = np.asarray(F, np.float64), np.asarray(W, np.float64)
    rec["d30rr"] = dict(
        his=FR.fight_record(F[0], F[1], W[0], ctx.WEAPONS),
        odd=FR.fight_record(F[1], F[0], W[1], ctx.WEAPONS),
        his_owns_lg_frames=int(F[0, FR.FR_OWN_LG]),
        his_holds_lg_frames=int(F[0, FR.FR_HAND_LG]),
        league_matches=int((ctx.league & ctx.is_odd).sum()),
        league_opponent=u.RM.get("opp_name") if u.RM.get("has_snaps") else None,
    )
