"""(3.0f S4b; the card's sections 1, 3e and 4; BUILD.md ANSWERS 9, 14, 17) The brain's side of the situation block and the seat's item facts,
as pure functions with their state per seat (the one seat runner, teacher/seat30f.py of stage S6, holds the state and calls them each frame:
the trainer's rollout, the checks and the server alike, CLAUDE.md rule 9).

1. fill(): the brain's readouts of its last tick written into the placeholders of the game's situation block (`sit`, `sit_known`,
   game/situation.py BRAIN, by name) and of the enemy's rows (`erows`, `erows_known`, game/enemy_rows.py: "the brain's belief: in his
   possession", "... his ammo for it"), value and known flag. Not filled here: the every-frame part's 18 columns ("the worth of ...",
   "a shot now would hit with ...": stage S4a's), left as the game made them.
2. The price of a missing weapon (the card's 2f and 3e; 3.0g's card section 3): a fading average per seat and weapon (rocket launcher,
   railgun, lightning gun) of the every-frame part's worth answer for a weapon he lacks (3.0g G3: its value less his best owned weapon's,
   in pay units, learnt from the copies; never the truth). It feeds the item picker and the fight lever as an input only.
   Added to and faded only on frames in a fight (alive, the enemy in view; 3.0g H3: before, it was faded on every alive frame and fed on
   a fifth of them, so it shrank toward zero between fights), by RHO (a minute of fighting: exp(-0.025 / 60) a frame), carried
   unchanged through the frames out of a fight and his deaths, 0 at a game's start. The input is zero for a weapon he has with ammo,
   or the map lacks. It is fed from the copies (credit30g.worth_targets: owned and gift alike, a moment with no main weapon counted
   against his real play).
3. The stack he was short by (2g, ANSWERS 9): from his belief, the brain's predicted margin of the fight (the tracker's "margin") held at
   the frame a fight he lost closes (game/ledger.py: the fight opened and closed by his own delayed senses), max(0, - margin); the same
   fading average.
4. The item picker's and the fight lever's seat numbers (head2_np.X30F_SEAT, fightnet.X30F_SEAT), in their units, rounded to half
   precision where the network reads them; (3.0g H3) the item picker's with the big three's pads from his own item belief (the game's
   pad_belief, given by the driver), by the names its layout holds.
Numpy throughout (the seat runner's arrays); nothing here draws a random number."""
import math

import numpy as np

DT = 0.025
RHO = math.exp(-DT / 60.0)                                  # a minute of play
PRICE_W = (0, 1, 2)                                          # the rocket launcher, the railgun, the lightning gun (the game's WEAPONS order)
PRICE_U = 1.0                                                # (3.0g G3) the price as read: pay units, clipped to -4 .. 4
SHORT_U = 100.0                                              # the stack short as read: lethal points / 100, clipped to 0 .. 4
IN_CLIP = 4.0
EN_TARGET, MH_TARGET, RA_TARGET = 8, 1, 2                   # (the game's INTENTS: "EN", "MH", "RA"; a test holds them equal)

# the placeholders filled here, by the game's names (game/situation.py BRAIN; game/enemy_rows.py LIVE)
SIT_FILLED = ("the brain: he has me in view while I cannot see him", "the brain: where he next appears, turn",
              "the brain: where he next appears, pitch", "the brain: he appears within 2 s", "the brain: his distance in half a second",
              "the brain: I die first", "the brain: he dies first", "the brain: the fight's margin", "the brain: damage I deal in 5 s",
              "the brain: damage he deals in 5 s", "the brain: the mega race", "the brain: the red armor race",
              "the brain: he is coming for me", "the brain: he is going for the mega", "the brain: he is going for the red armor",
              "the brain: he is shooting at me", "the brain: he is out of ammo or nearly")
ER_FILLED = ("the brain's belief: in his possession", "the brain's belief: his ammo for it")


def _ix(sit_ix, er_ix):
    if sit_ix is None or er_ix is None:
        import enemy_rows as ER                              # (the game's modules: the seat runner runs the game)
        import situation as SI
        sit_ix, er_ix = SI.IX if sit_ix is None else sit_ix, ER.IX if er_ix is None else er_ix
    return sit_ix, er_ix


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, np.float64) / math.sqrt(2.0)))


def answers(net, sb, ah_L):
    """the brain's answers of a tick for the fill (torch, no gradient): sb [n, 256] the brain's state; ah_L the network's ahead layout.
    -> dict of numpy arrays: ahead [n, 42] (3.0d's outputs), ahead_x [n, 9] (the new ones), trk [n, 18] and trk_x [n, 27] (the tracker's
    readable outputs; its input needs his inputs: given by the caller as tin, see tracker_answers)"""
    import torch
    with torch.no_grad():
        o, ox = net.ahead.both(sb)
    return dict(ahead=o.float().cpu().numpy(), ahead_x=ox.float().cpu().numpy(), ah_L=ah_L)


def tracker_answers(trk, tin):
    """the tracker's readable outputs of a tick (torch, no gradient): trk the module (head2.trk), tin its input (tracker.inp) ->
    (trk [n, 18], trk_x [n, 27]) numpy"""
    import torch
    from teacher import tracker as tracker_
    with torch.no_grad():
        o, ox = trk.both(tin)
    return tracker_.readable(o).cpu().numpy(), tracker_.readable30f(ox).cpu().numpy()


def fill(sit, sit_known, erows, erows_known, ans, known, seen, yaw_now, pitch_now, yaw_tick, sit_ix=None, er_ix=None):
    """the brain's placeholders written in place. ans: the tick's answers (answers() and tracker_answers() merged: ahead, ahead_x, ah_L,
    trk, trk_x), held from the brain's last tick; known [n] bool: the seat's brain has answered in this life with an enemy on the map
    (elsewhere every filled cell 0, known 0); seen [n] bool: the enemy in his view now (his sight: the block's "the enemy seen now");
    yaw_now, pitch_now [n] his view now, yaw_tick [n] his yaw at the tick (the readouts' directions are in his facing at the tick), degrees"""
    from teacher import ahead as ahead_
    from teacher import tracker as tracker_
    sit_ix, er_ix = _ix(sit_ix, er_ix)
    n = len(sit)
    k = np.asarray(known, bool)[:n]
    seen = np.asarray(seen, bool)[:n]
    L = ans["ah_L"]
    nh, nt = len(ahead_.HORIZ), int(L["n_target"])
    a = np.asarray(ans["ahead"], np.float64)[:n]
    ax = np.asarray(ans["ahead_x"], np.float64)[:n]
    trk = np.asarray(ans["trk"], np.float64)[:n]
    tx = np.asarray(ans["trk_x"], np.float64)[:n]

    def put(name, v):
        j = sit_ix[name]
        sit[:n, j] = np.where(k, np.asarray(v, np.float64), 0.0)
        sit_known[:n, j] = k.astype(sit_known.dtype)
    # he has me in view while I cannot see him: the tracker's chance, 0 (a fact, known) while I see him
    put(SIT_FILLED[0], np.where(seen, 0.0, tx[:, tracker_.X_AIMS]))
    # where he next appears: the readout's direction (his facing at the tick) turned to his view now
    d = ax[:, 5:8]
    nd = np.linalg.norm(d, axis=1)
    ok = nd > 1e-6
    u = d / np.maximum(nd, 1e-6)[:, None]
    yaw_w = np.asarray(yaw_tick, np.float64)[:n] + np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    turn = ((yaw_w - np.asarray(yaw_now, np.float64)[:n] + 180.0) % 360.0) - 180.0
    pit = -np.degrees(np.arctan2(u[:, 2], np.hypot(u[:, 0], u[:, 1]))) - np.asarray(pitch_now, np.float64)[:n]
    put(SIT_FILLED[1], np.where(ok, turn / 180.0, 0.0))
    put(SIT_FILLED[2], np.where(ok, np.clip(pit / 90.0, -1.0, 1.0), 0.0))
    put(SIT_FILLED[3], 1.0 / (1.0 + np.exp(-ax[:, 8])))
    put(SIT_FILLED[4], np.linalg.norm(ax[:, 0:3], axis=1))                 # (thousands of units)
    put(SIT_FILLED[5], trk[:, 5])                                           # fo_lose: I die first
    put(SIT_FILLED[6], trk[:, 4])                                           # fo_win: he dies first
    put(SIT_FILLED[7], np.clip(tx[:, tracker_.X_MARGIN] * tracker_.STACK_U / 200.0, -IN_CLIP, IN_CLIP))
    put(SIT_FILLED[8], np.clip(tx[:, tracker_.X_DEALT] * tracker_.STACK_U / 200.0, 0.0, IN_CLIP))
    put(SIT_FILLED[9], np.clip(tx[:, tracker_.X_TAKEN] * tracker_.STACK_U / 200.0, 0.0, IN_CLIP))
    r0 = ahead_.race_at(L)
    for j, nm in ((0, SIT_FILLED[10]), (1, SIT_FILLED[11])):                # the race: the chance his way is the shorter
        mu = a[:, r0 + 3 * j]
        lo, hi = ahead_.LS_L
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        ls = mid + half * np.tanh((a[:, r0 + 3 * j + 1] - mid) / half)     # (ahead._squash: the lead's log spread)
        put(nm, _phi(mu / np.exp(ls)))
    z = a[:, 5 * nh:5 * nh + nt]
    p = np.exp(z - z.max(1, keepdims=True))
    p = p / p.sum(1, keepdims=True)
    put(SIT_FILLED[12], p[:, EN_TARGET])
    put(SIT_FILLED[13], p[:, MH_TARGET])
    put(SIT_FILLED[14], p[:, RA_TARGET])
    put(SIT_FILLED[15], tx[:, tracker_.X_SHOOT])
    put(SIT_FILLED[16], tx[:, tracker_.X_LOW])
    # the enemy's rows: his bag and his ammo
    jp, ja = er_ix[ER_FILLED[0]], er_ix[ER_FILLED[1]]
    erows[:n, :, jp] = np.where(k[:, None], tx[:, tracker_.X_HAS], 0.0)
    erows[:n, :, ja] = np.where(k[:, None], np.clip(tx[:, tracker_.X_AMMO], 0.0, 2.0), 0.0)
    erows_known[:n, :, jp] = k[:, None].astype(erows_known.dtype)
    erows_known[:n, :, ja] = k[:, None].astype(erows_known.dtype)
    return sit, sit_known, erows, erows_known


# ---- the price of a missing weapon and the stack he was short by: fading averages per seat


def lacks(has, ammo):
    """[n, 9] bool: he lacks the weapon (not owned, or owned with no ammo; the gauntlet never)"""
    has, ammo = np.asarray(has, bool), np.asarray(ammo, np.float64)
    out = ~has | (ammo < 1.0)
    out[:, 8] = False
    return out


def price_feed(est, has, ammo):
    """[n, 3] this frame's feed of the price of the rocket launcher, railgun, lightning gun: for a weapon he lacks, the every-frame part's
    worth answer est [n, 9] (3.0g G3: its value less his best owned weapon's, pay units), else 0"""
    est = np.asarray(est, np.float64)
    lk = lacks(has, ammo)
    return np.stack([np.where(lk[:, w], est[:, w], 0.0) for w in PRICE_W], 1)


def fade_step(state, add, fade, on, game_start):
    """one frame of a fading average per seat (state [n, ...]): 0 at a game's start; times RHO where `fade` (carried unchanged
    elsewhere); plus (1 - RHO) x add where `on`. -> the new state"""
    st = np.asarray(state, np.float64).copy()
    gs = np.asarray(game_start, bool)
    fd = np.asarray(fade, bool)
    on = np.asarray(on, bool)
    ex = (slice(None),) + (None,) * (st.ndim - 1)
    st = np.where(gs[ex], 0.0, st)
    st = np.where(fd[ex], RHO * st, st)
    return st + np.where(on[ex], (1.0 - RHO) * np.asarray(add, np.float64), 0.0)


def map_has(env):
    """[n, 3] bool: the map has a pad of the rocket launcher, the railgun, the lightning gun (the game's items, item_def: ("wp", weapon))"""
    ws = {int(d[1]) for d in env.item_def if d[0] == "wp"}
    return np.tile(np.array([w in ws for w in PRICE_W], bool), (env.n, 1))


def price_step(state, est, has, ammo, alive, in_view, game_start):
    """[n, 3] the price's state after this frame: fed and faded on the frames in a fight only (alive, the enemy in view; 3.0g H3), held
    unchanged on every other frame"""
    fight = np.asarray(alive, bool) & np.asarray(in_view, bool)
    return fade_step(state, price_feed(est, has, ammo), fight, fight, game_start)


def price_input(state, has, ammo, map_has):
    """[n, 3] the price as his inputs read it (damage points): the state where he lacks the weapon and the map has it (map_has [n, 3]), else
    0"""
    lk = lacks(has, ammo)[:, list(PRICE_W)]
    return np.where(lk & np.asarray(map_has, bool), np.asarray(state, np.float64), 0.0)


def short_step(state, lost_now, margin_pred, alive, game_start):
    """[n] the stack he was short by after this frame: where a fight he lost closes on this frame (lost_now: game/ledger.py's), the brain's
    predicted margin held from its last tick (margin_pred, lethal points, + his) gives max(0, - margin_pred); faded on every alive frame
    (carried through his deaths)"""
    return fade_step(state, np.maximum(-np.asarray(margin_pred, np.float64), 0.0), alive, lost_now, game_start)


def h2_seat(price_in, short, trk, trk_x, pad, names):
    """[n, len(names)] the item picker's seat numbers by name (names: its layout's x30f_seat, a subset of head2_np.X30F_SEAT in any order):
    the three prices / PRICE_U, the stack short / SHORT_U (each clipped to 0 .. 4), the brain's I die first, he dies first (the
    tracker's fo_lose, fo_win), the fight's margin (hundreds / 2: / 200); (3.0g H3) pad [n, 6] the big three's pads from his own item
    belief (the game's pad_belief: believed up, seconds until back / 10, for the rocket launcher, railgun, lightning gun); half
    precision. A name not made here is refused"""
    from teacher import head2_np as h2np
    from teacher import tracker as tracker_
    trk, trk_x = np.asarray(trk, np.float64), np.asarray(trk_x, np.float64)
    full = np.concatenate([np.clip(np.asarray(price_in, np.float64) / PRICE_U, -IN_CLIP, IN_CLIP),
                           np.clip(np.asarray(short, np.float64) / SHORT_U, 0.0, IN_CLIP)[:, None],
                           trk[:, 5:6], trk[:, 4:5],
                           np.clip(trk_x[:, tracker_.X_MARGIN:tracker_.X_MARGIN + 1] / 2.0, -IN_CLIP, IN_CLIP),
                           np.asarray(pad, np.float64).reshape(len(trk), len(h2np.PAD_SEAT))], 1)
    seat = list(h2np.X30F_SEAT)
    bad = [x for x in names if x not in seat]
    if bad:
        raise ValueError("the item picker's layout names seat numbers the runner does not make: {}".format(bad))
    return full[:, [seat.index(x) for x in names]].astype(np.float16).astype(np.float32)


def lever_seat(price_in, short, sit, sit_known, trk_x):
    """[n, 37] the lever's seat numbers (fightnet.X30F_SEAT): the prices and the stack short as h2_seat; the situation block's 15 enemy
    columns and their known flags; the brain's margin, damage dealt and taken in 5 s (hundreds / 2: / 200), half precision"""
    from teacher import fightnet as fightnet_
    from teacher import tracker as tracker_
    trk_x = np.asarray(trk_x, np.float64)
    E = fightnet_.X30F_ENEMY
    out = np.concatenate([np.clip(np.asarray(price_in, np.float64) / PRICE_U, -IN_CLIP, IN_CLIP),
                          np.clip(np.asarray(short, np.float64) / SHORT_U, 0.0, IN_CLIP)[:, None],
                          np.asarray(sit, np.float64)[:, :E], np.asarray(sit_known, np.float64)[:, :E],
                          np.clip(trk_x[:, [tracker_.X_MARGIN, tracker_.X_DEALT, tracker_.X_TAKEN]] / 2.0, -IN_CLIP, IN_CLIP)], 1)
    return out.astype(np.float16).astype(np.float32)
