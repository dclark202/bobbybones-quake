"""(3.0g G2, moved into the worker by G3; docs/runs/3.0g/CARD.md section 1; BUILD.md G2 and the owner's answers) The moments: which seats a
moment of each kind may be sampled on, and the draw of the frame's moments among them. Numpy only: the rollout worker
(teacher/train/worker30.py) runs it inside the game's step, once the frame has played and before its inputs are made, so a copy lands with
the step message, its state is walked once for every copy of the frame (game/match_copy.py copy_matches) and a gift is in his inputs on
the given frame (game/match_copy.py land). The trainer (teacher/train/copies30g.py) sends with each step what the worker cannot know (his
seats, the slots free on the next frame, the real matches that may take a moment, the copy frames each kind has had, the strafe weights)
and registers the moments the worker landed.

A moment, on a seat the learner plays (his, the game's script 0), of a real match with no moment alive, alive and with the enemy in his view
(the truth's en_in_view, after the frame), not waiting to respawn, of one kind; each kind has its own switch:

  weapon   his weapon key free: each main weapon (lightning, rail, rockets) he owns or whose pad the map has is played by the game's own
           rule (game/keys_will_play.py weapon=True, an unowned one owned for the test); at least two such -> three copies, each given one
           main weapon in the order lightning, rail, rockets of those he owns or the map has (a slot past them a spare); the copy whose
           weapon the real match plays on the frame becomes a spare there; a weapon he does not own is put in his hands as its pad gives it
           when the copy lands (before his inputs are made)
  fire     a click weapon in his hand (rockets, rail, shotgun, grenades) that fires on the frame (game_weapons.fire_ready) and his fire
           finger free (keys_will_play fire=True plays both) -> one copy: the option the real match does not play
  strafe   the enemy fired at him within the last 0.5 s (the truth's en_shoot_me) with an instant weapon in hand (en_weapon: rail,
           lightning, the machine guns, the shotgun), his strafe fingers free -> two copies: the options the real match does not play

The draw (sample): in each group of the worker (its self-play matches, its league matches), while slots are free on the next frame, a free
slot takes click fire while click fire's copy frames are under g30_cap_fire of the worker's, else strafe under g30_cap_strafe, else weapon
(where a moment of the kind is eligible in the group and enough slots are free); among the eligible seats: weapon moments where he owns two
or more main weapons loaded g30_weapon_loaded2 times as readily; (3.0g G3, decided W-192) strafe moments with weight one less his largest
chance among the three strafe keys (his chances on the frame before the moment's: the moment's own frame has not been drawn when its copies
land; DEVIATIONS); click fire alike. The draw is the worker's own generator (not play: no match's play reads it)."""
import numpy as np

KINDS = ("weapon", "fire", "strafe")
KI = {k: i for i, k in enumerate(KINDS)}
N_COPIES = dict(weapon=3, fire=1, strafe=2)
MAIN_W = (2, 1, 0)                                           # lightning, rail, rockets (game/game_base1_const.py LG, RG, RL): the given order
RL, RG, LG, MG, SG, GL, PG, HMG = 0, 1, 2, 3, 4, 5, 6, 7
CLICK_W = (RL, RG, SG, GL)
INSTANT_W = (RG, LG, MG, SG, HMG)


def _fingers_rows(F, idx, **over):
    """a stand-in of the fingers' state F holding the rows idx of what the game's finger and trigger rules read (game_base2_keys
    _KeyState.NAMES), some arrays replaced (given for the rows idx)"""
    from types import SimpleNamespace
    from game_base2_keys import _KeyState
    d = {}
    for k in _KeyState.NAMES:
        v = getattr(F, k, None)
        d[k] = None if v is None else np.array(np.asarray(v)[idx], copy=True)
    d.update(over)
    return SimpleNamespace(**d)


def eligible(F, aux, ix, alive, base, pad, on, w2):
    """{kind: bool [n]} the seats a moment of the kind may be sampled on for the next frame, and the weapon moments' weights [n]. F: the
    fingers' state after the frame (the game); aux [n, A] the frame's truth (info["aux"]) by the columns ix; alive [n]; base [n] his seats of
    real matches that may take a moment; pad [n, 9] the ammo each weapon's pad gives (NaN: no pad); on {kind: bool}; w2 the factor"""
    import keys_will_play as KWP
    from game_weapons import fire_ready
    n_all = len(alive)
    base = np.asarray(base, bool) & np.asarray(alive, bool) & (aux[:, ix["en_in_view"]] > 0.5) & ~(np.asarray(F.rsp_wait) > 0)
    out = {k: np.zeros(n_all, bool) for k in KINDS}
    wgt = np.ones(n_all)
    idx = np.nonzero(base)[0]
    if not len(idx):
        return out, wgt
    n = len(idx)
    Fi = _fingers_rows(F, idx)
    who = np.ones(n, bool)
    has = np.asarray(Fi.has, bool)
    ammo = np.asarray(Fi.ammo)
    in_hand = np.asarray(Fi.weapon, np.int64)
    zero = np.zeros((n, 13), np.int64)
    zero[:, 0] = 1                                           # (no forward/back, no strafe: the keys asked one at a time)
    zero[:, 1] = 1
    if on["weapon"]:
        avail = has | ~np.isnan(pad[idx])                    # (a weapon he owns, or whose pad the map has: it can be given)
        Fw = _fingers_rows(F, idx, has=avail)
        ok = np.ones(n, bool)
        for w in MAIN_W:
            d = zero.copy()
            d[:, 6] = np.where(in_hand == w, 0, w + 1)
            _, wp = KWP.keys_will_play(Fw, d, who=who, weapon=True)
            ok &= (wp == w) | ~avail[:, w]
        n_av = avail[:, list(MAIN_W)].sum(1)
        out["weapon"][idx] = ok & (n_av >= 2)                # (at least one option besides the real match's own)
        loaded = (has & (ammo > 0))[:, list(MAIN_W)].sum(1)
        wgt[idx] = np.where(loaded >= 2, w2, 1.0)
    if on["fire"]:
        ok = np.isin(in_hand, CLICK_W) & np.asarray(fire_ready(Fi, in_hand), bool)
        for f in (0, 1):
            d = zero.copy()
            d[:, 5] = f
            _, fp = KWP.keys_will_play(Fi, d, who=who, fire=True)
            ok &= fp == f
        out["fire"][idx] = ok
    if on["strafe"]:
        ok = (aux[idx, ix["en_shoot_me"]] > 0.5) & np.isin(aux[idx, ix["en_weapon"]].astype(np.int64), INSTANT_W)
        jump_down = np.asarray(Fi.key_last)[:, 2] == 1
        for v in (0, 1, 2):
            d = zero.copy()
            d[:, 1] = v
            d[:, 2] = np.where(jump_down, 0, 1)              # (the thumb changes first and spends a key of the budget)
            kp = KWP.keys_will_play(Fi, d, who=who)
            ok &= kp[:, 1] == v
        out["strafe"][idx] = ok
    return out, wgt


def pick_kind(kf, avail, cap):
    """the kind a free slot takes: click fire while its copy frames are under its cap of the worker's, else strafe under its, else weapon"""
    tot = float(np.sum(kf))
    for k in ("fire", "strafe"):
        if k in avail and (tot <= 0.0 or kf[KI[k]] / tot < cap[k]):
            return k
    return "weapon" if "weapon" in avail else None


def sample(F, aux, ix, msg, pad, rng):
    """the frame's moments of one worker (see the module's note). msg: the trainer's part of the step message (copies30g.step_message): on
    {kind: bool}, cap {fire, strafe}, w2, L {kind: frames}, kf [3] the worker's planned copy frames by kind, mine [n] his seats, allowed [M]
    the real matches that may take a moment, free [[slot, ...] by group] the copy slots free on the next frame, group [M] each match's group,
    swgt [n] the strafe weights, as_source (the exactness test's copies, given the real match's own option: no gift). -> (moments: [dict(kind, m (the source match), seat, slots, opts (weapon: the weapon given each slot, -1 a
    spare), gifts [(slot's seat, weapon)], has [9], ammo [9], in_hand, avail [9])], wait [3]: the free slot-frames that waited, by why: no
    moment eligible in the group, a weapon moment but under 3 slots free, click fire or strafe over its share)"""
    G = 2
    n = len(np.asarray(F.has))
    M = n // G
    alive = np.asarray(F.hp) > 0 if getattr(F, "hp", None) is not None else np.ones(n, bool)
    allowed = np.asarray(msg["allowed"], bool)
    base = np.asarray(msg["mine"], bool) & np.repeat(allowed, G)
    wait = np.zeros(3, np.int64)
    free = [list(f) for f in msg["free"]]
    if not any(free):
        return [], wait
    el, wgt = eligible(F, aux, ix, alive, base, pad, msg["on"], float(msg["w2"]))
    kf = np.array(msg["kf"], np.float64)
    group = np.asarray(msg["group"], np.int64)
    taken = np.zeros(M, bool)
    out = []
    has_all, ammo_all, hand_all = np.asarray(F.has, bool), np.asarray(F.ammo), np.asarray(F.weapon, np.int64)
    for g, fs in enumerate(free):
        while fs:
            rm = allowed & (group == g) & ~taken
            seat_ok = {k: el[k] & np.repeat(rm, G) for k in KINDS}
            avail = {k for k in KINDS if seat_ok[k].any() and len(fs) >= N_COPIES[k]}
            k = pick_kind(kf, avail, msg["cap"])
            if k is None:
                any_ = {k_ for k_ in KINDS if seat_ok[k_].any()}
                why = (0 if not any_ else 1 if "weapon" in any_ and len(fs) < N_COPIES["weapon"] else 2)
                wait[why] += len(fs)
                break
            cand = np.nonzero(seat_ok[k])[0]
            p = wgt[cand] if k == "weapon" else (np.asarray(msg["swgt"], np.float64)[cand] if k == "strafe" else np.ones(len(cand)))
            if not (p.sum() > 0):
                p = np.ones(len(cand))
            seat = int(cand[rng.choice(len(cand), p=p / p.sum())])
            m = seat // G
            taken[m] = True
            slots = [int(fs.pop(0)) for _ in range(N_COPIES[k])]
            has, ammo, hand = has_all[seat].copy(), ammo_all[seat].copy(), int(hand_all[seat])
            av = np.array([bool(has[x]) or not np.isnan(pad[seat, x]) for x in range(len(has))])
            opts, gifts = [], []
            if k == "weapon":
                ws = [w for w in MAIN_W if av[w]]
                for r_, j in enumerate(slots):
                    w = ws[r_] if r_ < len(ws) else -1
                    opts.append(w)
                    if w >= 0 and not has[w] and not msg.get("as_source", False):
                        gifts.append((G * j + seat % G, w))
            else:
                opts = list(range(len(slots)))               # (fire, strafe: the slot's rank among the options the real match leaves)
            out.append(dict(kind=k, m=m, seat=seat, slots=slots, opts=opts, gifts=gifts, has=has, ammo=ammo, in_hand=hand, avail=av))
            kf[KI[k]] += float(msg["L"][k]) * (N_COPIES[k] - (1 if k == "weapon" and hand in MAIN_W else 0))
    return out, wait
