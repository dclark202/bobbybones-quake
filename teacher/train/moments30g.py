"""(3.0g G2, moved into the worker by G3; docs/runs/3.0g/CARD.md section 1; BUILD.md G2 and the owner's answers) The moments: which seats a
moment of each kind may be sampled on, and the draw of the frame's moments among them. Numpy only: the rollout worker
(teacher/train/worker30.py) runs it inside the game's step, once the frame has played and before its inputs are made, so a copy lands with
the step message, its state is walked once for every copy of the frame (game/match_copy.py copy_matches) and a gift is in his inputs on
the given frame (game/match_copy.py land). The trainer (teacher/train/copies30g.py) sends with each step what the worker cannot know (his
seats, the slots free on the next frame, the real matches that may take a moment, the copy frames each kind has had, the strafe weights)
and registers the moments the worker landed.

A moment, on a seat the learner plays (his, the game's script 0), of a real match with no moment alive, alive, not waiting to respawn, of
one kind; each kind has its own switch. Fire and strafe moments need the enemy in his view (the truth's en_in_view, after the frame); a
weapon moment is of one of three classes (3.0g H2, BUILD.md "The second build"):
  before contact (0)   the enemy not in his view, and his own belief of the enemy recent and near: the game's seen_t (seconds since he
                       last noticed or heard the enemy, his senses' own clock) at most g30_pre_recent frames, and the place he believes
                       the enemy at (the game's known: where he last noticed or heard him) within g30_pre_near units of him; the truth
                       only confirms the enemy is alive (hp)
  in view, near (1)    the enemy in his view within lightning's reach (the game's W_RANGE of the lightning gun, 768 units; the true
                       distance between them)
  in view, beyond (2)  the enemy in his view beyond it
and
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
or more main weapons loaded g30_weapon_loaded2 times as readily; (3.0g H2) a weapon moment is drawn before contact while the worker's
weapon moments before contact are under g30_weapon_precontact of its weapon moments (where both classes have a seat; else the class that
has one), and among the in-view seats one beyond lightning's reach g30_weapon_far times as readily; (3.0g G3, decided W-192) strafe moments
with weight one less his largest chance among the three strafe keys (his chances on the frame before the moment's: the moment's own frame
has not been drawn when its copies land; DEVIATIONS); click fire alike. The draw is the worker's own generator (not play: no match's play
reads it)."""
import numpy as np

KINDS = ("weapon", "fire", "strafe")
KI = {k: i for i, k in enumerate(KINDS)}
N_COPIES = dict(weapon=3, fire=1, strafe=2)
MAIN_W = (2, 1, 0)                                           # lightning, rail, rockets (game/game_base1_const.py LG, RG, RL): the given order
RL, RG, LG, MG, SG, GL, PG, HMG = 0, 1, 2, 3, 4, 5, 6, 7
CLICK_W = (RL, RG, SG, GL)
INSTANT_W = (RG, LG, MG, SG, HMG)
PRE, NEAR, FAR = 0, 1, 2                                     # (3.0g H2) a weapon moment's class: before contact, in view near, in view beyond reach
CLASSES = ("before_contact", "in_view_near", "in_view_beyond")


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


def weapon_class(F, aux, ix, recent, near):
    """(3.0g H2) [n] int64 each seat's weapon moment class (see the module's note): PRE (the enemy not in his view, alive by the truth, his
    belief of him recent (the game's seen_t within `recent` frames) and near (the game's known within `near` units of his place)), NEAR or
    FAR (in his view within or beyond lightning's reach, W_RANGE), -1 none. F: the game after the frame (seats in matches of two)"""
    from game_base1_const import DT, W_RANGE
    n = len(np.asarray(F.has))
    foe = np.arange(n) ^ 1
    pos = np.asarray(F.state)[:n, :3].astype(np.float64)
    view = aux[:n, ix["en_in_view"]] > 0.5
    dist = np.linalg.norm(pos[foe] - pos, axis=1)
    bel = np.linalg.norm(np.asarray(F.known)[:n].astype(np.float64) - pos, axis=1)
    pre = (~view & (np.asarray(F.hp)[foe] > 0) & (np.asarray(F.seen_t)[:n] <= recent * DT + 1e-6) & (bel < near))
    return np.where(view, np.where(dist > float(W_RANGE[LG]), FAR, NEAR), np.where(pre, PRE, -1)).astype(np.int64)


def eligible(F, aux, ix, alive, base, pad, on, w2, wcls=None, far=1.0):
    """{kind: bool [n]} the seats a moment of the kind may be sampled on for the next frame, and the weapon moments' weights [n]. F: the
    fingers' state after the frame (the game); aux [n, A] the frame's truth (info["aux"]) by the columns ix; alive [n]; base [n] his seats of
    real matches that may take a moment; pad [n, 9] the ammo each weapon's pad gives (NaN: no pad); on {kind: bool}; w2 the factor; (3.0g
    H2) wcls [n] each seat's weapon class (weapon_class; None: in view only, the class NEAR), far the factor of an in-view seat beyond reach"""
    import keys_will_play as KWP
    from game_weapons import fire_ready
    n_all = len(alive)
    view = aux[:, ix["en_in_view"]] > 0.5
    if wcls is None:
        wcls = np.where(view, NEAR, -1)
    base = np.asarray(base, bool) & np.asarray(alive, bool) & ~(np.asarray(F.rsp_wait) > 0) & (view | (np.asarray(wcls) == PRE))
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
        out["weapon"][idx] = ok & (n_av >= 2) & (np.asarray(wcls)[idx] >= 0)   # (at least one option besides the real match's own)
        loaded = (has & (ammo > 0))[:, list(MAIN_W)].sum(1)
        wgt[idx] = np.where(loaded >= 2, w2, 1.0) * np.where(np.asarray(wcls)[idx] == FAR, float(far), 1.0)
    if on["fire"]:
        ok = view[idx] & np.isin(in_hand, CLICK_W) & np.asarray(fire_ready(Fi, in_hand), bool)
        for f in (0, 1):
            d = zero.copy()
            d[:, 5] = f
            _, fp = KWP.keys_will_play(Fi, d, who=who, fire=True)
            ok &= fp == f
        out["fire"][idx] = ok
    if on["strafe"]:
        ok = view[idx] & (aux[idx, ix["en_shoot_me"]] > 0.5) & np.isin(aux[idx, ix["en_weapon"]].astype(np.int64), INSTANT_W)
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
    swgt [n] the strafe weights, as_source (the exactness test's copies, given the real match's own option: no gift); (3.0g H2) pre (the
    share of weapon moments before contact), wpre [2] (the worker's weapon moments before contact and all, so far), far, recent, near. ->
    (moments: [dict(kind, m (the source match), seat, slots, opts (weapon: the weapon given each slot, -1 a
    spare), gifts [(slot's seat, weapon)], has [9], ammo [9], in_hand, avail [9], cls (a weapon moment's class, -1 another kind))], wait [3]:
    the free slot-frames that waited, by why: no moment eligible in the group, a weapon moment but under 3 slots free, click fire or strafe
    over its share)"""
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
    wcls = weapon_class(F, aux, ix, int(msg["recent"]), float(msg["near"])) if msg["on"]["weapon"] else None
    el, wgt = eligible(F, aux, ix, alive, base, pad, msg["on"], float(msg["w2"]), wcls=wcls, far=float(msg["far"]))
    kf = np.array(msg["kf"], np.float64)
    wpre = np.array(msg["wpre"], np.float64)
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
            if k == "weapon":                                # (3.0g H2) before contact while under its share, where both classes have a seat
                pre_c = wcls[cand] == PRE
                if pre_c.any() and (~pre_c).any():
                    want_pre = wpre[1] <= 0 or wpre[0] / wpre[1] < float(msg["pre"])
                    cand = cand[pre_c] if want_pre else cand[~pre_c]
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
            cls = int(wcls[seat]) if k == "weapon" else -1
            out.append(dict(kind=k, m=m, seat=seat, slots=slots, opts=opts, gifts=gifts, has=has, ammo=ammo, in_hand=hand, avail=av, cls=cls))
            kf[KI[k]] += float(msg["L"][k]) * (N_COPIES[k] - (1 if k == "weapon" and hand in MAIN_W else 0))
            if k == "weapon":
                wpre += (float(cls == PRE), 1.0)
    return out, wait
