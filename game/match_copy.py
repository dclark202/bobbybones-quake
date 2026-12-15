"""(3.0g G1b) One match of the batched game copied whole into another match of the same game (copy_match), and a match's own state read
out (match_view: what the per-match compares of tests/g30 read).

What each piece of the game's state is to one match: game/match_layout.py (made by tests/g30/match_layout_make.py from two games of
different sizes), with the pieces it cannot tell laid down here by hand (HAND). The kinds:

  seat@k    an array whose axis k is the seats: the source's two seats' rows into the copy's two, in the seats' order
  match@k   an array whose axis k is the matches: the source's row into the copy's
  seatlist  a list with an element a seat: the source's two elements (copied) into the copy's two
  seatnum@0 an array a seat whose values are seat numbers (-1 none): copied as seat@0, and the source's seat numbers made the copy's
  seatnum/match@0  an array a match whose values are seat numbers (-1 none): copied as match@0, the seat numbers made the copy's
  slot      the slot's own identity, never copied: its seats' partners and groups, which network plays each seat and under which block
            (a copy lands only in a slot whose seats are played by the same networks under the same blocks: BUILD.md G1b item 2)
  game      the same for every match (the map, the settings, the game-wide frame counters every match steps on alike): nothing to copy
  frame     made anew within a frame before it is read (a frame's scratch): nothing to copy between frames
  special   copied by its own rule below (the engine, the event rows, the aim label's frame dicts, the dice's counts)

The engine: each seat's whole movement state between frames is one playerState_t (game/engine/sim_api.c qsim_save_one / qsim_load_one,
468 bytes); the game's mirror of it (state) is a seat@0 array.

copy_match refuses (ValueError) a path of the game that has no kind: a new piece of state is classified before any copy plays."""
import copy as _copy

import numpy as np

import match_walk as MW
from match_layout import LAYOUT

HAND = {
    # ---- the slot's own identity (game_setup_arena._setup_seats; duel_env_ffa.new_game; the per-seat blocks, game_seats.py)
    "slot": "slot", "grp": "slot", "others": "slot", "foe": "slot", "fidx": "slot", "legs_keep_who": "slot",
    "seat_aim": "slot", "seat_settings": "slot", "react_seat": "slot", "acquire_seat": "slot", "contact_seat": "slot",
    "wown_seat": "slot", "copy_slot": "slot",
    "_cf_enemy": "slot",                                     # (each seat's enemy as the aim label reads it: the group's, made each frame)
    # ---- values that are seat numbers (whose shot or pain sound he last noted; who took an item, the control labels' slots)
    "shot_src": "seatnum@0", "pain_src": "seatnum@0", "ctl_by": "seatnum/match@0",
    # ---- made anew within the frame before they are read
    "_wr": "frame",                                          # (what the input groups keep for the weapon rows: observe() begins it)
    "_en_way": "frame",                                      # (the hunting seats' rows of this frame: _en_reset at step() and observe())
    "kn_hit": "frame", "kn_subs": "frame", "kn_moves": "frame",   # (the frame's knockback: _step_move makes them)
    "item_rows._pk": "frame", "item_rows._heard_back": "frame",   # (the frame's pickups and returns: emptied by observe()'s update)
    "_cf_s0": "frame", "_cf_kept": "frame",                  # (the aim label's frame-start hand and the frame's hand noise: _cf_begin)
    "trip_pick": "frame", "trip_pick_seat": "frame",         # (3.0g H3: the frame's big pickups, made in _big_seq and read by _step_trip_pay)
    # ---- (3.0g H3) the trip's pay: each seat's potential held (copied with its match), the trainer's measure (every match alike)
    "trip_phi": "seat@0", "trip_meas": "game",
    # ---- caches of a pure function (keyed by an object's identity or a standing point): the same answer for any match
    "_en_row_cache": "game", "_en_ways_tables": "game", "_pvs_key": "game",
    "_sm_facts_held": "game",                                # (the small items' places' facts: the map's, held read-only)
    "stats": "game",                                         # (3.0g G2: the game's counters, readouts nothing plays from; some of their
    #                                                          keys are made on a rare event, e.g. knock_now_off, after the layout was made)
    # ---- by their own rule (copy_match)
    "_dice_cnt": "special",                                  # (each site's draws this frame, by owner: the seats' and the match's rows)
    "_ws_pend": "special",                                   # (the weapon readouts' shots of the frame before: seat numbers and weapons)
    "cf.cfa": "special", "cf.hand": "special", "cf.view": "special",   # (the aim label's frames: judged seats by number, all seats' views)
}


def hand_key(path):
    """the HAND entry a path falls under (itself or a path above it), or None"""
    p = path
    while True:
        if p in HAND:
            return p
        cut = max(p.rfind("."), p.rfind("["))
        if cut <= 0:
            return None
        p = p[:cut]


def kind_of(path):
    """the kind of a path: HAND's, else the layout's; a path under a HAND entry (its dict's keys, its object's members) takes its kind"""
    p = path
    while True:
        if p in HAND:
            return HAND[p]
        cut = max(p.rfind("."), p.rfind("["))
        if cut <= 0:
            break
        p = p[:cut]
    return LAYOUT.get(path)


def _rows(kind, i, G=2):
    """(axis, the rows of match i) of a seat@k / match@k kind"""
    what, k = kind.split("@")
    rows = np.arange(G * i, G * i + G) if what in ("seat", "seatnum") else np.array([i])
    return int(k), rows


def match_view(env, m):
    """{path: value} of everything that is match m's own: its seats' rows and its own rows of every seat@k, match@k, seatnum and
    seatlist path (a seat number as its place in the match: seat s of the match is s - 2m), the engine's two players' states (as
    bytes); the frame's own and the game's pieces left out. For comparing a match with another match, or with itself in another game"""
    out = {}
    for path in sorted(MW.walk(env)):
        kind = kind_of(path)
        if kind in ("game", "slot", "frame") or path in ("dice_key",):
            continue
        if kind in (None, "?"):
            raise ValueError("match_view: the game's {} has no kind (game/match_layout.py, match_copy.HAND)".format(path))
        if kind == "special":
            if hand_key(path) == path:                       # (a special path's rule takes it whole: its members are not walked)
                out.update(_special_view(env, path, m))
            continue
        for n_, (c, key) in enumerate(MW.get_all(env, path)):
            v = c[key] if not hasattr(c, "__dict__") or isinstance(c, (dict, list, tuple)) else vars(c)[key]
            tag = path if n_ == 0 else "{}#{}".format(path, n_)
            if kind == "seatlist":
                out[tag] = _copy.deepcopy(list(v[2 * m:2 * m + 2]))
            elif isinstance(v, np.ndarray):
                ax, rows = _rows(kind.split("/")[-1], m, env.G)
                x = np.take(v, rows, axis=ax)
                if kind.startswith("seatnum"):
                    x = np.where(x >= 0, x - env.G * m, x)
                out[tag] = x
    out["engine players"] = b"".join(engine_bytes(env, s) for s in range(env.G * m, env.G * m + env.G))
    return out


def _special_view(env, path, m):
    """match m's part of a special path, its seat numbers as places in the match"""
    G = env.G
    seats = np.arange(G * m, G * m + G)
    out = {}
    if path == "_dice_cnt":
        for sid, cnt in sorted(env._dice_cnt.items()):         # (a site no owner of the match drew: as if not there)
            c = np.concatenate([cnt[seats], cnt[env.n + m:env.n + m + 1]])
            if c.any():
                out["{}.{}".format(path, sid)] = c
    elif path == "_ws_pend" and env._ws_pend is not None:
        s_, w_ = env._ws_pend
        k = np.isin(s_, seats)
        out[path] = (np.asarray(s_)[k] - G * m, np.asarray(w_)[k])
    elif path == "cf.view":
        for t, d in sorted(env.cf.view.items()):
            for nm, v in sorted(d.items()):
                out["{}[{}].{}".format(path, t, nm)] = None if v is None else np.asarray(v)[seats]
    elif path in ("cf.hand", "cf.cfa"):
        for t, d in sorted(getattr(env.cf, path[3:]).items()):
            k = np.isin(d["seats"], seats)
            for nm, v in sorted(d.items()):
                if nm == "hand":
                    out["{}[{}].hand".format(path, t)] = {a: np.asarray(x)[seats] for a, x in sorted(vars(v).items())
                                                          if isinstance(x, np.ndarray) and x.ndim and len(x) == env.n}
                elif nm == "seats":
                    out["{}[{}].seats".format(path, t)] = np.asarray(v)[k] - G * m
                else:
                    out["{}[{}].{}".format(path, t, nm)] = np.asarray(v)[k]
    return out


def engine_bytes(env, seat):
    """seat's whole movement state in the engine (its playerState_t) as bytes"""
    buf = np.zeros(env.w.state_size(), np.uint8)
    env.w.save_one(int(seat), buf)
    return buf.tobytes()


def _put(c, key, v):
    if isinstance(c, (dict, list)):
        c[key] = v
    else:
        setattr(c, key, v)


def _get(c, key):
    return c[key] if isinstance(c, (dict, list, tuple)) else vars(c)[key]


def check_layout(env):
    """the paths of the game now that have no kind (game/match_layout.py, HAND): [] when every piece of state is known"""
    return sorted(p for p in MW.walk(env) if kind_of(p) in (None, "?"))


def copy_match(env, i, j):
    """the whole state of match i copied into match j of the same game (copy_matches of one pair)"""
    copy_matches(env, [(i, j)])


class UnknownState(ValueError):
    """(3.0g G4) the game holds a piece of state of no kind (game/match_layout.py, match_copy.HAND): a copy would not be exact. Raised before
    anything is written; the worker's landing (teacher/train/worker30.py _land) catches it, lands nothing that frame and reports the paths
    (the trainer's FLAG line and the readout d30g.copies.refused)"""

    def __init__(self, paths):
        super().__init__("copy_match: the game holds state of no kind (classify it: game/match_layout.py, match_copy.HAND): {}".format(
            paths[:20]))
        self.paths = list(paths)


def copy_matches(env, pairs):
    """(3.0g G3: every copy of a frame with one walk of the game's state) the whole state of match i copied into match j of the same game,
    both seats, for each (i, j) of pairs, between frames (after a step and its observe) or where the frame's copies land (land: after the
    frame, before observe): every seat@k, match@k, seatlist and seatnum path (seat numbers made j's), the engine's two players, the dice's
    key and frame count (match@0 paths: the copy draws its source's numbers from here on), the special paths by their rules; the slot's
    identity, the frame's scratch and the game's own pieces left as they are. Refuses a game with a piece of state of no kind, a copy into
    itself, a match written twice or read after it was written"""
    pairs = [(int(i), int(j)) for i, j in pairs]
    if not pairs:
        return
    dsts = [j for _, j in pairs]
    if len(set(dsts)) != len(dsts) or set(dsts) & {i for i, _ in pairs}:
        raise ValueError("copy_matches: a match written twice, or both a source and a copy: {}".format(pairs))
    for i, j in pairs:
        if i == j or not (0 <= i < env.M and 0 <= j < env.M):
            raise ValueError("copy_match: matches {} -> {} of a game of {}".format(i, j, env.M))
    paths = sorted(MW.walk(env))
    unknown = sorted(p for p in paths if kind_of(p) in (None, "?"))
    if unknown:
        raise UnknownState(unknown)
    G = env.G
    for path in paths:
        kind = kind_of(path)
        if kind in ("game", "slot", "frame"):
            continue
        if kind == "special":
            if hand_key(path) == path:                       # (its rule takes it whole)
                for i, j in pairs:
                    _special_copy(env, path, i, j)
            continue
        for c, key in MW.get_all(env, path):
            v = _get(c, key)
            if kind == "seatlist":
                for i, j in pairs:
                    for a, b in zip(range(G * i, G * i + G), range(G * j, G * j + G)):
                        v[b] = _copy.deepcopy(v[a])
            elif isinstance(v, np.ndarray):
                what = kind.split("/")[-1]
                for i, j in pairs:
                    ax, rs = _rows(what, i, G)
                    _, rd = _rows(what, j, G)
                    lead = (slice(None),) * ax
                    v[lead + (rd,)] = v[lead + (rs,)]
                    if kind.startswith("seatnum"):
                        x = v[lead + (rd,)]
                        v[lead + (rd,)] = np.where(x >= 0, x + G * (j - i), x)
    for i, j in pairs:                                       # (the engine: each player's whole movement state, playerState_t)
        for a, b in zip(range(G * i, G * i + G), range(G * j, G * j + G)):
            buf = np.zeros(env.w.state_size(), np.uint8)
            env.w.save_one(int(a), buf)
            env.w.load_one(int(b), buf)


def _frame_pickups_copy(env, i, j):
    """(3.0g G3, a copy landed before observe) the frame's pickups and heard returns of match i that observe() reads (item_rows._pk,
    _heard_back: made by this frame's step) given to match j as its own, j's own dropped: the takers', the mates' and the listeners' seat
    numbers made j's, a dropped weapon's match made j"""
    ir = getattr(env, "item_rows", None)
    if ir is None:
        return
    G = env.G
    src, dst = np.arange(G * i, G * i + G), np.arange(G * j, G * j + G)
    sh = G * (j - i)
    pk = {}
    for key, per in ir._pk.items():
        if int(key[0]) in dst:
            continue
        pk[key] = per
    for key, per in ir._pk.items():
        if int(key[0]) in src:
            k2 = (int(key[0]) + sh, key[1]) + ((j,) + tuple(key[3:]) if key[1] == "drop" else tuple(key[2:]))
            pk[k2] = [(int(e[0]) + sh,) + tuple(e[1:]) for e in per]
    ir._pk = pk
    hb = []
    for k, lis in ir._heard_back:
        lis = np.asarray(lis, np.int64)
        hb.append((k, lis[~np.isin(lis, dst)]))
        if np.isin(lis, src).any():
            hb.append((k, lis[np.isin(lis, src)] + sh))
    ir._heard_back = hb


def _special_copy(env, path, i, j):
    G = env.G
    src, dst = np.arange(G * i, G * i + G), np.arange(G * j, G * j + G)
    shift = G * (j - i)
    if path == "_dice_cnt":
        for cnt in env._dice_cnt.values():
            cnt[dst] = cnt[src]
            cnt[env.n + j] = cnt[env.n + i]
    elif path == "_ws_pend":
        if env._ws_pend is not None:
            s_, w_ = (np.asarray(x) for x in env._ws_pend)
            keep = ~np.isin(s_, dst)
            add = np.isin(s_, src)
            s2 = np.concatenate([s_[keep], s_[add] + shift])
            w2 = np.concatenate([w_[keep], w_[add]])
            o = np.argsort(s2, kind="stable")
            env._ws_pend = (s2[o], w2[o])
    elif path == "cf.view":
        for d in env.cf.view.values():
            for v in d.values():
                if isinstance(v, np.ndarray) and v.ndim and len(v) == env.n:
                    v[dst] = v[src]
    elif path in ("cf.hand", "cf.cfa"):
        for t, d in list(getattr(env.cf, path[3:]).items()):
            s_ = np.asarray(d["seats"])
            keep = ~np.isin(s_, dst)
            add = np.isin(s_, src)
            s2 = np.concatenate([s_[keep], s_[add] + shift])
            o = np.argsort(s2, kind="stable")
            new = {}
            for nm, v in d.items():
                if nm == "seats":
                    new[nm] = s2[o]
                elif nm == "hand":                           # (the frame-start hand of every seat: its seat rows)
                    for a, x in vars(v).items():
                        if isinstance(x, np.ndarray) and x.ndim and len(x) == env.n:
                            x[dst] = x[src]
                        elif isinstance(x, dict):
                            for y in x.values():
                                if isinstance(y, np.ndarray) and y.ndim and len(y) == env.n:
                                    y[dst] = y[src]
                    new[nm] = v
                else:
                    a = np.asarray(v)
                    new[nm] = np.concatenate([a[keep], a[add]])[o]
            if len(new["seats"]):
                getattr(env.cf, path[3:])[t] = new
            else:                                            # (no seat of the frame judged any more: no entry, as the game makes none)
                del getattr(env.cf, path[3:])[t]
    else:
        raise ValueError("copy_match: no rule for the special path {}".format(path))


def views_digest(env, matches):
    """{match: {path: digest}} of match_view for each of matches (tests/replay/common.py's digest: what the copy's proof compares)"""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("_replay_common", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                                 "tests", "replay", "common.py"))
    Dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Dg)
    return {int(m): {k: Dg.digest(v) for k, v in match_view(env, int(m)).items()} for m in matches}


class GameMatchCopyPart:
    """(3.0g G1b) copy slots and the copy of a match, on the game (DuelEnv)"""

    def set_copy_slots(self, slots):
        """mark matches as copy slots ([M] bool, or match numbers): a slot that holds a copy of another match of the game; a copy is
        never copied (copy_into refuses a copy slot as the source) and a real match is never overwritten (only a copy slot takes one)"""
        m = np.zeros(self.M, bool)
        s = np.asarray(slots)
        if s.dtype == bool:
            m[:] = s
        else:
            m[s.astype(np.int64)] = True
        self.copy_slot = m
        return m

    def slot_identity(self, i):
        """match i's slot identity: per seat, everything that says which network plays it and under which block (the league's mark, every
        per-seat setting, the per-seat eyes, the delays, the free contact and weapon-own values) -> a list of arrays, two rows each"""
        seats = np.arange(self.G * int(i), self.G * int(i) + self.G)
        out = [np.asarray(self.legs_keep_who)[seats]]
        for d in (getattr(self, "seat_settings", None) or {}, getattr(self, "seat_aim", None) or {}):
            for k in sorted(d):
                out.append(np.asarray(d[k])[seats])
        for nm in ("react_seat", "acquire_seat", "contact_seat", "wown_seat"):
            v = getattr(self, nm, None)
            out.append(None if v is None else np.asarray(v)[seats])
        return out

    def pad_ammo(self, w):
        """(3.0g G2) the ammo weapon w's pad on this map gives (game_step._items_pickups: a weapon pad adds its amount, up to AMMO_MAX),
        or None where the map has no pad of it"""
        for kind, amount, _respawn, cap, _label in self.item_def:
            if kind == "wp" and int(amount) == int(w):
                return float(cap)
        return None

    def give_pad_weapon(self, seat, w):
        """(3.0g G2; the card, section 1) a main weapon he does not own put in seat's hands as its pad gives it: the weapon his, and the
        pad's ammo added by the pickup's own rule (min(AMMO_MAX, his ammo + the pad's amount)). Nothing else of a pickup: no pay, no
        sound, nobody sees it, the pad stays as it is (a copy's given choice, not an event of the match). Refuses a map without the pad
        and a seat that already owns it -> the ammo he holds after"""
        from game_base1_aim import AMMO_MAX                  # (here, not at the top: importing the game's modules loads its settings)
        seat, w = int(seat), int(w)
        cap = self.pad_ammo(w)
        if cap is None:
            raise ValueError("give_pad_weapon: the map has no pad of weapon {}".format(w))
        if bool(self.has[seat, w]):
            raise ValueError("give_pad_weapon: seat {} owns weapon {} already".format(seat, w))
        self.has[seat, w] = True
        self.ammo[seat, w] = min(AMMO_MAX[w], self.ammo[seat, w] + cap)
        return float(self.ammo[seat, w])

    def copy_into(self, i, j):
        """the whole state of real match i copied into copy slot j (copy_match), both of the same networks under the same blocks"""
        self._copy_check(i, j)
        copy_match(self, i, j)

    def land(self, rec, pairs, gifts=()):
        """(3.0g G3) the frame's copies landed after the frame and before its inputs are made (step(land=...)): each real match i copied
        whole into its copy slot j (copy_matches, one walk), the frame's pickups observe() reads given with it, its truth row of the frame
        (info["aux"]: the step's books of the source) the source's; then the gifts (seat, weapon: give_pad_weapon), each one's enemy's truth
        columns of his weapons made again. -> the ammo each gift holds after"""
        for i, j in pairs:
            self._copy_check(i, j)
        copy_matches(self, pairs)
        G = self.G
        aux = rec.info.get("aux") if rec is not None else None
        for i, j in pairs:
            _frame_pickups_copy(self, i, j)
            if aux is not None:
                aux[G * j:G * j + G] = aux[G * i:G * i + G]
        out = []
        for seat, w in gifts:
            out.append(self.give_pad_weapon(int(seat), int(w)))
        if gifts and aux is not None:
            import brain_truth_30f as BT
            from game_base3_instr import AUX_COLS
            C = {c: k for k, c in enumerate(AUX_COLS)}
            if "en_has_rl" in C:
                foe = np.array([int(s) for s, _ in gifts], np.int64)
                BT.enemy_weapons(self, aux, C, foe ^ 1, foe)
        return out

    def _copy_check(self, i, j):
        cs = getattr(self, "copy_slot", None)
        if cs is None or not cs[int(j)] or cs[int(i)]:
            raise ValueError("copy_into {} -> {}: the source must be a real match and the copy a copy slot (set_copy_slots)".format(i, j))
        a, b = self.slot_identity(i), self.slot_identity(j)
        same = [(x is None and y is None) or (x is not None and y is not None and x.shape == y.shape and
                                              np.array_equal(x, y, equal_nan=x.dtype.kind == "f")) for x, y in zip(a, b)]
        if len(a) != len(b) or not all(same):
            raise ValueError("copy_into {} -> {}: the slots' seats are not played by the same networks under the same blocks (the "
                             "identity's members {} differ: {})".format(i, j, [k for k, s_ in enumerate(same) if not s_],
                                                                        [(a[k], b[k]) for k, s_ in enumerate(same) if not s_][:3]))
