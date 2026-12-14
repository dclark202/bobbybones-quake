"""(3.0g G2; docs/runs/3.0g/CARD.md section 1; BUILD.md stage G2 and "Changes after Gemini's review") The copies of the game in the
trainer's rollout: the copy slots, the moments sampled on his seats, a real match copied whole into copy slots of its worker (the game's
side game/match_copy.py, the rollout's teacher/train/copy30.py), one output given on each copy's first frame (teacher/train/draw30.py
Given), the copies played freely for their length, and what the learner reads of them.

The copy slots (setup): in each worker, a share g30_copy_share of its self-play matches and the same share of its league matches (the
last ones of each group: a copy lands only in a slot whose seats are played by the same networks under the same blocks) hold no game of
their own. A free slot is still stepped by the game (the game's step is one batch of every match; a match cannot be left out of it) and
its frames are never learnt from.

A moment (before_frame, on any frame): on a seat the learner plays, of a real match with no moment alive, alive and with the enemy in his
view (the truth's en_in_view), of one kind; each kind has its own switch:

  weapon   his weapon key free: each main weapon (lightning, rail, rockets) he owns or whose pad the map has is played by the game's own
           rule (game/keys_will_play.py weapon=True, an unowned one owned for the test) -> copies: one a main weapon the real match does
           not play (three slots taken; the third a spare where the real match plays a main weapon); an unowned one arrives as its pad
           gives it (game/match_copy.py give_pad_weapon) and is the weapon in his hand
  fire     a click weapon in his hand (rockets, rail, shotgun, grenades) that fires this frame (game_weapons.fire_ready) and his fire
           finger free (keys_will_play fire=True plays both) -> one copy: the option the real match does not play
  strafe   the enemy fired at him within the last 0.5 s (the truth's en_shoot_me) with an instant weapon in hand (the truth's en_weapon:
           rail, lightning, the machine guns, the shotgun), his strafe fingers free (every strafe key played as drawn, with a jump key
           drawn that spends a key of the hand's budget first) -> two copies: the options the real match does not play

A free slot takes click fire while click fire's planned copy frames are under g30_cap_fire of the worker's, else strafe while under
g30_cap_strafe, else weapon (each where a moment of the kind is eligible in the slot's group and enough slots are free); a weapon moment
where he owns two or more main weapons loaded is drawn g30_weapon_loaded2 times as readily. The draw among the eligible seats is the
sampler's own generator (not play: no match's play reads it).

On the copy's first frame the draw (draw30.frame) replaces his draw of the kind's output by the copy's option, worked out from the real
match's own on the same frame, and checks the game plays it (a moment whose copy the game would not play is cancelled: its copies are
spares). From the next frame he is free. A copy ends after g30_len_<kind> frames, or after the frame its moment's seat dies or its match's
round ends (early); the frame after its last is played once more (its value output values the copy's end) and the slot is free after it.
A copy running at a rollout's end carries on into the next rollout.

What the rollout keeps (rs, R): per frame and seat b_gst (0 a real match's seat, 1 a copy's frame, 2 a copy slot's frame nobody learns
from: free, spare, or the frame valuing a copy's end), b_gmark (bits: START a copy's first frame, its memory restarted from the stored
memory; GIVEN the given output on this frame; CUT a copy's last frame, a cut valued by his value output on the next frame, not a death
or a round's end; MOMENT the real match's frame of a moment), b_gout (the output given or concerned, -1 none), b_glp (that output's own
log-chance inside the frame's joint b_logp, so the learner can leave it out), b_dgame (the game's own done flags: b_done also holds the
break before every copy's first frame, so no trace, memory or label of the learner runs across it); the memory at each copy's start
(his memory, the brain's state, the item picker's state of the copy's seats); per moment credited (every option's frames inside the
rollout): its kind, options played (the real match's first), each option's seat, chance (his real chances on the real match's frame;
weapon: "press nothing" and "press the held weapon's key" one option), owned (the weapon was his before the copy), frames, early end, and
its value parts: ret1 the pay over its frames plus the value output at its end, discounted at gamma, ret2 the same of the long pay with
the long value at (gamma, long_gamma) (the usual advantage adds long_c x (long - short)), each cut where its match's round ends."""
import time

import numpy as np
import torch

from teacher.train import copy30
from teacher.train.draw30 import KIND_OUT, MAIN_W, Given
from teacher.train import game30 as _game30  # noqa: F401  (puts game/ on the path)
import keys_will_play as KWP  # noqa: E402
from game_base1_aim import AMMO_MAX  # noqa: E402
from game_base1_const import FINGER_HOLD, NW, RL, RG, LG, MG, SG, GL, HMG  # noqa: E402,F401
from game_weapons import fire_ready  # noqa: E402

KINDS = ("weapon", "fire", "strafe")
KI = {k: i for i, k in enumerate(KINDS)}
N_COPIES = dict(weapon=3, fire=1, strafe=2)
CLICK_W = (RL, RG, SG, GL)
INSTANT_W = (RG, LG, MG, SG, HMG)
FREE, RUN, END, SPARE = 0, 1, 2, 3                           # a copy slot's state
ST_REAL, ST_COPY, ST_IDLE = 0, 1, 2                          # a seat's frame (b_gst)
START, GIVEN, CUT, MOMENT = 8, 1, 2, 4                       # b_gmark's bits
MAX_OPT = 4
LEFT_1S = 40                                                 # frames: a weapon copy that left the given weapon within this (the readout)


def setup(ctx):
    """the copy slots marked in every worker (the "copy_slots" message) and the manager on ctx.G30; ctx.G30 None where no match is a copy
    slot (g30_copy_share 0)"""
    a = ctx.a
    ctx.G30 = None
    if float(a.g30_copy_share) <= 0.0:
        return None
    if not (a.g30_weapon_on or a.g30_fire_on or a.g30_strafe_on):
        raise SystemExit("NOT STARTED: copy slots (g30_copy_share {}) with every kind of moment off".format(a.g30_copy_share))
    if any(int(g_) != 2 for g_ in ctx.w_group):
        raise SystemExit("NOT STARTED: the copies are built for matches of two seats")
    G = Copies(ctx)
    for w, p in enumerate(ctx.pipes):
        p.send(("copy_slots", G.slot[G.mbase[w]:G.mbase[w + 1]]))
    for p in ctx.pipes:
        p.recv()
    ctx.G30 = G
    print("3.0g copies: {} copy slots of {} matches (a share {:.4f} of each group of each worker); kinds on: {}; lengths {}".format(
        int(G.slot.sum()), G.M, float(a.g30_copy_share), [k for k in KINDS if G.on[k]], G.L), flush=True)
    return G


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


class Copies:
    """the copies' state over the run (see the module's note). Matches are numbered over the workers (worker w's match m is
    mbase[w] + m; its seats 2 x that and the next, as the rollout's seats)"""

    def __init__(self, ctx):
        a = ctx.a
        self.on = dict(weapon=bool(a.g30_weapon_on), fire=bool(a.g30_fire_on), strafe=bool(a.g30_strafe_on))
        self.L = dict(weapon=int(a.g30_len_weapon), fire=int(a.g30_len_fire), strafe=int(a.g30_len_strafe))
        self.cap = dict(fire=float(a.g30_cap_fire), strafe=float(a.g30_cap_strafe))
        self.w2 = float(a.g30_weapon_loaded2)
        self.gamma, self.long_gamma = float(a.gamma), float(a.long_gamma)
        self.W = len(ctx.w_match)
        self.mbase = np.concatenate([[0], np.cumsum(ctx.w_match)]).astype(np.int64)
        self.M = int(self.mbase[-1])
        self.wk = np.concatenate([np.full(m_, w_) for w_, m_ in enumerate(ctx.w_match)]).astype(np.int64)
        self.loc = np.concatenate([np.arange(m_) for m_ in ctx.w_match]).astype(np.int64)
        self.grp = np.concatenate([(np.arange(m_) >= m_ // 2).astype(np.int64) for m_ in ctx.w_match])   # 0 self-play, 1 league
        self.slot = np.zeros(self.M, bool)
        share = float(a.g30_copy_share)
        for w in range(self.W):
            for g in (0, 1):
                ms = np.nonzero((self.wk == w) & (self.grp == g))[0]
                k = int(round(share * len(ms)))
                if k:
                    self.slot[ms[-k:]] = True
        self.state = np.zeros(self.M, np.int64)
        self.mom = np.full(self.M, -1, np.int64)             # a slot's moment
        self.age = np.zeros(self.M, np.int64)
        self.real_mom = np.full(self.M, -1, np.int64)        # a real match's moment alive
        self.kf = np.zeros((self.W, len(KINDS)))             # the copy frames each worker's moments planned, by kind (the shares)
        self.moments = {}
        self.next_id = 0
        self.rng = np.random.default_rng(int(a.seed) + 77031)
        self.pad = np.full((ctx.N, NW), np.nan)              # the ammo each seat's map's pad of a weapon gives (NaN: no pad)
        self._pads_known = False
        self.roll = 0

    # ---- one rollout
    def begin(self, ctx, rs, T):
        N = ctx.N
        rs.b_gst = torch.zeros(T, N, dtype=torch.int8)
        rs.b_gmark = torch.zeros(T, N, dtype=torch.int8)
        rs.b_gout = torch.full((T, N), -1, dtype=torch.int8)
        rs.b_glp = torch.zeros(T, N, dtype=torch.float32)
        rs.b_dgame = torch.zeros(T, N, device=ctx.dev)
        rs.G30_GIVEN = None
        rs.G30_STARTS = []
        rs.G30_ROLL = self.roll                              # the rollout's number (the moments sampled in it carry it)
        self.roll += 1
        rs.G30_CNT = dict(sampled=np.zeros(3, np.int64), cancelled=np.zeros(3, np.int64), spare=0, copy_frames=np.zeros(3, np.int64),
                          slot_frames=0, idle_frames=0, owned=np.zeros(4, np.int64), loaded=np.zeros(4, np.int64),
                          given=np.zeros(NW, np.int64), gifts=np.zeros(NW, np.int64), ended=np.zeros(3, np.int64),
                          early=np.zeros(3, np.int64), death=np.zeros(3, np.int64), w_copies=0, w_left_1s=0,
                          his_frames=np.zeros(3, np.int64), wait=np.zeros(3, np.int64),
                          secs=dict(eligible=0.0, sample=0.0, land=0.0, draw=0.0, frame=0.0, end=0.0))
        if not self._pads_known:
            for w, p in enumerate(ctx.pipes):
                p.send(("pad_ammo", None))
            for w, p in enumerate(ctx.pipes):
                pa = np.asarray(p.recv(), np.float64)
                self.pad[ctx.w_off[w]:ctx.w_off[w + 1]] = pa[None, :]
            self._pads_known = True

    def seats_of(self, gm):
        return np.array([2 * int(gm), 2 * int(gm) + 1], np.int64)

    # ---- eligibility (the game's own rules on the fingers' state before the frame)
    def eligible(self, ctx, rs):
        """{kind: bool [N]} the seats a moment of the kind may be sampled on this frame, and the weapon moments' weights [N]"""
        N = ctx.N
        F = rs.FING_
        aux = rs.aux
        ix = rs.AUXI_
        mine = rs.MINE_F.cpu().numpy() & (np.asarray(F.script) == 0)
        alive = (rs.FG_["st"][:, 5] > 0).cpu().numpy()
        gm = np.arange(N) // 2
        real = ~self.slot[gm] & (self.real_mom[gm] < 0)
        base = mine & alive & real & (aux[:, ix["en_in_view"]] > 0.5) & ~(np.asarray(F.rsp_wait) > 0)
        out = {k: np.zeros(N, bool) for k in KINDS}
        wgt = np.ones(N)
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
        zero[:, 0] = 1                                       # (no forward/back, no strafe: the keys asked one at a time)
        zero[:, 1] = 1
        if self.on["weapon"]:
            avail = has | ~np.isnan(self.pad[idx])           # (a weapon he owns, or whose pad the map has: it can be given)
            Fw = _fingers_rows(F, idx, has=avail)
            ok = np.ones(n, bool)
            for w in MAIN_W:
                d = zero.copy()
                d[:, 6] = np.where(in_hand == w, 0, w + 1)
                _, wp = KWP.keys_will_play(Fw, d, who=who, weapon=True)
                ok &= (wp == w) | ~avail[:, w]
            n_av = avail[:, list(MAIN_W)].sum(1)
            out["weapon"][idx] = ok & (n_av >= 2)            # (at least one option besides the real match's own)
            loaded = (has & (ammo > 0))[:, list(MAIN_W)].sum(1)
            wgt[idx] = np.where(loaded >= 2, self.w2, 1.0)
        if self.on["fire"]:
            ok = np.isin(in_hand, CLICK_W) & np.asarray(fire_ready(Fi, in_hand), bool)
            for f in (0, 1):
                d = zero.copy()
                d[:, 5] = f
                _, fp = KWP.keys_will_play(Fi, d, who=who, fire=True)
                ok &= fp == f
            out["fire"][idx] = ok
        if self.on["strafe"]:
            ok = (aux[idx, ix["en_shoot_me"]] > 0.5) & np.isin(aux[idx, ix["en_weapon"]].astype(np.int64), INSTANT_W)
            jump_down = np.asarray(Fi.key_last)[:, 2] == 1
            for v in (0, 1, 2):
                d = zero.copy()
                d[:, 1] = v
                d[:, 2] = np.where(jump_down, 0, 1)          # (the thumb changes first and spends a key of the budget)
                kp = KWP.keys_will_play(Fi, d, who=who)
                ok &= kp[:, 1] == v
            out["strafe"][idx] = ok
        return out, wgt

    def _pick_kind(self, w, avail):
        tot = float(self.kf[w].sum())
        for k in ("fire", "strafe"):
            if k in avail and (tot <= 0.0 or self.kf[w, KI[k]] / tot < self.cap[k]):
                return k
        return "weapon" if "weapon" in avail else None

    # ---- before a frame's networks: moments sampled, copies landed
    def before_frame(self, ctx, rs, t):
        N = ctx.N
        T0_ = time.perf_counter()
        free = self.slot & (self.state == FREE)
        lands = []                                           # (moment id, worker, source match (local), slot (global), rank)
        if free.any() and any(self.on.values()):
            el, wgt = self.eligible(ctx, rs)
            T1_ = time.perf_counter()
            rs.G30_CNT["secs"]["eligible"] += T1_ - T0_
            T0_ = T1_
            if not any(v.any() for v in el.values()):
                rs.G30_CNT["wait"][0] += int(free.sum())
            else:
                taken = np.zeros(self.M, bool)
                for w in range(self.W):
                    for g in (0, 1):
                        fs = list(np.nonzero(free & (self.wk == w) & (self.grp == g))[0])
                        while fs:
                            rm = (self.wk == w) & (self.grp == g) & ~self.slot & ~taken
                            seat_ok = {k: el[k] & np.repeat(rm, 2) for k in KINDS}
                            avail = {k for k in KINDS if seat_ok[k].any() and len(fs) >= N_COPIES[k]}
                            k = self._pick_kind(w, avail)
                            if k is None:                    # (why the free slots left wait: no moment of any kind eligible in
                                any_ = {k_ for k_ in KINDS if seat_ok[k_].any()}   # the group; a weapon moment eligible but under
                                why = (0 if not any_ else 1 if "weapon" in any_ and len(fs) < N_COPIES["weapon"]   # 3 slots free;
                                       else 2)                                          # click fire or strafe over its share)
                                rs.G30_CNT["wait"][why] += len(fs)
                                break
                            cand = np.nonzero(seat_ok[k])[0]
                            p = wgt[cand] if k == "weapon" else np.ones(len(cand))
                            seat = int(cand[self.rng.choice(len(cand), p=p / p.sum())])
                            gm = seat // 2
                            taken[gm] = True
                            mid = self.next_id
                            self.next_id += 1
                            slots = [fs.pop(0) for _ in range(N_COPIES[k])]
                            F = rs.FING_
                            has = np.asarray(F.has, bool)[seat]
                            ammo = np.asarray(F.ammo)[seat]
                            self.moments[mid] = dict(id=mid, kind=k, w=w, gm=int(gm), seat=seat, side=seat % 2, t=t, slots=slots,
                                                     left=len(slots), avail=np.array([has[x] or not np.isnan(self.pad[seat, x])
                                                                                      for x in range(NW)]),
                                                     owned=has.copy(), in_hand=int(np.asarray(F.weapon)[seat]), rollout=rs.G30_ROLL,
                                                     ended={}, cancelled=False, real=None, chance=None, options=None, copy_seat={},
                                                     early={}, lens={})
                            self.real_mom[gm] = mid
                            for r_, j in enumerate(slots):
                                self.state[j], self.mom[j], self.age[j] = RUN, mid, 0
                                lands.append((mid, w, int(self.loc[gm]), int(j), r_))
                            self.kf[w, KI[k]] += self.L[k] * (N_COPIES[k] - (1 if k == "weapon" and
                                                                             self.moments[mid]["in_hand"] in MAIN_W else 0))
                            rs.G30_CNT["sampled"][KI[k]] += 1
                            if k == "weapon":
                                mw = list(MAIN_W)
                                rs.G30_CNT["owned"][int(has[mw].sum())] += 1
                                rs.G30_CNT["loaded"][int((has & (ammo > 0))[mw].sum())] += 1
        T1_ = time.perf_counter()
        rs.G30_CNT["secs"]["sample"] += T1_ - T0_
        T0_ = T1_
        given = None
        if lands:
            by_w = {}
            for (mid, w, i, j, r_) in lands:
                by_w.setdefault(w, []).append((i, int(self.loc[j])))
            for w, lst in by_w.items():
                ctx.pipes[w].send(("copy", lst))
            reps = {w: ctx.pipes[w].recv() for w in by_w}
            rows, src, kind, rank = [], [], [], []
            copy30.copy_rows(ctx, rs, np.concatenate([self.seats_of(self.moments[mid]["gm"]) for (mid, *_r) in lands]),
                             np.concatenate([self.seats_of(j) for (_m, _w, _i, j, _r) in lands]))   # (every landing of the frame at once)
            for (mid, w, i, j, r_) in lands:
                m = self.moments[mid]
                s_dst = self.seats_of(j)
                dk = np.asarray(reps[w]["dice"], np.int64)[s_dst - ctx.w_off[w]]
                if not (np.array_equal(dk[:, 0], rs.DICE_.key[torch.as_tensor(s_dst)].cpu().numpy())
                        and np.array_equal(dk[:, 1], rs.DICE_.frame[torch.as_tensor(s_dst)].cpu().numpy())):
                    raise RuntimeError("a copy's dice in the game and in the rollout differ (slot {})".format(j))
                if t > 0:                                    # (the break: no trace, memory or label runs from the slot's frame before)
                    rs.b_done[t - 1, torch.as_tensor(s_dst, device=rs.b_done.device)] = 1.0
                    fi = rs.SI_F[torch.as_tensor(s_dst, device=rs.SI_F.device)]
                    fi = fi[fi >= 0]
                    if len(fi):
                        rs.FDN_[t - 1, fi] = 1.0
                mine = rs.MINE_F[torch.as_tensor(s_dst, device=rs.MINE_F.device)].cpu().numpy()
                keep = s_dst[mine]
                if len(keep):
                    kt = torch.as_tensor(keep, device=rs.h.device)
                    rs.G30_STARTS.append(dict(t=t, seats=torch.as_tensor(keep), h=rs.h[kt].detach().cpu().clone(),
                                              bs=copy30.rows_of(rs.BS_, keep, N), h2s=copy30.rows_of(ctx.H2S, keep, N)))
                rs.b_gmark[t, torch.as_tensor(s_dst)] |= START
                rows.append(int(s_dst[m["side"]]))
                src.append(int(m["seat"]))
                kind.append(m["kind"])
                rank.append(r_)
                m["copy_seat"][j] = int(s_dst[m["side"]])
            given = Given(rows, src, kind, rank)
            given.avail = {int(r): self.moments[mid]["avail"] for r, (mid, *_r) in zip(rows, lands)}
            given.pad = self.pad
            given.slot_of = {int(r): int(j) for r, (_m, _w, _i, j, _rk) in zip(rows, lands)}
        rs.G30_GIVEN = given
        rs.G30_CNT["secs"]["land"] += time.perf_counter() - T0_
        slot_seats = np.repeat(self.slot, 2)
        st = np.where(slot_seats, ST_IDLE, ST_REAL).astype(np.int8)
        run_seats = np.repeat(self.slot & (self.state == RUN), 2)
        st[run_seats] = ST_COPY
        rs.b_gst[t] = torch.from_numpy(st)

    # ---- after the frame's draw (before the workers step): options, validity, chances, gifts, marks
    def after_draw(self, ctx, rs, t, D, logits):
        gv = D.get("given")
        if gv is None:
            return
        T0_ = time.perf_counter()
        lg = logits.detach().double()
        OF = ctx.OFFS
        gifts = {}
        for i in range(len(gv.rows)):
            row, j = int(gv.rows[i]), gv.slot_of[int(gv.rows[i])]
            mid = int(self.mom[j])
            m = self.moments[mid]
            o = int(gv.option[i])
            if m["real"] is None:                            # (the real match's option and his chances on its frame, once a moment)
                k, s = m["kind"], m["seat"]
                m["real"] = int(gv.real[i])
                jo = KIND_OUT[k]
                p = torch.softmax(lg[s, OF[jo]:OF[jo + 1]], -1).cpu().numpy()
                m["p_out"] = p
                rs.b_gmark[t, s] |= MOMENT
                rs.b_gout[t, s] = jo
            if o < 0 or not bool(gv.valid[i]):
                if o >= 0:
                    m["cancelled"] = True
                else:
                    rs.G30_CNT["spare"] += 1
                self.state[j] = SPARE
                continue
            m.setdefault("given", {})[j] = o
            rs.b_gmark[t, row] |= GIVEN
            rs.b_gout[t, row] = KIND_OUT[m["kind"]]
            if m["kind"] == "weapon":
                rs.G30_CNT["given"][o] += 1
                if getattr(gv, "gift", {}).get(row) is not None:
                    gifts.setdefault(int(self.wk[j]), []).append((row - ctx.w_off[int(self.wk[j])], o, gv.gift[row]))
                    rs.G30_CNT["gifts"][o] += 1
        for mid in {int(self.mom[gv.slot_of[int(r)]]) for r in gv.rows}:
            m = self.moments[mid]
            if m["cancelled"]:                               # (a copy the game would not play: the moment's copies are all spares)
                for j in m["slots"]:
                    self.state[j] = SPARE
                rs.G30_CNT["cancelled"][KI[m["kind"]]] += 1
                rs.b_gmark[t, m["seat"]] &= ~MOMENT
                rs.b_gout[t, m["seat"]] = -1
            m["left"] = self._left(mid, m)
            if m["left"] == 0:
                self.real_mom[m["gm"]] = -1
            m["options"] = [m["real"]] + [m.get("given", {}).get(j) for j in m["slots"] if self.state[j] == RUN]
        for w, lst in gifts.items():                         # (the gifts given in the game before it steps: the pickup's own rule)
            ctx.pipes[w].send(("gift", [(s_, wp_) for s_, wp_, _a in lst]))
            got = ctx.pipes[w].recv()
            want = [a_ for _s, _w, a_ in lst]
            if not np.allclose(np.asarray(got, np.float64), np.asarray(want, np.float64)):
                raise RuntimeError("a gift's ammo in the game {} and in the rollout's fingers {} differ".format(got, want))
        sp = np.repeat(self.slot & (self.state == SPARE), 2)
        if sp.any():
            rs.b_gst[t, torch.from_numpy(sp)] = ST_IDLE
            rs.b_gmark[t, torch.from_numpy(sp)] &= ~(START | GIVEN)
            rs.b_gout[t, torch.from_numpy(sp)] = -1
        rs.G30_CNT["secs"]["draw"] += time.perf_counter() - T0_

    def _left(self, mid, m):
        """the copies of moment mid still running or valuing their end (a slot of its list may since hold a newer moment's copy)"""
        return int(sum(int(self.mom[x]) == int(mid) and self.state[x] in (RUN, END) for x in m["slots"]))

    def learn_mask(self, rs, t, dev):
        """[N] float: 1 on a real match's seat's frame; 0 on every copy slot's frame (G2: the learner takes no copy frame before stage G3
        restarts its memories at a copy's start)"""
        return (rs.b_gst[t] == ST_REAL).float().to(dev)

    def after_logp(self, rs, t, lps, masks):
        """b_glp: the given or concerned output's own term of b_logp (its log-chance under its mask) on the frame's marked seats"""
        go = rs.b_gout[t]
        sel = torch.nonzero(go >= 0, as_tuple=True)[0]
        for i in sel.tolist():
            j = int(go[i])
            v = lps[j][i] if masks[j] is None else lps[j][i] * masks[j][i]
            rs.b_glp[t, i] = float(v)

    # ---- after the frame's replies: copies age and end, slots free
    def after_frame(self, ctx, rs, t, done, died):
        T0_ = time.perf_counter()
        rs.b_dgame[t] = done
        dn = done.detach().cpu().numpy() > 0.5
        for j in np.nonzero(self.slot & ((self.state == END) | (self.state == SPARE)))[0]:
            mid = int(self.mom[j])
            self.state[j], self.mom[j] = FREE, -1
            m = self.moments.get(mid)
            if m is not None:
                m["left"] = self._left(mid, m)
                if m["left"] == 0:
                    self.real_mom[m["gm"]] = -1
                    if m["rollout"] != rs.G30_ROLL or m["cancelled"]:
                        self.moments.pop(mid, None)
        rs.G30_CNT["slot_frames"] += int(self.slot.sum())
        rs.G30_CNT["idle_frames"] += int((self.slot & (self.state != RUN)).sum())
        in_hand = np.asarray(rs.FING_.weapon, np.int64)        # (the weapon in each seat's hand after this frame's step)
        mine = rs.MINE_F.cpu().numpy()
        for j in np.nonzero(self.slot & (self.state == RUN))[0]:
            m = self.moments[int(self.mom[j])]
            rs.G30_CNT["copy_frames"][KI[m["kind"]]] += 1
            rs.G30_CNT["his_frames"][KI[m["kind"]]] += int(mine[2 * j]) + int(mine[2 * j + 1])   # (his seats' copy frames: the learner's)
            self.age[j] += 1
            s = int(m["copy_seat"][j])
            if m["kind"] == "weapon" and self.age[j] <= LEFT_1S and int(in_hand[s]) != int(m["given"][j]):
                m.setdefault("left_1s", set()).add(int(j))   # (he left the given weapon within 1 s of the given frame)
            d_, x_ = bool(dn[s]), bool(died[s])
            if self.age[j] >= self.L[m["kind"]] or d_ or x_:
                self.state[j] = END
                m["ended"][j] = t
                m["lens"][j] = int(self.age[j])
                m["early"][j] = bool(self.age[j] < self.L[m["kind"]])
                rs.b_gmark[t, torch.as_tensor(self.seats_of(j))] |= CUT
                rs.G30_CNT["ended"][KI[m["kind"]]] += 1
                rs.G30_CNT["early"][KI[m["kind"]]] += int(m["early"][j])
                rs.G30_CNT["death"][KI[m["kind"]]] += int(x_ and m["early"][j])
                if m["kind"] == "weapon":
                    rs.G30_CNT["w_copies"] += 1
                    rs.G30_CNT["w_left_1s"] += int(int(j) in m.get("left_1s", ()))

        rs.G30_CNT["secs"]["frame"] += time.perf_counter() - T0_

    # ---- the rollout's end: the credited moments' records
    def end_rollout(self, ctx, rs, T):
        """-> dict(rec: the credited moments' records as tensors (None: none), starts: the memories at the copies' starts, counts)"""
        T0_ = time.perf_counter()
        rew, val, rl, val2 = rs.b_rew, rs.b_val, rs.b_rl, rs.b_val2
        dg = rs.b_dgame
        died = rs.b_aux[:T, :, rs.AUXI_["died"]].float() > 0.5
        recs = []
        for mid in [m_ for m_, m in self.moments.items() if m["rollout"] == rs.G30_ROLL]:
            m = self.moments[mid]
            if m["cancelled"] or m["real"] is None:
                continue
            L = self.L[m["kind"]]
            t0, s = m["t"], m["seat"]
            gvn = m.get("given", {})
            run_slots = [j for j in m["slots"] if j in gvn and j in m["ended"]]
            if not gvn or len(run_slots) != len(gvn):
                continue                                     # (a copy still running at the rollout's end: play only, no credit record)
            Lr = None                                        # (the real match's own frames: the same rule, its own death or round end)
            for k in range(L):
                if t0 + k >= T:
                    break
                if bool(dg[t0 + k, s] > 0.5) or bool(died[t0 + k, s]) or k == L - 1:
                    Lr = k + 1
                    break
            if Lr is None or t0 + Lr > T or any(t0 + m["lens"][j] > T for j in run_slots):
                continue
            opts = [(m["real"], s, Lr, Lr < L)] + [(gvn[j], m["copy_seat"][j], m["lens"][j], m["early"][j]) for j in run_slots]
            rec = dict(kind=KI[m["kind"]], seat=s, t=t0, n=len(opts))
            o_, se_, ln_, ea_, ow_, ch_, r1_, r2_ = [], [], [], [], [], [], [], []
            p = m["p_out"]
            for (o, ss, ln, ea) in opts:
                o_.append(o)
                se_.append(ss)
                ln_.append(ln)
                ea_.append(ea)
                if m["kind"] == "weapon":
                    ow_.append(bool(m["owned"][o]))
                    ch_.append(float(p[0] + p[o + 1]) if o == m["in_hand"] else float(p[o + 1]))
                else:
                    ow_.append(True)
                    ch_.append(float(p[o]))
                r1, r2 = self._value(rew, val, rl, val2, dg, ss, t0, ln)
                r1_.append(r1)
                r2_.append(r2)
            pad = MAX_OPT - len(opts)
            rec.update(opt=o_ + [-1] * pad, oseat=se_ + [-1] * pad, length=ln_ + [0] * pad, early=ea_ + [False] * pad,
                       owned=ow_ + [False] * pad, chance=ch_ + [0.0] * pad, ret1=r1_ + [0.0] * pad, ret2=r2_ + [[0.0, 0.0]] * pad)
            recs.append(rec)
            self.moments.pop(mid, None) if m["left"] == 0 else None
        for mid in [m_ for m_, m in self.moments.items() if m["rollout"] == rs.G30_ROLL and m["left"] == 0]:
            self.moments.pop(mid, None)
        rs.G30_CNT["secs"]["end"] += time.perf_counter() - T0_
        out = dict(starts=rs.G30_STARTS, counts={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rs.G30_CNT.items()},
                   kf=self.kf.sum(0).tolist(), credited=np.bincount([r["kind"] for r in recs], minlength=3).tolist(), rec=None)
        if recs:
            out["rec"] = dict(kind=torch.tensor([r["kind"] for r in recs], dtype=torch.int8),
                              seat=torch.tensor([r["seat"] for r in recs], dtype=torch.long),
                              t=torch.tensor([r["t"] for r in recs], dtype=torch.long),
                              n=torch.tensor([r["n"] for r in recs], dtype=torch.int8),
                              opt=torch.tensor([r["opt"] for r in recs], dtype=torch.int8),
                              oseat=torch.tensor([r["oseat"] for r in recs], dtype=torch.long),
                              length=torch.tensor([r["length"] for r in recs], dtype=torch.int16),
                              early=torch.tensor([r["early"] for r in recs], dtype=torch.bool),
                              owned=torch.tensor([r["owned"] for r in recs], dtype=torch.bool),
                              chance=torch.tensor([r["chance"] for r in recs], dtype=torch.float32),
                              ret1=torch.tensor([r["ret1"] for r in recs], dtype=torch.float32),
                              ret2=torch.tensor([r["ret2"] for r in recs], dtype=torch.float32))
        return out

    def _value(self, rew, val, rl, val2, dg, s, t0, n):
        """an option's value parts over frames t0 .. t0 + n - 1 of seat s: (the pay discounted at gamma plus gamma^n x the value output
        on the frame after, [the long pay at (gamma, long_gamma) plus the long value's two outputs likewise]); a round's end inside
        stops the sum and takes no value after it"""
        g1, g2 = self.gamma, np.array([self.gamma, self.long_gamma])
        r1, r2, d1, d2 = 0.0, np.zeros(2), 1.0, np.ones(2)
        cut = False
        for k in range(n):
            tt = t0 + k
            r1 += d1 * float(rew[tt, s])
            r2 += d2 * float(rl[tt, s])
            d1 *= g1
            d2 = d2 * g2
            if float(dg[tt, s]) > 0.5:
                cut = True
                break
        if not cut:
            r1 += d1 * float(val[t0 + n, s])
            r2 += d2 * val2[t0 + n, s].double().cpu().numpy()
        return r1, [float(r2[0]), float(r2[1])]
