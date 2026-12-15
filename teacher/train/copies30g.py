"""(3.0g G2, G3; docs/runs/3.0g/CARD.md section 1; BUILD.md stage G2, "Changes after Gemini's review" and "The owner's answers") The copies
of the game in the trainer's rollout: the copy slots, the moments sampled on his seats, a real match copied whole into copy slots of its
worker, one output given on each copy's first frame (teacher/train/draw30.py Given), the copies played freely for their length, and what the
learner reads of them (teacher/train/learn30g.py, credit30g.py, critic30g.py).

The copy slots (setup): in each worker, a share g30_copy_share of its self-play matches and the same share of its league matches (the
last ones of each group: a copy lands only in a slot whose seats are played by the same networks under the same blocks) hold no game of
their own. A free slot is still stepped by the game (the game's step is one batch of every match; a match cannot be left out of it) and
its frames are never learnt from.

The moments (G3: drawn inside the worker's step, teacher/train/moments30g.py, which says their rules and the draw): with each step message
the trainer sends what the worker cannot know (step_message: his seats, the slots free on the next frame, the real matches that may take a
moment then, the copy frames each kind has had, the strafe weights); the worker draws the next frame's moments once the frame has played
and lands their copies before the frame's inputs are made (game/match_copy.py land: one walk of the game's state for every copy, a gift in
his inputs on the given frame); its reply names them (after_reply) and the trainer registers them before the next frame's networks
(before_frame: the rollout's own rows copied, copy30.copy_rows, but those the game made for the copy itself, copy30.GAME_MADE).

On the copy's first frame the draw (draw30.frame) replaces his draw of the kind's output by the copy's option (weapon: the main weapon given
when it landed, a spare where the real match plays it; fire, strafe: an option the real match does not play on the same frame), and checks
the game plays it (a moment whose copy the game would not play is cancelled: its copies are spares). From the next frame he is free, but
(3.0g H2, BUILD.md "The second build"; the owner's exception for copies, W-198) in a weapon copy the given weapon is kept from the frame
after the given frame until its release (keep_rows, draw30.Keep: his weapon key replaced where it would leave it; every other output his
own), the release decided after each frame (_keep_step): its first shot (g30_weapon_keep "shot") or its being up ("up"), the enemy out of
his view g30_keep_sight frames in a row once seen in the copy, the weapon out of his hand or ammo by the game's doing, or the copy's end;
from the frame after the release every weapon is free. Those frames are marked KEPT: the learner leaves the weapon key out of their joint
log-chance and of the usual pay's term (learn30g.given_at), and a winning owned option's credit is spread over them (credit30g). Nothing of
it exists outside a copy slot: a real match's seat, a check's or the server's is never kept (keep_rows refuses; the checks and the server
never pass a Keep to the draw: tests/g30/test_keep_reach.py). A copy
ends after g30_len_<kind> frames, or after the frame its moment's seat dies or its match's round ends (early); the frame after its last is
played once more (it values the copy's end) and the slot is free after it. A copy running at a rollout's end carries on into the next
rollout.

What the rollout keeps (rs, R): per frame and seat b_gst (0 a real match's seat, 1 a copy's frame, 2 a copy slot's frame nobody learns
from: free, spare, or the frame valuing a copy's end), b_gmark (bits: START a copy's first frame, its memory restarted from the stored
memory; GIVEN the given output on this frame; KEPT (H2) a weapon copy's frame with the given weapon kept; CUT a copy's last frame, a cut valued by the critic that sees the truth on the next frame, not
a death or a round's end; MOMENT the real match's frame of a moment), b_gout (the output given or concerned, -1 none), b_glp (on a MOMENT
frame the concerned output's own log-chance, left out of b_logp and put back where the moment gets no credit term), b_dgame (the game's
own done flags: b_done also holds the break before every copy's first frame), b_truth (the critic's truth rows, game/critic_truth.py); the
memory at each copy's start (his memory, the brain's state, the item picker's state of the copy's seats); per moment credited (every
option's frames inside the rollout): its kind, (H2) a weapon moment's class (moments30g: before contact, in view near, in view beyond
lightning's reach), each option's kept frames after its given frame, the weapon in his hand, the options played (the real match's first), each option's seat,
chance (his real chances on the real match's frame; weapon: "press nothing" and the held weapon's key one option), owned (the weapon was his
before the copy), frames, early end, and its pay parts: pay1 the pay over its frames discounted at gamma, pay2 the long pay at (gamma,
long_gamma), disc1, disc2 the discounts its end's value takes (0 where its match's round ended inside); the end's value is the critic's,
read by the learner (credit30g.q_values)."""
import time

import numpy as np
import torch

from teacher.train import copy30
from teacher.train import learn30g as L30G
from teacher.train.draw30 import KIND_OUT, MAIN_W, Given, Keep
from teacher.train import game30 as _game30  # noqa: F401  (puts game/ on the path)
from game_base1_const import FINGER_HOLD, NW, RL, RG, LG, MG, SG, GL, HMG  # noqa: E402,F401

KINDS = ("weapon", "fire", "strafe")
KI = {k: i for i, k in enumerate(KINDS)}
N_COPIES = dict(weapon=3, fire=1, strafe=2)
CLICK_W = (RL, RG, SG, GL)
INSTANT_W = (RG, LG, MG, SG, HMG)
FREE, RUN, END, SPARE = 0, 1, 2, 3                           # a copy slot's state
ST_REAL, ST_COPY, ST_IDLE = 0, 1, 2                          # a seat's frame (b_gst)
START, GIVEN, CUT, MOMENT, KEPT = 8, 1, 2, 4, 16            # b_gmark's bits
MAX_OPT = 4
LEFT_1S = 40                                                 # frames: a weapon copy that left the given weapon within this after its release (the readout)
KEEP_MODES = ("shot", "up")                                  # (3.0g H2) g30_weapon_keep: the release at the given weapon's first shot, or once it is up
RELEASE = ("shot", "up", "sight", "lost", "end")             # (3.0g H2) why a kept weapon was released (see Copies.after_frame)


def setup(ctx):
    """the copy slots marked in every worker (the "copy_slots" message) and the manager on ctx.G30; ctx.G30 None where no match is a copy
    slot (g30_copy_share 0)"""
    a = ctx.a
    ctx.G30 = None
    ctx.G30_REAL_S = None                                    # (H1: the seats of real matches, on the card: the head's learners read only them)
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
    ctx.G30_REAL_S = L30G.real_seats(ctx).to(ctx.dev)
    print("3.0g copies: {} copy slots of {} matches (a share {:.4f} of each group of each worker); kinds on: {}; lengths {}".format(
        int(G.slot.sum()), G.M, float(a.g30_copy_share), [k for k in KINDS if G.on[k]], G.L), flush=True)
    return G


class Copies:
    """the copies' state over the run (see the module's note). Matches are numbered over the workers (worker w's match m is
    mbase[w] + m; its seats 2 x that and the next, as the rollout's seats)"""

    def __init__(self, ctx):
        a = ctx.a
        self.on = dict(weapon=bool(a.g30_weapon_on), fire=bool(a.g30_fire_on), strafe=bool(a.g30_strafe_on))
        self.L = dict(weapon=int(a.g30_len_weapon), fire=int(a.g30_len_fire), strafe=int(a.g30_len_strafe))
        self.cap = dict(fire=float(a.g30_cap_fire), strafe=float(a.g30_cap_strafe))
        self.w2 = float(a.g30_weapon_loaded2)
        self.keep_mode = str(a.g30_weapon_keep)               # (3.0g H2) the given weapon kept until its first shot ("shot") or until it is up
        if self.keep_mode not in KEEP_MODES:
            raise SystemExit("NOT STARTED: g30_weapon_keep {!r}: one of {}".format(self.keep_mode, KEEP_MODES))
        self.keep_sight = int(a.g30_keep_sight)               # (H2) released after this many frames out of his view in a row, once seen in the copy
        self.pre = float(a.g30_weapon_precontact)             # (H2) the share of weapon moments before contact
        self.far = float(a.g30_weapon_far)                    # (H2) an in-view weapon moment beyond lightning's reach this many times as readily
        self.pre_recent, self.pre_near = int(a.g30_pre_recent), float(a.g30_pre_near)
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
        self.wpre = np.zeros((self.W, 2))                    # (H2) each worker's weapon moments before contact, and all
        self.moments = {}
        self.next_id = 0
        self.pending = []                                    # (G3) the moments the workers landed in the last step, registered next frame
        self.as_source = False                               # (G3) the exactness test's copies (tests/g30/test_copies_exact.py): each given
        #                                                      the real match's own option, so no gift lands with them
        self.roll = 0

    # ---- one rollout
    def begin(self, ctx, rs, T):
        N = ctx.N
        rs.b_gst = torch.zeros(T, N, dtype=torch.int8)
        rs.b_gmark = torch.zeros(T, N, dtype=torch.int8)
        rs.b_gout = torch.full((T, N), -1, dtype=torch.int8)
        rs.b_glp = torch.zeros(T, N, dtype=torch.float32)
        rs.b_dgame = torch.zeros(T, N, device=ctx.dev)
        rs.b_truth = torch.zeros(T + 1, N, rs.truth.shape[1], dtype=torch.float16)   # (G3: the critic's truth, each frame; host)
        rs.G30_GIVEN = None
        rs.G30_STARTS = []
        rs.G30_ROLL = self.roll                              # the rollout's number (the moments sampled in it carry it)
        self.roll += 1
        rs.G30_CNT = dict(sampled=np.zeros(3, np.int64), cancelled=np.zeros(3, np.int64), spare=0, copy_frames=np.zeros(3, np.int64),
                          slot_frames=0, idle_frames=0, owned=np.zeros(4, np.int64), loaded=np.zeros(4, np.int64),
                          given=np.zeros(NW, np.int64), gifts=np.zeros(NW, np.int64), ended=np.zeros(3, np.int64),
                          early=np.zeros(3, np.int64), death=np.zeros(3, np.int64), w_copies=0, w_left_1s=0,
                          his_frames=np.zeros(3, np.int64), wait=np.zeros(3, np.int64), uncredited=0,
                          w_by=np.zeros((2, 2), np.int64), kept=[], refused=0, refused_frames=0, refused_paths=[],
                          wcls=np.zeros(3, np.int64), keep_frames=0, keep_replaced=0, keep_bad=0,
                          secs=dict(message=0.0, land=0.0, draw=0.0, frame=0.0, end=0.0))
        rs.G30_LANDED = np.zeros(N, bool)
        rs.G30_KEEP = None
        rs.SHOT_ = np.full(N, -1, np.int64)

    def seats_of(self, gm):
        return np.array([2 * int(gm), 2 * int(gm) + 1], np.int64)

    # ---- (G3) the step message's part: what the worker's draw of the next frame's moments needs (teacher/train/moments30g.py)
    def step_message(self, ctx, rs, logits):
        """[one dict a worker] (see moments30g.sample): the copy slots free on the next frame by group (free, or ending: a copy's frame
        valuing its end, a spare), the real matches that may take a moment then (no moment alive once this frame's ends are freed), his
        seats, the planned copy frames by kind, the strafe weights (one less his largest chance among the strafe keys on this frame).
        logits [N, all]: this frame's final scores of his network"""
        T0_ = time.perf_counter()
        from teacher.train.draw30 import OFFS
        J = KIND_OUT["strafe"]
        ps = torch.softmax(logits[:, OFFS[J]:OFFS[J + 1]].double(), -1).max(-1).values.cpu().numpy()
        swgt = 1.0 - ps
        mine = rs.MINE_F.cpu().numpy() & (np.asarray(rs.FING_.script) == 0)
        ending = self.slot & np.isin(self.state, (FREE, END, SPARE))
        alive_m = np.zeros(self.M, bool)                     # (a real match whose moment keeps a copy running after this frame)
        for j in np.nonzero(self.slot & (self.state == RUN))[0]:
            m = self.moments.get(int(self.mom[j]))
            if m is not None:
                alive_m[m["gm"]] = True
        allowed = ~self.slot & ~alive_m
        out = []
        for w in range(self.W):
            ms = slice(self.mbase[w], self.mbase[w + 1])
            free = [list(self.loc[np.nonzero(ending & (self.wk == w) & (self.grp == g))[0]]) for g in (0, 1)]
            out.append(dict(on=self.on, cap=self.cap, w2=self.w2, L=self.L, kf=self.kf[w].tolist(), as_source=self.as_source,
                            pre=self.pre, wpre=self.wpre[w].tolist(), far=self.far, recent=self.pre_recent, near=self.pre_near,
                            mine=mine[ctx.w_off[w]:ctx.w_off[w + 1]], allowed=allowed[ms], free=free, group=self.grp[ms],
                            swgt=swgt[ctx.w_off[w]:ctx.w_off[w + 1]]))
        rs.G30_CNT["secs"]["message"] += time.perf_counter() - T0_
        return out

    def after_reply(self, ctx, rs, res):
        """the moments each worker landed in its step (its reply's g30): kept to register before the next frame's networks; the seats they
        landed on (G30_LANDED: their frame's records of the slot's own last frame are not the copy's) and the waits counted"""
        self.pending = []
        rs.G30_LANDED = np.zeros(ctx.N, bool)
        for w, r in enumerate(res):
            g = r.get("g30")
            if not g:
                continue
            rs.G30_CNT["wait"] += np.asarray(g["wait"], np.int64)
            if g.get("refused"):                             # (3.0g G4) the worker's game held state of no kind: no copy landed this frame
                rs.G30_CNT["refused"] += int(g.get("refused_n", 0))
                rs.G30_CNT["refused_frames"] += 1
                rs.G30_CNT["refused_paths"] = sorted(set(rs.G30_CNT["refused_paths"]) | set(g["refused"]))[:20]
                print("FLAG (3.0g): worker {} refused to copy (the game holds state of no kind, game/match_layout.py): {} moments not "
                      "landed; paths {}".format(w, int(g.get("refused_n", 0)), g["refused"][:5]), flush=True)
            gi = 0
            for m in g["moments"]:
                ng = len(m["gifts"])
                self.pending.append((w, m, g["gifts"][gi:gi + ng]))
                gi += ng
                for j in m["slots"]:
                    rs.G30_LANDED[self.seats_of(self.mbase[w] + j)] = True

    # ---- before a frame's networks: the moments the workers landed in the last step registered, the rollout's rows copied
    def before_frame(self, ctx, rs, t):
        N = ctx.N
        T0_ = time.perf_counter()
        lands = []                                           # (moment id, worker, source match (local), slot (global), rank)
        for (w, mm, gifts) in self.pending:
            k = mm["kind"]
            gm = int(self.mbase[w] + mm["m"])
            seat = int(ctx.w_off[w] + mm["seat"])
            slots = [int(self.mbase[w] + j) for j in mm["slots"]]
            if self.real_mom[gm] >= 0 or any(self.state[j] != FREE for j in slots):
                raise RuntimeError("a landed copy's real match holds a moment, or its slot is not free (moment of match {})".format(gm))
            mid = self.next_id
            self.next_id += 1
            has = np.asarray(mm["has"], bool)
            self.moments[mid] = dict(id=mid, kind=k, w=w, gm=gm, seat=seat, side=seat % 2, t=t, slots=slots, left=len(slots),
                                     avail=np.asarray(mm["avail"], bool), owned=has.copy(), in_hand=int(mm["in_hand"]),
                                     rollout=rs.G30_ROLL, ended={}, cancelled=False, real=None, chance=None, options=None, copy_seat={},
                                     early={}, lens={}, fixed={j: int(o) for j, o in zip(slots, mm["opts"])}, gift_ammo={},
                                     cls=int(mm.get("cls", -1)), keep={})
            self.real_mom[gm] = mid
            for r_, j in enumerate(slots):
                self.state[j], self.mom[j], self.age[j] = RUN, mid, 0
                lands.append((mid, w, int(mm["m"]), int(j), r_))
            for (gs_, _gw), ga_ in zip(mm["gifts"], gifts):       # (the gifts the game gave as the copies landed: the ammo after)
                self.moments[mid]["gift_ammo"][int(self.mbase[w] + int(gs_) // 2)] = float(ga_)
            self.kf[w, KI[k]] += self.L[k] * (N_COPIES[k] - (1 if k == "weapon" and int(mm["in_hand"]) in MAIN_W else 0))
            rs.G30_CNT["sampled"][KI[k]] += 1
            if k == "weapon":
                mw = list(MAIN_W)
                c_ = int(mm.get("cls", -1))
                if c_ >= 0:
                    rs.G30_CNT["wcls"][c_] += 1
                self.wpre[w] += (float(c_ == 0), 1.0)
                rs.G30_CNT["owned"][int(has[mw].sum())] += 1
                rs.G30_CNT["loaded"][int((has & (np.asarray(mm["ammo"]) > 0))[mw].sum())] += 1
        self.pending = []
        given = None
        if lands:
            copy30.copy_rows(ctx, rs, np.concatenate([self.seats_of(self.moments[mid]["gm"]) for (mid, *_r) in lands]),
                             np.concatenate([self.seats_of(j) for (_m, _w, _i, j, _r) in lands]),
                             skip=copy30.GAME_MADE)          # (every landing of the frame at once; the game made the rest itself)
            rows, src, kind, rank = [], [], [], []
            for (mid, w, i, j, r_) in lands:
                m = self.moments[mid]
                s_dst = self.seats_of(j)
                s_src = self.seats_of(m["gm"])
                sd = torch.as_tensor(s_dst)
                if not (torch.equal(rs.DICE_.key[sd], rs.DICE_.key[torch.as_tensor(s_src)])
                        and torch.equal(rs.DICE_.frame[sd], rs.DICE_.frame[torch.as_tensor(s_src)])):
                    raise RuntimeError("a copy's dice and its source's differ (slot {})".format(j))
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
            given.slot_of = {int(r): int(j) for r, (_m, _w, _i, j, _rk) in zip(rows, lands)}
            given.fixed = {int(r): int(self.moments[mid]["fixed"][j]) for r, (mid, _w, _i, j, _rk) in zip(rows, lands)
                           if self.moments[mid]["kind"] == "weapon"}
        rs.G30_GIVEN = given
        rs.G30_KEEP = self.keep_rows(rs, t)
        rs.G30_CNT["secs"]["land"] += time.perf_counter() - T0_
        slot_seats = np.repeat(self.slot, 2)
        st = np.where(slot_seats, ST_IDLE, ST_REAL).astype(np.int8)
        run_seats = np.repeat(self.slot & (self.state == RUN), 2)
        st[run_seats] = ST_COPY
        rs.b_gst[t] = torch.from_numpy(st)

    # ---- (3.0g H2) the weapon copies' kept weapons of this frame
    def keep_rows(self, rs, t):
        """a draw30.Keep of the weapon copies whose given weapon is kept on frame t (from the frame after the given frame until its release,
        Copies.after_frame), or None: the frame marked KEPT on that seat, the weapon key the output concerned (the learner leaves it out of
        the frame's joint log-chance and of the usual pay's term: learn30g.given_at). Only a copy slot's seat is ever kept"""
        rows, ws = [], []
        for j in np.nonzero(self.slot & (self.state == RUN))[0]:
            m = self.moments.get(int(self.mom[j]))
            if m is None or m["kind"] != "weapon":
                continue
            kp = m["keep"].get(int(j))
            if kp is None or kp["why"] is not None:
                continue
            s = int(m["copy_seat"][int(j)])
            if not self.slot[s // 2]:
                raise RuntimeError("a kept weapon on a real match's seat {}".format(s))
            rows.append(s)
            ws.append(int(kp["w"]))
            kp["n"] += 1
        if not rows:
            return None
        sd = torch.as_tensor(rows)
        rs.b_gmark[t, sd] |= KEPT
        rs.b_gout[t, sd] = KIND_OUT["weapon"]
        rs.G30_CNT["keep_frames"] += len(rows)
        return Keep(rows, ws)

    # ---- after the frame's draw (before the workers step): options, validity, chances, gifts, marks
    def after_draw(self, ctx, rs, t, D, logits):
        kp_ = D.get("keep")
        if kp_ is not None:                                  # (3.0g H2) the kept weapon is the one in his hand (the game's rule): counted
            rs.G30_CNT["keep_replaced"] += int(kp_.replaced.sum())
            rs.G30_CNT["keep_bad"] += int((~kp_.held).sum())
        gv = D.get("given")
        if gv is None:
            return
        T0_ = time.perf_counter()
        lg = logits.detach().double()
        OF = ctx.OFFS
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
                if j in m["gift_ammo"]:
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
            if m["kind"] == "weapon" and not m["cancelled"]:     # (3.0g H2) each weapon copy that plays keeps its given weapon from here
                for j in m["slots"]:
                    if self.state[j] == RUN and j in m.get("given", {}):
                        m["keep"][int(j)] = dict(w=int(m["given"][j]), gift=int(j in m["gift_ammo"]), seen=False, out=0, n=0, shots=0,
                                                 why=None, rel=None, left=None)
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
        """[N] float: 1 on a real match's seat's frame and on a copy's frame (G3: learnt as any frame, their memories restarted from the
        stored ones: teacher/train/learn30g.py); 0 on a copy slot's frame that holds no copy (free, a spare, the frame valuing a copy's end)"""
        return L30G.learn_weight(rs.b_gst[t]).to(dev)

    def after_logp(self, rs, t, lps, masks):
        """b_glp: the given or concerned output's own term (its log-chance under its mask) on a copy's given frame and the real match's frame
        of a moment; the learner takes it out of the frame's joint log-chance (b_logp, the whole frame's as played) where the frame is still
        marked (ppo_prep30: learn30g.played_logp); end_rollout clears the real match's mark where the moment gets no credit term"""
        go = rs.b_gout[t]
        mo = (rs.b_gmark[t].long() & (MOMENT | GIVEN | KEPT)) > 0
        sel = torch.nonzero((go >= 0) & mo, as_tuple=True)[0]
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
        view = np.asarray(rs.aux[:, rs.AUXI_["en_in_view"]]) > 0.5
        for j in np.nonzero(self.slot & (self.state == RUN))[0]:
            m = self.moments[int(self.mom[j])]
            rs.G30_CNT["copy_frames"][KI[m["kind"]]] += 1
            rs.G30_CNT["his_frames"][KI[m["kind"]]] += int(mine[2 * j]) + int(mine[2 * j + 1])   # (his seats' copy frames: the learner's)
            self.age[j] += 1
            s = int(m["copy_seat"][j])
            kp = m["keep"].get(int(j)) if m["kind"] == "weapon" else None
            if kp is not None:
                self._keep_step(rs, kp, s, int(in_hand[s]), bool(view[s]), int(self.age[j]))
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
                if kp is not None:                           # (3.0g H2) the kept weapon's record of this copy (metrics_30g: d30g.copies.kept)
                    if kp["why"] is None:
                        kp["why"] = "end"
                    released = kp["why"] != "end"
                    left = bool(kp["left"]) if released else False
                    gf = int(kp["gift"])
                    rs.G30_CNT["w_copies"] += int(released)
                    rs.G30_CNT["w_left_1s"] += int(left)
                    rs.G30_CNT["w_by"][gf, 0] += int(released)
                    rs.G30_CNT["w_by"][gf, 1] += int(left)
                    rs.G30_CNT["kept"].append((int(kp["w"]), gf, int(kp["n"]) + 1, kp["why"], int(kp["shots"]), int(left), int(released)))

        rs.G30_CNT["secs"]["frame"] += time.perf_counter() - T0_

    def _keep_step(self, rs, kp, s, hand, view, age):
        """(3.0g H2) a weapon copy's kept weapon after one of its frames (the copy's seat s, the weapon in his hand after the step `hand`, the
        enemy in his view after it `view`, the copy's frames so far `age`): its shots counted (the game's own shot of the step, worker30
        shot_of), and while kept its release, from the next frame: "shot" its first shot left (g30_weapon_keep "shot"); "up" it is in his
        hand and a shot would leave on the next frame (game_weapons.fire_ready on the fingers after the step), or one left (g30_weapon_keep
        "up"); "lost"
        it is out of his hand or out of ammo by the game's own doing (no shot of it can leave); "sight" the enemy out of his view for
        g30_keep_sight frames in a row, counted only once he has been in his view in this copy. After the release: whether he left the
        weapon within LEFT_1S frames"""
        w = int(kp["w"])
        shot = int(rs.SHOT_[s]) == w
        kp["shots"] += int(shot)
        if kp["why"] is None:
            F = rs.FING_
            if self.keep_mode == "shot" and shot:
                kp["why"] = "shot"
            elif self.keep_mode == "up" and (shot or (hand == w and bool(self._ready_one(F, s, w)))):
                kp["why"] = "up"
            elif hand != w or float(np.asarray(F.ammo)[s, w]) <= 0.0:
                kp["why"] = "lost"
            else:
                if view:
                    kp["seen"], kp["out"] = True, 0
                elif kp["seen"]:
                    kp["out"] += 1
                    if kp["out"] >= self.keep_sight:
                        kp["why"] = "sight"
            if kp["why"] is not None:
                kp["rel"] = age
        elif kp["left"] is None:
            if hand != w:
                kp["left"] = (age - kp["rel"]) <= LEFT_1S
            elif age - kp["rel"] >= LEFT_1S:
                kp["left"] = False

    @staticmethod
    def _ready_one(F, s, w):
        """a shot of weapon w would leave on seat s's next frame (game/game_weapons.py fire_ready on the fingers' state after the step)"""
        import game_weapons as GW
        from teacher.train.moments30g import _fingers_rows
        return GW.fire_ready(_fingers_rows(F, np.array([s])), np.array([w]))[0]

    # ---- the rollout's end: the credited moments' records
    def end_rollout(self, ctx, rs, T):
        """-> dict(rec: the credited moments' records as tensors (None: none), starts: the memories at the copies' starts, counts)"""
        T0_ = time.perf_counter()
        rew, rl = rs.b_rew, rs.b_rl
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
                self._uncredit(rs, t0, s)                    # (a copy still running at the rollout's end: play only, no credit record;
                continue                                     # the real match's output back in its frame's joint log-chance)
            Lr = None                                        # (the real match's own frames: the same rule, its own death or round end)
            for k in range(L):
                if t0 + k >= T:
                    break
                if bool(dg[t0 + k, s] > 0.5) or bool(died[t0 + k, s]) or k == L - 1:
                    Lr = k + 1
                    break
            if Lr is None or t0 + Lr > T or any(t0 + m["lens"][j] > T for j in run_slots):
                self._uncredit(rs, t0, s)
                continue
            opts = [(m["real"], s, Lr, Lr < L, 0)] + [(gvn[j], m["copy_seat"][j], m["lens"][j], m["early"][j],
                                                         int(m["keep"].get(int(j), {}).get("n", 0))) for j in run_slots]
            rec = dict(kind=KI[m["kind"]], seat=s, t=t0, n=len(opts), held=int(m["in_hand"]), cls=int(m.get("cls", -1)))
            o_, se_, ln_, ea_, ow_, ch_, p1_, p2_, d1_, d2_, kn_ = [], [], [], [], [], [], [], [], [], [], []
            p = m["p_out"]
            for (o, ss, ln, ea, kn) in opts:
                kn_.append(kn)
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
                q1, q2, e1, e2 = self._pay(rew, rl, dg, ss, t0, ln)
                p1_.append(q1)
                p2_.append(q2)
                d1_.append(e1)
                d2_.append(e2)
            pad = MAX_OPT - len(opts)
            rec.update(opt=o_ + [-1] * pad, oseat=se_ + [-1] * pad, length=ln_ + [0] * pad, early=ea_ + [False] * pad,
                       owned=ow_ + [False] * pad, chance=ch_ + [0.0] * pad, pay1=p1_ + [0.0] * pad, pay2=p2_ + [[0.0, 0.0]] * pad,
                       disc1=d1_ + [0.0] * pad, disc2=d2_ + [[0.0, 0.0]] * pad, kept=kn_ + [0] * pad)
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
                              held=torch.tensor([r["held"] for r in recs], dtype=torch.int8),
                              pay1=torch.tensor([r["pay1"] for r in recs], dtype=torch.float64),
                              pay2=torch.tensor([r["pay2"] for r in recs], dtype=torch.float64),
                              disc1=torch.tensor([r["disc1"] for r in recs], dtype=torch.float64),
                              disc2=torch.tensor([r["disc2"] for r in recs], dtype=torch.float64),
                              kept=torch.tensor([r["kept"] for r in recs], dtype=torch.int16),     # (H2: each option's kept frames after
                              cls=torch.tensor([r["cls"] for r in recs], dtype=torch.int8))        # its given frame; a weapon moment's class)
        return out

    def _uncredit(self, rs, t0, s):
        """a moment that gets no credit term: the real match's concerned output stays in its frame's joint log-chance and in the usual pay's
        term (the MOMENT mark cleared)"""
        if (int(rs.b_gmark[t0, s]) & MOMENT) == 0:
            return
        rs.b_gmark[t0, s] &= ~MOMENT
        rs.b_gout[t0, s] = -1
        rs.G30_CNT["uncredited"] += 1

    def _pay(self, rew, rl, dg, s, t0, n):
        """an option's pay over frames t0 .. t0 + n - 1 of seat s and the discount its end's value takes: (the pay discounted at gamma, [the
        long pay at (gamma, long_gamma)], gamma^n, [gamma^n, long_gamma^n]); a round's end inside stops the sum and its end takes no value
        (discount 0). The value at the end (frame t0 + n of seat s) is the critic that sees the truth's (teacher/train/critic30g.py), read by
        the learner (teacher/train/credit30g.py)"""
        g1, g2 = self.gamma, np.array([self.gamma, self.long_gamma])
        r1, r2, d1, d2 = 0.0, np.zeros(2), 1.0, np.ones(2)
        for k in range(n):
            tt = t0 + k
            r1 += d1 * float(rew[tt, s])
            r2 += d2 * float(rl[tt, s])
            d1 *= g1
            d2 = d2 * g2
            if float(dg[tt, s]) > 0.5:
                return r1, [float(r2[0]), float(r2[1])], 0.0, [0.0, 0.0]
        return r1, [float(r2[0]), float(r2[1])], d1, [float(d2[0]), float(d2[1])]
