"""The teacher's frame: the calls the first repository's checks made for its network seats on every frame, in their order (the first
repository at 3.0c's code, 47f2017: tools/duel_eval.py play(), its frame loop), made a function the checks' arena calls for each frame.

What the arena does around it (not here): it builds and sets the game, steps it, keeps each seat's clock (duel_eval's SeatClock: whole
games, so no seat's memory is ever cleared), counts the score. What is here: for every side the teacher plays (a set of seats and one
Teacher, as duel_eval's "pol" and "opp_pol"), before env.step: the keep rows with the trip-end column (head2.np_kf_end), the fight
options' numbers (fight22.reader_fx, which asks the game's fight_feat()), the movement network's inputs (env.legs_prep()), his pose
(btoken.pose_from_env), each side's act() on its seats' inputs taken by name (its statement), the fight scores (env.fg_score), the brain's
answer (env.brain_in), the arena's clock hook, then the movement branch's logits on a second legs_prep() (env.legs_lg). Returns the actions
[seats, 13 + 1] (the thirteen outputs and the keep column; seats no side plays keep 0 and the keep column -1, as the check's).

The game's switches the loop tested are constants here at the values 3.0c's end check played (its json's "set" block): LEGS_IN 1,
BRAIN_READ 1, AHEAD_IN 1, COMBAT 0, INSTR 0, NEAR23 0, VIA24 0, W24_FEAT 0.

Copied from duel_eval.play(); trimmed: the scripted opponent and the per-seat settings' set-up (the arena's), the hook (BRANCH_HOOK), the
Cypher recorder (CY_REC), the view's readouts (CHECK_VIEW: a measurement), the score and counters; and, decided by the switches above and the
two saves' configuration: the combat order's and desc's candidates (order_feat: order_due and desc_due never true), the instruction's
candidates and picks (INSTR 0), the head's tick events (no save has the v0.4 head: head_due always false, the call kept), the nearby rows
(NEAR23 0), the via points (VIA24 0), the weapon timing (W24_FEAT 0), the control's fallback onto the game's own movement network (every
side's save has the legs' branch inside)."""
import numpy as np

from teacher import btoken, fight22, head2

N_ACTIONS = 13                         # (the game's ACTION_DIMS: 3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3)
LEGS_IN, BRAIN_READ, AHEAD_IN = True, True, True


class SeatsDriver:
    """sides: [(seats, teacher, rng seed)] in the check's order (his side first: duel_eval's ev, then od); mapname: the map's name (the
    zones' number when the game gives none)"""

    def __init__(self, sides, mapname):
        self.sides = [(np.asarray(s, np.int64), t, int(seed)) for s, t, seed in sides]
        self.mp = mapname
        self.h = [None] * len(self.sides)
        self.last = [None] * len(self.sides)

    def start(self, env):
        """before the game's first step (duel_eval: set_brain_g at each side's rule fade, the sides' random streams, their memories)"""
        n = env.n
        if BRAIN_READ:
            g_ = np.zeros(n, np.float32)
            for seats, pol, _ in self.sides:
                g_[seats] = pol.rfg if getattr(pol, "rf_read", False) else 0.0
            env.set_brain_g(g_)
        for i, (seats, pol, seed) in enumerate(self.sides):
            pol.rng = np.random.default_rng(seed)
            self.h[i] = pol.zeros(len(seats))

    def frame(self, env, groups, clock=None, beside=False):
        """the calls before env.step(a) of one frame -> a [n, 13 + 1]. groups: the game's named inputs of the frame before (observe() or
        step()'s). clock: the arena's clock before the step (duel_eval's sc_.before()), called where the check called it. beside: act on the
        frame without changing the game (no env writes, no fight_feat() call: a replayed recording drives the game; the lever reads no fx)"""
        n = env.n
        pols = [p for _, p, _ in self.sides]
        nA_ = N_ACTIONS
        kp_ = hasattr(env, "keep_feat") and any(getattr(p, "keep_on", False) for p in pols)
        a = np.zeros((n, nA_ + int(kp_)), np.int64)                            # (1.4c) the keep column after the outputs: -1 the lock rule
        kf_ = None
        if kp_:
            a[:, -1] = -1
            kf_ = head2.np_kf_end(env)                                           # (2.1c: with the trip-end column, for the held draw)
        fx_ = None                                                              # (2.2b) the fight options' numbers after the frame before
        if not beside and hasattr(env, "fight_feat") and any(getattr(p, "fight_due", False) for p in pols):
            fx_ = fight22.reader_fx(env)
        hev_ = None                                                             # (v0.4) the heads' tick events: one call for every side
        if hasattr(env, "head_events") and any(p.head_due(h).any() for p, h in zip(pols, self.h)):
            hev_ = env.head_events()
        xlu_ = None                                                             # (--legs-feat) the branch's inputs of this frame
        if LEGS_IN and any(getattr(p, "needs_xl", False) for p in pols):
            xlu_ = env.legs_prep()                                              # (nothing between here and the step changes a target)
        pz_ = zz_ = None                                                        # (v0.4.1) his pose for a network whose brain token is open
        if any(getattr(p, "needs_pose", False) for p in pols):
            pz_, zz_ = btoken.pose_from_env(env, self.mp)
        for i, (seats, pol, _) in enumerate(self.sides):
            obs_ = pol.statement.flatten(groups)[seats]                         # (his inputs by name: the save's own statement)
            kw_ = dict(xl=None if xlu_ is None else xlu_[seats],
                       **({"pose": pz_[seats], "zmap": zz_[seats]} if getattr(pol, "needs_pose", False) else {}),
                       **({"kf": kf_[seats]} if (kp_ and pol.keep_on) else {}),
                       **({"fx": {k_: v_[seats] for k_, v_ in fx_.items()}} if (fx_ is not None and getattr(pol, "fight_due", False)) else {}))
            h0_ = self.h[i]
            al, self.h[i] = pol.act(obs_, h0_, None if hev_ is None else hev_[seats], **kw_)
            a[seats, :min(al.shape[1], nA_)] = al[:, :nA_]
            if kp_ and pol.keep_on:
                a[seats, -1] = al[:, -1]
            self.last[i] = dict(obs=obs_, kw=kw_, h_before=h0_, h_after=self.h[i], out=al)
        fs_ = np.zeros((n, 4), np.float32)                                      # (2.2b) each side's four scores: the hands' inputs
        for i, (seats, pol, _) in enumerate(self.sides):
            fsc_ = pol.fight_scores() if getattr(pol, "fgt", None) is not None else None
            if fsc_ is not None:
                fs_[seats] = fsc_
            self.last[i]["fight_scores"] = fsc_
        ans_ = None
        if BRAIN_READ:                                                          # (v0.4.2a) the brain's answer of this frame, each side's own
            ans_ = dict(bel=np.zeros((n, 3), np.float32), ok=np.zeros(n, bool), band=np.zeros((n, 4), np.float32), ztop=np.full(n, -1, np.int16))
            if AHEAD_IN:                                                        # (2.2c AHEAD_IN: the hands' inputs) the brain's places ahead
                ans_["fut"] = np.zeros((n, 3, 3), np.float32)
            for i, (seats, pol, _) in enumerate(self.sides):
                an_ = pol.brain_answer(self.h[i]) if hasattr(pol, "brain_answer") else None
                self.last[i]["answer"] = an_
                if an_ is not None:
                    for k_ in ans_:
                        if k_ in an_:
                            ans_[k_][seats] = an_[k_]
        if not beside:
            env.fg_score = fs_
            if ans_ is not None:
                env.brain_in(ans_)
        if clock is not None:
            clock()
        if LEGS_IN and any(p.legsP is not None for p in pols):
            xl_ = env.legs_prep()                                               # (LEGS_IN, B-253) the branch of each side's network
            lg_ = np.zeros((n, 17), np.float32)
            for i, (seats, pol, _) in enumerate(self.sides):
                lg_[seats] = pol.legs_logits(xl_[seats])
                self.last[i]["legs_x"] = xl_[seats]
                self.last[i]["legs_logits"] = lg_[seats].copy()
            if not beside:
                env.legs_lg = lg_
        return a
