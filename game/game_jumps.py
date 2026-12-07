"""(carry stage 4) jump and rocket-jump practice: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameJumpsPart:
    """jump and rocket-jump practice"""

    def _jump_place(self, i):
        """a jump run: player i begins a try a second or two of way before the take-off of one of the pros' jumps (every
        jump as often as any other), with the item behind it as his target; the item is put back if it was taken"""
        ks = list(self.jump_tries)
        if JUMP_WEIGHT and self.jrun_open[i]:                # (JUMP_WEIGHT) the try before, not over: into his success
            self._jump_learn(int(self.jrun_k[i]), False)
        self.jrun_open[i] = JUMP_WEIGHT and bool(self._counted(i))
        if JUMP_WEIGHT:                                      # (JUMP_WEIGHT) the jumps he fails more often
            _jcap_idx = 63
            w_ = np.maximum(JUMP_W_FLOOR, 1.0 - self.jw_s[np.minimum(np.array(ks, np.int64), _jcap_idx)])
            if JUMP_W_DROP > 0:                              # (JUMP_W_DROP) the jumps he makes at this rate or more: no tries
                dr_ = self.jw_s[np.minimum(np.array(ks, np.int64), _jcap_idx)] >= JUMP_W_DROP
                if JUMP_KEEP_CLOSED:                         # (JUMP_KEEP_CLOSED) ... only those open in games (and the stuck spots)
                    dr_ = dr_ & self.jdrop_ok[np.array(ks, np.int64)]
                w_ = np.where(dr_, 0.0, w_)
                if w_.sum() <= 0:
                    w_ = np.ones(len(ks))
            if JUMP_FOCUS:                                   # (JUMP_FOCUS) the jumps the owner named: more tries
                w_ = w_ * self.jfocus[np.array(ks, np.int64)]
            if JUMP_W_CAP > 0 and (w_ > 0).sum() > 1:       # (JUMP_W_CAP) no one jump above this share of the draws
                cap_ = max(JUMP_W_CAP, 1.5 / float((w_ > 0).sum()))      # (with few jumps left: 1.5x an even share)
                for _ in range(6):
                    p_ = w_ / w_.sum()
                    if (p_ <= cap_ + 1e-9).all():
                        break
                    over_ = p_ > cap_
                    w_ = np.where(over_, cap_ * w_[~over_].sum() / max(1e-9, 1.0 - cap_ * over_.sum()), w_)
            k = int(ks[int(self.rng.choice(len(ks), p=w_ / w_.sum()))])
        else:
            k = int(ks[int(self.rng.integers(len(ks)))])
        e = int(self.rng.integers(len(self.jump_tries[k])))
        g, st, f = self.jump_tries[k][e]
        J = self.jfields[f]
        self.jrun_f[i] = f
        far = JUMP_FAR_P > 0 and self.rng.random() < JUMP_FAR_P and len(self.jump_far.get((k, e), ())) > 0
        if far:                                              # (JUMP_FAR_P) further back, moving along the way
            st = self.jump_far[(k, e)]
        ru_ = JUMP_RUNUP > 0 and not far and (k, e) in self.jrunup
        if ru_:                                              # (JUMP_RUNUP) a near try of a fast jump: room for a hop or two
            st = self.jrunup[(k, e)]
        node = int(st[int(self.rng.integers(len(st)))])
        nx = int(J.next[g, node])
        p, q = J.nodes[node], (J.nodes[nx] if nx >= 0 else J.goals[g])
        if ru_ and (k, e) in self.jrunup_line:               # (JUMP_RUNUP) a straight run-up: from a route node, at the take-off
            p, q = self.route.nodes[node], self.jump_a[k]
        face = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) + float(self.rng.uniform(-40, 40))
        vel = (0, 0, 0)
        if far or ru_:
            d_ = np.array([q[0] - p[0], q[1] - p[1]], np.float64)
            d_ = d_ / max(1e-6, float(np.hypot(*d_)))
            sp_ = JUMP_FAR_SPEED
            if JUMP_VARY:                                    # (JUMP_VARY) his speed and line along the way vary
                sp_ = float(self.rng.uniform(220.0, 420.0))
                a_ = math.radians(float(self.rng.uniform(-12, 12)))
                d_ = np.array([d_[0] * math.cos(a_) - d_[1] * math.sin(a_), d_[0] * math.sin(a_) + d_[1] * math.cos(a_)])
            vel = (float(d_[0] * sp_), float(d_[1] * sp_), 0.0)
        elif JUMP_VARY and self.rng.random() < 0.5:          # (JUMP_VARY) a near start half the time already moving
            d_ = np.array([q[0] - p[0], q[1] - p[1]], np.float64)
            d_ = d_ / max(1e-6, float(np.hypot(*d_)))
            a_ = math.radians(float(self.rng.uniform(-15, 15)))
            sp_ = float(self.rng.uniform(0.0, 350.0))
            vel = (float((d_[0] * math.cos(a_) - d_[1] * math.sin(a_)) * sp_), float((d_[0] * math.sin(a_) + d_[1] * math.cos(a_)) * sp_), 0.0)
        pro_ = k in self.jstart and (k >= getattr(self, "n_real_jumps", 10 ** 9) or (PRO_JSTART_P > 0 and self.rng.random() < PRO_JSTART_P))
        if pro_:                                             # (PRO_JSTART_P) a pro's own state before the take-off
            far = False
            P_, V_, Y_ = self.jstart[k]
            s_ = int(self.rng.integers(len(P_)))
            pos_ = [float(x_) for x_ in P_[s_]]
            face, vel = float(Y_[s_]), tuple(float(x_) for x_ in V_[s_])
            if JUMP_VARY and k < getattr(self, "n_real_jumps", 10 ** 9):   # (JUMP_VARY) around the pro's state, not on it
                a_ = math.radians(float(self.rng.uniform(-8, 8)))
                f_ = float(self.rng.uniform(0.9, 1.1))
                vel = (f_ * (vel[0] * math.cos(a_) - vel[1] * math.sin(a_)), f_ * (vel[0] * math.sin(a_) + vel[1] * math.cos(a_)), vel[2])
                face += float(self.rng.uniform(-20, 20))
                pos_[0] += float(self.rng.uniform(-8, 8))
                pos_[1] += float(self.rng.uniform(-8, 8))
            self.w.reset(i, tuple(pos_), vel, face)
        else:
            if JUMP_SOLID_FIX and (f, node) in self.jnode_fix:    # (JUMP_SOLID_FIX) the free spot next to a solid one
                p = self.jnode_fix[(f, node)]
            self.w.reset(i, (p[0], p[1], p[2] + 9.0), vel, face)
        self._fresh(i, face)
        self.jrun_far[i] = far
        if JUMP_OVER_ANY:                                    # (JUMP_OVER_ANY) he stands where he begins
            self.jrun_lift[i] = pos_ if pro_ else (p[0], p[1], p[2] + 9.0)
        if far and not JUMP_VARY:
            self.sp_hist[i] = JUMP_FAR_SPEED                 # (his speed of the last frames: what he moves at, not a gain)
        elif pro_ or ru_ or (JUMP_VARY and (vel[0] or vel[1])):
            self.sp_hist[i] = float(math.hypot(vel[0], vel[1]))
        m = self._match_of(i)
        self.item_up[m, self.route_item[g]], self.item_t[m, self.route_item[g]] = True, 0.0
        if g < self.bel_t.shape[1]:
            self.bel_t[i, g] = 99.0                         # ... and he knows it is there
        if self.route_goal[g] in ("MH", "RA"):
            self.it_t[i, 0 if self.route_goal[g] == "MH" else 1] = 99.0
        self.jrun_it[i], self.jrun_paid[i], self._replaced = self.route_item[g], 0.0, True
        if getattr(self, "jrun_spd", None) is not None and len(self.jrun_spd) == self.n:
            self.jrun_spd[i] = 0.0                           # (JRUN_SPEED_BACK) a new try's speed pay counts from nothing
        self.run_k[i] = INTENTS.index(self.route_goal[g])
        self.intent_new[i], self.intent_done[i] = True, True     # the target is read at once
        self.jrun_k[i], self.jrun_t[i] = k, 2.0 * float(J.T[g, node]) + JUMP_TRY_SLACK
        self.jrun_edge[i], self.jrun_over[i], self.jrun_new[i] = False, False, True
        self.jrun_past[i] = False
        if self._counted(i):
            self.stats["jump_tries"][min(k, 63)] += 1
            self.stats["jump_far"][2 if far else 0] += 1

    def _jump_solid_fix(self):
        """(JUMP_SOLID_FIX) the near and far start spots of every jump's entries where the player box (as w.reset puts
        him: 9 u above the node) is inside something solid are left out; an entry left with no near spot gets the nearest
        free spot round its first one (stored in jnode_fix), or is dropped, and a jump with no entry left is not drawn"""
        lo_, hi_ = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])

        def free_(o_):
            o_ = np.asarray(o_, np.float32)
            return not self.w.trace(o_, o_ + np.array([0.0, 0.0, 0.1], np.float32), lo_, hi_)["startsolid"]

        def floor_(o_):
            o_ = np.asarray(o_, np.float32)
            return self.w.trace(o_, o_ - np.array([0.0, 0.0, 48.0], np.float32), lo_, hi_)["fraction"] < 1.0

        self.jnode_fix = {}
        self.jsolid_log = []
        for k_ in list(self.jump_tries):
            keep_ = []
            for e_, (g_, st_, f_) in enumerate(self.jump_tries[k_]):
                J_ = self.jfields[f_]
                ok_ = np.array([free_(J_.nodes[int(n_)] + np.array([0.0, 0.0, 9.0])) for n_ in st_], bool)
                if (k_, e_) in self.jump_far:
                    far_ = self.jump_far[(k_, e_)]
                    fo_ = np.array([free_(J_.nodes[int(n_)] + np.array([0.0, 0.0, 9.0])) for n_ in far_], bool)
                    if fo_.any():
                        self.jump_far[(k_, e_)] = far_[fo_]
                    else:
                        del self.jump_far[(k_, e_)]
                if ok_.any():
                    if not ok_.all():
                        self.jsolid_log.append((k_, e_, int((~ok_).sum()), len(ok_)))
                    keep_.append((len(keep_), e_, (g_, np.asarray(st_)[ok_], f_)))
                    continue
                n0_ = int(st_[0])
                p0_ = np.array(J_.nodes[n0_], np.float64) + np.array([0.0, 0.0, 9.0])
                fix_ = None
                for dz_ in range(0, 36, 4):
                    for dx_, dy_ in ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8), (16, 0), (-16, 0), (0, 16), (0, -16),
                                     (12, 12), (-12, 12), (12, -12), (-12, -12)):
                        q_ = p0_ + np.array([dx_, dy_, dz_])
                        if free_(q_) and floor_(q_):
                            fix_ = q_
                            break
                    if fix_ is not None:
                        break
                if fix_ is None:
                    self.jsolid_log.append((k_, e_, len(ok_), len(ok_), "dropped"))
                    continue
                self.jnode_fix[(f_, n0_)] = fix_ - np.array([0.0, 0.0, 9.0])
                self.jsolid_log.append((k_, e_, len(ok_), len(ok_), "moved", [round(float(x_)) for x_ in fix_ - p0_]))
                keep_.append((len(keep_), e_, (g_, np.array([n0_], np.int64), f_)))
            if keep_:                                    # (the far spots follow their entries' new places)
                self.jump_far = {(kk_, e_): v_ for (kk_, e_), v_ in self.jump_far.items() if kk_ != k_} | \
                    {(k_, new_): self.jump_far[(k_, old_)] for new_, old_, _ in keep_ if (k_, old_) in self.jump_far}
                self.jump_tries[k_] = [ent_ for _, _, ent_ in keep_]
            else:
                del self.jump_tries[k_]
                self.jump_far = {(kk_, e_): v_ for (kk_, e_), v_ in self.jump_far.items() if kk_ != k_}

    def _jump_runup(self):
        """(JUMP_RUNUP) per real jump and entry: the spots whose way has this jump first, by seconds of way to its
        take-off (every way of the entry's field, not only those to the nearest item); run-up spots JUMP_RUNUP_LO to
        JUMP_RUNUP_HI s back for the fast jumps and for entries whose near spots are all on the take-off's lip (those
        left out); far spots (JUMP_FAR_LO to JUMP_FAR_HI s) where an entry has none. Spots in solid are left out."""
        lo_, hi_ = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])
        R_ = self.route
        self.jrunup_log = []
        self.jrunup_line = set()                         # (jump, entry): run-up spots on the jump's line (route nodes), run at A

        def free_(n_, X_):
            o_ = np.asarray(X_.nodes[int(n_)] + np.array([0.0, 0.0, 9.0]), np.float32)
            return not self.w.trace(o_, o_ + np.array([0.0, 0.0, 0.1], np.float32), lo_, hi_)["startsolid"]

        for k, ents in list(self.jump_tries.items()):
            if k >= self.n_real_jumps:
                continue
            A_ = self.jump_a[k]
            fast_ = float(self.jumps[k].get("need", 0.0)) >= JUMP_RUNUP
            for e, (g, st, f) in enumerate(list(ents)):
                X = self.jfields[f]
                nxt, jl = X.next[g], X.jlink[g]
                cur = np.arange(len(nxt))
                hit = np.full(len(nxt), -1, np.int64)
                live = X.T[g] < 1e8
                for _ in range(400):
                    j_ = jl[cur]
                    at_ = live & (j_ >= 0)
                    hit[at_ & (j_ == k)] = cur[at_ & (j_ == k)]
                    live &= ~at_ & (nxt[cur] >= 0)
                    if not live.any():
                        break
                    cur = np.where(live, nxt[cur], cur)
                ok = (hit >= 0) & ~R_.dead
                tt = np.where(ok, X.T[g] - X.T[g, np.maximum(hit, 0)], -1.0)

                def pick_(a_, b_, fall_=True):
                    sel_ = np.nonzero(ok & (tt >= a_) & (tt <= b_))[0]
                    if fall_ and not len(sel_) and ok.any() and float(tt.max()) > 0:
                        sel_ = np.nonzero(ok & (tt >= 0.8 * min(float(tt.max()), b_)) & (tt > 0))[0]
                    return np.array([n_ for n_ in sel_ if free_(n_, X)], np.int64)

                st_ = np.asarray(st)
                off_ = np.array([math.hypot(float(X.nodes[int(n_)][0] - A_[0]), float(X.nodes[int(n_)][1] - A_[1])) >= 40.0
                                 for n_ in st_], bool)
                lip_ = not off_.any()
                if off_.any() and not off_.all():
                    self.jump_tries[k][e] = (g, st_[off_], f)
                if fast_ or lip_:
                    ru_ = pick_(JUMP_RUNUP_LO, JUMP_RUNUP_HI)
                    kind_ = "way"
                    if len(ru_) < 5:                         # (almost) no way leads in: a straight run-up behind the take-off,
                        li_ = self._jump_line_spots(k)           # on the jump's line, level and clear, instead
                        if len(li_) > len(ru_):
                            ru_, kind_ = li_, "line"
                            self.jrunup_line.add((k, e))
                    if len(ru_):
                        self.jrunup[(k, e)] = ru_
                        fo_ = self.jump_far.get((k, e), ())       # far spots nearer than a run-up (JUMP_FAR's fall-back on a
                        if len(fo_) and max(math.hypot(float(X.nodes[int(n_)][0] - A_[0]), float(X.nodes[int(n_)][1] - A_[1]))
                                            for n_ in fo_) < 200.0:     # short way: Cure 8 began at 103 u half the time)
                            del self.jump_far[(k, e)]
                    elif lip_:                               # only a lip to start on and nothing behind it: not practised
                        kind_ = "dropped"                    # (Toxicity 7: he slid off on every try)
                    self.jrunup_log.append((int(self.jumps[k]["id"]), e, "fast" if fast_ else "lip", kind_, len(ru_)))
                if lip_ and (k, e) not in self.jrunup:
                    continue
                if (k, e) not in self.jump_far:
                    fa_ = pick_(JUMP_FAR_LO, JUMP_FAR_HI, False)     # (no fall-back: it gave spots by the edge)
                    if len(fa_):
                        self.jump_far[(k, e)] = fa_
                        self.jrunup_log.append((int(self.jumps[k]["id"]), e, "far", len(fa_)))

    def _jump_runup_drop(self):
        """(JUMP_RUNUP) the entries logged "dropped" out of jump_tries (a jump with none left is not drawn)"""
        for jid_, e_, _, kind_, _ in [x_ for x_ in self.jrunup_log if x_[3] == "dropped"]:
            k_ = [i_ for i_, j_ in enumerate(self.jumps) if int(j_["id"]) == jid_][0]
            self.jump_tries[k_][e_] = None
        for k_ in list(self.jump_tries):
            keep_ = [(i_, x_) for i_, x_ in enumerate(self.jump_tries[k_]) if x_ is not None]
            if len(keep_) == len(self.jump_tries[k_]):
                continue
            fa_ = {(k_, new_): self.jump_far[(k_, old_)] for new_, (old_, _) in enumerate(keep_) if (k_, old_) in self.jump_far}
            ru_ = {(k_, new_): self.jrunup[(k_, old_)] for new_, (old_, _) in enumerate(keep_) if (k_, old_) in self.jrunup}
            li_ = {(k_, new_) for new_, (old_, _) in enumerate(keep_) if (k_, old_) in self.jrunup_line}
            self.jump_far = {kk_: v_ for kk_, v_ in self.jump_far.items() if kk_[0] != k_} | fa_
            self.jrunup = {kk_: v_ for kk_, v_ in self.jrunup.items() if kk_[0] != k_} | ru_
            self.jrunup_line = {kk_ for kk_ in self.jrunup_line if kk_[0] != k_} | li_
            if keep_:
                self.jump_tries[k_] = [x_ for _, x_ in keep_]
            else:
                del self.jump_tries[k_]

    def _jump_line_spots(self, k):
        """(JUMP_RUNUP) the route's nodes 200 to 700 u behind jump k's take-off, within 50 deg of its line (landing to
        take-off, carried on), within 40 u of its height, the player box free there and clear all the way to the take-off"""
        lo_, hi_ = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])
        A_, B_ = np.asarray(self.jump_a[k], np.float64), np.asarray(self.jump_b[k], np.float64)
        u_ = (A_ - B_)[:2] / max(1e-6, float(np.hypot(*(A_ - B_)[:2])))
        N_ = np.asarray(self.route.nodes, np.float64)
        d_ = N_[:, :2] - A_[:2]
        r_ = np.hypot(d_[:, 0], d_[:, 1])
        cos_ = (d_ @ u_) / np.maximum(r_, 1e-6)
        cand_ = np.nonzero((r_ >= 200.0) & (r_ <= 700.0) & (cos_ >= np.cos(np.radians(50.0))) & (np.abs(N_[:, 2] - A_[2]) <= 40.0)
                           & ~self.route.dead)[0]
        out_ = []
        a9_ = (A_ + np.array([0.0, 0.0, 9.0])).astype(np.float32)
        for n_ in cand_:
            o_ = (N_[n_] + np.array([0.0, 0.0, 9.0])).astype(np.float32)
            t0_ = self.w.trace(o_, o_ + np.array([0.0, 0.0, 0.1], np.float32), lo_, hi_)
            if t0_["startsolid"]:
                continue
            if self.w.trace(o_, a9_, lo_, hi_)["fraction"] >= 0.999:
                out_.append(int(n_))
        return np.array(out_, np.int64)

    def _jump_learn(self, k, over):
        """(JUMP_WEIGHT) one try at jump k into his success there (see JUMP_WEIGHT)"""
        k = min(int(k), 63)
        a_ = max(1.0 / (self.jw_n[k] + 2.0), 1.0 - 0.5 ** (1.0 / JUMP_W_HALF))
        self.jw_s[k] += a_ * (float(over) - self.jw_s[k])
        self.jw_n[k] += 1.0

    def _jump_far_spots(self):
        """(JUMP_FAR_P) per jump and entry of jump_tries: the spots JUMP_FAR_LO to JUMP_FAR_HI seconds of way before its
        take-off whose way to the entry's goal has that jump as the first one ahead (and, for an item, leads to the nearest
        of its kind); with less way, the farthest fifth of what there is"""
        R_ = self.route
        for k, ents in self.jump_tries.items():
            for e, (g, st, f) in enumerate(ents):
                X = self.jfields[f]
                nxt, jl = X.next[g], X.jlink[g]
                n_ = len(nxt)
                cur = np.arange(n_)
                hit = np.full(n_, -1, np.int64)              # the take-off spot of the first jump ahead, if it is jump k
                live = X.T[g] < 1e8
                for _ in range(400):
                    j_ = jl[cur]
                    at_ = live & (j_ >= 0)
                    hit[at_ & (j_ == k)] = cur[at_ & (j_ == k)]
                    live &= ~at_ & (nxt[cur] >= 0)
                    if not live.any():
                        break
                    cur = np.where(live, nxt[cur], cur)
                ok = (hit >= 0) & ~R_.dead
                if f not in self.jfield_land:
                    same_ = self.intent_more.get(INTENTS.index(self.route_goal[g]), np.array([g], np.int64))
                    ok &= X.T[g] <= X.T[same_].min(0) + 1e-6
                if not ok.any():
                    continue
                tt = np.where(ok, X.T[g] - X.T[g, np.maximum(hit, 0)], -1.0)
                sel = np.nonzero(ok & (tt >= JUMP_FAR_LO) & (tt <= JUMP_FAR_HI))[0]
                if not len(sel):
                    sel = np.nonzero(ok & (tt >= 0.8 * float(tt.max())) & (tt > 0))[0]
                if len(sel):
                    self.jump_far[(k, e)] = sel.astype(np.int64)

    def _rj_step(self, rr, s, prev, reward, r_long):
        """(RJ_RUN_P) the players rr of rocket jump runs this frame: he arrives when he comes down within RJ_LAND of the
        landing from a flight of 8 frames or more that passed the take-off (RJ_EDGE about it: on the floor or in the air,
        as the pros come in from a jump); paid RJ_ARRIVE and the next try. A try ends without pay when he touches the floor
        elsewhere after having been at the take-off, or when its seconds are over."""
        self.stats["rj_frames"] += int(self._counted(rr).sum())
        self.rjrun_new[rr] = False
        self.rjrun_t[rr] -= DT
        kk_ = self.rjrun_k[rr]
        A_, B_, p_ = self.rj_a[kk_], self.rj_b[kk_], s[rr, :3]
        at_a = (np.hypot(p_[:, 0] - A_[:, 0], p_[:, 1] - A_[:, 1]) < RJ_EDGE) & (np.abs(p_[:, 2] - A_[:, 2]) < 64.0)
        near_b = _norm(p_ - B_, axis=1) < RJ_LAND
        landed_ = (s[rr, 6] > 0.5) | ((prev[rr, 5] < 0.0) & (s[rr, 5] > 0.0))   # on the floor, or touched it and jumped again inside the frame
        from_, air_ = self.rjrun_from[rr] | at_a, self.rjrun_air[rr]
        ov_ = near_b & landed_ & from_ & (air_ >= 8)
        fail_ = landed_ & from_ & ~at_a & ~near_b
        self.rjrun_edge[rr] |= at_a
        self.rjrun_air[rr] = np.where(landed_, 0, air_ + 1)
        self.rjrun_from[rr] = np.where(landed_, at_a, from_)
        np.add.at(self.stats["rj_over"], np.minimum(kk_[ov_ & self._counted(rr)], 63), 1)
        for j in np.nonzero(ov_ | fail_ | (self.rjrun_t[rr] <= 0))[0]:
            i = int(rr[j])
            if ov_[j]:
                reward[i] += RJ_ARRIVE
                r_long[i] += RJ_ARRIVE
            self._rj_place(i)

    def rj_teach_label(self):
        """(RJ_TEACH) per player 1 where the label says "jump and fire now" for the next frame (see RJ_TEACH), from the
        state as the frame ends; reads only, changes nothing"""
        lab = np.zeros(self.n, np.int8)
        if not (self.rj_live and self.rjrun.any()):
            self.rj_lab = lab
            return lab
        s = self.state
        kk_ = self.rjrun_k
        A_ = self.rj_a[np.minimum(kk_, len(self.rj_a) - 1)]
        dxy_ = np.hypot(s[:, 0] - A_[:, 0], s[:, 1] - A_[:, 1])
        dz_ = np.abs(s[:, 2] - A_[:, 2]) < 30.0
        ar = np.arange(self.n)
        own_ = self.rjrun & (self.script == 0) & (self.hp > 0)
        floor_ = own_ & (s[:, 6] > 0.5) & dz_
        near_ = floor_ & (dxy_ < RJ_TEACH_R)
        ready_ = near_ & (self.weapon == RL) & (self.ammo[ar, RL] >= 1) & self.has[ar, RL] & (self.cool <= DT + 1e-4)
        ok_ = ready_ & (self.pitch >= RJ_TEACH_PITCH)
        lab[ok_] = 1
        self.rj_lab = lab
        if "rj_near" not in self.stats:                     # (counted seats) his frames in the tries, on the floor within RJ_EDGE of the
            self.stats["rj_near"] = np.zeros(7)             # take-off, within RJ_TEACH_R, with the launcher ready, labelled; the sums of his
        c_ = self._counted(ar)                              # view's pitch on the floor within RJ_TEACH_R and within RJ_EDGE
        edge_ = floor_ & (dxy_ < RJ_EDGE)
        self.stats["rj_near"] += np.array([(own_ & c_).sum(), (edge_ & c_).sum(), (near_ & c_).sum(), (ready_ & c_).sum(), (ok_ & c_).sum(),
                                           self.pitch[near_ & c_].sum(), self.pitch[edge_ & c_].sum()], np.float64)
        return lab

    def _rj_place(self, i):
        """a rocket jump run (RJ_RUN_P): player i begins a try 30 to 90 units of floor before the take-off of one of the pros'
        rocket jumps (every one as often as any other), facing its landing, the rocket launcher in his hand, the pros'
        health and armor at that take-off; his target is the landing (the item row of the try's ways that leads there)"""
        k = int(self.rng.integers(len(self.rjs)))
        r, X, g, st = self.rjs[k], self.rj_fields[k], self.rj_g[k], self.rj_start[k]
        node = int(st[int(self.rng.integers(len(st)))])
        p = X.nodes[node]
        nx = int(X.next[g, node])
        q = X.nodes[nx] if (nx >= 0 and X.jlink[g, node] < 0 and np.hypot(*(r["a"][:2] - p[:2])) > 120.0) else r["b"]   # (near it: toward the landing)
        face = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) + float(self.rng.uniform(-15, 15))
        self.w.reset(i, (p[0], p[1], p[2] + 9.0), (0, 0, 0), face)
        self._fresh(i, face)
        self.ra[i] = False                                  # (his rockets of the last try are gone with it)
        if self.rng.random() < RJ_LOOK_P:                   # (RJ_LOOK_P) his view already down at the pros' look-down
            self.pitch[i] = float(_clip(r.get("look", r["pitch"]) + self.rng.uniform(-5, 5), 0.0, 89.0))   # (RJ_LOOK_CLEAR: "look")
        self.hp[i], self.armor[i] = RJM.stack(r["stack"])
        self.has[i] = False
        self.ammo[i] = 0.0
        self.has[i, ALWAYS] = True
        self.has[i, MG], self.has[i, RL] = True, True
        self.ammo[i, MG], self.ammo[i, RL] = LOADOUTS["all"][1][MG], RJ_AMMO
        self.weapon[i] = RL
        m = self._match_of(i)
        self.item_up[m, self.route_item[g]], self.item_t[m, self.route_item[g]] = True, 0.0
        self.run_k[i] = INTENTS.index(self.route_goal[g])
        self.intent_new[i], self.intent_done[i] = True, True     # the target is read at once
        self.rjrun_k[i] = k
        self.rjrun_t[i] = float(X.T[g, int(X.locate(p[None])[0])]) + RJ_TRY
        self.rjrun_edge[i], self.rjrun_new[i] = False, True
        self.rjrun_air[i], self.rjrun_from[i] = 0, False
        if g < self.bel_t.shape[1]:
            self.bel_t[i, g] = 99.0                         # ... and he knows the row's item is there (its inputs say "up")
        self._replaced = True
        if self._counted(i):
            self.stats["rj_tries"][min(k, 63)] += 1

    def _setup_runs_and_legs(self, su):
        """The jump runs' state and the run targets' weights by intention, the blind-shot places, the legs' switch and its labels'
        state, the open jumps of this map (JUMP_OPEN).
        Reads from the set-up's record: bsp, seed
        Hands on: open_jumps
        Sets on the game: _all_jlinks, _replaced, count_even, jfield_land, jfields, jrun, jrun_edge, jrun_f, jrun_far, jrun_it, jrun_k,
            jrun_lift, jrun_new, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_t, jump_a, jump_b, jump_far, jump_lab_off, jump_open,
            jump_run_p, jump_tries, jumps, jw_n, jw_s, legs, legs_held, legs_keep_who, legs_lab, legs_live, legs_no, legs_on, legs_run,
            legs_sp0, legs_tick, legs_was, legs_wh, rng_keep, route_all, route_j, route_o, run_tw, solo_now, spam_places, teach_runs"""
        bsp, seed = su.bsp, su.seed
        self.jumps, self.route_j, self.jump_tries = [], None, {}     # JUMPS: the pros' jumps, his ways with them, jump -> [(goal, start points, ways)]
        self.jfields = []                                   # ... the sets of ways of a jump run's players (0: route_j; JUMP_ALL: one more a jump)
        self.jrun_f = np.zeros(self.n, np.int64)            # ... which of them his try has
        self.jrun_past = np.zeros(self.n, bool)             # ... he has landed at the jump's landing (over it or not): the item is the goal
        self.jump_lab_off = np.zeros(0, bool)               # ... per jump: no teacher's labels before its landing (sim/jump_labels.json)
        self.jump_run_p = S.JUMP_RUN_P  # share of the playing time in jump runs
        self.run_tw = None                                  # ... the map's weights by intention (None: no row for this map)
        try:
            with open(RUN_TARGETS, encoding="utf-8") as fh_:
                rt_ = json.load(fh_).get(os.path.splitext(os.path.basename(bsp))[0].lower())
            if isinstance(rt_, dict) and rt_:
                self.run_tw = {INTENTS.index(k_): float(v_) for k_, v_ in rt_.items() if k_ in INTENTS and float(v_) > 0}
                self.run_tw = self.run_tw or None
        except (OSError, ValueError):
            pass
        self.jrun = np.zeros(self.n, bool)                  # in a jump run
        self.jrun_k = np.zeros(self.n, np.int64)            # ... the jump his try is for
        self.jrun_t = np.zeros(self.n, np.float32)          # ... the seconds the try has left
        self.jrun_edge = np.zeros(self.n, bool)             # ... he has been at its take-off
        self.jrun_over = np.zeros(self.n, bool)             # ... he is over it
        self.jrun_lift = np.zeros((self.n, 3), np.float32)  # ... (JUMP_OVER_ANY) where he last touched the floor
        self.jrun_new = np.zeros(self.n, bool)              # ... the try began this frame
        self.jrun_it = np.full(self.n, -1, np.int64)        # ... the item that is its target
        self.jrun_paid = np.zeros(self.n, np.float32)       # ... what its way has paid so far (given back if it ends without the item)
        self.jrun_far = np.zeros(self.n, bool)              # ... (JUMP_FAR_P) it began far back, moving
        self.jrun_open = np.zeros(self.n, bool)             # ... (JUMP_WEIGHT) its outcome is not in his success yet
        self.jw_s = np.full(64, 0.5)     # (JUMP_WEIGHT) per jump of this map: his success, his tries counted
        self.jw_n = np.zeros(64)
        self.jfield_land = set()                            # the sets of ways (jfields) whose goal row leads to a jump's landing first
        self.jump_far = {}                                  # (JUMP_FAR_P) (jump, its entry in jump_tries) -> the far starting spots
        self._replaced = False                              # a try began inside this step: the state is read again at its end
        self.count_even = False                             # the jump counters count the even seats only (the trainer: those are always his)
        self.spam_places = np.zeros((0, 3), np.float32)     # BLIND_PLACES: where the pros' blind shots land on this map
        if BLIND_PLACES > 0:
            f_ = os.path.join(_paths.SIM, "pro_places", os.path.splitext(os.path.basename(bsp))[0] + ".json")
            if os.path.exists(f_):
                import json as json_
                self.spam_places = np.array([p_["pos"] for p_ in json_.load(open(f_))["places"]], np.float32).reshape(-1, 3)
        self.legs = np.zeros(self.n, bool)                  # LEGS: his switch as it stands (his legs, not his own movement),
        self.legs_on = np.zeros(self.n, bool)               # ... the movement network moved him this frame,
        self.legs_live = np.zeros(self.n, bool)             # ... the switch was read this frame
        self.solo_now = np.zeros(self.n, bool)              # SOLO_SELF: in a run this frame (his legs' choices not taken)
        self.legs_tick = 0
        self.legs_no = np.zeros(self.n, np.int64)           # ... readings of "my own movement" in a row (LEGS_OFF)
        self.legs_lab = np.full((self.n, 4), -1, np.int8)   # LEGS_LABEL: the movement network's four choices of this frame (-1: no label)
        self.legs_wh = np.zeros(self.n, bool)               # LEGS_KEEP: this frame a withheld stretch has a label (his own outputs moved him),
        self.legs_held = np.zeros(self.n, bool)             # ... the stretch he is in is withheld,
        self.legs_was = np.zeros(self.n, bool)              # ... his switch a frame ago (a stretch begins where it turns on),
        self.legs_keep_who = np.ones(self.n, bool)          # ... the seats stretches are withheld from, and the counters are of,
        self.rng_keep = np.random.default_rng([abs(int(seed)), 0xC1])    # ... the draws' own random stream,
        self.legs_run = np.zeros(self.n, np.int64)          # ... his frames with a label in a row (the counters' run),
        self.legs_sp0 = np.zeros(self.n, np.float32)        # ... his speed over the ground as that run began
        self.teach_runs = "all"                             # the key labels of this map's runs (the trainer's --teacher-skip): "all";
        #   "jump": none in item runs, the movement teacher's in jump runs; "none": none (a map its pupil fails on)
        self.jump_a = self.jump_b = np.zeros((0, 3), np.float32)
        self.route_o = None                                  # JUMP_OPEN: his ways outside jump runs, with the jumps that are open
        self.route_all = None                                # (2.5a) route graph with all pro_gaps links
        self._all_jlinks = None
        open_ = {}
        for part_ in JUMP_OPEN.split(";"):
            if ":" in part_:
                open_[part_.split(":")[0].strip()] = {int(x_) for x_ in part_.split(":")[1].split(",") if x_.strip()}
        open_ = self.jump_open = open_.get(os.path.splitext(os.path.basename(bsp))[0], set())
        su.open_jumps = open_

    def _setup_jump_ways(self, su):
        """The pros' jumps of this map: his ways with them (the open ones, the practised ones), the tries a jump run can start
        from, and their start spots (the pros' run-ups, the stuck spots, the run-up lines, the jumps left out of practice).
        Reads from the set-up's record: bsp, open_jumps
        Sets on the game: _all_jlinks, jdrop_ok, jfields, jfocus, jrunup, jrunup_line, jstart, jump_a, jump_b, jump_far, jump_lab_off,
            jump_tries, jumps, n_real_jumps, route_j, route_o, stuck_names"""
        bsp, open_ = su.bsp, su.open_jumps
        if (JUMPS or open_ or False) and self.route is not None:
            self.jumps = JL.load(os.path.splitext(os.path.basename(bsp))[0], also=open_)
            if self.jumps:
                R_ = self.route
                lk_ = self._all_jlinks = JL.links(self.jumps, R_.nodes, R_.locate, ok=~R_.dead)
                if open_:
                    O_ = self.route_o = R_.linked([l_ for l_ in lk_ if self.jumps[l_[3]]["id"] in open_], self.jumps)
                    O_.walk, O_.T_walk = O_.next, R_.T_walk
            if self.jumps and JUMPS:
                J_ = self.route_j = R_.linked(lk_, self.jumps)
                J_.walk, J_.T_walk = J_.next, R_.T_walk
                self.jump_a = np.array([j_["a"] for j_ in self.jumps], np.float32).reshape(-1, 3)
                self.jump_b = np.array([j_["b"] for j_ in self.jumps], np.float32).reshape(-1, 3)
                for g_, lab_ in enumerate(self.route_goal):
                    same_ = self.intent_more.get(INTENTS.index(lab_), np.array([g_], np.int64))
                    best_ = J_.T[g_] <= J_.T[same_].min(0) + 1e-6       # (the item of its kind his way leads to from there)
                    for k_ in range(len(self.jumps)):
                        st_ = np.nonzero((J_.ji[g_] == k_) & (J_.jd[g_] > JL.run_up(self.jumps[k_]["need"])) & (J_.jd[g_] < 1300.0)
                                         & ~R_.dead & best_)[0]
                        if len(st_):
                            self.jump_tries.setdefault(k_, []).append((g_, st_, 0))
                self.jfields = [J_]
                self.jump_lab_off = np.zeros(len(self.jumps), bool)
                mp_ = os.path.splitext(os.path.basename(bsp))[0]
                self.jstart = {}                             # (PRO_JSTART_P) jump index -> the pros' run-up states
                self.stuck_names = []                        # (STUCK_STARTS) [(index into the jump lists, its name)]
                ps_ = os.path.join(_paths.SIM, "pro_jump_starts", mp_ + ".npz")
                if PRO_JSTART_P > 0 and os.path.exists(ps_):
                    S_ = np.load(ps_)
                    for k_, j_ in enumerate(self.jumps):
                        m_ = (S_["jump_id"] == j_["id"]) & (S_["lead"] <= PRO_JSTART_MAXLEAD)
                        if m_.any():
                            self.jstart[k_] = (S_["pos"][m_], S_["vel"][m_], S_["yaw"][m_])
                self.jfocus = np.array([JUMP_FOCUS_W if j_["id"] in JUMP_FOCUS.get(mp_, ()) else 1.0 for j_ in self.jumps])
                self.jdrop_ok = np.array([j_["id"] in self.jump_open for j_ in self.jumps], bool)   # (JUMP_KEEP_CLOSED)
                jl_ = os.path.join(_paths.SIM, "jump_labels.json")
                if os.path.exists(jl_):
                    off_ = set(json.load(open(jl_)).get("off", {}).get(os.path.splitext(os.path.basename(bsp))[0], []))
                    self.jump_lab_off = np.array([j_["id"] in off_ for j_ in self.jumps], bool)
                for k_ in (range(len(self.jumps)) if JUMP_ALL else ()):      # (see JUMP_ALL: the jump made free on the way to an item)
                    if k_ in self.jump_tries or not any(l_[3] == k_ for l_ in lk_):
                        continue
                    X_ = R_.linked([(a_, b_, 0.1 if q_ == k_ else t_, q_) for a_, b_, t_, q_ in lk_], self.jumps)
                    X_.walk, X_.T_walk = X_.next, R_.T_walk
                    nb_ = int(R_.locate(self.jump_b[k_][None])[0])
                    found_ = []
                    for g_, lab_ in enumerate(self.route_goal):
                        same_ = self.intent_more.get(INTENTS.index(lab_), np.array([g_], np.int64))
                        best_ = X_.T[g_] <= X_.T[same_].min(0) + 1e-6
                        st_ = np.nonzero((X_.ji[g_] == k_) & (X_.jd[g_] > JL.run_up(self.jumps[k_]["need"])) & (X_.jd[g_] < 1300.0)
                                         & ~R_.dead & best_)[0]
                        if len(st_) and X_.T[g_, nb_] < 1e8:
                            found_.append((float(X_.T[g_, nb_]), g_, st_))
                    for _, g_, st_ in sorted(found_, key=lambda f_: f_[0])[:2]:     # (the two items nearest behind the landing)
                        self.jump_tries.setdefault(k_, []).append((g_, st_, len(self.jfields)))
                    if k_ in self.jump_tries:
                        self.jfields.append(X_)
                for k_ in (range(len(self.jumps)) if JUMP_ALL else ()):      # (... and the jumps that still have none: to the landing first)
                    if k_ in self.jump_tries or not any(l_[3] == k_ for l_ in lk_):
                        continue
                    nb_ = int(R_.locate(self.jump_b[k_][None])[0])
                    one_ = [g_ for g_, lab_ in enumerate(self.route_goal)
                            if INTENTS.index(lab_) not in self.intent_more and J_.T[g_, nb_] < 1e8]
                    if not one_:
                        continue
                    g_ = min(one_, key=lambda q_: float(J_.T[q_, nb_]))      # the item nearest behind the landing
                    import copy as copy_
                    Rk_ = copy_.copy(R_)
                    Rk_.goals = np.array(R_.goals, np.float32).copy()
                    Rk_.goals[g_] = self.jump_b[k_]                          # (that item's row: the way to the landing)
                    X_ = Rk_.linked(lk_, self.jumps)
                    X_.walk, X_.T_walk, X_.goals = X_.next, R_.T_walk, R_.goals
                    ok_ = (X_.ji[g_] == k_) & (X_.jd[g_] < 1300.0) & ~R_.dead & (X_.T[g_] < 1e8)
                    far_ = float(X_.jd[g_][ok_].max()) if ok_.any() else 0.0
                    if not ok_.any():
                        continue
                    need_ = JL.run_up(self.jumps[k_]["need"])
                    st_ = np.nonzero(ok_ & (X_.jd[g_] >= (need_ if far_ > need_ else 0.6 * far_)))[0]
                    if not len(st_):
                        continue
                    X_.T[g_] = np.where(X_.T[g_] < 1e8, X_.T[g_] + J_.T[g_, nb_], X_.T[g_]).astype(X_.T.dtype)   # (... and the rest from there)
                    self.jump_tries[k_] = [(g_, st_, len(self.jfields))]
                    self.jfield_land.add(len(self.jfields))
                    self.jfields.append(X_)
                if JUMP_FAR_P > 0:
                    self._jump_far_spots()
                self.n_real_jumps = len(self.jumps)
                if STUCK_STARTS:                             # (STUCK_STARTS) the spots he gets stuck at, as tries after the jumps
                    for sp_ in [x_ for x_ in json.load(open(STUCK_FILE)) if x_["map"] == mp_]:
                        if sp_["goal"] not in self.route_goal:
                            continue
                        g_ = int(np.argmin([float(J_.T[q_, int(R_.locate(np.array([sp_["start"]], np.float32))[0])]) if lab_ == sp_["goal"]
                                            else 1e9 for q_, lab_ in enumerate(self.route_goal)]))
                        a_ = np.array(sp_["start"], np.float32)
                        n0_ = int(R_.locate(a_[None])[0])
                        if float(J_.T[g_, n0_]) >= 1e8:
                            continue
                        nd_, b_ = n0_, None                  # the escape: the first spot on his way at STUCK_ESC units from the start
                        for _ in range(400):
                            nx_ = int(J_.next[g_, nd_])
                            if nx_ < 0:
                                break
                            nd_ = nx_
                            if math.hypot(*(R_.nodes[nd_][:2] - a_[:2])) >= STUCK_ESC or abs(float(R_.nodes[nd_][2] - a_[2])) >= 48.0:
                                b_ = np.array(R_.nodes[nd_], np.float32)
                                break
                        if b_ is None:
                            b_ = np.array(R_.goals[g_], np.float32)
                        k_ = len(self.jump_a)
                        self.jump_a = np.concatenate([self.jump_a, a_[None]])
                        self.jump_b = np.concatenate([self.jump_b, b_[None]])
                        self.jump_lab_off = np.append(self.jump_lab_off, True)
                        self.jfocus = np.append(self.jfocus, 1.0)
                        self.jdrop_ok = np.append(self.jdrop_ok, True)
                        self.jump_tries[k_] = [(g_, np.array([n0_]), 0)]
                        jt_, rs_ = float(sp_.get("jitter", 24.0)), np.random.default_rng(7 + k_)    # (its own draws: the run's stream untouched)
                        P_ = a_[None] + np.c_[rs_.uniform(-jt_, jt_, (64, 2)), np.zeros(64)].astype(np.float32)
                        self.jstart[k_] = (P_, np.zeros((64, 3), np.float32),
                                           (float(sp_["yaw"]) + rs_.uniform(-30, 30, 64)).astype(np.float32))
                        self.stuck_names.append((k_, sp_["name"]))
                if JUMP_SOLID_FIX:                           # (JUMP_SOLID_FIX) no start spot inside something solid
                    self._jump_solid_fix()
                self.jrunup = {}                             # (JUMP_RUNUP) (jump, entry) -> run-up start spots
                self.jrunup_line = set()
                if JUMP_RUNUP > 0:
                    self._jump_runup()
                    self._jump_runup_drop()
                sk_ = JUMP_SKIP.get(mp_, set())                  # (JUMP_SKIP) the jumps the owner left out of practice
                for k_ in [k_ for k_ in list(self.jump_tries) if k_ < self.n_real_jumps and int(self.jumps[k_]["id"]) in sk_]:
                    del self.jump_tries[k_]
                    self.jump_far = {kk_: v_ for kk_, v_ in self.jump_far.items() if kk_[0] != k_}
                    self.jrunup = {kk_: v_ for kk_, v_ in self.jrunup.items() if kk_[0] != k_}
                    self.jrunup_line = {kk_ for kk_ in self.jrunup_line if kk_[0] != k_}
                    self.jstart.pop(k_, None)

    def _setup_rocket_jumps(self, su):
        """The rocket jump runs' state and the map's rocket jumps (a try's ways, its goal row and start spots); with RJ_OPEN, his
        ways in games with the open rocket jumps.
        Reads from the set-up's record: bsp
        Sets on the game: rj_a, rj_b, rj_fields, rj_g, rj_open_field, rj_run_p, rj_start, rjrun, rjrun_air, rjrun_edge, rjrun_from,
            rjrun_k, rjrun_new, rjrun_t, rjs"""
        bsp = su.bsp
        self.rjs, self.rj_fields, self.rj_g, self.rj_start = [], [], [], []     # RJ_RUN_P: the map's rocket jumps, a try's ways,
        self.rj_open_field = None                           # ... the goal row that is the landing, the starting spots; RJ_OPEN
        self.rj_run_p = RJ_RUN_P
        self.rjrun = np.zeros(self.n, bool)                 # in a rocket jump run
        self.rjrun_k = np.zeros(self.n, np.int64)           # ... the rocket jump his try is for (into rjs)
        self.rjrun_t = np.zeros(self.n, np.float32)         # ... the seconds the try has left
        self.rjrun_edge = np.zeros(self.n, bool)            # ... he has been at its take-off
        self.rjrun_new = np.zeros(self.n, bool)             # ... the try began this frame
        self.rjrun_air = np.zeros(self.n, np.int64)         # ... frames in the air since he last touched the floor
        self.rjrun_from = np.zeros(self.n, bool)            # ... he has been at the take-off since he last touched the floor
        mapn_ = os.path.splitext(os.path.basename(bsp))[0]
        rj_open_ = {}
        for part_ in RJ_OPEN.split(";"):
            if ":" in part_:
                rj_open_[part_.split(":")[0].strip()] = part_.split(":")[1].strip()
        rj_runs_ = (RJ_RUN_P > 0 or RJ_ONLY_MAP) and (not RJ_ONLY_MAP or mapn_ in RJ_ONLY_MAP)   # (RJ_ONLY: the runs on its maps only)
        if (rj_runs_ or mapn_ in rj_open_) and self.route is not None:
            RJ_ = RJM
            R_ = self.route
            rjs_ = RJ_.load(mapn_, only=RJ_.cleared(mapn_))
            lk_ = RJ_.links(rjs_, R_.nodes, R_.locate, ok=~R_.dead)
            items_ = [g_ for g_, lab_ in enumerate(self.route_goal) if INTENTS.index(lab_) not in self.intent_more
                      and 0 < INTENTS.index(lab_) < HOLD_INTENT]       # (a row of an item the map has once: its intention names it alone)
            keep_ = sorted({l_[3] for l_ in lk_})
            if RJ_ONLY_MAP:                                  # (RJ_ONLY) the runs' rocket jumps: its numbers only
                keep_ = [k_ for k_ in keep_ if rjs_[k_]["id"] in RJ_ONLY_MAP.get(mapn_, ())]
            if rj_runs_ and items_ and keep_:
                self.rjs = [rjs_[k_] for k_ in keep_]
                if RJ_LOOK_CLEAR:                            # (RJ_LOOK_CLEAR) the look-down of the execution that cleared it
                    fc_ = json.load(open(os.path.join(_paths.SIM, "rj_clear.json"))).get("first", {}).get(mapn_, {})
                    for r_ in self.rjs:
                        if str(r_["id"]) in fc_ and fc_[str(r_["id"])].get("pitch") is not None:
                            r_["look"] = float(fc_[str(r_["id"])]["pitch"])
                new_ = {k_: j_ for j_, k_ in enumerate(keep_)}
                lk2_ = [(a_, b_, t_, new_[k_]) for a_, b_, t_, k_ in lk_ if k_ in new_]   # (RJ_ONLY: its links only)
                for j_, r_ in enumerate(self.rjs):
                    g_ = min(items_, key=lambda q_: float(_norm(np.asarray(R_.goals[q_]) - r_["b"])))   # (the item nearest the landing: its row)
                    X_ = RJ_.field(R_, g_, [l_ for l_ in lk2_ if l_[3] == j_], self.rjs, goal=r_["b"])
                    d_ = np.hypot(R_.nodes[:, 0] - r_["a"][0], R_.nodes[:, 1] - r_["a"][1])
                    st_ = np.nonzero((X_.ji[g_] == j_) & (X_.jd[g_] >= RJ_BACK[0]) & (X_.jd[g_] <= RJ_BACK[1]) & ~R_.dead)[0]   # (RJ_BACK units of way before it)
                    if not len(st_):
                        side_ = ((R_.nodes[:, :2] - r_["a"][:2]) * (r_["b"][:2] - r_["a"][:2])).sum(1) <= 0.0
                        st_ = (d_ > 30.0) & (d_ < 90.0) & (np.abs(R_.nodes[:, 2] - r_["a"][2]) < 30.0) & ~R_.dead & (X_.T[g_] < 1e8)
                        st_ = np.nonzero(st_ & side_)[0] if (st_ & side_).any() else np.nonzero(st_)[0]
                    if not len(st_):
                        st_ = np.nonzero((d_ < 44.0) & (np.abs(R_.nodes[:, 2] - r_["a"][2]) < 30.0) & ~R_.dead)[0]
                    self.rj_fields.append(X_)
                    self.rj_g.append(int(g_))
                    self.rj_start.append(st_)
                self.rj_a = np.array([r_["a"] for r_ in self.rjs], np.float32).reshape(-1, 3)
                self.rj_b = np.array([r_["b"] for r_ in self.rjs], np.float32).reshape(-1, 3)
            if mapn_ in rj_open_:                            # (RJ_OPEN) his ways in games with the open rocket jumps
                ids_ = None if rj_open_[mapn_] == "all" else {int(x_) for x_ in rj_open_[mapn_].split(",") if x_.strip()}
                lo_ = [l_ for l_ in lk_ if ids_ is None or rjs_[l_[3]]["id"] in ids_]
                if lo_:
                    js_, lj_ = [], []
                    if self.route_o is not None:             # (JUMP_OPEN too: its open jumps first, then the rocket jumps)
                        js_ = list(self.jumps)
                        lj_ = [l_ for l_ in JL.links(self.jumps, R_.nodes, R_.locate, ok=~R_.dead) if self.jumps[l_[3]]["id"] in self.jump_open]
                    self.rj_open_field = RJ_.linked_all(R_, lj_ + [(a_, b_, t_, k_ + len(js_)) for a_, b_, t_, k_ in lo_], js_ + rjs_,
                                                        RJ_OPEN_COST, n_plain=len(js_))

    def _step_run_pay(self, rec):
        """Item runs and jump runs: the way gained against the clock, a bonus on taking the item, a jump's try counted; the
        way's seconds kept for the next frame. (Its condition repeats _step_way_pay's: the two were one block, split here.)
        Reads from the step's record: has_target, in_run, item_soon, n_seats, pay_game, reward, state, state_before, way_gained,
            way_left, way_pay_now, way_pays
        Hands on: pay_game, reward
        Changes on the game: intent_phi, jrun_edge, jrun_f, jrun_lift, jrun_new, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_spd,
            jrun_t, stats"""
        gain, in_run, n, pay, pay_now = rec.way_gained, rec.in_run, rec.n_seats, rec.way_pays, rec.way_pay_now
        phi, prev, r_long, reward, s, soon = rec.way_left, rec.state_before, rec.pay_game, rec.reward, rec.state, rec.item_soon
        valid = rec.has_target
        if self.route is not None:
            run = in_run & (self.script == 0)
            if run.any():                                   # item runs: the way gained against the clock, a bonus on taking it
                alive = run & (self.hp > 0)
                aw_ = alive & ~self.rjrun                    # (RJ_RUN_P: a rocket jump run pays its arrival only, below)
                reward += RUN_SCALE * (np.where(pay, gain, 0.0) - DT) * aw_
                r_long += RUN_SCALE * (np.where(pay, gain, 0.0) - DT) * aw_
                sp_ = np.hypot(s[:, 3], s[:, 4])
                self.stats["move_frames"] += int(aw_.sum())
                self.stats["move_speed"] += float(sp_[aw_].sum())
                self.stats["move_fast"] += int(((sp_ > 330) & (s[:, 6] < 0.5) & aw_).sum())
                arr = run & self.intent_done & (self.run_k > 0) & (self.intent == self.run_k) & ~self.rjrun     # (the pickup may be booked after this block: no "since last frame" test)
                gone = run & ~arr & (self.run_k > 0) & (self.intent == self.run_k) & valid & ~soon & ~self.intent_done & ~self.rjrun
                rr = np.nonzero(alive & self.rjrun)[0] if self.rj_live else ()     # (RJ_RUN_P) rocket jump runs: at the landing, or not
                if len(rr):
                    self._rj_step(rr, s, prev, reward, r_long)
                self.jrun_new[:] = False
                jr = np.nonzero(alive & self.jrun)[0]       # jump runs: over the gap, fallen short of it, or out of time
                if len(jr):
                    self.stats["jump_frames"] += len(jr)
                    self.jrun_t[jr] -= DT
                    kk_ = self.jrun_k[jr]
                    A_, B_, p_ = self.jump_a[kk_], self.jump_b[kk_], s[jr, :3]
                    self.jrun_paid[jr] += (pay_now[jr] + RUN_SCALE * np.where(pay[jr], gain[jr], 0.0)).astype(np.float32)
                    if JRUN_SPEED_BACK and getattr(self, "_spr_now", None) is not None and len(self._spr_now) == n:
                        if getattr(self, "jrun_spd", None) is None or len(self.jrun_spd) != n:
                            self.jrun_spd = np.zeros(n, np.float32)
                        self.jrun_spd[jr] += self._spr_now[jr]   # (its own counter: the speed pay is in reward only, not r_long)
                    self.jrun_edge[jr] |= (np.hypot(p_[:, 0] - A_[:, 0], p_[:, 1] - A_[:, 1]) < 120.0) & (np.abs(p_[:, 2] - A_[:, 2]) < 64.0)
                    landed_ = (s[jr, 6] > 0.5) | ((prev[jr, 5] < 0.0) & (s[jr, 5] > 0.0))   # on the floor, or touched it and jumped again inside the frame
                    ov_ = ~self.jrun_over[jr] & self.jrun_edge[jr] & (_norm(p_ - B_, axis=1) < 110.0) & (landed_ | arr[jr])
                    if JUMP_OVER_ANY:                        # (JUMP_OVER_ANY) over it from his own take-off
                        L_ = self.jrun_lift[jr]
                        gap_ = np.hypot(A_[:, 0] - B_[:, 0], A_[:, 1] - B_[:, 1])
                        if JUMP_OVER_ANY >= 2:                   # (=2) from the take-off's side, at its height
                            u_ = (A_[:, :2] - B_[:, :2]) / np.maximum(gap_, 1e-6)[:, None]
                            far_ = ((L_[:, :2] - B_[:, :2]) * u_).sum(1) >= 0.5 * gap_
                            high_ = np.abs(L_[:, 2] - A_[:, 2]) <= 48.0
                            ring_ = 128.0
                        else:
                            far_ = np.hypot(L_[:, 0] - B_[:, 0], L_[:, 1] - B_[:, 1]) >= 0.6 * gap_
                            high_ = L_[:, 2] >= np.minimum(A_[:, 2], B_[:, 2]) - 48.0
                            ring_ = 110.0
                        at_ = (_norm(p_ - B_, axis=1) < ring_) & (p_[:, 2] >= B_[:, 2] - 40.0)
                        if JUMP_OVER_ANY >= 2:                   # (=2) this rule alone: "been at the take-off, then at the landing
                            ov_ = ~self.jrun_over[jr] & at_ & far_ & high_ & landed_    # some way" counted walks round (Hektik 15)
                            if JUMP_OVER_ANY >= 3:               # (=3) ... and down no shorter than the gap less 64 u from the take-off
                                ov_ &= ((p_[:, :2] - A_[:, :2]) * -u_).sum(1) >= gap_ - 64.0
                        else:
                            ov_ |= ~self.jrun_over[jr] & at_ & far_ & high_ & landed_
                        self.jrun_lift[jr[landed_]] = p_[landed_]
                    self.jrun_over[jr[ov_]] = True
                    _ov_pay = JUMP_OVER_PAY
                    if _ov_pay > 0:                          # (JUMP_OVER_PAY) over the gap: paid once a try, kept
                        reward[jr[ov_]] += _ov_pay
                        r_long[jr[ov_]] += _ov_pay
                    for i_ in (jr[ov_ & self.jrun_open[jr]] if JUMP_WEIGHT else ()):   # (JUMP_WEIGHT) over: into his success
                        self._jump_learn(int(self.jrun_k[i_]), True)
                        self.jrun_open[i_] = False
                    oc_ = ov_ & self._counted(jr)
                    self.stats["jump_far"][1] += int((oc_ & ~self.jrun_far[jr]).sum())
                    self.stats["jump_far"][3] += int((oc_ & self.jrun_far[jr]).sum())
                    past_ = ov_ | ((_norm(p_ - B_, axis=1) < 110.0) & landed_)     # landed at the jump's landing, over it or
                    self.jrun_past[jr[past_]] = True                                        # round it: from here the plain ways with
                    self.jrun_f[jr[past_]] = 0                                              # the pros' jumps, to the item
                    _jstat_cap = 63
                    np.add.at(self.stats["jump_over"], np.minimum(kk_[ov_ & self._counted(jr)], _jstat_cap), 1)
                    at_gap_ = np.hypot(p_[:, 0] - B_[:, 0], p_[:, 1] - B_[:, 1]) < np.hypot(A_[:, 0] - B_[:, 0], A_[:, 1] - B_[:, 1]) + 150.0
                    short_ = self.jrun_edge[jr] & ~self.jrun_over[jr] & at_gap_ & (p_[:, 2] < np.minimum(A_[:, 2], B_[:, 2]) - 90.0)
                    np.add.at(self.stats["jump_short"], np.minimum(kk_[short_ & self._counted(jr)], _jstat_cap), 1)
                    for i in jr[(short_ | (self.jrun_t[jr] <= 0)) & ~arr[jr]]:
                        reward[i] -= float(self.jrun_paid[i])    # a try that ends without the item gives back what its way paid
                        r_long[i] -= float(self.jrun_paid[i])
                        if JRUN_SPEED_BACK and getattr(self, "jrun_spd", None) is not None:
                            reward[i] -= float(self.jrun_spd[i])  # ... and its speed pay (JRUN_SPEED_BACK; reward only)
                        self._jump_place(int(i))
                for i in np.nonzero(arr | gone | (run & (self.run_k == 0)))[0]:
                    if self.jrun_new[i]:
                        continue
                    if arr[i]:
                        reward[i] += RUN_ARRIVE
                        r_long[i] += RUN_ARRIVE
                        self.stats["move_arrive"] += 1
                    if self.jrun[i]:
                        self._jump_place(int(i))            # the next try
                    else:
                        self._run_pick(int(i))
            self.intent_phi = phi.astype(np.float32)

        self._ps("runs", reward)
        rec.pay_game, rec.reward = r_long, reward

