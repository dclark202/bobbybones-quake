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
        if self.rc is not None:                              # (ROUTE_COPY) the try before ends; this one's route
            self._rc_close(i)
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
        if self.rc is not None:                              # (ROUTE_COPY) a try at the route's jump: one of its routes
            on_ = k == self.rc["k"]
            nr_ = len(self.rc["routes"])
            self.rc_r[i] = (0 if nr_ == 1 or self.rc_rng.random() < ROUTE_COPY_P else 1) if on_ else -1
            self.rc_ph[i], self.rc_i[i], self.rc_jmp[i], self.rc_down[i] = 0, 0, False, False
            self.rc_g[i], self.rc_vz[i] = g, 0.0
            self.rc_live[i], self.rc_arr[i] = on_ and bool(self._counted(i)), False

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

