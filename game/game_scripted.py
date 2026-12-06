"""(carry stage 4) the scripted players: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameScriptedPart:
    """the scripted players"""

    def _new_goal(self, i):
        """movement round: pick a big item 1.5-12 s away (by the nav graph) as player i's goal"""
        f = self.field
        pos = self.w.state()[i, :3]
        node, _ = f.locate(pos[None])
        T = f.T[:, node[0]]
        ok = np.nonzero((T > 3.0) & (T < 20.0))[0]            # long trips: speed has to be built and kept
        if not len(ok):
            ok = np.nonzero((T > 1.0) & (T < 1e8))[0]
        if not len(ok):
            self.goal[i] = -1
            return
        g = int(self.rng.choice(ok))
        self.goal[i] = g
        self.phi[i] = f.potential(np.array([g]), pos[None])[0][0]

    @staticmethod
    def _enter(R, g, node, nx, near, tp, ground, pos=None, vz=None, swim=None):
        """the walker's target when the link from his point, or the one after the next point he has all but reached, goes
        through a jump pad or a teleporter: its plate or entrance (see RouteField.via). Only on the ground: thrown by the
        pad he steers for where it takes him, not back to the plate."""
        v0 = R.via[g, node]
        v1 = R.via[g, np.maximum(nx, 0)]
        if pos is not None:                                  # WALK_FIX: in a hop of his own beside the entrance it stays the target;
            with np.errstate(invalid="ignore"):              # only thrown by a pad (fast upward, or well above its plate) is he "in flight"
                beside = (vz < 290.0) & ((pos[:, 2] - np.where(np.isnan(v0[:, 2]), v1[:, 2], v0[:, 2])) < 64.0)
            ground = ground | beside
        if swim is not None:                                 # ... and swimming he is not in flight either (a teleporter under water)
            ground = ground | swim
        tp = np.where((ground & near & (nx >= 0) & ~np.isnan(v1[:, 0]))[:, None], v1, tp)
        return np.where((ground & ~np.isnan(v0[:, 0]))[:, None], v0, tp)

    # ---------------------------------------------------------------- scripted players
    def _script_actions(self, idx):
        """actions for scripted players. 1 = strafing target (moves unpredictably, never shoots).
        2 = fighter: turns onto the opponent when in view (limited turn speed, a little noise), fires when on
        target, picks rockets close / lightning mid / rail far, strafes, and wanders toward open space otherwise."""
        k = len(idx)
        s, rng = self.state, self.rng
        self.sc_t[idx] -= DT
        ch = idx[self.sc_t[idx] <= 0]
        if len(ch):
            self.sc_t[ch] = np.where(self.sc_persona[ch] == 4, rng.uniform(0.15, 0.5, len(ch)),
                                     rng.uniform(0.3, 1.2, len(ch)))          # the dodger changes direction fast
            self.sc_wpn[ch] = rng.choice([RL, RG, LG, SG, PG, MG], len(ch))
            nm_ = ch[self.sc_persona[ch] == NIGHTMARE]
            if len(nm_):
                self.sc_wpn[nm_] = rng.choice(NM_WEAPONS, len(nm_), p=NM_WEIGHTS / NM_WEIGHTS.sum())
            self.sc_dir[ch] = rng.choice([-1, -1, 1, 1, 0], len(ch))
            self.sc_fwd[ch] = rng.choice([-1, 0, 0, 1], len(ch))
            self.sc_jump[ch] = (rng.random(len(ch)) < 0.2) & (self.sc_persona[ch] != NIGHTMARE)
        if self.sc_style:                                   # test rooms: a fixed, repeatable target pattern
            ph = (self.round_t[idx // self.G] / DT).astype(np.int64)
            if self.sc_style == 1:                           # still
                self.sc_dir[idx], self.sc_fwd[idx], self.sc_jump[idx] = 0, 0, False
            else:                                            # strafe left/right, switching every 0.8 s
                side = np.where((ph // 32) % 2 == 0, 1, -1)
                if self.sc_style == 2:                       # slow: moves one frame in three (~1/3 run speed)
                    side = np.where(ph % 3 == 0, side, 0)
                self.sc_dir[idx], self.sc_fwd[idx] = side, 0
                self.sc_jump[idx] = self.sc_style == 4
        fighter = self.script[idx] == 2
        opp = self.foe[idx]
        runner = self.script[idx] == 3                      # the item runner aims, fires and picks weapons as the fighter does
        fighter = fighter | runner
        eye = s[idx, :3] + np.array([0, 0, VIEW_H], np.float32)
        vis = self.visible[idx] & fighter
        tgt = np.where(vis[:, None], s[opp, :3], self.known[idx]) + np.array([0, 0, 4.0], np.float32)
        to = tgt - eye
        dist = _norm(to, axis=1) + 1e-6
        ey = (np.degrees(np.arctan2(to[:, 1], to[:, 0])) - self.yaw[idx] + 180.0) % 360.0 - 180.0
        ep = -np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1]) + 1e-6)) - self.pitch[idx]
        # wander: turn toward the most open direction in the front half
        ang = np.degrees(np.linspace(0, 2 * np.pi, N_WALL, endpoint=False))
        ang = (ang + 180.0) % 360.0 - 180.0
        score = self.walls[idx] + 0.3 * np.cos(np.radians(ang))[None, :] + rng.uniform(0, 0.1, (k, N_WALL))
        score[:, np.abs(ang) > 100] = -1.0
        wander = ang[score.argmax(1)]
        per = self.sc_persona[idx]
        rush = fighter & (per == 2) & (dist < 400)             # the rusher aims rockets at the feet
        ep = np.where(rush, -np.degrees(np.arctan2(to[:, 2] - 24.0, np.hypot(to[:, 0], to[:, 1]) + 1e-6))
                      - self.pitch[idx], ep)
        chase = fighter & ((self.seen_t[idx] < 2.0) | self.sc_look[idx])
        turn = np.where(vis | chase, _clip(ey * P_GAIN[per], -10, 10), _clip(wander * 0.15, -6, 6))
        turn = np.where(fighter, turn + rng.normal(0, 1.0, k) * P_NOISE[per], _clip(wander * 0.1, -3, 3))
        if self.sc_style:
            turn = np.where(fighter, turn, 0.0)             # test-room targets keep their facing (straight strafes)
        dpit = np.where(vis | self.sc_look[idx], _clip(ep * 0.4, -6, 6), -self.pitch[idx] * 0.2)
        out = np.zeros((k, len(ACTION_DIMS)), np.int64)
        ffwd = np.where(vis, np.where(dist > P_FAR[per], 1, np.where(dist < P_NEAR[per], -1, self.sc_fwd[idx])), 1)
        hurt = (per == 4) & (self.hp[idx] + self.armor[idx] < 80)
        ffwd = np.where(hurt & vis, -1, ffwd)                  # the dodger backs off when hurt
        ffwd = np.where(per == 5, 0, ffwd)                     # the stander does not move
        fside = np.where((per == 5) | (per == 6), 0, self.sc_dir[idx])
        fjump = np.where(per == 6, True, np.where(per == 5, False, self.sc_jump[idx]))
        out[:, 0] = np.where(fighter, ffwd, self.sc_fwd[idx]) + 1
        out[:, 1] = np.where(fighter, fside, self.sc_dir[idx]) + 1
        out[:, 2] = np.where(fighter, fjump, self.sc_jump[idx])
        out[:, 3] = np.abs(TURN[None, :] - turn[:, None]).argmin(1)
        out[:, 4] = np.abs(PITCH[None, :] - dpit[:, None]).argmin(1)
        am = self.ammo[idx]
        want = np.where((dist < 350) & (am[:, RL] > 0), RL, np.where((dist < 800) & (am[:, LG] > 0), LG,
                        np.where(am[:, RG] > 0, RG, np.where(am[:, MG] > 0, MG, G))))
        fixed = P_WEAPON[per]
        fx = np.maximum(fixed, 0)
        want = np.where((fixed >= 0) & (am[np.arange(k), fx] > 0), fx, want)
        want = np.where(fixed == -2, self.sc_wpn[idx], want)
        nmw = self.sc_wpn[idx]                               # the stand-in: its drawn weapon if he has it, the rail far off
        nmw = np.where((dist > 700) & self.has[idx, RG] & (am[:, RG] > 0), RG, nmw)
        want = np.where((fixed == -3) & self.has[np.arange(k) * 0 + idx, nmw] & (am[np.arange(k), nmw] > 0), nmw, want)
        want = np.where((self.script[idx] == 3) & (per == LOBBER) & (dist > LOB_PG_NEAR) & (dist < LOB_PG_FAR)   # 150 to 1,000 units
                        & (am[:, PG] > 0), PG, want)     # (2026-10-10: its grenades and plasma made 0 to 25% of its frags; he has to meet them)
        cur = self.weapon[idx]
        out[:, 6] = np.where(fighter & (want != cur) & self.has[idx, want], want + 1, 0)
        tol = np.where((cur == RL) | (cur == SG), 6.0, 2.5)
        out[:, 5] = (vis & (np.abs(ey) < tol) & (np.abs(ep) < 4.0)) | (fighter & (per == 7))   # the spammer always fires
        if runner.any() and self.route is not None:
            self._runner_keys(idx, runner, out, vis | chase)
            self._lob(idx, out, vis)
        if RDRILL:                                           # (RDRILL) the drill's target (script 5): its own keys
            self._rdr_keys(idx, out)
        return out

    def _runner_keys(self, idx, r, out, engaged):
        """script 3, the item runner (owner, 2026-10-07): he goes for what the item rule names (intent_rule: the mega
        when hurt, the red armor when bare, else the nearest big weapon he lacks) along the walking graph, and fights
        like the all-round scripted fighter when an enemy is in view, still moving along his way. He starts with the
        game's spawn and takes what he walks over. Not rewarded and not imitated: he is in a share of the rounds
        (RUNNER_P) so that the learner meets an opponent who turns up with the stack.
        TRICKS: the holder, the lobber and the watcher are runners too; where _trick_goals names a place that is not an
        item (a spawn point, a post) they walk there by the same rules."""
        R, s = self.route, self.state
        rl = np.nonzero(r)[0]
        ri = idx[rl]
        node = R.locate(s[ri, :3])
        lab = np.array([INTENTS.index(l) if l in INTENTS else -1 for l in self.route_goal], np.int64)
        k = self.intent_teach[ri]
        T = np.where(lab[None, :] == k[:, None], R.T_walk[:, node].T, 1e9)   # (he walks: the walking map's ways)
        gi = T.argmin(1)
        go = (k > 0) & (T[np.arange(len(ri)), gi] < 1e8)
        xg = np.full(len(ri), -1, np.int64)
        if True and self.route_x is not None:
            xg = self._trick_goals(ri, rl, engaged[rl], k)
        self._walk_keys(R, ri[xg == -1], rl[xg == -1], gi[xg == -1], go[xg == -1], out, engaged)
        if (xg >= 0).any():
            X = self.route_x
            xs = xg >= 0
            ok = X.T_walk[xg[xs], X.locate(s[ri[xs], :3])] < 1e8
            self._walk_keys(X, ri[xs], rl[xs], xg[xs], ok, out, engaged)
        st = rl[(xg == -2) & ~engaged[rl]]                   # at his post, nobody in view: he stands
        out[st, 0], out[st, 1], out[st, 2] = 1, 1, 0

    def _walk_keys(self, R, ri, rl, gi, go, out, engaged):
        """the keys of walkers ri (rows rl of out) along the ways of R to its goal gi"""
        if not len(ri):
            return
        s = self.state
        pos = s[ri, :3]
        node = R.locate(pos)
        nx = R.walk[gi, node]
        tp = np.where((nx >= 0)[:, None], R.nodes[np.maximum(nx, 0)], R.goals[gi])
        near = np.hypot(tp[:, 0] - pos[:, 0], tp[:, 1] - pos[:, 1]) < 48.0
        near = near & (np.abs(tp[:, 2] - pos[:, 2]) < 56.0)   # ... and at its height (a landing under the edge is not reached)
        nx2 = np.where(nx >= 0, R.walk[gi, np.maximum(nx, 0)], -1)
        tp = np.where((near & (nx2 >= 0))[:, None], R.nodes[np.maximum(nx2, 0)], tp)   # look one step further when close
        tp = np.where((near & (nx >= 0) & (nx2 < 0))[:, None], R.goals[gi], tp)
        tp = self._enter(R, gi, node, nx, near, tp, s[ri, 6] > 0.5, pos, s[ri, 5],
                         (self.wet[ri] >= 2))
        is_via = True & ~np.isnan(R.via[gi, node][:, 0])
        d = tp - pos
        hd = np.hypot(d[:, 0], d[:, 1])
        rel_deg = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - self.yaw[ri] + 180.0) % 360.0 - 180.0
        rel = np.radians(rel_deg)
        fwd = np.where(np.cos(rel) > 0.38, 1, np.where(np.cos(rel) < -0.38, -1, 0))
        side = np.where(np.sin(rel) > 0.38, -1, np.where(np.sin(rel) < -0.38, 1, 0))     # +1 = strafe right
        slow = np.hypot(s[ri, 3], s[ri, 4]) < 80.0
        self.sc_stuck[ri] = np.where(slow & go, self.sc_stuck[ri] + 1, 0)
        up = (d[:, 2] > 18.0) & (hd < 260.0) & ~is_via       # a step up, a ledge (an entrance is not one)
        gap = (hd > 150.0) & (d[:, 2] > -40.0) & (nx >= 0) & ~near     # a long edge of the graph on the level: a jump
        jump = (s[ri, 6] > 0.5) & (up | gap | (self.sc_stuck[ri] > 10))
        jump = jump | ((self.wet[ri] >= 2) & (d[:, 2] > -24.0))    # (Cure's pool, 2026-10-09: the walker stood on its floor)
        out[rl, 0] = np.where(go, fwd + 1, out[rl, 0])
        out[rl, 1] = np.where(go, side + 1, out[rl, 1])
        dive = ((self.wet[ri] >= 2) & (d[:, 2] < -24.0))    # ... and down where it leads down
        out[rl, 2] = np.where(go, np.where(dive, 2, jump), out[rl, 2])
        turn = _clip(rel_deg * 0.5, -20.0, 20.0)           # nobody in view: he looks where he is going
        look = go & ~engaged[rl]
        out[rl, 3] = np.where(look, np.abs(TURN[None, :] - turn[:, None]).argmin(1), out[rl, 3])

    def _lob(self, idx, out, vis):
        """TRICKS, the lobber (B-189): with nobody in view he fires where the other one is about to come out: the far end
        of a teleporter or a jump pad within the next steps of the other one's way to the item he is heading for, else
        the place he last saw him (for 4 s). Plasma where he has a line to the place, a grenade's arc where he has none
        and it is within 900 units. He keeps walking his own way meanwhile."""
        s, R = self.state, self.route
        up = np.array([0, 0, 24.0], np.float32)
        for j in np.nonzero((self.script[idx] == 3) & (self.sc_persona[idx] == LOBBER) & ~vis & (self.hp[idx] > 0))[0]:
            i = int(idx[j])
            o = int(self._others_arr()[i, 0])
            if self.hp[o] <= 0:
                continue
            P, exit_, eta = None, False, 0.0
            g = self.intent_gi[int(self.intent[o])] if self.intent[o] > 0 else -1
            if g >= 0:
                a0 = a = int(R.locate(s[o:o + 1, :3])[0])
                for _ in range(40):
                    b = int(R.walk[g, a])
                    if b < 0 or R.T[g, a0] - R.T[g, b] > LOB_AHEAD:
                        break
                    if not np.isnan(R.via[g, a][0]):         # this step goes through a teleporter or a pad: he comes out at b
                        P, exit_, eta = R.nodes[b] + up, True, float(R.T[g, a0] - R.T[g, b])   # ... in about this many seconds
                        break
                    a = b
            if P is None and self.seen_t[i] < 4.0:
                P = self.known[i] + up
            if P is None:
                continue
            eye = (s[i, :3] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
            to = (P - eye).astype(np.float64)
            D, dist = float(np.hypot(to[0], to[1])), float(_norm(to))
            if dist > 1800.0 or dist < 200.0:
                continue
            if self.has[i, PG] and self.ammo[i, PG] > 0 and self.w.trace(eye, P.astype(np.float32), mask=self.sight)["fraction"] >= 0.97:
                if exit_ and eta > LOB_PG_ETA:               # (too early: the balls would be gone before he comes out)
                    continue
                wpn, pit = PG, -np.degrees(np.arctan2(to[2], D))
            elif D < 900.0 and self.has[i, GL] and self.ammo[i, GL] > 0:
                if exit_ and not (LOB_GL_ETA[0] <= eta <= LOB_GL_ETA[1]):   # (a grenade goes off 2.5 s after it is fired)
                    continue
                v_, g_ = float(P_SPEED[GL]), 800.0
                disc = v_ ** 4 - g_ * (g_ * D * D + 2.0 * to[2] * v_ * v_)
                if disc < 0:
                    continue
                th = np.arctan2(v_ * v_ - np.sqrt(disc), g_ * D)         # the low arc; the game lofts a grenade by 0.2
                wpn, pit = GL, -np.degrees(th - 0.2 * np.cos(th))
            else:
                continue
            ey = (np.degrees(np.arctan2(to[1], to[0])) - self.yaw[i] + 180.0) % 360.0 - 180.0
            ep = pit - self.pitch[i]
            out[j, 3] = int(np.abs(TURN - _clip(ey * 0.5, -20.0, 20.0)).argmin())
            out[j, 4] = int(np.abs(PITCH - _clip(ep * 0.4, -6.0, 6.0)).argmin())
            out[j, 6] = 0 if self.weapon[i] == wpn else wpn + 1
            out[j, 5] = int(self.weapon[i] == wpn and abs(ey) < 5.0 and abs(ep) < 4.0)
            if out[j, 5]:
                self.stats["lob"][0 if wpn == PG else 1] += 1
                self.stats["lob"][2] += int(exit_)

    def _trick_points(self, nav, pads, teles, more_):
        """TRICKS: the places a scripted opponent walks to that are not items, and the ways to them (a second route field):
        the map's spawn points (the holder comes for him after a frag), then for every item two posts to watch its
        approach from (the watcher): points 450 to 1400 units away that see the item and the most of the ground round
        it, the higher the better."""
        R = self.route
        pts = [np.asarray(p, np.float32) for p in self.spawns]
        self.x_spawns = len(pts)
        self.x_watch = {}
        live = np.nonzero(~R.dead)[0]
        rng = np.random.default_rng(7)
        eye = np.array([0, 0, VIEW_H], np.float32)
        up30 = np.array([0, 0, 30.0], np.float32)
        for gi, gp in enumerate(R.goals):
            d = _norm(R.nodes[live] - gp, axis=1)
            cand = live[(d > 450.0) & (d < 1400.0) & (R.T_walk[gi, live] < 1e8)]
            near = live[d < 320.0]
            if not len(cand) or not len(near):
                continue
            cand = rng.choice(cand, min(60, len(cand)), replace=False)
            near = rng.choice(near, min(24, len(near)), replace=False)
            B = np.concatenate([R.nodes[near] + up30, (gp + up30)[None]]).astype(np.float32)
            score = np.zeros(len(cand))
            for a_, c_ in enumerate(cand):
                see = self._los(np.repeat((R.nodes[c_] + eye)[None], len(B), 0).astype(np.float32), B)
                score[a_] = (see[:-1].mean() + 0.003 * float(_clip(R.nodes[c_][2] - gp[2], -100.0, 300.0))) * see[-1]
            posts = []
            for b_ in np.argsort(-score)[:6]:
                if score[b_] > 0.4 and all(_norm(R.nodes[cand[b_]] - pts[q_]) > 250.0 for q_ in posts) and len(posts) < 2:
                    posts.append(len(pts))
                    pts.append(R.nodes[cand[b_]].copy())
            if posts:
                self.x_watch[gi] = posts
        self.xpts = np.array(pts, np.float32)
        self.route_x = RouteField(nav, self.xpts, pads=pads, teles=teles, **more_)
        self.route_x.walk, self.route_x.T_walk = self.route_x.next, self.route_x.T

    def _trick_goals(self, ri, rl, engaged, k):
        """TRICKS: for the runners ri, the place that is not an item each one walks to (an index into xpts), -1 for none
        (he follows the item rule), -2 for a watcher standing at his post.
        The holder, after a frag (hunt_t): once the other one lives again, the spawn point nearest to him, until he sees
        him or the time is up, and not while the mega or the red armor is due. The watcher: a post for the item the other
        one is heading for (his intention), kept WATCH_SECS; arrived, he stands and looks at the item."""
        X, R, s = self.route_x, self.route, self.state
        out = np.full(len(ri), -1, np.int64)
        opp = self._others_arr()[ri, 0]                      # the other one (these opponents are for duels)
        per = self.sc_persona[ri]
        big = np.isin(k, [INTENTS.index(l) for l in ("MH", "RA") if l in INTENTS])
        # the holder
        h = per == HOLDER
        self.hunt_t[ri] = np.where(h, np.maximum(0.0, self.hunt_t[ri] - DT), 0.0)
        self.hunt_t[ri[h & engaged]] = 0.0
        start = h & (self.hunt_t[ri] > 0) & (self.x_goal[ri] < 0) & (self.hp[opp] > 0)
        if start.any():
            sp = _norm(self.xpts[None, :self.x_spawns] - s[opp[start], None, :3], axis=2).argmin(1)
            self.x_goal[ri[start]] = sp
        self.x_goal[ri[h & (self.hunt_t[ri] <= 0)]] = -1
        hunt = h & (self.x_goal[ri] >= 0) & ~big
        out[hunt] = self.x_goal[ri[hunt]]
        # the watcher
        w = per == WATCHER
        if w.any() and self.x_watch:
            self.watch_t[ri] = np.where(w, self.watch_t[ri] - DT, 0.0)
            for j in np.nonzero(w & ((self.watch_t[ri] <= 0) | (self.x_goal[ri] < 0)))[0]:
                g_ = self.intent_gi[int(self.intent[opp[j]])] if self.intent[opp[j]] > 0 else -1
                posts = self.x_watch.get(int(g_)) or (self.x_watch[self.rng.choice(list(self.x_watch))] if self.x_watch else None)
                self.x_goal[ri[j]] = int(self.rng.choice(posts)) if posts else -1
                self.watch_t[ri[j]] = WATCH_SECS
            ww = w & (self.x_goal[ri] >= 0) & self.has[ri, RG]       # (without the rail he is a runner until he has one)
            node = X.locate(s[ri, :3])
            at = ww & (X.T_walk[np.maximum(self.x_goal[ri], 0), node] < 0.25)
            out[ww] = self.x_goal[ri[ww]]
            out[at] = -2
            self.sc_look[ri] = at & ~engaged
            for j in np.nonzero(at & ~engaged)[0]:               # he looks at the item his post watches
                g_ = next((g for g, ps in self.x_watch.items() if int(self.x_goal[ri[j]]) in ps), None)
                if g_ is not None:
                    self.known[ri[j]] = R.goals[g_]
        far = (out >= 0) & (X.T_walk[np.maximum(out, 0), X.locate(s[ri, :3])] >= 1e8)
        out[far] = -1                                        # no way there from where he is: the item rule
        return out

