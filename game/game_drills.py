"""(carry stage 4) the other rounds: rail drills, races, item runs, contests, courses: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameDrillsPart:
    """the other rounds: rail drills, races, item runs, contests, courses"""

    def _run_teach(self):
        """item runs: the keys the scripted runner would press from where he stands, toward the target he was given
        (forward, strafe, jump, turn), as labels for the trainer's teacher loss (--teach, fading). The owner's call of
        2026-10-07: after three hours of item runs he took 0.15 targets a player-minute where a player who knows the
        ways takes about ten; he is shown the walk and the help is then taken away."""
        R = self.route
        if R is None:
            return
        ri = np.nonzero((self.run_k > 0) & (self.script == 0) & (self.hp > 0) & ~self.jrun & ~self.rjrun)[0]   # (a jump is not a walker's: no keys in a jump run; nor in a rocket jump run)
        kk = self.run_k[ri]
        if STACK_TEACH:                                     # ... and in normal games, bare or low, with nobody in view
            pk = np.repeat(self.kind, len(self.hp) // len(self.kind))
            need = (self.has[:, [RL, LG, RG]].sum(1) == 0) | ((self.hp + self.armor) < STACK_LOW_AT)
            # Keys only, no label for the view, and only when no enemy was seen or heard for STACK_TEACH_QUIET seconds: the
            # first version (2026-10-08 00:39) also taught where to look whenever nobody was in view, at full weight, and
            # within an hour he had all but stopped shooting (fire 31% -> 7% of frames, frags a match-minute 4.8 -> 1.1).
            quiet = ~self.visible & (self.seen_t > STACK_TEACH_QUIET)
            if SPAWN_TEACH:                                  # the spawn routine: to the first weapon whoever is in view
                quiet = quiet | (self.has[:, [RL, LG, RG]].sum(1) == 0)
            rj = np.nonzero((pk == NORMAL) & (self.run_k < 0) & (self.script == 0) & (self.hp > 0) & need
                            & quiet & (self.intent_teach > 0))[0]
            if not STACK_KEYS:
                rj = rj[:0]
            self.stats["stack_teach_frames"] += len(rj)
            n_run = len(ri)
            ri, kk = np.concatenate([ri, rj]), np.concatenate([kk, self.intent_teach[rj]])
        if not len(ri):
            return
        s = self.state
        pos = s[ri, :3]
        node = R.locate(pos)
        gi = self._trip_goal(kk, node)
        ok = (gi >= 0) & ~R.pro_step[np.maximum(gi, 0), node]   # (no keys for a step that is the pros': not a walk)
        if self.route_o is not None:                         # (JUMP_OPEN: nor where his own way takes a jump within 400 units)
            O_ = self.route_o
            go_ = self._trip_goal(kk, node, O_)
            ok &= ~((go_ >= 0) & (O_.ji[np.maximum(go_, 0), node] >= 0) & (O_.jd[np.maximum(go_, 0), node] < 400.0))
        g = np.maximum(gi, 0)
        nx = R.walk[g, node]
        tp = np.where((nx >= 0)[:, None], R.nodes[np.maximum(nx, 0)], R.goals[g])
        near = np.hypot(tp[:, 0] - pos[:, 0], tp[:, 1] - pos[:, 1]) < 48.0
        near = near & (np.abs(tp[:, 2] - pos[:, 2]) < 56.0)   # ... and at its height (a landing under the edge is not reached)
        nx2 = np.where(nx >= 0, R.walk[g, np.maximum(nx, 0)], -1)
        tp = np.where((near & (nx2 >= 0))[:, None], R.nodes[np.maximum(nx2, 0)], tp)
        tp = np.where((near & (nx >= 0) & (nx2 < 0))[:, None], R.goals[g], tp)
        tp = self._enter(R, g, node, nx, near, tp, s[ri, 6] > 0.5, pos, s[ri, 5],
                         (self.wet[ri] >= 2))
        is_via = True & ~np.isnan(R.via[g, node][:, 0])
        to_drop = np.zeros(len(ri), bool)
        if True and STACK_TEACH:
            tp, to_drop = self._teach_drop(ri, pos, tp.copy())
            to_drop[:n_run] = False                          # (in an item run he is alone: nothing is dropped)
            self.stats["drop_teach_frames"] += int(to_drop.sum())
        d = tp - pos
        hd = np.hypot(d[:, 0], d[:, 1])
        rel_deg = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - self.yaw[ri] + 180.0) % 360.0 - 180.0
        rel = np.radians(rel_deg)
        fwd = np.where(np.cos(rel) > 0.38, 1, np.where(np.cos(rel) < -0.38, -1, 0))
        side = np.where(np.sin(rel) > 0.38, -1, np.where(np.sin(rel) < -0.38, 1, 0))
        slow = np.hypot(s[ri, 3], s[ri, 4]) < 80.0
        self.run_stuck[ri] = np.where(slow, self.run_stuck[ri] + 1, 0)
        up = (d[:, 2] > 18.0) & (hd < 260.0) & ~to_drop & ~is_via
        gap = (hd > 150.0) & (d[:, 2] > -40.0) & (nx >= 0) & ~near & ~to_drop
        jump = (s[ri, 6] > 0.5) & (up | gap | (self.run_stuck[ri] > 10))
        jump = jump | ((self.wet[ri] >= 2) & (d[:, 2] > -24.0))    # (in water he swims up, as the scripted walker)
        vert = jump.astype(np.int64)
        vert = np.where((self.wet[ri] >= 2) & (d[:, 2] < -24.0), 2, vert)
        if self.pro_air is not None:                         # the jump key as the pros use it there (see PRO_JUMP)
            care = R.move[g, node] | ((nx >= 0) & R.move[g, np.maximum(nx, 0)]) | ((nx2 >= 0) & R.move[g, np.maximum(nx2, 0)])
            hop = self._pro_hop(pos) & (np.hypot(s[ri, 3], s[ri, 4]) > 200.0) & (np.abs(d[:, 2]) < 40.0) & ~care & (R.T[g, node] > 1.0)
            vert = np.where(jump | hop, 1, np.where(care, 0, -1))    # before a jump, a drop, a pad or a teleporter: feet down; else his own
        turn = _clip(rel_deg * 0.5, -20.0, 20.0)
        lab = _stack([fwd + 1, side + 1, vert, np.abs(TURN[None, :] - turn[:, None]).argmin(1)], 1)
        self.teach[ri[ok | to_drop], :4] = lab[ok | to_drop]
        if STACK_TEACH:
            self.teach[ri[n_run:], 3] = -1                   # (in a game the view is his own)
        if TEACH_KEYS_ONLY:
            self.teach[ri, 3] = -1                           # ... and in an item run too: the keys for the view he has

    def _contest_start(self, m):
        """a normal round of match m starts as a race for a big item (see CONTEST_P)"""
        R = self.route
        gis = [g_ for g_, lab_ in enumerate(self.route_goal) if lab_ in ("MH", "RA", "YA", "YA2")]
        if R is None or not gis:
            return
        g_ = int(self.rng.choice(gis))
        it = self.route_item[g_]
        t0 = float(self.rng.uniform(*CONTEST_T))
        t_sp = R.T[g_, R.locate(self.spawns)]                # the way from every spawn point, in seconds
        q = self._seats(m)
        near = np.argsort(np.abs(t_sp - (t0 + 0.5)) + self.rng.uniform(0.0, 0.75, len(t_sp)))    # about as far as it is away in time
        near = [int(k) for k in near if t_sp[k] < 1e8][:max(len(q), 3)]
        if len(near) < len(q):
            return
        for i, k in zip(q, self.rng.permutation(near)[:len(q)]):
            self.state = self.w.state()
            self._spawn_at(int(i), int(k))
        resp = float(self.item_def[it][2])
        self.item_up[m, it], self.item_t[m, it] = False, t0
        self.bel_t[q, g_] = resp - t0                        # everybody knows when it is back, as if he had heard it taken
        if self.route_goal[g_] in ("MH", "RA"):
            self.it_t[q, 0 if self.route_goal[g_] == "MH" else 1] = resp - t0
        self.contest_it[m], self.contest_t[m] = it, t0 + 10.0
        self.stats["contest_rounds"] += 1

    def _collect_to_fight(self, m):
        """the item run of match m becomes a fight (RUN_COLLECT): half of the seats back to a plain spawn"""
        q = self._seats(m)
        plain = self.rng.permutation(q)[:int(len(q) * 0.5)]
        for i in plain:                                     # (still an item run here: the game's spawn, no stack, a spawn point)
            self.state = self.w.state()
            self._spawn(int(i), avoid=None)
        self.state = self.w.state()
        self.cf_t[m] = -1.0
        self.cf_side[q] = 1
        self.cf_side[plain] = 2
        self.kind[m] = NORMAL
        self.run_k[q] = -1
        self.intent_new[q], self.intent_done[q] = True, True
        self.stats["cf_rounds"] += 1

    def _rail_place(self, m):
        """(RAIL_START_P) match m, just made a saved mid moment, is put at long range: a pair of the pros' rail places (the
        ends drawn evenly between the two seats), both with the rail in hand and ready, the pros' horizontal speed,
        looking toward the other within RAIL_START_YAW degrees; nothing of the other is seen yet. A pair whose lines or
        room are not clear here is passed over for another (up to RAIL_TRIES; the last one drawn stands if none is)"""
        rng, RS = self.rng_mom, self.stats["rail_start"]
        q = [int(x) for x in self._seats(m)]
        P = self.rail_pairs
        for _ in range(RAIL_TRIES):
            r_ = P[int(rng.integers(len(P)))]
            ends = [(r_[0:3], r_[6:8]), (r_[3:6], r_[8:10])]
            if rng.random() < 0.5:
                ends = ends[::-1]
            pa, pb = ends[0][0].astype(np.float32), ends[1][0].astype(np.float32)
            room = all(not self.w.trace(p_, p_, MINS, MAXS)["startsolid"] for p_ in (pa, pb))
            lines = bool(self._los(_stack([pa, pb]) + np.array([0, 0, VIEW_H], np.float32),
                                   _stack([pb, pa]) + np.array([0, 0, 8.0], np.float32)).all())
            if room and lines:
                break
            RS[17] += 1
        for j_, i in enumerate(q):
            p_, v_ = ends[j_][0], ends[j_][1]
            o_ = ends[1 - j_][0]
            face = math.degrees(math.atan2(float(o_[1] - p_[1]), float(o_[0] - p_[0]))) + float(rng.uniform(-RAIL_START_YAW, RAIL_START_YAW))
            self.w.reset(i, (float(p_[0]), float(p_[1]), float(p_[2])), (float(v_[0]), float(v_[1]), 0.0), face)
            self.yaw[i], self.pitch[i] = face, 0.0
            self.mv[i], self.cmd[i] = 0.0, 0.0
            self.hb[i] = 0.0
            self.jump_held[i] = False
            self.walk_last[i] = False
            self._air_land_f[i] = -1
            self.turn_dir[i], self.rev_wait[i] = 0.0, 0.0
            self.has[i, RG] = True
            self.ammo[i, RG] = max(float(self.ammo[i, RG]), RAIL_START_AMMO)
            self.weapon[i] = RG
            self.cool[i], self.fire_cd[i] = 0.0, 0.0
            self.fire_q[i] = False
            self.zoom[i], self.duck[i] = False, False
            self.ra[i] = False                               # (the moment's rockets in the air were fired from elsewhere)
            self.vis_run[i], self.acquired[i], self.visible[i] = 0, False, False
        qa = np.array(q)
        for h_ in self.opp_hist:                             # (what was on its way to his eyes was of the places before)
            h_[1][qa] = False
        for q_ in getattr(self, "v02_q", ()):
            q_[0][qa] = False
            q_[1][qa] = False
        self.state = self.w.state()
        self.rail_m[m] = True
        self.rail_t0[m] = int(self.g_tick[m])
        self.rail_shot[qa] = False
        RS[0] += 1
        RS[14] += float(self._counted(qa).sum())
        RS[18] += float(_norm(ends[0][0] - ends[1][0]))

    def _item_run_start(self, m):
        """start an item run for match m in a share of the rounds (see RUN_LEN); returns its seats, or None"""
        pj = self.jump_run_p if self.jump_tries else 0.0     # (jump runs: a share of the playing time beside the item runs')
        pr = self.rj_run_p if self.rj_live else 0.0          # (RJ_RUN_P: rocket jump runs, the same)
        if RJ_FROM_JUMP and pr > 0:                          # (RJ_FROM_JUMP) out of the jump runs' share, not on top of it
            pj = max(0.0, pj - pr) if self.jump_tries else 0.0
        if self.item_run_p + pj + pr <= 0 or self.route is None:
            return None
        other = 1.0 / max(1e-9, float((np.asarray(self.kind_p[:3], np.float64) / np.array([self.round_len, 15.0, 15.0])).sum()))
        if GAME_ON and self._game_ok():                  # (whole games and late rounds are longer than a round)
            r0_, rg_, rl_, _ = self._game_rates()
            rm_ = float(self.kind_p[0]) * MID_START_P / MID_MEAN if MOMENTS else 0.0          # (the rounds begun from saved moments)
            rs_ = float(self.kind_p[0]) * SPAWN_START_P / SPAWN_START_LEN if MOMENTS else 0.0
            if MOMENTS and self.rail_pairs is not None:  # (RAIL_START_P: rail range starts)
                rs_ += float(self.kind_p[0]) * RAIL_START_P / RAIL_MEAN
            if PRO_START_P > 0 and self._pro_ok():       # (PRO_START_P: pro starts)
                rs_ += float(self.kind_p[0]) * (PRO_START_P + FIGHT_START_P) / self._pro_mean_now()
            other = 1.0 / max(1e-9, r0_ + rg_ + rl_ + rm_ + rs_ + float(self.kind_p[1]) / 15.0 + float(self.kind_p[2]) / 15.0)
        p = self.item_run_p + pj + pr
        if self.rng.random() >= (p / RUN_LEN) / (p / RUN_LEN + (1.0 - p) / other):
            return None
        jump = pj > 0 and self.rng.random() < pj / p
        rj = (not jump) and pr > 0 and self.rng.random() < pr / (p - pj)
        q = self._seats(m)
        self.kind[m], self.mode[m] = MOVE, -1
        self.move_len = RUN_LEN
        self.script[q], self.goal[q], self.frags_r[q], self.snd_t[q] = 0, -1, 0, 99.0
        self.item_up[m], self.item_t[m] = True, 0.0
        self.run_k[q] = 0
        self.cf_side[q] = 0
        self.cf_t[m] = RUN_COLLECT if (not jump and not rj and self.rng.random() < self.collect_fight_p) else -1.0
        self.jrun[q] = jump
        self.rjrun[q] = rj
        for i in q:
            self.load_sets[int(i)] = ()                     # the game's spawn: machine gun and gauntlet
            self.state = self.w.state()
            if jump:
                self._jump_place(int(i))
            elif rj:
                self._rj_place(int(i))
            else:
                self._spawn(int(i), avoid=None)
        self.state = self.w.state()
        for i in (() if (jump or rj) else q):
            self._run_pick(int(i))
        return q

    def _run_pick(self, i):
        """item run: the next target of player i, one of the big items lying there that he can walk to"""
        R = self.route
        node = int(R.locate(self.w.state()[i:i + 1, :3])[0])
        m = i // (self._others_arr().shape[1] + 1)
        gk = {k: int(self._trip_goal(np.array([k]), np.array([node]))[0]) for k in range(1, HOLD_INTENT)}     # (an item: not a holding place)
        Tr = R.T    # (RULE_WALK: a target he can walk to, not one behind a pros' step)
        if self.route_o is not None:
            Tr = self.route_o.T                              # (JUMP_OPEN: ... or reach by a jump that is open)
        ks = [k for k, gi in gk.items() if gi >= 0 and k != self.run_k[i] and Tr[gi, node] < 1e8]
        ok = [k for k in ks if self.item_up[m, self.route_item[gk[k]]] and Tr[gk[k], node] > 1.0]
        ok = ok or ks
        self.run_k[i] = int(self.rng.choice(ok)) if ok else 0
        self.intent_new[i], self.intent_done[i] = True, True     # the new target is read at once

