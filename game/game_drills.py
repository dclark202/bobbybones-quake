"""(carry stage 4) the other rounds: rail drills, races, item runs, contests, courses: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameDrillsPart:
    """the other rounds: rail drills, races, item runs, contests, courses"""

    def _course_start(self, i, c):
        """put player i at the start of course c and begin an attempt"""
        C = self.courses[c]
        self.w.reset(i, (C["start"][0], C["start"][1], C["start"][2] + 2.0), (0, 0, 0), C["yaw"])
        self._fresh(i, C["yaw"])
        self.course[i], self.prog[i], self.seg[i], self.c_t[i], self.c_top[i], self.c_h[i] = c, 0.0, 0, 0.0, 0.0, 0.0
        self.c_cp_idx[i] = 0
        if C["weapon"] == "rl":
            self.has[i, RL], self.ammo[i, RL], self.weapon[i] = True, 25, RL
        if C["mortal"]:
            self.hp[i] = 1.0                                # any fall damage at all ends the attempt
        if self.gun[i]:
            self._gun_arm(i)
            self._gun_place(i // self.G)
        self.stats["course"][c, 0] += 1

    def _course_close(self, i, finished):
        """an attempt ends (finished, or the round is over): add it to the course statistics"""
        c = int(self.course[i])
        if c < 0:
            return
        row = self.stats["course"][c]
        row[1] += int(finished)
        row[2] += float(self.c_t[i]) if finished else 0.0
        row[3] += self.courses[c]["length"] if finished else float(self.prog[i])
        row[4] += float(self.c_top[i])
        row[8] += float(self.c_h[i])

    def _course_back(self, i):
        """after a fall or a death: back to the last checkpoint already passed"""
        C = self.courses[int(self.course[i])]
        ok = np.nonzero(C["cprog"] <= self.prog[i] + 32)[0]
        k = int(ok[C["cprog"][ok].argmax()]) if len(ok) else 0
        self.w.reset(i, (C["cps"][k, 0], C["cps"][k, 1], C["cps"][k, 2] + 2.0), (0, 0, 0), float(C["cyaw"][k]))
        self.yaw[i], self.pitch[i], self.mv[i] = float(C["cyaw"][k]), 0.0, 0.0
        self.hb[i] = 0.0
        self.h6[i] = 0.0
        self.h7[i] = 0.0
        self.jump_held[i] = False
        self.walk_last[i] = False
        self._air_land_f[i] = -1
        self.hp[i], self.armor[i] = (1.0 if C["mortal"] else SPAWN_HP), 0.0
        if self.gun[i]:
            self._gun_arm(i)
        self.stats["course"][int(self.course[i]), 7] += 1

    def _gun_arm(self, i):
        w_ = int(self.gun_w[i // self.G])
        self.has[i, w_], self.ammo[i, w_], self.weapon[i] = True, AMMO_MAX[w_], w_

    def _gun_place(self, m):
        """put the target of a run-and-gun round beside the path, 500 to 900 units ahead of the runner"""
        a_, b_ = self.G * m, self.G * m + 1
        C = self.courses[int(self.course[a_])]
        tp = min(float(self.prog[a_]) + float(self.rng.uniform(500, 900)), C["length"] - 150.0)
        x = float(np.interp(tp, C["cum"], C["path"][:, 0]))
        y = float(np.interp(tp, C["cum"], C["path"][:, 1]))
        k = int(_clip(np.searchsorted(C["cum"], tp) - 1, 0, len(C["seg_len"]) - 1))
        d = (C["path"][k + 1] - C["path"][k]) / C["seg_len"][k]
        off = float(self.rng.uniform(-120, 120))
        x, y = x - d[1] * off, y + d[0] * off
        z = float(self.state[a_, 2])
        for up_ in (40.0, 120.0, 220.0, 340.0):             # the floor there: start inside the room, not in a ramp or the ceiling
            top = float(self.state[a_, 2]) + up_
            t = self.w.trace(np.array([x, y, top], np.float32), np.array([x, y, top - 2000.0], np.float32))
            if t["fraction"] > 0.001:
                z = float(t["endpos"][2]) + 26.0
                break
        self.gun_tp[m] = tp
        self.lab_home[m] = (x, y, z)
        self.lab_zone[m] = (x - 220, y - 220, x + 220, y + 220)
        self.lab_jump[m] = self.rng.random() < 0.5
        ty = float(self.rng.uniform(-180, 180))
        self.w.reset(b_, (x, y, z + 2.0), (0, 0, 0), ty)
        self._fresh(b_, ty)

    def _course_step(self, reward):
        """movement courses: progress along the path, falls, the finish. Returns True if anybody was moved."""
        moved = False
        s = self.state
        for c in np.unique(self.course[self.course >= 0]):
            C = self.courses[int(c)]
            idx = np.nonzero(self.course == c)[0]
            pos = s[idx, :3]
            a_, b_ = C["path"][:-1], C["path"][1:]
            ab = b_ - a_
            t_ = _clip(((pos[:, None, :2] - a_[None]) * ab[None]).sum(2) / (C["seg_len"] ** 2)[None], 0, 1)
            d = _norm(pos[:, None, :2] - (a_[None] + ab[None] * t_[:, :, None]), axis=2)
            ks = np.arange(len(a_))[None, :]
            d = np.where(np.abs(ks - self.seg[idx][:, None]) <= 1, d, 1e9)      # only near the current segment
            k = d.argmin(1)
            ar_ = np.arange(len(idx))
            prog = C["cum"][k] + t_[ar_, k] * C["seg_len"][k]
            self.seg[idx] = k
            new = np.maximum(self.prog[idx], prog)
            reward[idx] += MOVE_SCALE * (_clip((new - self.prog[idx]) / 320.0, -0.5, 0.5) - DT)
            self.prog[idx] = new
            sp = np.hypot(s[idx, 3], s[idx, 4])
            self.c_t[idx] += DT
            self.c_top[idx] = np.maximum(self.c_top[idx], sp)
            self.c_h[idx] = np.maximum(self.c_h[idx], pos[:, 2] - C["start"][2])
            self.stats["course"][c, 5] += float(sp.sum())
            self.stats["course"][c, 6] += len(idx)
            if C["weapon"] == "rl":
                self.ammo[idx, RL] = 25
            for i in idx[self.gun[idx]]:
                m_ = int(i) // self.G
                self.ammo[i, self.gun_w[m_]] = AMMO_MAX[self.gun_w[m_]]
                self.stats["gun"][1] += 1
                self.stats["gun"][2] += float(np.hypot(s[i, 3], s[i, 4]))
                if self.prog[i] > self.gun_tp[m_] - 150.0 and self.gun_tp[m_] < C["length"] - 160.0:
                    self._gun_place(m_)
                    moved = True
            end = C["path"][-1]
            at_end = (np.hypot(pos[:, 0] - end[0], pos[:, 1] - end[1]) < C["end_r"]) & \
                ((pos[:, 2] >= C["end_z"]) if C["end_z"] is not None else True)
            fell = (pos[:, 2] < C["fall_z"]) & ~at_end
            for i in idx[fell]:
                reward[i] -= 0.1
                self._course_back(int(i))
                moved = True
            for i in idx[at_end]:
                reward[i] += 2 * MOVE_ARRIVE
                self._course_close(int(i), True)
                self._course_start(int(i), int(c))
                moved = True
        return moved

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
            self.h6[i] = 0.0
            self.h7[i] = 0.0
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

    # ---------------------------------------------------------------- the rail drill (RDRILL, 2.2e)
    def _rdr_init(self, bsp, seed):
        """(RDRILL) this map's lines by band (sim/rdrill_spots.json: {map: {distance: [[Sx,Sy,Sz, Tx,Ty,Tz, ux,uy, lane-, lane+], ...]}}),
        the drill's state a match and a seat, its own random stream (the simulator's other draws untouched), the books"""
        M, n = self.M, self.n
        mp_ = os.path.splitext(os.path.basename(bsp))[0].lower()
        with open(RDR_SPOTS, encoding="utf-8") as fh_:
            sp_ = json.load(fh_).get(mp_, {})
        self.rdr_lines = {int(d_): np.asarray(L_, np.float64) for d_, L_ in sp_.items() if L_ and RDR_LO - 1 <= int(d_) <= RDR_HI + 1}
        self.rdr_bands = np.array(sorted(self.rdr_lines), np.float64)
        self.rdr_rng = np.random.default_rng(int(seed) * 7919 + 8803)
        self.rdr_m = np.zeros(M, bool)                       # match m is in a drill
        self.rdr_m0 = np.zeros(M, bool)                      # ... on the frame a step plays (set at the step's start)
        self.rdr_first = np.ones(M, bool)                    # ... its first round since the simulator was made is still to be drawn
        self.rdr_k = np.zeros(M, np.int64)                   # ... its placements made (1 .. RDR_PLACES)
        self.rdr_pat = np.zeros(M, np.int64)                 # ... the target's pattern this stretch (0 strafe 0.3-1.2 s, 1 dodger 0.15-0.5 s)
        self.rdr_dir = np.ones(M, np.float64)                # ... the target's way along its lane (+1, -1)
        self.rdr_tmr = np.zeros(M, np.float64)               # ... seconds to its next reversal
        self.rdr_jump = np.zeros(M, bool)                    # ... it holds the jump key this stretch
        self.rdr_home = np.zeros((M, 3), np.float64)         # ... the line's target end, the lane's direction, the line's own direction
        self.rdr_u = np.zeros((M, 2), np.float64)            #     (from the target's home toward his spot), the lane each way, the band
        self.rdr_v = np.zeros((M, 2), np.float64)
        self.rdr_lane = np.zeros((M, 2), np.float64)
        self.rdr_d = np.zeros(M, np.float64)
        self.rdr_on = np.zeros(n, bool)                      # seat i is his in a drill this frame (what the trainer is told)
        self.rdr_prev = np.zeros(n, bool)                    # his crosshair on the target's body at the end of the frame before
        self.stats["rdrill"] = np.zeros(len(RDR_COLS))
        self.stats["rdr_band"] = np.zeros(len(RDR_BANDS))
        self.stats["rdr_shot"] = np.zeros((len(RDR_SB), 3))
        self.stats["rdr_pt"] = np.zeros((2, len(PAY_TERMS)))

    def _rdr_other_len(self):
        """(RDRILL) the mean length of the rounds the draw makes when it is not a drill (as _item_run_start works it out)"""
        r0_, rg_, rl_, _ = self._game_rates()
        rm_ = float(self.kind_p[0]) * MID_START_P / MID_MEAN if MOMENTS else 0.0
        rs_ = float(self.kind_p[0]) * SPAWN_START_P / SPAWN_START_LEN if MOMENTS else 0.0
        if MOMENTS and self.rail_pairs is not None:
            rs_ += float(self.kind_p[0]) * RAIL_START_P / RAIL_MEAN
        if PRO_START_P > 0 and self._pro_ok():
            rs_ += float(self.kind_p[0]) * (PRO_START_P + FIGHT_START_P) / self._pro_mean_now()
        return 1.0 / max(1e-9, r0_ + rg_ + rl_ + rm_ + rs_ + float(self.kind_p[1]) / 15.0 + float(self.kind_p[2]) / 15.0)

    def _rdr_draw(self, m):
        """(RDRILL) is match m's new round a drill? By its share of the playing time: a drill of RDR_LEN seconds against the other
        rounds' mean length. A match's first round after the simulator is made (every match's at a process's first frame): a drill
        with the chance RDRILL_P itself, begun at a drawn point of its stretch (as STAGGER_START's games), so that the share holds from
        the first frame and the drills do not all end together. Its own stream; none drawn at RDRILL_P 0 or on a map without lines.
        -> 0 no drill, 1 a drill from its start, 2 a drill begun at a drawn point"""
        first_ = bool(self.rdr_first[m])
        self.rdr_first[m] = False
        return 0
        if first_:
            return 2 if self.rdr_rng.random() < RDRILL_P else 0
        lo_ = self._rdr_other_len()
        p_ = RDRILL_P * lo_ / (RDRILL_P * lo_ + (1.0 - RDRILL_P) * RDR_LEN)
        return 1 if self.rdr_rng.random() < p_ else 0

    def _rdr_start(self, m, stagger=False):
        """(RDRILL) match m begins a drill: kind RDR, not a game; him the even seat, the target the odd seat (script 5); the first
        placement (stagger: the stretch begun at a drawn point, the placement of that point's 10 s); the stretch's pattern"""
        q = self._seats(m)
        a_, b_ = int(q[0]), int(q[1])
        self.kind[m], self.mode[m] = RDR, -1
        self.script[a_], self.script[b_] = 0, 5
        self.goal[a_] = self.goal[b_] = -1
        self.load_sets[a_] = self.load_sets[b_] = None
        self.frags_r[a_] = self.frags_r[b_] = 0
        self.snd_t[a_] = self.snd_t[b_] = 99.0
        self._spawn(a_, avoid=None)
        self._spawn(b_, avoid=self.w.state()[a_, :3])
        self.item_up[m] = True
        self.item_t[m] = 0.0
        self.contest_t[m] = -1.0
        self.rdr_m[m] = True
        self.rdr_k[m] = 0
        if stagger:                                          # (the first round of a match: a drawn point of the stretch, in whole frames)
            f_ = int(self.rdr_rng.integers(0, int(round(RDR_LEN / DT))))
            self.round_t[m] = np.float32(f_ * DT)
            self.rdr_k[m] = int(f_ * DT // RDR_PLACE)
        self.rdr_pat[m] = int(self.rdr_rng.random() < 0.5)
        self.stats["rdrill"][0] += 1
        self._rdr_place(m, death=False)

    def _rdr_place(self, m, death):
        """(RDRILL) a placement: a distance drawn evenly RDR_LO .. RDR_HI, the map's band nearest to it, one of its lines; he at the
        line's near end looking 0 .. RDR_YAW degrees off the target, the target at its home facing him; 100 and 100; nothing seen"""
        rng, R = self.rdr_rng, self.stats["rdrill"]
        q = self._seats(m)
        h, g = int(q[0]), int(q[1])
        d_ = float(rng.uniform(RDR_LO, RDR_HI))
        b_ = int(self.rdr_bands[int(np.abs(self.rdr_bands - d_).argmin())])
        L_ = self.rdr_lines[b_]
        L = L_[int(rng.integers(len(L_)))]
        S, T = L[0:3], L[3:6]
        self.rdr_home[m], self.rdr_u[m], self.rdr_lane[m] = T, L[6:8], L[8:10]
        self.rdr_v[m] = (S - T)[:2] / max(1e-3, float(np.hypot(*(S - T)[:2])))
        self.rdr_d[m] = float(np.linalg.norm(S - T))
        by_ = math.degrees(math.atan2(float(T[1] - S[1]), float(T[0] - S[0])))
        yh_ = by_ + float(rng.uniform(0.0, RDR_YAW)) * (1.0 if rng.random() < 0.5 else -1.0)
        for i, p_, yw_ in ((h, S, yh_), (g, T, by_ + 180.0)):
            self.w.reset(i, (float(p_[0]), float(p_[1]), float(p_[2]) + 1.0), (0.0, 0.0, 0.0), float(yw_))
            self._fresh(i, float(yw_))
            self.hp[i], self.armor[i] = 100.0, 100.0
            self.cool[i], self.fire_cd[i] = 0.0, 0.0
            self.fire_q[i] = False
            self.zoom[i], self.duck[i] = False, False
            self.ra[i] = False
            self.vis_run[i], self.acquired[i], self.visible[i] = 0, False, False
            self.rsp_wait[i] = 0
        qa = np.array([h, g])
        for h_ in self.opp_hist:                             # (what was on its way to his eyes was of the places before)
            h_[1][qa] = False
        for q_ in getattr(self, "v02_q", ()):
            q_[0][qa] = False
            q_[1][qa] = False
        self.rdr_dir[m] = 1.0 if rng.random() < 0.5 else -1.0
        self.rdr_tmr[m] = float(rng.uniform(*RDR_PATS[int(self.rdr_pat[m])]))
        self.rdr_jump[m] = bool(rng.random() < RDR_JUMP)
        self.rdr_k[m] += 1
        self.rdr_prev[qa] = False
        self._rdr_loadout(np.array([m]))
        self.state = self.w.state()
        self._replaced = True
        R[2] += 1
        R[3] += float(death)
        R[6] += self.rdr_d[m]
        self.stats["rdr_band"][RDR_BANDS.index(b_)] += 1

    def _rdr_loadout(self, ms):
        """(RDRILL) matches ms: him the railgun only, in hand, its ammunition full; the target the machine gun and gauntlet (never
        fired), 100 health and 100 armor"""
        q_ = np.concatenate([self._seats(int(m)) for m in ms])
        h_, g_ = q_[0::2], q_[1::2]
        other_ = self.has[h_].copy()
        other_[:, RG] = False
        if other_.any():
            self.stats["rdrill"][13] += float(other_.sum())
        self.has[h_] = False
        self.has[h_, RG] = True
        self.weapon[h_] = RG
        self.ammo[h_, RG] = AMMO_MAX[RG]
        self.has[g_] = False
        self.has[g_, MG] = True
        self.has[g_, G] = True
        self.weapon[g_] = MG
        self.hp[g_], self.armor[g_] = 100.0, 100.0

    def _rdr_keys(self, idx, out):
        """(RDRILL) the target's keys (script 5; the aim room's strafe and dodger): along its lane at full speed, reversing at its
        clock or the lane's end, jumping in a share of the stretches, facing him, pulled back onto its lane if off it"""
        s = self.state
        g_ = idx[self.script[idx] == 5]
        if not len(g_):
            return
        R = self.stats["rdrill"]
        m_ = g_ // (self._others_arr().shape[1] + 1)
        h_ = self._others_arr()[g_, 0]
        rng = self.rdr_rng
        self.rdr_tmr[m_] -= DT
        for j_, m in enumerate(m_):
            if self.rdr_tmr[m] <= 0:                         # (a new stretch: the pattern's draw)
                self.rdr_dir[m] = -self.rdr_dir[m]
                self.rdr_tmr[m] = float(rng.uniform(*RDR_PATS[int(self.rdr_pat[m])]))
                self.rdr_jump[m] = bool(rng.random() < RDR_JUMP)
                R[10] += 1
        P, Q = s[g_, :3].astype(np.float64), s[h_, :3].astype(np.float64)
        off = P[:, :2] - self.rdr_home[m_, :2]
        x = (off * self.rdr_u[m_]).sum(1)
        for j_, m in enumerate(m_):                          # (the lane's end: back the other way)
            if (x[j_] > self.rdr_lane[m, 1] and self.rdr_dir[m] > 0) or (x[j_] < -self.rdr_lane[m, 0] and self.rdr_dir[m] < 0):
                self.rdr_dir[m] = -self.rdr_dir[m]
                self.rdr_tmr[m] = float(rng.uniform(*RDR_PATS[int(self.rdr_pat[m])]))
                R[10] += 1
        yw = np.degrees(np.arctan2(Q[:, 1] - P[:, 1], Q[:, 0] - P[:, 0]))
        self.yaw[g_] = yw                                    # (facing him: the turn key at nothing, the view's inertia cleared)
        self.mv[g_] = 0.0
        self.h6[g_] = 0.0
        self.h7[g_] = 0.0
        yr = np.radians(yw)
        fwdv = np.stack([np.cos(yr), np.sin(yr)], 1)
        left = np.stack([-np.sin(yr), np.cos(yr)], 1)
        want = self.rdr_dir[m_][:, None] * self.rdr_u[m_]
        along = (off * self.rdr_v[m_]).sum(1)
        want = want - np.clip(along / 96.0, -1.0, 1.0)[:, None] * self.rdr_v[m_] * (np.abs(along) > 32.0)[:, None]
        f_, l_ = (want * fwdv).sum(1), (want * left).sum(1)
        nrm = np.maximum(np.hypot(f_, l_), 1e-6)
        f_, l_ = f_ / nrm, l_ / nrm
        k_ = np.searchsorted(idx, g_)
        out[k_] = 0
        out[k_, 0] = np.where(f_ > 0.38, 2, np.where(f_ < -0.38, 0, 1))
        out[k_, 1] = np.where(l_ > 0.38, 0, np.where(l_ < -0.38, 2, 1))
        out[k_, 2] = self.rdr_jump[m_].astype(np.int64)
        out[k_, 3], out[k_, 4] = int(np.abs(TURN).argmin()), int(np.abs(PITCH).argmin())

    def _rdr_step(self, s, st, do_fire, do_w, died):
        """(RDRILL) a frame's end in the drills, before the senses: a death of his or the placement's time is a new placement; the
        loadouts; his frames, shots and hits counted; his seat flagged for the trainer"""
        n = self.n
        self.rdr_on = np.zeros(n, bool)
        R, SB = self.stats["rdrill"], self.stats["rdr_shot"]
        m0 = np.nonzero(self.rdr_m0)[0]                      # (this frame's drills: his frames, shots and hits are theirs)
        if len(m0):
            h0_ = np.array([int(self._seats(int(m))[0]) for m in m0])
            R[4] += float(len(m0))
            R[5] += float(len(m0))
            R[11] += float((self.weapon[h0_] == RG).sum())
            df_ = np.asarray(do_fire, bool)[:n]
            dw_ = np.asarray(do_w)[:n]
            hit_ = {int(i_) for i_, v_ in st.get("rail", ()) if self.rdr_m0[self._match_of(i_)]}
            for i in h0_:                                    # (his rail shots by the true distance at the shot; hits; off the body the frame before)
                i = int(i)
                if df_[i] and int(dw_[i]) == RG:
                    d_ = float(np.linalg.norm(s[i, :3] - s[int(self._others_arr()[i, 0]), :3]))
                    b_ = int(np.searchsorted(RDR_SB, d_, side="right") - 1)
                    SB[b_, 0] += 1
                    SB[b_, 1] += float(i in hit_)
                    SB[b_, 2] += float(not self.rdr_prev[i])
                    R[8] += 1
                    R[9] += float(i in hit_)
        ms = np.nonzero(self.rdr_m)[0]                       # (the drills going on after this step: the next frame's)
        if not len(ms):
            return
        q_ = np.concatenate([self._seats(int(m)) for m in ms])
        h_, g_ = q_[0::2], q_[1::2]
        for m in ms:                                         # (a death of his, or the placement's time: a new placement; a drill begun
            m = int(m)                                       # in this step was placed at its start)
            if not self.rdr_m0[m]:
                continue
            h, g = (int(x_) for x_ in self._seats(m))
            dead_ = self.hp[h] <= 0 or self.rsp_wait[h] > 0 or died[h] or self.hp[g] <= 0 or self.rsp_wait[g] > 0 or died[g]
            if dead_:
                R[7] += float(self.hp[h] <= 0 or self.rsp_wait[h] > 0 or died[h])
                self._rdr_place(m, death=True)
            elif self.rdr_k[m] < RDR_PLACES and self.round_t[m] >= self.rdr_k[m] * RDR_PLACE - 0.5 * DT:
                self._rdr_place(m, death=False)
        self._rdr_loadout(ms)
        s2_ = self.w.state()
        eye_ = s2_[h_, :3] + np.array([0, 0, VIEW_H], np.float32)
        yr, pr = np.radians(self.yaw[h_]), np.radians(self.pitch[h_])
        fd_ = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
        self.rdr_prev[h_] = self._seg_box(eye_, eye_ + fd_ * 4000.0, s2_[g_, :3], np.where(self.duck[g_], TOP_DUCK, TOP))
        self.rdr_on[h_] = self.script[h_] == 0

    def _rdr_pay(self, reward):
        """(RDRILL) his drill frames: the pay is ONLY the hands' damage pay of a landed rail and the far-rail pay (the terms dmg_dealt
        and rail, as booked), every other term exactly 0; the target's pay 0. Before _pt_end: the split says so"""
        q_ = np.nonzero(np.repeat(self.rdr_m0, self.n // self.M)[:self.n])[0]    # (the matches in a drill on this frame)
        if not len(q_):
            return
        h_, g_ = q_[0::2], q_[1::2]
        keep_ = np.zeros(len(PAY_TERMS), bool)
        keep_[[PT_IX["dmg_dealt"], PT_IX["rail"]]] = True
        self.pt[np.ix_(h_, ~keep_)] = 0.0
        self.pt[g_] = 0.0
        reward[h_] = self.pt[h_][:, keep_].sum(1).astype(reward.dtype)
        reward[g_] = 0.0
        self.r_long[q_] = 0.0
        if getattr(self, "win_pay", None) is not None and len(self.win_pay) >= self.n:
            self.win_pay[q_] = 0.0
        if WIN_SHADOW and getattr(self, "win_shadow", None) is not None:
            self.win_shadow[q_] = 0.0
            self.ws_flat[q_] = 0.0
        P_ = self.stats["rdr_pt"]
        P_[0] += self.pt[h_].sum(0)
        P_[1] += np.abs(self.pt[h_]).sum(0)

    def _rdr_end(self, m):
        """(RDRILL) match m's drill is over (its round's end): the match is free for the next draw"""
        self.rdr_m[m] = False
        self.rdr_k[m] = 0
        self.script[self._seats(m)] = 0
        self.stats["rdrill"][1] += 1

    def _rc_ghost(self, l, rng):
        """(RACE) leg l's ghost: a save drawn evenly among those with a time on it, then one of its runs (a run that did not finish:
        nothing to beat but the limit); the walker's time when the table has none"""
        L_ = self.rc_legs[l]
        if self.rc_gh is not None:
            sv_ = [s_ for s_ in self.rc_gh if l < len(s_) and s_[l]]
            if sv_:
                s_ = sv_[int(rng.integers(len(sv_)))]
                x_ = s_[l][int(rng.integers(len(s_[l])))]
                return float(x_) if x_ is not None else np.inf
        return float(L_["W"]) if L_["W"] is not None else np.inf

    def _rc_start(self, m, stagger=False):
        """(RACE) match m begins a race stretch: kind RCE, not a game; every seat on a leg of its own"""
        q = self._seats(m)
        self.kind[m], self.mode[m] = RCE, -1
        self.script[q] = 0
        self.goal[q] = -1
        for i in q:
            self.load_sets[int(i)] = None
        self.frags_r[q] = 0
        self.snd_t[q] = 99.0
        self.item_up[m] = True
        self.item_t[m] = 0.0
        self.contest_t[m] = -1.0
        self.rc_m[m] = True
        if stagger:                                          # (the first round of a match: a drawn point of the stretch, in whole frames)
            self.round_t[m] = np.float32(int(self.rce_rng.integers(0, int(round(RACE_LEN / DT)))) * DT)
        self.stats["race"][0] += 1
        for i in q:
            self._rc_leg(int(i))

    def _rc_leg(self, i):
        """(RACE) seat i begins its next leg (RACE_FIX: the measurement's next run, or none left: he stands, out of the races)"""
        l, rep = int(self.rce_rng.integers(len(self.rc_legs))), 0
        rng = self.rce_rng
        L_ = (self.rc_legs + self.rc_ro)[l]
        sp_, an_ = float(rng.uniform(0.0, RACE_SPEED)), float(rng.uniform(-math.pi, math.pi))
        yw_, pt_ = float(rng.uniform(-180.0, 180.0)), float(rng.uniform(0.0, RACE_PITCH))
        p_ = L_["s"]
        self.w.reset(i, (float(p_[0]), float(p_[1]), float(p_[2]) + 9.0), (sp_ * math.cos(an_), sp_ * math.sin(an_), 0.0), yw_)
        self._fresh(i, yw_)
        self.pitch[i] = pt_
        self.hp[i], self.armor[i] = float(rng.uniform(*RACE_HP)), float(rng.uniform(*RACE_AR))
        self.cool[i], self.fire_cd[i] = 0.0, 0.0
        self.fire_q[i] = False
        self.zoom[i], self.duck[i] = False, False
        self.ra[i] = False
        self.vis_run[i], self.acquired[i], self.visible[i] = 0, False, False
        self.rsp_wait[i] = 0
        self.has[i] = False
        self.ammo[i] = 0.0
        self.has[i, MG] = self.has[i, G] = True
        self.ammo[i, MG] = LOADOUTS["all"][1][MG]
        guns_ = [MG]
        if L_["kind"] == 2 or rng.random() < RACE_ARMED:
            self.has[i, RL], self.has[i, PG] = True, True
            self.ammo[i, RL], self.ammo[i, PG] = RACE_AMMO["rl"], RACE_AMMO["pg"]
            guns_ += [RL, PG]
        self.weapon[i] = int(guns_[int(rng.integers(len(guns_)))])
        for h_ in self.opp_hist:                             # (what was on its way to his eyes was of the places before)
            h_[1][i] = False
        for q_ in getattr(self, "v02_q", ()):
            q_[0][i] = False
            q_[1][i] = False
        self.rc_leg[i], self.rc_rep[i] = l, rep
        self.rc_row[i] = L_["row"]
        self.rc_int[i] = INTENTS.index(L_["item"]) if L_["kind"] == 0 else HOLD_INTENT
        self.intent[i], self.intent_t[i] = self.rc_int[i], 0.0
        self.intent_done[i] = False
        self.intent_new[i] = True
        self.rc_new[i] = True
        self.way[i] = 0
        self.state = self.w.state()
        self._replaced = True
        T0_ = float(self._rc_T(np.array([i]))[0])
        self.rc_t0[i] = T0_
        self.rc_k[i] = RACE_PAY / max(T0_, 1.0)
        self.rc_phi[i] = 0.0
        self.rc_t[i] = 0.0
        self.rc_lim[i] = L_["lim"]
        self.rc_ghost[i] = self._rc_ghost(l, rng) if l < len(self.rc_legs) else np.inf
        self.rc_st0[i] = float(self.hp[i] + self.armor[i])
        self.rc_sw[i] = 0.0
        self.rc_fired[i] = 0.0
        self.rc_dmg[i] = 0.0
        R = self.stats["race"]
        R[2] += 1
        R[20] += min(self.rc_ghost[i], L_["lim"])
        self.stats["rc_kind"][L_["kind"], 0] += 1

    def _rc_T(self, ii):
        """(RACE) the remaining time [len(ii)] of seats ii to their leg's destination: the walker's table at the walking map's point of
        the floor under him (in the air: straight down, at most 2048 units), plus the step to that point at 320; a point the walker has
        no way from: 2 x his time from the leg's start + 5 s; a leg the walker has no way to at all: the straight line / 320"""
        ii = np.asarray(ii, np.int64)
        out = np.zeros(len(ii), np.float64)
        if not len(ii):
            return out
        R = self.route
        s = self.w.state()
        P = s[ii, :3].astype(np.float32).copy()
        air_ = s[ii, 6] < 0.5
        if air_.any():
            fr_ = self.w.rays(P[air_], np.array([[0, 0, -1.0]], np.float32), 2048.0)[:, 0]
            dz_ = np.where(fr_ < 1.0, fr_ * 2048.0 + float(MINS[2]), 0.0)       # (to an origin standing on the floor below: 24 above it)
            P[air_, 2] -= np.maximum(dz_, 0.0).astype(np.float32)
        nd_ = R.locate(P)
        self._rc_nd = nd_                                    # (RACE_LOG: the points under these seats, read by the log)
        off_ = np.linalg.norm(R.nodes[nd_] - P, axis=1) / 320.0
        allL_ = self.rc_legs + self.rc_ro
        for k_, i in enumerate(ii):
            L_ = allL_[int(self.rc_leg[i])]
            if L_["W"] is None:
                out[k_] = float(np.linalg.norm(L_["d"] - P[k_])) / 320.0
                continue
            t_ = float(self.rc_Tw[L_["row"]][nd_[k_]])
            out[k_] = t_ + float(off_[k_]) if t_ < 1e8 else 2.0 * L_["W"] + 5.0
        return out

    def _item_run_start(self, m):
        """start an item run for match m in a share of the rounds (see RUN_LEN); returns its seats, or None"""
        pj = self.jump_run_p if self.jump_tries else 0.0     # (jump runs: a share of the playing time beside the item runs')
        pr = self.rj_run_p if self.rj_live else 0.0          # (RJ_RUN_P: rocket jump runs, the same)
        if RJ_FROM_JUMP and pr > 0:                          # (RJ_FROM_JUMP) out of the jump runs' share, not on top of it
            pj = max(0.0, pj - pr) if self.jump_tries else 0.0
        if self.item_run_p + pj + pr <= 0 or self.route is None or self.fixed_kind is not None or getattr(self, "lab_force", None):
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

    def _rc_close(self, i):
        """(ROUTE_COPY) player i's try ends (a new one begins): counted for his counted seats"""
        if self.rc_live[i] and self.rc_r[i] >= 0:
            if "route_copy" not in self.stats:
                self.stats["route_copy"] = np.zeros((len(self.rc["routes"]), 5))
            fell_ = (not self.jrun_over[i]) and float(self.state[i, 2]) < min(float(self.rc["A"][2]), float(self.rc["B"][2])) - 90.0
            self.stats["route_copy"][int(self.rc_r[i]), 1:5] += (1.0, float(self.jrun_over[i]), float(self.rc_arr[i]), float(fell_))
        self.rc_live[i], self.rc_arr[i] = False, False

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

