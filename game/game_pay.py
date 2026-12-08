"""(carry stage 4) the pay and its books: the contest, the rail chain, the win judge, the pay terms: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GamePayPart:
    """the pay and its books: the contest, the rail chain, the win judge, the pay terms"""

    def _high(self, by, s, n):
        """who stood higher at each hit (B-160): counted always. With HIGH_PAY a hit from above is worth more and one from
        below less, to the one who dealt it and to the one who took it: returns the damage points that adds for each
        player as the one who dealt and as the one who took (None when the switch is off). The damage he is shown is
        not changed."""
        plus = None
        minus = None
        for (i_, v_), d_ in by.items():
            if i_ == v_:
                continue                                    # his own splash
            up_ = float(s[i_, 2] - s[v_, 2])                 # the one who dealt it stood this much higher
            if self.script[i_] == 0:
                self.stats["high_dmg"][0 if up_ < -48.0 else 2 if up_ > 48.0 else 1] += d_
            if plus is not None:
                f_ = HIGH_PAY * min(1.0, max(-1.0, up_ / HIGH_Z)) * d_
                plus[i_] += f_
                minus[v_] += f_
                if self.script[i_] == 0:
                    self.stats["high_pay"] += f_ * self.dmg_reward
        return None if plus is None else (plus, minus)

    def _preaim(self, s, reward):
        """(PREAIM_PAY) the fresh sightings of this frame (see PREAIM_PAY): with the switch on, the zero-sum pay into
        reward; the counters always (state read only, no random draw). Duels only (a group of two)"""
        group_size = self._others_arr().shape[1] + 1
        if group_size != 2:
            return
        n_seats, n_matches = self.n, self.M
        pos = np.asarray(s[:n_seats, :3], np.float64)
        if self.pa_closed is None:
            self.pa_closed = np.zeros(n_matches)             # seconds the line between a match's two players has been shut
            self.pa_since = np.zeros(n_seats)                # seconds since he was placed
            self.pa_pos = pos.copy()
            self.pa_life = np.asarray(self.life_t[:n_seats], np.float64).copy()
        moved = _norm(pos - self.pa_pos, axis=1) >= 100.0
        born = np.asarray(self.life_t[:n_seats], np.float64) < self.pa_life
        self.pa_since = np.where(moved | born, 0.0, self.pa_since + DT)
        self.pa_pos = pos.copy()
        self.pa_life = np.asarray(self.life_t[:n_seats], np.float64).copy()
        seat_a = np.arange(0, n_seats, group_size)
        seat_b = seat_a + 1
        normal_match = (self.kind[:n_matches] == NORMAL) & (self.mode[:n_matches] < 0) & (self.run_k[seat_a] < 0) & (self.run_k[seat_b] < 0)
        alive = (self.hp[:n_seats] > 0) & (self.rsp_wait[:n_seats] <= 0)
        both_alive = normal_match & alive[seat_a] & alive[seat_b]
        line_open = np.zeros(n_matches, bool)
        live_matches = np.nonzero(both_alive)[0]
        if len(live_matches):
            visible_now = np.asarray(self.visible, bool)[:n_seats]
            in_view = visible_now[seat_a[live_matches]] | visible_now[seat_b[live_matches]]    # in view: the line is clear
            line_open[live_matches[in_view]] = True
            unseen_matches = live_matches[~in_view]
            if len(unseen_matches):
                eye = self._eye(s)
                aim_lift = np.array([0, 0, 8.0], np.float32)
                seats_a, seats_b = seat_a[unseen_matches], seat_b[unseen_matches]
                within_reach = _norm(s[seats_b, :3] - eye[seats_a], axis=1) < 4000
                unseen_matches, seats_a, seats_b = unseen_matches[within_reach], seats_a[within_reach], seats_b[within_reach]
                if len(unseen_matches):
                    line_a_to_b = self._los(eye[seats_a], s[seats_b, :3] + aim_lift)
                    line_open[unseen_matches[line_a_to_b]] = True
                    no_line_a = ~line_a_to_b
                    if no_line_a.any():
                        line_b_to_a = self._los(eye[seats_b[no_line_a]], s[seats_a[no_line_a], :3] + aim_lift)
                        line_open[unseen_matches[no_line_a][line_b_to_a]] = True
        shut_min_s = PREAIM_SHUT - 1e-6
        fresh = line_open & (self.pa_closed >= shut_min_s) & (self.pa_since[seat_a] >= shut_min_s) & (self.pa_since[seat_b] >= shut_min_s)
        self.pa_closed = np.where(~normal_match, 0.0, np.where(line_open, 0.0, self.pa_closed + DT))
        counters_x = self.stats["preaim_x"]
        counted = (self.script[:n_seats] == 0) & self._counted(np.arange(n_seats))
        counters_x[0] += float(counted[seat_a[both_alive]].sum() + counted[seat_b[both_alive]].sum())
        fresh_matches = np.nonzero(fresh)[0]
        self.wr_ = None                                  # (cleared every frame; nothing in the game reads it)
        if not len(fresh_matches):
            return
        viewers = np.concatenate([seat_a[fresh_matches], seat_b[fresh_matches]])
        targets = np.concatenate([seat_b[fresh_matches], seat_a[fresh_matches]])
        eye = self._eye(s)
        yaw_rad, pitch_rad = np.radians(self.yaw[viewers]), np.radians(self.pitch[viewers])
        view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        to_target = s[targets, :3] + np.array([0, 0, 8.0], np.float32) - eye[viewers]
        cos_off = (to_target * view_dir).sum(1) / (_norm(to_target, axis=1) * _norm(view_dir, axis=1) + 1e-9)
        err_deg = np.degrees(np.arccos(_clip(cos_off, -1.0, 1.0)))
        grade = _clip(1.0 - err_deg / 60.0, 0.0, 1.0)
        if RAIL_CHAIN and RAIL_LINE_PAY > 0:                 # the long line: beyond RAIL_LINE_D, the pre-aim grade with the rail in hand
            self._rc_line(seat_a[fresh_matches], seat_b[fresh_matches], grade, pos, counted, reward)
        counters = self.stats["preaim"]
        viewer_counted = counted[viewers]
        weapon_held = self.weapon[viewers][viewer_counted]
        np.add.at(counters[0], weapon_held, 1.0)
        np.add.at(counters[1], weapon_held, err_deg[viewer_counted])
        np.add.at(counters[2], weapon_held, (err_deg[viewer_counted] <= 15.0).astype(np.float64))
        np.add.at(counters[3], weapon_held, grade[viewer_counted])

    # ---------------------------------------------------------------- (2.2c) the contest pay (CONTEST) and the rail chain (RAIL_CHAIN)
    def _cb_init(self):
        """(CONTEST) the books, made at the first frame (and again if the seats change): the contested items (the map's route goals of
        CB_LABS), each seat's rings (his bursts, the damage he dealt and took, his rung 1 a frame), the marks and the caps"""
        n, M = self.n, self.M
        its, gis, labs = [], [], []
        if self.route is not None:
            for gi_, (lab_, it_) in enumerate(zip(self.route_goal, self.route_item)):
                if lab_ in CB_LABS:
                    its.append(int(it_))
                    gis.append(int(gi_))
                    labs.append(lab_)
        nC = max(1, len(its))
        self.cb_it, self.cb_gi, self.cb_lab = np.asarray(its, np.int64), np.asarray(gis, np.int64), list(labs)
        self.cb_ix = {int(it_): k_ for k_, it_ in enumerate(its)}
        self.cb_big = np.array([l_ in CB_BIG for l_ in labs], bool)
        self.cb_int = np.array([INTENTS.index(l_) if l_ in INTENTS else -1 for l_ in labs], np.int64)
        self.cb_n, self.cb_f = n, 0
        self.cb_L, self.cb_R1, self.cb_LOG = int(round(CB_BACK / DT)), int(round(CB_R1 / DT)), int(round(CB_LOG / DT))
        self.cb_dd, self.cb_dt = np.zeros((n, self.cb_L)), np.zeros((n, self.cb_L))
        self.cb_r1 = np.zeros((n, nC, self.cb_R1), np.float32)
        self.cb_bt = np.full((n, CB_K), -10 ** 9, np.int64)
        self.cb_bp = np.zeros((n, CB_K, 3), np.float64)
        self.cb_bw = np.zeros((n, CB_K))                     # (0.25 x the splash's share of a rocket's; 0: it hurt the enemy, no rung 2)
        self.cb_bf = np.zeros((n, CB_K))                     # (the near-miss grade against the enemy at the burst)
        self.cb_bwp = np.zeros((n, CB_K), np.int64)
        self.cb_bnear = np.full((n, CB_K), -1, np.int64)     # (readouts: the contested item within CB_NEAR of the burst, and if it was taken)
        self.cb_bfol = np.zeros((n, CB_K), bool)
        self.cb_bk = np.zeros(n, np.int64)
        self.cb_way = np.full((n, nC), 99.0)
        self.cb_qi = np.zeros((n, nC))
        self.cb_r2 = np.zeros((n, nC))
        self.cb_stl = np.full((n, nC), -10 ** 9, np.int64)
        self.cb_mv = np.zeros((M, nC))
        self.cb_chg = np.zeros((n, nC))
        self.cb_rt = np.full(M, -1.0)
        self.stats.setdefault("contest", np.zeros(len(CB_COLS)))
        self.stats.setdefault("contest_burst", np.zeros((len(CB_BCOLS), 2, 3)))

    def _cb_on(self):
        return CONTEST and getattr(self, "cb_n", -1) == self.n and len(self.cb_it) > 0

    def _cb_game(self):
        """(CONTEST) [M] the matches the contest pay counts in: a game or a normal round of two (no run, no room, no test map)"""
        g_ = self._others_arr().shape[1] + 1
        n = self.n
        ok = (self.kind[:self.M] == NORMAL) & (self.mode[:self.M] < 0)
        bad = (self.run_k[:n] >= 0) | np.asarray(self.jrun[:n], bool) | (self.script[:n] != 0)
        ok &= ~bad.reshape(-1, g_).any(1)
        return ok

    def _cb_flat(self, k):
        """(CONTEST) the contested item k's flat pay for this pay: ITEM_FLAT's (a second yellow as YA), or CONTEST_WPN for a weapon"""
        lab_ = self.cb_lab[k]
        if lab_ in ("RL", "RG", "LG"):
            return float(CONTEST_WPN)
        return float(ITEM_FLAT.get("YA" if lab_ == "YA2" else lab_, 0.0))

    def _cb_value(self, o, it):
        """(CONTEST) what item it (health or armor) would pay player o if he took it now, by the pickup's own rules (the table by the point,
        ITEM_RATE, ITEM_FLAT)"""
        kind, val, resp, cap, lab = self.item_def[it]
        cur = float(self.hp[o] if kind == "hp" else self.armor[o])
        gain = max(0.0, min(float(cap), cur + float(val)) - cur)
        if gain <= 0.0:
            return 0.0
        pay_ = self.item_reward * gain / 100.0
        if ITEM_PT_LO > 0:
            lo_ = min(max(0.0, 100.0 - cur), gain)
            fl_r = lo_ * ITEM_PT_LO + (gain - lo_) * ITEM_PT_HI
            return pay_ + fl_r
        if ITEM_RATE_HP > 0 or ITEM_RATE_AR > 0:
            return pay_ + gain * (ITEM_RATE_HP if kind == "hp" else ITEM_RATE_AR)
        return pay_ + float(ITEM_FLAT.get(lab, 0.0)) if (ITEM_FLAT and lab in ITEM_FLAT) else pay_

    def _cb_reach(self, w, d):
        """(CONTEST) [m] a weapon in hand that does damage at distance d by the game's own numbers (MECHANICS: the lightning gun 768, the
        shotgun 1500, the hitscan guns 8192, the projectiles always, the gauntlet never)"""
        w = np.asarray(w, np.int64)
        lim = np.where(w == LG, 768.0, np.where(w == SG, 1500.0, np.where((w == RL) | (w == GL) | (w == PG), 1e9, 8192.0)))
        return (w != G) & (np.asarray(d, np.float64) <= lim)

    def _cb_burst(self, i, wpn, ep, victims, s):
        """(CONTEST) player i's rocket, grenade or plasma ball bursts at ep: kept in his ring (the enemy's near-miss grade at the burst, no
        rung 2 when it hurt him); the readouts' count of bursts near an item"""
        if not self._cb_on():
            return
        i = int(i)
        hurt_seats = set(int(victim) for victim, dmg, _, _, _ in victims if dmg > 0 and int(victim) != i)
        splash_radius = float(P_RADIUS[wpn])
        near_out_units = float(NEAR_OUT)
        burst_pos = np.asarray(ep, np.float64)
        near_grade, hurt = 0.0, False          # the near-miss grade against the enemy (1 within the splash, to 0 at NEAR_OUT)
        for enemy in (int(other) for other in self._others_arr()[i]):
            if enemy in hurt_seats:
                hurt = True
                continue
            if self.hp[enemy] <= 0 or (RESPAWN_QL and self.rsp_wait[enemy] > 0):
                continue
            enemy_pos = np.asarray(s[enemy, :3], np.float64)
            box_top = enemy_pos + MAXS
            if self.duck[enemy]:
                box_top = box_top.copy()
                box_top[2] = enemy_pos[2] + TOP_DUCK
            dist = float(np.linalg.norm(burst_pos - np.clip(burst_pos, enemy_pos + MINS, box_top)))
            near_grade = max(
                near_grade, 1.0 if dist <= splash_radius else max(0.0, (near_out_units - dist) / (near_out_units - splash_radius))
            )
        ring_slot = int(self.cb_bk[i] % CB_K)
        self.cb_bk[i] += 1
        self.cb_bt[i, ring_slot] = self.cb_f
        self.cb_bp[i, ring_slot] = burst_pos
        self.cb_bw[i, ring_slot] = 0.0 if hurt else 0.25 * min(1.0, float(P_SPLASH[wpn]) / float(P_SPLASH[RL]))
        self.cb_bf[i, ring_slot] = near_grade
        self.cb_bwp[i, ring_slot] = int(wpn)
        item_dist = np.linalg.norm(self.item_pos[self.cb_it].astype(np.float64) - burst_pos[None, :], axis=1)
        nearest = int(np.argmin(item_dist))
        near_item = nearest if item_dist[nearest] <= CB_NEAR else -1
        self.cb_bnear[i, ring_slot], self.cb_bfol[i, ring_slot] = near_item, False
        if near_item >= 0 and self.script[i] == 0 and bool(self._counted(i)) and int(wpn) in (RL, GL, PG):
            group_size = self._others_arr().shape[1] + 1
            match, item = i // group_size, int(self.cb_it[near_item])
            respawn_s = float(self.item_def[item][2])
            # the item: 0 up, 1 back within CB_BACK, 2 taken within CB_BACK, -1 neither
            item_state = (
                0
                if self.item_up[match, item]
                else (1 if self.item_t[match, item] <= CB_BACK else (2 if self.item_t[match, item] >= respawn_s - CB_BACK else -1))
            )
            if item_state >= 0:
                self.stats["contest_burst"][(RL, GL, PG).index(int(wpn)), 0 if self.visible[i] else 1, item_state] += 1

    def _cb_begin(self):
        """(CONTEST) a new frame: the books made or remade, the frame's number"""
        if getattr(self, "cb_n", -1) != self.n:
            self._cb_init()
        self.cb_f += 1

    def _cb_press(self, j, k):
        """(CONTEST) player j's pressure on contested item k now (the window CB_BACK): -> (p, rung 1, rung 2, rung 3, taken off)"""
        r1 = 0.25 * float(self.cb_r1[j, k].max())
        r2 = float(self.cb_r2[j, k])
        r3 = min(0.5, 0.5 * float(self.cb_dd[j].sum()) / 100.0)
        tk = 0.5 * float(self.cb_dt[j].sum()) / 100.0
        return max(0.0, min(1.0, r1 + r2 + r3) - tk), r1, r2, r3, tk

    def _cb_ways(self, s):
        """(CONTEST) [n, contested items] each seat's seconds of way to each contested item: the route's table at his node (the same
        seconds the item seek and the routes' inputs read), and his distance to the node at 320 units a second"""
        n = self.n
        R_ = self.route
        node = R_.locate(s[:n, :3])
        off_ = np.linalg.norm(R_.nodes[node] - s[:n, :3], axis=1) / 320.0
        return np.asarray(R_.T[self.cb_gi][:, node], np.float64).T + off_[:, None]

    def _cb_frame(self, s, st, reward, r_long):
        """(CONTEST) after this frame's damage, before its pickups: the rings (damage dealt and taken, rung 1), each seat's seconds of way to
        each contested item, rung 2 now, the steal's marks, the caps of a new spawn or round, and the pay by the second (_cb_pay_by_second)"""
        if not self._cb_on():
            return
        n_seats, n_matches, frame = self.n, self.M, self.cb_f
        group_size = self._others_arr().shape[1] + 1
        enemy = self._others_arr()[:, 0]
        n_items = len(self.cb_it)
        counters = self.stats["contest"]
        # 1. the damage rings (dealt to an enemy, taken from an enemy: this frame's slot)
        ring_slot = frame % self.cb_L
        self.cb_dd[:, ring_slot] = 0.0
        self.cb_dt[:, ring_slot] = 0.0
        for (dealer, victim), dmg in st["by"].items():
            if int(dealer) != int(victim) and dmg > 0:
                self.cb_dd[int(dealer), ring_slot] += float(dmg)
                self.cb_dt[int(victim), ring_slot] += float(dmg)
        # 2. a new round (its clock went back) or an item down: a new spawn's caps and marks
        round_clock = np.asarray(self.round_t[:n_matches], np.float64)
        new_round = round_clock < self.cb_rt
        self.cb_rt = round_clock.copy()
        item_up = np.asarray(self.item_up[:n_matches][:, self.cb_it], bool)
        fresh_spawn = (~item_up) | new_round[:, None]
        if fresh_spawn.any():
            self.cb_mv[fresh_spawn] = 0.0
            fresh_seat = np.repeat(fresh_spawn, group_size, axis=0)
            self.cb_chg[fresh_seat] = 0.0
            self.cb_stl[fresh_seat] = -10 ** 9
        # 3. the seconds of way of every seat to every contested item (the route's table: his node's seconds, and to the node at 320 a second)
        alive = (self.hp[:n_seats] > 0) & ~((self.rsp_wait[:n_seats] > 0))
        self.cb_way = np.where(alive[:, None], self._cb_ways(s), 99.0)
        # 4. rung 1: the enemy in his view, or the item on a clear line, his crosshair within 60 degrees, a weapon that reaches
        eye = self._eye(s)[:n_seats].astype(np.float64)
        yaw_rad, pitch_rad = (
            np.radians(np.asarray(self.yaw[:n_seats], np.float64)),
            np.radians(np.asarray(self.pitch[:n_seats], np.float64)),
        )
        view_dir = np.stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        to_enemy = np.asarray(s[enemy, :3], np.float64) + np.array([0, 0, 8.0]) - eye
        enemy_dist = np.linalg.norm(to_enemy, axis=1) + 1e-9
        enemy_grade = np.clip(1.0 - np.degrees(np.arccos(np.clip((to_enemy * view_dir).sum(1) / enemy_dist, -1.0, 1.0))) / 60.0, 0.0, 1.0)
        enemy_grade = enemy_grade * np.asarray(self.visible, bool)[:n_seats] * self._cb_reach(self.weapon[:n_seats], enemy_dist) * alive
        in_game = np.repeat(self._cb_game(), group_size)
        item_up_seat = np.repeat(item_up, group_size, axis=0)
        candidate = item_up_seat & in_game[:, None] & alive[:, None] & (self.cb_way[enemy] < CB_SEC_WAY)
        item_grade = np.zeros((n_seats, n_items))
        if candidate.any():
            cand_seat, cand_item = np.nonzero(candidate)
            item_aim = self.item_pos[self.cb_it[cand_item]].astype(np.float64) + np.array([0, 0, 16.0])
            to_item = item_aim - eye[cand_seat]
            item_dist = np.linalg.norm(to_item, axis=1) + 1e-9
            grade = np.clip(
                1.0 - np.degrees(np.arccos(np.clip((to_item * view_dir[cand_seat]).sum(1) / item_dist, -1.0, 1.0))) / 60.0, 0.0, 1.0
            )
            grade = grade * self._cb_reach(self.weapon[cand_seat], item_dist)
            graded = grade > 0
            if graded.any():
                clear = self._los(eye[cand_seat[graded]].astype(np.float32), item_aim[graded].astype(np.float32))
                clear_grade = grade[graded] * clear
                grade = grade.copy()
                grade[graded] = clear_grade
            item_grade[cand_seat, cand_item] = grade
        self.cb_qi = item_grade
        self.cb_r1[:, :, frame % self.cb_R1] = np.maximum(item_grade, enemy_grade[:, None]).astype(np.float32)
        # 5. rung 2 now: his bursts of the window that hurt nobody, graded against the item's place or the enemy, summed, at most 0.5
        self.cb_r2 = np.zeros((n_seats, n_items))
        live_burst = (frame - self.cb_bt < self.cb_L) & (self.cb_bw > 0)
        if live_burst.any():
            burst_seat, burst_slot = np.nonzero(live_burst)
            burst_pos = self.cb_bp[burst_seat, burst_slot]
            item_dist = np.linalg.norm(burst_pos[:, None, :] - self.item_pos[self.cb_it].astype(np.float64)[None, :, :], axis=2)
            burst_radius = np.asarray([float(P_RADIUS.get(int(weapon), 120.0)) for weapon in self.cb_bwp[burst_seat, burst_slot]])[:, None]
            near_out_units = float(NEAR_OUT)
            item_near_grade = np.where(
                item_dist <= burst_radius, 1.0, np.maximum(0.0, (near_out_units - item_dist) / (near_out_units - burst_radius))
            )
            rung2 = self.cb_bw[burst_seat, burst_slot][:, None] * np.maximum(item_near_grade, self.cb_bf[burst_seat, burst_slot][:, None])
            np.add.at(self.cb_r2, burst_seat, rung2)
            self.cb_r2 = np.minimum(self.cb_r2, 0.5)
        dealt_recent = self.cb_dd.sum(1)
        # 6. the steal's marks: the enemy headed for the item (his target) with under CB_STEAL_WAY seconds of way, while he pressured it
        enemy_headed = (
            (np.asarray(self.intent[:n_seats], np.int64)[enemy][:, None] == self.cb_int[None, :])
            & (self.cb_way[enemy] < CB_STEAL_WAY)
            & item_up_seat
            & alive[enemy][:, None]
            & in_game[:, None]
        )
        pressured = (self.cb_r2 > 0) | (dealt_recent > 0)[:, None]
        self.cb_stl = np.where(enemy_headed & pressured, frame, self.cb_stl)
        # 7. the pay by the second (the mega and the armors): the enemy nearer and within CB_SEC_WAY, his pressure now
        paid_by_second = candidate & self.cb_big[None, :] & (self.cb_way[enemy] < self.cb_way) & alive[enemy][:, None]
        if paid_by_second.any():
            self._cb_pay_by_second(paid_by_second, enemy, group_size, item_grade, counters, reward, r_long)
        # 8. (readouts) his bursts near an item that leave the 8 s window with nobody having taken it
        aged_out = (frame - self.cb_bt == self.cb_LOG) & (self.cb_bnear >= 0) & ~self.cb_bfol
        if aged_out.any():
            aged_seat = np.nonzero(aged_out)[0]
            aged_counted = (self.script[aged_seat] == 0) & self._counted(aged_seat)
            counters[18] += float(aged_counted.sum())

    def _cb_pay_by_second(self, paid_by_second, enemy, group_size, item_grade, counters, reward, r_long):
        """(CONTEST, called by _cb_frame) the pay by the second for the mega and the armors: for each seat and contested item in
        paid_by_second [seats, items] (the enemy nearer to it and within CB_SEC_WAY) in a match the contest counts in, his pressure
        now (rung 2 and the item's grade item_grade) moves CONTEST_W / 5 x the item's worth x pressure a second from the enemy to
        him, within the caps; with CONTEST_LOG only the counters. enemy: each seat's enemy; counters: stats["contest"].
        Changes: reward, r_long (in place), cb_mv, cb_chg, counters; the pay split's books (_pt)"""
        match_in_game = self._cb_game()
        for seat, contested in zip(*np.nonzero(paid_by_second)):
            seat, contested = int(seat), int(contested)
            foe, match = int(enemy[seat]), seat // group_size
            if not match_in_game[match]:
                continue
            pressure = min(1.0, 2.0 * float(self.cb_r2[seat, contested]) + 0.25 * float(item_grade[seat, contested]))
            if pressure <= 0.0:
                continue
            if CONTEST_LOG:                              # the counters only: the frame counted, nothing paid
                if self.script[seat] == 0 and bool(self._counted(seat)):
                    counters[16] += 1
                continue
            flat_pay = self._cb_flat(contested)
            base_pay = min(flat_pay, self._cb_value(foe, int(self.cb_it[contested])))
            amount = float(CONTEST_W) / 5.0 * base_pay * pressure * DT
            amount = min(
                amount,
                max(0.0, CB_CAP * flat_pay - self.cb_mv[match, contested]),
                max(0.0, CB_CAP * base_pay - self.cb_chg[foe, contested]),
            )
            if amount <= 0.0:
                if self.script[seat] == 0 and bool(self._counted(seat)):
                    counters[17] += 1
                continue
            self.cb_mv[match, contested] += amount
            self.cb_chg[foe, contested] += amount
            reward[seat] += amount
            reward[foe] -= amount
            r_long[seat] += amount
            r_long[foe] -= amount
            self._pt("contest_sec", seat, amount)
            self._pt("contest_sec", foe, -amount)
            if self.script[seat] == 0 and bool(self._counted(seat)):
                counters[14] += amount
                counters[16] += 1
            if self.script[foe] == 0 and bool(self._counted(foe)):
                counters[15] += amount

    def _cb_pick(self, i, it, pay, reward, r_long, s):
        """(CONTEST) player i took contested item it, paid `pay` by it: each other player's pressure on it moves pay x (CONTEST_W x p -
        CEDE_W x (1 - p)) from i to him (at no pressure: from him to i), capped; then i's steal, if he made one"""
        contested = self.cb_ix.get(int(it))
        if contested is None or not self._cb_on():
            return
        i = int(i)
        group_size = self._others_arr().shape[1] + 1
        match = i // group_size
        if not self._cb_game()[match]:
            return
        counters = self.stats["contest"]
        frame = self.cb_f
        flat_pay = self._cb_flat(contested)
        base_pay = min(flat_pay, max(0.0, float(pay)))
        big = bool(self.cb_big[contested])
        for other in (int(seat) for seat in self._others_arr()[i]):
            pressure, rung1, rung2, rung3, taken_off = self._cb_press(other, contested)
            # the pay that moves from the taker to the other (CONTEST_LOG: nothing moves)
            moved = 0.0 if CONTEST_LOG else base_pay * (float(CONTEST_W) * pressure - float(CEDE_W) * (1.0 - pressure))
            if moved > 0:
                moved = min(
                    moved,
                    max(0.0, CB_CAP * flat_pay - self.cb_mv[match, contested]),
                    max(0.0, CB_CAP * base_pay - self.cb_chg[i, contested]),
                )
                self.cb_mv[match, contested] += moved
                self.cb_chg[i, contested] += moved
                if moved < base_pay * float(CONTEST_W) * pressure - 1e-12 and self.script[other] == 0 and bool(self._counted(other)):
                    counters[17] += 1
            if not CONTEST_LOG:                              # (CONTEST_LOG: no write to the pay at all)
                reward[i] -= moved
                reward[other] += moved
                r_long[i] -= moved
                r_long[other] += moved
                self._pt("contest", i, -moved)
                self._pt("contest", other, moved)
            other_counted = self.script[other] == 0 and bool(self._counted(other))
            if other_counted:
                if big:
                    counters[0] += 1
                    counters[1] += float(pressure > 0)
                    counters[2] += pressure
                    counters[3] += rung1
                    counters[4] += rung2
                    counters[5] += rung3
                    counters[6] += taken_off
                    if pressure <= 0:
                        counters[7] += 1
                        other_dist = float(np.linalg.norm(np.asarray(s[other, :3], np.float64) - self.item_pos[it].astype(np.float64)))
                        counters[8] += other_dist
                        counters[21 + (0 if other_dist < 1000 else 1 if other_dist < 2000 else 2)] += 1
                        if FREE_SEE:                         # did he have a clear line from his eye to the item's place then
                            self._free_see(other, it, other_dist, s)
                else:
                    counters[9] += 1
                    counters[10] += float(pressure > 0)
                counters[12 if moved > 0 else 13] += abs(moved)
            taker_counted = self.script[i] == 0 and bool(self._counted(i))
            if taker_counted:
                counters[13 if moved > 0 else 12] += abs(moved)
            # (readouts) the other's bursts near it within the window, now followed by a pickup; counted: those 4 to 8 s before
            followed = (self.cb_bnear[other] == contested) & (frame - self.cb_bt[other] < self.cb_LOG)
            if other_counted:
                counters[19] += float((followed & ~self.cb_bfol[other] & (frame - self.cb_bt[other] >= self.cb_L)).sum())
            self.cb_bfol[other] |= followed
        # the steal: he took the item the enemy was headed for, having pressured it
        for enemy in (int(seat) for seat in self._others_arr()[i]):
            if frame - int(self.cb_stl[i, contested]) <= int(round(CB_STEAL_T / DT)):
                steal = min(float(CONTEST_W) * flat_pay, max(0.0, CB_CAP * flat_pay - self.cb_mv[match, contested]))
                if CONTEST_LOG:                              # the counters only: the steal counted, nothing paid
                    if self.script[i] == 0 and bool(self._counted(i)):
                        counters[11] += 1
                elif steal > 0:
                    self.cb_mv[match, contested] += steal
                    reward[i] += steal
                    reward[enemy] -= steal
                    r_long[i] += steal
                    r_long[enemy] -= steal
                    self._pt("contest", i, steal)
                    self._pt("contest", enemy, -steal)
                    if self.script[i] == 0 and bool(self._counted(i)):
                        counters[11] += 1
                        counters[12] += steal
                    if self.script[enemy] == 0 and bool(self._counted(enemy)):
                        counters[13] += steal
                self.cb_stl[i, contested] = -10 ** 9
        if big and self.script[i] == 0 and bool(self._counted(i)):
            counters[20] += 1

    def _rc_line(self, ia, ib, q, pos, cnt, reward):
        """(RAIL_CHAIN, from _preaim) the fresh sightings of matches (ia [k], ib [k] their two seats), q [2k] each one's pre-aim grade (ia's then
        ib's), pos his places: beyond RAIL_LINE_D, RAIL_LINE_PAY x (ia's grade with the rail in his hand, else 0, less ib's the same) to ia,
        charged to ib (zero-sum); the term "rail_line"; the counters stats["rail_chain"] (cnt: his counted seats)"""
        ia, ib = np.asarray(ia, np.int64), np.asarray(ib, np.int64)
        k_ = len(ia)
        if not k_:
            return np.zeros(0)
        ii_ = np.concatenate([ia, ib])
        far_ = np.linalg.norm(np.asarray(pos, np.float64)[ia] - np.asarray(pos, np.float64)[ib], axis=1) > RAIL_LINE_D
        rg_ = (np.asarray(self.weapon[ii_]) == RG).astype(np.float64)
        qr_ = np.asarray(q, np.float64) * rg_
        d_ = RAIL_LINE_PAY * (qr_[:k_] - qr_[k_:]) * far_
        reward[ia] += d_.astype(reward.dtype)
        reward[ib] -= d_.astype(reward.dtype)
        self._pt("rail_line", ia, d_)
        self._pt("rail_line", ib, -d_)
        R_ = self.stats.setdefault("rail_chain", np.zeros(6))
        c2_ = np.asarray(cnt, bool)[ii_]
        far2_ = np.concatenate([far_, far_])
        R_[1] += float((far2_ & c2_).sum())                  # (his fresh sightings beyond RAIL_LINE_D)
        R_[2] += float((far2_ & c2_ & (rg_ > 0)).sum())      # (... with the rail in his hand)
        pl_ = np.concatenate([d_, -d_])
        R_[3] += float(pl_[c2_].sum())                       # (the long line's pay to his seats, net)
        R_[4] += float(np.abs(pl_[c2_]).sum())               # (... its size)
        return d_

    def _rc_pick(self, i, reward, r_long):
        """(RAIL_CHAIN) player i took a railgun while he held none: RAIL_PICK_PAY, once a life, zero-sum (the others lose as much)"""
        if getattr(self, "rc_paid", None) is None or len(self.rc_paid) != self.n:
            self.rc_paid = np.zeros(self.n, bool)
        i = int(i)
        if self.rc_paid[i] or RAIL_PICK_PAY <= 0:
            return
        self.rc_paid[i] = True
        p_ = float(RAIL_PICK_PAY)
        reward[i] += p_
        r_long[i] += p_
        self._pt("rail_pick", i, p_)
        R = self.stats.setdefault("rail_chain", np.zeros(6))
        R[0] += float(self.script[i] == 0 and bool(self._counted(i)))
        for o_ in self._mates(i):
            reward[o_] -= p_
            r_long[o_] -= p_
            self._pt("rail_pick", o_, -p_)

    # ---------------------------------------------------------------- (2.2d) two log lines (RAIL_WOULD, FREE_SEE): read only, never paid
    def _free_see(self, j, it, dj, s):
        """(FREE_SEE, from _cb_pick at a free big pickup of the enemy) player j's clear line from his eye to item it's place + 16 units up now;
        dj his distance from the item: stats["free_see"] (with a line: count, distance summed; without: the same; dead or out of play)"""
        F_ = self.stats.setdefault("free_see", np.zeros(6))
        j = int(j)
        if self.hp[j] <= 0 or (RESPAWN_QL and self.rsp_wait[j] > 0):
            F_[4] += 1
            return
        eye = self._eye(s)[j:j + 1].astype(np.float32)
        ip = (self.item_pos[it].astype(np.float64) + np.array([0, 0, 16.0])).astype(np.float32)[None, :]
        ok = bool(self._los(eye, ip)[0])
        F_[0 if ok else 2] += 1
        F_[1 if ok else 3] += float(dj)

    def _rw_frame(self, s, st):
        """(RAIL_WOULD, after this frame's damage) each counted seat's window of RW_SECS: opened at a frame the enemy is in his sight (none open);
        a possible rail hit when his crosshair crosses the enemy's body with a clear line at any frame of it; the damage he dealt the enemy in
        it; booked into stats["rail_would"] [band, owned the rail, (windows, possible, dealt)] when it ends. Reads the state; draws nothing"""
        n_seats = self.n
        window_frames = int(round(RW_SECS / DT))
        if getattr(self, "rw_t0", None) is None or len(self.rw_t0) != n_seats:
            self.rw_t0 = np.full(n_seats, -1, np.int64)           # (the frame its window began; -1: none open)
            self.rw_f = 0
            self.rw_band = np.zeros(n_seats, np.int64)
            self.rw_own = np.zeros(n_seats, np.int64)
            self.rw_hit = np.zeros(n_seats, bool)
            self.rw_dmg = np.zeros(n_seats, np.float64)
        counters = self.stats.setdefault("rail_would", np.zeros((len(RW_BANDS) + 1, 2, 3)))
        self.rw_f += 1
        frame = self.rw_f
        seat_ids = np.arange(n_seats)
        enemy = self._others_arr()[:, 0]
        waiting = (self.rsp_wait[:n_seats] > 0)
        alive = (self.hp[:n_seats] > 0) & ~waiting
        counted = (self.script[:n_seats] == 0) & (self.run_k[:n_seats] < 0) & np.asarray(self._counted(seat_ids), bool)
        visible_now = (
            np.asarray(self.visible, bool)[:n_seats]
            if getattr(self, "visible", None) is not None and len(self.visible) >= n_seats
            else np.zeros(n_seats, bool)
        )
        opens = (self.rw_t0 < 0) & counted & visible_now & alive & alive[enemy]
        if opens.any():
            dist = np.linalg.norm(np.asarray(s[enemy[opens], :3], np.float64) - np.asarray(s[seat_ids[opens], :3], np.float64), axis=1)
            self.rw_t0[opens] = frame
            self.rw_band[opens] = np.digitize(dist, RW_BANDS)
            self.rw_own[opens] = np.asarray(self.has[seat_ids[opens], RG], bool).astype(np.int64)
            self.rw_hit[opens] = False
            self.rw_dmg[opens] = 0.0
        window_open = self.rw_t0 >= 0
        for (dealer, victim), dmg in st["by"].items():      # (the damage he dealt the enemy this frame, every weapon)
            if int(dealer) != int(victim) and dmg > 0 and 0 <= int(dealer) < n_seats and window_open[int(dealer)]:
                self.rw_dmg[int(dealer)] += float(dmg)
        tested = np.nonzero(window_open & ~self.rw_hit & alive & alive[enemy])[0]
        if len(tested):                                      # (his crosshair: the rail's own test, the box first, then the world along it)
            eye = self._eye(s)[:n_seats].astype(np.float32)
            yaw_rad, pitch_rad = (
                np.radians(np.asarray(self.yaw[tested], np.float64)),
                np.radians(np.asarray(self.pitch[tested], np.float64)),
            )
            view_dir = np.stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1).astype(
                np.float32
            )
            rail_range = float(W_RANGE[RG])
            enemy_pos = np.asarray(s[enemy[tested], :3], np.float32)
            box_top = np.where(self.duck[enemy[tested]], TOP_DUCK, TOP)
            box_hit = self._seg_box(eye[tested], eye[tested] + view_dir * rail_range, enemy_pos, box_top)
            if box_hit.any():
                box_seat = tested[box_hit]
                wall_fraction = self.w.rays_each(eye[box_seat], view_dir[box_hit][:, None, :], rail_range, mask=self.sight)[:, 0]
                line_end = eye[box_seat] + view_dir[box_hit] * rail_range * wall_fraction[:, None]
                self.rw_hit[box_seat] = self._seg_box(eye[box_seat], line_end, enemy_pos[box_hit], box_top[box_hit])
        ending = np.nonzero(window_open & (frame - self.rw_t0 >= window_frames - 1))[0]
        for seat in ending:                                       # (a window ends after its RW_SECS: booked, the seat free for the next)
            band, owns_rail = int(self.rw_band[seat]), int(self.rw_own[seat])
            counters[band, owns_rail, 0] += 1
            counters[band, owns_rail, 1] += float(W_DMG[RG]) * float(self.rw_hit[seat])
            counters[band, owns_rail, 2] += float(self.rw_dmg[seat])
            self.rw_t0[seat] = -1

    # ---------------------------------------------------------------- whole games and late rounds (GAME_P, LATE_P, WIN_PAY)
    # ---------------------------------------------------------------- the pay split by term (PAY_SPLIT; record only)
    def _pt_begin(self):
        """(PAY_SPLIT) the frame's books: per player and term, the pay booked so far; the reward at the last mark"""
        if not PAY_SPLIT:
            return
        n = self.n
        self.pt = np.zeros((n, len(PAY_TERMS)), np.float64)
        self.pt_sub = np.zeros(n, np.float64)               # booked by name since the last mark
        self.pt_last = np.zeros(n, np.float64)
        g_ = self._others_arr().shape[1] + 1
        self.pt_gm = (self.game[np.arange(n) // g_] > 0) if GAME_ON else np.zeros(n, bool)

    def _ps(self, name, reward):
        """(PAY_SPLIT) a mark: what the reward gained since the last one, less what was booked by name, goes to `name`"""
        if not PAY_SPLIT:
            return
        r_ = np.asarray(reward[:self.n], np.float64)
        self.pt[:, PT_IX[name]] += r_ - self.pt_last - self.pt_sub
        self.pt_last = r_.copy()
        self.pt_sub[:] = 0.0

    def _pt(self, name, idx, val):
        """(PAY_SPLIT) a pay booked where it is paid: players idx (an index or an array), value(s) val"""
        if not PAY_SPLIT:
            return
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        val = np.broadcast_to(np.asarray(val, np.float64), idx.shape)
        np.add.at(self.pt[:, PT_IX[name]], idx, val)
        np.add.at(self.pt_sub, idx, val)

    def _pt_end(self, info):
        """(PAY_SPLIT) the frame's split into info and the counters (his counted seats)"""
        if not PAY_SPLIT:
            return
        info["pay_terms"] = self.pt.astype(np.float32)
        P_ = self.stats.get("pay_terms")
        if P_ is None:
            P_ = self.stats["pay_terms"] = np.zeros((3, len(PAY_TERMS)))
        c_ = self._counted(np.arange(self.n)) & (self.script[:self.n] == 0)
        P_[0] += self.pt[c_].sum(0)
        P_[1] += self.pt[c_ & self.pt_gm].sum(0)
        P_[2] += np.abs(self.pt[c_]).sum(0)

    def _wb_on(self):
        """(WIN_W / FADE_V) is the blend on in this frame's games?"""
        if not (GAME_ON and (WIN_W > 0 or FADE_V > 0 or WIN_ADD > 0)):
            return False
        if self.wb_tab is None:
            raise RuntimeError("WIN_W / FADE_V: no win_chance.json (or no whole games: GAME_P / LATE_P)")
        return True

    def item_race(self, idx):
        """(1.9a, JUDGE_ITEMS; the self-play rows of tools/run/ws_eval.py) the next mega's and red armor's race for players idx, the
        truth: -> dict(present [k, 2] the map has it, tsp [k, 2] seconds until it is back (0: up), walk [k, 2] his seconds of walking
        to it on the route field (dead: his respawn's wait + the judge's dead_walk; no way: 60), took [k, 2] how many he has
        taken). A read: nothing changes"""
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        k = len(idx)
        g_ = self._others_arr().shape[1] + 1
        m = idx // g_
        far_ = float(self.ji_P.get("far", 60.0)) if self.ji_P is not None else 60.0
        dw_ = float(self.ji_P.get("dead_walk", 8.0)) if self.ji_P is not None else 8.0
        pres, tsp, walk = np.zeros((k, 2), bool), np.zeros((k, 2), np.float64), np.full((k, 2), far_, np.float64)
        R = self.route                                   # (his seconds to it on the route field: the way he would take, its jumps, pads and
        nh = R.locate(self.state[idx, :3].astype(np.float32)) if R is not None else None    # teleporters in it; R.T)
        for j_, (lab_, it_) in enumerate(zip(("MH", "RA"), self.big_ids)):
            if it_ < 0:
                continue
            pres[:, j_] = True
            tsp[:, j_] = np.where(self.item_up[m, it_], 0.0, self.item_t[m, it_])
            if nh is not None and lab_ in self.route_goal:
                wt_ = np.asarray(R.T[self.route_goal.index(lab_), nh], np.float64)
                walk[:, j_] = np.where(wt_ < 1e4, np.minimum(wt_, far_), far_)
        dead_ = (self.hp[idx] <= 0) | (self.rsp_wait[idx] > 0)
        walk = np.where(dead_[:, None], np.minimum(np.asarray(self.rsp_wait[idx], np.float64)[:, None] + dw_, far_), walk)
        return dict(present=pres, tsp=tsp, walk=walk, took=np.asarray(self.race_n[idx]).copy())

    def _wb_items_off(self, m, left):
        """(1.9a, JUDGE_ITEMS) the items' part of the head's chance for the first seat of matches m: the judge with the items' race
        less the judge without it (the same stacks, weapons, lead and time as _wb_chance)"""
        import win_judge as wj_
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = m * g_, m * g_ + 1
        d_ = (self.frags_r[a_] - self.frags_r[b_]).astype(np.float64)
        left = np.maximum(np.broadcast_to(np.asarray(left, np.float64), m.shape), 0.0)
        dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
        w_ = lambda i_: np.where(dead_[i_][:, None], 0.0, self.has[i_][:, [RL, LG, RG]].astype(np.float64))     # noqa: E731
        hp_, ar_ = np.asarray(self.hp, np.float64), np.asarray(self.armor, np.float64)
        p1_ = wj_.chance_items(self.wb_judge, self.ji_P, d_, left, hp_[a_], ar_[a_], dead_[a_], w_(a_), hp_[b_], ar_[b_], dead_[b_], w_(b_),
                               self.item_race(a_), self.item_race(b_))
        p0_ = wj_.chance(self.wb_judge, d_, left, wj_.parts(hp_[a_], ar_[a_], dead_[a_]), w_(a_), wj_.parts(hp_[b_], ar_[b_], dead_[b_]), w_(b_))
        return p1_ - p0_

    def _wb_chance(self, m, left):
        """(WIN_W) the blend's chance for the first seat of matches m with `left` seconds to play: the judge's (WIN_JUDGE), else
        W(lead, left) of win_chance.json"""
        m = np.atleast_1d(np.asarray(m, np.int64))
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = m * g_, m * g_ + 1
        d_ = (self.frags_r[a_] - self.frags_r[b_]).astype(np.float64)
        left = np.broadcast_to(np.asarray(left, np.float64), m.shape)
        if self.wb_judge is not None:                        # (WIN_JUDGE) the judge's chance in the table's place
            import win_judge as wj_
            dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
            st_ = lambda i_: (wj_.parts(self.hp[i_], self.armor[i_], dead_[i_]),                             # noqa: E731
                              np.where(dead_[i_][:, None], 0.0, self.has[i_][:, [RL, LG, RG]].astype(np.float64)))
            (ea_, wa_), (eb_, wb_) = st_(a_), st_(b_)
            return wj_.chance(self.wb_judge, d_, np.maximum(left, 0.0), ea_, wa_, eb_, wb_)
        W_ = self._win_p(d_, left, tab=self.wb_tab)
        return W_

    def _wsh_start(self, m, left):
        """(WIN_SHAPE_K) a game begins in match m with `left` seconds to play: its PSI there (with the start's stacks), or
        nothing kept with the shaping off"""
        self.wsh_prev[m] = np.nan

    def _wsh_cut(self, m):
        """(WIN_SHAPE_K) match m's round ends here with its game not played to its end: the end is terminal, so its PSI is 0
        there and this frame's shaping is k x (0 - PSI before), not k x (g PSI now - PSI before): take g k PSI now back"""
        return
        g_ = self._others_arr().shape[1] + 1
        c_ = WIN_SHAPE_K * WIN_SHAPE_G * float(self.wsh_now[m])
        a_, b_ = m * g_, m * g_ + 1
        self.wsh_pay[a_] -= c_                               # (paid after the blend with the frame's shaping)
        self.wsh_pay[b_] += c_
        S_ = self.stats.get("win_shape")
        if S_ is not None and c_ != 0.0:
            for q_, x_ in ((a_, -c_), (b_, c_)):
                if self._counted(np.array([q_]))[0] and self.script[q_] == 0:
                    S_ += (0.0, x_, abs(x_), x_, 1.0)
        self.wsh_now[m] = np.nan

    def _wb_blend(self, reward, info):
        """(WIN_W / FADE_V) the frame's pay in the games cut into combat, win and other and paid by the blend (see WIN_W)"""
        gm = self.wb_gm
        on = self._wb_on()
        WB = self.stats.get("win_blend")
        if not gm.any() or WB is None:
            return
        r64 = np.asarray(reward, np.float64)
        oth = r64 - self.wb_cb
        new = r64
        if on:
            w_, v_, g_ = float(WIN_W), float(FADE_V), float(WIN_GAIN)
            paid_ = (w_ * g_ + float(WIN_ADD)) * (self.wh_raw if (JUDGE_PAY and self.ji_P is not None) else self.wb_raw)   # (2.2b, JUDGE_PAY: the judge with the items)
            new = np.where(gm, (1.0 - v_) * oth + (1.0 - w_) * self.wb_cb + paid_, r64)
            reward[gm] = new[gm]
            if v_ > 0 or False:                           # (WIN_LONG) the win part into r_long too
                rl_ = np.asarray(self.r_long[gm], np.float64) * (1.0 - v_) + (0.0)
                self.r_long[gm] = rl_.astype(self.r_long.dtype)
            info["win_blend"] = _stack([self.wb_raw, self.wb_cb, np.where(gm, paid_, 0.0)], 1).astype(np.float32)
            if PAY_SPLIT:                                    # the terms scaled with the pay they stand for
                cb_ix = [PT_IX[k_] for k_ in ("frag", "death", "dmg_dealt", "dmg_taken")]
                sc_ = np.full(len(PAY_TERMS), 1.0 - v_)
                sc_[cb_ix] = 1.0 - w_
                sc_[PT_IX["win_part"]] = 0.0
                self.pt[gm] *= sc_
                self.pt[gm, PT_IX["win_part"]] = paid_[gm]
        c_ = gm & self._counted(np.arange(self.n)) & (self.script[:self.n] == 0)
        WB += (float(c_.sum()), float(self.wb_raw[c_].sum()), float(np.abs(self.wb_raw[c_]).sum()), float(self.wb_cb[c_].sum()),
               float(np.abs(self.wb_cb[c_]).sum()), float(np.abs(oth[c_]).sum()), float(np.abs(np.asarray(new)[c_]).sum()),
               float(c_.sum()) if on else 0.0)

    def _win_p(self, d, left, tab=None):
        """the chance of winning the game for a player d frags ahead with `left` seconds to play (win_chance.json: a
        straight line between its time steps; a lead beyond the table counts as its last column)"""
        p, step, D = self.win_tab if tab is None else tab
        x = _clip(np.asarray(left, np.float64) / step, 0.0, p.shape[0] - 1.0)
        i0 = np.minimum(x.astype(np.int64), p.shape[0] - 2)
        f = x - i0
        j = (_clip(np.rint(np.asarray(d, np.float64)), -D, D) + D).astype(np.int64)
        return p[i0, j] * (1.0 - f) + p[i0 + 1, j] * f

    def _wb_result(self, m):
        """(WIN_END) a game that really ended (at its limit) pays its result: scale x (result - the chance paid up to now) to
        seat a, the minus to seat b, on this frame (the blend pays wb_raw after the ends)"""
        if self.g_tick[m] < GAME_FRAMES:
            return
        q = self._seats(m)
        a_, b_ = int(q[0]), int(q[1])
        d = float(self.frags_r[a_] - self.frags_r[b_])
        res = 1.0 if d > 0 else (0.0 if d < 0 else 0.5)
        y = self.wb_scale * (res - float(self.wb_p[m]))
        self.wb_raw[a_] += y
        self.wb_raw[b_] -= y
        if self.ji_P is not None and self.wb_judge is not None:    # (1.9a) the head's: the result less its chance with the items' part
            yh_ = y - self.wb_scale * float(self.wh_off[m])
            self.wh_raw[a_] += yh_
            self.wh_raw[b_] -= yh_
            self.wh_off[m], self.wh_tick[m] = 0.0, -10
        self.wb_p[m] = res
        self.stats["win_end"] += (1.0, abs(y), float(abs(y) > 0.1 * self.wb_scale))

    def _big_seq(self, i, b_, had):
        """(BIG_PICK_SEQ) player i picks up the big weapon b_ (0 rocket launcher, 1 lightning gun, 2 railgun; had: he held
        it before the pickup): the pay by order, and the weapon marked as got this life"""
        st = self.stats.get("big_seq")
        if st is None:                                       # (also when turned on by live.json in a running simulator)
            st = self.stats["big_seq"] = np.zeros(6)
        own_ = self.big_got[i] | self.has[i, [RL, LG, RG]]
        own_[b_] = self.big_got[i, b_] or had
        self.big_got[i, b_] = True
        if own_[b_]:
            return 0.0
        k_ = int(own_.sum())                                 # the big ones he had before: 0 = this is his first
        p_ = float(BIG_PICK_SEQ[k_]) if k_ < len(BIG_PICK_SEQ) else 0.0
        st[k_] += 1
        st[3 + k_] += p_
        return p_

    def _step_costs_sounds_and_counters(self, rec):
        """The pay begins (the jerk cost, the books); the sound clocks; jumps and teleports heard; the speed history; this
        frame's fall damage worked out; the weapon-switch and blind-fire costs; the frame's counters; the movement rounds' pay.
        Reads from the step's record: fire, jerk, n_seats, policy, seat_kind, state, state_before, switched, waiting, walk, way_left
        Hands on: fall_dmg, fallers, pay_game, reward, way_left
        Changes on the game: pain_t, phi, r_long, shot_t, snd_t, sp_hist, stats, trail_t, wb_cb"""
        rec.reward = -JERK_COST * COST_JERK_W * rec.jerk.astype(np.float32)
        self._pt_begin()
        self._ps("jerk", rec.reward)
        self._wb_on()                    # (WIN_W / FADE_V) the answer is not used; the call stays: it raises when the blend has no table
        self.wb_cb[:] = 0.0
        # the game's part of this frame's pay (see r_long in _setup_pay_parts_and_first_spawns)
        self.r_long = rec.pay_game = np.zeros(rec.n_seats, np.float32)
        self.snd_t += DT
        self.shot_t += DT
        self.pain_t += DT
        self.trail_t += DT
        self._hear(2, np.nonzero((rec.state_before[:, 6] > 0.5) & (rec.state[:, 6] < 0.5) & (rec.state[:, 5] > 100))[0])      # jumps
        self._hear(3, np.nonzero(_norm(rec.state[:, :3] - rec.state_before[:, :3], axis=1) > 200)[0])       # teleports
        self.sp_hist = np.roll(self.sp_hist, 1, 1)
        self.sp_hist[:, 0] = np.hypot(rec.state_before[:, 3], rec.state_before[:, 4])
        # fall damage (Quake 3 rule: from the speed of the landing)
        landed = (rec.state_before[:, 6] < 0.5) & (rec.state[:, 6] > 0.5)
        fall_delta = rec.state_before[:, 5] ** 2 * 0.0001
        fall_delta = np.where(self.duck, fall_delta * 2.0, fall_delta)
        rec.fall_dmg = np.where(
            landed & (rec.state_before[:, 5] < 0), np.where(fall_delta > FALL_FAR, 10.0, np.where(fall_delta > FALL_MED, 5.0, 0.0)), 0.0
        )
        if rec.waiting is not None:                                 # (RESPAWN_QL) a body waiting to respawn takes no fall damage
            rec.fall_dmg = np.where(rec.waiting, 0.0, rec.fall_dmg)
        rec.fallers = np.nonzero(rec.fall_dmg > 0)[0]
        rec.reward -= SWITCH_COST * COST_FIRE_W * rec.switched
        # his weapon switches, counted whatever the switch cost is (FADE_V takes it to 0)
        self.stats["w_switch"] = self.stats.get("w_switch", 0.0) + float(np.sum(np.asarray(rec.switched) * (self.script == 0)))
        self._ps("weapon_switch", rec.reward)
        self._ps("hop", rec.reward)
        blind = rec.fire & (self.seen_t > 1.0) & (rec.seat_kind != MOVE)
        if BLIND_RULE:                                       # (rockets by where they land, below; plasma and grenades free)
            billed = blind & np.isin(self.weapon, (MG, SG, LG, RG, HMG))
            prefire_seats = np.nonzero(billed & (self.seen_t <= PREFIRE_T))[0]
            if len(prefire_seats):                                     # pre-fire: the crosshair on where the enemy must be by now
                yaw_rad, pitch_rad = np.radians(self.yaw[prefire_seats]), np.radians(self.pitch[prefire_seats])
                view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
                to_belief = (
                    self.known[prefire_seats]
                    + self.last_vel[prefire_seats] * np.minimum(self.seen_t[prefire_seats], 1.0)[:, None]
                    + np.array([0, 0, 4.0], np.float32)
                    - self._eye(rec.state)[prefire_seats]
                )
                brain_place = self._blind_src(prefire_seats) if BLIND_BRAIN else None      # (BLIND_BRAIN) a life on the brain: its place
                if brain_place is not None:
                    to_belief = np.where(
                        brain_place[0][:, None],
                        brain_place[1] + np.array([0, 0, 4.0], np.float32) - self._eye(rec.state)[prefire_seats],
                        to_belief,
                    )
                along = (to_belief * view_dir).sum(1)
                on_line = (along > 0) & (_norm(to_belief - along[:, None] * view_dir, axis=1) <= PREFIRE_R)
                if brain_place is not None:                          # (... with no answer there: no exemption)
                    on_line &= ~(brain_place[0] & ~brain_place[2])
                billed[prefire_seats[on_line]] = False
                self.stats["prefire_frames"] += int(on_line.sum())
            rec.reward -= BLIND_FIRE_W * BLIND_FIRE_COST * billed
            self.stats["blind_bill"] += int(billed.sum())
        else:
            rec.reward -= BLIND_FIRE_W * BLIND_FIRE_COST * blind
        self._ps("blind_fire", rec.reward)
        fight = rec.policy & (rec.seat_kind != MOVE)
        on_legs, alive_policy = self.legs_on, rec.policy & (self.hp > 0)
        in_game = alive_policy & (rec.seat_kind == NORMAL) & (self.run_k < 0)
        speed_before = np.hypot(rec.state_before[:, 3], rec.state_before[:, 4])
        self.stats["legs"] += np.array(
            [
                on_legs.sum(),
                (on_legs & np.asarray(self.visible, bool)).sum(),
                (self.legs & ~on_legs & ~self.legs_wh).sum(),
                alive_policy.sum(),
                (on_legs & in_game).sum(),
                in_game.sum(),
                speed_before[on_legs].sum(),
                speed_before[alive_policy & ~on_legs].sum(),
            ],
            np.float64,
        )
        if LEGS_LAB:
            self._legs_count(speed_before)
        self.stats["switches"] += int((rec.switched & fight).sum())
        self.stats["hand_w"] += np.bincount(self.weapon[fight & (self.hp > 0)], minlength=NW)
        self.stats["hand_g"] += np.bincount(self.weapon[fight & (rec.seat_kind == NORMAL) & (self.hp > 0)], minlength=NW)
        self.stats["blind_w"] += np.bincount(self.weapon[blind & fight], minlength=NW)
        self.stats["fire_frames"] += int((rec.fire & fight).sum())
        self.stats["blind_frames"] += int((blind & fight).sum())
        self.stats["play_frames"] += int(fight.sum())
        self.stats["duck_frames"] += int((self.duck & fight).sum())
        self.stats["walk_frames"] += int((rec.walk & fight).sum())
        self.stats["bot_frames"] += int((self.script >= 2).sum())
        np.add.at(self.stats["vs_persona"][2], self.sc_persona[self.script >= 2], 1)
        self.stats["aim_round_frames"] += int((rec.policy & (rec.seat_kind == AIM)).sum())
        # movement rounds: reward = seconds gained toward the goal (nav-graph time), like movement_env
        move_seats = np.nonzero(self.goal >= 0)[0]
        if len(move_seats):
            rec.way_left, _ = self.field.potential(self.goal[move_seats], rec.state[move_seats, :3])
            rec.reward[move_seats] += MOVE_SCALE * (_clip(self.phi[move_seats] - rec.way_left, -0.5, 0.5) - DT)
            rec.pay_game[move_seats] += MOVE_SCALE * (_clip(self.phi[move_seats] - rec.way_left, -0.5, 0.5) - DT)
            self.phi[move_seats] = rec.way_left
            goal_pos = self.field.goals[self.goal[move_seats]]
            arrived = (np.hypot(goal_pos[:, 0] - rec.state[move_seats, 0], goal_pos[:, 1] - rec.state[move_seats, 1]) < 40) & (
                np.abs(goal_pos[:, 2] - rec.state[move_seats, 2]) < 64
            )
            speed_now = np.hypot(rec.state[move_seats, 3], rec.state[move_seats, 4])
            self.stats["move_frames"] += len(move_seats)
            self.stats["move_speed"] += float(speed_now.sum())
            self.stats["move_fast"] += int(((speed_now > 330) & (rec.state[move_seats, 6] < 0.5)).sum())
            for seat, speed_ups in zip(move_seats[arrived], speed_now[arrived]):
                rec.reward[seat] += MOVE_ARRIVE * (0.5 + min(1.5, float(speed_ups) / 320.0))   # arriving fast is worth more
                rec.pay_game[seat] += MOVE_ARRIVE * (0.5 + min(1.5, float(speed_ups) / 320.0))
                self.stats["move_arrive"] += 1
                self._new_goal(int(seat))
        self._ps("move_round", rec.reward)
        self.stats["jerk"] += float(rec.jerk.sum())

    def _step_damage_pay(self, rec):
        """Damage dealt and taken this frame: the dodge's fire marks, pain sounds heard, the damage per member of the group, the
        damage pay, near misses, the contest, the rail and high-hit pays, flinch, the hit feedback, the keep choice's clocks.
        Reads from the step's record: damage_book, fall_dmg, n_seats, pay_game, reward, seat_ids, shots_out, shots_weapon, state
        Hands on: attacker, kill_weapon, reward
        Changes on the game: dg_fire, dg_fire_lg, dg_lghit, dmg_life, dmg_on, fb, flinch, khit_t, out_qt, pain_b, pain_src, pain_t,
            percept, slot, soak, stats, wb_cb"""
        dmg_taken, rec.attacker, rec.kill_weapon = rec.damage_book["dmg_taken"], rec.damage_book["attacker"], rec.damage_book["kill_w"]
        firing = np.asarray(rec.shots_out, bool)[:rec.n_seats]
        fire_weapon = np.asarray(rec.shots_weapon)[:rec.n_seats]
        self.dg_fire = firing & ((fire_weapon == LG) | (fire_weapon == RG))
        self.dg_fire_lg = firing & (fire_weapon == LG)
        self.dg_lghit = np.zeros(rec.n_seats, np.float32)
        for victim in rec.damage_book.get("dg_lg", ()):
            self.dg_lghit[victim] += 1.0
        hurt =np.nonzero((dmg_taken > 0) & (self.hp > 0))[0]              # pain sounds: the others hear them within earshot
        if len(hurt):
            listeners = self.others[hurt].reshape(-1)
            hurt = np.repeat(hurt, self.G - 1)
            in_earshot = _norm(rec.state[hurt, :3] - rec.state[listeners, :3], axis=1) < self._evt_reach(listeners)
            in_earshot &= self._hear_ok(listeners, hurt)
            self.pain_t[listeners[in_earshot]] = 0.0
            self.pain_src[listeners[in_earshot]] = hurt[in_earshot]
            self.pain_b[listeners[in_earshot]] = np.minimum(3, (self.hp[hurt[in_earshot]] // 25).astype(np.int64))
        dealt_to = np.zeros((rec.n_seats, self.G), np.float32)         # per attacker and member of the group (see _book)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            dealt_to[dealer, self.slot[victim]] += dmg
        dealt = dealt_to.sum(1)
        self.dmg_on += dealt_to
        # a hit is felt from the attacker's side
        hit_from = np.where((rec.attacker >= 0) & (rec.attacker != rec.seat_ids), rec.attacker, self.foe)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            if dealer != victim and self.hp[victim] > 0:
                self.note_dealt(dealer, victim, dmg)
        # who stood higher at each hit; with HIGH_PAY what that adds for the two
        high_hits = self._high(rec.damage_book["by"], rec.state, rec.n_seats)
        taken = dmg_taken + rec.fall_dmg                            # from the opponent, own splash and falls alike
        self.stats["soak"] += float(self.soak[self.script == 0].sum())
        self.soak[:] = 0.0
        if DMG_ENEMY_ONLY:                                   # (the weight on an enemy's damage; his own splash, falls and hazards at full cost)
            taken_cost = np.asarray(taken, np.float64) - (1.0 - self.dmg_taken_w) * np.asarray(rec.damage_book["dmg_enemy"], np.float64)
            rec.reward += (self.dmg_reward * (np.asarray(dealt, np.float64) - taken_cost)).astype(np.float32)
            self.wb_cb += self.dmg_reward * (np.asarray(dealt, np.float64) - taken_cost)
            if PAY_SPLIT:
                self._pt("dmg_dealt", rec.seat_ids, self.dmg_reward * dealt)
                self._pt("dmg_taken", rec.seat_ids, -self.dmg_reward * taken_cost)
        else:
            rec.reward += self.dmg_reward * (dealt - self.dmg_taken_w * taken)   # damage taken against damage dealt
            self.wb_cb += self.dmg_reward * (np.asarray(dealt, np.float64) - self.dmg_taken_w * np.asarray(taken, np.float64))   # (WIN_W: combat)
            if PAY_SPLIT:
                self._pt("dmg_dealt", rec.seat_ids, self.dmg_reward * dealt)
                self._pt("dmg_taken", rec.seat_ids, -self.dmg_reward * self.dmg_taken_w * np.asarray(taken, np.float64))
        if NEAR_MISS:                                        # the near misses of this frame: paid to the shooter, charged to the enemy (never in dealt)
            rec.reward += self.nm_pay[:len(rec.reward)].astype(rec.reward.dtype)
            self._pt("near_miss", rec.seat_ids, self.nm_pay[:len(rec.seat_ids)])
        if CONTEST:                                          # the contest pay's rings and marks; the pay by the second
            self._cb_frame(rec.state, rec.damage_book, rec.reward, rec.pay_game)
        if RAIL_WOULD:                                       # what a rail would have dealt against what he dealt (a log line only)
            self._rw_frame(rec.state, rec.damage_book)
        if high_hits is not None:                            # (HIGH_PAY) a hit from above is worth more to both, one from below less
            rec.reward += self.dmg_reward * (high_hits[0] - self.dmg_taken_w * high_hits[1])
        self._ps("high", rec.reward)
        # (RAIL_FAR_PAY) the long rail's pay (switch on) and its counters (always)
        self._rail(rec.state, rec.damage_book, rec.shots_out, rec.shots_weapon, rec.reward)
        self._ps("rail", rec.reward)
        self._ps("style", rec.reward)
        self.dmg_life += dealt
        hit_by_enemy = (rec.attacker >= 0) & (rec.attacker != rec.seat_ids) & (dmg_taken > 0)
        if self.flinch_on and hit_by_enemy.any():                  # a hit throws the aim off at once, and for a moment after
            flinch_max = self._sa("FLINCH_MAX")
            flinch_add = np.minimum(flinch_max, self._sa("FLINCH_PER_DMG") * dmg_taken) * hit_by_enemy * (self.script == 0)
            self.flinch = np.minimum(flinch_max, self.flinch + flinch_add).astype(np.float32)
            aim_flinch = self._sa("AIM2_FLINCH")
            if np.ndim(aim_flinch):                                 # (one a seat) the kick for the seats without AIM2_FLINCH
                self.percept = (self.percept + (flinch_add * (aim_flinch <= 0))[:, None] * self.rng.normal(0, 1, (rec.n_seats, 2))).astype(
                    np.float32
                )
            elif not aim_flinch:                                    # (AIM2_FLINCH: the sustained error only)
                self.percept = (self.percept + flinch_add[:, None] * self.rng.normal(0, 1, (rec.n_seats, 2))).astype(np.float32)
        hit_angle_rad = np.arctan2(rec.state[hit_from, 1] - rec.state[:, 1], rec.state[hit_from, 0] - rec.state[:, 0]) - np.radians(
            self.yaw
        )
        self.fb = _stack(
            [
                np.minimum(dealt / 100.0, 2.0),
                np.minimum(dmg_taken / 100.0, 2.0),
                np.sin(hit_angle_rad) * hit_by_enemy,
                np.cos(hit_angle_rad) * hit_by_enemy,
            ],
            1,
        ).astype(np.float32)
        hit_unseen = hit_by_enemy[:self.n] & ~np.asarray(self.visible, bool)[:self.n]    # (the keep choice's clock) hit, the enemy out of view
        self.khit_t = np.where(hit_unseen, 0.0, np.minimum(self.khit_t[:self.n] + DT, 99.0)).astype(np.float32)
        dealt_any = np.zeros(rec.n_seats, bool)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            if dealer != victim and dmg > 0:
                dealt_any[dealer] = True
        engaged = (dealt_any | hit_by_enemy | np.asarray(self.visible, bool)[:rec.n_seats])[:self.n]
        self.out_qt = np.where(engaged, 0.0, np.minimum(self.out_qt[:self.n] + DT, 99.0)).astype(np.float32)

    def _step_item_decay_and_seek(self, rec):
        """Health and armor above 100 tick down (ITEM_DECAY charges back what was paid above 100), and the item-seek pay.
        Reads from the step's record: n_seats, pay_game, reward, state, way_gained, way_left
        Hands on: pay_game, reward, way_gained, way_left
        Changes on the game: armor, hp, pt_bal, seek_phi, stats"""
        if ITEM_DECAY > 0 and self.pt_bal is not None and len(self.pt_bal) == self.n:
            # (ITEM_DECAY) the tick-down above 100 charges back what was paid above 100 (not the spawn's 125, not what damage took
            # first); the enemy gains it
            n_seats = self.n
            stack = np.stack([self.hp[:n_seats], self.armor[:n_seats]], 1).astype(np.float64)
            self.pt_bal = np.minimum(self.pt_bal, np.maximum(0.0, stack - 100.0))
            decay = np.minimum(np.clip(stack - 100.0, 0.0, DT), self.pt_bal)
            self.pt_bal -= decay
            decayed = decay.sum(1)
            decayed *= (self.run_k[:n_seats] < 0) & ~np.asarray(self.jrun[:n_seats], bool)
            if decayed.any():
                group_size = self._others_arr().shape[1] + 1
                charge = ITEM_DECAY * min(1.0, ITEM_PT_MIX) * decayed
                # each mate gains it all, as the pickups' zero-sum
                given_back = np.repeat(charge.reshape(-1, group_size).sum(1), group_size) - charge
                rec.reward[:n_seats] += given_back - charge
                rec.pay_game[:n_seats] += given_back - charge
                self.stats["item_pt"][2] += float(decayed.sum())
                if PAY_SPLIT:
                    self._pt("item_decay", np.arange(n_seats), given_back - charge)
        self.hp = np.where(self.hp > 100, np.maximum(100.0, self.hp - DT), self.hp)
        self.armor = np.where(self.armor > 100, np.maximum(100.0, self.armor - DT), self.armor)
        if self.item_seek > 0 and self.route is not None:
            # Going for the items pays as he goes: seconds of travel gained toward the nearest big item that is lying
            # there and that he can use (mega below 200 health, red armor below 200 armor, a weapon he does not have).
            # Only steady movement counts: a jump in the figure (item taken, death, teleporter) pays nothing.
            route = self.route
            node = route.locate(rec.state[:, :3])
            off_node_s = _norm(route.nodes[node] - rec.state[:, :3], axis=1) / 320.0
            item_up = self.item_up[np.arange(rec.n_seats) // (self._others_arr().shape[1] + 1)]
            rec.way_left = np.full(rec.n_seats, 15.0, np.float32)
            for goal, label in enumerate(self.route_goal):
                usable = item_up[:, self.route_item[goal]] & (
                    (self.hp < 200)
                    if label == "MH"
                    else (self.armor < 200) if label == "RA" else ~self.has[:, WEAPONS.index(label.lower())]
                )
                rec.way_left = np.where(usable, np.minimum(rec.way_left, route.T[goal, node] + off_node_s), rec.way_left)
            rec.way_gained = self.seek_phi - rec.way_left
            rec.reward += self.item_seek * np.where(np.abs(rec.way_gained) < 0.4, rec.way_gained, 0.0) * (self.script == 0) * (self.hp > 0)
            rec.pay_game += (
                self.item_seek * np.where(np.abs(rec.way_gained) < 0.4, rec.way_gained, 0.0) * (self.script == 0) * (self.hp > 0)
            )
            self.seek_phi = rec.way_left.astype(np.float32)
        self._ps("item_seek", rec.reward)

    def _step_stack_and_drops(self, rec):
        """The pay for the stack he keeps, the dropped weapons, the win shadow's flat frags cleared.
        Reads from the step's record: pay_game, reward, seat_kind
        Hands on: reward
        Changes on the game: bare_t, stats, ws_flat"""
        pay_game = rec.pay_game
        self._ps("stack_diff", rec.reward)
        if STACK_PAY or STACK_WPN or STACK_BARE or STACK_LOW:   # pay for the stack he keeps (see STACK_PAY)
            paid = (rec.seat_kind == NORMAL) & (self.hp > 0) & (self.script == 0) & (self.run_k < 0)
            big_weapons = self.has[:, [RL, LG, RG]].sum(1)
            stack_over = (_clip(self.hp - 100.0, 0.0, 100.0) + _clip(self.armor, 0.0, 100.0)) / 200.0
            if getattr(self, "bare_t", None) is None or len(self.bare_t) != len(self.hp):
                self.bare_t = np.zeros(len(self.hp), np.float32)       # seconds of this life without a big weapon
            self.bare_t = np.where(paid & (big_weapons == 0), self.bare_t + DT, 0.0).astype(np.float32)
            low = _clip((STACK_LOW_AT - (self.hp + self.armor)) / STACK_LOW_AT, 0.0, 1.0)
            stack_pay = (
                STACK_PAY * stack_over
                + STACK_WPN * big_weapons / 3.0
                - STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP)
                - STACK_LOW * low
            ) * (DT / 60.0)
            rec.reward += np.where(paid, stack_pay, 0.0)
            pay_game += np.where(paid, stack_pay, 0.0)
            self.stats["stack_frames"] += int(paid.sum())
            self.stats["stack_over"] += float(stack_over[paid].sum())
            self.stats["stack_big"] += float(big_weapons[paid].sum())
            self.stats["stack_bare"] += int((paid & (big_weapons == 0)).sum())
            self.stats["stack_low"] += int((paid & (low > 0)).sum())
            self.stats["stack_cost"] += (
                float((STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP) + STACK_LOW * low)[paid].sum()) * DT / 60.0
            )
        self._ps("stack_keep", rec.reward)
        if (self.drop_w >= 0).any():                         # weapons that dead players left
            self._drops_step(rec.reward)
        self._ps("drops", rec.reward)
        self._ps("know", rec.reward)
        if WIN_SHADOW:
            self.ws_flat[:] = 0.0
