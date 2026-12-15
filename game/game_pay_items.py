"""Pay helpers for item contest and big-item sequences."""
from game_base3 import *  # noqa: F401,F403


class GamePayItemsPart:
    """Item contest bookkeeping and big-item pickup sequences."""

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
        pay_ = 0.0                                           # (3.0g H3: ITEM_REWARD's points pay deleted, rule 7)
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

    def _big_seq(self, i, b_, had):
        """(BIG_PICK_SEQ) player i picks up the big weapon b_ (0 rocket launcher, 1 lightning gun, 2 railgun; had: he held
        it before the pickup): the pay, and the weapon marked as got this life. (3.0g H3) The pay is the weapon's worth W for him now
        (_big_worth: the pay by order, or the gift copies' measure where larger); the trip's potential he held for it is taken back
        by _step_trip_pay on this frame, so the trip and its pickup pay W in total"""
        st = self.stats.get("big_seq")
        if st is None:                                       # (also when turned on by live.json in a running simulator)
            st = self.stats["big_seq"] = np.zeros(6)
        own_ = self.big_got[i] | self.has[i, [RL, LG, RG]]
        own_[b_] = self.big_got[i, b_] or had
        self.big_got[i, b_] = True
        if own_[b_]:
            return 0.0
        k_ = int(own_.sum())                                 # the big ones he had before: 0 = this is his first
        p_ = float(self._big_worth(np.array([k_]), b_)[0])
        st[k_] += 1
        st[3 + k_] += p_
        self.trip_pick.append((int(i), int(b_), int(k_), p_))   # (3.0g H3: this frame's pickups, read by _step_trip_pay)
        return p_

    # ---------------------------------------------------------------- (3.0g H3) the pickup pay of a main weapon he lacks spread over its trip
    def _trip_setup(self):
        """(3.0g H3) the trip's state: the potential each seat held last frame for each of the big three (trip_phi [n, 3], in big_got's
        order: rocket launcher, lightning gun, railgun), the trainer's measure of each weapon's worth from the gift copies (trip_meas [3],
        nan: none), this frame's pickups (trip_pick) and each seat's lacked weapon taken this frame (trip_pick_seat [n]: 0 rocket
        launcher, 1 railgun, 2 lightning gun, the price's order, teacher/fill30f.PRICE_W; -1 none)"""
        self.trip_phi = np.zeros((self.n, 3), np.float64)
        self.trip_meas = np.full(3, np.nan, np.float64)
        self.trip_pick = []
        self.trip_pick_seat = np.full(self.n, -1, np.int8)
        self.stats.setdefault("trip", np.zeros((3, len(TRIP_COLS)), np.float64))
        self.stats.setdefault("pad_bel", np.zeros((3, 4), np.float64))

    def set_trip_worth(self, meas):
        """(3.0g H3) the trainer's measure of what the gift copies showed each main weapon to be worth (rocket launcher, railgun, lightning
        gun: the price's order; None or nan: none, the worth is the pay by order), sent each update; kept in big_got's order"""
        m = np.full(3, np.nan, np.float64)
        if meas is not None:
            v = np.asarray(meas, np.float64)
            for j_, w_ in enumerate((RL, RG, LG)):
                m[(RL, LG, RG).index(w_)] = v[j_]
        self.trip_meas = m
        return self.trip_meas.copy()

    def _big_worth(self, k, b_):
        """(3.0g H3) W, big weapon b_'s worth for players who own k [m] of the big three: the larger of its pay by order (BIG_PICK_SEQ[k],
        0 past its end) and the gift copies' measure (trip_meas, capped at BIG_TRIP_CAP; none: the pay by order alone)"""
        k = np.asarray(k, np.int64)
        seq = np.asarray(BIG_PICK_SEQ + (0.0,) * 4, np.float64)[np.minimum(k, len(BIG_PICK_SEQ))]
        m = float(self.trip_meas[b_]) if getattr(self, "trip_meas", None) is not None else float("nan")
        if np.isfinite(m):
            return np.maximum(seq, min(float(BIG_TRIP_CAP), m))
        return seq

    def _trip_chance(self):
        """(3.0g H3) [n, 3] each player's chance to reach the pad of each of the big three first (big_got's order), the judge's chance for
        the mega and the red armor (win_judge.race_p with the items' judge's fit, ji_P), on the truth: his and the enemy's seconds of
        walking on the route field (a dead player: his respawn's wait + the fit's dead_walk; no way: the fit's far), the pad up (0) or its
        seconds until it is back; the best of the weapon's pads; 0 where the map has none or neither player can reach it"""
        import win_judge as wj_
        n = self.n
        out = np.zeros((n, 3), np.float64)
        R = self.route
        if R is None or not self.route_goal:
            return out
        if self.ji_P is None:
            raise ValueError("BIG_PICK_SEQ's trip pay reads the items' judge's chance (JUDGE_ITEMS with WIN_JUDGE): the game has none")
        far_ = float(self.ji_P.get("far", 60.0))
        dw_ = float(self.ji_P.get("dead_walk", 8.0))
        m = np.arange(n) // (self._others_arr().shape[1] + 1)
        en = self._others_arr()[:, 0]
        nh = R.locate(self.state[:, :3].astype(np.float32))
        dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
        for b_, w_ in enumerate((RL, LG, RG)):
            lab_ = WEAPONS[w_].upper()
            for g_, (l_, it_) in enumerate(zip(self.route_goal, self.route_item)):
                if l_ != lab_:
                    continue
                tsp = np.where(self.item_up[m, it_], 0.0, self.item_t[m, it_]).astype(np.float64)
                wt_ = np.asarray(R.T[g_, nh], np.float64)
                walk = np.where(wt_ < 1e4, np.minimum(wt_, far_), far_)
                walk = np.where(dead_, np.minimum(np.asarray(self.rsp_wait, np.float64) + dw_, far_), walk)
                p_ = wj_.race_p(walk, walk[en], tsp, self.ji_P, far_)
                p_ = np.where((walk < far_) | (walk[en] < far_), p_, 0.0)
                out[:, b_] = np.maximum(out[:, b_], p_)
        return out

    def _step_trip_pay(self, rec):
        """(3.0g H3; BIG_PICK_SEQ, BIG_TRIP_CAP: see game_base1_aim) the trip's pay of this frame: for each player and each of the big three
        he does not own in this life, alive in a normal round (not in a run), the potential his chance to reach its pad first x W
        (_trip_chance, _big_worth); a player whose round ended this frame holds 0 (a round's end pays minus what was held; the new round's
        potential is paid from its first frame). Pays the potential's change since the last frame (a pickup's own W is paid by the pickup,
        _big_seq), zero-sum (SMALL_ZERO: the others lose as much); the term "big_trip". Counters stats["trip"] [3, TRIP_COLS] (every seat,
        as big_seq's; the price's order: rocket launcher, railgun, lightning gun) and trip_pick_seat for the trainer's readouts.
        Reads from the step's record: done, pay_game, reward, seat_ids. Changes on the game: stats, trip_phi, trip_pick, trip_pick_seat"""
        n = self.n
        picked = self.trip_pick
        self.trip_pick = []
        self.trip_pick_seat[:] = -1
        if not BIG_PICK_SEQ:
            return
        G_ = self._others_arr().shape[1] + 1
        m = np.arange(n) // G_
        own = self.big_got[:n] | self.has[:n][:, [RL, LG, RG]]
        alive = (self.hp[:n] > 0) & (self.rsp_wait[:n] <= 0)
        live = alive & (self.kind[m] == NORMAL) & (self.run_k[:n] < 0) & ~np.asarray(self.jrun[:n], bool) & ~(rec.done[:n] > 0)
        k = own.sum(1)
        W = np.stack([self._big_worth(k, b_) for b_ in range(3)], 1)
        phi = np.where(live[:, None] & ~own, self._trip_chance() * W, 0.0)
        pay = phi - self.trip_phi
        self.trip_phi = phi
        tot = pay.sum(1)
        if np.any(tot != 0.0):
            rec.reward[:n] += tot
            rec.pay_game[:n] += tot
            self._pt("big_trip", rec.seat_ids, tot)
            if SMALL_ZERO:                                   # (SMALL_ZERO) the others lose as much
                for c_ in range(G_ - 1):
                    o_ = self._others_arr()[:, c_]
                    np.subtract.at(rec.reward, o_, tot)
                    np.subtract.at(rec.pay_game, o_, tot)
                    self._pt("big_trip", o_, -tot)
        st = self.stats["trip"]
        at_pick = np.zeros((n, 3), bool)
        for (i_, b_, k_, p_) in picked:                      # (the readouts: the price's order rocket launcher, railgun, lightning gun)
            j_ = TRIP_ORDER[b_]
            at_pick[i_, b_] = True
            st[j_, 2] += p_ + float(pay[i_, b_])             # (the pickup's frame: W less the potential held before it)
            st[j_, 3] += 1.0
            st[j_, 4 + min(k_, 2)] += 1.0
            st[j_, 7] += p_
            self.trip_pick_seat[i_] = j_
        for b_ in range(3):
            j_ = TRIP_ORDER[b_]
            p_ = np.where(at_pick[:, b_], 0.0, pay[:, b_])
            st[j_, 0] += float(p_[p_ > 0].sum())
            st[j_, 1] += float(p_[p_ < 0].sum())
            lk_ = live & ~own[:, b_]
            st[j_, 8] += float(lk_.sum())
            st[j_, 9] += float(W[lk_, b_].sum())
