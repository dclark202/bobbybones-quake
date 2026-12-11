"""Order table, fight options, and combat-order feature generation."""
from game_base3 import *  # noqa: F401,F403


class OrderTable:
    """The table _order_feat fills, and what every block of it reads: numbers [n, CMB_ROWS, CMB_F], places [n, CMB_ROWS, 3];
    col: the column of each feature (CMB_FEAT); pos, eye: where each seat stands, his eyes; my_node: his walking point;
    belief_node, belief_ok: the walking point of where he believes the enemy, and whether he has a belief; expected_nodes [n, 3],
    expected_ok: the walking points of the enemy's places 1, 2, 4 s ahead (else the belief), and whether he has either; sees,
    walk_s: the order maps' sight and walking seconds between walking points; yaw_cos, yaw_sin: his view's direction."""

    def __init__(self, numbers, places, col, pos, eye, my_node, belief_node, belief_ok, expected_nodes, expected_ok, sees, walk_s, yaw_cos, yaw_sin):
        self.numbers, self.places, self.col, self.pos, self.eye = numbers, places, col, pos, eye
        self.my_node, self.belief_node, self.belief_ok = my_node, belief_node, belief_ok
        self.expected_nodes, self.expected_ok = expected_nodes, expected_ok
        self.sees, self.walk_s, self.yaw_cos, self.yaw_sin = sees, walk_s, yaw_cos, yaw_sin

    def fill(self, first_row, place_pts, nodes, valid, kind, t_me=None):
        """rows first_row.. of every seat: the places place_pts [n, m, 3], their walking points nodes [n, m], valid [n, m], of the
        kind named kind (a column of CMB_FEAT); his seconds to them t_me (None: by the walking map)"""
        numbers, places, col, walk_s, sees = self.numbers, self.places, self.col, self.walk_s, self.sees
        my_node, belief_node, belief_ok, expected_nodes, expected_ok = self.my_node, self.belief_node, self.belief_ok, self.expected_nodes, self.expected_ok
        eye, pos, yaw_cos, yaw_sin = self.eye, self.pos, self.yaw_cos, self.yaw_sin
        n_rows = place_pts.shape[1]
        rows = slice(first_row, first_row + n_rows)
        places[:, rows] = place_pts
        numbers[:, rows, col[kind]] = 1.0
        numbers[:, rows, col["valid"]] = valid
        my_s = walk_s[nodes, my_node[:, None]] if t_me is None else t_me
        enemy_s = np.where(belief_ok[:, None], walk_s[nodes, belief_node[:, None]], 60.0)
        numbers[:, rows, col["t_me"]] = np.clip(my_s / 10.0, 0.0, 2.0) * valid
        numbers[:, rows, col["t_en"]] = np.clip(enemy_s / 10.0, 0.0, 2.0) * valid
        to_place = place_pts - eye[:, None, :]
        numbers[:, rows, col["height"]] = np.clip((place_pts[..., 2] - pos[:, None, 2]) / 200.0, -3.0, 3.0) * valid
        numbers[:, rows, col["range"]] = np.clip(np.linalg.norm(to_place, axis=2) / 1000.0, 0.0, 4.0) * valid
        numbers[:, rows, col["fwd"]] = (
            np.clip((yaw_cos[:, None] * to_place[..., 0] + yaw_sin[:, None] * to_place[..., 1]) / 1000.0, -4.0, 4.0) * valid
        )
        numbers[:, rows, col["left"]] = (
            np.clip((-yaw_sin[:, None] * to_place[..., 0] + yaw_cos[:, None] * to_place[..., 1]) / 1000.0, -4.0, 4.0) * valid
        )
        numbers[:, rows, col["up"]] = np.clip(to_place[..., 2] / 1000.0, -4.0, 4.0) * valid
        for ahead, feature in enumerate(("sees_1", "sees_2", "sees_4")):
            numbers[:, rows, col[feature]] = sees[nodes, expected_nodes[:, ahead, None]] * expected_ok[:, None] * valid
        numbers[:, rows, col["seen_me"]] = sees[nodes, my_node[:, None]] * valid



class GameTargetsFightPart:
    """Fight option filters and order-table feature builders."""

    def _fg_valid(self, fk, fc):
        """(2.2b, FIGHT) a fight option of kind fk [n] and candidate fc [n] is valid now (the last fight_feat()'s numbers; none yet: only
        "at him")"""
        n = len(fk)
        F = self.fg_F
        if F is None or len(F["vh"]) != n:
            return fk == 0
        ar = np.arange(n)
        return np.select([fk == 0, fk == 1, fk == 2, fk == 3], [F["vh"], F["vc"][ar, fc], F["vs"][ar, fc], F["va"]], False)

    def _fg_apply(self, live, changed, fq, fk, fc):
        """(2.2b, FIGHT) the reading's fight options applied: at a reading that counts (live) the option asked (fq) or none; a new option
        (changed) takes its points from the last fight_feat() and starts its trip's "the enemy passed the place" anew"""
        n = self.n
        F = self.fg_F
        self.fgt_k = np.where(live, np.where(fq, fk + 1, 0), self.fgt_k[:n]).astype(np.int64)
        self.fgt_c = np.where(live, np.where(fq, fc, 0), self.fgt_c[:n]).astype(np.int64)
        cm_ = np.select([fk == 1, fk == 2, fk == 3], [5, 4, 3], 0)
        self.cmb_k = np.where(live, np.where(fq, cm_, 0), self.cmb_k[:n]).astype(np.int64)
        on_ = live & changed & fq & (fk > 0)
        if on_.any() and F is not None:
            w_ = np.nonzero(on_)[0]
            c_ = fc[w_]
            k_ = fk[w_]
            self.cmb_frt[w_] = np.where((k_ == 1)[:, None], F["Pc"][w_, c_], np.where((k_ == 2)[:, None], F["Ps"][w_, c_], F["Pa"][w_]))
            self.cmb_flk[w_] = np.where((k_ == 3)[:, None], F["Pa"][w_], F["Pc"][w_, c_])
            self.cmb_fitem[w_] = (k_ == 3) & F["ia"][w_]
        self.fgt_pass = np.where(live & changed, False, self.fgt_pass[:n])
        en_ = self.intent[:n] == EN_INTENT
        self.cmb_k = np.where(en_, self.cmb_k, 0)
        self.fgt_k = np.where(en_, self.fgt_k, 0)
        self.fgt_live = live & fq

    def _fg_note(self):
        """(2.2b, FIGHT; step() after the arrivals) the enemy (the truth) passed the place of a cut off or an angle he is on"""
        n = self.n
        k = self.fgt_k[:n]
        m = (k == 2) | (k == 3)
        if not m.any():
            return
        e_ = self._others_arr()[:n, 0]
        pe_ = self.state[e_, :3]
        sp_ = self.cmb_flk[:n]
        ps_ = m & (np.linalg.norm(pe_[:, :2] - sp_[:, :2], axis=1) < FG_PASS_XY) & (np.abs(pe_[:, 2] - sp_[:, 2]) < FG_PASS_Z) & (self.hp[e_] > 0)
        self.fgt_pass = self.fgt_pass[:n] | ps_

    def fg_state(self):
        """(2.2b, FIGHT) per seat after the step [n, 7] float32: the fight option he is on (0 none, 1 at him, 2 cut off, 3 an angle, 4 back off),
        arrived (intent_arr), the enemy in view, the enemy passed its place, his seconds on the target, alive, the weapon in his hand"""
        n = self.n
        return np.stack([self.fgt_k[:n], self.intent_arr[:n], np.asarray(self.visible, bool)[:n], self.fgt_pass[:n],
                         self.intent_t[:n], self.hp[:n] > 0, self.weapon[:n]], 1).astype(np.float32)

    def fight_feat(self):
        """(2.2b, FIGHT) at a tick's frame, every seat's fight options' candidates and their numbers (order_feat()'s columns, CMB_FEAT) ->
        dict(Xh [n, F] at him (the enemy's row), Xc [n, FG_NC, F] cut off's candidates (the holding places, then the chokepoints: their kind
        read as a holding place; his and the enemy's seconds to the place itself), Xs [n, FG_NC, F] each candidate's standing point for an
        angle, Xa [n, F] back off's best way out, C [n, CMB_CTX] the situation, vh [n], vc, vs [n, FG_NC], va [n] valid; Pc, Ps [n, FG_NC, 3],
        Pa [n, 3] the places, ia [n] back off's place is an item). Kept (fg_F) for the readings' points. Reads only (the readers' counters
        put back)"""
        br_ = self.stats.get("brain_read")
        br_ = None if br_ is None else np.copy(br_)
        try:
            F = self._fight_feat()
        finally:
            if br_ is not None:
                self.stats["brain_read"] = br_
            else:
                self.stats.pop("brain_read", None)
        self.fg_F = F
        return F

    def _fg_rows(self, pts, nodes, valid, pos, eye, nh, nb, bok, npd, pok):
        """(2.2b) order_feat()'s numbers of places pts [n, m, 3] (their walking points nodes [n, m], valid [n, m]) read as holding places"""
        n, m_ = pts.shape[:2]
        X = np.zeros((n, m_, CMB_F), np.float32)
        Fi = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        V, WT = self.om["vis"], self.om["walk"]
        yaw = np.radians(self.yaw[:n])
        cy, sy = np.cos(yaw), np.sin(yaw)
        tm = WT[nodes, nh[:, None]]
        te = np.where(bok[:, None], WT[nodes, nb[:, None]], 60.0)
        d = pts - eye[:, None, :]
        X[..., Fi["k_hold"]] = 1.0
        X[..., Fi["valid"]] = valid
        X[..., Fi["t_me"]] = np.clip(tm / 10.0, 0.0, 2.0) * valid
        X[..., Fi["t_en"]] = np.clip(te / 10.0, 0.0, 2.0) * valid
        X[..., Fi["height"]] = np.clip((pts[..., 2] - pos[:, None, 2]) / 200.0, -3.0, 3.0) * valid
        X[..., Fi["range"]] = np.clip(np.linalg.norm(d, axis=2) / 1000.0, 0.0, 4.0) * valid
        X[..., Fi["fwd"]] = np.clip((cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
        X[..., Fi["left"]] = np.clip((-sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
        X[..., Fi["up"]] = np.clip(d[..., 2] / 1000.0, -4.0, 4.0) * valid
        for h_, f_ in enumerate(("sees_1", "sees_2", "sees_4")):
            X[..., Fi[f_]] = V[nodes, npd[:, h_, None]] * pok[:, None] * valid
        X[..., Fi["seen_me"]] = V[nodes, nh[:, None]] * valid
        return X, tm, te

    def _fight_feat(self):
        """(fight_feat) the fight options' candidates and their numbers, from _order_feat's table: at him (the enemy's row), back off
        (break off's best way out), cut off (the holding places, then the chokepoints) and an angle on each cut off's candidate."""
        n_seats = self.n
        numbers, situation, places = self._order_feat()
        route, order_map = self.route, self.om
        col = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        fight = dict(Xh=numbers[:, EN_INTENT].copy(), C=situation, vh=numbers[:, EN_INTENT, col["valid"]] > 0.5)
        out_row = CMB_T + CMB_C0[3]
        fight.update(
            Xa=numbers[:, out_row].copy(),
            Pa=places[:, out_row].astype(np.float32).copy(),
            va=numbers[:, out_row, col["valid"]] > 0.5,
            ia=self.cmb_citem[:n_seats, CMB_C0[3]].copy(),
        )
        cut_numbers = np.zeros((n_seats, FG_NC, CMB_F), np.float32)
        angle_numbers = np.zeros((n_seats, FG_NC, CMB_F), np.float32)
        cut_places = np.zeros((n_seats, FG_NC, 3), np.float32)
        angle_places = np.zeros((n_seats, FG_NC, 3), np.float32)
        cut_valid = np.zeros((n_seats, FG_NC), bool)
        angle_valid = np.zeros((n_seats, FG_NC), bool)
        fight.update(Xc=cut_numbers, Xs=angle_numbers, Pc=cut_places, Ps=angle_places, vc=cut_valid, vs=angle_valid)
        if route is None or order_map is None:
            return fight
        body = self.state[:n_seats]
        pos = body[:, :3].astype(np.float32)
        eye = self._eye(body)
        my_node = route.locate(pos)
        ahead, ahead_ok, belief, belief_ok, expected, expected_ok = self._cmb_ahead()
        belief_node = route.locate(belief)
        expected_nodes = route.locate(expected.reshape(-1, 3)).reshape(n_seats, 3)
        sees, walk_s = order_map["vis"], order_map["walk"]
        spam_row = CMB_T + CMB_C0[2]
        cut_places[:, :8] = places[:, HOLD_INTENT:CMB_T]
        cut_places[:, 8:8 + FG_CHOKE] = places[:, spam_row:spam_row + FG_CHOKE]
        cand_valid = np.concatenate([numbers[:, HOLD_INTENT:CMB_T, col["valid"]], numbers[:, spam_row:spam_row + FG_CHOKE, col["valid"]]], 1) > 0.5
        cand_nodes = route.locate(cut_places.reshape(-1, 3)).reshape(n_seats, FG_NC)
        cut_numbers[:], my_s, enemy_s = self._fg_rows(cut_places, cand_nodes, cand_valid.astype(np.float32), pos, eye, my_node, belief_node,
                                                      belief_ok, expected_nodes, expected_ok)
        cut_numbers[:, :8, col["pro_hold"]] = numbers[:, HOLD_INTENT:CMB_T, col["pro_hold"]]
        for f_ in ("door", "corridor", "width", "tele_out"):
            cut_numbers[:, 8:, col[f_]] = numbers[:, spam_row:spam_row + FG_CHOKE, col[f_]]
        cut_valid[:] = cand_valid & (my_s < enemy_s) & (my_s < 1e4) & expected_ok[:, None]
        cut_numbers[..., col["valid"]] = cut_valid
        # an angle: for each candidate, the walking point that sees it, that he reaches first, FG_ANG_LO .. FG_ANG_HI units from it, his quickest
        my_s_to = walk_s[:, my_node].T                                          # [n, nodes] his seconds to every point
        enemy_s_to = np.where(belief_ok[:, None], walk_s[:, belief_node].T, 60.0)   # ... the enemy's from where he believes him
        reach_first = (my_s_to < enemy_s_to) & (my_s_to < 1e4)
        angle_nodes = np.zeros((n_seats, FG_NC), np.int64)
        for cand in range(FG_NC):
            if not cut_valid[:, cand].any():
                continue
            dist = np.linalg.norm(route.nodes[None, :, :] - cut_places[:, cand, None, :], axis=2)
            can_stand = sees[:, cand_nodes[:, cand]].T & reach_first & (dist > FG_ANG_LO) & (dist < FG_ANG_HI) & cut_valid[:, cand, None]
            my_s_where = np.where(can_stand, my_s_to, np.inf)
            angle_nodes[:, cand] = my_s_where.argmin(1)
            angle_valid[:, cand] = np.isfinite(my_s_where.min(1))
        angle_places[:] = np.where(angle_valid[..., None], route.nodes[angle_nodes], 0.0)
        angle_numbers[:], _, _ = self._fg_rows(angle_places, angle_nodes, angle_valid.astype(np.float32), pos, eye, my_node, belief_node,
                                               belief_ok, expected_nodes, expected_ok)
        return fight

    def _order_feat(self):
        """Every seat's order candidates of every kind with their numbers (the columns of CMB_FEAT), block by block: the 17 targets,
        cut off, spam, break off, his target's ways; and the situation. -> X [n, CMB_ROWS, CMB_F] the numbers, C [n, CMB_CTX] the
        situation, P [n, CMB_ROWS, 3] the places. Keeps the new kinds' points (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        n_seats = self.n
        numbers = np.zeros((n_seats, CMB_ROWS, CMB_F), np.float32)
        places = np.zeros((n_seats, CMB_ROWS, 3), np.float32)
        situation = np.zeros((n_seats, len(CMB_CTX)), np.float32)
        self.cmb_cok = np.zeros((n_seats, CMB_NEW), bool)
        route, order_map = self.route, self.om
        if route is None or order_map is None:
            return numbers, situation, places
        body = self.state[:n_seats]
        pos = body[:, :3].astype(np.float32)
        eye = self._eye(body)
        my_node = route.locate(pos)
        ahead, ahead_ok, belief, belief_ok, expected, expected_ok = self._cmb_ahead()
        belief_node = route.locate(belief)
        expected_nodes = route.locate(expected.reshape(-1, 3)).reshape(n_seats, 3)
        sees, walk_s = order_map["vis"], order_map["walk"]
        yaw_rad = np.radians(self.yaw[:n_seats])
        yaw_cos, yaw_sin = np.cos(yaw_rad), np.sin(yaw_rad)
        col = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        table = OrderTable(numbers, places, col, pos, eye, my_node, belief_node, belief_ok, expected_nodes, expected_ok, sees, walk_s,
                           yaw_cos, yaw_sin)
        group = np.arange(n_seats) // (self._others_arr().shape[1] + 1)
        self._order_targets(table, route, belief, belief_ok, group)
        self._order_cut_off(table, route, ahead, ahead_ok)
        self._order_spam(table, route, order_map, expected)
        self._order_break_off(table, route, order_map, expected, group)
        self._order_ways(table, route, expected)
        self._order_situation(situation, pos, ahead_ok, belief_ok, expected, expected_ok)
        return numbers, situation, places

    def _order_targets(self, table, route, belief, belief_ok, group):
        """(_order_feat) the 17 targets' rows: nothing (where he stands), the items (the instance his way finds first), the enemy (his
        belief), the holding places; each item's "is up" and "back in"."""
        n_seats = self.n
        numbers, col, pos, my_node = table.numbers, table.col, table.pos, table.my_node
        target_pos = np.repeat(pos[:, None, :], CMB_T, 1).copy()
        target_valid = np.zeros((n_seats, CMB_T), np.float32)
        target_valid[:, 0] = 1.0
        for target in range(1, CMB_T):
            if target == EN_INTENT:
                target_pos[:, target] = belief
                target_valid[:, target] = belief_ok
            elif target >= HOLD_INTENT:
                hold = target - HOLD_INTENT
                if hold < self.hold_n:
                    target_pos[:, target] = self.hold_pos[hold]
                    target_valid[:, target] = 1.0
                    numbers[:, target, col["pro_hold"]] = self.hold_feat[hold, 0]
            else:
                goal = self._trip_goal(np.full(n_seats, target), my_node, who=np.arange(n_seats))
                has_goal = goal >= 0
                if has_goal.any():
                    goal_row = np.maximum(goal, 0)
                    target_pos[:, target] = np.where(has_goal[:, None], route.goals[goal_row], pos)
                    target_valid[:, target] = has_goal
                    item_row = np.minimum(goal_row, len(self.route_item) - 1)
                    for item_goal in np.unique(item_row[has_goal]):
                        seats_on = has_goal & (item_row == item_goal)
                        is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(int(item_goal), group))
                        is_up, back_in_s = (x_[seats_on] if len(x_) == n_seats else x_[seats_on] for x_ in (is_up, back_in_s))
                        numbers[seats_on, target, col["item_up"]] = is_up.astype(np.float32)
                        numbers[seats_on, target, col["item_back"]] = np.minimum(back_in_s / 30.0, 2.0)
        target_nodes = route.locate(target_pos.reshape(-1, 3)).reshape(n_seats, CMB_T)
        table.fill(0, target_pos, target_nodes, target_valid, "k_item")
        numbers[:, :CMB_T, col["k_item"]] = 0.0
        numbers[:, 0, col["k_none"]] = 1.0
        numbers[:, 1:EN_INTENT, col["k_item"]] = 1.0
        numbers[:, EN_INTENT, col["k_enemy"]] = 1.0
        numbers[:, HOLD_INTENT:CMB_T, col["k_hold"]] = 1.0

    def _order_cut_off(self, table, route, ahead, ahead_ok):
        """(_order_feat) cut off's rows: the brain's places for the enemy 1, 2, 4 s ahead; their points kept (cmb_crt, cmb_clk, cmb_cok,
        cmb_citem)."""
        n_seats = self.n
        first_row = CMB_T + CMB_C0[1]
        cut_nodes = route.locate(ahead.reshape(-1, 3)).reshape(n_seats, 3)
        cut_valid = np.repeat(ahead_ok[:, None], 3, 1).astype(np.float32)
        table.fill(first_row, ahead, cut_nodes, cut_valid, "k_cut")
        self.cmb_crt[:, CMB_C0[1]:CMB_C0[1] + 3] = ahead
        self.cmb_clk[:, CMB_C0[1]:CMB_C0[1] + 3] = ahead
        self.cmb_cok[:, CMB_C0[1]:CMB_C0[1] + 3] = cut_valid > 0
        self.cmb_citem[:, CMB_C0[1]:CMB_C0[1] + 3] = False

    def _order_spam(self, table, route, order_map, expected):
        """(_order_feat) spam's rows: the CMB_SLOT spam points nearest the enemy's places ahead (else the belief), each with the place
        to fire from nearest him by his way; their points kept (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        numbers, col, my_node, expected_ok, walk_s = table.numbers, table.col, table.my_node, table.expected_ok, table.walk_s
        n_spam = len(order_map["spam_pos"])
        if n_spam:
            dist_min = np.linalg.norm(order_map["spam_pos"][None, :, None, :] - expected[:, None, :, :], axis=3).min(2)   # [n, S]
            n_slots = min(CMB_SLOT, n_spam)
            pick = np.argsort(dist_min, axis=1)[:, :n_slots]
            fire_from = order_map["spam_fire"][pick]                                   # [n, k, nodes]
            my_s = np.where(fire_from, walk_s[:, my_node].T[:, None, :], np.inf)           # (his seconds to each place to fire from)
            fire_node = my_s.argmin(2)
            fire_s = my_s.min(2)
            spam_valid = (np.isfinite(fire_s) & (fire_s < 1e4) & expected_ok[:, None]).astype(np.float32)
            spam_pos = order_map["spam_pos"][pick]
            first_row = CMB_T + CMB_C0[2]
            table.fill(first_row, spam_pos, order_map["spam_node"][pick], spam_valid, "k_spam", t_me=np.where(np.isfinite(fire_s), fire_s, 60.0))
            rows = slice(first_row, first_row + n_slots)
            spam_kind = order_map["spam_kind"][pick]
            numbers[:, rows, col["door"]] = (spam_kind == 0) * spam_valid
            numbers[:, rows, col["corridor"]] = order_map["spam_corr"][pick] * spam_valid
            numbers[:, rows, col["width"]] = np.minimum(order_map["spam_width"][pick] / 1000.0, 1.0) * spam_valid
            numbers[:, rows, col["tele_out"]] = (spam_kind == 1) * spam_valid
            numbers[:, rows, col["pro_rl"]], numbers[:, rows, col["pro_gl"]], numbers[:, rows, col["pro_pg"]] = (
                order_map["spam_pro"][pick][..., j_] / 100.0 * spam_valid for j_ in range(3)
            )
            first_cand = CMB_C0[2]
            self.cmb_crt[:, first_cand:first_cand + n_slots] = route.nodes[fire_node]
            self.cmb_clk[:, first_cand:first_cand + n_slots] = spam_pos
            self.cmb_cok[:, first_cand:first_cand + n_slots] = spam_valid > 0
            self.cmb_citem[:, first_cand:first_cand + n_slots] = False

    def _order_break_off(self, table, route, order_map, expected, group):
        """(_order_feat) break off's rows: the ways out and the health and armor items (up, or due within his way) that the
        brain's places for the enemy ahead do not see, the CMB_SLOT whose way favours him most (the enemy's seconds from his
        belief minus his); their points kept (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        n_seats = self.n
        numbers, col, sees, walk_s = table.numbers, table.col, table.sees, table.walk_s
        my_node, belief_node, belief_ok, expected_nodes, expected_ok = table.my_node, table.belief_node, table.belief_ok, table.expected_nodes, table.expected_ok
        out_pos = [order_map["out_pos"]]
        out_nodes = [order_map["out_node"]]
        out_kind = [order_map["out_kind"]]
        item_goals = []
        for goal, label in enumerate(self.route_goal):
            if label in ("MH", "RA", "YA", "YA2"):
                item_goals.append(goal)
        if item_goals:
            out_pos.append(route.goals[item_goals])
            out_nodes.append(route.locate(route.goals[item_goals]))
            out_kind.append(np.full(len(item_goals), 4))
        out_pos, out_nodes, out_kind = np.concatenate(out_pos).astype(np.float32), np.concatenate(out_nodes), np.concatenate(out_kind)
        if len(out_pos):
            my_s = walk_s[out_nodes][:, my_node].T                                        # [n, k]
            enemy_s = np.where(belief_ok[:, None], walk_s[out_nodes][:, belief_node].T, 60.0)
            seen_ahead = sees[out_nodes][:, expected_nodes.reshape(-1)].reshape(len(out_nodes), n_seats, 3).any(2).T & expected_ok[:, None]
            item_ok = np.ones((n_seats, len(out_nodes)), bool)
            for item_k, goal in enumerate(item_goals):                              # (an item only up or back within his way)
                is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(goal, group))
                is_up = is_up[:n_seats] if len(is_up) >= n_seats else is_up
                back_in_s = back_in_s[:n_seats] if len(back_in_s) >= n_seats else back_in_s
                item_ok[:, len(order_map["out_pos"]) + item_k] = is_up.astype(bool) | (back_in_s <= my_s[:, len(order_map["out_pos"]) + item_k])
            score = np.where(~seen_ahead & item_ok & (my_s < 1e4), enemy_s - my_s, -1e9)
            n_slots = min(CMB_SLOT, len(out_pos))
            pick = np.argsort(-score, axis=1)[:, :n_slots]
            out_valid = (np.take_along_axis(score, pick, 1) > -1e8).astype(np.float32)
            first_row = CMB_T + CMB_C0[3]
            table.fill(first_row, out_pos[pick], out_nodes[pick], out_valid, "k_out")
            rows = slice(first_row, first_row + n_slots)
            numbers[:, rows, col["door"]] = (out_kind[pick] == 1) * out_valid
            numbers[:, rows, col["tele_in"]] = (out_kind[pick] == 3) * out_valid
            numbers[:, rows, col["pro_hold"]] = (out_kind[pick] == 2) * out_valid * 0.0
            first_cand = CMB_C0[3]
            self.cmb_crt[:, first_cand:first_cand + n_slots] = out_pos[pick]
            self.cmb_clk[:, first_cand:first_cand + n_slots] = expected[:, :1, :]
            self.cmb_cok[:, first_cand:first_cand + n_slots] = out_valid > 0
            self.cmb_citem[:, first_cand:first_cand + n_slots] = out_kind[pick] == 4
            for item_k, goal in enumerate(item_goals):                              # (an item's numbers as a target's)
                picked = pick == len(order_map["out_pos"]) + item_k
                if picked.any():
                    is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(goal, group))
                    is_up = (is_up[:n_seats] if len(is_up) >= n_seats else is_up).astype(np.float32)
                    back_in_s = back_in_s[:n_seats] if len(back_in_s) >= n_seats else back_in_s
                    seat_idx, slot = np.nonzero(picked)
                    numbers[seat_idx, first_row + slot, col["item_up"]] = is_up[seat_idx]
                    numbers[seat_idx, first_row + slot, col["item_back"]] = np.minimum(back_in_s[seat_idx] / 30.0, 2.0)

    def _order_ways(self, table, route, expected):
        """(_order_feat) the row of his target's way (the shortest): its seconds, the least distance of the way's next CMB_PATH
        points to the brain's places for the enemy ahead, the share of those points the places see. The rows of the second and
        third ways (CMB_W rows in all) stay zeros: nothing fills them."""
        n_seats = self.n
        numbers, places, col, sees = table.numbers, table.places, table.col, table.sees
        my_node, expected_nodes, expected_ok = table.my_node, table.expected_nodes, table.expected_ok
        first_row = CMB_T + CMB_NEW
        goal = self._trip_goal(self.intent[:n_seats], my_node, who=np.arange(n_seats))
        route = self._ways_rows(route)                                  # (ENEMY_WAY: the hunting seats' rows; else the field itself)
        has_way = goal >= 0
        goal_row = np.maximum(goal, 0)
        has_way &= goal_row < len(route.T)
        goal_q = np.minimum(goal_row, len(route.T) - 1)
        way_s = np.where(has_way, route.T[goal_q, my_node], 1e9)
        next_node = route.walk if getattr(route, "walk", None) is not None else route.next
        step_on = lambda a_, gq=goal_q, nx=next_node: np.where(a_ >= 0, nx[gq, np.maximum(a_, 0)], -1)
        has_way &= way_s < 1e8
        node = my_node.copy()
        path = [node]
        for _ in range(CMB_PATH):
            node = step_on(node)
            path.append(node)
        path = np.stack(path, 1)                                        # [n, CMB_PATH + 1] (-1 past the goal)
        on_path = path >= 0
        path_pos = route.nodes[np.maximum(path, 0)]
        dist_min = np.where(on_path[..., None], np.linalg.norm(path_pos[:, :, None, :] - expected[:, None, :, :], axis=3), 1e9).min(1)    # [n, 3]
        way_valid = has_way.astype(np.float32)
        row = first_row
        numbers[:, row, col["k_way"]] = 1.0
        numbers[:, row, col["valid"]] = way_valid
        numbers[:, row, col["t_me"]] = np.clip(way_s / 10.0, 0.0, 2.0) * way_valid
        numbers[:, row, col["range"]] = np.clip(dist_min.min(1) / 1000.0, 0.0, 4.0) * way_valid * expected_ok
        for ahead, feature in enumerate(("sees_1", "sees_2", "sees_4")):
            seen_share = (sees[np.maximum(path, 0), expected_nodes[:, ahead, None]] & on_path).sum(1) / np.maximum(on_path.sum(1), 1)
            numbers[:, row, col[feature]] = seen_share * way_valid * expected_ok
        places[:, row] = path_pos[:, min(CMB_PATH, 8)]

    def _order_situation(self, situation, pos, ahead_ok, belief_ok, expected, expected_ok):
        """(_order_feat) the situation C [n, CMB_CTX]: contact, seconds since he saw the enemy, his stack and the enemy's as he
        knows it, whether he has the enemy's places ahead and a belief, the range and height to the expected place, his weapon."""
        n_seats = self.n
        since_seen = self.seen_t[:n_seats]
        situation[:, 0] = since_seen < CONTACT_S
        situation[:, 1] = np.minimum(since_seen / 10.0, 2.0)
        situation[:, 2] = self.hp[:n_seats] / 100.0
        situation[:, 3] = self.armor[:n_seats] / 100.0
        if getattr(self, "es_h", None) is not None:
            situation[:, 4] = self.es_h[:n_seats, 0] / 100.0
            situation[:, 5] = self.es_a[:n_seats, 0] / 100.0
        situation[:, 6], situation[:, 7] = ahead_ok, belief_ok
        situation[:, 8] = np.clip(np.linalg.norm(expected[:, 0] - pos, axis=1) / 1000.0, 0.0, 4.0) * expected_ok
        situation[:, 9] = np.clip((expected[:, 0, 2] - pos[:, 2]) / 200.0, -3.0, 3.0) * expected_ok
        weapon = self.weapon[:n_seats]
        situation[:, 10], situation[:, 11], situation[:, 12] = weapon == RL, weapon == LG, weapon == RG
        situation[:, 13] = ~np.isin(weapon, (RL, LG, RG))
