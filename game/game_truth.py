"""(carry stage 4) the truth labels the trainer learns from (aux) and the counters: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from lgpg import LG_INTENT  # noqa: E402  (3.0e)
import brain_truth_30f  # noqa: E402  (3.0f S4b: the brain's new readouts' truth)


class GameTruthPart:
    """the truth labels the trainer learns from (aux) and the counters"""

    def _aware_log(self):
        """(AWARE_LOG) the awareness counters of this frame (see AWARE_LOG); called after observe()"""
        n_seats, state = self.n, self.state
        seats = np.arange(n_seats)
        enemy = self._others_arr()[:, 0]
        if getattr(self, "aw_pend", None) is None or len(self.aw_pend) != n_seats:
            self.aw_pend, self.aw_t0 = np.zeros(n_seats, bool), np.zeros(n_seats)
            self.aw_pos, self.aw_last = np.zeros((n_seats, 3)), np.full(n_seats, -99.0)
            self.aw_clock = 0.0
        self.aw_clock += DT
        clock_s = self.aw_clock
        alive = self.hp[:n_seats] > 0
        in_game = (self.script[:n_seats] == 0) & (self.run_k[:n_seats] < 0) & self._counted(seats)
        in_view = np.asarray(self.visible, bool)[:n_seats] | np.asarray(self.acquired, bool)[:n_seats]
        enemy_alive = alive[enemy]
        yaw_deg = np.asarray(self.yaw[:n_seats], np.float64)

        def off_view_deg(to):          # how far off his view a place is, in degrees (nan within 100 units)
            to_target = np.asarray(to, np.float64)[:, :2] - state[:n_seats, :2].astype(np.float64)
            angle_deg = (np.degrees(np.arctan2(to_target[:, 1], to_target[:, 0])) - yaw_deg + 180.0) % 360.0 - 180.0
            return np.where(np.hypot(to_target[:, 0], to_target[:, 1]) >= 100.0, np.abs(angle_deg), np.nan)
        speed_ups = np.hypot(state[:n_seats, 3], state[:n_seats, 4])
        belief = getattr(self, "v02_bel", None)
        if belief is not None:
            belief_pos = np.asarray(belief, np.float64)[:n_seats]
            belief_fresh = np.asarray(self.v02_bel_ok, bool)[:n_seats] & (
                np.asarray(getattr(self, "v02_bt_now", np.zeros(n_seats)))[:n_seats] <= 5.0
            )
        else:
            belief_pos, belief_fresh = np.zeros((n_seats, 3)), np.zeros(n_seats, bool)
        moving_blind = in_game & alive & (speed_ups >= 250.0) & ~in_view & enemy_alive
        belief_off_deg = off_view_deg(belief_pos)
        asked = moving_blind & belief_fresh & ~np.isnan(belief_off_deg)
        self.stats["aw_bel"] += (float(asked.sum()), float((asked & (belief_off_deg <= 30.0)).sum()))
        enemy_off_deg = off_view_deg(state[enemy, :3])
        asked = moving_blind & ~np.isnan(enemy_off_deg)
        self.stats["aw_tru"] += (float(asked.sum()), float((asked & (enemy_off_deg <= 30.0)).sum()))
        route = self.route
        ways = getattr(self, "v02_ways", None)
        self.aw_tick = getattr(self, "aw_tick", 0) + 1
        if route is not None and ways is not None and self.aw_tick % 8 == 0:
            if getattr(route, "_fwd", None) is None:
                route._fwd, route._from = [[] for _ in range(len(route.nodes))], getattr(route, "_from", {}) or {}
                for to_node, links in enumerate(route.radj):
                    for from_node, cost in links:
                        route._fwd[from_node].append((to_node, cost))
            asked = moving_blind & belief_fresh
            seats_asked = np.nonzero(asked)[0]
            if len(seats_asked):
                belief_nodes = route.locate(belief_pos[seats_asked].astype(np.float32))
                own_nodes = route.locate(state[seats_asked, :3].astype(np.float32))
                for ask_idx, seat in enumerate(seats_asked):
                    node, own_node = int(belief_nodes[ask_idx]), int(own_nodes[ask_idx])
                    if ways[own_node, node] >= 255:
                        self.stats["aw_emg"][2] += 1.0
                        continue
                    path = [node]
                    for _ in range(96):
                        if node == own_node:
                            break
                        next_node, best_cost = -1, 1e18
                        for neighbor, cost in route._fwd[node]:
                            way_back_s = (
                                0.0
                                if neighbor == own_node
                                else (ways[own_node, neighbor] / 16.0 if ways[own_node, neighbor] < 255 else 1e9)
                            )
                            if cost + way_back_s < best_cost:
                                next_node, best_cost = neighbor, cost + way_back_s
                        if next_node < 0 or next_node in path:
                            break
                        node = next_node
                        path.append(node)
                    eye = state[seat, :3].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                    sight_point, at_belief = None, True
                    for path_idx in range(len(path) - 1, -1, -1):
                        node_eye = route.nodes[path[path_idx]].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                        if self.w.trace(eye, node_eye, mask=self.sight)["fraction"] >= 0.999:
                            sight_point, at_belief = node_eye, path_idx == 0
                        else:
                            break
                    if sight_point is None:                           # (not even his own point: the first step of the way)
                        sight_point = route.nodes[path[-1]].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                    to_point = sight_point.astype(np.float64) - eye
                    if np.hypot(to_point[0], to_point[1]) < 100.0:
                        continue
                    yaw_rad, pitch_rad = np.radians(float(self.yaw[seat])), np.radians(float(self.pitch[seat]))
                    view_dir = np.array([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)])
                    view_cos = float(np.dot(view_dir, to_point) / max(1e-6, _norm(to_point)))
                    self.stats["aw_emg"][0] += 1.0
                    self.stats["aw_emg"][1] += float(view_cos >= np.cos(np.radians(30.0)))
                    self.stats["aw_emg"][3] += float(at_belief)
        heard_t = np.asarray(getattr(self, "v02_ht", np.full((n_seats, 1), 99.0)))[:n_seats]
        near = ~in_view & ((heard_t < 2.0).any(1) | (belief_fresh & (_norm(belief_pos - state[:n_seats, :3], axis=1) < 700.0)))
        situations = [in_view, near, ~in_view & ~near]
        counted_alive = in_game & alive
        could_see = np.asarray(getattr(self, "aw_can", np.zeros(n_seats, bool)), bool)[:n_seats]
        for situation_idx, situation in enumerate(situations):
            self.stats["aw_speed"][2 * situation_idx] += float((counted_alive & situation).sum())
            self.stats["aw_speed"][2 * situation_idx + 1] += float(speed_ups[counted_alive & situation].sum())
            self.stats["aw_off"][situation_idx] += float((counted_alive & situation & could_see).sum())
        sound_t = np.asarray(self.snd_t[:n_seats], np.float64)
        heard_now = sound_t < 0.5 * DT
        pain_now = np.asarray(getattr(self, "pain_t", np.full(n_seats, 99.0))[:n_seats], np.float64) < 0.5 * DT
        heard = heard_now.any(1) | pain_now
        heard_pos = np.where(
            heard_now.any(1)[:, None], np.asarray(self.snd_pos[:n_seats], np.float64)[seats, heard_now.argmax(1)], state[enemy, :3]
        )
        dropped = self.aw_pend & ~alive
        self.aw_pend &= ~dropped
        if self.aw_pend.any():
            pending_off_deg = off_view_deg(self.aw_pos)
            since_s = clock_s - self.aw_t0
            turned = self.aw_pend & ~np.isnan(pending_off_deg) & (pending_off_deg <= 30.0)
            never_turned = self.aw_pend & ~turned & (since_s > 2.0)
            np.add.at(self.stats["aw_snd"], _clip((since_s[turned] / 0.1).astype(np.int64), 0, 19), 1.0)
            self.stats["aw_snd"][20] += float(never_turned.sum())
            self.aw_pend &= ~(turned | never_turned)
        new_heard = heard & alive & in_game & ~in_view & ~self.aw_pend & ((clock_s - self.aw_last) >= 1.0)
        self.aw_last = np.where(heard, clock_s, self.aw_last)
        if new_heard.any():
            heard_off_deg = off_view_deg(heard_pos)
            off_known = new_heard & ~np.isnan(heard_off_deg)
            faced = off_known & (heard_off_deg <= 30.0)
            self.stats["aw_snd"][21] += float(faced.sum())
            pending_new = off_known & ~faced
            self.aw_pend |= pending_new
            self.aw_t0 = np.where(pending_new, clock_s, self.aw_t0)
            self.aw_pos = np.where(pending_new[:, None], heard_pos, self.aw_pos)

    def _trk_on(self, foe, grp):
        """(TRACK_TRUTH) [n] bool: a duel's game with both players alive and in play (as PREAIM_PAY's `both`)"""
        n = self.n
        if self._others_arr().shape[1] != 1:
            return np.zeros(n, bool)
        game = (self.kind[grp] == NORMAL) & (self.mode[grp] < 0) & (self.run_k[:n] < 0) & (self.run_k[foe] < 0)
        rw_ = getattr(self, "rsp_wait", None)
        alive = (self.hp[:n] > 0) & ((np.asarray(rw_[:n]) <= 0) if rw_ is not None else True)
        return game & alive & alive[foe]

    def _trk_step(self):
        """(TRACK_TRUTH) once a frame, after the senses: the seconds since each player last had the enemy in view (60 from
        the enemy's spawn until he is seen). State kept for aux() only: nothing else reads it"""
        n = self.n
        foe = getattr(self, "foe", None)
        if foe is None:
            foe = self._others_arr()[:, 0]
        vis = np.asarray(self.visible, bool)[:n]
        life = np.asarray(self.life_t[:n], np.float64)
        if getattr(self, "trk_unseen", None) is None or len(self.trk_unseen) != n:
            self.trk_unseen = np.full(n, TRACK_UNSEEN_CAP)
            self.trk_life = life.copy()
        born = life[foe] < self.trk_life[foe]                # (the enemy's life clock began again: he spawned)
        gone = (self.hp[foe] <= 0) | born
        u_ = np.where(vis, 0.0, np.minimum(self.trk_unseen + DT, TRACK_UNSEEN_CAP))
        self.trk_unseen = np.where(gone & ~vis, TRACK_UNSEEN_CAP, u_)
        if TRACK_Z:                                          # (TRACK_Z) every player's horizontal velocity, the last TRACK_Z_WIN frames
            new_ = life < self.trk_life                      # (of his life: a spawn clears his rows)
            if getattr(self, "trk_vh", None) is None or self.trk_vh.shape[1] != n:
                self.trk_vh = np.zeros((TRACK_Z_WIN, n, 2))
                self.trk_vc = np.zeros(n)
                self.trk_vi = 0
            self.trk_vh[:, new_] = 0.0
            self.trk_vc[new_] = 0.0
            self.trk_vh[self.trk_vi % TRACK_Z_WIN] = np.asarray(self.state[:n, 3:5], np.float64)
            if getattr(self, "trk_zseen", None) is None or len(self.trk_zseen) != n:
                self.trk_zseen = np.full(n, -1, np.int64)
            if self.zones is not None:                       # (the zone he last saw the enemy in; the enemy's spawn forgets it)
                zf_ = self.zones.locate(self.state[foe, :3])
                self.trk_zseen = np.where(vis, zf_, np.where(gone, -1, self.trk_zseen))
            self.trk_vi += 1
            self.trk_vc = np.minimum(self.trk_vc + 1.0, TRACK_Z_WIN)
        self.trk_life = life.copy()

    def _race_cols(self, out, C, s, foe):
        """(TRACK_RACE) aux()'s columns of the item race (see TRACK_RACE): reads only"""
        n = self.n
        for k_, (cm_, ce_) in ((1, ("race_me_mh", "race_en_mh")), (2, ("race_me_ra", "race_en_ra"))):
            out[:, C[cm_]] = RACE_CAP
            out[:, C[ce_]] = RACE_CAP
            if self.route is None:
                continue
            gs_ = self.intent_more.get(k_)
            if gs_ is None:
                gs_ = np.array([self.intent_gi[k_]] if self.intent_gi[k_] >= 0 else [], np.int64)
            gs_ = gs_[gs_ < len(self.route.T)]
            if not len(gs_):
                continue
            nm_ = self.route.locate(s[:n, :3])
            ne_ = self.route.locate(s[foe, :3])
            out[:, C[cm_]] = np.minimum(self.route.T[gs_][:, nm_].min(0), RACE_CAP)
            out[:, C[ce_]] = np.minimum(self.route.T[gs_][:, ne_].min(0), RACE_CAP)

    def _trk_cols(self, out, C, s, foe, grp, c, si):
        """(TRACK_TRUTH) aux()'s columns of the belief readout (see TRACK_TRUTH): reads only"""
        n_seats = self.n
        seats = np.arange(n_seats)
        enemy_vel = np.asarray(s[foe, 3:5], np.float64)
        out[:, C["en_vfwd"]] = c * enemy_vel[:, 0] + si * enemy_vel[:, 1]
        out[:, C["en_vleft"]] = -si * enemy_vel[:, 0] + c * enemy_vel[:, 1]
        for weapon_name in TRACK_OWN:
            out[:, C["en_own_" + weapon_name]] = np.asarray(self.has[foe, WEAPONS.index(weapon_name)], np.float32)
        out[:, C["trk_on"]] = self._trk_on(foe, grp)
        unseen_s = getattr(self, "trk_unseen", None)
        out[:, C["unseen_s"]] = unseen_s if (unseen_s is not None and len(unseen_s) == n_seats) else TRACK_UNSEEN_CAP
        belief = getattr(self, "v02_bel", None)
        if belief is not None and len(belief) == n_seats:
            to_belief = np.asarray(belief, np.float64) - s[:, :3]
            belief_ok = np.asarray(self.v02_bel_ok, bool)
            out[:, C["bel_ok"]] = belief_ok
            out[:, C["bel_fwd"]] = np.where(belief_ok, c * to_belief[:, 0] + si * to_belief[:, 1], 0.0)
            out[:, C["bel_left"]] = np.where(belief_ok, -si * to_belief[:, 0] + c * to_belief[:, 1], 0.0)
            out[:, C["bel_up"]] = np.where(belief_ok, to_belief[:, 2], 0.0)
            belief_age = getattr(self, "v02_bt_now", None)
            out[:, C["bel_age"]] = np.asarray(belief_age, np.float32) if belief_age is not None and len(belief_age) == n_seats else -1.0
        else:
            out[:, C["bel_age"]] = -1.0
        if getattr(self, "es_h", None) is not None:
            enemy_slot = self._slot(foe)
            out[:, C["es_stack"]] = self.es_h[seats, enemy_slot] + self.es_a[seats, enemy_slot]
        else:
            out[:, C["es_stack"]] = -1.0
        if TRACK_RACE:                                       # (TRACK_RACE) the seconds of way to the mega and the red armor
            self._race_cols(out, C, s, foe)
        if TRACK_Z:                                          # (TRACK_Z) the zone the enemy stands in; his speed and way, 0.2 s
            zones = self.zones
            out[:, C["en_zone"]] = zones.locate(s[foe, :3]) if zones is not None else -1
            out[:, C["zone_n"]] = zones.k if zones is not None else 0
            out[:, C["zone_map"]] = self.zone_map
            vel_hist = getattr(self, "trk_vh", None)
            if vel_hist is not None and vel_hist.shape[1] == n_seats:
                frames = np.maximum(self.trk_vc[foe], 1.0)
                mean_vel = vel_hist[:, foe].sum(0) / frames[:, None]
                out[:, C["en_spd8"]] = _norm(vel_hist[:, foe], axis=2).sum(0) / frames
                out[:, C["en_mvf8"]] = c * mean_vel[:, 0] + si * mean_vel[:, 1]
                out[:, C["en_mvl8"]] = -si * mean_vel[:, 0] + c * mean_vel[:, 1]
            zone_seen = getattr(self, "trk_zseen", None)
            out[:, C["zone_seen"]] = zone_seen if (zone_seen is not None and len(zone_seen) == n_seats) else -1

    def aux(self, st=None, fall=None, events=(), died=None):
        """info["aux"] (see AUX_COLS): [players, len(AUX_COLS)] float32, the game as it truly stands now and, given step()'s
        books of the frame (st: the damage by attacker and by victim; fall: the fall damage; events: the frags; died), what
        happened in it. With nothing given the event columns are zero (a simulator's first frame). Reads only: no random
        number, no state changed."""
        n_seats = self.n
        state = self.state
        col = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        out = np.zeros((n_seats, len(AUX_COLS)), np.float32)
        others = self._others_arr()
        enemy = getattr(self, "foe", None)                     # (a group: the enemy he attends to)
        if enemy is None:
            enemy = others[:, 0]
        seat_match = np.arange(n_seats) // (others.shape[1] + 1)
        yaw_rad = np.radians(self.yaw)
        yaw_cos, yaw_sin = np.cos(yaw_rad), np.sin(yaw_rad)
        to_enemy = state[enemy, :3] - state[:, :3]
        out[:, col["en_fwd"]] = yaw_cos * to_enemy[:, 0] + yaw_sin * to_enemy[:, 1]
        out[:, col["en_left"]] = -yaw_sin * to_enemy[:, 0] + yaw_cos * to_enemy[:, 1]
        out[:, col["en_up"]] = to_enemy[:, 2]
        round_kind = self.kind[seat_match]
        sees_players = round_kind != MOVE                                   # (the rounds in which he can see another player)
        out[:, col["en_alive"]] = sees_players & (self.hp[enemy] > 0)
        out[:, col["en_in_view"]] = np.asarray(self.visible, bool)
        for big_item, item_id in enumerate(self.big_ids):              # the mega, the red armor
            out[:, col["mega_s"] + big_item] = (
                AUX_ITEM_CAP
                if item_id < 0
                else np.where(self.item_up[seat_match, item_id], 0.0, np.minimum(self.item_t[seat_match, item_id], AUX_ITEM_CAP))
            )
        out[:, col["x"]:col["x"] + 3] = state[:, :3]
        out[:, col["yaw"]] = (self.yaw + 180.0) % 360.0 - 180.0
        out[:, col["pitch"]] = self.pitch
        out[:, col["eye_h"]] = np.where(self.duck, VIEW_H_DUCK, VIEW_H)
        # what the enemy goes for: a network's seat its intention, the item runner and the lobber what the rule names them,
        # nothing to say of the rest
        enemy_script = self.script[enemy]
        enemy_target = np.where(
            enemy_script == 0,
            self.intent[enemy],
            np.where(
                (enemy_script == 3) & (self.sc_persona[enemy] != HOLDER) & (self.sc_persona[enemy] != WATCHER), self.intent_teach[enemy], -1
            ),
        )
        out[:, col["en_target"]] = np.where(sees_players, enemy_target, -1)
        enemy_stack = self.hp[enemy] + self.armor[enemy]                 # his stack's band, the weapon in his hand
        out[:, col["en_band"]] = (
            (enemy_stack >= AUX_BANDS[0]).astype(np.float32) + (enemy_stack >= AUX_BANDS[1]) + (enemy_stack > AUX_BANDS[2])
        )
        out[:, col["en_weapon"]] = self.weapon[enemy]
        nearest_landmark = np.full(n_seats, -1, np.int64)  # the landmark nearest the enemy, by seconds of way from where he is
        if self.route is not None:
            enemy_node = self.route.locate(state[enemy, :3])
            best_s = np.full(n_seats, 1e8, np.float32)                # (a way of 1e8 s or more is no way)
            for intent in range(1, len(INTENTS)):             # in the order of INTENTS: of two equally near the first
                goal_rows = self.intent_more.get(intent)            # (the rows of a kind with several items)
                if goal_rows is None:
                    goal_rows = np.array([self.intent_gi[intent]] if self.intent_gi[intent] >= 0 else [], np.int64)
                goal_rows = goal_rows[goal_rows < len(self.route.T)]
                if intent == EN_INTENT or not len(goal_rows):
                    continue
                way_s = self.route.T[goal_rows][:, enemy_node].min(0)
                if intent == LG_INTENT:                      # (3.0e) no such landmark where it does not exist for him (game/lgpg.py)
                    way_s = np.where(self.lgpg_off()[:n_seats], 1e8, way_s)
                nearest_landmark = np.where(way_s < best_s, intent, nearest_landmark)
                best_s = np.minimum(best_s, way_s)
        out[:, col["en_near"]] = np.where(sees_players, nearest_landmark, -1)
        if TRACK_TRUTH:                                      # the belief readout's truth (see TRACK_TRUTH)
            self._trk_cols(out, col, state, enemy, seat_match, yaw_cos, yaw_sin)
        if st is not None:
            for (seat, victim), dmg in st["by"].items():            # (the damage as booked per attacker: _book)
                out[seat, col["dmg_dealt"]] += dmg
            out[:, col["dmg_taken"]] = st["dmg_taken"] + (0.0 if fall is None else fall)
            for event in events:
                if event["killer"] >= 0 and event["killer"] != event["victim"]:
                    out[event["killer"], col["frag"]] = 1.0
                    out[event["victim"], col["fragged"]] = 1.0
            for seat, big_item in getattr(self, "aux_take", ()):     # who took the mega (0) or the red armor (1) in this step: he, or
                col_idx = col["mega_take"] + big_item  # another player of his match (he, if both did: a jump run's item stays)
                out[others[seat], col_idx] = np.where(out[others[seat], col_idx] == 1.0, 1.0, 2.0)
                out[seat, col_idx] = 1.0
        if died is not None:
            out[:, col["died"]] = died
        if CONTROL_TRUTH:                                    # (CONTROL_TRUTH) no label here: step()'s _ctl_step gives it
            out[:, col["ctl_lab"]] = -1.0
            out[:, col["ctl_one"]] = -1.0
            out[:, col["ctl_mh"]] = -1.0
            out[:, col["ctl_ra"]] = -1.0
        if FIGHT_TRUTH:                                      # (FIGHT_TRUTH) no label here: step()'s _fight_step gives it
            out[:, col["fo_win"]] = -1.0
            out[:, col["fo_lose"]] = -1.0
        if TRACK_TRUTH:                                      # (3.0f S4b) the brain's new readouts' truth (game/brain_truth_30f.py)
            brain_truth_30f.cols(self, out, col, state, enemy, st, died, ARMOR_ABSORB)
        return out

    def _fight_step(self, done, out, st, died):
        """(FIGHT_TRUTH) once a frame at the end of step(): this frame's contacts (damage either way between a player and his enemy)
        and deaths into the books of the last FIGHT_D frames' queries, and the label of the frame FIGHT_D ago into out (info["aux"];
        see FIGHT_TRUTH). State kept for this only: no random number, nothing else reads it"""
        n_seats, delay_frames, contact_frames = self.n, FIGHT_D, FIGHT_PF
        ring_rows = delay_frames + 1
        never = np.iinfo(np.int64).max
        others = self._others_arr()
        if getattr(self, "fo_fc", None) is None or self.fo_fc.shape != (ring_rows, n_seats):
            self.fo_f = 0
            self.fo_okq = np.zeros((ring_rows, n_seats), bool)  # per query frame (a ring of ring_rows rows): a duel's game with both alive,
            self.fo_fc = np.full((ring_rows, n_seats), never, np.int64)      # the first contact at or after it, his first death after it,
            self.fo_md = np.full((ring_rows, n_seats), never, np.int64)      # his enemy's first death after it,
            self.fo_fd = np.full((ring_rows, n_seats), never, np.int64)
            self.fo_rs = np.zeros((ring_rows, n_seats), bool)             # a round end after it
        frame = self.fo_f
        col = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        query_ok = np.zeros(n_seats, bool)
        enemy = others[:, 0]                                      # (a duel's enemy; with more players no label: query_ok stays 0)
        seat_match = np.arange(n_seats) // (others.shape[1] + 1)
        if others.shape[1] == 1:
            query_ok = (
                (self.kind[seat_match] == NORMAL)
                & (self.mode[seat_match] < 0)
                & (self.run_k[:n_seats] < 0)
                & (self.run_k[enemy] < 0)
                & (self.hp[:n_seats] > 0)
                & (self.hp[enemy] > 0)
            )
        row_now = frame % ring_rows                                         # 1. this frame as a query
        self.fo_okq[row_now] = query_ok
        self.fo_fc[row_now], self.fo_md[row_now], self.fo_fd[row_now], self.fo_rs[row_now] = never, never, never, False
        contact = np.zeros(n_seats, bool)                              # 2. this frame's contacts: for the queries of the last contact_frames frames
        for (attacker, victim), dmg in (st["by"].items() if st is not None else ()):
            if attacker != victim and dmg > 0 and 0 <= attacker < n_seats and 0 <= victim < n_seats:
                contact[attacker] = contact[victim] = True
        if contact.any():
            rows = [(frame - j) % ring_rows for j in range(min(contact_frames, frame) + 1)]
            for row in rows:
                self.fo_fc[row, contact] = np.minimum(self.fo_fc[row, contact], frame)
        died_now = np.asarray(died, bool)[:n_seats] if died is not None else np.zeros(n_seats, bool)
        done_now = np.asarray(done, bool)[:n_seats]
        if died_now.any() or done_now.any():                           # 3. deaths and round ends: for the queries before this frame
            rows = [(frame - j) % ring_rows for j in range(1, min(delay_frames, frame) + 1)]
            victims = np.nonzero(died_now)[0]
            their_enemies = enemy[victims]
            for row in rows:
                self.fo_md[row, victims] = np.minimum(self.fo_md[row, victims], frame)
                self.fo_fd[row, their_enemies] = np.minimum(self.fo_fd[row, their_enemies], frame)
                self.fo_rs[row, done_now] = True
        out[:, col["fo_age"]] = min(frame, delay_frames + 1)
        out[:, col["fo_ok"]] = query_ok
        if frame >= delay_frames:                                           # 4. the label of the frame delay_frames ago
            query_frame, query_row = frame - delay_frames, (frame - delay_frames) % ring_rows
            labelled = self.fo_okq[query_row] & (self.fo_fc[query_row] <= query_frame + contact_frames) & ~self.fo_rs[query_row]
            my_death, enemy_death = self.fo_md[query_row], self.fo_fd[query_row]
            won = (enemy_death <= frame) & (enemy_death <= my_death)
            lost = (my_death <= frame) & (my_death <= enemy_death)
            out[:, col["fo_win"]] = np.where(labelled, won.astype(np.float32), -1.0)
            out[:, col["fo_lose"]] = np.where(labelled, lost.astype(np.float32), -1.0)
        self.fo_f = frame + 1

    def _ctl_step(self, done, out):
        """(CONTROL_TRUTH) once a frame at the end of step(): the books of the mega's and the red armor's spawns (who took
        each), and the label "in control" of the frame CONTROL_D ago into out (info["aux"]; see CONTROL_TRUTH). State kept
        for this only: no random number, nothing else reads it"""
        n_seats, delay_frames, slots_per_item = self.n, CONTROL_D, CONTROL_M
        others = self._others_arr()
        seats_per_match = others.shape[1] + 1
        n_matches = n_seats // seats_per_match
        seat_match = np.arange(n_seats) // seats_per_match
        if getattr(self, "ctl_sp", None) is None or self.ctl_sp.shape[0] != n_matches:
            self.ctl_f = 0                                   # frames since the books began
            self.ctl_rnd = np.zeros(n_matches, np.int64)             # the round each match is in (a count of its ends)
            self.ctl_sp = np.zeros((n_matches, 2, slots_per_item), np.int64)      # per match and item: an instance's spawn frame,
            # the frame it was taken (max: not yet),
            self.ctl_tk = np.full((n_matches, 2, slots_per_item), np.iinfo(np.int64).max, np.int64)
            self.ctl_by = np.full((n_matches, 2, slots_per_item), -1, np.int64)   # by whom, its round (-1: an empty slot)
            self.ctl_rn = np.full((n_matches, 2, slots_per_item), -1, np.int64)
            self.ctl_open = np.full((n_matches, 2), -1, np.int64)    # the slot of the instance lying there now (-1: none)
            self.ctl_next = np.zeros((n_matches, 2), np.int64)       # the next slot to write
            self.ctl_q_ok = np.zeros((delay_frames, n_seats), bool)           # the last delay_frames frames: a duel's game, the round
            self.ctl_q_rn = np.zeros((delay_frames, n_matches), np.int64)
        frame = self.ctl_f
        for taker, item in getattr(self, "aux_take", ()):         # 1. this frame's takes close the instance lying there
            match = int(seat_match[taker])
            slot = self.ctl_open[match, item]
            if slot >= 0:
                self.ctl_tk[match, item, slot], self.ctl_by[match, item, slot] = frame, int(taker)
                self.ctl_open[match, item] = -1
        round_ended = np.zeros(n_matches, bool)                              # 2. a round's end: what lies there stays untaken in that round
        np.logical_or.at(round_ended, seat_match, np.asarray(done, bool))
        self.ctl_rnd += round_ended
        self.ctl_open[round_ended] = -1
        for item, item_id in enumerate(self.big_ids):              # 3. an item lying there with no open instance has come up
            if item_id < 0:
                continue
            came_up = np.nonzero(self.item_up[:n_matches, item_id] & (self.ctl_open[:, item] < 0))[0]
            for match in came_up:
                slot = int(self.ctl_next[match, item])
                self.ctl_sp[match, item, slot], self.ctl_tk[match, item, slot] = frame, np.iinfo(np.int64).max
                self.ctl_by[match, item, slot], self.ctl_rn[match, item, slot] = -1, self.ctl_rnd[match]
                self.ctl_open[match, item] = slot
                self.ctl_next[match, item] = (slot + 1) % slots_per_item
        query_ok = np.zeros(n_seats, bool)                              # this frame as a query: a duel's game (trk_on without "alive")
        if others.shape[1] == 1:
            enemy = others[:, 0]
            query_ok = (
                (self.kind[seat_match] == NORMAL) & (self.mode[seat_match] < 0) & (self.run_k[:n_seats] < 0) & (self.run_k[enemy] < 0)
            )
        col = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        out[:, col["ctl_age"]] = min(frame, delay_frames + 1)
        out[:, col["ctl_ok"]] = query_ok
        if frame >= delay_frames:                                           # 4. the label of the frame delay_frames ago, from the books
            query_frame = frame - delay_frames
            query_ok_then = self.ctl_q_ok[query_frame % delay_frames]
            query_round = self.ctl_q_rn[query_frame % delay_frames]
            spawn_frame = self.ctl_sp.reshape(n_matches, 2 * slots_per_item)
            taken_frame = self.ctl_tk.reshape(n_matches, 2 * slots_per_item)
            taken_by = self.ctl_by.reshape(n_matches, 2 * slots_per_item)
            round_of = self.ctl_rn.reshape(n_matches, 2 * slots_per_item)
            candidates = (round_of == query_round[:, None]) & (taken_frame > query_frame) & (spawn_frame <= frame)
            sort_key = np.where(candidates, spawn_frame, np.iinfo(np.int64).max)
            first_two = np.argsort(sort_key, axis=1, kind="stable")[:, :2]
            match_col = np.arange(n_matches)[:, None]
            found = candidates[match_col, first_two]                             # [matches, 2]: the first two instances after the query frame
            taken = taken_frame[match_col, first_two] <= frame
            round_goes_on = self.ctl_rnd == query_round                      # the round of the query frame goes on (an untaken one: 0.5)
            resolved = found & (taken | round_goes_on[:, None])           # resolved: taken, or lying there all the horizon
            taker_q = taken_by[match_col, first_two][seat_match]                         # [seats, 2]
            value = np.where(taken[seat_match], (taker_q == np.arange(n_seats)[:, None]).astype(np.float32), 0.5)
            label_one = query_ok_then & resolved[seat_match, 0]
            label_two = query_ok_then & resolved[seat_match, 0] & resolved[seat_match, 1]
            out[:, col["ctl_one"]] = np.where(label_one, value[:, 0], -1.0)
            out[:, col["ctl_lab"]] = np.where(label_two, value.mean(1), -1.0)
            for item, col_name in ((0, "ctl_mh"), (1, "ctl_ra")):       # each item alone: its first instance after the query frame
                item_candidates = candidates[:, item * slots_per_item:(item + 1) * slots_per_item]
                first_idx = (
                    np.argmin(
                        np.where(
                            item_candidates, spawn_frame[:, item * slots_per_item : (item + 1) * slots_per_item], np.iinfo(np.int64).max
                        ),
                        axis=1,
                    )
                    + item * slots_per_item
                )
                has_any = item_candidates.any(1)
                first_taken = taken_frame[np.arange(n_matches), first_idx] <= frame
                first_resolved = has_any & (first_taken | round_goes_on)
                first_value = np.where(
                    first_taken[seat_match],
                    (taken_by[np.arange(n_matches), first_idx][seat_match] == np.arange(n_seats)).astype(np.float32),
                    0.5,
                )
                out[:, col[col_name]] = np.where(query_ok_then & first_resolved[seat_match], first_value, -1.0)
        self.ctl_q_ok[frame % delay_frames] = query_ok                           # 5. this frame into the ring of queries
        self.ctl_q_rn[frame % delay_frames] = self.ctl_rnd
        self.ctl_f = frame + 1
