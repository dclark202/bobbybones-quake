"""His target (the item picker's reading), the rules and teachers that label it, the fight options: methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403
from game_targets_route import GameTargetsRoutePart
from game_targets_fight import OrderTable, GameTargetsFightPart
from game_targets_intent import GameTargetsIntentPart


class GameTargetsPart(GameTargetsRoutePart, GameTargetsFightPart, GameTargetsIntentPart):
    """his target (the item picker's reading), the rules and teachers that label it, the fight options"""

    def _setup_targets_and_instructions(self, su):
        """The head's target (the intention, its trip and its pay), the keep choice and its signals, the order's kinds and
        candidates, the fight options, the near-miss budget, the instructions, their candidates and their drills.
        Reads from the set-up's record: n_matches, seed
        Sets on the game: arr_t, cmb_c, cmb_citem, cmb_clk, cmb_cok, cmb_crt, cmb_fitem, cmb_flk, cmb_frt, cmb_k, cmb_live, cmb_lk,
            cmb_lok, cmb_ok, cmb_over, cmb_rt, contest_it, contest_t, fg_F, fg_score, fgt_c, fgt_k, fgt_live, fgt_pass, force_instr,
            force_quiet, ins_b0, ins_b0k, ins_bind_a, ins_bind_n, ins_chunk_t, ins_co, ins_cog, ins_cok, ins_cp, ins_cpk, ins_cspawn,
            ins_ctg, ins_cur, ins_cwh, ins_dead_t, ins_drill, ins_drill_arm, ins_drill_t, ins_drill_w, ins_dtick, ins_dw, ins_gap,
            ins_heard_t, ins_in, ins_noise, ins_norow, ins_o, ins_ook, ins_p, ins_pain_p, ins_pok, ins_q, ins_rng, ins_rt, ins_rt_ok,
            ins_s0, ins_s00, ins_sok, ins_spfire, ins_spk, ins_spn, ins_st, ins_t, ins_tg, ins_unseen, ins_v, ins_vis_t, ins_w,
            ins_wake_f, ins_when, ins_when0, int_tick, intent, intent_arr, intent_best, intent_changed, intent_done, intent_ins,
            intent_live, intent_new, intent_paid, intent_phi, intent_phi0, intent_seek, intent_t, intent_teach, item_loss, item_seek,
            keep_in, keep_live, khit_t, kown, kqown, ks_b0, ks_b0k, ks_out, ks_s0, ks_s0k, ks_tick, last_spawn, nm_bud, nm_pay, out_qt,
            route_item, seek_phi"""
        self.intent_paid = np.zeros(self.n, np.float32)     # what the current trip has paid (taken back if abandoned)
        self.intent_teach = np.zeros(self.n, np.int64)      # what a simple rule would go for (the intention head's teacher)
        self.item_seek = 0.0                                # reward per second of travel gained toward the nearest big item
        self.seek_phi = np.full(self.n, 15.0, np.float32)   # he could use and that is lying there (see step)
        self.route_item = []
        self.intent = np.zeros(self.n, np.int64)            # the intention (see INTENTS)
        self.intent_t = np.zeros(self.n, np.float32)        # seconds since chosen
        self.intent_phi = np.zeros(self.n, np.float32)      # seconds of the way left, last frame
        self.intent_best = np.zeros(self.n, np.float32)     # ... and the least it has been on this trip (only new ground pays)
        self.contest_it = np.full(su.n_matches, -1, np.int64)  # CONTEST_P: the item this round began as a race for, and the seconds
        self.contest_t = np.full(su.n_matches, -1.0, np.float32)   # left in which taking it is counted (statistics only)
        self.intent_phi0 = np.ones(self.n, np.float32)      # ... and when the choice was made (the whole way)
        self.intent_live = np.zeros(self.n, bool)           # the head was read this frame
        self.intent_changed = np.zeros(self.n, bool)
        self.intent_new = np.ones(self.n, bool)             # just spawned: read the head at once
        self.intent_done = np.zeros(self.n, bool)           # the chosen item was taken since the choice
        self.keep_in = None                                 # the keep column of this frame (None: the lock rule)
        self.keep_live = np.zeros(self.n, bool)             # the readings his keep choice decided
        self.kown = np.zeros(self.n, bool)                  # this second of his readings is the keep choice's (the coin at his last lock reading)
        self.kqown = np.zeros(self.n, bool)                 # ... and its quiet readings the quiet layer's (the quiet coin there)
        self.ks_b0 = np.zeros((self.n, 3), np.float32)      # his belief of the enemy's place when the target was chosen,
        self.ks_b0k = np.zeros(self.n, bool)                # whether he had one, his believed stack of the enemy then and whether he had one,
        self.ks_s0 = np.zeros(self.n, np.float32)           # the signals made at the last head's tick (held between ticks)
        self.ks_s0k = np.zeros(self.n, bool)
        self.ks_out = np.zeros((self.n, KSIG), np.float32)
        self.ks_tick = 0
        self.intent_arr = np.zeros(self.n, bool)            # his target is arrived, not ended: the enemy hunted in view, the holding place stood at
        self.arr_t = np.zeros(self.n, np.float32)           # seconds since the arrival
        self.khit_t = np.full(self.n, 99.0, np.float32)     # seconds since he was hit with the enemy out of his view
        self.out_qt = np.zeros(self.n, np.float32)          # (OUT_LIVE) seconds since he saw the enemy or damage went between them
        self.cmb_k = np.zeros(self.n, np.int64)             # the kind of order he follows (0: the target as chosen)
        self.cmb_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.cmb_live = np.zeros(self.n, bool)              # ... the readings the order was asked at and counted
        self.cmb_over = np.zeros(self.n, bool)              # ... and those where an order of a new kind took the drawn target's place
        self.cmb_crt = np.zeros((self.n, CMB_NEW, 3), np.float32)   # ... the new kinds' candidates of the last order_feat(): where to go,
        self.cmb_clk = np.zeros((self.n, CMB_NEW, 3), np.float32)   # where to look, valid, an item
        self.cmb_cok = np.zeros((self.n, CMB_NEW), bool)
        self.cmb_citem = np.zeros((self.n, CMB_NEW), bool)
        self.cmb_frt = np.zeros((self.n, 3), np.float32)    # ... the order's kept points (spam, break off)
        self.cmb_flk = np.zeros((self.n, 3), np.float32)
        self.cmb_fitem = np.zeros(self.n, bool)
        self.cmb_rt = np.zeros((self.n, 3), np.float32)     # ... its point for his way, and whether there is one
        self.cmb_ok = np.zeros(self.n, bool)
        self.cmb_lk = np.zeros((self.n, 3), np.float32)     # ... its point for his look, and whether it gives one
        self.cmb_lok = np.zeros(self.n, bool)
        self.fgt_k = np.zeros(self.n, np.int64)             # the fight option he is on: 0 none, 1 at him, 2 cut off, 3 an angle, 4 back off
        self.fgt_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.fgt_pass = np.zeros(self.n, bool)              # ... the enemy (the truth) passed its place since the trip began (cut off, an angle)
        self.fgt_live = np.zeros(self.n, bool)              # ... the readings a fight option was asked at and applied
        self.fg_F = None                                    # ... the last fight_feat(): the candidates' places for the readings
        self.fg_score = np.zeros((self.n, 4), np.float32)   # ... the fight network's four scores (the trainer's, a plugin's), for the hands' inputs
        self.nm_pay = np.zeros(self.n, np.float64)          # (NEAR_MISS) this frame's near-miss pay
        self.nm_bud = np.ones(self.n, np.float64)           # ... each shooter's budget (one full near miss a second)
        # ... counters stats["near_miss"] (his counted seats as shooters): bursts near an enemy that dealt him nothing, near misses paid, their f
        #     summed, the pay summed, f lost to the cap, his projectiles burst
        self.ins_v = np.zeros(self.n, np.int64)             # the verb of the instruction he is under (0: none)
        self.ins_tg = np.full(self.n, -1, np.int64)         # ... its place as a target of INTENTS (-1: a point only, or none)
        self.ins_p = np.zeros((self.n, 3), np.float32)      # ... its place as a point of the map, and whether one is given
        self.ins_pok = np.zeros(self.n, bool)
        self.ins_o = np.zeros((self.n, 3), np.float32)      # ... its point to watch or shoot, and whether one is given
        self.ins_ook = np.zeros(self.n, bool)
        self.ins_w = np.full(self.n, -1, np.int64)          # ... the weapon asked for (-1: none)
        self.ins_when = np.full(self.n, -1.0, np.float32)   # ... seconds until the enemy is expected at the point (under 0: not known), counted down
        self.ins_when0 = np.full(self.n, -1.0, np.float32)  # ... the same as it was given first
        self.ins_t = np.zeros(self.n, np.float32)           # ... seconds he has been on it
        self.ins_st = np.zeros(self.n, np.int64)            # ... its state (INS_ON_WAY ...)
        self.ins_in = np.zeros(self.n, bool)                # ... he has been in place since it was given
        self.ins_cur = np.full(self.n, -1, np.int64)        # ... the candidates' row it was chosen as (-1: none, or given without a row)
        self.ins_b0 = np.zeros((self.n, 3), np.float32)     # ... where he believed the enemy when it was given, and whether he believed a place
        self.ins_b0k = np.zeros(self.n, bool)
        self.ins_cok = np.zeros((self.n, INS_C), bool)      # the candidates of the last instr_feat(): valid,
        self.ins_ctg = np.full((self.n, INS_C), -1, np.int64)       # the target of INTENTS (-1: none),
        self.ins_cp = np.zeros((self.n, INS_C, 3), np.float32)      # the place and whether there is one,
        self.ins_cpk = np.zeros((self.n, INS_C), bool)
        self.ins_co = np.zeros((self.n, INS_C, 3), np.float32)      # the point and whether there is one,
        self.ins_cog = np.zeros((self.n, INS_C), bool)
        self.ins_cwh = np.full((self.n, INS_C), -1.0, np.float32)   # the seconds until the enemy is expected at the point (under 0: not known)
        self.force_instr = np.full((self.n, 2), -1, np.int64)       # (row, weapon) a seat is held to (-1: not forced): a frozen moment's branch, a drill
        self.force_quiet = np.full(self.n, -1, np.int64)    # ... and the quiet field it is held to (-1: not forced)
        self.ins_q = np.zeros(self.n, np.int64)             # the instruction asks quiet
        self.ins_cspawn = np.full((self.n, INS_C), -1, np.int64)    # the candidates' spawn point (env.spawns' number; -1: the row is not about one)
        self.ins_spk = np.full(self.n, -1, np.int64)        # the spawn point of the instruction he is under (-1: none)
        self.ins_dead_t = np.full(self.n, 99.0, np.float32) # seconds since his enemy last died (99: not yet, or long ago)
        self.ins_dw = np.zeros(self.n, bool)                # ... the enemy was waiting to respawn at the last frame
        self.ins_heard_t = np.full(self.n, 99.0, np.float32)        # seconds since HE last heard the enemy (not seen: placed by a sound)
        self.ins_noise = np.full(self.n, 99.0, np.float32)  # seconds since he last made a footstep or a jump (the heard events; a readout)
        self.ins_s0 = np.zeros(self.n, np.float32)          # (the wake) the most he has believed the enemy's stack to be since the last wake (or since the instruction was given)
        self.ins_s00 = np.zeros(self.n, np.float32)         # ... his belief of it when the instruction was given
        self.ins_sok = np.zeros(self.n, bool)               # ... he has had a belief of it since then
        self.ins_wake_f = np.full(self.n, 9999, np.int64)   # ... frames since the last wake
        self.ins_norow = np.zeros(3, np.float64)            # the readings counted: living network seats, with no valid real row, on a map without tables
        self.ins_bind_a = np.full(self.n, -1, np.int64)     # the weapon key's action the instruction set this frame (-1: his own)
        self.ins_bind_n = np.zeros(4, np.float64)           # ... this frame's counts (stats["ins_bind"])
        self.intent_ins = np.zeros(self.n, bool)            # his target was set by an instruction at the last intend()
        self.ins_pain_p = np.full(self.n, 99.0, np.float32) # ... the pain sound's clock at the last frame (a clock that went back: a pain sound heard)
        self.ins_chunk_t = np.full(self.n, 99.0, np.float32)        # (the pattern's moments) seconds since his last chunk hit on the living enemy
        self.ins_vis_t = np.zeros(self.n, np.float32)       # ... seconds the enemy has been in his view without a break (0: not in it)
        self.ins_gap = np.zeros(self.n, np.float32)         # ... the seconds he was out of it before that
        self.ins_unseen = np.zeros(self.n, np.float32)      # ... seconds the enemy has been out of his view
        self.last_spawn = np.full(self.n, -1, np.int64)     # the spawn point (env.spawns' number) he last started from
        self.ins_spn = None                                 # the spawn points' walking points, and from which points each is seen within reach
        self.ins_spfire = None
        self.ins_drill = np.zeros(self.n, bool)             # (DRILL_INS_P) the seat is in a drill: its instruction is the script's, not the head's
        self.ins_drill_t = np.zeros(self.n, np.float32)     # ... seconds of it left
        self.ins_drill_arm = np.zeros(self.n, bool)         # ... drawn for one, waiting for a verb it can be given
        self.ins_drill_w = np.zeros(self.n, np.float32)     # ... seconds it still waits
        self.ins_rt = np.zeros(self.M, np.float32)          # ... each match's clock at the last frame (a clock that went back: a start)
        self.ins_rt_ok = False
        self.ins_dtick = 0
        self.ins_rng = np.random.default_rng(int(su.seed) + 772101)    # the drills' own stream
        self.int_tick = 0
        self.intent_seek = 0.0                              # reward per second of the chosen way gained
        self.item_loss = 0.5                                # an enemy's mega or red costs this share of its pickup reward

    def _setup_holding_places(self, su):
        """The map's holding places (the pros' file) as targets and route goals, and the map's numbers for the order (the order
        maps' file).
        Reads from the set-up's record: bsp
        Sets on the game: bsp_path, hold_feat, hold_g0, hold_n, hold_node, hold_pos, hold_tg, intent_gi, nr_tg, om"""
        # the map's holding places (sim/pro_holds/<map>.json, tools/pro_holds.py), in the file's order: the holding places' group
        self.hold_pos = np.zeros((0, 3), np.float32)        # where: a point of the walking map
        self.hold_feat = np.zeros((0, 2), np.float32)       # ... the pros' share of holds there / 10, how a pro standing there fares / 0.3
        self.hold_node = np.zeros(0, np.int64)              # ... its point of the walking map (the way to it, as an input)
        self.hold_n, self.hold_g0, self.hold_tg = 0, -1, [] # how many are targets, their first row among the route goals, and as goals of his legs' network
        holds_path = os.path.join(_paths.SIM, "pro_holds", os.path.splitext(os.path.basename(su.bsp))[0].lower() + ".json")
        if os.path.exists(holds_path):
            with open(holds_path, encoding="utf-8") as holds_file:
                places = (json.load(holds_file).get("places") or [])[:HOLD_SLOTS]
            if places:
                self.hold_pos = np.array([p_["pos"] for p_ in places], np.float32).reshape(-1, 3)
                self.hold_feat = np.array(
                    [
                        [
                            min(1.0, max(0.0, float(p_.get("share") or 0.0) / 10.0)),
                            min(1.0, max(-1.0, float(p_.get("outcome_over_expected") or 0.0) / 0.3)),
                        ]
                        for p_ in places
                    ],
                    np.float32,
                )
                if self.route is not None:
                    self.hold_node = np.asarray(self.route.locate(self.hold_pos), np.int64)
                    self.hold_g0 = self.route.add_goals(self.hold_pos)
                    assert self.hold_g0 == len(self.route_item)
                    self.hold_n = len(self.hold_pos)
                    for hold in range(self.hold_n):
                        self.intent_gi[HOLD_INTENT + hold] = self.hold_g0 + hold
                    self.hold_tg = [[float(x_) for x_ in p_] for p_ in self.hold_pos]
        self.nr_tg = []                                     # the nearby candidates' places as goals of his legs' network
        self.bsp_path = su.bsp                              # (item_race finds the map's walking table by it)
        self.om = None                                      # the map's numbers for the order (tools/order_maps.py)
        if self.route is not None:                          # (the walking seconds between points, the order's and the fight options' places)
            maps_path = os.path.join(_paths.SIM, "order_maps", os.path.splitext(os.path.basename(su.bsp))[0].lower() + ".npz")
            if os.path.exists(maps_path):
                maps = np.load(maps_path)
                n_nodes = len(self.route.nodes)
                if len(maps["nodes"]) == n_nodes and np.allclose(maps["nodes"], self.route.nodes):
                    self.om = dict(
                        vis=np.unpackbits(maps["vis"], axis=1)[:, :n_nodes].astype(bool),
                        walk=maps["walk_t"].astype(np.float32),
                        spam_pos=maps["spam_pos"],
                        spam_node=maps["spam_node"],
                        spam_kind=maps["spam_kind"],
                        spam_corr=maps["spam_corridor"],
                        spam_width=maps["spam_width"],
                        spam_pro=maps["spam_pro_w"],
                        spam_fire=np.unpackbits(maps["spam_fire"], axis=1)[:, :n_nodes].astype(bool),
                        out_pos=maps["out_pos"],
                        out_node=maps["out_node"],
                        out_kind=maps["out_kind"],
                        tele_in=maps["tele_in_node"],
                        tele_out=maps["tele_out_node"],
                    )
                else:
                    print("COMBAT: {} was made for another walking map: no order's candidates on it".format(maps_path), flush=True)

    def _step_target(self, rec):
        """His target: the intention's rule (and where it keeps silent), the openings, the head's reading of the target (intend),
        the order's points, and their counters.
        Reads from the step's record: act, n_seats, seat_ids
        Hands on: in_run, intent_before, intent_done_before, policy, seat_kind
        Changes on the game: aux_take, intent_live, intent_teach, stats, way_trips"""
        rec.policy = self.script == 0                            # policy-controlled players (for the statistics)
        self._brain_err_count()
        rec.intent_before, rec.intent_done_before = self.intent.copy(), self.intent_done.copy()
        self.intent_teach = self.intent_rule()
        self.intent_teach = np.where((np.repeat(self.kind, len(self.hp) // len(self.kind)) != NORMAL) & (self.run_k < 0), 0,
                                     self.intent_teach)     # a drill or an aim round: nothing to fetch
        self.intent_teach = np.where((self.intent_teach == 0) & rec.policy, -1, self.intent_teach)   # (-1: the trainer leaves the frame out)
        if RULE_CONTEST > 0:                                 # ... and where he believes the enemy nearer to the item it names
            contested = self._rule_contested(self.intent_teach) & rec.policy
            self.stats["rule_contest"] += (float(contested.sum()), float(((self.intent_teach > 0) & rec.policy).sum()))
            self.intent_teach = np.where(contested, -1, self.intent_teach)
        if RULE_HUNT > 0 and len(self.hp) == 2 * len(self.kind):   # ... and where hunting is reasonable (RULE_HUNT; duels)
            enemy = self._others_arr()[:, 0]
            enemy_stack = self.es_h[rec.seat_ids, self._slot(enemy)] + self.es_a[rec.seat_ids, self._slot(enemy)]
            enemy_stack = self._stack_src(enemy_stack, np.nonzero(rec.policy & (self.intent_teach > 0))[0])
            in_game = np.repeat(self.kind, len(self.hp) // len(self.kind)) == NORMAL
            sees_enemy = (
                np.asarray(self.visible, bool)[: rec.n_seats] if getattr(self, "visible", None) is not None else np.zeros(rec.n_seats, bool)
            )
            hunt_ok = (
                rec.policy
                & in_game
                & (self.run_k < 0)
                & (self.intent_teach > 0)
                & ~getattr(self, "rule_big", np.ones(rec.n_seats, bool))
                & (self.has[:, [RL, RG, LG]] & (self.ammo[:, [RL, RG, LG]] > 0)).any(1)
                & ~sees_enemy
                & (self.hp > 0)
                & (self.hp + self.armor >= enemy_stack + RULE_HUNT)
            )
            self.stats["rule_hunt"] += (float(hunt_ok.sum()), float(((self.intent_teach > 0) & rec.policy).sum()))
            self.intent_teach = np.where(hunt_ok, -1, self.intent_teach)
        if OPENINGS:                                         # the first seconds of a life at a spawn point: the pros' opening
            self._open_step(rec.policy)
        choice = (rec.act[:, 10] if rec.act.shape[1] > 10 else np.zeros(rec.n_seats, np.int64)).copy()
        rec.in_run = self.run_k >= 0
        choice[rec.in_run] = self.run_k[rec.in_run]                    # an item run: the target is given, not chosen
        self.way_trips = []                                 # (this step's trips)
        self.aux_take = []                                  # (--aux, "who gets there first") this step's takes of the mega and the red armor
        self.intend(choice, rec.policy, None)
        self._cmb_points()
        # (CONTACT_FREE) the rule's lesson, the openings' too, is silent in a free contact, from its first reading
        if self.ct_free is not None and len(self.ct_free) == rec.n_seats:
            self.intent_teach = np.where(self.ct_free & rec.policy, -1, self.intent_teach)
        self.intent_live = self.intent_live & ~rec.in_run       # (and the intention head is not trained on those frames)
        if OPENINGS:                                         # ... how often his reading is the opening's label
            opening_named = (self.op_lab > 0) & self.intent_live & self._counted(rec.seat_ids)
            self.stats["open"][5:7] += (float(opening_named.sum()), float((opening_named & (self.intent == self.op_lab)).sum()))
        self.stats["intent_trips"][0] += int((self.intent_changed & (self.intent > 0)).sum())
        self.stats["intent_trips"][2] += int((self.intent_changed & (rec.intent_before > 0) & ~rec.intent_done_before).sum())
        self.stats["intent_frames"] += np.bincount(self.intent[rec.policy], minlength=len(INTENTS))
        rec.seat_kind = np.repeat(self.kind, self.G)

    def _step_way_pay(self, rec):
        """The way to his target pays as he goes (seconds gained while the item is up or coming up in time), a trip given up
        gives its pay back, a change of target costs; the pace and speed pay.
        Reads from the step's record: has_target, in_run, intent_before, intent_done_before, item_soon, n_seats, pay_game, reward,
            seat_ids, state, way_gained, way_left, way_pay_now, way_pays
        Hands on: has_target, item_soon, pay_game, reward, round_over, way_gained, way_left, way_pay_now, way_pays
        Changes on the game: _speed_run_pay_now, intent_best, intent_fast, intent_gone, intent_paid, intent_phi0, pace_g, stats"""
        rec.round_over = np.zeros(rec.n_seats, bool)
        if self.route is not None:
            # The chosen way pays as he goes (see INTENTS): seconds of it gained, while the item is up or comes up before
            # he can be there. Only steady movement counts; a changed intention starts a new count.
            route = self.route
            node = route.locate(rec.state[:, :3])
            goal = self._trip_goal(self.intent, node)
            other_ways = self._alt()
            for seats_on, ways in other_ways:                              # (a jump run, or jumps open in games: the ways with those jumps)
                goal[seats_on] = self._trip_goal(self.intent[seats_on], node[seats_on], ways, who=np.nonzero(seats_on)[0])
            rec.has_target = goal >= 0
            goal_row = np.maximum(goal, 0)
            way_s = self._ways_rows(route).T[goal_row, node]          # (ENEMY_WAY: the hunting seats' rows; else the field itself)
            for seats_on, ways in other_ways:
                way_s = np.where(seats_on, self._ways_rows(ways).T[goal_row, node], way_s)
            rec.way_left = np.where(rec.has_target, way_s + _norm(route.nodes[node] - rec.state[:, :3], axis=1) / 320.0, 0.0)
            group = np.arange(rec.n_seats) // (self._others_arr().shape[1] + 1)
            item = np.array(self.route_item)[np.minimum(goal_row, len(self.route_item) - 1)]   # (a holding place's row is no item's: "soon" below)
            rec.item_soon = self.item_up[group, item] | (self.item_t[group, item] < rec.way_left + 5.0) | (self.intent >= EN_INTENT)
            gone_before = self.intent_gone.copy()
            goal_col = np.minimum(goal_row, self.bel_t.shape[1] - 1)
            respawn_s = np.array([float(self.item_def[i_][2]) for i_ in item], np.float32)
            since_taken_s = self.bel_t[np.arange(rec.n_seats), goal_col]
            soon_believed = (
                (since_taken_s >= respawn_s)
                | (np.maximum(0.0, respawn_s - since_taken_s) < rec.way_left + 5.0)
                | (self.intent >= EN_INTENT)
            )
            self.intent_gone = rec.has_target & ~soon_believed & (self.intent > 0) & (self.intent < HOLD_INTENT)
            hunting, sees_enemy = self.note_hunt(rec.has_target)           # nothing is known of him any more
            self._cmb_arrive()
            self._fg_note()
            self.stats["en_frames"] += np.array(
                [
                    (hunting & (self.script == 0) & (self.hp > 0)).sum(),
                    (hunting & self.legs_on).sum(),
                    (hunting & sees_enemy & (self.script == 0)).sum(),
                ],
                np.float64,
            )
            if self.hold_n:                                  # a holding place as the target: reached where he stands at it,
                to_hold = self.intent >= HOLD_INTENT             # given up where no way leads to it
                at_hold, arrived = self.note_holds()
                self.intent_gone = self.intent_gone | (to_hold & (~rec.has_target | (way_s >= 1e8)))
                holding_live = to_hold & (self.script == 0) & (self.hp > 0)
                arrived = arrived & holding_live
                self.stats["intent_trips"][1] += int(arrived.sum())
                self.stats["intent_reach"] += float(self.intent_t[arrived].sum())
                self.stats["hold_frames"] += np.array(
                    [
                        holding_live.sum(),
                        (holding_live & self.legs_on).sum(),
                        (holding_live & at_hold).sum(),
                        (holding_live & np.asarray(self.visible, bool)[: len(holding_live)]).sum(),
                        arrived.sum(),
                        np.hypot(rec.state[:, 3], rec.state[:, 4])[holding_live & ~at_hold].sum(),
                    ],
                    np.float64,
                )
            self.intent_phi0 = np.where(self.intent_changed, np.maximum(rec.way_left, 1.0), self.intent_phi0).astype(np.float32)
            # Only ground never reached before on this trip pays (the least seconds-to-go so far): the walk back after a fall is
            # not paid again, and a trip pays at most its item and never less than 0.
            self.intent_best = np.where(self.intent_changed, rec.way_left, self.intent_best).astype(np.float32)
            rec.way_gained = np.maximum(0.0, self.intent_best - rec.way_left)
            self.intent_best = np.minimum(self.intent_best, rec.way_left).astype(np.float32)
            # (RJ_RUN_P: nothing for the way in a rocket jump run)
            rec.way_pays = rec.has_target & rec.item_soon & ~self.intent_changed & ~self.intent_done & (self.script == 0) & (self.hp > 0) & ~self.rjrun
            if self.hold_n:                                  # (nothing is paid for the way to a holding place, nor for speed on it)
                rec.way_pays = rec.way_pays & (self.intent < HOLD_INTENT)
            rec.way_pays = rec.way_pays & (self.intent != EN_INTENT)
            worth = self.item_reward * np.array(INTENT_VALUE, np.float32)[self.intent]      # the whole way is worth the pickup
            # a trip given up pays nothing; one whose item another player took is not given up
            given_up = self.intent_changed & (rec.intent_before > 0) & ~rec.intent_done_before & ~rec.in_run & ~gone_before[:len(rec.intent_before)]
            rec.reward -= self.intent_paid * given_up
            self._pt("way_claw", rec.seat_ids, -(self.intent_paid * given_up))
            speed_part = np.where(self.intent_paid > 0, self.intent_fast, 0.0)      # the part of it that was pay for speed (a new life
            rec.pay_game -= (self.intent_paid - speed_part) * given_up              # put intent_paid to nothing: _fresh)
            self.intent_fast = np.where(given_up | self.intent_done, 0.0, speed_part).astype(np.float32)
            self.intent_paid = np.where(given_up | self.intent_done, 0.0, self.intent_paid).astype(np.float32)
            rec.way_pay_now = self.intent_seek * worth * rec.way_gained / self.intent_phi0 * rec.way_pays
            changed = self.intent_changed                    # a change of target costs INTENT_SWITCH
            rec.reward += rec.way_pay_now - INTENT_SWITCH * (changed & (rec.intent_before > 0) & ~rec.in_run)
            self._pt("way", rec.seat_ids, rec.way_pay_now)
            rec.pay_game += rec.way_pay_now - INTENT_SWITCH * (changed & (rec.intent_before > 0) & ~rec.in_run)
            self.intent_paid = (self.intent_paid + rec.way_pay_now).astype(np.float32)
            if self.hold_n:                                  # (leaving a holding place costs nothing, as leaving "nothing")
                hold_refund = INTENT_SWITCH * (changed & (rec.intent_before >= HOLD_INTENT) & ~rec.in_run)
                rec.reward += hold_refund
                rec.pay_game += hold_refund
            if PACE_PAY or SPEED_PAY or SPEED_PAY_RUN:       # faster than running pace on his way, nobody about
                self._way_speed_pay(rec)
            self._ps("intent_switch", rec.reward)

    def _way_speed_pay(self, rec):
        """(_step_way_pay) faster than running pace on his way to his target with nobody about: the pace pay, and the speed pay of
        each stretch of new ground (also in item runs, SPEED_PAY_RUN); both are part of the trip's pay (given back if the trip is
        given up). Reads from the step's record: in_run, n_seats, reward, seat_ids, state, way_gained, way_pays.
        Changes on the record: reward. Changes on the game: _speed_run_pay_now, intent_fast, intent_paid, pace_g, stats"""
        if getattr(self, "pace_g", None) is None or len(self.pace_g) != rec.n_seats:
            self.pace_g = np.zeros(rec.n_seats, np.float32)     # new ground gained lately (seconds of the way; 0.5 = running pace)
        self.pace_g = (0.95 * self.pace_g + np.where(rec.way_pays, rec.way_gained, 0.0)).astype(np.float32)
        speed_xy_ups = np.hypot(rec.state[:, 3], rec.state[:, 4])
        trip = rec.way_pays & ~rec.in_run & ~self.visible & (self.seen_t > 1.5)
        if SPEED_LOS:                                        # (SPEED_LOS) out of his line of sight, whichever way he faces
            check = np.nonzero(trip & (speed_xy_ups > SPEED_LO))[0]
            if len(check):
                eyes = self._eye(rec.state)[check]
                for other in self._others_arr()[check].T:   # (every other player of his group)
                    in_sight = self._los(eyes, rec.state[other, :3] + np.array([0, 0, 8.0], np.float32))
                    in_sight &= _norm(rec.state[other, :3] - rec.state[check, :3], axis=1) < 4000
                    in_sight &= self.rsp_wait[other] <= 0
                    trip[check[in_sight]] = False
        fast = trip & (self.pace_g > 0.3)
        pace_pay = PACE_PAY * DT * _clip(speed_xy_ups / 320.0 - 1.0, 0.0, 1.0) * fast
        if SPEED_PAY or SPEED_PAY_RUN:                       # per stretch of new ground, by the speed he covers it at (see SPEED_PAY)
            new_ground_s = np.minimum(np.where(rec.way_pays, rec.way_gained, 0.0), 3.0 * DT)     # (a teleporter's leap counts as three frames' running)
            speed_share = (320.0 / SPEED_HI) * new_ground_s * _clip((speed_xy_ups - SPEED_LO) / (SPEED_HI - SPEED_LO), 0.0, 1.0)
            paid_in_run = rec.in_run & (self.script == 0) & (self.hp > 0) & ~self.rjrun     # (RJ_RUN_P: nor for speed)
            pace_pay = pace_pay + SPEED_PAY * speed_share * trip
            rec.reward += SPEED_PAY_RUN * speed_share * paid_in_run
            self._speed_run_pay_now = (SPEED_PAY_RUN * speed_share * paid_in_run).astype(np.float32)     # (JRUN_SPEED_BACK) given back with a failed try
            self._pt("speed_run", rec.seat_ids, SPEED_PAY_RUN * speed_share * paid_in_run)
            self.stats["speed_pay"] += float((SPEED_PAY * speed_share * trip).sum())
            self.stats["speed_pay_run"] += float((SPEED_PAY_RUN * speed_share * paid_in_run).sum())
            self.stats["speed_frames"] += int(((speed_share > 0) & (trip | paid_in_run)).sum())
        rec.reward += pace_pay
        self._pt("speed", rec.seat_ids, pace_pay)
        self.intent_paid = (self.intent_paid + pace_pay).astype(np.float32)     # a trip given up gives it back
        self.intent_fast = (self.intent_fast + pace_pay).astype(np.float32)     # ... as pay for speed, not the game's
        self.stats["pace_pay"] += float(pace_pay.sum())
        self.stats["pace_frames"] += int((fast & (speed_xy_ups > 320.0)).sum())
        self.stats["trip_frames"] += int(trip.sum())
        self.stats["trip_speed"] += float(speed_xy_ups[trip].sum())
