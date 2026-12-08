"""Jump run-up planning, solid fixes, stuck starts, and jump-way setup (from game_jumps)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameJumpsPlanPart:
    """jump-way planning, run-up/far-spot selection, and jump setup"""

    def _jump_solid_fix(self):
        """(JUMP_SOLID_FIX) the near and far start spots of every jump's entries where the player box (as w.reset puts
        him: 9 u above the node) is inside something solid are left out; an entry left with no near spot gets the nearest
        free spot round its first one (stored in jnode_fix), or is dropped, and a jump with no entry left is not drawn"""
        box_lo, box_hi = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])

        def is_free(origin):
            origin = np.asarray(origin, np.float32)
            return not self.w.trace(origin, origin + np.array([0.0, 0.0, 0.1], np.float32), box_lo, box_hi)["startsolid"]

        def has_floor(origin):
            origin = np.asarray(origin, np.float32)
            return self.w.trace(origin, origin - np.array([0.0, 0.0, 48.0], np.float32), box_lo, box_hi)["fraction"] < 1.0

        self.jnode_fix = {}
        self.jsolid_log = []
        for jump in list(self.jump_tries):
            kept = []
            for entry, (goal, starts, ways_idx) in enumerate(self.jump_tries[jump]):
                ways = self.jfields[ways_idx]
                free = np.array([is_free(ways.nodes[int(node)] + np.array([0.0, 0.0, 9.0])) for node in starts], bool)
                if (jump, entry) in self.jump_far:
                    far_spots = self.jump_far[(jump, entry)]
                    far_free = np.array([is_free(ways.nodes[int(node)] + np.array([0.0, 0.0, 9.0])) for node in far_spots], bool)
                    if far_free.any():
                        self.jump_far[(jump, entry)] = far_spots[far_free]
                    else:
                        del self.jump_far[(jump, entry)]
                if free.any():
                    if not free.all():
                        self.jsolid_log.append((jump, entry, int((~free).sum()), len(free)))
                    kept.append((len(kept), entry, (goal, np.asarray(starts)[free], ways_idx)))
                    continue
                first_node = int(starts[0])
                first_spot = np.array(ways.nodes[first_node], np.float64) + np.array([0.0, 0.0, 9.0])
                fix = None
                for lift in range(0, 36, 4):
                    for dx, dy in ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8), (16, 0), (-16, 0), (0, 16), (0, -16),
                                   (12, 12), (-12, 12), (12, -12), (-12, -12)):
                        spot = first_spot + np.array([dx, dy, lift])
                        if is_free(spot) and has_floor(spot):
                            fix = spot
                            break
                    if fix is not None:
                        break
                if fix is None:
                    self.jsolid_log.append((jump, entry, len(free), len(free), "dropped"))
                    continue
                self.jnode_fix[(ways_idx, first_node)] = fix - np.array([0.0, 0.0, 9.0])
                self.jsolid_log.append((jump, entry, len(free), len(free), "moved", [round(float(coord)) for coord in fix - first_spot]))
                kept.append((len(kept), entry, (goal, np.array([first_node], np.int64), ways_idx)))
            if kept:                                         # (the far spots follow their entries' new places)
                self.jump_far = {
                    (other_jump, other_entry): spots for (other_jump, other_entry), spots in self.jump_far.items() if other_jump != jump
                } | {
                    (jump, new_entry): self.jump_far[(jump, old_entry)]
                    for new_entry, old_entry, _ in kept
                    if (jump, old_entry) in self.jump_far
                }
                self.jump_tries[jump] = [try_entry for _, _, try_entry in kept]
            else:
                del self.jump_tries[jump]
                self.jump_far = {(other_jump, other_entry): spots for (other_jump, other_entry), spots in self.jump_far.items()
                                 if other_jump != jump}

    def _jump_runup(self):
        """(JUMP_RUNUP) per real jump and entry: the spots whose way has this jump first, by seconds of way to its
        take-off (every way of the entry's field, not only those to the nearest item); run-up spots JUMP_RUNUP_LO to
        JUMP_RUNUP_HI s back for the fast jumps and for entries whose near spots are all on the take-off's lip (those
        left out); far spots (JUMP_FAR_LO to JUMP_FAR_HI s) where an entry has none. Spots in solid are left out."""
        box_lo, box_hi = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])
        route = self.route
        self.jrunup_log = []
        self.jrunup_line = set()                         # (jump, entry): run-up spots on the jump's line (route nodes), run at A

        def is_free(node, field_ways):
            origin = np.asarray(field_ways.nodes[int(node)] + np.array([0.0, 0.0, 9.0]), np.float32)
            return not self.w.trace(origin, origin + np.array([0.0, 0.0, 0.1], np.float32), box_lo, box_hi)["startsolid"]

        for jump, entries in list(self.jump_tries.items()):
            if jump >= self.n_real_jumps:
                continue
            takeoff = self.jump_a[jump]
            fast = float(self.jumps[jump].get("need", 0.0)) >= JUMP_RUNUP
            for entry, (goal, starts, ways_idx) in enumerate(list(entries)):
                ways = self.jfields[ways_idx]
                next_node, jump_link = ways.next[goal], ways.jlink[goal]
                at_node = np.arange(len(next_node))
                takeoff_node = np.full(len(next_node), -1, np.int64)
                walking = ways.T[goal] < 1e8
                for _ in range(400):
                    link = jump_link[at_node]
                    at_jump = walking & (link >= 0)
                    takeoff_node[at_jump & (link == jump)] = at_node[at_jump & (link == jump)]
                    walking &= ~at_jump & (next_node[at_node] >= 0)
                    if not walking.any():
                        break
                    at_node = np.where(walking, next_node[at_node], at_node)
                leads_in = (takeoff_node >= 0) & ~route.dead
                secs_to_takeoff = np.where(leads_in, ways.T[goal] - ways.T[goal, np.maximum(takeoff_node, 0)], -1.0)

                def spots_between(lo_s, hi_s, fall_back=True):
                    chosen = np.nonzero(leads_in & (secs_to_takeoff >= lo_s) & (secs_to_takeoff <= hi_s))[0]
                    if fall_back and not len(chosen) and leads_in.any() and float(secs_to_takeoff.max()) > 0:
                        chosen = np.nonzero(
                            leads_in & (secs_to_takeoff >= 0.8 * min(float(secs_to_takeoff.max()), hi_s)) & (secs_to_takeoff > 0)
                        )[0]
                    return np.array([node for node in chosen if is_free(node, ways)], np.int64)

                start_nodes = np.asarray(starts)
                off_lip = np.array(
                    [
                        math.hypot(float(ways.nodes[int(node)][0] - takeoff[0]), float(ways.nodes[int(node)][1] - takeoff[1])) >= 40.0
                        for node in start_nodes
                    ],
                    bool,
                )
                on_lip_only = not off_lip.any()
                if off_lip.any() and not off_lip.all():
                    self.jump_tries[jump][entry] = (goal, start_nodes[off_lip], ways_idx)
                if fast or on_lip_only:
                    runup = spots_between(JUMP_RUNUP_LO, JUMP_RUNUP_HI)
                    kind = "way"
                    if len(runup) < 5:                       # (almost) no way leads in: a straight run-up behind the take-off,
                        line_spots = self._jump_line_spots(jump)     # on the jump's line, level and clear, instead
                        if len(line_spots) > len(runup):
                            runup, kind = line_spots, "line"
                            self.jrunup_line.add((jump, entry))
                    if len(runup):
                        self.jrunup[(jump, entry)] = runup
                        # far spots all nearer than 200 u are dropped: a run-up is longer (JUMP_FAR's fall-back on a short way
                        # gave such spots: Cure 8 began at 103 u half the time)
                        far_spots = self.jump_far.get((jump, entry), ())
                        if len(far_spots) and max(math.hypot(float(ways.nodes[int(node)][0] - takeoff[0]),
                                                             float(ways.nodes[int(node)][1] - takeoff[1])) for node in far_spots) < 200.0:
                            del self.jump_far[(jump, entry)]
                    elif on_lip_only:                        # only a lip to start on and nothing behind it: not practised
                        kind = "dropped"                     # (Toxicity 7: he slid off on every try)
                    self.jrunup_log.append((int(self.jumps[jump]["id"]), entry, "fast" if fast else "lip", kind, len(runup)))
                if on_lip_only and (jump, entry) not in self.jrunup:
                    continue
                if (jump, entry) not in self.jump_far:
                    far_found = spots_between(JUMP_FAR_LO, JUMP_FAR_HI, False)     # (no fall-back: it gave spots by the edge)
                    if len(far_found):
                        self.jump_far[(jump, entry)] = far_found
                        self.jrunup_log.append((int(self.jumps[jump]["id"]), entry, "far", len(far_found)))

    def _jump_runup_drop(self):
        """(JUMP_RUNUP) the entries logged "dropped" out of jump_tries (a jump with none left is not drawn)"""
        for jump_id, entry, _, kind, _ in [item for item in self.jrunup_log if item[3] == "dropped"]:
            jump = [idx for idx, jump_def in enumerate(self.jumps) if int(jump_def["id"]) == jump_id][0]
            self.jump_tries[jump][entry] = None
        for jump in list(self.jump_tries):
            kept = [(idx, item) for idx, item in enumerate(self.jump_tries[jump]) if item is not None]
            if len(kept) == len(self.jump_tries[jump]):
                continue
            far = {
                (jump, new_entry): self.jump_far[(jump, old_entry)]
                for new_entry, (old_entry, _) in enumerate(kept)
                if (jump, old_entry) in self.jump_far
            }
            runup = {
                (jump, new_entry): self.jrunup[(jump, old_entry)]
                for new_entry, (old_entry, _) in enumerate(kept)
                if (jump, old_entry) in self.jrunup
            }
            line = {(jump, new_entry) for new_entry, (old_entry, _) in enumerate(kept) if (jump, old_entry) in self.jrunup_line}
            self.jump_far = {key: spots for key, spots in self.jump_far.items() if key[0] != jump} | far
            self.jrunup = {key: spots for key, spots in self.jrunup.items() if key[0] != jump} | runup
            self.jrunup_line = {key for key in self.jrunup_line if key[0] != jump} | line
            if kept:
                self.jump_tries[jump] = [item for _, item in kept]
            else:
                del self.jump_tries[jump]

    def _jump_line_spots(self, k):
        """(JUMP_RUNUP) the route's nodes 200 to 700 u behind jump k's take-off, within 50 deg of its line (landing to
        take-off, carried on), within 40 u of its height, the player box free there and clear all the way to the take-off"""
        box_lo, box_hi = np.array([-15.0, -15.0, -24.0]), np.array([15.0, 15.0, 32.0])
        takeoff, landing = np.asarray(self.jump_a[k], np.float64), np.asarray(self.jump_b[k], np.float64)
        back_dir = (takeoff - landing)[:2] / max(1e-6, float(np.hypot(*(takeoff - landing)[:2])))
        nodes = np.asarray(self.route.nodes, np.float64)
        from_takeoff = nodes[:, :2] - takeoff[:2]
        dist_units = np.hypot(from_takeoff[:, 0], from_takeoff[:, 1])
        cos_off_line = (from_takeoff @ back_dir) / np.maximum(dist_units, 1e-6)
        candidates = np.nonzero(
            (dist_units >= 200.0)
            & (dist_units <= 700.0)
            & (cos_off_line >= np.cos(np.radians(50.0)))
            & (np.abs(nodes[:, 2] - takeoff[2]) <= 40.0)
            & ~self.route.dead
        )[0]
        spots = []
        takeoff_box = (takeoff + np.array([0.0, 0.0, 9.0])).astype(np.float32)
        for node in candidates:
            origin = (nodes[node] + np.array([0.0, 0.0, 9.0])).astype(np.float32)
            start_trace = self.w.trace(origin, origin + np.array([0.0, 0.0, 0.1], np.float32), box_lo, box_hi)
            if start_trace["startsolid"]:
                continue
            if self.w.trace(origin, takeoff_box, box_lo, box_hi)["fraction"] >= 0.999:
                spots.append(int(node))
        return np.array(spots, np.int64)


    def _jump_far_spots(self):
        """(JUMP_FAR_P) per jump and entry of jump_tries: the spots JUMP_FAR_LO to JUMP_FAR_HI seconds of way before its
        take-off whose way to the entry's goal has that jump as the first one ahead (and, for an item, leads to the nearest
        of its kind); with less way, the farthest fifth of what there is"""
        route = self.route
        for jump, entries in self.jump_tries.items():
            for entry, (goal, starts, ways_idx) in enumerate(entries):
                ways = self.jfields[ways_idx]
                next_node, jump_link = ways.next[goal], ways.jlink[goal]
                n_nodes = len(next_node)
                at_node = np.arange(n_nodes)
                takeoff_node = np.full(n_nodes, -1, np.int64)              # the take-off spot of the first jump ahead, if it is jump k
                walking = ways.T[goal] < 1e8
                for _ in range(400):
                    link = jump_link[at_node]
                    at_jump = walking & (link >= 0)
                    takeoff_node[at_jump & (link == jump)] = at_node[at_jump & (link == jump)]
                    walking &= ~at_jump & (next_node[at_node] >= 0)
                    if not walking.any():
                        break
                    at_node = np.where(walking, next_node[at_node], at_node)
                leads_in = (takeoff_node >= 0) & ~route.dead
                if ways_idx not in self.jfield_land:
                    same_kind = self.intent_more.get(INTENTS.index(self.route_goal[goal]), np.array([goal], np.int64))
                    leads_in &= ways.T[goal] <= ways.T[same_kind].min(0) + 1e-6
                if not leads_in.any():
                    continue
                secs_to_takeoff = np.where(leads_in, ways.T[goal] - ways.T[goal, np.maximum(takeoff_node, 0)], -1.0)
                chosen = np.nonzero(leads_in & (secs_to_takeoff >= JUMP_FAR_LO) & (secs_to_takeoff <= JUMP_FAR_HI))[0]
                if not len(chosen):
                    chosen = np.nonzero(leads_in & (secs_to_takeoff >= 0.8 * float(secs_to_takeoff.max())) & (secs_to_takeoff > 0))[0]
                if len(chosen):
                    self.jump_far[(jump, entry)] = chosen.astype(np.int64)


    def _setup_runs_and_legs(self, su):
        """The jump runs' state and the run targets' weights by intention, the blind-shot places, the legs' switch and its labels'
        state, the open jumps of this map (JUMP_OPEN).
        Reads from the set-up's record: bsp, seed
        Hands on: open_jumps
        Sets on the game: _all_jlinks, _replaced, count_even, jfield_land, jfields, jrun, jrun_edge, jrun_f, jrun_far, jrun_it, jrun_k,
            jrun_lift, jrun_new, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_t, jump_a, jump_b, jump_far, jump_lab_off, jump_open,
            jump_run_p, jump_tries, jumps, jw_n, jw_s, legs, legs_held, legs_keep_who, legs_lab, legs_live, legs_no, legs_on, legs_run,
            legs_sp0, legs_tick, legs_was, legs_wh, rng_keep, route_all, route_j, route_o, run_tw, solo_now, spam_places, teach_runs"""
        self.jumps, self.route_j, self.jump_tries = [], None, {}     # JUMPS: the pros' jumps, his ways with them, jump -> [(goal, start points, ways)]
        self.jfields = []                                   # ... the sets of ways of a jump run's players (0: route_j; JUMP_ALL: one more a jump)
        self.jrun_f = np.zeros(self.n, np.int64)            # ... which of them his try has
        self.jrun_past = np.zeros(self.n, bool)             # ... he has landed at the jump's landing (over it or not): the item is the goal
        self.jump_lab_off = np.zeros(0, bool)               # ... per jump: no teacher's labels before its landing (sim/jump_labels.json)
        self.jump_run_p = S.JUMP_RUN_P                      # share of the playing time in jump runs
        self.run_tw = None                                  # ... the map's weights by intention (None: no row for this map)
        try:
            with open(RUN_TARGETS, encoding="utf-8") as targets_file:
                map_targets = json.load(targets_file).get(os.path.splitext(os.path.basename(su.bsp))[0].lower())
            if isinstance(map_targets, dict) and map_targets:
                self.run_tw = {
                    INTENTS.index(intent_name): float(weight)
                    for intent_name, weight in map_targets.items()
                    if intent_name in INTENTS and float(weight) > 0
                }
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
        self.jw_s = np.full(64, 0.5)                        # (JUMP_WEIGHT) per jump of this map: his success, his tries counted
        self.jw_n = np.zeros(64)
        self.jfield_land = set()                            # the sets of ways (jfields) whose goal row leads to a jump's landing first
        self.jump_far = {}                                  # (JUMP_FAR_P) (jump, its entry in jump_tries) -> the far starting spots
        self._replaced = False                              # a try began inside this step: the state is read again at its end
        self.count_even = False                             # the jump counters count the even seats only (the trainer: those are always his)
        self.spam_places = np.zeros((0, 3), np.float32)     # BLIND_PLACES: where the pros' blind shots land on this map
        if BLIND_PLACES > 0:
            places_file = os.path.join(_paths.SIM, "pro_places", os.path.splitext(os.path.basename(su.bsp))[0] + ".json")
            if os.path.exists(places_file):
                self.spam_places = np.array([place["pos"] for place in json.load(open(places_file))["places"]], np.float32).reshape(-1, 3)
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
        self.rng_keep = np.random.default_rng([abs(int(su.seed)), 0xC1])    # ... the draws' own random stream,
        self.legs_run = np.zeros(self.n, np.int64)          # ... his frames with a label in a row (the counters' run),
        self.legs_sp0 = np.zeros(self.n, np.float32)        # ... his speed over the ground as that run began
        self.teach_runs = "all"                             # the key labels of this map's runs (the trainer's --teacher-skip): "all";
        #   "jump": none in item runs, the movement teacher's in jump runs; "none": none (a map its pupil fails on)
        self.jump_a = self.jump_b = np.zeros((0, 3), np.float32)
        self.route_o = None                                 # JUMP_OPEN: his ways outside jump runs, with the jumps that are open
        self.route_all = None                               # the route graph with all the pros' gap links (pro_gaps): never made
        self._all_jlinks = None
        open_jumps = {}
        for part in JUMP_OPEN.split(";"):
            if ":" in part:
                open_jumps[part.split(":")[0].strip()] = {int(jump_id) for jump_id in part.split(":")[1].split(",") if jump_id.strip()}
        open_jumps = self.jump_open = open_jumps.get(os.path.splitext(os.path.basename(su.bsp))[0], set())
        su.open_jumps = open_jumps

    def _setup_jump_ways(self, su):
        """The pros' jumps of this map: his ways with them (the open ones, the practised ones), the tries a jump run can start
        from, and their start spots (the pros' run-ups, the stuck spots, the run-up lines, the jumps left out of practice).
        Reads from the set-up's record: bsp, open_jumps
        Sets on the game: _all_jlinks, jdrop_ok, jfields, jfocus, jrunup, jrunup_line, jstart, jump_a, jump_b, jump_far, jump_lab_off,
            jump_tries, jumps, n_real_jumps, route_j, route_o, stuck_names"""
        if (JUMPS or su.open_jumps) and self.route is not None:
            self.jumps = JL.load(os.path.splitext(os.path.basename(su.bsp))[0], also=su.open_jumps)
            if self.jumps:
                route = self.route
                links = self._all_jlinks = JL.links(self.jumps, route.nodes, route.locate, ok=~route.dead)
                if su.open_jumps:
                    open_ways = self.route_o = route.linked([link for link in links if self.jumps[link[3]]["id"] in su.open_jumps], self.jumps)
                    open_ways.walk, open_ways.T_walk = open_ways.next, route.T_walk
            if self.jumps and JUMPS:
                ways = self.route_j = route.linked(links, self.jumps)
                ways.walk, ways.T_walk = ways.next, route.T_walk
                self.jump_a = np.array([each_jump["a"] for each_jump in self.jumps], np.float32).reshape(-1, 3)
                self.jump_b = np.array([each_jump["b"] for each_jump in self.jumps], np.float32).reshape(-1, 3)
                for goal, goal_label in enumerate(self.route_goal):
                    same_kind = self.intent_more.get(INTENTS.index(goal_label), np.array([goal], np.int64))
                    nearest_of_kind = ways.T[goal] <= ways.T[same_kind].min(0) + 1e-6  # (the item of its kind his way leads to from there)
                    for jump in range(len(self.jumps)):
                        starts = np.nonzero(
                            (ways.ji[goal] == jump)
                            & (ways.jd[goal] > JL.run_up(self.jumps[jump]["need"]))
                            & (ways.jd[goal] < 1300.0)
                            & ~route.dead
                            & nearest_of_kind
                        )[0]
                        if len(starts):
                            self.jump_tries.setdefault(jump, []).append((goal, starts, 0))
                self.jfields = [ways]
                self.jump_lab_off = np.zeros(len(self.jumps), bool)
                map_name = os.path.splitext(os.path.basename(su.bsp))[0]
                self.jstart = {}                             # (PRO_JSTART_P) jump index -> the pros' run-up states
                self.stuck_names = []                        # (STUCK_STARTS) [(index into the jump lists, its name)]
                starts_file = os.path.join(_paths.SIM, "pro_jump_starts", map_name + ".npz")
                if PRO_JSTART_P > 0 and os.path.exists(starts_file):
                    pro_starts = np.load(starts_file)
                    for jump, jump_def in enumerate(self.jumps):
                        rows = (pro_starts["jump_id"] == jump_def["id"]) & (pro_starts["lead"] <= PRO_JSTART_MAXLEAD)
                        if rows.any():
                            self.jstart[jump] = (pro_starts["pos"][rows], pro_starts["vel"][rows], pro_starts["yaw"][rows])
                self.jfocus = np.array([JUMP_FOCUS_W if each_jump["id"] in JUMP_FOCUS.get(map_name, ()) else 1.0 for each_jump in self.jumps])
                self.jdrop_ok = np.array([each_jump["id"] in self.jump_open for each_jump in self.jumps], bool)   # (JUMP_KEEP_CLOSED)
                labels_file = os.path.join(_paths.SIM, "jump_labels.json")
                if os.path.exists(labels_file):
                    labels_off = set(json.load(open(labels_file)).get("off", {}).get(os.path.splitext(os.path.basename(su.bsp))[0], []))
                    self.jump_lab_off = np.array([each_jump["id"] in labels_off for each_jump in self.jumps], bool)
                self._jump_ways_for_free_jumps(route, ways, links)
                if JUMP_FAR_P > 0:
                    self._jump_far_spots()
                self.n_real_jumps = len(self.jumps)
                if STUCK_STARTS:                             # (STUCK_STARTS) the spots he gets stuck at, as tries after the jumps
                    self._stuck_start_tries(route, ways, map_name)
                if JUMP_SOLID_FIX:                           # (JUMP_SOLID_FIX) no start spot inside something solid
                    self._jump_solid_fix()
                self.jrunup = {}                             # (JUMP_RUNUP) (jump, entry) -> run-up start spots
                self.jrunup_line = set()
                if JUMP_RUNUP > 0:
                    self._jump_runup()
                    self._jump_runup_drop()
                skipped = JUMP_SKIP.get(map_name, set())     # (JUMP_SKIP) the jumps the owner left out of practice
                for jump in [tried for tried in list(self.jump_tries) if tried < self.n_real_jumps and int(self.jumps[tried]["id"]) in skipped]:
                    del self.jump_tries[jump]
                    self.jump_far = {key: spots for key, spots in self.jump_far.items() if key[0] != jump}
                    self.jrunup = {key: spots for key, spots in self.jrunup.items() if key[0] != jump}
                    self.jrunup_line = {key for key in self.jrunup_line if key[0] != jump}
                    self.jstart.pop(jump, None)

    def _jump_ways_for_free_jumps(self, route, ways, links):
        """(JUMP_ALL) the jumps that have no try yet (no item's way takes them) and that have a link on the route get ways of
        their own: first ways where that jump costs next to nothing, with tries for the two items nearest behind its landing;
        for those still without one, ways whose row for the item nearest behind the landing leads to the landing first (the
        rest of the way to the item added to its seconds). route: the walking map's ways; ways: the ways with the pros'
        jumps (route_j); links: the jumps' links on the route. Called by _setup_jump_ways where its lines stood.
        Changes on the game: jfield_land, jfields, jump_tries"""
        for jump in (range(len(self.jumps)) if JUMP_ALL else ()):    # (see JUMP_ALL: the jump made free on the way to an item)
            if jump in self.jump_tries or not any(link[3] == jump for link in links):
                continue
            free_ways = route.linked(
                [(from_node, to_node, 0.1 if link_jump == jump else secs, link_jump) for from_node, to_node, secs, link_jump in links],
                self.jumps,
            )
            free_ways.walk, free_ways.T_walk = free_ways.next, route.T_walk
            landing_node = int(route.locate(self.jump_b[jump][None])[0])
            found = []
            for goal, goal_label in enumerate(self.route_goal):
                same_kind = self.intent_more.get(INTENTS.index(goal_label), np.array([goal], np.int64))
                nearest_of_kind = free_ways.T[goal] <= free_ways.T[same_kind].min(0) + 1e-6
                starts = np.nonzero(
                    (free_ways.ji[goal] == jump)
                    & (free_ways.jd[goal] > JL.run_up(self.jumps[jump]["need"]))
                    & (free_ways.jd[goal] < 1300.0)
                    & ~route.dead
                    & nearest_of_kind
                )[0]
                if len(starts) and free_ways.T[goal, landing_node] < 1e8:
                    found.append((float(free_ways.T[goal, landing_node]), goal, starts))
            for _, goal, starts in sorted(found, key=lambda candidate: candidate[0])[:2]:     # (the two items nearest behind the landing)
                self.jump_tries.setdefault(jump, []).append((goal, starts, len(self.jfields)))
            if jump in self.jump_tries:
                self.jfields.append(free_ways)
        for jump in (range(len(self.jumps)) if JUMP_ALL else ()):    # (... and the jumps that still have none: to the landing first)
            if jump in self.jump_tries or not any(link[3] == jump for link in links):
                continue
            landing_node = int(route.locate(self.jump_b[jump][None])[0])
            single_rows = [
                row
                for row, row_label in enumerate(self.route_goal)
                if INTENTS.index(row_label) not in self.intent_more and ways.T[row, landing_node] < 1e8
            ]
            if not single_rows:
                continue
            goal = min(single_rows, key=lambda row_idx: float(ways.T[row_idx, landing_node]))   # the item nearest behind the landing
            import copy
            route_to_landing = copy.copy(route)
            route_to_landing.goals = np.array(route.goals, np.float32).copy()
            route_to_landing.goals[goal] = self.jump_b[jump]     # (that item's row: the way to the landing)
            free_ways = route_to_landing.linked(links, self.jumps)
            free_ways.walk, free_ways.T_walk, free_ways.goals = free_ways.next, route.T_walk, route.goals
            leads_in = (free_ways.ji[goal] == jump) & (free_ways.jd[goal] < 1300.0) & ~route.dead & (free_ways.T[goal] < 1e8)
            farthest_units = float(free_ways.jd[goal][leads_in].max()) if leads_in.any() else 0.0
            if not leads_in.any():
                continue
            runup_units = JL.run_up(self.jumps[jump]["need"])
            starts = np.nonzero(
                leads_in & (free_ways.jd[goal] >= (runup_units if farthest_units > runup_units else 0.6 * farthest_units))
            )[0]
            if not len(starts):
                continue
            # (... and the rest of the way, from the landing to the item, added)
            free_ways.T[goal] = np.where(
                free_ways.T[goal] < 1e8, free_ways.T[goal] + ways.T[goal, landing_node], free_ways.T[goal]
            ).astype(free_ways.T.dtype)
            self.jump_tries[jump] = [(goal, starts, len(self.jfields))]
            self.jfield_land.add(len(self.jfields))
            self.jfields.append(free_ways)

    def _stuck_start_tries(self, route, ways, map_name):
        """(STUCK_STARTS) the spots he gets stuck at on this map (STUCK_FILE), as tries after the jumps: the start spot as a
        jump's take-off, the first spot of his way STUCK_ESC units away (or 48 u up or down) as its landing; the pros' run-up
        states replaced by 64 spots round the start (its own random stream, seeded by the try's index), his heading +-30 deg.
        route: the walking map's ways; ways: the ways with the pros' jumps (route_j). Called by _setup_jump_ways where its
        lines stood.
        Changes on the game: jdrop_ok, jfocus, jstart, jump_a, jump_b, jump_lab_off, jump_tries, stuck_names"""
        for stuck in [spot_def for spot_def in json.load(open(STUCK_FILE)) if spot_def["map"] == map_name]:
            if stuck["goal"] not in self.route_goal:
                continue
            goal = int(
                np.argmin(
                    [
                        (
                            float(ways.T[row, int(route.locate(np.array([stuck["start"]], np.float32))[0])])
                            if row_label == stuck["goal"]
                            else 1e9
                        )
                        for row, row_label in enumerate(self.route_goal)
                    ]
                )
            )
            stuck_start = np.array(stuck["start"], np.float32)
            start_node = int(route.locate(stuck_start[None])[0])
            if float(ways.T[goal, start_node]) >= 1e8:
                continue
            node, escape = start_node, None              # the escape: the first spot on his way at STUCK_ESC units from the start
            for _ in range(400):
                next_node = int(ways.next[goal, node])
                if next_node < 0:
                    break
                node = next_node
                if (
                    math.hypot(*(route.nodes[node][:2] - stuck_start[:2])) >= STUCK_ESC
                    or abs(float(route.nodes[node][2] - stuck_start[2])) >= 48.0
                ):
                    escape = np.array(route.nodes[node], np.float32)
                    break
            if escape is None:
                escape = np.array(route.goals[goal], np.float32)
            jump = len(self.jump_a)
            self.jump_a = np.concatenate([self.jump_a, stuck_start[None]])
            self.jump_b = np.concatenate([self.jump_b, escape[None]])
            self.jump_lab_off = np.append(self.jump_lab_off, True)
            self.jfocus = np.append(self.jfocus, 1.0)
            self.jdrop_ok = np.append(self.jdrop_ok, True)
            self.jump_tries[jump] = [(goal, np.array([start_node]), 0)]
            # (its own draws: the game's random stream is not touched)
            jitter_units, stuck_rng = float(stuck.get("jitter", 24.0)), np.random.default_rng(7 + jump)
            start_spots = stuck_start[None] + np.c_[stuck_rng.uniform(-jitter_units, jitter_units, (64, 2)), np.zeros(64)].astype(np.float32)
            self.jstart[jump] = (
                start_spots,
                np.zeros((64, 3), np.float32),
                (float(stuck["yaw"]) + stuck_rng.uniform(-30, 30, 64)).astype(np.float32),
            )
            self.stuck_names.append((jump, stuck["name"]))

