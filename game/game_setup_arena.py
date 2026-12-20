"""Arena, engine, items, routes, fingers, and bodies set-up methods (from game_setup)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameSetupArenaPart:
    """seat, engine, map, item, route, and body initialization helpers"""

    def books_unread(self):
        """(W-243) nothing reads the training's books of this game (the server: server/seat.py ServerGame): training_books False. The
        game then does not make what only training reads: the trainer's labels (the item rule's lesson intent_teach and its silences,
        the openings', the movement and weapon teachers' teach), the counterfactual key sets (key_set), the pay booked for the way
        (_step_way_pay's tail: way_gained, the trip's pay and its giving back, the speed and pace pay), the counters only the
        trainer's readouts read (stats: the brain's readers and its place error, the aim's, the pads' belief, ex_3.0_2's columns,
        the way's and the targets', the small items' passes SM_PASS with its sm_open and sm_took), the lists of what he perceived
        (game/events.py) and the item rows (game/item_rows.py): the student's, read by nothing here (both UNKEPT). Every number his
        inputs, his network and his play read is the same (tests/server/test_frame_trims.py "the training's books")"""
        import events as EV_
        self.training_books = False
        self.item_rows = EV_.UNKEPT

    def _setup_seats(self, su):
        """The seats: matches, players and groups (each player's group, the others in it, the enemy he attends to), and what each
        knows of the others (in view, noticed, last known place, seconds since seen), the damage dealt to each, whose shot and pain
        sound he last noted.
        Reads from the set-up's record: group, n_matches
        Hands on: group_size
        Sets on the game: G, M, acq2, dmg_on, fidx, foe, grp, known2, n, others, pain_src, seen2, shot_src, slot, vis2,
            vis_run2"""
        self.M = su.n_matches
        self.G = su.group_size = int(su.group)                         # players per group: all of a group fight each other
        self.n = su.group * su.n_matches
        seat_ids = np.arange(self.n)
        self.slot = seat_ids % su.group_size
        # every member of the player's group, and the other members
        self.grp = (seat_ids // su.group_size * su.group_size)[:, None] + np.arange(su.group_size)[None, :]
        self.others = (seat_ids // su.group_size * su.group_size)[:, None] + (
            self.slot[:, None] + np.arange(1, su.group_size)[None, :]
        ) % su.group_size
        self.foe = self.others[:, 0].copy()             # the enemy a player is attending to (G = 2: the opponent)
        self.fidx = np.zeros(self.n, np.int64)          # ... as an index into others
        self.vis2 = np.zeros((self.n, su.group_size - 1), bool)     # per other player: in view / frames in view / noticed /
        self.vis_run2 = np.zeros((self.n, su.group_size - 1), np.int64)     # last known position / seconds since seen or heard
        self.acq2 = np.zeros((self.n, su.group_size - 1), bool)
        self.known2 = np.zeros((self.n, su.group_size - 1, 3), np.float32)
        self.seen2 = np.full((self.n, su.group_size - 1), 9.0, np.float32)
        self.dmg_on = np.zeros((self.n, su.group_size), np.float32)  # damage dealt to each member during his current life
        self.shot_src = np.full(self.n, -1, np.int64)   # whose shot / pain sound a player last noted
        self.pain_src = np.full(self.n, -1, np.int64)

    def _setup_engine(self, su):
        """The engine's world of the map and its settings (masks, step height, jump timing, Quake Live's movement), the lava
        clock, the map's visibility data (for hearing), the respawn clocks.
        Reads from the set-up's record: bsp
        Sets on the game: lava_t, new_lib, pvs, rsp_born, rsp_wait, sight, w"""
        self.w = World(su.bsp, n=self.n)
        self.new_lib = bool(getattr(self.w, "new", False))  # the engine library that has masks, many contents, solids
        assert self.new_lib, "the game needs the engine library of 2026-10-09 (masks, lava, Quake Live's movement, solids)"
        self.sight = SOLID_ONLY      # the mask of shots, missiles, splash and sight (None: the player's)
        if self.new_lib:                                     # (the library keeps these between worlds of one process: set both ways)
            from qsim import QL_STEP
            self.w.set_params2(DQ_WADE, QL_STEP)
            self.w.add_solids()
        self.w.set_snap(False)
        self.w.set_params3(False, True)
        self.w.set_params4(True, min_ms=DQ_JUMP_MS)
        from qsim import QL_PARAMS
        self.w.set_params(**dict(QL_PARAMS, auto_hop=0))
        self.lava_t = np.zeros(self.n, np.float32)          # seconds until lava or slime hurts him again
        import pvs
        self.pvs = pvs.Vis(su.bsp)                           # the map's visibility data (for hearing)
        self.rsp_wait = np.zeros(self.n, np.int64)          # (RESPAWN_QL) frames until he is back; 0: in play
        self.rsp_born = np.zeros(self.n, bool)              # (RESPAWN_QL) back at a spawn point on this frame

    def _setup_rounds_and_scripts(self, su):
        """The match's dice (game/game_dice.py: every random number a match's play reads); the constructor's settings; the reaction and noticing delays; the round kinds, their shares and
        the spawn weapons; the scripted players' state; the movement teacher's labels.
        Reads from the set-up's record: close_p, dmg_reward, drill_weapons, group, loadout, n_matches, seed, substeps
        Sets on the game: _level, acquire_frames, acquire_seat, acquired, aim_weapons, bot_p, close_p,
            contact_seat, ct_free, ct_in, dice_f, dice_key, dmg_reward, drill_mix, drill_mix_p, drill_p, drill_weapons, hold_ahead,
            human_aim, hunt_t, intent_gone, item_run_p, kind, kind_p, load_sets, loadout, loadout_p, mix_first,
            mode, move_len, persona_force, persona_p, react_frames, react_seat, route_x, run_k, run_stuck, runner_p, sc_dir,
            sc_fwd, sc_jump, sc_look, sc_persona, sc_stuck, sc_t, sc_wpn, script, sg_spawn, spawn_yaw, spawns, stag_first,
            substeps, teach, teacher, vis_run, watch_t, wown_seat, x_goal, x_watch, xpts"""
        self._dice_setup(su.seed)                               # (3.0g G1a) the matches' dice keys and frame counts
        self.stag_first = np.ones(self.M, bool)             # (STAGGER_START) the match's first whole game is still to come
        self.mix_first = np.ones(self.M, bool)              # (MIX_FIRST) the match's first round is still to be drawn
        self.substeps = tuple(su.substeps)
        self.dmg_reward = su.dmg_reward
        self.loadout = su.loadout
        self.react_frames = REACT_FRAMES
        self.acquire_frames = ACQUIRE_FRAMES
        self.react_seat = self.acquire_seat = None             # the delays one a seat, in a check of two networks; None: the one number
        self.contact_seat = None                               # CONTACT_FREE one a seat, in a check of two networks; None: the one number
        self.wown_seat = None                                  # the weapon-ownership rule one a seat, in a check of two networks; None: the one setting
        self.ct_in = self.ct_free = None                       # (CONTACT_FREE) in contact; this contact is free
        self.vis_run = np.zeros(su.group * su.n_matches, np.int64)       # frames the opponent has been in view without a break
        self.acquired = np.zeros(su.group * su.n_matches, bool)          # in view long enough to have been noticed
        self.human_aim = True                           # flick cap, hand noise and reload jitter for policy players
        # spawn weapons in normal rounds: share of rounds with 1-2 random weapons each / the real duel spawn
        # (machine gun + gauntlet) / every weapon. Sets are drawn per player at the start of each round.
        self.loadout_p = (0.4, 0.2, 0.2, 0.2)           # ..., and both players with the same single weapon
        self.load_sets = [None] * (su.group * su.n_matches)
        spawn_points = self.w.spawns()
        spawn_points = spawn_points + [ent for ent in self.w.entities if ent.get("classname") == "info_player_start" and "origin" in ent]
        self.spawns = np.array([ent["origin"] for ent in spawn_points], np.float32)
        self.spawn_yaw = np.array([float(ent.get("angle", 0)) for ent in spawn_points], np.float32)
        self.close_p = su.close_p
        self._level = None                              # pitch eases back toward level (1.0 = off): the property level, LEVEL_PULL
        self.drill_p = 0.0                              # share of rounds where both players have ONE weapon
        self.drill_weapons = tuple(su.drill_weapons)
        self.mode = np.full(su.n_matches, -1, np.int64)    # per match: -1 = normal, else the only weapon allowed
        # round kinds. NORMAL: duel with the spawn loadout. AIM: the even player has one weapon, the odd player is a
        # scripted strafing target that does not shoot. DRILL: both have one weapon. MOVE: no fight, each player
        # runs to a big item (reward = time gained on the nav graph, as in movement_env).
        self.kind = np.zeros(su.n_matches, np.int64)
        self.kind_p = (1.0, 0.0, 0.0, 0.0)              # chance of NORMAL, AIM, DRILL, MOVE at each round start
        self.bot_p = 0.0                                # share of NORMAL rounds where the odd player is a scripted fighter
        self.runner_p = S.RUNNER_P   # ... where he is the item runner (script 3, see _runner_keys)
        self.item_run_p = S.ITEM_RUN_P   # share of the playing time in item runs (see RUN_LEN)
        self.aim_weapons = (LG, LG, LG, RG, RG, RL, PG, SG, MG)
        self.sg_spawn = True                            # False: nobody spawns holding a shotgun in normal rounds
        self.script = np.zeros(su.group * su.n_matches, np.int64)  # per player: 0 = policy, 1 = strafing target, 2 = scripted fighter
        self.sc_t = np.zeros(su.group * su.n_matches, np.float32)
        self.sc_dir = np.ones(su.group * su.n_matches, np.int64)
        self.sc_fwd = np.zeros(su.group * su.n_matches, np.int64)
        self.sc_jump = np.zeros(su.group * su.n_matches, bool)
        self.sc_stuck = np.zeros(len(self.sc_t), np.int64)  # the runner: frames without getting anywhere
        self.hunt_t = np.zeros(len(self.sc_t), np.float32)  # the scripted holder: seconds left of coming for him after a frag
        self.x_goal = np.full(len(self.sc_t), -1, np.int64)  # ... a place that is not an item he walks to (index into xpts)
        self.watch_t = np.zeros(len(self.sc_t), np.float32)  # ... the watcher: seconds left at this post
        self.sc_look = np.zeros(len(self.sc_t), bool)       # ... he looks at what he remembers though nobody is in view
        self.hold_ahead = np.zeros(len(self.sc_t), bool)    # ... the holder starts this round ahead (HOLD_STACK); used up at his first spawn
        self.route_x, self.xpts, self.x_watch = None, None, {}
        self.run_k = np.full(len(self.sc_t), -1, np.int64)  # item run: the intention he is given (0 = none yet), -1 = not in one
        self.run_stuck = np.zeros(len(self.sc_t), np.int64) # item run: frames without getting anywhere (for the walking teacher)
        self.drill_mix_p = S.DRILL_MIX_P           # share of the one-weapon drills with the machine gun too
        self.drill_mix = np.zeros(su.n_matches, bool)
        self.intent_gone = np.zeros(len(self.sc_t), bool)   # the chosen item is not there and will not be in time: free to choose again
        self.sc_persona = np.zeros(su.group * su.n_matches, np.int64)   # scripted fighter style (PERSONAS)
        self.sc_wpn = np.zeros(su.group * su.n_matches, np.int64)
        self.persona_p = np.array([1.0 / NIGHTMARE] * NIGHTMARE + [0.0] * (len(PERSONAS) - NIGHTMARE))   # (the stand-in is never drawn)
        self.persona_force = None                       # test rooms: always this style
        self.move_len = 40.0                            # seconds per movement round (several goals in a row)
        # movement teacher: a movement-only policy (sim/train_move.py) whose actions are offered as labels in
        # movement rounds (self.teach: forward, strafe, jump, turn bin; -1 = no label)
        self.teacher = None
        self.teach = np.full((su.group * su.n_matches, 5), -1, np.int64)  # (the fifth: the weapon key by the weapon rule, -1 = no label)

    def _setup_map_tables(self, su):
        """A seat's crouch, score, sounds heard and this frame's damage; the map's own tables (the pros' weapon by distance, the map's
        number, its zones); the movement rounds' goals; the round clock; the nav points; the wall and floor rays' directions.
        Reads from the set-up's record: bsp, group, n_matches, nav
        Hands on: map_name
        Sets on the game: clock_game, clock_len, clock_score, clock_t, close_band, dmg_life, duck, fb, field, floor_off, frags_r, goal,
            map_id, phi, round_len, round_t, sc_style, snd_kind, snd_pos, snd_t, sp_items, sp_w, space, spots, w_table, wall_dirs,
            walls, zone_map, zones"""
        n_seats = su.group * su.n_matches
        self.duck = np.zeros(n_seats, bool)                 # crouched (smaller box, lower eye)
        self.frags_r = np.zeros(n_seats, np.float32)        # frags in the current round (the score)
        self.snd_t = np.full((n_seats, 4), 99.0, np.float32)    # seconds since heard: pickup, weapon fire, jump, teleport
        self.snd_pos = np.zeros((n_seats, 4, 3), np.float32)
        self.snd_kind = np.zeros(n_seats, np.int64)         # last pickup heard: 0 mega, 1 red armor, 2 other armor, 3 weapon
        self.fb = np.zeros((n_seats, 4), np.float32)        # this frame: damage dealt, damage taken, direction it came from
        self.dmg_life = np.zeros(n_seats, np.float32)       # damage dealt to the opponent during his current life
        su.map_name = os.path.splitext(os.path.basename(su.bsp))[0].lower()
        self.w_table = None                                 # the pros' weapon by distance (PRO_WEAPON): (15, 3) rockets, rail, lightning
        pro_seed_path = os.path.join(_paths.SIM, "pro_seed.json")
        if PRO_WEAPON and os.path.exists(pro_seed_path):
            with open(pro_seed_path, encoding="utf-8") as seed_file:
                weapon_table = json.load(seed_file)
            weapon_table = weapon_table.get(su.map_name) or weapon_table.get("all")
            if weapon_table:
                self.w_table = np.array(weapon_table["weapon_by_100_units"], np.float32)
        self.map_id = MAP_IDS.index(su.map_name) if su.map_name in MAP_IDS else -1
        self.space = None                               # the map's table (sim/space.py); None: no file, everything of it zeros
        self.sp_w = None                                # the weapon he last saw in the enemy's hand
        self.sp_items = None                            # (COVER_PAY) the item ground: (the table's points, the item ids, always-low)
        self.zones = None                               # (TRACK_Z) the map's zones (sim/zonemap.py), for the truth columns only
        if TRACK_Z:
            import zonemap
            self.zones = zonemap.load(su.map_name)
            self.zone_map = zonemap.MAPS.index(su.map_name) if su.map_name in zonemap.MAPS else -1
        self.sc_style = 0                               # target movement: 0 random (training), else STYLES index
        self.close_band = (300.0, 700.0)                # distance of "close" spawns (test rooms set their own)
        self.goal = np.full(su.group * su.n_matches, -1, np.int64)  # MOVE rounds: index of the goal item
        self.phi = np.zeros(su.group * su.n_matches, np.float32)    # estimated seconds to the goal
        self.walls = np.ones((su.group * su.n_matches, N_WALL), np.float32)
        self.field = None
        self.round_len = 15.0                           # seconds; matches restart (players near each other) after this
        self.round_t = (15.0 * self.dice_mu("set-up round clock")).astype(np.float32)
        # a check's own clocks (tools/duel_eval.py SeatClock): per seat the seconds since his round or game began,
        # whether his network was trained on whole games, what is added to the scores as he counts them, and (optional) the
        # length his "left" input counts down over. All None: the simulator's own clock and score (training, a server).
        self.clock_t = self.clock_game = self.clock_score = self.clock_len = None
        self.spots = None
        if su.nav and os.path.exists(su.nav):
            self.spots = np.array(_load_nav_json(su.nav)["nodes"], np.float32)
        wall_angles_rad = np.linspace(0, 2 * np.pi, N_WALL, endpoint=False)
        self.wall_dirs = _stack([np.cos(wall_angles_rad), np.sin(wall_angles_rad)], 1).astype(np.float32)
        floor_angles_rad = np.linspace(0, 2 * np.pi, N_FLOOR, endpoint=False)
        self.floor_off = _stack([np.cos(floor_angles_rad), np.sin(floor_angles_rad)], 1).astype(np.float32) * 96.0

    def _setup_items(self, su):
        """The items: where they lie (dropped to the floor), their kinds and clocks, the dropped weapons' slots, the weapons the map
        has, the small items and their places, the teleporters and the jump pads.
        Reads from the set-up's record: n_matches
        Hands on: trigger_spots
        Sets on the game: drop_kn, drop_pos, drop_t, drop_w, item_def, item_pos, item_t, item_up, map_weapons, nI, pad_dest, pads,
            pt_bal, slot_items, sm_bel, sm_g0, sm_ids, sm_open, sm_place_of, sm_places, sm_prev, sm_took, tele_in, tele_out, xslots"""
        # the items, each dropped to the floor below it unless it is marked to hang (spawnflags 1)
        item_ents = [ent for ent in self.w.entities if ent.get("classname") in ITEM_DEFS and "origin" in ent]
        self.item_pos = np.array([ent["origin"] for ent in item_ents], np.float32).reshape(-1, 3)
        for item, ent in enumerate(item_ents):
            if int(float(ent.get("spawnflags", 0) or 0)) & 1:
                continue
            drop = self.w.trace(
                self.item_pos[item],
                self.item_pos[item] - np.array([0, 0, 4096.0], np.float32),
                mins=(-15, -15, -15),
                maxs=(15, 15, 15),
                mask=SOLID_ONLY,
            )
            if not drop["startsolid"] and drop["fraction"] < 1.0:
                self.item_pos[item] = drop["endpos"]
        self.item_def = [ITEM_DEFS[ent["classname"]] for ent in item_ents]
        self.nI = len(item_ents)
        self.item_up = np.ones((su.n_matches, self.nI), bool)
        self.item_t = np.zeros((su.n_matches, self.nI), np.float32)        # seconds until it respawns
        self.drop_pos = np.zeros((su.n_matches, DROP_MAX, 3), np.float32)  # weapons that dead players left:
        self.drop_w = np.full((su.n_matches, DROP_MAX), -1, np.int64)      # which weapon (-1: nothing in that slot)
        self.drop_t = np.zeros((su.n_matches, DROP_MAX), np.float32)       # seconds until it is gone
        self.drop_kn = np.zeros((self.n, DROP_MAX), bool)                # he saw or heard the death that left it
        self.slot_items = [[item for item, spec in enumerate(self.item_def) if spec[4] == label] for label in SLOTS]
        # Weapons that lie on this map: nobody spawns with a weapon the map does not have (no heavy machine gun
        # on Aerowalk, for instance). A map without weapon pickups (the test map) allows all but the heavy machine gun.
        self.map_weapons = sorted({int(spec[1]) for spec in self.item_def if spec[0] == "wp"}) or [
            weapon for weapon in range(NW) if weapon != HMG
        ]
        # more items as inputs: the 25 and 50 healths, the bubbles and shards (5 points)
        health_ids = [item for item, spec in enumerate(self.item_def) if spec[0] == "hp" and spec[1] in (25, 50)]
        small_ids = [item for item, spec in enumerate(self.item_def) if spec[0] in ("hp", "ar") and spec[1] == 5]
        self.xslots = [(health_ids, 0), (health_ids, 1), (small_ids, 0), (small_ids, 1)]
        self.sm_ids = [item for item, spec in enumerate(self.item_def) if (spec[0], spec[1]) in SM_KINDS]    # the small items
        self.sm_bel, self.sm_prev, self.sm_g0 = None, None, None
        self.sm_places = []                                  # [rows of sm_ids of one place]: a bubble or shard group, or one item
        unplaced = list(range(len(self.sm_ids)))
        while unplaced:
            first = unplaced.pop(0)
            place, kind = [first], self.item_def[self.sm_ids[first]][:2]
            if kind[1] == 5:                                  # (linked within SM_GROUP, the same kind)
                to_visit = [first]
                while to_visit:
                    member = to_visit.pop()
                    for other in list(unplaced):
                        if (
                            self.item_def[self.sm_ids[other]][:2] == kind
                            and np.linalg.norm(self.item_pos[self.sm_ids[member]] - self.item_pos[self.sm_ids[other]]) < SM_GROUP
                        ):
                            unplaced.remove(other)
                            place.append(other)
                            to_visit.append(other)
            self.sm_places.append(place)
        self.sm_place_of = {
            self.sm_ids[member_idx]: place_idx for place_idx, members in enumerate(self.sm_places) for member_idx in members
        }    # (SM_PASS) an item's place
        self.sm_open, self.sm_took = None, None
        self.pt_bal = np.zeros((self.n, 2), np.float64)      # (ITEM_DECAY) per player, health and armor: points paid above 100 not yet decayed
        #                                                      (3.0g G1a: made at set-up, not at any match's first pickup: a match's state
        #                                                      does not depend on what another match did)
        # teleporter entrances with their exits, and jump pads with where they throw (from the map's trigger brushes):
        # (kind: 1 a teleporter, 0 a pad; its place; where it takes him)
        su.trigger_spots = self.w.trigger_spots() if hasattr(self.w, "trigger_spots") else []
        self.tele_in = np.array([at for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
        self.tele_out = np.array([dest for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
        self.pads = np.array([at for spot_kind, at, dest in su.trigger_spots if spot_kind == 0], np.float32).reshape(-1, 3)
        self.pad_dest = np.array([dest for spot_kind, at, dest in su.trigger_spots if spot_kind == 0], np.float32).reshape(-1, 3)
        self._weapon_readouts_setup(su)                      # (3.0e) the weapon readouts' counters (game/weapon_readouts.py)
        self.rows_read = True                                # (W-230) observe() makes the weapon side (game_inputs.ROWS_GROUP, the weapon rows,
        #                                                      the side tables): something reads it (training, the checks); the server sets it
        self.training_books = True                           # (W-243) the game keeps what only training reads; the server sets it off: books_unread()
        self._fight_readouts_setup(su)                       # (3.0d-rr) the fight readouts' counters (game/fight_readouts.py)

    def _setup_routes(self, su):
        """The ways to the big items and the weapons (the route field), from the nav file: the route goals and their items, the
        points to avoid (lava, slime), the teleporter links that are shut, the air links over a hazard, the trick points.
        Reads from the set-up's record: map_name, nav, trigger_spots
        Sets on the game: bel_t, intent_gi, intent_more, over_hazard, route, route_goal, route_item"""
        self.intent_gi = [-1] * len(INTENTS)                # intention -> index into route_goal
        self.intent_more = {}                               # intention -> its route goals, where a kind has several items
        self.route, self.route_goal = None, []              # the ways to the big items (see N_ROUTE)
        if su.nav and os.path.exists(su.nav):
            goal_pos = {}
            for item, item_spec in enumerate(self.item_def):
                label = (
                    item_spec[4] if item_spec[4] in ROUTE_ITEMS else (WEAPONS[int(item_spec[1])].upper() if item_spec[0] == "wp" else None)
                )
                if label == "YA" and "YA" in goal_pos and "YA2" not in goal_pos:
                    label = "YA2"                             # the second yellow armor of the map
                if label in ROUTE_ITEMS and label not in goal_pos:
                    goal_pos[label] = self.item_pos[item]
            self.route_goal = [label for label in ROUTE_ITEMS if label in goal_pos]
            self.route_item = [
                next(item for item in range(self.nI) if np.array_equal(self.item_pos[item], goal_pos[label])) for label in self.route_goal
            ]
            for item, item_spec in enumerate(self.item_def):
                label = WEAPONS[int(item_spec[1])].upper() if item_spec[0] == "wp" else None
                if label in ("RL", "RG", "LG") and item not in self.route_item:
                    self.route_goal.append(label)
                    self.route_item.append(item)
            if len(self.route_goal) > self.bel_t.shape[1]:
                self.bel_t = np.full((self.n, len(self.route_goal)), 99.0, np.float32)
            if self.route_goal:
                # the nav points in lava or slime (their feet's height), to be avoided
                nav_nodes = np.array(_load_nav_json(su.nav)["nodes"], np.float32)
                in_hazard = (self.w.contents_n(nav_nodes + np.array([0, 0, MINS[2] + 1.0], np.float32)) & (C_LAVA | C_SLIME)) != 0
                route_args = dict(avoid=in_hazard)
                route_args["starts"] = self.spawns
                route_args["tele_far"] = TELE_FAR
                if getattr(self.w, "solids", None):      # teleporter links whose straight line to the entrance is shut
                    nav_graph = _load_nav_json(su.nav)
                    graph_nodes = np.array(nav_graph["nodes"], np.float32)
                    tele_entrances = np.array([at for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
                    tele_exits = np.array([dest for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
                    shut_links = set()
                    for from_node, to_node, edge_cost, link_kind in nav_graph["edges"]:
                        if link_kind == "tele" and len(tele_entrances):
                            exit_idx = int(_norm(tele_exits - graph_nodes[to_node], axis=1).argmin())
                            if (
                                _norm(tele_exits[exit_idx] - graph_nodes[to_node]) < 150.0
                                and self.w.trace(graph_nodes[from_node], tele_entrances[exit_idx])["fraction"] < 0.97
                            ):
                                shut_links.add((int(from_node), int(to_node)))
                    route_args["drop"] = shut_links
                # the air links over lava or slime are dropped (a walker that takes one lands in it): each link is probed
                # straight down at five points along it
                nav_graph = _load_nav_json(su.nav)
                graph_nodes = np.array(nav_graph["nodes"], np.float32)
                air_links = [(from_node, to_node) for from_node, to_node, edge_cost, link_kind in nav_graph["edges"] if link_kind == "air"]
                if air_links:
                    link_from, link_to = graph_nodes[[link[0] for link in air_links]], graph_nodes[[link[1] for link in air_links]]
                    over_hazard = np.zeros(len(air_links), bool)
                    for share in (0.2, 0.35, 0.5, 0.65, 0.8):
                        probe = (link_from + (link_to - link_from) * share).astype(np.float32)
                        probe[:, 2] = np.maximum(link_from[:, 2], link_to[:, 2]) + 8.0
                        down_fraction = self.w.rays(probe, np.array([[0, 0, -1.0]], np.float32), 600.0)[:, 0]
                        floor_points = probe.copy()
                        floor_points[:, 2] -= down_fraction * 600.0 - 4.0
                        over_hazard |= (down_fraction < 1.0) & ((self.w.contents_n(floor_points) & (C_LAVA | C_SLIME)) != 0)
                    self.over_hazard = int(over_hazard.sum())
                    route_args["drop"] = set(route_args.get("drop", ())) | {link for link, over in zip(air_links, over_hazard) if over}
                self.route = RouteField(
                    su.nav,
                    [self.item_pos[item] for item in self.route_item],
                    pads=[(at, dest) for spot_kind, at, dest in su.trigger_spots if spot_kind == 0],
                    teles=[(at, dest) for spot_kind, at, dest in su.trigger_spots if spot_kind == 1],
                    **route_args
                )
                self.intent_gi = [-1] + [self.route_goal.index(label) if label in self.route_goal else -1 for label in INTENTS[1:]]
                self.intent_more = {
                    intent: np.array([goal for goal, goal_label in enumerate(self.route_goal) if goal_label == INTENTS[intent]], np.int64)
                    for intent in range(1, len(INTENTS))
                    if self.route_goal.count(INTENTS[intent]) > 1
                }
                self.route.walk = self.route.next            # the step to take: the shortest way's
                self.route.T_walk = self.route.T             # the ways of the walking map alone (a scripted player's)
                self.route.pro_step = np.zeros(self.route.T.shape, bool)   # points whose next step is the pros', not a walk: none
                self._trick_points(
                    su.nav,
                    [(at, dest) for spot_kind, at, dest in su.trigger_spots if spot_kind == 0],
                    [(at, dest) for spot_kind, at, dest in su.trigger_spots if spot_kind == 1],
                    route_args,
                )

    def _setup_ways_and_fingers(self, su):
        """The rocket jump labels' state; the sets of ways and their measure; the pros' share of time in the air; the shots'
        scarcity; flinch and focus; the delay on the enemy's velocity; the fingers' key state; the round's length share; the
        pain sounds, zoom, the enemy's shots and trails seen.
        Reads from the set-up's record: bsp, n_matches, seats2
        Sets on the game: dmg_taken_w, fire_last, flinch_on, focus, focus_on, fov_sight, items_len, key_dec, key_hold, key_last,
            key_limits, key_req, key_tick, key_tok, mouse_hold, no_walk, pain_b, pain_t, pro_air, rj_lab, rj_live, rjc_ammo0, rjc_go, seat_phase,
            rjc_hp0, rjc_lab, rjc_live, rjc_up, round_fac, shot_scarce, shot_seen, shot_t, shot_w, shot_way, soak, trail_p,
            trail_t, vel_frames, way, way_field, way_live, way_map, way_phi0, way_plan, way_report, way_trips, way_was, wt_from, wt_n,
            wt_pts, wt_t, wt_tick, zoom"""
        self.rj_live = len(self.rjs) > 0
        self.rj_lab = np.zeros(self.n, np.int8)            # (RJ_TEACH) "jump and fire now" for his next frame
        self.rjc_lab = np.full((self.n, RJC_HEADS), -1, np.int8)   # the rocket jump runner's choice for his next frame (-1: none)
        self.rjc_hp0 = np.zeros(self.n, np.float32)         # ... health and armor at the try's start
        self.rjc_live = np.zeros(self.n, bool)              # ... a try counted and not yet ended
        self.rjc_up = np.full(self.n, 99, np.int64)         # ... frames since he left the floor at the take-off (99: he did not)
        self.rjc_ammo0 = np.zeros(self.n, np.float32)       # ... rockets at the try's start (fewer: the shot of this try is out)
        self.rjc_go = np.zeros(self.n, bool)                # ... the label of the last frame was "jump and fire"
        self.way = np.zeros(self.n, np.int64)              # his way to his target (0 the shortest, 1 the second set, 2 the third),
        self.way_was = np.zeros(self.n, np.int64)           # ... as it was before this frame's reading,
        self.way_live = np.zeros(self.n, bool)              # ... it was read this frame (with the intention),
        self.way_phi0 = np.ones((self.n, N_WAYS), np.float32)   # ... the whole way by each set when the target was chosen (the pay's scales)
        self.way_field, self.way_plan, self.way_report = None, None, None    # ... the set of ways that has the others beside it; sim/ways.py's plan
        self.way_map = os.path.splitext(os.path.basename(su.bsp))[0].lower()
        self.way_trips = []                                 # the trips between two places that ended in this step (measured),
        self.wt_from = np.full(self.n, -1, np.int64)        # ... the route goal he took last in this life (-1: none yet),
        self.wt_n = np.zeros(self.n, np.int64)              # ... the points of his path since,
        self.wt_t = np.zeros(self.n, np.float32)            # ... the seconds since,
        self.wt_pts = None
        self.wt_tick = 0
        self.soak = np.zeros(self.n, np.float32)            # damage his armor took this frame
        self.pro_air = None                                 # (PRO_JUMP) the pros' share of moving time in the air, per cell
        pro_jump_path = os.path.join(_paths.SIM, "pro_jump", os.path.splitext(os.path.basename(su.bsp))[0] + ".npz")
        if PRO_JUMP and os.path.exists(pro_jump_path):
            pro_jump_file = np.load(pro_jump_path)
            self.pro_air = (pro_jump_file["air"], pro_jump_file["lo"], float(pro_jump_file["zmid"]), float(pro_jump_file["cell"]))
        self.shot_scarce = np.ones(NW, np.float32)          # how scarce each gun's ammo is on this map, and
        self.shot_way = None                                # the seconds to its nearest ammo from every graph point
        self.flinch_on = True
        self.focus = np.full(self.n, FOCUS_SECS, np.float32)   # seconds of sharp tracking left
        self.focus_on = True
        self.vel_frames = max(0, int(round(VEL_DELAY_MS / 1000.0 / DT)))   # delay on the enemy's velocity (see observe)
        self.dmg_taken_w = DMG_TAKEN_W                  # weight of damage taken against damage dealt
        self.key_limits = True                          # finger limits on the movement keys (KEY_RATE)
        self.fov_sight = True                           # geometry only inside the field of view
        self.key_last = np.tile(np.array([1, 1, 0], np.int64), (su.seats2, 1))    # the key states in effect
        self.key_hold = np.full((su.seats2, 5), 99, np.int64)                    # frames since each finger last acted
        self.key_tok = self.seat("KEY_BURST").astype(np.float32)               # budget of key changes (each seat's KEY_BURST)
        self.key_req = np.tile(np.array([1, 1, 0, 0], np.int64), (su.seats2, 1)) # the left hand's standing decision: keys, weapon
        self.key_tick = 0
        self.seat_phase = np.arange(su.seats2, dtype=np.int64)  # (each seat's place in the cycles read a seat at a time: the left hand's
        #                                                     reading, his legs' switch, the look at the blind-shot places; its own number
        #                                                     at set-up)
        self.key_dec = np.ones(su.seats2, bool)                   # this frame the left hand's outputs were read (see limit_keys)
        self.round_fac = (0.67 + 0.66 * self.dice_mu("set-up round length")).astype(np.float32)  # this round's length, as a share of the nominal one
        self.pain_t = np.full(su.seats2, 99.0, np.float32)    # seconds since this player last heard the enemy's pain sound
        self.pain_b = np.zeros(su.seats2, np.int64)           # which one: 0 under 25 health, 1 under 50, 2 under 75, 3 above
        self.zoom = np.zeros(su.seats2, bool)                 # zoomed in
        self.fire_last = np.zeros(su.seats2, bool)            # the fire button as the finger has it
        self.mouse_hold = np.full((su.seats2, 2), 99, np.int64)
        self.shot_t = np.full(su.seats2, 99.0, np.float32)    # seconds since the last enemy shot this player saw or heard
        self.shot_w = np.zeros(su.seats2, np.int64)           # the weapon of that shot
        self.shot_seen = np.zeros(su.seats2, bool)            # seen (else only heard)
        self.trail_t = np.full(su.seats2, 99.0, np.float32)   # seconds since the last enemy bullet / rail / lightning line seen
        self.trail_p = np.zeros((su.seats2, 3), np.float32)   # the point of that line nearest to this player
        self.no_walk = False                            # True: the walk key does nothing
        self.items_len = 120.0

    def _setup_bodies(self, su):
        """Each player's body and hand: view, mouse, health, armor, weapons, ammo, reloads, what he knows of the enemy, the
        projectiles, the shots queued for the next frame, the enemy's delayed history.
        Hands on: seats
        Sets on the game: _delay_history_frames, _sight_delay_rows, ammo, armor, cmd, cool, dg_st, evd_hist, fire_cd, fire_q, fire_w, has, hb, hp, known,
            mv, opp_hist, pitch, ra, rage, rbase, rev_wait, rnew, rp, rrest, rv, rw, seat_keys, seat_wc, seen_t, sp_hist, style, t_rev,
            turn_dir, weapon, wet, yaw"""
        su.seats = self.n
        self.yaw = np.zeros(su.seats, np.float32)
        self.pitch = np.zeros(su.seats, np.float32)
        self.mv = np.zeros((su.seats, 2), np.float32)          # mouse velocity (yaw, pitch) in degrees per frame
        self.hb = np.zeros((su.seats, 2), np.float32)          # the view's velocity after the hand's bandwidth
        self.evd_hist = {}                              # the delay lines of the enemy's events, by block
        self.seat_wc = np.zeros((su.seats, NW, 2))      # (the checks' readouts; 3.0e: the weapon readouts, game/weapon_readouts.py,
        #                                                 in training too) [seat, weapon, shots / hits]
        self.seat_keys = None                           # (tools/duel_eval.py's readouts) [seat, made / refused] key actions: None in training
        self._delay_history_frames, self._sight_delay_rows = 1, np.zeros(su.seats, np.int64)
        self.sp_hist = np.zeros((su.seats, 4), np.float32)     # his speed over the ground one to four frames ago (a plugin keeps it itself)
        self.wet = np.zeros(su.seats, np.int8)                 # how deep he stands in water, slime or lava: feet 1, waist 2, head 3
        self.cmd = np.zeros((su.seats, 2), np.float32)         # last turn command (for the jerk cost)
        self.turn_dir = np.zeros(su.seats, np.float32)         # the direction his hand turns the view (-1, 0, 1) and the frames since it
        self.rev_wait = np.zeros(su.seats, np.float32)  # changed, counted down from the teacher's hold (for a teacher with his mouse)
        self.t_rev = getattr(self, "t_rev", 8.0)     # (the teacher's, if one was loaded above)
        self.hp = np.full(su.seats, SPAWN_HP, np.float32)
        self.armor = np.zeros(su.seats, np.float32)
        self.has = np.zeros((su.seats, NW), bool)
        self.ammo = np.zeros((su.seats, NW), np.float32)
        self.cool = np.zeros(su.seats, np.float32)
        self.fire_cd = np.zeros(su.seats, np.float32)          # reload left from the last shot (a switch waits for it)
        self.seen_t = np.full(su.seats, 9.0, np.float32)       # seconds since this player last saw/heard the opponent
        self.known = np.zeros((su.seats, 3), np.float32)       # last known opponent position
        self.style = np.zeros(su.seats, np.int64)              # his playing style this life (STYLES; the game-server plugin sets it too)
        self.rp = np.zeros((su.seats, K, 3), np.float32)       # projectiles, owned by player i
        self.rv = np.zeros((su.seats, K, 3), np.float32)
        self.ra = np.zeros((su.seats, K), bool)
        self.rnew = np.zeros((su.seats, K), bool)              # appeared this frame (move from the next)
        self.rbase = np.zeros((su.seats, K, 3), np.float32)    # its trBase (the engine's): the muzzle, or a grenade's last bounce
        self.rrest = np.zeros((su.seats, K), bool)             # a grenade lying still (TR_STATIONARY)
        self.rw = np.zeros((su.seats, K), np.int64)            # weapon that fired it
        self.rage = np.zeros((su.seats, K), np.float32)        # seconds in flight (grenade fuse)
        self.weapon = np.zeros(su.seats, np.int64)
        self.fire_q = np.zeros(su.seats, bool)                 # shots triggered last frame (they leave this frame)
        self.fire_w = np.zeros(su.seats, np.int64)
        self.opp_hist = []                              # delayed opponent state (reaction time)
        self.dg_st = None                               # (DODGE_IN) its histories and fading sums, made by _dodge

