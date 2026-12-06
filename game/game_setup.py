"""(carry stage 4) the game's set-up (its build) and a seat's new life: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameSetupPart:
    """the game's set-up (its build) and a seat's new life"""

    @property
    def level(self):
        """(B-275) the view's pull toward level a frame with no enemy in view: LEVEL_PULL (live), unless a tool set env.level"""
        return LEVEL_PULL if getattr(self, "_level", None) is None else self._level

    @level.setter
    def level(self, v):
        self._level = None if v is None else float(v)

    def __init__(self, bsp, n_matches=256, seed=0, substeps=(8, 8, 9), dmg_reward=0.004, nav=None, close_p=0.0,
                 loadout="full", drill_weapons=(RL, RG, LG), teacher=None, group=2):
        """close_p: chance a respawn lands 300-700 units from the opponent with line of sight (curriculum).
        loadout: weapons at spawn ("full" = RL/RG/LG, "all" = every weapon, "mg" = machine gun + gauntlet only).
        drill_p (attribute): share of rounds where both players have exactly one weapon from drill_weapons."""
        self.M = n_matches
        self.G = G = int(group)                         # players per group: all of a group fight each other
        self.n = group * n_matches
        ar_ = np.arange(self.n)
        self.slot = ar_ % G
        self.grp = (ar_ // G * G)[:, None] + np.arange(G)[None, :]                      # every member of the player's group
        self.others = (ar_ // G * G)[:, None] + (self.slot[:, None] + np.arange(1, G)[None, :]) % G     # the other members
        self.foe = self.others[:, 0].copy()             # the enemy a player is attending to (G = 2: the opponent)
        self.fidx = np.zeros(self.n, np.int64)          # ... as an index into others
        self.vis2 = np.zeros((self.n, G - 1), bool)     # per other player: in view / frames in view / noticed /
        self.vis_run2 = np.zeros((self.n, G - 1), np.int64)     # last known position / seconds since seen or heard
        self.acq2 = np.zeros((self.n, G - 1), bool)
        self.acq_extra2 = np.zeros((self.n, G - 1), np.int64)   # frames more before he is noticed, by surprise
        self.known2 = np.zeros((self.n, G - 1, 3), np.float32)
        self.seen2 = np.full((self.n, G - 1), 9.0, np.float32)
        self.dmg_on = np.zeros((self.n, G), np.float32)  # damage dealt to each member during his current life
        self.shot_src = np.full(self.n, -1, np.int64)   # whose shot / pain sound a player last noted
        self.pain_src = np.full(self.n, -1, np.int64)
        self.ffa_hist = []
        self.w = World(bsp, n=self.n)
        self.new_lib = bool(getattr(self.w, "new", False))  # the simulator library of 2026-10-09 (masks, many contents, ...)
        assert self.new_lib or not True, "SHOT_MASK needs the simulator library of 2026-10-09"
        self.sight = SOLID_ONLY      # the mask of shots, missiles, splash and sight (None: the player's)
        assert self.new_lib or not True, "LAVA needs the simulator library of 2026-10-09"
        assert self.new_lib or not (True or True), "QL_MOVE and SOLIDS need the simulator library of 2026-10-09"
        if self.new_lib:                                     # (the library keeps these between worlds of one process: set both ways)
            from qsim import QL_STEP, QL_WADE
            self.w.set_params2(DQ_WADE, QL_STEP)
            self.w.add_solids()
        self.w.set_snap(not True)
        self.w.set_params3(False, True)
        self.w.set_params4(True, min_ms=DQ_JUMP_MS)
        from qsim import QL_PARAMS
        self.w.set_params(**dict(QL_PARAMS, auto_hop=0))
        self.lava_t = np.zeros(self.n, np.float32)          # seconds until lava or slime hurts him again (LAVA)
        self.pvs = None                                      # (HEAR_QL) the map's visibility data
        import pvs as PVS_
        self.pvs = PVS_.Vis(bsp)
        self.rsp_wait = np.zeros(self.n, np.int64)          # (RESPAWN_QL) frames until he is back; 0: in play
        self.rsp_born = np.zeros(self.n, bool)              # (RESPAWN_QL) back at a spawn point on this frame
        self.rng = np.random.default_rng(seed)
        self.brain_seed = abs(int(seed))                     # (BRAIN_READ) the draws' own stream is made from it
        self.stag_rng = np.random.default_rng([abs(int(seed)), 0x57A6])     # (STAGGER_START) its own stream: the run's untouched
        self.stag_first = np.ones(self.M, bool)             # (STAGGER_START) the match's first whole game is still to come
        self.mix_first = np.ones(self.M, bool)              # (MIX_FIRST) the match's first round is still to be drawn
        self.substeps = tuple(substeps)
        self.dmg_reward = dmg_reward
        self.loadout = loadout
        self.react_frames = REACT_FRAMES
        self.acquire_frames = ACQUIRE_FRAMES
        self.react_seat = self.acquire_seat = None             # (SEAT_DELAYS) one a seat, in a check of two networks
        self.hold_seat = None                                  # (b1.2, a check of two networks) INTENT_HOLD a seat, seconds; None: the one number
        self.contact_seat = None                               # (b1.3a, a check of two networks) CONTACT_FREE a seat; None: the one number
        self.wown_seat = None                                  # (1.4b, a check of two networks) WEAPON_OWN a seat; None: the one setting
        self.ct_in = self.ct_free = None                       # (CONTACT_FREE) in contact; this contact is free
        self.ct_rng = np.random.default_rng(int(seed) + 771235)     # (its draw: a stream of its own)
        self.vis_run = np.zeros(group * n_matches, np.int64)       # frames the opponent has been in view without a break
        self.acquired = np.zeros(group * n_matches, bool)          # in view long enough to have been noticed
        self.acq_extra = np.zeros(group * n_matches, np.int64)     # frames more this time, by surprise (surprise_frames)
        self.fire_prev = np.zeros(group * n_matches, bool)
        self.human_aim = True                           # flick cap, hand noise and reload jitter for policy players
        # spawn weapons in normal rounds: share of rounds with 1-2 random weapons each / the real duel spawn
        # (machine gun + gauntlet) / every weapon. Sets are drawn per player at the start of each round.
        self.loadout_p = (0.4, 0.2, 0.2, 0.2)           # ..., and both players with the same single weapon
        self.load_sets = [None] * (group * n_matches)
        self.item_reward = 0.0                          # optional shaping: reward per 100 points of health/armor picked up
        sp_ = self.w.spawns()
        sp_ = sp_ + [e for e in self.w.entities if e.get("classname") == "info_player_start" and "origin" in e]
        self.spawns = np.array([e["origin"] for e in sp_], np.float32)
        self.spawn_yaw = np.array([float(e.get("angle", 0)) for e in sp_], np.float32)
        self.close_p = close_p
        self._level = None                              # pitch eases back toward level (1.0 = off): the property level, LEVEL_PULL
        self.drill_p = 0.0                              # share of rounds where both players have ONE weapon
        self.drill_weapons = tuple(drill_weapons)
        self.mode = np.full(n_matches, -1, np.int64)    # per match: -1 = normal, else the only weapon allowed
        # round kinds. NORMAL: duel with the spawn loadout. AIM: the even player has one weapon, the odd player is a
        # scripted strafing target that does not shoot. DRILL: both have one weapon. MOVE: no fight, each player
        # runs to a big item (reward = time gained on the nav graph, as in movement_env).
        self.kind = np.zeros(n_matches, np.int64)
        self.kind_p = (1.0, 0.0, 0.0, 0.0)              # chance of NORMAL, AIM, DRILL, MOVE at each round start
        self.bot_p = 0.0                                # share of NORMAL rounds where the odd player is a scripted fighter
        self.runner_p = S.RUNNER_P   # ... where he is the item runner (script 3, see _runner_keys)
        self.item_run_p = S.ITEM_RUN_P   # share of the playing time in item runs (see RUN_LEN)
        self.aim_weapons = (LG, LG, LG, RG, RG, RL, PG, SG, MG)
        self.sg_spawn = True                            # False: nobody spawns holding a shotgun in normal rounds
        self.script = np.zeros(group * n_matches, np.int64)  # per player: 0 = policy, 1 = strafing target, 2 = scripted fighter
        self.sc_t = np.zeros(group * n_matches, np.float32)
        self.sc_dir = np.ones(group * n_matches, np.int64)
        self.sc_fwd = np.zeros(group * n_matches, np.int64)
        self.sc_jump = np.zeros(group * n_matches, bool)
        self.sc_stuck = np.zeros(len(self.sc_t), np.int64)  # the runner: frames without getting anywhere
        self.hunt_t = np.zeros(len(self.sc_t), np.float32)  # TRICKS, the holder: seconds left of coming for him after a frag
        self.x_goal = np.full(len(self.sc_t), -1, np.int64)  # ... a place that is not an item he walks to (index into xpts)
        self.watch_t = np.zeros(len(self.sc_t), np.float32)  # ... the watcher: seconds left at this post
        self.sc_look = np.zeros(len(self.sc_t), bool)       # ... he looks at what he remembers though nobody is in view
        self.hold_ahead = np.zeros(len(self.sc_t), bool)    # ... the holder starts this round ahead (HOLD_STACK); used up at his first spawn
        self.route_x, self.xpts, self.x_watch = None, None, {}
        self.run_k = np.full(len(self.sc_t), -1, np.int64)  # item run: the intention he is given (0 = none yet), -1 = not in one
        self.run_stuck = np.zeros(len(self.sc_t), np.int64) # item run: frames without getting anywhere (for the walking teacher)
        self.collect_fight_p = S.COLLECT_FIGHT_P   # share of the item runs that end in a fight (RUN_COLLECT)
        self.cf_t = np.full(n_matches, -1.0, np.float32)    # seconds until this match's item run turns into a fight (-1: none)
        self.cf_side = np.zeros(len(self.sc_t), np.int64)   # in that fight: 1 = kept what he gathered, 2 = put back to a plain spawn
        self.drill_mix_p = S.DRILL_MIX_P           # share of the one-weapon drills with the machine gun too
        self.drill_mix = np.zeros(n_matches, bool)
        self.intent_gone = np.zeros(len(self.sc_t), bool)   # the chosen item is not there and will not be in time: free to choose again
        self.sc_persona = np.zeros(group * n_matches, np.int64)   # scripted fighter style (PERSONAS)
        self.sc_wpn = np.zeros(group * n_matches, np.int64)
        self.persona_p = np.array([1.0 / NIGHTMARE] * NIGHTMARE + [0.0] * (len(PERSONAS) - NIGHTMARE))   # (the stand-in is never drawn)
        self.persona_force = None                       # test rooms: always this style
        self.move_len = 40.0                            # seconds per movement round (several goals in a row)
        # movement teacher: a movement-only policy (sim/train_move.py) whose actions are offered as labels in
        # movement rounds (self.teach: forward, strafe, jump, turn bin; -1 = no label)
        self.teacher = None
        self.teach = np.full((group * n_matches, 5), -1, np.int64)      # (the fifth: the weapon key by the weapon rule, -1 = no label)
        nn_ = group * n_matches
        self.duck = np.zeros(nn_, bool)                 # crouched (smaller box, lower eye)
        self.frags_r = np.zeros(nn_, np.float32)        # frags in the current round (the score)
        self.snd_t = np.full((nn_, 4), 99.0, np.float32)    # seconds since heard: pickup, weapon fire, jump, teleport
        self.snd_pos = np.zeros((nn_, 4, 3), np.float32)
        self.snd_kind = np.zeros(nn_, np.int64)         # last pickup heard: 0 mega, 1 red armor, 2 other armor, 3 weapon
        self.fb = np.zeros((nn_, 4), np.float32)        # this frame: damage dealt, damage taken, direction it came from
        self.dmg_life = np.zeros(nn_, np.float32)       # damage dealt to the opponent during his current life
        name = os.path.splitext(os.path.basename(bsp))[0].lower()
        self.w_table = None                                 # the pros' weapon by distance (PRO_WEAPON): (15, 3) rockets, rail, lightning
        ps_ = os.path.join(_paths.SIM, "pro_seed.json")
        if PRO_WEAPON and os.path.exists(ps_):
            with open(ps_, encoding="utf-8") as f_:
                tb_ = json.load(f_)
            tb_ = tb_.get(name) or tb_.get("all")
            if tb_:
                self.w_table = np.array(tb_["weapon_by_100_units"], np.float32)
        self.map_id = MAP_IDS.index(name) if name in MAP_IDS else -1
        self.space = None                               # (2.0b) the map's table (sim/space.py); None: no file, everything of it zeros
        self.sp_w = None                                # (SPACE_IN) the weapon he last saw in the enemy's hand
        self.sp_items = None                            # (COVER_PAY) the item ground: (the table's points, the item ids, always-low)
        self.zones = None                               # (TRACK_Z) the map's zones (sim/zonemap.py), for the truth columns only
        if TRACK_Z:
            import zonemap as zones_
            self.zones = zones_.load(name)
            self.zone_map = zones_.MAPS.index(name) if name in zones_.MAPS else -1
        self.sc_style = 0                               # target movement: 0 random (training), else STYLES index
        self.close_band = (300.0, 700.0)                # distance of "close" spawns (test rooms set their own)
        self.fixed_kind = None                          # test rooms: (kind, scripted type for the odd player)
        self.goal = np.full(group * n_matches, -1, np.int64)  # MOVE rounds: index of the goal item
        self.phi = np.zeros(group * n_matches, np.float32)    # estimated seconds to the goal
        self.walls = np.ones((group * n_matches, N_WALL), np.float32)
        self.field = None
        self.round_len = 15.0                           # seconds; matches restart (players near each other) after this
        self.round_t = self.rng.uniform(0, 15.0, n_matches).astype(np.float32)
        # a check's own clocks (2026-10-13; tools/duel_eval.py SeatClock): per seat the seconds since his round or game began,
        # whether his network was trained on whole games, what is added to the scores as he counts them, and (optional) the
        # length his "left" input counts down over. All None: the simulator's own clock and score (training, a server).
        self.clock_t = self.clock_game = self.clock_score = self.clock_len = None
        self.spots = None
        if nav and os.path.exists(nav):
            self.spots = np.array(_load_nav_json(nav)["nodes"], np.float32)
        ang = np.linspace(0, 2 * np.pi, N_WALL, endpoint=False)
        self.wall_dirs = _stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
        fang = np.linspace(0, 2 * np.pi, N_FLOOR, endpoint=False)
        self.floor_off = _stack([np.cos(fang), np.sin(fang)], 1).astype(np.float32) * 96.0
        # items
        ents = [e for e in self.w.entities if e.get("classname") in ITEM_DEFS and "origin" in e]
        self.item_pos = np.array([e["origin"] for e in ents], np.float32).reshape(-1, 3)
        for k_, e_ in enumerate(ents):
            if int(float(e_.get("spawnflags", 0) or 0)) & 1:
                continue
            tr_ = self.w.trace(self.item_pos[k_], self.item_pos[k_] - np.array([0, 0, 4096.0], np.float32),
                               mins=(-15, -15, -15), maxs=(15, 15, 15), mask=SOLID_ONLY)
            if not tr_["startsolid"] and tr_["fraction"] < 1.0:
                self.item_pos[k_] = tr_["endpos"]
        self.item_def = [ITEM_DEFS[e["classname"]] for e in ents]
        self.nI = len(ents)
        self.item_up = np.ones((n_matches, self.nI), bool)
        self.item_t = np.zeros((n_matches, self.nI), np.float32)        # seconds until it respawns
        self.drop_pos = np.zeros((n_matches, DROP_MAX, 3), np.float32)  # weapons that dead players left (see DROPS):
        self.drop_w = np.full((n_matches, DROP_MAX), -1, np.int64)      # which weapon (-1: nothing in that slot)
        self.drop_t = np.zeros((n_matches, DROP_MAX), np.float32)       # seconds until it is gone
        self.drop_kn = np.zeros((self.n, DROP_MAX), bool)                # (SENSE_MINOR) he saw or heard the death that left it
        self.slot_items = [[k for k, d in enumerate(self.item_def) if d[4] == lab] for lab in SLOTS]
        # Weapons that lie on this map: nobody spawns with a weapon the map does not have (no heavy machine gun
        # on Aerowalk, for instance). A map without weapon pickups (the test map) allows all.
        self.map_weapons = sorted({int(d[1]) for d in self.item_def if d[0] == "wp"}) or             [k for k in range(NW) if k != HMG]              # no heavy machine gun: most duel maps do not have one
        # more items as inputs: second yellow armor, three nearest 25/50 healths, two nearest bubbles or shards,
        # two nearest ammo boxes
        ya = [k for k, d in enumerate(self.item_def) if d[4] == "YA"]
        hl = [k for k, d in enumerate(self.item_def) if d[0] == "hp" and d[1] in (25, 50)]
        sm = [k for k, d in enumerate(self.item_def) if d[0] in ("hp", "ar") and d[1] == 5]
        am = [k for k, d in enumerate(self.item_def) if d[0] in ("am", "pack")]
        self.xslots = [(hl, 0), (hl, 1), (sm, 0), (sm, 1)]
        self.sm_ids = [k for k, d in enumerate(self.item_def) if (d[0], d[1]) in SM_KINDS]    # (SM_ITEMS)
        self.sm_bel, self.sm_prev, self.sm_g0 = None, None, None
        self.sm_places = []                                  # (SM_ITEMS) [rows of sm_ids of one place]: a bubble or shard group, or one item
        left_ = list(range(len(self.sm_ids)))
        while left_:
            a_ = left_.pop(0)
            grp_, kd_ = [a_], self.item_def[self.sm_ids[a_]][:2]
            if kd_[1] == 5:                                  # (linked within SM_GROUP, the same kind)
                st_ = [a_]
                while st_:
                    b_ = st_.pop()
                    for c_ in list(left_):
                        if self.item_def[self.sm_ids[c_]][:2] == kd_ and np.linalg.norm(self.item_pos[self.sm_ids[b_]] - self.item_pos[self.sm_ids[c_]]) < SM_GROUP:
                            left_.remove(c_)
                            grp_.append(c_)
                            st_.append(c_)
            self.sm_places.append(grp_)
        self.sm_place_of = {self.sm_ids[k_]: p_ for p_, g_ in enumerate(self.sm_places) for k_ in g_}    # (SM_PASS) an item's place
        self.sm_open, self.sm_took = None, None
        self.pt_bal = None                                   # (ITEM_DECAY) per player, health and armor: points paid above 100 not yet decayed
        # teleporter entrances with their exits, and jump pads (from the map's trigger brushes)
        spots = self.w.trigger_spots() if hasattr(self.w, "trigger_spots") else []
        self.tele_in = np.array([c for k, c, d in spots if k == 1], np.float32).reshape(-1, 3)
        self.tele_out = np.array([d for k, c, d in spots if k == 1], np.float32).reshape(-1, 3)
        self.pads = np.array([c for k, c, d in spots if k == 0], np.float32).reshape(-1, 3)
        self.pad_dest = np.array([d for k, c, d in spots if k == 0], np.float32).reshape(-1, 3)
        va, vp = np.radians([-40, -20, 0, 20, 40]), np.radians([-25, 0, 25])
        self.view_grid = np.array([(y, q) for q in vp for y in va], np.float32)        # yaw, pitch offsets
        va24 = [-40, -28, -20, -9, 0, 9, 20, 28, 40]
        vp24 = [-25, -11, 0, 11, 25]
        self.view_grid_24h = np.radians([(y, q) for q in vp24 for y in va24
                                         if not (q in (-25, 0, 25) and y in (-40, -20, 0, 20, 40))]).astype(np.float32)
        self.up_dirs = np.array([[0, 0, 1.0]] + [[math.cos(t) * 0.7071, math.sin(t) * 0.7071, 0.7071]
                                                 for t in np.radians([0, 90, 180, 270])], np.float32)
        la = np.linspace(0, 2 * np.pi, N_LONG, endpoint=False)
        self.long_dirs = _stack([np.cos(la), np.sin(la)], 1).astype(np.float32)
        self.lo, self.hi = [np.asarray(v, np.float32) for v in self.w.bounds()]
        self.cell_n = np.maximum(1, np.ceil((self.hi[:2] - self.lo[:2]) / CELL_SIZE)).astype(np.int64)   # map cells (N_INTENT)
        self.cell_zmid = float(self.lo[2] + self.hi[2]) / 2.0
        self.cell_table = None                              # the map reader's 16 numbers per cell (see N_INTENT)
        if nav:
            ct_ = os.path.join(os.path.dirname(nav), "cells_{}.npy".format(os.path.splitext(os.path.basename(bsp))[0]))
            if os.path.exists(ct_):
                self.cell_table = np.load(ct_).astype(np.float32)
        self.resp_t = np.full(self.n, 99.0, np.float32)[:, None].repeat(4, 1)   # seconds since an item respawn was heard: mega, red, weapon, small
        # Test map ("lab"): fixed rooms described in maps/<map>/rooms.json (tools/make_lab_map.py). On such a map
        # every round is a lab room: an aim room (fixed placement, walking or jumping target) or a movement course.
        # New courses added to the map file are picked up here without code changes.
        self.lab, self.courses = None, []
        for cand in (os.path.join(_paths.REPO, "maps", name, "rooms.json"),
                     os.path.join("/ql/maps-data", name, "rooms.json")):
            if os.path.exists(cand):
                self.lab = json.load(open(cand))
                break
        # places that hurt (lava) or kill (a void), from the map's rooms.json: x0, y0, z0, x1, y1, z1, damage a second
        # (1000 or more = death). A player is in one when his feet are.
        self.hurt_zones = np.array((self.lab or {}).get("hurt", []), np.float32).reshape(-1, 7)
        nn2 = group * n_matches
        self.course = np.full(nn2, -1, np.int64)        # movement course a player is running (-1 = none)
        self.prog = np.zeros(nn2, np.float32)           # distance along the course's path
        self.seg = np.zeros(nn2, np.int64)
        self.c_t = np.zeros(nn2, np.float32)            # seconds in this attempt
        self.c_top = np.zeros(nn2, np.float32)
        self.c_h = np.zeros(nn2, np.float32)
        self.c_phi = np.zeros(nn2, np.float32)
        self.c_cp_idx = np.zeros(nn2, np.int64)
        self.lab_zone = np.zeros((n_matches, 4), np.float32)
        self.lab_home = np.zeros((n_matches, 3), np.float32)
        self.lab_subj = np.zeros((n_matches, 4), np.float32)    # subject spot and facing
        self.lab_jump = np.zeros(n_matches, bool)
        self.lab_p = (0.4, 0.6)                         # share of lab rounds: aim rooms / movement courses
        self.lab_force = None                           # test suite: dict(kind=..., weapon / where / jump / course)
        self.lab_aim_len, self.course_len = 25.0, 30.0
        self.lab_len = np.full(n_matches, 30.0, np.float32)     # length of the lab round each match is in
        self.items_room = np.zeros(nn2, bool)           # player is in the items room (mega health and red armor on timers)
        self.lab_items_p = 0.0                          # chance that a course round is the items room instead
        # Run-and-gun (off unless lab_gun_p > 0): the first player runs a course with a weapon, the second is a
        # target that keeps appearing ahead of him beside the path. Damage pays in proportion to the runner's speed.
        self.lab_gun_p = 0.0
        # Arena (third value of lab_p): the two players of a match fight each other in the aim box or the
        # environment box, with the same one or two random weapons. No room to avoid each other.
        self.arena = np.zeros(n_matches, np.int64)      # 0 = not an arena round, 1 = aim box, 2 = environment box
        self.arena_len = 30.0
        self.arena_rooms = (1, 2)                       # rooms used for arena rounds: 1 = aim box, 2 = environment box
        self.arena_sets = None                          # or a list of weapon sets: each player draws his own (uneven fights)
        self.arena_full_p = 0.5                         # share of arena rounds with the full weapon set (else two random weapons)
        self.percept = np.zeros((self.n, 2), np.float32)  # error on the seen direction to the enemy (yaw, pitch), degrees
        self.percept_sigma = PERCEPT_SIGMA
        self.bearing = np.zeros((self.n, 2), np.float32)    # the true direction to the enemy last frame (yaw, pitch; for PERCEPT_SPEED)
        self.bearing_ok = np.zeros(self.n, bool)
        self.flinch = np.zeros(self.n, np.float32)        # extra error on that direction after being hit, degrees
        ng_ = len(self._mates(0)) + 1                       # players per group
        self.it_t = np.full((self.n, 2), 99.0, np.float32)  # seconds since mega / red armor were last known taken (99 = not known)
        self.race_n = np.zeros((self.n, 2), np.int64)       # (1.9a, the item race: the truth) how many megas / red armors each player has taken
        self.bel_t = np.full((self.n, len(ROUTE_ITEMS)), 99.0, np.float32)   # the same for every route goal (ITEM_BELIEF)
        self.bel_prev = None                                # the goals' true state at the last look (to notice a pickup)
        self.bel_tick = 0
        self.e_got = np.zeros((self.n, ng_, 11), np.float32)    # per other player: what he is known to have (see N_MEM)
        self.e_life = np.full((self.n, ng_), 99.0, np.float32)  # per other player: seconds since his last known death
        self.life_t = np.zeros(self.n, np.float32)          # seconds since this player's own respawn
        self.first_wp = np.zeros(self.n, bool)              # has picked a weapon up in this life (statistics)
        self.big_got = np.zeros((self.n, 3), bool)         # (BIG_PICK) rocket launcher, lightning gun, railgun paid this life
        self.self_debt = np.zeros(self.n, np.float32)       # (SELF_DEBT) health and armor he took off himself, not yet refilled
        self.item_up_t = None                               # per item: seconds it has been lying there
        self.last_vel = np.zeros((self.n, 3), np.float32)   # the enemy's speed and heading when last seen
        self.walk_last = np.zeros(self.n, bool)             # the walk key as the little finger has it
        self.jump_held = np.zeros(self.n, bool)             # (2.5a) whether PMF_JUMP_HELD is active (AUTO_HOP=0)
        self.m25_phi = np.zeros(self.n, np.float32)         # (2.5a) phase-space potential Phi(x, v) on MOVE25 courses
        self.run_chain_left = np.zeros(self.n, np.int64)    # (2.5a) items remaining in chained 3-item lap
        self.jrun_dmin = np.zeros(self.n, np.float32)       # (2.5a) minimum horizontal distance to landing B_ in gap try
        self._air_land_f = np.full(self.n, -1, np.int64)    # (2.5a) frames since landing (-1: airborne)
        self.pad = np.zeros(self.n, np.float32)             # the hand on the mouse pad, degrees from the middle
        self.pad_lift = np.zeros(self.n, np.int64)          # frames the mouse is still in the air
        self.pad_on = True
        self.ear = np.zeros((self.n, 4), np.float32)        # last sound heard: direction (world, radians), height, loudness, closing
        self.ear_t = np.full(self.n, 99.0, np.float32)      # seconds since
        self.ear_hum = np.full(self.n, -1, np.int64)        # the humming weapon heard with it (RG, LG) or -1
        self.hf_cnt = np.full(self.n, -1, np.int64)         # (HEAR_FIX) frames since his last footstep (-1: not running)
        self.hf_ev = np.zeros(self.n, bool)                 # (HEAR_FIX) he made a footstep or a jump this frame
        self.hf_foot = np.zeros(self.n, bool)               # (HEAR_FIX) ... a footstep (LG_DEAF muffles these)
        self.lgd_fire = np.zeros(self.n, bool)              # (LG_DEAF) he is firing the lightning gun (step() and the plugins set it)
        self.lgq_t = None                                   # (LG_QUIET_COST) seconds since he last had the enemy acquired: made when on
        self.wr_ = None                                     # (WATCH_PAY, LG_QUIET_COST) the ring of the last 2 s: made when on
        self.hf_hum = np.zeros(self.n, np.float32)          # (HEAR_FIX) the drifting direction error on a hum (degrees)
        self.stack_p = 0.0                                  # v9: share of spawns with a random stack (health 100-200, armor 0-150)
        self.near_item_p = 0.0                              # v9: share of spawns within 2 s of the mega or the red armor
        self.intent_paid = np.zeros(self.n, np.float32)     # what the current trip has paid (taken back if abandoned)
        self.intent_teach = np.zeros(self.n, np.int64)      # what a simple rule would go for (the intention head's teacher)
        self.item_seek = 0.0                                # reward per second of travel gained toward the nearest big item
        self.seek_phi = np.full(self.n, 15.0, np.float32)   # he could use and that is lying there (see step)
        self.route_item = []
        self.intent = np.zeros(self.n, np.int64)            # the intention (see INTENTS)
        self.intent_t = np.zeros(self.n, np.float32)        # seconds since chosen
        self.intent_phi = np.zeros(self.n, np.float32)      # seconds of the way left, last frame
        self.intent_best = np.zeros(self.n, np.float32)     # ... and the least it has been on this trip (only new ground pays)
        self.contest_it = np.full(n_matches, -1, np.int64)  # CONTEST_P: the item this round began as a race for, and the seconds
        self.contest_t = np.full(n_matches, -1.0, np.float32)   # left in which taking it is counted (statistics only)
        self.intent_phi0 = np.ones(self.n, np.float32)      # ... and when the choice was made (the whole way)
        self.intent_live = np.zeros(self.n, bool)           # the head was read this frame
        self.intent_changed = np.zeros(self.n, bool)
        self.intent_new = np.ones(self.n, bool)             # just spawned: read the head at once
        self.intent_done = np.zeros(self.n, bool)           # the chosen item was taken since the choice
        self.keep_in = None                                 # (1.4c) the keep column of this frame (None: the lock rule)
        self.keep_live = np.zeros(self.n, bool)             # (1.4c) the readings his keep choice decided
        self.kown = np.zeros(self.n, bool)                  # (1.7a) this second of his readings is the keep choice's (the coin at his last lock reading)
        self.kqown = np.zeros(self.n, bool)                 # (2.1, KEEP_ZONE) ... and its quiet readings the quiet layer's (the quiet coin there)
        self.ks_b0 = np.zeros((self.n, 3), np.float32)      # (2.1, KEEP_SIG) his belief of the enemy's place when the target was chosen,
        self.ks_b0k = np.zeros(self.n, bool)                # whether he had one, his believed stack of the enemy then and whether he had one,
        self.ks_s0 = np.zeros(self.n, np.float32)           # the signals made at the last head's tick (held between ticks)
        self.ks_s0k = np.zeros(self.n, bool)
        self.ks_out = np.zeros((self.n, KSIG), np.float32)
        self.ks_tick = 0
        self.intent_arr = np.zeros(self.n, bool)            # (1.7a) his target is arrived, not ended: the enemy hunted in view, the holding place stood at
        self.arr_t = np.zeros(self.n, np.float32)           # (1.7a) seconds since the arrival
        self.khit_t = np.full(self.n, 99.0, np.float32)     # (1.7a) seconds since he was hit with the enemy out of his view
        self.out_qt = np.zeros(self.n, np.float32)          # (1.7b, OUT_LIVE) seconds since he saw the enemy or damage went between them
        self.cmb_k = np.zeros(self.n, np.int64)             # (1.7, COMBAT) the kind of order he follows (0: the target as chosen)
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
        self.fgt_k = np.zeros(self.n, np.int64)             # (2.2b, FIGHT) the fight option he is on: 0 none, 1 at him, 2 cut off, 3 an angle, 4 back off
        self.fgt_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.fgt_pass = np.zeros(self.n, bool)              # ... the enemy (the truth) passed its place since the trip began (cut off, an angle)
        self.fgt_live = np.zeros(self.n, bool)              # ... the readings a fight option was asked at and applied
        self.fg_F = None                                    # ... the last fight_feat(): the candidates' places for the readings
        self.fg_score = np.zeros((self.n, 4), np.float32)   # ... the fight network's four scores (the trainer's, a plugin's), for the hands' inputs
        self.nm_pay = np.zeros(self.n, np.float64)          # (2.2b, NEAR_MISS) this frame's near-miss pay
        self.nm_bud = np.ones(self.n, np.float64)           # ... each shooter's budget (one full near miss a second)
        # ... counters stats["near_miss"] (his counted seats as shooters): bursts near an enemy that dealt him nothing, near misses paid, their f
        #     summed, the pay summed, f lost to the cap, his projectiles burst
        self.ins_v = np.zeros(self.n, np.int64)             # (2.1, INSTR) the verb of the instruction he is under (0: none)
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
        self.ins_q = np.zeros(self.n, np.int64)             # (2.1) the instruction asks quiet
        self.ins_cspawn = np.full((self.n, INS_C), -1, np.int64)    # the candidates' spawn point (env.spawns' number; -1: the row is not about one)
        self.ins_spk = np.full(self.n, -1, np.int64)        # the spawn point of the instruction he is under (-1: none)
        self.ins_dead_t = np.full(self.n, 99.0, np.float32) # seconds since his enemy last died (99: not yet, or long ago)
        self.ins_dw = np.zeros(self.n, bool)                # ... the enemy was waiting to respawn at the last frame
        self.ins_heard_t = np.full(self.n, 99.0, np.float32)        # seconds since HE last heard the enemy (not seen: placed by a sound)
        self.ins_noise = np.full(self.n, 99.0, np.float32)  # seconds since he last made a footstep or a jump (HEAR_FIX's events; a readout)
        self.ins_s0 = np.zeros(self.n, np.float32)          # (third pass, the wake) the most he has believed the enemy's stack to be since the last wake (or since the instruction was given)
        self.ins_s00 = np.zeros(self.n, np.float32)         # ... his belief of it when the instruction was given
        self.ins_sok = np.zeros(self.n, bool)               # ... he has had a belief of it since then
        self.ins_wake_f = np.full(self.n, 9999, np.int64)   # ... frames since the last wake
        self.ins_norow = np.zeros(3, np.float64)            # (INS_NO_NONE) the readings counted: living network seats, with no valid real row, on a map without tables
        self.ins_bind_a = np.full(self.n, -1, np.int64)     # (INS_BIND) the weapon key's action the instruction set this frame (-1: his own)
        self.ins_bind_n = np.zeros(4, np.float64)           # ... this frame's counts (stats["ins_bind"])
        self.intent_ins = np.zeros(self.n, bool)            # (INSTR) his target was set by an instruction at the last intend()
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
        self.ins_rng = np.random.default_rng(int(seed) + 772101)    # the drills' own stream
        self.int_tick = 0
        self.intent_seek = 0.0                              # reward per second of the chosen way gained
        self.item_loss = 0.5                                # an enemy's mega or red costs this share of its pickup reward
        self.intent_gi = [-1] * len(INTENTS)                # intention -> index into route_goal
        self.intent_more = {}                               # NEAREST: intention -> its route goals, where a kind has several items
        self.route, self.route_goal = None, []              # the ways to the big items (see N_ROUTE)
        if nav and os.path.exists(nav):
            pos_ = {}
            for k_, d_ in enumerate(self.item_def):
                lab_ = d_[4] if d_[4] in ROUTE_ITEMS else (WEAPONS[int(d_[1])].upper() if d_[0] == "wp" else None)
                if lab_ == "YA" and "YA" in pos_ and "YA2" not in pos_:
                    lab_ = "YA2"                             # the second yellow armor of the map
                if lab_ in ROUTE_ITEMS and lab_ not in pos_:
                    pos_[lab_] = self.item_pos[k_]
            self.route_goal = [lab_ for lab_ in ROUTE_ITEMS if lab_ in pos_]
            self.route_item = [next(k_ for k_ in range(self.nI) if np.array_equal(self.item_pos[k_], pos_[lab_]))
                               for lab_ in self.route_goal]
            for k_, d_ in enumerate(self.item_def):
                lab_ = WEAPONS[int(d_[1])].upper() if d_[0] == "wp" else None
                if lab_ in ("RL", "RG", "LG") and k_ not in self.route_item:
                    self.route_goal.append(lab_)
                    self.route_item.append(k_)
            if len(self.route_goal) > self.bel_t.shape[1]:
                self.bel_t = np.full((self.n, len(self.route_goal)), 99.0, np.float32)
            if self.route_goal:
                avoid_ = None
                nodes_ = np.array(_load_nav_json(nav)["nodes"], np.float32)
                avoid_ = (self.w.contents_n(nodes_ + np.array([0, 0, MINS[2] + 1.0], np.float32)) & (C_LAVA | C_SLIME)) != 0
                more_ = dict(avoid=avoid_) if avoid_ is not None else {}
                more_["starts"] = self.spawns
                more_["tele_far"] = TELE_FAR
                if getattr(self.w, "solids", None):      # teleporter links whose straight line to the entrance is shut
                    g_ = _load_nav_json(nav)
                    nd_ = np.array(g_["nodes"], np.float32)
                    tin_ = np.array([c for k, c, d in spots if k == 1], np.float32).reshape(-1, 3)
                    tout_ = np.array([d for k, c, d in spots if k == 1], np.float32).reshape(-1, 3)
                    drop_ = set()
                    for a_, b_, t_, kind_ in g_["edges"]:
                        if kind_ == "tele" and len(tin_):
                            j_ = int(_norm(tout_ - nd_[b_], axis=1).argmin())
                            if _norm(tout_[j_] - nd_[b_]) < 150.0 and self.w.trace(nd_[a_], tin_[j_])["fraction"] < 0.97:
                                drop_.add((int(a_), int(b_)))
                    more_["drop"] = drop_
                g_ = _load_nav_json(nav)            # walker lands in it (on Lost World the stand-in died in the lava 2.6 times a
                nd_ = np.array(g_["nodes"], np.float32)       # game; at Toxicity's acid stone it stood 27% of its time)
                air_ = [(a_, b_) for a_, b_, t_, kind_ in g_["edges"] if kind_ == "air"]
                if air_:
                    A_, B_ = nd_[[e_[0] for e_ in air_]], nd_[[e_[1] for e_ in air_]]
                    over_ = np.zeros(len(air_), bool)
                    for f_ in (0.2, 0.35, 0.5, 0.65, 0.8):
                        P_ = (A_ + (B_ - A_) * f_).astype(np.float32)
                        P_[:, 2] = np.maximum(A_[:, 2], B_[:, 2]) + 8.0
                        fr_ = self.w.rays(P_, np.array([[0, 0, -1.0]], np.float32), 600.0)[:, 0]
                        end_ = P_.copy()
                        end_[:, 2] -= fr_ * 600.0 - 4.0
                        over_ |= (fr_ < 1.0) & ((self.w.contents_n(end_) & (C_LAVA | C_SLIME)) != 0)
                    self.over_hazard = int(over_.sum())
                    more_["drop"] = set(more_.get("drop", ())) | {e_ for e_, o_ in zip(air_, over_) if o_}
                self.route = RouteField(nav, [self.item_pos[k_] for k_ in self.route_item],
                                        pads=[(c, d) for k, c, d in spots if k == 0], teles=[(c, d) for k, c, d in spots if k == 1],
                                        **more_)
                self.intent_gi = [-1] + [self.route_goal.index(lab_) if lab_ in self.route_goal else -1 for lab_ in INTENTS[1:]]
                self.intent_more = {k_: np.array([g_ for g_, l_ in enumerate(self.route_goal) if l_ == INTENTS[k_]], np.int64)
                                    for k_ in range(1, len(INTENTS)) if self.route_goal.count(INTENTS[k_]) > 1}
                self.route.walk = self.route.next            # the step to take: the shortest way's, or the pros' (PRO_ROUTES)
                pr_ = os.path.join(_paths.SIM, "pro_routes", name + ".npz")
                self.route.T_walk = self.route.T             # the ways of the walking map alone (a scripted player's)
                self.route.pro_step = np.zeros(self.route.T.shape, bool)   # points whose next step is the pros', not a walk
                self._trick_points(nav, [(c, d) for k, c, d in spots if k == 0], [(c, d) for k, c, d in spots if k == 1], more_)
        # the map's holding places (sim/pro_holds/<map>.json, tools/pro_holds.py), in the file's order: N_B2, TARGETS
        self.hold_pos = np.zeros((0, 3), np.float32)        # where: a point of the walking map
        self.hold_feat = np.zeros((0, 2), np.float32)       # ... the pros' share of holds there / 10, how a pro standing there fares / 0.3
        self.hold_node = np.zeros(0, np.int64)              # ... its point of the walking map (the way to it, as an input)
        self.hold_n, self.hold_g0, self.hold_tg = 0, -1, [] # TARGETS: how many are targets, their first row among the route goals, and as goals of his legs' network
        hf_ = os.path.join(_paths.SIM, "pro_holds", os.path.splitext(os.path.basename(bsp))[0].lower() + ".json")
        if os.path.exists(hf_):
            with open(hf_, encoding="utf-8") as fh_:
                hl_ = (json.load(fh_).get("places") or [])[:HOLD_SLOTS]
            if hl_:
                self.hold_pos = np.array([p_["pos"] for p_ in hl_], np.float32).reshape(-1, 3)
                self.hold_feat = np.array([[min(1.0, max(0.0, float(p_.get("share") or 0.0) / 10.0)),
                                            min(1.0, max(-1.0, float(p_.get("outcome_over_expected") or 0.0) / 0.3))] for p_ in hl_], np.float32)
                if self.route is not None:
                    self.hold_node = np.asarray(self.route.locate(self.hold_pos), np.int64)
                    self.hold_g0 = self.route.add_goals(self.hold_pos)
                    assert self.hold_g0 == len(self.route_item)
                    self.hold_n = len(self.hold_pos)
                    for j_ in range(self.hold_n):
                        self.intent_gi[HOLD_INTENT + j_] = self.hold_g0 + j_
                    self.hold_tg = [[float(x_) for x_ in p_] for p_ in self.hold_pos]
        self.rc_tg = []                                     # (RACE) the spot legs' destinations as goals of his legs' network (after the holding places)
        self.nr_tg = []                                     # (2.4a/2.4b, NEAR_FIX24/VIA24) the nearby candidates' places as goals of his legs' network
        self.bsp_path = bsp                                 # (1.9a: item_race finds the map's walking table by it)
        self.om = None                                      # (1.7, COMBAT) the map's numbers for the order (tools/order_maps.py)
        if (False or False or False or True) and self.route is not None:     # (2.1, INSTR: the seconds of walking to the instruction's place; 2.2a: DESC_OX; 2.2b: FIGHT)
            of_ = os.path.join(_paths.SIM, "order_maps", os.path.splitext(os.path.basename(bsp))[0].lower() + ".npz")
            if os.path.exists(of_):
                z_ = np.load(of_)
                nn_ = len(self.route.nodes)
                if len(z_["nodes"]) == nn_ and np.allclose(z_["nodes"], self.route.nodes):
                    self.om = dict(vis=np.unpackbits(z_["vis"], axis=1)[:, :nn_].astype(bool), walk=z_["walk_t"].astype(np.float32),
                                   spam_pos=z_["spam_pos"], spam_node=z_["spam_node"], spam_kind=z_["spam_kind"], spam_corr=z_["spam_corridor"],
                                   spam_width=z_["spam_width"], spam_pro=z_["spam_pro_w"],
                                   spam_fire=np.unpackbits(z_["spam_fire"], axis=1)[:, :nn_].astype(bool),
                                   out_pos=z_["out_pos"], out_node=z_["out_node"], out_kind=z_["out_kind"],
                                   tele_in=z_["tele_in_node"], tele_out=z_["tele_out_node"])
                else:
                    print("COMBAT: {} was made for another walking map: no order's candidates on it".format(of_), flush=True)
        self.jumps, self.route_j, self.jump_tries = [], None, {}     # JUMPS: the pros' jumps, his ways with them, jump -> [(goal, start points, ways)]
        self.jfields = []                                   # ... the sets of ways of a jump run's players (0: route_j; JUMP_ALL: one more a jump)
        self.jrun_f = np.zeros(self.n, np.int64)            # ... which of them his try has
        self.jrun_past = np.zeros(self.n, bool)             # ... he has landed at the jump's landing (over it or not): the item is the goal
        self.jump_lab_off = np.zeros(0, bool)               # ... per jump: no teacher's labels before its landing (sim/jump_labels.json)
        self.jump_run_p = S.JUMP_RUN_P  # share of the playing time in jump runs
        self.run_tw = None                                  # ... the map's weights by intention (None: no row for this map)
        try:
            with open(RUN_TARGETS, encoding="utf-8") as fh_:
                rt_ = json.load(fh_).get(os.path.splitext(os.path.basename(bsp))[0].lower())
            if isinstance(rt_, dict) and rt_:
                self.run_tw = {INTENTS.index(k_): float(v_) for k_, v_ in rt_.items() if k_ in INTENTS and float(v_) > 0}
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
        self.jw_s = np.full(64, 0.5)     # (JUMP_WEIGHT) per jump of this map: his success, his tries counted
        self.jw_n = np.zeros(64)
        self.jfield_land = set()                            # the sets of ways (jfields) whose goal row leads to a jump's landing first
        self.jump_far = {}                                  # (JUMP_FAR_P) (jump, its entry in jump_tries) -> the far starting spots
        self._replaced = False                              # a try began inside this step: the state is read again at its end
        self.count_even = False                             # the jump counters count the even seats only (the trainer: those are always his)
        self.spam_places = np.zeros((0, 3), np.float32)     # BLIND_PLACES: where the pros' blind shots land on this map
        if BLIND_PLACES > 0:
            f_ = os.path.join(_paths.SIM, "pro_places", os.path.splitext(os.path.basename(bsp))[0] + ".json")
            if os.path.exists(f_):
                import json as json_
                self.spam_places = np.array([p_["pos"] for p_ in json_.load(open(f_))["places"]], np.float32).reshape(-1, 3)
        self.legs = np.zeros(self.n, bool)                  # LEGS: his switch as it stands (his legs, not his own movement),
        self.legs_on = np.zeros(self.n, bool)               # ... the movement network moved him this frame,
        self.legs_live = np.zeros(self.n, bool)             # ... the switch was read this frame
        self.solo_now = np.zeros(self.n, bool)              # SOLO_SELF: in a run this frame (his legs' choices not taken)
        self.ta_add = np.zeros(self.n, np.float32)          # LEGS_TURN_ADD: his correction of this frame on top of his legs' turn (degrees)
        self.legs_tick = 0
        self.legs_no = np.zeros(self.n, np.int64)           # ... readings of "my own movement" in a row (LEGS_OFF)
        self.legs_lab = np.full((self.n, 4), -1, np.int8)   # LEGS_LABEL: the movement network's four choices of this frame (-1: no label)
        self.legs_wh = np.zeros(self.n, bool)               # LEGS_KEEP: this frame a withheld stretch has a label (his own outputs moved him),
        self.legs_held = np.zeros(self.n, bool)             # ... the stretch he is in is withheld,
        self.legs_was = np.zeros(self.n, bool)              # ... his switch a frame ago (a stretch begins where it turns on),
        self.legs_keep_who = np.ones(self.n, bool)          # ... the seats stretches are withheld from, and the counters are of,
        self.rng_keep = np.random.default_rng([abs(int(seed)), 0xC1])    # ... the draws' own random stream,
        self.legs_run = np.zeros(self.n, np.int64)          # ... his frames with a label in a row (the counters' run),
        self.legs_sp0 = np.zeros(self.n, np.float32)        # ... his speed over the ground as that run began
        self.teach_runs = "all"                             # the key labels of this map's runs (the trainer's --teacher-skip): "all";
        #   "jump": none in item runs, the movement teacher's in jump runs; "none": none (a map its pupil fails on)
        self.jump_a = self.jump_b = np.zeros((0, 3), np.float32)
        self.route_o = None                                  # JUMP_OPEN: his ways outside jump runs, with the jumps that are open
        self.route_all = None                                # (2.5a) route graph with all pro_gaps links
        self._all_jlinks = None
        open_ = {}
        for part_ in JUMP_OPEN.split(";"):
            if ":" in part_:
                open_[part_.split(":")[0].strip()] = {int(x_) for x_ in part_.split(":")[1].split(",") if x_.strip()}
        open_ = self.jump_open = open_.get(os.path.splitext(os.path.basename(bsp))[0], set())
        if (JUMPS or open_ or False) and self.route is not None:
            self.jumps = JL.load(os.path.splitext(os.path.basename(bsp))[0], also=open_)
            if self.jumps:
                R_ = self.route
                lk_ = self._all_jlinks = JL.links(self.jumps, R_.nodes, R_.locate, ok=~R_.dead)
                if open_:
                    O_ = self.route_o = R_.linked([l_ for l_ in lk_ if self.jumps[l_[3]]["id"] in open_], self.jumps)
                    O_.walk, O_.T_walk = O_.next, R_.T_walk
            if self.jumps and JUMPS:
                J_ = self.route_j = R_.linked(lk_, self.jumps)
                J_.walk, J_.T_walk = J_.next, R_.T_walk
                self.jump_a = np.array([j_["a"] for j_ in self.jumps], np.float32).reshape(-1, 3)
                self.jump_b = np.array([j_["b"] for j_ in self.jumps], np.float32).reshape(-1, 3)
                for g_, lab_ in enumerate(self.route_goal):
                    same_ = self.intent_more.get(INTENTS.index(lab_), np.array([g_], np.int64))
                    best_ = J_.T[g_] <= J_.T[same_].min(0) + 1e-6       # (the item of its kind his way leads to from there)
                    for k_ in range(len(self.jumps)):
                        st_ = np.nonzero((J_.ji[g_] == k_) & (J_.jd[g_] > JL.run_up(self.jumps[k_]["need"])) & (J_.jd[g_] < 1300.0)
                                         & ~R_.dead & best_)[0]
                        if len(st_):
                            self.jump_tries.setdefault(k_, []).append((g_, st_, 0))
                self.jfields = [J_]
                self.jump_lab_off = np.zeros(len(self.jumps), bool)
                mp_ = os.path.splitext(os.path.basename(bsp))[0]
                self.jstart = {}                             # (PRO_JSTART_P) jump index -> the pros' run-up states
                self.stuck_names = []                        # (STUCK_STARTS) [(index into the jump lists, its name)]
                ps_ = os.path.join(_paths.SIM, "pro_jump_starts", mp_ + ".npz")
                if PRO_JSTART_P > 0 and os.path.exists(ps_):
                    S_ = np.load(ps_)
                    for k_, j_ in enumerate(self.jumps):
                        m_ = (S_["jump_id"] == j_["id"]) & (S_["lead"] <= PRO_JSTART_MAXLEAD)
                        if m_.any():
                            self.jstart[k_] = (S_["pos"][m_], S_["vel"][m_], S_["yaw"][m_])
                self.jfocus = np.array([JUMP_FOCUS_W if j_["id"] in JUMP_FOCUS.get(mp_, ()) else 1.0 for j_ in self.jumps])
                self.jdrop_ok = np.array([j_["id"] in self.jump_open for j_ in self.jumps], bool)   # (JUMP_KEEP_CLOSED)
                jl_ = os.path.join(_paths.SIM, "jump_labels.json")
                if os.path.exists(jl_):
                    off_ = set(json.load(open(jl_)).get("off", {}).get(os.path.splitext(os.path.basename(bsp))[0], []))
                    self.jump_lab_off = np.array([j_["id"] in off_ for j_ in self.jumps], bool)
                for k_ in (range(len(self.jumps)) if JUMP_ALL else ()):      # (see JUMP_ALL: the jump made free on the way to an item)
                    if k_ in self.jump_tries or not any(l_[3] == k_ for l_ in lk_):
                        continue
                    X_ = R_.linked([(a_, b_, 0.1 if q_ == k_ else t_, q_) for a_, b_, t_, q_ in lk_], self.jumps)
                    X_.walk, X_.T_walk = X_.next, R_.T_walk
                    nb_ = int(R_.locate(self.jump_b[k_][None])[0])
                    found_ = []
                    for g_, lab_ in enumerate(self.route_goal):
                        same_ = self.intent_more.get(INTENTS.index(lab_), np.array([g_], np.int64))
                        best_ = X_.T[g_] <= X_.T[same_].min(0) + 1e-6
                        st_ = np.nonzero((X_.ji[g_] == k_) & (X_.jd[g_] > JL.run_up(self.jumps[k_]["need"])) & (X_.jd[g_] < 1300.0)
                                         & ~R_.dead & best_)[0]
                        if len(st_) and X_.T[g_, nb_] < 1e8:
                            found_.append((float(X_.T[g_, nb_]), g_, st_))
                    for _, g_, st_ in sorted(found_, key=lambda f_: f_[0])[:2]:     # (the two items nearest behind the landing)
                        self.jump_tries.setdefault(k_, []).append((g_, st_, len(self.jfields)))
                    if k_ in self.jump_tries:
                        self.jfields.append(X_)
                for k_ in (range(len(self.jumps)) if JUMP_ALL else ()):      # (... and the jumps that still have none: to the landing first)
                    if k_ in self.jump_tries or not any(l_[3] == k_ for l_ in lk_):
                        continue
                    nb_ = int(R_.locate(self.jump_b[k_][None])[0])
                    one_ = [g_ for g_, lab_ in enumerate(self.route_goal)
                            if INTENTS.index(lab_) not in self.intent_more and J_.T[g_, nb_] < 1e8]
                    if not one_:
                        continue
                    g_ = min(one_, key=lambda q_: float(J_.T[q_, nb_]))      # the item nearest behind the landing
                    import copy as copy_
                    Rk_ = copy_.copy(R_)
                    Rk_.goals = np.array(R_.goals, np.float32).copy()
                    Rk_.goals[g_] = self.jump_b[k_]                          # (that item's row: the way to the landing)
                    X_ = Rk_.linked(lk_, self.jumps)
                    X_.walk, X_.T_walk, X_.goals = X_.next, R_.T_walk, R_.goals
                    ok_ = (X_.ji[g_] == k_) & (X_.jd[g_] < 1300.0) & ~R_.dead & (X_.T[g_] < 1e8)
                    far_ = float(X_.jd[g_][ok_].max()) if ok_.any() else 0.0
                    if not ok_.any():
                        continue
                    need_ = JL.run_up(self.jumps[k_]["need"])
                    st_ = np.nonzero(ok_ & (X_.jd[g_] >= (need_ if far_ > need_ else 0.6 * far_)))[0]
                    if not len(st_):
                        continue
                    X_.T[g_] = np.where(X_.T[g_] < 1e8, X_.T[g_] + J_.T[g_, nb_], X_.T[g_]).astype(X_.T.dtype)   # (... and the rest from there)
                    self.jump_tries[k_] = [(g_, st_, len(self.jfields))]
                    self.jfield_land.add(len(self.jfields))
                    self.jfields.append(X_)
                if JUMP_FAR_P > 0:
                    self._jump_far_spots()
                self.n_real_jumps = len(self.jumps)
                if STUCK_STARTS:                             # (STUCK_STARTS) the spots he gets stuck at, as tries after the jumps
                    for sp_ in [x_ for x_ in json.load(open(STUCK_FILE)) if x_["map"] == mp_]:
                        if sp_["goal"] not in self.route_goal:
                            continue
                        g_ = int(np.argmin([float(J_.T[q_, int(R_.locate(np.array([sp_["start"]], np.float32))[0])]) if lab_ == sp_["goal"]
                                            else 1e9 for q_, lab_ in enumerate(self.route_goal)]))
                        a_ = np.array(sp_["start"], np.float32)
                        n0_ = int(R_.locate(a_[None])[0])
                        if float(J_.T[g_, n0_]) >= 1e8:
                            continue
                        nd_, b_ = n0_, None                  # the escape: the first spot on his way at STUCK_ESC units from the start
                        for _ in range(400):
                            nx_ = int(J_.next[g_, nd_])
                            if nx_ < 0:
                                break
                            nd_ = nx_
                            if math.hypot(*(R_.nodes[nd_][:2] - a_[:2])) >= STUCK_ESC or abs(float(R_.nodes[nd_][2] - a_[2])) >= 48.0:
                                b_ = np.array(R_.nodes[nd_], np.float32)
                                break
                        if b_ is None:
                            b_ = np.array(R_.goals[g_], np.float32)
                        k_ = len(self.jump_a)
                        self.jump_a = np.concatenate([self.jump_a, a_[None]])
                        self.jump_b = np.concatenate([self.jump_b, b_[None]])
                        self.jump_lab_off = np.append(self.jump_lab_off, True)
                        self.jfocus = np.append(self.jfocus, 1.0)
                        self.jdrop_ok = np.append(self.jdrop_ok, True)
                        self.jump_tries[k_] = [(g_, np.array([n0_]), 0)]
                        jt_, rs_ = float(sp_.get("jitter", 24.0)), np.random.default_rng(7 + k_)    # (its own draws: the run's stream untouched)
                        P_ = a_[None] + np.c_[rs_.uniform(-jt_, jt_, (64, 2)), np.zeros(64)].astype(np.float32)
                        self.jstart[k_] = (P_, np.zeros((64, 3), np.float32),
                                           (float(sp_["yaw"]) + rs_.uniform(-30, 30, 64)).astype(np.float32))
                        self.stuck_names.append((k_, sp_["name"]))
                if JUMP_SOLID_FIX:                           # (JUMP_SOLID_FIX) no start spot inside something solid
                    self._jump_solid_fix()
                self.jrunup = {}                             # (JUMP_RUNUP) (jump, entry) -> run-up start spots
                self.jrunup_line = set()
                if JUMP_RUNUP > 0:
                    self._jump_runup()
                    self._jump_runup_drop()
                sk_ = JUMP_SKIP.get(mp_, set())                  # (JUMP_SKIP) the jumps the owner left out of practice
                for k_ in [k_ for k_ in list(self.jump_tries) if k_ < self.n_real_jumps and int(self.jumps[k_]["id"]) in sk_]:
                    del self.jump_tries[k_]
                    self.jump_far = {kk_: v_ for kk_, v_ in self.jump_far.items() if kk_[0] != k_}
                    self.jrunup = {kk_: v_ for kk_, v_ in self.jrunup.items() if kk_[0] != k_}
                    self.jrunup_line = {kk_ for kk_ in self.jrunup_line if kk_[0] != k_}
                    self.jstart.pop(k_, None)
        self.rjs, self.rj_fields, self.rj_g, self.rj_start = [], [], [], []     # RJ_RUN_P: the map's rocket jumps, a try's ways,
        self.rj_open_field = None                           # ... the goal row that is the landing, the starting spots; RJ_OPEN
        self.rj_run_p = RJ_RUN_P
        self.rjrun = np.zeros(self.n, bool)                 # in a rocket jump run
        self.rjrun_k = np.zeros(self.n, np.int64)           # ... the rocket jump his try is for (into rjs)
        self.rjrun_t = np.zeros(self.n, np.float32)         # ... the seconds the try has left
        self.rjrun_edge = np.zeros(self.n, bool)            # ... he has been at its take-off
        self.rjrun_new = np.zeros(self.n, bool)             # ... the try began this frame
        self.rjrun_air = np.zeros(self.n, np.int64)         # ... frames in the air since he last touched the floor
        self.rjrun_from = np.zeros(self.n, bool)            # ... he has been at the take-off since he last touched the floor
        mapn_ = os.path.splitext(os.path.basename(bsp))[0]
        rj_open_ = {}
        for part_ in RJ_OPEN.split(";"):
            if ":" in part_:
                rj_open_[part_.split(":")[0].strip()] = part_.split(":")[1].strip()
        rj_runs_ = (RJ_RUN_P > 0 or RJ_ONLY_MAP) and (not RJ_ONLY_MAP or mapn_ in RJ_ONLY_MAP)   # (RJ_ONLY: the runs on its maps only)
        if (rj_runs_ or mapn_ in rj_open_) and self.route is not None:
            RJ_ = RJM
            R_ = self.route
            rjs_ = RJ_.load(mapn_, only=RJ_.cleared(mapn_))
            lk_ = RJ_.links(rjs_, R_.nodes, R_.locate, ok=~R_.dead)
            items_ = [g_ for g_, lab_ in enumerate(self.route_goal) if INTENTS.index(lab_) not in self.intent_more
                      and 0 < INTENTS.index(lab_) < HOLD_INTENT]       # (a row of an item the map has once: its intention names it alone)
            keep_ = sorted({l_[3] for l_ in lk_})
            if RJ_ONLY_MAP:                                  # (RJ_ONLY) the runs' rocket jumps: its numbers only
                keep_ = [k_ for k_ in keep_ if rjs_[k_]["id"] in RJ_ONLY_MAP.get(mapn_, ())]
            if rj_runs_ and items_ and keep_:
                self.rjs = [rjs_[k_] for k_ in keep_]
                if RJ_LOOK_CLEAR:                            # (RJ_LOOK_CLEAR) the look-down of the execution that cleared it
                    fc_ = json.load(open(os.path.join(_paths.SIM, "rj_clear.json"))).get("first", {}).get(mapn_, {})
                    for r_ in self.rjs:
                        if str(r_["id"]) in fc_ and fc_[str(r_["id"])].get("pitch") is not None:
                            r_["look"] = float(fc_[str(r_["id"])]["pitch"])
                new_ = {k_: j_ for j_, k_ in enumerate(keep_)}
                lk2_ = [(a_, b_, t_, new_[k_]) for a_, b_, t_, k_ in lk_ if k_ in new_]   # (RJ_ONLY: its links only)
                for j_, r_ in enumerate(self.rjs):
                    g_ = min(items_, key=lambda q_: float(_norm(np.asarray(R_.goals[q_]) - r_["b"])))   # (the item nearest the landing: its row)
                    X_ = RJ_.field(R_, g_, [l_ for l_ in lk2_ if l_[3] == j_], self.rjs, goal=r_["b"])
                    d_ = np.hypot(R_.nodes[:, 0] - r_["a"][0], R_.nodes[:, 1] - r_["a"][1])
                    st_ = np.nonzero((X_.ji[g_] == j_) & (X_.jd[g_] >= RJ_BACK[0]) & (X_.jd[g_] <= RJ_BACK[1]) & ~R_.dead)[0]   # (RJ_BACK units of way before it)
                    if not len(st_):
                        side_ = ((R_.nodes[:, :2] - r_["a"][:2]) * (r_["b"][:2] - r_["a"][:2])).sum(1) <= 0.0
                        st_ = (d_ > 30.0) & (d_ < 90.0) & (np.abs(R_.nodes[:, 2] - r_["a"][2]) < 30.0) & ~R_.dead & (X_.T[g_] < 1e8)
                        st_ = np.nonzero(st_ & side_)[0] if (st_ & side_).any() else np.nonzero(st_)[0]
                    if not len(st_):
                        st_ = np.nonzero((d_ < 44.0) & (np.abs(R_.nodes[:, 2] - r_["a"][2]) < 30.0) & ~R_.dead)[0]
                    self.rj_fields.append(X_)
                    self.rj_g.append(int(g_))
                    self.rj_start.append(st_)
                self.rj_a = np.array([r_["a"] for r_ in self.rjs], np.float32).reshape(-1, 3)
                self.rj_b = np.array([r_["b"] for r_ in self.rjs], np.float32).reshape(-1, 3)
            if mapn_ in rj_open_:                            # (RJ_OPEN) his ways in games with the open rocket jumps
                ids_ = None if rj_open_[mapn_] == "all" else {int(x_) for x_ in rj_open_[mapn_].split(",") if x_.strip()}
                lo_ = [l_ for l_ in lk_ if ids_ is None or rjs_[l_[3]]["id"] in ids_]
                if lo_:
                    js_, lj_ = [], []
                    if self.route_o is not None:             # (JUMP_OPEN too: its open jumps first, then the rocket jumps)
                        js_ = list(self.jumps)
                        lj_ = [l_ for l_ in JL.links(self.jumps, R_.nodes, R_.locate, ok=~R_.dead) if self.jumps[l_[3]]["id"] in self.jump_open]
                    self.rj_open_field = RJ_.linked_all(R_, lj_ + [(a_, b_, t_, k_ + len(js_)) for a_, b_, t_, k_ in lo_], js_ + rjs_,
                                                        RJ_OPEN_COST, n_plain=len(js_))
        self.rj_live = len(self.rjs) > 0
        self.rj_lab = np.zeros(self.n, np.int8)            # (RJ_TEACH) "jump and fire now" for his next frame
        self.rjc_lab = np.full((self.n, RJC_HEADS), -1, np.int8)   # (RJ_COPY) the runner's choice for his next frame (-1: none)
        self.rjc_hp0 = np.zeros(self.n, np.float32)         # ... health and armor at the try's start
        self.rjc_live = np.zeros(self.n, bool)              # ... a try counted and not yet ended
        self.rjc_up = np.full(self.n, 99, np.int64)         # ... frames since he left the floor at the take-off (99: he did not)
        self.rjc_ammo0 = np.zeros(self.n, np.float32)       # ... rockets at the try's start (fewer: the shot of this try is out)
        self.rjc_go = np.zeros(self.n, bool)                # ... the label of the last frame was "jump and fire"
        self.rc = None                                      # (ROUTE_COPY) the routes on this map (None: none)
        self.rc_rng = np.random.default_rng(9173)           # (ROUTE_COPY) its own stream: which route a try takes
        self.rc_r = np.full(self.n, -1, np.int64)           # ... the route of his try (-1: none)
        self.rc_g = np.zeros(self.n, np.int64)              # ... the goal row of his try's ways
        self.rc_ph = np.zeros(self.n, np.int64)             # ... the phase (0 to the staging spot, 1 the maneuver, 2 the hop's
        self.rc_i = np.zeros(self.n, np.int64)              # flight, 3 the gap's, 4 over it); the reference frame
        self.rc_side = np.ones(self.n, np.int64)            # ... the air strafe's side
        self.rc_jmp = np.zeros(self.n, bool)                # ... the label of the last frame pressed the jump
        self.rc_down = np.zeros(self.n, bool)               # ... (hop2) he touched the floor after the hop
        self.rc_vz = np.zeros(self.n, np.float32)           # ... his upward speed as the last frame ended
        self.rc_live = np.zeros(self.n, bool)               # ... a counted try not yet ended
        self.rc_arr = np.zeros(self.n, bool)                # ... the try ends at the armor
        self.way =np.zeros(self.n, np.int64)               # WAYS: his way to his target (0 the shortest, 1 the second set, 2 the third),
        self.way_was = np.zeros(self.n, np.int64)           # ... as it was before this frame's reading,
        self.way_live = np.zeros(self.n, bool)              # ... it was read this frame (with the intention),
        self.way_phi0 = np.ones((self.n, N_WAYS), np.float32)   # ... the whole way by each set when the target was chosen (the pay's scales)
        self.way_field, self.way_plan, self.way_report = None, None, None    # ... the set of ways that has the others beside it; sim/ways.py's plan
        self.t_ways = {}                                    # ... the movement network's own second and third fields (made when first needed)
        self.way_map = os.path.splitext(os.path.basename(bsp))[0].lower()
        self.way_trips = []                                 # WAY_MEASURE: the trips between two places that ended in this step,
        self.wt_from = np.full(self.n, -1, np.int64)        # ... the route goal he took last in this life (-1: none yet),
        self.wt_n = np.zeros(self.n, np.int64)              # ... the points of his path since,
        self.wt_t = np.zeros(self.n, np.float32)            # ... the seconds since,
        self.wt_pts = None
        self.wt_tick = 0
        self.soak = np.zeros(self.n, np.float32)            # damage his armor took this frame (see ARMOR_COST)
        self.pro_air = None                                 # PRO_JUMP: the pros' share of moving time in the air, per cell
        pj_ = os.path.join(_paths.SIM, "pro_jump", os.path.splitext(os.path.basename(bsp))[0] + ".npz")
        if PRO_JUMP and os.path.exists(pj_):
            z_ = np.load(pj_)
            self.pro_air = (z_["air"], z_["lo"], float(z_["zmid"]), float(z_["cell"]))
        self.shot_scarce = np.ones(NW, np.float32)          # SHOT_COST: how scarce each gun's ammo is on this map, and
        self.shot_way = None                                # the seconds to its nearest ammo from every graph point
        self.flinch_on = True
        self.focus = np.full(self.n, FOCUS_SECS, np.float32)   # seconds of sharp tracking left
        self.focus_on = True
        self.vel_frames = VEL_REACT_FRAMES              # delay on the enemy's velocity (see observe)
        self.vel_frames = max(0, int(round(VEL_DELAY_MS / 1000.0 / DT)))
        self.dmg_taken_w = DMG_TAKEN_W                  # weight of damage taken against damage dealt
        self.key_limits = True                          # finger limits on the movement keys (KEY_HOLD, KEY_RATE)
        self.fov_sight = True                           # geometry only inside the field of view
        self.key_last = np.tile(np.array([1, 1, 0], np.int64), (nn2, 1))    # the key states in effect
        self.key_hold = np.full((nn2, 5), 99, np.int64)                    # frames since each finger last acted
        self.key_tok = np.full(nn2, KEY_BURST, np.float32)                 # budget of key changes
        self.key_req = np.tile(np.array([1, 1, 0, 0], np.int64), (nn2, 1)) # the left hand's standing decision: keys, weapon
        self.key_tick = 0
        self.key_dec = np.ones(nn2, bool)                   # this frame the left hand's outputs were read (see limit_keys)
        self.round_fac = self.rng.uniform(0.67, 1.33, n_matches).astype(np.float32)   # this round's length, as a share of the nominal one
        self.pain_t = np.full(nn2, 99.0, np.float32)    # seconds since this player last heard the enemy's pain sound
        self.pain_b = np.zeros(nn2, np.int64)           # which one: 0 under 25 health, 1 under 50, 2 under 75, 3 above
        self.arena_stack = True                         # arena rounds: random health and armor, the same for both players
        self.arena_hp = np.full(n_matches, SPAWN_HP, np.float32)
        self.arena_ar = np.zeros(n_matches, np.float32)
        self.zoom = np.zeros(nn2, bool)                 # zoomed in
        self.fire_last = np.zeros(nn2, bool)            # the fire button as the finger has it
        self.mouse_hold = np.full((nn2, 2), 99, np.int64)
        self.shot_t = np.full(nn2, 99.0, np.float32)    # seconds since the last enemy shot this player saw or heard
        self.shot_w = np.zeros(nn2, np.int64)           # the weapon of that shot
        self.shot_seen = np.zeros(nn2, bool)            # seen (else only heard)
        self.trail_t = np.full(nn2, 99.0, np.float32)   # seconds since the last enemy bullet / rail / lightning line seen
        self.trail_p = np.zeros((nn2, 3), np.float32)   # the point of that line nearest to this player
        self.no_walk = False                            # True: the walk key does nothing
        self.gun_courses = ("speed", "ramps", "slalom", "turns")
        self.gun = np.zeros(nn2, bool)                  # player is a run-and-gun runner
        self.gun_w = np.zeros(n_matches, np.int64)      # his weapon
        self.gun_tp = np.zeros(n_matches, np.float32)   # how far along the path the target stands
        self.items_len = 120.0
        if nav and os.path.exists(nav):                 # movement goals: mega, red and yellow armor
            goals = [self.item_pos[k] for k, d in enumerate(self.item_def) if d[4] in ("MH", "RA", "YA")]
            if goals:
                from movement_env import NavField
                self.field = NavField(nav, goals, world=self.w)
            if True and not teacher:                         # (his legs' network where no teacher is passed: checks, servers)
                teacher = _paths.repo(S.LEGS_NET)
            if goals and teacher and os.path.exists(teacher):
                import movement_env as M
                ck = np.load(teacher)                           # sim/export_policy.py output (no torch in workers)
                self.teacher_w = tuple(ck[k] for k in ("w0", "b0", "w1", "b1", "wp", "bp", "obs_mean", "obs_var"))
                # the teacher's observation code, on this world (a second World would resize shared buffers)
                T = self.teacher = M.MoveEnv.__new__(M.MoveEnv)
                T.w, T.obs_noise, T.rng = self.w, 0.0, self.rng
                T.v14 = bool(ck["v14"]) if "v14" in ck.files else False      # trained with lava and the game's step height (movement_env)
                tg = [e["origin"] for e in self.w.entities
                      if e.get("classname", "").startswith(M.GOAL_CLASSES) and "origin" in e
                      and not (T.v14 and e["classname"] == "item_quad")]
                T.field = (M.NavField(nav, tg + self.hold_tg + self.rc_tg + self.nr_tg, world=self.w, hazard=True, starts=self.spawns, drop=M.shut_teleports(self.w, nav), tele=M.teleports(self.w))
                           if T.v14 else M.NavField(nav, tg + self.hold_tg + self.rc_tg + self.nr_tg, world=self.w))     # (TARGETS: the holding places after its own goals; RACE: the spot legs; 2.4a: nr_tg)
                T.goal_pos = T.field.goals
                T.jump_obs = bool(ck["jumps"]) if "jumps" in ck.files else False   # trained with the five inputs of a jump ahead
                T.hand = bool(ck["hand"]) if "hand" in ck.files else False         # ... under his finger limits, with the five inputs of the hand
                T.mouse = bool(ck["mouse"]) if "mouse" in ck.files else False      # ... with his mouse, and its three inputs
                T.mouse_rev = self.t_rev = float(ck["mouse_rev"]) if "mouse_rev" in ck.files else 8.0
                T.c2 = int(ck["c2"]) if "c2" in ck.files else 0     # ... with the inputs of a look direction and "stand at the goal" (stage C part 2)
                t_tail_ = T.c2 + (2 if self.teacher_w[0].shape[1] >= 66 else 0)
                self.t_w0 = ((np.ascontiguousarray(self.teacher_w[0][:, :-t_tail_]), np.ascontiguousarray(self.teacher_w[0][:, -t_tail_:]))
                             if T.c2 else None)                 # (its first layer for the old inputs, and for those: _move_labels)
                self.t_bins = M.TURN_BINS
                self.t_mid = int(np.argmin(np.abs(M.TURN_BINS)))   # its choice "no turn"
                self.t_field, self.t_field_j, self.t_nav = T.field, None, (nav, tg)   # (its field with the pros' jumps: _move_teach)
                ta = np.linspace(0, 2 * np.pi, M.N_WALL, endpoint=False)
                T.wall_dirs = _stack([np.cos(ta), np.sin(ta), np.zeros_like(ta)], 1).astype(np.float32)
                tf = np.linspace(0, 2 * np.pi, M.N_FLOOR, endpoint=False)
                T.floor_off = _stack([np.cos(tf), np.sin(tf)], 1).astype(np.float32) * 96.0
                d = _norm(self.teacher.goal_pos[None, :, :] - self.field.goals[:, None, :], axis=2)
                self.t_goal = d.argmin(1).astype(np.int32)        # our goal index -> the teacher's goal index
                self.t_turn = np.abs(TURN[None, :] - M.TURN_BINS[:, None]).argmin(1)   # teacher turn bin -> ours
        n = self.n
        self.yaw = np.zeros(n, np.float32)
        self.pitch = np.zeros(n, np.float32)
        self.mv = np.zeros((n, 2), np.float32)          # mouse velocity (yaw, pitch) in degrees per frame
        self.hb = np.zeros((n, 2), np.float32)          # (HAND_BAND) the view's velocity after the hand's bandwidth
        self.h6 = np.zeros((n, 2, 2), np.float32)       # (HAND6) aim6's hand: its two stages (yaw, pitch)
        self.h7 = np.zeros((n, HAND7_MAX, 2), np.float32)   # (HAND7_AVG) the hand's last commands, newest first
        self.evd_hist = {}                              # (EVT_DELAY) the delay lines of the enemy's events, by block
        self.seat_wc = None                             # (tools/duel_eval.py's readouts) [seat, weapon, shots / hits]: None in training
        self.seat_keys = None                           # (3.0b, tools/duel_eval.py's readouts) [seat, made / refused] key actions: None in training
        self._evd_keep, self._evd_pick = 1, np.zeros(n, np.int64)
        self.sp_hist = np.zeros((n, 4), np.float32)     # his speed over the ground one to four frames ago (see N_V14; a plugin keeps it itself)
        self.wet = np.zeros(n, np.int8)                 # how deep he stands in water, slime or lava: feet 1, waist 2, head 3 (LAVA)
        self.cmd = np.zeros((n, 2), np.float32)         # last turn command (for the jerk cost)
        self.turn_dir = np.zeros(n, np.float32)         # the direction his hand turns the view (-1, 0, 1) and the frames since it
        self.rev_wait = np.zeros(n, np.float32)         # changed, counted down from the teacher's hold (for a teacher with his mouse)
        self.t_rev = getattr(self, "t_rev", 8.0)     # (the teacher's, if one was loaded above)
        self.hp = np.full(n, SPAWN_HP, np.float32)
        self.armor = np.zeros(n, np.float32)
        self.has = np.zeros((n, NW), bool)
        self.ammo = np.zeros((n, NW), np.float32)
        self.cool = np.zeros(n, np.float32)
        self.fire_cd = np.zeros(n, np.float32)          # reload left from the last shot (a switch waits for it)
        self.seen_t = np.full(n, 9.0, np.float32)       # seconds since this player last saw/heard the opponent
        self.known = np.zeros((n, 3), np.float32)       # last known opponent position
        self.style = np.zeros(n, np.int64)              # his playing style this life (STYLES; the game-server plugin sets it too)
        self.rp = np.zeros((n, K, 3), np.float32)       # projectiles, owned by player i
        self.rv = np.zeros((n, K, 3), np.float32)
        self.ra = np.zeros((n, K), bool)
        self.rnew = np.zeros((n, K), bool)              # appeared this frame (move from the next)
        self.rbase = np.zeros((n, K, 3), np.float32)    # (MISSILE_POINT) its trBase: the muzzle, or a grenade's last bounce
        self.rrest = np.zeros((n, K), bool)             # (MISSILE_POINT) a grenade lying still (TR_STATIONARY)
        self.rw = np.zeros((n, K), np.int64)            # weapon that fired it
        self.rage = np.zeros((n, K), np.float32)        # seconds in flight (grenade fuse)
        self.weapon = np.zeros(n, np.int64)
        self.fire_q = np.zeros(n, bool)                 # shots triggered last frame (they leave this frame)
        self.fire_w = np.zeros(n, np.int64)
        self.opp_hist = []                              # delayed opponent state (reaction time)
        self.dg_st = None                               # (DODGE_IN) its histories and fading sums, made by _dodge
        self.stats = dict(frags=0, suicides=0, dmg=0.0, self_dmg=0.0, jerk=0.0,
                          pick_hp=0, pick_ar=0, pick_mega=0, pick_ra=0, pick_wp=0, pick_am=0,
                          arena=np.zeros(8),              # frags, player-frames, sum of speed, frames with the enemy in view, damage,
                                                          # frames standing still, frames looking over 40 degrees up or down, crouched frames
                          zoom_frames=0.0, key_asked=0, key_changes=0, key_blocked=0,   # movement-key changes made / refused by the finger limits
                          gun=np.zeros(3),                # run-and-gun: damage dealt, runner frames, sum of runner speed
                          lab_items=np.zeros(3),          # items room: mega pickups, red armor pickups, player-frames
                          switches=0, fire_frames=0, blind_frames=0, play_frames=0, aim_err=0.0, aim_frames=0,
                          on_target=0, move_frames=0, move_arrive=0, move_speed=0.0, move_fast=0,
                          cf_rounds=0, cf_stack_kills=0, cf_plain_kills=0, stack_frames=0, stack_over=0.0, stack_big=0.0, stack_bare=0, stack_low=0, stack_cost=0.0, stack_teach_frames=0, fire_vis=0, vis_frames_h=0, shot_cost=0.0, shot_n=0, shot_fac=0.0, soak=0.0, pick_wpnew=0, contest_rounds=0, contest_taken=0,
                          know=0.0, know_frames=0, pace_pay=0.0, pace_frames=0, trip_frames=0, trip_speed=0.0,
                          drops=0, pick_drop=0, pick_drop_new=0, drop_teach_frames=0,
                          close_v=np.zeros(3), close_n=np.zeros(3),     # his speed toward an enemy in view, by health plus armor: under 60, to 125, over
                          high=np.zeros(3), high_dmg=np.zeros(3),       # B-160: frames with his enemy in view, and damage dealt, standing lower by 48 units or more, level, higher
                          sc_frags_w=np.zeros(NW),                      # frags made by scripted players, by weapon
                          jump_tries=np.zeros(64), jump_over=np.zeros(64), jump_short=np.zeros(64),   # JUMPS: per jump of this map
                          nav_frames=0, nav_speed=0.0, nav_land=0, nav_rehop=0,   # (2.5a) unseen duel travel speed & landing re-hop rate
                          jump_far=np.zeros(len(JUMP_FAR_COLS)),        # JUMP_FAR_P: tries and over by start (JUMP_FAR_COLS; counted seats)
                          jump_frames=0, start_gun=0,          # frames in jump runs; lives begun with a weapon in hand (START_GUN_P)
                          rj_tries=np.zeros(64), rj_over=np.zeros(64), rj_frames=0, rj_shots=0,   # RJ_RUN_P: per rocket jump of this map; frames, rockets fired
                          start_gun_w=np.zeros(len(WEAPONS)),  # ... by weapon
                          lob=np.zeros(3),                              # TRICKS, the lobber: frames firing at a place: plasma, grenades; at an exit
                          legs=np.zeros(8),               # LEGS: frames his legs carried him, of them with an enemy in view, frames the switch was on
                                                          # without a way, his frames alive; the first and the last of these in games; the sum of
                                                          # his speed on legs frames, on his own
                          legs_reads=np.zeros(2),         # ... the switch read, and read as "legs"
                          legs_keep=np.zeros((2, 7)),     # LEGS_LABEL / LEGS_KEEP, rows: the stretches his legs carried him, the withheld
                                                          # ones. Columns: stretches begun (his switch turned on); frames with a label, of
                                                          # them at 400 units a second or more, the sum of his speed on them; runs of such
                                                          # frames begun, runs that reached two seconds, the sum of the speed gained in them
                          en_frames=np.zeros(3),          # FIGHT_TARGET: frames his intention is the enemy, of them on his legs, with the enemy in view
                          way_reads=np.zeros(3),          # WAYS (the counted seats, see count_even): readings of his way, by the way read;
                          way_done=np.zeros(3),           # ... his trips reached (an item taken, a place stood at), by the way he was on;
                          way_frames=np.zeros(4),         # ... his frames alive in games with a target and a way to it, by way; of the frames on
                                                          # the second or third, those where it differs from the shortest from where he stands;
                          way_changes=0, way_trips_n=0,   # ... changes of the way alone; WAY_MEASURE: trips between two places kept
                          way_pay=np.zeros(2),            # ... what the ways of his trips paid him, and what trips given up gave back
                          hold_frames=np.zeros(6),        # TARGETS: frames his intention is a holding place, of them on his legs, standing at it,
                                                          # with the enemy in view; times he reached one; the sum of his speed on the way (not yet at it)
                          auto_switch=0,                  # AUTO_SWITCH: weapon changes the game made for him on an empty weapon
                          turn_add=np.zeros(3),           # LEGS_TURN_ADD: frames his legs carried him (counted seats), of them with a correction, its size (sum)
                          walk_jump=0,                    # frames of policy seats with walk and jump both asked (before WALK_NO_JUMP)
                          solo=np.zeros(2),               # SOLO_SELF: frames he drove himself in runs (counted seats, alive), his speed there (sum)
                          hop_quiet=0,                    # HOP_QUIET: take-offs whose pay it silenced
                          aw_bel=np.zeros(2), aw_tru=np.zeros(2),   # AWARE_LOG: frames, of them within 30 degrees (belief; truth)
                          aw_speed=np.zeros(6), aw_off=np.zeros(3),  # ... frames and speed sums, take-offs: in view, unseen near, far
                          aw_snd=np.zeros(22),            # ... turns after a sound by 0.1 s to 2 s, never, already facing
                          aw_emg=np.zeros(4),             # ... emergence point: frames, within 30 degrees (3D), no way, at the belief itself
                          keys_add=np.zeros(1 + len(KA_COLS)),   # LEGS_KEYS_ADD: frames his legs carried him (counted seats), of them his own output
                          #                                 in place of the legs' for each of KA_COLS
                          legs_c2=np.zeros(3),            # LEGS_LOOK: frames his legs were asked with a look point, of them his view within
                                                          # 30 degrees of it; LEGS_STAND: frames they were told to stand at the goal
                          high_pay=0.0,                                 # (HIGH_PAY) what the height of his hits added to his pay
                          rail=np.zeros(len(RAIL_COLS)),                # (RAIL_FAR_PAY) the rail by range, the counted seats in games: RAIL_COLS
                          rule_contest=np.zeros(2),                     # (RULE_CONTEST) frames the rule's lesson was silenced; frames it named an item
                          rule_hunt=np.zeros(2),                        # (RULE_HUNT) the same
                          rule_blind=np.zeros(2),                       # (RULE_BLIND) the same, for a fresh belief of the enemy's place
                          pick_by=np.zeros(16),                         # (ITEM_RATE) by item (PICK_BY): pickups, then points gained
                          item_pt=np.zeros(3),                          # (ITEM_PT_LO) points gained at or under 100, above 100, decayed
                          sm_pass=np.zeros(10),                         # (SM_PASS) passes by kind (SM_KINDS), then taken by kind
                          contact=np.zeros(5),                          # (CONTACT_FREE) begun, free, readings in free contact, changes, changes to the enemy

                          style=np.zeros((4, 10)),        # per style: frames, his weapon in hand, enemy in view, in his band, sum of
                                                          # distance in view, damage, damage with his weapon, big weapons held, frags, deaths
                          wrule_frames=0, wrule_agree=0,
                          frags_vs_bot=0, bot_frags=0, target_kills=0, bot_frames=0, aim_round_frames=0,
                          w_dist=np.zeros((3, NW)), dmg_h=0.0, dmg_from_script=0.0,
                          hand_g=np.zeros(NW),                            # ... in games alone (not in one-weapon rounds)
                          hand_w=np.zeros(NW), blind_w=np.zeros(NW),      # frames with each weapon in hand; frames firing it with no enemy seen for a second
                          speed_pay=0.0, speed_pay_run=0.0, speed_frames=0, move_teach_frames=0,
                          blind_rl=0, blind_rl_how=np.zeros(5), prefire_frames=0, blind_bill=0,   # blind rockets: wasted, a jump, near, on a way, at one of the pros' places
                          vs_persona=np.zeros((3, len(PERSONAS))), fall_dmg=0.0, duck_frames=0, walk_frames=0)      # rows: frags against, deaths to, frames
        for wn in WEAPONS:
            self.stats[wn + "_shots"] = 0               # shots, ticks or pellets fired
            self.stats[wn + "_shots_vis"] = 0           # ... while the opponent was in view
            self.stats[wn + "_hits"] = 0
            self.stats[wn + "_frags"] = 0
        self.stats["hurt_dmg"], self.stats["void_deaths"] = 0.0, 0
        self.stats["preaim"] = np.zeros((4, NW))         # (PREAIM_PAY) fresh sightings by the weapon in hand: n, error summed, within 15 deg, q summed
        self.stats["preaim_x"] = np.zeros(len(PREAIM_X_COLS))
        self.pa_closed = None                            # (PREAIM_PAY) the books, made at the first frame (_preaim)
        if STAGGER_START:
            self.stats["stagger"] = np.zeros(2)          # (STAGGER_START) games begun at a drawn point of the clock, their start seconds
        self.stats["rsp_waits"], self.stats["rsp_wait_frames"] = 0, 0
        # (HAND_TEACH) the weapon in his hand with nobody in view: the pros' table for this map, what is kept a player, the counters
        self.hand_tab = None                                # [state, band, weapon] the pros' shares (None: no sim/pro_hand.json)
        hnd_f = os.path.join(_paths.SIM, "pro_hand.json")
        if os.path.exists(hnd_f):
            with open(hnd_f, encoding="utf-8") as hnd_h:
                hnd_t = json.load(hnd_h)
            hnd_m = hnd_t["maps"].get(os.path.splitext(os.path.basename(bsp))[0].lower()) or hnd_t["maps"]["all"]
            self.hand_tab = np.zeros((2, 4, NW), np.float32)
            self.hand_tab[:, :, [WEAPONS.index(w_) for w_ in hnd_t["weapons"]]] = np.array(hnd_m["share"], np.float32)
        assert not False or self.hand_tab is not None, "HAND_TEACH=1 needs sim/pro_hand.json (tools/pro_hand.py)"
        self.hand_fr = np.zeros(n, np.int64)                # frames since an enemy was last in his view (in a new round: since it began)
        self.hand_ever = np.zeros(n, bool)                  # an enemy has been in his view in this round
        self.hand_p0 = np.zeros((n, 3), np.float32)         # where his standing stretch began, and its frames (a hold from HAND_HOLD_F on)
        self.hand_hf = np.zeros(n, np.int64)
        self.hand_a0 = np.zeros(n, bool)                    # ... he could hold on the stretch's first frame (it is the hold's first then)
        self.hand_buf = np.full((HAND_HOLD_F + 1, n), -1, np.int64)   # the last frames' places in qhand, until it is known whether they
        self.hand_bp = 0                                    # were in a hold (-1: a frame that is not counted); where the oldest is
        self.hand_wp = np.full(n, -1, np.int64)             # the weapon in his hand a frame ago
        self.hand_state = np.full(n, 2, np.int64)           # this frame: 0 travelling, 1 holding, 2 neither; the band; nobody in view
        self.hand_band = np.full(n, 3, np.int64)            # for 1 s or more in a game on a network's seat (for the checks)
        self.hand_quiet = np.zeros(n, bool)
        self.hand_lab = np.zeros((n, 1 + NW), np.float32)   # the target of his next reading of the weapon key (zeros: no label)
        self.stats["qhand"], self.stats["qhand_meet"], self.stats["qhand_sw"] = np.zeros((3, 4, NW)), np.zeros(NW), np.zeros(2)
        self.stats["qhand_on"], self.stats["qhand_pro"] = np.zeros((2, 4, NW)), np.zeros((2, 4, NW))
        # HOP_PAY: what it paid, take-offs that paid, his take-offs with nobody in view, chains begun
        self.stats["hop_pay"], self.stats["hop_n"], self.stats["hop_takeoffs"], self.stats["hop_chains"] = 0.0, 0, 0, 0
        self.hop_best = np.zeros(n, np.float32)             # ... the best take-off speed of his chain of hops (0: no take-off yet)
        self.hop_sum = np.zeros(n, np.float32)              # ... what the chain has paid him
        self.hop_gnd = np.zeros(n, np.int64)                # ... his frames on the ground since he landed
        self.hop_k = np.zeros(n, np.int64)                  # ... the chain's take-offs so far that could be paid
        self.hop_sp = np.zeros(n, np.float32)               # ... his speed over the ground a frame ago
        self.hc_len = np.zeros(n, np.int64)                 # (HOP_CHAIN) the hops of his chain so far (0: none)
        self.hc_best = np.zeros(n, np.float32)              # ... its best take-off speed over the ground
        self.hc_gnd = np.zeros(n, np.int64)                 # ... his frames on the ground since he landed
        self.hc_sp = np.zeros(n, np.float32)                # ... his speed over the ground a frame ago
        self.key_jump = np.zeros(n, bool)                   # (JUMP_EVERY) this frame his jump was read between the hand's readings
        self.je_rng = None
        self.stats["jump_every"] = np.zeros(len(JE_COLS))
        self.je_rng = np.random.default_rng(seed + 7771)  # (its own stream: the simulator's own draws are as without it)
        # The game's pay (v0.2): the part of the last frame's reward that pays for items and stack, per player. In it: a
        # pickup's pay (item_reward: health, armor, a new weapon, a dropped one; the items room's), what an enemy's mega
        # or red costs (item_loss), the way to his chosen item (intent_seek, what a trip given up gives back, the price of
        # changing the intention; item_seek), item runs and jump runs (RUN_SCALE against the clock, RUN_ARRIVE, what a
        # failed try gives back) and the older movement rounds' run to a big item, the stack (STACK_PAY, STACK_WPN,
        # STACK_BARE, STACK_LOW) and knowing where the enemy is (KNOW_PAY). Not in it: damage, frags and deaths, shots,
        # blind fire, the hand's costs, styles, speed and pace pay, hop pay, the test map's courses. The reward is the same.
        self.r_long = np.zeros(n, np.float32)
        self.intent_fast = np.zeros(n, np.float32)          # the part of intent_paid that was pay for speed (not the game's pay)
        # mega / red armor: seconds they lay there before being taken (sum), times taken; first weapon of a life:
        # seconds after the spawn (sum), count
        self.stats["big_wait"], self.stats["big_taken"], self.stats["first_wp"] = np.zeros(2), np.zeros(2), np.zeros(2)
        self.stats["direct"] = 0                        # rockets hitting the body
        # intentions: frames per intention; trips chosen, reached, abandoned, ended by death; seconds to reach (sum)
        self.stats["intent_frames"], self.stats["intent_trips"], self.stats["intent_reach"] = np.zeros(len(INTENTS)), np.zeros(4), 0.0
        self.stats["big_up"], self.stats["big_frames"] = np.zeros(2), 0      # mega / red: frames lying there, frames
        self.big_ids = [next((k_ for k_, d_ in enumerate(self.item_def) if d_[4] == lab_), -1) for lab_ in ("MH", "RA")]
        # per course: attempts, finishes, time (finished attempts), distance, top speed, speed sum, frames, falls, height
        self.stats["course"] = np.zeros((16, 9))
        self.lab_course_ids = list(range(len(self.courses)))     # courses used when a lab round picks one
        self._game_init()
        self._v02_init(bsp)
        self._es_init()
        self.stats["run_item"] = np.zeros(1 + len(INTENTS))  # (RUN_TARGET_W) item runs begun, targets drawn by the table by intention
        if MOMENTS:                                          # (MID_START_P, SPAWN_START_P) the saved moments of whole games
            self._moment_init(seed)
        if RDRILL:                                           # (RDRILL) the rail drill's lines of this map, its state, its books
            self._rdr_init(bsp, seed)
        if PRO_START_P > 0:                                 # (PRO_START_P) the moments of the pros' duels on this map
            self._pro_start_init(bsp)
        if OPENINGS:                                         # (OPENINGS) the pros' openings by spawn point
            self._open_init(bsp)
        for i in range(n):
            self._spawn(i, avoid=None if i % G == 0 else self.w.state()[i - 1, :3])
        self.state = self.w.state()
        self.visible = np.zeros(n, bool)

    # ---------------------------------------------------------------- spawning / helpers
    def _acq_need(self):
        """frames an enemy must be in view before he is noticed: the acquire delay less the tracking delay, at least one.
        One number as ever; one a seat with SEAT_DELAYS (react_seat, acquire_seat)"""
        if self.react_seat is None and self.acquire_seat is None:
            return max(1, self.acquire_frames - self.react_frames)
        return np.maximum(1, (self.acquire_frames if self.acquire_seat is None else self.acquire_seat)
                          - (self.react_frames if self.react_seat is None else self.react_seat))

    def _fresh(self, i, yaw):
        self.yaw[i], self.pitch[i] = yaw, 0.0
        self.brain_draw(i)
        self.lava_t[i] = 0.0
        self.rsp_wait[i] = 0                                 # (RESPAWN_QL) a new life is in play
        self.mv[i] = 0.0
        self.hb[i] = 0.0
        self.h6[i] = 0.0
        self.h7[i] = 0.0
        self.cmd[i] = 0.0
        self.turn_dir[i], self.rev_wait[i] = 0.0, 0.0
        self.hp[i], self.armor[i], self.cool[i] = SPAWN_HP, 0.0, 0.0
        self.fire_cd[i] = 0.0
        self.duck[i] = False
        self.key_last[i], self.key_hold[i], self.key_tok[i] = (1, 1, 0), 99, KEY_BURST
        self.key_req[i] = (1, 1, 0, 0)
        o_ = self.others[i]
        o1 = o_[(self.shot_src[o_] == i) | (self.G == 2)]
        self.shot_t[o1] = self.trail_t[o1] = 99.0           # what the others knew about this player's shots is void
        o1 = o_[(self.pain_src[o_] == i) | (self.G == 2)]
        self.pain_t[o1] = 99.0
        self.dmg_on[self.grp[i], self.slot[i]] = 0.0
        self.zoom[i], self.fire_last[i], self.mouse_hold[i] = False, False, 99
        self.flinch[i], self.focus[i] = 0.0, FOCUS_SECS
        self.life_t[i], self.first_wp[i] = 0.0, False
        self.big_got[i], self.self_debt[i] = False, 0.0
        if RAIL_CHAIN and getattr(self, "rc_paid", None) is not None and i < len(self.rc_paid):
            self.rc_paid[i] = False                          # (2.2c) a new life: the rail's pickup pay may come again
        if self.intent[i] > 0 and not self.intent_done[i]:
            self.stats["intent_trips"][3] += 1
        self.intent[i], self.intent_t[i], self.intent_new[i], self.intent_done[i] = 0, 0.0, True, False
        self.cmb_k[i] = 0                                # legs' look point read the kind before the next reading)
        self.fgt_k[i], self.fgt_pass[i] = 0, False
        self.way[i], self.wt_from[i] = 0, -1                # (WAYS, WAY_MEASURE)
        self.pad[i], self.pad_lift[i], self.ear_t[i] = 0.0, 0, 99.0
        self.walk_last[i] = False
        self.jump_held[i] = False
        self._air_land_f[i] = -1
        self.e_got[self._mates(i), self._slot(i)] = 0.0     # what the others knew him to have is gone with him
        self.v02_pk[self._mates(i), self._slot(i)] = 0.0    # (N_V02: his big pickups as the others counted them)
        self.dmg_life[i ^ 1] = 0.0                  # what the opponent knows about this player's damage resets
        mode = int(self.mode[i // self.G])
        kind = int(self.kind[i // self.G])
        game_ = GAME_ON and bool(self.game[self._match_of(i)])    # (a whole game or a late round: the game's spawn, see GAME_P)
        if self.stack_p > 0 and kind == NORMAL and self.script[i] == 0 and not game_ and self.rng.random() < self.stack_p:
            self.hp[i] = float(self.rng.uniform(100.0, 200.0))     # a random stack: the worth of armor is learned in fights
            self.armor[i] = float(self.rng.uniform(0.0, 150.0))
        self.intent_paid[i] = 0.0
        self.resp_t[i] = 99.0
        self.has[i] = False
        self.ammo[i] = 0.0
        if (kind in (MOVE, COURSE) and self.run_k[i] < 0) or self.script[i] == 1:   # movement round / course / strafing target: unarmed
            self.weapon[i] = G
        elif mode >= 0:                                 # one weapon (finite ammo) + gauntlet
            self.has[i, mode] = True
            self.has[i, G] = True
            self.ammo[i, mode] = DRILL_AMMO[mode]
            self.weapon[i] = mode
            if self.drill_mix[self._match_of(i)]:
                self.has[i, MG] = True                      # a mixed drill: the machine gun too, and half the time it is the
                self.ammo[i, MG] = LOADOUTS["all"][1][MG]   # one in his hand, so that taking the other is his to decide
                if self.rng.random() < 0.5:
                    self.weapon[i] = MG
        else:
            owned, ammo = LOADOUTS[self.loadout]
            if self.loadout == "all":
                owned = tuple(k for k in owned if k in self.map_weapons and (self.sg_spawn or k != SG))
                ammo = {k: v for k, v in ammo.items() if k in owned or k == MG}
            if self.load_sets[i] is not None and self.script[i] != 2:   # this round's drawn weapon set
                owned = self.load_sets[i]
                ammo = {k: LOADOUTS["all"][1][k] for k in owned}
                ammo[MG] = LOADOUTS["all"][1][MG]
            self.has[i, ALWAYS] = True
            for k in owned:
                self.has[i, k] = True
            for k, v in ammo.items():
                self.ammo[i, k] = v
            # spawn holding a random owned weapon, so normal fights are experienced with every weapon
            # (always starting on rockets, he switched to the shotgun once and never tried the others)
            self.weapon[i] = int(self.rng.choice(owned)) if owned else MG
            gun_ = []
            if gun_ and kind == NORMAL and self.script[i] == 0 and self.run_k[i] < 0 and not game_ and self.rng.random() < START_GUN_P:
                if START_GUN_W:
                    gw_ = np.array([START_GUN_W[WEAPONS[w_]] for w_ in gun_], np.float64)
                    w_ = int(gun_[int(self.rng.choice(len(gun_), p=gw_ / gw_.sum()))])
                else:
                    w_ = int(gun_[int(self.rng.integers(len(gun_)))])   # (see START_GUN_P; only a weapon the map has)
                self.has[i, w_] = True
                self.ammo[i, w_] = max(float(self.ammo[i, w_]), float(LOADOUTS["all"][1][w_]))
                self.weapon[i] = w_
                self.stats["start_gun"] += 1
                self.stats["start_gun_w"][w_] += 1
            if self.script[i] == 2:                     # the scripted fighter does not run dry
                self.ammo[i] = np.minimum(AMMO_MAX, self.ammo[i] * 3)
        if self.script[i] == 3 and self.sc_persona[i] == HOLDER and self.hold_ahead[i]:   # ahead from the first second, once
            self.hold_ahead[i] = False
            self.armor[i] = 100.0
            for w_ in (RL, LG, RG):
                self.has[i, w_] = True
                self.ammo[i, w_] = max(self.ammo[i, w_], AMMO_MAX[w_] * 0.4)
        if self.script[i] == 3 and self.sc_persona[i] in (LOBBER, WATCHER):   # their tools, every life
            for w_ in ((GL, PG) if self.sc_persona[i] == LOBBER else (RG,)):
                self.has[i, w_] = True
                self.ammo[i, w_] = AMMO_MAX[w_]
        self.hunt_t[i], self.x_goal[i], self.watch_t[i], self.sc_look[i] = 0.0, -1, 0.0, False
        self.seen_t[i] = 9.0
        self.vis_run[i] = 0
        self.acquired[i] = False
        self.seen2[i], self.vis_run2[i], self.acq2[i] = 9.0, 0, False
        self.ra[i] = False
        self.fire_q[i] = False
        if True and getattr(self, "wkey_hold", None) is not None and i < len(self.wkey_hold):
            self.wkey_hold[i] = 4

    def _spawn(self, i, avoid, close=None):
        game_ = GAME_ON and bool(self.game[self._match_of(i)])    # (a whole game or a late round: a spawn point, away from the enemy)
        if self.near_item_p > 0 and self.route is not None and self.script[i] == 0 and self.run_k[i] < 0 and not game_ and self.rng.random() < self.near_item_p:
            gis = [g_ for g_, lab_ in enumerate(self.route_goal) if lab_ in ("MH", "RA")]
            if gis:                                          # near the mega or the red: he tastes the stack (v9)
                g_ = int(self.rng.choice(gis))
                near = np.nonzero(self.route.T[g_] < 2.0)[0]
                if len(near):
                    p = self.route.nodes[int(self.rng.choice(near))]
                    face = float(self.rng.uniform(-180, 180))
                    self.w.reset(i, (p[0], p[1], p[2] + 9.0), (0, 0, 0), face)
                    self._fresh(i, face)
                    return
        p_close = self.close_p if close is None else float(close)
        if game_:
            p_close = 0.0
        if avoid is not None and self.spots is not None and self.rng.random() < p_close:
            d = _norm(self.spots - avoid, axis=1)
            cand = np.nonzero((d > self.close_band[0]) & (d < self.close_band[1]))[0]
            for k in self.rng.permutation(cand)[:24]:
                p = self.spots[k]
                if self.w.trace(p + np.array([0, 0, VIEW_H], np.float32),
                                avoid + np.array([0, 0, 8.0], np.float32), mask=self.sight)["fraction"] >= 0.999:
                    face = math.degrees(math.atan2(avoid[1] - p[1], avoid[0] - p[0])) + float(self.rng.uniform(-60, 60))
                    self.w.reset(i, (p[0], p[1], p[2] + 1.0), (0, 0, 0), face)
                    self._fresh(i, face)
                    return
        k = int(self.rng.integers(len(self.spawns)))
        if avoid is not None:                            # prefer a spawn away from the opponent
            d = _norm(self.spawns - avoid, axis=1)
            far = np.nonzero(d > np.median(d))[0]
            if len(far):
                k = int(self.rng.choice(far))
        p = self.spawns[k]
        self.last_spawn[i] = k                               # (2.1, SPAWN_TRUTH) the label "where he came back"
        self.w.reset(i, (p[0], p[1], p[2] + 9.0), (0, 0, 0), float(self.spawn_yaw[k]))
        self._fresh(i, float(self.spawn_yaw[k]))

    def _spawn_at(self, i, k):
        """player i starts at spawn point k"""
        p = self.spawns[k]
        self.last_spawn[i] = k                               # (2.1, SPAWN_TRUTH) the label "where he came back"
        self.w.reset(i, (p[0], p[1], p[2] + 9.0), (0, 0, 0), float(self.spawn_yaw[k]))
        self._fresh(i, float(self.spawn_yaw[k]))

    def _counted(self, i):
        """is player i (or each of an array of players) counted in the jump counters (see count_even)"""
        g_ = self._others_arr().shape[1] + 1
        return (np.asarray(i) % g_ % 2 == 0) | (not self.count_even)

    def _clock_seats(self):
        """(a check: see clock_t in __init__) per seat the seconds since his round or his game began and whether his network
        was trained on whole games; None: the simulator's own clock"""
        if self.clock_t is None:
            return None
        ct = np.asarray(self.clock_t, np.float32)
        assert ct.shape == (self.n,), "clock_t: one number a seat"
        cg = np.zeros(self.n, bool) if self.clock_game is None else np.asarray(self.clock_game, bool)
        assert cg.shape == (self.n,), "clock_game: one flag a seat"
        return ct, cg

    def _others_arr(self):
        """for every player, the other players of his group (one column each)"""
        return self.others

    def _mates(self, i):
        """the other players of player i's group"""
        return [int(x) for x in self.others[i]]

    def _slot(self, j):
        """a player's place in his group"""
        return j % self.G

    def _match_of(self, i):
        return int(i) // (self._others_arr().shape[1] + 1)

    def _seats(self, m):
        g_ = self._others_arr().shape[1] + 1
        return np.arange(g_ * m, g_ * m + g_)

