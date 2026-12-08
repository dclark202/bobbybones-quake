"""(carry stage 4) the game's set-up (its build) and a seat's new life: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class SetUp:
    """The set-up's record: the constructor's arguments and the few values one set-up phase makes for a later one. Made at
    the top of __init__ and dropped at its end (not kept on the game)."""
    __slots__ = (
        "bsp",                   # the map's file (the constructor's argument)
        "close_p",               # share of respawns close to the enemy (the constructor's argument)
        "dmg_reward",            # pay per point of damage (the constructor's argument)
        "drill_weapons",         # the one-weapon drills' weapons (the constructor's argument)
        "group",                 # players per group (the constructor's argument)
        "group_size",            # players per group, as an int
        "loadout",               # weapons at spawn (the constructor's argument)
        "map_name",              # the map's name, lower case
        "n_matches",             # matches (the constructor's argument)
        "nav",                   # the walking map's file, or None (the constructor's argument)
        "open_jumps",            # the jumps of this map that are open in games (JUMP_OPEN)
        "seats",                 # the number of seats (self.n), made by _setup_bodies
        "seats2",                # group * n_matches: the number of seats, made by _setup_senses_and_memory
        "seed",                  # the random seed (the constructor's argument)
        "substeps",              # the engine's milliseconds a frame, by substep (the constructor's argument)
        "teacher",               # the movement network's file, or None (the constructor's argument)
        "trigger_spots",         # the map's teleporters and jump pads: (kind, entrance, exit)
    )

    def __init__(self):
        for k in self.__slots__:
            setattr(self, k, None)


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
        su = SetUp()                                    # (the set-up's record: its arguments and the values its phases hand on)
        su.bsp, su.n_matches, su.seed, su.substeps, su.dmg_reward, su.nav = bsp, n_matches, seed, substeps, dmg_reward, nav
        su.close_p, su.loadout, su.drill_weapons, su.teacher, su.group = close_p, loadout, drill_weapons, teacher, group
        self._setup_seats(su)
        self._setup_seat_settings(su)
        self._setup_engine(su)
        self._setup_rounds_and_scripts(su)
        self._setup_map_tables(su)
        self._setup_items(su)
        self._setup_sight_rays_and_cells(su)
        self._setup_senses_and_memory(su)
        self._setup_targets_and_instructions(su)
        self._setup_routes(su)
        self._setup_holding_places(su)
        self._setup_runs_and_legs(su)
        self._setup_jump_ways(su)
        self._setup_rocket_jumps(su)
        self._setup_ways_and_fingers(su)
        self._setup_movement_network(su)
        self._setup_bodies(su)
        self._setup_counters(su)
        self._setup_hand_and_hops(su)
        self._setup_pay_parts_and_first_spawns(su)

    # ---------------------------------------------------------------- spawning / helpers
    def _acq_need(self):
        """frames an enemy must be in view before he is noticed: the acquire delay less the tracking delay, at least one.
        One number as ever; one a seat with SEAT_DELAYS (react_seat, acquire_seat)"""
        if self.react_seat is None and self.acquire_seat is None:
            return max(1, self.acquire_frames - self.react_frames)
        return np.maximum(1, (self.acquire_frames if self.acquire_seat is None else self.acquire_seat)
                          - (self.react_frames if self.react_seat is None else self.react_seat))

    def _fresh(self, i, yaw):
        """Seat i begins a life, facing yaw: his view, mouse, keys, health, armor and reload reset; what the others knew of his
        shots, pain sound, damage and pickups forgotten; his intention, way and counters of the life begun again; in a share
        of the lives outside games a random stack; the weapons he starts with (_fresh_weapons); what he knows of the enemy
        reset. Draws: the brain's draw (brain_draw), the random stack, the weapons' draws."""
        self.yaw[i], self.pitch[i] = yaw, 0.0
        self.brain_draw(i)
        self.lava_t[i] = 0.0
        self.rsp_wait[i] = 0                                 # (RESPAWN_QL) a new life is in play
        self.mv[i] = 0.0
        self.hb[i] = 0.0
        self.cmd[i] = 0.0
        self.turn_dir[i], self.rev_wait[i] = 0.0, 0.0
        self.hp[i], self.armor[i], self.cool[i] = SPAWN_HP, 0.0, 0.0
        self.fire_cd[i] = 0.0
        self.duck[i] = False
        self.key_last[i], self.key_hold[i], self.key_tok[i] = (1, 1, 0), 99, self.seat("KEY_BURST")[i]
        self.key_req[i] = (1, 1, 0, 0)
        mates = self.others[i]
        noted_him = mates[(self.shot_src[mates] == i) | (self.G == 2)]
        self.shot_t[noted_him] = self.trail_t[noted_him] = 99.0           # what the others knew about this player's shots is void
        noted_him = mates[(self.pain_src[mates] == i) | (self.G == 2)]
        self.pain_t[noted_him] = 99.0
        self.dmg_on[self.grp[i], self.slot[i]] = 0.0
        self.zoom[i], self.fire_last[i], self.mouse_hold[i] = False, False, 99
        self.flinch[i], self.focus[i] = 0.0, FOCUS_SECS
        self.life_t[i], self.first_wp[i] = 0.0, False
        self.big_got[i], self.self_debt[i] = False, 0.0
        if RAIL_CHAIN and getattr(self, "rc_paid", None) is not None and i < len(self.rc_paid):
            self.rc_paid[i] = False                          # a new life: the rail's pickup pay may come again
        if self.intent[i] > 0 and not self.intent_done[i]:
            self.stats["intent_trips"][3] += 1               # a trip ended by his death
        self.intent[i], self.intent_t[i], self.intent_new[i], self.intent_done[i] = 0, 0.0, True, False
        self.cmb_k[i] = 0                                # no order followed: the target as he chooses it
        self.fgt_k[i], self.fgt_pass[i] = 0, False          # no fight option
        self.way[i], self.wt_from[i] = 0, -1                # the shortest way; no route goal taken yet this life
        self.pad[i], self.pad_lift[i], self.ear_t[i] = 0.0, 0, 99.0
        self.walk_last[i] = False
        self.jump_held[i] = False
        self._frames_since_landing[i] = -1
        self.e_got[self._mates(i), self._slot(i)] = 0.0     # what the others knew him to have is gone with him
        self.v02_pk[self._mates(i), self._slot(i)] = 0.0    # ... and his pickups as the others counted them (their belief of him)
        self.dmg_life[i ^ 1] = 0.0                  # what the opponent knows about this player's damage resets
        only_weapon = int(self.mode[i // self.G])
        round_kind = int(self.kind[i // self.G])
        in_game = GAME_ON and bool(self.game[self._match_of(i)])    # a whole game or a late round: the game's own spawn (GAME_P)
        if self.stack_p > 0 and round_kind == NORMAL and self.script[i] == 0 and not in_game and self.rng.random() < self.stack_p:
            self.hp[i] = float(self.rng.uniform(100.0, 200.0))     # a random stack: the worth of armor is learned in fights
            self.armor[i] = float(self.rng.uniform(0.0, 150.0))
        self.intent_paid[i] = 0.0
        self.resp_t[i] = 99.0
        self._fresh_weapons(i, round_kind, only_weapon)
        self.hunt_t[i], self.x_goal[i], self.watch_t[i], self.sc_look[i] = 0.0, -1, 0.0, False
        self.seen_t[i] = 9.0
        self.vis_run[i] = 0
        self.acquired[i] = False
        self.seen2[i], self.vis_run2[i], self.acq2[i] = 9.0, 0, False
        self.ra[i] = False
        self.fire_q[i] = False
        if getattr(self, "wkey_hold", None) is not None and i < len(self.wkey_hold):
            self.wkey_hold[i] = 4

    def _fresh_weapons(self, i, round_kind, only_weapon):
        """The weapons and ammo seat i begins a life with (called by _fresh): none but the gauntlet in a movement round or as
        the strafing target; in a one-weapon drill that weapon and the gauntlet (in a mixed drill the machine gun too, in his
        hand half the time); else the loadout's weapons, or this round's drawn set, one of them drawn to be in his hand, and
        the scripted fighter's ammo tripled; then the holder's head start (once) and the lobber's and the watcher's own weapons.
        round_kind: the round's kind (NORMAL, MOVE, ...); only_weapon: the drill's one weapon, -1 for none.
        Reads: drill_mix, hold_ahead, load_sets, loadout, map_weapons, run_k, sc_persona, script, sg_spawn
        Changes on the game: ammo, armor, has, hold_ahead, weapon. Draws from rng (the mixed drill's hand, the weapon in hand)."""
        self.has[i] = False
        self.ammo[i] = 0.0
        if (round_kind == MOVE and self.run_k[i] < 0) or self.script[i] == 1:   # movement round / strafing target: unarmed
            self.weapon[i] = G
        elif only_weapon >= 0:                                 # one weapon (finite ammo) + gauntlet
            self.has[i, only_weapon] = True
            self.has[i, G] = True
            self.ammo[i, only_weapon] = DRILL_AMMO[only_weapon]
            self.weapon[i] = only_weapon
            if self.drill_mix[self._match_of(i)]:
                self.has[i, MG] = True                      # a mixed drill: the machine gun too, and half the time it is the
                self.ammo[i, MG] = LOADOUTS["all"][1][MG]   # one in his hand, so that taking the other is his to decide
                if self.rng.random() < 0.5:
                    self.weapon[i] = MG
        else:
            owned, start_ammo = LOADOUTS[self.loadout]
            if self.loadout == "all":
                owned = tuple(gun for gun in owned if gun in self.map_weapons and (self.sg_spawn or gun != SG))
                start_ammo = {gun: rounds for gun, rounds in start_ammo.items() if gun in owned or gun == MG}
            if self.load_sets[i] is not None and self.script[i] != 2:   # this round's drawn weapon set
                owned = self.load_sets[i]
                start_ammo = {gun: LOADOUTS["all"][1][gun] for gun in owned}
                start_ammo[MG] = LOADOUTS["all"][1][MG]
            self.has[i, ALWAYS] = True
            for gun in owned:
                self.has[i, gun] = True
            for gun, rounds in start_ammo.items():
                self.ammo[i, gun] = rounds
            # spawn holding a random owned weapon, so normal fights are experienced with every weapon
            # (always starting on rockets, he switched to the shotgun once and never tried the others)
            self.weapon[i] = int(self.rng.choice(owned)) if owned else MG
            if self.script[i] == 2:                     # the scripted fighter does not run dry
                self.ammo[i] = np.minimum(AMMO_MAX, self.ammo[i] * 3)
        if self.script[i] == 3 and self.sc_persona[i] == HOLDER and self.hold_ahead[i]:   # ahead from the first second, once
            self.hold_ahead[i] = False
            self.armor[i] = 100.0
            for weapon in (RL, LG, RG):
                self.has[i, weapon] = True
                self.ammo[i, weapon] = max(self.ammo[i, weapon], AMMO_MAX[weapon] * 0.4)
        if self.script[i] == 3 and self.sc_persona[i] in (LOBBER, WATCHER):   # their tools, every life
            for weapon in ((GL, PG) if self.sc_persona[i] == LOBBER else (RG,)):
                self.has[i, weapon] = True
                self.ammo[i, weapon] = AMMO_MAX[weapon]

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

    def _setup_seats(self, su):
        """The seats: matches, players and groups (each player's group, the others in it, the enemy he attends to), and what each
        knows of the others (in view, noticed, last known place, seconds since seen), the damage dealt to each, whose shot and pain
        sound he last noted.
        Reads from the set-up's record: group, n_matches
        Hands on: group_size
        Sets on the game: G, M, acq2, acq_extra2, dmg_on, fidx, foe, grp, known2, n, others, pain_src, seen2, shot_src, slot, vis2,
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
        self.acq_extra2 = np.zeros((self.n, su.group_size - 1), np.int64)   # frames more before he is noticed, by surprise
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
        self.pvs = None                                      # the map's visibility data (for hearing)
        import pvs
        self.pvs = pvs.Vis(su.bsp)
        self.rsp_wait = np.zeros(self.n, np.int64)          # (RESPAWN_QL) frames until he is back; 0: in play
        self.rsp_born = np.zeros(self.n, bool)              # (RESPAWN_QL) back at a spawn point on this frame

    def _setup_rounds_and_scripts(self, su):
        """The random streams; the constructor's settings; the reaction and noticing delays; the round kinds, their shares and
        the spawn weapons; the scripted players' state; the movement teacher's labels.
        Reads from the set-up's record: close_p, dmg_reward, drill_weapons, group, loadout, n_matches, seed, substeps
        Sets on the game: _level, acq_extra, acquire_frames, acquire_seat, acquired, aim_weapons, bot_p, brain_seed, close_p,
            contact_seat, ct_free, ct_in, ct_rng, dmg_reward, drill_mix, drill_mix_p, drill_p, drill_weapons, fire_prev, hold_ahead,
            hold_seat, human_aim, hunt_t, intent_gone, item_reward, item_run_p, kind, kind_p, load_sets, loadout, loadout_p, mix_first,
            mode, move_len, persona_force, persona_p, react_frames, react_seat, rng, route_x, run_k, run_stuck, runner_p, sc_dir,
            sc_fwd, sc_jump, sc_look, sc_persona, sc_stuck, sc_t, sc_wpn, script, sg_spawn, spawn_yaw, spawns, stag_first, stag_rng,
            substeps, teach, teacher, vis_run, watch_t, wown_seat, x_goal, x_watch, xpts"""
        self.rng = np.random.default_rng(su.seed)
        self.brain_seed = abs(int(su.seed))                     # the brain's draws have their own stream, made from it
        self.stag_rng = np.random.default_rng([abs(int(su.seed)), 0x57A6])     # (STAGGER_START) its own stream: the game's untouched
        self.stag_first = np.ones(self.M, bool)             # (STAGGER_START) the match's first whole game is still to come
        self.mix_first = np.ones(self.M, bool)              # (MIX_FIRST) the match's first round is still to be drawn
        self.substeps = tuple(su.substeps)
        self.dmg_reward = su.dmg_reward
        self.loadout = su.loadout
        self.react_frames = REACT_FRAMES
        self.acquire_frames = ACQUIRE_FRAMES
        self.react_seat = self.acquire_seat = None             # the delays one a seat, in a check of two networks; None: the one number
        self.hold_seat = None                                  # INTENT_HOLD one a seat (seconds), in a check of two networks; None: the one number
        self.contact_seat = None                               # CONTACT_FREE one a seat, in a check of two networks; None: the one number
        self.wown_seat = None                                  # the weapon-ownership rule one a seat, in a check of two networks; None: the one setting
        self.ct_in = self.ct_free = None                       # (CONTACT_FREE) in contact; this contact is free
        self.ct_rng = np.random.default_rng(int(su.seed) + 771235)     # (its draw: a stream of its own)
        self.vis_run = np.zeros(su.group * su.n_matches, np.int64)       # frames the opponent has been in view without a break
        self.acquired = np.zeros(su.group * su.n_matches, bool)          # in view long enough to have been noticed
        self.acq_extra = np.zeros(su.group * su.n_matches, np.int64)     # frames more this time, by surprise (surprise_frames)
        self.fire_prev = np.zeros(su.group * su.n_matches, bool)
        self.human_aim = True                           # flick cap, hand noise and reload jitter for policy players
        # spawn weapons in normal rounds: share of rounds with 1-2 random weapons each / the real duel spawn
        # (machine gun + gauntlet) / every weapon. Sets are drawn per player at the start of each round.
        self.loadout_p = (0.4, 0.2, 0.2, 0.2)           # ..., and both players with the same single weapon
        self.load_sets = [None] * (su.group * su.n_matches)
        self.item_reward = 0.0                          # optional shaping: reward per 100 points of health/armor picked up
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
        self.round_t = self.rng.uniform(0, 15.0, su.n_matches).astype(np.float32)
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
        self.pt_bal = None                                   # (ITEM_DECAY) per player, health and armor: points paid above 100 not yet decayed
        # teleporter entrances with their exits, and jump pads with where they throw (from the map's trigger brushes):
        # (kind: 1 a teleporter, 0 a pad; its place; where it takes him)
        su.trigger_spots = self.w.trigger_spots() if hasattr(self.w, "trigger_spots") else []
        self.tele_in = np.array([at for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
        self.tele_out = np.array([dest for spot_kind, at, dest in su.trigger_spots if spot_kind == 1], np.float32).reshape(-1, 3)
        self.pads = np.array([at for spot_kind, at, dest in su.trigger_spots if spot_kind == 0], np.float32).reshape(-1, 3)
        self.pad_dest = np.array([dest for spot_kind, at, dest in su.trigger_spots if spot_kind == 0], np.float32).reshape(-1, 3)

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
            key_limits, key_req, key_tick, key_tok, mouse_hold, no_walk, pain_b, pain_t, pro_air, rj_lab, rj_live, rjc_ammo0, rjc_go,
            rjc_hp0, rjc_lab, rjc_live, rjc_up, round_fac, shot_scarce, shot_seen, shot_t, shot_w, shot_way, soak, t_ways, trail_p,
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
        self.t_ways = {}                                    # ... the movement network's own second and third fields (made when first needed)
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
        self.vel_frames = VEL_REACT_FRAMES              # delay on the enemy's velocity (see observe); set twice, the second stands
        self.vel_frames = max(0, int(round(VEL_DELAY_MS / 1000.0 / DT)))
        self.dmg_taken_w = DMG_TAKEN_W                  # weight of damage taken against damage dealt
        self.key_limits = True                          # finger limits on the movement keys (KEY_RATE)
        self.fov_sight = True                           # geometry only inside the field of view
        self.key_last = np.tile(np.array([1, 1, 0], np.int64), (su.seats2, 1))    # the key states in effect
        self.key_hold = np.full((su.seats2, 5), 99, np.int64)                    # frames since each finger last acted
        self.key_tok = self.seat("KEY_BURST").astype(np.float32)               # budget of key changes (each seat's KEY_BURST)
        self.key_req = np.tile(np.array([1, 1, 0, 0], np.int64), (su.seats2, 1)) # the left hand's standing decision: keys, weapon
        self.key_tick = 0
        self.key_dec = np.ones(su.seats2, bool)                   # this frame the left hand's outputs were read (see limit_keys)
        self.round_fac = self.rng.uniform(0.67, 1.33, su.n_matches).astype(np.float32)  # this round's length, as a share of the nominal one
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
        self.seat_wc = None                             # (tools/duel_eval.py's readouts) [seat, weapon, shots / hits]: None in training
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

    def _setup_counters(self, su):
        """The statistics' counters (stats).
        Sets on the game: pa_closed, stats"""
        self.stats = dict(frags=0, suicides=0, dmg=0.0, self_dmg=0.0, jerk=0.0,
                          pick_hp=0, pick_ar=0, pick_mega=0, pick_ra=0, pick_wp=0, pick_am=0,
                          zoom_frames=0.0, key_asked=0, key_changes=0, key_blocked=0,   # movement-key changes made / refused by the finger limits
                          switches=0, fire_frames=0, blind_frames=0, play_frames=0, aim_err=0.0, aim_frames=0,
                          on_target=0, move_frames=0, move_arrive=0, move_speed=0.0, move_fast=0,
                          stack_frames=0, stack_over=0.0, stack_big=0.0, stack_bare=0, stack_low=0, stack_cost=0.0, stack_teach_frames=0, fire_vis=0, vis_frames_h=0, shot_cost=0.0, shot_n=0, shot_fac=0.0, soak=0.0, pick_wpnew=0, contest_rounds=0, contest_taken=0,
                          know=0.0, know_frames=0, pace_pay=0.0, pace_frames=0, trip_frames=0, trip_speed=0.0,
                          drops=0, pick_drop=0, pick_drop_new=0, drop_teach_frames=0,
                          close_v=np.zeros(3), close_n=np.zeros(3),     # his speed toward an enemy in view, by health plus armor: under 60, to 125, over
                          high=np.zeros(3), high_dmg=np.zeros(3),       # frames with his enemy in view, and damage dealt, standing lower by 48 units or more, level, higher
                          sc_frags_w=np.zeros(NW),                      # frags made by scripted players, by weapon
                          jump_tries=np.zeros(64), jump_over=np.zeros(64), jump_short=np.zeros(64),   # (JUMPS) per jump of this map
                          nav_frames=0, nav_speed=0.0, nav_land=0, nav_rehop=0,   # travel unseen in duels: frames, speed (sum), landings, re-hops
                          jump_far=np.zeros(len(JUMP_FAR_COLS)),        # (JUMP_FAR_P) tries and over by start (JUMP_FAR_COLS; counted seats)
                          jump_frames=0, start_gun=0,          # frames in jump runs; lives begun with a weapon in hand (START_GUN_P: nothing counts it)
                          rj_tries=np.zeros(64), rj_over=np.zeros(64), rj_frames=0, rj_shots=0,   # (RJ_RUN_P) per rocket jump of this map; frames, rockets fired
                          start_gun_w=np.zeros(len(WEAPONS)),  # ... by weapon
                          lob=np.zeros(3),                              # the scripted lobber: frames firing at a place: plasma, grenades; at an exit
                          legs=np.zeros(8),               # frames his legs carried him, of them with an enemy in view, frames the switch was on
                                                          # without a way, his frames alive; the first and the last of these in games; the sum of
                                                          # his speed on legs frames, on his own
                          legs_reads=np.zeros(2),         # ... the switch read, and read as "legs"
                          legs_keep=np.zeros((2, 7)),     # (LEGS_KEEP) rows: the stretches his legs carried him, the withheld
                                                          # ones. Columns: stretches begun (his switch turned on); frames with a label, of
                                                          # them at 400 units a second or more, the sum of his speed on them; runs of such
                                                          # frames begun, runs that reached two seconds, the sum of the speed gained in them
                          en_frames=np.zeros(3),          # frames his intention is the enemy, of them on his legs, with the enemy in view
                          way_reads=np.zeros(3),          # his ways (the counted seats, see count_even): readings of his way, by the way read;
                          way_done=np.zeros(3),           # ... his trips reached (an item taken, a place stood at), by the way he was on;
                          way_frames=np.zeros(4),         # ... his frames alive in games with a target and a way to it, by way; of the frames on
                                                          # the second or third, those where it differs from the shortest from where he stands;
                          way_changes=0, way_trips_n=0,   # ... changes of the way alone; trips between two places kept (measured)
                          way_pay=np.zeros(2),            # ... what the ways of his trips paid him, and what trips given up gave back
                          hold_frames=np.zeros(6),        # frames his intention is a holding place, of them on his legs, standing at it,
                                                          # with the enemy in view; times he reached one; the sum of his speed on the way (not yet at it)
                          auto_switch=0,                  # weapon changes the game made for him on an empty weapon
                          walk_jump=0,                    # frames of policy seats with walk and jump both asked
                          solo=np.zeros(2),               # (SOLO_SELF) frames he drove himself in runs (counted seats, alive), his speed there (sum)
                          hop_quiet=0,                    # take-offs whose hop pay was silenced
                          aw_bel=np.zeros(2), aw_tru=np.zeros(2),   # (AWARE_LOG) frames, of them within 30 degrees (belief; truth)
                          aw_speed=np.zeros(6), aw_off=np.zeros(3),  # ... frames and speed sums, take-offs: in view, unseen near, far
                          aw_snd=np.zeros(22),            # ... turns after a sound by 0.1 s to 2 s, never, already facing
                          aw_emg=np.zeros(4),             # ... emergence point: frames, within 30 degrees (3D), no way, at the belief itself
                          keys_add=np.zeros(1 + len(KA_COLS)),   # frames his legs carried him (counted seats), of them his own output
                          #                                 in place of the legs' for each of KA_COLS
                          legs_c2=np.zeros(3),            # frames his legs were asked with a look point, of them his view within
                                                          # 30 degrees of it; frames they were told to stand at the goal
                          high_pay=0.0,                                 # (HIGH_PAY) what the height of his hits added to his pay
                          rail=np.zeros(len(RAIL_COLS)),                # (RAIL_FAR_PAY) the rail by range, the counted seats in games: RAIL_COLS
                          rule_contest=np.zeros(2),                     # (RULE_CONTEST) frames the rule's lesson was silenced; frames it named an item
                          rule_hunt=np.zeros(2),                        # (RULE_HUNT) the same
                          rule_blind=np.zeros(2),                       # the same, for a fresh belief of the enemy's place
                          pick_by=np.zeros(16),                         # by item (PICK_BY): pickups, then points gained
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
        for weapon_name in WEAPONS:
            self.stats[weapon_name + "_shots"] = 0               # shots, ticks or pellets fired
            self.stats[weapon_name + "_shots_vis"] = 0           # ... while the opponent was in view
            self.stats[weapon_name + "_hits"] = 0
            self.stats[weapon_name + "_frags"] = 0
        self.stats["hurt_dmg"], self.stats["void_deaths"] = 0.0, 0
        self.stats["preaim"] = np.zeros((4, NW))         # (PREAIM_PAY) fresh sightings by the weapon in hand: n, error summed, within 15 deg, q summed
        self.stats["preaim_x"] = np.zeros(len(PREAIM_X_COLS))
        self.pa_closed = None                            # (PREAIM_PAY) the books, made at the first frame (_preaim)
        if STAGGER_START:
            self.stats["stagger"] = np.zeros(2)          # (STAGGER_START) games begun at a drawn point of the clock, their start seconds
        self.stats["rsp_waits"], self.stats["rsp_wait_frames"] = 0, 0

    def _setup_pay_parts_and_first_spawns(self, su):
        """The game's part of the pay, more counters, the parts' own set-up (the game, the brain's tables, the enemy's stack,
        the moments, the pro starts, the openings), and every player's first spawn.
        Reads from the set-up's record: bsp, group_size, seats, seed
        Sets on the game: big_ids, intent_fast, r_long, state, stats, visible"""
        # The game's pay: the part of the last frame's reward that pays for items and stack, per player. In it: a
        # pickup's pay (item_reward: health, armor, a new weapon, a dropped one; the items room's), what an enemy's mega
        # or red costs (item_loss), the way to his chosen item (intent_seek, what a trip given up gives back, the price of
        # changing the intention; item_seek), item runs and jump runs (RUN_SCALE against the clock, RUN_ARRIVE, what a
        # failed try gives back) and the older movement rounds' run to a big item, the stack (STACK_PAY, STACK_WPN,
        # STACK_BARE, STACK_LOW) and knowing where the enemy is (KNOW_PAY). Not in it: damage, frags and deaths, shots,
        # blind fire, the hand's costs, styles, speed and pace pay, hop pay, the test map's courses. The reward is the same.
        self.r_long = np.zeros(su.seats, np.float32)
        self.intent_fast = np.zeros(su.seats, np.float32)          # the part of intent_paid that was pay for speed (not the game's pay)
        # mega / red armor: seconds they lay there before being taken (sum), times taken; first weapon of a life:
        # seconds after the spawn (sum), count
        self.stats["big_wait"], self.stats["big_taken"], self.stats["first_wp"] = np.zeros(2), np.zeros(2), np.zeros(2)
        self.stats["direct"] = 0                        # rockets hitting the body
        # intentions: frames per intention; trips chosen, reached, abandoned, ended by death; seconds to reach (sum)
        self.stats["intent_frames"], self.stats["intent_trips"], self.stats["intent_reach"] = np.zeros(len(INTENTS)), np.zeros(4), 0.0
        self.stats["big_up"], self.stats["big_frames"] = np.zeros(2), 0      # mega / red: frames lying there, frames
        self.big_ids = [next((item for item, spec in enumerate(self.item_def) if spec[4] == label), -1) for label in ("MH", "RA")]
        self._game_init()
        self._v02_init(su.bsp)
        self._es_init()
        self.stats["run_item"] = np.zeros(1 + len(INTENTS))  # (RUN_TARGET_W) item runs begun, targets drawn by the table by intention
        if MOMENTS:                                          # (PRO_START_P) the moments' own random stream
            self._moment_init(su.seed)
        if PRO_START_P > 0:                                 # (PRO_START_P) the moments of the pros' duels on this map
            self._pro_start_init(su.bsp)
        if OPENINGS:                                         # (OPENINGS) the pros' openings by spawn point
            self._open_init(su.bsp)
        for seat in range(su.seats):
            self._spawn(seat, avoid=None if seat % su.group_size == 0 else self.w.state()[seat - 1, :3])
        self.state = self.w.state()
        self.visible = np.zeros(su.seats, bool)
