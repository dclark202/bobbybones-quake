"""(carry stage 4) the game's set-up (its build) and a seat's new life: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_setup_arena import GameSetupArenaPart  # noqa: E402
from item_rows import ItemRows  # noqa: E402  (3.1: the map's items as rows, W-102)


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



class GameSetupPart(GameSetupArenaPart):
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
        self.stats.setdefault("pad_bel", np.zeros((3, 4), np.float64))   # (3.0g H3) his belief of the big three's pads against the truth
        #                                                     (game_senses_hunt._pad_bel_count)
        self._setup_hand_and_hops(su)
        self._setup_pay_parts_and_first_spawns(su)
        self.item_rows = ItemRows(self)                 # (3.1, W-102: the map's items as rows and each seat's belief of them)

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
        self.brain_next_forget(i)                            # (ex_3.0_2) the brain's next-appearance answer is not known in a new life
        self.splash_forget(i)                                # (ex_3.0_3) no splash spot of the life before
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
        r_ = self.dice_view("life stack", seat=i)
        if self.stack_p > 0 and round_kind == NORMAL and self.script[i] == 0 and not in_game and r_.random() < self.stack_p:
            self.hp[i] = float(r_.uniform(100.0, 200.0))     # a random stack: the worth of armor is learned in fights
            self.armor[i] = float(r_.uniform(0.0, 150.0))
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
        Changes on the game: ammo, armor, has, hold_ahead, weapon. Draws from the match's dice (the mixed drill's hand, the weapon in hand)."""
        r_ = self.dice_view("life weapons", seat=i)
        banned = self.lg_banned(i)                           # (3.0d-rr, NO_LG) the lightning gun never his: not given, never in his hand
        self.has[i] = False
        self.ammo[i] = 0.0
        if (round_kind == MOVE and self.run_k[i] < 0) or self.script[i] == 1:   # movement round / strafing target: unarmed
            self.weapon[i] = G
        elif only_weapon >= 0:                                 # one weapon (finite ammo) + gauntlet
            self.has[i, G] = True
            self.weapon[i] = G
            if not (banned and only_weapon == LG):
                self.has[i, only_weapon] = True
                self.ammo[i, only_weapon] = DRILL_AMMO[only_weapon]
                self.weapon[i] = only_weapon
            if self.drill_mix[self._match_of(i)]:
                self.has[i, MG] = True                      # a mixed drill: the machine gun too, and half the time it is the
                self.ammo[i, MG] = LOADOUTS["all"][1][MG]   # one in his hand, so that taking the other is his to decide
                if r_.random() < 0.5:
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
            if banned:
                owned = tuple(gun for gun in owned if gun != LG)
                start_ammo = {gun: rounds for gun, rounds in start_ammo.items() if gun != LG}
            self.has[i, ALWAYS] = True
            for gun in owned:
                self.has[i, gun] = True
            for gun, rounds in start_ammo.items():
                self.ammo[i, gun] = rounds
            # spawn holding a random owned weapon, so normal fights are experienced with every weapon
            # (always starting on rockets, he switched to the shotgun once and never tried the others)
            self.weapon[i] = int(r_.choice(owned)) if owned else MG
            if self.script[i] == 2:                     # the scripted fighter does not run dry
                self.ammo[i] = np.minimum(AMMO_MAX, self.ammo[i] * 3)
        if self.script[i] == 3 and self.sc_persona[i] == HOLDER and self.hold_ahead[i]:   # ahead from the first second, once
            self.hold_ahead[i] = False
            self.armor[i] = 100.0
            for weapon in ((RL, RG) if banned else (RL, LG, RG)):
                self.has[i, weapon] = True
                self.ammo[i, weapon] = max(self.ammo[i, weapon], AMMO_MAX[weapon] * 0.4)
        if self.script[i] == 3 and self.sc_persona[i] in (LOBBER, WATCHER):   # their tools, every life
            for weapon in ((GL, PG) if self.sc_persona[i] == LOBBER else (RG,)):
                self.has[i, weapon] = True
                self.ammo[i, weapon] = AMMO_MAX[weapon]

    def _spawn(self, i, avoid, close=None):
        r_ = self.dice_view("spawn", seat=i)
        game_ = GAME_ON and bool(self.game[self._match_of(i)])    # (a whole game or a late round: a spawn point, away from the enemy)
        if self.near_item_p > 0 and self.route is not None and self.script[i] == 0 and self.run_k[i] < 0 and not game_ and r_.random() < self.near_item_p:
            gis = [g_ for g_, lab_ in enumerate(self.route_goal) if lab_ in ("MH", "RA")]
            if gis:                                          # near the mega or the red: he tastes the stack (v9)
                g_ = int(r_.choice(gis))
                near = np.nonzero(self.route.T[g_] < 2.0)[0]
                if len(near):
                    p = self.route.nodes[int(r_.choice(near))]
                    face = float(r_.uniform(-180, 180))
                    self.w.reset(i, (p[0], p[1], p[2] + 9.0), (0, 0, 0), face)
                    self._fresh(i, face)
                    return
        p_close = self.close_p if close is None else float(close)
        if game_:
            p_close = 0.0
        if avoid is not None and self.spots is not None and r_.random() < p_close:
            d = _norm(self.spots - avoid, axis=1)
            cand = np.nonzero((d > self.close_band[0]) & (d < self.close_band[1]))[0]
            for k in r_.permutation(cand)[:24]:
                p = self.spots[k]
                if self.w.trace(p + np.array([0, 0, VIEW_H], np.float32),
                                avoid + np.array([0, 0, 8.0], np.float32), mask=self.sight)["fraction"] >= 0.999:
                    face = math.degrees(math.atan2(avoid[1] - p[1], avoid[0] - p[0])) + float(r_.uniform(-60, 60))
                    self.w.reset(i, (p[0], p[1], p[2] + 1.0), (0, 0, 0), face)
                    self._fresh(i, face)
                    return
        k = int(r_.integers(len(self.spawns)))
        if avoid is not None:                            # prefer a spawn away from the opponent
            d = _norm(self.spawns - avoid, axis=1)
            far = np.nonzero(d > np.median(d))[0]
            if len(far):
                k = int(r_.choice(far))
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

    def _setup_counters(self, su):
        """The statistics' counters (stats).
        Sets on the game: pa_closed, stats"""
        self.stats = dict(frags=0, suicides=0, dmg=0.0, self_dmg=0.0, jerk=0.0,
                          pick_hp=0, pick_ar=0, pick_mega=0, pick_ra=0, pick_wp=0, pick_am=0,
                          zoom_frames=0.0, key_asked=0, key_changes=0, key_blocked=0,   # movement-key changes made / refused by the finger limits
                          switches=0, fire_frames=0, blind_frames=0, play_frames=0, aim_err=0.0, aim_frames=0,
                          on_target=0, move_frames=0, move_arrive=0, move_speed=0.0, move_fast=0,
                          stack_frames=0, stack_over=0.0, stack_big=0.0, stack_bare=0, stack_cost=0.0, stack_teach_frames=0, fire_vis=0, vis_frames_h=0, shot_cost=0.0, shot_n=0, shot_fac=0.0, soak=0.0, pick_wpnew=0, contest_rounds=0, contest_taken=0,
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
        # pickup's pay (health and armor by the point, the big three by order: BIG_PICK_SEQ), what a
        # trip given up gives back, the price of changing the intention; item_seek, item runs and jump runs (RUN_SCALE against the
        # clock, RUN_ARRIVE, what a failed try gives back) and the older movement rounds' run to a big item, the stack's cost
        # (STACK_BARE) and knowing where the enemy is (KNOW_PAY). (3.0g H3, rule 7: ITEM_REWARD, ITEM_LOSS and INTENT_SEEK, at
        # zero or multiplying zero, deleted with the pickup's points pay, the item loss and the way pay.) Not in it: damage, frags and deaths, shots,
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
