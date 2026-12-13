"""(carry stage 4) the scripted players: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameScriptedPart:
    """the scripted players"""

    def _new_goal(self, i):
        """movement round: pick a big item 1.5-12 s away (by the nav graph) as player i's goal"""
        r_ = self.dice_view("movement goal", seat=i)
        f = self.field
        pos = self.w.state()[i, :3]
        node, _ = f.locate(pos[None])
        T = f.T[:, node[0]]
        ok = np.nonzero((T > 3.0) & (T < 20.0))[0]            # long trips: speed has to be built and kept
        if not len(ok):
            ok = np.nonzero((T > 1.0) & (T < 1e8))[0]
        if not len(ok):
            self.goal[i] = -1
            return
        g = int(r_.choice(ok))
        self.goal[i] = g
        self.phi[i] = f.potential(np.array([g]), pos[None])[0][0]

    @staticmethod
    def _enter(R, g, node, nx, near, tp, ground, pos=None, vz=None, swim=None):
        """the walker's target when the link from his point, or the one after the next point he has all but reached, goes
        through a jump pad or a teleporter: its plate or entrance (see RouteField.via). Only on the ground: thrown by the
        pad he steers for where it takes him, not back to the plate."""
        v0 = R.via[g, node]
        v1 = R.via[g, np.maximum(nx, 0)]
        if pos is not None:                                  # WALK_FIX: in a hop of his own beside the entrance it stays the target;
            with np.errstate(invalid="ignore"):              # only thrown by a pad (fast upward, or well above its plate) is he "in flight"
                beside = (vz < 290.0) & ((pos[:, 2] - np.where(np.isnan(v0[:, 2]), v1[:, 2], v0[:, 2])) < 64.0)
            ground = ground | beside
        if swim is not None:                                 # ... and swimming he is not in flight either (a teleporter under water)
            ground = ground | swim
        tp = np.where((ground & near & (nx >= 0) & ~np.isnan(v1[:, 0]))[:, None], v1, tp)
        return np.where((ground & ~np.isnan(v0[:, 0]))[:, None], v0, tp)

    # ---------------------------------------------------------------- scripted players
    def _script_actions(self, idx):
        """actions for scripted players. 1 = strafing target (moves unpredictably, never shoots).
        2 = fighter: turns onto the opponent when in view (limited turn speed, a little noise), fires when on
        target, picks rockets close / lightning mid / rail far, strafes, and wanders toward open space otherwise (its persona
        changes these). 3 = the item runner: aims, fires and picks weapons as the fighter; his keys from _runner_keys, the
        lobber's shots from _lob. Returns the actions [seats idx, ACTION_DIMS]."""
        n_scripted = len(idx)
        state = self.state
        self.sc_t[idx] -= DT
        changing = idx[self.sc_t[idx] <= 0]
        if len(changing):
            # seconds to the next change of keys and drawn weapon (the dodger changes direction fast)
            u_t = self.dice_u("scripted change time", changing)
            self.sc_t[changing] = np.where(self.sc_persona[changing] == 4, 0.15 + 0.35 * u_t, 0.3 + 0.9 * u_t)
            self.sc_wpn[changing] = self.dice_choice("scripted weapon", changing, [RL, RG, LG, SG, PG, MG])
            stand_ins = changing[self.sc_persona[changing] == NIGHTMARE]
            if len(stand_ins):
                self.sc_wpn[stand_ins] = self.dice_choice("scripted stand-in weapon", stand_ins, NM_WEAPONS, p=NM_WEIGHTS / NM_WEIGHTS.sum())
            self.sc_dir[changing] = self.dice_choice("scripted side key", changing, [-1, -1, 1, 1, 0])
            self.sc_fwd[changing] = self.dice_choice("scripted forward key", changing, [-1, 0, 0, 1])
            self.sc_jump[changing] = (self.dice_u("scripted jump", changing) < 0.2) & (self.sc_persona[changing] != NIGHTMARE)
        if self.sc_style:                                   # test rooms: a fixed, repeatable target pattern
            phase_frames = (self.round_t[idx // self.G] / DT).astype(np.int64)
            if self.sc_style == 1:                           # still
                self.sc_dir[idx], self.sc_fwd[idx], self.sc_jump[idx] = 0, 0, False
            else:                                            # strafe left/right, switching every 0.8 s
                side = np.where((phase_frames // 32) % 2 == 0, 1, -1)
                if self.sc_style == 2:                       # slow: moves one frame in three (~1/3 run speed)
                    side = np.where(phase_frames % 3 == 0, side, 0)
                self.sc_dir[idx], self.sc_fwd[idx] = side, 0
                self.sc_jump[idx] = self.sc_style == 4
        fighter = self.script[idx] == 2
        enemy = self.foe[idx]
        runner = self.script[idx] == 3                      # the item runner aims, fires and picks weapons as the fighter does
        fighter = fighter | runner
        eye = state[idx, :3] + np.array([0, 0, VIEW_H], np.float32)
        sees_enemy = self.visible[idx] & fighter
        aim_point = np.where(sees_enemy[:, None], state[enemy, :3], self.known[idx]) + np.array([0, 0, 4.0], np.float32)
        to_aim = aim_point - eye
        dist = _norm(to_aim, axis=1) + 1e-6
        yaw_err_deg = (np.degrees(np.arctan2(to_aim[:, 1], to_aim[:, 0])) - self.yaw[idx] + 180.0) % 360.0 - 180.0
        pitch_err_deg = -np.degrees(np.arctan2(to_aim[:, 2], np.hypot(to_aim[:, 0], to_aim[:, 1]) + 1e-6)) - self.pitch[idx]
        # wander: turn toward the most open direction in the front half
        wall_angles_deg = np.degrees(np.linspace(0, 2 * np.pi, N_WALL, endpoint=False))
        wall_angles_deg = (wall_angles_deg + 180.0) % 360.0 - 180.0
        openness = self.walls[idx] + 0.3 * np.cos(np.radians(wall_angles_deg))[None, :] + 0.1 * self.dice_u("scripted wander", idx, N_WALL)
        openness[:, np.abs(wall_angles_deg) > 100] = -1.0
        wander_deg = wall_angles_deg[openness.argmax(1)]
        persona = self.sc_persona[idx]
        rushing = fighter & (persona == 2) & (dist < 400)    # the rusher aims rockets at the feet
        pitch_err_deg = np.where(
            rushing,
            -np.degrees(np.arctan2(to_aim[:, 2] - 24.0, np.hypot(to_aim[:, 0], to_aim[:, 1]) + 1e-6)) - self.pitch[idx],
            pitch_err_deg,
        )
        chasing = fighter & ((self.seen_t[idx] < 2.0) | self.sc_look[idx])
        turn_deg = np.where(sees_enemy | chasing, _clip(yaw_err_deg * P_GAIN[persona], -10, 10), _clip(wander_deg * 0.15, -6, 6))
        turn_deg = np.where(fighter, turn_deg + self.dice_n("scripted turn noise", idx) * P_NOISE[persona], _clip(wander_deg * 0.1, -3, 3))
        if self.sc_style:
            turn_deg = np.where(fighter, turn_deg, 0.0)             # test-room targets keep their facing (straight strafes)
        pitch_turn_deg = np.where(sees_enemy | self.sc_look[idx], _clip(pitch_err_deg * 0.4, -6, 6), -self.pitch[idx] * 0.2)
        actions = np.zeros((n_scripted, len(ACTION_DIMS)), np.int64)
        fight_fwd = np.where(sees_enemy, np.where(dist > P_FAR[persona], 1, np.where(dist < P_NEAR[persona], -1, self.sc_fwd[idx])), 1)
        hurt = (persona == 4) & (self.hp[idx] + self.armor[idx] < 80)
        fight_fwd = np.where(hurt & sees_enemy, -1, fight_fwd)       # the dodger backs off when hurt
        fight_fwd = np.where(persona == 5, 0, fight_fwd)             # the stander does not move
        fight_side = np.where((persona == 5) | (persona == 6), 0, self.sc_dir[idx])
        fight_jump = np.where(persona == 6, True, np.where(persona == 5, False, self.sc_jump[idx]))
        actions[:, 0] = np.where(fighter, fight_fwd, self.sc_fwd[idx]) + 1
        actions[:, 1] = np.where(fighter, fight_side, self.sc_dir[idx]) + 1
        actions[:, 2] = np.where(fighter, fight_jump, self.sc_jump[idx])
        actions[:, 3] = np.abs(TURN[None, :] - turn_deg[:, None]).argmin(1)
        actions[:, 4] = np.abs(PITCH[None, :] - pitch_turn_deg[:, None]).argmin(1)
        ammo = self.ammo[idx]
        wanted = np.where(
            (dist < 350) & (ammo[:, RL] > 0),
            RL,
            np.where((dist < 800) & (ammo[:, LG] > 0), LG, np.where(ammo[:, RG] > 0, RG, np.where(ammo[:, MG] > 0, MG, G))),
        )
        fixed_weapon = P_WEAPON[persona]
        fixed_idx = np.maximum(fixed_weapon, 0)
        wanted = np.where((fixed_weapon >= 0) & (ammo[np.arange(n_scripted), fixed_idx] > 0), fixed_idx, wanted)
        wanted = np.where(fixed_weapon == -2, self.sc_wpn[idx], wanted)
        stand_in_weapon = self.sc_wpn[idx]                   # the stand-in: its drawn weapon if he has it, the rail far off
        stand_in_weapon = np.where((dist > 700) & self.has[idx, RG] & (ammo[:, RG] > 0), RG, stand_in_weapon)
        wanted = np.where(
            (fixed_weapon == -3)
            & self.has[np.arange(n_scripted) * 0 + idx, stand_in_weapon]
            & (ammo[np.arange(n_scripted), stand_in_weapon] > 0),
            stand_in_weapon,
            wanted,
        )
        # the lobber fights with the plasma gun from 150 to 1,000 units (LOB_PG_NEAR, LOB_PG_FAR): he has to meet it
        wanted = np.where(
            (self.script[idx] == 3) & (persona == LOBBER) & (dist > LOB_PG_NEAR) & (dist < LOB_PG_FAR) & (ammo[:, PG] > 0),
            PG,
            wanted,
        )
        held = self.weapon[idx]
        actions[:, 6] = np.where(fighter & (wanted != held) & self.has[idx, wanted], wanted + 1, 0)
        aim_tol_deg = np.where((held == RL) | (held == SG), 6.0, 2.5)
        # fire when on target; the spammer always fires
        actions[:, 5] = (sees_enemy & (np.abs(yaw_err_deg) < aim_tol_deg) & (np.abs(pitch_err_deg) < 4.0)) | (fighter & (persona == 7))
        if runner.any() and self.route is not None:
            self._runner_keys(idx, runner, actions, sees_enemy | chasing)
            self._lob(idx, actions, sees_enemy)
        return actions

    def _runner_keys(self, idx, r, out, engaged):
        """script 3, the item runner (owner, 2026-10-07): he goes for what the item rule names (intent_rule: the mega
        when hurt, the red armor when bare, else the nearest big weapon he lacks) along the walking graph, and fights
        like the all-round scripted fighter when an enemy is in view, still moving along his way. He starts with the
        game's spawn and takes what he walks over. Not rewarded and not imitated: he is in a share of the rounds
        (RUNNER_P) so that the learner meets an opponent who turns up with the stack.
        TRICKS: the holder, the lobber and the watcher are runners too; where _trick_goals names a place that is not an
        item (a spawn point, a post) they walk there by the same rules."""
        R, s = self.route, self.state
        rl = np.nonzero(r)[0]
        ri = idx[rl]
        node = R.locate(s[ri, :3])
        lab = np.array([INTENTS.index(l) if l in INTENTS else -1 for l in self.route_goal], np.int64)
        k = self.intent_teach[ri]
        T = np.where(lab[None, :] == k[:, None], R.T_walk[:, node].T, 1e9)   # (he walks: the walking map's ways)
        gi = T.argmin(1)
        go = (k > 0) & (T[np.arange(len(ri)), gi] < 1e8)
        xg = np.full(len(ri), -1, np.int64)
        if True and self.route_x is not None:
            xg = self._trick_goals(ri, rl, engaged[rl], k)
        self._walk_keys(R, ri[xg == -1], rl[xg == -1], gi[xg == -1], go[xg == -1], out, engaged)
        if (xg >= 0).any():
            X = self.route_x
            xs = xg >= 0
            ok = X.T_walk[xg[xs], X.locate(s[ri[xs], :3])] < 1e8
            self._walk_keys(X, ri[xs], rl[xs], xg[xs], ok, out, engaged)
        st = rl[(xg == -2) & ~engaged[rl]]                   # at his post, nobody in view: he stands
        out[st, 0], out[st, 1], out[st, 2] = 1, 1, 0

    def _walk_keys(self, R, ri, rl, gi, go, out, engaged):
        """the keys of walkers ri (rows rl of out) along the ways of R to its goal gi"""
        if not len(ri):
            return
        s = self.state
        pos = s[ri, :3]
        node = R.locate(pos)
        nx = R.walk[gi, node]
        tp = np.where((nx >= 0)[:, None], R.nodes[np.maximum(nx, 0)], R.goals[gi])
        near = np.hypot(tp[:, 0] - pos[:, 0], tp[:, 1] - pos[:, 1]) < 48.0
        near = near & (np.abs(tp[:, 2] - pos[:, 2]) < 56.0)   # ... and at its height (a landing under the edge is not reached)
        nx2 = np.where(nx >= 0, R.walk[gi, np.maximum(nx, 0)], -1)
        tp = np.where((near & (nx2 >= 0))[:, None], R.nodes[np.maximum(nx2, 0)], tp)   # look one step further when close
        tp = np.where((near & (nx >= 0) & (nx2 < 0))[:, None], R.goals[gi], tp)
        tp = self._enter(R, gi, node, nx, near, tp, s[ri, 6] > 0.5, pos, s[ri, 5],
                         (self.wet[ri] >= 2))
        is_via = True & ~np.isnan(R.via[gi, node][:, 0])
        d = tp - pos
        hd = np.hypot(d[:, 0], d[:, 1])
        rel_deg = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - self.yaw[ri] + 180.0) % 360.0 - 180.0
        rel = np.radians(rel_deg)
        fwd = np.where(np.cos(rel) > 0.38, 1, np.where(np.cos(rel) < -0.38, -1, 0))
        side = np.where(np.sin(rel) > 0.38, -1, np.where(np.sin(rel) < -0.38, 1, 0))     # +1 = strafe right
        slow = np.hypot(s[ri, 3], s[ri, 4]) < 80.0
        self.sc_stuck[ri] = np.where(slow & go, self.sc_stuck[ri] + 1, 0)
        up = (d[:, 2] > 18.0) & (hd < 260.0) & ~is_via       # a step up, a ledge (an entrance is not one)
        gap = (hd > 150.0) & (d[:, 2] > -40.0) & (nx >= 0) & ~near     # a long edge of the graph on the level: a jump
        jump = (s[ri, 6] > 0.5) & (up | gap | (self.sc_stuck[ri] > 10))
        jump = jump | ((self.wet[ri] >= 2) & (d[:, 2] > -24.0))    # (Cure's pool, 2026-10-09: the walker stood on its floor)
        out[rl, 0] = np.where(go, fwd + 1, out[rl, 0])
        out[rl, 1] = np.where(go, side + 1, out[rl, 1])
        dive = ((self.wet[ri] >= 2) & (d[:, 2] < -24.0))    # ... and down where it leads down
        out[rl, 2] = np.where(go, np.where(dive, 2, jump), out[rl, 2])
        turn = _clip(rel_deg * 0.5, -20.0, 20.0)           # nobody in view: he looks where he is going
        look = go & ~engaged[rl]
        out[rl, 3] = np.where(look, np.abs(TURN[None, :] - turn[:, None]).argmin(1), out[rl, 3])

    def _lob(self, idx, out, vis):
        """The scripted lobber: with nobody in view he fires where the other one is about to come out: the far end
        of a teleporter or a jump pad within the next steps of the other one's way to the item he is heading for, else
        the place he last saw him (for 4 s). Plasma where he has a line to the place, a grenade's arc where he has none
        and it is within 900 units. He keeps walking his own way meanwhile."""
        state, route = self.state, self.route
        aim_lift = np.array([0, 0, 24.0], np.float32)
        for row in np.nonzero((self.script[idx] == 3) & (self.sc_persona[idx] == LOBBER) & ~vis & (self.hp[idx] > 0))[0]:
            seat = int(idx[row])
            enemy = int(self._others_arr()[seat, 0])
            if self.hp[enemy] <= 0:
                continue
            aim_point, at_exit, eta_s = None, False, 0.0
            goal = self.intent_gi[int(self.intent[enemy])] if self.intent[enemy] > 0 else -1
            if goal >= 0:
                start_node = node = int(route.locate(state[enemy:enemy + 1, :3])[0])
                for _ in range(40):
                    next_node = int(route.walk[goal, node])
                    if next_node < 0 or route.T[goal, start_node] - route.T[goal, next_node] > LOB_AHEAD:
                        break
                    if not np.isnan(route.via[goal, node][0]):
                        # this step goes through a teleporter or a pad: he comes out at next_node, in about eta_s seconds
                        aim_point, at_exit, eta_s = (
                            route.nodes[next_node] + aim_lift,
                            True,
                            float(route.T[goal, start_node] - route.T[goal, next_node]),
                        )
                        break
                    node = next_node
            if aim_point is None and self.seen_t[seat] < 4.0:
                aim_point = self.known[seat] + aim_lift
            if aim_point is None:
                continue
            eye = (state[seat, :3] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
            to_aim = (aim_point - eye).astype(np.float64)
            flat_dist, dist = float(np.hypot(to_aim[0], to_aim[1])), float(_norm(to_aim))
            if dist > 1800.0 or dist < 200.0:
                continue
            if (
                self.has[seat, PG]
                and self.ammo[seat, PG] > 0
                and self.w.trace(eye, aim_point.astype(np.float32), mask=self.sight)["fraction"] >= 0.97
            ):
                if at_exit and eta_s > LOB_PG_ETA:               # (too early: the balls would be gone before he comes out)
                    continue
                weapon, pitch_deg = PG, -np.degrees(np.arctan2(to_aim[2], flat_dist))
            elif flat_dist < 900.0 and self.has[seat, GL] and self.ammo[seat, GL] > 0:
                if at_exit and not (LOB_GL_ETA[0] <= eta_s <= LOB_GL_ETA[1]):   # (a grenade goes off 2.5 s after it is fired)
                    continue
                speed, gravity = float(P_SPEED[GL]), 800.0
                discriminant = speed ** 4 - gravity * (gravity * flat_dist * flat_dist + 2.0 * to_aim[2] * speed * speed)
                if discriminant < 0:
                    continue
                # the low arc; the game lofts a grenade by 0.2
                arc_rad = np.arctan2(speed * speed - np.sqrt(discriminant), gravity * flat_dist)
                weapon, pitch_deg = GL, -np.degrees(arc_rad - 0.2 * np.cos(arc_rad))
            else:
                continue
            yaw_err_deg = (np.degrees(np.arctan2(to_aim[1], to_aim[0])) - self.yaw[seat] + 180.0) % 360.0 - 180.0
            pitch_err_deg = pitch_deg - self.pitch[seat]
            out[row, 3] = int(np.abs(TURN - _clip(yaw_err_deg * 0.5, -20.0, 20.0)).argmin())
            out[row, 4] = int(np.abs(PITCH - _clip(pitch_err_deg * 0.4, -6.0, 6.0)).argmin())
            out[row, 6] = 0 if self.weapon[seat] == weapon else weapon + 1
            out[row, 5] = int(self.weapon[seat] == weapon and abs(yaw_err_deg) < 5.0 and abs(pitch_err_deg) < 4.0)
            if out[row, 5]:
                self.stats["lob"][0 if weapon == PG else 1] += 1
                self.stats["lob"][2] += int(at_exit)

    def _trick_points(self, nav, pads, teles, more_):
        """TRICKS: the places a scripted opponent walks to that are not items, and the ways to them (a second route field):
        the map's spawn points (the holder comes for him after a frag), then for every item two posts to watch its
        approach from (the watcher): points 450 to 1400 units away that see the item and the most of the ground round
        it, the higher the better."""
        R = self.route
        pts = [np.asarray(p, np.float32) for p in self.spawns]
        self.x_spawns = len(pts)
        self.x_watch = {}
        live = np.nonzero(~R.dead)[0]
        rng = np.random.default_rng(7)
        eye = np.array([0, 0, VIEW_H], np.float32)
        up30 = np.array([0, 0, 30.0], np.float32)
        for gi, gp in enumerate(R.goals):
            d = _norm(R.nodes[live] - gp, axis=1)
            cand = live[(d > 450.0) & (d < 1400.0) & (R.T_walk[gi, live] < 1e8)]
            near = live[d < 320.0]
            if not len(cand) or not len(near):
                continue
            cand = rng.choice(cand, min(60, len(cand)), replace=False)
            near = rng.choice(near, min(24, len(near)), replace=False)
            B = np.concatenate([R.nodes[near] + up30, (gp + up30)[None]]).astype(np.float32)
            score = np.zeros(len(cand))
            for a_, c_ in enumerate(cand):
                see = self._los(np.repeat((R.nodes[c_] + eye)[None], len(B), 0).astype(np.float32), B)
                score[a_] = (see[:-1].mean() + 0.003 * float(_clip(R.nodes[c_][2] - gp[2], -100.0, 300.0))) * see[-1]
            posts = []
            for b_ in np.argsort(-score)[:6]:
                if score[b_] > 0.4 and all(_norm(R.nodes[cand[b_]] - pts[q_]) > 250.0 for q_ in posts) and len(posts) < 2:
                    posts.append(len(pts))
                    pts.append(R.nodes[cand[b_]].copy())
            if posts:
                self.x_watch[gi] = posts
        self.xpts = np.array(pts, np.float32)
        self.route_x = RouteField(nav, self.xpts, pads=pads, teles=teles, **more_)
        self.route_x.walk, self.route_x.T_walk = self.route_x.next, self.route_x.T

    def _trick_goals(self, ri, rl, engaged, k):
        """The scripted opponents' own goals: for the runners ri, the place that is not an item each one walks to (an index
        into xpts), -1 for none (he follows the item rule), -2 for a watcher standing at his post.
        The holder, after a frag (hunt_t): once the other one lives again, the spawn point nearest to him, until he sees
        him or the time is up, and not while his own target (k) is the mega or the red armor. The watcher: a post for the item the other
        one is heading for (his intention), kept WATCH_SECS; arrived, he stands and looks at the item."""
        trick_route, route, state = self.route_x, self.route, self.state
        goals = np.full(len(ri), -1, np.int64)
        enemy = self._others_arr()[ri, 0]                    # the other one (these opponents are for duels)
        persona = self.sc_persona[ri]
        big_target = np.isin(k, [INTENTS.index(label) for label in ("MH", "RA") if label in INTENTS])
        # the holder
        holder = persona == HOLDER
        self.hunt_t[ri] = np.where(holder, np.maximum(0.0, self.hunt_t[ri] - DT), 0.0)
        self.hunt_t[ri[holder & engaged]] = 0.0
        starts_hunt = holder & (self.hunt_t[ri] > 0) & (self.x_goal[ri] < 0) & (self.hp[enemy] > 0)
        if starts_hunt.any():
            nearest_spawn = _norm(self.xpts[None, :self.x_spawns] - state[enemy[starts_hunt], None, :3], axis=2).argmin(1)
            self.x_goal[ri[starts_hunt]] = nearest_spawn
        self.x_goal[ri[holder & (self.hunt_t[ri] <= 0)]] = -1
        hunting = holder & (self.x_goal[ri] >= 0) & ~big_target
        goals[hunting] = self.x_goal[ri[hunting]]
        # the watcher
        watcher = persona == WATCHER
        if watcher.any() and self.x_watch:
            self.watch_t[ri] = np.where(watcher, self.watch_t[ri] - DT, 0.0)
            for row in np.nonzero(watcher & ((self.watch_t[ri] <= 0) | (self.x_goal[ri] < 0)))[0]:
                goal = self.intent_gi[int(self.intent[enemy[row]])] if self.intent[enemy[row]] > 0 else -1
                r_ = self.dice_view("watcher post", seat=int(ri[row]))
                posts = self.x_watch.get(int(goal)) or (self.x_watch[r_.choice(list(self.x_watch))] if self.x_watch else None)
                self.x_goal[ri[row]] = int(r_.choice(posts)) if posts else -1
                self.watch_t[ri[row]] = WATCH_SECS
            watching = watcher & (self.x_goal[ri] >= 0) & self.has[ri, RG]    # (without the rail he is a runner until he has one)
            node = trick_route.locate(state[ri, :3])
            at_post = watching & (trick_route.T_walk[np.maximum(self.x_goal[ri], 0), node] < 0.25)
            goals[watching] = self.x_goal[ri[watching]]
            goals[at_post] = -2
            self.sc_look[ri] = at_post & ~engaged
            for row in np.nonzero(at_post & ~engaged)[0]:               # he looks at the item his post watches
                goal = next((item_goal for item_goal, its_posts in self.x_watch.items() if int(self.x_goal[ri[row]]) in its_posts), None)
                if goal is not None:
                    self.known[ri[row]] = route.goals[goal]
        no_way = (goals >= 0) & (trick_route.T_walk[np.maximum(goals, 0), trick_route.locate(state[ri, :3])] >= 1e8)
        goals[no_way] = -1                                        # no way there from where he is: the item rule
        return goals
