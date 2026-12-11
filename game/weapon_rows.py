"""(3.0e, card 18; 3.1's weapon rows, docs/design/TABLES.md section 5) The weapon rows: for every seat, on every frame, one row of facts for
each of the nine weapons, [seats, 9, len(COLUMNS)] float32, kept on the game as `wrows` by observe() after its groups
(GameWeaponRowsPart._weapon_rows). Built once for 3.0e and 3.1: 3.0e's movement-and-aim part (teacher/train/move_aim.py, version 2)
reads the row of the weapon that will be in his hand this frame (game/keys_will_play.py, weapon=True); 3.1's hands read all nine.

Every fact is his own (CLAUDE.md rule 12): his inventory and clocks, his view now, and, where a fact depends on the enemy, the same
delayed values his inputs read (the enemy's place and velocity as old as his reaction time, with his sight error; his belief of the
enemy's place and stack). Nothing here is worked out a second time: the groups that already compute a fact keep it on the frame's
scratch (_wr_keep) and the rows read it there; a computation the groups make only for the weapon in his hand is called here, through
the same function, for the other weapons he owns:
  - the instant weapons' aim point: where the enemy would be now (W-128): his seen place as his aim reads it carried over how old it
    is this frame (his reaction delay with his focus in it) by the group "enemy"'s own lead code (_seen_now, AIM5_LEAD's, called at the share 1; the group keeps its own share, 0); the
    error by the group's own rule (_aim_rad);
  - the rocket's and the plasma gun's lead: _lead (inputs_groups.py, the group "lead"'s one computation), at each one's own speed;
  - the grenade's arc: _grenade_aim (the group "grenade arc"'s);
  - the rocket's floor point by him and the backstop along his view: the group "rocket aim" (game_inputs_belief.py); the backstop is
    traced here (_backstop_frac, the same function) for a seat the rocket aim did not trace;
  - the enemy's place seen or believed, its distance, the believed stack: the group "weapon choice" (inputs_weapon_choice.py);
  - the seconds until a weapon could fire: inputs_weapon_choice.ready_seconds (the gauntlet always loaded);
  - a hit would kill: inputs_weapon_choice.would_kill (the game's armor rule);
  - the shotgun's pellets landing: game_weapons.sg_pellets_landing (the blast's own).

Fixed columns come from the tables the simulator fires with (game_base1_const.py); FIXED_SOURCE says which. Two reaches are not the
game's W_RANGE, which holds 0 for the three projectile weapons (they fly until they meet something, P_FUSE 0 for the rocket and the
plasma ball): the rocket's and the plasma gun's reach is REACH_FAR, the longest line the game traces for a shot (the instant weapons'
8,192); the grenade's is its arc's longest throw on level ground, P_SPEED[GL]^2 / 800 = 612.5 units (it lands no farther on its first
touch; _grenade_aim's "the arc reaches" is the live fact)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from inputs_weapon_choice import READY_CAP, STACK_SCALE, ready_seconds, would_kill  # noqa: E402,F401
from game_weapons import sg_pellets_landing  # noqa: E402

REACH_FAR = float(W_RANGE[RG])                               # 8,192: the longest line the game traces for a shot
GRAVITY = 800.0                                              # the grenade's (game_weapons_proj._fly_point)
SPLASH_W = tuple(int(w) for w in P_RADIUS)                   # the weapons whose shot bursts with splash: rocket, grenade, plasma
INSTANT_W = tuple(w for w in range(NW) if W_KIND[w] != "proj")
RATIO_CAP = 4.0                                              # the enemy's distance against the reach, clipped
REACH_SCALE = 1000.0                                         # the reach's column: thousands of units, clipped at 2 (2,000 and beyond)


def _reach():
    r = np.asarray(W_RANGE, np.float64).copy()
    r[RL] = r[PG] = REACH_FAR
    r[GL] = float(P_SPEED[GL]) ** 2 / GRAVITY
    return r


REACH = _reach()                                             # [9] units: the reach a row's live facts are read against


def _fixed():
    """[(name, description, source, [9] values)] the fixed columns, in the row's order"""
    w = np.arange(NW)
    proj = np.array([W_KIND[k] == "proj" for k in w])
    spread = np.zeros(NW)
    spread[SG] = SG_SIGMA
    spread[[MG, HMG]] = MG_SPREAD
    pellets = np.ones(NW)
    pellets[SG] = SG_PELLETS
    splash = np.zeros(NW)
    flight = np.zeros(NW)
    for k in SPLASH_W:
        splash[k] = P_RADIUS[k]
        flight[k] = 1000.0 / float(P_SPEED[k])
    return [
        ("damage a hit", "the damage of one hit / 100 (the shotgun's: one pellet's, 5; its expected damage at his distance is a live "
         "fact)", "W_DMG", np.asarray(W_DMG, np.float64) / 100.0),
        ("seconds between shots", "the reload after a shot, seconds / 1.5 (the railgun's 1.5 reads 1)", "W_REFIRE",
         np.asarray(W_REFIRE, np.float64) / 1.5),
        ("instant", "1: the shot lands on the frame it leaves (a trace: rail, lightning, the machine guns, the shotgun's pellets, the "
         "gauntlet); 0: a projectile that flies", "W_KIND", (~proj).astype(np.float64)),
        ("flight seconds per 1,000 units", "1,000 / the projectile's speed (rocket 1, grenade 1.43, plasma 0.5); 0 for an instant "
         "weapon", "P_SPEED", flight),
        ("reach", "how far the weapon reaches, thousands of units, clipped at 2: the game's W_RANGE for the instant weapons (lightning "
         "0.768, gauntlet 0.052, the others 8.192); 8.192 for the rocket and the plasma gun (they fly until they meet something); 0.6125 "
         "for the grenade (its arc's longest throw on level ground)", "W_RANGE, P_SPEED, P_FUSE", np.minimum(REACH / REACH_SCALE, 2.0)),
        ("spread", "the shot's spread, degrees / 3: the shotgun's pellets' gaussian (3), the machine guns' cone (1.4); 0 for the others",
         "SG_SIGMA, MG_SPREAD", spread / 3.0),
        ("pellets", "the pellets a shot fires / 20 (the shotgun's 20 read 1; every other weapon's one shot 0.05)", "SG_PELLETS",
         pellets / 20.0),
        ("splash radius", "the splash's radius / 150 (rocket 0.8, grenade 1, plasma 0.13); 0 without splash", "P_RADIUS", splash / 150.0),
        ("arcs", "1: the shot falls under gravity (the grenade)", "game_weapons_proj gravity", (w == GL).astype(np.float64)),
        ("knockback", "the push of a direct hit on another player, the game's factor (lightning 1.17, rocket 0.9)", "W_KNOCK",
         np.asarray(W_KNOCK, np.float64)),
    ]


FIXED = _fixed()
N_FIXED = len(FIXED)
FIXED_VALUES = np.stack([f[3] for f in FIXED], 1).astype(np.float32)     # [9, N_FIXED]

LIVE = (
    ("owned", "1: he owns it (the gauntlet always)"),
    ("in hand", "1: it is in his hand at the frame's start (before this frame's weapon key)"),
    ("seconds until it could fire", "with it in his hand: the time until it can fire (the reload from his last shot, or a switch to it not "
     "yet done); else the time a switch to it would take (game_hand: max(the reload left, the last shot's reload + the switch's 0.425 s)); "
     "/ 2 s, clipped at 1; 1 when he does not own it or has no ammo (the gauntlet always loaded)"),
    ("ammo", "his ammo / a full load; the gauntlet 1"),
    ("the enemy's place known", "1: he sees the enemy (noticed in view, as old as his reaction time) or believes a place of him (the group "
     "'weapon choice''s place); 0 when he believes nothing or is alone on the map"),
    ("the enemy's distance against the reach", "that place's distance from his eyes / the weapon's reach, clipped at 4; 0 when not known"),
    ("inside the reach", "1: that place is within the weapon's reach (the grenade: the arc reaches the floor by the enemy's place)"),
    ("flight time to him now", "a shot's flight to where it meets him, seconds / 1.5, clipped at 2: the lead's (rocket, plasma), the "
     "arc's (grenade); 0 for an instant weapon or when the aim point is not known"),
    ("aim error left-right, coarse", "degrees from his view to the view that puts this weapon's shot on him, left-right (left +), / 30, "
     "clipped: an instant weapon where the enemy would be now (his seen place as his aim reads it, carried over its own age at the "
     "enemy's velocity as he reads it, with gravity in the air and the floor: the group 'enemy''s lead code at the share 1; W-128), the "
     "rocket and the plasma gun the lead point "
     "(the group 'lead''s, at the weapon's own speed), the grenade the arc (the group 'grenade arc''s); 0 when not known"),
    ("aim error left-right, fine", "the same / 2, clipped"),
    ("aim error up-down, coarse", "the same, up-down (Quake's sign: + = down), / 15, clipped"),
    ("aim error up-down, fine", "the same / 2, clipped"),
    ("the aim point is known", "1: the aim point above is made: the enemy noticed in view and he alive (the grenade: seen, or seen within 3 s, "
     "and the arc reaches); 0 otherwise, so no enemy never reads as dead on"),
    ("the floor under the meeting point", "the lead's sixth number (rocket, plasma): how far below the meeting point the floor under it "
     "lies, degrees / 15, clipped to 0..1 (1: no floor within reach); 0 for the other weapons or when not known"),
    ("floor point error left-right, coarse", "the rocket's only: degrees from his view to the floor point by him (the group 'rocket aim''s: "
     "under where he will be when the rocket gets there, or under the believed place of an unseen enemy), / 30, clipped"),
    ("floor point error left-right, fine", "the same / 2, clipped"),
    ("floor point error up-down, coarse", "the same, up-down, / 15, clipped"),
    ("floor point error up-down, fine", "the same / 2, clipped"),
    ("the floor point is known", "1: the rocket's floor point is made (he owns a loaded rocket launcher or holds it, and sees the enemy or "
     "believes him under 2.5 s ago with a clear line to the point); 0 otherwise and on every other weapon's row"),
    ("crosshair on the point", "1: the line along his view crosses the enemy's box at the aim point (an instant weapon: where he would be now; "
     "rocket, plasma: at the lead point; grenade: his view within the box's own angular size around the arc's view), and the enemy is "
     "inside the weapon's reach; 0 when the aim point is not known"),
    ("expected damage of a hit", "the damage a hit would deal at his distance / 100: the shotgun's pellets that land on a box at that "
     "distance aimed dead on (its spread, the game's own rule; 0 when the place is not known); every other weapon its damage a hit"),
    ("a hit would kill", "1: a hit of that expected damage would kill the enemy's believed stack by the game's armor rule (the group "
     "'weapon choice''s belief); 0 alone on the map"),
    ("own splash risk", "a splash weapon's only: 1 - the distance along his view to the wall or floor it meets / the splash's radius, "
     "clipped to 0..1 (0 beyond the radius); 0 for a weapon without splash or one he does not own"),
)
COLUMNS = tuple(f[0] for f in FIXED) + tuple(x[0] for x in LIVE)
IX = {nm: j for j, nm in enumerate(COLUMNS)}
FIXED_SOURCE = {f[0]: f[2] for f in FIXED}
ON_POINT = IX["crosshair on the point"]
AIM_KNOWN = IX["the aim point is known"]
WIDTH = len(COLUMNS)


# (W-128) the aim point's raw numbers a weapon, kept as waim [seats, 9, len(AIM_RAW)] for the trigger's facts after the turn: the error
# in degrees (left-right, up-down; Quake's signs), the enemy's box's half width and half height seen from his eye at the aim point, and
# whether the point is known and inside the reach
AIM_RAW = ("left-right degrees", "up-down degrees", "half width degrees", "half height degrees", "known and inside the reach")
# (the half width: the box's square, 30 x 30, seen from his bearing to the point, 15 x (|cos| + |sin|) units; the half height 28, 20
# crouched, about the box's middle; each as an angle at the point's distance from his eye)
# (W-128) what the trigger reads beside the row: the error to the aim point after the view's turn this frame as his hand will make it
# without its noise (game/game_hand.py shot_view_change: the game's own hand code on his hand's state), and the crosshair on the point then
AFTER = (("aim error after the turn left-right, coarse", "the row's aim error less the view's move by the time a shot fired this frame "
          "leaves (the yaw at the frame's first substep, the pitch at its end), as his hand makes it without its noise, / 30, clipped; 0 "
          "when the aim point is not known or not inside the reach"),
         ("aim error after the turn left-right, fine", "the same / 2, clipped"),
         ("aim error after the turn up-down, coarse", "the same, up-down, / 15, clipped"),
         ("aim error after the turn up-down, fine", "the same / 2, clipped"),
         ("crosshair on the point after the turn", "1: after that move his view is inside the enemy's box's apparent half width (its "
          "square seen from his bearing) and half height around the aim point, and the point is known and inside the reach"))
AFTER_COLUMNS = tuple(x[0] for x in AFTER)


def after_turn(raw, dyaw, dpitch):
    """(W-128) the trigger's facts after the turn: raw [seats, len(AIM_RAW)] the aim point's raw numbers of the weapon that will be in his
    hand (waim's row; or [seats, 9, len(AIM_RAW)] every weapon's, dyaw and dpitch then [seats, 1]), dyaw, dpitch [seats] how far his view
    will have moved (or has moved: game/lgpg.py's readouts) when a shot leaves (game_hand.shot_view_change) -> [..., len(AFTER)] float32"""
    raw = np.asarray(raw, np.float64)
    ok = raw[..., 4] > 0.5
    yaw = (raw[..., 0] - np.asarray(dyaw, np.float64) + 180.0) % 360.0 - 180.0     # (wrapped: an aim point behind him stays behind him)
    pitch = raw[..., 1] - np.asarray(dpitch, np.float64)
    out = np.zeros(raw.shape[:-1] + (len(AFTER),), np.float32)
    out[..., :4] = np.stack([_clip(yaw / 30.0, -1, 1), _clip(yaw / 2.0, -1, 1), _clip(pitch / 15.0, -1, 1), _clip(pitch / 2.0, -1, 1)],
                            -1) * ok[..., None]
    out[..., 4] = ok & (np.abs(yaw) <= raw[..., 2]) & (np.abs(pitch) <= raw[..., 3])
    return out


def _err_cols(yaw_deg, pitch_deg):
    """the four error columns: left-right / 30 and / 2, up-down / 15 and / 2, each clipped to -1..1 (the lead's and the arc's scales)"""
    return _stack([_clip(yaw_deg / 30.0, -1, 1), _clip(yaw_deg / 2.0, -1, 1), _clip(pitch_deg / 15.0, -1, 1),
                   _clip(pitch_deg / 2.0, -1, 1)], 1)


class GameWeaponRowsPart:
    """the weapon rows (see the module's note)"""

    def _wr_keep(self, key, value):
        """a value a group computed, kept for the weapon rows on this frame's scratch (observe() empties it before its groups)"""
        self.__dict__.setdefault("_wr", {})[key] = value

    def _weapon_rows(self, F):
        """[seats, 9, WIDTH] float32: every seat's nine weapon rows this frame (see the module's note); called by observe() after its
        groups, from what they kept (self._wr). Reads only; traces only what no group traced (the lead at another weapon's speed, the
        backstop of a seat the rocket aim did not trace)"""
        n = self.n
        wr = self.__dict__.get("_wr") or {}
        R = np.zeros((n, NW, WIDTH), np.float32)
        R[:, :, :N_FIXED] = FIXED_VALUES[None]
        c = lambda name: IX[name]                            # noqa: E731
        weapons = np.arange(NW)
        has = np.asarray(self.has[:n], bool)
        ammo = np.asarray(self.ammo[:n], np.float64)
        alive = np.asarray(self.hp[:n]) > 0
        # ---- his inventory and clocks
        R[:, :, c("owned")] = has
        R[:, :, c("in hand")] = np.asarray(self.weapon[:n])[:, None] == weapons[None, :]
        secs = ready_seconds(self.weapon, np.asarray(self.cool[:n], np.float64), self.fire_cd, self.has, self.ammo, tuple(range(NW)),
                             float(SWITCH), always=(G,))
        R[:, :, c("seconds until it could fire")] = np.minimum(np.where(np.isfinite(secs), secs, READY_CAP) / READY_CAP, 1.0)
        R[:, :, c("ammo")] = np.where(weapons[None, :] == G, 1.0, ammo / np.asarray(AMMO_MAX, np.float64)[None, :])
        # ---- the enemy's place, seen or believed (the group "weapon choice"'s)
        self.wr_seen = np.zeros(n, bool)                     # (the enemy noticed in view, he alive: read by game/lgpg.py's readouts)
        self.waim = np.zeros((n, NW, len(AIM_RAW)), np.float32)   # (the aim point's raw numbers, for the trigger's facts after the turn)
        self.wr_now = np.zeros((n, 3), np.float32)
        self.wr_pitch0 = np.asarray(self.pitch[:n], np.float64).copy()   # (his pitch as the rows read it: game/lgpg.py's readouts)
        
        pl = wr.get("place")
        if pl is None:                                       # (no group made it this frame: nothing of the enemy is known)
            return R
        known, dist, alone = np.asarray(pl["known"], bool), np.asarray(pl["dist"], np.float64), np.asarray(pl["alone"], bool)
        R[:, :, c("the enemy's place known")] = known[:, None]
        R[:, :, c("the enemy's distance against the reach")] = np.minimum(dist[:, None] / REACH[None, :], RATIO_CAP) * known[:, None]
        inside = known[:, None] & (dist[:, None] <= REACH[None, :])                 # [n, 9] (the grenade's: set below, by its arc)
        eye = np.asarray(F.eye[:n], np.float32)
        view_dir = np.asarray(F.view_dir[:n], np.float32)
        far_end = (eye + view_dir * np.float32(REACH_FAR)).astype(np.float32)
        duck = np.asarray(self._enemy_as_seen["duck"][:n], bool)
        top = np.where(duck, TOP_DUCK, TOP)
        half_h = np.where(duck, 20.0, 28.0)                  # (the box's half height about its middle: 4 above the origin standing)
        seen = np.asarray(F.visible, bool)[:n] & alive & ~alone
        self.wr_seen = seen.copy()
        on = np.zeros((n, NW), bool)
        raw = self.waim

        def keep_raw(rows, w, yaw_deg, pitch_deg, point_dist, ok):
            raw[rows, w, 0], raw[rows, w, 1] = yaw_deg, pitch_deg
            # the box's apparent half width: its square (30 x 30, the game's MINS / MAXS) seen from his bearing to it, 15 x (|cos| + |sin|)
            ang = np.asarray(F.yaw, np.float64)[:n][rows] + np.radians(np.asarray(yaw_deg, np.float64))   # (the bearing to the point)
            half_w_units = 15.0 * (np.abs(np.cos(ang)) + np.abs(np.sin(ang)))
            raw[rows, w, 2] = np.degrees(np.arctan2(half_w_units, np.asarray(point_dist, np.float64) + 1e-6))
            raw[rows, w, 3] = np.degrees(np.arctan2(half_h[rows], np.asarray(point_dist, np.float64) + 1e-6))
            raw[rows, w, 4] = ok
        # ---- the instant weapons: where the enemy would be now (W-128: his seen place carried over how old it truly is this frame (his
        # reaction delay with his focus in it, observe()'s sight_delay_frames) at the speed he reads, the group "enemy"'s own lead code,
        # _seen_now, at the share 1; the group itself keeps the seen place)
        if seen.any():
            now = self._seen_now(F, np.float64(1.0), np.asarray(self.sight_delay_frames)[:n])[:n]
            self.wr_now = np.asarray(now, np.float32).copy()  # (the instant weapons' aim point: where he would be now)
            yaw_rad, pitch_rad = self._aim_rad(F, now)
            yaw_deg = np.degrees((np.asarray(yaw_rad)[:n] + np.pi) % (2 * np.pi) - np.pi)
            pitch_deg = np.degrees(np.asarray(pitch_rad)[:n])
            err = _err_cols(yaw_deg, pitch_deg) * seen[:, None]
            on_i = self._seg_box(eye, far_end, np.asarray(now, np.float32), top) & seen
            pd = np.linalg.norm(np.asarray(now, np.float64) + np.array([0, 0, 4.0]) - eye, axis=1)
            all_ = np.arange(n)
            for w in INSTANT_W:
                R[:, w, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = err
                R[:, w, c("the aim point is known")] = seen
                on[:, w] = on_i
                keep_raw(all_, w, yaw_deg * seen, pitch_deg * seen, pd, seen & inside[:, w])
        # ---- the rocket and the plasma gun: the lead at each one's own speed (the group "lead"'s computation)
        for w in (RL, PG):
            who = np.nonzero(has[:, w] & seen)[0]
            if not len(who):
                continue
            L = self._lead(F, np.full(n, LEAD_SPEED[w], np.float32), who)
            cols = self._lead_cols(L)
            R[who, w, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = cols[:, :4]
            R[who, w, c("flight time to him now")] = cols[:, 4]
            R[who, w, c("the floor under the meeting point")] = cols[:, 5]
            R[who, w, c("the aim point is known")] = 1.0
            box = (np.asarray(L["meet"], np.float32) - np.array([0, 0, 4.0], np.float32)).astype(np.float32)
            on[who, w] = self._seg_box(eye[who], far_end[who], box, top[who])
            keep_raw(who, w, L["yaw_off_deg"], L["pitch_off_deg"], np.linalg.norm(np.asarray(L["meet"], np.float64) - eye[who], axis=1),
                     inside[who, w])
        # ---- the grenade: its arc (the group "grenade arc"'s computation)
        gl_on = has[:, GL] & alive & ~alone & (np.asarray(F.visible, bool)[:n] | (np.asarray(F.since_seen)[:n] < GL_KNOWN))
        if gl_on.any():
            A = wr.get("grenade") or self._grenade_aim(F)
            reach_gl = gl_on & (np.asarray(A["discriminant"])[:n] >= 0.0)
            cols = self._grenade_cols(A)[:n]
            R[:, GL, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = cols[:, :4] * reach_gl[:, None]
            R[:, GL, c("flight time to him now")] = cols[:, 4] * reach_gl
            R[:, GL, c("the aim point is known")] = reach_gl
            inside[:, GL] = reach_gl
            tdist = np.asarray(A["target_dist"], np.float64)[:n] + 1e-6
            on[:, GL] = reach_gl & (np.abs(A["yaw_off_deg"][:n]) <= np.degrees(np.arctan2(15.0, tdist))) & (
                np.abs(A["pitch_off_deg"][:n]) <= np.degrees(np.arctan2(half_h, tdist)))
            g_ = np.nonzero(reach_gl)[0]
            keep_raw(g_, GL, np.asarray(A["yaw_off_deg"])[g_], np.asarray(A["pitch_off_deg"])[g_], tdist[g_], True)
        else:
            inside[:, GL] = False
        R[:, :, c("inside the reach")] = inside
        R[:, :, c("crosshair on the point")] = on & inside
        # ---- the rocket's floor point by him (the group "rocket aim"'s)
        fl = wr.get("rl floor")
        if fl is not None:
            deg, made = fl
            made = np.asarray(made, bool)[:n] & has[:, RL] & alive
            R[:, RL, c("floor point error left-right, coarse"):c("floor point error up-down, fine") + 1] = _err_cols(
                np.asarray(deg)[:n, 0], np.asarray(deg)[:n, 1]) * made[:, None]
            R[:, RL, c("the floor point is known")] = made
        # ---- the expected damage of a hit, and whether it would kill (the believed stack: the group "weapon choice"'s)
        dmg = np.repeat(np.asarray(W_DMG, np.float64)[None, :], n, 0)
        sg = np.nonzero(has[:, SG] & known)[0]
        dmg[:, SG] = 0.0
        if len(sg):
            duck = np.asarray(self._enemy_as_seen["duck"][:n], bool) & np.asarray(F.visible, bool)[:n]
            place = np.asarray(pl["place"], np.float64)
            for s in sg:                                     # (the blast's own rule, seat by seat: game_weapons.sg_pellets_landing)
                dz, half_h = (-4.0, 20.0) if duck[s] else (4.0, 28.0)
                d = float(np.linalg.norm(place[s] + np.array([0.0, 0.0, dz]) - np.asarray(eye[s], np.float64))) + 1e-6
                dmg[s, SG] = W_DMG[SG] * sg_pellets_landing(d, half_h, 0.0, 0.0)
        R[:, :, c("expected damage of a hit")] = dmg / 100.0
        st = wr.get("stack")
        if st is not None:
            health, armor = st
            kill = would_kill(np.asarray(health, np.float64)[:n, None], np.asarray(armor, np.float64)[:n, None], dmg, float(ARMOR_ABSORB))
            R[:, :, c("a hit would kill")] = kill & (dmg > 0) & ~alone[:, None]
        # ---- his own splash: the wall or floor along his view, against each splash weapon's radius
        own_spl = np.nonzero(has[:, list(SPLASH_W)].any(1) & alive)[0]
        if len(own_spl):
            frac = np.full(n, np.nan)
            bs = wr.get("backstop")
            if bs is not None:
                frac[np.asarray(bs[0], np.int64)] = np.asarray(bs[1], np.float64)
            todo = own_spl[np.isnan(frac[own_spl])]
            if len(todo):
                frac[todo] = self._backstop_frac(todo, eye[todo], view_dir[todo])
            d = frac[own_spl] * RAIM_FAR
            for w in SPLASH_W:
                R[own_spl, w, c("own splash risk")] = np.clip(1.0 - d / float(P_RADIUS[w]), 0.0, 1.0) * has[own_spl, w]
        return R
