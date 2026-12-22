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
  - (ex_3.0_3, DEVIATIONS.md 35) for a seat whose PREDICTS_ENEMY_RIGHT is on, every place of an enemy in view at another moment than he was seen
    (now, in half a second, when the rail can fire, at a shot's meeting) is one computation's, game/enemy_ahead.py; off, each sum below as it was;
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
from inputs_weapon_choice import READY_CAP, STACK_SCALE, box_dist, ready_seconds, would_kill  # noqa: E402,F401
from game_weapons import sg_pellets_landing  # noqa: E402
from enemy_ahead import Path, box_middle  # noqa: E402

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
     "lies, degrees / 15, clipped to 0..1 (1: no floor within reach); 0 for the other weapons or when not known. PREDICTS_ENEMY_RIGHT on: from "
     "his feet there down to the floor that holds him, so 0 on the ground at any distance"),
    ("floor point error left-right, coarse", "the rocket's only: degrees from his view to the floor point by him (the group 'rocket aim''s: "
     "under where he will be when the rocket gets there, or under the believed place of an unseen enemy), / 30, clipped"),
    ("floor point error left-right, fine", "the same / 2, clipped"),
    ("floor point error up-down, coarse", "the same, up-down, / 15, clipped"),
    ("floor point error up-down, fine", "the same / 2, clipped"),
    ("the floor point is known", "1: the rocket's floor point is made (he owns a loaded rocket launcher or holds it, or (3.0f S1) his "
     "SIDE_TABLES is on, and he sees the enemy, the line to the point clear or not, or believes him under 2.5 s ago with a clear line to the "
     "point); 0 otherwise and on every "
     "other weapon's row"),
    ("crosshair on the point", "1: the line along his view crosses the enemy's box at the aim point (an instant weapon: where he would be now; "
     "rocket, plasma: at the lead point; grenade: his view within the box's own angular size around the arc's view), and the enemy is "
     "inside the weapon's reach; 0 when the aim point is not known"),
    ("expected damage of a hit", "the damage a hit would deal at his distance / 100: the shotgun's pellets that land on a box at that "
     "distance aimed dead on (its spread, the game's own rule; 0 when the place is not known, or he does not own it while his "
     "SIDE_TABLES is off); every other weapon its damage a hit"),
    ("a hit would kill", "1: a hit of that expected damage would kill the enemy's believed stack by the game's armor rule (the group "
     "'weapon choice''s belief); 0 alone on the map"),
    ("own splash risk", "a splash weapon's only: 1 - the distance along his view to the wall or floor it meets / the splash's radius, "
     "clipped to 0..1 (0 beyond the radius); 0 and not known while he is dead; 0 for a weapon without splash, or one he does not own while his SIDE_TABLES is off"),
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
          "square seen from his bearing) and half height around the aim point, and the point is known and inside the reach"),
         # (ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2) the rocket launcher's only, 0 with another weapon: along the view after that move
         # (game/rocket_row.py rocket_after: the row's own computation of "rocket: along the crosshair", from the same eyes and sight)
         ("rocket after the turn: distance", "what a rocket fired along the view after that move does (the row's 'rocket: along the crosshair'): the "
          "distance from its burst to the enemy's box then / 120, clipped at 2, 0 on him; 0 when the enemy is not noticed in view"),
         ("rocket after the turn: damage", "the damage that rocket deals him / 100 (1 on him, else its splash); 0 behind a wall or not noticed in view"),
         ("rocket after the turn: own splash", "1 less the distance from his eye to that burst / 120, clipped to 0..1; 0 while he is dead"),
         ("rocket after the turn: what the spot is worth", "the row's 'rocket: what the spot under the crosshair is worth' along the view after that move: the "
          "enemy seen, or hidden and believed; 0 where the row's is not known"))
AFTER_COLUMNS = tuple(x[0] for x in AFTER)
AFTER_ROCKET = tuple(x for x in AFTER_COLUMNS if x.startswith("rocket after the turn: "))   # (the last four)
N_AFTER_AIM = len(AFTER) - len(AFTER_ROCKET)


def after_turn(raw, dyaw, dpitch, rocket=None):
    """(W-128) the trigger's facts after the turn: raw [seats, len(AIM_RAW)] the aim point's raw numbers of the weapon that will be in his
    hand (waim's row; or [seats, 9, len(AIM_RAW)] every weapon's, dyaw and dpitch then [seats, 1]), dyaw, dpitch [seats] how far his view
    will have moved (or has moved: game/weapon_readouts.py) when a shot leaves (game_hand.shot_view_change); (ex_3.0_3) rocket [seats, 4]
    the rocket's own facts along that view (rocket_row.rocket_after; None: 0, another weapon) -> [..., len(AFTER)] float32"""
    raw = np.asarray(raw, np.float64)
    ok = raw[..., 4] > 0.5
    yaw = (raw[..., 0] - np.asarray(dyaw, np.float64) + 180.0) % 360.0 - 180.0     # (wrapped: an aim point behind him stays behind him)
    pitch = raw[..., 1] - np.asarray(dpitch, np.float64)
    out = np.zeros(raw.shape[:-1] + (len(AFTER),), np.float32)
    out[..., :4] = np.stack([_clip(yaw / 30.0, -1, 1), _clip(yaw / 2.0, -1, 1), _clip(pitch / 15.0, -1, 1), _clip(pitch / 2.0, -1, 1)],
                            -1) * ok[..., None]
    out[..., 4] = ok & (np.abs(yaw) <= raw[..., 2]) & (np.abs(pitch) <= raw[..., 3])
    if rocket is not None:
        out[..., N_AFTER_AIM:] = rocket
    return out


def _err_cols(yaw_deg, pitch_deg):
    """the four error columns: left-right / 30 and / 2, up-down / 15 and / 2, each clipped to -1..1 (the lead's and the arc's scales)"""
    return _stack([_clip(yaw_deg / 30.0, -1, 1), _clip(yaw_deg / 2.0, -1, 1), _clip(pitch_deg / 15.0, -1, 1),
                   _clip(pitch_deg / 2.0, -1, 1)], 1)

# (3.0f S1) the columns added to each row for a seat whose SIDE_TABLES is on, kept beside wrows as wrows_add [seats, 9, len(ADD)]: the
# full table of a row is wrows's columns then these (COLUMNS + ADD_COLUMNS), its known flags wrows_known [seats, 9, WIDTH + len(ADD)]
HALF_S = 0.5            # seconds: "in half a second" (about a switch's 0.425 s)
FLOOR_SQUARE = 30.0     # the floor point's square's half side, units (G-10): within 30 units of the floor under him a rocket's splash on a
#                         player standing there deals at least 84 x (1 - 30 / 120) = 63 (the game's splash falls off to 0 at P_RADIUS 120)
ADD = (
    ("the enemy's distance in half a second against the reach",
     "the distance from his eye carried half a second by his own velocity to the enemy's place in half a second (seen: his seen place, "
     "as the group 'weapon choice' has it, carried by his velocity as he reads it over his sight delay and half a second more; unseen: "
     "the believed place itself, F.belief's, the rule's or the brain's as the belief's inputs read it: no velocity is believed) / the "
     "weapon's reach, clipped at 4; 0 when no place is known"),
    ("inside the reach in half a second", "1: that distance is within the weapon's reach (the grenade: and its arc reaches now)"),
    ("crosshair on the floor point's square",
     "the rocket's only: 1 when his view is within the floor point's square seen from his eye: a 60 x 60 unit square on the floor around "
     "the floor point (FLOOR_SQUARE 30: a rocket landing there splashes a player standing at the point for at least 63), its angular "
     "half width atan(30 / the flat distance), its half height half the difference of the depression angles to its near and far "
     "edges; 0 when the floor point is not known"),
    # (ex_3.0_2, docs/exploiters/ex_3.0_2.md section 1) the rail's flick inputs: the railgun's row only
    ("rail ready: aim error left-right, coarse",
     "the railgun's only: degrees from his view to where the enemy will be when the rail can fire (his seen place as his aim reads it, "
     "carried by the enemy's velocity as he reads it over how old the place is this frame and the seconds until the rail could fire: "
     "the reload left, or a switch to it, inputs_weapon_choice.ready_seconds as if he owned it; the group 'enemy''s lead code, _seen_now), "
     "left-right (left +), / 30, clipped; 0 when the aim point is not known"),
    ("rail ready: aim error left-right, fine", "the same / 2, clipped"),
    ("rail ready: aim error up-down, coarse", "the same, up-down (Quake's sign: + = down), / 15, clipped"),
    ("rail ready: aim error up-down, fine", "the same / 2, clipped"),
    ("rail ready: the target's half width",
     "the railgun's only: the enemy's box's half width seen from his eye at that place (its 30 x 30 square seen from his bearing to it), "
     "degrees / 2, clipped at 1"),
    ("rail ready: the target's half height", "the same, its half height (28, 20 crouched, about its middle), degrees / 2, clipped at 1"),
    ("rail ready: seconds until the enemy crosses the crosshair",
     "the railgun's only: with his view held still and the enemy at his velocity as he reads it from where he would be now (the instant "
     "aim point), the first time within CROSS_S (1 s), in frames of 25 ms, that his view falls inside the enemy's box's apparent half "
     "width and half height; seconds / 1; 1 when it does not within 1 s; 0 when he is on him now"),
    ("rail ready: how long that crossing lasts",
     "the railgun's only: how long his held view stays inside the box on that crossing (frames x 25 ms, within the 1 s), seconds / 0.25, "
     "clipped at 1 (one frame: a click; longer: a track); 0 when there is none"),
    # (ex_3.0_2, section 2) the out-of-sight inputs from the brain's prediction of where the enemy next appears (teacher/fill30f.py's
    # readout "next", handed to the game by the seat runner: brain_next_in), the railgun's and the rocket launcher's rows
    ("where he appears: aim error left-right, coarse",
     "the railgun's and the rocket launcher's: degrees from his view to the brain's predicted direction of where the enemy next comes "
     "into a clear line (the direction from his eye, in his facing at the brain's tick, turned to his view now: brain_next_errors, the "
     "same function the situation block's 'where he next appears' is made by), left-right, / 30, clipped; known while the enemy is out of "
     "his sight and the brain gives a direction"),
    ("where he appears: aim error left-right, fine", "the same / 2, clipped"),
    ("where he appears: aim error up-down, coarse", "the same, up-down, / 15, clipped"),
    ("where he appears: aim error up-down, fine", "the same / 2, clipped"),
    ("where he appears: floor point error left-right, coarse",
     "the rocket launcher's only: degrees from his view to the floor under the predicted entry point (the point at the brain's distance "
     "'his distance in half a second' along that direction from his eye; the floor straight under it, the rocket's believed floor point's "
     "one computation, rocket_floor_believed), left-right, / 30, clipped; known where that direction is known and the line from his eye "
     "to the floor point is clear"),
    ("where he appears: floor point error left-right, fine", "the same / 2, clipped"),
    ("where he appears: floor point error up-down, coarse", "the same, up-down, / 15, clipped"),
    ("where he appears: floor point error up-down, fine", "the same / 2, clipped"),
    ("where he appears: rocket flight time to the floor point",
     "the rocket launcher's only: the seconds a rocket fired now takes to that floor point (its distance / the rocket's speed), / 2, "
     "clipped at 1"),
    # (ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2; game/rocket_row.py) the rocket launcher's row only: the enemy where his aim sees
    # him (his seen place with its sight error and delay, his velocity as he reads it)
    ("rocket: along the crosshair, distance",
     "what a rocket fired now along his view does: flown frame by frame against the enemy's box on his path (his seen place carried by his seen "
     "velocity, falling when he is in the air, his sight error in it), it bursts on him where the two meet before the wall, else at the "
     "wall or floor the line meets: the distance from its burst to the enemy's box then (1.5 units wider, as the game's splash measures it), "
     "0 on him, / 120 (the splash radius), clipped at 2"),
    ("rocket: along the crosshair, damage",
     "the damage that rocket deals him, / 100: 1 on him; else the points of its splash by the game's rule (84 at no distance, falling to 0 at "
     "120; 0 where a wall shields him)"),
    ("rocket: aim error to the landing point left-right",
     "degrees from his view to where an enemy seen in the air lands (his seen place and velocity under gravity, followed along his arc to "
     "the floor or ledge it meets), left-right (left +), on a logarithmic scale: sign x log(1 + error / 2) / log(1 + 90 / 2), clipped at 1"),
    ("rocket: aim error to the landing point up-down", "the same, up-down (Quake's sign: + = down)"),
    ("rocket: seconds until he lands", "the seconds from now until that landing / 1, clipped at 1"),
    ("rocket: the air shot's margin",
     "the seconds until he lands less the flight of a rocket fired now to the meeting point, / 1, clipped to -1..1: above 0, the rocket "
     "meets him in the air"),
    ("rocket: his box at the meeting point, half width",
     "his box's half width seen from his eye at the meeting point (its 30 x 30 square seen from his bearing to it), degrees / 15, clipped at 1"),
    ("rocket: his box at the meeting point, half height", "the same, its half height (28, 20 when he is seen crouched), degrees / 15, clipped at 1"),
    ("rocket: a clear line to the meeting point", "1: a rocket fired now at the meeting point as his aim is told it (his sight error in it) gets there "
     "without meeting a wall"),
    ("rocket: launched by him",
     "the seconds since his own rocket's splash or hit last threw the enemy up (off the ground, or higher while in the air: at least 100 units a "
     "second above the upward speed he would have had), while the enemy is still seen in the air, as late as his eyes see it, / 0.5, clipped at "
     "1; 0: not launched by him"),
    ("rocket: how long it has been ready",
     "the seconds since the rocket launcher in his hand could first fire, / 0.8, clipped at 1; 0 while it reloads or is being raised"),
    ("rocket: the landing shot's margin",
     "the seconds until he lands less the flight of a rocket fired now to the landing point, / 1, clipped to -1..1: above 0, a rocket fired "
     "now bursts there before he lands; at 0, now"),
    ("rocket: a clear line to the landing point", "1: a rocket fired now at the landing point as his aim is told it (his sight error in it) bursts "
     "within 30 units of it: no wall before it, no flight over a ledge's edge"),
    # (ex_3.0_3, the card's S1 to S5; game/splash_spot.py: where the enemy can be when the rocket gets there, and what a burst is worth over those places)
    ("rocket: aim error to the splash spot left-right",
     "degrees from his view to the splash spot: the spot he can hit from his eye (floor, wall, ledge, ceiling, or the enemy himself) whose burst is worth "
     "most on average over the places the enemy can be when the rocket gets there (seen on the ground: he keeps going, stops, turns back, strafes to either "
     "side, jumps, by weight; seen in the air: his arc; hidden: the brain's place then and five around it as far off as it is unsure); left-right (left +), "
     "on the landing point's logarithmic scale"),
    ("rocket: aim error to the splash spot up-down", "the same, up-down (Quake's sign: + = down)"),
    ("rocket: what the splash spot is worth", "that average, points / 100: 100 where the rocket's line meets his box, else its splash by the game's rule (0 behind "
     "a wall), less 0.9 x his own splash; a spot whose splash would kill himself is never it"),
    ("rocket: flight time to the splash spot", "the seconds until a rocket fired now along that line bursts, on him or on the world, averaged over his places / 1, clipped at 1"),
    ("rocket: what the spot under the crosshair is worth", "the same average for the spot the line along his view meets now, points / 100, clipped to -1..1"),
)
RAIL_READY_COLS = tuple(x[0] for x in ADD if x[0].startswith("rail ready: "))
APPEAR_COLS = tuple(x[0] for x in ADD if x[0].startswith("where he appears: aim error"))
APPEAR_FLOOR_COLS = tuple(x[0] for x in ADD if x[0].startswith("where he appears: floor point") or x[0].endswith("to the floor point"))
EX302_COLS = RAIL_READY_COLS + APPEAR_COLS + APPEAR_FLOOR_COLS   # (ex_3.0_2) the 17 new columns, in ADD's order
EX303_COLS = tuple(x[0] for x in ADD if x[0].startswith("rocket: "))   # (ex_3.0_3) the rockets' 18 new columns, in ADD's order
ROCKET_SEEN = ("rocket: along the crosshair, distance", "rocket: along the crosshair, damage", "rocket: a clear line to the meeting point")
ROCKET_HAND = ("rocket: how long it has been ready",)        # (the other nine: the enemy noticed in view and in the air)
ROCKET_SPOT = ("rocket: aim error to the splash spot left-right", "rocket: aim error to the splash spot up-down", "rocket: what the splash spot is worth",
               "rocket: flight time to the splash spot")     # (known where some spot is worth more than 0)
ROCKET_PLACES = ("rocket: what the spot under the crosshair is worth",)     # (known where there are places of the enemy to value it by)


def rocket_rule(nm):
    """the known rule of one of the rockets' columns "rocket: ..." (rocket_row._wr_rockets gives the seats of each)"""
    return ("seen" if nm in ROCKET_SEEN else "hand" if nm in ROCKET_HAND else "spot" if nm in ROCKET_SPOT else "places" if nm in ROCKET_PLACES else "air")


FLAG_COLS = ("rocket: a clear line to the meeting point", "rocket: a clear line to the landing point")
CROSS_S = 1.0           # (ex_3.0_2) the crossing's horizon, seconds (the card's hand-set table)
CROSS_LEN_S = 0.25      # the crossing's length's scale, seconds
NEXT_FLIGHT_S = 2.0     # the rocket's flight time's scale to the predicted floor point, seconds
ADD_COLUMNS = tuple(x[0] for x in ADD)
ADD_IX = {nm: j for j, nm in enumerate(ADD_COLUMNS)}
TABLE_COLUMNS = COLUMNS + ADD_COLUMNS                        # the full row: wrows then wrows_add

# (3.0f S1) every column's known flag: what makes its value a reading (1) rather than nothing (0); a column that does not apply to a
# weapon (the floor under the meeting point on the railgun) is never known on its row
KNOWN_RULE = {
    "the enemy's distance against the reach": "the enemy's place known",
    "inside the reach": "the enemy's place known (the grenade, SEES_ENEMY_RIGHT on: or its arc reaches his place seen within 3 s)",
    "flight time to him now": "the aim point is known (rocket, plasma, grenade; never on an instant weapon)",
    "aim error left-right, coarse": "the aim point is known",
    "aim error left-right, fine": "the aim point is known",
    "aim error up-down, coarse": "the aim point is known",
    "aim error up-down, fine": "the aim point is known",
    "the floor under the meeting point": "the aim point is known (rocket, plasma only)",
    "floor point error left-right, coarse": "the floor point is known (rocket only)",
    "floor point error left-right, fine": "the floor point is known (rocket only)",
    "floor point error up-down, coarse": "the floor point is known (rocket only)",
    "floor point error up-down, fine": "the floor point is known (rocket only)",
    "crosshair on the point": "the aim point is known",
    "expected damage of a hit": "the shotgun: the enemy's place known; the others always",
    "a hit would kill": "an enemy on the map (not alone)",
    "own splash risk": "he is alive (rocket, grenade, plasma only)",
    "the enemy's distance in half a second against the reach": "the enemy's place known",
    "inside the reach in half a second": "the enemy's place known",
    "crosshair on the floor point's square": "the floor point is known (rocket only)",
    **{nm: "the aim point is known (railgun only)" for nm in ("rail ready: aim error left-right, coarse", "rail ready: aim error left-right, fine",
                                                         "rail ready: aim error up-down, coarse", "rail ready: aim error up-down, fine",
                                                         "rail ready: the target's half width", "rail ready: the target's half height",
                                                         "rail ready: seconds until the enemy crosses the crosshair",
                                                         "rail ready: how long that crossing lasts")},
    **{nm: "the enemy out of his sight (not noticed in view), he alive and not alone, and the brain's next-appearance direction given "
           "(railgun and rocket launcher only)" for nm in ("where he appears: aim error left-right, coarse",
                                                         "where he appears: aim error left-right, fine",
                                                         "where he appears: aim error up-down, coarse", "where he appears: aim error up-down, fine")},
    **{nm: "the direction known and the line from his eye to the floor point clear (rocket launcher only)"
       for nm in ("where he appears: floor point error left-right, coarse", "where he appears: floor point error left-right, fine",
                  "where he appears: floor point error up-down, coarse", "where he appears: floor point error up-down, fine",
                  "where he appears: rocket flight time to the floor point")},
    **{nm: {"seen": "the enemy noticed in view (rocket launcher only)", "hand": "the rocket launcher in his hand (rocket launcher only)",
            "air": "the enemy noticed in view and seen in the air (rocket launcher only)",
            "places": "he owns a loaded rocket launcher, and the enemy is noticed in view, or hidden, believed under 2.5 s ago and placed by the brain in this life "
                      "(rocket launcher only)",
            "spot": "the same, and some spot is worth more than 0 (rocket launcher only)"}[rocket_rule(nm)] for nm in EX303_COLS},
}


LIVE_UNITS = {
    "owned": ("flag", "own state"), "in hand": ("flag", "own state"), "seconds until it could fire": ("seconds / 2", "own state"),
    "ammo": ("share of a full load", "own state"), "the enemy's place known": ("flag", "sight or belief"),
    "the enemy's distance against the reach": ("share of the reach", "sight or belief"), "inside the reach": ("flag", "sight or belief"),
    "flight time to him now": ("seconds / 1.5", "sight"), "aim error left-right, coarse": ("degrees / 30", "sight"),
    "aim error left-right, fine": ("degrees / 2", "sight"), "aim error up-down, coarse": ("degrees / 15", "sight"),
    "aim error up-down, fine": ("degrees / 2", "sight"), "the aim point is known": ("flag", "sight"),
    "the floor under the meeting point": ("degrees / 15", "sight"), "floor point error left-right, coarse": ("degrees / 30", "sight or belief"),
    "floor point error left-right, fine": ("degrees / 2", "sight or belief"), "floor point error up-down, coarse": ("degrees / 15", "sight or belief"),
    "floor point error up-down, fine": ("degrees / 2", "sight or belief"), "the floor point is known": ("flag", "sight or belief"),
    "crosshair on the point": ("flag", "sight"), "expected damage of a hit": ("damage / 100", "sight or belief"),
    "a hit would kill": ("flag", "memory"), "own splash risk": ("share", "own sight"),
    "the enemy's distance in half a second against the reach": ("share of the reach", "sight or belief"),
    "inside the reach in half a second": ("flag", "sight or belief"), "crosshair on the floor point's square": ("flag", "sight or belief"),
    "rail ready: aim error left-right, coarse": ("degrees / 30", "sight"), "rail ready: aim error left-right, fine": ("degrees / 2", "sight"),
    "rail ready: aim error up-down, coarse": ("degrees / 15", "sight"), "rail ready: aim error up-down, fine": ("degrees / 2", "sight"),
    "rail ready: the target's half width": ("degrees / 2", "sight"), "rail ready: the target's half height": ("degrees / 2", "sight"),
    "rail ready: seconds until the enemy crosses the crosshair": ("seconds / 1", "sight"),
    "rail ready: how long that crossing lasts": ("seconds / 0.25", "sight"),
    "where he appears: aim error left-right, coarse": ("degrees / 30", "the brain"), "where he appears: aim error left-right, fine": ("degrees / 2", "the brain"),
    "where he appears: aim error up-down, coarse": ("degrees / 15", "the brain"), "where he appears: aim error up-down, fine": ("degrees / 2", "the brain"),
    "where he appears: floor point error left-right, coarse": ("degrees / 30", "the brain"),
    "where he appears: floor point error left-right, fine": ("degrees / 2", "the brain"),
    "where he appears: floor point error up-down, coarse": ("degrees / 15", "the brain"),
    "where he appears: floor point error up-down, fine": ("degrees / 2", "the brain"),
    "where he appears: rocket flight time to the floor point": ("seconds / 2", "the brain"),
    "rocket: along the crosshair, distance": ("units / 120", "sight"), "rocket: along the crosshair, damage": ("damage / 100", "sight"),
    "rocket: aim error to the landing point left-right": ("degrees, logarithmic", "sight"),
    "rocket: aim error to the landing point up-down": ("degrees, logarithmic", "sight"),
    "rocket: seconds until he lands": ("seconds / 1", "sight"), "rocket: the air shot's margin": ("seconds / 1", "sight"),
    "rocket: his box at the meeting point, half width": ("degrees / 15", "sight"),
    "rocket: his box at the meeting point, half height": ("degrees / 15", "sight"),
    "rocket: a clear line to the meeting point": ("flag", "sight"), "rocket: launched by him": ("seconds / 0.5", "sight"),
    "rocket: how long it has been ready": ("seconds / 0.8", "own state"), "rocket: the landing shot's margin": ("seconds / 1", "sight"),
    "rocket: a clear line to the landing point": ("flag", "sight"),
    "rocket: aim error to the splash spot left-right": ("degrees, logarithmic", "sight or the brain"),
    "rocket: aim error to the splash spot up-down": ("degrees, logarithmic", "sight or the brain"),
    "rocket: what the splash spot is worth": ("points / 100", "sight or the brain"), "rocket: flight time to the splash spot": ("seconds / 1", "sight or the brain"),
    "rocket: what the spot under the crosshair is worth": ("points / 100", "sight or the brain"),
}
ARRAYS = (("wrows", "[seats, 9, WIDTH] float32: his nine weapon rows (COLUMNS)"),
          ("wrows_add", "[seats, 9, len(ADD)] float32: the columns added for a seat whose SIDE_TABLES is on (ADD_COLUMNS); None while no "
           "seat's is on"),
          ("wrows_known", "[seats, 9, WIDTH + len(ADD)] float32: the known flag of every column of the full row (TABLE_COLUMNS)"),
          ("waim", "[seats, 9, len(AIM_RAW)] float32: each weapon's aim point's raw numbers (the rocket's: the body lead point)"),
          ("waim_floor", "[seats, len(AIM_RAW)] float32: the rocket's floor point's raw numbers, its square's half width and half height"))


def describe():
    """[(name, description, unit, source)] every column of the full row (wrows then wrows_add), in order (for SPEC); the known flag's rule
    in KNOWN_RULE"""
    out = [(f[0], f[1], "fixed", f[2]) for f in FIXED]
    out += [(nm, d) + LIVE_UNITS[nm] for nm, d in LIVE]
    out += [(nm, d) + LIVE_UNITS[nm] for nm, d in ADD]
    return out


def _known_flags(R, A, has, alive, on, fl_known=None, alone=None, next_ok=None, next_floor_ok=None, rocket=None, sees=None):
    """[seats, 9, WIDTH + len(ADD)] float32: the known flags of every column of the full row (KNOWN_RULE; every other column: 1).
    (ex_3.0_2) next_ok, next_floor_ok [seats] bool: the brain's next-appearance direction known, its floor point known (brain_next_rows).
    (ex_3.0_3) rocket: the rockets' columns' known seats by rule, {"seen", "air", "hand", "spot", "places": [seats] bool} (rocket_row._wr_rockets). sees [seats]: SEES_ENEMY_RIGHT: the grenade's "inside the reach" known wherever it reads 1"""
    n = R.shape[0]
    nx = np.zeros(n, bool) if next_ok is None else np.asarray(next_ok, bool)
    nf = np.zeros(n, bool) if next_floor_ok is None else np.asarray(next_floor_ok, bool)
    K = np.ones((n, NW, WIDTH + len(ADD)), np.float32)
    place = R[:, :, IX["the enemy's place known"]] > 0.5
    aim = R[:, :, IX["the aim point is known"]] > 0.5
    fl = np.zeros(n, bool) if fl_known is None else np.asarray(fl_known, bool)
    proj = np.array([W_KIND[w] == "proj" for w in range(NW)])
    for nm in TABLE_COLUMNS:
        j = TABLE_COLUMNS.index(nm)
        if nm in ("the enemy's distance against the reach", "inside the reach", "the enemy's distance in half a second against the reach",
                  "inside the reach in half a second"):
            K[:, :, j] = place
            if sees is not None and nm == "inside the reach":
                K[:, GL, j] = place[:, GL] | (np.asarray(sees, bool) & (R[:, GL, IX[nm]] > 0.5))
        elif nm in ("aim error left-right, coarse", "aim error left-right, fine", "aim error up-down, coarse", "aim error up-down, fine",
                    "crosshair on the point"):
            K[:, :, j] = aim
        elif nm == "flight time to him now":
            K[:, :, j] = aim & proj[None, :]
        elif nm == "the floor under the meeting point":
            K[:, :, j] = 0.0
            K[:, RL, j], K[:, PG, j] = aim[:, RL], aim[:, PG]
        elif nm.startswith("floor point error") or nm == "crosshair on the floor point's square":
            K[:, :, j] = 0.0
            K[:, RL, j] = fl
        elif nm == "expected damage of a hit":
            K[:, SG, j] = place[:, SG]
        elif nm == "a hit would kill":
            K[:, :, j] = 1.0 if alone is None else (~np.asarray(alone, bool))[:, None]
        elif nm == "own splash risk":
            K[:, :, j] = 0.0
            for w in SPLASH_W:
                K[:, w, j] = alive
        elif nm in RAIL_READY_COLS:                          # (ex_3.0_2) the rail's flick inputs: its row, where its aim point is known
            K[:, :, j] = 0.0
            K[:, RG, j] = aim[:, RG]
        elif nm in APPEAR_COLS:                              # (ex_3.0_2) the brain's direction: the rail's and the rockets' rows
            K[:, :, j] = 0.0
            K[:, RG, j] = K[:, RL, j] = nx
        elif nm in APPEAR_FLOOR_COLS:                        # (ex_3.0_2) its floor point: the rockets' row
            K[:, :, j] = 0.0
            K[:, RL, j] = nf
        elif nm in EX303_COLS:                               # (ex_3.0_3) the rockets' own inputs: their row
            K[:, :, j] = 0.0
            if rocket is not None:
                K[:, RL, j] = rocket[rocket_rule(nm)]
    return K


class GameWeaponRowsPart:
    """the weapon rows (see the module's note)"""

    def _wr_keep(self, key, value):
        """a value a group computed, kept for the weapon rows on this frame's scratch (observe() empties it before its groups)"""
        self.__dict__.setdefault("_wr", {})[key] = value

    def _weapon_rows(self, F):
        """[seats, 9, WIDTH] float32: every seat's nine weapon rows this frame (see the module's note); called by observe() after its
        groups, from what they kept (self._wr). Reads only; traces only what no group traced (the lead at another weapon's speed, the
        backstop of a seat the rocket aim did not trace). (3.0f S1) For a seat whose SIDE_TABLES is on, the aim point, the expected damage
        of a hit, "a hit would kill" and the own splash risk are made for a weapon he does not own too, and the rocket's floor point
        without the launcher in hand (rocket_floor_seen / rocket_floor_believed, the group's own computation); every seat whose SIDE_TABLES
        is on also gets the added columns (wrows_add, ADD), the floor point's square (waim_floor) and the known flags (wrows_known). Each
        extra seat is worked out in a call of its own, after the seats of before, so an owned weapon's numbers are those of before to the
        bit; a seat whose SIDE_TABLES is off reads exactly as before."""
        n = self.n
        wr = self.__dict__.get("_wr") or {}
        R = np.zeros((n, NW, WIDTH), np.float32)
        R[:, :, :N_FIXED] = FIXED_VALUES[None]
        c = lambda name: IX[name]                            # noqa: E731
        weapons = np.arange(NW)
        has = np.asarray(self.has[:n], bool)
        ammo = np.asarray(self.ammo[:n], np.float64)
        alive = np.asarray(self.hp[:n]) > 0
        on = np.asarray(self.seat("SIDE_TABLES"), bool)[:n]  # (3.0f S1) the side tables for this seat
        any_on = bool(on.any())
        T = dict(on=on) if any_on else None                  # (what the enemy rows and the situation block read again: _side_tables)
        # ---- his inventory and clocks
        R[:, :, c("owned")] = has
        R[:, :, c("in hand")] = np.asarray(self.weapon[:n])[:, None] == weapons[None, :]
        secs = ready_seconds(self.weapon, np.asarray(self.cool[:n], np.float64), self.fire_cd, self.has, self.ammo, tuple(range(NW)),
                             float(SWITCH), always=(G,))
        R[:, :, c("seconds until it could fire")] = np.minimum(np.where(np.isfinite(secs), secs, READY_CAP) / READY_CAP, 1.0)
        R[:, :, c("ammo")] = np.where(weapons[None, :] == G, 1.0, ammo / np.asarray(AMMO_MAX, np.float64)[None, :])
        # ---- the enemy's place, seen or believed (the group "weapon choice"'s)
        self.wr_seen = np.zeros(n, bool)                     # (the enemy noticed in view, he alive: read by game/weapon_readouts.py)
        self.waim = np.zeros((n, NW, len(AIM_RAW)), np.float32)   # (the aim point's raw numbers, for the trigger's facts after the turn)
        self.wr_now = np.zeros((n, 3), np.float32)
        self.wr_pitch0 = np.asarray(self.pitch[:n], np.float64).copy()   # (his pitch as the rows read it: game/weapon_readouts.py)
        if any_on:
            self.waim_floor = np.zeros((n, len(AIM_RAW)), np.float32)
            self.wrows_add = np.zeros((n, NW, len(ADD)), np.float32)
            self.wrows_known = np.zeros((n, NW, WIDTH + len(ADD)), np.float32)
        else:
            self.waim_floor = self.wrows_add = self.wrows_known = None
        if any_on:
            self.__dict__.setdefault("_wr", {})["tables"] = T
        pl = wr.get("place")
        if pl is None:                                       # (no group made it this frame: nothing of the enemy is known)
            if any_on:
                self.wrows_known[:, :, :] = _known_flags(R, None, has, alive, on)
            return R
        known, dist, alone = np.asarray(pl["known"], bool), np.asarray(pl["dist"], np.float64), np.asarray(pl["alone"], bool)
        R[:, :, c("the enemy's place known")] = known[:, None]
        R[:, :, c("the enemy's distance against the reach")] = np.minimum(dist[:, None] / REACH[None, :], RATIO_CAP) * known[:, None]
        inside = known[:, None] & (dist[:, None] <= REACH[None, :])                 # [n, 9] (the grenade's: set below, by its arc)
        to_box = np.asarray(wr.get("to_box", dist), np.float64)        # (SEES_ENEMY_RIGHT: a beam's, a blade's reach is to his box; off: dist itself)
        inside[:, list(INSTANT_W)] = known[:, None] & (to_box[:, None] <= REACH[None, list(INSTANT_W)])
        eye = np.asarray(F.eye[:n], np.float32)
        view_dir = np.asarray(F.view_dir[:n], np.float32)
        far_end = (eye + view_dir * np.float32(REACH_FAR)).astype(np.float32)
        duck = np.asarray(self._enemy_as_seen["duck"][:n], bool)
        top = np.where(duck, TOP_DUCK, TOP)
        half_h = np.where(duck, 20.0, 28.0)                  # (the box's half height about its middle: 4 above the origin standing)
        seen = np.asarray(F.visible, bool)[:n] & alive & ~alone
        self.wr_seen = seen.copy()
        on_pt = np.zeros((n, NW), bool)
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
            right = np.nonzero(seen & self.predicts(np.arange(n)))[0]
            if len(right):
                now = np.array(now)
                now[right] = self.enemy_ahead(F, right, 0.0)
            self.wr_now = np.where(seen[:, None], np.asarray(now, np.float32), np.float32(0.0))   # (the instant weapons' aim point: where
            #                                              he would be now; 0 where he does not see, as on a frame nobody sees: 3.0g G1a)
            yaw_rad, pitch_rad = self._aim_rad(F, now)
            yaw_deg = np.degrees((np.asarray(yaw_rad)[:n] + np.pi) % (2 * np.pi) - np.pi)
            pitch_deg = np.degrees(np.asarray(pitch_rad)[:n])
            if len(right):                                   # (to the middle of the box he has: crouched, 4 below his origin)
                yaw_deg[right], pitch_deg[right] = self.turn_to(F, right, now[right] + self._middle_up(right), self._shot_eye(F, right))
            err = _err_cols(yaw_deg, pitch_deg) * seen[:, None] + 0.0   # (3.0g G1a: + 0, never -0 where not seen: a match's rows the
            #                                              same to the bit whatever the other matches see)
            eye_i, far_i = eye, far_end
            if len(right):                                   # (from where his eye is when the shot leaves)
                eye_i, far_i = eye.copy(), far_end.copy()
                moved = (self._shot_eye(F, right) - eye[right]).astype(np.float32)
                eye_i[right], far_i[right] = eye[right] + moved, far_end[right] + moved
            on_i = self._seg_box(eye_i, far_i, np.asarray(now, np.float32), top) & seen
            mid_up = np.tile(np.array([0, 0, 4.0]), (n, 1))
            mid_up[right] = self._middle_up(right)
            pd = np.linalg.norm(np.asarray(now, np.float64) + mid_up - eye_i, axis=1)
            all_ = np.arange(n)
            for w in INSTANT_W:
                R[:, w, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = err
                R[:, w, c("the aim point is known")] = seen
                on_pt[:, w] = on_i
                keep_raw(all_, w, yaw_deg * seen + 0.0, pitch_deg * seen + 0.0, pd, seen & inside[:, w])
                raw[~seen, w, 2:4] = 0.0                     # (3.0g G1a: a seat that does not see keeps the zeros of a frame nobody sees)

        # ---- the rocket and the plasma gun: the lead at each one's own speed (the group "lead"'s computation)
        def lead_rows(who, w):
            L = self._lead(F, np.full(n, w), who)
            cols = self._lead_cols(L)
            R[who, w, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = cols[:, :4]
            R[who, w, c("flight time to him now")] = cols[:, 4]
            R[who, w, c("the floor under the meeting point")] = cols[:, 5]
            right = np.nonzero(self.predicts(who))[0]
            if len(right):                                   # (PREDICTS_ENEMY_RIGHT: from his feet, so 0 on the ground at every distance)
                R[who[right], w, c("the floor under the meeting point")] = self._feet_above_floor(F, who[right], w)
            R[who, w, c("the aim point is known")] = 1.0
            on_pt[who, w] = self._seg_box(eye[who], far_end[who], L["place"], top[who])
            keep_raw(who, w, L["yaw_off_deg"], L["pitch_off_deg"], np.linalg.norm(np.asarray(L["meet"], np.float64) - eye[who], axis=1),
                     inside[who, w])
        for w in (RL, PG):
            who = np.nonzero(has[:, w] & seen)[0]
            if len(who):
                lead_rows(who, w)
            if any_on:                                       # (3.0f S1) a weapon he does not own: its own call, after the owned
                extra = np.nonzero(on & ~has[:, w] & seen)[0]
                if len(extra):
                    lead_rows(extra, w)
        # ---- the grenade: its arc (the group "grenade arc"'s computation)
        gl_on = (has[:, GL] | on) & alive & ~alone & (np.asarray(F.visible, bool)[:n] | (np.asarray(F.since_seen)[:n] < GL_KNOWN))
        if gl_on.any():
            A = wr.get("grenade") or self._grenade_aim(F)
            reach_gl = gl_on & (np.asarray(A["discriminant"])[:n] >= 0.0)
            cols = self._grenade_cols(A)[:n]
            R[:, GL, c("aim error left-right, coarse"):c("aim error up-down, fine") + 1] = cols[:, :4] * reach_gl[:, None] + 0.0
            R[:, GL, c("flight time to him now")] = cols[:, 4] * reach_gl + 0.0
            R[:, GL, c("the aim point is known")] = reach_gl
            inside[:, GL] = reach_gl
            tdist = np.asarray(A["target_dist"], np.float64)[:n] + 1e-6
            on_pt[:, GL] = reach_gl & (np.abs(A["yaw_off_deg"][:n]) <= np.degrees(np.arctan2(15.0, tdist))) & (
                np.abs(A["pitch_off_deg"][:n]) <= np.degrees(np.arctan2(half_h, tdist)))
            g_ = np.nonzero(reach_gl)[0]
            keep_raw(g_, GL, np.asarray(A["yaw_off_deg"])[g_], np.asarray(A["pitch_off_deg"])[g_], tdist[g_], True)
            g_ = g_[self.predicts(g_)]                       # (PREDICTS_ENEMY_RIGHT: by his box's own half width from there, as after the turn)
            on_pt[g_, GL] = (np.abs(raw[g_, GL, 0]) <= raw[g_, GL, 2]) & (np.abs(raw[g_, GL, 1]) <= raw[g_, GL, 3])
        else:
            inside[:, GL] = False
        R[:, :, c("inside the reach")] = inside
        R[:, :, c("crosshair on the point")] = on_pt & inside
        # ---- the rocket's floor point by him (the group "rocket aim"'s; 3.0f S1: off hand by its own computation, for a seat whose
        # SIDE_TABLES is on, game_inputs_belief.rocket_floor_seen / rocket_floor_believed)
        fl = wr.get("rl floor")
        fl_deg, fl_made, fl_point = np.zeros((n, 2)), np.zeros(n, bool), np.zeros((n, 3))
        if fl is not None:
            fl_deg, fl_made = np.asarray(fl[0], np.float64)[:n].copy(), np.asarray(fl[1], bool)[:n].copy()
            if wr.get("rl floor point") is not None:
                fl_point = np.asarray(wr["rl floor point"], np.float64)[:n].copy()
        if any_on:
            self._rl_floor_off_hand(F, on & alive & ~alone & ~fl_made, seen, eye, fl_deg, fl_made, fl_point)
        made = fl_made & (has[:, RL] | on) & alive
        if made.any() or fl is not None:
            R[:, RL, c("floor point error left-right, coarse"):c("floor point error up-down, fine") + 1] = _err_cols(
                fl_deg[:, 0], fl_deg[:, 1]) * made[:, None] + 0.0   # (+ 0: never -0, whatever the other matches)
            R[:, RL, c("the floor point is known")] = made
        # ---- the expected damage of a hit, and whether it would kill (the believed stack: the group "weapon choice"'s)
        dmg = np.repeat(np.asarray(W_DMG, np.float64)[None, :], n, 0)
        sg = np.nonzero((has[:, SG] | on) & known)[0]
        dmg[:, SG] = 0.0
        if len(sg):
            duck_v = np.asarray(self._enemy_as_seen["duck"][:n], bool) & np.asarray(F.visible, bool)[:n]
            place, sg_eye = np.array(pl["place"], np.float64), np.array(eye, np.float64)
            right = np.nonzero(seen & self.predicts(np.arange(n)))[0]
            if len(right):                                   # (PREDICTS_ENEMY_RIGHT: where he is when the blast leaves, from where it leaves)
                place[right], sg_eye[right] = self.wr_now[right], self._shot_eye(F, right)
            for s in sg:                                     # (the blast's own rule, seat by seat: game_weapons.sg_pellets_landing)
                dz, hh = (-4.0, 20.0) if duck_v[s] else (4.0, 28.0)
                d = float(np.linalg.norm(place[s] + np.array([0.0, 0.0, dz]) - sg_eye[s])) + 1e-6
                dmg[s, SG] = W_DMG[SG] * sg_pellets_landing(d, hh, 0.0, 0.0)
        R[:, :, c("expected damage of a hit")] = dmg / 100.0
        st = wr.get("stack")
        if st is not None:
            health, armor = st
            kill = would_kill(np.asarray(health, np.float64)[:n, None], np.asarray(armor, np.float64)[:n, None], dmg, float(ARMOR_ABSORB))
            R[:, :, c("a hit would kill")] = kill & (dmg > 0) & ~alone[:, None]
        # ---- his own splash: the wall or floor along his view, against each splash weapon's radius
        own_spl = np.nonzero((has[:, list(SPLASH_W)].any(1) | on) & alive)[0]
        if len(own_spl):
            frac = np.full(n, np.nan)
            bs = wr.get("backstop")
            if bs is not None:
                frac[np.asarray(bs[0], np.int64)] = np.asarray(bs[1], np.float64)
            owns = has[:, list(SPLASH_W)].any(1)
            todo = own_spl[np.isnan(frac[own_spl]) & owns[own_spl]]
            if len(todo):
                frac[todo] = self._backstop_frac(todo, eye[todo], view_dir[todo])
            todo = own_spl[np.isnan(frac[own_spl])]          # (3.0f S1: a seat whose SIDE_TABLES is on and owns none: its own call)
            if len(todo):
                frac[todo] = self._backstop_frac(todo, eye[todo], view_dir[todo])
            d = frac[own_spl] * RAIM_FAR
            for w in SPLASH_W:
                R[own_spl, w, c("own splash risk")] = np.clip(1.0 - d / float(P_RADIUS[w]), 0.0, 1.0) * (has[own_spl, w] | on[own_spl])
        if any_on:
            self._wr_tables(F, R, T, on, has, alive, known, dist, alone, pl, eye, view_dir, fl_point, made, fl_deg)
        return R

    def _shot_eye(self, F, seats):
        """[k, 3] where the eye of each of `seats` is when a shot fired now leaves: after the first of the frame's three moves (as rocket_flight.
        muzzle_of), by his own speed"""
        return np.asarray(F.eye, np.float64)[seats] + np.asarray(F.vel, np.float64)[seats] * (DT / 3.0)

    def _feet_above_floor(self, F, seats, w):
        """[k] how far the floor under the enemy lies below his feet where a shot of weapon w fired now meets him, as an angle from the eyes of each
        of `seats`, degrees / 15, clipped to 0 .. 1: 0 on the ground, 1 no floor within 1,024 units"""
        M = self.shot_meets(F, seats, w)
        to = M["place"] - np.asarray(F.eye, np.float64)[seats]
        flat, feet = np.hypot(to[:, 0], to[:, 1]) + 1e-6, to[:, 2] + float(MINS[2])
        above = np.maximum(M["place"][:, 2] + float(MINS[2]) - M["floor_z"], 0.0)
        above = np.where(above <= 1.0, 0.0, above)           # (the engine's hair above the ground; a slope's corner)
        deg = np.degrees(np.arctan2(feet, flat) - np.arctan2(feet - above, flat))
        return np.where(M["floor_found"], np.clip(deg / 15.0, 0.0, 1.0), 1.0)

    def _middle_up(self, seats):
        """[k, 3] from the origin of the enemy each of `seats` sees up to the middle of his box (crouched as seen: 4 below it)"""
        up = np.zeros((len(seats), 3))
        up[:, 2] = box_middle(np.asarray(self._enemy_as_seen["duck"], bool)[seats])
        return up

    def _rl_floor_off_hand(self, F, want, seen, eye, fl_deg, fl_made, fl_point):
        """(3.0f S1) the rocket's floor point for the seats `want` (SIDE_TABLES on, alive, not made by the group this frame), by the
        group's own computation: an enemy noticed in view by rocket_floor_seen; an unseen one believed under 2.5 s ago (the group's
        belief: _bel_src "splash24" and v02_bt_now, its reading counters put back as they were) by rocket_floor_believed where the line to
        the point is clear. Fills fl_deg, fl_made, fl_point in place"""
        n = self.n
        s_ = np.nonzero(want & seen)[0]
        if len(s_):
            P = self.rocket_floor_seen(F, s_, eye[s_].astype(np.float32), np.asarray(F.known, np.float32)[s_])
            fl_deg[s_, 0], fl_deg[s_, 1], fl_made[s_], fl_point[s_] = P["yaw_off_deg"], P["pitch_off_deg"], True, P["floor_point"]
        u_ = np.nonzero(want & ~np.asarray(F.visible, bool)[:n])[0]
        if not len(u_):
            return
        brain_read = self.stats.get("brain_read")            # (its reading of the belief counts no reader: the counters as without it)
        brain_read = None if brain_read is None else np.copy(brain_read)
        bel_src, bel_src_ok = self._bel_src("splash24", u_)
        if brain_read is not None:
            self.stats["brain_read"] = brain_read
        else:
            self.stats.pop("brain_read", None)
        bel_ok = np.asarray(bel_src_ok if bel_src_ok is not None else np.zeros(n, bool), bool)
        age_s = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0, np.float32)), np.float32)
        u_ = u_[bel_ok[u_] & (age_s[u_] < 2.5)]
        if not len(u_):
            return
        believed = np.asarray(self.v02_bel if bel_src is None else bel_src, np.float32)[u_]
        P = self.rocket_floor_believed(F, u_, eye[u_].astype(np.float32), believed)
        cl = np.nonzero(P["clear"] > 0.5)[0]
        if len(cl):
            k = u_[cl]
            fl_deg[k, 0], fl_deg[k, 1], fl_made[k], fl_point[k] = P["yaw_off_deg"], P["pitch_off_deg"], True, P["floor_point"][cl]

    def _wr_tables(self, F, R, T, on, has, alive, known, dist, alone, pl, eye, view_dir, fl_point, fl_made, fl_deg):
        """(3.0f S1) the added columns (ADD), the floor point's square (waim_floor) and the known flags of every column (wrows_known) for
        the seats whose SIDE_TABLES is on; what the enemy rows and the situation block read again kept in T"""
        n = self.n
        place = np.asarray(pl["place"], np.float64)
        vis = np.asarray(F.visible, bool)[:n]
        # the enemy's place in half a second: seen, his seen place (as old as his sight delay) carried by his velocity as he reads it
        # (F.enemy_vel) over that delay and half a second more (as the instant weapons' aim point carries it over the delay, W-128); unseen,
        # the believed place itself (the group "weapon choice"'s, F.belief: no velocity is believed); his own eye carried half a second by
        # his own velocity
        carry_s = HALF_S + np.asarray(self.sight_delay_frames, np.float64)[:n] * DT
        place_half = place + np.where(vis[:, None], carry_s[:, None] * np.asarray(F.enemy_vel, np.float64)[:n], 0.0)
        eye_half = np.asarray(eye, np.float64) + HALF_S * np.asarray(F.vel, np.float64)[:n]
        # (ex_3.0_3, DEVIATIONS.md 35) PREDICTS_ENEMY_RIGHT on: the enemy on his path (gravity, floors, walls), and his own eye on his own the same way
        right = on & alive & known & self.predicts(np.arange(n))
        for s in np.nonzero(right)[0]:
            if vis[s]:
                place_half[s] = self.enemy_ahead(F, [s], HALF_S, aim=False)[0]
            body = np.asarray(F.pos[s], np.float64)
            eye_half[s] = eye[s] + Path(self.w, body, F.vel[s], not F.ground[s] > 0.5, self.duck[s]).at(HALF_S) - body
        dist_half = np.linalg.norm(place_half - eye_half, axis=1)
        A = self.wrows_add
        A[:, :, ADD_IX["the enemy's distance in half a second against the reach"]] = np.minimum(
            dist_half[:, None] / REACH[None, :], RATIO_CAP) * known[:, None]
        box_half = dist_half.copy()                          # (SEES_ENEMY_RIGHT: to his box, as "inside the reach")
        low = np.nonzero(on & alive & known & self.sees_right(np.arange(n)))[0]
        if len(low):
            box_half[low] = box_dist(eye_half[low], place_half[low], np.asarray(self._enemy_as_seen["duck"], bool)[low] & vis[low])
        inside_half = known[:, None] & (dist_half[:, None] <= REACH[None, :])
        inside_half[:, list(INSTANT_W)] = known[:, None] & (box_half[:, None] <= REACH[None, list(INSTANT_W)])
        inside_half[:, GL] = inside_half[:, GL] & (R[:, GL, IX["inside the reach"]] > 0.5)    # (the grenade: its arc reaches now)
        A[:, :, ADD_IX["inside the reach in half a second"]] = inside_half
        # the floor point's square (G-10): a 60 x 60 unit square on the floor around the floor point, seen from his eye
        fl_known = fl_made & (np.asarray(R[:, RL, IX["the floor point is known"]]) > 0.5)
        to_pt = fl_point - np.asarray(eye, np.float64)
        flat = np.hypot(to_pt[:, 0], to_pt[:, 1]) + 1e-6
        half_w = np.degrees(np.arctan2(FLOOR_SQUARE, flat))
        near_dep = np.degrees(np.arctan2(-to_pt[:, 2], np.maximum(flat - FLOOR_SQUARE, 1.0)))
        far_dep = np.degrees(np.arctan2(-to_pt[:, 2], flat + FLOOR_SQUARE))
        half_h = np.abs(near_dep - far_dep) / 2.0
        W = self.waim_floor
        W[:, 0], W[:, 1] = fl_deg[:, 0] * fl_known, fl_deg[:, 1] * fl_known
        W[:, 2], W[:, 3], W[:, 4] = half_w * fl_known, half_h * fl_known, fl_known
        A[:, RL, ADD_IX["crosshair on the floor point's square"]] = fl_known & (np.abs(fl_deg[:, 0]) <= half_w) & (np.abs(fl_deg[:, 1]) <= half_h)
        self._wr_rail_ready(F, A, on & (R[:, RG, AIM_KNOWN] > 0.5), eye)               # (ex_3.0_2) the rail's flick inputs
        next_ok, next_floor_ok = self._wr_next(F, A, on & alive & ~alone & ~vis, eye)  # (ex_3.0_2) the out-of-sight inputs
        rocket = self._wr_rockets(F, A, on, vis & alive & ~alone)                      # (ex_3.0_3) the rockets' own inputs
        self.wrows_known[:] = _known_flags(R, A, has, alive, on, fl_known, alone, next_ok, next_floor_ok, rocket, self.sees_right(np.arange(n)))
        if self.training_books:                              # (W-243: counters of the trainer's readouts)
            self._col_stats("ex302_cols", EX302_COLS, A, on & alive)
            self._col_stats("ex303_cols", EX303_COLS, A, on & alive)
        off = ~on
        self.wrows_add[off] = 0.0
        self.wrows_known[off] = 0.0
        self.waim_floor[off] = 0.0
        T.update(place=place, known=known, dist=dist, alone=alone, place_half=place_half, eye_half=eye_half, dist_half=dist_half,
                 seen=vis & alive & ~alone)

    # ---- (ex_3.0_2, docs/exploiters/ex_3.0_2.md sections 1 and 2) the rail's flick inputs and the out-of-sight inputs

    def _wr_rail_ready(self, F, A, who, eye):
        """the railgun row's "rail ready: ..." columns (A1 to A8) for the seats `who` (side tables on, the rail's aim point known: the
        enemy noticed in view, he alive), written into A (wrows_add) in place"""
        n = self.n
        s_ = np.nonzero(np.asarray(who, bool)[:n])[0]
        if not len(s_):
            return
        yes = np.ones((n, NW), bool)
        ready = ready_seconds(self.weapon, np.asarray(self.cool[:n], np.float64), self.fire_cd, yes, np.ones((n, NW)), (RG,),
                              float(SWITCH))[:, 0]           # (the seconds until the rail could fire, as if he owned it with ammo)
        delay = np.asarray(self.sight_delay_frames, np.float64)[:n] + ready / DT
        point = np.asarray(self._seen_now(F, np.float64(1.0), delay)[:n], np.float64)   # (the group "enemy"'s lead code, over the delay
        #                                                     and the seconds until ready: where he will be when the rail can fire)
        right = s_[self.predicts(s_)]
        mid_up = np.tile(np.array([0.0, 0.0, 4.0]), (n, 1))
        if len(right):                                       # (ex_3.0_3, DEVIATIONS.md 35: the enemy's path, game/enemy_ahead.py)
            point[right], mid_up[right] = self.enemy_ahead(F, right, ready[right]), self._middle_up(right)
        yaw_rad, pitch_rad = self._aim_rad(F, point.astype(np.float32))
        yaw_deg = np.degrees((np.asarray(yaw_rad, np.float64)[:n] + np.pi) % (2 * np.pi) - np.pi)
        pitch_deg = np.degrees(np.asarray(pitch_rad, np.float64)[:n])
        if len(right):
            yaw_deg[right], pitch_deg[right] = self.turn_to(F, right, point[right] + mid_up[right], self._shot_eye(F, right))
        j0 = ADD_IX["rail ready: aim error left-right, coarse"]
        A[s_, RG, j0:j0 + 4] = _err_cols(yaw_deg[s_], pitch_deg[s_])
        duck = np.asarray(self._enemy_as_seen["duck"][:n], bool)
        hh_units = np.where(duck, 20.0, 28.0)
        yaw_view = np.asarray(F.yaw, np.float64)[:n]
        half_w, half_h = _box_half_deg(yaw_view + np.radians(yaw_deg), point + mid_up - np.asarray(eye, np.float64)[:n], hh_units)
        A[s_, RG, ADD_IX["rail ready: the target's half width"]] = np.minimum(half_w[s_] / 2.0, 1.0)
        A[s_, RG, ADD_IX["rail ready: the target's half height"]] = np.minimum(half_h[s_] / 2.0, 1.0)
        # the crossing: his view held still, the enemy from where he would be now (wr_now) at his velocity as he reads it
        ways = straight_on(np.asarray(self.wr_now, np.float64)[s_], np.asarray(F.enemy_vel, np.float64)[:n][s_],
                           np.asarray(self._enemy_as_seen["air"], bool)[:n][s_])
        for j in np.nonzero(self.predicts(s_))[0]:           # (... on his path)
            ways[j] = self.enemy_ahead(F, np.full(len(CROSS_T), s_[j]), CROSS_T)
        first, length = crossing(ways + mid_up[s_][:, None, :], np.asarray(eye, np.float64)[:n][s_], yaw_view[s_],
                                 np.asarray(F.pitch, np.float64)[:n][s_], hh_units[s_])
        A[s_, RG, ADD_IX["rail ready: seconds until the enemy crosses the crosshair"]] = first / CROSS_S
        A[s_, RG, ADD_IX["rail ready: how long that crossing lasts"]] = np.minimum(length / CROSS_LEN_S, 1.0)

    def _col_stats(self, key, names, A, who):
        """(ex_3.0_2, the card's "shown wrong if": the new columns' scales and the crossing's horizon; ex_3.0_3) stats[key] [3, len(names)],
        the seats a network plays (script 0) with side tables, alive: by column of `names`, the known seat-rows, of them those at the
        clip (|value| >= 1; the splash distance's 2; a yes or no: never), and of them (A7 only) those at "none" (1). Read only"""
        n = self.n
        w_ = np.asarray(who, bool)[:n] & (np.asarray(self.script[:n]) == 0)
        if not w_.any():
            return
        st = self.stats.get(key)
        if st is None:
            st = self.stats[key] = np.zeros((3, len(names)))
        K = self.wrows_known[w_][:, :, WIDTH:]
        V = A[w_]
        for j, nm in enumerate(names):
            c = ADD_IX[nm]
            k_ = K[:, :, c] > 0.5
            st[0, j] += float(k_.sum())
            if nm not in FLAG_COLS:
                st[1, j] += float((k_ & (np.abs(V[:, :, c]) >= (2.0 if nm == ROCKET_SEEN[0] else 1.0))).sum())
            if nm == "rail ready: seconds until the enemy crosses the crosshair":
                st[2, j] += float((k_ & (V[:, :, c] >= 1.0)).sum())

    def brain_next_in(self, ans):
        """(ex_3.0_2) the brain's answer of where the enemy next appears, as the seat runner holds it from the brain's last tick
        (teacher/seat30f.py SeatRunner.next_answer), handed to the game by the driver after the network's step (the trainer's worker with
        the actions, the checks' and the server's player, checks/torch_seats.py): d [n, 3] the readout's direction (forward, left, up in his
        facing at the tick; any length), yaw_tick [n] his yaw then (degrees), dist [n] the brain's distance in half a second (thousands of
        units), known [n]; (ex_3.0_3) now [n, 3], half [n, 3] its place for the enemy at the tick and half a second after it (the map's units), sd [n, 2] its
        spread across of both (units), age [n] frames since the tick. None: nothing known. Read by the next observe() (the weapon rows' "where he
        appears" columns, game/splash_spot.py's hidden places), one frame later; a life's start (_fresh) forgets it"""
        n = self.n
        if ans is None:
            self.bn_known = np.zeros(n, bool)
            return
        self.bn_d = np.asarray(ans["d"], np.float64)[:n].copy()
        self.bn_yaw = np.asarray(ans["yaw_tick"], np.float64)[:n].copy()
        self.bn_dist = np.asarray(ans["dist"], np.float64)[:n].copy()
        self.bn_known = np.asarray(ans["known"], bool)[:n].copy()
        self.bn_now, self.bn_half, self.bn_sd = (np.asarray(ans[k], np.float64)[:n].copy() for k in ("now", "half", "sd"))
        self.bn_age = (np.asarray(ans["age"], np.float64)[:n] + 1.0) * DT    # (seconds since the tick, on the frame that reads it)

    def brain_next_forget(self, i):
        """(ex_3.0_2) seat i begins a life (_fresh): the brain's answer of where the enemy next appears is not known in it"""
        k = getattr(self, "bn_known", None)
        if k is not None:
            k[i] = False

    def _wr_next(self, F, A, who, eye):
        """the "where he appears: ..." columns (B1 to B9) for the seats `who` (side tables on, he alive, not alone, the enemy not noticed
        in view) whose brain gives a direction (brain_next_in), written into A in place -> (next_ok, next_floor_ok) [n] bool"""
        n = self.n
        ok = np.zeros(n, bool)
        fok = np.zeros(n, bool)
        kn = getattr(self, "bn_known", None)
        if kn is None:
            return ok, fok
        yaw_now = ((np.asarray(self.yaw[:n], np.float64) + 180.0) % 360.0 - 180.0).astype(np.float32)   # (his view as the truth row and
        pitch_now = np.asarray(self.pitch[:n]).astype(np.float32)                                          # the seat runner read it)
        d_ok, turn, pit, u_world = brain_next_errors(self.bn_d, self.bn_yaw, yaw_now, pitch_now)
        ok = np.asarray(who, bool)[:n] & np.asarray(kn, bool)[:n] & d_ok
        s_ = np.nonzero(ok)[0]
        if not len(s_):
            return ok, fok
        for w in (RG, RL):
            j0 = ADD_IX["where he appears: aim error left-right, coarse"]
            A[s_, w, j0:j0 + 4] = _err_cols(turn[s_], pit[s_])
        e_ = np.asarray(eye, np.float64)[:n][s_]
        entry = (e_ + u_world[s_] * (self.bn_dist[s_] * 1000.0)[:, None]).astype(np.float32)
        P = self.rocket_floor_believed(F, s_, e_.astype(np.float32), entry)   # (the rocket's believed floor point's one computation)
        cl = np.asarray(P["clear"], np.float64) > 0.5
        if cl.any():
            k_ = s_[cl]
            j0 = ADD_IX["where he appears: floor point error left-right, coarse"]
            A[k_, RL, j0:j0 + 4] = _err_cols(np.asarray(P["yaw_off_deg"], np.float64), np.asarray(P["pitch_off_deg"], np.float64))
            fl_s = np.linalg.norm(np.asarray(P["floor_point"], np.float64)[cl] - e_[cl], axis=1) / float(P_SPEED[RL])
            A[k_, RL, ADD_IX["where he appears: rocket flight time to the floor point"]] = np.minimum(fl_s / NEXT_FLIGHT_S, 1.0)
            fok[k_] = True
        return ok, fok


def brain_next_errors(d, yaw_tick, yaw_now, pitch_now):
    """(ex_3.0_2) the brain's next-appearance direction d [n, 3] (forward, left, up in his facing at the tick yaw_tick [n], degrees; any
    length) as an error from his view now (yaw_now, pitch_now [n] degrees) -> (ok [n]: a direction given (length above 1e-6), turn [n]
    degrees (left +, wrapped to -180..180), pitch [n] degrees (Quake's sign: + = down), u_world [n, 3] the unit direction in the map's
    axes). The one computation of it: teacher/fill30f.py fills the situation block's "where he next appears" from it (/ 180, / 90), the
    weapon rows' "where he appears" columns read it at the aim's scales"""
    d = np.asarray(d, np.float64)
    nd = np.linalg.norm(d, axis=1)
    ok = nd > 1e-6
    u = d / np.maximum(nd, 1e-6)[:, None]
    yaw_w = np.asarray(yaw_tick, np.float64) + np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    turn = ((yaw_w - np.asarray(yaw_now, np.float64) + 180.0) % 360.0) - 180.0
    pit = -np.degrees(np.arctan2(u[:, 2], np.hypot(u[:, 0], u[:, 1]))) - np.asarray(pitch_now, np.float64)
    h = np.hypot(u[:, 0], u[:, 1])
    yr = np.radians(yaw_w)
    u_world = np.stack([h * np.cos(yr), h * np.sin(yr), u[:, 2]], 1)
    return ok, turn, pit, u_world


def _box_half_deg(bearing_rad, to_mid, half_h_units):
    """the enemy's box's apparent half width and half height, degrees: its 30 x 30 square seen from the bearing (radians) to it (15 x
    (|cos| + |sin|) units), its half height in units, at the distance of to_mid [n, 3] (from his eye to its middle): keep_raw's rule"""
    dist = np.linalg.norm(np.asarray(to_mid, np.float64), axis=1) + 1e-6
    hw = 15.0 * (np.abs(np.cos(bearing_rad)) + np.abs(np.sin(bearing_rad)))
    return np.degrees(np.arctan2(hw, dist)), np.degrees(np.arctan2(np.asarray(half_h_units, np.float64), dist))


CROSS_T = np.arange(int(round(CROSS_S / DT)) + 1) * DT         # seconds from now: the frames the crossing looks at


def straight_on(p0, vel, air):
    """[k, len(CROSS_T), 3] the enemy from p0 [k, 3] (his origin) at vel [k, 3] on every frame of CROSS_T: gravity while in the air; never below his
    start on the ground (the crossing of a seat whose PREDICTS_ENEMY_RIGHT is off)"""
    p0, t = np.asarray(p0, np.float64), CROSS_T
    pos = p0[:, None, :] + np.asarray(vel, np.float64)[:, None, :] * t[None, :, None]
    pos[:, :, 2] = np.where(np.asarray(air, bool)[:, None], pos[:, :, 2] - 400.0 * t[None, :] ** 2, p0[:, None, 2])
    return pos


def crossing(middles, eye, yaw_view_rad, pitch_view_rad, half_h_units):
    """(ex_3.0_2, A7 and A8) for k seats: the middle of the enemy's box on every frame of CROSS_T (middles [k, frames, 3]), his view held still (yaw,
    pitch radians, from eye [k, 3]): at each of those frames, 25 ms apart from 0 to CROSS_S, whether the view is inside the box's apparent half
    width and half height (half_h_units) ->
    (first [k] seconds until the first frame inside, CROSS_S when none; length [k] seconds the view stays inside from there, 0 when none)"""
    k, nf = len(middles), len(CROSS_T) - 1
    if not k:
        return np.zeros(0), np.zeros(0)
    to = middles - np.asarray(eye, np.float64)[:, None, :]
    bear = np.arctan2(to[..., 1], to[..., 0])
    flat = np.hypot(to[..., 0], to[..., 1]) + 1e-6
    yaw_err = np.degrees((bear - np.asarray(yaw_view_rad, np.float64)[:, None] + np.pi) % (2 * np.pi) - np.pi)
    pit_err = np.degrees(-np.arctan2(to[..., 2], flat) - np.asarray(pitch_view_rad, np.float64)[:, None])
    dist = np.linalg.norm(to, axis=-1) + 1e-6
    hw = np.degrees(np.arctan2(15.0 * (np.abs(np.cos(bear)) + np.abs(np.sin(bear))), dist))
    hh = np.degrees(np.arctan2(np.asarray(half_h_units, np.float64)[:, None], dist))
    inside = (np.abs(yaw_err) <= hw) & (np.abs(pit_err) <= hh)  # [k, F]
    any_ = inside.any(1)
    f0 = np.where(any_, inside.argmax(1), nf)
    after = np.where(np.arange(nf + 1)[None, :] >= f0[:, None], inside, True)
    out_at = np.where(any_, np.where((~after).any(1), (~after).argmax(1), nf + 1), f0)
    first = np.where(any_, f0 * DT, CROSS_S)
    length = np.where(any_, (out_at - f0) * DT, 0.0)
    return first, length
