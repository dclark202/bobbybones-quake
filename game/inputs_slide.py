"""(3.0d, CARD C1 and C2, DETAILS 3 inputs 1 to 7) The enemy's slide across his view, split into the enemy's part and his own; his
sideways and closing speed against the line to the enemy; the time until he lands. Declared by name below in the form of
game/inputs_declared.py (a new group, "slide", to be added to GROUPS when it is wired), made by pure functions of the game's state,
and by `GameSlidePart.slide_group` (to be named `_in_slide` when wired), the group's function in the form every group has (a method of the game taking the frame's record).

The enemy as the `enemy` group has him (game/inputs_groups.py `_in_enemy`), the same values, not worked out again:
- his seen place is the frame record's `known_for_aim` (as old as his reaction time, with the aim's sight error), and the line runs from
  his eye (`eye`) to that place 4 units up: the line the group's crosshair-to-enemy inputs read (AIM5_LEAD is 0: no lead);
- the enemy's seen speed is `enemy_vel` (as old as VEL_DELAY_MS, with the speed error); the group gives it only while he has the
  enemy noticed in view (`visible`), so all seven are 0 unless the enemy is noticed in view, as the group's speed inputs are.
His own part is from his speed now (`vel`, the physics' state) and his eye's own movement as he crouches or stands.

The slide is the line's turn per frame across his view, in degrees a frame (left +, up +): the speed across the line divided by its
length d (at least 50 units), times 25 ms. The enemy's part uses the enemy's seen speed; his part minus his eye's speed, so the two
add to the whole slide."""
import math

import numpy as np

try:                                                         # (the declarations' own form; inputs_declared is the game's module)
    from inputs_declared import Input, Group
except ImportError:                                          # pragma: no cover
    from game.inputs_declared import Input, Group

DT = 0.025                                                   # a frame [s]
GRAVITY = 800.0                                              # the game's gravity [units/s^2] (a fall's speed grows by 20 a frame)
D_MIN = 50.0                                                 # the shortest line counted [units]
EYE_UP = 4.0                                                 # the point on the enemy the line goes to: his seen place, 4 units up
FLOOR_LOOK = 1024.0                                          # how far down the floor under him is looked for [units]
FEET = -24.0                                                 # his feet below his origin (the physics' box: MINS[2])
SLIDE_SCALE, SLIDE_CLIP = 2.0, 3.0                           # degrees a frame / 2, clipped at +-3
SPEED_SCALE, SPEED_CLIP = 400.0, 3.0                         # units a second / 400, clipped at +-3
LAND_CAP = 1.0                                               # seconds

_ONLY = ("; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs "
         "from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units")
GROUP = Group('slide', "the enemy's slide across his view, his part and the enemy's; his speed against the line to the enemy; the time "
              "until he lands", '_in_slide', False, (
                  Input('slide left-right: the enemy\'s part',
                        "the enemy's seen speed across the line to him, left-right (left +), / d, as degrees a frame (25 ms) of the "
                        "line's turn; the enemy's speed as the enemy group reads it (100 ms old)" + _ONLY,
                        'degrees per frame / 2', '-3 to 3 (clipped)', 'sight', False, None, None),
                  Input('slide left-right: his own part',
                        "minus his own speed now across the line, left-right, / d, as degrees a frame: the turn of the line his own "
                        "movement makes, signed so that the enemy's part and this add to the whole slide" + _ONLY,
                        'degrees per frame / 2', '-3 to 3 (clipped)', 'own state', False, None, None),
                  Input('slide up-down: the enemy\'s part',
                        "the enemy's seen speed across the line to him, up-down (up +: the line turns up), / d, as degrees a frame" + _ONLY,
                        'degrees per frame / 2', '-3 to 3 (clipped)', 'sight', False, None, None),
                  Input('slide up-down: his own part',
                        "minus his eye's own speed now across the line, up-down, / d, as degrees a frame: a jump, a fall, his eye going "
                        "down or up as he crouches or stands (26 units standing, 12 crouched, over one frame)" + _ONLY,
                        'degrees per frame / 2', '-3 to 3 (clipped)', 'own state', False, None, None),
                  Input('his sideways speed to the line',
                        "his own speed now across the line to the enemy, level (left +), units a second" + _ONLY,
                        'units per second / 400', '-3 to 3 (clipped)', 'own state', False, None, None),
                  Input('his closing speed',
                        "his own speed now along the line to the enemy (toward the enemy +), units a second" + _ONLY,
                        'units per second / 400', '-3 to 3 (clipped)', 'own state', False, None, None),
                  Input('time until he lands',
                        "seconds until his feet reach the floor straight under him, from their height over it and his speed up or "
                        "down under the game's gravity (800 units a second a second); 0 on the ground; 1 when no floor is within "
                        "1,024 units" + _ONLY,
                        'seconds', '0 to 1 (capped)', 'own state', False, None, None),
              ))
NAMES = tuple(x.name for x in GROUP.inputs)


def _dot(a, b):
    return (a * b).sum(-1)


def line_axes(to, yaw):
    """for the line `to` [n, 3] from his eye to the enemy: its length (at least D_MIN) d, its true length, and the unit vectors across
    it, left (level) and up (in the line's upright plane). A line straight up or down takes its left from his view's yaw"""
    to = np.asarray(to, np.float64)
    dh = np.hypot(to[:, 0], to[:, 1])
    d3 = np.sqrt(dh * dh + to[:, 2] * to[:, 2])
    flat = dh < 1e-3
    dh_ = np.where(flat, 1.0, dh)
    c, s = np.cos(yaw), np.sin(yaw)
    left = np.stack([np.where(flat, -s, -to[:, 1] / dh_), np.where(flat, c, to[:, 0] / dh_), np.zeros(len(to))], 1)
    d3_ = np.maximum(d3, 1e-6)
    sg = np.where(to[:, 2] >= 0, 1.0, -1.0)
    up = np.stack([np.where(flat, -c * sg, -to[:, 0] * to[:, 2] / (d3_ * dh_)),
                   np.where(flat, -s * sg, -to[:, 1] * to[:, 2] / (d3_ * dh_)),
                   np.where(flat, 0.0, dh / d3_)], 1)
    return np.maximum(d3, D_MIN), d3, left, up


def time_until_land(feet_height, vz, on_ground, g=GRAVITY, cap=LAND_CAP):
    """seconds until his feet reach the floor under him: the later root of h + vz t - g t^2 / 2 = 0; 0 on the ground; the cap where no
    floor is known (feet_height None or nan)"""
    h = np.maximum(np.nan_to_num(np.asarray(feet_height, np.float64), nan=-1.0), 0.0)
    vz = np.asarray(vz, np.float64)
    t = (vz + np.sqrt(vz * vz + 2.0 * g * h)) / g
    t = np.where(np.isnan(np.asarray(feet_height, np.float64)), cap, t)
    return np.where(np.asarray(on_ground, bool), 0.0, np.minimum(t, cap))


def slide_parts(eye, eye_vel, enemy_place, enemy_vel, yaw):
    """the slide's four parts in degrees a frame, unscaled, unclipped [n, 4]: left-right the enemy's, his; up-down the enemy's, his"""
    to = np.asarray(enemy_place, np.float64) + np.array([0.0, 0.0, EYE_UP]) - np.asarray(eye, np.float64)
    d, _, left, up = line_axes(to, np.asarray(yaw, np.float64))
    k = math.degrees(1.0) * DT
    ve, vm = np.asarray(enemy_vel, np.float64), np.asarray(eye_vel, np.float64)
    return np.stack([_dot(ve, left) / d * k, -_dot(vm, left) / d * k, _dot(ve, up) / d * k, -_dot(vm, up) / d * k], 1)


def slide_inputs(eye, his_vel, eye_dz, enemy_place, enemy_vel, noticed, yaw, on_ground, feet_height):
    """the seven inputs [n, 7] (NAMES' order), scaled and clipped, 0 where the enemy is not noticed in view.
    eye [n, 3] his eye now; his_vel [n, 3] his speed now; eye_dz [n] his eye's own up-down speed from crouching or standing (units a
    second); enemy_place [n, 3] where he sees the enemy (the enemy group's aim place); enemy_vel [n, 3] the enemy's seen speed;
    noticed [n] the enemy noticed in view; yaw [n] his view's yaw (radians: only for a line straight up or down); on_ground [n];
    feet_height [n] his feet over the floor straight under him (nan: no floor found)"""
    hv = np.asarray(his_vel, np.float64)
    ev = hv + np.stack([np.zeros(len(hv)), np.zeros(len(hv)), np.asarray(eye_dz, np.float64)], 1)
    parts = slide_parts(eye, ev, enemy_place, enemy_vel, yaw)
    to = np.asarray(enemy_place, np.float64) + np.array([0.0, 0.0, EYE_UP]) - np.asarray(eye, np.float64)
    _, d3, left, _ = line_axes(to, np.asarray(yaw, np.float64))
    along = to / np.maximum(d3, 1e-6)[:, None]
    out = np.zeros((len(hv), 7), np.float64)
    out[:, 0:4] = np.clip(parts / SLIDE_SCALE, -SLIDE_CLIP, SLIDE_CLIP)
    out[:, 4] = np.clip(_dot(hv, left) / SPEED_SCALE, -SPEED_CLIP, SPEED_CLIP)
    out[:, 5] = np.clip(_dot(hv, along) / SPEED_SCALE, -SPEED_CLIP, SPEED_CLIP)
    out[:, 6] = time_until_land(feet_height, hv[:, 2], on_ground)
    return (out * np.asarray(noticed, bool)[:, None]).astype(np.float32)


class GameSlidePart:
    """the group's function, a method of the game (DuelEnv) as every group's is; to be added to the game's parts when wired. Named
    `slide_group` until then (tests/test_inputs_declared.py holds every `_in_` method of game/ to a group of GROUPS): the wiring
    renames it `_in_slide`, the name GROUP declares, in the same edit that adds GROUP to GROUPS"""

    def slide_group(self, F):
        """the seven inputs from the frame's record: the enemy group's values (known_for_aim, enemy_vel, visible) and his own (eye, vel, yaw,
        ground); his eye's height kept from the last call (slide_eye_h) for its crouch speed; the floor under him by one ray down"""
        n = F.seats
        from game_base1 import VIEW_H, VIEW_H_DUCK
        eh = np.where(np.asarray(self.duck[:n], bool), VIEW_H_DUCK, VIEW_H).astype(np.float64)
        was = getattr(self, "slide_eye_h", None)
        was = eh if (was is None or len(was) != n) else was
        dz = (eh - was) / DT
        self.slide_eye_h = eh.copy()
        pos = np.asarray(F.pos, np.float32)
        fr = self.w.rays(np.ascontiguousarray(pos), np.array([[0, 0, -1.0]], np.float32), FLOOR_LOOK)[:, 0]
        feet = np.where(fr < 1.0, fr * FLOOR_LOOK + FEET, np.nan)
        return slide_inputs(F.eye, F.vel, dz, F.known_for_aim, F.enemy_vel, F.visible, F.yaw, np.asarray(F.ground) > 0.5, feet)
