"""Python side of the movement simulator (data/game/qsim5.dll or libqsim.so, built from game/engine/sim_api.c by game/engine/build.bat).

    w = World("data/maps/bloodrun.bsp", n=256)
    w.reset(i, origin, velocity, yaw)
    w.step(moves int8[n,3], angles float32[n,2], msec=25)
    s = w.state()   # float32[n,8]: x y z vx vy vz on_ground yaw

One World per process (the C side keeps one map and global state). Use processes for parallelism.
"""
import ctypes
import os
import paths as _paths  # (carry, stage 1) where the data files are
import re
import sys

import numpy as np

HERE = _paths.SIM
LIB = _paths.QSIM_DLL                                       # (the settings loader names it: qsim5.dll on Windows, libqsim.so elsewhere)
F32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
I8 = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")

# Quake Live duel movement (server cvars, 2026-10-02). Chain jump is off: recorded QL jumps 200 ms apart
# got the plain 275 (sim/validate.py), so pmove_ChainJump does not mean "+110 within 500 ms".
QL_PARAMS = dict(jump_velocity=275.0, auto_hop=1, chain_jump=0, chain_velocity=110.0, chain_ms=500)
Q3_PARAMS = dict(jump_velocity=270.0, auto_hop=0, chain_jump=0, chain_velocity=0.0, chain_ms=0)


def _lib():
    lib = ctypes.CDLL(LIB)
    lib.qsim_load_map.argtypes = [ctypes.c_char_p]
    lib.qsim_error.restype = ctypes.c_char_p
    lib.qsim_entity_string.restype = ctypes.c_char_p
    lib.qsim_params.argtypes = [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.qsim_create.argtypes = [ctypes.c_int]
    lib.qsim_reset.argtypes = [ctypes.c_int, F32, F32, ctypes.c_float]
    lib.qsim_set.argtypes = [ctypes.c_int, F32, F32, ctypes.c_float, ctypes.c_int]
    lib.qsim_step.argtypes = [ctypes.c_int, I8, F32, ctypes.c_int]
    lib.qsim_get.argtypes = [ctypes.c_int, F32]
    lib.qsim_rays.argtypes = [ctypes.c_int, F32, ctypes.c_int, F32, ctypes.c_float, F32]
    lib.qsim_rays_each.argtypes = [ctypes.c_int, F32, ctypes.c_int, F32, ctypes.c_float, F32]
    lib.qsim_contents.argtypes = [F32]
    lib.qsim_cluster.argtypes = [F32]
    lib.qsim_trace.argtypes = [F32, F32, F32, F32, F32]
    lib.qsim_world_bounds.argtypes = [F32]
    lib.qsim_knockback.argtypes = [ctypes.c_int, F32, ctypes.c_int]
    if hasattr(lib, "qsim_knockback_t"):                  # (KNOCK_QL, 2026-11-13) a library built before it lacks it
        lib.qsim_knockback_t.argtypes = [ctypes.c_int, F32, ctypes.c_int]
    if hasattr(lib, "qsim_step_one"):                     # (KNOCK_NOW, 2026-11-13)
        lib.qsim_keep_one.argtypes = [ctypes.c_int]
        lib.qsim_restore_one.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.qsim_step_one.argtypes = [ctypes.c_int, I8, F32, ctypes.c_int]
    if hasattr(lib, "qsim_save_one"):                     # (3.0f, the dodge's label; qsim5.dll, 2026-12-12) one player's state to and from
        lib.qsim_save_one.argtypes = [ctypes.c_int, ctypes.c_void_p]     # a buffer the caller holds
        lib.qsim_save_one.restype = ctypes.c_int
        lib.qsim_load_one.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.qsim_load_one.restype = ctypes.c_int
    lib.qsim_add_trigger.argtypes = [ctypes.c_int, ctypes.c_int, F32, ctypes.c_float]
    if hasattr(lib, "qsim_version"):                         # the library of 2026-10-09: masks, many contents, solid pieces
        I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        lib.qsim_rays_m.argtypes = [ctypes.c_int, F32, ctypes.c_int, F32, ctypes.c_float, ctypes.c_int, F32]
        lib.qsim_rays_each_m.argtypes = [ctypes.c_int, F32, ctypes.c_int, F32, ctypes.c_float, ctypes.c_int, F32]
        lib.qsim_trace_m.argtypes = [F32, F32, F32, F32, ctypes.c_int, F32]
        lib.qsim_lines_m.argtypes = [ctypes.c_int, F32, F32, ctypes.c_int, F32]
        lib.qsim_contents_n.argtypes = [ctypes.c_int, F32, I32]
        lib.qsim_add_solid.argtypes = [ctypes.c_int, F32]
        lib.qsim_params2.argtypes = [ctypes.c_float, ctypes.c_float]
    if hasattr(lib, "qsim_params3"):                         # the library of 2026-10-16: Quake Live's air push and landing
        lib.qsim_params3.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int]
        lib.qsim_params4.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    return lib


def _fast(lib):
    """(sim speed, 2026-10-19) the traces called many times a frame, as function objects of their own whose array
    arguments are plain addresses (c_void_p): numpy's ndpointer check costs about 2.5 us an argument. The callers pass
    C-contiguous arrays of the right type (np.ascontiguousarray) and keep them alive over the call; the C side and its
    numbers are the same functions as lib's."""
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = dict(qsim_rays=[I, P, I, P, F, P], qsim_rays_each=[I, P, I, P, F, P], qsim_trace=[P, P, P, P, P])
    if hasattr(lib, "qsim_version"):
        sig.update(qsim_rays_m=[I, P, I, P, F, I, P], qsim_rays_each_m=[I, P, I, P, F, I, P], qsim_trace_m=[P, P, P, P, I, P],
                   qsim_lines_m=[I, P, P, I, P], qsim_contents_n=[I, P, P])
    if hasattr(lib, "qsim_rays_md"):                         # the library of 2026-10-19: one ray an origin, each its own length
        sig.update(qsim_rays_md=[I, P, P, P, I, P])
    if hasattr(lib, "qsim_locate_f32"):
        sig.update(qsim_locate_f32=[I, P, P, P, P, P], qsim_locate_f64=[I, P, P, P, P, P])
    if hasattr(lib, "qsim_save_one"):                       # (qsim5.dll, the dodge's label: one player's replays) a player's move, the
        sig.update(qsim_step_one=[I, P, P, I], qsim_get=[I, P])   # players' state read, his state saved and loaded
    out = {}
    for name, at in sig.items():
        f = lib[name]                                        # (a new function object: lib's own keeps its ndpointer types)
        f.argtypes, f.restype = at, None
        out[name] = f
    if hasattr(lib, "qsim_save_one"):
        for name in ("qsim_save_one", "qsim_load_one"):
            f = lib[name]
            f.argtypes, f.restype = [I, P], ctypes.c_int
            out[name] = f
    return out


_LOC_INIT = False
_LOC_F32 = None
_LOC_F64 = None


def _init_locate():
    global _LOC_INIT, _LOC_F32, _LOC_F64
    _LOC_INIT = True
    try:
        lib = ctypes.CDLL(LIB)
        if hasattr(lib, "qsim_locate_f32") and hasattr(lib, "qsim_locate_f64"):
            P, I = ctypes.c_void_p, ctypes.c_int
            f32 = lib["qsim_locate_f32"]
            f32.argtypes, f32.restype = [I, P, P, P, P, P], None
            f64 = lib["qsim_locate_f64"]
            f64.argtypes, f64.restype = [I, P, P, P, P, P], None
            _LOC_F32, _LOC_F64 = f32, f64
    except OSError:
        pass




def locate_grid(pos, lo_f32, dims_i32, table_i32):
    """fast C RouteField.locate for 2D (n, 3) float32/float64 pos; returns None if library lacks symbol"""
    if not _LOC_INIT:
        _init_locate()
    if _LOC_F32 is None:
        return None
    if type(pos) is not np.ndarray or pos.ndim != 2 or pos.shape[1] != 3:
        return None
    dt = pos.dtype
    if dt == np.float32:
        fn = _LOC_F32
    elif dt == np.float64:
        fn = _LOC_F64
    else:
        return None
    p = pos if pos.flags.c_contiguous else np.ascontiguousarray(pos)
    n = p.shape[0]
    out = np.empty(n, np.int32)
    if n:
        fn(n, p.ctypes.data, lo_f32.ctypes.data, dims_i32.ctypes.data, table_i32.ctypes.data, out.ctypes.data)
    return out


def _p(a):
    """the address of a C-contiguous array's data (for _fast's functions)"""
    return a.ctypes.data


SOLID = 1                                                    # CONTENTS_SOLID: what stops a shot, a missile and the eye in the game
LAVA, SLIME, WATER = 8, 16, 32                               # liquid contents (qsim_contents)
QL_FWD_RATE, QL_FWD_TOP = 0.2059, 640.0                     # Quake Live's push with the forward key alone: rate a second and
#                                                              the speed it pushes toward (plugins/physlab.py, 2026-10-16)
QL_WADE, QL_STEP = 0.8, 22.0                                # Quake Live: wading (fitted: 298.7 u/s with the feet in water,
#                                                              measured 2026-10-09 with plugins/poollab.py) and pmove_StepHeight


def parse_entities(text):
    """the map's entity lump -> list of dicts (classname, origin, angle, ...)"""
    ents = []
    for block in re.findall(r"\{([^{}]*)\}", text):
        e = dict(re.findall(r'"([^"]*)"\s+"([^"]*)"', block))
        if "origin" in e:
            e["origin"] = tuple(float(v) for v in e["origin"].split())
        ents.append(e)
    return ents


class World:
    def __init__(self, bsp, n=1, params=None):
        self.lib = _lib()
        if self.lib.qsim_load_map(os.path.abspath(bsp).encode()) != 0:
            raise RuntimeError("qsim: " + self.lib.qsim_error().decode())
        self.n = self.lib.qsim_create(n)
        self.set_params(**(params or QL_PARAMS))
        # only what exists in a duel (QL maps tag entities with gametype / not_gametype; the maps taken over from Quake 3
        # also carry its keys: `notfree` = not in the modes without teams, a duel among them. Until 2026-10-09 that key
        # was not read: Campgrounds had 11 items too many, a second red and a second yellow armor among them)
        self.entities = [e for e in parse_entities(self.lib.qsim_entity_string().decode("latin1"))
                         if "duel" not in e.get("not_gametype", "") and
                         ("gametype" not in e or "duel" in e["gametype"]) and
                         e.get("notfree", "0").strip() in ("", "0")]
        self.new = hasattr(self.lib, "qsim_version")         # the library of 2026-10-09
        self.has_hazard = bool(self.lib.qsim_has_hazard()) if hasattr(self.lib, "qsim_has_hazard") else None
        self.fast = _fast(self.lib)
        self.solids = []
        self._out = np.zeros((self.n, 8), np.float32)
        self.triggers = self._add_triggers()

    def _add_triggers(self):
        """jump pads (trigger_push) and teleporters (trigger_teleport) -> simulated after every move"""
        named = {e["targetname"]: e for e in self.entities if "targetname" in e and "origin" in e}
        out = []
        self.lib.qsim_clear_triggers()
        for e in self.entities:
            kind = {"trigger_push": 0, "trigger_teleport": 1}.get(e.get("classname"))
            if kind is None or not e.get("model", "").startswith("*") or e.get("target") not in named:
                continue
            dest = named[e["target"]]
            if self.lib.qsim_add_trigger(int(e["model"][1:]), kind, np.asarray(dest["origin"], np.float32),
                                         float(dest.get("angle", 0))) >= 0:
                out.append((e["classname"], e["model"], dest["origin"]))
        return out

    def trigger_spots(self):
        """(kind, center of the trigger brush, destination) for jump pads (kind 0) and teleporters (kind 1)"""
        if not hasattr(self.lib, "qsim_model_bounds"):
            return []
        self.lib.qsim_model_bounds.argtypes = [ctypes.c_int, F32]
        out = []
        for cls, model, dest in self.triggers:
            b = np.zeros(6, np.float32)
            self.lib.qsim_model_bounds(int(model[1:]), b)
            out.append((0 if cls == "trigger_push" else 1, (b[:3] + b[3:]) / 2.0, np.asarray(dest, np.float32)))
        return out

    def set_params(self, jump_velocity, auto_hop, chain_jump, chain_velocity, chain_ms):
        self.lib.qsim_params(jump_velocity, auto_hop, chain_jump, chain_velocity, chain_ms)

    def set_params2(self, wade_scale=0.5, step_size=18.0):
        """wading scale and step height (Quake 3: 0.5 and 18; Quake Live: QL_WADE and QL_STEP)"""
        self.lib.qsim_params2(float(wade_scale), float(step_size))

    def set_params3(self, fwd=False, land=False, fwd_rate=QL_FWD_RATE, fwd_top=QL_FWD_TOP):
        """Quake Live's push with the forward key alone and its landing (QL_FWD, QL_LAND in duel_env.py).
        Off (the default) is Quake 3. A library before 2026-10-16 has neither: asking for one there is refused."""
        if hasattr(self.lib, "qsim_params3"):
            self.lib.qsim_params3(int(bool(fwd)), float(fwd_rate), float(fwd_top), int(bool(land)))
        elif fwd or land:
            raise RuntimeError("qsim: this library has no Quake Live air push or landing (rebuild: sim/build.bat)")

    def set_params4(self, jump=False, chain_vel=110.0, chain_ms=500.0, min_ms=100.0, air_step_friction=0.03):
        """Quake Live's jumps (QL_JUMP in duel_env.py): the chain jump, the jump off a floor met in the air with the jump
        held, the rising step onto a ledge. Off (the default) is Quake 3 (with QL_PARAMS' plain 275)."""
        if hasattr(self.lib, "qsim_params4"):
            self.lib.qsim_params4(int(bool(jump)), float(chain_vel), float(chain_ms), float(min_ms), float(air_step_friction))
        elif jump:
            raise RuntimeError("qsim: this library has no Quake Live jumps (rebuild: sim/build.bat)")

    def set_snap(self, on=True):
        """velocity cut to whole units after every move (Quake 3; on) or not (Quake Live: QL_FLOAT in duel_env.py).
        A library before 2026-10-15 has no switch and always cuts: False is refused there."""
        if hasattr(self.lib, "qsim_snap"):
            self.lib.qsim_snap(int(bool(on)))
        elif not on:
            raise RuntimeError("qsim: this library always cuts velocity to whole units (rebuild: sim/build.bat)")

    def add_solids(self):
        """the map's solid pieces that are brush models of their own (func_static, func_bobbing at rest, doors that a
        button opens: shut) become part of the collision, as in the game. Returns their (classname, model, origin)."""
        self.lib.qsim_clear_solids()
        self.solids = []
        for e in self.entities:
            cls = e.get("classname", "")
            if not cls.startswith("func_") or cls in ("func_timer", "func_group") or not e.get("model", "").startswith("*"):
                continue
            if cls == "func_door" and not e.get("targetname"):      # a door nothing has to trigger opens for whoever comes
                continue                                            # near: a way, not a wall (Silence's double door)
            org = np.asarray(e.get("origin", (0.0, 0.0, 0.0)), np.float32)
            if self.lib.qsim_add_solid(int(e["model"][1:]), org) >= 0:
                self.solids.append((cls, e["model"], tuple(float(v) for v in org)))
        return self.solids

    def spawns(self):
        return [e for e in self.entities if e.get("classname") == "info_player_deathmatch"]

    def items(self):
        return [e for e in self.entities if e.get("classname", "").startswith(("item_", "weapon_", "ammo_"))]

    def reset(self, i, origin, velocity=(0, 0, 0), yaw=0.0):
        self.lib.qsim_reset(i, np.asarray(origin, np.float32), np.asarray(velocity, np.float32), float(yaw))

    def set(self, i, origin, velocity, yaw, command_time):
        self.lib.qsim_set(i, np.asarray(origin, np.float32), np.asarray(velocity, np.float32), float(yaw),
                          int(command_time))

    def step(self, moves, angles, msec=25):
        self.lib.qsim_step(self.n, np.ascontiguousarray(moves, np.int8), np.ascontiguousarray(angles, np.float32), msec)

    def state(self):
        self.lib.qsim_get(self.n, self._out)
        return self._out.copy()

    def rays(self, origins, dirs, maxdist, mask=None):
        """mask None: what stops a player (solid and player-clip brushes); SOLID: what stops a shot and the eye"""
        origins = np.ascontiguousarray(origins, np.float32)
        dirs = np.ascontiguousarray(dirs, np.float32)
        out = np.zeros((len(origins), len(dirs)), np.float32)
        assert origins.size == 3 * len(origins) and dirs.size == 3 * len(dirs)     # (what the C side reads)
        if mask is None:
            self.fast["qsim_rays"](len(origins), _p(origins), len(dirs), _p(dirs), float(maxdist), _p(out))
        else:
            self.fast["qsim_rays_m"](len(origins), _p(origins), len(dirs), _p(dirs), float(maxdist), int(mask), _p(out))
        return out

    def rays_each(self, origins, dirs, maxdist, mask=None):
        """origins n x 3, dirs n x k x 3 (per-origin directions) -> n x k hit fractions"""
        origins = np.ascontiguousarray(origins, np.float32)
        dirs = np.ascontiguousarray(dirs, np.float32)
        out = np.zeros(dirs.shape[:2], np.float32)
        assert origins.size == 3 * len(origins) and dirs.size == 3 * len(origins) * dirs.shape[1]     # (what the C side reads)
        if mask is None:
            self.fast["qsim_rays_each"](len(origins), _p(origins), dirs.shape[1], _p(dirs), float(maxdist), _p(out))
        else:
            self.fast["qsim_rays_each_m"](len(origins), _p(origins), dirs.shape[1], _p(dirs), float(maxdist), int(mask), _p(out))
        return out

    def rays_md(self, origins, dirs, maxdists, mask=SOLID):
        """one ray an origin, each with its own length: origins n x 3, dirs n x 3, maxdists n -> n hit fractions; the
        same numbers as rays_each(origins[q:q + 1], dirs[q:q + 1, None], float(maxdists[q]), mask)[0, 0] for every q"""
        origins = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
        dirs = np.ascontiguousarray(dirs, np.float32).reshape(-1, 3)
        md = np.ascontiguousarray(maxdists, np.float32).reshape(-1)
        assert len(dirs) == len(origins) == len(md)
        if "qsim_rays_md" not in self.fast:                  # (a library before 2026-10-19: one call a ray)
            return np.array([self.rays_each(origins[q:q + 1], dirs[q:q + 1, None, :], float(md[q]), mask=mask)[0, 0]
                             for q in range(len(md))], np.float32).reshape(-1)
        out = np.zeros(len(md), np.float32)
        self.fast["qsim_rays_md"](len(md), _p(origins), _p(dirs), _p(md), -1 if mask is None else int(mask), _p(out))
        return out

    def lines(self, starts, ends, mask=SOLID):
        """n point traces start -> end -> n hit fractions (1 = a clear line)"""
        starts = np.ascontiguousarray(starts, np.float32).reshape(-1, 3)
        ends = np.ascontiguousarray(ends, np.float32).reshape(-1, 3)
        out = np.zeros(len(starts), np.float32)
        assert len(ends) == len(starts)
        self.fast["qsim_lines_m"](len(starts), _p(starts), _p(ends), int(mask), _p(out))
        return out

    def contents_n(self, points):
        """the contents at n points (LAVA, SLIME, WATER, ...)"""
        points = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        out = np.zeros(len(points), np.int32)
        self.fast["qsim_contents_n"](len(points), _p(points), _p(out))
        return out

    PLAYER_MINS = np.array([-15, -15, -24], np.float32)
    PLAYER_MAXS = np.array([15, 15, 32], np.float32)

    def trace(self, start, end, mins=None, maxs=None, mask=None):
        """box trace -> dict(fraction, endpos, normal, startsolid, allsolid); default box = a point.
        mask None: what stops a player; SOLID: what stops a shot, a missile and the eye"""
        out = np.zeros(9, np.float32)
        z = np.zeros(3, np.float32)
        a_ = np.ascontiguousarray(start, np.float32)
        b_ = np.ascontiguousarray(end, np.float32)
        lo_ = z if mins is None else np.ascontiguousarray(mins, np.float32)
        hi_ = z if maxs is None else np.ascontiguousarray(maxs, np.float32)
        assert a_.size >= 3 and b_.size >= 3 and lo_.size >= 3 and hi_.size >= 3
        if mask is None:
            self.fast["qsim_trace"](_p(a_), _p(b_), _p(lo_), _p(hi_), _p(out))
        else:
            self.fast["qsim_trace_m"](_p(a_), _p(b_), _p(lo_), _p(hi_), int(mask), _p(out))
        return dict(fraction=float(out[0]), endpos=out[1:4].copy(), normal=out[4:7].copy(),
                    startsolid=bool(out[7]), allsolid=bool(out[8]))

    def bounds(self):
        out = np.zeros(6, np.float32)
        self.lib.qsim_world_bounds(out)
        return out[:3], out[3:]

    def knockback(self, i, kick, knockback):
        self.lib.qsim_knockback(i, np.asarray(kick, np.float32), int(knockback))

    def backup(self):
        """(KNOCK_NOW) every player's frame-start copy"""
        self.lib.qsim_backup()

    def keep_one(self, i):
        self.lib.qsim_keep_one(int(i))

    def restore_one(self, i, which):
        """which 0: the frame-start copy, 1: the copy kept by keep_one"""
        self.lib.qsim_restore_one(int(i), int(which))

    def step_one(self, i, move, angles, msec):
        """one player's move alone, as step() moves him"""
        self.lib.qsim_step_one(int(i), np.ascontiguousarray(move, np.int8), np.ascontiguousarray(angles, np.float32), int(msec))

    def state_size(self):
        """(qsim5.dll) the bytes of one player's whole movement state (his playerState_t); 0 when the library has no save and load"""
        if not hasattr(self.lib, "qsim_save_one") or self.n < 1:      # (nothing kept on the world: the game's state is the same with or
            return 0                                                   # without the call)
        return int(self.lib.qsim_save_one(0, None))

    def save_one(self, i, buf):
        """(qsim5.dll) player i's whole movement state (every flag, timer and the command time) copied into buf, a writable C-contiguous
        uint8 array of at least state_size() bytes the caller holds; nothing else is read or written. -> the bytes written"""
        if not (buf.flags.c_contiguous and buf.flags.writeable and buf.dtype == np.uint8 and buf.nbytes >= self.state_size()):
            raise ValueError("qsim save_one: buf must be a writable C-contiguous uint8 array of state_size() bytes")
        out = int(self.lib.qsim_save_one(int(i), buf.ctypes.data))
        if out == 0:
            raise IndexError("qsim save_one: no player {}".format(i))
        return out

    def load_one(self, i, buf):
        """(qsim5.dll) player i's whole movement state put back from buf (as save_one wrote it); nothing else is written"""
        if not (buf.flags.c_contiguous and buf.dtype == np.uint8 and buf.nbytes >= self.state_size()):
            raise ValueError("qsim load_one: buf must be a C-contiguous uint8 array of state_size() bytes")
        out = int(self.lib.qsim_load_one(int(i), buf.ctypes.data))
        if out == 0:
            raise IndexError("qsim load_one: no player {}".format(i))
        return out

    def knockback_t(self, i, kick, t):
        """(KNOCK_QL) the kick with a no-friction time of t ms as given (0: none; no 50 ms floor), at most 200"""
        self.lib.qsim_knockback_t(i, np.asarray(kick, np.float32), int(t))

    def cluster(self, point):
        """-1 if the point is outside the playable map"""
        return self.lib.qsim_cluster(np.asarray(point, np.float32))

