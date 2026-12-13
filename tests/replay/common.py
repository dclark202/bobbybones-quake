"""The replay's shared parts: the light-load pin (also the names' suite's runner's), the state digest.

The replay (tests/replay/play.py): the same seeds and the same action stream fed to the reference game's recording (the first
repository's code at 47f2017 with 3.0c's settings) and to this repository's game, compared on every frame: the full state (every
attribute of the game object, hashed; the random generators' states), every input column a player is given, the movement network's
inputs, and the pay."""
import ctypes
import hashlib
import os
import sys

import numpy as np

CORE_MASK = int(os.environ.get("QLBOT2_CORE_MASK") or "0x3C000", 16)   # cores 14 to 17 (the spare ones while 3.0c trained: its trainer
#                                          0xC03C3, its helpers 0x3C3C); QLBOT2_CORE_MASK (hex) gives others when no run trains
BELOW_NORMAL = 0x00004000
NO_WINDOW = 0x08000000                   # CREATE_NO_WINDOW


def pin():
    """this process (and every process it starts) on CORE_MASK's cores (14 to 17 unless QLBOT2_CORE_MASK says), below-normal
    priority; no graphics card"""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k32.GetCurrentProcess()
        if not k32.SetProcessAffinityMask(h, CORE_MASK):
            raise SystemExit("could not set the processor affinity mask")
        if not k32.SetPriorityClass(h, BELOW_NORMAL):
            raise SystemExit("could not set below-normal priority")
    else:
        os.sched_setaffinity(0, {c for c in range(CORE_MASK.bit_length()) if CORE_MASK >> c & 1})
        os.nice(max(0, 10 - os.nice(0)))                     # (Linux: nice 10 stands for below normal; children inherit both)


def child_flags():
    import subprocess
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)   # (0 on Linux)


PATH_ROOTS = []                          # (root, as): a string that starts with the game's data folder hashes as if it started with the
#                                          reference tree's root (the same file under either tree hashes alike)


def _upd(m, x, depth, seen):
    """feed a canonical byte form of x into the hash m"""
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            m.update(b"O" + repr(x.shape).encode())
            for y in x.ravel():
                _upd(m, y, depth, seen)
        else:
            m.update(b"A" + x.dtype.str.encode() + repr(x.shape).encode())
            m.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, (bool, np.bool_)):
        m.update(b"b1" if x else b"b0")
    elif isinstance(x, (int, np.integer)):
        m.update(b"i" + str(int(x)).encode())
    elif isinstance(x, (float, np.floating)):
        m.update(b"f" + type(x).__name__.encode() + float(x).hex().encode())
    elif isinstance(x, str):
        for root, as_ in PATH_ROOTS:                         # (a file's path: the same file under either tree hashes alike)
            if len(x) >= len(root) and os.path.normcase(x[:len(root)]) == os.path.normcase(root):
                x = as_ + x[len(root):]
                break
        m.update(b"s" + x.encode("utf-8", "replace"))
    elif isinstance(x, bytes):
        m.update(b"B" + x)
    elif x is None:
        m.update(b"N")
    elif isinstance(x, np.random.Generator):
        m.update(b"G" + repr(x.bit_generator.state).encode())
    elif isinstance(x, np.random.RandomState):
        st = x.get_state()
        m.update(b"R" + st[1].tobytes() + repr(st[2:]).encode())
    elif isinstance(x, dict):
        m.update(b"D")
        for k in sorted(x, key=repr):
            m.update(b"k" + repr(k).encode())
            _upd(m, x[k], depth, seen)
    elif isinstance(x, (list, tuple)):
        m.update(b"L" + str(len(x)).encode())
        for y in x:
            _upd(m, y, depth, seen)
    elif isinstance(x, (set, frozenset)):
        m.update(b"S")
        for y in sorted(x, key=repr):
            _upd(m, y, depth, seen)
    elif callable(x) and not hasattr(x, "__dict__"):
        m.update(b"F" + getattr(x, "__name__", type(x).__name__).encode())
    elif hasattr(x, "__dict__") and depth < 3 and id(x) not in seen:
        seen.add(id(x))
        m.update(b"C" + type(x).__name__.encode())
        for k in sorted(vars(x)):
            v = vars(x)[k]
            if isinstance(v, ctypes._SimpleCData) or type(v).__module__ == "ctypes" or "CDLL" in type(v).__name__:
                continue
            m.update(b"a" + k.encode())
            _upd(m, v, depth + 1, seen)
    else:
        m.update(b"?" + type(x).__name__.encode())


def digest(x):
    m = hashlib.blake2b(digest_size=12)
    _upd(m, x, 0, set())
    return m.hexdigest()


SKIPPED = "<skipped>"


def state_digest(env, slow=None, full=True):
    """{attribute: hash} of every attribute of the game object (its arrays, numbers, random generators, nested objects). slow: a
    set to fill (on a full digest) or read: the attributes whose hash takes more than 5 ms (the map's static structures: the route
    fields, the movement network, the jump fields); they are hashed only on a full digest and given as SKIPPED otherwise"""
    import time
    out = {}
    for k, v in sorted(vars(env).items()):
        if not full and slow is not None and k in slow:
            out[k] = SKIPPED
            continue
        t = time.perf_counter()
        out[k] = digest(v)
        if full and slow is not None and time.perf_counter() - t > 0.005:
            slow.add(k)
    return out
