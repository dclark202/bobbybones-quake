"""(W-162) The movement library's own player state (game/engine/sim_api.c: `static playerState_t *players`, and the frame's copies
`bak0`, `bak1`), which the game's Python objects do not hold: its flags, timers and command time. The library has no call that reads or
writes it whole, so this finds the blocks in this process's memory and copies their bytes (the game is not changed):

    cs = CState(world, n)                  finds the blocks: a pointer in the library's writable sections whose block holds every
                                           player's origin and velocity as the library's own qsim_get gives them, at one stride
    b = cs.save(); cs.load(b)              the bytes of every block found

A Windows-only reader (ReadProcessMemory on this process: a pointer that is not one is skipped, never read raw)."""
import ctypes
import struct

import numpy as np

K32 = ctypes.WinDLL("kernel32", use_last_error=True)
K32.GetCurrentProcess.restype = ctypes.c_void_p
K32.ReadProcessMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
PROC = K32.GetCurrentProcess()


def read(addr, n):
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_size_t(0)
    if not K32.ReadProcessMemory(PROC, ctypes.c_void_p(addr), buf, n, ctypes.byref(got)) or got.value != n:
        return None
    return buf.raw


def sections(base):
    """(name, start, size) of the library's sections (its PE header)"""
    hdr = read(base, 4096)
    off = struct.unpack_from("<I", hdr, 0x3C)[0]
    nsec = struct.unpack_from("<H", hdr, off + 6)[0]
    opt = struct.unpack_from("<H", hdr, off + 20)[0]
    s0 = off + 24 + opt
    out = []
    for i in range(nsec):
        name, vsize, va, _, _, _, _, _, _, ch = struct.unpack_from("<8sIIIIIIHHI", hdr, s0 + 40 * i)
        if ch & 0x80000000:                                   # writable
            out.append((name.rstrip(b"\0").decode(), base + va, vsize))
    return out


ORIGIN_AT = 20                                                # (playerState_t: commandTime, pm_type, bob_cycle, pm_flags, pm_time, origin)


class CState:
    def __init__(self, world, n):
        self.n = int(n)
        o = np.zeros((self.n, 8), np.float32)
        world.lib.qsim_get(self.n, o)
        want = [o[i, :6].tobytes() for i in range(self.n)]
        base = world.lib._handle
        found = []
        for name, start, size in sections(base):
            mem = read(start, size)
            if mem is None:
                continue
            for k in range(0, size - 7, 8):
                p = struct.unpack_from("<Q", mem, k)[0]
                if p < 0x10000:
                    continue
                head = read(p + ORIGIN_AT, 24)
                if head != want[0]:
                    continue
                for stride in range(300, 1200, 4):           # sizeof(playerState_t): the stride at which every player's origin is found
                    if all(read(p + i * stride + ORIGIN_AT, 24) == want[i] for i in range(1, self.n)):
                        found.append((start + k, p, stride))
                        break
        if not found:
            raise RuntimeError("the movement library's player state was not found")
        strides = {f[2] for f in found}
        if len(strides) != 1:
            raise RuntimeError("player blocks at more than one stride: {}".format(found))
        self.stride = strides.pop()
        self.blocks = sorted({f[1] for f in found})
        self.vars = found

    def save(self):
        return [read(p, self.n * self.stride) for p in self.blocks]

    def load(self, b):
        for p, raw in zip(self.blocks, b):
            ctypes.memmove(p, raw, len(raw))
