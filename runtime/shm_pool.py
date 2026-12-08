"""Zero-pickle multiprocessing.shared_memory slot/pool wrappers for worker-to-trainer NumPy transfers."""
import atexit
from dataclasses import dataclass
from multiprocessing import shared_memory
import os
import weakref

import numpy as np

_ALIGN = 64


@dataclass(frozen=True)
class ShmArraySpec:
    """Description of one NumPy array stored inside a shared-memory slot."""

    name: str
    shape: tuple
    dtype: object

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))

    @property
    def nbytes(self):
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize


def _layout_specs(specs):
    offsets = []
    pos = 0
    for sp in specs:
        rem = pos % _ALIGN
        if rem:
            pos += _ALIGN - rem
        offsets.append(pos)
        pos += sp.nbytes
    return offsets, max(pos, _ALIGN)


class ShmSlot:
    """One shared-memory buffer holding a fixed set of named NumPy arrays."""

    def __init__(self, specs, name=None, create=False):
        self.specs = tuple(specs)
        self._offsets, self.nbytes = _layout_specs(self.specs)
        self._create = bool(create)
        self._closed = False
        self._unlinked = False
        if create:
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=self.nbytes)
        else:
            self._shm = shared_memory.SharedMemory(name=name, create=False)
        self.name = self._shm.name
        self.arrays = {}
        buf = self._shm.buf
        for sp, off in zip(self.specs, self._offsets):
            self.arrays[sp.name] = np.ndarray(sp.shape, dtype=sp.dtype, buffer=buf, offset=off)

    def __getitem__(self, key):
        return self.arrays[key]

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.arrays.clear()
        shm = self._shm
        self._shm = None
        if shm is not None:
            shm.close()

    def unlink(self):
        if self._unlinked:
            return
        self._unlinked = True
        if self._shm is not None:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            return
        if self._create and self.name:
            try:
                tmp = shared_memory.SharedMemory(name=self.name, create=False)
                tmp.close()
                tmp.unlink()
            except FileNotFoundError:
                pass

    def destroy(self):
        if self._shm is not None and self._create and not self._unlinked:
            self._unlinked = True
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._create:
            self.destroy()
        else:
            self.close()


class ShmPool:
    """Pool of per-worker ShmSlot buffers owned by the trainer process, with guaranteed cleanup."""

    def __init__(self, worker_specs_list):
        self.slots = [ShmSlot(specs, create=True) for specs in worker_specs_list]
        self._destroyed = False
        self._atexit_ref = weakref.ref(self)
        atexit.register(_cleanup_pool_ref, self._atexit_ref)

    @property
    def descriptors(self):
        return [(s.name, [(sp.name, sp.shape, sp.dtype.str) for sp in s.specs]) for s in self.slots]

    @staticmethod
    def attach(desc):
        name, raw_specs = desc
        specs = [ShmArraySpec(n, sh, dt) for n, sh, dt in raw_specs]
        return ShmSlot(specs, name=name, create=False)

    def close(self):
        if self._destroyed:
            return
        self._destroyed = True
        for s in self.slots:
            s.destroy()

    def unlink(self):
        for s in self.slots:
            s.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _cleanup_pool_ref(ref):
    pool = ref()
    if pool is not None:
        pool.close()
