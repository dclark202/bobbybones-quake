"""Packed shared-memory rollout IPC for sim/train_duel_rnn.py (--shm-rollout 1).

Replaces 11,520 per-update mp.Pipe pickle round-trips (30 workers x 384 frames) and
~288,000 trainer-side np.concatenate() calls with two 64-byte-aligned OS shared-memory
blocks (one trainer->worker input block, one worker->trainer output block).

Workers write directly into their contiguous row slice [w_off[w] : w_off[w+1]] of each
[N, ...] array and signal completion over the existing mp.Pipe with a tiny control
message (None on normal frames, or a small dict only on tick/kill frames).
"""
import atexit
import os
import uuid
from multiprocessing import shared_memory

import numpy as np


def _align64(n):
    return (n + 63) & ~63


def _layout(N, specs):
    """specs: {name: (tail_shape_tuple, dtype_str)} -> (total_bytes, {name: (offset, full_shape, dtype_str)})"""
    off = 0
    lay = {}
    for name, (tail, dt_s) in specs.items():
        full_shape = (int(N),) + tuple(int(x) for x in tail)
        dt = np.dtype(dt_s)
        nbytes = int(np.prod(full_shape)) * dt.itemsize
        lay[name] = (off, full_shape, dt.str)
        off = _align64(off + max(nbytes, 1))
    return max(off, 64), lay


class ShmRollout:
    """Zero-pickle, zero-concat shared-memory transport between trainer and N workers."""

    def __init__(self, N, w_off, in_specs, out_specs, create=True, names=None, worker_idx=None):
        self.N = int(N)
        self.w_off = [int(x) for x in w_off]
        self.in_specs = {k: (tuple(int(x) for x in sh), np.dtype(dt).str) for k, (sh, dt) in in_specs.items()}
        self.out_specs = {k: (tuple(int(x) for x in sh), np.dtype(dt).str) for k, (sh, dt) in out_specs.items()}
        self._creator = bool(create)
        self._closed = False
        self.worker_idx = worker_idx
        self._w0 = self.w_off[worker_idx] if worker_idx is not None else 0
        self._w1 = self.w_off[worker_idx + 1] if worker_idx is not None else self.N

        in_bytes, self._in_lay = _layout(self.N, self.in_specs)
        out_bytes, self._out_lay = _layout(self.N, self.out_specs)

        if create:
            tag = "{}_{}".format(os.getpid(), uuid.uuid4().hex[:8])
            in_name = "bb_in_" + tag
            out_name = "bb_out_" + tag
            self._shm_in = shared_memory.SharedMemory(name=in_name, create=True, size=in_bytes)
            self._shm_out = shared_memory.SharedMemory(name=out_name, create=True, size=out_bytes)
            self._names = (self._shm_in.name, self._shm_out.name)
        else:
            in_name, out_name = names
            self._shm_in = shared_memory.SharedMemory(name=in_name, create=False)
            self._shm_out = shared_memory.SharedMemory(name=out_name, create=False)
            self._names = (in_name, out_name)

        self.in_bufs = {
            k: np.ndarray(sh, dtype=np.dtype(dt), buffer=self._shm_in.buf, offset=off)
            for k, (off, sh, dt) in self._in_lay.items()
        }
        self.out_bufs = {
            k: np.ndarray(sh, dtype=np.dtype(dt), buffer=self._shm_out.buf, offset=off)
            for k, (off, sh, dt) in self._out_lay.items()
        }
        if create:
            for arr in self.in_bufs.values():
                arr.fill(0)
            for arr in self.out_bufs.values():
                arr.fill(0)
        self._in_views = {k: arr[self._w0:self._w1] for k, arr in self.in_bufs.items()}
        self._out_views = {k: arr[self._w0:self._w1] for k, arr in self.out_bufs.items()}
        atexit.register(self.close)

    def meta(self):
        """Serializable metadata sent once to each worker on shm_init."""
        return dict(N=self.N, w_off=self.w_off, in_specs=self.in_specs, out_specs=self.out_specs, names=self._names)

    @classmethod
    def attach(cls, meta, worker_idx):
        return cls(meta["N"], meta["w_off"], meta["in_specs"], meta["out_specs"],
                   create=False, names=meta["names"], worker_idx=int(worker_idx))

    def has_in(self, name):
        return name in self.in_bufs

    def has_out(self, name):
        return name in self.out_bufs

    def in_slice(self, name):
        return self._in_views[name]

    def out_slice(self, name):
        return self._out_views[name]

    def put_in(self, name, arr):
        np.copyto(self.in_bufs[name], arr, casting="unsafe")

    def put_out(self, name, arr):
        dst = self._out_views[name]
        if arr is None:
            dst.fill(0)
        else:
            np.copyto(dst, arr, casting="unsafe")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.in_bufs.clear()
        self.out_bufs.clear()
        self._in_views.clear()
        self._out_views.clear()
        for shm in (getattr(self, "_shm_in", None), getattr(self, "_shm_out", None)):
            if shm is None:
                continue
            try:
                shm.close()
            except Exception:
                pass
            if self._creator:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
