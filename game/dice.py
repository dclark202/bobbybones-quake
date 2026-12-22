"""(3.0g, stage G1a) The dice: every random number a match's play reads, as a pure function of
    (the match's dice key, the match's own frame count, the draw's site, the seat's side in the match, the index within the draw).

No stream and no state but the key and the frame count: a match draws the same numbers whatever the other matches of its game draw,
and a copy of a match (given its key and its frame count) draws, for the same frame, site, side and index, the same number as the
match it was copied from (docs/runs/3.0g/BUILD.md G1a; CARD.md section 1, "the same dice").

- The key: a 64-bit number a match, made from the game's seed and the match's index at set-up (match_keys).
- The frame: the match's own count of frames (the game's dice_f, game/game_dice.py).
- The site: a name (a string), numbered by a fixed hash of the name (site_id): a new site moves no other.
- The side: 0 or 1, the seat's side in the match (seat % 2); 2 for a draw that belongs to the match itself (its round's kind, its
  clock).
- The index: the number's place within the draw (a column, a pellet, a candidate), and the draw's count where one site is drawn
  several times in a frame for one owner (game_dice.GameDicePart counts them).

The hash is splitmix64's finaliser chained over the five numbers; the same integers in numpy (uint64) and in torch (int64, two's
complement, logical shifts by masks), so the game and the seats' draws read one function. From the 64-bit hash:
  uniform     (top 53 bits + 1/2) / 2**53, in (0, 1): never 0, never 1
  normal      Box-Muller on two uniforms (the index's lanes 2k and 2k + 1): a standard bell curve
  exponential -log(u)
  Gumbel      -log(-log(u))
Each is an exact draw of its distribution (to the 2**-53 grain of the uniform)."""
import hashlib
import math

import numpy as np

_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_GOLD = 0x9E3779B97F4A7C15
_M64 = (1 << 64) - 1
_SITES = {}
TWO53 = float(2 ** 53)
SIDE_MATCH = 2                                               # (the side of a draw that belongs to the match itself)


def site_id(name):
    """the site's number: the first 8 bytes of blake2b of its name, as an unsigned 64-bit integer (fixed: a new site moves no other)"""
    v = _SITES.get(name)
    if v is None:
        v = _SITES[name] = int.from_bytes(hashlib.blake2b(str(name).encode("utf-8"), digest_size=8).digest(), "little")
    return v


def signed(u):
    """an unsigned 64-bit integer as torch's int64 holds it (two's complement)"""
    u = int(u) & _M64
    return u - (1 << 64) if u >= (1 << 63) else u


# ---------------------------------------------------------------------------------------------------------------------- numpy
_U30, _U27, _U31, _U11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)   # (W-230: the constants made once)
_UC1, _UC2, _UGOLD = np.uint64(_C1), np.uint64(_C2), np.uint64(_GOLD)


def _mix_np(z):
    z = z ^ (z >> _U30)
    z = z * _UC1
    z = z ^ (z >> _U27)
    z = z * _UC2
    return z ^ (z >> _U31)


def _as_u64(v):
    """an integer array as uint64 (a negative int64 as its two's complement bits). (W-230) An int64 array is viewed as uint64, the same
    bits as astype's, without a copy"""
    a = np.asarray(v)
    if a.dtype == np.uint64:
        return a
    if a.dtype == np.int64:
        return a.view(np.uint64)
    return a.astype(np.int64).astype(np.uint64)


def hash_np(key, frame, site, side, idx):
    """the 64-bit hash of (key, frame, site, side, idx), numpy integer arrays broadcast together (uint64)"""
    with np.errstate(over="ignore"):
        k, f, s, d, i = (_as_u64(v) for v in (key, frame, site, side, idx))
        h = _mix_np(k ^ s)
        h = _mix_np(h + f * _UGOLD)
        h = _mix_np(h ^ (d * _UC2))
        h = _mix_np(h + i * _UGOLD)
    return h


def uniform_np(key, frame, site, side, idx):
    """uniform numbers in (0, 1), float64"""
    h = hash_np(key, frame, site, side, idx)
    return ((h >> _U11).astype(np.float64) + 0.5) / TWO53


NORMAL_LANES = 1 << 62                                       # (a normal's two uniforms: lanes 2k and 2k + 1 above this, apart from
#                                                              the uniforms' own indices: one site may hold both kinds)


def normal_np(key, frame, site, side, idx):
    """standard bell-curve numbers (Box-Muller on the index's lanes 2k and 2k + 1, above NORMAL_LANES). (W-230) The two lanes' uniforms
    from one hash (a last axis of two: the integers are exact whatever the shape), each lane then made contiguous in the shape the
    numbers have, so that the log and the cosine are taken on the same arrays as when each lane was hashed on its own"""
    i = np.asarray(idx, np.int64) * 2 + NORMAL_LANES
    ex = lambda v: np.asarray(v)[..., None]                  # noqa: E731
    u = uniform_np(ex(key), ex(frame), site, ex(side), np.stack([i, i + 1], -1))
    u1, u2 = u[..., 0].copy(), u[..., 1].copy()             # (C-contiguous copies that keep a 0-d shape: ascontiguousarray makes it 1-d)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def match_keys(seed, n_matches):
    """[M] uint64: each match's dice key from the game's seed and the match's index"""
    with np.errstate(over="ignore"):
        s = np.uint64(int(seed) & _M64)
        m = np.arange(int(n_matches), dtype=np.uint64)
        return _mix_np(_mix_np(s ^ np.uint64(0x5EED5EED5EED5EED)) + (m + np.uint64(1)) * np.uint64(_GOLD))


# ---------------------------------------------------------------------------------------------------------------------- torch
def _lsr(z, s):
    """the logical right shift of an int64 tensor (torch's >> is arithmetic)"""
    return (z >> s) & ((1 << (64 - s)) - 1)


def _mix_t(z):
    z = z ^ _lsr(z, 30)
    z = z * signed(_C1)
    z = z ^ _lsr(z, 27)
    z = z * signed(_C2)
    return z ^ _lsr(z, 31)


def hash_t(key, frame, site, side, idx):
    """hash_np in torch: int64 tensors (the same bits as hash_np's uint64), broadcast together (site: a number, or an int64 tensor of the
    sites' numbers as their bits)"""
    import torch
    k, f, d, i = (torch.as_tensor(v, dtype=torch.int64) if not torch.is_tensor(v) else v.to(torch.int64) for v in (key, frame, side, idx))
    s = site if torch.is_tensor(site) else signed(site)
    h = _mix_t(k ^ s)
    h = _mix_t(h + f * signed(_GOLD))
    h = _mix_t(h ^ (d * signed(_C2)))
    h = _mix_t(h + i * signed(_GOLD))
    return h


def uniform_t(key, frame, site, side, idx):
    """uniform numbers in (0, 1), float64 tensors"""
    import torch
    h = hash_t(key, frame, site, side, idx)
    return (_lsr(h, 11).to(torch.float64) + 0.5) / TWO53


def normal_t(key, frame, site, side, idx):
    import torch
    i = (idx if torch.is_tensor(idx) else torch.as_tensor(idx, dtype=torch.int64)) * 2 + NORMAL_LANES
    u1 = uniform_t(key, frame, site, side, i)
    u2 = uniform_t(key, frame, site, side, i + 1)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)


def gumbel_t(key, frame, site, side, idx):
    import torch
    return -torch.log(-torch.log(uniform_t(key, frame, site, side, idx)))


class SeatDice:
    """the dice of a set of seats for the seats' own draws (teacher/train/draw30.py, the held draw): each seat's match key, the match's
    frame count, its side (torch int64 tensors [N] on one device). Made from the game's dice (game_dice.GameDicePart.seat_dice) or, in
    the trainer, from the workers' replies joined in seat order"""

    def __init__(self, key, frame, side, device=None):
        import torch
        T_ = lambda v: torch.as_tensor(np.asarray(v).astype(np.int64) if not torch.is_tensor(v) else v, dtype=torch.int64)   # noqa: E731
        self.key, self.frame, self.side = (T_(v).to(device) if device is not None else T_(v) for v in (key, frame, side))
        self.n = int(self.key.shape[0])

    @classmethod
    def made(cls, n, seed, frame=0, device=None):
        """the dice of n seats in matches of two (seat s: match s // 2, side s % 2) with keys made from seed, at a frame: a draw with no game
        behind it (the tests' draws of many seats)"""
        m = np.arange(int(n)) // 2
        return cls(match_keys(int(seed), int(m[-1]) + 1 if n else 0)[m].view(np.int64), np.full(int(n), int(frame), np.int64),
                   np.arange(int(n)) % 2, device=device)

    @classmethod
    def of(cls, arr, device=None):
        """from the game's seat_dice array [N, 3] int64 (key as int64 bits, frame, side)"""
        a = np.asarray(arr, np.int64)
        return cls(a[:, 0], a[:, 1], a[:, 2], device=device)

    def rows(self, r):
        """the dice of the rows r (a LongTensor or None: all)"""
        if r is None:
            return self
        out = SeatDice.__new__(SeatDice)
        out.key, out.frame, out.side = self.key[r], self.frame[r], self.side[r]
        out.n = int(out.key.shape[0])
        return out

    def _idx(self, k):
        import torch
        return torch.arange(int(k), dtype=torch.int64, device=self.key.device)[None, :]

    def _u(self, sid, idx, lanes=False):
        """(W-230) the uniforms of site number(s) sid at the index idx for every seat: idx None, [N]; else idx a numpy int64 [1, K] (and sid
        a number or a numpy uint64 [1, K]), [N, K]; lanes: a normal's two lanes (2 i + NORMAL_LANES and the next) as two arrays of that
        shape. On the CPU the hash's integers are worked out by numpy (hash_np, the same function: "the same integers in numpy and in
        torch") and the uniforms (exact: a 53-bit integer plus 1/2 over 2**53) handed to torch, each contiguous in the shape torch's own
        hash gave it; on another device by torch's hash. The same numbers to the bit either way; only the cost differs"""
        import torch
        dev = self.key.device
        i = np.zeros((1,), np.int64) if idx is None else idx
        if lanes:
            i = i * 2 + NORMAL_LANES
        if _numpy_hash(dev):
            npv = self.__dict__.get("_npv")                  # (numpy's views of key, frame, side: made again if one is another tensor)
            if npv is None or npv[0][0] is not self.key or npv[0][1] is not self.frame or npv[0][2] is not self.side:
                npv = self._npv = ((self.key, self.frame, self.side), (self.key.numpy(), self.frame.numpy(), self.side.numpy()))
            k_, f_, d_ = npv[1]
            if idx is None:
                ex = (lambda v: v[:, None]) if lanes else (lambda v: v)    # noqa: E731
                i0 = i.reshape(()) if not lanes else i.reshape((1,))
            else:
                ex = (lambda v: v[:, None, None]) if lanes else (lambda v: v[:, None])   # noqa: E731
                i0 = i
            if lanes:
                u = uniform_np(ex(k_), ex(f_), sid if np.ndim(sid) == 0 else np.asarray(sid)[..., None], ex(d_), np.stack([i0, i0 + 1], -1))
                return (torch.from_numpy(np.ascontiguousarray(u[..., 0])), torch.from_numpy(np.ascontiguousarray(u[..., 1])))
            return torch.from_numpy(np.ascontiguousarray(uniform_np(ex(k_), ex(f_), sid, ex(d_), i0)))
        if idx is None:
            k_, f_, d_, it = self.key, self.frame, self.side, int(i.reshape(-1)[0])
        else:
            k_, f_, d_, it = self.key[:, None], self.frame[:, None], self.side[:, None], torch.from_numpy(i).to(dev)
        st = sid if np.ndim(sid) == 0 else torch.from_numpy(np.asarray(sid).view(np.int64)).to(dev)
        if lanes:
            return uniform_t(k_, f_, st, d_, it), uniform_t(k_, f_, st, d_, it + 1)
        return uniform_t(k_, f_, st, d_, it)

    def uniform(self, site, k=None):
        """[N] (k None) or [N, k] uniforms of site for every seat"""
        return self._u(site_id(site), None if k is None else np.arange(int(k), dtype=np.int64)[None, :])

    def normal(self, site, k=None):
        import torch
        u1, u2 = self._u(site_id(site), None if k is None else np.arange(int(k), dtype=np.int64)[None, :], lanes=True)
        return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)

    def gumbel(self, site, k):
        """[N, k] Gumbel numbers of site: one a seat and option"""
        import torch
        return -torch.log(-torch.log(self._u(site_id(site), np.arange(int(k), dtype=np.int64)[None, :])))

    def gumbels(self, sites, ks):
        """[[N, k] for each (site, k) of sites and ks in turn]: each equal to the bit to gumbel(site, k) (W-230, the frame's draw: one
        hash for every site's columns at once). The hash's integers are exact whatever the shape it is worked out on (each site's
        number in its own columns, each option's index in its own), and so the uniforms (a 53-bit integer, plus 1/2, over 2**53: no
        rounding); the two logs, whose result can depend on the shape the vector code is given, are taken on each site's own contiguous
        [N, k] block, the shape gumbel() takes them on"""
        import torch
        key = (tuple(sites), tuple(int(k) for k in ks))
        cols = _COLS.get(key)
        if cols is None:
            sid = np.array([site_id(s) for s, k in zip(sites, ks) for _ in range(int(k))], np.uint64)[None, :]
            idx = np.concatenate([np.arange(int(k), dtype=np.int64) for k in ks])[None, :]
            offs = np.concatenate([[0], np.cumsum([int(k) for k in ks])]).astype(int).tolist()
            cols = _COLS[key] = (sid, idx, offs)
        sid, idx, offs = cols
        u = self._u(sid, idx)
        return [-torch.log(-torch.log(u[:, offs[j]:offs[j + 1]].contiguous())) for j in range(len(offs) - 1)]


_COLS = {}                                                   # (SeatDice.gumbels: each (sites, ks)'s columns, made once)


def _numpy_hash(dev):
    """(W-230) SeatDice's hash worked out by numpy: its tensors on the CPU (numpy reads them without a copy)"""
    return dev.type == "cpu"
