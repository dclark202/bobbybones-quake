"""(3.0g, stage G1a) The match's dice on the game: methods of the game (DuelEnv). Every random number a match's play reads is drawn here,
from game/dice.py: a pure function of (the match's dice key, the match's own frame count, the draw's site, the seat's side in the
match, the index within the draw). No stream: a match draws the same numbers whatever the other matches of its game do.

- dice_key [M] uint64: each match's key, made from the game's seed and the match's index at set-up (dice.match_keys); a copy of a
  match takes its source's.
- dice_f [M] int64: each match's own frame count, one more at the start of every frame (dice_tick: step() calls it; the server's
  frame calls it, server/seat.py); a copy takes its source's.
- The count of a site's draws within a frame, per owner (a seat, or a match for the match's own draws): the second draw of one site
  for one owner in a frame takes the next indices (_dice_occ). Cleared at every frame's start.

The draws: dice_u, dice_n (arrays a seat), dice_mu (arrays a match), dice_view (one owner's draws in numpy Generator's own calls:
random, uniform, integers, choice, permutation, normal, standard_normal, exponential, each call taking the next indices), seat_dice
(each seat's key, frame and side for the seats' own draws, teacher/train/draw30.py)."""
import numpy as np

import dice as _dice

_OCC_SHIFT = 32                                              # (the index: the draw's count within the frame above bit 32, its place below)


class DiceView:
    """one owner's draws at one site in this frame, with numpy Generator's calls (each call takes the next indices). Made by
    GameDicePart.dice_view"""

    def __init__(self, key, frame, site, side, base):
        self.key, self.frame, self.site, self.side, self.base = key, frame, site, side, int(base)
        self.k = 0

    def _take(self, size):
        shape = () if size is None else ((int(size),) if np.ndim(size) == 0 else tuple(int(x) for x in size))
        n = int(np.prod(shape)) if shape else 1
        idx = self.base + self.k + np.arange(n, dtype=np.int64)
        self.k += n
        return shape, idx

    def random(self, size=None):
        shape, idx = self._take(size)
        u = _dice.uniform_np(self.key, self.frame, self.site, self.side, idx)
        return float(u[0]) if shape == () else u.reshape(shape)

    def uniform(self, low=0.0, high=1.0, size=None):
        u = self.random(size)
        return low + (high - low) * u

    def integers(self, low, high=None, size=None):
        if high is None:
            low, high = 0, low
        u = self.random(size)
        v = np.minimum(np.floor(np.asarray(u) * (high - low)).astype(np.int64), high - low - 1) + low
        return int(v) if size is None else v

    def standard_normal(self, size=None):
        shape, idx = self._take(size)
        z = _dice.normal_np(self.key, self.frame, self.site, self.side, idx)
        return float(z[0]) if shape == () else z.reshape(shape)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.standard_normal(size)

    def exponential(self, scale=1.0, size=None):
        return -np.log(self.random(size)) * scale

    def permutation(self, x):
        a = np.arange(int(x)) if np.ndim(x) == 0 else np.asarray(x)
        if not len(a):
            return a.copy()
        return a[np.argsort(self.random(len(a)), kind="stable")]

    def choice(self, a, size=None, replace=True, p=None):
        """numpy's choice: a an int (range) or a sequence; p the odds (inverse of the cumulative odds, as numpy's own); without
        replacement: the first size of a permutation (p not supported there)"""
        pool = np.arange(int(a)) if np.ndim(a) == 0 else np.asarray(a)
        if not replace:
            if p is not None:
                raise ValueError("dice_view.choice: odds without replacement are not drawn here")
            out = self.permutation(pool)[:int(size)]
            return out
        if p is None:
            k = self.integers(len(pool), size=size)
        else:
            cdf = np.cumsum(np.asarray(p, np.float64))
            cdf = cdf / cdf[-1]
            u = self.random(size)
            k = np.minimum(np.searchsorted(cdf, u, side="right"), len(pool) - 1)
        return pool[k] if size is not None else pool[int(k)]


class GameDicePart:
    """the match's dice (see the module's note)"""

    def _dice_setup(self, seed):
        """the matches' keys from the game's seed; every match at frame 0
        Sets on the game: dice_f, dice_key, _dice_cnt"""
        self.dice_key = _dice.match_keys(int(seed), self.M)
        self.dice_f = np.zeros(self.M, np.int64)
        self._dice_cnt = {}

    def dice_tick(self):
        """a new frame of every match: its frame count one more, the sites' counts cleared (step() calls it first; the server's frame)"""
        self.dice_f = self.dice_f + 1
        self._dice_cnt = {}

    def _dice_owner(self, seats=None, matches=None):
        """(key, frame, side, owner) arrays of the owners: seats (side seat % 2) or matches (side 2; owner n + match)"""
        if matches is not None:
            m = np.asarray(matches, np.int64).reshape(-1)
            return self.dice_key[m], self.dice_f[m], np.full(len(m), _dice.SIDE_MATCH, np.int64), m + self.n
        s = np.arange(self.n) if seats is None else np.asarray(seats, np.int64).reshape(-1)
        m = s // self.G
        return self.dice_key[m], self.dice_f[m], s % self.G, s

    def _dice_occ(self, sid, owners):
        """this frame's count of draws of site sid for each owner before this one (and the count raised): [len(owners)] int64. An owner
        twice in one call counts twice, in its order"""
        cnt = self._dice_cnt.get(sid)
        if cnt is None:
            cnt = self._dice_cnt[sid] = np.zeros(self.n + self.M, np.int64)
        owners = np.asarray(owners, np.int64)
        occ = cnt[owners].copy()
        ol = owners.tolist()
        if len(set(ol)) != len(ol):                          # (an owner twice: its second takes the next count)
            seen = {}
            for j, o in enumerate(ol):
                occ[j] += seen.get(o, 0)
                seen[o] = seen.get(o, 0) + 1
            np.add.at(cnt, owners, 1)
        else:                                                # (W-230: each owner once, the usual case: the same counts as np.add.at's)
            cnt[owners] += 1
        return occ

    def _dice_arr(self, kind, site, seats=None, k=None, matches=None):
        sid = _dice.site_id(site)
        key, fr, side, own = self._dice_owner(seats, matches)
        base = self._dice_occ(sid, own) << _OCC_SHIFT
        if k is None:
            idx = base
            fn = _dice.uniform_np if kind == "u" else _dice.normal_np
            return fn(key, fr, sid, side, idx)
        kk = np.arange(int(np.prod(k)) if np.ndim(k) else int(k), dtype=np.int64)
        idx = base[:, None] + kk[None, :]
        fn = _dice.uniform_np if kind == "u" else _dice.normal_np
        out = fn(key[:, None], fr[:, None], sid, side[:, None], idx)
        return out.reshape((len(own),) + ((int(k),) if np.ndim(k) == 0 else tuple(k)))

    def dice_skip(self, site, seats=None):
        """(W-243) a draw of site for the seats not made: this frame's counts raised as dice_u's or dice_n's would (one a seat), no
        number worked out: every later draw of the frame, and the counts themselves, the same as if it had been made"""
        self._dice_occ(_dice.site_id(site), self._dice_owner(seats)[3])

    def dice_u(self, site, seats=None, k=None):
        """uniforms in (0, 1) of site: one a seat [len(seats)] (k None) or k a seat [len(seats), k] (k may be a shape); seats None: all"""
        return self._dice_arr("u", site, seats, k)

    def dice_n(self, site, seats=None, k=None):
        """standard bell-curve numbers of site, as dice_u"""
        return self._dice_arr("n", site, seats, k)

    def dice_mu(self, site, matches=None, k=None):
        """uniforms of site that belong to the matches themselves (side 2): one a match, or k a match; matches None: all"""
        return self._dice_arr("u", site, None, k, matches=np.arange(self.M) if matches is None else matches)

    def dice_choice(self, site, seats, options, p=None):
        """one of options a seat (evenly, or by the odds p, as numpy's choice: the inverse of the cumulative odds) -> [len(seats)]"""
        opts = np.asarray(options)
        u = self.dice_u(site, seats)
        if p is None:
            k = np.minimum(np.floor(u * len(opts)).astype(np.int64), len(opts) - 1)
        else:
            cdf = np.cumsum(np.asarray(p, np.float64))
            k = np.minimum(np.searchsorted(cdf / cdf[-1], u, side="right"), len(opts) - 1)
        return opts[k]

    def dice_view(self, site, seat=None, match=None):
        """one owner's draws at site in this frame (a seat, or a match's own), with numpy Generator's calls (DiceView)"""
        sid = _dice.site_id(site)
        if match is not None:
            key, fr, side, own = self._dice_owner(matches=[int(match)])
        else:
            key, fr, side, own = self._dice_owner(seats=[int(seat)])
        base = int(self._dice_occ(sid, own)[0]) << _OCC_SHIFT
        return DiceView(key[0], fr[0], sid, side[0], base)

    def seat_dice(self):
        """[n, 3] int64: each seat's match key (its bits), the match's frame count, its side: what the seats' own draws are keyed by
        (teacher/train/draw30.py; the trainer joins the workers' in seat order)"""
        m = np.arange(self.n) // self.G
        return np.stack([self.dice_key[m].view(np.int64), self.dice_f[m], np.arange(self.n) % self.G], 1).astype(np.int64)
