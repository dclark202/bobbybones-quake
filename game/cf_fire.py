"""(3.0f, S2; card 2b) Fire now or hold, for the weapon in his hand. Methods of the game (DuelEnv), part of GameCounterfactualsPart.

A click weapon (rocket launcher, railgun, shotgun, grenade launcher), on a frame it can fire by the game's own test (no switch this
frame, its reload over this frame, ammo, owned: game_weapons.py about 324-328) with his fire finger free (game_keys._fingers: its hold
counted on by one frame): "fire now" is the value of the shot leaving now (his real view); "hold" is the value of the shot of the first
frame within the weapon's reload on which his seen crosshair crosses its aim point (the same crossing as 2a; the rocket: the body lead
point or the floor point, the better), 0 if none. A beam (lightning gun, machine guns, plasma gun), on a frame his fire finger is free:
"fire" is the value of the shots its reload lets leave over the four frames of the finger's hold (FIRE_HOLD) with his real views,
less MISS_SHARE x the weapon's damage a hit for every shot that misses (twice that at or under MISS_LOW_AMMO of a full load; the
machine guns: the expected misses); "hold" is 0. Every value is cf_common.window_value's (the stack's cap, the faster kill's edge, his
own splash at 0.9), counted from the frame judged. The gauntlet has no label (neither kind).
cff [frame, seat, 2]: (hold, fire); cff_due: the frame is judged; cff_ok: its label is finished."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from cf_common import RLF, SHOT_RING, LABEL_RING, MISS_SHARE, MISS_LOW_AMMO, window_value  # noqa: E402
from cf_weapon import CLICK_W  # noqa: E402

BEAM_FRAMES = 4                                              # the fire finger's hold (settings/game.toml FIRE_HOLD), frames judged


def reload_frames(w):
    """the frames of weapon w's reload (its W_REFIRE): the click weapons' hold window"""
    return int(round(float(W_REFIRE[w]) / DT))


class GameCFFirePart:
    """2b (see the module's note)"""

    def _cf_fire_close(self):
        C = self.cf
        t = C.t
        for w in CLICK_W:
            t0 = t - reload_frames(w)
            r0 = t0 % SHOT_RING
            if t0 >= 0 and C.fr_t[r0] == t0:
                seats = np.nonzero(C.click_ok[r0] & (C.held1[r0] == w) & C.on[r0])[0]
                if len(seats):
                    C.pending_f.append(("click", t0, w, seats))
        t0 = t - (BEAM_FRAMES - 1)
        r0 = t0 % SHOT_RING
        if t0 >= 0 and C.fr_t[r0] == t0:
            seats = np.nonzero(C.beam_ok[r0] & C.on[r0])[0]
            if len(seats):
                C.pending_f.append(("beam", t0, -1, seats))
        keep = []
        for kind, t0, w, seats in C.pending_f:
            if t - t0 >= SHOT_RING - 1 or C.lab_t[t0 % LABEL_RING] != t0:
                continue
            done = self._cf_click(t0, w, seats) if kind == "click" else self._cf_beam(t0, seats)
            if (~done).any():
                keep.append((kind, t0, w, seats[~done]))
        C.pending_f = keep

    def _cf_stop_before(self, t0, seats, nfr):
        """[len(seats), nfr] bool: his shooting has stopped before frame t0 + j (his death, the round's end or the enemy's death on an
        earlier frame of the window)"""
        C = self.cf
        frames = t0 + np.arange(nfr)
        rf = frames % SHOT_RING
        ev = (C.me_died[rf][:, seats] | C.done[rf][:, seats] | C.en_died[rf][:, seats]).T
        return np.concatenate([np.zeros((len(seats), 1), bool), np.cumsum(ev, 1)[:, :-1] > 0], 1)

    def _cf_click(self, t0, w, seats):
        """a click weapon's frames t0 for these seats: finished where its shots have landed -> [len(seats)] finished"""
        C = self.cf
        R = reload_frames(w)
        r0, li = t0 % SHOT_RING, t0 % LABEL_RING
        k = len(seats)
        frames = t0 + np.arange(R + 1)
        rf = frames % SHOT_RING
        stop = self._cf_stop_before(t0, seats, R + 1)
        alive = C.alive0[rf][:, seats].T & ~stop
        vs = (RL, RLF) if w == RL else (w,)
        fire_ok = C.shot_done[r0][seats, w]
        ev = [(C.shot_e[r0][seats, w], C.shot_s[r0][seats, w], C.shot_land[r0][seats, w], fire_ok)]
        done = fire_ok.copy()
        for v in vs:
            cr = C.cross[rf][:, seats, v].T & alive
            cr[:, 0] = False                                 # (holding: the first crossing after this frame)
            first = cr.argmax(1)
            has = cr.any(1)
            rr = rf[first]
            e, s_, land, ok = C.shot_e[rr, seats, v], C.shot_s[rr, seats, v], C.shot_land[rr, seats, v], C.shot_done[rr, seats, v]
            done &= ~has | ok
            ev.append((e, s_, land, has & ok))
        cut = self._cf_cut(t0, seats, min(C.t, t0 + SHOT_RING - 2))
        hp0, ar0 = C.en_hp0[r0][seats], C.en_ar0[r0][seats]
        m = len(ev)                                          # (fire now, and each hold point: one row a window, worked out together)
        cat = lambda i: np.concatenate([x[i] for x in ev])[:, None]       # noqa: E731
        vals = window_value(cat(0), cat(1), cat(2), cat(3), np.full(k * m, t0), np.tile(hp0, m), np.tile(ar0, m), np.tile(cut, m))[0]
        vals = vals.reshape(m, k)
        fire_v = vals[0]
        hold_v = vals[1:].max(0)
        d = np.nonzero(done)[0]
        C.cff[li][seats[d], 0], C.cff[li][seats[d], 1] = hold_v[d], fire_v[d]
        C.cff_ok[li][seats[d]] = True
        return done

    def _cf_beam(self, t0, seats):
        """a beam's frames t0 for these seats: the shots its reload lets leave over the finger's hold -> [len(seats)] finished"""
        C = self.cf
        r0, li = t0 % SHOT_RING, t0 % LABEL_RING
        k = len(seats)
        w = C.held1[r0][seats]
        switched = C.held0[r0][seats] != w
        cool = np.where(switched, np.maximum(C.cool0[r0][seats], C.fcd0[r0][seats] + np.float32(SWITCH)), C.cool0[r0][seats]).astype(np.float32)
        ammo = C.ammo0[r0][seats, w].astype(np.float64)
        low = ammo <= MISS_LOW_AMMO * AMMO_MAX[w]
        price = MISS_SHARE * W_DMG[w] * np.where(low, 2.0, 1.0)
        refire = W_REFIRE[w].astype(np.float32)
        slow_w = W_REFIRE[w] >= 0.4
        frames = t0 + np.arange(BEAM_FRAMES)
        rf = frames % SHOT_RING
        stop = self._cf_stop_before(t0, seats, BEAM_FRAMES)
        E, S_, L_, OK = (np.zeros((k, BEAM_FRAMES), np.float32), np.zeros((k, BEAM_FRAMES), np.float32),
                         np.zeros((k, BEAM_FRAMES), np.int64), np.zeros((k, BEAM_FRAMES), bool))
        miss = np.zeros(k)
        done = np.ones(k, bool)
        for j in range(BEAM_FRAMES):
            r = rf[j]
            cool = np.maximum(np.float32(0.0), cool - DT).astype(np.float32)
            can = (cool <= 1e-4) & (ammo > 0) & C.alive0[r][seats] & ~stop[:, j]
            ok = C.shot_done[r][seats, w]
            done &= ~can | ok
            E[:, j], S_[:, j], L_[:, j], OK[:, j] = C.shot_e[r][seats, w], C.shot_s[r][seats, w], C.shot_land[r][seats, w], can & ok
            miss += np.where(can & ok, 1.0 - C.shot_p[r][seats, w], 0.0)
            spread = np.where(slow_w & C.slow[r][seats], C.jit[r][seats], np.float32(0.0)).astype(np.float32)
            cool = np.where(can, refire + spread, cool).astype(np.float32)
            ammo = ammo - can
        cut = self._cf_cut(t0, seats, min(C.t, t0 + SHOT_RING - 2))
        val = window_value(E, S_, L_, OK, np.full(k, t0), C.en_hp0[r0][seats], C.en_ar0[r0][seats], cut)[0] - price * miss
        d = np.nonzero(done)[0]
        C.cff[li][seats[d], 0], C.cff[li][seats[d], 1] = 0.0, val[d]
        C.cff_ok[li][seats[d]] = True
        return done
