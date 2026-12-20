"""(ex_3.0_3, DEVIATIONS.md 35) The game's own projectile flown at a point over recorded play: a game with one pair of seats a lane, each shot's
shooter and enemy put where the recording had them on every frame (nothing else of the game runs), the shot fired by the game's own launch
(_shot_projectile) and flown by its own frame of flight (_step_projectiles) until it bursts. Used by tests/ex303/test_predicts_enemy.py."""
import types

import numpy as np


class OwnShots:
    def __init__(self, E, mp, lanes=64, seed=5):
        self.E, self.g, self.lanes = E, E.new_game(mp, lanes, seed), lanes
        self.me, self.foe = np.arange(0, 2 * lanes, 2), np.arange(1, 2 * lanes, 2)

    def fly(self, S, duck, hp, shots, seconds=3.2):
        """S [frames, seats, 7], duck, hp [frames, seats]: the recording; shots: [(t: the frame the inputs were read on, shooter, enemy, weapon, the view's
        direction)] -> a dict a shot: dealt (points, his splash with it), direct (bool), own (points to himself), path [k, 3] (where the shot was at the end of
        each frame from t + 1), end (frame it burst on less t, or None), dead (the enemy died before that)"""
        out = []
        for a in range(0, len(shots), self.lanes):
            out += self._volley(S, duck, hp, shots[a:a + self.lanes], int(round(seconds / self.E.DT)))
        return out

    def _volley(self, S, duck, hp, shots, frames):
        E, g = self.E, self.g
        g.ra[:] = False
        g.rnew[:] = False
        g.script[:] = 0
        if getattr(g, "rsp_wait", None) is not None:
            g.rsp_wait[:] = 0
        R = [dict(dealt=0.0, direct=False, own=0.0, path=[], end=None, dead=False) for _ in shots]
        aim = np.zeros((g.n, 3), np.float32)
        for j, x in enumerate(shots):
            aim[2 * j] = np.asarray(x[4], np.float32)
        live = np.ones(len(shots), bool)
        state = np.array(g.state, np.float32)
        for k in range(1, frames + 1):
            before = state.copy()
            for j, (t, i, f, _w, _d) in enumerate(shots):
                if t + k >= len(S):
                    live[j] = False
                    continue
                state[2 * j, :7], state[2 * j + 1, :7] = S[t + k, i, :7], S[t + k, f, :7]
                before[2 * j, :7], before[2 * j + 1, :7] = S[t + k - 1, i, :7], S[t + k - 1, f, :7]
                g.duck[2 * j], g.duck[2 * j + 1] = duck[t + k, i], duck[t + k, f]
                if hp[t + k, f] <= 0 and live[j]:
                    R[j]["dead"], live[j] = True, False
            g.hp[:] = 100000
            g.armor[:] = 0
            g.state = state
            n = g.n
            book = dict(kicked=False, dmg_taken=np.zeros(n), dmg_enemy=np.zeros(n), dmg_self=np.zeros(n), attacker=np.full(n, -1), kill_w={}, by={},
                        by_w={}, killer=np.full(n, -1))      # (the game's own: game_weapons._step_telefrags_falls_lava)
            rec = types.SimpleNamespace(state=state, state_before=before, damage_book=book)
            if k == 1:
                eye = before[:, :3] + (state[:, :3] - before[:, :3]) / 3.0
                eye[:, 2] += np.where(g.duck[:n], E.VIEW_H_DUCK, E.VIEW_H)
                for j, (t, i, f, w, _d) in enumerate(shots):
                    if live[j]:
                        g._shot_projectile(rec, 2 * j, w, 1, E.WEAPONS[w], [2 * j + 1], eye.astype(np.float32), aim)
            g._step_projectiles(rec)
            direct = [s for s, _w in book.get("direct", [])]
            for j in range(len(shots)):
                if not live[j]:
                    continue
                R[j]["path"].append(np.array(g.rp[2 * j, 0], np.float64))
                if not g.ra[2 * j, 0]:
                    R[j].update(end=k, dealt=float(book["dmg_taken"][2 * j + 1]), own=float(book["dmg_taken"][2 * j]), direct=2 * j in direct)
                    live[j] = False
            if not live.any():
                break
            state = np.array(state, np.float32)
        return R
