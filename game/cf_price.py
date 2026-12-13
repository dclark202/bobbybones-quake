"""(3.0f, S2; card 2e and 3e, second review G-03; docs/runs/3.0f/BUILD.md ANSWERS 10) The truth side of the price of a missing rocket
launcher, railgun and lightning gun, and whether each one's pad could have been reached. Methods of the game (DuelEnv), part of
GameCounterfactualsPart.

The price (cfp_price [frame, seat, 3], float32: rocket launcher, railgun, lightning gun): a fading average, a minute of play long
(PRICE_TAU, faded on every frame he is alive), of what the weapon would have dealt (2a's cfw) above the best weapon he has loaded, on the
frames he lacks it (does not own it, or owns it with no ammo) and has the enemy in view (the frame's start, the game's own "visible"); 0
for a weapon he has loaded. It is carried through his deaths and set to 0 when a game starts (the match's clock back at its start). Fed
by 2a's truth, the price on frame t holds the labels of the frames up to t - 59 (a window is finished 1.5 s later; one still waiting
for its shells adds nothing). A map without the weapon (no pad of it, or the lightning gun where it does not exist for him): 0. This is
the lesson of his own estimate of the price (S4, S5), never an input.

The pad's reach (cfp_ok [frame, seat, 3], with cfp_due): from where he is at the frame's end, the route field's seconds to the weapon's
pad (game_base3_route: the same table his item choice reads); the pad counts as reached when the weapon is up there on the frame he would
arrive (the item's real state then: taken by the enemy before and not back, it is not). Finished when that frame has been played;
cfp_due false where he is dead, the map has no such pad or no way to it."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from cf_common import SHOT_RING, LABEL_RING, WINDOW  # noqa: E402

PRICE_W = (RL, RG, LG)
PRICE_TAU = 60.0                                             # the price's fading: a minute of play
ITEM_RING = 1024                                             # frames of the items' state kept (an arrival up to 25 s later)


class GameCFPricePart:
    """2e/2f's truth side (see the module's note)"""

    def _cf_price_end(self, rec):
        C, n, t = self.cf, self.n, self.cf.t
        r, li = t % SHOT_RING, t % LABEL_RING
        if not hasattr(C, "price"):
            C.price = np.zeros((n, 3), np.float64)
            C.cfp_price = np.zeros((LABEL_RING, n, 3), np.float32)
            C.px = np.zeros((LABEL_RING, n, 3), np.float32)      # (each frame's feed of the price, by the frame of its label: the ledger's)
            C.cfp_due = np.zeros((LABEL_RING, n, 3), bool)
            C.cfp_ok = np.zeros((LABEL_RING, n, 3), bool)
            C.cfp_at = np.full((LABEL_RING, n, 3), -1, np.int64)
            C.vis0 = np.zeros((SHOT_RING, n), bool)
            C.item_up = np.zeros((ITEM_RING,) + np.asarray(self.item_up).shape, bool)
            C.item_t = np.full(ITEM_RING, -1, np.int64)
            C.g_tick = np.asarray(self.g_tick).copy()
            C.on_map = np.array([self._cf_map_has(w) for w in PRICE_W], bool)
        on_map = np.repeat(C.on_map[None, :], n, 0)
        if hasattr(self, "lgpg_off"):                       # (the lightning gun where it does not exist for him: game/lgpg.py)
            on_map[:, PRICE_W.index(LG)] &= ~np.asarray(self.lgpg_off(), bool)[:n]
        C.vis0[r] = self._cf_s0["vis"]
        C.item_up[t % ITEM_RING], C.item_t[t % ITEM_RING] = np.asarray(self.item_up), t
        # ---- the price: a game's start sets it to 0; faded on alive frames; fed by the label of frame t - (WINDOW - 1)
        match = np.arange(n) // (self._others_arr().shape[1] + 1)
        start = (np.asarray(self.g_tick) < C.g_tick)[match] | ((np.asarray(self.g_tick) == 0) & (np.asarray(self.game) > 0))[match]
        C.g_tick = np.asarray(self.g_tick).copy()
        C.price[start] = 0.0
        rho = math.exp(-DT / PRICE_TAU)
        x = np.zeros((n, 3))
        t0 = t - (WINDOW - 1)
        if t0 >= 0 and C.fr_t[t0 % SHOT_RING] == t0 and C.lab_t[t0 % LABEL_RING] == t0:
            r0, l0 = t0 % SHOT_RING, t0 % LABEL_RING
            ok = C.cfw_ok[l0] & C.vis0[r0]
            loaded = C.has0[r0] & ((C.ammo0[r0] >= 1.0) | (np.arange(NW) == G)[None, :])
            best = np.where(loaded, C.cfw[l0], -np.inf).max(1)
            for j, w in enumerate(PRICE_W):
                lacks = ~loaded[:, w]
                x[:, j] = np.where(ok & lacks & on_map[:, j], np.maximum(0.0, C.cfw[l0][:, w] - best), 0.0)
            C.px[l0] = x
        alive = C.alive0[r]
        C.price = np.where(alive[:, None], rho * C.price + (1.0 - rho) * x, C.price)
        C.price = np.where(on_map, C.price, 0.0)
        C.price_x = x                                        # (this frame's feed, for the ledger: cf ledger.py)
        C.cfp_price[li] = C.price
        # ---- the pads' reach from here, in hindsight
        C.cfp_due[li], C.cfp_ok[li], C.cfp_at[li] = False, False, -1
        R = self.route
        if R is not None:
            pos = np.asarray(rec.state)[:n, :3].astype(np.float32)
            node = R.locate(pos)
            for j, w in enumerate(PRICE_W):
                label = WEAPONS[w].upper()
                if label not in self.route_goal:
                    continue
                g = self.route_goal.index(label)
                secs = np.asarray(R.T[g, node], np.float64)
                reach = alive & (secs < (ITEM_RING - 2) * DT) & on_map[:, j]
                C.cfp_due[li][:, j] = reach
                C.cfp_at[li][:, j] = np.where(reach, t + np.ceil(secs / DT).astype(np.int64), -1)
        # ---- the arrivals of earlier frames that are played now
        frames = np.arange(max(0, t - LABEL_RING + 1), t + 1)
        L = frames % LABEL_RING
        at = C.cfp_at[L]                                     # [F, n, 3]
        now = (at == t) & (C.lab_t[L] == frames)[:, None, None]
        if now.any():
            f_i, s_i, j_i = np.nonzero(now)
            items = np.array([self.route_item[self.route_goal.index(WEAPONS[PRICE_W[j]].upper())] for j in j_i], np.int64)
            C.cfp_ok[L[f_i], s_i, j_i] = np.asarray(self.item_up)[match[s_i], items]

    def _cf_map_has(self, w):
        """the map has weapon w's pad"""
        return any(spec[0] == "wp" and int(spec[1]) == w for spec in self.item_def)
