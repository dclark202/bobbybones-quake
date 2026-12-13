"""(3.0f, S2; card 2g; 3.0g, stage G0) The fight's close: a fight he lost closing on this frame, the fact the seat runner's "the stack he
was short by" reads (teacher/seat30f.py lost_now, teacher/fill30f.py short_step). Never pay and never an input of its own. Methods of the
game (DuelEnv), part of GameCounterfactualsPart.

A fight (his, against his enemy) opens on a frame where, as he perceives it, either of the two dealt the other damage while the enemy was
in his sight: both as old as his reaction time (the game's sight_delay_frames a seat, the pick his inputs make): the damage he dealt the
enemy or took from him on the frame that many frames back, and the game's own sight test of that frame (`visible`: the enemy inside his
view cone with a clear line). It closes on the frame either dies, the round ends, or FIGHT_QUIET frames (3 s) have passed with no damage
either way as he perceives it. A fight he lost: he died and the enemy did not on that frame. (3.0g, G0: the review's b.1 and f.3, docs/
runs/3.0f/GEMINI_CODE_REVIEW.md: before, the fight opened on the truth's clear line from his eye to the enemy's middle, in any direction,
with no delay, and the damage of the frame itself.)

Kept on cf: the frame each seat's fight opened (f_open, -1 none), its quiet frames, his perceived damage and sight by frame (f_dmg, f_seen,
SHOT_RING frames), and lost_now [seats]: a fight he lost closed on this frame."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from cf_common import SHOT_RING  # noqa: E402

FIGHT_QUIET = 120                                            # 3 s with no damage either way closes a fight


class GameCFLedgerPart:
    """the fight's close (see the module's note)"""

    def _cf_ledger_end(self, rec):
        C, n, t = self.cf, self.n, self.cf.t
        r = t % SHOT_RING
        if not hasattr(C, "f_open"):
            C.f_open = np.full(n, -1, np.int64)              # the frame his fight opened (-1: none open)
            C.f_quiet = np.zeros(n, np.int64)
            C.f_dmg = np.zeros((SHOT_RING, n), bool)          # damage either way on that frame
            C.f_seen = np.zeros((SHOT_RING, n), bool)         # the enemy in his sight on that frame
        enemy = self._cf_enemy
        C.f_dmg[r] = (C.real_e[r] > 0) | (C.real_e[r][enemy] > 0)
        C.f_seen[r] = np.asarray(self.visible, bool)[:n]
        # ---- as he perceives it: the frame his reaction time back
        d_ = np.asarray(getattr(self, "sight_delay_frames", np.zeros(n, np.int64)), np.int64)
        d_ = np.broadcast_to(d_, (n,))[:n] if d_.ndim == 0 else d_[:n]
        tb = t - np.maximum(d_, 0)
        rb = tb % SHOT_RING
        known = (tb >= 0) & (C.fr_t[rb] == tb)
        rows = np.arange(n)
        dmg = known & C.f_dmg[rb, rows]
        seen = known & C.f_seen[rb, rows]
        opens = (C.f_open < 0) & dmg & seen & C.on[r]
        C.f_open[opens], C.f_quiet[opens] = t, 0
        live = C.f_open >= 0
        C.f_quiet = np.where(live & dmg, 0, C.f_quiet + live)
        ends = live & (C.me_died[r] | C.en_died[r] | C.done[r] | (C.f_quiet >= FIGHT_QUIET))
        C.lost_now = ends & C.me_died[r] & ~C.en_died[r]
        C.f_open[ends] = -1
