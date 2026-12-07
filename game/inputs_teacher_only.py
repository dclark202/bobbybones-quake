"""The inputs' groups that exist only for the teacher (3.0c's network): made from the pros' data, which this repository does not
keep beyond the teacher (docs/design/CARRY_CUTS.md, "Kept for the teacher only"). One function a group, a method of the game, as
in game/inputs_groups.py; this module leaves with the teacher."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputsTeacherOnlyPart:
    """the teacher's groups: the jump ahead (the pros' jumps), the pros' blind-shot places, the pros' holding places"""

    def _in_jump_ahead(self, F):
        """the jump ahead on his way in a jump run (see JUMPS; the pros' jumps)"""
        pos = F.pos
        out = np.zeros((len(pos), JL.N_JUMP), np.float32)
        for m_, J in self._alt():
            ii = np.nonzero(m_)[0]
            node = J.locate(pos[ii])
            gi = self._trip_goal(self.intent[ii], node, J, who=ii)
            g = np.maximum(gi, 0)
            jd_, ji_ = J.jd[g, node], J.ji[g, node]
            out[ii, :] = JL.inputs(J.jumps if getattr(J, "rj", False) else self.jumps, jd_, np.where(gi >= 0, ji_, -1),   # (RJ_RUN_P, RJ_OPEN: its own list)
                                   _norm(J.nodes[node] - pos[ii], axis=1))
        return out

    def _in_blind_shot_places(self, F):
        """the pros' places of blind shots nearest him, slot by slot: where (forward, left, up), how far, in clear line (the look
        _v02_update made), the pros' four numbers of the place"""
        n, pos, c, si = self.n, F.pos, F.c, F.si
        blk = np.zeros((n, V02_SLOTS, V02_PF), np.float32)
        b = F.v02
        if b["order"] is not None:
            order = b["order"]
            S = order.shape[1]
            rel = self.v02_pp[order] - pos[:, None, :]       # (players, slots, 3)
            blk[:, :S, 0] = (c[:, None] * rel[:, :, 0] + si[:, None] * rel[:, :, 1]) / 1500.0
            blk[:, :S, 1] = (-si[:, None] * rel[:, :, 0] + c[:, None] * rel[:, :, 1]) / 1500.0
            blk[:, :S, 2] = rel[:, :, 2] / 1500.0
            blk[:, :S, :3] = _clip(blk[:, :S, :3], -2.0, 2.0)
            blk[:, :S, 3] = np.minimum(b["dist"] / 2000.0, 1.5)
            blk[:, :S, 4] = b["see"]
            blk[:, :S, 5:9] = self.v02_pf[order]
        return blk.reshape(n, -1)

    def _in_holding_places(self, F):
        """the map's holding places (the pros'), slot by slot: where, the way there, the pros' two numbers, his target"""
        pos, c, si = F.pos, F.c, F.si
        n = len(pos)
        H = len(self.hold_pos)
        blk = np.zeros((n, HOLD_SLOTS, B2_F), np.float32)
        if not H:
            return blk.reshape(n, -1)
        rel = self.hold_pos[None, :, :] - pos[:, None, :]
        blk[:, :H, 0] = (c[:, None] * rel[:, :, 0] + si[:, None] * rel[:, :, 1]) / 1500.0
        blk[:, :H, 1] = (-si[:, None] * rel[:, :, 0] + c[:, None] * rel[:, :, 1]) / 1500.0
        blk[:, :H, 2] = rel[:, :, 2] / 1500.0
        blk[:, :H, :3] = _clip(blk[:, :H, :3], -2.0, 2.0)
        blk[:, :H, 3] = 1.0
        R = self.route
        if R is not None and self.v02_ways is not None and len(self.hold_node) == H:
            na = R.locate(pos)
            v_ = self.v02_ways[self.hold_node[None, :], na[:, None]]     # (the way from his point to the place's, sixteenths of a second)
            t_ = v_ / 16.0 + (_norm(R.nodes[na] - pos, axis=1) / 320.0)[:, None]
            blk[:, :H, 3] = np.where(v_ < 255, np.minimum(t_, V02_WAY_MAX) / V02_WAY_MAX, 1.0)
        blk[:, :H, 4:6] = self.hold_feat[None, :, :]
        if self.hold_n:
            blk[:, :H, 6] = (self.intent[:n, None] - HOLD_INTENT) == np.arange(H)[None, :]
        return blk.reshape(n, -1)
