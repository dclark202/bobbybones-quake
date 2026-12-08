"""The inputs' groups that exist only for the teacher (3.0c's network): made from the pros' data, which this repository does not
keep beyond the teacher (docs/design/CARRY_CUTS.md, "Kept for the teacher only"). One function a group, a method of the game, as
in game/inputs_groups.py; this module leaves with the teacher."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputsTeacherOnlyPart:
    """the teacher's groups: the jump ahead (the pros' jumps), the pros' blind-shot places, the pros' holding places"""

    def _in_jump_ahead(self, F):
        """the jump ahead on his way in a jump run (see JUMPS; the pros' jumps)"""
        out = np.zeros((len(F.pos), JL.N_JUMP), np.float32)
        for uses_ways, ways in self._alt():
            seats = np.nonzero(uses_ways)[0]
            node = ways.locate(F.pos[seats])
            goal = self._trip_goal(self.intent[seats], node, ways, who=seats)
            ways = self._ways_rows(ways)                     # (ENEMY_WAY: the hunting seats' rows; else the field itself)
            goal_row = np.maximum(goal, 0)
            jump_dist_units, next_jump = ways.jd[goal_row, node], ways.ji[goal_row, node]
            out[seats, :] = JL.inputs(
                ways.jumps if getattr(ways, "rj", False) else self.jumps,
                jump_dist_units,
                np.where(goal >= 0, next_jump, -1),  # (RJ_RUN_P, RJ_OPEN: its own list)
                _norm(ways.nodes[node] - F.pos[seats], axis=1),
            )
        return out

    def _in_blind_shot_places(self, F):
        """the pros' places of blind shots nearest him, slot by slot: where (forward, left, up), how far, in clear line (the look
        _v02_update made), the pros' four numbers of the place"""
        n_seats = self.n
        block = np.zeros((n_seats, V02_SLOTS, V02_PF), np.float32)
        if F.belief["order"] is not None:
            order = F.belief["order"]
            n_slots = order.shape[1]
            to_place = self.v02_pp[order] - F.pos[:, None, :]       # (players, slots, 3)
            block[:, :n_slots, 0] = (F.yaw_cos[:, None] * to_place[:, :, 0] + F.yaw_sin[:, None] * to_place[:, :, 1]) / 1500.0
            block[:, :n_slots, 1] = (-F.yaw_sin[:, None] * to_place[:, :, 0] + F.yaw_cos[:, None] * to_place[:, :, 1]) / 1500.0
            block[:, :n_slots, 2] = to_place[:, :, 2] / 1500.0
            block[:, :n_slots, :3] = _clip(block[:, :n_slots, :3], -2.0, 2.0)
            block[:, :n_slots, 3] = np.minimum(F.belief["dist"] / 2000.0, 1.5)
            block[:, :n_slots, 4] = F.belief["see"]
            block[:, :n_slots, 5:9] = self.v02_pf[order]
        return block.reshape(n_seats, -1)

    def _in_holding_places(self, F):
        """the map's holding places (the pros'), slot by slot: where, the way there, the pros' two numbers, his target"""
        n_seats = len(F.pos)
        n_places = len(self.hold_pos)
        block = np.zeros((n_seats, HOLD_SLOTS, B2_F), np.float32)
        if not n_places:
            return block.reshape(n_seats, -1)
        to_place = self.hold_pos[None, :, :] - F.pos[:, None, :]
        block[:, :n_places, 0] = (F.yaw_cos[:, None] * to_place[:, :, 0] + F.yaw_sin[:, None] * to_place[:, :, 1]) / 1500.0
        block[:, :n_places, 1] = (-F.yaw_sin[:, None] * to_place[:, :, 0] + F.yaw_cos[:, None] * to_place[:, :, 1]) / 1500.0
        block[:, :n_places, 2] = to_place[:, :, 2] / 1500.0
        block[:, :n_places, :3] = _clip(block[:, :n_places, :3], -2.0, 2.0)
        block[:, :n_places, 3] = 1.0
        route = self.route
        if route is not None and self.v02_ways is not None and len(self.hold_node) == n_places:
            node = route.locate(F.pos)
            # the way from his point to the place's, in sixteenths of a second (255: no way)
            way_sixteenths = self.v02_ways[self.hold_node[None, :], node[:, None]]
            way_s = way_sixteenths / 16.0 + (_norm(route.nodes[node] - F.pos, axis=1) / 320.0)[:, None]
            block[:, :n_places, 3] = np.where(way_sixteenths < 255, np.minimum(way_s, V02_WAY_MAX) / V02_WAY_MAX, 1.0)
        block[:, :n_places, 4:6] = self.hold_feat[None, :, :]
        if self.hold_n:
            block[:, :n_places, 6] = (self.intent[:n_seats, None] - HOLD_INTENT) == np.arange(n_places)[None, :]
        return block.reshape(n_seats, -1)
