"""(carry stage 4) what he hears and sees of the enemy, his beliefs of the enemy: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403
from game_senses_sight import GameSensesSightPart
from game_senses_hearing import GameSensesHearingPart
from game_senses_hunt import GameSensesHuntPart
import events as _events  # noqa: E402  (W-101: the list of what he perceived)


class GameSensesPart(GameSensesSightPart, GameSensesHearingPart, GameSensesHuntPart):
    """what he hears and sees of the enemy, his beliefs of the enemy"""

    def _setup_sight_rays_and_cells(self, su):
        """The directions of his sight rays (the view grids, the rays above him, the long level rays), the map's bounds and its
        cells' table (the map reader), the clocks of the item-respawn sounds.
        Reads from the set-up's record: bsp, nav
        Sets on the game: cell_n, cell_table, cell_zmid, hi, lo, long_dirs, resp_t, up_dirs, view_grid, view_grid_24h"""
        yaw_offsets, pitch_offsets = np.radians([-40, -20, 0, 20, 40]), np.radians([-25, 0, 25])
        self.view_grid = np.array([(yaw, pitch) for pitch in pitch_offsets for yaw in yaw_offsets], np.float32)   # yaw, pitch offsets
        fine_yaws_deg = [-40, -28, -20, -9, 0, 9, 20, 28, 40]
        fine_pitches_deg = [-25, -11, 0, 11, 25]
        self.view_grid_24h = np.radians([(yaw, pitch) for pitch in fine_pitches_deg for yaw in fine_yaws_deg
                                         if not (pitch in (-25, 0, 25) and yaw in (-40, -20, 0, 20, 40))]).astype(np.float32)
        self.up_dirs = np.array([[0, 0, 1.0]] + [[math.cos(angle) * 0.7071, math.sin(angle) * 0.7071, 0.7071]
                                                 for angle in np.radians([0])], np.float32)     # straight up; up and ahead
        long_angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)[[0, 1, 7]]   # the long rays in his field of view: ahead, 45 deg each side
        self.long_dirs = _stack([np.cos(long_angles), np.sin(long_angles)], 1).astype(np.float32)
        self.lo, self.hi = [np.asarray(bound, np.float32) for bound in self.w.bounds()]
        self.cell_n = np.maximum(1, np.ceil((self.hi[:2] - self.lo[:2]) / CELL_SIZE)).astype(np.int64)   # map cells (the group "map reader")
        self.cell_zmid = float(self.lo[2] + self.hi[2]) / 2.0
        self.cell_table = None                              # the map reader's 16 numbers per cell (the group "map reader")
        if su.nav:
            cells_file = os.path.join(os.path.dirname(su.nav), "cells_{}.npy".format(os.path.splitext(os.path.basename(su.bsp))[0]))
            if os.path.exists(cells_file):
                self.cell_table = np.load(cells_file).astype(np.float32)
        self.resp_t = np.full(self.n, 99.0, np.float32)[:, None].repeat(4, 1)   # seconds since an item respawn was heard: mega, red, weapon, small

    def _setup_senses_and_memory(self, su):
        """The error on his sight of the enemy and his flinch; what he knows of the items and of the enemy (taken, deaths); his
        life's clocks; the mouse pad; his hearing's state; the share of random stacks and spawns near a big item.
        Reads from the set-up's record: group, n_matches
        Hands on: seats2
        Sets on the game: _frames_since_landing, bearing, bearing_ok, bel_prev, bel_t, bel_tick, big_got, e_got, e_life, ear, ear_hum, ear_t,
            first_wp, flinch, hf_cnt, hf_ev, hf_foot, hf_hum, it_t, item_up_t, jrun_dmin, jump_held, last_vel, lgd_fire, lgq_t, life_t,
            m25_phi, near_item_p, pad, pad_lift, pad_on, percept, percept_sigma, race_n, run_chain_left, self_debt, stack_p, walk_last,
            wr_"""
        su.seats2 = su.group * su.n_matches
        self.percept = np.zeros((self.n, 2), np.float32)    # error on the seen direction to the enemy (yaw, pitch), degrees
        self.percept_sigma = PERCEPT_SIGMA
        self.bearing = np.zeros((self.n, 2), np.float32)    # the true direction to the enemy last frame (yaw, pitch; for PERCEPT_SPEED)
        self.bearing_ok = np.zeros(self.n, bool)
        self.flinch = np.zeros(self.n, np.float32)          # extra error on that direction after being hit, degrees
        group_size = len(self._mates(0)) + 1                # players per group
        self.it_t = np.full((self.n, 2), 99.0, np.float32)  # seconds since mega / red armor were last known taken (99 = not known)
        self.race_n = np.zeros((self.n, 2), np.int64)       # (the item race: the truth) how many megas / red armors each player has taken
        self.bel_t = np.full((self.n, len(ROUTE_ITEMS)), 99.0, np.float32)   # the same for every route goal (ITEM_BELIEF)
        self.bel_prev = None                                # the goals' true state at the last look (to notice a pickup)
        self.bel_tick = 0
        self.e_got = np.zeros((self.n, group_size, 11), np.float32)    # per other player: what he is known to have (the group "memory")
        self.e_life = np.full((self.n, group_size), 99.0, np.float32)  # per other player: seconds since his last known death
        self.life_t = np.zeros(self.n, np.float32)          # seconds since this player's own respawn
        self.first_wp = np.zeros(self.n, bool)              # has picked a weapon up in this life (statistics)
        self.big_got = np.zeros((self.n, 3), bool)          # (BIG_PICK) rocket launcher, lightning gun, railgun paid this life
        self.self_debt = np.zeros(self.n, np.float32)       # health and armor he took off himself, not yet refilled
        self.item_up_t = None                               # per item: seconds it has been lying there
        self.last_vel = np.zeros((self.n, 3), np.float32)   # the enemy's speed and heading when last seen
        self.walk_last = np.zeros(self.n, bool)             # the walk key as the little finger has it
        self.jump_held = np.zeros(self.n, bool)             # whether PMF_JUMP_HELD is active (AUTO_HOP=0)
        self.m25_phi = np.zeros(self.n, np.float32)         # the phase-space potential Phi(x, v) on MOVE25 courses
        self.run_chain_left = np.zeros(self.n, np.int64)    # the items left in a chained lap of 3 items
        self.jrun_dmin = np.zeros(self.n, np.float32)       # the least level distance to the landing in a jump's try
        self._frames_since_landing = np.full(self.n, -1, np.int64)    # frames since he landed (-1: in the air)
        self.pad = np.zeros(self.n, np.float32)             # the hand on the mouse pad, degrees from the middle
        self.pad_lift = np.zeros(self.n, np.int64)          # frames the mouse is still in the air
        self.pad_on = True
        self.ear = np.zeros((self.n, 4), np.float32)        # last sound heard: direction (world, radians), height, loudness, closing
        self.ear_t = np.full(self.n, 99.0, np.float32)      # seconds since
        self.ear_hum = np.full(self.n, -1, np.int64)        # the humming weapon heard with it (RG, LG) or -1
        # (3.0d, HEAR_TREND) "coming or going" and "trend known": each listener's memory of every other player's last sound (its true
        # distance, the seconds since), the last heard sound's flag (the error from the match's dice)
        import hearing_trend as HT_
        self.ear_trend = np.zeros(self.n, np.float32)
        self.trend_mem = HT_.TrendMemory(self.n, self.G, S.HEAR_TREND_ERROR, S.HEAR_TREND_WINDOW)
        self.hf_cnt = np.full(self.n, -1, np.int64)         # (HEAR_FIX) frames since his last footstep (-1: not running)
        self.hf_ev = np.zeros(self.n, bool)                 # (HEAR_FIX) he made a footstep or a jump this frame
        self.hf_foot = np.zeros(self.n, bool)               # (HEAR_FIX) ... a footstep (LG_DEAF muffles these)
        self.lgd_fire = np.zeros(self.n, bool)              # (LG_DEAF) he is firing the lightning gun (step() and the plugins set it)
        self.lgq_t = None                                   # (LG_QUIET_COST) seconds since he last had the enemy acquired: made when on
        self.wr_ = None                                     # (WATCH_PAY, LG_QUIET_COST) the ring of the last 2 s: made when on
        self.hf_hum = np.zeros(self.n, np.float32)          # (HEAR_FIX) the drifting direction error on a hum (degrees)
        self.stack_p = 0.0                                  # the share of spawns with a random stack (health 100-200, armor 0-150)
        self.near_item_p = 0.0                              # the share of spawns within 2 s of the mega or the red armor

    def _step_sight_and_hearing(self, rec):
        """Sight and hearing of every other member (in view, noticed, heard, last known place), the enemy he attends to, the
        aim's counters, the teacher's update.
        Reads from the step's record: events, n_seats, seat_ids, state
        Hands on: info
        Changes on the game: acq2, acquired, foe, known, known2, seen2, seen_t, stats, vis2, vis_run, vis_run2, visible"""

        # senses: sight (line of sight + field of view) and hearing (rough position), for every other member
        eye = self._eye(rec.state)
        yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
        view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        seat_kind = np.repeat(self.kind, self.G)
        for other_col in range(self.G - 1):
            other = self.others[:, other_col]
            to_other = rec.state[other, :3] - eye
            dist = _norm(to_other, axis=1) + 1e-6
            cos_off = (to_other * view_dir).sum(1) / dist
            in_view = cos_off > self.fov()[2]
            candidates = np.nonzero(in_view & (dist < 4000))[0]
            sees = np.zeros(rec.n_seats, bool)
            if len(candidates):
                sees[candidates] = self._los(eye[candidates], rec.state[other[candidates], :3] + np.array([0, 0, 8.0], np.float32))
            sees &= seat_kind != MOVE                        # movement: no other player
            sees &= self.rsp_wait[other] <= 0
            sees &= (self.hp[:rec.n_seats] > 0) | ~self.sees_right(rec.seat_ids)     # (SEES_ENEMY_RIGHT: dead, he notes no sight)
            heard = (~sees) & (dist < HEAR) & self.hf_ev[other] & (seat_kind != MOVE)
            heard &= self.rsp_wait[other] <= 0
            heard &= self._hear_ok(rec.seat_ids, other)
            heard &= dist < self._lgd_hear_reach(rec.seat_ids, other)
            self.vis2[:, other_col] = sees
            self.vis_run2[:, other_col] = np.where(sees, self.vis_run2[:, other_col] + 1, 0)
            noticed = sees & (self.vis_run2[:, other_col] >= self._acq_need())
            self.acq2[:, other_col] = noticed
            self.known2[noticed, other_col] = rec.state[other[noticed], :3]
            if heard.any():                              # (HEAR_FIX) placed by the sound: its direction and loudness
                self.known2[heard, other_col] = self._hf_place(
                    np.nonzero(heard)[0], other[heard], muff=self._lgd_muff(rec.seat_ids[heard], other[heard])
                )
            self.seen2[:, other_col] = np.where(noticed | heard, 0.0, self.seen2[:, other_col] + DT)
        self.foe = self.others[rec.seat_ids, self.fidx]
        other = self.foe
        sees = self.vis2[rec.seat_ids, self.fidx]
        self.visible = sees
        self.vis_run = self.vis_run2[rec.seat_ids, self.fidx]
        self.acquired = self.acq2[rec.seat_ids, self.fidx]
        self.known = self.known2[rec.seat_ids, self.fidx]
        self.seen_t = self.seen2[rec.seat_ids, self.fidx]
        to_other = rec.state[other, :3] - eye
        dist = _norm(to_other, axis=1) + 1e-6
        aiming = np.nonzero(sees & (self.script == 0))[0]    # aim quality while the enemy is in view
        if len(aiming) and self.training_books:              # (W-243: the aim's counters and the closing speed's, the trainer's readouts)
            cos_off = _clip((to_other[aiming] * view_dir[aiming]).sum(1) / dist[aiming], -1, 1)
            self.stats["aim_err"] += float(np.degrees(np.arccos(cos_off)).sum())
            self.stats["aim_frames"] += len(aiming)
            self.stats["on_target"] += int(
                self._seg_box(
                    eye[aiming],
                    eye[aiming] + view_dir[aiming].astype(np.float32) * 4000.0,
                    rec.state[other[aiming], :3],
                    np.where(self.duck[other[aiming]], TOP_DUCK, TOP),
                ).sum()
            )
            normal_aiming = aiming[seat_kind[aiming] == NORMAL]
            np.add.at(self.stats["w_dist"], (np.digitize(dist[normal_aiming], [300.0, 700.0]), self.weapon[normal_aiming]), 1)
            self._note_close(aiming, rec.state, to_other, dist)
        if self.training_books:                              # (W-243: the movement and weapon teachers' labels, the trainer's alone)
            self._teach_update()
        _events.keeper(self).tick()                         # (W-101) the frame's end for the lists: meetings opened and closed
        rec.info = dict(events=rec.events)
