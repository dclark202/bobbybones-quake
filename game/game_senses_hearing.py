"""Hearing, sound event perception, and dodge tracking."""
from game_base3 import *  # noqa: F401,F403
import events as _events  # noqa: E402  (W-101: the list of what he perceived)

UNSEEN_S = 9.0                                               # seconds since seen or heard that a life starts with (game_setup._fresh), and an enemy's death gives

class GameSensesHearingPart:
    """Sound propagation, pickup/death/shot hearing notes, and dodge inputs."""

    def hear(self, noisy, foot=None):
        """noisy: players who made a sound this frame. Everybody notes the nearest enemy he hears (the group "hearing"). foot
        (LG_DEAF): those of noisy whose sound was a footstep alone"""
        state, n_seats = self.state, self.n
        self.trend_mem.tick(DT)                              # (HEAR_TREND: the seconds since each player's last sound run on)
        others = self._others_arr()
        dist_all = _norm(state[others, :3] - state[:, None, :3], axis=2)
        hums = ((self.weapon == RG) | (self.weapon == LG))[others] & (dist_all < HUM_RANGE)   # the weapon's hum, always there
        deaf_level = self._lgd_lvl(np.arange(n_seats))[:, None]
        footstep_only = (np.zeros(others.shape, bool) if foot is None else np.asarray(foot, bool)[others]) & noisy[others]
        event_reach = np.where(deaf_level == 2, min(EAR_RANGE, LGD_FIRE_EVT), EAR_RANGE)
        step_reach = np.where(
            deaf_level == 2, min(EAR_RANGE, LGD_FIRE_STEP), np.where(deaf_level == 1, min(EAR_RANGE, LGD_STEP), EAR_RANGE)
        )
        hums = hums & ~((self.weapon[others] == LG) & (deaf_level >= 1))
        heard = (
            (((noisy[others] & ~footstep_only & (dist_all < event_reach)) | (footstep_only & (dist_all < step_reach))) | hums)
            & (self.hp[others] > 0)
            & (self.hp > 0)[:, None]
        )
        muffled = footstep_only & (deaf_level >= 1)
        can_hear = self._hear_ok(np.broadcast_to(np.arange(n_seats)[:, None], others.shape), others)
        heard, hums = heard & can_hear, hums & can_hear
        dist_all = np.where(heard, dist_all, 1e9)
        nearest = dist_all.argmin(1)
        seats = np.arange(n_seats)
        listeners = np.nonzero(dist_all[seats, nearest] < 1e8)[0]
        if not len(listeners):
            return
        source = others[listeners, nearest[listeners]]
        to_source = state[source, :3] - state[listeners, :3]
        heard_dist = dist_all[listeners, nearest[listeners]]
        true_dist = np.array(heard_dist, np.float64, copy=True)    # (HEAR_TREND: the true distance, before the loudness's error)
        noise = self.dice_n("heard noise", listeners, 4)   # the direction's error drifts; the distance as loud as it sounds
        hum_keep = math.exp(-DT / max(HF_HUM_TAU, 1e-3))
        self.hf_hum[listeners] = (
            hum_keep * self.hf_hum[listeners] + math.sqrt(1.0 - hum_keep * hum_keep) * HF_DIR * noise[:, 0]
        ).astype(np.float32)
        only_hum = hums[listeners, nearest[listeners]] & ~noisy[others][listeners, nearest[listeners]]
        muffled_source = muffled[listeners, nearest[listeners]] & ~only_hum
        dir_sd_deg = HF_DIR + np.where(muffled_source, LGD_DIR * (heard_dist / LGD_STEP) ** 2, 0.0)
        dir_rad = np.arctan2(to_source[:, 1], to_source[:, 0]) + np.radians(
            np.where(only_hum, self.hf_hum[listeners], dir_sd_deg * noise[:, 1])
        )
        height_in = _clip((to_source[:, 2] + HF_UP * noise[:, 2]) / 200.0, -1.5, 1.5)
        heard_dist = _clip(heard_dist * (1.0 + (HF_LOUD + np.where(muffled_source, LGD_LOUD, 0.0)) * noise[:, 3]), 0.0, EAR_RANGE)
        # (3.0d, HEAR_TREND) "coming or going": the change of the true distance since that player's previous sound, with its error,
        # for a listener whose HEAR_TREND is on (3.0c's game: always 0); the memory follows every sound heard
        closing_ups, no_trend = self.trend_mem.heard(listeners, self._slot(source), true_dist, np.zeros(len(listeners)))
        trend_on = np.asarray(self.seat("HEAR_TREND"), bool)[listeners]
        if trend_on.any():
            closing_ups = closing_ups + np.where(trend_on & ~no_trend, self.trend_mem.error, 0.0) *                 np.where(trend_on, self.dice_n("heard trend", listeners), 0.0)
        closing_ups = np.where(trend_on & ~no_trend, closing_ups, 0.0)
        self.ear_trend[listeners] = (trend_on & ~no_trend).astype(np.float32)
        self.ear[listeners] = _stack([dir_rad, height_in, 1.0 - heard_dist / EAR_RANGE, _clip(closing_ups / 400.0, -1.5, 1.5)], 1)
        self.ear_t[listeners] = 0.0
        self.ear_hum[listeners] = np.where(hums[listeners, nearest[listeners]], self.weapon[source], -1)
        # his belief of the enemy: when and about where he last heard that player, from what the sound tells him: direction,
        # height, loudness
        rise = height_in * 200.0
        flat_dist = np.sqrt(np.maximum(heard_dist * heard_dist - rise * rise, 0.0))
        self.v02_ht[listeners, self._slot(source)] = 0.0
        self.v02_hp[listeners, self._slot(source)] = state[listeners, :3] + _stack(
            [np.cos(dir_rad) * flat_dist, np.sin(dir_rad) * flat_dist, rise], 1
        )
        _events.keeper(self).sensed(listeners[~only_hum], source[~only_hum], self.v02_hp[listeners, self._slot(source)][~only_hum])   # (W-101)

    def _hf_steps(self, ground, ground_was, vel, duck, alive):
        """(HEAR_FIX) this frame's footsteps and jumps, for every player: a footstep every HF_STEP_FRAMES frames while on
        the ground faster than HF_STEP_SPEED, not crouched (the first at once); a jump: off the ground, going up. Keeps
        hf_cnt, sets hf_ev (a footstep or a jump: what tells the enemy's place); returns the footsteps. The plugins call it
        once a frame for all seats, as step() does."""
        ground, ground_was, duck, alive = (np.asarray(x_, bool) for x_ in (ground, ground_was, duck, alive))
        vel = np.asarray(vel, np.float32)
        run_ = ground & (np.hypot(vel[:, 0], vel[:, 1]) > HF_STEP_SPEED) & ~duck & alive
        cnt_ = np.where(run_, self.hf_cnt + 1, -1)
        foot_ = run_ & ((self.hf_cnt < 0) | (cnt_ >= HF_STEP_FRAMES))
        self.hf_cnt = np.where(foot_, 0, cnt_).astype(np.int64)
        self.hf_ev = foot_ | (ground_was & ~ground & (vel[:, 2] > 100.0) & alive)
        self.hf_foot = foot_
        return foot_

    def _hf_place(self, hh, src, muff=None):
        """(HEAR_FIX) where players hh place the enemies src they heard: HF_DIR degrees off across, HF_LOUD of the distance
        off along (one draw a sound), the height HF_UP units off. muff (LG_DEAF): the muffled footsteps among them, with
        LGD_DIR x (d / LGD_STEP)^2 degrees and LGD_LOUD more"""
        s = self.state
        z_ = self.dice_n("heard place", hh, 3)
        tv_ = s[src, :3] - s[hh, :3]
        dh_ = np.hypot(tv_[:, 0], tv_[:, 1]) + 1e-6
        if muff is None:
            a_ = np.arctan2(tv_[:, 1], tv_[:, 0]) + np.radians(HF_DIR * z_[:, 0])
            r_ = dh_ * np.maximum(0.2, 1.0 + HF_LOUD * z_[:, 1])
        else:
            mf_ = np.asarray(muff, bool)
            a_ = np.arctan2(tv_[:, 1], tv_[:, 0]) + np.radians((HF_DIR + np.where(mf_, LGD_DIR * (dh_ / LGD_STEP) ** 2, 0.0)) * z_[:, 0])
            r_ = dh_ * np.maximum(0.2, 1.0 + (HF_LOUD + np.where(mf_, LGD_LOUD, 0.0)) * z_[:, 1])
        return _stack([s[hh, 0] + np.cos(a_) * r_, s[hh, 1] + np.sin(a_) * r_, s[src, 2] + HF_UP * z_[:, 2]], 1).astype(np.float32)

    def _lgd_lvl(self, lis):
        """(LG_DEAF) listeners lis: 0 the LG not in his hand (or dead), 1 in hand, 2 firing it"""
        lis = np.asarray(lis)
        on_ = (self.weapon[lis] == LG) & (self.hp[lis] > 0)
        return np.where(on_ & self.lgd_fire[lis], 2, np.where(on_, 1, 0))

    def _evt_reach(self, lis):
        """the reach of an enemy's event sound (HEAR_EVT) for listeners lis; with LG_DEAF, LGD_FIRE_EVT at most while he
        fires the lightning gun. Off: HEAR_EVT itself"""
        base = HEAR_EVT     # (TRAIL_EAR_FIX: the reach stays HEAR_EVT)
        return np.where(self._lgd_lvl(lis) == 2, min(base, LGD_FIRE_EVT), base)

    def _lgd_hear_reach(self, lis, src):
        """(LG_DEAF) how far listeners lis place the enemies src from a sound this frame (HEAR): a footstep alone within
        LGD_STEP with his LG in hand, LGD_FIRE_STEP firing it; a jump within LGD_FIRE_EVT at most while firing"""
        lv_ = self._lgd_lvl(lis)
        ft_ = self.hf_foot[np.asarray(src)]
        r_ft_ = np.where(lv_ == 2, min(HEAR, LGD_FIRE_STEP), np.where(lv_ == 1, min(HEAR, LGD_STEP), HEAR))
        r_ev_ = np.where(lv_ == 2, min(HEAR, LGD_FIRE_EVT), HEAR)
        return np.where(ft_, r_ft_, r_ev_)

    def _lgd_muff(self, lis, src):
        """(LG_DEAF) which of the sounds of enemies src that listeners lis placed were muffled footsteps; None with it off"""
        ft_ = self.hf_foot[np.asarray(src)]
        return ft_ & (self._lgd_lvl(lis) >= 1)

    def _hear_ok(self, lis, src=None, pos=None):
        """(HEAR_QL) the game sends player lis the sounds of player src (his box) or of the point pos (an item's place): his
        eye's cluster sees one of theirs in the map's PVS (sim/pvs.py). Arrays of one shape (pos: one point or one a lis);
        True everywhere with HEAR_QL off"""
        lis = np.asarray(lis)
        if not True or self.pvs is None or lis.size == 0:
            return np.ones(lis.shape, bool)
        key_ = (id(self.state), self.state[:, :3].tobytes(), self.duck.tobytes())     # (the places too: a plugin writes the state in place)
        if getattr(self, "_pvs_key", None) != key_:           # every player's eye cluster and box clusters, once a frame
            self._pvs_key = key_
            self._eye_clusters = self.pvs.clusters(self._eye(self.state))
            self._body_clusters = self.pvs.box_clusters(self.state[:, :3])
        ce = self._eye_clusters[lis.reshape(-1)]
        if src is not None:
            ok = self.pvs.sees(ce[:, None], self._body_clusters[np.asarray(src).reshape(-1)]).any(1)
        else:
            pc = self.pvs.clusters(np.asarray(pos, np.float32).reshape(-1, 3))
            ok = self.pvs.sees(ce, np.broadcast_to(pc, ce.shape))
        return ok.reshape(lis.shape)

    def _hear1(self, j, i):
        """(HEAR_QL) one listener j, one player i: see _hear_ok"""
        return (not True) or bool(self._hear_ok(np.array([int(j)]), np.array([int(i)]))[0])

    def _wait_on(self, v):
        """(RESPAWN_QL) player v has just died: in a fight round (not an item run, a jump run, a drill, the lab) he is out
        of play for RESPAWN_QL_FRAMES before he respawns (step: the waits run down); False: he respawns now"""
        if not RESPAWN_QL or int(self.kind[self._match_of(v)]) != NORMAL or self.run_k[v] >= 0 or self.jrun[v] or self.rjrun[v]:
            return False
        self.rsp_wait[v] = RESPAWN_QL_FRAMES
        self.stats["rsp_waits"] += 1
        return True

    def _death_seen(self, j, v, killer):
        """(SENSE_MINOR) player j knows of v's death: he is v or the killer, has v in view, or is within earshot"""
        if j == v or j == killer:
            return True
        return self._sees(j, v) or (_norm(self.state[j, :3] - self.state[v, :3]) < HEAR_EVT and self._hear1(j, v))

    def _sees(self, j, v):
        """player j has player v in view (noticed)"""
        a2_ = getattr(self, "acq2", None)
        return bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(v) - self._slot(j)) % (a2_.shape[1] + 1) - 1])

    def _note_close(self, vh, s, to, dist):
        """players vh have their enemy in view: their own speed toward him (plus = closing in), booked by health plus armor"""
        own = (s[vh, 3:6] * to[vh]).sum(1) / dist[vh]
        st_ = self.hp[vh] + self.armor[vh]
        b_ = np.where(st_ < 60.0, 0, np.where(st_ <= 125.0, 1, 2))
        np.add.at(self.stats["close_v"], b_, own)
        np.add.at(self.stats["close_n"], b_, 1)
        dz_ = to[vh, 2] + self._eye(s)[vh, 2] - s[vh, 2]     # the enemy's feet above his own (B-160)
        np.add.at(self.stats["high"], np.where(dz_ > 48.0, 0, np.where(dz_ < -48.0, 2, 1)), 1)

    def note_pickup(self, i, k):
        """player i took the mega health (k = 0) or the red armor (k = 1): he knows, and so do those in earshot; for a listener whose
        ENEMY_ITEM_SEEN is on (3.0d), "enemy has the mega / red armor" is set when he has him in view (noticed) beyond earshot too"""
        s = self.state
        self.it_t[i, k] = 0.0
        for j in self._mates(i):
            if _norm(s[j, :3] - s[i, :3]) < self._evt_reach(j) and self._hear1(j, i):     # (HEAR_QL: where the game sends it)
                self.it_t[j, k] = 0.0
                if not self._sees(j, i):
                    self.it_t[j, k] = float(SM_ITEM_SD * self.dice_n("pickup heard time", [j])[0])   # (SENSE_MINOR) heard, not seen: a little off
                self.e_got[j, self._slot(i), k] = 1.0
            elif bool(self.seat("ENEMY_ITEM_SEEN")[j]):     # (3.0d, ENEMY_ITEM_SEEN) seen beyond earshot: he has it, as note_take counts it
                a2_ = getattr(self, "acq2", None)
                sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
                if sees:
                    self.e_got[j, self._slot(i), k] = 1.0

    def note_death(self, v, killer, who=None):
        """player v died: every other of his group knows (the frag message), or those of `who` alone. (SEES_ENEMY_RIGHT) such a seat forgets where and
        how fast v was: not seen or heard since, as at a life's start, until he sees or hears him again (as late as his other senses: opp_hist)"""
        mates = self._mates(v) if who is None else who
        self.trend_mem.forget(v, self._slot(v), mates, his=who is None)     # (HEAR_TREND: his sounds before death give no trend after)
        for j in mates:
            self.e_life[j, self._slot(v)] = 0.0
            self.e_got[j, self._slot(v)] = 0.0
            self._v02_void(j, v)
            self._es_set(j, self._slot(v), spawn=True)
            self.es_dmg[j, self._slot(v)] = 0.0
            if self.sees_right([j])[0]:
                col = self._other_col(j, v)
                self.seen2[j, col], self.vis_run2[j, col], self.acq2[j, col] = UNSEEN_S, 0, False
                if self.foe[j] == v:
                    self.seen_t[j], self.vis_run[j], self.acquired[j] = UNSEEN_S, 0, False

    def _other_col(self, j, v):
        """player v's column among the others of player j (seen2, acq2, known2)"""
        return int(np.nonzero(np.asarray(self.others[j]) == v)[0][0])

    def note_hit(self, v, dmg):
        """player v took dmg from an enemy: the flinch (used by the game-server plugin; step() does the same itself)"""
        add = min(FLINCH_MAX, FLINCH_PER_DMG * float(dmg))
        self.flinch[v] = min(FLINCH_MAX, float(self.flinch[v]) + add)

    def note_respawn(self, k, who=None):
        """item k came back: the players (who, or every member of the item's match) within earshot hear it"""
        kind, val, resp, cap, lab = self.item_def[k]
        cat = 0 if lab == "MH" else 1 if lab == "RA" else 2 if kind == "wp" else 3
        idx = np.arange(self.n) if who is None else np.asarray(who)
        near = _norm(self.state[idx, :3] - self.item_pos[k][None, :], axis=1) < HEAR_EVT
        near &= self._hear_ok(idx, pos=self.item_pos[k])
        self.item_rows.came_back(k, idx, near)               # (3.1, W-102: heard coming back, the item rows' belief corrected)
        self.resp_t[idx[near], cat] = 0.0

    def note_shots(self, src):
        """players src fired this frame: the opponent notes it if he has the shooter in view (after the noticing
        delay) or is within earshot; a bullet, rail or lightning line that he can see is remembered as a trail"""
        src = np.asarray(src)
        if not len(src):
            return
        state = self.state
        listeners = self.others[src].reshape(-1)                  # every other member of the shooter's group
        src = np.repeat(src, self.G - 1)
        seat_kind = np.repeat(self.kind, self.G)[listeners]
        alone = seat_kind == MOVE
        dist = _norm(state[src, :3] - state[listeners, :3], axis=1)
        dist = np.where(self._hear_ok(listeners, src), dist, 1e9)     # (HEAR_QL: heard where the game sends it)
        noticed = self.acquired[listeners]
        seen = noticed & ~alone
        notes = (seen | (dist < self._evt_reach(listeners))) & ~alone & (self.hp[listeners] > 0)
        self.shot_src[listeners[notes]] = src[notes]
        self.shot_t[listeners[notes]] = 0.0
        self.shot_w[listeners[notes]] = self.weapon[src[notes]]
        self.shot_seen[listeners[notes]] = seen[notes]
        _events.keeper(self).sensed(listeners[notes], src[notes])     # (W-101) his shot noted: a mark of the meeting, no place
        # the line of a hitscan shot (not rockets, grenades, plasma: those are projectiles he sees anyway)
        hitscan = np.isin(self.weapon[src], (RG, LG)) & ~alone & (self.hp[listeners] > 0)
        if hitscan.any():
            shooters, lookers, noticed_shooter = src[hitscan], listeners[hitscan], noticed[hitscan]
            eye = self._eye(state)
            yaw_rad, pitch_rad = np.radians(self.yaw[shooters]), np.radians(self.pitch[shooters])
            shot_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
            reach_units = np.where(self.weapon[shooters] == LG, 768.0, 4000.0)
            along_units = _clip(((eye[lookers] - eye[shooters]) * shot_dir).sum(1), 0.0, reach_units)
            nearest_point = eye[shooters] + shot_dir * along_units[:, None]
            to_point = nearest_point - eye[lookers]
            point_dist = _norm(to_point, axis=1) + 1e-6
            look_yaw_rad, look_pitch_rad = np.radians(self.yaw[lookers]), np.radians(self.pitch[lookers])
            look_dir = _stack(
                [np.cos(look_pitch_rad) * np.cos(look_yaw_rad), np.cos(look_pitch_rad) * np.sin(look_yaw_rad), -np.sin(look_pitch_rad)], 1
            )
            may_see = (noticed_shooter | ((to_point * look_dir).sum(1) / point_dist > self.fov()[2][lookers])) & (point_dist < 2000.0)
            for row in np.nonzero(may_see)[0]:
                if (
                    noticed_shooter[row]
                    or self.w.trace(eye[lookers[row]], nearest_point[row].astype(np.float32), mask=self.sight)["fraction"] >= 0.999
                ):
                    self.trail_t[lookers[row]] = 0.0
                    self.trail_p[lookers[row]] = nearest_point[row]
                    _events.keeper(self).sensed(lookers[row:row + 1], shooters[row:row + 1])     # (W-101) his shot's line seen
                    if TRAIL_RELOAD >= 0.5 and self.hp[lookers[row]] > 0:
                        self.shot_t[lookers[row]] = 0.0
                        self.shot_w[lookers[row]] = int(self.weapon[shooters[row]])
                        self.shot_seen[lookers[row]] = True

    def _hear(self, cat, src, kind=None):
        """players src made a sound of category cat: their opponents hear it within HEAR_EVT (rough position)"""
        src = np.asarray(src)
        if not len(src):
            return
        s = self.state
        lis = self.others[src].reshape(-1)
        src = np.repeat(src, self.G - 1)
        if kind is not None and np.ndim(kind):
            kind = np.repeat(np.asarray(kind), self.G - 1)
        k_ = np.repeat(self.kind, self.G)[src]
        ok = (_norm(s[src, :3] - s[lis, :3], axis=1) < HEAR_EVT) & (k_ != MOVE)
        ok &= self._hear_ok(lis, src)
        ok &= self.rsp_wait[src] <= 0
        ok &= _norm(s[src, :3] - s[lis, :3], axis=1) < self._evt_reach(lis)
        src, lis = src[ok], lis[ok]
        if not len(src):
            return
        self.snd_t[lis, cat] = 0.0
        self.snd_pos[lis, cat] = s[src, :3] + (60.0 * self.dice_n("sound place", lis, 3)).astype(np.float32) * \
            np.array([1, 1, 0.3], np.float32)
        if kind is not None:
            self.snd_kind[lis] = np.asarray(kind)[ok] if np.ndim(kind) else kind
        self.v02_ht[lis, self._slot(src)] = 0.0              # (his belief of the enemy: when and about where he last heard that player)
        self.v02_hp[lis, self._slot(src)] = self.snd_pos[lis, cat]
        _events.keeper(self).sensed(lis, src, self.snd_pos[lis, cat])   # (W-101) heard: a mark of the meeting, where the sound put him

    def _in_dodge(self, F):
        """(DODGE_IN) the inputs of N_DG (see there). Keeps its own history of every player's facing and place (beside
        opp_hist and as long, as sm_hist), the crossing of the last DG_BACK seconds and the fading sums; the facing's error from the
        match's dice. Called once a frame by observe()"""
        n_seats = self.n
        out = np.zeros((n_seats, N_DG), np.float32)
        dodge_state = self.dg_st
        back_frames = max(1, int(round(DG_BACK / DT)))
        if dodge_state is None or len(dodge_state["face"]) != n_seats:
            dodge_state = self.dg_st = dict(
                hist=[],
                face=np.zeros((n_seats, 2), np.float32),
                cross=[],
                hs=np.zeros(n_seats, np.float32),
                hl=np.zeros(n_seats, np.float32),
                lgn=np.zeros(n_seats, np.float32),
                lgh=np.zeros(n_seats, np.float32),
            )
        enemy = np.asarray(F.enemy, np.int64).reshape(-1)[:n_seats]
        # the enemy's facing and place at the sighting his other inputs are read from
        dodge_state["hist"].append(
            (
                self.yaw[:n_seats].astype(np.float32).copy(),
                self.pitch[:n_seats].astype(np.float32).copy(),
                self.state[:n_seats, :3].astype(np.float32).copy(),
            )
        )
        hist_len = max(1, len(self.opp_hist))
        while len(dodge_state["hist"]) > hist_len:
            dodge_state["hist"].pop(0)
        while len(dodge_state["hist"]) < hist_len:
            dodge_state["hist"].insert(0, dodge_state["hist"][0])
        pick_idx = (
            np.asarray(F.sight_delay, np.int64)
            if F.sight_delay is not None
            else np.broadcast_to(np.maximum(0, hist_len - 1 - np.asarray(F.reaction_frames, np.int64)), (n_seats,))
        )
        pick_idx = np.clip(pick_idx, 0, hist_len - 1)
        enemy_hist = [np.stack([frame[part] for frame in dodge_state["hist"]]) for part in range(3)]
        face_keep = math.exp(-DT / max(SM_FACE_TAU, 1e-3))
        dodge_state["face"] = (
            face_keep * dodge_state["face"]
            + math.sqrt(1.0 - face_keep * face_keep) * SM_FACE_DEG * self.dice_n("dodge facing error", np.arange(n_seats), 2)
        ).astype(np.float32)
        beam = np.asarray(getattr(self, "dg_fire", np.zeros(n_seats, bool)), bool)[:n_seats][enemy]
        beam = self._evd("dg_beam", beam)
        face_err = np.where(beam[:, None], 0.0, dodge_state["face"])
        enemy_pitch_rad = np.radians(enemy_hist[1][pick_idx, enemy] + face_err[:, 1])
        # his facing as the facing input has it (the beam: exact)
        enemy_yaw_rad = np.radians(np.where(beam, enemy_hist[0][pick_idx, enemy], self._enemy_as_seen["yaw"]))
        enemy_pos = np.asarray(F.known, np.float32)[:n_seats]
        enemy_eye = enemy_pos + np.array([0, 0, VIEW_H], np.float32)
        low = np.nonzero(self.sees_right(np.arange(n_seats)) & np.asarray(self._enemy_as_seen["duck"], bool)[:n_seats])[0]
        enemy_eye[low, 2] = enemy_pos[low, 2] + np.float32(VIEW_H_DUCK)     # (crouched as seen)
        enemy_dir = np.stack(
            [np.cos(enemy_pitch_rad) * np.cos(enemy_yaw_rad), np.cos(enemy_pitch_rad) * np.sin(enemy_yaw_rad), -np.sin(enemy_pitch_rad)], 1
        )
        my_body = F.pos[:n_seats] + np.array([0, 0, 4.0], np.float32)
        from_enemy = my_body - enemy_eye
        flat_dist = np.hypot(from_enemy[:, 0], from_enemy[:, 1]) + 1e-6
        around = np.stack([-from_enemy[:, 1] / flat_dist, from_enemy[:, 0] / flat_dist], 1)   # around the enemy, + counter-clockwise
        along_units = (from_enemy * enemy_dir).sum(1)
        miss = enemy_eye + enemy_dir * np.maximum(along_units, 0.0)[:, None] - my_body
        miss_lr = np.where(along_units > 0, (miss[:, :2] * around).sum(1) / 100.0, 3.0 * np.sign((enemy_dir[:, :2] * around).sum(1) + 1e-9))
        miss_ud = np.where(along_units > 0, miss[:, 2] / 100.0, 0.0)
        both_alive = (self.hp[:n_seats] > 0) & self._evd("dg_alive", self.hp[enemy] > 0)
        sees = np.asarray(F.visible, bool)[:n_seats] & both_alive
        out[:, 0] = np.clip(miss_lr, -3, 3) * sees
        out[:, 1] = np.clip(miss_ud, -3, 3) * sees
        # his crossing of the enemy's line of fire, from where he believes the enemy is
        from_known = F.pos[:n_seats] - np.asarray(F.known, np.float32)[:n_seats]
        flat_dist_sq = from_known[:, 0] ** 2 + from_known[:, 1] ** 2 + 1.0
        rel_vel = F.vel[:n_seats] - np.asarray(F.enemy_vel, np.float32)[:n_seats] * sees[:, None]
        crossing = np.degrees((from_known[:, 0] * rel_vel[:, 1] - from_known[:, 1] * rel_vel[:, 0]) / flat_dist_sq) / 100.0
        sensed = both_alive & (np.asarray(F.since_seen)[:n_seats] < 5)
        crossing = np.where(sensed, crossing, 0.0).astype(np.float32)
        dodge_state["cross"].append(crossing)
        while len(dodge_state["cross"]) > back_frames + 1:
            dodge_state["cross"].pop(0)
        out[:, 2] = np.clip(crossing, -3, 3)
        out[:, 3] = np.clip(crossing - dodge_state["cross"][0], -3, 3) * sensed
        # what he feels: damage taken (this frame's, as fb has it) and the enemy's lightning ticks he perceived
        took_dmg = np.asarray(self.fb[:n_seats, 1], np.float32) * 100.0
        dodge_state["hs"] = (dodge_state["hs"] * math.exp(-DT / DG_TAU_S) + took_dmg).astype(np.float32)
        dodge_state["hl"] = (dodge_state["hl"] * math.exp(-DT / DG_TAU_L) + took_dmg).astype(np.float32)
        lg_hits = np.asarray(getattr(self, "dg_lghit", np.zeros(n_seats)), np.float32)[:n_seats]
        enemy_lg_fire = np.asarray(getattr(self, "dg_fire_lg", np.zeros(n_seats, bool)), bool)[:n_seats][enemy]
        # (noticed on this frame, then as late as the rest by the one delay below; off: the beam of now with the sight of his delay ago, delayed again)
        notices = np.where(self.sees_right(np.arange(n_seats)), np.asarray(self.acquired, bool)[:n_seats], np.asarray(F.visible, bool)[:n_seats])
        lg_noticed = (enemy_lg_fire & notices) | (lg_hits > 0)
        dodge_state["lgn"] = (
            dodge_state["lgn"] * math.exp(-DT / DG_TAU_LG) + np.maximum(lg_noticed.astype(np.float32), lg_hits)
        ).astype(np.float32)
        dodge_state["lgh"] = (dodge_state["lgh"] * math.exp(-DT / DG_TAU_LG) + lg_hits).astype(np.float32)
        # (a sum under half a point reads none)
        out[:, 4] = np.where(dodge_state["hs"] >= 0.5, np.minimum(dodge_state["hs"] / 50.0, 2.0), 0.0)
        out[:, 5] = np.where(dodge_state["hl"] >= 0.5, np.minimum(dodge_state["hl"] / 200.0, 2.0), 0.0)
        out[:, 6] = np.where(dodge_state["lgn"] >= 0.5, np.minimum(dodge_state["lgh"] / np.maximum(dodge_state["lgn"], 1e-6), 1.0), 0.0)
        out[:, 4:7] = self._evd("dg_felt", out[:, 4:7])
        # (the beams and hits are this frame's: spent once read, so an observe() without a step reads none)
        self.dg_fire = np.zeros(n_seats, bool)
        self.dg_fire_lg = np.zeros(n_seats, bool)
        self.dg_lghit = np.zeros(n_seats, np.float32)
        return out
