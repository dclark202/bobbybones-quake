"""The numpy player of the first repository's checks (and its game-server plugin), copied from its sim/test_suite.py at 3.0c's code
(47f2017): class Policy and sig(), the lines as they were; the modules it reads are teacher/attn.py, btoken.py, legs_unify.py, head2.py,
rule_fade.py, fightnet.py, tracker.py, zonemap.py, fastnp.py, imported from this package. Driven per frame by teacher/play.py as
tools/duel_eval.py play() drove it; loaded through teacher/teacher.py (Teacher), which refuses a save outside the configuration below.

Copied for the teacher (qlbot2 teacher/); trimmed: everything of sim/test_suite.py but sig and Policy (the test rooms, WeaponPush, set_delays,
the cards); Policy's setters for the checks' flags (set_fight, set_meld, set_near_share, set_via_g, set_rule_fade, set_head2_*, set_gate,
set_*_g, set_padd, set_fadd, set_out_*, set_slow_*, set_maps, set_keepq_g), clear() (whole games: no seat's memory is cleared), events(),
with_legs(), hm, _ins_u, _ins_ms, keepq_play, near_due, via_due, ins_due; and every branch whose test is decided by both saves'
configuration (each test is in teacher.py check_config): the learned map's cells, list 31a's movement inputs, the meld's fades, the
attention's shut door, the weapon timing (w24), the mid lifts, the legs' guide and residual and look/yaw fades, the slow memory, the v0.4
head, the combat order, the instructions, the pass odds, the keep choice and its quiet layer, the slow halves, the outlook, desc, the
nearby rows, the via points, the 2.2b fight network (both levers), the rule fade's second and clean groups, the switch fade, the weapon
push, the ordered outputs, the head's weapon, fire and pointer adds."""

import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Policy:
    """a trained GRU policy in plain numpy (same maths as the game-server plugin)"""

    def __init__(self, path, seed=0):
        import torch
        ck = torch.load(path, weights_only=False, map_location="cpu")
        sd = {k: v.cpu().numpy() for k, v in ck["model"].items()}
        self.w0, self.b0, self.w1, self.b1 = sd["enc.0.weight"], sd["enc.0.bias"], sd["enc.2.weight"], sd["enc.2.bias"]
        self.wih, self.whh, self.bih, self.bhh = sd["gru.weight_ih"], sd["gru.weight_hh"], sd["gru.bias_ih"], sd["gru.bias_hh"]
        self.wp, self.bp = sd["pi.weight"], sd["pi.bias"]
        self.cell = sd.get("cell.weight")                    # the learned map (v8): the last two inputs are cell numbers
        self.mean, self.var = ck["obs_mean"], ck["obs_var"]
        self.names = [tuple(x_) for x_ in ck["input_names"]] if ck.get("input_names") else None   # (1.8, sim/input_list.py) a cleaned list: its inputs by name
        lg31_ = (ck.get("inputs") or {}).get("legs")         # (3.1a, list 31a) the movement network's inputs among his own: their places in his list and
        self.lpos = np.asarray(lg31_["pos"], np.int64) if lg31_ else None    # their columns of legs_prep()'s rows (act(xl=) fills them in)
        self.lcols = np.asarray(lg31_["cols"], np.int64) if lg31_ else None
        self.sim_names = ([n_ for j_, n_ in enumerate(self.names) if j_ not in set(self.lpos.tolist())] if self.lpos is not None else self.names)   # (the simulator's columns)
        md_ = ck.get("meld") or {}                           # (3.1a, the body meld) the fades the file plays at: the add on his logits, legs_door's add
        self.legs_g, self.door_g = float(md_.get("legs_g", 1.0)), float(md_.get("door_g", 1.0))
        self.dims = [int(x) for x in ck["action_dims"]]
        self.minutes = float(ck.get("minutes", 0.0))
        self.react_ms = float(ck.get("react_ms", 100.0))      # (a checkpoint without it: !aim default; 150 until branch aim2)
        self.acquire_ms = float(ck.get("acquire_ms", 200.0))  # (B-226) the trainer's --acquire-ms; 200: the simulator's own
        self.round_secs = float(ck.get("round_secs") or 120.0)    # his clock, score and memory start over every this many seconds; 600: whole games, never (tools/duel_eval.py SeatClock)
        self.H = self.whh.shape[1]
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)                                # (the weapon dial's own stream, replace form: seed + 101)
        self.attn = ck.get("attn")                           # (v0.2) the attention part: its layout and weights; skipped while its door is shut
        self.attP = None
        if self.attn is not None:
            from teacher import attn as attn_
            self.attn_fwd = attn_.forward_np
            self.attP = attn_.params_np(sd)
        self.btok = None                                     # (v0.4.1, sim/btoken.py) the brain's token: played only while its gate is open
        self.bgate = 0.0                                     # (gate 0: the network as it was, the brain not stepped)
        bt_ = ck.get("btoken")
        if bt_ is not None and self.attP is not None and "btok_emb.weight" in self.attP and ck.get("belief") is not None:
            from teacher import btoken as btoken_
            self.bgate = float(bt_.get("gate", 0.0))
            self.btok = bt_
            self.brainP = btoken_.numpy_brain(sd, ck["belief"], ck.get("track"), ck.get("track_z"))
        self.rf = ck.get("rule_fade")                        # (v0.4.2a, sim/rule_fade.py) the rule-made columns faded out of the hands
        self.rf_cols = np.asarray(self.rf["cols"], np.int64) if self.rf is not None else np.zeros(0, np.int64)
        self.rfg = float(self.rf.get("g", 0.0)) if self.rf is not None else 0.0
        self.rf_clean = np.asarray((self.rf.get("clean") or {}).get("cols") or (), np.int64) if self.rf is not None else np.zeros(0, np.int64)
        self.rf_clean_g = float((self.rf.get("clean") or {}).get("g", 0.0)) if (self.rf is not None and self.rf.get("clean")) else 0.0
        w24_ck = ck.get("w24") or {}
        self.w24_mot = None
        self.w24_w = np.asarray(sd["w24_emb.weight"], np.float32) if "w24_emb.weight" in sd else None
        self.w24_g = float(w24_ck.get("g", 0.0)) if self.w24_w is not None else 0.0
        self.legs_yaw_g = float(ck.get("legs_yaw_g", 1.0))
        self.legs_yaw_gate = float(ck.get("legs_yaw_gate", 0.0))
        self.legs_look_fade = float(ck.get("legs_look_fade", 0.0))
        self.mid_bias_level = float(ck.get("mid_bias_level") or 0.0)
        self.unmap_fade = float(ck.get("unmap_fade", (ck.get("legs_unify") or {}).get("unmap_fade", 0.0)))
        self.legs_pos_yaw = float(ck.get("legs_pos_yaw", (ck.get("legs_unify") or {}).get("pos_yaw", 0.0)))
        self.legs_soft_floor = float(ck.get("legs_soft_floor", (ck.get("legs_unify") or {}).get("soft_floor", 0.0)))
        self._pi_mid_lift, self._mot_mid_lift = None, None
        tm30_ = ck.get("turn_mid30")                         # (3.0a, TURN_MID_G) the opening of the 61/35 steps: the group rule on the final logits
        self.turn_mid30 = None if tm30_ is None else float(dict(tm30_).get("g", 0.0))
        self._mid30_off = None
        if self.turn_mid30 is not None:
            from teacher import legs_unify as LU_
            self._mid30_off = LU_.mid30_offsets(self.dims, self.turn_mid30)
        self.rf_read = bool(self.rf.get("readers")) if self.rf is not None else False    # (BRAIN_READ in training: the simulator's
        #                                                      readers on the brain's answer: the checks give it, brain_answer())
        self.legsP = None                                    # (LEGS_IN, B-253) his legs' branch, if the network has it inside
        if "legs.0.weight" in sd:
            self.legsP = tuple(sd[k_] for k_ in ("legs.0.weight", "legs.0.bias", "legs.2.weight", "legs.2.bias", "legs.4.weight", "legs.4.bias"))
        self.uni = ck.get("legs_unify")                      # (--legs-feat, --legs-guide; sim/legs_unify.py) the parts, skipped while at zero
        self.uniD = self.uniG = None
        if self.uni is not None:
            assert self.legsP is not None, "a network with legs_unify has the legs' branch inside"
            if self.uni.get("feat") and "legs_door.weight" in sd and (np.abs(sd["legs_door.weight"]).sum() + np.abs(sd["legs_door.bias"]).sum()) > 0:
                self.uniD = (sd["legs_door.weight"], sd["legs_door.bias"])
        self.uniT = self.uniR = None                         # (v0.3.4 A, B) the gate and motor layer; the residual: skipped while at zero
        if self.uni is not None and self.uni.get("gate") and "legs_gate.weight" in sd:
            t_ = tuple(sd[k_] for k_ in ("legs_gate.weight", "legs_gate.bias", "legs_motor.weight", "legs_motor.bias"))
            self.uniT = t_ if sum(float(np.abs(x_).sum()) for x_ in t_) > 0 else None
        self.fade = float(ck.get("switch_fade", 0.0))        # (--switch-fade) taken off the switch's "legs" choice
        self.no_switch = str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")   # (v0.3.5) the switch retired
        self.last_zo = None                                  # (--legs-residual) what his outputs read on the last act(), for legs_logits()
        self.slow = ck.get("slow")                           # (--slow-mem) the slow memory: its layout and weights; the memory array
        self.W = self.H                                      # a seat carries is wider (sim/slowmem.py: [fast | slow | sum | count | frames])
        self.order = ck.get("ordered") or []                 # (v0.4, --ordered-heads) drawn in order, each with the one before
        self.orderT = {int(c_): sd["order.t{}.weight".format(c_)] for _, c_ in self.order}
        self.head = ck.get("head")                           # (v0.4) the head (sim/head.py): its state follows the rest of the array
        self.head_at = self.W
        self.h2 = ck.get("head2")                            # (v0.4.3, sim/head2.py) the strategy head: its state after the head's, before the brain's
        self.h2_at = self.W
        self.h2_live = False
        if self.h2 is not None:
            from teacher import head2 as head2_
            assert self.head is None, "a network with both heads: not built"
            assert self.btok is not None, "the strategy head reads the brain: a network with the brain's token (v0.4.1 on)"
            self.h2W = head2_.params_np(sd)
            self.h2_ah = head2_.mlp_of(sd, "ahead")         # (its inputs: the brain's readouts; the "in control" one if the network has it)
            self.h2_ct = head2_.np_ctrl_params(sd, self.h2)     # (the ctrl slot: the layout's "ctrl_src" readout, None: zeros)
            self.h2_fo = head2_.np_fight_params(sd, self.h2)    # (1.7b, the part fight: the fight odds readout, None: zeros)
            self.h2_wv = head2_.np_wv_params(ck, self.h2)       # (1.9a, the part wv: the shadow win value, None: zeros)
            self.h2_live = head2_.np_open(self.h2W)          # (gate 0 or its links at zero: the network without it, not stepped)
            self.W = self.h2_at + head2_.np_state_width(self.h2)
        self.o_at = None                                     # (1.7) the combat order's held numbers a seat (head2.CMB_HELD), after the head's state
        self.i_at = None                                     # (2.1) the head's choice of an instruction (sim/head2.py "ins": the scorer INSIDE
        self.ins_pick, self.ins_g, self.ins_none = None, 0.0, -1   # the head, head2.ins_* of the network's weights, with the appraisals it reads):
        self.passL = self.passW = None                       # (1.7) the brain's pass readout (sim/passodds.py): the candidates' odds
        self.keep_g = 0.0                                    # (1.4c) the keep choice's share of his readings (the file's head2.keep_g)
        self.krng = np.random.default_rng(int(seed) + 1414)  # ... its draws: a stream of their own (the outputs' draws untouched)
        self.k_r = None                                      # (1.7a) the seats whose head ticked on the frame before (their keep reading)
        self.held_g, self.goal_on = 0.0, False               # (2.1c) the held draw's share of his trips (the file's head2.held_g); the head
        if self.h2 is not None:                              # reads the goal he holds (the layout's part "goal")
            from teacher import head2 as head2_g
            self.held_g = float(np.asarray(self.h2W.get("held_g", 0.0)))
            self.goal_on = head2_g.has_goal(self.h2)
        self.planW, self.pull_g, self.pull_h = None, 0.0, 0   # (2.1d, the pull) the slow plan inside the head (head2.plan.*), its strength (the
        self.pl_odds = self.pl_cnt = None                    # file's head2.pull_g; set_pull_g), its horizon; each seat's held odds and its
        if self.h2 is not None and head2_g.has_slowplan(self.h2):    # count of keep readings
            self.planW = head2_g.np_plan_params(self.h2W)
            assert self.planW is not None, "the layout names the slow plan and the file has no head2.plan.* weights"
            self.pull_g = float(np.asarray(self.h2W.get("pull_g", 0.0)))
            self.pull_h = int(round(float(np.asarray(self.h2W.get("pull_h", 0.0)))))
            self.pull_floor = float(self.h2["slowplan"]["floor"])
            self.plan_every = int(self.h2["slowplan"]["every"])
        self.shL = self.shP = self.sh = None                 # (2.1e, the slow halves inside the head: sim/slowhalf.py) the layout, the picked
        self.sh_mix, self.sh_back, self.sh_pick = 0.0, 0.0, 1    # half's arrays and its per-seat state (NpState); the file's head2.slow_mix
        self.outW, self.out_g, self.out_pick = None, 0.0, 0   # (2.1f, the outlook inside the head: sim/outlook.py) its arrays, its term's strength (the
        self.dsc22 = None                                    # (2.2a: sim/desc22.py NpDesc) the desc outlook's term, as the trainer makes it at a keep
        self.maps = None                                     # reading and holds it to the next (out_src 1: the file's head2.out_src; set_out_src);
        self.fgt = None                                      # (2.2b, sim/fightnet.py NpFight) the fight network: its readings at a keep reading (the
        self.fight_g = self.fight_w = 0.0                    # simulator's fight_feat(): act(fx=)), its four scores in his list at the save's FGT_G,
        self.fg_S = self.fg_W = self.fg_valid = self.fg_cand = self.fg_on = self.fg_gf = self.fg_q = None   # its weapon scores x FGT_W
        self.fg_last = None
        self.lever, self.lev_g, self.fg_lev = False, 0.0, None   # (2.2c, sim/fightnet.py VERSION_LEVER) the aggression lever: its one number at a keep
        fck_ = ck.get("fight22")                             # reading, held, x the save's LEV_G on "the enemy" after the pull (as the trainer plays it)
        if fck_ is not None and self.h2 is not None:
            from teacher import fightnet as fightnet_g
            self.fgt = fightnet_g.NpFight(fck_, self.h2W, self.h2)
            dl_ = fck_.get("dials") or {}
            self.fight_g, self.fight_w = float(dl_.get("FGT_G", 0.0)), float(dl_.get("FGT_W", 0.0))
            self.lever = bool(self.fgt.lever)
            if self.lever:
                self.fight_g = self.fight_w = 0.0
                self.lev_g = float(dl_.get("LEV_G", 0.0))
            self.frng = np.random.default_rng(int(seed) + 2222)     # (its coins and numbers: a stream of their own)
            self.fg_shut = fightnet_g.shut_mask(int(self.h2["n_target"]))
        self.hrng = np.random.default_rng(int(seed) + 2121)  # ... its numbers and coins: a stream of their own
        self.hd_g = self.hd_on = self.held_pick = None       # ... each seat's held numbers, its trip's coin; this frame's targets under it
        self.hd_t = 0
        self.nrW = self.nrL = None                           # (2.3c, sim/near23.py) the item picker's nearby rows: the scorer (the policy's near.*), its layout,
        self.nr_share = 0.0                                  # the share they play at (the save's live NEAR_ROWS; NET_NEAR_ROWS or set_near_share() over it;
        self.nr_lg = self.nr_cand = self.nr_gn = None        # 0: masked out exactly), each seat's rows' logits as played (held from its keep reading), their
        self.nrng = np.random.default_rng(int(seed) + 2303)  # places, the held numbers by place (a stream of their own: the 17's untouched)
        self.viaW = self.viaL = None                         # (2.4b, sim/via24.py) learned intermediate via-point bend scorer
        self.via_g = 0.0
        self.via_gn = self.via_pick = self.via_last_lg = None
        self.viang = np.random.default_rng(int(seed) + 2402)
        self.kq_on, self.keepq_g = False, 0.0                # (2.1) the keep choice's quiet layer (sim/head2.py keepq) and its share (the file's
        self.stayL = self.stayW = None                       # head2.keepq_g); the stay value (sim/stay.py, the checkpoint's "stay"; none: 0)
        self.sv = None                                       # ... made at each keep reading of a seat, held between (the trainer's SV_)
        self.cmb_g = 0.0                                    # (1.7) the combat order's share of his readings (the file's head2.cmb_g)
        self.fut = None                                      # (1.7) the brain's places ahead of these seats (kept at their ticks)
        self.ahead_in = bool(self.names) and any(g_ == "b22c ahead" for g_, _ in self.names)   # (2.2c, AHEAD_IN) his list reads them: made at ticks too
        self.h2_tick = None
        self.brain_at = None                                 # (v0.4.1) the brain's and the token's state, at the end of a seat's array
        if self.btok is not None:
            from teacher import btoken as btoken_
            self.brain_at = self.W
            self.W = self.brain_at + btoken_.packed_width(self.brainP["H"])

    @property
    def fight_due(self):
        """(2.2b) a seat's keep reading is on this frame: act() needs fx= (the simulator's fight_feat() after the frame before, with "fk": its
        fgt_k) and kf; after act() the caller gives the simulator the four scores (fight_scores())"""
        return self.fgt is not None and self.k_r is not None and bool(np.any(self.k_r))

    def fight_scores(self):
        """(2.2b) the four scores of every seat (held from its last reading; clipped as the simulator's inputs read them), or None. (2.2c, the
        lever) what the lever adds to "the enemy" in the first column, as the trainer sends it"""
        if self.lever:
            from teacher import fightnet as fightnet_g
            out_ = np.zeros((len(self.fg_lev), 4), np.float32)
            out_[:, 0] = np.clip(fightnet_g.lever_add(self.fg_lev, self.lev_g), -5.0, 5.0)
            return out_

    @property
    def needs_xl(self):
        """(--legs-feat, --legs-guide) act() needs the branch's inputs (xl=, the simulator's legs_prep() of the frame)"""
        return self.uniD is not None or self.uniG is not None or self.uniT is not None or getattr(self, "lpos", None) is not None

    def zeros(self, n):
        return np.zeros((n, self.W), np.float32)

    @property
    def brain_on(self):
        """(v0.4.1) the brain is stepped: its token is open, or (v0.4.2a) the simulator's readers take its answer (the rule
        fade above 0 in a network trained with BRAIN_READ)"""
        return self.btok is not None and (self.bgate > 0 or (self.rf_read and self.rfg > 0) or self.h2_live)

    @property
    def needs_pose(self):
        """(v0.4.1) act() needs his pose (pose=, zmap=: btoken.pose_from_env of the frame, these rows): the brain is stepped"""
        return self.brain_on

    def brain_answer(self, h):
        """(v0.4.2a, BRAIN_READ) the brain's answer for these seats from their arrays (after act()), as the simulator's
        readers take it (duel_env.brain_in; btoken.answer_of); None while the brain is not stepped"""
        from teacher import btoken as btoken_
        _, tk_ = btoken_.unpack(self.brainP, self.btok, h[:, self.brain_at:])
        d_ = btoken_.answer_of(tk_)
        if self.fut is not None and len(self.fut) == len(h):    # (1.7) the places ahead, as the trainer sends them (COMBAT)
            d_["fut"] = self.fut.copy()
        return d_

    def token_pre(self, obs, pose, zmap, hb):
        """(v0.4.1) before a frame: the brain's last answer turned to his pose now, as the trainer makes it ([B, F] float32, the
        numbers rounded to half precision), and the unpacked state; (None, None) while the gate is shut (the network without
        it). obs: the raw inputs; hb: the seats' packed brain state (the end of their arrays)"""
        from teacher import btoken as btoken_
        assert pose is not None and zmap is not None, "this network's brain is stepped: give act() pose= and zmap= (btoken.pose_from_env)"
        br_, tk_ = btoken_.unpack(self.brainP, self.btok, hb)
        tk_.see(obs)
        return tk_.features(np.asarray(pose, np.float32), np.asarray(zmap)).astype(np.float32), (br_, tk_)

    def token_post(self, xa, pose, zmap, st):
        """(v0.4.1) after the frame: the brain reads the frame's normalised inputs xa; at its tick the readouts' answer is kept in
        map coordinates (his pose of this frame) -> the packed state"""
        from teacher import btoken as btoken_
        br_, tk_ = st
        tk = br_.frame(xa)
        self.h2_tick = None
        if tk.any():
            o1_, o2_ = br_.readouts(tk)
            tk_.answer(tk, o1_, o2_, np.asarray(pose, np.float32)[tk], np.asarray(zmap)[tk])
            self.h2_tick = (tk, br_.s[tk], o1_, o2_)        # (v0.4.3) what the strategy head reads at the tick
            if self.h2 is not None and (self.h2.get("cmb") or self.ahead_in) and self.h2_ah is not None:   # (1.7; 2.2c) the readout ahead's places, kept in map
                from teacher import head2 as head2_                       # coordinates at the tick (btoken.answer_fut's), for the combat order
                if self.fut is None or len(self.fut) != len(tk):
                    self.fut = np.zeros((len(tk), 3, 3), np.float32)
                f_ = np.asarray(head2_.np_mlp(self.h2_ah, br_.s[tk]), np.float64)[:, :15].reshape(-1, 3, 5)
                pz_ = np.asarray(pose, np.float64)[tk]
                x_, y_ = btoken_._turn(np.repeat(pz_[:, 3:4], 3, 1), f_[..., 0] * 1000.0, f_[..., 1] * 1000.0)
                self.fut[tk] = np.stack([pz_[:, None, 0] + x_, pz_[:, None, 1] + y_, pz_[:, None, 2] + f_[..., 2] * 1000.0], -1)
        return btoken_.pack(br_, tk_).astype(np.float32)

    def head_due(self, h):
        """[B] bool: the head ticks on the coming frame (fetch the simulator's head_events() then); all False without a head"""
        if self.head is None:
            return np.zeros(len(h), bool)

    def legs_logits(self, xl, zo=None):
        """(LEGS_IN) his legs' branch: the simulator's legs_prep() rows -> the logits [rows, 17]; None without the branch"""
        w0, b0, w1, b1, wp, bp = self.legsP
        xl = np.asarray(xl, np.float32)
        look_s_ = (1.0 - float(self.legs_look_fade)) * float(self.legs_yaw_g)
        xl = xl[:, :w0.shape[1]]                             # (a branch without the three inputs of a look point: the old inputs come first)
        lg = (np.tanh(np.tanh(xl @ w0.T + b0) @ w1.T + b1) @ wp.T + bp).astype(np.float32)
        return lg

    @property
    def keep_on(self):
        """(1.4c, 1.7a) the keep choice decides a share of his seconds, or (1.7) the combat order is asked at a share of his readings:
        act(kf=...) gives one more column, d + 2 c + 4 r (its draw, the hand-over's coin, a keep reading: the frame after the head's
        tick; sim/duel_env.py KEEP_FEAT) + (8 kind + 32 candidate + 256) where the order is asked"""
        return self.keep_g > 0 or self.cmb_g > 0 or self.held_g > 0 or self.goal_on

    @property
    def order_on(self):
        """(1.7) the order plays: asked at a share, or its adds on the targets' and the way's above 0"""
        return self.o_at is not None and (self.cmb_g > 0 or float(np.asarray(self.h2W.get("padd", 0.0))) > 0)

    @property
    def order_due(self):
        """(1.7) the coming frame is a keep reading for some seat (their head ticked on this one): give its act() ox= (the simulator's
        order_feat() after this frame's step, these rows)"""
        return self.order_on and self.k_r is not None and bool(self.k_r.any())

    @property
    def pull_on(self):
        """(2.1d) the pull plays: the slow plan inside the head and its strength above 0"""
        return self.planW is not None and self.pull_g > 0

    def _pull(self, logits, si_, h2s, fr_):
        """(2.1d) the pull on the target's logits, as the trainer's rollout plays it: each seat's plan odds made from the head's state this frame's
        outputs read (before its tick) at its keep readings every `every` of its own and where its numbers are drawn anew (fr_), held between,
        even after a clear; + pull_g x log(max(odds of its horizon, floor)), rounded to half precision (head2.np_plan_odds, np_pull: the plugin's
        sums). -> the logits with it (a copy: last_logits stays the network's own)"""
        from teacher import head2 as head2_
        B_ = len(logits)
        nh_, ni_ = len(self.h2["slowplan"]["horizons"]), si_.stop - si_.start
        if self.pl_odds is None or len(self.pl_odds) != B_:
            self.pl_odds = np.full((B_, nh_, ni_), 1.0 / ni_, np.float32)
            self.pl_cnt = np.zeros(B_, np.int64)
        kr_ = self.k_r if (self.k_r is not None and len(self.k_r) == B_) else np.zeros(B_, bool)
        rf_ = np.asarray(fr_, bool) | (kr_ & (self.pl_cnt % self.plan_every == 0))
        self.pl_cnt = self.pl_cnt + kr_.astype(np.int64)
        if rf_.any():
            self.pl_odds = self.pl_odds.copy()
            self.pl_odds[rf_] = head2_.np_plan_odds(self.planW, self.h2, np.asarray(h2s)[rf_])
        logits = logits.copy()
        logits[:, si_] += head2_.np_pull(self.pl_odds[:, self.pull_h], self.pull_g, self.pull_floor)
        return logits

    @property
    def desc_on(self):
        """(2.2a) the desc outlook's term plays (the outlook's term plays and its source is desc)"""
        return self.dsc22 is not None and self.dsc22.src == 1 and self.out_on

    @property
    def desc_due(self):
        """(2.2a) the coming frame is a keep reading for some seat and desc's term plays: give act() ox=desc22.env_ox(env) (these rows) and the
        seats' maps (set_maps)"""
        return self.desc_on and self.k_r is not None and bool(self.k_r.any())

    @property
    def out_on(self):
        """(2.1f) the outlook's term plays: the outlook inside the head and its strength above 0"""
        return self.outW is not None and self.out_g > 0

    @property
    def sh_on(self):
        """(2.1e) the picked slow half plays: the network has the halves and its read-back's gate is above 0, or the pull plays with its
        source's mix above 0 (otherwise nothing of them is read: they are not stepped)"""
        return self.shL is not None and (self.sh_back > 0 or (self.pull_on and self.sh_mix > 0))

    def norm(self, obs):
        """the network's raw inputs [B, its list] -> what its readers read: the trainer's norm() (sim/train_duel_rnn.py), bit for bit"""
        x = np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)   # (owner, 2026-11-15) rounded
        return x

    def act(self, obs, h, events=None, xl=None, pose=None, zmap=None, kf=None, ox=None, ix=None, fx=None, nr=None, w24=None, via=None):
        """events [B, 32]: the head's tick events (events()); None: zeros. xl [B, the branch's inputs]: (--legs-feat,
        --legs-guide, while their parts are not at zero) the simulator's legs_prep() rows of this frame. kf [B, KEEP_FEAT]: (1.4c,
        with keep_on) the simulator's keep_feat() rows after the frame before: one more column comes back, the keep choice.
        ox: (1.7, with order_due after the frame before) the simulator's order_feat() of these rows after the frame before (X, C, ...):
        the seats with a keep reading make their order from it (the trainer's order_tick) before this frame's outputs"""
        dadd = gadd = h2_ = lgl_ = ok_ = None
        if self.uniD is not None or self.uniG is not None or self.uniT is not None:
            from teacher import legs_unify as LU_
            assert xl is not None, "this network's legs_door or guide is open: give act() the branch's inputs (xl=env.legs_prep())"
            xl_b = xl
            look_s_ = (1.0 - float(self.legs_look_fade)) * float(self.legs_yaw_g)
            ok_ = LU_.np_way(xl_b)
            h2_, lgl_ = LU_.np_branch(self.legsP, xl_b)
            dadd = LU_.np_door(self.uniD[0], self.uniD[1], h2_, ok_) if self.uniD is not None else None
            gadd = LU_.np_guide_add(self.uni, self.uniG, lgl_, ok_, sum(self.dims),
                                    unmap_fade=self.unmap_fade, pos_yaw=self.legs_pos_yaw,
                                    soft_floor=self.legs_soft_floor) if self.uniG is not None else None
        hh = hb = h2s = ohs = ist = None
        if self.brain_at is not None:                        # (v0.4.1) the brain's packed state, at the end of the array
            hb, h = h[:, self.brain_at:], h[:, :self.brain_at]
        if self.h2 is not None:                              # (v0.4.3) the strategy head's state, before the brain's
            h2s, h = h[:, self.h2_at:], h[:, :self.h2_at]
        hf = h                                               # (--slow-mem) the whole state; h its fast part
        x = self.norm(obs)                                   # (half precision at the source, as the trainer: owner 2026-11-15)
        xa = x                                             # (the brain reads these: unfaded)
        bt, bst = self.token_pre(obs, pose, zmap, hb)
        if self.rfg > 0 and len(self.rf_cols):               # (v0.4.2a) the hands' inputs: the rule-made columns times (1 - g)
            from teacher import rule_fade as rfade_
            x = rfade_.apply_np(x, self.rf_cols, self.rfg)
        xh = x                                               # (the hands' attention reads these)
        x = np.tanh(x[:, :self.w0.shape[1]] @ self.w0.T + self.b0)   # (a cleaned list, sim/input_list.py: the hands' encoder reads its first n_hands columns)
        x = np.tanh(x @ self.w1.T + self.b1)
        if self.attP is not None:
            bta = bt if self.bgate > 0 else None             # (v0.4.2a: the brain stepped for the readers alone: its token stays out)
            x = x + self.attn_fwd(self.attn, self.attP, xh, hm=h, bt=bta, bg=self.bgate if bta is not None else 0.0)   # (hm: "mem", his memory of the frame before)
        xf = x
        if dadd is not None:                                 # (--legs-feat) only his fast GRU reads the legs' features
            xf = xf + dadd
        ord_ = None
        b2 = None
        if h2s is not None and self.h2_live:                 # (v0.4.3) the plan of its last tick into his fast GRU, its bias on his intention
            from teacher import head2 as head2_
            g2_, b2 = head2_.np_adds(self.h2W, self.h2, h2s)
            xf = xf + g2_
        gi = xf @ self.wih.T + self.bih
        gh = h @ self.whh.T + self.bhh
        H = self.H
        r = sig(gi[:, :H] + gh[:, :H])
        z = sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        nn_ = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = ((1 - z) * nn_ + z * h).astype(np.float32)
        hfast = h
        zo = h
        logits = zo @ self.wp.T + self.bp
        if b2 is not None:
            si2_ = slice(int(np.sum(self.dims[:10])), int(np.sum(self.dims[:11])))
            logits[:, si2_] = head2_.np_mix_in(self.h2W, self.h2, h2s, logits[:, si2_]) + b2     # (b1.4a: the mix; none at mix 0)
            wa2_ = head2_.np_wadd(self.h2W, self.h2, h2s)    # (1.5a) its weapon scores on the weapon key's (none without the part or at wadd 0)
            fa2_ = head2_.np_fadd(self.h2W, self.h2, h2s)    # (1.7) its fire scores on the fire key's (none without the part or at fadd 0)
            pa_ = float(np.asarray(self.h2W.get("padd", 0.0))) if ohs is not None else 0.0
        if self.fgt is not None and self.lever:              # (2.2c) THE LEVER at a keep reading, as the trainer's rollout: the brain's state of its tick,
            B_ = len(logits)                                 # his inputs, his target scores before the pull, the head's state his outputs read, his
            if self.fg_lev is None or len(self.fg_lev) != B_:   # memory after this frame, his target and its seconds; held to the next reading
                self.fg_lev = np.zeros(B_, np.float32)
            if self.k_r is not None and len(self.k_r) == B_ and self.k_r.any() and h2s is not None:
                assert kf is not None and bst is not None, "(2.2c) the lever reads at a keep reading: give act() kf"
                r_ = np.nonzero(self.k_r)[0]
                si_f = slice(int(np.sum(self.dims[:10])), int(np.sum(self.dims[:11])))
                kfa_ = np.asarray(kf, np.float32)
                o_f = self.fgt.reading_lever(np.asarray(bst[0].s, np.float32)[r_], xa[r_], logits[r_, si_f], h2s[r_, :int(self.h2["size"])],
                                             hfast[r_, :self.H], kfa_[r_, 2], kfa_[r_, 0])
                self.fg_lev[r_] = o_f["lev"]
                self.fg_last = (r_, o_f)
        u_add = gadd.copy() if (gadd is not None and self.legs_yaw_g < 1.0) else gadd
        if self.uniT is not None:                            # (--legs-gate) g(zo) x the legs' choice, the motor layer
            from teacher import legs_unify as LU_
            m_add_ = (np.float32(self.mid_bias_level) * self._mot_mid_lift) if self.mid_bias_level != 0.0 else None
            tg_ = LU_.np_gate_add(self.uni, *self.uniT, zo, h2_, lgl_, ok_, sum(self.dims),
                                  yaw_gate=self.legs_yaw_gate, unmap_fade=self.unmap_fade, pos_yaw=self.legs_pos_yaw,
                                  mot_bias_add=m_add_, soft_floor=self.legs_soft_floor)
            u_add = tg_ if u_add is None else (u_add + tg_)
        if u_add is not None:
            if u_add is not None:
                logits = logits + u_add
        if self._mid30_off is not None:                      # (3.0a, TURN_MID_G) after every add: each old step's group keeps its chance
            logits = logits + self._mid30_off
        self.last_zo = zo
        self.last_logits = logits                            # (sim/brain_fit.py: the play effect of a brain, the distributions per output)
        if bt is not None:
            hb = self.token_post(xa, pose, zmap, bst)
        kcol = None
        te_ = hon_prev = self.held_pick = None
        if kf is not None:                                   # (2.1c) keep rows with the trip-end column after them (head2.np_kf_end)
            from teacher import head2 as head2_
            kf = np.asarray(kf, np.float32)
            if kf.shape[1] in (head2_.KEEP_FEAT + 1, head2_.KEEP_FEAT + head2_.KSIG + 1):
                te_, kf = kf[:, -1] > 0, kf[:, :-1]
        assert not self.out_on or (kf is not None and h2s is not None and (self.held_g > 0 or self.goal_on)),             "(2.1f) the outlook plays with the held draw's rows: give act() kf with the trip-end column (head2.np_kf_end(env))"
        assert not self.pull_on or (kf is not None and h2s is not None and (self.held_g > 0 or self.goal_on)), \
            "(2.1d) the pull plays with the held draw's rows: give act() kf with the trip-end column (head2.np_kf_end(env))"
        if (self.held_g > 0 or self.goal_on) and kf is not None and h2s is not None:   # (2.1c) the held draw, as the trainer's rollout plays
            assert self.keep_g <= 0 and self.cmb_g <= 0, "the held draw: not with a keep choice or an order at a share"   # it: a seat whose
            assert te_ is not None, "the held draw: give act() the keep rows with the trip-end column (head2.np_kf_end(env))"   # target ended
            si_ = slice(int(np.sum(self.dims[:10])), int(np.sum(self.dims[:11])))      # (or is "nothing", once a second) gets new numbers
            B_, first_ = len(logits), False                                            # and a new coin; under the coin its target is the
            if self.hd_g is None or len(self.hd_g) != B_:                              # highest of its scores plus its numbers, read at
                self.hd_g, self.hd_on, first_ = np.zeros((B_, si_.stop - si_.start), np.float32), np.zeros(B_, bool), True   # every keep
            nr_on_ = self.nrW is not None and nr is not None                           # (2.3c) the nearby rows: a bound place is a target
            fr_ = te_ | ((kf[:, 2].astype(np.int64) == 0) & (self.hd_t % 40 == 0) & ((np.asarray(nr["bound"]) < 0) if nr_on_ else True)) | first_     # reading (the column: d 1, c 1)
            if self.pull_on:                                                         # (2.1d) the pull on his target scores before the
                logits = self._pull(logits, si_, h2s, fr_)                             # held draw's pick and the draw
            if self.lever and self.fg_lev is not None and len(self.fg_lev) == B_:    # (2.2c) THE LEVER on "the enemy", after the pull and the
                from teacher import fightnet as fightnet_g                                          # outlook's term, before the draw (as the trainer plays it)
                logits = logits.copy()
                logits[:, si_.start + fightnet_g.EN_INTENT] += fightnet_g.lever_add(self.fg_lev, self.lev_g)
            self.last_target_logits = np.asarray(logits[:, si_], np.float32).copy()   # (2.2c, readouts) his target logits as drawn: the pull, the term, the lever in
            li_ = logits[:, si_]
            li_ = li_ - li_.max(1, keepdims=True)
            lsm_ = li_ - np.log(np.exp(li_).sum(1, keepdims=True))
            self.hd_t += 1
            hon_prev = self.hd_on.copy()
            if fr_.any():
                gn_ = self.hrng.gumbel(size=lsm_.shape).astype(np.float32)
                cn_ = self.hrng.random(B_) < self.held_g
                self.hd_g = np.where(fr_[:, None], gn_, self.hd_g)
                self.hd_on = np.where(fr_, cn_, self.hd_on)
            self.held_pick = (self.hd_on.copy(), (lsm_ + self.hd_g).argmax(1))
            self.via_pick = self.via_last_lg = None
            self.fg_q = None
            if self.k_r is None or len(self.k_r) != B_:
                self.k_r = np.zeros(B_, bool)
            kcol = 3 * self.hd_on.astype(np.int64) + 4 * self.k_r.astype(np.int64)
        self.ins_pick = None                                 # (2.1) this frame's picks of an instruction: (rows, c, w, who) or None
        if h2s is not None:                                  # (v0.4.3) the strategy head ticks with the brain, after the frame
            self.k_r = np.zeros(len(h2s), bool)              # (1.7a) whose head ticks on this frame: the next frame is their keep reading
            if self.h2_live and self.h2_tick is not None:
                from teacher import head2 as head2_
                tk_, sb_, o1_, o2_ = self.h2_tick
                self.k_r = np.asarray(tk_, bool).copy()
                u_ = head2_.np_feats(self.h2, brain=sb_, trk=o1_, trz=o2_,
                                     ahead=head2_.np_mlp(self.h2_ah, sb_) if self.h2_ah is not None else None,
                                     ctrl=head2_.np_ctrl(self.h2_ct, sb_, hfast[tk_]),
                                     fight=head2_.np_fight(self.h2_fo, sb_, hfast[tk_]),
                                     wv=head2_.np_wv(getattr(self, "h2_wv", None), sb_, hfast[tk_]),
                                     obs=xa[tk_], hands=hfast[tk_],
                                     ins=(self._ins_u(ist[tk_]) if ist is not None else None),
                                     goal=(head2_.np_goal_u(self.h2, np.asarray(kf)[tk_], hon_prev[tk_])    # (2.1c) the goal he holds
                                           if (self.goal_on and kf is not None and hon_prev is not None) else None),
                                     slowback=(np.float32(self.sh_back) * self.sh.s[tk_]     # (2.1e, channel 3) the read-back: the gate x the
                                               if (self.sh_on and self.sh_back > 0 and self.sh.s is not None and len(self.sh.s) == len(tk_))
                                               else None))                                   # picked half's state after this frame's ticks
                h2s = h2s.copy()
                h2s[tk_] = head2_.np_tick(self.h2W, self.h2, u_, h2s[tk_])
            h = np.concatenate([h, h2s.astype(np.float32)], 1)
        o_ = np.concatenate([[0], np.cumsum(self.dims)]).astype(int)
        u_ = [self.rng.random((len(logits), 1)) for _ in self.dims]       # (one number a player and output, in the outputs' order)
        out = np.zeros((len(logits), len(self.dims)), np.int64)

        def one(j, l):
            p = np.exp(l - l.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            out[:, j] = (p.cumsum(1) > u_[j]).argmax(1)                  # sampled, as in training
        later = {int(c_) for _, c_ in self.order}
        for j in range(len(self.dims)):
            if j not in later:
                one(j, logits[:, o_[j]:o_[j + 1]])
        if self.no_switch and out.shape[1] > 11:             # (NO_SWITCH) drawn as before, then off: his own network drives
            out[:, 11] = 0
        if self.held_pick is not None:                       # (2.1c) a seat on the held draw: its target is the held draw's
            out[:, 10] = np.where(self.held_pick[0], self.held_pick[1], out[:, 10])
        if hb is not None:                                   # (v0.4.1) the brain's state back at the end of the array
            h = np.concatenate([h, hb.astype(np.float32)], 1)
        if kcol is not None:                                 # (1.4c) the keep column after the outputs (the simulator takes it off)
            out = np.concatenate([out, kcol[:, None]], 1)
        return out, h
