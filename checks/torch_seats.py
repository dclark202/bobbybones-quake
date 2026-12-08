"""The checks' one player (W-059 stage 2c, CLAUDE.md rules 9 and 10): every save, controls included, played through teacher/torch_policy.py's
network and through the frame's draw the trainer's rollout uses (teacher/train/draw30.py), each side under its own saved settings.

    side = TorchSide(path, seed, zones_dir)          a save; seed: its own random streams (the checks: 1 for his side, 2 for the other's)
    drv = TorchSeats([(seats, side, seed), ...], mapname)        the arena's driver, in place of teacher/play.py's SeatsDriver
    drv.start(env); a = drv.frame(env, groups, clock=...)        the calls before env.step(a) of one frame -> a [n, 13 + 1]

What a frame does, for every side in turn and then for all seats at once (teacher/play.py's frame and teacher/policy.py's act are the
specification of what is not the draw; their order is kept):
  his inputs taken by name (the save's statement) and normalised (the trainer's norm: clipped, rounded to half precision); the brain's
  token turned to his pose (btoken.Token, numpy, as the rollout's); the network's step (torch_policy.Policy.step: the hands with the
  movement network's door, gate and motor layer, the item picker's adds and mix, the turn's opening at the save's own g, the zoom mask,
  the holding-place mask where the save's HOLD_TARGETS is false); at a keep reading the lever (fightnet's torch module on the tracker's
  readouts, as the rollout makes it); the brain's frame and, at its tick, the token's answer, the places ahead and the item picker's tick;
  the held draw's numbers (Gumbel numbers from the side's own torch stream, as the rollout's) and the pull (the slow plan's odds); then
  ONE draw for every seat of both sides (draw30.frame: the part's adds where a save has one, the keys that will play by the game's finger
  rule, the turn and pitch through the dice at each save's own AIM_DICE_MEMORY_MS, fire); the held draw's target in place of the drawn
  one, the switch off (NO_SWITCH), the keep column. Then, as the numpy driver: the fight scores, the brain's answer, the clock, the movement
  network's logits on a second legs_prep().

Per side, from its own save (rule 10): the network and its part (or none), HOLD_TARGETS, AIM_DICE_MEMORY_MS, the turn's opening g, the
lever's LEV_G, the held draw's share and the pull's strength (the item picker's buffers). The game's per-player names are the arena's (its
settings file, his block laid over it; the other side's eyes per seat where the game takes them: checks/run.py).

The 3.0d readouts the check adds (checks/d30_readouts.py) read each frame through `self.watch` (None: nothing read)."""
import numpy as np
import torch

from teacher import belief as belief_
from teacher import btoken
from teacher import fight22
from teacher import fightnet as fightnet_
from teacher import head2 as head2_
from teacher import torch_policy as TP
from teacher import tracker as tracker_
from teacher import zonemap

N_ACTIONS = 13
TURN_OPENING = "the turn's opening at g 1"                   # (torch_policy.check_torch's condition the checks play at the save's own g instead)
LEGS_IN, BRAIN_READ, AHEAD_IN = True, True, True             # (teacher/play.py's constants: the values 3.0c's end check played)


CARD_FREE_GB = 3.0                                           # (the card is used when at least this much of its memory is free at the game's start)


def device(want=None):
    """(the device, why) the torch check plays on: as the trainer's rollout plays, on the graphics card, where the attention part runs at
    bfloat16 (teacher/attn.py ATTN_AMP, on unless ATTN_AMP=0) and TF32 is off (trainer30.py 1444, 1471); the CPU (32-bit floats) when
    there is no card or less than CARD_FREE_GB of it is free (a running trainer holds most of it). want: "cuda" or "cpu" to force"""
    if want == "cpu" or not torch.cuda.is_available():
        return "cpu", "asked" if want == "cpu" else "no card"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    if want != "cuda" and free < CARD_FREE_GB * 2 ** 30:
        return "cpu", "the card has {:.1f} of {:.1f} GB free (under {} GB)".format(free / 2 ** 30, total / 2 ** 30, CARD_FREE_GB)
    import os
    return "cuda", "the card, {:.1f} of {:.1f} GB free; attention at {}".format(free / 2 ** 30, total / 2 ** 30,
                                                                          "bfloat16" if os.environ.get("ATTN_AMP", "1") == "1" else "float32")


def load(path, device="cpu"):
    """(net, ck, its layouts): a save through torch_policy's pieces in TP.load's order (its checks, its layouts, Policy, the part,
    HOLD_TARGETS, the weights strict), two differences: the turn's opening plays at the save's own g (turn_mid30), as the trainer's league
    seats play a file (trainer30.py 3652), where TP.load refuses a g other than 1 (2.2e's end has 0); the layouts are the save's own for its
    network only (Layouts), where TP.load allows one configuration a process. The numpy player's checks are not asked"""
    from teacher.teacher import check_config
    ck = torch.load(path, weights_only=False, map_location="cpu") if not isinstance(path, dict) else path
    bad = [w for w, ok in list(check_config(ck)) + list(TP.check_torch(ck)) if not ok and not w.startswith(TURN_OPENING)]
    if bad:
        raise ValueError("the torch check: {} is outside 3.0c's configuration: {}".format(path if isinstance(path, str) else "the save", "; ".join(bad)))
    lay = TP.layouts_of(ck)
    with Layouts(lay):
        net = TP.Policy()
        if TP.has_move_aim(ck["model"]):
            TP.add_move_aim(net, ck["move_aim"])
        net.hold_targets = TP.player_settings(ck)["hold_targets"]
        TP.load_net(net, ck["model"])
        net.load_state_dict(ck["model"], strict=True)
        net.turn_mid_g = float(dict(ck["turn_mid30"]).get("g", 0.0))
        net = net.to(device).eval()
    return net, ck, lay


class Layouts:
    """torch_policy's layouts (its module's globals, one configuration a process) set to a save's own while its network is made and
    stepped, and put back after: each side of a check plays its own list (3.0c's end reads list 30c, the control 2.2e's end list 30a).
    What a Policy reads of them at a frame: hx's rule-fade columns (RF_L) and the guide's maps (UNI); the rest is made into the
    network at its making"""
    NAMES = ("ATT", "TRK_L", "BEL_L", "TRZ_L", "AH_L", "CTL_L", "H2L", "RF_L", "UNI", "INPUTS_CK")

    def __init__(self, lay):
        self.lay = lay

    def __enter__(self):
        self.old = {k: getattr(TP, k) for k in self.NAMES}
        for k in self.NAMES:
            setattr(TP, k, self.lay[k])
        if TP.UGM is None:
            TP.UGM = {}
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(TP, k, v)
        return False


def statement_of(ck, path=""):
    """the save's input statement (teacher/teacher.py's STATEMENTS, the same checks as the Teacher's load)"""
    from teacher.teacher import STATEMENTS
    lst = (ck.get("inputs") or {}).get("list")
    if lst not in STATEMENTS:
        raise ValueError("the torch check: {} reads list {}; statements exist for {}".format(path, lst, sorted(STATEMENTS)))
    st = STATEMENTS[lst]
    if [tuple(x) for x in ck["input_names"]] != [tuple(x) for x in st.TEACHER_NAMES]:
        raise ValueError("the torch check: {}'s input names are not list {}'s statement's run-era names, in order".format(path, lst))
    if int(ck["inputs"]["n_brain"]) != st.N_BRAIN or int(ck["inputs"]["n_hands"]) != st.N_HANDS:
        raise ValueError("the torch check: the save's brain / hands widths differ from the statement's")
    return st.statement(), lst


class Record:
    """what checks/run.py reads of a save without playing it (the numpy Teacher refuses a 3.0d save): its record for
    teacher.Teacher.player_block, its clock"""

    def __init__(self, path):
        from teacher.teacher import Teacher
        ck = torch.load(path, weights_only=False, map_location="cpu")
        _, self.list_name = statement_of(ck, path)
        self._ck_record = dict(env_vars=dict(ck.get("env_vars") or {}), live=dict(ck.get("live") or {}), react_ms=ck.get("react_ms"),
                               acquire_ms=ck.get("acquire_ms"), no_walk=ck.get("no_walk"), player=ck.get("player"))
        self.round_secs = float(ck.get("round_secs") or 120.0)
        self.player_settings = TP.player_settings(ck)
        self.has_part = TP.has_move_aim(ck["model"])
        self._block = Teacher.player_block

    def player_block(self):
        return self._block(self)


class TorchSide:
    """one save playing a set of seats (see the module's note)"""

    def __init__(self, path, seed, zones_dir, device="cpu"):
        import aim_dice as AD
        self.path, self.seed, self.dev = path, int(seed), torch.device(device)
        self.net, ck, self.lay = load(path, device)
        self.L = Layouts(self.lay)
        self.statement, self.list_name = statement_of(ck, path)
        zonemap.set_folder(zones_dir)
        self.dims = [int(x) for x in ck["action_dims"]]
        assert tuple(self.dims) == tuple(TP.ACTION_DIMS)
        self.mean, self.var = np.asarray(ck["obs_mean"]), np.asarray(ck["obs_var"])
        self.H2L, self.BEL_L = self.lay["H2L"], self.lay["BEL_L"]
        self.TRK_L = self.H2L["trk22"]
        self.btokL = ck["btoken"]
        rf = ck.get("rule_fade") or {}
        self.rfg, self.rf_read = float(rf.get("g", 0.0)), bool(rf.get("readers"))
        fck = ck["fight22"]
        self.FL = fck["layout"]
        assert fightnet_.is_lever(self.FL), "the torch check plays 3.0c's line: the fight network as the lever"
        self.fnet = fightnet_.make_module(self.FL)
        self.fnet.load_state_dict({k: torch.as_tensor(np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)) for k, v in fck["model"].items()})
        self.fnet = self.fnet.to(self.dev).eval()
        self.lev_g = float((fck.get("dials") or {}).get("LEV_G", 0.0))
        h2 = self.net.head2
        self.held_g, self.pull_g = float(h2.held_g), float(h2.pull_g)
        self.pull_h = int(round(float(h2.pull_h)))
        self.pull_floor, self.plan_every = float(self.H2L["slowplan"]["floor"]), int(self.H2L["slowplan"]["every"])
        self.nh = len(self.H2L["slowplan"]["horizons"])
        self.NT = int(self.H2L["n_target"])
        self.si = slice(TP.HD_I0, TP.HD_I0 + self.NT)
        names = [tuple(x) for x in ck["input_names"]]
        self.ahead_in = any(g == "b22c ahead" for g, _ in names)
        self.settings = TP.player_settings(ck)                # (rule 10) HOLD_TARGETS (on the network), AIM_DICE_MEMORY_MS
        self.r = AD.keep_share(self.settings["aim_dice_memory_ms"])
        self.part = getattr(self.net, "move_aim", None)
        self.no_switch = str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")
        self.hgen = torch.Generator(device=self.dev).manual_seed(self.seed + 2121)   # (the held draw's numbers and coins: its own stream)
        self.round_secs = float(ck.get("round_secs") or 120.0)
        self.last_logits = self.last_target_logits = None
        self.n = 0

    # ---- the driver's calls
    @property
    def needs_xl(self):
        return True

    @property
    def needs_pose(self):
        return True

    @property
    def keep_on(self):
        return True

    @property
    def fight_due(self):
        return self.n > 0 and bool(self.k_r.any())

    @property
    def legsP(self):
        return self.net.legs

    def start(self, n):
        dev = self.dev
        self.n = n
        self.h = torch.zeros(n, TP.H, device=dev)
        self.H2S = head2_.State(n, self.H2L, dev)
        self.BS = belief_.State(n, self.BEL_L, dev)
        self.gv = 0
        self.TOK = btoken.Token(n, self.btokL)
        self.k_r = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hd_g = None
        self.hd_on = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hd_t = 0
        self.pl_odds = torch.full((n, self.nh, self.NT), 1.0 / self.NT, device=dev)
        self.pl_cnt = torch.zeros(n, dtype=torch.long, device=dev)
        self.fg_lev = torch.zeros(n, device=dev)
        self.fut = None

    def norm(self, obs):
        """the trainer's norm(): (obs - mean) / sqrt(var + 1e-8), clipped to +-10, rounded to half precision"""
        return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)

    def pre(self, obs, xl, pose, zmap, kf):
        """this frame of his seats up to the draw -> (his scores [n, 145] with every add but the part's, the memory they read [n, 512])"""
        net, dev = self.net, self.dev
        T_ = lambda a_: torch.from_numpy(np.ascontiguousarray(a_)).to(dev)       # noqa: E731
        x = T_(self.norm(obs))
        self.TOK.see(obs)
        bt = T_(self.TOK.features(np.asarray(pose, np.float32), np.asarray(zmap))).float()
        kft = T_(np.asarray(kf, np.float32))
        with torch.no_grad(), self.L:
            lg, _, h = net.step(x, self.h, xl=T_(np.asarray(xl, np.float32)), bt=bt, g2=self.H2S.adds(net.head2))
            zl = net.zl
            s_keep = self.H2S.s
            if bool(self.k_r.any()):                          # the lever at a keep reading (the frame after the item picker's tick), as the
                r_ = torch.nonzero(self.k_r).squeeze(1)        # rollout: the brain's state of its tick, the tracker's readouts, his inputs,
                tin = tracker_.inp(self.TRK_L, self.BS.s[r_], x[r_])   # his target scores before the pull, the item picker's state his
                trr = tracker_.readable(net.head2.trk.l3(net.head2.trk.trunk(tin)))   # outputs read, his memory after the frame, his
                xr = fightnet_.raw_lever(self.FL, self.BS.s[r_], trr, x[r_], torch.log_softmax(lg[r_, self.si].float(), -1), s_keep[r_],
                                         h[r_, :TP.H], kft[r_, 2].long(), kft[r_, 0], torch)   # target and its seconds
                L_f, _ = self.fnet(fightnet_.norm_in(self.FL, xr, torch))
                self.fg_lev = self.fg_lev.clone()
                self.fg_lev[r_] = L_f.float()
            self.gv += 1                                      # the brain's frame; at its tick the token's answer and the places ahead
            tick = self.gv % int(self.BEL_L["every"]) == 0
            self.BS.frame(net.belief, x, tick)
            if tick:
                sb = self.BS.s
                o1, o2, ah = net.track(sb), net.trackz(sb), net.ahead(sb)
                self.TOK.answer(None, o1.float().cpu().numpy(), o2.float().cpu().numpy(), np.asarray(pose, np.float32), np.asarray(zmap))
                if self.ahead_in:
                    self.TOK.answer_fut(ah.float().cpu().numpy(), np.asarray(pose, np.float32))
                    self.fut = self.TOK.fut.copy()
            te = kft[:, -1] > 0                               # the held draw (teacher/policy.py's order): the trip-end column, the frames
            k7 = kft[:, :-1]                                  # whose numbers are drawn anew, the pull, the lever, the pick
            first = self.hd_g is None
            fr = te | ((k7[:, 2].long() == 0) & (self.hd_t % 40 == 0)) | first
            if self.pull_g > 0:
                rf = fr | (self.k_r & (self.pl_cnt % self.plan_every == 0))
                self.pl_cnt = self.pl_cnt + self.k_r.long()
                if bool(rf.any()):
                    self.pl_odds = self.pl_odds.clone()
                    self.pl_odds[rf] = head2_.plan_odds(net.head2, s_keep[rf]).float()
                lg = head2_.add_bias(lg, head2_.pull_vec(self.pl_odds[:, self.pull_h], self.pull_g, self.pull_floor), TP.HD_I0)
            lg = head2_.add_bias(lg, fightnet_.lever_vec(fightnet_.lever_add(self.fg_lev, self.lev_g, torch), self.NT, torch), TP.HD_I0)
            self.last_target_logits = lg[:, self.si].float().cpu().numpy()
            lsm = torch.log_softmax(lg[:, self.si].float(), -1)
            self.hd_t += 1
            hon_prev = self.hd_on.clone()
            if bool(fr.any()):
                n = self.n
                gn = -torch.log(-torch.log(torch.rand(n, self.NT, generator=self.hgen, device=dev).clamp(1e-12, 1.0 - 1e-7)))
                cn = torch.rand(n, generator=self.hgen, device=dev) < self.held_g
                self.hd_g = gn if self.hd_g is None else torch.where(fr[:, None], gn, self.hd_g)
                self.hd_on = torch.where(fr, cn, self.hd_on)
            self.held_pick = (self.hd_on.clone(), (lsm + self.hd_g).argmax(-1))
            self.kcol = 3 * self.hd_on.long() + 4 * self.k_r.long()
            self.k_r = torch.zeros_like(self.k_r)             # the item picker's tick with the brain's: the next frame is a keep reading
            if tick:
                sb = self.BS.s
                u2 = head2_.feats(self.H2L, hands=h, ctrl=head2_.control_t(net, sb, h, head2_.ctrl_src(self.H2L)),
                                  fight=head2_.fight_t(net, sb, h, self.H2L), wv=None, goal=head2_.goal_u(self.H2L, k7, hon_prev),
                                  brain=sb, trk=net.track(sb), trz=net.trackz(sb), ahead=net.ahead(sb), obs=x)
                self.H2S.tick(net.head2, u2)
                self.k_r = torch.ones_like(self.k_r)
        self.h = h
        return lg, zl

    def post(self, act):
        """his seats' outputs as played [n, 13] (the draw's) -> [n, 13 + 1]: the held draw's target, the switch off, the keep column"""
        out = act.clone()
        if self.no_switch:
            out[:, 11] = 0
        out[:, 10] = torch.where(self.held_pick[0], self.held_pick[1], out[:, 10])
        return torch.cat([out, self.kcol[:, None]], 1).cpu().numpy().astype(np.int64)

    def fight_scores(self):
        out = np.zeros((self.n, 4), np.float32)
        out[:, 0] = np.clip(fightnet_.lever_add(self.fg_lev.cpu().numpy(), self.lev_g), -5.0, 5.0)
        return out

    def brain_answer(self):
        d = btoken.answer_of(self.TOK)
        if self.fut is not None and len(self.fut) == self.n:
            d["fut"] = self.fut.copy()
        return d

    def legs_logits(self, xl):
        x = torch.from_numpy(np.ascontiguousarray(np.asarray(xl, np.float32)[:, :self.net.legs[0].in_features])).to(self.dev)
        with torch.no_grad(), self.L:
            return TP.legs_fwd(self.net, x).cpu().numpy()


class TorchSeats:
    """the arena's driver for TorchSide sides (teacher/play.py's SeatsDriver's calls, the draw one for all seats). sides: [(seats, side,
    seed)] in the check's order (his side first); the frame's draws from a torch stream seeded with his side's seed, the dice's from seed +
    3005 (the trainer's DGEN's offset)"""

    def __init__(self, sides, mapname, device="cpu"):
        import game_base3 as B
        self.sides = [(np.asarray(s, np.int64), t, int(seed)) for s, t, seed in sides]
        self.mp = mapname
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev).manual_seed(self.sides[0][2])
        self.dgen = torch.Generator().manual_seed(self.sides[0][2] + 3005)   # (on the CPU, as the trainer's DGEN: draw30 moves its numbers)
        self.TT = torch.tensor(np.asarray(B.TURN, np.float32), device=self.dev)
        self.PT = torch.tensor(np.asarray(B.PITCH, np.float32), device=self.dev)
        self.last = [None] * len(self.sides)
        self.watch = None
        self.h = [None] * len(self.sides)

    def start(self, env):
        n = env.n
        if BRAIN_READ:
            g_ = np.zeros(n, np.float32)
            for seats, pol, _ in self.sides:
                g_[seats] = pol.rfg if pol.rf_read else 0.0
            env.set_brain_g(g_)
        for seats, pol, _ in self.sides:
            pol.start(len(seats))
        self.lean = torch.zeros(n, 2, dtype=torch.float64, device=self.dev)
        self.first = True

    def frame(self, env, groups, clock=None):
        from teacher.train import draw30 as D
        n = env.n
        a = np.zeros((n, N_ACTIONS + 1), np.int64)
        a[:, -1] = -1
        kf_ = head2_.np_kf_end(env)
        if hasattr(env, "fight_feat") and any(p.fight_due for _, p, _ in self.sides):
            fight22.reader_fx(env)                            # (as the numpy driver: the game's fight_feat() at a keep reading; the lever reads none of it)
        xlu_ = env.legs_prep()
        pz_, zz_ = btoken.pose_from_env(env, self.mp)
        reset = torch.from_numpy(np.asarray(env.hp[:n]) <= 0).to(self.dev) | bool(self.first)   # (a new life: the lean starts fresh)
        self.first = False
        grp = []
        for i, (seats, pol, _) in enumerate(self.sides):
            obs_ = pol.statement.flatten(groups)[seats]
            lg, zl = pol.pre(obs_, xlu_[seats], pz_[seats], zz_[seats], kf_[seats])
            grp.append(D.Group(lg, zl, pol.part, torch.from_numpy(seats).to(self.dev), torch.ones(len(seats), dtype=torch.bool, device=self.dev), pol.r))
            self.last[i] = dict(obs=obs_, xl=xlu_[seats], pose=pz_[seats], zmap=zz_[seats], kf=kf_[seats])
        lean0 = self.lean
        with torch.no_grad():
            out = D.frame(grp, env, np.asarray(env.script)[:n] == 0, self.lean, reset, self.dgen, self.TT, self.PT, sample_gen=self.gen)
        self.lean = out["lean"]
        for i, (seats, pol, _) in enumerate(self.sides):
            g = out["groups"][i]
            pol.last_logits = g.logits.float().cpu().numpy()
            a[seats] = pol.post(out["act"][g.rows])
            self.last[i].update(out=a[seats].copy(), logits=pol.last_logits)
        if self.watch is not None:
            self.reset_last = reset
            self.watch.frame(env, self, out, kf_)
        fs_ = np.zeros((n, 4), np.float32)
        for i, (seats, pol, _) in enumerate(self.sides):
            fs_[seats] = pol.fight_scores()
            self.last[i]["fight_scores"] = fs_[seats].copy()
        ans_ = dict(bel=np.zeros((n, 3), np.float32), ok=np.zeros(n, bool), band=np.zeros((n, 4), np.float32), ztop=np.full(n, -1, np.int16))
        if AHEAD_IN:
            ans_["fut"] = np.zeros((n, 3, 3), np.float32)
        for i, (seats, pol, _) in enumerate(self.sides):
            an_ = pol.brain_answer()
            self.last[i]["answer"] = an_
            for k_ in ans_:
                if k_ in an_:
                    ans_[k_][seats] = an_[k_]
        env.fg_score = fs_
        env.brain_in(ans_)
        if clock is not None:
            clock()
        if LEGS_IN:
            xl_ = env.legs_prep()
            lg_ = np.zeros((n, 17), np.float32)
            for i, (seats, pol, _) in enumerate(self.sides):
                lg_[seats] = pol.legs_logits(xl_[seats])
                self.last[i]["legs_logits"] = lg_[seats].copy()
            env.legs_lg = lg_
        return a
