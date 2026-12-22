"""The checks' one player (W-059 stage 2c, CLAUDE.md rules 9 and 10): every save, controls included, played through teacher/torch_policy.py's
network and through the frame's draw the trainer's rollout uses (teacher/train/draw30.py), each side under its own saved settings.

    side = TorchSide(path)                           a save
    drv = TorchSeats([(seats, side), ...], mapname)  the arena's driver (the numpy player's SeatsDriver it replaced is gone); every random
                                                     number of the frame's draw and of the held draw is the seats' dice (3.0g G1a: the game's
                                                     seat_dice, keyed to each seat's match, its frame and the draw's site: game/dice.py)
    drv.start(env); a = drv.frame(env, groups, clock=...)        the calls before env.step(a) of one frame -> a [n, 13 + 1]

Where (d30i): on the CPU, one torch thread a game process (device(): measured faster than the card for this shape).

What a frame does, for every side in turn and then for all seats at once (in the order of the numpy player it replaced, since deleted,
and of the trainer's rollout):
  his inputs taken by name (the save's statement) and normalised (the trainer's norm: clipped, rounded to half precision); the brain's
  token turned to his pose (btoken.Token, numpy, as the rollout's); the network's step (torch_policy.Policy.step: the hands with the
  movement network's door, gate and motor layer, the item picker's adds and mix, the turn's opening, the zoom mask,
  the holding-place mask where the save's HOLD_TARGETS is false); at a keep reading the lever (fightnet's torch module on the tracker's
  readouts, as the rollout makes it); the brain's frame and, at its tick, the token's answer, the places ahead and the item picker's tick;
  the held draw's numbers (Gumbel numbers from the side's own torch stream, as the rollout's) and the pull (the slow plan's odds); then
  ONE draw for every seat of both sides (draw30.frame: the part's adds where a save has one, the keys that will play by the game's finger
  rule, the turn and pitch through the dice at each save's own AIM_DICE_MEMORY_MS, fire); the held draw's target in place of the drawn
  one, the switch off (NO_SWITCH), the keep column. Then, as the numpy driver: the fight scores, the brain's answer, the clock, the movement
  network's logits on a second legs_prep(), only on a frame whose step reads them (legs_read: some seat's switch to his legs on or
  asked). (W-230) A side whose draws nothing reads (draws_read False: the server's person's seat) is not drawn (draw30's Group); each
  statement is flattened once a frame (the server's two sides share his); the game's fight options (fight_feat()) are not asked: the
  lever reads none of them, and the keep column (at most 7) never asks a fight option (FG_ASK).

Per side, from its own save (rule 10): the network and its part (or none), HOLD_TARGETS, AIM_DICE_MEMORY_MS, the turn's opening g, the
lever's LEV_G, the held draw's share and the pull's strength (the item picker's buffers). The game's per-player names are the arena's (its
settings file, his block laid over it; the other side's eyes per seat where the game takes them: checks/run.py).

The 3.0d readouts the check adds (checks/d30_readouts.py) read each frame through `self.watch` (None: nothing read).

(3.0f) A save whose side part plays (teacher/side30f.py; Policy.plays_f30) runs its seats through THE ONE SEAT RUNNER
(teacher/seat30f.py SeatRunner, the trainer's rollout's and the server's too: rule 9): the frame's side tables with the brain's placeholders
filled from its last tick (SeatRunner.tables), read in its step; after the step the stack he was short by
(after_step); the brain's shot count (the game's fr_shot) in the brain's frame and, at its tick, the brain's answers held (tick); the item
picker's item facts at its tick (h2_seat), the lever's fight facts at a keep reading (lever_seat).
The driver gives each frame the deaths of the step before (TorchSeats.frame's died, the game's truth row "died": seat30f.died_of) beside
done. The draw redraws its body keys by the seats' dice and forces its click trigger off where the weapon cannot fire (draw30.frame).

The draw is made without its log-probabilities (draw30.frame's step 6, log_probs=False): nothing here or in what reads a frame (the
readouts, the server) reads them; only the trainer does.

TorchSide(..., trace=True) (the server's, server/seat.py): the network's step through TracedStep, a TorchScript trace of the same step
checked against it to the bit before it plays (see there). The checks play the eager step."""
import sys
import warnings

import numpy as np
import torch


from teacher import belief as belief_
from teacher import btoken
from teacher import fightnet as fightnet_
from teacher import head2 as head2_
from teacher import seat30f
from teacher import side30f
from teacher import torch_policy as TP
from teacher import tracker as tracker_

N_ACTIONS = 13
LEGS_IN, BRAIN_READ, AHEAD_IN = True, True, True             # (the values 3.0c's end check played)


THREADS = 1                                                  # (torch's threads a game process: one; a check plays its games side by side)
DEVICE = ("cpu", "the CPU, one thread a game (d30i: measured faster than the card for one game's seats a frame, alone 33.4 against 20.9 "
                 "frames a second, eight at once 29.7 against 4.7)")


def device():
    """(the device, why) the torch check plays on: the CPU, one torch thread a game process. Measured at the integration (d30i): a game
    process steps its own 20 seats a frame, batches too small for the card (alone 20.9 frames a second on the card against 33.4 on the
    CPU), and eight game processes sharing the card each fall to 4.7 frames a second (29.7 on the CPU): the card is never the faster
    one for this shape, and the trainer holds most of it during a run"""
    torch.set_num_threads(THREADS)
    return DEVICE


def load(path, device="cpu"):
    """(net, ck): a save of 3.0c's line through the one loader of the torch path, teacher/torch_policy.py load() (its checks, its layouts,
    Policy, the part, HOLD_TARGETS, the weights strict), the network made ready to play (eval)"""
    net, _, ck = TP.load(path, device)
    return net.eval(), ck


TRACE_CHECK_FRAMES = 80                                      # (the calls on which the eager step plays and the trace is compared with it)


def _bits_equal(a, b):
    """a and b the same to the bit: shape, type and every value's bits (a float's sign of zero and its NaNs included)"""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.is_floating_point():
        iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16, torch.bfloat16: torch.int16}[a.dtype]
        return bool(torch.equal(a.contiguous().view(iv), b.contiguous().view(iv)))
    return bool(torch.equal(a, b))


def _say(msg):
    sys.stderr.write("{} {}\n".format(__name__, msg))
    sys.stderr.flush()


F30_OUT = ("sf", "click_base", "efp", "efp_r", "chooser", "held")   # (3.0f) what step leaves in net.f30 for the draw, returned by the trace


class _Step(torch.nn.Module):
    """net.step as the trace sees it: every argument a tensor, the item picker's five adds given one by one, (3.0e, change 19) the targets
    that lead nowhere, then (3.0f) the side tables one by one (three, or four with his own facts); -> (his logits, his memory after the
    frame, what the movement part's gate and motor added to his logits, and for a 3.0f network the tensors of net.f30 in F30_OUT's order)"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, h, xl, bt, g0, g1, g2_, g3, g4, ab, *side):
        lg, _, h2 = self.net.step(x, h, xl=xl, bt=bt, g2=(g0, g1, g2_, g3, g4), value=False, absent=ab,
                                  side=tuple(side) if side else None)
        if not side:
            return lg, h2, self.net.legs_add
        return (lg, h2, self.net.legs_add) + tuple(self.net.f30[k] for k in F30_OUT)


class TracedStep:
    """(W-S03, the server's network step) net.step (teacher/torch_policy.py Policy.step, value=False) as a TorchScript trace
    (torch.jit.trace, not frozen, not optimised for inference: the same operations on the network's own weights, run without Python
    between them). step(x, h, xl, bt, g2, ab) -> (his logits, his memory after the frame); net.zl and net.legs_add left as step leaves
    them (ab: the game's target_absent of the seats, [n, 17] bool: 3.0e, change 19).

    (3.0f) A network whose side part plays: the side tables are the trace's last arguments, and the tensors step leaves in net.f30 for the
    draw (F30_OUT) are returned by the trace, compared with the eager step's in the check below and put back in net.f30.

    What the trace holds as fixed: every choice step makes in Python for a save, which no number of the frame decides: the rule fade's g
    and its mask, the brain token's gate (the token in or out, its log), the attention's kept rows (from its gate) and its embedding path
    (fast_emb), the turn's opening (turn_mid_g), the holding places' mask (hold_targets), the weapon keys' mask (wkey_rule, 3.0e), the
    mask of the targets that lead nowhere on or off (absent_on, 3.0e change 19: the array itself is an argument), the movement maps and
    the rule fade's columns
    (the layouts loaded), the arguments' shapes, types and device and which are given, grad and inference mode, the network's train or
    eval mode. key() reads them all on every call; one that is not as it was when the trace was made drops the trace for good (said on
    the standard error) and the eager step plays from that call on. On the server none changes after the save is loaded (only the
    trainer sets them, between its rollouts).

    Before it plays: made on the first call's arguments; on the first check_frames calls the eager step plays and the trace runs on the
    same arguments beside it, its three outputs compared with eager's to the bit; one difference drops it for good (said on the standard
    error). Then the trace plays. (2026-12-19) The server makes these first calls in its load, before the brain says it is ready
    (server/seat.py ServerGame.warm_up, frames of a game of its own, thrown away): no played frame makes or checks the trace. Where it cannot be made (an argument not given, the movement part's add none, a failure of the trace)
    the eager step plays, said once."""

    def __init__(self, net, check_frames=TRACE_CHECK_FRAMES, say=_say):
        self.net, self.check_frames, self.say = net, int(check_frames), say
        self.fn = self.key0 = None
        self.state, self.checked, self.why = "new", 0, None   # (state: new, checking, on, off)

    def key(self, x, h, xl, bt, g2, ab, side=()):
        """(values, objects): everything the trace holds as fixed (see the class's note); the objects compared by identity. (3.0f) side:
        the side tables' shapes"""
        net, at = self.net, self.net.attn
        gate = getattr(at, "gate", None)
        sig = lambda t: None if t is None else (tuple(t.shape), t.dtype, str(t.device), bool(t.requires_grad))   # noqa: E731
        vals = (tuple(sig(t) for t in (x, h, xl, bt, ab)), None if g2 is None else tuple(sig(t) for t in g2),
                float(net.rfg), float(at.bgate), bool(net.hold_targets), getattr(net, "wkey_rule", None) is not None,
                bool(getattr(net, "absent_on", False)),
                float(getattr(net, "turn_mid_g", 0.0)), bool(at.fast_emb),
                None if gate is None else (gate._version, gate.data_ptr()), bool(net.training), bool(at.training),
                torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                tuple(sig(t) for t in side))   # (3.0f, last: the side tables)
        objs = (net.layouts["RF_L"], net.layouts["UNI"], net.ugm.get(str(x.device)))   # (3.0f, F-04: the network's own layouts)
        return vals, objs

    def _same(self, k):
        return k[0] == self.key0[0] and all(a is b for a, b in zip(k[1], self.key0[1]))

    def _drop(self, why):
        self.state, self.fn, self.why = "off", None, why
        self.say("NETWORK TRACE OFF, the eager step plays from here: {}".format(why))

    def _eager(self, x, h, xl, bt, g2, ab, side=()):
        lg, _, h2 = self.net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=tuple(side) if side else None)
        return lg, h2

    def _make(self, x, h, xl, bt, g2, ab, side=()):
        if any(t is None for t in (x, h, xl, bt, ab)) or g2 is None or len(g2) != 5 or any(t is None for t in g2):
            self._drop("the trace needs every argument given (xl, bt, the item picker's five adds and the targets that lead nowhere)")
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn = torch.jit.trace(_Step(self.net), (x, h, xl, bt) + tuple(g2) + (ab,) + tuple(side), check_trace=False)
        except Exception as e:                               # noqa: BLE001 - the eager step plays
            self._drop("the trace could not be made ({!r})".format(e))
            return
        self.fn, self.key0, self.state = fn, self.key(x, h, xl, bt, g2, ab, side), "checking"

    def __call__(self, x, h, xl, bt, g2, ab, side=None):
        """(3.0f) side: the side tables (a network whose side part plays), passed to the trace as its last arguments; net.f30 is left as
        the eager step leaves it (its tensors returned by the trace)"""
        side = tuple(side) if side is not None else ()
        if self.state == "new":
            self._make(x, h, xl, bt, g2, ab, side)
        if self.state == "off":
            return self._eager(x, h, xl, bt, g2, ab, side)
        if not self._same(self.key(x, h, xl, bt, g2, ab, side)):
            self._drop("a condition the trace holds as fixed is not as it was when it was made (its key: {} against {})".format(
                self.key(x, h, xl, bt, g2, ab, side)[0], self.key0[0]))
            return self._eager(x, h, xl, bt, g2, ab, side)
        if self.state == "checking":
            lg, h2 = self._eager(x, h, xl, bt, g2, ab, side)
            la = self.net.legs_add
            out = self.fn(x, h, xl, bt, *g2, ab, *side)
            pairs = [("logits", lg, out[0]), ("memory", h2, out[1]), ("the movement part's add", la, out[2])]
            if side:                                         # (3.0f) and every tensor of net.f30 the draw reads
                pairs += [("net.f30's " + k, self.net.f30[k], o) for k, o in zip(F30_OUT, out[3:])]
            bad = [nm for nm, a, b in pairs if la is None or a is None or not _bits_equal(a, b)]
            if bad:
                self._drop("on call {} the trace's {} differ from the eager step's".format(self.checked + 1, ", ".join(bad)))
            else:
                self.checked += 1
                if self.checked >= self.check_frames:
                    self.state = "on"
                    self.say("network trace on: its first {} calls equal to the bit to the eager step's (logits, memory, the movement "
                             "part's add{})".format(self.checked, ", net.f30" if side else ""))
            return lg, h2
        out = self.fn(x, h, xl, bt, *g2, ab, *side)
        self.net.zl, self.net.legs_add = out[1], out[2]
        if side:
            self.net.f30 = dict(zip(F30_OUT, out[3:]), h_prev=h)
        return out[0], out[1]


class Record:
    """what checks/run.py reads of a save without playing it: its [player] block (teacher/train/save30.py), its clock, its own settings"""

    def __init__(self, path):
        from teacher.train import save30
        ck = torch.load(path, weights_only=False, map_location="cpu")
        _, self.list_name = save30.statement_of(ck, path)
        self._ck_record = save30.record_of(ck)
        self.round_secs = float(ck.get("round_secs") or 120.0)
        self.player_settings = TP.player_settings(ck)
        self.has_part = TP.has_move_aim(ck["model"])

    def player_block(self):
        from teacher.train import save30
        return save30.player_block(self._ck_record, self.list_name)


class TorchSide:
    """one save playing a set of seats (see the module's note)"""

    def __init__(self, path, device="cpu", trace=False):
        import aim_dice as AD
        self.path, self.dev = path, torch.device(device)
        from teacher.train import save30
        self.net, ck = load(path, device)
        self.statement, self.list_name = save30.statement_of(ck, path)
        self.dims = [int(x) for x in ck["action_dims"]]
        assert tuple(self.dims) == tuple(TP.ACTION_DIMS)
        self.mean, self.var = np.asarray(ck["obs_mean"]), np.asarray(ck["obs_var"])
        self.inv_std = 1.0 / np.sqrt(self.var + 1e-8)
        self.H2L, self.BEL_L = self.net.layouts["H2L"], self.net.layouts["BEL_L"]   # (3.0f, F-04: its own network's layouts)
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
        self.pull_floor, self.plan_every = TP.pull_floor(ck), int(self.H2L["slowplan"]["every"])   # (3.0e: the floor its own save's)
        self.nh = len(self.H2L["slowplan"]["horizons"])
        self.NT = int(self.H2L["n_target"])
        self.si = slice(TP.HD_I0, TP.HD_I0 + self.NT)
        names = [tuple(x) for x in ck["input_names"]]
        self.input_names = names                              # (3.0f S1b: his own facts are taken from his inputs by these names)
        self.ahead_in = any(g == "b22c ahead" for g, _ in names)
        self.settings = TP.player_settings(ck)                # (rule 10) HOLD_TARGETS (on the network), AIM_DICE_MEMORY_MS
        self.r = AD.keep_share(self.settings["aim_dice_memory_ms"])
        self.part = getattr(self.net, "move_aim", None)
        self.no_switch = str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")
        self.round_secs = float(ck.get("round_secs") or 120.0)
        self.last_logits = self.last_target_logits = self.last_legs_add = self.last_side = None
        self.traced = TracedStep(self.net) if trace else None   # (trace: the server's; the checks play the eager step)
        self.f30 = self.net.plays_f30()                       # (3.0f) its side part plays: it reads the side tables (side30f.pack)
        self.sees_right = bool(save30.player_flat(save30.player_block(save30.record_of(ck), self.list_name)[0])["SEES_ENEMY_RIGHT"])   # (rule 10)
        self.n = 0

    draws_read = True                                        # (W-230: his draws are played; draw30's Group draws them)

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
        self.last_legs_add = None
        self.runner = None                                    # (3.0f) the one seat runner (TorchSeats.start makes it with the map's weapons)
        self.f30_in = None                                    # (3.0f) the frame's game numbers for the runner (TorchSeats.frame)

    def start_f30(self):
        """(3.0f) a game's start: a fresh seat runner for its seats; the first frame is a game's start"""
        self.runner = seat30f.SeatRunner(self.n, forgets=self.sees_right)
        self.gs = np.ones(self.n, bool)

    def norm(self, obs):
        """the trainer's norm(): (obs - mean) / sqrt(var + 1e-8), clipped to +-10, rounded to half precision"""
        return np.clip((obs - self.mean) * self.inv_std, -10, 10).astype(np.float16).astype(np.float32)

    def pre(self, obs, xl, pose, zmap, kf, absent, side=None, dice=None):
        """this frame of his seats up to the draw -> (his scores [n, 145] with every add but the part's, the memory they read [n, 512]).
        absent: (3.0e, change 19) the game's target_absent of his seats [n, 17] (bool), masked where his network's ABSENT_TARGET_MASK is on.
        side: (3.0f) his seats' side tables (side30f.pack's arrays: three, or four with his own facts), read where his side part plays.
        dice: (3.0g G1a) his seats' dice (game/dice.py SeatDice): the held draw's numbers where it renews"""
        net, dev = self.net, self.dev
        T_ = lambda a_: torch.from_numpy(np.ascontiguousarray(a_)).to(dev)       # noqa: E731
        x = T_(self.norm(obs))
        self.TOK.see(obs)
        bt = T_(self.TOK.features(np.asarray(pose, np.float32), np.asarray(zmap))).float()
        kft = T_(np.asarray(kf, np.float32))
        ab = T_(np.asarray(absent, bool))
        sd_ = None if not self.f30 else tuple(T_(np.asarray(a_, np.float32)) for a_ in side)
        R_, F_ = self.runner, self.f30_in                     # (3.0f) the seat runner and the frame's game numbers (TorchSeats.frame)
        self.last_side = side                                 # (3.0f) the tables his step read this frame, as last_logits (for the readers)
        with torch.no_grad():
            xl_t = T_(np.asarray(xl, np.float32))
            if self.traced is not None:                        # (the trainer's own step, or its trace checked against it: TracedStep)
                lg, h = self.traced(x, self.h, xl_t, bt, self.H2S.adds(net.head2), ab, **({"side": sd_} if self.f30 else {}))
            else:
                lg, _, h = net.step(x, self.h, xl=xl_t, bt=bt, g2=self.H2S.adds(net.head2), value=False, absent=ab,
                                    **({"side": sd_} if self.f30 else {}))
            zl = h
            self.last_legs_add = net.legs_add
            if self.f30:                                      # (3.0f) the stack he was short by
                R_.after_step(F_["alive"], self.gs, F_["lost"])
            s_keep = self.H2S.s
            if bool(self.k_r.any()):                          # the lever at a keep reading (the frame after the item picker's tick), as the
                r_ = torch.nonzero(self.k_r).squeeze(1)        # rollout: the brain's state of its tick, the tracker's readouts, his inputs,
                tin = tracker_.inp(self.TRK_L, self.BS.s[r_], x[r_])   # his target scores before the pull, the item picker's state his
                trr = tracker_.readable(net.head2.trk.l3(net.head2.trk.trunk(tin)))   # outputs read, his memory after the frame, his
                xr = fightnet_.raw_lever(self.FL, self.BS.s[r_], trr, x[r_], torch.log_softmax(lg[r_, self.si].float(), -1), s_keep[r_],
                                         h[r_, :TP.H], kft[r_, 2].long(), kft[r_, 0], torch)   # target and its seconds
                if fightnet_.x30f_width(self.FL):            # (3.0f) the fight facts: the runner's, or zeros where the side part does not play
                    sf_ = R_.lever_seat()[r_.cpu().numpy()] if self.f30 else np.zeros((len(r_), len(self.FL["x30f"]["seat"])), np.float32)
                    L_f, _ = self.fnet(fightnet_.norm_in(self.FL, xr, torch), fightnet_.lever_x30f(self.FL, x[r_], T_(sf_)))
                else:
                    L_f, _ = self.fnet(fightnet_.norm_in(self.FL, xr, torch))
                self.fg_lev = self.fg_lev.clone()
                self.fg_lev[r_] = L_f.float()
            self.gv += 1                                      # the brain's frame; at its tick the token's answer and the places ahead
            tick = self.gv % int(self.BEL_L["every"]) == 0
            shots_ = (T_(F_["shots"]) if (F_ is not None and F_["shots"] is not None and hasattr(net.belief, "shots")) else None)
            self.BS.frame(net.belief, x, tick, shots=shots_)   # (3.0f S4b: the brain's shot count, where the brain has it)
            o1 = o2 = ah = None
            if tick:
                sb = self.BS.s
                if self.f30:                                  # (3.0f) the brain's answers held for the block's fill until the next tick
                    R_.tick(net, sb, tracker_.inp(self.TRK_L, sb, x), net.layouts["AH_L"], np.asarray(pose, np.float32), net.head2.trk)
                o1, o2, ah = net.track(sb), net.trackz(sb), net.ahead(sb)
                self.TOK.answer(None, o1.float().cpu().numpy(), o2.float().cpu().numpy(), np.asarray(pose, np.float32), np.asarray(zmap))
                if self.ahead_in:
                    self.TOK.answer_fut(ah.float().cpu().numpy(), np.asarray(pose, np.float32))
                    self.fut = self.TOK.fut.copy()
            te = kft[:, -1] > 0                               # the held draw (the rollout's order, rollout_step30): the trip-end column, the frames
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
                from teacher.train import draw30 as D_
                if dice is None:
                    raise ValueError("the held draw renews: pre() needs his seats' dice (3.0g G1a)")
                gn, un = D_.held(dice, self.NT)               # (3.0g G1a: his seats' dice, as the rollout's held draw)
                gn = gn.float().to(dev)
                cn = un.to(dev) < self.held_g
                self.hd_g = gn if self.hd_g is None else torch.where(fr[:, None], gn, self.hd_g)
                self.hd_on = torch.where(fr, cn, self.hd_on)
            self.held_pick = (self.hd_on.clone(), (lsm + self.hd_g).argmax(-1))
            self.kcol = 3 * self.hd_on.long() + 4 * self.k_r.long()
            self.k_r = torch.zeros_like(self.k_r)             # the item picker's tick with the brain's: the next frame is a keep reading
            if tick:
                sb = self.BS.s
                x30h = (T_(R_.h2_seat(F_["pad"], self.H2L["x30f_seat"])) if (self.f30 and head2_.has_x30f(net.head2)) else None)   # (3.0f) the item facts (the
                #                                              rollout's rule: none, read as zeros, where the side part does not play)
                u2 = head2_.feats(self.H2L, hands=h, ctrl=head2_.control_t(net, sb, head2_.ctrl_src(self.H2L)),
                                  goal=head2_.goal_u(self.H2L, k7, hon_prev), brain=sb, trk=o1, trz=o2, ahead=ah, obs=x, x30f=x30h)
                self.H2S.tick(net.head2, u2)
                self.k_r = torch.ones_like(self.k_r)
        self.h = h
        if self.f30:
            self.gs = np.zeros(self.n, bool)
        return lg, zl

    def ticks_next(self):
        """(W-243) the coming pre() is the brain's tick (its gv one more, a multiple of BEL_L's every): the frame whose pre() reads the
        item picker's pads (f30_in's pad)"""
        return (self.gv + 1) % int(self.BEL_L["every"]) == 0

    def unread_outputs(self):
        """(W-243) the outputs of the frame's draw post() puts its own value in on every one of his seats: the legs' switch with
        NO_SWITCH, the target where the held draw is on for every seat (draw30.Group unread)"""
        out = (11,) if self.no_switch else ()
        if bool(self.held_pick[0].all()):
            out = (10,) + out
        return out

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
        with torch.no_grad():
            return TP.legs_fwd(self.net, x).cpu().numpy()


def legs_read(env, a):
    """(W-230; LEGS_IN) the coming step reads the movement network's logits (env.legs_lg): some seat's switch to his legs can be on after
    its _legs_step (game/game_legs.py): asked on this frame (a's column LEGS_HEAD is 1) or on already (env.legs: it stays on while
    legs_no < LEGS_OFF). Where neither, the step reads no row of them (no seat on his legs: legs_lg set to None unread), and the second
    legs_prep() and the logits are not worked out. Never true for a save with NO_SWITCH (post() puts 0 in column 11 and his legs never
    turn on) nor for the server's person's seat (NullSide.post gives 0)"""
    import game_base3 as B
    return bool((np.asarray(a)[:, B.LEGS_HEAD] == 1).any() or np.asarray(env.legs, bool).any())


class TorchSeats:
    """the arena's driver for TorchSide sides (the draw one for all seats). sides: [(seats, side)] in the check's order (his side first);
    every random number from the seats' dice (the game's seat_dice: 3.0g G1a)"""

    def __init__(self, sides, mapname, device="cpu"):
        import game_base3 as B
        self.sides = [(np.asarray(s, np.int64), t) for s, t in sides]
        self.mp = mapname
        self.dev = torch.device(device)
        self.TT = torch.tensor(np.asarray(B.TURN, np.float32), device=self.dev)
        self.PT = torch.tensor(np.asarray(B.PITCH, np.float32), device=self.dev)
        self.last = [None] * len(self.sides)
        self.watch = None
        self.h = [None] * len(self.sides)

    def start(self, env):
        n = env.n
        if BRAIN_READ:
            g_ = np.zeros(n, np.float32)
            for seats, pol in self.sides:
                g_[seats] = pol.rfg if pol.rf_read else 0.0
            env.set_brain_g(g_)
        for seats, pol in self.sides:
            pol.start(len(seats))
            if getattr(pol, "f30", False):                    # (3.0f) the one seat runner of its seats
                pol.start_f30()
        self.lean = torch.zeros(n, 2, dtype=torch.float64, device=self.dev)
        self.first = True

    def frame(self, env, groups, clock=None, done=None, died=None):
        """one frame of every seat before env.step -> the actions [n, 13 + 1]. done: the step before's round ends (None: none); died: (3.0f)
        the step before's deaths, the game's truth row's "died" (seat30f.died_of(info)), needed where a side's seat runner plays"""
        from teacher.train import draw30 as D
        from dice import SeatDice
        n = env.n
        dice = SeatDice.of(env.seat_dice(), device=self.dev)   # (3.0g G1a: every seat's dice this frame: its match's key and frame)
        a = np.zeros((n, N_ACTIONS + 1), np.int64)
        a[:, -1] = -1
        kf_ = head2_.np_kf_end(env)
        xlu_ = env.legs_prep()
        tab_ = np.asarray(env.tabsent, bool)                  # (3.0e, change 19: the targets that lead nowhere, made by the frame's observe())
        pz_, zz_ = btoken.pose_from_env(env, self.mp)
        reset_np = np.asarray(env.hp[:n]) <= 0
        if done is not None:
            reset_np = reset_np | (np.asarray(done[:n]) > 0)
        if self.first:
            reset_np = np.ones(n, dtype=bool)
        reset = torch.from_numpy(reset_np).to(self.dev)       # (a new life or round: the lean starts fresh)
        self.first = False
        pk_ = None
        for _, pol in self.sides:                          # (3.0f) the side tables, by the names each side's network was made on
            if getattr(pol, "f30", False):
                pk_ = side30f.pack(env, pol.net.side.cfg["tables"])
        if any(getattr(pol, "f30", False) for _, pol in self.sides):   # (3.0f) the seat runner's game numbers of the frame
            if died is None:
                raise ValueError("a 3.0f side's seat runner needs the step before's deaths (frame(..., died=)): the game's truth row's died")
            gs_ = np.ones(n, bool) if done is None else np.asarray(done[:n], bool)
            gone_ = gs_ | np.asarray(died[:n], bool)          # (the rollout's: a game's end or a death)
            lost_, yaw_, pit_ = seat30f.lost_now(env), *seat30f.view_of(env)
            shots_ = seat30f.shots_of(env)
            for seats, pol in self.sides:
                if getattr(pol, "f30", False):
                    pol.runner.end_life(gone_[seats])        # (a death or a game's end: the brain's answers no longer known, as the rollout)
                    pol.gs = pol.gs | gs_[seats]             # (a game's start: the stack's reset)
                    pol.f30_in = dict(A=seat30f.game_arrays(env, seats), yaw=yaw_[seats], pitch=pit_[seats], lost=lost_[seats],
                                      shots=None if shots_ is None else shots_[seats], alive=np.asarray(env.hp[:n])[seats] > 0,
                                      pad=seat30f.pad_belief(env, seats) if pol.ticks_next() else None)   # (3.0g H3: the item picker's
                    #                          pads, his own item belief; W-243: read by pre() at the brain's tick only, made for it alone)
        grp = []
        flat = []                                             # (W-230: each statement's inputs flattened once a frame; the server's two
        for i, (seats, pol) in enumerate(self.sides):        # sides share his)
            full = next((f_ for st_, f_ in flat if st_ is pol.statement), None)
            if full is None:
                full = pol.statement.flatten(groups)
                flat.append((pol.statement, full))
            obs_ = full[seats]
            f30_ = getattr(pol, "f30", False)                 # (a side without a network, server/seat.py NullSide: no side tables)
            sk_ = {}                                          # (3.0f) his seats' tables; (S1b) with his own facts from his input vector, by name
            if f30_:                                          # (the one seat runner: the brain's placeholders filled, then packed)
                F_ = pol.f30_in
                sk_ = dict(side=pol.runner.tables(F_["A"], F_["yaw"], F_["pitch"], pol.net.side.cfg["tables"], x=pol.norm(obs_),
                                                  x_names=pol.input_names))
            lg, zl = pol.pre(obs_, xlu_[seats], pz_[seats], zz_[seats], kf_[seats], tab_[seats],
                             dice=dice.rows(torch.from_numpy(seats).to(self.dev)), **sk_)   # (his seats' dice: the held draw)
            grp.append(D.Group(lg, zl, pol.part, torch.from_numpy(seats).to(self.dev), torch.ones(len(seats), dtype=torch.bool, device=self.dev), pol.r,
                               f30=pol.net.f30 if f30_ else None, draws_read=pol.draws_read, unread=getattr(pol, "unread_outputs", tuple)()))
            self.last[i] = dict(obs=obs_, xl=xlu_[seats], pose=pz_[seats], zmap=zz_[seats], kf=kf_[seats])
        with torch.no_grad():
            out = D.frame(grp, env, np.asarray(env.script)[:n] == 0, self.lean, reset, dice, self.TT, self.PT,
                          log_probs=False,                  # (no log-probability is read here: see the module's note)
                          rows=getattr(env, "wrows", None),   # (3.0e, card 18: the weapon rows observe() made; a version-2 part reads them,
                          aims=getattr(env, "waim", None),    # and the aim points' raw numbers, for the trigger's facts after the turn)
                          trow=None if pk_ is None else pk_[0])   # (3.0f: the full table rows)
        self.lean = out["lean"]
        for i, (seats, pol) in enumerate(self.sides):
            g = out["groups"][i]
            pol.last_logits = g.logits.float().cpu().numpy()
            a[seats] = pol.post(out["act"][g.rows])
            self.last[i].update(out=a[seats].copy(), logits=pol.last_logits)
        if self.watch is not None:
            self.reset_last = reset
            self.watch.frame(env, self, out, kf_)
        fs_ = np.zeros((n, 4), np.float32)
        for i, (seats, pol) in enumerate(self.sides):
            fs_[seats] = pol.fight_scores()
            self.last[i]["fight_scores"] = fs_[seats].copy()
        ans_ = dict(bel=np.zeros((n, 3), np.float32), ok=np.zeros(n, bool), band=np.zeros((n, 4), np.float32), ztop=np.full(n, -1, np.int16))
        if AHEAD_IN:
            ans_["fut"] = np.zeros((n, 3, 3), np.float32)
        for i, (seats, pol) in enumerate(self.sides):
            an_ = pol.brain_answer()
            self.last[i]["answer"] = an_
            for k_ in ans_:
                if k_ in an_:
                    ans_[k_][seats] = an_[k_]
        env.fg_score = fs_
        env.brain_in(ans_)
        if any(getattr(pol, "f30", False) for _, pol in self.sides):   # (ex_3.0_2) the brain's next-appearance answer, the seat runner's,
            nx_ = seat30f.no_answer(n)                      # for the game's weapon rows
            for seats, pol in self.sides:                    # (the rollout's, rule 9: handed after the network's step)
                if getattr(pol, "f30", False):
                    a_ = pol.runner.next_answer()
                    for k_ in nx_:
                        nx_[k_][seats] = a_[k_]
            env.brain_next_in(nx_)
        if clock is not None:
            clock()
        if LEGS_IN and legs_read(env, a):                     # (W-230: the movement network's logits only where the step can read them)
            xl_ = env.legs_prep()
            lg_ = np.zeros((n, 17), np.float32)
            for i, (seats, pol) in enumerate(self.sides):
                lg_[seats] = pol.legs_logits(xl_[seats])
                self.last[i]["legs_logits"] = lg_[seats].copy()
            env.legs_lg = lg_
        return a
