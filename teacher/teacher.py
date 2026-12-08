"""The teacher: a save of 3.0c's line (3.0c's end, or the control: 2.2e's end converted to 3.0c's game) played as the first repository's
checks played it, through the numpy player copied in teacher/policy.py, with what the meld needs of it beside (docs/design/MELD.md 3):

  Teacher(path, seed, zones_dir)   the save at `path` (an argument: no path in the code); `seed` the player's own random streams (the checks:
                                   1 for his side, 2 for the opponent's); `zones_dir` the folder of the maps' zone files (<map>.json: the
                                   game's data folder's sim/zones), which the brain's answer reads
  .statement                       the save's input statement (teacher/inputs_30c.py, list 30c, or teacher/inputs_30a.py, list 30a): the
                                   one entry that maps the game's named inputs to its row; the load refuses a save whose input names are not
                                   the statement's run-era names, in order
  .act(...), .fight_scores(), .brain_answer(h), .legs_logits(xl)    the player's own (teacher/policy.py), driven by teacher/play.py
  .draw_logits()                   the 145 logits of the thirteen outputs as the last act() drew them (every add in)
  .values(h_before, h_after)       the save's value outputs for the seats of the last act()
  .player_block()                  the save's [player] block (eyes, hand, keys) from its own record, as settings.use(path, player=) takes it
  .net_settings()                  the network-side settings the save plays at, read from the save

The load also refuses a save outside the configuration the trimmed player keeps (check_config): every branch trimmed from the copy is
decided by one of those tests."""
import numpy as np

from teacher import head2, inputs_30a, inputs_30c, zonemap
from teacher.policy import Policy

STATEMENTS = {"30c": inputs_30c, "30a": inputs_30a}

# (W-059) the per-player names, their defaults and the save's checks live in teacher/train/save30.py (the torch path's, which needs
# nothing of this numpy player); read from there
from teacher.train.save30 import BOOL_NAMES, DEFAULTS_47F2017, INT_NAMES, PLAYER_NAMES, RUN_30C_FINAL  # noqa: E402,F401
from teacher.train import save30  # noqa: E402


def _load(path):
    import torch
    return torch.load(path, weights_only=False, map_location="cpu")


def check_config(ck, numpy_player=False):
    """[(what, holds)] every condition the trimmed player keeps decided; a save for which one does not hold is refused. numpy_player: the
    numpy player's load (Teacher) also refuses the 3.0d pieces it does not have; the torch path (teacher.torch_policy, the trainer, the
    checks' torch player) plays them and does not ask"""
    out = save30.check_config(ck)                            # (3.0c's configuration: teacher/train/save30.py)
    sd = ck["model"]
    pl = ck.get("player") or {}                              # (3.0d, W-059) what the numpy player (teacher/policy.py) does not have: a save that
    out += [] if not numpy_player else [                     # carries one of these is refused by its load, so it never plays a 3.0d save
        ("no movement-and-aim part (move_aim.* weights): the numpy player has none", not any(str(k).startswith("move_aim.") for k in sd)),
        ("fresh aim dice (the player block's AIM_DICE_MEMORY_MS 0): the numpy player has no dice memory",
         not float(pl.get("AIM_DICE_MEMORY_MS", 0.0) or 0.0) > 0.0),
        ("the holding places among the targets (the player block's HOLD_TARGETS true): the numpy player has no holding-place mask",
         bool(pl.get("HOLD_TARGETS", True))),
    ]
    return out


class Teacher(Policy):
    def __init__(self, path, seed, zones_dir):
        ck = _load(path)
        bad = [w for w, ok in check_config(ck, numpy_player=True) if not ok]
        if bad:
            raise ValueError("the teacher: {} is outside the trimmed player's configuration: {}".format(path, "; ".join(bad)))
        lst = (ck.get("inputs") or {}).get("list")
        if lst not in STATEMENTS:
            raise ValueError("the teacher: {} reads list {}; statements exist for {}".format(path, lst, sorted(STATEMENTS)))
        st = STATEMENTS[lst]
        names = [tuple(x) for x in ck["input_names"]]
        if names != [tuple(x) for x in st.TEACHER_NAMES]:
            raise ValueError("the teacher: {}'s input names are not list {}'s statement's run-era names, in order".format(path, lst))
        if int(ck["inputs"]["n_brain"]) != st.N_BRAIN or int(ck["inputs"]["n_hands"]) != st.N_HANDS:
            raise ValueError("the teacher: the save's brain / hands widths differ from the statement's")
        zonemap.set_folder(zones_dir)
        super().__init__(path, seed=seed)
        self.statement = st.statement()
        self.list_name = lst
        self._ck_record = dict(env_vars=dict(ck.get("env_vars") or {}), live=dict(ck.get("live") or {}), react_ms=ck.get("react_ms"),
                               player=ck.get("player"),
                               acquire_ms=ck.get("acquire_ms"), no_walk=ck.get("no_walk"), dead_tok_fade=ck.get("dead_tok_fade"),
                               turn_mid30=ck.get("turn_mid30"), btoken=ck.get("btoken"), rule_fade_g=(ck.get("rule_fade") or {}).get("g"),
                               belief_fade=(ck.get("belief") or {}).get("fade"), lev=((ck.get("fight22") or {}).get("dials")),
                               attn_gate=np.asarray(ck["model"]["attn.gate"].float().numpy()) if "attn.gate" in ck["model"] else None,
                               attn_gated=bool((ck.get("attn") or {}).get("gated")))
        g = lambda k: np.asarray(ck["model"][k].float().numpy(), np.float32)     # noqa: E731
        self.vW = (g("v.weight"), g("v.bias"))
        self.v2W = (g("v2.weight"), g("v2.bias")) if "v2.weight" in ck["model"] else None
        self.hvW = (g("head2.v.weight"), g("head2.v.bias")) if "head2.v.weight" in ck["model"] else None
        wv = ck.get("win_value")
        self.wvW = None
        if wv is not None:
            m = wv["model"]
            gg = lambda k: np.asarray(m[k].float().numpy() if hasattr(m[k], "float") else m[k], np.float32)    # noqa: E731
            self.wvW = (gg("0.weight"), gg("0.bias"), gg("2.weight"), gg("2.bias"))
            self.wvL = dict(wv["layout"])
        self.lever_V = None

    # ---- what the meld reads
    def draw_logits(self):
        """[B, 145] the logits of the thirteen outputs as the last act() drew them: the network's own with every add (the legs' door, gate
        and motor layer, the head's add, the turn's opening) and, on the target's 17, the pull and the lever (act's last_target_logits)"""
        lg = np.array(self.last_logits, np.float32, copy=True)
        o = np.concatenate([[0], np.cumsum(self.dims)]).astype(int)
        lg[:, o[10]:o[11]] = self.last_target_logits
        return lg

    def values(self, h_before, h_after):
        """the save's values for the seats of the last act() (h_before: their memory arrays before it, h_after: after):
          v          [B]     the hands' value (the trainer's Policy.step: v(h) on the fast GRU's state after the frame)
          v2         [B, 2]  the hands' second value head (v2 on the same state: the pay for items and stack, its two parts)
          head       [B]     the item picker's value (head2.value: v on [its state this frame's outputs read, the hands' memory after the frame])
          win        [B]     the shadow win value (sim/win_value.py, the save's top-level "win_value": on [the brain's state, the hands' memory]
                             at half precision; the trainer kept it at the brain's ticks, here on the brain's state after this frame)
          lever      [B, 2]  the lever's two values (fightnet: the damage and frags part, the win-chance part), made at a keep reading and held"""
        hf = np.asarray(h_after, np.float32)[:, :self.H]
        out = dict(v=(hf @ self.vW[0].T + self.vW[1])[:, 0])
        if self.v2W is not None:
            out["v2"] = hf @ self.v2W[0].T + self.v2W[1]
        if self.hvW is not None:
            S = int(self.h2["size"])
            s = np.asarray(h_before, np.float32)[:, self.h2_at:self.h2_at + S]
            out["head"] = (np.concatenate([s, hf], 1) @ self.hvW[0].T + self.hvW[1])[:, 0]
        if self.wvW is not None:
            from teacher import btoken
            br, _ = btoken.unpack(self.brainP, self.btok, np.asarray(h_after)[:, self.brain_at:])
            x = np.concatenate([np.asarray(br.s, np.float32), hf], 1).astype(np.float16).astype(np.float32)
            out["win"] = (np.maximum(x @ self.wvW[0].T + self.wvW[1], 0.0) @ self.wvW[2].T + self.wvW[3])[:, 0]
        B = len(hf)
        if self.lever_V is None or len(self.lever_V) != B:
            self.lever_V = np.zeros((B, 2), np.float32)
        if self.fg_last is not None and self._fg_seen is not self.fg_last:
            r_, o_ = self.fg_last
            self.lever_V = self.lever_V.copy()
            self.lever_V[r_] = o_["V"]
            self._fg_seen = self.fg_last
        out["lever"] = self.lever_V.copy()
        return out

    _fg_seen = None

    def player_block(self):
        """(block, sources): the save's [player] block ({"eyes": {...}, "hand": {...}, "keys": {...}}) from its own record: the live values
        it held at its save (live.sim), else its environment (env_vars), else its own entries (react_ms, acquire_ms, no_walk); a name its
        record leaves unset: 3.0c's final value where PLAYED.md names one (3.0c's saves only), else the first repository's code default at
        3.0c's code. sources names where each value came from"""
        return save30.player_block(self._ck_record, self.list_name)

    def net_settings(self):
        """the network-side settings the save plays at, read from the save (and the player's own attributes made from it)"""
        R = self._ck_record
        gate = R["attn_gate"]
        return dict(
            input_list=self.list_name, inputs=len(self.mean), hands_read=int(self.w0.shape[1]),
            brain_token_gate=float(self.bgate), rule_fade_g=float(self.rfg), rule_fade_columns=[int(c) for c in self.rf_cols],
            rule_fade_readers=bool(self.rf_read), brain_fade=R["belief_fade"],
            turn_mid30_g=None if self.turn_mid30 is None else float(self.turn_mid30), turn_mid30=R["turn_mid30"],
            dead_tok_fade=R["dead_tok_fade"], attn_gated=R["attn_gated"],
            attn_gate_rows_at_minus_30=None if gate is None else [int(i) for i in np.nonzero(np.asarray(gate) <= -30.0)[0]],
            head2_gate=float(self.h2W["gate"]), head2_mix=float(self.h2W.get("mix", 0.0)), head2_add=float(self.h2W.get("add", 0.0)),
            head2_wadd=float(self.h2W.get("wadd", 0.0)), head2_live=bool(self.h2_live), held_g=float(self.held_g), pull_g=float(self.pull_g),
            pull_h=int(self.pull_h), pull_floor=float(self.pull_floor), plan_every=int(self.plan_every), lever=bool(self.lever),
            lev_g=float(self.lev_g), fight22_dials=R["lev"], no_switch=bool(self.no_switch), legs_unify=dict(self.uni),
            react_ms=float(self.react_ms), acquire_ms=float(self.acquire_ms), round_secs=float(self.round_secs))
