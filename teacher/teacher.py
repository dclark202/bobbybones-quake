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

# the first repository's code defaults at 3.0c's code (47f2017, sim/duel_env_ffa.py) for the per-player names a save's record leaves unset
DEFAULTS_47F2017 = dict(AIM2_SMOOTH_K=1.0, AIM5_LEAD=0.0, PERCEPT_SPEED_MAX=1.5, PERCEPT_SPEED_MAX_LG=0.0, PERCEPT_SPEED_MAX_RG=0.001, HB_CODIR=0.0,
                        KEY_SETS=False, FIRE_HOLD=7)
# 3.0c's final values the save's record does not carry (docs/runs/3.0c/PLAYED.md: "Set in the command only")
RUN_30C_FINAL = dict(KEY_SETS=True)


PLAYER_NAMES = dict(
    eyes=("ACQUIRE_MS", "AIM2_CAP_ECC", "AIM2_CAP_SLIP", "AIM2_C_ECC", "AIM2_C_SLIP", "AIM2_E0", "AIM2_FOCUS_GAIN", "AIM2_FOCUS_SIG", "AIM2_S0",
          "AIM2_SMOOTH_K", "AIM2_SPLIT_W", "AIM2_W", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_PURSUIT_GAIN", "AIM3_PURSUIT_TAU", "AIM3_RELOAD",
          "AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_W", "AIM5_LEAD", "FLINCH_MAX", "FLINCH_PER_DMG", "FLINCH_TAU", "PERCEPT_SIGMA", "PERCEPT_SPEED",
          "PERCEPT_SPEED_MAX", "PERCEPT_SPEED_MAX_LG", "PERCEPT_SPEED_MAX_RG", "PERCEPT_TAU", "PROJ_NOTICE_MS", "PROJ_READ_MS", "RANGE_TAU",
          "RANGE_WEBER", "REACT_MS", "SURPRISE_MS", "VEL_DELAY_MS", "VEL_MIN", "VEL_TAU", "VEL_WEBER"),
    hand=("HB_BETA", "HB_CODIR", "HB_FC", "LEVEL_PULL", "MOTOR_BASE", "MOTOR_NOISE", "PAD_DEG"),
    keys=("FIRE_HOLD", "JUMP_EVERY", "KEY_BURST", "KEY_EVERY", "KEY_RATE", "KEY_SETS", "NO_WALK"))
INT_NAMES = ("FIRE_HOLD",)
BOOL_NAMES = ("KEY_SETS", "NO_WALK")


def _load(path):
    import torch
    return torch.load(path, weights_only=False, map_location="cpu")


def check_config(ck, numpy_player=False):
    """[(what, holds)] every condition the trimmed player keeps decided; a save for which one does not hold is refused. numpy_player: the
    numpy player's load (Teacher) also refuses the 3.0d pieces it does not have; the torch path (teacher.torch_policy, the trainer, the
    checks' torch player) plays them and does not ask"""
    sd = ck["model"]
    h2 = ck.get("head2") or {}
    lu = ck.get("legs_unify") or {}
    f22 = ck.get("fight22") or {}
    rf = ck.get("rule_fade") or {}
    w24 = ck.get("w24") or {}
    att = ck.get("attn") or {}
    np_ = lambda k: np.asarray(sd[k].float().numpy() if hasattr(sd[k], "float") else sd[k])    # noqa: E731
    h2W = {k[6:]: np_(k) for k in sd if k.startswith("head2.")}
    out = [
        ("no learned map (cell.weight)", "cell.weight" not in sd),
        ("a list of its own (input_names) and no movement inputs inside it (inputs.legs)", bool(ck.get("input_names")) and not (ck.get("inputs") or {}).get("legs")),
        ("no meld fades (meld)", not ck.get("meld")),
        ("the attention part with its door open", ck.get("attn") is not None and float(np.abs(np_("attn.door.weight")).sum()) > 0),
        ("the attention's layout without the memory query (mem)", not att.get("mem")),
        ("the brain's token, the brain and the belief", ck.get("btoken") is not None and "attn.btok_emb.weight" in sd and ck.get("belief") is not None),
        ("the brain's token gate above 0", float((ck.get("btoken") or {}).get("gate", 0.0)) > 0),
        ("the brain's inputs not faded (belief.fade g 0)", not float(((ck.get("belief") or {}).get("fade") or {}).get("g", 0.0)) > 0),
        ("the rule fade with readers, g above 0, no second or clean group", bool(rf) and bool(rf.get("readers")) and float(rf.get("g", 0.0)) > 0
         and not ((rf.get("more") or {}).get("cols") and float((rf.get("more") or {}).get("g", 0.0)) > 0) and not (rf.get("clean") or {}).get("cols")),
        ("no weapon timing (w24)", not w24.get("motor") and "w24_emb.weight" not in sd and "w24_mot.0.weight" not in sd),
        ("the legs' yaw, look and mid settings at their neutral values", float(ck.get("legs_yaw_g", 1.0) if ck.get("legs_yaw_g") is not None else 1.0) == 1.0
         and float(ck.get("legs_yaw_gate") or 0.0) == 0.0 and float(ck.get("legs_look_fade") or 0.0) == 0.0 and float(ck.get("mid_bias_level") or 0.0) == 0.0
         and float(ck.get("unmap_fade", lu.get("unmap_fade", 0.0)) or 0.0) == 0.0 and float(ck.get("legs_pos_yaw", lu.get("pos_yaw", 0.0)) or 0.0) == 0.0
         and float(ck.get("legs_soft_floor", lu.get("soft_floor", 0.0)) or 0.0) == 0.0),
        ("the turn's opening (turn_mid30) in the save", ck.get("turn_mid30") is not None),
        ("the legs' branch inside, legs_unify with the door (feat) open and the gate, no guide, no residual", "legs.0.weight" in sd and bool(lu.get("feat"))
         and "legs_door.weight" in sd and float(np.abs(np_("legs_door.weight")).sum() + np.abs(np_("legs_door.bias")).sum()) > 0 and bool(lu.get("gate"))
         and not lu.get("guide") and not lu.get("residual")),
        ("no switch fade", not ck.get("switch_fade")),
        ("the legs' switch retired (NO_SWITCH)", str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")),
        ("no slow memory, no ordered outputs, no v0.4 head", ck.get("slow") is None and not ck.get("ordered") and ck.get("head") is None),
        ("the strategy head (head2) with the goal part and the slow plan, nothing else of its parts", bool(h2) and head2.has_goal(h2) and bool(h2.get("slowplan"))
         and not h2.get("cmb") and not h2.get("ins") and not h2.get("keep") and not h2.get("slowhalf") and not h2.get("outlook")
         and not (h2.get("trk22") and h2.get("desc22")) and not int(h2["widths"].get("wv", 0)) and not int(h2["widths"].get("fight", 0))
         and not int(h2["widths"].get("slowback", 0)) and str(h2.get("ctrl_src", "none") or "none") != "none"),
        ("the head acts by its add (add above 0, mix 0, wadd 0, no pointer, no fire push)", float(h2W.get("add", 0.0)) > 0 and float(h2W.get("mix", 0.0)) == 0.0
         and float(h2W.get("wadd", 0.0)) == 0.0 and "op_v.weight" not in h2W and "fsc.weight" not in h2W
         and float(np.abs(h2W["target.weight"]).sum() + np.abs(h2W["target.bias"]).sum()) > 0),
        ("the held draw at 1 and the pull above 0", float(h2W.get("held_g", 0.0)) > 0 and float(h2W.get("pull_g", 0.0)) > 0),
        ("the head's weapon part (winp) on", "winp.weight" in h2W),
        ("the fight network as the lever, its norm measured", bool(f22) and int((f22.get("layout") or {}).get("version", 0)) == 2
         and (f22.get("layout") or {}).get("norm") is not None),
        ("no nearby rows, via points, pass odds, instructions", ck.get("near23") is None and ck.get("via24") is None and ck.get("passodds") is None
         and ck.get("ins") is None),
        ("the brain's readouts trk and trz", "track.0.weight" in sd and "trackz.0.weight" in sd),
        ("the action dims of 3.0c's game", [int(x) for x in ck["action_dims"]] == [3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3]),
    ]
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
        R = self._ck_record
        if R.get("player") is not None:                      # (W-045) a save of the carried trainer (teacher/train/trainer30.py) holds its
            pl = R["player"]                                 # [player] block whole (CLAUDE.md rule 10): played as it is, every name there
            miss = [k for names in PLAYER_NAMES.values() for k in names if k not in pl]
            if miss:
                raise ValueError("the teacher: the save's player block lacks {}".format(miss))
            block = {part: {k: (bool(pl[k]) if k in BOOL_NAMES else int(pl[k]) if k in INT_NAMES else float(pl[k])) for k in names}
                     for part, names in PLAYER_NAMES.items()}
            return block, {k: "the save's player block" for names in PLAYER_NAMES.values() for k in names}
        sim = (R["live"].get("sim") or {})
        ev = R["env_vars"]
        top = dict(REACT_MS=R["react_ms"], ACQUIRE_MS=R["acquire_ms"], NO_WALK=R["no_walk"])
        fast = str(ev.get("FAST_HANDS", "0")) not in ("0", "", "0.0")
        key_every = ev.get("KEY_EVERY")
        dflt = dict(DEFAULTS_47F2017, PAD_DEG=600.0 if fast else 240.0, KEY_EVERY=4.0,
                    KEY_BURST=(20.0 if (fast and int(float(key_every or 4)) == 1) else (16.0 if fast else 10.0)))
        block, src = {}, {}
        for part, names in PLAYER_NAMES.items():
            block[part] = {}
            for k in names:
                if k in top and top[k] is not None:
                    v, s = top[k], "the save's own entry"
                elif sim.get(k) is not None:
                    v, s = sim[k], "live.sim"
                elif ev.get(k) not in (None, ""):
                    v, s = ev[k], "env_vars"
                elif self.list_name == "30c" and k in RUN_30C_FINAL:
                    v, s = RUN_30C_FINAL[k], "3.0c's PLAYED.md (not in the save's record)"
                else:
                    v, s = dflt[k], "not in the save's record: the code default at 47f2017"
                if k in BOOL_NAMES:
                    v = v if isinstance(v, bool) else str(v) not in ("0", "", "0.0", "False", "false")
                elif k in INT_NAMES:
                    v = int(float(v))
                else:
                    v = float(v)
                block[part][k] = v
                src[k] = s
        return block, src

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
