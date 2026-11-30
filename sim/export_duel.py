"""Export a trained GRU duel policy (policy.pt) to plain numpy arrays for the game server (no torch there).

    python sim/export_duel.py --run duel_gru_v2 --out data/duellive/policy.npz
    python sim/export_duel.py --run duel_gru_v12 --env duel_env_ffa_v12 --set INTENT_HOLD=8 --out ...

The simulator's switches the network was trained with and that change how it is fed or driven (INTENT_HOLD, ITEM_BELIEF,
AIM_LEVEL, ...) go into the file as "env_vars", and the length of a training round as "round_secs": the plugins set them
before they load the simulator (none of them reached a server until 2026-10-08). Newer checkpoints carry both; --set
and --round-secs give or override them (the runs up to v12: --set INTENT_HOLD=8).

(v0.4.1) A network with the brain's token (the checkpoint's "btoken", "belief", "track", "track_z" and the attention part's
btok_emb, btok_mark) also gets the brain (belief.*), the two readouts the token is made of (track.*, trackz.*; not the readout
ahead, which the token does not read), the layouts as text, and the token's layout with its gate: the checkpoint's gate as it
was at that save, or --btoken-gate. plugins/netpass.py steps the brain while the gate is above zero. A network without the
token is written exactly as before.

(2.2c) A network with the aggression lever (the checkpoint's "fight22", sim/fightnet.py VERSION_LEVER) also gets its layout with the
measured norm and its dials as text ("fight22") and its layers ("fight22.<name>"): plugins/netpass.py plays it as test_suite.Policy does.
2.2b's fight network of four options (layout version 1) is refused. A head with the tracker and without the desc outlooks (2.2b on) is
written with the tracker's weights only.
"""
import argparse
import datetime
import json
import os
import re

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--env", default="duel_env_v2", help="simulator module the policy was trained in")
ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a simulator switch the network was trained with")
ap.add_argument("--policy", default="policy.pt", help="the save of the run to export: a file in its folder, or a full path (a copy of a running trainer's save: it is rewritten while the run goes on)")
ap.add_argument("--legs", default="", help="the movement network's run (duel_env's LEGS): its policy.npz goes beside the output as legs.npz")
ap.add_argument("--version", default="", help="the version name the server's welcome shows (default: from the run's name, duel_gru_v0_3_1b -> v0.3.1)")
ap.add_argument("--updated", default="", help="the date the welcome shows as last updated (default: today, the day of the export and upload)")
ap.add_argument("--btoken-gate", type=float, default=-1.0, help="(v0.4.1) the brain token's gate in the file (-1: the checkpoint's own; 0: shut, the network as without it)")
ap.add_argument("--head2-gate", type=float, default=-1.0, help="(v0.4.3) the strategy head's gate in the file (-1: the checkpoint's own; 0: none)")
ap.add_argument("--rule-fade-g", type=float, default=-1.0, help="(v0.4.2a) the rule fade's gate in the file (-1: the checkpoint's own; 0: none)")
ap.add_argument("--no-readouts", action="store_true", help="(B-283) leave the brain's readouts ahead and 'in control' and the shadow win value out (by default they go in when the "
                "checkpoint has them: nothing plays from them, the plugin's mind view (!mind on) shows them)")
ap.add_argument("--round-secs", type=float, default=0.0, help="the length of a training round on the server's map (0: from the checkpoint, else the plugin's default)")
a = ap.parse_args()


def version_name(run):
    """the docs' version name of a run (owner, 2026-10-11: v0.1 is duel_gru_v15c; duel_gru_v0_3 -> v0.3, a restart's letter
    dropped: duel_gru_v0_3_1b -> v0.3.1)"""
    m = re.match(r"duel_gru_v(\d+(?:_\d+)+)[a-z]?$", run)
    return "v" + m.group(1).replace("_", ".") if m else "v0.1" if run == "duel_gru_v15c" else run


ck = torch.load(os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", a.run, a.policy), weights_only=False, map_location="cpu")
if ck.get("fight22") is not None:                           # (2.2b) a network with 2.2b's fight network of four options (layout version 1): the
    import sys as _sys_f                                     # plugins do not play it (its readings of the options, the one list, its weapon nudge,
    _sys_f.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the hands' inputs of the option he is on). (2.2c) The aggression lever
    import fightnet as _fightnet_x                           # (VERSION_LEVER) is played: plugins/netpass.py, plugins/duelbot.py
    if not _fightnet_x.is_lever(ck["fight22"]["layout"]):
        raise SystemExit("REFUSED: {} has the fight network of 2.2b with its four options (sim/fightnet.py layout version {}: its readings of "
                         "the fight options, the one list, its weapon nudge, the hands' inputs of the option he is on): plugins/netpass.py and "
                         "plugins/duelbot.py play only 2.2c's aggression lever, and a server would play it wrong. Not exported".format(
                             a.policy, ck["fight22"]["layout"].get("version")))
sd = {k: v.cpu().numpy() for k, v in ck["model"].items()}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
env_vars = dict(ck.get("env_vars") or {})
if "STYLE_P" in (ck.get("game_vars") or {}):                # (v0.3 on) trained with no styles, or with this share: the plugins draw by it
    env_vars["STYLE_P"] = str(ck["game_vars"]["STYLE_P"])
env_vars.update(dict(x.split("=", 1) for x in a.set))
env_vars.setdefault("AUTO_HOP", "1")                         # (v0.3.7) always said: the plugins put the bot's cg_autoHop to it (a checkpoint
#                                                              that does not say was trained with the simulator's auto-hop, 1)
round_secs = a.round_secs or float(ck.get("round_secs") or 0.0)
legs = {}
if str(env_vars.get("LEGS", "0")) not in ("0", "", "0.0"):   # a network with legs is nothing without their network
    assert a.legs, "this network has legs (LEGS=1): give --legs <the movement network's run>"
    import shutil
    shutil.copy(os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", a.legs, "policy.npz"), os.path.join(os.path.dirname(os.path.abspath(a.out)), "legs.npz"))
    legs = {"legs": np.array("legs.npz"), "legs_run": np.array(a.legs)}
# (v0.2) the attention part: the layout of the tokens as text ("attn") and its weights under "attn.<name>", as the
# checkpoint has them. The plugins give both to sim/attn.py's forward_np (plugins/netpass.py); the two value outputs
# for the long count (v2) are the trainer's alone and stay behind.
attn = {}
if ck.get("attn") is not None:
    attn = {"attn": np.array(json.dumps(ck["attn"]))}
    attn.update({k: v for k, v in sd.items() if k.startswith("attn.")})
    assert "attn.door.weight" in attn, "the checkpoint names an attention part and has no weights for it"
    _aw = int(ck["inputs"]["n"]) if ck.get("inputs") else sd["enc.0.weight"].shape[1]    # (a cleaned list: the tokens are cut from the
    assert int(ck["attn"]["obs_dim"]) == _aw, "the tokens are cut from {} inputs, the network has {}".format(ck["attn"]["obs_dim"], _aw)   # whole list, the encoder reads its first n_hands)
legs_in = {}                                                 # (LEGS_IN, B-253) his legs' branch: its weights as legs_w0 ... legs_bp
if "legs.0.weight" in sd:                                    # (the movement network's file goes beside it all the same: the simulator
    assert legs, "this network has its legs inside (LEGS_IN): give --legs <the movement network's run> as well"   # finds his ways with it)
    legs_in = {"legs_w0": sd["legs.0.weight"], "legs_b0": sd["legs.0.bias"], "legs_w1": sd["legs.2.weight"], "legs_b1": sd["legs.2.bias"],
               "legs_wp": sd["legs.4.weight"], "legs_bp": sd["legs.4.bias"]}
    lz_ = np.load(os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "sim_runs", a.legs, "policy.npz"))     # (v0.3.2) the branch reads the inputs the legs' file makes:
    assert int(lz_["w0"].shape[1]) == int(sd["legs.0.weight"].shape[1]), \
        "the branch has {} inputs, the legs' network {} {} (the three of a look point: LEGS_LOOK, movement_env.N_C2)".format(  # 61, or 64
            sd["legs.0.weight"].shape[1], a.legs, lz_["w0"].shape[1])
def on_(k_):
    return str(env_vars.get(k_, "0")) not in ("0", "", "0.0")


if on_("LEGS_TURN_ADD") or on_("LEGS_KEYS_ADD"):              # (v0.3.2) his turn correction on his legs is the fourteenth output; (v0.3.3,
    n_ = 13 + int(on_("LEGS_TURN_ADD")) + 5 * int(on_("LEGS_KEYS_ADD"))       # LEGS_KEYS_ADD) the five "my legs' / mine" follow
    assert len(ck["action_dims"]) == n_, "LEGS_TURN_ADD / LEGS_KEYS_ADD and {} outputs ({} expected)".format(len(ck["action_dims"]), n_)
uni = {}                                                     # (--legs-feat, --legs-guide) the layout as text, legs_door, the guide's weights
if ck.get("legs_unify") is not None:
    assert legs_in, "a network with legs_unify has the legs' branch inside"
    uni = {"legs_unify": np.array(json.dumps(ck["legs_unify"]))}
    if "legs_door.weight" in sd:
        uni.update(legs_door_w=sd["legs_door.weight"], legs_door_b=sd["legs_door.bias"])
    if "legs_guide" in sd:
        uni["legs_guide"] = sd["legs_guide"]
    for n_ in ("legs_gate", "legs_motor", "legs_res_a", "legs_res"):     # (v0.3.4 A, B)
        if n_ + ".weight" in sd:
            uni.update({n_ + "_w": sd[n_ + ".weight"], n_ + "_b": sd[n_ + ".bias"]})
if "switch_fade" in ck:                                      # (v0.3.4 C, --switch-fade) the bias taken off the switch's "legs" choice
    uni["switch_fade"] = np.array(float(ck["switch_fade"]))
slow = {}                                                    # (--slow-mem) the slow memory: its layout as text and its weights
if ck.get("slow") is not None:
    slow = {"slow": np.array(json.dumps(ck["slow"]))}
    slow.update({k: v for k, v in sd.items() if k.startswith("slow.")})
    assert "slow.door.weight" in slow, "the checkpoint names a slow memory and has no weights for it"
order = {}                                                   # (v0.4, --ordered-heads) the order as text, the tables under "order.t<output>.weight"
if ck.get("ordered"):
    order = {"ordered": np.array(json.dumps(ck["ordered"]))}
    order.update({k: v for k, v in sd.items() if k.startswith("order.")})
head = {}                                                    # (v0.4) the head (sim/head.py): its layout as text and its weights under "head.<name>"
if ck.get("head") is not None:                               # (plugins/netpass.py gives both to head.np_tick; its values, win bands and
    head = {"head": np.array(json.dumps(ck["head"]))}        # guesses are the trainer's alone and stay behind, as the aux layers)
    head.update({k: v for k, v in sd.items() if k.startswith("head.") and not k.startswith(("head.v_short.", "head.v_long.", "head.win.", "head.aux."))})
    assert "head.plan_in.weight" in head and "head.target.weight" in head, "the checkpoint names a head and has no weights for it"
brain = {}                                                   # (v0.4.1) the brain, its two readouts and the token (sim/btoken.py); plugins/netpass.py
if ck.get("btoken") is not None:                             # steps them as test_suite.Policy does (the readout ahead and the aux layers stay behind)
    assert ck.get("belief") is not None and attn and "attn.btok_emb.weight" in attn, "the checkpoint names a brain token without its brain or its first layer"
    bt_ = dict(ck["btoken"])
    if a.btoken_gate >= 0:
        bt_["gate"] = float(a.btoken_gate)
    brain = {"btoken": np.array(json.dumps(bt_)), "belief": np.array(json.dumps(ck["belief"]))}
    for k_ in ("track", "track_z"):
        if ck.get(k_) is not None:
            brain[k_] = np.array(json.dumps(ck[k_]))
    brain.update({k: v for k, v in sd.items() if k.startswith(("belief.", "track.", "trackz."))})
    assert "belief.gru.weight_ih" in brain and ("track.0.weight" in brain or "trackz.0.weight" in brain), "the brain's or its readouts' weights are missing"
else:
    assert a.btoken_gate < 0, "--btoken-gate: this network has no brain token"
mind = {}                                                    # (B-283) the brain's readouts the mind view shows (plugins/mindlog.py): ahead
if brain and not a.no_readouts:                              # (sim/ahead.py) and v0.4.3's "in control" (sim/control.py); nothing plays from them
    for k_ in ("ahead", "control"):
        if ck.get(k_) is not None and "{}.0.weight".format(k_) in sd:
            mind[k_] = np.array(json.dumps(ck[k_]))
            mind.update({k: v for k, v in sd.items() if k.startswith(k_ + ".")})
    cl_ = ck.get("control")                                  # (v0.4.2b, layout version 2: sim/control.py) readouts side by side,
    if isinstance(cl_, dict) and int(cl_.get("version", 1)) == 2:   # "control.<name>.{0,2}.*" (belief: the brain's 256; both: the
        nm_ = [r_["name"] for r_ in cl_.get("readouts", [])]        # brain's 256 then the hands' 512); for the mind view only
        if nm_ and all("control.{}.{}.{}".format(n_, i_, w_) in sd for n_ in nm_ for i_ in (0, 2) for w_ in ("weight", "bias")):
            mind["control"] = np.array(json.dumps(cl_))
            mind.update({k: v for k, v in sd.items() if k.startswith(tuple("control.{}.".format(n_) for n_ in nm_))})
    wv_ = ck.get("win_value")                                # (2026-10-27) the shadow win value (sim/win_value.py; a top-level entry, never in
    if isinstance(wv_, dict) and wv_.get("model") is not None:   # "model"): its layout as text, "win_value.{0,2}.{weight,bias}"; for the mind
        mind["win_value"] = np.array(json.dumps(wv_["layout"]))  # view only (Linear-ReLU-Linear on the brain's 256 then the hands' 512)
        mind.update({"win_value." + k: np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, np.float32) for k, v in wv_["model"].items()})
        assert all("win_value.{}.{}".format(i_, w_) in mind for i_ in (0, 2) for w_ in ("weight", "bias")), "win_value: not a Linear-ReLU-Linear"
    r24_ = ck.get("readouts24")                              # (2.4a) silent strategic readouts: layout & weights for mind view
    if isinstance(r24_, dict) and r24_.get("model") is not None:
        mind["readouts24"] = np.array(json.dumps(r24_["layout"]))
        mind.update({"readouts24." + k: np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, np.float32) for k, v in r24_["model"].items()})
near23 = {}                                                  # (2.3c, sim/near23.py) the item picker's nearby rows: the scorer, its layout as text, the share
if ck.get("near23") is not None and "near.v.weight" in sd:   # they play at (the save's live NEAR_ROWS): plugins/netpass.py plays them as test_suite.Policy
    lv_ = ck.get("live") or {}                               # (the save's live values: the trainer's under "trainer")
    near23 = {"near23": np.array(json.dumps(ck["near23"])),
              "near_rows": np.array(np.float32(float((lv_.get("trainer") or {}).get("NEAR_ROWS", lv_.get("NEAR_ROWS", 0.0)) or 0.0)))}
    near23.update({k: v for k, v in sd.items() if k.startswith("near.")})
if "vpi.weight" in sd:                                       # (2.3c) the hands' value parts (v: combat, vpi: items, vpw: win): the mind view shows them
    near23.update({k: v for k, v in sd.items() if k.split(".")[0] in ("v", "vpi", "vpw")})
head2 = {}                                                   # (v0.4.3, sim/head2.py) the strategy head: its layout as text, its weights
if ck.get("head2") is not None:                              # (its value is the trainer's alone), the readout ahead and an "in control"
    assert brain, "the strategy head reads the brain: the checkpoint has no brain token"     # readout it reads; plugins/netpass.py steps it
    head2 = {"head2": np.array(json.dumps(ck["head2"]))}    # as test_suite.Policy does
    head2.update({k: v for k, v in sd.items() if k.startswith(("head2.", "ahead.", "control.", "fight.")) and not k.startswith("head2.v.")})   # (1.7b: the fight odds the head reads)
    if a.head2_gate >= 0:
        head2["head2.gate"] = np.array(np.float32(a.head2_gate))
    assert "head2.plan_in.weight" in head2 and "head2.gate" in head2, "the checkpoint names a strategy head and has no weights for it"
    if ck["head2"].get("slowplan"):                          # (2.1d, the pull) the slow plan inside the head: its layers, strength and horizon go with
        assert all("head2.plan.l{}.{}".format(i_, w_) in head2 for i_ in (1, 2, 3) for w_ in ("weight", "bias")) and "head2.pull_g" in head2 \
            and "head2.pull_h" in head2, "the head names the slow plan and the checkpoint has not its weights or its pull"   # the head's (the layout
        print("the slow plan inside the head (2.1d): horizons {}, the pull's strength {:.4f} on horizon {}, floor {}, refresh every {}".format(   # names
            ck["head2"]["slowplan"]["horizons"], float(head2["head2.pull_g"]), int(round(float(head2["head2.pull_h"]))),                         # its settings)
            ck["head2"]["slowplan"]["floor"], ck["head2"]["slowplan"]["every"]))
    if ck["head2"].get("outlook"):                           # (2.1f) the outlook inside the head: its layers, strength and kind go with the head's
        assert all("head2.out.l{}.{}".format(i_, w_) in head2 for i_ in (1, 2, 3) for w_ in ("weight", "bias")) and "head2.out_g" in head2             and "head2.out_pick" in head2, "the head names the outlook and the checkpoint has not its weights or its dials"
        print("the outlook inside the head (2.1f): kinds {}, the term's strength {:.4f}, the kind that plays {} ({})".format(
            ck["head2"]["outlook"]["kinds"], float(head2["head2.out_g"]), int(round(float(head2["head2.out_pick"]))),
            ck["head2"]["outlook"]["kinds"][int(round(float(head2["head2.out_pick"])))]))
    if ck["head2"].get("trk22") and not ck["head2"].get("desc22"):   # (2.2b on) the tracker alone (the desc outlooks and the map sense out): its
        assert all("head2.trk.l{}.{}".format(i_, w_) in head2 for i_ in (1, 2, 3) for w_ in ("weight", "bias")),             "the head names the tracker and the checkpoint has not its weights"                  # weights go with the head's (head2.trk.*)
        print("the tracker inside the head (2.2b on): {} outputs; no desc outlooks".format(len(ck["head2"]["trk22"]["outs"])))
    elif ck["head2"].get("trk22"):                           # (2.2a) the tracker, the desc outlooks, the second value go with the head's (head2.trk.*,
        assert all("head2.trk.l{}.{}".format(i_, w_) in head2 for i_ in (1, 2, 3) for w_ in ("weight", "bias")) and "head2.out_src" in head2 \
            and all("head2.dsc.desc.{}".format(k_) in head2 for k_ in ("l1s.weight", "l1t.weight", "l2.weight", "l3.weight")), \
            "the head names 2.2a's parts and the checkpoint has not their weights or out_src"     # head2.dsc.*, head2.vw.*); the map sense the desc
        ms_x = ck.get("map_sense")                           # term reads: the checkpoint's "map_sense" (its layout, its weights); the server needs
        assert ms_x is not None, "2.2a's desc term reads the map sense: the checkpoint has no map_sense"    # its tables in <QLBOT_ROOT>/data/maps
        head2["map_sense"] = np.array(json.dumps(ms_x["layout"]))
        head2.update({"map_sense." + k_: np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_, np.float32) for k_, v_ in ms_x["model"].items()})
        print("2.2a's parts inside the head: the tracker ({} outputs), the desc outlooks {}, out_src {} ({}); the map sense with it ({} maps)".format(
            len(ck["head2"]["trk22"]["outs"]), ck["head2"]["desc22"]["sibs"], int(round(float(head2["head2.out_src"]))),
            "desc" if int(round(float(head2["head2.out_src"]))) == 1 else "the built outlook", len(ms_x["layout"]["maps"])))
    if ck["head2"].get("slowhalf"):                          # (2.1e) the slow halves inside the head: every half's layers and the three dials go
        nk_ = len(ck["head2"]["slowhalf"]["clocks"])         # with the head's (the layout names their clocks; the read-back is the inp's columns)
        assert all("head2.slow.{}.{}.{}".format(k_, l_, w_) in head2 for k_ in range(nk_) for l_ in ("inp", "l2", "l3") for w_ in ("weight", "bias")) \
            and all("head2.slow.{}.gru.{}".format(k_, w_) in head2 for k_ in range(nk_) for w_ in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")) \
            and all("head2." + b_ in head2 for b_ in ("slow_mix", "slow_back", "slow_pick")), \
            "the head names the slow halves and the checkpoint has not their weights or their dials"
        print("the slow halves inside the head (2.1e): clocks {} head ticks, the pull's source mix {:.4f}, the read-back's gate {:.4f}, the half "
              "that plays {}".format(ck["head2"]["slowhalf"]["clocks"], float(head2["head2.slow_mix"]), float(head2["head2.slow_back"]),
                                     int(round(float(head2["head2.slow_pick"])))))
else:
    assert a.head2_gate < 0, "--head2-gate: this network has no strategy head"
if head2 and (ck.get("head2") or {}).get("keepq") and "head2.keepq.weight" in sd and ck.get("stay") is not None:   # (2.1, sim/stay.py) the stay
    head2["stay"] = np.array(json.dumps(ck["stay"]["layout"]))     # value the keep choice's quiet layer reads: its layout as text, its weights
    head2.update({"stay." + k_: np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_, np.float32)   # (the scale among them) under
                  for k_, v_ in ck["stay"]["model"].items()})                                                         # "stay.<name>"; its Adam stays
if head2 and ck.get("passodds") is not None and "passr.l1.weight" in sd:     # (1.7) the brain's pass readout: the order's candidates' odds
    head2["passodds"] = np.array(json.dumps(ck["passodds"]))
    head2.update({k: v for k, v in sd.items() if k.startswith("passr.")})
insx = {}                                                    # (2.1) the head's choice of an instruction: the scorer (inside the head: head2.ins_* of
if ck.get("ins") is not None and ck.get("appraise") is not None and (ck.get("head2") or {}).get("ins") and "head2.ins_iv.weight" in sd:    # the weights) and the appraisals it reads
    import sys as _sys_x
    _sys_x.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import head2 as _head2_x
    insx = dict(ins=np.array(json.dumps(dict(layout=ck["head2"]["ins"], seen=int(ck["ins"].get("seen", 0)), warm=int(ck["ins"].get("warm", 0)),   # their layouts.
                                             none_row=int(ck["ins"].get("none_row", -1)), fill=dict(ck["ins"].get("fill") or {})))),                 # plugins/netpass.py does NOT give
                appraise=np.array(json.dumps(ck["appraise"]["layout"])))                                    # instructions yet (TRAINER_PARTS.md):
    insx.update({"ins." + k_: v_ for k_, v_ in _head2_x.np_ins_params({k_: v_ for k_, v_ in sd.items() if k_.startswith("head2.ins_")}).items()})   # (under the scorer's short names: plugins/netpass.py's)
    insx.update({"appraise." + k_: np.asarray(v_) for k_, v_ in ck["appraise"]["model"].items()})
    for nm_ in ("known", "spawn", "map_sense"):              # (the brain's readouts "does he know where I am" and "where does he respawn"; the
        if ck.get(nm_) is not None and (nm_ != "map_sense" or int(ck["head2"]["ins"].get("ms", 0) or 0)):    # map sense where the rows read it:
            insx[nm_] = np.array(json.dumps(ck[nm_]["layout"]))                                              # plugins/netpass.py fills the rows)
            insx.update({nm_ + "." + k_: np.asarray(v_) for k_, v_ in ck[nm_]["model"].items()})
fight = {}                                                   # (2.2c) the aggression lever (sim/fightnet.py VERSION_LEVER): its layout with the measured
if ck.get("fight22") is not None:                            # norm and its dials (LEV_G) as text ("fight22"), its layers under "fight22.<name>";
    assert head2, "the lever reads the strategy head's state and its tracker: the checkpoint has no strategy head"   # plugins/netpass.py reads it
    fl_ = ck["fight22"]["layout"]                            # at each keep reading as test_suite.Policy does (NpFight.reading_lever)
    assert fl_.get("norm") is not None, "the lever's inputs have no measured norm (tools/lever22_init.py): not a network to play"
    assert all("head2.trk.l{}.{}".format(i_, w_) in head2 for i_ in (1, 2, 3) for w_ in ("weight", "bias")), "the lever reads the tracker: no head2.trk.* weights"
    dl_ = dict(ck["fight22"].get("dials") or {})
    assert float(dl_.get("FGT_G", 0.0)) == 0.0 and float(dl_.get("FGT_W", 0.0)) == 0.0, "the lever's file names 2.2b's dials FGT_G / FGT_W above 0"
    fight = {"fight22": np.array(json.dumps(dict(layout=fl_, dials=dl_)))}
    fight.update({"fight22." + k_: np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_, np.float32)
                  for k_, v_ in ck["fight22"]["model"].items()})
    assert all("fight22.l{}.{}".format(i_, w_) in fight for i_ in (1, 2, 3) for w_ in ("weight", "bias")), "the lever's layers are missing"
    print("the aggression lever (2.2c): {} inputs, hidden {}, LEV_G {:.4f}, its last layer's size {:.4f}".format(
        fl_["width"], fl_["hid"], float(dl_.get("LEV_G", 0.0)), float(np.linalg.norm(fight["fight22.l3.weight"]))))
rfade = {}                                                   # (v0.4.2a, sim/rule_fade.py) the faded columns and the gate g; plugins/netpass.py
if ck.get("rule_fade") is not None:                          # fades them as test_suite.Policy does (and with "readers", the simulator's
    rf_ = dict(ck["rule_fade"])                              # readers take the brain's answer: BRAIN_READ in env_vars)
    if a.rule_fade_g >= 0:
        rf_["g"] = float(a.rule_fade_g)
    assert not (rf_.get("readers") and float(rf_.get("g", 0.0)) > 0) or brain, "the rule fade's readers need the brain in the file"
    rfade = {"rule_fade": np.array(json.dumps(rf_))}
    if rf_.get("clean"):
        cl_rf = dict(rf_["clean"])
        rfade["rf_clean_cols"] = np.asarray([int(c_) for c_ in (cl_rf.get("cols") or ())], np.int64)
        rfade["rf_clean_g"] = np.array(np.float32(float(cl_rf.get("g", 0.0))))
else:
    assert a.rule_fade_g < 0, "--rule-fade-g: this network has no rule fade"
w24x = {}
if ck.get("w24") is not None and "w24_emb.weight" in sd:
    w24x = {"w24": np.array(json.dumps(ck["w24"])),
            "w24_w": np.asarray(sd["w24_emb.weight"], np.float32),
            "w24_g": np.array(np.float32(float((ck["w24"] or {}).get("g", 0.0))))}
if "legs_yaw_g" in ck:
    w24x["legs_yaw_g"] = np.array(np.float32(float(ck["legs_yaw_g"])))
if "legs_look_fade" in ck:
    w24x["legs_look_fade"] = np.array(np.float32(float(ck["legs_look_fade"])))
if ck.get("via24") is not None and "via.v.weight" in sd:
    w24x["via24"] = np.array(json.dumps(ck["via24"]))
    w24x["via_g"] = np.array(np.float32(float(ck.get("via_g", 0.0))))
    w24x.update({k: v for k, v in sd.items() if k.startswith("via.")})
# (2026-11-11, the cleaned input lists: sim/input_list.py) A network of a list reads its own columns, by name. The file carries where
# each of them sits in the simulator's full list (input_src), the list's sizes and the names; plugins/netpass.py takes those columns
# out of the simulator's inputs. The simulator named in the file is the FULL one (duel_env_ffa): the list's own module
# (duel_env_ffa18) reads docs/INPUTS.csv, which a game server's image does not hold, and the plugins never call step().
inlist = {}
if ck.get("inputs"):
    import csv
    I_ = dict(ck["inputs"])
    full_ = {(r["group"], r["input"]): i for i, r in enumerate(csv.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8")))}
    assert len(full_) >= int(I_["full"]), "docs/INPUTS.csv has {} inputs, the network's list was cut from {}".format(len(full_), I_["full"])
    src_ = [full_[(g_, n_)] for g_, n_ in ck["input_names"]]
    assert len(src_) == int(I_["n"]) == len(ck["obs_mean"]) and len(set(src_)) == len(src_), "the list's names and its sizes differ"
    assert sd["enc.0.weight"].shape[1] == int(I_["n_hands"]), "the encoder reads {} inputs, the list's hands {}".format(
        sd["enc.0.weight"].shape[1], I_["n_hands"])
    assert a.env in ("duel_env_ffa", "duel_env_ffa{}".format(I_["list"])), "--env: a network of list {} is exported for duel_env_ffa".format(I_["list"])
    a.env = "duel_env_ffa"
    inlist = dict(input_src=np.asarray(src_, np.int64), inputs=np.array(json.dumps(I_)), input_names=np.array(json.dumps(ck["input_names"])))
np.savez(a.out, w0=sd["enc.0.weight"], b0=sd["enc.0.bias"], w1=sd["enc.2.weight"], b1=sd["enc.2.bias"],
         wih=sd["gru.weight_ih"], whh=sd["gru.weight_hh"], bih=sd["gru.bias_ih"], bhh=sd["gru.bias_hh"],
         wp=sd["pi.weight"], bp=sd["pi.bias"], obs_mean=ck["obs_mean"], obs_var=ck["obs_var"],
         **({"cell": sd["cell.weight"]} if "cell.weight" in sd else {}),
         action_dims=np.array(ck["action_dims"]), run=np.array(a.run), env=np.array(a.env),
         minutes=np.array(ck.get("minutes", 0.0)), react_ms=np.array(ck.get("react_ms", 150.0)), acquire_ms=np.array(ck.get("acquire_ms", 0.0)), no_walk=np.array(bool(ck.get("no_walk", False))),
         env_vars=np.array(json.dumps(env_vars)), version=np.array(a.version or version_name(a.run)),
         updated=np.array(a.updated or datetime.date.today().isoformat()), **attn, **slow, **head, **order, **legs, **legs_in, **uni, **brain, **{**mind, **head2}, **near23, **rfade, **w24x, **inlist, **insx, **fight, **({"round_secs": np.array(round_secs)} if round_secs > 0 else {}))
print("wrote", a.out, "obs", ck["obs_dim"], "(list {}: {} of the simulator's {})".format(I_["list"], I_["n"], I_["full"]) if inlist else "", "actions", ck["action_dims"], "minutes", round(ck.get("minutes", 0.0)), "switches", env_vars,
      "round", round_secs or "plugin default",
      "| attention: {} tokens, door {}".format(ck["attn"]["tokens"], "open" if np.abs(attn["attn.door.weight"]).sum() > 0 else "shut (the part is skipped)") if attn else "",
      "| head: a tick every {} frames, plan_in {}".format(ck["head"]["every"], "open" if np.abs(head["head.plan_in.weight"]).sum() > 0 else "at zero") if head else "",
      "| brain: {} numbers in its token, gate {:.4f}".format(json.loads(str(brain["btoken"]))["dim"], json.loads(str(brain["btoken"]))["gate"]) if brain else "",
      "| readouts for the mind view: {}".format(", ".join(k for k in ("ahead", "control", "win_value") if k in mind) or "none") if brain else "",
      "| strategy head: gate {:.4f}, plan_in {}".format(float(head2["head2.gate"]), "open" if np.abs(head2["head2.plan_in.weight"]).sum() > 0 else "at zero") if head2 else "",
      "| rule fade: {} columns, g {:.4f}, readers {}".format(len(json.loads(str(rfade["rule_fade"]))["cols"]), json.loads(str(rfade["rule_fade"]))["g"],
                                                            bool(json.loads(str(rfade["rule_fade"])).get("readers"))) if rfade else "")
