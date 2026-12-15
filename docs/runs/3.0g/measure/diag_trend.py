"""3.0g, the diagnosis after update 20 (WORKLOG W-197), item 3: the trainer's records of all 40 updates as tables, and for each column
whether it turns near update 20 or drifts steadily from update 1.

    .venv/bin/python docs/runs/3.0g/measure/diag_trend.py > docs/runs/3.0g/measure/diag_trend.md

Reads the last 40 records of data/runs/duel_gru_3_0g/metrics.jsonl (start.json: 245 records came with the start), opened for reading
only. The tables show updates 1, 2, 4, ..., 40. The shape column (all 40 updates): the least-squares slope over updates 1-20 and 21-40,
each in units of the column's spread (its standard deviation over the 40 updates) per 20 updates; "turns" where the two slopes have
opposite signs and both are over 0.5, "steady up/down" where both have the same sign and are over 0.5, "first half only" / "second half
only" where only one is, "flat" otherwise. The labels are arithmetic on the records; read the numbers."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
RUN = os.path.join(HERE, "data", "runs", "duel_gru_3_0g")
OUTS = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk", "zoom", "lift the mouse", "intention (target)",
        "his legs", "his way")


def get(d, path):
    for p in path.split("."):
        if d is None:
            return None
        if p.startswith("[") and p.endswith("]"):
            i = int(p[1:-1])
            d = d[i] if isinstance(d, list) and len(d) > i else None
        else:
            d = d.get(p) if isinstance(d, dict) else None
    if isinstance(d, bool):
        return float(d)
    if isinstance(d, str) and d in ("anchor", "snapshot"):         # (games.league.opponent_now: 1 an anchor of the league, 0 his snapshot)
        return 1.0 if d == "anchor" else 0.0
    return float(d) if isinstance(d, (int, float)) else None


GROUPS = [
    ("The learner", [("opponent an anchor (1) or his snapshot (0)", "games.league.opponent_now"), ("kl", "kl"), ("clip_frac", "clip_frac"), ("lr", "lr"), ("entropy", "entropy"), ("ppo.pg", "ppo.pg"),
                     ("ppo.value_loss", "ppo.value_loss"), ("ppo.entropy", "ppo.entropy"),
                     ("lp max err (learner vs played)", "d30.played_vs_learner_logp.max_err"),
                     ("win value td ev", "win_value.td.ev"), ("win value cal ev", "win_value.cal.ev"),
                     ("item picker v_loss", "head2.v_loss"), ("item picker pg_loss", "head2.pg_loss"), ("item picker clip_share", "head2.clip_share")]),
    ("kl_heads by output (nats)", [("kl " + n, "kl_heads.[{}]".format(i)) for i, n in enumerate(OUTS)]),
    ("The usual pay's parts (a player-minute)", [(k, "pay_terms.per_player_min." + k) for k in
                                                ("frag", "death", "dmg_dealt", "dmg_taken", "item_MH", "item_RA", "item_YA", "item_flat_other",
                                                 "big_order", "stack_keep", "item_decay", "drops", "win_part", "rail")]),
    ("The aim label (d30g.aim, d30f.push.aim, d30f.aim_grad)", [
        ("scale", "d30g.aim.scale"), ("measured", "d30g.aim.measured"), ("stop_turn (minibatch)", "d30g.aim.stop_turn"),
        ("stop_pitch (minibatch)", "d30g.aim.stop_pitch"), ("minibatches", "d30g.aim.minibatches"), ("move_turn", "d30g.aim.move_turn"),
        ("move_pitch", "d30g.aim.move_pitch"), ("mem_ratio", "d30g.aim.mem_ratio"), ("mem_capped_share", "d30g.aim.mem_capped_share"),
        ("push.aim.ratio", "d30f.push.aim.ratio"), ("push.aim.levelled", "d30f.push.aim.levelled"), ("push.aim.usual", "d30f.push.aim.usual"),
        ("push.aim.gated_share", "d30f.push.aim.gated_share"), ("aim_grad.c2c", "d30f.aim_grad.c2c"), ("aim_grad.ppo", "d30f.aim_grad.ppo"),
        ("memory ratio gru", "d30f.memory.ratio.gru"), ("memory ratio enc", "d30f.memory.ratio.enc"), ("memory ratio attn", "d30f.memory.ratio.attn")]),
    ("The other G3/G4 bounds and parts", [
        ("aim_pull.dist", "d30g.aim_pull.dist"), ("aim_pull.rel", "d30g.aim_pull.rel"), ("side_clip.norm", "d30g.side_clip.norm"),
        ("side_clip.bound_share", "d30g.side_clip.bound_share"), ("d30f.clip.norm", "d30f.clip.norm"), ("aim_weapon_rms", "d30g.aim_weapon_rms"),
        ("move_aim aim rms", "d30.move_aim_rms.aim"), ("move_aim fire rms", "d30.move_aim_rms.fire"), ("move_aim keys rms", "d30.move_aim_rms.keys"),
        ("chooser_spread", "d30g.chooser_spread"), ("keep_share", "d30g.keep_share"), ("en_contact", "d30g.en_contact"),
        ("critic short explained", "d30g.critic.held_after.explained.[0]"), ("critic long explained", "d30g.critic.held_after.explained.[1]"),
        ("critic long2 explained", "d30g.critic.held_after.explained.[2]"), ("alarm_count", "d30g.alarm_count")]),
    ("The credit term (d30g.credit)", [(k + " " + f, "d30g.credit.{}.{}".format(k, f)) for k in ("weapon", "fire", "strafe")
                                        for f in ("ratio", "push", "usual", "gated_share", "real_moved.mean", "real_moved.p90", "real_moved.p10")]),
    ("The options' values (d30g.options, pay units)", [(k + " " + f, "d30g.options.{}.{}".format(k, f)) for k in ("weapon", "fire", "strafe")
                                                       for f in ("real", "copies", "critic_share")]),
    ("Copies (d30g.copies)", [("weapon_left_1s", "d30g.copies.weapon_left_1s"), ("left owned", "d30g.copies.weapon_left_by.owned"),
                              ("left gift", "d30g.copies.weapon_left_by.gift"), ("kept owned median", "d30g.copies.kept.owned.median"),
                              ("kept gift median", "d30g.copies.kept.gift.median"), ("idle_share", "d30g.copies.idle_share"),
                              ("given rl", "d30g.copies.given.rl"), ("given rg", "d30g.copies.given.rg"), ("given lg", "d30g.copies.given.lg"),
                              ("death_share weapon", "d30g.copies.death_share.weapon")]),
    ("His play in training (hit rates, aim, targets)", [
        ("hit lg", "hit_rate.lg"), ("hit rg", "hit_rate.rg"), ("hit rl", "hit_rate.rl"), ("hit mg", "hit_rate.mg"),
        ("on_target_visible", "on_target_visible"), ("aim_err_visible", "aim_err_visible"), ("acc_visible lg", "acc_visible.lg"),
        ("acc_visible rg", "acc_visible.rg"), ("acc_visible rl", "acc_visible.rl"), ("fire_in_view", "fire_in_view"), ("visible", "visible"),
        ("switches_per_min", "switches_per_min"), ("vs_snapshot_kill_share", "vs_snapshot_kill_share"),
        ("frags_per_match_min", "frags_per_match_min"), ("turn_sd_view", "d30.turn_sd_view"), ("fastest_view", "d30.fastest_view")]),
    ("Intent shares (intent.share) and the target's readings", [("intent " + k, "intent.share." + k) for k in
                                                               ("none", "MH", "RA", "RL", "RG", "LG", "YA", "YA2", "EN")]
     + [("trips_per_player_min", "intent.trips_per_player_min"), ("reached", "intent.reached"), ("abandoned", "intent.abandoned"),
        ("target changes a minute", "d30e.target_changes_a_minute"), ("en_item_picker", "d30.en_item_picker"), ("en_pull", "d30.en_pull"),
        ("en_lever", "d30.en_lever"), ("item picker raw_max", "head2.raw_max"), ("pull.max", "pull.max")]),
    ("Pickups a player-minute and stack", [("pick " + k, "pickups_per_player_min." + k) for k in ("hp", "ar", "mega", "ra", "wp", "wpnew", "am")]
     + [("stack " + k, "stack." + k) for k in ("over", "big_weapons", "bare", "low")]),
    ("Weapons in hand and owned (training)", [("in hand " + w, "d30e.in_hand." + w) for w in ("lg", "rl", "rg", "mg", "pg")]
     + [("owning loaded " + w, "d30e.owning_loaded." + w) for w in ("lg", "rl", "rg", "all_three")]
     + [("frag share " + w, "d30e.frag_share." + w) for w in ("lg", "rl", "rg", "mg")]
     + [("rail shots/min owning rail", "d30e.rail_shots_a_minute_owning_rail"),
        ("rocket shots/min owning rockets", "d30e.rocket_shots_a_minute_owning_rockets"),
        ("lightning far owning rail or rockets", "d30e.lightning_far_owning_rail_or_rockets"),
        ("dmg taken/s under enemy lightning", "d30e.damage_taken_a_second_enemy_lightning")]),
]


def shape(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    if np.isnan(v).sum() > 4:
        return "-", None, None
    sd = np.nanstd(v)
    if not sd > 0:
        return "flat", 0.0, 0.0
    out = []
    for lo, hi in ((0, 20), (20, 40)):
        x = np.arange(lo + 1, hi + 1, dtype=float)
        y = v[lo:hi]
        ok = ~np.isnan(y)
        if ok.sum() < 5:
            out.append(np.nan)
            continue
        out.append(np.polyfit(x[ok], y[ok], 1)[0] * 20 / sd)
    a, b = out
    big = lambda s: abs(s) > 0.5                                   # noqa: E731
    if big(a) and big(b):
        lab = "turns" if np.sign(a) != np.sign(b) else ("steady up" if a > 0 else "steady down")
    elif big(a):
        lab = "first half only ({})".format("up" if a > 0 else "down")
    elif big(b):
        lab = "second half only ({})".format("up" if b > 0 else "down")
    else:
        lab = "flat"
    return lab, a, b


def fmt(x):
    if x is None:
        return "-"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1000:
        return "{:.0f}".format(x)
    if ax >= 10:
        return "{:.1f}".format(x)
    if ax >= 0.1:
        return "{:.3f}".format(x)
    return "{:.3g}".format(x)


def main():
    with open(os.path.join(RUN, "metrics.jsonl"), encoding="utf-8") as fh:
        lines = fh.readlines()
    recs = [json.loads(x) for x in lines[-40:]]
    assert [r["update"] for r in recs] == list(range(1, 41)), [r["update"] for r in recs]
    show = [0] + list(range(1, 40, 2))                  # updates 1, 2, 4, ..., 40
    print("# 3.0g: the trainer's records, updates 1 to 40\n")
    print("From `data/runs/duel_gru_3_0g/metrics.jsonl` (its last 40 records), by `docs/runs/3.0g/measure/diag_trend.py`. Shape: see the "
          "script's head (slopes over updates 1-20 and 21-40 in the column's spread per 20 updates; a1 and a2 the two slopes). Output "
          "names: SPEC.md \"Outputs\" (game_base2.ACTION_DIMS order). The play readouts of one update are of that update's rollout, whose "
          "league opponent is one network for the whole rollout (its first row: an anchor of the league on updates 6, 10, 13, 18, 22, 23, "
          "24, 29, 31, 36, 40, else his own snapshot); readouts such as trips a minute and mega pickups jump with it, so a single update "
          "is not a trend. Copy slots' frames are left out of the weapon readouts (d30e, d30g.weapons); whether they are in the other "
          "play readouts was not checked.\n")
    for title, cols in GROUPS:
        print("## " + title + "\n")
        print("| column | shape | a1 | a2 | " + " | ".join("u{}".format(recs[i]["update"]) for i in show) + " |")
        print("|---|---|---|---|" + "---|" * len(show))
        for name, path in cols:
            v = [get(r, path) for r in recs]
            if all(x is None for x in v):
                print("| {} | not recorded | | | ".format(name) + " | ".join("-" for _ in show) + " |")
                continue
            lab, a, b = shape(v)
            print("| {} | {} | {} | {} | ".format(name, lab, "-" if a is None or a != a else "{:+.1f}".format(a),
                                                 "-" if b is None or b != b else "{:+.1f}".format(b))
                  + " | ".join(fmt(v[i]) for i in show) + " |")
        print()


if __name__ == "__main__":
    main()
