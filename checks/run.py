"""A check: N games between two saved players on every map, each map's games split over two processes (the second with him on the odd
seats), every process one game (checks/arena.py). The first repository's check at 3.0c's code: tools/run/watch.py games() calling
tools/duel_eval.py with --games 20 --minutes 10 --procs 2 --swap --round 600 --opp-round 600 on each of the ten maps, written for this
repository: the game's settings from the settings file, each save's per-player block from the save (teacher/train/save30.py player_block).

    python -m checks.run --he <save> --opp <save> --out <folder> [--maps a,b,...] [--games 20] [--minutes 10] [--seed 100]
                         [--settings <file>] [--player he|file] [--procs 8] [--label <text>] [--resume]

The player (W-059; the one player since the integration, d30i): every save through checks/torch_seats.py (torch_policy's network, the
trainer's draw, each side under its own saved settings).

Each side's seats play under its own save's whole [player] block (CLAUDE.md rule 10): the game's set_seat_block on each side's seats
(game/game_seats.py; every name the game takes a seat). --player he (the default): the file with his save's block laid over it, for the
names the game takes for every seat alike; --player file: the file's own values for those. The opponent's names the game takes for every
seat alike whose value differs are listed in the result as not played (its delays are played per seat: set_delays).

Writes <out>/chk_<map>.json (duel_eval's per-map result), <out>/check.json (the ten maps and the summary), <out>/check.log (the lines the
first repository's check printed for a map, and its watcher's summary lines). Every process starts with no window, below normal."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
PEOPLE = "people: the owner 0.91 / 2%; the pros 1.37 / 7%"


def lower_priority():
    """this process below normal (Windows; Linux: nice 10), no graphics card (the check's games play on the CPU: checks/torch_seats.py device())"""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL)
    else:
        os.nice(max(0, 10 - os.nice(0)))                     # (Linux: nice 10 stands for below normal; children inherit it)


def seat_settings(t, S):
    """a save's own settings a seat (the first repository's watcher's hold_args and the check's delays): its chance of a free contact,
    whether it may choose to own a weapon, its reaction and notice delays.

    (B-11, CLAUDE.md rule 10) The free contact and weapon-own: a value the save's env_vars hold wins (a first-repository save, 3.0c's end:
    its env_vars name both; an empty string there is the first repository's unset environment variable, read as it read it: 0 and off).
    A save whose env_vars do not name one (the carried trainer's saves hold only NO_SWITCH there: 3.0d's) plays what training in this
    repository plays: the trainer sets no value a seat (env.contact_seat and env.wown_seat stay None), so its seats play the game's own,
    CONTACT_FREE from the settings file (S, the file the check's games load; the game reads S.CONTACT_FREE) and the game's WEAPON_OWN
    (game/game_base1_aim.py, read from the source: game_weapon_own)"""
    ev = t._ck_record["env_vars"]
    blk, _ = t.player_block()
    contact = float(ev["CONTACT_FREE"] or 0) if "CONTACT_FREE" in ev else float(S.CONTACT_FREE)
    wown = (1.0 if str(ev["WEAPON_OWN"] or "0") not in ("0", "", "0.0") else 0.0) if "WEAPON_OWN" in ev else \
        (1.0 if game_weapon_own() else 0.0)
    return dict(contact=contact, wown=wown,
                react_ms=float(blk["eyes"]["REACT_MS"]), acquire_ms=float(blk["eyes"]["ACQUIRE_MS"]))


def game_weapon_own():
    """the game's WEAPON_OWN (a constant of the game's code, not in the settings file), read from game/*.py's source without importing
    game/ (this process has loaded no settings for the game): its one module-level assignment, a literal; an error if there is none, more
    than one, or not a literal"""
    import ast
    import glob
    found = []
    for path in sorted(glob.glob(os.path.join(HERE, "game", "*.py"))):
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "WEAPON_OWN" for x in node.targets):
                found.append((path, node))
    if len(found) != 1:
        raise RuntimeError("the game's WEAPON_OWN: {} module-level assignments in game/*.py ({}), one expected".format(
            len(found), [os.path.basename(p) for p, _ in found]))
    path, node = found[0]
    try:
        return bool(ast.literal_eval(node.value))
    except ValueError:
        raise RuntimeError("the game's WEAPON_OWN in {} is not a literal".format(path))


def aggregate(mp, res, minutes):
    """duel_eval main()'s per-map result from its jobs' results (the same keys and numbers)"""
    from checks import view_readouts as VRM
    sc = np.concatenate([np.array(r["score"]) for r in res])
    kl = np.concatenate([np.array(r["kills"]) for r in res])
    c = {k: np.sum([r["c"][k] for r in res], 0) for k in res[0]["c"]}
    first = [np.concatenate([np.array(r["first"][s_]) for r in res]) if any(r["first"][s_] for r in res) else np.array([np.nan]) for s_ in (0, 1)]
    G = len(sc)
    rng = np.random.default_rng(0)
    share = lambda k_: float(k_[:, 0].sum() / max(1.0, k_.sum()))       # noqa: E731
    boot = [share(kl[rng.integers(0, G, G)]) for _ in range(1000)]
    pm = G * minutes
    row = {}
    sy, SN = {k: np.sum([np.array(r["sty"][k]) for r in res], 0) for k in res[0]["sty"]}, res[0]["styles"]
    for s_, who in ((0, "he"), (1, "opponent")):
        al = max(1.0, c["alive"][s_])
        row[who] = dict(score=round(float(sc[:, s_].mean()), 2), kills=round(float(kl[:, s_].mean()), 2),
                        time_bare=round(float(c["bare"][s_] / al), 3), first_weapon_s=round(float(np.nanmedian(first[s_])), 1),
                        stack_150_up=round(float(c["over150"][s_] / al), 3), in_view=round(float(c["vis"][s_] / al), 3),
                        firing=round(float(c["fire"][s_] / al), 3), speed=int(c["speed"][s_] / al),
                        firing_in_view=round(float(c["fire_vis"][s_] / max(1.0, c["vis"][s_])), 3),
                        standing=round(float(c["standing"][s_] / al), 3), standing_over_3s=round(float(c["stuck"][s_] / al), 3),
                        own_deaths=round(float(c["own_deaths"][s_] / G), 2),
                        legs=round(float(c["legs"][s_] / al), 3), at_400=round(float(c["at400"][s_] / al), 4),
                        unseen_hits_per_min=round(float(c["unseen_hits"][s_] / pm), 3), unseen_dmg_per_min=round(float(c["unseen_dmg"][s_] / pm), 2),
                        exposed=round(float(c["exposed"][s_] / al), 4), watching=round(float(c["watching"][s_] / al), 4),
                        empty_in_hand=round(float(c["empty"][s_] / al), 4), firing_empty=round(float(c["empty_fire"][s_] / max(1.0, c["fire"][s_])), 4),
                        lower=round(float(c["lower"][s_] / max(1.0, c["both"][s_])), 3), higher=round(float(c["higher"][s_] / max(1.0, c["both"][s_])), 3),
                        lower_in_view=round(float(c["vis_lower"][s_] / max(1.0, c["vis"][s_])), 3), higher_in_view=round(float(c["vis_higher"][s_] / max(1.0, c["vis"][s_])), 3),
                        weapons_per_min=round(float(c["wp"][s_] / pm), 2),
                        mega_share=round(float(c["mega"][s_] / (pm * 60 / 35.0)), 3), red_share=round(float(c["red"][s_] / (pm * 60 / 25.0)), 3),
                        yellow_per_min=round(float(c["yellow"][s_] / pm), 2), lives_per_min=round(float(c["lives"][s_] / pm), 2),
                        in_hand_out_of_view={w_: round(float(c["out_" + w_][s_] / max(1.0, c["out"][s_])), 3) for w_ in ("rl", "rg", "lg")},
                        weapons_owned={w_: round(float(c["own_" + w_][s_] / al), 3) for w_ in ("rl", "rg", "lg")})
        row[who]["by_style"] = {nm: dict(lives=int(sy["lives"][s_, j]), time=round(float(sy["alive"][s_, j] / max(1.0, sy["alive"][s_].sum())), 3),
                                         frags=int(sy["frags"][s_, j]), deaths=int(sy["deaths"][s_, j]),
                                         frags_per_death=round(float(sy["frags"][s_, j] / max(1.0, sy["deaths"][s_, j])), 2),
                                         in_view=round(float(sy["vis"][s_, j] / max(1.0, sy["alive"][s_, j])), 3),
                                         in_hand_in_view={w: round(float(sy["hand"][s_, j, q] / max(1.0, sy["vis"][s_, j])), 3)
                                                          for q, w in enumerate(("rl", "rg", "lg"))})
                                for j, nm in enumerate(SN)}
        sw_ = np.sum([np.array(r["swc"][s_]) for r in res], 0)
        row[who]["hit_rate_seat"] = {w_: round(float(sw_[j_, 1] / sw_[j_, 0]), 3) for j_, w_ in enumerate(res[0]["weapons"]) if sw_[j_, 0] > 0}
        row[who]["shots_per_min_seat"] = {w_: round(float(sw_[j_, 0] / pm), 1) for j_, w_ in enumerate(res[0]["weapons"]) if sw_[j_, 0] > 0}
        row[who]["key_actions_per_s"] = round(float(c["keyact"][s_] / (al * 0.025)), 2)
        row[who]["zoomed"] = round(float(c["zoomed"][s_] / al), 5)
        row[who]["crouched"] = round(float(c["crouch"][s_] / al), 4)
        row[who]["walking"] = round(float(c["walk"][s_] / al), 4)
        fws_ = np.sum([np.array(r["fw"])[s_] for r in res if "fw" in r], 0)
        row[who]["frags_by_weapon"] = {w_: round(float(x_ / max(1.0, np.sum(fws_))), 3) for w_, x_ in zip(res[0]["weapons"], np.atleast_1d(fws_)) if x_ > 0}
        vw_ = None
        for r in res:
            if r.get("view"):
                vw_ = VRM.merge_side(vw_, r["view"][s_])
        if vw_ is not None:
            row[who].update(VRM.finish_side(vw_, al * 0.025))
            row[who]["view_raw"] = vw_
        if res[0].get("wsplit"):                             # (3.0e) the weapon readouts (game/weapon_readouts.py), the map's games
            row[who]["wsplit_raw"] = np.sum([np.array(r["wsplit"][s_]) for r in res], 0).tolist()
            if res[0].get("wsplit_f"):                       # (3.0f S6) the second set (game/weapon_readouts.py WF_*)
                row[who]["wsplit_f_raw"] = np.sum([np.array(r["wsplit_f"][s_]) for r in res], 0).tolist()
            if res[0].get("wsplit_rr"):                      # (3.0d-rr) the fight readouts (game/fight_readouts.py FR_*)
                row[who]["wsplit_rr_raw"] = np.sum([np.array(r["wsplit_rr"][s_]) for r in res], 0).tolist()
        if res[0].get("d30"):                                # (3.0d, the torch check) the card's readouts (checks/d30_readouts.py)
            from checks import d30_readouts as D30_
            row[who]["d30_raw"] = D30_.merge([r["d30"][who] for r in res])
            row[who]["d30"] = D30_.finish(row[who]["d30_raw"])
            row[who]["device"] = sorted(set(str(r.get("device")) for r in res))
    st = {k: np.sum([np.array(r["st"][k]) for r in res], 0) for k in res[0].get("st", {})}
    if "key_changes" in st:
        row["keys_all_seats"] = dict(changes=float(st["key_changes"]), blocked=float(st["key_blocked"]),
                                     blocked_share=round(float(st["key_blocked"]) / max(1.0, float(st["key_changes"]) + float(st["key_blocked"])), 4))
    row["st_raw"] = {k: np.asarray(st[k], np.float64).tolist() for k in ("rail", "big_seq", "rg_far", "weapon_own", "keep2", "cmb",
                                                                 "ez_pass", "ez_pick", "ez_big", "ez_dmg", "st_stuck", "st_jump", "nr", "nr_kind", "pick23")
                     if k in st}
    if st:
        W_ = res[0]["weapons"]
        big4 = [w for w in ("rl", "lg", "rg", "mg") if w + "_frags" in st]
        fr = max(1.0, float(sum(st[w + "_frags"] for w in W_ if w + "_frags" in st)))
        row["he"].update(
            dmg_dealt=round(float(st["dmg_h"]) / G, 0) if "dmg_h" in st else None,
            dmg_taken_from_him=round(float(st["dmg_from_script"]) / G, 0) if "dmg_from_script" in st else None,
            frags_by={w: round(float(st[w + "_frags"]) / fr, 2) for w in big4},
            hit_rate={w: round(float(st[w + "_hits"]) / max(1.0, float(st[w + "_shots"])), 3) for w in big4 if w + "_shots" in st},
            shots_per_min={w: round(float(st[w + "_shots"]) / pm, 1) for w in big4 if w + "_shots" in st})
        if "w_dist" in st:
            wd = np.array(st["w_dist"])
            row["he"]["in_hand_by_distance"] = {b: {w: round(float(wd[j, W_.index(w)] / max(1.0, wd[j].sum())), 2) for w in big4}
                                                for j, b in enumerate(("close", "mid", "far"))}
        if "close_v" in st:
            row["he"]["closing"] = [int(v_ / max(1.0, n_)) for v_, n_ in zip(np.atleast_1d(st["close_v"]), np.atleast_1d(st["close_n"]))]
            row["he"]["in_view_by_strength"] = [round(float(n_ / max(1.0, np.sum(st["close_n"]))), 2) for n_ in np.atleast_1d(st["close_n"])]
        if "know" in st:
            row["he"]["know"] = round(float(st["know"]) / max(1.0, float(st["know_frames"])), 3)
        if "drops" in st:
            row["he"]["dropped_weapons"] = dict(fell_per_game=round(float(st["drops"]) / G, 1), taken_per_game=round(float(st["pick_drop"]) / G, 1),
                                                new_to_taker=round(float(st["pick_drop_new"]) / max(1.0, float(st["pick_drop"])), 2))
    return dict(games=G, minutes=minutes, clock=res[0].get("clock"), frag_share=round(share(kl), 3),
                frag_share_95=[round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                won=int((sc[:, 0] > sc[:, 1]).sum()), drawn=int((sc[:, 0] == sc[:, 1]).sum()), lost=int((sc[:, 0] < sc[:, 1]).sum()),
                game_frames=[int(min(f_ for r in res for f_ in r["game_frames"])), int(max(f_ for r in res for f_ in r["game_frames"]))],
                overtime_games=int(sum(o_ > 0 for r in res for o_ in r["ot_by_game"])),
                overtime_by_game=[int(o_) for r in res for o_ in r["ot_by_game"]], **row)


def map_lines(mp, o, he, opp):
    """the lines the first repository's check printed for a map"""
    L = ["{} | {} against {} | {} games of {:g} min | score {:.1f} : {:.1f} | his share of the frags {:.0%} ({:.0%} to {:.0%}) | won {} drawn {} lost {}".format(
        mp, he, opp, o["games"], o["minutes"], o["he"]["score"], o["opponent"]["score"], o["frag_share"], o["frag_share_95"][0], o["frag_share_95"][1],
        o["won"], o["drawn"], o["lost"])]
    ck_ = o.get("clock") or {}
    L.append("    clocks: " + " | ".join("{} {}".format(w_, "the whole game (clock, score and memory never start over)" if ck_[w_]["whole_game"]
                                                         else "rounds of {:g} s".format(ck_[w_]["round_secs"])) for w_ in ("he", "opponent")))
    for who in ("he", "opponent"):
        w = o[who]
        L.append("    {:9s} bare {:.0%} | first weapon {} s | 150+ {:.0%} | weapons {}/min | mega {:.0%}, red {:.0%} of spawns | yellow {}/min | in view {:.0%} | firing {:.0%} ({:.0%} of the time in view) | speed {}, standing {:.0%} (over 3 s: {:.0%}) | lives {}/min, own deaths {} a game".format(
            who, w["time_bare"], w["first_weapon_s"], w["stack_150_up"], w["weapons_per_min"], w["mega_share"], w["red_share"],
            w["yellow_per_min"], w["in_view"], w["firing"], w["firing_in_view"], w["speed"], w["standing"], w["standing_over_3s"], w["lives_per_min"], w["own_deaths"]))
    for who in ("he", "opponent"):
        w = o[who]
        L.append("    {:9s} speed {} | at 400+ {:.1%} | mega {:.0%} red {:.0%} | key actions {}/s | zoomed {:.2%} | crouched {:.1%} | walking {:.1%} | hits {}".format(
            who, w["speed"], w["at_400"], w["mega_share"], w["red_share"], w.get("key_actions_per_s"), w.get("zoomed", 0.0), w.get("crouched", 0.0),
            w.get("walking", 0.0), " ".join("{} {:.0%}".format(k_, v_) for k_, v_ in (w.get("hit_rate_seat") or {}).items() if k_ in ("rl", "rg", "lg", "mg", "sg", "pg", "gl"))))
    if o.get("keys_all_seats"):
        L.append("    key actions refused by the hands' limits (both network seats): {:.1%}".format(o["keys_all_seats"]["blocked_share"]))
    for who in ("he", "opponent"):
        w = o[who]
        if "view_lg" in w:
            v_, tc_, k_ = w["view_lg"], w["target_changes_per_min"], w["keys_per_s"]
            f_ = lambda x_, s_="{:.2f}": "-" if x_ is None else s_.format(x_)    # noqa: E731
            L.append("    {:9s} LG view ({} frames): jitter {} deg/frame^2 | above 8 Hz {} | reversals {}/s | aim error {} deg | target changes "
                     "a minute in contact {} out {} | keys a second asked {} made {} refused {} ({})".format(
                         who, v_.get("n", 0), f_(v_.get("jitter")), f_(v_.get("hi8"), "{:.0%}"), f_(v_.get("rev_s"), "{:.1f}"), f_(v_.get("rms_err"), "{:.1f}"),
                         tc_["contact"], tc_["out_of_contact"], k_["asked"], k_["made"], k_["refused"], PEOPLE))
    return L


def summary(res):
    """the first repository's watcher's lines for a check (the ten maps pooled: each map alike), as numbers"""
    from checks import view_readouts as VR_
    ok = {k: v for k, v in res.items()}
    W_, L_ = sum(v["won"] for v in ok.values()), sum(v["lost"] for v in ok.values())
    out = dict(won=W_, drawn=sum(v["drawn"] for v in ok.values()), lost=L_, win_rate=round(W_ / max(1, W_ + L_), 4),
               frag_share=round(sum(v["frag_share"] for v in ok.values()) / max(1, len(ok)), 4),
               by_map={k: "{}-{} {:.0%}".format(v["won"], v["lost"], v["frag_share"]) for k, v in ok.items()},
               rail_owned={k: v["he"]["weapons_owned"]["rg"] for k, v in ok.items()},
               owned_all={w: round(sum(v["he"]["weapons_owned"][w] for v in ok.values()) / len(ok), 4) for w in ("rl", "rg", "lg")})
    seats = {}
    for w_ in ("he", "opponent"):
        d_ = {k_: round(sum(v[w_][k_] for v in ok.values()) / len(ok), 4) for k_ in ("speed", "at_400", "mega_share", "red_share", "key_actions_per_s",
                                                                                     "zoomed", "crouched", "walking", "empty_in_hand")}
        hr_ = {}
        for v in ok.values():
            for k_, x_ in (v[w_].get("hit_rate_seat") or {}).items():
                hr_.setdefault(k_, []).append(x_)
        d_["hit_rates"] = {k_: round(sum(x_) / len(x_), 3) for k_, x_ in hr_.items() if k_ in ("rl", "rg", "lg", "mg", "sg", "pg", "gl")}
        sp_ = [(v[w_].get("shots_per_min_seat") or {}).get("lg") for v in ok.values()]
        sp_ = [x for x in sp_ if x is not None]
        d_["lg_shots_per_min"] = round(sum(sp_) / len(sp_), 2) if sp_ else None
        sm_, al_ = None, 0.0
        for v in ok.values():
            raw_ = v[w_].get("view_raw")
            if raw_:
                sm_ = VR_.merge_side(sm_, raw_)
                al_ += float(raw_["target"][1] + raw_["target"][3]) * VR_.DT
        d_.update(VR_.finish_side(sm_, al_) if sm_ is not None else {})
        if all(v[w_].get("wsplit_raw") for v in ok.values()):   # (3.0e) the weapon readouts, the maps pooled
            sys.path.insert(0, os.path.join(HERE, "game"))
            import weapon_readouts as LP_
            d_["weapons"] = LP_.weapon_split_record(np.sum([np.array(v[w_]["wsplit_raw"]) for v in ok.values()], 0),
                                                            ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g"))
            d_["rail_by_map"] = LP_.rail_by_map({k_: v[w_]["wsplit_raw"] for k_, v in ok.items()})
            if all(v[w_].get("wsplit_f_raw") for v in ok.values()):   # (3.0f S6) owning the main three; in hand by distance and by the
                d_["weapons"].update(LP_.weapon_split_f_record(           # enemy's weapon as seen
                    np.sum([np.array(v[w_]["wsplit_raw"]) for v in ok.values()], 0),
                    np.sum([np.array(v[w_]["wsplit_f_raw"]) for v in ok.values()], 0), ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")))
            o_ = "opponent" if w_ == "he" else "he"
            if all(v[w_].get("wsplit_rr_raw") and v[o_].get("wsplit_rr_raw") for v in ok.values()):   # (3.0d-rr) how he loses: the fight
                import fight_readouts as FRD_                 # readouts, the maps pooled, beside the other side's (game/fight_readouts.py)
                d_["fights"] = FRD_.fight_record(np.sum([np.array(v[w_]["wsplit_rr_raw"]) for v in ok.values()], 0),
                                                 np.sum([np.array(v[o_]["wsplit_rr_raw"]) for v in ok.values()], 0),
                                                 np.sum([np.array(v[w_]["wsplit_raw"]) for v in ok.values()], 0),
                                                 ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g"))
        if all(v[w_].get("d30_raw") for v in ok.values()):    # (3.0d) the card's readouts, the maps pooled
            from checks import d30_readouts as D30_
            d_["d30"] = D30_.finish(D30_.merge([v[w_]["d30_raw"] for v in ok.values()]))
        seats[w_] = d_
    out["seats"] = seats
    return out


def summary_lines(s, label):
    he, op = s["seats"]["he"], s["seats"]["opponent"]
    f_ = lambda x_, q_="{:.2f}": "-" if x_ is None else q_.format(x_)      # noqa: E731
    L = ["check against {}: record {}-{} (drawn {}) win rate {:.1%} frag share {:.1%} | {}".format(label, s["won"], s["lost"], s["drawn"], s["win_rate"],
                                                                                                 s["frag_share"], s["by_map"]),
         "weapons owned (of his time alive), rail by map: {} | all maps rockets / rail / lightning {:.0%} / {:.0%} / {:.0%}".format(
             {k: "{:.0%}".format(v) for k, v in s["rail_owned"].items()}, s["owned_all"]["rl"], s["owned_all"]["rg"], s["owned_all"]["lg"]),
         "readouts (he | the opponent): " + " | ".join("{} {} / {}".format(k, he[k], op[k]) for k in ("speed", "at_400", "mega_share", "red_share",
                                                                                                    "key_actions_per_s", "zoomed", "crouched", "walking"))
         + " | hit rates he {} the opponent {}".format(he["hit_rates"], op["hit_rates"]),
         "red armor share (his / the opponent's) {:.1%} / {:.1%} | empty weapon in hand {:.2%} | {:.2%}; mega health share {:.1%} / {:.1%}; lightning "
         "shots a minute {} | {}".format(he["red_share"], op["red_share"], he["empty_in_hand"], op["empty_in_hand"], he["mega_share"], op["mega_share"],
                                       he["lg_shots_per_min"], op["lg_shots_per_min"])]
    if he.get("view_lg") and op.get("view_lg"):
        a, b = he["view_lg"], op["view_lg"]
        L.append("the view with the LG firing and the enemy in view (he | the opponent): jitter {} | {} deg/frame^2, above 8 Hz {} | {}, reversals {} | {} "
                 "a second, aim error {} | {} deg ({} | {} frames); change of speed p50 / p90 {} / {} | {} / {} deg/frame; share the enemy's motion "
                 "explains {} | {}; most likely turn step the fastest {} | {}; turn spread {} | {} deg/frame [{}]".format(
                     f_(a.get("jitter")), f_(b.get("jitter")), f_(a.get("hi8"), "{:.0%}"), f_(b.get("hi8"), "{:.0%}"), f_(a.get("rev_s"), "{:.1f}"),
                     f_(b.get("rev_s"), "{:.1f}"), f_(a.get("rms_err"), "{:.1f}"), f_(b.get("rms_err"), "{:.1f}"), a.get("n", 0), b.get("n", 0),
                     f_(a.get("dv_p50")), f_(a.get("dv_p90")), f_(b.get("dv_p50")), f_(b.get("dv_p90")), f_(a.get("explained")), f_(b.get("explained")),
                     f_(a.get("turn_fastest"), "{:.0%}"), f_(b.get("turn_fastest"), "{:.0%}"), f_(a.get("turn_sd_p50")), f_(b.get("turn_sd_p50")), PEOPLE))
        L.append("target changes a minute in contact / out of contact (he | the opponent): {} / {} | {} / {}; key actions a second asked / made / "
                 "refused: {} / {} / {} | {} / {} / {}".format(he["target_changes_per_min"]["contact"], he["target_changes_per_min"]["out_of_contact"],
                                                            op["target_changes_per_min"]["contact"], op["target_changes_per_min"]["out_of_contact"],
                                                            he["keys_per_s"]["asked"], he["keys_per_s"]["made"], he["keys_per_s"]["refused"],
                                                            op["keys_per_s"]["asked"], op["keys_per_s"]["made"], op["keys_per_s"]["refused"]))
    if he.get("d30") and op.get("d30"):
        from checks import d30_readouts as D30_
        L += [D30_.line("he", he["d30"]), D30_.line("opponent", op["d30"])]
    for nm_, d_ in (("he", he), ("the opponent", op)):    # (3.0e) the weapon readouts
        rg_ = d_.get("weapons")
        if rg_:
            L.append("3.0e weapons, {} ({} minutes alive): frag share {}; in hand {}; shots a minute {}; hit rate {}; rail shots a minute owning "
                     "rail {}; lightning in hand, the enemy in view past 768 while owning rail or rockets: {} ({} frames)".format(
                         nm_, rg_["minutes"], rg_["frag_share"], rg_["in_hand"], rg_["shots_a_minute"], rg_["hit_rate"],
                         rg_["rail_shots_a_minute_owning_rail"], rg_["lightning_far_owning_rail_or_rockets"], rg_["far_frames"]))
            L.append("3.0e trigger, {} (card 18): fires with the crosshair off the point (the shot's own view), by weapon {} of {} trigger "
                     "frames in view; shots within a frame of the crosshair crossing onto the point {} of {}; target: lightning gun {} and "
                     "railgun {} of {} readings; target changes a minute {}".format(
                         nm_, rg_.get("trigger_off_the_point"), rg_.get("trigger_frames_in_view"), rg_.get("shots_on_crossing"),
                         rg_.get("shots_counted"), rg_.get("target_lightning_of_readings"), rg_.get("target_rail_of_readings"),
                         rg_.get("target_readings"), rg_.get("target_changes_a_minute")))
    return L


def _read_seat_aim():
    """read DuelEnv.SEAT_AIM from game/duel_env_ffa.py via AST without importing game/"""
    import ast
    path = os.path.join(HERE, "game", "duel_env_ffa.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DuelEnv":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SEAT_AIM" for t in stmt.targets):
                    return ast.literal_eval(stmt.value)
    raise RuntimeError("DuelEnv.SEAT_AIM not found in {}".format(path))


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _dump_json(path, obj, **kw):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, **kw)


def build_jobs(a, work):
    """the jobs (batched matches per process sharing (map, swap)) and what the check plays"""
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, "game"))
    import settings
    from checks.torch_seats import Record                    # (the checks' one player, checks/torch_seats.py; the saves' records only here)
    he_t, op_t = Record(a.he), Record(a.opp)
    S = settings.read(a.settings)
    he_blk, _ = he_t.player_block()
    op_blk, _ = op_t.player_block()
    player = he_blk if a.player == "he" else None
    ss = dict(he=seat_settings(he_t, S), opp=seat_settings(op_t, S))
    base = {k: v for part in (player or {}).values() for k, v in part.items()} if player else \
        {k: v for part in S.parts if part.startswith("player.") for k in S.parts[part] for v in [getattr(S, k)]}
    seat_names = _read_seat_aim()
    blocks = dict(he={k: v for part in he_blk.values() for k, v in part.items()}, opp={k: v for part in op_blk.values() for k, v in part.items()})
    not_played = {side: {k: [base.get(k), v] for k, v in blocks[side].items() if base.get(k) != v and k not in seat_names
                         and k not in ("REACT_MS", "ACQUIRE_MS")} for side in ("he", "opp")}
    bs = max(1, int(getattr(a, "batch", 10)))
    jobs = []
    for mp in a.maps.split(","):
        per = [a.games // 2 + (1 if k < a.games % 2 else 0) for k in range(2)]
        for k, g in enumerate(per):
            if g <= 0:
                continue
            batches = [min(bs, g - off) for off in range(0, g, bs)]
            for bi, bg in enumerate(batches):
                tag = "{}_{}".format(mp, k) if len(batches) == 1 else "{}_{}_{}".format(mp, k, bi)
                jobs.append(dict(settings=os.path.abspath(a.settings), player=player, map=mp, games=bg, minutes=a.minutes,
                                 seed=a.seed + 17 * k + 1000 * bi, swap=(k % 2 == 1), he=os.path.abspath(a.he), opp=os.path.abspath(a.opp),
                                 seat_settings=ss, blocks=blocks, rounds=[float(he_t.round_secs), float(op_t.round_secs)], pin=True,
                                 _out=os.path.join(work, "job_{}.json".format(tag))))
    told = dict(settings=os.path.abspath(a.settings), player="his save's block" if player else "the file's", seat_settings=ss,
                seat_blocks="each side's own, whole (set_seat_block)", block_not_played=not_played,
                player_code="torch (checks/torch_seats.py, teacher/train/draw30.py)",
                network_settings=dict(he=dict(he_t.player_settings, part=he_t.has_part), opp=dict(op_t.player_settings, part=op_t.has_part)))
    return jobs, told


def run_jobs(jobs, procs, log):
    pend, live, done = list(jobs), [], []
    while pend or live:
        while pend and len(live) < procs:
            j = pend.pop(0)
            jf = j["_out"][:-5] + "_in.json"
            _dump_json(jf, {k: v for k, v in j.items() if k != "_out"})
            env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                        CUDA_VISIBLE_DEVICES="-1")           # (one thread a game, no card: checks/torch_seats.py device())
            with open(j["_out"] + ".log", "w") as log_fh:
                p = subprocess.Popen([sys.executable, "-m", "checks.arena", jf, j["_out"]], cwd=HERE, creationflags=NO_WINDOW | BELOW_NORMAL,
                                     stdout=log_fh, stderr=subprocess.STDOUT, env=env_)
            live.append((j, p))
        time.sleep(0.25)
        for j, p in list(live):
            if p.poll() is not None:
                live.remove((j, p))
                if p.returncode != 0:
                    log("job {} {} failed (exit {}): see {}.log".format(j["map"], j["seed"], p.returncode, j["_out"]))
                done.append(j)
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--he", required=True)
    ap.add_argument("--opp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--batch", type=int, default=10, help="matches per DuelEnv process sharing (map, swap) (1 = single-match mode)")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--settings", default=os.path.join(HERE, "settings", "game.toml"))
    ap.add_argument("--player", choices=("he", "file"), default="he")
    ap.add_argument("--procs", type=int, default=8)    # (d30i: 8 game processes on the CPU, one core and about 1.05 GB each: 10 left 4.5 GB of commit free beside the full-size trainer)
    ap.add_argument("--label", default="")
    ap.add_argument("--resume", action="store_true", help="play only the jobs of --out that have no result yet (a job that failed)")
    a = ap.parse_args(argv)
    lower_priority()
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "jobs")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(a.out, "check.log"), "a", encoding="utf-8") as logf:
        def log(*x):
            line = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(v) for v in x)
            logf.write(line + "\n")
            logf.flush()
        jobs, told = build_jobs(a, work)
        log("check: {} against {}, {} games of {:g} min on {} maps, seed {}; {}".format(a.he, a.opp, a.games, a.minutes, len(a.maps.split(",")), a.seed,
                                                                                       json.dumps(told)))
        todo = [j for j in jobs if not (a.resume and os.path.exists(j["_out"]))]
        if len(todo) < len(jobs):
            log("resumed: {} of {} jobs already have their result and are not played again".format(len(jobs) - len(todo), len(jobs)))
        run_jobs(todo, a.procs, log)
        maps = {}
        for mp in a.maps.split(","):
            res = [_load_json(j["_out"]) for j in jobs if j["map"] == mp and os.path.exists(j["_out"])]
            if len(res) != sum(1 for j in jobs if j["map"] == mp):
                log("map {}: a job gave no result; the map is left out".format(mp))
                continue
            o = aggregate(mp, res, a.minutes)
            o["delays_ms"] = res[0].get("delays")
            maps[mp] = o
            _dump_json(os.path.join(a.out, "chk_{}.json".format(mp)), o, indent=1)
            for ln in map_lines(mp, o, os.path.basename(a.he), os.path.basename(a.opp)):
                log(ln)
        s = summary(maps) if maps else None
        if s:
            for ln in summary_lines(s, a.label or os.path.basename(a.opp)):
                log(ln)
        _dump_json(os.path.join(a.out, "check.json"), dict(he=a.he, opp=a.opp, played=told, maps=maps, summary=s), indent=1)
        return s


if __name__ == "__main__":
    main()
