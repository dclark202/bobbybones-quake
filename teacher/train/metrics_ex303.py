"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md "Readouts") The update's readouts of ex_3.0_3's own parts, rec["ex303"], and nothing else: what
the kept records already hold is read there (d30rr.his: the rockets in hand, hit rate, direct hits, damage by distance, the rockets fired out
of sight; d30f.aim_err_before_ready.rl: the crosshair's error the frame before his rocket is ready; d30f.weapons.target_rail_of_readings;
d30g.weapons.rail_shots_a_minute_owning_rail; d30g.mem.aim, d30g.mem.click: the lessons' push on his memory). Nothing here is paid or
taught. "His" is his learner seats'. A rocket counts once it burst or was taken out of the air within the rollout; one still flying at the
rollout's end is in no mean.

  ex303.new_cols.*         the size (root of the summed squares) of the weights every reader of the weapon row puts on the 18 rocket columns and
                           their known flags, and (after) the two triggers' on the rocket's four facts after the turn (0 at the start); spot: of these, the
                           weights on the splash spot's columns (S1 to S5) and its fact after the turn
  ex303.cols.*             the columns on his rows (game/weapon_rows.py stats["ex303_cols"]): known seat-rows, and the share of them at the clip
  ex303.shots.*            his rockets: n, a_minute; damage (a rocket), hit_rate (dealt something), worth (his pay's units), own_splash_a_minute,
                           self_kills, self_kills_ten_minutes (a game's length)
  ex303.ready_to_shot.*    of those fired with a clear line: the seconds from the rocket being ready to the shot: median, p25, p75, spread (p75 less
                           p25), at_once (the share within 0.05 s)
  ex303.reload_used.*      frames_in_view, frames_near: the rocket launcher in hand, a clear line (near: the enemy within 500 units); in_view, near:
                           the rockets fired on them over what the reload allows in that time (one every 32 frames)
  ex303.crosshair_splash   the median of R1 (units, the rocket's splash distance at the crosshair as he read it) on frames he fired, where known
  ex303.ground.*           rockets at an enemy on the ground within 500 units with a clear line: n, feet_pitch (his view's pitch above the
                           enemy's feet, degrees: median; 0 at the feet), direct_share (of the hits, the direct ones)
  ex303.air.*              rockets at an airborne enemy with a clear line: n, hit_rate, direct_a_minute, own_lift_share (his own rocket had lifted
                           him, R13), r9_above_0 (the share fired with the air shot's margin above 0, of those where it is known)
  ex303.spot.*             the splash spot at his shots, by {view, hidden} (a clear line to the enemy within 500 units; none, believed under 2.5 s ago,
                           within 500): n, off (degrees from the spot he read to the line the rocket left on: median), worth (what that spot was worth),
                           shot (what his own line was worth by the same average), shot_over_worth, took (the share of shots within 10 degrees of it)
  ex303.surface.*          his rockets that hurt the enemy without meeting him, a minute, by what they burst on: floor (the one he stands by), ledge (a floor
                           at another height), wall, ceiling; off_share (the last three's share of his rockets that hurt)
  ex303.hidden.*           the two lessons at a hidden enemy (no clear line, believed under 2.5 s ago, within 500 units): aim_rows, aim_per_minibatch; wait.* as
                           ex303.wait's, with fire_better (firing now worth more: the share of rows) and wasted.{rows,worth_now,worth_wait} (the rows
                           where a rocket now would deal him nothing); honest.* as ex303.honest; shots, damage (a rocket), hit_rate, own (a rocket: his own
                           splash), worth of his real rockets there; aim_level, click_level (the two signals' multiplier, push over the usual pay's and capped
                           share), mem (their push on his memory over the usual pay's before its cap)
  ex303.aim.*              the aim lesson: rows (an update), per_minibatch; credited (the mean damage it credits the cell he played on ready frames
                           with no rocket fired), real (the mean damage of his real rockets), both weighted to the real rockets' ranges
                           (RANGES), credited_over_real; by_range.<band>.{rows,credited,shots,real}
  ex303.wait.*             the wait lesson: rows (taught an update), candidates, not_fired, fired (frames his rocket could fire near the enemy), cut
                           (their window open at the rollout's end), worth_now, worth_wait, wait_better (the share of rows), none_came (no rocket
                           followed), frames_waited, p_fire (his chance to fire on those frames), p_fire_over_99 (the share over 0.99);
                           time_lost.{shots,worth,again,a_reload} (the rocket time lost: cf_loss30f.rocket_time)
  ex303.honest.*           the judged rocket on the frames he did fire against what that very rocket dealt: n, judged, real (worths), judged_dealt,
                           real_dealt (points)
  ex303.chooser.*          frames (two main weapons or more to pick), gap (the largest less the smallest of the chooser's adds over them), gap_summed
                           (the same of the adds and the older key's scores summed), at_bound (the share of frames the gap is over 0.9 of the most
                           the bound allows, 3)
  ex303.pay.*              what his damage paid a minute: rail, rocket (the points dealt x his weight / 100), rocket_net (less his own rockets' splash)
  ex303.secs.*             the workers' seconds an update on the rocket lessons, the mean a worker: aim, wait"""
import numpy as np
import torch

from teacher.train.metrics_ex302 import READERS

AFTER_READERS = ("move_aim.wrow.fire_in", "move_aim.wrow.fire_w", "move_aim.v3.click.fire_in", "move_aim.v3.click.fire_w")
RANGES = (125.0, 250.0, 375.0)                               # (units: the four bands inside the lessons' 500)
RANGE_NAMES = ("under_125", "125_250", "250_375", "375_500")
NEAR = 500.0
RELOAD = 32                                                  # (frames; game/cf_rocket.py WAIT_FRAMES)
SPLASH_UNITS = 120.0                                         # (R1's unit: the rocket's splash radius)
AT_ONCE_S = 0.05
SPOT_COLS = ("rocket: aim error to the splash spot left-right", "rocket: aim error to the splash spot up-down", "rocket: what the splash spot is worth",
             "rocket: flight time to the splash spot", "rocket: what the spot under the crosshair is worth")   # (the card's S1 to S5)
SPOT_AFTER = "rocket after the turn: what the spot is worth"
SPOT_DEG = 10.0
GAME_MIN = 10.0


def _r(x, d=4):
    return None if x is None or not np.isfinite(float(x)) else round(float(x), d)


def _mean(x, k, d=4):
    return _r(x[k].mean(), d) if k.any() else None


def rocket_kinds():
    import cf_aim
    return cf_aim.ROCKET_KINDS


def new_col_sizes(pol):
    """ex303.new_cols, or None for a network without the rocket columns"""
    import weapon_rows as WR
    from teacher import side30f as SF
    side = getattr(pol, "side", None)
    if side is None:
        return None
    names = list(side.cfg["tables"]["row"])
    ix = [names.index(nm) for nm in WR.EX303_COLS if nm in names]
    if not ix:
        return None
    ix = ix + [len(names) + j for j in ix]
    sd = dict(pol.named_parameters())
    out, tot = {}, 0.0
    with torch.no_grad():
        for nm, key in READERS:
            w = sd.get(key)
            if w is None:
                continue
            off = SF.n_parts(side.cfg) * int(side.cfg["widths"]["read"]) if ".read_" in key else 0
            v = float((w[:, [off + c for c in ix]].float() ** 2).sum())
            out[nm] = round(v ** 0.5, 8)
            tot += v
        n = len(WR.AFTER_ROCKET)
        af = sum(float((sd[k][..., -n:].float() ** 2).sum()) for k in AFTER_READERS)
        at = [names.index(nm) for nm in SPOT_COLS if nm in names]
        at, last = at + [len(names) + j for j in at], WR.AFTER_COLUMNS.index(SPOT_AFTER) - len(WR.AFTER_COLUMNS)
        sp = sum(float((sd[key][:, [(SF.n_parts(side.cfg) * int(side.cfg["widths"]["read"]) if ".read_" in key else 0) + c for c in at]].float() ** 2).sum())
                 for _, key in READERS if key in sd) + sum(float((sd[k][..., last].float() ** 2).sum()) for k in AFTER_READERS)
    out["after"], out["all"], out["spot"] = round(af ** 0.5, 8), round((tot + af) ** 0.5, 8), round(sp ** 0.5, 8)
    return out


def rockets(S, mins, worth):
    """the readouts of his real rockets: S dict of numpy columns (game/cf_rocket.py RocketWaits.take, its NOTE), mins the minutes he played,
    worth [n] -> dict(shots, ready_to_shot, crosshair_splash, ground, air)"""
    done, view = S["burst"], S["view"] > 0.5
    hit = S["dealt"] > 0
    a_min = lambda x: _r(x / mins) if mins > 0 else None     # noqa: E731
    out = dict(shots=dict(n=len(done), a_minute=a_min(len(done)), damage=_mean(S["dealt"], done, 2), hit_rate=_mean(hit, done),
                          worth=_mean(worth, done), own_splash_a_minute=a_min(float(S["own"][done].sum())), self_kills=int(S["kill"][done].sum()),
                          self_kills_ten_minutes=a_min(GAME_MIN * float(S["kill"][done].sum()))))
    w = S["ready_s"][view]
    q = np.percentile(w, (25, 50, 75)) if len(w) else None
    out["ready_to_shot"] = (dict(n=len(w), median=_r(q[1]), p25=_r(q[0]), p75=_r(q[2]), spread=_r(q[2] - q[0]), at_once=_r((w < AT_ONCE_S).mean()))
                            if len(w) else None)
    k = np.isfinite(S["r1"])
    out["crosshair_splash"] = _r(np.median(S["r1"][k]) * SPLASH_UNITS, 1) if k.any() else None
    g = done & view & (S["ground"] > 0.5) & (S["dist"] <= NEAR)
    out["ground"] = dict(n=int(g.sum()), feet_pitch=_r(np.median(S["feet_up"][g]), 2) if g.any() else None, direct_share=_mean(S["direct"], g & hit))
    air = done & view & (S["air"] > 0.5)
    k9, k13 = air & np.isfinite(S["r9"]), air & np.isfinite(S["r13"])
    out["air"] = dict(n=int(air.sum()), hit_rate=_mean(hit, air), direct_a_minute=a_min(float((S["direct"] & air).sum())),
                      own_lift_share=_mean(S["r13"] > 0, k13), r9_above_0=_mean(S["r9"] > 0, k9))
    return out


def spot_shots(S, mins):
    """ex303.spot, ex303.surface: his real rockets S against the splash spot he read, and what those that hurt without meeting him burst on"""
    from splash_spot import SURFACES
    near = S["dist"] <= NEAR
    out = {}
    for nm, of in (("view", near & (S["view"] > 0.5)), ("hidden", hidden_shots(S))):
        k = of & np.isfinite(S["spot_off"])
        w, g = _mean(S["spot_worth"], k), _mean(S["shot_worth"], k)
        out[nm] = dict(n=int(k.sum()), off=_r(np.median(S["spot_off"][k]), 2) if k.any() else None, worth=w, shot=g,
                       shot_over_worth=_r(g / w) if w else None, took=_mean(S["spot_off"] <= SPOT_DEG, k))
    hurt = S["burst"] & (S["dealt"] > 0)
    sf = np.where(hurt, S["surface"], 0)
    a_min = lambda x: _r(x / mins) if mins > 0 else None     # noqa: E731
    by = {nm: a_min(float((sf == j).sum())) for j, nm in zip(range(1, len(SURFACES)), ("floor", "ledge", "wall", "ceiling"))}
    return out, dict(by, off_share=_mean(sf >= 2, hurt))


def hidden_shots(S):
    """[n] bool: the rockets of S he fired at an enemy within 500 units he had no clear line to and believed under 2.5 s ago"""
    import cf_rocket as CR
    return (S["dist"] <= NEAR) & (S["view"] < 0.5) & (S["belief_s"] < CR.BELIEF_S)


def hidden_lessons(ctx, u, R, S, worth, kind, rd):
    """ex303.hidden: the two lessons at a hidden enemy, and his real rockets there (worth [n]: theirs)"""
    pu, lev = getattr(u, "F30_PUSH", None), getattr(ctx, "F30_LEVEL", None)
    if R is not None:
        rk = R["kind"].long() == kind
        n = int((u.b_w.cpu()[R["t"].long()[rk], R["seat"].long()[rk]] > 0).sum())
    else:
        n = 0
    nmb = max(1, int(pu.d["aim_hidden"]["n"]) if pu is not None else 1)
    out = dict(aim_rows=n, aim_per_minibatch=round(n / nmb, 1))
    if rd is not None:
        w, h = wait_lesson(rd)
        ws = rd.get("wasted")
        w.update(fire_better=_r(rd.get("fire_better")), wasted=dict(rows=ws["rows"], worth_now=_r(ws["v_fire"]), worth_wait=_r(ws["v_wait"])) if ws else None)
        out.update(wait=w, honest=h)
    if S is not None:
        k = hidden_shots(S) & S["burst"]
        out.update(shots=int(k.sum()), damage=_mean(S["dealt"], k, 2), hit_rate=_mean(S["dealt"] > 0, k), own=_mean(S["own"], k, 2), worth=_mean(worth, k))
    if pu is not None and lev is not None:
        for nm, sig in (("aim_level", "aim_hidden"), ("click_level", "click_hidden")):
            e, m = pu.d[sig], max(pu.d[sig]["n"], 1)
            out[nm] = dict(scale=lev.st[sig]["s"], ratio=_r(e["levelled"] / e["usual"]) if e["usual"] > 0 else None, capped_share=_r(e["capped"] / m))
        out["mem"] = {nm: (_r(float(v[0]) / float(v[2])) if float(v[2]) > 0 else None) for nm, v in getattr(u, "G30_MEM_HID", {}).items()}
    return out


def aim_lesson(u, R, S, kind):
    """ex303.aim: R the aim label's rows, S his real rockets (numpy, his learner seats'; None: none), kind the rocket rows' kind"""
    rk = R["kind"].long() == kind
    t, s = R["t"].long()[rk], R["seat"].long()[rk]
    mine = u.b_w.cpu()[t, s] > 0
    pu = getattr(u, "F30_PUSH", None)
    nmb = max(1, int(pu.d["aim"]["n"]) if pu is not None else 1)
    out = dict(rows=int(mine.sum()), per_minibatch=round(float(mine.sum()) / nmb, 1))
    A = u.b_act.cpu()
    cell = A[t, s, 3].long() * R["err_pitch"].shape[1] + A[t, s, 4].long()
    flown = torch.isin(R["kind"].long(), torch.as_tensor(rocket_kinds()))   # (R["dealt"] holds the rows of both of the rockets' kinds)
    got = R["dealt"][rk[flown]].gather(1, cell[:, None]).squeeze(1).numpy().astype(np.float64)
    ready = (R["lag"].long()[rk] == 2) & u.F30R["ready"].cpu().bool()[t, s] & mine
    if S is not None:                                        # (no rocket of his left from this frame to the one its aim reaches)
        left = torch.zeros(A.shape[0] + 3, A.shape[1], dtype=torch.bool)
        for k in range(3):
            left[torch.as_tensor(S["t"], dtype=torch.long) + 2 - k, torch.as_tensor(S["seat"], dtype=torch.long)] = True
        ready &= ~left[t + 2, s]                             # (left[f + 2]: a rocket left on f, f + 1 or f + 2)
    ready = ready.numpy()
    band = np.digitize(R["apart"][rk[flown]].numpy(), RANGES)
    by, cr, re, n_re = {}, 0.0, 0.0, 0
    near = S["burst"] & (S["view"] > 0.5) & (S["dist"] <= NEAR) if S is not None else None
    for j, nm in enumerate(RANGE_NAMES):
        k = ready & (band == j)
        m = near & (np.digitize(S["dist"], RANGES) == j) if S is not None else np.zeros(0, bool)
        by[nm] = dict(rows=int(k.sum()), credited=_mean(got, k, 2), shots=int(m.sum()), real=_mean(S["dealt"], m, 2) if S is not None else None)
        if k.any() and m.any():
            cr, re, n_re = cr + float(got[k].mean()) * m.sum(), re + float(S["dealt"][m].sum()), n_re + int(m.sum())
    out.update(credited=_r(cr / n_re, 2) if n_re else None, real=_r(re / n_re, 2) if n_re else None,
               credited_over_real=_r(cr / re) if re > 0 else None, by_range=by)
    return out


def wait_lesson(rd):
    """(ex303.wait, ex303.honest) from the learner's own counts (cf_loss30f.rocket_wait_rows)"""
    tl = rd["time"]
    g = rd.get
    out = dict(rows=g("rows"), candidates=g("cand"), not_fired=g("not_fired"), fired=g("fired"), cut=g("cut"), locked=g("locked"),
               worth_now=_r(g("v_fire")), worth_wait=_r(g("v_wait")), wait_better=_r(g("wait_better")), none_came=_r(g("none_came")),
               frames_waited=_r(g("frames_waited"), 2), p_fire=_r(g("p_fire"), 5), p_fire_over_99=_r(g("p_fire_over_99")),
               time_lost=dict(shots=tl["shots"], worth=_r(tl["worth"]), again=_r(tl["again"]), a_reload=_r(tl["a_reload"])))
    h = g("honest")
    return out, (dict(n=h["n"], judged=_r(h["judged"]), real=_r(h["real"]), judged_dealt=_r(h["judged_dealt"], 2), real_dealt=_r(h["real_dealt"], 2))
                 if h else None)


def record(ctx, u, rec):
    """rec["ex303"] for an update of a network that reads the rocket columns (nothing for another)"""
    sizes = new_col_sizes(ctx.pol)
    if sizes is None:
        return
    import cf_aim as CA
    import fight_readouts as FR
    import weapon_rows as WR
    from weapon_tables import WEAPON_ORDER, weapon_weights
    from teacher.train import cf_loss30f as CF
    out = dict(new_cols=sizes)
    st = u.agg.get("ex303_cols")
    if st is not None:
        V = np.asarray(st, np.float64).reshape(3, len(WR.EX303_COLS))
        short = [nm.split(": ", 1)[1].replace(" ", "_").replace(",", "").replace("'", "") for nm in WR.EX303_COLS]
        out["cols"] = dict(known={nm: int(V[0, j]) for j, nm in enumerate(short)},
                           clipped_share={nm: (round(float(V[1, j] / V[0, j]), 4) if V[0, j] > 0 else None) for j, nm in enumerate(short)})
    his = (rec.get("d30rr") or {}).get("his") or {}
    mins = float(his.get("minutes") or 0.0)
    L = u.F30L or {}
    S = L.get("rocket_shots")
    worth = None
    if S is not None:
        m = u.b_w.cpu()[S["t"].long(), S["seat"].long()] > 0
        worth = CF.rocket_worth(S, "", S["dw"].double(), S["tw"].double())[m].numpy()
        S = {k: v[m].numpy() for k, v in S.items()}
        S = {k: (v.astype(bool) if k in ("burst", "kill", "direct", "again", "again_done") else v.astype(np.int64 if k in ("t", "seat") else np.float64))
             for k, v in S.items()}
        out.update(rockets(S, mins, worth))
        out["spot"], out["surface"] = spot_shots(S, mins)
    R = L.get("cfa_rows")
    if R is not None and "apart" in R and bool((R["kind"].long() == CA.KIND_ROCKET).any()):
        out["aim"] = aim_lesson(u, R, S, CA.KIND_ROCKET)
    rd = (getattr(u, "CLICK_RD", None) or {}).get("rl")
    if rd is not None:
        out["wait"], out["honest"] = wait_lesson(rd)
    if ctx.a.lesson_hidden_rockets:
        out["hidden"] = hidden_lessons(ctx, u, R, S, worth, CA.KIND_ROCKET_HID, None if rd is None else rd["hidden"])
    st = u.agg.get("ex303_rl")
    if st is not None:
        v = np.asarray(st, np.float64)
        out["reload_used"] = dict(frames_in_view=int(v[0]), frames_near=int(v[1]), in_view=_r(v[2] * RELOAD / v[0]) if v[0] > 0 else None,
                                  near=_r(v[3] * RELOAD / v[1]) if v[1] > 0 else None)
        out["secs"] = dict(aim=_r(v[4] / ctx.a.workers, 2), wait=_r(v[5] / ctx.a.workers, 2))
    gp = getattr(u, "EX303_GAP", None)
    if gp is not None and float(gp[0]) > 0:
        n = float(gp[0])
        out["chooser"] = dict(frames=int(n), gap=_r(float(gp[1]) / n), gap_summed=_r(float(gp[2]) / n), at_bound=_r(float(gp[3]) / n))
    F = u.agg.get("wsplit_rr")
    if F is not None and mins > 0:
        f, nw = np.asarray(F, np.float64)[0], len(WEAPON_ORDER)
        dealt = sum(f[FR.FR_DEALT + b * nw:FR.FR_DEALT + (b + 1) * nw] for b in range(3)) / mins
        w = weapon_weights(ctx.a.dmg_w)
        pay = dealt * w / 100.0
        own = float((S["own"] * S["tw"]).sum()) / 100.0 / mins if S is not None else 0.0
        out["pay"] = dict(rail=_r(pay[WEAPON_ORDER.index("rg")]), rocket=_r(pay[WEAPON_ORDER.index("rl")]),
                          rocket_net=_r(pay[WEAPON_ORDER.index("rl")] - own))
    rec["ex303"] = out
