"""(Copied unchanged from the first repository at 3.0c's code, 47f2017: tools/run/view_readouts.py; the arena, checks/arena.py, is its
recorder here, as tools/duel_eval.py's play() was there.)
(3.0b, docs/runs/3.0/3.0b/CARD.md "How it is judged") The view's readouts of a check, both seats: with the lightning gun firing and
the enemy in view, the view's jitter, its movement above 8 Hz, reversals a second and the aim error; for all frames, target changes a
minute in and out of contact and key actions asked, made and refused a second. Readouts, not pass marks: nothing here flags.
Target: the simulator's intent (his held target); a change = on a frame alive in the same life, a target different from the frame
before's, which was a target (> 0): a target taken from none (after a spawn or an arrival) is not counted. In contact: the simulator's
own rule (seen_t < CONTACT_S, 2 s), the frame's. Keys: the simulator's per-seat counters (env.seat_keys, set by the check only).

The view measures are the jitter job's own definitions (data/sim_runs/scratch_jitter_30a/jit_measures.py, 12-05, by which the card's
people's figures were measured: the owner 0.91 deg/frame^2 and 2% above 8 Hz, the pros 1.37 and 7%), split into sums that add over
games, processes and maps (sums(), merge()) and the measures made from them (finish()); finish(sums(streams, key)) equals
jit_measures.measure(streams, key) on the same streams (BUILD.md: checked on recorded games). One stream = one seat's frames at 40 Hz:
  yaw, pitch    (N,) degrees (pitch + = down, as the game's)
  eye, tgt      (N, 3) his eye; the enemy's centre (NaN where the enemy is dead)
  ok            (N,) the frame is usable: alive on it and on the frame before, no place jump over 60 units (a teleport, a respawn)
  m_lg          (N,) the lightning gun in hand, firing (a cell left on this frame or the one before), the enemy in view
w[t] = (wrap(yaw[t] - yaw[t-1]), pitch[t] - pitch[t-1]) deg/frame, where ok[t].
  jitter        RMS of w[t] - w[t-1] over frames where both are on the mask (deg/frame^2)
  hi8           the share of the view movement's power above 8 Hz (Welch, 1 s Hann windows, half overlap, runs of 40 frames or more)
  rev_s         reversals a second: the sign of the yaw's frame-to-frame change flipping, per frame of three in a row on the mask / 0.025
  rms_err       RMS aim error, degrees: the angle (yaw, pitch) from his view to the line from his eye to the enemy's centre

Recorder (tools/duel_eval.py's play(), every frame of the regulation time, CHECK_VIEW unset or 1): ViewRec.add(env, died) after each
step, ViewRec.result(side) at the end -> {0: sums of his seats, 1: of the opponent's}.

(3.0c, the brief's item 8; the definitions of qlbot2 data/aim_research/meas8.py and dist_an8.py, the same LG context m_lg) three more
measures, from sums that add over games, processes and maps:
  dv_p50, dv_p90  the view's change of speed per frame on the yaw, |w[t] - w[t-1]|, both frames on the mask: its median and 90th
                  percentile (deg/frame), from a histogram of log-spaced bins (DV_EDGES: 2.3% wide; meas8's A, "|dv| p50 p90")
  explained       the share of his yaw view speed explained by the enemy's motion: the bearing's rate db (the line from his eye to the
                  enemy's centre, deg/frame) k frames before, k = -8 .. 12, |db| under 45; at the k of the largest correlation, r^2 of
                  the least-squares line v = a db + c (meas8's C, "fit v = a x db: r2"); with lag_k that k
  turn_fastest    the share of LG-context frames whose most likely turn step is a fastest one (|step| 29.99 degrees a frame or more:
                  the steps at and beyond the flick cap); turn_sd_p50 the median spread of his turn distribution (deg/frame, the
                  steps clipped at the cap, as the hand clips them) (dist_an8.py's "most likely step is an extreme one", "sd"). From
                  the network's final logits at each draw (test_suite.Policy.last_logits): ViewRec.add_turn(rows, logits, dims, TURN)
                  after each act(), before the step whose frame it belongs to."""
import numpy as np

DT = 0.025
NF = 40                                                      # (welch: 40 frames a window -> 21 frequencies, 1 Hz apart)
DV_EDGES = np.concatenate([[0.0], np.logspace(-3, 2, 501)])  # (3.0c) |dv| bins, deg/frame: [0, 1e-3), then 2.3% wide to 100, then one more
LAGS = list(range(-8, 13))                                   # (3.0c) the bearing rate's lags, frames (meas8's)
SD_EDGES = np.linspace(0.0, 30.0, 601)                       # (3.0c) the turn distribution's spread, deg/frame, 0.05 wide
TURN_FAST = 29.99


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def vel(s):
    y, p = np.asarray(s["yaw"], np.float64), np.asarray(s["pitch"], np.float64)
    w = np.full((len(y), 2), np.nan)
    w[1:, 0] = wrap(np.diff(y))
    w[1:, 1] = np.diff(p)
    w[~s["ok"]] = np.nan
    w[0] = np.nan
    return w


def err(s):
    d = s["tgt"] - s["eye"]
    by = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    bp = -np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return np.stack([wrap(by - s["yaw"]), bp - s["pitch"]], 1)


def runs(mask, minlen=40):
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(int))
    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a, b) for a, b in zip(st, en) if b - a >= minlen]


def welch(x):
    """scipy.signal.welch(x, fs=40, window="hann", nperseg=40, noverlap=20, detrend="constant", axis=0) in numpy (the checks' Python has
    no working scipy): the periodic Hann window, each segment's mean taken out, one-sided density, the segments' mean -> (f, P [21, k])"""
    x = np.asarray(x, np.float64)
    step = NF // 2
    nseg = (len(x) - NF) // step + 1
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(NF) / NF)
    scale = 1.0 / ((1.0 / DT) * (win ** 2).sum())
    P = np.zeros((NF // 2 + 1,) + x.shape[1:])
    for j in range(nseg):
        seg = x[j * step: j * step + NF]
        seg = seg - seg.mean(0)
        F = np.fft.rfft(seg * win.reshape((-1,) + (1,) * (x.ndim - 1)), axis=0)
        P += (np.abs(F) ** 2) * scale
    P /= max(nseg, 1)
    P[1:-1] *= 2.0                                           # (one-sided: the even length's last bin, Nyquist, not doubled)
    return np.fft.rfftfreq(NF, DT), P


def empty():
    return dict(W2=0.0, nW=0, DW2=0.0, nDW=0, rev=0, nrev=0, E2=0.0, nE=0, psd=[0.0] * (NF // 2 + 1), nseg=0,
                dvh=[0.0] * len(DV_EDGES), lag=[[0.0] * 6 for _ in LAGS], tfast=[0.0, 0.0], sdh=[0.0] * len(SD_EDGES))


def bearing_rate(s):
    """the yaw of the line from his eye to the enemy's centre, its rate a frame (deg/frame; NaN where not usable)"""
    d = s["tgt"] - s["eye"]
    by = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    db = np.full(len(by), np.nan)
    db[1:] = wrap(np.diff(by))
    db[~s["ok"]] = np.nan
    return db


def sums(streams, key):
    """the sums of the measures over streams, on the frames of mask `key` (jit_measures.measure's, term by term)"""
    o = empty()
    psd = np.zeros(NF // 2 + 1)
    for s in streams:
        w = vel(s)
        m = s[key] & ~np.isnan(w).any(1)
        o["W2"] += float((w[m] ** 2).sum())
        o["nW"] += int(m.sum())
        dw = np.full_like(w, np.nan)
        dw[1:] = w[1:] - w[:-1]
        md = m & np.concatenate([[False], m[:-1]])
        o["DW2"] += float((dw[md] ** 2).sum())
        o["nDW"] += int(md.sum())
        sg = np.sign(dw[:, 0])
        mr = md & np.concatenate([[False], md[:-1]])
        sg_prev = np.concatenate([[0.0], sg[:-1]])
        mr = mr & (sg != 0) & (sg_prev != 0)
        o["rev"] += int((mr & (sg != sg_prev)).sum())
        o["nrev"] += int(mr.sum())
        if "tgt" in s:
            e = err(s)
            me = m & ~np.isnan(e).any(1)
            o["E2"] += float((e[me] ** 2).sum())
            o["nE"] += int(me.sum())
        for a, b in runs(m):
            _, P = welch(w[a:b])
            k = (b - a - NF // 2) // (NF // 2)
            psd += P.sum(1) * k
            o["nseg"] += int(k)
        x_ = np.abs(dw[md, 0])                               # (3.0c) |dv| on the yaw, both frames on the mask
        hb_ = np.bincount(np.searchsorted(DV_EDGES, x_, side="right") - 1, minlength=len(DV_EDGES))[:len(DV_EDGES)]
        o["dvh"] = [float(p_ + q_) for p_, q_ in zip(o["dvh"], hb_)]
        if "tgt" in s:                                       # (3.0c) the view's yaw speed against the bearing's rate k frames before
            db = bearing_rate(s)
            v = w[:, 0]
            for j_, k in enumerate(LAGS):
                bs = np.full_like(db, np.nan)
                if k >= 0:
                    bs[k:] = db[:len(db) - k]
                else:
                    bs[:k] = db[-k:]
                mm = s[key] & ~np.isnan(v) & ~np.isnan(bs) & (np.abs(np.nan_to_num(bs, nan=99.0)) < 45)
                X, Y = bs[mm], v[mm]
                L_ = o["lag"][j_]
                o["lag"][j_] = [L_[0] + float(len(X)), L_[1] + float(X.sum()), L_[2] + float(Y.sum()), L_[3] + float((X * X).sum()),
                                L_[4] + float((Y * Y).sum()), L_[5] + float((X * Y).sum())]
        if "tfast" in s:                                     # (3.0c) his turn distribution on the mask's frames (where he drew)
            mt = s[key] & s["ok"] & ~np.isnan(s["tsd"])
            o["tfast"] = [o["tfast"][0] + float(s["tfast"][mt].sum()), o["tfast"][1] + float(mt.sum())]
            hs_ = np.bincount(np.clip(np.searchsorted(SD_EDGES, s["tsd"][mt], side="right") - 1, 0, len(SD_EDGES) - 1), minlength=len(SD_EDGES))
            o["sdh"] = [float(p_ + q_) for p_, q_ in zip(o["sdh"], hs_)]
    o["psd"] = [float(x) for x in psd]
    return o


def _hist_pct(h, edges, q):
    """the q-th share's value from a histogram of the bins starting at edges (the bin's upper edge; the last bin: its lower)"""
    h = np.asarray(h, np.float64)
    if h.sum() <= 0:
        return None
    c = np.cumsum(h) / h.sum()
    i = int(np.searchsorted(c, q))
    return float(edges[i + 1]) if i + 1 < len(edges) else float(edges[-1])


def merge(a, b):
    """the sums of two parts (games, processes, maps)"""
    if a is None:
        return b
    if b is None:
        return a
    o = {k: a[k] + b[k] for k in a if k not in ("psd", "dvh", "lag", "tfast", "sdh")}
    o["psd"] = [float(x) + float(y) for x, y in zip(a["psd"], b["psd"])]
    for k in ("dvh", "tfast", "sdh"):                        # (3.0c's sums; an older record without them: the other's)
        if k in a and k in b:
            o[k] = [float(x) + float(y) for x, y in zip(a[k], b[k])]
        elif k in a or k in b:
            o[k] = a.get(k, b.get(k))
    if "lag" in a and "lag" in b:
        o["lag"] = [[float(x) + float(y) for x, y in zip(p, q)] for p, q in zip(a["lag"], b["lag"])]
    elif "lag" in a or "lag" in b:
        o["lag"] = a.get("lag", b.get("lag"))
    return o


def finish(o):
    """the measures from the sums: frames, jitter (deg/frame^2), hi8 / hi4 (shares above 8 / 4 Hz), rev_s, rms_err (degrees)"""
    if not o or not o.get("nW"):
        return dict(n=0)
    r = dict(n=int(o["nW"]), rms_w=float(np.sqrt(o["W2"] / max(o["nW"], 1))), jitter=float(np.sqrt(o["DW2"] / max(o["nDW"], 1))),
             rev_s=float(o["rev"] / max(o["nrev"], 1) / DT), n_seg=int(o["nseg"]))
    psd = np.asarray(o["psd"], np.float64)
    if o["nseg"] > 0 and psd.sum() > 0:
        f = np.fft.rfftfreq(NF, DT)
        tot = psd[f > 0].sum()
        r.update(hi4=float(psd[f > 4.01].sum() / tot), hi8=float(psd[f > 8.01].sum() / tot))
    if o["nE"]:
        r.update(rms_err=float(np.sqrt(o["E2"] / o["nE"])), n_err=int(o["nE"]))
    if o.get("dvh") and sum(o["dvh"]) > 0:                   # (3.0c) the view's change of speed, the share explained, the turn distribution
        r.update(dv_p50=_hist_pct(o["dvh"], DV_EDGES, 0.5), dv_p90=_hist_pct(o["dvh"], DV_EDGES, 0.9), n_dv=int(sum(o["dvh"])))
    if o.get("lag"):
        best = None
        for k, (n_, sx, sy, sxx, syy, sxy) in zip(LAGS, o["lag"]):
            if n_ < 20:
                continue
            cxy, vx, vy = sxy / n_ - sx * sy / n_ ** 2, sxx / n_ - (sx / n_) ** 2, syy / n_ - (sy / n_) ** 2
            if vx <= 0 or vy <= 0:
                continue
            rr = cxy / np.sqrt(vx * vy)
            if best is None or rr > best[1]:
                best = (k, rr, int(n_))
        if best is not None:
            r.update(explained=float(best[1] ** 2), lag_k=int(best[0]), n_lag=best[2])
    if o.get("tfast") and o["tfast"][1] > 0:
        r.update(turn_fastest=float(o["tfast"][0] / o["tfast"][1]), turn_sd_p50=_hist_pct(o["sdh"], SD_EDGES, 0.5), n_turn=int(o["tfast"][1]))
    return r


class ViewRec:
    """a check job's recorder: every frame (regulation time) of every seat, then the streams and their sums by side"""

    def __init__(self, E, env):
        self.LG = int(E.LG)
        self.cs = float(getattr(E, "CONTACT_S", 2.0))
        n = env.n
        self.n = n
        self.R = {k: [] for k in ("yaw", "pitch", "pos", "duck", "hp", "rsp", "died", "w", "ammo", "vis", "active")}
        self.tg = np.zeros((n, 4))                           # target changes in contact, frames alive in contact, changes out, frames out
        self.int0 = np.asarray(env.intent[:n], np.int64).copy()
        self.alive0 = np.asarray(env.hp[:n]) > 0
        self.tpend = np.full((n, 2), np.nan)                # (3.0c) this frame's draw: most likely turn step a fastest one, the spread
        self.R["tfast"], self.R["tsd"] = [], []

    def add_turn(self, rows, logits, dims, TURN):
        """(3.0c) after act() for these seats: the turn output's distribution (the final logits, every add in) -> its most likely step
        a fastest one (|step| >= TURN_FAST), its spread (the steps clipped at the cap); kept for the frame the step plays"""
        rows = np.asarray(rows)
        o3 = int(np.sum(dims[:3]))
        if int(dims[3]) != len(TURN) or len(rows) == 0:
            return
        lg = np.asarray(logits, np.float64)[:, o3:o3 + int(dims[3])]
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        tv = np.clip(np.asarray(TURN, np.float64), -30.0, 30.0)
        mu = p @ tv
        self.tpend[rows, 0] = np.abs(np.asarray(TURN, np.float64)[p.argmax(1)]) >= TURN_FAST
        self.tpend[rows, 1] = np.sqrt(np.maximum(p @ tv ** 2 - mu ** 2, 0.0))

    def add(self, env, died, active=None):
        n = self.n
        R = self.R
        act_ = np.asarray(active[:n], bool).copy() if active is not None else np.ones(n, bool)
        R["yaw"].append(np.asarray(env.yaw[:n], np.float32).copy())
        R["pitch"].append(np.asarray(env.pitch[:n], np.float32).copy())
        R["pos"].append(np.asarray(env.state[:n, :3], np.float32).copy())
        R["duck"].append(np.asarray(env.duck[:n], bool).copy())
        R["hp"].append(np.asarray(env.hp[:n], np.float32).copy())
        rw_ = getattr(env, "rsp_wait", None)
        R["rsp"].append(np.asarray(rw_[:n], np.float32).copy() if rw_ is not None else np.zeros(n, np.float32))
        R["died"].append(np.asarray(died[:n], bool).copy())
        R["w"].append(np.asarray(env.weapon[:n], np.int16).copy())
        R["ammo"].append(np.asarray(env.ammo[:n, self.LG], np.float32).copy())
        R["vis"].append(np.asarray(env.visible[:n], bool).copy())
        R["active"].append(act_)
        R["tfast"].append(np.where(act_, self.tpend[:, 0], np.nan))
        R["tsd"].append(np.where(act_, self.tpend[:, 1], np.nan))
        self.tpend[:] = np.nan
        alive = (np.asarray(env.hp[:n]) > 0) & ~np.asarray(died[:n], bool) & act_
        it = np.asarray(env.intent[:n], np.int64)
        con = np.asarray(env.seen_t[:n], np.float64) < self.cs   # (in contact: the simulator's own CONTACT_S, seen within 2 s)
        chg = alive & self.alive0 & (it != self.int0) & (self.int0 > 0)   # (a target given up or changed in one life; one taken from
        #                                                        none, after a spawn or an arrival, is not a change)
        self.tg[:, 0] += chg & con
        self.tg[:, 1] += alive & con
        self.tg[:, 2] += chg & ~con
        self.tg[:, 3] += alive & ~con
        self.int0, self.alive0 = it.copy(), alive

    def streams(self):
        z = {k: np.stack(v) for k, v in self.R.items()}
        T, n = z["hp"].shape
        out = []
        for i in range(n):
            o = i ^ 1
            pos = z["pos"][:, i].astype(np.float64)
            jump = np.concatenate([[True], np.linalg.norm(np.diff(pos, axis=0), axis=1) > 60])
            alive = (z["hp"][:, i] > 0) & ~z["died"][:, i] & (z["rsp"][:, i] <= 0) & z["active"][:, i]
            ok = alive & np.concatenate([[False], alive[:-1]]) & ~jump
            lg = z["w"][:, i] == self.LG
            am = z["ammo"][:, i]
            shot = np.concatenate([[False], am[1:] < am[:-1]]) & lg
            firing = shot | np.concatenate([[False], shot[:-1]])
            ohp = z["hp"][:, o]
            view = z["vis"][:, i] & (ohp > 0)
            eye = pos + np.stack([np.zeros(T), np.zeros(T), np.where(z["duck"][:, i], 12.0, 26.0)], 1)
            tgt = z["pos"][:, o].astype(np.float64) + np.array([0, 0, 4.0])
            tgt[ohp <= 0] = np.nan
            out.append(dict(yaw=z["yaw"][:, i].astype(np.float64), pitch=z["pitch"][:, i].astype(np.float64), eye=eye, tgt=tgt, ok=ok,
                            m_lg=lg & firing & view, tfast=np.nan_to_num(z["tfast"][:, i]) > 0.5, tsd=z["tsd"][:, i].astype(np.float64)))
        return out

    def result(self, side, keys):
        """-> [his sums, the opponent's] (side: 0 he / 1 the opponent, by seat); keys: env.seat_keys [n, 2] (made, refused) or None"""
        S = self.streams()
        out = []
        for s_ in (0, 1):
            seats = [i for i in range(self.n) if side[i] == s_]
            v = sums([S[i] for i in seats], "m_lg")
            tg = self.tg[seats].sum(0)
            k = np.asarray(keys, np.float64)[seats].sum(0) if keys is not None else np.zeros(2)
            out.append(dict(view=v, target=[float(x) for x in tg], keys=[float(k[0]), float(k[1])]))
        return out


def merge_side(a, b):
    if a is None:
        return b
    return dict(view=merge(a["view"], b["view"]), target=[x + y for x, y in zip(a["target"], b["target"])],
                keys=[x + y for x, y in zip(a["keys"], b["keys"])])


def finish_side(d, alive_s):
    """the readouts of one side: the view's (finish), target changes a minute in / out of contact, key actions a second (alive_s: his
    seconds alive in the regulation time). Asked = made + refused: each frame a finger wanted a change counts once (a change refused
    on three frames and made on the fourth is four asks)"""
    v = finish(d["view"])
    t = d["target"]
    mk, rf = d["keys"]
    return dict(view_lg=v, target_changes_per_min=dict(contact=round(t[0] / max(t[1] * DT / 60.0, 1e-9), 2) if t[1] else None,
                                                       out_of_contact=round(t[2] / max(t[3] * DT / 60.0, 1e-9), 2) if t[3] else None),
                keys_per_s=dict(asked=round((mk + rf) / max(alive_s, 1e-9), 2), made=round(mk / max(alive_s, 1e-9), 2),
                                refused=round(rf / max(alive_s, 1e-9), 2)))


PEOPLE = "people: the owner 0.91 / 2%; the pros 1.37 / 7%"
