"""3.0d's readouts at every check (docs/runs/3.0d/CARD.md "Read at every check, both seats"), read by the torch check's driver
(checks/torch_seats.py TorchSeats.watch) on every frame of a game, both sides, from the game's truth and each side's own numbers.

    w = Watch(E, env, side)            side [n]: 0 his seats, 1 the opponent's
    w.frame(env, drv, out, kf)         before the step (the draw's output, the keep rows)
    w.after(env, events)               after the step
    w.result()                         {"he": sums, "opponent": sums}: plain sums, added over games and maps by merge(); finish() -> readouts

The readouts (each side's own seats, alive):
  target_enemy           share of time his target is "the enemy" (the game's keep rows, column 2): in all, in contact (the enemy seen
                         within 2 s: the game's seen_t, as the trainer's d30 readout), when ahead on stack (his health + armor above the
                         enemy's, both alive)
  frags_after_enemy_contact   frags within 10 s of the start of a contact that began with "the enemy" as his target; the contacts that began
                         so; all his frags
  fights_begun           contacts begun ahead / behind / even on stack (health + armor at the contact's first frame)
  sideways_with_enemy    in contact, both moving sideways across the line between them at 50 units a second or more: the share of contact
                         frames he moves the same way as the enemy
  slide_whole_vs_enemy   in contact: the size of the whole left-right slide of the enemy across his view against the enemy's own part
                         (game/inputs_slide.py slide_parts on the truth: his place and speed, the enemy's), sum |whole| / sum |enemy's|
  lg_hit_by_stance       lightning hits / shots, the shot's frame in the air, crouched on the ground, standing
  view_dv_by_stance      the view's change of speed (|yaw speed now - yaw speed a frame before|, degrees a frame) with the enemy in view, by
                         the same stances
  turn_sd_before_rocket  the spread of his turn odds (degrees a frame, the steps clipped at 30, as the trainer's readout) on the 4 frames up to
                         a rocket shot's frame
  part_add_rms_contact   (a save with the movement-and-aim part) the root mean square of each of its three adds (keys, aim, fire) in contact
  legs_add_contact       the movement network's add to his scores in contact: the mean of its size (the length of the added vector over the
                         145 scores), as torch_policy's gate and motor layer make it
  hold_target_frames     frames alive his target is one of the pros' eight holding places (0 for a save with HOLD_TARGETS false)
  part_frames_nonzero    (a save with the part) frames alive, and those where each of its three adds is not zero
  lean_link              the turn's lean against itself a frame later within a life (the dice's memory: exp(-25 ms / memory))"""
import numpy as np

KEYS = ("alive", "en", "contact", "en_contact", "ahead", "en_ahead", "contacts", "contacts_en", "frags", "frags_en10", "fights_ahead",
        "fights_behind", "fights_even", "side_frames", "side_same", "slide_whole", "slide_enemy", "lg_shots_air", "lg_hits_air",
        "lg_shots_crouch", "lg_hits_crouch", "lg_shots_stand", "lg_hits_stand", "dv_n_air", "dv_air", "dv_n_crouch", "dv_crouch", "dv_n_stand",
        "dv_stand", "rl_shots", "rl_sd4", "part_n", "part_keys2", "part_aim2", "part_fire2", "legs_n", "legs_size", "hold",
        "part_frames", "part_nz_keys", "part_nz_aim", "part_nz_fire", "lean_n", "lean_x", "lean_y", "lean_xy", "lean_xx", "lean_yy")
HOLD0 = 9                                                    # the pros' holding places: targets 9 to 16 (the game's HOLD_INTENT)
EN = 8                                                       # "the enemy" among his targets (the game's EN_INTENT; fightnet's)
CONTACT_S, AFTER_S, SIDE_MIN = 2.0, 10.0, 50.0


class Watch:
    def __init__(self, E, env, side):
        import game_base3 as B
        n = env.n
        self.E, self.side = E, np.asarray(side)
        self.S = {s: {k: 0.0 for k in KEYS} for s in (0, 1)}
        self.TCL = np.clip(np.asarray(B.TURN, np.float64), -30.0, 30.0)
        self.t = 0
        self.prev_contact = np.zeros(n, bool)
        self.c_start = np.full(n, -10 ** 9)
        self.c_en = np.zeros(n, bool)
        self.ring = np.zeros((n, 4))
        self.yr = None
        self.yaw0 = None
        self.stance = np.zeros(n, np.int64)
        self.wc0 = np.asarray(env.seat_wc, np.float64).copy()
        self.active = np.ones(n, dtype=bool)
        W = list(E.WEAPONS)
        self.LG, self.RL = W.index("lg"), W.index("rl")

    def _add(self, key, mask):
        m = np.asarray(mask, np.float64)
        for s in (0, 1):
            self.S[s][key] += float(m[(self.side == s) & self.active].sum())

    def frame(self, env, drv, out, kf):
        import torch
        from inputs_slide import line_axes, slide_parts
        n = env.n
        o = np.arange(n) ^ 1
        hp, ar = np.asarray(env.hp[:n], np.float64), np.asarray(env.armor[:n], np.float64)
        al = (hp > 0) & self.active
        st = hp + ar
        both = al & al[o]
        tg = np.asarray(kf[:, 2]).astype(np.int64)
        en = (tg == EN) & al
        contact = al & (np.asarray(env.seen_t[:n]) < CONTACT_S)
        ahead = both & (st > st[o])
        self._add("hold", (tg >= HOLD0) & al)
        for k, m in (("alive", al), ("en", en), ("contact", contact), ("en_contact", en & contact), ("ahead", ahead), ("en_ahead", en & ahead)):
            self._add(k, m)
        new = contact & ~self.prev_contact
        self._add("contacts", new)
        self._add("contacts_en", new & en)
        self._add("fights_ahead", new & both & (st > st[o]))
        self._add("fights_behind", new & both & (st < st[o]))
        self._add("fights_even", new & both & (st == st[o]))
        self.c_start = np.where(new, self.t, self.c_start)
        self.c_en = np.where(new, en, self.c_en)
        self.prev_contact = contact
        s = np.asarray(env.state[:n], np.float64)
        pos, vel = s[:, :3], s[:, 3:6]
        yawr = np.radians(np.asarray(env.yaw[:n], np.float64))
        cb = contact & both
        if cb.any():
            parts = slide_parts(pos, vel, pos[o], vel[o], yawr)
            _, _, left, _ = line_axes(pos[o] + np.array([0.0, 0.0, 4.0]) - pos, yawr)
            lh, le = (vel * left).sum(1), (vel[o] * left).sum(1)
            mv = cb & (np.abs(lh) >= SIDE_MIN) & (np.abs(le) >= SIDE_MIN)
            self._add("side_frames", cb)
            self._add("side_same", mv & (lh * le > 0))
            self._add("slide_whole", np.where(cb, np.abs(parts[:, 0] + parts[:, 1]), 0.0))
            self._add("slide_enemy", np.where(cb, np.abs(parts[:, 0]), 0.0))
        gnd = s[:, 6] > 0.5
        duck = np.asarray(env.duck[:n], bool)
        self.stance = np.where(~gnd, 0, np.where(duck, 1, 2))
        y = np.asarray(env.yaw[:n], np.float64)
        if self.yaw0 is not None:
            yr = (y - self.yaw0 + 180.0) % 360.0 - 180.0
            if self.yr is not None:
                dv = np.abs(yr - self.yr)
                ok = al & np.asarray(env.visible[:n], bool) & self.alive0
                for j, nm in enumerate(("air", "crouch", "stand")):
                    m = ok & (self.stance == j)
                    self._add("dv_n_" + nm, m)
                    self._add("dv_" + nm, np.where(m, dv, 0.0))
            self.yr = yr
        self.yaw0, self.alive0 = y, al
        sd = np.zeros(n)                                     # his turn odds' spread on this frame's final scores, each side's own
        for i, (seats, pol) in enumerate(drv.sides):
            lg = np.asarray(pol.last_logits, np.float64)[:, 3 + 3 + 3:3 + 3 + 3 + 61]
            p = np.exp(lg - lg.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            mu = p @ self.TCL
            sd[seats] = np.sqrt(np.maximum(p @ self.TCL ** 2 - mu ** 2, 0.0))
            g = out["groups"][i]
            cs = contact[seats]
            if cs.any():
                with torch.no_grad():
                    la_t = getattr(pol, "last_legs_add", None)
                    if la_t is None:
                        xl = torch.from_numpy(np.ascontiguousarray(np.asarray(drv.last[i]["xl"], np.float32))).to(g.z.device)
                        _, gfn = pol.net.uni_parts(xl)
                        la_t = gfn(g.z)
                    la = la_t.float().cpu().numpy()
                    sz = np.sqrt((la ** 2).sum(1))
                    self._add_seats(seats, "legs_n", cs)
                    self._add_seats(seats, "legs_size", np.where(cs, sz, 0.0))
            a_ = al[seats]
            if pol.part is not None and a_.any():
                from teacher.train import move_aim as MA
                from teacher.train.draw30 import after_index
                with torch.no_grad():
                    p11 = MA.eleven(torch.from_numpy(out["keys"][seats])).to(g.z.device)
                    act = out["act"][g.rows]
                    row = None if out.get("row") is None else out["row"][g.rows]         # (3.0e, card 18: a version-2 part's weapon and row;
                    wpn = None if out.get("wpn") is None else torch.from_numpy(np.asarray(out["wpn"])[seats]).to(g.z.device)   # v1: unread)
                    aft = None if out.get("after") is None else out["after"][g.rows]
                    aix = after_index(pol.part) if aft is not None and pol.part.reads_row else None   # (ex_3.0_3: its own facts, by name)
                    aft = aft if aix is None else aft[:, aix]
                    adds = (pol.part.keys_add(g.z), pol.part.aim_add(g.z, p11, row, wpn),
                            pol.part.fire_add(g.z, p11, drv.TT[act[:, 3]], drv.PT[act[:, 4]], row, wpn, aft))
                if cs.any():
                    self._add_seats(seats, "part_n", cs)
                    for nm, ad in zip(("keys", "aim", "fire"), adds):
                        self._add_seats(seats, "part_{}2".format(nm), np.where(cs, (ad.float().cpu().numpy() ** 2).mean(1), 0.0))
                self._add_seats(seats, "part_frames", a_)
                for nm, ad in zip(("keys", "aim", "fire"), adds):
                    self._add_seats(seats, "part_nz_" + nm, a_ & (ad != 0).any(1).cpu().numpy())
        self.ring = np.concatenate([self.ring[:, 1:], sd[:, None]], 1)
        z = out["lean"][:, 0].double().cpu().numpy()            # the turn's lean: its link from frame to frame within a life
        if getattr(self, "z0", None) is not None:
            ok = (al & ~np.asarray(drv.reset_last.cpu().numpy(), bool)).astype(np.float64)
            for k, v in (("lean_n", ok), ("lean_x", ok * self.z0), ("lean_y", ok * z), ("lean_xy", ok * self.z0 * z), ("lean_xx", ok * self.z0 ** 2),
                         ("lean_yy", ok * z ** 2)):
                self._add(k, v)
        self.z0 = z

    def _add_seats(self, seats, key, vals):
        v = np.zeros(len(self.side))
        v[seats] = vals
        self._add(key, v)

    def after(self, env, events):
        n = env.n
        for e in events:
            k, v = int(e["killer"]), int(e["victim"])
            if 0 <= k < n and k != v and self.active[k] and (not (0 <= v < n) or self.active[v]):
                s = int(self.side[k])
                self.S[s]["frags"] += 1
                if self.c_en[k] and self.t - self.c_start[k] <= int(AFTER_S / 0.025):
                    self.S[s]["frags_en10"] += 1
        wc = np.asarray(env.seat_wc, np.float64)
        d = wc - self.wc0
        self.wc0 = wc.copy()
        for j, nm in enumerate(("air", "crouch", "stand")):
            m = self.stance == j
            self._add("lg_shots_" + nm, np.where(m, d[:n, self.LG, 0], 0.0))
            self._add("lg_hits_" + nm, np.where(m, d[:n, self.LG, 1], 0.0))
        rs = d[:n, self.RL, 0] > 0
        self._add("rl_shots", rs)
        self._add("rl_sd4", np.where(rs, self.ring.sum(1), 0.0))
        self.t += 1
        died = np.zeros(n, bool)
        for e in events:
            died[int(e["victim"])] = True
        self.prev_contact = self.prev_contact & ~died

    def result(self):
        return {"he": dict(self.S[0]), "opponent": dict(self.S[1])}


def merge(parts):
    out = {k: 0.0 for k in KEYS}
    for p in parts:
        for k in KEYS:
            out[k] += float(p.get(k, 0.0))
    return out


def finish(S):
    f = lambda a, b: None if S[b] <= 0 else round(S[a] / S[b], 4)     # noqa: E731
    return dict(target_enemy=dict(all=f("en", "alive"), contact=f("en_contact", "contact"), ahead=f("en_ahead", "ahead")),
                frags_after_enemy_contact=dict(frags=int(S["frags_en10"]), contacts_begun_on_enemy=int(S["contacts_en"]),
                                               all_frags=int(S["frags"]), per_contact=f("frags_en10", "contacts_en")),
                fights_begun=dict(ahead=int(S["fights_ahead"]), behind=int(S["fights_behind"]), even=int(S["fights_even"]),
                                  ahead_over_behind=f("fights_ahead", "fights_behind")),
                sideways_with_enemy=f("side_same", "side_frames"), slide_whole_vs_enemy=f("slide_whole", "slide_enemy"),
                lg_hit_by_stance=dict(air=f("lg_hits_air", "lg_shots_air"), crouch=f("lg_hits_crouch", "lg_shots_crouch"),
                                      stand=f("lg_hits_stand", "lg_shots_stand")),
                view_dv_by_stance=dict(air=f("dv_air", "dv_n_air"), crouch=f("dv_crouch", "dv_n_crouch"), stand=f("dv_stand", "dv_n_stand")),
                turn_sd_before_rocket=None if S["rl_shots"] <= 0 else round(S["rl_sd4"] / (4.0 * S["rl_shots"]), 4),
                part_add_rms_contact=None if S["part_n"] <= 0 else {k: round(float(np.sqrt(S["part_{}2".format(k)] / S["part_n"])), 5)
                                                                     for k in ("keys", "aim", "fire")},
                legs_add_contact=f("legs_size", "legs_n"), hold_target_frames=int(S["hold"]),
                part_frames_nonzero=None if S["part_frames"] <= 0 else dict(frames=int(S["part_frames"]), keys=int(S["part_nz_keys"]),
                                                                             aim=int(S["part_nz_aim"]), fire=int(S["part_nz_fire"])),
                lean_link=_corr(S), lean_pairs=int(S["lean_n"]))


def _corr(S):
    n = S["lean_n"]
    if n < 3:
        return None
    vx, vy = S["lean_xx"] / n - (S["lean_x"] / n) ** 2, S["lean_yy"] / n - (S["lean_y"] / n) ** 2
    if vx <= 0 or vy <= 0:
        return None
    return round(float((S["lean_xy"] / n - S["lean_x"] / n * S["lean_y"] / n) / np.sqrt(vx * vy)), 4)


def line(who, R):
    t, fr, fb = R["target_enemy"], R["frags_after_enemy_contact"], R["fights_begun"]
    return ("3.0d {:9s} target the enemy {} / in contact {} / ahead {} | frags within 10 s of a contact begun on the enemy {} (of {} such "
            "contacts; {} frags in all) | fights begun ahead {} behind {} even {} | in contact sideways with the enemy {}, whole slide / "
            "the enemy's {} | LG hit air {} crouched {} standing {} | view change of speed air {} crouched {} standing {} | turn spread on "
            "the 4 frames before a rocket {} | the part's adds in contact {} | the movement network's add in contact {} | holding-place "
            "target frames {} | the turn lean's link {}").format(
        who, t["all"], t["contact"], t["ahead"], fr["frags"], fr["contacts_begun_on_enemy"], fr["all_frags"], fb["ahead"], fb["behind"],
        fb["even"], R["sideways_with_enemy"], R["slide_whole_vs_enemy"], R["lg_hit_by_stance"]["air"], R["lg_hit_by_stance"]["crouch"],
        R["lg_hit_by_stance"]["stand"], R["view_dv_by_stance"]["air"], R["view_dv_by_stance"]["crouch"], R["view_dv_by_stance"]["stand"],
        R["turn_sd_before_rocket"], R["part_add_rms_contact"], R["legs_add_contact"], R["hold_target_frames"], R["lean_link"])
