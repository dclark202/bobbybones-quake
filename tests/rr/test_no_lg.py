"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md change 1; CLAUDE.md rule 8) NO_LG does what its name says: the lightning gun is never his. Feeds the
decision: may 3.0d-rr start with his seats under NO_LG (is the gun never his on any path that gives a weapon, does every reader of
ownership see it so, does the seat beside him keep it, and does his save carry the ban into every seat it plays)?

    python -m tests.rr.test_no_lg [--map campgrounds] [--frames 3000]

One game of 2 matches; seats 0 and 2 (both even) under NO_LG, seats 1 and 3 not (game/game_seats.py set_seat_values, as the trainer lays
the run's no_lg over his seats).
1. Laid over a seat with the gun in hand: not owned, no rounds, the weapon in hand the empty gun's own first usable one (AUTO_ORDER).
2. A life's start (game_setup._fresh_weapons), 600 lives a seat under the live loadout: never the gun for 0 and 2; the others do get it.
3. A recorded start (game_rounds_end._pro_start) at every pro moment of the map: never the gun for a banned seat, the others have it
   where the pro had it.
4. Its pad: a banned seat on it takes it (the pad goes down, its clock runs) and has nothing (no gun, no rounds, no first weapon, not
   among the big three of his life, no pickup pay: every item pay term 0); the readout counts it (FR_LG_PAD_BANNED). The other seat on
   it has the gun and its rounds (FR_LG_PAD).
5. A dropped one: a banned seat touching it: gone, nothing his (FR_LG_DROP_BANNED); the other seat: his (FR_LG_DROP).
6. The readers: his input "owns lightning gun" 0 and "ammo: lightning gun" 0, the other's 1; the weapon rows' "owned" column 0 on the
   lightning gun's row; the weapon-key mask (teacher/torch_policy.py wkey_usable, 3.0d-rr's start's rule) refuses its key; the key
   played (game_hand.weapon_after_key and a real step) keeps his weapon; an empty gun's switch (the game's step) never lands on it; the
   item table's worth (3.1's, read by no network yet) 0 on its pad for him, the rounds it gives for the other; the win judge and the pickup pay read `has`
   (game_pay_win, game_pay_items, game_pay: shown by 7).
7. A played game (--frames of random play on every seat, pro starts and every life's start as the settings have them): at no frame
   does a banned seat own the gun, have its rounds or hold it.
8. A save: the start save's block carries NO_LG true; laid over a seat by set_seat_block (the checks' and the league's way) it bans the
   gun in that seat whichever its parity; 3.0d's end's block (no NO_LG) leaves it his."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_30drr_from_30d", "policy.pt")
CONTROL = os.path.join("data", "runs", "start_30drr_from_30d", "control_30d_end.pt")
ITEM_TERMS = ("item_MH", "item_RA", "item_YA", "item_flat_other", "big_order", "items_other", "item_seek", "drops")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--frames", type=int, default=3000)
    o = ap.parse_args()
    main_root = C.setup()
    import numpy as np
    import torch
    from tests.names import game as T
    import duel_env_ffa as E
    import fight_readouts as FR
    import game_hand as GH
    import weapon_rows as WR
    from teacher import torch_policy as TP
    from teacher.train import save30
    LG, MG, RL, RG, G = E.LG, E.MG, E.RL, E.RG, E.G
    env = T.build(o.map, 2, 5)
    BAN, FREE = np.array([0, 2]), np.array([1, 3])
    lg_items = [i for i in range(env.nI) if env.item_def[i][0] == "wp" and int(env.item_def[i][1]) == LG]
    if not C.check(len(lg_items) > 0, "{} has a lightning gun's pad".format(o.map)):
        C.finish()
    # 1. laid over a seat holding it
    env.has[0, LG], env.ammo[0, LG], env.weapon[0] = True, 100, LG
    env.has[0, RL], env.ammo[0, RL] = True, 0
    env.has[0, MG], env.ammo[0, MG] = True, 50
    env.set_seat_values(BAN, {"NO_LG": True})
    C.check(list(np.asarray(env.seat("NO_LG"), bool)) == [True, False, True, False], "NO_LG on seats 0 and 2 only: {}".format(
        list(np.asarray(env.seat("NO_LG"), bool))))
    want = E.AUTO_ORDER[(env.has[0] & (env.ammo[0] > 0) | (np.arange(E.NW) == G))[E.AUTO_ORDER].argmax()]
    C.check(not env.has[0, LG] and env.ammo[0, LG] == 0 and int(env.weapon[0]) == int(want) and int(want) != LG,
            "1. laid over seat 0 holding the gun: owned {}, rounds {}, in hand {} (the empty gun's first usable: {})".format(
                bool(env.has[0, LG]), env.ammo[0, LG], E.WEAPONS[int(env.weapon[0])], E.WEAPONS[int(want)]))
    # 2. a life's start: the round's draw as the settings make it (LOADOUT_P [0, 1, 0, 0]: an empty drawn set, the machine gun and the
    # gauntlet alone: no one spawns with the gun), then the loadouts that hold it (dead under today's LOADOUT_P, banned all the same): the
    # file's loadout with no drawn set ("all") and a drawn set with the gun
    live = env.loadout
    for lo, sets, what in ((live, (), "the live draw (an empty set)"), (live, None, "loadout {} with no drawn set".format(live)),
                           (live, (RL, LG, RG), "a drawn set rl lg rg")):
        got = {s: 0 for s in range(4)}
        for _ in range(600):
            for s in range(4):
                env.load_sets[s] = sets
                env._fresh_weapons(s, E.NORMAL, -1)
                got[s] += int(env.has[s, LG] or env.ammo[s, LG] > 0 or int(env.weapon[s]) == LG)
        free_gets = got[1] > 0 and got[3] > 0
        C.check(got[0] == 0 and got[2] == 0 and (free_gets or sets == ()),
                "2. 600 lives' starts a seat, {}: the gun (owned, rounds or in hand) banned seats {} / {}, the others {} / {}".format(
                    what, got[0], got[2], got[1], got[3]))
    for s in range(4):
        env.load_sets[s] = None
    # 3. a recorded start
    if C.check(env.pro_mo is not None, "3. {} has pro moments".format(o.map)):
        K = len(env.pro_mo["clock"])
        bad, other = 0, 0
        for k in range(K):
            env._pro_start(0, k)
            env._pro_start(1, k)
            bad += int(env.has[BAN, LG].any() or (env.ammo[BAN, LG] > 0).any() or (env.weapon[BAN] == LG).any())
            other += int(env.has[FREE, LG].sum())
        C.check(bad == 0 and other > 0, "3. {} pro moments x 2 matches: a banned seat with the gun {} times; the others own it {} "
                "times".format(K, bad, other))
    T.alive(env)
    for _ in range(3):
        T.step(env, 1)
        T.alive(env)

    # 4. the pad
    it = lg_items[0]

    def on_pad(seat):
        far = [s for s in range(env.G) if s != seat % env.G]
        a, b = T.open_pair(env, 900, 3000)
        m = seat // env.G
        for s in far:
            T.place(env, m * env.G + s, b)
        T.place(env, seat, np.asarray(env.item_pos[it]) + [80, 0, 24])
        T.step(env, 2)
        env.has[seat, LG], env.ammo[seat, LG] = False, 0
        env.item_up[:, it] = True
        env.item_t[:, it] = 0.0
        env.pt_bal = None
        first0, big0 = bool(env.first_wp[seat]), np.array(env.big_got[seat], copy=True)
        fr0 = np.array(env.wsplit_rr[seat], copy=True)
        T.place(env, seat, np.asarray(env.item_pos[it]) + [0, 0, 24])
        tot = np.zeros((env.n, len(E.PAY_TERMS)))
        for _ in range(3):
            _, _, _, info = T.step(env)
            tot += info["pay_terms"]
        pay = {t: float(tot[seat, j]) for t, j in E.PT_IX.items() if t in ITEM_TERMS}
        return dict(up=bool(env.item_up[m, it]), has=bool(env.has[seat, LG]), ammo=float(env.ammo[seat, LG]),
                    first=bool(env.first_wp[seat]) != first0, big=bool((np.asarray(env.big_got[seat]) != big0).any()), pay=pay,
                    fr=np.array(env.wsplit_rr[seat]) - fr0)
    r = on_pad(0)
    C.check(not r["up"] and not r["has"] and r["ammo"] == 0 and not r["first"] and not r["big"]
            and all(abs(v) < 1e-9 for v in r["pay"].values())
            and r["fr"][FR.FR_LG_PAD_BANNED] == 1 and r["fr"][FR.FR_LG_PAD] == 0,
            "4. banned seat 0 on the pad: pad up after {}, owns {}, rounds {}, first weapon set {}, big three changed {}, item pay {}, "
            "readout pad banned {} / as his {}".format(r["up"], r["has"], r["ammo"], r["first"], r["big"], r["pay"],
                                                    r["fr"][FR.FR_LG_PAD_BANNED], r["fr"][FR.FR_LG_PAD]))
    T.alive(env)
    r = on_pad(1)
    C.check(not r["up"] and r["has"] and r["ammo"] > 0 and r["fr"][FR.FR_LG_PAD] == 1 and r["fr"][FR.FR_LG_PAD_BANNED] == 0,
            "4. free seat 1 on the pad: pad up after {}, owns {}, rounds {}, readout as his {} / banned {}".format(
                r["up"], r["has"], r["ammo"], r["fr"][FR.FR_LG_PAD], r["fr"][FR.FR_LG_PAD_BANNED]))

    # 5. a dropped one
    def drop_at(seat):
        T.alive(env)
        m = seat // env.G
        a, b = T.open_pair(env, 900, 3000)
        for s in env._seats(m):
            T.place(env, int(s), b if int(s) != seat else a)
        T.step(env, 2)
        env.has[seat, LG], env.ammo[seat, LG] = False, 0
        fr0 = np.array(env.wsplit_rr[seat], copy=True)
        env.drop_w[m] = -1
        env.drop_pos[m, 0], env.drop_w[m, 0], env.drop_t[m, 0] = np.asarray(env.state[seat, :3], np.float32), LG, E.DROP_LIFE
        T.step(env, 1)
        return dict(gone=int(env.drop_w[m, 0]) < 0, has=bool(env.has[seat, LG]), ammo=float(env.ammo[seat, LG]),
                    fr=np.array(env.wsplit_rr[seat]) - fr0)
    r = drop_at(2)
    C.check(r["gone"] and not r["has"] and r["ammo"] == 0 and r["fr"][FR.FR_LG_DROP_BANNED] == 1 and r["fr"][FR.FR_LG_DROP] == 0,
            "5. banned seat 2 on a dropped one: gone {}, owns {}, rounds {}, readout banned {} / as his {}".format(
                r["gone"], r["has"], r["ammo"], r["fr"][FR.FR_LG_DROP_BANNED], r["fr"][FR.FR_LG_DROP]))
    r = drop_at(3)
    C.check(r["gone"] and r["has"] and r["ammo"] > 0 and r["fr"][FR.FR_LG_DROP] == 1,
            "5. free seat 3 on a dropped one: gone {}, owns {}, rounds {}, readout as his {}".format(
                r["gone"], r["has"], r["ammo"], r["fr"][FR.FR_LG_DROP]))

    # 6. the readers
    T.alive(env)
    env.has[1, LG], env.ammo[1, LG] = True, 100
    obs, _, _, _ = T.step(env)
    own = [T.v(obs, "weapons", "owns lightning gun", s) for s in range(4)]
    amm = [T.v(obs, "weapons", "ammo: lightning gun", s) for s in range(4)]
    C.check(own[0] == 0 and own[2] == 0 and amm[0] == 0 and amm[2] == 0 and own[1] == 1 and amm[1] > 0,
            "6. inputs 'owns lightning gun' {} and 'ammo: lightning gun' {} (seats 0..3)".format(own, [round(x, 3) for x in amm]))
    wro = np.asarray(env.wrows)[:, LG, WR.IX["owned"]]
    C.check(wro[0] == 0 and wro[2] == 0 and wro[1] == 1, "6. the weapon rows' 'owned' on the lightning gun's row: {}".format(wro.tolist()))
    ck = torch.load(os.path.join(main_root, START), weights_only=False, map_location="cpu")
    st = [tuple(x) for x in ck["statement"]]
    rule = TP.wkey_rule(st, ck["obs_mean"], ck["obs_var"])
    raw = np.tile(np.asarray(ck["obs_mean"], np.float64), (4, 1))
    for j, w in enumerate(TP.WKEY_WEAPONS):
        for s in range(4):
            raw[s, st.index(("weapons", "owns " + w))] = T.v(obs, "weapons", "owns " + w, s)
            if TP.WKEY_AMMO_MAX[j] is not None:
                raw[s, st.index(("weapons", "ammo: " + w))] = T.v(obs, "weapons", "ammo: " + w, s)
    x = torch.from_numpy(np.clip((raw - ck["obs_mean"]) / np.sqrt(np.asarray(ck["obs_var"]) + 1e-8), -10, 10).astype(np.float16)
                         .astype(np.float32))
    us = TP.wkey_usable(x, rule).numpy()[:, LG]
    C.check(not us[0] and not us[2] and us[1], "6. the weapon-key mask's 'usable' for the gun's key: {}".format(us.tolist()))
    keep = GH.weapon_after_key(np.array([MG, MG]), np.array([LG + 1, LG + 1]), env.has[[0, 1]], np.array([False, False]))
    C.check(int(keep[0]) == MG and int(keep[1]) == LG, "6. weapon_after_key with the gun's key: banned {}, free {}".format(
        E.WEAPONS[int(keep[0])], E.WEAPONS[int(keep[1])]))
    for s in (0, 1):
        env.has[s, MG], env.ammo[s, MG], env.weapon[s] = True, 50, MG
    a = T.null(env)
    a[0, 6] = a[1, 6] = LG + 1
    for _ in range(3):
        T.step(env, act=a)
    C.check(int(env.weapon[0]) != LG and int(env.weapon[1]) == LG, "6. a step with the gun's key: in hand banned {}, free {}".format(
        E.WEAPONS[int(env.weapon[0])], E.WEAPONS[int(env.weapon[1])]))
    T.alive(env)
    env.has[0, :] = False
    env.has[0, [G, MG, RL, RG]] = True
    env.ammo[0, :] = 0
    env.ammo[0, [RL, RG]] = 5
    env.weapon[0], env.cool[0], env.fire_cd[0] = MG, 0.0, 0.0
    fa = T.null(env)
    fa[0, 5] = 1
    seen = set()
    for _ in range(40):
        T.step(env, act=fa)
        seen.add(int(env.weapon[0]))
    C.check(LG not in seen and len(seen - {MG}) > 0, "6. an empty machine gun fired: the weapons in hand after {}".format(
        sorted(E.WEAPONS[w] for w in seen)))
    env.ammo[1, LG] = 10
    tab = env.item_rows.table([0, 1])                        # (3.1's item table, read by no network yet: its worth column's description)
    row = [r for r, rw in enumerate(env.item_rows.rows) if it in list(rw["members"])][0]
    wv = tab["worth"][:, row]
    C.check(wv[0] == 0 and wv[1] > 0, "6. the item table's worth of the gun's pad: banned {}, free (10 rounds) {}".format(wv[0], wv[1]))

    # 7. a played game
    rng = np.random.default_rng(11)
    n_bad, free_own, n_alive = 0, 0, 0
    st0 = int(np.asarray(env.stats["pro_start"])[0])
    F0 = np.array(env.wsplit_rr, copy=True)
    for _ in range(o.frames):
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
        env.step(a)
        n_bad += int(env.has[BAN, LG].any() or (env.ammo[BAN, LG] > 0).any() or (env.weapon[BAN] == LG).any())
        free_own += int(env.has[FREE, LG].sum())
        n_alive += int((env.hp[BAN] > 0).sum())
    F = np.asarray(env.wsplit_rr) - F0
    C.check(n_bad == 0 and free_own > 0 and F[BAN, FR.FR_OWN_LG].sum() == 0,
            "7. {} frames of random play ({} pro starts): frames a banned seat had the gun {}; the free seats' frames owning it {}; "
            "the readout's banned frames owning it {} of {} alive".format(o.frames, int(np.asarray(env.stats["pro_start"])[0]) - st0,
                                                                         n_bad, free_own, int(F[BAN, FR.FR_OWN_LG].sum()),
                                                                         int(F[BAN, FR.FR_ALIVE].sum())))

    # 8. a save
    _, lst = save30.statement_of(ck, "policy.pt")
    blk = save30.player_block(save30.record_of(ck), lst)[0]
    C.check(save30.player_flat(blk)["NO_LG"] is True, "8. the start save's block: NO_LG {}".format(save30.player_flat(blk)["NO_LG"]))
    ctl = torch.load(os.path.join(main_root, CONTROL), weights_only=False, map_location="cpu")
    _, lc = save30.statement_of(ctl, "control")
    cblk = save30.player_block(save30.record_of(ctl), lc)[0]
    env.set_seat_block(np.array([0, 2]), cblk)
    env.set_seat_block(np.array([1, 3]), blk)
    C.check(list(np.asarray(env.seat("NO_LG"), bool)) == [False, True, False, True] and not env.has[[1, 3], LG].any(),
            "8. the start save's block laid on the odd seats, 3.0d's end's on the even: NO_LG {}, odd seats own the gun {}".format(
                list(np.asarray(env.seat("NO_LG"), bool)), env.has[[1, 3], LG].tolist()))
    C.finish()


if __name__ == "__main__":
    main()
