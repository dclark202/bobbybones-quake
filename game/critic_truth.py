"""(3.0g G3; CLAUDE.md rule 11; docs/runs/3.0g/BUILD.md, "The owner's answers": "A critic that sees the truth values a copy at its end") The
truth the trainer's critic reads that info["aux"] does not already hold: one row a seat, made after each step by critic_truth(env). Read
only: no random number, no state changed; never an input of his, never paid, nothing in the simulator reads it. The critic
(teacher/train/critic30g.py) reads it with the truth columns of info["aux"] (each seat's own row and its enemy's: positions, the enemy's
stack, weapons and ammo as game/brain_truth_30f.py ships them, sight, the races to the mega and the red armour).

The columns (COLUMNS, by name):
  fire_cd, cool            his weapon's reload clock and the weapon switch's clock (seconds left), the game's own
  alive, respawning        his health above 0; he waits to respawn
  vel_x, vel_y, vel_z      his velocity (units a second / 320), the engine's
  ground                   he stands on the ground
  lead                     his frags less the enemy's in the round (/ 5)
  left                     the seconds left in the game (the win judge's clock, WIN_PAY's: / 600); 0 outside a game
  in_game                  his match plays a game (a whole game or a pro start)
  <item>_back, <item>_has  for each kind of item the win judge and the item picker weigh (the mega, the red, yellow armour, the pads of
                           the rockets, rail, lightning, plasma, shotgun, grenades): the seconds until the first of its kind on the map is
                           back (0: one is up; / 30, at most 1), and 1 where the map has one
  (3.0g H1; BUILD.md "The second build", H1: projectiles in flight and dropped weapons, from the game's own arrays)
  my_proj<k>_{live,dx,dy,dz,vx,vy,vz}   his projectiles in flight (rp, rv, ra of his own slots), the nearest two (k 0, 1) to the enemy
                           (their target): 1 where one is in flight, its place less the enemy's (units / 1000), its velocity (units a
                           second / 1000); 0 where fewer are in flight
  en_proj<k>_{...}         the same of the enemy's projectiles, the nearest two to him (their target), placed against him
  drop<k>_{live,dx,dy,dz}, drop<k>_w_<weapon>   the weapons lying where dead players dropped them in his match (drop_w, drop_pos), the
                           nearest two to him: 1 where one lies, its place less his (units / 1000), which weapon (one of nine, 1 on it)"""
import numpy as np

from game_base1_const import RL, RG, LG, SG, GL, PG

ITEM_KINDS = (("mh", "hp", None, "MH"), ("ra", "ar", None, "RA"), ("ya", "ar", None, "YA"), ("rl", "wp", RL, "RL"), ("rg", "wp", RG, "RG"),
              ("lg", "wp", LG, "LG"), ("pg", "wp", PG, "PG"), ("sg", "wp", SG, "SG"), ("gl", "wp", GL, "GL"))
NEAR = 2                                                     # (H1) the nearest projectiles of each side and dropped weapons kept
PROJ_PARTS = ("live", "dx", "dy", "dz", "vx", "vy", "vz")
DROP_PARTS = ("live", "dx", "dy", "dz")
W_NAMES = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")   # (the game's weapon order)
PLACE_SCALE = 1.0 / 1000.0                                   # (units / 1000; velocities units a second / 1000)
COLUMNS = ("fire_cd", "cool", "alive", "respawning", "vel_x", "vel_y", "vel_z", "ground", "lead", "left", "in_game") + tuple(
    "{}_{}".format(k, s) for k, *_r in ITEM_KINDS for s in ("back", "has")) + tuple(
    "{}_proj{}_{}".format(who, k, p) for who in ("my", "en") for k in range(NEAR) for p in PROJ_PARTS) + tuple(
    "drop{}_{}".format(k, p) for k in range(NEAR) for p in DROP_PARTS + tuple("w_" + w for w in W_NAMES))
BACK_CAP = 30.0
_KINDS = {}


def _kind_items(env):
    """{kind name: [item indices of the map]} (by the item's label, the game's item_def)"""
    out = {}
    for name, kind, amount, label in ITEM_KINDS:
        out[name] = [i for i, (k_, a_, _r, _c, l_) in enumerate(env.item_def) if k_ == kind and l_ == label
                     and (amount is None or int(a_) == int(amount))]
    return out


def critic_truth(env):
    """[n, len(COLUMNS)] float32: every seat's row (see the module's note)"""
    n = env.n
    G = env.G
    m = np.arange(n) // G
    foe = np.arange(n) ^ 1
    out = np.zeros((n, len(COLUMNS)), np.float32)
    c = {k: i for i, k in enumerate(COLUMNS)}
    out[:, c["fire_cd"]] = np.asarray(env.fire_cd, np.float32)
    out[:, c["cool"]] = np.asarray(env.cool, np.float32)
    out[:, c["alive"]] = np.asarray(env.hp) > 0
    out[:, c["respawning"]] = np.asarray(env.rsp_wait) > 0
    st = np.asarray(env.state)
    out[:, c["vel_x"]:c["vel_z"] + 1] = st[:, 3:6] / 320.0
    out[:, c["ground"]] = st[:, 6] > 0.5
    fr = np.asarray(env.frags_r, np.float32)
    out[:, c["lead"]] = (fr - fr[foe]) / 5.0
    out[:, c["left"]] = np.asarray(env.wb_left, np.float32)[m] / 600.0
    out[:, c["in_game"]] = np.asarray(env.game)[m] > 0
    kinds = _KINDS.get(id(env.item_def))                     # (kept here, not on the game: the game's state is the match's, copied whole)
    if kinds is None or kinds[0] is not env.item_def:
        kinds = _KINDS[id(env.item_def)] = (env.item_def, _kind_items(env))
    kinds = kinds[1]
    it, up = np.asarray(env.item_t, np.float32), np.asarray(env.item_up, bool)
    for name, *_r in ITEM_KINDS:
        ix = kinds[name]
        if not ix:
            continue
        back = np.where(up[:, ix], 0.0, it[:, ix]).min(1)
        out[:, c[name + "_back"]] = np.minimum(back[m], BACK_CAP) / BACK_CAP
        out[:, c[name + "_has"]] = 1.0
    _projectiles(env, out, c)
    _drops(env, out, c)
    return out


def _nearest(d, live, k):
    """[n, k] the indices of the k smallest d [n, m] among live [n, m] (a slot past the live ones: -1)"""
    dd = np.where(live, d, np.inf)
    o = np.argsort(dd, axis=1, kind="stable")[:, :k]
    ok = np.take_along_axis(live, o, 1)
    return np.where(ok, o, -1)


def _projectiles(env, out, c):
    """his and the enemy's projectiles in flight, the nearest two of each to their target (see the module's note)"""
    n = env.n
    foe = np.arange(n) ^ 1
    pos = np.asarray(env.state, np.float32)[:, :3]
    rp, rv, ra = np.asarray(env.rp, np.float32), np.asarray(env.rv, np.float32), np.asarray(env.ra, bool)
    for who, owner, target in (("my", np.arange(n), foe), ("en", foe, np.arange(n))):
        rel = rp[owner] - pos[target][:, None, :]                       # [n, K, 3]
        idx = _nearest(np.linalg.norm(rel, axis=-1), ra[owner], NEAR)
        for k in range(NEAR):
            j = idx[:, k]
            ok = j >= 0
            jj = np.where(ok, j, 0)
            r = np.take_along_axis(rel, jj[:, None, None].repeat(3, 2), 1)[:, 0]
            v = rv[owner][np.arange(n), jj]
            base = "{}_proj{}_".format(who, k)
            out[:, c[base + "live"]] = ok
            for a, nm in enumerate(("dx", "dy", "dz")):
                out[:, c[base + nm]] = np.where(ok, r[:, a] * PLACE_SCALE, 0.0)
            for a, nm in enumerate(("vx", "vy", "vz")):
                out[:, c[base + nm]] = np.where(ok, v[:, a] * PLACE_SCALE, 0.0)


def _drops(env, out, c):
    """the dropped weapons of his match, the nearest two to him (see the module's note)"""
    n = env.n
    m = np.arange(n) // env.G
    pos = np.asarray(env.state, np.float32)[:, :3]
    dw, dp = np.asarray(env.drop_w, np.int64)[m], np.asarray(env.drop_pos, np.float32)[m]   # [n, D], [n, D, 3]
    rel = dp - pos[:, None, :]
    idx = _nearest(np.linalg.norm(rel, axis=-1), dw >= 0, NEAR)
    for k in range(NEAR):
        j = idx[:, k]
        ok = j >= 0
        jj = np.where(ok, j, 0)
        r = rel[np.arange(n), jj]
        w = dw[np.arange(n), jj]
        base = "drop{}_".format(k)
        out[:, c[base + "live"]] = ok
        for a, nm in enumerate(("dx", "dy", "dz")):
            out[:, c[base + nm]] = np.where(ok, r[:, a] * PLACE_SCALE, 0.0)
        for wi, wn in enumerate(W_NAMES):
            out[:, c[base + "w_" + wn]] = ok & (w == wi)
