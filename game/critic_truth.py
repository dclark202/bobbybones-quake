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
                           back (0: one is up; / 30, at most 1), and 1 where the map has one"""
import numpy as np

from game_base1_const import RL, RG, LG, SG, GL, PG

ITEM_KINDS = (("mh", "hp", None, "MH"), ("ra", "ar", None, "RA"), ("ya", "ar", None, "YA"), ("rl", "wp", RL, "RL"), ("rg", "wp", RG, "RG"),
              ("lg", "wp", LG, "LG"), ("pg", "wp", PG, "PG"), ("sg", "wp", SG, "SG"), ("gl", "wp", GL, "GL"))
COLUMNS = ("fire_cd", "cool", "alive", "respawning", "vel_x", "vel_y", "vel_z", "ground", "lead", "left", "in_game") + tuple(
    "{}_{}".format(k, s) for k, *_r in ITEM_KINDS for s in ("back", "has"))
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
    return out
