"""(3.0f, stage S4a; docs/runs/3.0f/CARD.md sections 1, 3a to 3d; BUILD.md S4 and its ANSWERS 5, 13, 17) The parts of 3.0f's network that read
the side tables, and the weapon chooser and the click trigger of the movement-and-aim part's version 3. Every one starts so that a network
holding them plays as 3.0d's end to the bit (the click trigger's forced-off frames aside, card 3c).

THE TABLES (game/weapon_rows.py, enemy_rows.py, situation.py: docs/runs/3.0f/TABLES_BUILT.md), as the network reads them, packed by
pack() and rounded to half precision (the precision the trainer stores them in, so the learner reads what the player read):
    trow  [n, 9, 142] his nine weapon rows: the 71 columns (wrows then wrows_add: weapon_rows.TABLE_COLUMNS; ex_3.0_2 added 17, ex_3.0_3
                      18), then their 71 known flags
    terow [n, 9, 46]  the enemy's nine weapon rows: the 23 columns (enemy_rows.COLUMNS), then their 23 known flags
    tsit  [n, 108]    the situation block: the 54 columns (situation.COLUMNS), then their 54 known flags. No item timer is in it (ANSWERS 17)
    town  [n, 152]    (stage S1b; card section 1, F-13, G-09) his own facts: the 76 columns of TOWN taken by name from the flat input vector
                      the network is given on the frame (normalised, as it reads them), then their 76 known flags (1: his own senses). No
                      item timer and no belief about items is in it (ANSWERS 17). A network made before S1b has no "town" in its tables
                      and pack() gives it the three tables above
Every column by name: a network holds the names it was made on (its "side" config, cfg["tables"]) and pack() takes those columns, in that
order, by name from the game's (ex_3.0_2; a name the game does not make is refused; CLAUDE.md: a network that plays maps its inputs by name):
a network made before ex_3.0_2's 17 weapon-row columns or ex_3.0_3's 13 reads its 36 or 53 as it was made on; its own facts are found by name in the input list of the vector
given (the save's input_names), and a name not in it is refused.

THE SIDE PART (net.side, its weights "side.*"; the network's own: Policy.parts "side", policy_shape.PARTS, policy_check.FILL):
  - the every-frame part (card 3d, 128 wide): for each of the nine weapons, from his memory before the frame (detached), the brain's
    token of its last tick (detached), the weapon's row, the enemy's row of the same weapon and the situation block: "a shot now would
    hit", as a log-odds. Its gradient reaches no other part (its inputs are detached; what reads its answers reads them detached). It is a
    readout taught by its own lesson (teacher/train/cf_loss30f.py efp_lesson: the hit answer on the aim label's played cell); its last
    layer starts at zero. Its answers, rounded to half precision, fill the block's 9 places held for them (situation.COLUMNS "the brain:
    a shot now would hit with <weapon>" as a chance), known 1. (3.0g-nc deleted its worth answer, "what that weapon would deal from
    here", with the copies that taught it, and the block's 9 places of it.)
  - the reading layers (ANSWERS 13: one layer of 64 per kind of row, pooled): his rows through one shared layer (their columns and known flags -> 64, tanh), mean
    over the nine; the enemy's rows likewise (46 -> 64); the block through a layer of its own (108 -> 64); (S1b) his own facts through a
    layer of their own (152 -> 64, from its own seeded stream SEED_TOWN). Together the side features, sf [n, 256] (sf [n, 192] in a
    network made before S1b). Every reader of sf (the add to his memory, the four reading layers, the chooser's reading layer) reads his
    own facts' 64 through weights that start at zero, so a network made with them plays as one without them to the bit; their layer is
    drawn, not zero, because a zero layer read by zero weights gets no gradient on either side.
  - the add to his memory's input (256 -> 256), its weights and bias zero at the start (the network's step: added after every add of
    3.0d's).
  - (3.0g G3; the owner, 12-13: "they stay separate and get added with regularization, that's standard") the weapon key's scores are the
    old ones (pi's rows 107:117, with the item picker's add) plus the chooser's; the old ones learn as any of pi's rows. (ex_3.0_3, card
    section 4) The chooser's scores are centred over the weapons he can pick this frame (torch_policy.wkey_usable: owned, with ammo) and
    bounded smoothly, B x tanh(score / B), B the network's own (its v3 config's "chooser_bound", kept in its weights as v3.ch_bound): no two
    weapons' adds are more than 2 B apart. A network made before it (ex_3.0_2's and 3.0g's saves) holds no bound and plays its scores as
    they are. The centred scores cost chooser_cost x their mean square (ppo_loss30.f30_size_cost). 3.0g's pull of the last layer toward
    zero and 3.0f's fade of the old scores (wfade) are deleted.

THE VERSION-3 BLOCK OF THE MOVEMENT-AND-AIM PART (part.v3, its weights "move_aim.v3.*"; teacher/train/move_aim.py):
  - four reading layers at zero (weights and biases), one for each part of the aim-and-fire mechanism (card section 1): the body keys,
    the aim, the hold trigger, the click trigger, each reading rd = [sf, the row (142) of the weapon that will be in his hand] (398 wide:
    256 and 142) into its hidden layer's sum.
  - the chooser (card 3a; hidden 64, ANSWERS 13): one network shared over the nine weapons, reading his memory z, that weapon's row, the
    enemy's row of that weapon, the every-frame part's answer for it (detached) and sf through a reading layer at zero; one score a
    weapon; its last layer zero; (ex_3.0_3) bounded as above. Its score for the weapon in his hand goes onto "press nothing" and onto that weapon's key (one action:
    game/game_keys.py), each other weapon's onto its key; then the weapon keys' mask as before.
  - the click trigger (card 3c; F-05, G-07): for the click weapons (CLICK: rockets, rail, shotgun, grenades) its own two fire scores
    (base_w, base_b: a copy of pi's fire rows 105:107) and its own fire add (a copy of version 2's fire head, its per-weapon layers and
    their row weights), the same operations in the same order, so it equals the old fire scores to the bit while it is a copy. The copy
    of the base rows is read through click_base (see there: the one rounding correction that makes a two-row layer equal the 145-row
    layer's slice). Its starting weights are kept beside it (start_*: buffers, saved) for the pull toward its start (card 3f, stage S5).
    The hold weapons (lightning, the machine guns, plasma, the gauntlet) keep the old fire scores and version 2's fire add.

A network that holds these parts but loaded a file without them (a 3.0d or 3.0e league file in the learner's shape) plays as that file:
net.f30_on and part.v3_on False (set by policy_check.FILL from the file), nothing of this module is read."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_WEAPONS = 9
WEAPONS = ("rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun", "heavy machine gun",
           "gauntlet")                                       # (the game's order, game/game_base1_const.py WEAPONS: RL RG LG MG SG GL PG HMG G)
CLICK = (0, 1, 4, 5)                                         # (card 3c) the click weapons: rockets, rail, shotgun, grenades
HOLD = (2, 3, 6, 7, 8)                                       # the hold weapons: lightning, machine gun, plasma, heavy machine gun, gauntlet
FIRE_OUT = -1e4                                              # a forced-off frame's score of "fire" ("never": exp(-1e4) is 0 in float32)
HAND_O, HAND_D = 107, 10                                     # the weapon key's scores in the hands' 145 (torch_policy.HAND_O, HAND_D)
FIRE_O = 105                                                 # the fire output's two scores (hold, fire)
SIDE_PFX = "side."
SEED_SIDE, SEED_V3, SEED_TOWN = 3010, 3011, 3012             # (the new hidden layers' own streams: made without a draw from the caller's)
WIDTHS = dict(read=64, mem=256, efp=128, chooser=64)        # (ANSWERS 13: the builder's numbers)
CHOOSER_BOUND = 1.5                                          # (ex_3.0_3, card section 4) a new network's bound on the chooser's scores, either way
IN_HAND = "in hand"                                          # (the row's column that says the weapon in his hand, by name)
EFP_HIT = "the brain: a shot now would hit with the "         # (the block's places the every-frame part fills, by name: + the weapon)
# (stage S1b; card section 1 "his own block", F-13, G-09) HIS OWN FACTS, the table "town": columns of his flat inputs by name, in the
# words of the network's input list (list 30e's: a save's input_names). What each holds: SPEC.md, the group named (game/inputs_groups*.py)
_DEG16 = ("0.0", "22.5", "45.0", "67.5", "90.0", "112.5", "135.0", "157.5", "180.0", "202.5", "225.0", "247.5", "270.0", "292.5", "315.0",
          "337.5")
_DEG8 = ("0", "45", "90", "135", "180", "225", "270", "315")
TOWN = (
    # his body: velocity turned to his facing, on the ground, crouched; his speed over the ground and its direction against his view
    ("self", "velocity: forward"), ("self", "velocity: left"), ("self", "velocity: up"), ("self", "on the ground"), ("self", "crouched"),
    ("his movement", "his speed over the ground"), ("his movement", "the way he moves against his view: sin"),
    ("his movement", "the way he moves against his view: cos"), ("his movement", "speed gained in the last 100 ms"),
    # his hand (game_hand.HandState): the mouse's speed (mv), the view's final turn on the frame before (the hand's second stage, hb), the
    # mouse's place on the pad (its edges at -1 and 1: how far from an edge is 1 - |place|), the mouse lifted
    ("self", "mouse speed: turn"), ("self", "mouse speed: pitch"),
    ("weapon choice", "his view's final turn on the frame before: left-right"),
    ("weapon choice", "his view's final turn on the frame before: up-down"),
    ("own hands", "hand on the mouse pad"), ("own hands", "mouse in the air"),
    # the slide: the enemy's and his own part of the line's turn, his speed across and along the line, the time until he lands
    ("slide", "slide left-right: the enemy's part"), ("slide", "slide left-right: his own part"), ("slide", "slide up-down: the enemy's part"),
    ("slide", "slide up-down: his own part"), ("slide", "his sideways speed to the line"), ("slide", "his closing speed"),
    ("slide", "time until he lands"),
) + tuple(("b24h sight", "close wall distance at {} deg".format(d)) for d in _DEG16) + tuple(   # the sixteen close-wall rays
    ("floor", "drop at {} deg".format(d)) for d in _DEG8) + tuple(                                  # the floor drops at eight bearings
    ("hazards", "lava at {} deg, {} units".format(d, r)) for r in (96, 224) for d in _DEG8) + (     # lava or slime, two distances
    # the hitscan dodge facts: the enemy's aim passing him, his crossing of the enemy's line of fire, the damage he took, the lightning on him
    ("b20d dodge", "dodge: the enemy's aim passes him, sideways"), ("b20d dodge", "dodge: the enemy's aim passes him, up or down"),
    ("b20d dodge", "dodge: his crossing of the enemy's line of fire"), ("b20d dodge", "dodge: the crossing's change"),
    ("b20d dodge", "dodge: damage taken, short"), ("b20d dodge", "dodge: damage taken, long"),
    ("b20d dodge", "dodge: the enemy's lightning on him"),
    # the way's next step: the direction to the next point of the route to his target
    ("intention", "chosen way: next step forward"), ("intention", "chosen way: next step left"), ("intention", "chosen way: next step up"),
    # the fire finger: the frames until it can act, the fire button held
    ("b30c fingers", "fire finger: time until free"), ("b30c fingers", "fire button held"),
    # the weapon switch: seconds until he can fire (the refire or the switch left), the weapon keys' own hold left
    ("self", "weapon not ready"), ("b30c fingers", "weapon keys: time until free"),
)


# -------------------------------------------------------------------- the tables, by name
def game_names():
    """the tables' columns by name, as the game makes them now: {"row": 71 names, "erow": 23, "sit": 54}"""
    import enemy_rows as ER
    import situation as SI
    import weapon_rows as WR
    return dict(row=list(WR.TABLE_COLUMNS), erow=list(ER.COLUMNS), sit=list(SI.COLUMNS))


_CHECKED = {}


def check_names(tables):
    """(ex_3.0_2) the columns of each table the network reads, found by name among the game's (its config's "tables", in its order) ->
    {"row": [cols], "erow": [cols], "sit": [cols]} int64; a name the game does not make is refused. A network made on fewer columns (one
    made before ex_3.0_2's weapon-row columns: ex_3.0_1, 3.0g) reads exactly the columns, in the order, it was made on"""
    key = id(tables)
    hit = _CHECKED.get(key)
    if hit is not None and hit[0] is tables:
        return hit[1]
    g = game_names()
    out = {}
    for k in ("row", "erow", "sit"):
        ix = {nm: j for j, nm in enumerate(g[k])}
        miss = [nm for nm in tables[k] if nm not in ix]
        if miss:
            raise ValueError("the network's side table {} names columns the game does not make: {}".format(k, miss))
        if len(set(tables[k])) != len(tables[k]):
            raise ValueError("the network's side table {} names a column twice".format(k))
        out[k] = np.array([ix[nm] for nm in tables[k]], np.int64)
    if len(_CHECKED) > 64:
        _CHECKED.clear()
    _CHECKED[key] = (tables, out)
    return out


def _take(v, cols, width):
    """a table's values and known flags ([..., 2 x width]: the game's columns, then their flags) at the network's columns -> [..., 2 x
    len(cols)]"""
    if len(cols) == width and bool((cols == np.arange(width)).all()):
        return v
    return np.concatenate([v[..., cols], v[..., width + cols]], -1)


_TOWN_COLS = {}


def town_cols(x_names, names):
    """(S1b) the columns of his own facts `names` ([[group, name], ...]) in an input list x_names ([[group, name], ...], the save's
    input_names), found by name; a name not in the list is refused"""
    key = (id(x_names), tuple(tuple(x) for x in names))
    hit = _TOWN_COLS.get(key)
    if hit is not None and hit[0] is x_names:
        return hit[1]
    ix = {tuple(x): i for i, x in enumerate(x_names)}
    miss = [tuple(x) for x in names if tuple(x) not in ix]
    if miss:
        raise ValueError("his own facts name inputs the network's input list does not hold: {}".format(miss))
    cols = np.array([ix[tuple(x)] for x in names], np.int64)
    if len(_TOWN_COLS) > 64:                                 # (a caller that makes its name list anew each frame: the memo kept small)
        _TOWN_COLS.clear()
    _TOWN_COLS[key] = (x_names, cols)
    return cols


def town_table(x, x_names, names):
    """(S1b) his own facts as the network reads them: the columns `names` of the flat input vector x [n, inputs] (numpy, as the network
    is given it), by name in x_names, then their known flags (1) -> [n, 2 x len(names)] float32, rounded to half precision"""
    x = np.asarray(x, np.float32)
    cols = town_cols(x_names, names)
    if x.ndim != 2 or x.shape[1] != len(x_names):
        raise ValueError("his own facts are read from the flat input vector [n, {}]: given {}".format(len(x_names), x.shape))
    v = x[:, cols]
    return np.ascontiguousarray(np.concatenate([v, np.ones_like(v)], -1).astype(np.float16).astype(np.float32))


def pack(src, tables, seats=None, x=None, x_names=None):
    """the frame's tables as the network reads them, from the game (or any object holding the game's arrays wrows, wrows_add,
    wrows_known, erows, erows_known, sit, sit_known: the trainer's gathered copy), their names checked against `tables` (the network's
    config "tables") -> (trow [n, 9, 72], terow [n, 9, 46], tsit [n, 108]) float32 numpy, each rounded to half precision.
    (S1b) Where the tables hold "town" (a network made with his own facts) and x is given: (trow, terow, tsit, town [n, 152]), town made
    by town_table from x, the flat input vector of the same n seats as the network is given it (normalised), its columns found by name in
    x_names (the save's input_names). Without x, the three tables alone (what the draw reads of every seat's rows); a network that reads
    his own facts refuses to step on those (torch_policy step)"""
    cols = check_names(tables)
    need = ("wrows", "wrows_add", "wrows_known", "erows", "erows_known", "sit", "sit_known")
    miss = [k for k in need if getattr(src, k, None) is None]
    if miss:
        raise ValueError("a 3.0f network reads the side tables: the game made none of {} (its seats' SIDE_TABLES is off?)".format(miss))
    a = {k: np.asarray(getattr(src, k), np.float32) for k in need}
    if seats is not None:
        a = {k: v[seats] for k, v in a.items()}
    else:
        n = len(a["sit"])
        a = {k: v[:n] for k, v in a.items()}
    trow = _take(np.concatenate([a["wrows"], a["wrows_add"], a["wrows_known"]], -1), cols["row"], a["wrows"].shape[-1] + a["wrows_add"].shape[-1])
    terow = _take(np.concatenate([a["erows"], a["erows_known"]], -1), cols["erow"], a["erows"].shape[-1])
    tsit = _take(np.concatenate([a["sit"], a["sit_known"]], -1), cols["sit"], a["sit"].shape[-1])
    h = lambda v: np.ascontiguousarray(v.astype(np.float16).astype(np.float32))   # noqa: E731
    out = (h(trow), h(terow), h(tsit))
    if tables.get("town") is None or x is None:
        return out
    if x_names is None:
        raise ValueError("his own facts are taken by name: pack was given the input vector without its names")
    if len(x) != len(trow):
        raise ValueError("his own facts: the input vector has {} rows, the tables {}".format(len(x), len(trow)))
    return out + (town_table(x, x_names, tables["town"]),)


def config(btok, memory=512, input_names=None):
    """a new side part's config: the tables' names (the game's now; and (S1b) his own facts, TOWN, each refused if the network's input
    list input_names ([[group, name], ...], the save's) does not hold it), the widths (WIDTHS), the brain token's width it reads (btok),
    the memory's width"""
    if input_names is None:
        raise ValueError("a side part reads his own facts by name: config() needs the network's input list (input_names)")
    names = game_names()
    town_cols(input_names, TOWN)
    names["town"] = [list(x) for x in TOWN]
    sit = names["sit"]
    hit = [sit.index(EFP_HIT + w) for w in WEAPONS]
    return dict(tables=names, widths=dict(WIDTHS), btok=int(btok), memory=int(memory), efp_cols=dict(hit=hit),
                in_hand=names["row"].index(IN_HAND))


def n_parts(side_cfg):
    """the side features' parts of 64: his rows, the enemy's rows, the block, and (S1b) his own facts where the network has them"""
    return 4 if side_cfg["tables"].get("town") is not None else 3


def _lin0(i, o, bias=True):
    l_ = nn.Linear(i, o, bias=bias)
    nn.init.zeros_(l_.weight)
    if bias:
        nn.init.zeros_(l_.bias)
    return l_


class SidePart(nn.Module):
    """the side part (see the module's note): the every-frame part, the reading layers, the add to his memory's input"""

    def __init__(self, cfg):
        super().__init__()
        c = dict(cfg)
        self.cfg = c
        nr, ne, ns = 2 * len(c["tables"]["row"]), 2 * len(c["tables"]["erow"]), 2 * len(c["tables"]["sit"])
        self.n_row, self.n_erow, self.n_sit = nr, ne, ns
        W = c["widths"]
        self.n_feat = n_parts(c) * int(W["read"])
        self.n_town = 2 * len(c["tables"].get("town") or ())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED_SIDE)
            self.rows = nn.Linear(nr, int(W["read"]))        # his rows, one shared layer
            self.erows = nn.Linear(ne, int(W["read"]))       # the enemy's rows, one shared layer
            self.sit = nn.Linear(ns, int(W["read"]))         # the block
            self.efp_z = nn.Linear(int(c["memory"]) + int(c["btok"]) + ns, int(W["efp"]))   # the every-frame part: what all nine share
            self.efp_w = nn.Linear(nr + ne, int(W["efp"]), bias=False)                       # ... and each weapon's own rows
        if self.n_town:                                      # (S1b) his own facts' layer, from a stream of its own (the layers above as before)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED_TOWN)
                self.town = nn.Linear(self.n_town, int(W["read"]))
        self.efp_out = _lin0(int(W["efp"]), 1)
        self.mem = _lin0(self.n_feat, int(W["mem"]))
        self.hit = list(c["efp_cols"]["hit"])
        self.n_val = len(c["tables"]["sit"])

    def config(self):
        return dict(self.cfg)

    def efp(self, hprev, bt, trow, terow, tsit):
        """the every-frame part's answers [n, 9, 1] ("a shot now would hit", as a log-odds) from his memory before the frame and the brain's
        token (both read detached), the rows and the block"""
        zc = self.efp_z(torch.cat([hprev.detach(), bt.detach().to(hprev.dtype), tsit.to(hprev.dtype)], -1))
        pre = zc[..., None, :] + self.efp_w(torch.cat([trow, terow], -1).to(hprev.dtype))
        return self.efp_out(torch.tanh(pre))

    def fill(self, tsit, efp_r):
        """the block with the every-frame part's answers (efp_r [n, 9, 1], as read: detached, rounded to half precision) in their places:
        the hit as a chance, known 1"""
        p = torch.sigmoid(efp_r[..., 0])
        out = tsit.clone()
        ix_h = torch.as_tensor(self.hit, device=tsit.device)
        out[..., ix_h] = p.to(out.dtype)
        out[..., ix_h + self.n_val] = 1.0
        return out

    def features(self, trow, terow, tsit, town=None):
        """the side features sf [n, 256]: his rows' layer pooled, the enemy's rows' layer pooled, the block's layer, (S1b) his own facts'
        layer (town [n, 152]: pack's fourth table); [n, 192] for a part made before S1b, which is given no town"""
        if bool(self.n_town) != (town is not None):
            raise ValueError("a side part {} his own facts: given {}".format("reads" if self.n_town else "does not read",
                                                                            "none" if town is None else tuple(town.shape)))
        dt = self.rows.weight.dtype
        a = torch.tanh(self.rows(trow.to(dt))).mean(-2)
        b = torch.tanh(self.erows(terow.to(dt))).mean(-2)
        c = torch.tanh(self.sit(tsit.to(dt)))
        if town is None:
            return torch.cat([a, b, c], -1)
        return torch.cat([a, b, c, torch.tanh(self.town(town.to(dt)))], -1)


class V3Block(nn.Module):
    """the movement-and-aim part's version-3 block (see the module's note): the four reading layers, the chooser, the click trigger. Made
    with its reading layers and the chooser's last layer at zero, the click trigger zero too (make_v3 copies it from a network's pi and
    the part's fire); memory, hidden: the part's; row: the width of version 2's row (and after: its facts after the turn)"""

    def __init__(self, cfg, memory, hidden, n_row2, n_after, n_played, n_step):
        super().__init__()
        c = dict(cfg)
        self.cfg = c
        sw, rw, ew, ch = int(c["side"]), int(c["row"]), int(c["erow"]), int(c["chooser"])
        self.click_weapons = tuple(int(w) for w in c["click"])
        rd = sw + rw
        self.read_keys, self.read_aim = _lin0(rd, hidden[0]), _lin0(rd, hidden[1])
        self.read_hold, self.read_click = _lin0(rd, hidden[2]), _lin0(rd, hidden[2])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED_V3)
            self.ch_z = nn.Linear(memory, ch)                 # the chooser: his memory
            self.ch_w = nn.Linear(rw + ew + 1, ch, bias=False)   # ... each weapon's rows and its every-frame answer
        self.ch_read = _lin0(sw, ch)                          # ... the side features, through a layer at zero
        self.ch_out = _lin0(ch, 1)
        self.bound = None if c.get("chooser_bound") is None else float(c["chooser_bound"])   # (ex_3.0_3) the chooser's bound as it plays
        if self.bound is not None:                            # ... kept in the weights too, so a file played in another network's shape (a
            if not self.bound > 0.0:                          # league opponent's) brings its own (load_bound)
                raise ValueError("the chooser's bound is a number above 0, not {}".format(self.bound))
            self.register_buffer("ch_bound", torch.tensor(self.bound, dtype=torch.float32))
        self.click = nn.Module()                              # the click trigger: its two base scores and its fire add
        k_fire = memory + n_played + n_step
        self.click.base_w = nn.Parameter(torch.zeros(2, memory))
        self.click.base_b = nn.Parameter(torch.zeros(2))
        self.click.fire = nn.Sequential(nn.Linear(k_fire, hidden[2]), nn.Tanh(), nn.Linear(hidden[2], 1))
        for p_ in self.click.fire.parameters():
            nn.init.zeros_(p_)
        self.click.fire_in = nn.Parameter(torch.zeros(hidden[2], n_row2 + n_after))
        self.click.fire_w = nn.Parameter(torch.zeros(N_WEAPONS, 1, hidden[2] + n_row2 + n_after))
        self.click.fire_b = nn.Parameter(torch.zeros(N_WEAPONS, 1))
        for nm, p_ in list(self.click.named_parameters()):    # (card 3f) where it started: the pull toward its start (stage S5)
            self.click.register_buffer("start_" + nm.replace(".", "_"), p_.detach().clone())

    def config(self):
        return dict(self.cfg)

    def load_bound(self, sd):
        """(ex_3.0_3; policy_check.FILL) the chooser's bound is the file's own: its "move_aim.v3.ch_bound", none where the file holds none (a
        save made before it), whatever this network was made with"""
        b = sd.get("move_aim." + "v3.ch_bound")
        self.bound = None if b is None else float(b)

    def keep_start(self):
        """the click trigger's starting point made its weights as they are now (make_v3: after the copy)"""
        with torch.no_grad():
            for nm, p_ in self.click.named_parameters():
                getattr(self.click, "start_" + nm.replace(".", "_")).copy_(p_)

    def chooser(self, z, trow, terow, efp_r, sf):
        """[n, 9]: the chooser's score of each weapon (before its bound: chooser_bounded)"""
        dt = self.ch_z.weight.dtype
        pre = self.ch_z(z)[..., None, :] + self.ch_w(torch.cat([trow, terow, efp_r.detach()], -1).to(dt)) + self.ch_read(sf)[..., None, :]
        return self.ch_out(torch.tanh(pre)).squeeze(-1)


def config_v3(side_cfg):
    """a version-3 block's config from the network's side config: the widths it reads (sf, the row, the enemy's row), the chooser's width,
    the click weapons, (ex_3.0_3) the chooser's bound"""
    return dict(side=n_parts(side_cfg) * int(side_cfg["widths"]["read"]), row=2 * len(side_cfg["tables"]["row"]), erow=2 * len(side_cfg["tables"]["erow"]),
                chooser=int(side_cfg["widths"]["chooser"]), click=list(CLICK), chooser_bound=CHOOSER_BOUND)


# -------------------------------------------------------------------- the network's step and the learner's: one computation each
def click_base(part, h, lg_, pi):
    """the click trigger's two base scores [..., 2] from his memory h: its own layer (base_w, base_b) plus the rounding correction
    (lg_[105:107] - pi's two rows computed as a two-row layer), detached. While its weights equal pi's rows the two-row layers agree to the
    bit, so the base equals pi's fire scores to the bit (a layer of 2 rows does not round as the slice of a layer of 145 does); the
    correction is pi's own rounding difference and nothing else (a few millionths); the gradient reaches the click's weights only"""
    c = F.linear(h, part.v3.click.base_w, part.v3.click.base_b)
    d = F.linear(h, pi.weight[FIRE_O:FIRE_O + 2], pi.bias[FIRE_O:FIRE_O + 2])
    return c + (lg_[..., FIRE_O:FIRE_O + 2] - d).detach()


def click_base_start(part, h, lg_, pi):
    """the same at the click trigger's starting weights (its pull toward its start, card 3f)"""
    k = part.v3.click
    c = F.linear(h, k.start_base_w, k.start_base_b)
    d = F.linear(h, pi.weight[FIRE_O:FIRE_O + 2], pi.bias[FIRE_O:FIRE_O + 2])
    return c + (lg_[..., FIRE_O:FIRE_O + 2] - d).detach()


def held_of(side, trow):
    """[..., 9] float: 1 on the weapon in his hand (his row's "in hand", by name)"""
    return (trow[..., int(side.cfg["in_hand"])] > 0.5).to(trow.dtype)


def pickable(net, x):
    """(ex_3.0_3) [..., 9] bool: the weapons he can pick on a frame, by the weapon keys' own mask (torch_policy.wkey_usable on his inputs x as
    given: owned, with ammo); every weapon for a network that plays without the mask"""
    if net.wkey_rule is None:
        return torch.ones(x.shape[:-1] + (N_WEAPONS,), dtype=torch.bool, device=x.device)
    from teacher import torch_policy as TP
    return TP.wkey_usable(x, net.wkey_rule)


def chooser_centred(cs, usable):
    """(ex_3.0_3, card section 4) the chooser's scores cs [..., 9] less their mean over the weapons he can pick this frame (usable [..., 9]
    bool: pickable; none: as they are)"""
    m = usable.to(cs.dtype)
    return cs - (cs * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp(min=1.0)


def chooser_bounded(cs, usable, bound):
    """(ex_3.0_3, card section 4) the chooser's scores as they play: centred (chooser_centred), then bound x tanh(centred / bound): two
    weapons' adds are at most 2 x bound apart"""
    return bound * torch.tanh(chooser_centred(cs, usable) / bound)


def chooser_add(cs, held):
    """(3.0g H1) the chooser's add on the weapon key's ten scores [..., 10]: its score for the weapon in his hand (held [..., 9]) on "press
    nothing", each weapon's on its key"""
    return torch.cat([(cs * held.to(cs.dtype)).sum(-1, keepdim=True), cs], -1)


def weapon_scores(lg_, cs, held):
    """(card 3a; 3.0g G3) the weapon key's scores: the old ones (pi's, with the item picker's add) plus the chooser's (cs [..., 9]): its score
    for the weapon in his hand (held [..., 9]) on "press nothing" and on that weapon's key, each other weapon's on its key"""
    wk = lg_[..., HAND_O:HAND_O + HAND_D]
    add = chooser_add(cs, held).to(lg_.dtype)
    return torch.cat([lg_[..., :HAND_O], wk + add, lg_[..., HAND_O + HAND_D:]], -1)


def pi_scores(net, lg_, h):
    """(the network's step and the learner, one computation) pi's scores lg_ [..., 145] of his memory h as the side part plays them, and
    the click trigger's base scores [..., 2] (click_base). Before the item picker's adds -> (lg_, base)"""
    return lg_, click_base(net.move_aim, h, lg_, net.pi)


def weapon_key(net, lg_, h, trow, terow, efp_r, sf, x):
    """(the network's step and the learner, one computation) after the item picker's adds: the chooser's scores (its held weapon's on
    "press nothing" too) added to the old scores on the weapon key. x: his normalised inputs as given (pickable reads them). ->
    (lg_, the chooser's scores as added [..., 9] (bounded, or as they are for a network made without a bound), held [..., 9])"""
    cs = net.move_aim.v3.chooser(h, trow, terow, efp_r, sf)
    held = held_of(net.side, trow)
    b = net.move_aim.v3.bound
    if b is not None:
        cs = chooser_bounded(cs, pickable(net, x), b)
    return weapon_scores(lg_, cs, held), cs, held


def side_inputs(net, trow, terow, tsit, efp_r, town=None):
    """the side features sf and the block as read (the every-frame part's answers efp_r in their places): (sf, tsit filled). town: (S1b)
    his own facts (pack's fourth table), given where the network reads them"""
    ts = net.side.fill(tsit, efp_r)
    return net.side.features(trow, terow, ts, town), ts


def efp_read(efp):
    """what the network reads of the every-frame part's answers: detached, rounded to half precision (as stored)"""
    return efp.detach().half().to(efp.dtype)


def reader_input(sf, row_full):
    """a reading layer's input: [the side features, the full row (142) of the weapon that will be in his hand]"""
    return torch.cat([sf, row_full.to(sf.dtype)], -1)


# -------------------------------------------------------------------- the coupling of the body keys (card 3b)
def couple(x0, p0, p1, u):
    """the maximal coupling for an output of K values: x0 [n] drawn from p0 [n, K], u [n] a uniform each; -> x1 [n], an exact draw from
    p1: x0 kept with chance min(1, p1[x0] / p0[x0]) (u at or above 1 - that), else (u below it) a value of the residual max(p1 - p0, 0)
    picked by u rescaled. Where p1 equals p0 nothing moves. fire_couple (teacher/train/draw30.py) is its two-value case, kept in its own
    arithmetic so 3.0d's fire draws stay to the bit"""
    x0 = x0.long()
    a = p0.gather(-1, x0[:, None]).squeeze(-1)
    b = p1.gather(-1, x0[:, None]).squeeze(-1)
    s = (1.0 - b / a.clamp(min=1e-300)).clamp(min=0.0)
    move = u < s
    r = (p1 - p0).clamp(min=0.0)
    cum = r.cumsum(-1)
    tot = cum[:, -1:].clamp(min=1e-300)
    v = (u / s.clamp(min=1e-300)).clamp(max=1.0 - 1e-12)[:, None]
    x1 = (cum / tot <= v).sum(-1).clamp(max=p0.shape[-1] - 1)
    return torch.where(move, x1, x0)


# -------------------------------------------------------------------- making a 3.0f network from a 3.0d one
def make_v3(part, pi, side_cfg):
    """(BUILD.md S4: make_v3_from_v1) a version-3 movement-and-aim part made from a version-1 or -2 part `part` and the network's pi:
    version 2's row weights as the part has them (zero for version 1), the reading layers and the chooser's last layer zero, the click
    trigger an exact copy of pi's fire rows and of the part's fire head, its row weights and per-weapon fire layers; its start kept"""
    import weapon_rows as WR
    from teacher.train import move_aim as MA
    v = int(getattr(part, "version", 1))
    assert v in (1, 2), "make_v3 makes a version-3 part from a version-1 or -2 one, not {}".format(v)
    cfg = dict(part.config())
    cfg.update(version=3, row=list(WR.COLUMNS) if v == 1 else list(part.row),
               after=list(WR.AFTER_COLUMNS) if v == 1 else list(part.after_cols), v3=config_v3(side_cfg))
    new = MA.make(cfg)
    sd = {k: v_ for k, v_ in part.state_dict().items()}
    miss, extra = new.load_state_dict(sd, strict=False)
    assert not extra and all(k.startswith((MA.ROW_PFX, MA.V3_PFX)) for k in miss), (miss, extra)
    with torch.no_grad():
        if v == 1:
            for p_ in new.wrow.parameters():
                p_.zero_()
        k = new.v3.click
        k.base_w.copy_(pi.weight[FIRE_O:FIRE_O + 2])
        k.base_b.copy_(pi.bias[FIRE_O:FIRE_O + 2])
        k.fire.load_state_dict(new.fire.state_dict())
        k.fire_in.copy_(new.wrow.fire_in)
        k.fire_w.copy_(new.wrow.fire_w)
        k.fire_b.copy_(new.wrow.fire_b)
        for l_ in (new.v3.read_keys, new.v3.read_aim, new.v3.read_hold, new.v3.read_click, new.v3.ch_read, new.v3.ch_out):
            l_.weight.zero_()
            l_.bias.zero_()
    new.v3.keep_start()
    new.v3_on = True
    return new


def fill_v3(net):
    """(policy_check.FILL) a version-3 part loaded from a file without the version-3 block (3.0d's or 3.0e's): the block made as make_v3
    makes it from what was loaded (reading layers and the chooser's last layer zero, the click a copy), and the part plays as the file's
    own version (v3_on False: nothing of the block is read)"""
    part = net.move_aim
    with torch.no_grad():
        k = part.v3.click
        k.base_w.copy_(net.pi.weight[FIRE_O:FIRE_O + 2])
        k.base_b.copy_(net.pi.bias[FIRE_O:FIRE_O + 2])
        k.fire.load_state_dict(part.fire.state_dict())
        k.fire_in.copy_(part.wrow.fire_in)
        k.fire_w.copy_(part.wrow.fire_w)
        k.fire_b.copy_(part.wrow.fire_b)
        for l_ in (part.v3.read_keys, part.v3.read_aim, part.v3.read_hold, part.v3.read_click, part.v3.ch_read, part.v3.ch_out):
            l_.weight.zero_()
            l_.bias.zero_()
    part.v3.keep_start()
    part.v3_on = False


def fill_side(net, sd):
    """(policy_check.FILL) the side part where the file it loads may lack it: a file with it plays it (net.f30_on, the part's v3_on); a
    file without it (3.0d's, 3.0e's) has its adds zeroed and plays as itself (net.f30_on False). A file with only one of the side part and
    a version-3 movement-and-aim part is refused"""
    has_side = any(str(k).startswith(SIDE_PFX) for k in sd)
    from teacher.train import move_aim as MA
    has_v3 = any(str(k).startswith("move_aim." + MA.V3_PFX) for k in sd)
    if has_side != has_v3:
        raise ValueError("a 3.0f file holds both the side part and a version-3 movement-and-aim part, or neither: side {}, v3 {}".format(
            has_side, has_v3))
    net.f30_on = bool(has_side)
    if not has_side:
        with torch.no_grad():
            for l_ in (net.side.mem, net.side.efp_out):
                l_.weight.zero_()
                l_.bias.zero_()
    part = getattr(net, "move_aim", None)
    if part is not None and getattr(part, "v3", None) is not None:
        part.v3_on = bool(has_side)


def convert_30f(ck):
    """(for stage S6's start-save maker and the tests) a 3.0d-line save (list 30e, a version-1 part: 3.0d's end converted, as
    data/runs/start_30e_from_30d/control_30d_end.pt) made 3.0f-shaped: its "side" config (the game's tables by name, and his own facts by
    name in its input list), the side part's weights (the reading layers, his own facts' layer and the every-frame part's hidden layer from
    their own seeded streams; the add to his memory and the
    every-frame part's last layer zero), its part made version 3 (make_v3: every new weight zero, the click an exact copy), its
    player block's SIDE_TABLES on. Nothing else changes. -> the new checkpoint dict (the old one untouched)"""
    import copy
    from teacher.train import move_aim as MA
    new = copy.deepcopy({k: v for k, v in ck.items() if k != "model"})
    sd = {k: v.clone() for k, v in ck["model"].items()}
    scfg = config(int(ck["btoken"]["dim"]), input_names=ck["input_names"])   # (S1b: his own facts found by name in the save's list)
    side = SidePart(scfg)
    for k, v in side.state_dict().items():
        sd[SIDE_PFX + k] = v.clone()
    part = MA.load(dict(config=ck["move_aim"], state={k[len("move_aim."):]: v for k, v in ck["model"].items() if k.startswith("move_aim.")}))
    pi = nn.Linear(sd["pi.weight"].shape[1], sd["pi.weight"].shape[0])
    pi.load_state_dict({"weight": sd["pi.weight"], "bias": sd["pi.bias"]})
    p3 = make_v3(part, pi, scfg)
    for k in [k for k in sd if k.startswith("move_aim.")]:
        del sd[k]
    for k, v in p3.state_dict().items():
        sd["move_aim." + k] = v.clone()
    new["model"] = sd
    new["side"] = scfg
    new["move_aim"] = p3.config()
    pl = dict(new.get("player") or {})
    pl["SIDE_TABLES"] = True
    new["player"] = pl
    return new
