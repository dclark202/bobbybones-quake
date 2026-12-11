"""(3.0e, cards 7, 11, 13, 14) What he needs to choose a weapon, given explicitly: the enemy inside the lightning gun's reach, the enemy's
believed health and armor, the seconds until each of the rocket launcher, the railgun and the lightning gun could fire if he chose it
now, whether a rail or a direct rocket would kill the enemy's believed stack, and the turn his hand gave his view on this frame.
Declared by name below in the form of game/inputs_declared.py (the group "weapon choice", after "slide"), made by
`GameWeaponChoicePart._in_weapon_choice`, the group's function in the form every group has (a method of the game taking the frame's record).

Every one is his own sense or his own state:
- the reach reads the enemy's place as the enemy group has it while he has him noticed in view (F.known, as old as his reaction time,
  with the sight error), else his belief of the enemy's place (F.belief: the brain's or the rule's, as the belief's own inputs read it);
  0 when he believes nothing of him;
- the believed health and armor are the game's own belief of the enemy's stack (game_senses_hunt._es_*: the spawn's known stack, the
  damage he dealt, the pain sounds he heard, the pickups he saw or heard, the tick above 100, the drift while unseen; never the truth),
  as old as his reaction time, as the group "enemy stack" gives its pin's age; the two kill inputs read the same numbers through the
  game's own armor rule (_damage: the armor takes ARMOR_ABSORB of a hit, rounded up, while it lasts);
- the seconds until a weapon could fire are his own weapon's clocks (cool: until the weapon in his hand can fire; fire_cd: the reload
  left from his last shot, which a switch waits out before its own SWITCH; game_hand._step_keys_mouse_and_weapon);
- the hand's turn is what moved his view on this frame (game_hand: after the hand's second stage, its noise and the mouse pad), his
  own hand, given at once as the first stage's turn is (the group "self", "mouse speed")."""
import numpy as np

try:                                                         # (the declarations' own form; inputs_declared is the game's module)
    from input_kinds import Input, Group
except ImportError:                                          # pragma: no cover
    from game.input_kinds import Input, Group

LG_REACH = 768.0                                             # the lightning gun's reach (the game's W_RANGE[LG]) [units]
STACK_SCALE = 200.0                                          # health and armor / 200, as his own
READY_CAP = 2.0                                              # seconds: the clocks / 2, clipped at 1 (1: not usable now)
TURN_SCALE = 30.0                                            # degrees a frame / 30, as the first stage's turn ("mouse speed")

_READY = ("seconds until he can fire it if he chooses it now: with it in his hand, the time until it can fire (the reload from his last "
          "shot, or a switch to it not yet done); else the time a switch to it would take (the reload left on the weapon in his hand, "
          "then the switch's 0.425 s; game_hand: cool = max(cool, the last shot's reload + SWITCH)); / 2 s, clipped at 1; 1 when he does "
          "not own it or has no ammo for it")
_KILL = ("by his belief of the enemy's health and armor (the two inputs above, as old as his reaction time) and the game's armor rule "
         "(the armor takes 0.66 of a hit, rounded up, while it lasts; the rest comes off the health): 1 when the health left would be 0 "
         "or less; 0 in a round alone on the map")
GROUP = Group('weapon choice', "what he needs to choose a weapon: the enemy in the lightning gun's reach, his believed stack, how soon "
              "each big weapon could fire, whether a rail or a rocket would kill him, his hand's turn this frame, whether the lightning gun exists for "
              "him", '_in_weapon_choice', False, (
                  Input('the enemy within the lightning gun\'s reach',
                        "1 when the enemy's place is within 768 units of his eyes (the lightning gun's reach): the place he sees him at "
                        "while he has him noticed in view (the enemy group's, as old as his reaction time), else the place he believes "
                        "him at; 0 when he believes nothing of him, or in a round alone on the map", 'flag', '0 or 1', 'sight', False,
                        0.410684, 0.491958),
                  Input("the enemy's believed health",
                        "his belief of the enemy's health (the game's: the spawn's 125, the damage he dealt, the pain sounds he heard, the "
                        "health he saw or heard the enemy take, the tick above 100, the drift toward the unseen average while unseen) / "
                        "200, as old as his reaction time; 0 in a round alone on the map", 'health / 200', '0 to 1', 'memory', False,
                        0.499598, 0.189585),
                  Input("the enemy's believed armor",
                        "his belief of the enemy's armor (the same belief: the armor he saw or heard taken, the armor's share of the damage "
                        "he dealt) / 200, as old as his reaction time; 0 in a round alone on the map", 'armor / 200', '0 to 1', 'memory',
                        False, 0.155843, 0.164589),
                  Input('rocket launcher: seconds until it could fire', _READY, 'seconds / 2', '0 to 1', 'own state', False, 0.493509, 0.435741),
                  Input('railgun: seconds until it could fire', _READY, 'seconds / 2', '0 to 1', 'own state', False, 0.886054, 0.279864),
                  Input('lightning gun: seconds until it could fire', _READY, 'seconds / 2', '0 to 1', 'own state', False, 0.580611, 0.484982),
                  Input('a rail would kill him', "a rail's hit (80) " + _KILL, 'flag', '0 or 1', 'memory', False, 0.150758, 0.357813),
                  Input('a direct rocket would kill him', "a direct rocket's hit (100) " + _KILL, 'flag', '0 or 1', 'memory', False,
                        0.252079, 0.434206),
                  Input('his view\'s turn: left-right',
                        "the turn his view took on this frame, left-right (left +), as his hand moved it after its second stage (the "
                        "hand's inertia toward the mouse's speed), its noise and the mouse pad (game_hand: what turned his view); 0 while "
                        "he waits to respawn; degrees a frame / 30, not clipped", 'degrees per frame / 30', 'not clipped', 'own state',
                        False, 0.00222346, 0.142534),
                  Input('his view\'s turn: up-down',
                        "the same, up-down (Quake's sign: + = down)", 'degrees per frame / 30', 'not clipped', 'own state', False,
                        0.000141742, 0.0314109),
                  Input('nearest lightning gun: exists',
                        "1 when the map has a lightning gun and it exists for him; 0 on a map without one, for a seat whose LG_PG_IN_GAME "
                        "is off and in a round without lightning and plasma (game/lgpg.py; as the other slots' 'exists', game_inputs."
                        "_item_blocks, which the lightning gun's slot has not)", 'flag', '0 or 1', 'map knowledge', False, 0.588232, 0.492154),
              ))


def would_kill(health, armor, dmg, armor_absorb):
    """[n] bool: a hit of dmg points kills a player of this health and armor by the game's armor rule (the armor takes ceil(absorb x dmg)
    while it lasts, the rest comes off the health)"""
    armor_took = np.minimum(armor, np.ceil(armor_absorb * dmg))
    return health - (dmg - armor_took) <= 0.0


def ready_seconds(weapon_in_hand, cool, fire_cd, has, ammo, weapons, switch):
    """[n, len(weapons)] seconds until each weapon of `weapons` could fire if he chose it now (see _READY); inf where he does not own it
    or has no ammo for it"""
    n = len(cool)
    out = np.empty((n, len(weapons)), np.float64)
    for j, w in enumerate(weapons):
        usable = np.asarray(has[:n, w], bool) & (np.asarray(ammo[:n, w]) >= 1.0)
        t = np.where(np.asarray(weapon_in_hand[:n]) == w, cool, np.maximum(cool, np.asarray(fire_cd[:n], np.float64) + switch))
        out[:, j] = np.where(usable, t, np.inf)
    return out


class GameWeaponChoicePart:
    """the group 'weapon choice' (see the module's note)"""

    def _in_weapon_choice(self, F):
        from game_base3 import ARMOR_ABSORB, MOVE, RG, RL, LG, SWITCH, W_DMG, W_RANGE
        assert float(W_RANGE[LG]) == LG_REACH, "the lightning gun's reach is the game's"
        n_seats = self.n
        out = np.zeros((n_seats, len(GROUP.inputs)), np.float32)
        seats = np.arange(n_seats)
        group = seats // (self._others_arr().shape[1] + 1)
        alone = self.kind[group] == MOVE
        # the reach: the seen place, else the believed place
        visible = np.asarray(F.visible, bool)[:n_seats]
        bel, bel_ok = F.belief["bel"], np.asarray(F.belief["bel_ok"], bool)[:n_seats]
        place = np.where(visible[:, None], F.known[:n_seats], bel[:n_seats])
        known = (visible | bel_ok) & ~alone
        dist = np.linalg.norm(np.asarray(place, np.float64) - np.asarray(F.eye[:n_seats], np.float64), axis=1)
        out[:, 0] = (known & (dist <= LG_REACH)).astype(np.float32)
        # the believed stack, as old as his reaction time (the enemy stack group has brought the belief up to this frame)
        enemy_slot = self._slot(F.enemy)
        stack = np.stack([self.es_h[seats, enemy_slot], self.es_a[seats, enemy_slot]], 1).astype(np.float32)
        stack = self._evd("es_stack", stack)
        stack[alone] = 0.0
        health, armor = stack[:, 0].astype(np.float64), stack[:, 1].astype(np.float64)
        out[:, 1] = health / STACK_SCALE
        out[:, 2] = armor / STACK_SCALE
        # how soon each big weapon could fire
        secs = ready_seconds(self.weapon, np.asarray(self.cool[:n_seats], np.float64), self.fire_cd, self.has, self.ammo, (RL, RG, LG),
                             float(SWITCH))
        out[:, 3:6] = np.minimum(np.where(np.isfinite(secs), secs, READY_CAP) / READY_CAP, 1.0)
        # a rail, a direct rocket: would either kill him
        out[:, 6] = would_kill(health, armor, float(W_DMG[RG]), float(ARMOR_ABSORB)) & ~alone     # (80)
        out[:, 7] = would_kill(health, armor, float(W_DMG[RL]), float(ARMOR_ABSORB)) & ~alone     # (100)
        # the turn his view took on this frame
        turn = getattr(self, "view_turn", None)
        if turn is not None:
            out[:, 8:10] = np.asarray(turn[:n_seats], np.float32) / TURN_SCALE
        # the lightning gun exists for him (owner 12-11: "we just need to null the weapon")
        from game_base3 import SLOTS
        out[:, 10] = float(len(self.slot_items[SLOTS.index("LG")]) > 0) * ~self.lgpg_off()[:n_seats]
        return out

