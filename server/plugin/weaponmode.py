"""One-weapon modes for the play-test server (owner, 2026-12-14: "!weapon <rockets|lg|rail> where on a given mode you have only
that weapon in your inventory with unlimited ammo"; "when weapon is used the weapons and ammo ON the map should disappear. There
is also an infinite ammo setting that should be used"; then, after trying it: "go back to the very first way you had the ammo
worked out, with the infinite ammo setting he thinks he doesnt have ANY ammo").

!weapon <rockets|lg|rail> puts every player in the game, Bobby included, on that one weapon:
- unlimited ammo: the weapon's ammo topped back up to AMMO whenever it is below (a plain count, so Bobby's ammo input reads
  as ammo; g_infiniteAmmo and the game's -1 marker read to him as none, the owner 2026-12-14);
- the weapon is the only one in the inventory: given at each spawn (after duelbot's warmup loadout) and again only when the
  inventory differs (nothing is written to a player on frames where it is already right);
- every weapon and ammo item on the map is removed (and weapons dropped by the dead), checked every second, so a new map
  loses them too.
!weapon off: the map's duel weapons and ammo put back (powerups.duel_layout), the
normal inventory from the next spawn. The mode stays across map changes until it is turned off. Load after duelbot.
"""
import importlib
import os
import sys
import time

import minqlx

try:
    _pu = importlib.import_module(__package__ + ".powerups")
except Exception:                                           # noqa: BLE001 - loaded outside the plugin package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _pu = importlib.import_module("powerups")

MODES = {                                                    # chat word -> (minqlx weapon key, weapon number)
    "rockets": ("rl", 5), "rl": ("rl", 5),
    "lg": ("lg", 6), "lightning": ("lg", 6),
    "rail": ("rg", 7), "rg": ("rg", 7),
}
AMMO = 100                                                   # the count the ammo is topped back up to
WEAPON_KEYS = ("g", "mg", "sg", "gl", "rl", "lg", "rg", "pg", "bfg", "gh", "ng", "pl", "cg", "hmg", "hands")


def map_item(cls):
    return cls.startswith("weapon_") or cls.startswith("ammo_")


class weaponmode(minqlx.Plugin):
    def __init__(self):
        self.add_command(("weapon", "weapons"), self.cmd_weapon, 0, usage="<rockets|lg|rail|off>")
        self.add_hook("frame", self.on_frame)
        self.add_hook("unload", self.on_unload)
        self.mode = None                                     # (key, number) or None
        self.alive = {}
        self.next_strip = 0.0

    def cmd_weapon(self, player, msg, channel):
        arg = msg[1].lower() if len(msg) > 1 else ""
        if arg in ("off", "none", "normal"):
            if self.mode is not None:
                self.turn_off()
            self.msg("^3{} turned the weapon mode off^7 (normal weapons from the next spawn).".format(player.clean_name))
            return minqlx.RET_STOP_ALL
        if arg not in MODES:
            cur = "off" if self.mode is None else self.mode[0]
            player.tell("Usage: ^6!weapon <rockets|lg|rail|off>^7 (now: {})".format(cur))
            return minqlx.RET_STOP_ALL
        self.mode = MODES[arg]
        self.strip_items()
        for p in self.players():
            self.enforce(p, spawn=True)
        self.msg("^3{} set the weapon mode: {} only, unlimited ammo, no weapons or ammo on the map.^7".format(player.clean_name, arg))
        return minqlx.RET_STOP_ALL

    def turn_off(self):
        self.mode = None
        try:
            _pu.duel_layout((minqlx.get_cvar("mapname") or "").lower())
        except Exception:                                    # noqa: BLE001
            minqlx.log_exception(self)

    def on_unload(self, plugin):
        if plugin == self.__class__.__name__ and self.mode is not None:
            self.turn_off()

    def on_frame(self):
        if self.mode is None:
            return
        now = time.time()
        if now >= self.next_strip:
            self.next_strip = now + 1.0
            self.strip_items()
        for p in self.players():
            self.enforce(p)

    def strip_items(self):
        try:
            for num, cls, *_ in minqlx.item_states()[1]:
                if map_item(cls):
                    minqlx.replace_items(int(num), 0)
        except Exception:                                    # noqa: BLE001
            minqlx.log_exception(self)

    def enforce(self, p, spawn=False):
        key, num = self.mode
        try:
            st = p.state
            up = st is not None and st.health > 0 and p.team in ("red", "blue", "free")
            was = self.alive.get(p.id, False)
            self.alive[p.id] = up
            if not up:
                return
            spawn = spawn or not was
            own = st.weapons
            if not getattr(own, key) or any(getattr(own, k) for k in WEAPON_KEYS if k != key):
                p.weapons(reset=True, **{key: True})
                spawn = True
            if getattr(st.ammo, key) < AMMO:
                p.ammo(**{key: AMMO})
            if spawn and int(st.weapon) != num:
                p.weapon(num)
        except Exception:                                    # noqa: BLE001 - a player leaving mid-frame
            pass
