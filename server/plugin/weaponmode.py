"""One-weapon modes for the play-test server (owner, 2026-12-14: "!weapon <rockets|lg|rail> where on a given mode you have only
that weapon in your inventory with unlimited ammo").

!weapon <rockets|lg|rail> puts every player in the game, Bobby included, on that one weapon: it is the only one in the inventory,
held, and its ammo is topped up every frame (a fixed count, not the game's -1 "infinite", so Bobby's ammo input stays a plain
number). Weapons picked up on the map are taken away again on the next frame. !weapon off gives the normal game back from the
next spawn. The mode stays across map changes until it is turned off. Load after duelbot (its warmup loadout at a spawn is then
overwritten in the same frame).
"""
import minqlx

MODES = {                                                    # chat word -> (minqlx weapon key, weapon number)
    "rockets": ("rl", 5), "rl": ("rl", 5),
    "lg": ("lg", 6), "lightning": ("lg", 6),
    "rail": ("rg", 7), "rg": ("rg", 7),
}
AMMO = 100                                                   # the count every frame tops the ammo back up to
WEAPON_KEYS = ("g", "mg", "sg", "gl", "rl", "lg", "rg", "pg", "bfg", "gh", "ng", "pl", "cg", "hmg", "hands")


class weaponmode(minqlx.Plugin):
    def __init__(self):
        self.add_command(("weapon", "weapons"), self.cmd_weapon, 0, usage="<rockets|lg|rail|off>")
        self.add_hook("frame", self.on_frame)
        self.mode = None                                     # (key, number) or None

    def cmd_weapon(self, player, msg, channel):
        arg = msg[1].lower() if len(msg) > 1 else ""
        if arg in ("off", "none", "normal"):
            self.mode = None
            self.msg("^3{} turned the weapon mode off^7 (normal weapons from the next spawn).".format(player.clean_name))
            return minqlx.RET_STOP_ALL
        if arg not in MODES:
            cur = "off" if self.mode is None else self.mode[0]
            player.tell("Usage: ^6!weapon <rockets|lg|rail|off>^7 (now: {})".format(cur))
            return minqlx.RET_STOP_ALL
        self.mode = MODES[arg]
        self.msg("^3{} set the weapon mode: {} only, unlimited ammo.^7".format(player.clean_name, arg))
        for p in self.players():
            self.enforce(p, force=True)
        return minqlx.RET_STOP_ALL

    def on_frame(self):
        if self.mode is None:
            return
        for p in self.players():
            self.enforce(p)

    def enforce(self, p, force=False):
        key, num = self.mode
        try:
            st = p.state
            if st is None or st.health <= 0 or p.team not in ("red", "blue", "free"):
                return
            own = st.weapons
            if force or not getattr(own, key) or any(getattr(own, k) for k in WEAPON_KEYS if k != key):
                p.weapons(reset=True, **{key: True})
            if getattr(st.ammo, key) < AMMO:
                p.ammo(**{key: AMMO})
            if int(st.weapon) != num:
                p.weapon(num)
        except Exception:                                    # noqa: BLE001 - a player leaving mid-frame
            pass
