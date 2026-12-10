# License of the released networks and game data

The trained networks published as assets of this repository's GitHub Releases (the `.pt` saves, e.g. in `bobbybones-3.0d.zip`;
the earlier releases' `policy*.npz` and `legs.npz`) and the game data released with them (`bobbybones-game-data.zip`: the walking
maps, their tables and the files measured from games; earlier, `nav_<map>_sim.json` and `cells_<map>.npy`) are licensed under the
**Creative Commons Attribution 4.0 International License (CC BY 4.0)**: <https://creativecommons.org/licenses/by/4.0/>.

You may use, share, modify and train them further, for any purpose, as long as you give credit.

## How to credit

> BobbyBones by Duncan Clark (github.com/dclark202/bobbybones-quake)

Name the version you used (for example "BobbyBones 3.0d"), link the repository, and say if you changed or retrained the network.

## The code

The code in this repository is under the GPL-3.0 (see `LICENSE`), as the bundled minqlx (`server/minqlx/`) and ioquake3
(`game/engine/q3/`, GPL-2.0 or later) code require. The game's own map files (`.bsp`) are id Software's and are not included:
`tools/setup/maps.py` copies them from your own Quake Live install.
