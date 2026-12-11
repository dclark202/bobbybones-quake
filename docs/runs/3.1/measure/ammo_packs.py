"""(W-109, B-20) The ammo entities of the ten duel maps, and the ammo items of the pros' duel demos. Feeds the decision: are
`ammo_pack` entities part of a Quake Live duel (put them in the game, or keep them out), and do the per-weapon boxes match?

    python docs/runs/3.1/measure/ammo_packs.py bsp                      every ammo entity of every map, its keys, placed or not, why
    python docs/runs/3.1/measure/ammo_packs.py demos [--per 12]          the pros' duel demos (first repository's demo folder, read only):
                                                                         item entities on the map, pickups by item kind, the server's
                                                                         settings (game type, factory, ammo cvars when the demo has them)

Writes docs/runs/3.1/measure/ammo_packs.json (both parts) and prints a log. Read only everywhere; the demos are parsed into a temporary
folder of the scratch area; below-normal priority, children with no window, at most 2 at a time.
"""
import collections
import glob
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(HERE, "ammo_packs.json")
MAPS = ("aerowalk", "battleforged", "bloodrun", "campgrounds", "cure", "furiousheights", "hektik", "lostworld", "sinister", "toxicity")
BB = os.path.join(os.path.dirname(ROOT), "BobbyBones")   # the first repository, beside this one
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW = 0x00004000

if os.name == "nt":
    import ctypes
    k32 = ctypes.WinDLL("kernel32")
    k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


def load_out():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


# ------------------------------------------------------------------------------------------------------------- the maps
def raw_entities(bsp):
    """an independent reading: the BSP header's lump 0 (entities), parsed with a regex of its own"""
    b = open(bsp, "rb").read()
    assert b[:4] == b"IBSP", bsp
    off, ln = struct.unpack_from("<ii", b, 8)
    text = b[off:off + ln].decode("latin-1")
    out = []
    for block in re.findall(r"\{([^{}]*)\}", text):
        out.append(dict(re.findall(r'"([^"]*)"\s+"([^"]*)"', block)))
    return out


def bsp_part():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    import qsim
    import game_base3_instr as I
    res = {}
    for m in MAPS:
        bsp = settings.repo("data/maps/{}.bsp".format(m))
        raw = raw_entities(bsp)
        w = qsim.World(bsp, n=1)
        kept_ids = set()
        game_all = qsim.parse_entities(w.lib.qsim_entity_string().decode("latin1"))
        # the game's filter (qsim.py World.__init__) applied entity by entity, so each dropped one carries its reason
        rows = []
        assert len(game_all) == len(raw), (m, len(game_all), len(raw))
        for e, r in zip(game_all, raw):
            cls = e.get("classname", "")
            if not cls.startswith("ammo_"):
                continue
            why = []
            if "duel" in e.get("not_gametype", ""):
                why.append("not_gametype holds duel (qsim.py:172)")
            if "gametype" in e and "duel" not in e["gametype"]:
                why.append("gametype lacks duel (qsim.py:173)")
            if e.get("notfree", "0").strip() not in ("", "0"):
                why.append("notfree (qsim.py:174)")
            in_world = not why
            in_defs = cls in I.ITEM_DEFS
            if in_world and not in_defs:
                why.append("kind deleted from ITEM_DEFS (game_base3_instr.py:314)" if cls == "ammo_pack" else "kind not in ITEM_DEFS")
            keys = {k: v for k, v in r.items() if k not in ("classname",)}
            rows.append(dict(cls=cls, keys=keys, placed=in_world and in_defs, why=why))
        # the world's own list, as a cross-check of the replicated filter
        w_ammo = collections.Counter(e["classname"] for e in w.entities if e.get("classname", "").startswith("ammo_"))
        mine = collections.Counter(r_["cls"] for r_ in rows if not [x for x in r_["why"] if "ITEM_DEFS" not in x])
        assert w_ammo == mine, (m, w_ammo, mine)
        # every other item near each pack (what stands beside it)
        items = [r for r in raw if r.get("classname", "").startswith(("ammo_", "weapon_", "item_")) and "origin" in r]
        for r_ in rows:
            if "origin" not in r_["keys"]:
                continue
            p = [float(v) for v in r_["keys"]["origin"].split()]
            near = []
            for o in items:
                q = [float(v) for v in o["origin"].split()]
                d = sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5
                if 0 < d < 96 or (d == 0 and o.get("classname") != r_["cls"]):
                    near.append([o["classname"], round(d), o.get("gametype", ""), o.get("not_gametype", "")])
            r_["near_96"] = near
        res[m] = rows
        print("== {}: {} ammo entities".format(m, len(rows)))
        for r_ in rows:
            print("  {:16s} placed={} keys={} why={} near={}".format(r_["cls"], int(r_["placed"]), r_["keys"], r_["why"], r_.get("near_96")))
    o = load_out()
    o["bsp"] = res
    json.dump(o, open(OUT, "w"), indent=1)


# ------------------------------------------------------------------------------------------------------------- the demos
def demo_root():
    return open(os.path.join(BB, "data", "demo_root.txt")).read().strip()


def pick(files, n):
    """n demos spread evenly over the sorted names, newest protocol first in the share: half dm_91, the rest of the others"""
    by = collections.defaultdict(list)
    for f in sorted(files):
        by[os.path.splitext(f)[1]].append(f)
    out = []
    for ext, fs in sorted(by.items(), reverse=True):
        k = min(len(fs), max(1, n // len(by)))
        step = len(fs) / k
        out += [fs[int(i * step)] for i in range(k)]
    return out


def serverinfo(E):
    cs = E.get("gamestates") or []
    s = None
    for g in cs if isinstance(cs, list) else []:
        if isinstance(g, dict):
            s = (g.get("configstrings") or g.get("cs") or {}).get("0") or s
    return s


def one_demo(path, tmp):
    import numpy as np
    sys.path.insert(0, os.path.join(BB, "tools", "demodump"))
    sys.path.insert(0, os.path.join(BB, "sim"))
    import demo_reader as D
    import events_reader as R
    name = os.path.basename(path)
    d_ = tempfile.mkdtemp(dir=tmp)
    b, js, ev = (os.path.join(d_, x) for x in ("d.bin", "d.json", "d.events.json"))
    exe = os.path.join(BB, "tools", "demodump", "demodump.exe")
    try:
        subprocess.run([exe, path, b, js, ev], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300,
                       creationflags=NOWIN | BELOW)
    except subprocess.TimeoutExpired:
        return dict(demo=name, error="timeout")
    if not (os.path.exists(b) and os.path.exists(ev)):
        return dict(demo=name, error="no output")
    E = R.load(ev)
    inv = {v: k for k, v in E["item_ids"].items()}
    # the server's settings: the ServerInfo config string at its every setting
    sinfo = [s for _, s in R.config_string(E, "ServerInfo")]
    kv = {}
    if sinfo:
        parts = sinfo[-1].split("\\")[1:]
        kv = {parts[i].lower(): parts[i + 1] for i in range(0, len(parts) - 1, 2)}
    want = {k: kv.get(k) for k in ("g_gametype", "g_factory", "g_factorytitle", "ruleset", "g_ammopack", "g_ammorespawn", "mapname",
                                    "g_weaponrespawn", "gt_format", "version", "sv_hostname") if k in kv}
    want.pop("sv_hostname", None)
    flags = [s for _, s in R.config_string(E, "ItemFlags")]
    # the item entities that stand still (map items): entity number -> item kind
    d = D.load(b)
    ents = {}
    for its in d["items"]:
        for r in its:
            k = int(r[0])
            nm = inv.get(int(r[1]), "?")
            e = ents.setdefault(k, dict(nm=nm, pos=tuple(np.round(r[2:5], 0).tolist()), moved=False))
            if nm != e["nm"] or max(abs(a - b_) for a, b_ in zip(e["pos"], np.round(r[2:5], 0).tolist())) > 1.0:
                e["moved"] = True
    on_map = collections.Counter(e["nm"] for e in ents.values() if not e["moved"])
    # pickups: ItemPickup events (on the player who took it), by item
    c = E["c"]
    pk = R.rows(E, "ItemPickup")
    picks = collections.Counter(inv.get(int(x), "?") for x in pk[:, c["eventParm"]]) if len(pk) else collections.Counter()
    gpk = R.rows(E, "GlobalItemPickup")
    gpicks = collections.Counter(inv.get(int(x), "?") for x in gpk[:, c["eventParm"]]) if len(gpk) else collections.Counter()
    pack_flag = None
    if flags and "AmmoPack" in E["item_ids"]:
        f = flags[-1]
        i = E["item_ids"]["AmmoPack"]
        pack_flag = f[i] if i < len(f) else None
    for p in (b, js, ev):
        if os.path.exists(p):
            os.remove(p)
    return dict(demo=name, server=want, item_flags=flags[-1] if flags else None, pack_flag=pack_flag,
                on_map={k: v for k, v in on_map.items() if k.startswith("Ammo")},
                pos_packs=[e["pos"] for e in ents.values() if e["nm"] == "AmmoPack" and not e["moved"]],
                picks={k: v for k, v in picks.items() if k.startswith("Ammo")},
                gpicks={k: v for k, v in gpicks.items() if k.startswith("Ammo")},
                n_items=len(ents))


def demos_part(per):
    root = os.path.join(demo_root(), "demos")
    tmp = tempfile.mkdtemp(prefix="ammo_packs_", dir=os.environ.get("AMMO_TMP") or None)
    jobs = []
    for m in MAPS:
        fs = [os.path.join(root, m, f) for f in os.listdir(os.path.join(root, m)) if f.endswith((".dm_73", ".dm_90", ".dm_91"))]
        jobs += [(m, f) for f in pick(fs, per)]
    res = collections.defaultdict(list)
    with ThreadPoolExecutor(2) as ex:
        futs = [(m, ex.submit(one_demo, f, tmp)) for m, f in jobs]
        for m, fu in futs:
            try:
                r = fu.result()
            except Exception as e:                       # noqa: BLE001
                r = dict(error=repr(e))
            res[m].append(r)
            print(m, json.dumps(r)[:400], flush=True)
    o = load_out()
    o["demos"] = res
    json.dump(o, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "bsp":
        bsp_part()
    else:
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 12
        demos_part(per)
