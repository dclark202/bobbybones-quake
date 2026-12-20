"""The public leaderboard's names do what they say (CLAUDE.md rule 8), on a small board made here (no server, no network).
Feeds the decision: may tools/board/ and server/plugin/ratings.py go to the Chicago server (private/board/install.sh) as the
library its sync and publish run?

    python -m tests.board.test_board            (or pytest tests/board)

  version_of       every run name the public board has held maps to the name the owner gave it (2026-12-09): v0.2 ... v0.6.0
                   keep their "v", duel_gru_b1_1a -> b1.1, duel_gru_b1_2d -> b1.2d, duel_gru_1_6a -> 1.6a, duel_gru_2_2e -> 2.2e,
                   duel_gru_3_0d -> 3.0d (and "v3.0d", as a line may carry it, -> 3.0d); a stored name passes through unchanged
                   (idempotent), and no name it returns holds "duel_gru_"
  line_version     a frag or duel line's version: its "version" under version_of, else its run's
  the site         a board merged from two servers' files (the US server's, and the closed EU server's last copy), with lines
                   that carry the run's name as their version (as the servers wrote them before 2026-12-09) and new 3.0d lines
                   without "aim": the leaderboard, the history, every game page, the people's pages and Bobby's page show
                   2.2e / 1.6a / 3.0d and never duel_gru_ or a run's underscored name; a game without an aim level shows "–"
                   in the history and no aim level on its page; the wording names the US server and the EU server as closed
  baked rows       a history and a board written by the old code (ver "duel_gru_2_2e", a record keyed by the run's name) show
                   2.2e and add the records under it
  no aim           a history row with no "aim" key at all renders every page
  a side version   (owner 2026-12-19, W-234: "no elo change means no elo change for either bobby or the human") the same board
                   with games and frags against 3.0-rg (ex_3.0_2, ratings.SIDE) added, played last, by a person of the board and by
                   one who played nothing else: every row of the table (rating, RD, frags, games and counts) equal to the board
                   without them, no row for bobby:ex_3.0_2 or the new person, the ranks equal, the people's counts and the record
                   "all" equal, 3.0-rg's record apart; board["bobby"] is 3.0d's; the front page's Bobby section, his row and the
                   chart are 3.0d's, no 3.0-rg on the chart; every 3.0-rg game is in the history, linked to its own page, marked
                   not rated (no rating of Bobby's, the person's unchanged), and on the person's page; Bobby's page has none of
                   them; a stale bobby:ex_3.0_2 row in the last board (as the live server's table held it before) is gone
  names apart      delta, seen only against 3.0-rg, is named by the server's names-only record (ratings.Table.note_name in its
                   ratings.json, as the plugin writes it), never by a rating row: board.json carries the record ("names") and
                   keeps it at the next merge without it in any ratings.json; delta's history rows carry the name and link the
                   page; the page lists the 3.0-rg games, linked, "Not rated", with no rating chart; nothing rated changes; after
                   !anonymous delta is Anonymous in the history and has no page
"""
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "board"))
import board_merge as BM  # noqa: E402  (it puts server/plugin/ on the path for ratings.py, as on the server's lib/)
import ratings as R  # noqa: E402
import board_games as BG  # noqa: E402
import board_page as BP  # noqa: E402

NAMES = {
    "duel_gru_v0_2": "v0.2", "duel_gru_v0_3": "v0.3", "duel_gru_v0_3_1b": "v0.3.1", "duel_gru_v0_3_4": "v0.3.4",
    "duel_gru_v0_3_6": "v0.3.6", "duel_gru_v0_3_10": "v0.3.10", "duel_gru_v0_4_1": "v0.4.1", "duel_gru_v0_4_2": "v0.4.2",
    "duel_gru_v0_6_0": "v0.6.0", "duel_gru_v15c": "v0.1",
    "duel_gru_b1_1a": "b1.1", "duel_gru_b1_2d": "b1.2d", "duel_gru_1_6a": "1.6a", "duel_gru_2_2e": "2.2e", "duel_gru_3_0d": "3.0d",
    "v3.0d": "3.0d", "2_2e": "2.2e", "b1_1a": "b1.1", "duel_gru_v14end": "v14end", "": "",
}
# a run's name left in a page: duel_gru_, or an underscored version (2_2e, b1_1a, v0_3_1)
LEAK = re.compile(r"duel_gru_|(?<![\w.])(?:b?\d+_\d+[a-z]|v\d+(?:_\d+)+)(?![\w])")


def test_version_of():
    bad = []
    for run, want in NAMES.items():
        got = R.version_of(run)
        again = R.version_of(got)
        if got != want or again != got or "duel_gru_" in got:
            bad.append((run, want, got, again))
    for shown in ("v0.2", "v0.3.1", "v0.6.0", "v0.1", "b1.1", "b1.2d", "1.6a", "2.2e", "3.0d"):
        if R.version_of(shown) != shown:
            bad.append((shown, shown, R.version_of(shown), None))
    if R.label("duel_gru_2_2e") != "2.2e":
        bad.append(("label", "2.2e", R.label("duel_gru_2_2e"), None))
    assert not bad, bad
    print("version_of: {} run names and 9 shown names map right and pass through unchanged".format(len(NAMES)))


def test_line_version():
    cases = [(dict(net="duel_gru_2_2e", version="duel_gru_2_2e"), "2.2e"), (dict(net="duel_gru_1_6a"), "1.6a"),
             (dict(net="duel_gru_1_6a", version=""), "1.6a"), (dict(net="duel_gru_3_0d", version="v3.0d"), "3.0d"),
             (dict(net="duel_gru_3_0d", version="3.0d"), "3.0d"), (dict(net="duel_gru_v0_4_1"), "v0.4.1"), (None, "")]
    bad = [(d, want, R.line_version(d)) for d, want in cases if R.line_version(d) != want]
    assert not bad, bad
    print("line_version: {} lines".format(len(cases)))


# ---------------------------------------------------------------------- a small board
def _write_jsonl(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for d in lines:
            f.write(json.dumps(d) + "\n")


def _servers(root, now):
    """two servers' folders: eu (closed: 2.2e games written with the run's name as their version, aim levels) and us (1.6a
    games before the version field, 2.2e games, and 3.0d games without aim, one carrying "v3.0d" as the plugin wrote it)"""
    day = 86400.0
    people = {"k_alpha": "alpha", "k_beta": "beta", "k_gamma": "gamma"}
    games = {
        "eu": [(40, "k_alpha", "duel_gru_2_2e", "duel_gru_2_2e", "max", [5, 12], "bloodrun"),
               (39, "k_beta", "duel_gru_2_2e", "duel_gru_2_2e", "default", [14, 9], "aerowalk")],
        "us": [(60, "k_alpha", "duel_gru_1_6a", None, "default", [3, 15], "toxicity"),
               (59, "k_gamma", "duel_gru_1_6a", None, "4", [8, 10], "hektik"),
               (30, "k_alpha", "duel_gru_2_2e", "duel_gru_2_2e", "better", [11, 10], "campgrounds"),
               (29, "k_beta", "duel_gru_2_2e", "duel_gru_2_2e", "max", [6, 13], "cure"),
               (2, "k_alpha", "duel_gru_3_0d", "v3.0d", None, [4, 16], "bloodrun"),
               (1, "k_beta", "duel_gru_3_0d", "3.0d", None, [9, 11], "aerowalk"),
               (0.5, "k_gamma", "duel_gru_3_0d", "3.0d", None, [12, 7], "sinister")],
    }
    out = {}
    for srv, gs in games.items():
        folder = os.path.join(root, srv)
        os.makedirs(folder)
        frags, duels = [], []
        for ago, key, net, version, aim, score, mp in gs:
            t0 = now - ago * day
            for i in range(score[0]):                        # the person's frags, then Bobby's, inside the ten minutes
                frags.append(dict(t=round(t0 + 10 + i, 2), killer=key, victim=R.BOT + net, net=net, map=mp, srv=srv, state="in_progress"))
            for i in range(score[1]):
                frags.append(dict(t=round(t0 + 100 + i, 2), killer=R.BOT + net, victim=key, net=net, map=mp, srv=srv, state="in_progress"))
            line = dict(t=round(t0 + 600, 2), t0=round(t0, 2), map=mp, net=net, key=key, owner=0, minutes=10.0, score=score,
                        forfeit=0, kind="game", srv=srv)
            if version is not None:
                line["version"] = version
            if aim is not None:
                line["aim"] = aim
            duels.append(line)
        _write_jsonl(os.path.join(folder, "frags.jsonl"), sorted(frags, key=lambda d: d["t"]))
        _write_jsonl(os.path.join(folder, "duels.jsonl"), duels)
        with open(os.path.join(folder, "ratings.json"), "w", encoding="utf-8") as f:
            json.dump(dict(schema=1, players={k: dict(name=n, t=now) for k, n in people.items()}), f)
        out[srv] = folder
    return [("us", out["us"]), ("eu", out["eu"])]


def _site(root, board, rows, games_dirs=()):
    """the whole site as publish.sh writes it (board_page.main without its clearing of an old site): {relative path: text}"""
    out = os.path.join(root, "site")
    os.makedirs(out, exist_ok=True)
    files = {"index.html": BP.render(board, "Board as of test.", linked=True)}
    files.update(BG.write_site(out, rows, list(games_dirs), None, None, board=board))
    return files


def _leaks(files):
    return [(rel, m.group(0)) for rel, t in files.items() if not rel.startswith("assets/") for m in LEAK.finditer(t)]


def test_site():
    root = tempfile.mkdtemp(prefix="board_site_")
    now = time.time()
    servers = _servers(root, now)
    board, frags, duels, names = BM.merge(servers, "us")
    rows = BM.game_history(frags, duels, names, set(board["private"]), now=now)
    # a game summary as the server holds it: "ver" baked in as the run's name
    gdir = os.path.join(root, "games_us")
    os.makedirs(gdir)
    old = [r for r in rows if r["ver"] == "2.2e" and r["srv"] == "us"][0]
    with open(os.path.join(gdir, old["id"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(dict(id=old["id"], srv="us", map=old["map"], ver="duel_gru_2_2e", net="duel_gru_2_2e", aim=old["aim"], q=8,
                       pos=dict(b=[0, 0], p=[1, 1]), frags=[], items=[], win=[[0.0, 500]]), f)
    files = _site(root, board, rows, [gdir])
    bad = []
    leaks = _leaks(files)
    if leaks:
        bad.append(("a run's name drawn", leaks[:10]))
    idx = files["index.html"]
    chart = re.findall(r'<text class="ax(?: nowt)?" x="[^"]*" y="250" text-anchor="middle">([^<]*)</text>', idx)   # (the x axis)
    if chart != ["1.6a", "2.2e", "3.0d"]:
        bad.append(("the version chart's labels", chart))
    if "BobbyBones</a> 3.0d</h2>" not in idx:
        bad.append(("Bobby's line names 3.0d", re.findall(r'<section class="bobby"><h2>.*?</h2>', idx)))
    if "(3.0d)</span>" not in idx or "2&ndash;1</b><span>his full ten-minute games, won&ndash;lost (3.0d)" not in idx:
        bad.append(("the 3.0d record (Bobby won 2, lost 1)", re.findall(r"<b>[^<]*</b><span>his full[^<]*</span>", idx)))
    if ">both<" in idx or "either server" in idx or "<td>EU + US</td></tr>" not in idx.split('class="me"')[1][:400]:
        bad.append(("Bobby's row played on EU + US, no 'both' / 'either server'", None))
    if "on the US server and the EU server (closed)" not in idx:
        bad.append(("the rating's note names the servers", None))
    hist = files["history/index.html"]
    if "on the US server and the EU server (closed)" not in hist or "US and EU servers" in hist:
        bad.append(("the history's wording", re.findall(r'<p class="sub">.*?</p>', hist)[:1]))
    cells = re.findall(r'<td class="n">([^<]*)</td><td>([^<]*)</td><td>(US|EU)</td>', hist)
    want = sorted([("–", "3.0d", "US")] * 3 + [("max", "2.2e", "EU"), ("default", "2.2e", "EU"), ("better", "2.2e", "US"),
                                               ("max", "2.2e", "US"), ("default", "1.6a", "US"), ("4", "1.6a", "US")])
    if sorted(cells) != want:
        bad.append(("the history's aim, version and server cells", sorted(cells)))
    new = [r for r in rows if r["ver"] == "3.0d"]
    for r in new:
        gp = files["games/{}.html".format(r["id"])]
        if "aim level" in gp or "<span>Bobby 3.0d</span>" not in gp:
            bad.append(("a 3.0d game's page: Bobby 3.0d and no aim level", r["id"], re.findall(r"<span>Bobby[^<]*</span>", gp)))
    gp = files["games/{}.html".format(old["id"])]
    if "<span>Bobby 2.2e · aim level {}</span>".format(old["aim"]) not in gp or "How the game went" not in gp:
        bad.append(("the summarised 2.2e game's page", re.findall(r"<span>Bobby[^<]*</span>", gp)))
    bob = files["players/bobby.html"]
    for want_ in ("BobbyBones 3.0d</h1>", "On the US server and the EU server (closed)", '<td class="b">3.0d <small>now</small>',
                  '<td class="b">2.2e</td>', '<td class="b">1.6a</td>'):
        if want_ not in bob:
            bad.append(("Bobby's page", want_))
    if "By aim level" in bob:
        bad.append(("Bobby's page draws aim levels for 3.0d, which has none", None))
    alpha = files["players/{}.html".format(R.page_id("k_alpha"))]
    for want_ in ('<td class="b">3.0d</td>', '<td class="b">2.2e</td>', '<td class="b">1.6a</td>', "By aim level",
                  "against the current BobbyBones (3.0d)"):
        if want_ not in alpha:
            bad.append(("alpha's page", want_))
    if len(re.findall(r'<text class="ax vname"[^>]*>(2\.2e|1\.6a|3\.0d)</text>', alpha)) != 3:
        bad.append(("alpha's rating chart labels", re.findall(r'<text class="ax vname"[^>]*>([^<]*)</text>', alpha)))
    assert not bad, bad
    print("the site: {} files from {} games on two servers; no run's name in any; the chart {}; aim '–' on the 3 3.0d games".format(
        len(files), len(rows), chart))


def test_baked_rows():
    """a history.json and a board.json written by the old code: ver and the record's key are the run's name"""
    root = tempfile.mkdtemp(prefix="board_baked_")
    now = time.time()
    board, frags, duels, names = BM.merge(_servers(root, now), "us")
    rows = BM.game_history(frags, duels, names, set(board["private"]), now=now)
    for r in rows:                                           # back to what the old code wrote
        r["ver"] = {"2.2e": "duel_gru_2_2e", "1.6a": "duel_gru_1_6a", "3.0d": "v3.0d"}[r["ver"]]
    rec = board["duels"]
    board = dict(board, bobby=R.BOT + "duel_gru_2_2e",
                 duels={"all": rec["all"], "duel_gru_2_2e": [1, 0, 0], "2.2e": rec["2.2e"], "duel_gru_1_6a": rec["1.6a"]})
    files = _site(root, board, rows)
    bad = []
    leaks = _leaks(files)
    if leaks:
        bad.append(("a run's name drawn", leaks[:10]))
    if BG.records(board)["2.2e"] != [rec["2.2e"][0] + 1, rec["2.2e"][1], rec["2.2e"][2]] or BG.records(board)["1.6a"] != rec["1.6a"]:
        bad.append(("the records under the shown names", BG.records(board)))
    hist = "".join(t for k, t in files.items() if k.startswith("history/"))
    if hist.count("<td>2.2e</td>") != 4 or hist.count("<td>3.0d</td>") != 3:
        bad.append(("the baked rows' versions", hist.count("<td>2.2e</td>"), hist.count("<td>3.0d</td>")))
    if "BobbyBones</a> 2.2e</h2>" not in files["index.html"]:
        bad.append(("Bobby's line", None))
    assert not bad, bad
    print("baked rows: {} rows written with the run's name show the version's; the 2.2e record adds up".format(len(rows)))


def test_no_aim():
    """a history row with no "aim" key at all (not even an empty one)"""
    root = tempfile.mkdtemp(prefix="board_noaim_")
    now = time.time()
    board, frags, duels, names = BM.merge(_servers(root, now), "us")
    rows = BM.game_history(frags, duels, names, set(board["private"]), now=now)
    for r in rows:
        r.pop("aim", None)
    files = _site(root, board, rows)
    bad = [k for k, t in files.items() if k.startswith("games/") and "aim level" in t]
    if "By aim level" in files["players/{}.html".format(R.page_id("k_alpha"))]:
        bad.append("alpha's page: an aim table with no aim levels")
    assert not bad, bad
    print("no aim: {} games, every page written, none names an aim level".format(len(rows)))


def _add_side(servers, now):
    """3.0-rg's games on the US server, after every other game: alpha (on the board) and delta (nothing else), frags written as the
    plugin writes them (net ex_3.0_2, version 3.0-rg)"""
    folder = dict(servers)["us"]
    frags = [json.loads(x) for x in open(os.path.join(folder, "frags.jsonl"), encoding="utf-8")]
    duels = [json.loads(x) for x in open(os.path.join(folder, "duels.jsonl"), encoding="utf-8")]
    side = []
    for ago, key, score, mp in ((0.3, "k_alpha", [13, 6], "aerowalk"), (0.2, "k_delta", [2, 15], "bloodrun"), (0.1, "k_alpha", [8, 8], "cure")):
        t0 = now - ago * 86400.0
        for i in range(score[0]):
            frags.append(dict(t=round(t0 + 10 + i, 2), killer=key, victim=R.BOT + "ex_3.0_2", net="ex_3.0_2", version="3.0-rg", map=mp, srv="us",
                              state="in_progress"))
        for i in range(score[1]):
            frags.append(dict(t=round(t0 + 100 + i, 2), killer=R.BOT + "ex_3.0_2", victim=key, net="ex_3.0_2", version="3.0-rg", map=mp, srv="us",
                              state="in_progress"))
        d = dict(t=round(t0 + 600, 2), t0=round(t0, 2), map=mp, net="ex_3.0_2", version="3.0-rg", key=key, owner=0, minutes=10.0, score=score,
                 forfeit=0, kind="game", srv="us")
        duels.append(d)
        side.append(d)
    _write_jsonl(os.path.join(folder, "frags.jsonl"), sorted(frags, key=lambda d: d["t"]))
    _write_jsonl(os.path.join(folder, "duels.jsonl"), sorted(duels, key=lambda d: d["t"]))
    table = R.Table(os.path.join(folder, "ratings.json"))   # (the plugin's own table: delta seen against 3.0-rg, names-only)
    table.note_name("k_delta", "delta", now - 0.2 * 86400.0)
    table.save()
    return side


def _no_names(folder):
    """a copy of a server's folder whose ratings.json has no names-only record"""
    out = tempfile.mkdtemp(prefix="board_nonames_")
    for n in ("frags.jsonl", "duels.jsonl"):
        with open(os.path.join(folder, n), encoding="utf-8") as a, open(os.path.join(out, n), "w", encoding="utf-8") as b:
            b.write(a.read())
    rt = json.load(open(os.path.join(folder, "ratings.json"), encoding="utf-8"))
    rt.pop("names", None)
    json.dump(rt, open(os.path.join(out, "ratings.json"), "w", encoding="utf-8"))
    return out


def test_side():
    now = time.time()
    root0, root1 = tempfile.mkdtemp(prefix="board_main_"), tempfile.mkdtemp(prefix="board_side_")
    base, _, _, _ = BM.merge(_servers(root0, now), "us")
    servers = _servers(root1, now)
    side = _add_side(servers, now)
    stale = dict(base, players=dict(base["players"], **{R.BOT + "ex_3.0_2": dict(name="BobbyBones (ex_3.0_2)", r=1700.0, rd=150.0, won=5,
                                                                                    lost=3, games=2, gw=1, gl=1, gd=0, t=now, since=now, bot=True)}))
    board, frags, duels, names = BM.merge(servers, "us", prev=stale)
    bad = []
    if board["players"] != base["players"]:
        diff = sorted(set(board["players"]) ^ set(base["players"])) + [k for k in base["players"] if board["players"].get(k) != base["players"][k]]
        bad.append(("the table differs from the one without 3.0-rg", diff[:6]))
    t0, t1 = R.Table(), R.Table()
    t0.players, t1.players = base["players"], board["players"]
    if [k for k, _ in t1.board(board["bobby"])] != [k for k, _ in t0.board(base["bobby"])]:
        bad.append(("the ranks", None))
    if board["people"] != base["people"]:
        bad.append(("the people's counts", board["people"], base["people"]))
    rec = BG.records(board)
    if rec["all"] != BG.records(base)["all"] or rec.get("3.0-rg") != [1, 1, 1] or rec.get("3.0d") != BG.records(base).get("3.0d"):
        bad.append(("the records", rec))
    if board["bobby"] != R.BOT + "duel_gru_3_0d" or base["bobby"] != board["bobby"]:
        bad.append(("Bobby now", board["bobby"]))
    rows = BM.game_history(frags, duels, names, set(board["private"]), now=now)
    srows = [r for r in rows if r["ver"] == "3.0-rg"]
    if len(srows) != 3 or any(r["r"][1] is not None or r["dr"] != [0, None] for r in srows):
        bad.append(("3.0-rg's history rows", [(r["ver"], r["r"], r["dr"]) for r in srows]))
    alpha_r = base["players"]["k_alpha"]["r"]
    if any(r["r"][0] != int(round(alpha_r)) for r in srows if r["name"] == "alpha"):
        bad.append(("alpha's rating on 3.0-rg's rows", [r["r"] for r in srows], alpha_r))
    files = _site(root1, board, rows)
    idx = files["index.html"]
    chart = re.findall(r'<text class="ax(?: nowt)?" x="[^"]*" y="250" text-anchor="middle">([^<]*)</text>', idx)
    if chart != ["1.6a", "2.2e", "3.0d"] or "3.0-rg " in re.sub(r"<p>The rating counts.*?</p>", "", idx):
        bad.append(("the chart and the board name no 3.0-rg (but in the note)", chart))
    if "BobbyBones</a> 3.0d</h2>" not in idx or idx.count('class="me"') != 1 or "BobbyBones</a> <small>3.0d</small>" not in idx:
        bad.append(("Bobby's section and his one row: 3.0d", re.findall(r'<section class="bobby"><h2>.*?</h2>', idx)))
    if "(3.0-rg)" not in idx:
        bad.append(("the board's note names the side version", None))
    hist = "".join(t for k, t in files.items() if k.startswith("history/"))
    for r in srows:
        gp = files.get("games/{}.html".format(r["id"]), "")
        if 'href="../games/{}.html"'.format(r["id"]) not in hist or "Not rated: a game against 3.0-rg" not in gp or "Bobby 3.0-rg" not in gp \
                or "Leaderboard after this game" in gp:
            bad.append(("3.0-rg's game linked from the history, its page marked not rated", r["id"]))
    if hist.count("not rated") < 2 * len(srows) or hist.count("<td>3.0-rg</td>") != len(srows):
        bad.append(("the history's 3.0-rg rows: not rated, version 3.0-rg", hist.count("not rated"), hist.count("<td>3.0-rg</td>")))
    alpha = files["players/{}.html".format(R.page_id("k_alpha"))]
    for r in srows:
        if r["name"] == "alpha" and 'href="../games/{}.html"'.format(r["id"]) not in alpha:
            bad.append(("alpha's page links his 3.0-rg game", r["id"]))
    if "against 3.0-rg, not rated" not in alpha or re.findall(r'<text class="ax vname"[^>]*>3\.0-rg</text>', alpha):
        bad.append(("alpha's page: 3.0-rg apart, not on his rating chart", None))
    a0 = _site(tempfile.mkdtemp(prefix="board_main_site_"), base, BM.game_history(*BM.merge(_servers(tempfile.mkdtemp(prefix="board_m2_"), now), "us")[1:], set(), now=now))
    if re.findall(r'<b>([^<]*)</b><span>full games, won', alpha) != re.findall(r'<b>([^<]*)</b><span>full games, won', a0["players/{}.html".format(R.page_id("k_alpha"))]):
        bad.append(("alpha's won-lost tile: the rated games only", re.findall(r'<b>([^<]*)</b><span>full games, won', alpha)))
    if "3.0-rg" in files["players/bobby.html"]:
        bad.append(("Bobby's page names 3.0-rg", None))
    # ---- names apart: delta (3.0-rg only) named by the record, never a row
    if (board.get("names") or {}).get("k_delta", {}).get("name") != "delta" or "k_delta" in board["players"]:
        bad.append(("board.json's names-only record names delta, no row", board.get("names")))
    if json.load(open(os.path.join(dict(servers)["us"], "ratings.json"), encoding="utf-8"))["players"].get("k_delta") is not None:
        bad.append(("the server's table has a row for delta", None))
    drows = [r for r in srows if r.get("who") == R.page_id("k_delta")]
    dpage = files.get("players/{}.html".format(R.page_id("k_delta")), "")
    if len(drows) != 1 or drows[0]["name"] != "delta" or not dpage:
        bad.append(("delta's history row named, and a page", [(r["name"], r["who"]) for r in srows]))
    for r in drows:
        if 'href="../games/{}.html"'.format(r["id"]) not in dpage or 'href="../players/{}.html"'.format(R.page_id("k_delta")) not in files["games/{}.html".format(r["id"])]:
            bad.append(("delta's page lists the game and the game links the page", r["id"]))
    if "Not rated: games against 3.0-rg only</span><span>US</span>" not in dpage or "Rating over time" in dpage or "against 3.0-rg, not rated" not in dpage:
        bad.append(("delta's page: not rated, no rating chart", re.findall(r'<div class="facts">.*?</div>', dpage)[:1]))
    again, _, _, _ = BM.merge([(s_, f_) for s_, f_ in servers if s_ == "eu"] + [("us", _no_names(dict(servers)["us"]))], "us", prev=board)
    if (again.get("names") or {}).get("k_delta", {}).get("name") != "delta":
        bad.append(("the board carries the record to the next merge", again.get("names")))
    with open(os.path.join(dict(servers)["us"], "private.json"), "w", encoding="utf-8") as f:
        json.dump(dict(keys={"k_delta": dict(on=1, t=now)}), f)
    b2, fr2, du2, nm2 = BM.merge(servers, "us")
    rows2 = BM.game_history(fr2, du2, nm2, set(b2["private"]), now=now)
    files2 = _site(tempfile.mkdtemp(prefix="board_private_"), b2, rows2)
    if "players/{}.html".format(R.page_id("k_delta")) in files2 or any(r["name"] == "delta" for r in rows2) or b2["players"] != board["players"]:
        bad.append(("after !anonymous delta is Anonymous, no page, nothing rated changed", None))
    if R.BOT + "ex_3.0_2" in board["players"]:
        bad.append(("the stale bobby:ex_3.0_2 row stayed", None))
    assert not bad, bad
    print("a side version: {} games and {} frags against 3.0-rg rate nothing ({} rows equal, ranks equal); Bobby 3.0d; chart {}; "
          "3.0-rg's {} games in the history, linked, not rated".format(
              len(side), sum(sum(d["score"]) for d in side), len(board["players"]), chart, len(srows)))


def main():
    for t in (test_version_of, test_line_version, test_site, test_baked_rows, test_no_aim, test_side):
        t()
    print("all passed")


if __name__ == "__main__":
    main()
