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


def main():
    for t in (test_version_of, test_line_version, test_site, test_baked_rows, test_no_aim):
        t()
    print("all passed")


if __name__ == "__main__":
    main()
