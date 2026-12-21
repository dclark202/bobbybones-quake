"""tools/sync/drift.py finds what its names say and passes what is right (a small repository made in a temporary folder; seconds, no game code).

    python -m pytest tests/sync/test_drift.py"""
import datetime as dt
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "sync"))
import drift as D  # noqa: E402

W = dict(rules_from=10, most_characters=200, kinds=["run", "decision"], status=["open", "running", "done"], open_days=10)


def put(root, name, text):
    p = os.path.join(str(root), name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def said(found):
    return " / ".join(w + ": " + t for w, t in found)


def row(i, kind="decision", title="t", status="done", date="2026-12-20", result=""):
    return [i, date, kind, title, "", "", result, "", "", status]


def test_a_missing_file_is_a_fault_and_one_that_exists_is_not(tmp_path):
    put(tmp_path, "docs/a.md", "x")
    p = put(tmp_path, "STATE.md", "see `docs/a.md` and `docs/b.md`, once `legacy-final:docs/c.md`")
    rep = D.Report()
    D.missing_files(str(tmp_path), [p], rep)
    assert "docs/b.md" in said(rep.faults) and "docs/a.md" not in said(rep.faults) and "docs/c.md" not in said(rep.faults)


def test_an_old_name_is_found_outside_quotes_code_and_explanations(tmp_path):
    p = put(tmp_path, "STATE.md", "3.0x is next\n\"3.0x\" he said\n`docs/3.0x`\n3.1a (was 3.0x)\n3.0x2 is another\n")
    rep = D.Report()
    D.old_names(str(tmp_path), [p], [dict(old=r"\b3\.0x\b", new="3.1a")], rep)
    assert [w for w, _ in rep.faults] == ["STATE.md:1"]


def test_a_skill_is_stale_when_a_file_it_describes_changed_after_its_check(tmp_path):
    put(tmp_path, "tools/x.py", "")
    p = put(tmp_path, ".claude/skills/a/SKILL.md", "Describes: tools/x.py\nChecked: 2026-12-20 12:00\n")
    for when, n in ((dt.datetime(2026, 12, 20, 11, 0), 0), (dt.datetime(2026, 12, 20, 13, 0), 1)):
        rep = D.Report()
        D.stale_skills(str(tmp_path), [p], rep, changed=lambda f, when=when: when)
        assert len(rep.faults) == n
    put(tmp_path, ".claude/skills/a/SKILL.md", "no lines")
    rep = D.Report()
    D.stale_skills(str(tmp_path), [p], rep)
    assert len(rep.faults) == 1


def test_state_and_worklog_must_name_what_trains(tmp_path):
    put(tmp_path, "STATE.md", "| **Running** | **ex_9**, a side run |\n")
    rep = D.Report()
    D.running(str(tmp_path), {"ex_9"}, [row("W-1", "run", "ex_9: started", "running")], rep)
    assert not rep.faults
    rep = D.Report()
    D.running(str(tmp_path), set(), [row("W-1", "run", "ex_9: started", "running")], rep)
    assert len(rep.faults) == 2
    rep = D.Report()
    D.running(str(tmp_path), {"ex_9", "4.0a"}, [], rep)
    assert "4.0a" in said(rep.faults)


def test_every_run_has_a_row_and_every_idea_a_status(tmp_path):
    put(tmp_path, "docs/runs/1.0/CARD.md", "")
    put(tmp_path, "docs/runs/1.0b/run.toml", "")
    put(tmp_path, "docs/HISTORY.md", "## The runs\n\n| Run | x |\n|---|---|\n| 1.0 | y |\n\n## Ideas\n\n| Idea | Runs | What | Status |\n|---|---|---|---|\n"
        "| a | 1.0 | b | In use |\n| c | 1.0 | d | perhaps |\n")
    rep = D.Report()
    D.history(str(tmp_path), rep)
    assert len(rep.faults) == 2 and "run 1.0b" in said(rep.faults) and ": c" in said(rep.faults)


def test_a_card_whose_setting_is_off_is_a_fault(tmp_path):
    put(tmp_path, "settings/train30.toml", "[a]\nclick = 0.001\nlesson = false\n")
    put(tmp_path, "settings/game.toml", "[pay]\nFAR = 0.2\n")
    put(tmp_path, "docs/runs/1.0/run.toml", "[settings]\nlesson = true\n")
    put(tmp_path, "docs/runs/1.0/CARD.md", "# c\n\n## Settings that must be on\n\n| Setting | Value | Where | What |\n|---|---|---|---|\n"
        "| `lesson` | true | run | x |\n| `click` | 0.01 | run | x |\n| `FAR` | 0.20 | game | x |\n| `SEES` | true | start | x |\n| `gone` | 1 | run | x |\n\n## Next\n")
    rep = D.Report()
    left = D.card(str(tmp_path), "1.0", rep)
    assert left == [("SEES", "true")]
    assert len(rep.faults) == 2 and "click must be 0.01" in said(rep.faults) and "gone is in no run file" in said(rep.faults)


def test_a_branch_is_closed_when_done_and_no_worktree_is_left_open(tmp_path):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()

    def g(*a):
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
    g("init", "-q", "-b", "main")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "0")
    for b in ("try", "done"):
        g("branch", b)
    g("checkout", "-q", "try")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "work try")
    g("checkout", "-q", "main")
    for i in range(3):
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", str(i))
    g("checkout", "-q", "-b", "fresh")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "work fresh")
    g("checkout", "-q", "main")
    b = dict(main="main", most_behind=2, most_days=7)
    rep = D.Report()
    D.branches(str(repo), b, dt.date.today(), rep)
    assert sorted(w for w, _ in rep.faults) == ["branch done", "branch try"] and [w for w, _ in rep.looks] == ["branch fresh"]
    g("worktree", "add", "-q", str(tmp_path / "wt_fresh"), "fresh")
    g("worktree", "add", "-q", str(tmp_path / "wt_done"), "done")
    g("worktree", "add", "-q", "--detach", str(tmp_path / "wt_ref"), "main")
    g("worktree", "add", "-q", "--detach", str(tmp_path / "wt_gone"), "main")
    subprocess.run(["rm", "-rf", str(tmp_path / "wt_gone")], check=True)
    rep = D.Report()
    D.worktrees(str(repo), b, rep)
    said_f = {w.rsplit("/", 1)[1]: m for w, m in rep.faults}
    assert set(said_f) == {"wt_done", "wt_ref", "wt_gone"} and "prune" in said_f["wt_gone"]
    assert [w.rsplit("/", 1)[1] for w, _ in rep.looks] == ["wt_fresh"]


def test_the_worklogs_rules_hold_for_new_rows_only(tmp_path):
    rows = [row("W-1", "weird", result="x" * 900, status="odd"), row("W-1"), row("W-10", "weird"), row("W-11", result="x" * 900), row("W-12", status="odd"),
            row("W-13")[:9], row("W-14", status="open", date="2026-12-01")]
    rep = D.Report()
    D.check_worklog(rows, W, dt.date(2026, 12, 20), rep)
    assert [w.split()[1] for w, _ in rep.faults] == ["W-1", "W-10", "W-11", "W-12", "W-13"]
    assert "W-14" in said(rep.looks)
