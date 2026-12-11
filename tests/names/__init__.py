"""One test per name (CLAUDE.md rule 8): every declared input holds what its description says, every output does what its name says,
every pay pays what it is named for. Run the whole suite with one command, from the repository's root:

    python -m tests.names [--jobs 4] [--logs <folder>] [test_file_stem ...]

The game's data folder and the engine's library are the settings loader's (settings/__init__.py): data\\game and
data\\game\\qsim.dll at the repository's root, or QLBOT2_DATA and QLBOT2_QSIM where set.

`python` must be the pinned interpreter (settings/interpreter.toml; the loader refuses another). Each test file runs in a process
of its own (the engine keeps state between worlds of one process: one game a process, docs/design/CARRY_REPORT.md section 7), at
most --jobs at a time, at below-normal priority, with no window. A file is a pytest module; one file alone:
`python -m pytest -p no:cacheprovider tests/names/test_inputs_own.py`.

What the suite reports: passed; expected failures (each one a FINDING: a name or a description that does not say what the code
holds, or a known fault: tests/known_faults.py), marked `xfail(strict=True)` so a fix shows up as a failure to update; failed.
The decision it feeds: whether every name the network, the pay and SPEC.md use can be trusted (CARRY_PLAN.md stage 7)."""
