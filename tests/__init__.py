"""The tests. Whatever a test and its child processes write to the temporary folder goes into one folder of its own, taken away when it ends;
kept (and named) when a check failed or it died, for its logs. (12-22: three days of tests had left 11 GB in /tmp, which is memory here.)"""
import atexit
import os
import shutil
import sys
import tempfile

if "QLBOT2_TEST_TMP" not in os.environ:                      # (a child process of a test has its parent's)
    _tmp = tempfile.mkdtemp(prefix="qlbot2_test_")
    os.environ["QLBOT2_TEST_TMP"] = os.environ["TMPDIR"] = tempfile.tempdir = _tmp
    _me, _died, _hook = os.getpid(), [], sys.excepthook

    def _excepthook(*a):
        _died.append(1)
        _hook(*a)

    def _clean():
        if os.getpid() != _me:                               # (a forked copy of this process)
            return
        common = sys.modules.get("tests.d30.common")
        if _died or getattr(common, "BAD", None):
            print("its files are kept: {}".format(_tmp), flush=True)
        else:
            shutil.rmtree(_tmp, ignore_errors=True)

    sys.excepthook = _excepthook
    atexit.register(_clean)
