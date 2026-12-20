#!/bin/sh
# Runs tools/widget/status.py of the repository this package is linked from, at the lowest priority.
root=$(cd "$(dirname "$(readlink -f "$0")")/../../../../.." && pwd)
exec nice -n 19 "$root/.venv/bin/python" "$root/tools/widget/status.py"
