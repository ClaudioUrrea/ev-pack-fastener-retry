#!/usr/bin/env bash
# Regenerates every result in results/ in the order of README.md (Python steps; about 45 min on 2 CPUs).
# Usage, from the repository root:  bash run_all.sh        (set PYTHON to choose the interpreter)
# The MATLAB/Octave agreement check (matlab/run_matlab_check.m) and the RoboDK kinematic check
# (robodk/kinematic_check.py, inside RoboDK) run in those programs; see README.md.
set -euo pipefail
PY="${PYTHON:-python3}"
cd "$(dirname "$0")/code"
"$PY" verify.py                  > ../results/log_verify.txt 2>&1
"$PY" qu_reanalysis.py           > ../results/log_qu.txt 2>&1
"$PY" camp_policies.py all       > ../results/log_policies.txt 2>&1
"$PY" camp_sensitivity.py all    > ../results/log_sensitivity.txt 2>&1
"$PY" collect_results.py         > ../results/log_collect.txt 2>&1
"$PY" ladder_statistics.py       > ../results/log_ladder_statistics.txt 2>&1
"$PY" figure_data.py             > ../results/log_figure_data.txt 2>&1
"$PY" cell_thresholds.py --check > ../results/log_cell_thresholds.txt 2>&1
"$PY" e5_checks.py               > ../results/log_e5_checks.txt 2>&1
"$PY" - <<'PYEOF'
# results/e5_checks.csv = the parts A-J with a column 'part' (read by audit_results.py)
import csv, glob
with open('../results/e5_checks.csv', 'w', newline='') as fo:
    w = csv.writer(fo); head = None
    for f in sorted(glob.glob('../results/e5_checks_?.csv')):
        with open(f, newline='') as fi:
            r = csv.reader(fi); h = next(r)
            if head is None: head = h; w.writerow(['part'] + h)
            assert h == head
            for row in r: w.writerow([f[-5]] + row)
PYEOF
"$PY" audit_results.py           > ../results/log_audit_results.txt 2>&1
"$PY" make_test_vectors.py
echo "Done. Logs in results/log_*.txt. Next: matlab/run_matlab_check.m (MATLAB or Octave) and robodk/ (RoboDK 5.9.2)."
