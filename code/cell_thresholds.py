"""Escalation thresholds of the Bayes rule for a cell with its own rates: Table 4 of the article for any cell.

For each escalation overhead t_oh, failure-signature scenario eta, joint class and inspection outcome, the exact dynamic
program (Algorithm 1, cap K) chooses the removal strategy (uninformed or informed) and gives the number of failures
after which the joint is escalated: without a signature, failures of any kind; with a signature, torque stalls (and, in
the column k_engagement_failures, engagement failures) along histories of one failure type.

Usage (from code/):
  python cell_thresholds.py                                   # parameters of the article (Table 4)
  python cell_thresholds.py --t_oh 120 --eta none 0.9 --ca 15 --mu_theta 0.25 --lam 5
  python cell_thresholds.py --class cover_screw 5 5 --class module_bolt 12 12 --t_oh 60
  python cell_thresholds.py --check                           # recompute Table 4, compare with results/thresholds_T3.csv
Options: every epistemic parameter of params.py (--mu_theta is the mean prevalence, the bar-theta of the article;
--fS --pN --uD --uS --e --dN --mD --mS --ca --tman_q --mh), the design variables (--sigma --psi --kappa --rho --lam),
--t_oh (s, one or more values), --eta (one or more of: none, a discriminability in [0, 1]), --cap (attempt cap K) and
--class NAME TMAN_LO TMAN_HI (repeat for each joint class of the cell; the manual removal time of a sound joint is
TMAN_LO + tman_q (TMAN_HI - TMAN_LO), so give the same value twice for a measured time). Times are in seconds.
Writes the table to the screen and, with --out FILE, to a CSV file with the columns of results/thresholds_T3.csv.
By Corollary 2 the thresholds depend on the times only through their ratios to the attempt time."""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from params import EPISTEMIC, CLASSES, DESIGN_NOMINAL, T_OH, ETA, K_CAP, nominal, as_arrays
from model import joint_primitives, Lattice, solve_dp, prior_state, inspection_lik, U, I, STOP


def thresholds(P, classes, design, t_oh_list, eta_list, cap):
    """Same computation as camp_sensitivity.thresholds (Table 4), for any parameters, classes, design and scenarios."""
    P = as_arrays(P)[0]
    rows = []
    for t_oh in t_oh_list:
        for eta in eta_list:
            for c, sc in classes.items():
                prim = joint_primitives(P, sc['tman'], t_oh, eta, design)
                pi = prior_state(P['mu_theta'], P['fS'])
                Lo = inspection_lik(design['sigma'], design['psi'], 1)
                for o, onm in ((None, 'no inspection'), (0, 'cleared'), (1, 'flagged')):
                    b0 = pi if o is None else (pi * Lo[:, o, :]) / (pi * Lo[:, o, :]).sum()
                    best, bv = U, None
                    for a in (U, I):
                        _, v = solve_dp(Lattice([a], eta, cap), prim, b0, eta)
                        if bv is None or v[0] < bv - 1e-12:
                            best, bv = a, v[0]
                    lat = Lattice([best], eta, cap)
                    act, _ = solve_dp(lat, prim, b0, eta)

                    def first_stop(path_t):
                        for dd in range(cap + 1):
                            node = tuple(dd if t == path_t else 0 for t in range(lat.m))
                            if dd == cap or act[dd][lat.index[dd][node]][0] == STOP:
                                return dd
                    if eta is None:
                        kF = first_stop(0); kTS = kEF = np.nan
                    else:
                        kEF = first_stop(0); kTS = first_stop(1); kF = np.nan
                    rows.append(dict(t_oh=t_oh, eta=str(eta), cls=c, inspection=onm,
                                     strategy='informed' if best == I else 'uninformed',
                                     k_failures_no_signature=kF, k_stalls=kTS, k_engagement_failures=kEF,
                                     cap=cap, b0_nominal=b0[0, 0], b0_degraded=b0[0, 1], b0_seized=b0[0, 2]))
    return pd.DataFrame(rows)


def show(T, cap):
    f = lambda k: '-' if pd.isna(k) else (f'{int(k)}*' if int(k) == cap else str(int(k)))
    for (t_oh, eta), g in T.groupby(['t_oh', 'eta'], sort=False):
        print(f'\nt_oh = {t_oh:g} s, ' + ('no failure signature' if eta == 'None' else f'failure signature eta = {eta}'))
        print(f'  {"joint class":18s}{"inspection":15s}{"strategy":12s}escalate after')
        for _, r in g.iterrows():
            what = (f'{f(r.k_failures_no_signature)} failures' if eta == 'None'
                    else f'{f(r.k_stalls)} torque stalls ({f(r.k_engagement_failures)} engagement failures)')
            print(f'  {r.cls:18s}{r.inspection:15s}{r.strategy:12s}{what}')
    print(f'\n* no escalation before the attempt cap K = {cap}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    for k, (lo, hi, nom, _) in EPISTEMIC.items():
        ap.add_argument('--' + k, type=float, help=f'calibrated range {lo:g}-{hi:g}; nominal {nom:g}')
    for k, v in DESIGN_NOMINAL.items():
        ap.add_argument('--' + k, type=float, help=f'design variable; nominal {v:g}')
    ap.add_argument('--t_oh', type=float, nargs='+', default=T_OH, help='escalation overhead(s), s')
    ap.add_argument('--eta', nargs='+', default=None, help="signature discriminability(ies) or 'none'")
    ap.add_argument('--cap', type=int, default=K_CAP, help='attempt cap per joint')
    ap.add_argument('--class', dest='classes', nargs=3, action='append', metavar=('NAME', 'TMAN_LO', 'TMAN_HI'))
    ap.add_argument('--out', help='CSV file for the table')
    ap.add_argument('--check', action='store_true', help='recompute Table 4 and compare with results/thresholds_T3.csv')
    a = ap.parse_args()

    P = nominal()
    P.update({k: getattr(a, k) for k in EPISTEMIC if getattr(a, k) is not None})
    design = dict(DESIGN_NOMINAL)
    design.update({k: getattr(a, k) for k in DESIGN_NOMINAL if getattr(a, k) is not None})
    classes = ({n: {'tman': (float(lo), float(hi))} for n, lo, hi in a.classes} if a.classes
               else {c: {'tman': v['tman']} for c, v in CLASSES.items()})
    eta = ETA if a.eta is None else [None if s.lower() == 'none' else float(s) for s in a.eta]

    if a.check:
        T = thresholds(nominal(), {c: {'tman': v['tman']} for c, v in CLASSES.items()}, dict(DESIGN_NOMINAL), T_OH, ETA, K_CAP)
        R = pd.read_csv(os.path.join(HERE, '..', 'results', 'thresholds_T3.csv'))
        es = lambda col: col.map(lambda v: 'None' if pd.isna(v) or str(v) in ('nan', 'None') else str(v))
        T['eta'] = es(T['eta']); R['eta'] = es(R['eta'])   # pandas reads 'None' as missing
        ok = (len(T) == len(R) and list(T.columns) == list(R.columns) and
              all(np.allclose(T[c].astype(float), R[c].astype(float), rtol=0, atol=1e-12, equal_nan=True)
                  if pd.api.types.is_numeric_dtype(R[c]) else (T[c].astype(str) == R[c].astype(str)).all() for c in R.columns))
        print(f'Table 4 recomputed from params.py and model.py: {len(T)} rows; equal to results/thresholds_T3.csv: '
              + ('PASS' if ok else 'FAIL'))
        sys.exit(0 if ok else 1)

    T = thresholds(P, classes, design, a.t_oh, eta, a.cap)
    show(T, a.cap)
    if a.out:
        T.to_csv(a.out, index=False)
        print(f'written: {a.out}')


if __name__ == '__main__':
    main()
