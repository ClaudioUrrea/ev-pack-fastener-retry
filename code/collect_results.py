"""Builds the single results file results/E4_results.csv (PROTOCOL E: one CSV per paper) by stacking every
campaign table with a 'table' column, and prints the key figures with the file and filter they come from,
so that every number quoted later can be traced back to one row set of this CSV.

Derived tables computed here (added after the data audit AD, 02-12-2026, so that no figure is computed by hand):
  ladder            value ladder per scenario: median, min and max over parameter sets of the relative change of J
                    at each rung, and the number of sets in which the rung increases J; rungs 2, 3, 5 and 6 cannot
                    increase J by construction (each policy set contains the previous one) and are checked here;
  inspection_window t_oh interval in which the nominal inspection pays off against the best fixed rule without
                    inspection (linear interpolation of the median gain over the break-even grid)."""
import os
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
# eta as text, robust to pandas 2 and 3 (missing eta = no signature recorded)
es = lambda col: col.map(lambda v: 'None' if pd.isna(v) or str(v) in ('nan', 'None') else str(v))

# ------------------------------------------------------------------------------ derived: value ladder
L = pd.read_csv(os.path.join(R, 'C4_policies_long.csv'))
L['eta'] = es(L['eta'])
J = L[L.metric == 'J'].pivot_table(index=['set', 't_oh', 'eta', 'seed'], columns='policy', values='value').reset_index()
RUNGS = [('1', 'k3', 'k_tuned', 'k=3 -> best k tuned on the population', False),
         ('2', 'k_tuned', 'k_oracle_U', 'best k per parameter set (standard strategy)', True),
         ('3', 'k_oracle_U', 'k_oracle', 'choose the strategy too', True),
         ('4', 'k_oracle', 'k_oracle_io', 'inspection: (strategy, k) per outcome', False),
         ('5', 'k_oracle_io', 'bayes', 'Bayes rule with failure signature', True),
         ('6', 'bayes', 'bayes_switch', 'strategy switching after a stall', True),
         ('T', 'k3', 'bayes_switch', 'total: Bayes with switching vs k=3', False),
         ('B', 'k3', 'bayes', 'Bayes without switching vs k=3', False)]
rows, structural_ok = [], True
for (st, t, e), g in J.groupby(['set', 't_oh', 'eta']):
    for rung, ref, pol, label, never_up in RUNGS:
        d = g[pol] - g[ref]
        rel = d / g[ref] * 100
        tol = 1e-9 * g[ref]
        n_up = int((d > tol).sum())
        if never_up and n_up:
            structural_ok = False
        rows.append(dict(set=st, t_oh=t, eta=e, rung=rung, reference=ref, policy=pol, label=label, n=len(g),
                         median_rel_diff_J_pct=rel.median(), min_pct=rel.min(), max_pct=rel.max(),
                         n_sets_up=n_up, n_sets_equal=int((d.abs() <= tol).sum()), n_sets_down=int((d < -tol).sum()),
                         cannot_increase=never_up))
LAD = pd.DataFrame(rows)
LAD.to_csv(os.path.join(R, 'ladder.csv'), index=False)

# ------------------------------------------------------------------------------ derived: inspection window
B = pd.read_csv(os.path.join(R, 'breakeven_summary.csv'))
B['eta'] = es(B['eta'])
W = []
for e, g in B.groupby('eta'):
    g = g.sort_values('t_oh'); x, y = g.t_oh.values, g.median_gain_pct.values
    cross = [x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]) for i in range(len(x) - 1) if y[i] * y[i + 1] < 0]
    W.append(dict(eta=e, t_oh_low=cross[0] if cross else np.nan, t_oh_high=cross[1] if len(cross) > 1 else np.nan,
                  n_crossings=len(cross), max_median_gain_pct=y.max(), t_oh_at_max=x[y.argmax()],
                  method='linear interpolation of the median gain (Bayes with inspection vs k_oracle) on the t_oh grid'))
WIN = pd.DataFrame(W)
WIN.to_csv(os.path.join(R, 'inspection_window.csv'), index=False)

# ------------------------------------------------------------------------------ single CSV
tables = ['verification', 'hypotheses_T2', 'qu_reanalysis', 'qu_lojo', 'clark_check', 'C4_policies_summary', 'design_sweep',
          'C4_policies_long', 'ladder', 'pareto_nominal', 'pareto_equal_damage', 'breakeven_toh', 'breakeven_summary',
          'inspection_window', 'robustness_C2', 'thresholds_T3', 'threshold_map_F3', 'C5_voi_long', 'sobol']
frames = []
for t in tables:
    f = os.path.join(R, t + '.csv')
    if os.path.exists(f):
        d = pd.read_csv(f); d.insert(0, 'table', t); frames.append(d)
    else:
        print('missing', t)
E = pd.concat(frames, ignore_index=True, sort=False)
E.to_csv(os.path.join(R, 'E4_results.csv'), index=False)
print('E4_results.csv:', E.shape)


def med(table, **flt):
    d = E[E.table == table]
    for k, v in flt.items():
        d = d[d[k].astype(str) == str(v)]
    return d


S = med('C4_policies_summary', tag='main')
print('\nKEY FIGURES (median relative difference in J, eval seeds 1001-1100; negative = better than reference)')
for t_oh in (30.0, 90.0, 300.0):
    for eta in ('None', '0.95'):
        row = S[(S.t_oh == t_oh) & (S.eta.astype(object).where(S.eta.notna(), 'None').astype(str) == eta)]
        def g(pol, ref):
            x = row[(row.policy == pol) & (row.reference == ref)]
            return f"{x.median_rel_diff_J_pct.iloc[0]:+.2f}% [{x.ci95_lo.iloc[0]:+.2f}, {x.ci95_hi.iloc[0]:+.2f}]" if len(x) else '-'
        print(f" t_oh={t_oh:>5} eta={eta:>4} | bayes vs k3 {g('bayes','k3')} | vs k_oracle {g('bayes','k_oracle')} | "
              f"vs k_oracle_io {g('bayes','k_oracle_io')} | switch vs k_oracle_io {g('bayes_switch','k_oracle_io')}")

print('\nVALUE LADDER (table "ladder"; eval seeds, eta 0.95): median % per rung [sets in which the rung increases J]')
for rung, ref, pol, label, never_up in RUNGS:
    x = LAD[(LAD.set == 'eval') & (LAD.eta == '0.95') & (LAD.rung == rung)].sort_values('t_oh')
    print(f"  {rung} {label:<46}" + ' | '.join(f"{r.t_oh:>5.0f} s {r.median_rel_diff_J_pct:+8.3f}% [{r.n_sets_up}]"
                                               for r in x.itertuples()))
print(f"STRUCTURAL CHECK rungs 2, 3, 5, 6 never increase J in any set, scenario or seed set: "
      f"{'PASS' if structural_ok else 'FAIL'} ({int(LAD[LAD.cannot_increase].n.sum())} set-rung pairs)")
print('\nINSPECTION WINDOW (table "inspection_window"):')
for r in WIN.itertuples():
    print(f"  eta={r.eta:>4}: {r.t_oh_low:.1f} - {r.t_oh_high:.1f} s (max median gain {r.max_median_gain_pct:+.2f}% at {r.t_oh_at_max:g} s)")
