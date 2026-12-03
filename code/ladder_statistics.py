"""Statistics of Table 5 of the article: value ladder and headline comparisons over the 100 evaluation parameter sets.

For each escalation overhead t_oh and each comparison (rung) between a reference policy and a policy: median relative
change in J (%), 95% bootstrap interval of the median (2000 resamples, seed 0: boot_ci_median of camp_policies.py),
interquartile range, number of sets that improve, worsen or stay equal, matched-pairs rank-biserial correlation
(negative: the policy is cheaper) and the Wilcoxon signed-rank p-value (zero differences split between ranks) with the
Holm correction over the nine comparisons of each scenario (holm of camp_policies.py).
Checks: every ladder median equals the ladder table and every median and interval that the policy campaign already
summarized equals its summary table.
Usage (from code/):  python ladder_statistics.py [--set eval|confirm] [--eta 0.95]
Reads the tables C4_policies_long, ladder and C4_policies_summary from results/E4_results.csv, the single results file
(the same values as the per-campaign CSV files in results/); writes results/ladder_statistics.csv."""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from camp_policies import boot_ci_median, holm

RES = os.path.join(HERE, '..', 'results')
RUNGS = [('1', 'k3', 'k_tuned', 'k = 3 -> best k tuned on the population'),
         ('2', 'k_tuned', 'k_oracle_U', '-> best k per parameter set'),
         ('3', 'k_oracle_U', 'k_oracle', '-> choose the strategy too'),
         ('4', 'k_oracle', 'k_oracle_io', '-> inspection: (strategy, k) per outcome'),
         ('5', 'k_oracle_io', 'bayes', '-> Bayes rule with failure signature'),
         ('6', 'bayes', 'bayes_switch', '-> strategy switching after a stall'),
         ('T', 'k3', 'bayes_switch', 'Total: Bayes with switching vs. k = 3'),
         ('B', 'k3', 'bayes', 'Bayes vs. k = 3 (published practice)'),
         ('N', 'k_oracle', 'bayes', 'Bayes vs. best fixed rule without inspection')]
LADDER_RUNGS = ('1', '2', '3', '4', '5', '6', 'T')
_E = None


def table(name):
    """One campaign table from the single results file (rows of that table, its non-empty columns)."""
    global _E
    if _E is None:
        _E = pd.read_csv(os.path.join(RES, 'E4_results.csv'), low_memory=False)
    return _E[_E.table == name].drop(columns='table').dropna(axis=1, how='all').reset_index(drop=True)


eta_str = lambda col: col.map(lambda v: 'None' if pd.isna(v) or str(v) in ('nan', 'None') else str(v))


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation (Kerby 2014) of d = policy - reference; negative = policy cheaper."""
    d = np.asarray(d, float); d = d[np.abs(d) > 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def ladder_stats(set_name='eval', eta='0.95'):
    L = table('C4_policies_long'); L['eta_s'] = eta_str(L['eta'])
    J = L[(L.metric == 'J') & (L.set == set_name) & (L.eta_s == eta)].pivot_table(
        index=['t_oh', 'seed'], columns='policy', values='value').reset_index().sort_values(['t_oh', 'seed'])
    LAD = table('ladder'); LAD['eta_s'] = eta_str(LAD['eta'])
    SUM = table('C4_policies_summary'); SUM['eta_s'] = eta_str(SUM['eta'])
    out = []
    for t in sorted(J.t_oh.unique()):
        g = J[J.t_oh == t]; tmp = []
        for rung, ref, pol, lab in RUNGS:
            d = (g[pol] - g[ref]).values; rel = d / g[ref].values * 100
            p = 1.0 if np.allclose(d, 0) else wilcoxon(g[pol], g[ref], zero_method='zsplit').pvalue
            lo, hi = boot_ci_median(rel)
            tol = 1e-9 * g[ref].values
            if rung in LADDER_RUNGS:     # medians identical to collect_results.py
                ref_med = LAD[(LAD.set == set_name) & (LAD.eta_s == eta) & (LAD.t_oh == t) & (LAD.rung.astype(str) == rung)]
                assert len(ref_med) == 1 and np.isclose(ref_med.median_rel_diff_J_pct.iloc[0], np.median(rel), rtol=0, atol=1e-12)
            s = SUM[(SUM.tag == 'main') & (SUM.set == set_name) & (SUM.eta_s == eta) & (SUM.t_oh == t)
                    & (SUM.policy == pol) & (SUM.reference == ref)]
            if len(s):                   # medians and intervals identical to the campaign summaries where they exist
                assert np.isclose(s.median_rel_diff_J_pct.iloc[0], np.median(rel), atol=1e-12)
                assert np.isclose(s.ci95_lo.iloc[0], lo, atol=1e-12) and np.isclose(s.ci95_hi.iloc[0], hi, atol=1e-12)
            tmp.append(dict(set=set_name, eta=eta, t_oh=t, rung=rung, reference=ref, policy=pol, label=lab, n=len(d),
                            median_pct=np.median(rel), ci95_lo=lo, ci95_hi=hi, q25=np.quantile(rel, .25),
                            q75=np.quantile(rel, .75), n_better=int((d < -tol).sum()), n_worse=int((d > tol).sum()),
                            n_equal=int((np.abs(d) <= tol).sum()), r_rank_biserial=rank_biserial(d), p_wilcoxon=p))
        for r, a in zip(tmp, holm([r['p_wilcoxon'] for r in tmp])):
            r['p_holm'] = a
        out += tmp
    return pd.DataFrame(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='eval'); ap.add_argument('--eta', default='0.95')
    a = ap.parse_args()
    S = ladder_stats(a.set, a.eta)
    S.to_csv(os.path.join(RES, 'ladder_statistics.csv'), index=False)
    pd.set_option('display.width', 200)
    print(S[['t_oh', 'rung', 'median_pct', 'ci95_lo', 'ci95_hi', 'n_better', 'n_worse', 'r_rank_biserial', 'p_holm']]
          .to_string(index=False, float_format=lambda x: f'{x:.4g}'))
    print('checks against the ladder and summary tables of results/E4_results.csv: PASS')
