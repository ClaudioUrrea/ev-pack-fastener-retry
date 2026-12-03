"""Data of the two figures of the article that are computed from the model rather than read from a campaign table.

Figure 2a: belief that a module bolt is not nominal along histories of one observation type (torque stalls with
eta = 0.95, failures without a signature, engagement failures with eta = 0.95), at the nominal parameters, t_oh = 90 s,
no inspection and the uninformed strategy, with the count at which the one-step rule escalates; the counts are checked
against results/thresholds_T3.csv (Table 4).
Figure 6: distribution of the pack time (inspection, attempts and escalations; damage cost excluded) at the nominal
parameters, t_oh = 90 s and eta = 0.95, for the fixed limits of one and three attempts, the Bayes rule and the Bayes
rule with strategy switching, computed by FFT convolution (pack.pack_quantiles), and a discrete-event simulation of
20,000 packs (seed 7) of the Bayes rule.
Usage (from code/):  python figure_data.py
Writes results/figure2a_belief_paths.csv, results/figure6_pack_time.csv (mean, standard deviation, 50th, 95th and 99th
percentiles, error bound of the convolution) and results/figure6_pack_time_density.csv (density on 10 s bins)."""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params, model, pack
from des import simulate

RES = os.path.join(HERE, '..', 'results')
P = {k: np.array([v]) for k, v in params.nominal().items()}
DES = dict(params.DESIGN_NOMINAL)
eta_str = lambda col: col.map(lambda v: 'None' if pd.isna(v) or str(v) in ('nan', 'None') else str(v))


def figure2a(nmax=14):
    cls = params.CLASSES['module_bolt']['tman']; t_oh = 90.0
    pi = model.prior_state(P['mu_theta'], P['fS'])
    rows, thr = [], {}
    for eta, y, lab in ((0.95, 'TS', 'torque stalls (eta = 0.95)'), (None, 'F', 'failures (no signature)'),
                        (0.95, 'EF', 'engagement failures (eta = 0.95)')):
        prim = model.joint_primitives(P, cls, t_oh, eta, DES)
        L, _, _ = model.obs_lik(prim, eta)
        Ly = L[y][0][0]                         # uninformed strategy, (n, 3)
        k_esc = None
        for k in range(nmax + 1):
            bk = pi * Ly ** k; bk = bk / bk.sum(1, keepdims=True)
            if k_esc is None and model.osla_gain(prim, bk, 0)[0] <= 0:
                k_esc = k
            rows.append(dict(stream=lab, n=k, belief_not_nominal=bk[0, 1] + bk[0, 2], escalate=(k == k_esc)))
        thr[(str(eta), y)] = k_esc
    T3 = pd.read_csv(os.path.join(RES, 'thresholds_T3.csv')); T3['eta_s'] = eta_str(T3.eta)
    r0 = T3[(T3.cls == 'module_bolt') & (T3.t_oh == 90) & (T3.inspection == 'no inspection')]
    assert thr[('None', 'F')] == int(r0[r0.eta_s == 'None'].k_failures_no_signature.iloc[0])
    assert thr[('0.95', 'TS')] == int(r0[r0.eta_s == '0.95'].k_stalls.iloc[0])
    assert thr[('0.95', 'EF')] == int(r0[r0.eta_s == '0.95'].k_engagement_failures.iloc[0])
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'figure2a_belief_paths.csv'), index=False)
    print('Figure 2a: escalation counts', thr, 'equal to Table 4 (thresholds_T3.csv)')


def figure6(n_des=20000, seed_des=7):
    t_oh, eta = 90.0, 0.95
    pols = [(('fixed', 1), 'k1'), (('fixed', 3), 'k3'), (('dp',), 'bayes'), (('dp_switch', params.K_CAP), 'bayes_switch')]
    rows, dens_rows = [], []
    for spec, key in pols:
        r = pack.pack_quantiles(P, t_oh, eta, DES, spec, probs=(0.5, 0.95, 0.99))
        g = r['grid']; c = r['cdf']
        m = 10.0                                   # density on 10 s bins, per minute
        edges = np.arange(0, g[-1], m); F = np.interp(edges, g, c); dens = np.diff(F) / m * 60
        ctr = (edges[1:] + edges[:-1]) / 2 / 60
        keep = (ctr > 20) & (ctr < 80)
        dens_rows += [dict(policy=key, pack_time_min=x, density_per_min=v) for x, v in zip(ctr[keep], dens[keep])]
        rows.append(dict(policy=key, ET_s=r['ET'], SDT_s=r['SDT'], P50_s=r['q'][0.5], P95_s=r['q'][0.95], P99_s=r['q'][0.99],
                         bound_s=r['bound'], mass=r['mass']))
        if key == 'bayes':
            T, Dm, C = simulate(P, t_oh, eta, DES, spec, n_des, seed_des)
            qd = np.quantile(T, [0.5, 0.95, 0.99])
            rows.append(dict(policy='bayes_DES', ET_s=T.mean(), SDT_s=T.std(), P50_s=qd[0], P95_s=qd[1], P99_s=qd[2],
                             bound_s=np.nan, mass=n_des))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, 'figure6_pack_time.csv'), index=False)
    pd.DataFrame(dens_rows).to_csv(os.path.join(RES, 'figure6_pack_time_density.csv'), index=False)
    print('Figure 6 (s):'); print(out.round(1).to_string(index=False))


if __name__ == '__main__':
    figure2a()
    figure6()
