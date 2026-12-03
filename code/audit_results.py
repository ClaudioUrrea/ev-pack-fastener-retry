"""Recomputes every figure reported in the article from the result files in results/ (read only) and checks the
value ladder in every parameter set: the rungs that add an option (best k per set, strategy choice, failure signature,
strategy switching) must never increase J (for the signature rung this is Proposition 3(c)).

Usage (from code/):  python3 audit_results.py
Writes ../results/ad_ladder.csv (ladder per set and scenario), ../results/ad_figures.csv (stated vs recomputed; the
column 'source' is 'stated' for every figure) and prints the log.  Needs numpy and pandas only.  Reads results/ only."""
import os, glob, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
R4 = os.path.join(HERE, '..', 'results')
R5 = R4
OUT = os.path.join(HERE, '..', 'results')
os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(R4, f))
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70); pd.set_option('display.max_rows', 500)
# eta as text, robust to pandas 2 and 3 (missing eta = no signature)
es = lambda col: col.map(lambda v: 'None' if pd.isna(v) or str(v) in ('nan', 'None') else str(v))

F = []   # stated-vs-recomputed rows


def fig(fid, where, what, stated, value, dec, scale=1.0, note=''):
    """stated: number as written (None if the text gives no single number); value: recomputed (raw);
    dec: decimals used in the text.  OK if round(value*scale, dec) == stated."""
    v = float(value) * scale
    if stated is None:
        st = 'INFO'
    else:
        st = 'OK' if abs(round(v, dec) - stated) < 10 ** (-dec) / 2 + 1e-12 else 'DIFFERS'
    F.append(dict(id=fid, source=where, quantity=what, stated=stated, recomputed=round(v, max(dec + 2, 4)),
                  status=st, note=note))


# ======================================================================= 1. value ladder per set (C4)
L = rd('C4_policies_long.csv')
L['eta'] = es(L['eta'])
J = L[L.metric == 'J'].pivot_table(index=['set', 't_oh', 'eta', 'seed'], columns='policy', values='value').reset_index()
ladder = [('k3', 'k_tuned', '1 k=3 -> best k tuned on population'),
          ('k_tuned', 'k_oracle_U', '2 -> best k per set (standard strategy)'),
          ('k_oracle_U', 'k_oracle', '3 -> choose strategy too'),
          ('k_oracle', 'k_oracle_io', '4 -> inspection: (strategy,k) per outcome'),
          ('k_oracle_io', 'bayes', '5 -> Bayes rule with signature [SIGNATURE]'),
          ('bayes', 'bayes_switch', '6 -> strategy switching after a stall'),
          ('k3', 'bayes_switch', 'T total: Bayes with switching vs k=3'),
          ('k3', 'bayes', 'B Bayes (no switching) vs k=3')]
rows = []
for (st, t, e), g in J.groupby(['set', 't_oh', 'eta']):
    for a, b, nm in ladder:
        rel = (g[b] - g[a]) / g[a] * 100
        ab = g[b] - g[a]
        tol = 1e-9 * g[a]
        rows.append(dict(set=st, t_oh=t, eta=e, rung=nm, ref=a, pol=b, n=len(g), median_pct=rel.median(),
                         min_pct=rel.min(), max_pct=rel.max(), max_increase_s=ab.max(),
                         n_pos=int((ab > tol).sum()), n_zero=int((ab.abs() <= tol).sum()), n_neg=int((ab < -tol).sum())))
LAD = pd.DataFrame(rows)
LAD.to_csv(os.path.join(OUT, 'ad_ladder.csv'), index=False)
print('=' * 30, '1. VALUE LADDER PER SET (median / min / max of the relative change of J, %; counts of sets)')
for (st, e), g in LAD.groupby(['set', 'eta']):
    print(f'\n--- set={st}  eta={e}')
    print(g[['t_oh', 'rung', 'median_pct', 'min_pct', 'max_pct', 'max_increase_s', 'n_pos', 'n_zero', 'n_neg']]
          .round(4).to_string(index=False))

sig = LAD[LAD.rung.str.contains('SIGNATURE')]
print('\n' + '=' * 30, '2. SIGNATURE RUNG, Proposition 3(c): J_bayes - J_k_oracle_io <= 0 in every set')
print(f"  (set, scenario) blocks: {len(sig)}; parameter sets checked: {int(sig.n.sum())}")
print(f"  max increase over all sets: {sig.max_increase_s.max():.3e} s  ({sig.max_pct.max():.3e} %)  -> floating-point zero")
print(f"  sets with a positive rung (> 1e-9 relative): {int(sig.n_pos.sum())}")
print('  sets with rung exactly 0 (signature changes no decision): ' +
      ', '.join(f"{r.set}/{r.t_oh:g}s/eta {r.eta}: {r.n_zero}" for r in sig.itertuples()))
fig('L-sig', 'stated', 'sets with a positive signature rung (all sets, all scenarios)', 0, sig.n_pos.sum(), 0)
for k_, nm_ in (('2', 'best k per set'), ('3', 'strategy choice'), ('6', 'strategy switching')):
    fig(f'L-struct{k_}', 'stated', f'sets in which the {nm_} rung increases J', 0,
        LAD[LAD.rung.str.startswith(k_)].n_pos.sum(), 0)
# identity with the value of the signature (C5)
V = rd('C5_voi_long.csv'); V['eta'] = es(V.eta)
mx = 0.0
for t in (30., 90., 300.):
    for e in ('0.8', '0.95'):
        a = J[(J.set == 'eval') & (J.t_oh == t) & (J.eta == e)].set_index('seed')
        v = V[(V.quantity == 'value_signature_s') & (V.t_oh == t) & (V.eta == e)].set_index('seed')
        mx = max(mx, (((a.k_oracle_io - a.bayes) - v.value).abs() / a.k_oracle_io).max())
print(f'  identity rung = value of the signature (C5, computed separately), max relative difference: {mx:.1e}')
fig('L-id', 'stated', 'identity rung = value of signature, max rel. diff (<1e-12 -> 0)', 0, mx * 1e12, 0)
# without signature, Bayes = best fixed rule with the same information (Corollary 1)
z = LAD[LAD.rung.str.contains('SIGNATURE') & (LAD.eta == 'None')]
fig('L-cor1', 'stated', 'sets with Bayes != best fixed (same info) without signature', 0, (z.n - z.n_zero).sum(), 0)
sw = LAD[LAD.rung.str.startswith('6')]
print('\n  switching rung (6) > 0 in: ' + (', '.join(f"{r.set}/{r.t_oh:g}s/eta {r.eta}: {r.n_pos} sets (max +{r.max_pct:.3f} %, {r.max_increase_s:.2f} s)"
                                          for r in sw.itertuples() if r.n_pos > 0) or 'no set (same cap K = 30 for every policy)'))

g = lambda st, t, e, k: LAD[(LAD.set == st) & (LAD.t_oh == t) & (LAD.eta == e) & LAD.rung.str.startswith(k)].median_pct.iloc[0]
stated = {'1': (-6.8, 0.2, 0.0), '2': (-6.6, -3.5, -6.1), '3': (0.0, -1.6, -31.8), '4': (2.4, -2.0, 2.1),
          '5': (-0.35, -0.46, -0.045), '6': (-0.001, -1.3, -3.1), 'T': (-11.8, -15.7, -38.4)}
for k, vals in stated.items():
    for t, s in zip((30., 90., 300.), vals):
        dec = {'5': 3 if t == 300. else 2, '6': 3 if t == 30. else 1}.get(k, 1)
        fig(f'L{k}-{int(t)}', 'stated', f'ladder rung {k}, t_oh {t:g} s, eta 0.95 (median %)', s,
            g('eval', t, '0.95', k), dec)

# ======================================================================= 3. C4 summary (CIs, Holm)
S = rd('C4_policies_summary.csv'); S['eta'] = es(S.eta)
def srow(tag, t, e, pol, ref):
    return S[(S.tag == tag) & (S.t_oh == t) & (S.eta == e) & (S.policy == pol) & (S.reference == ref)].iloc[0]
for t, m, lo, hi in ((30., -0.35, -0.51, -0.29), (90., -0.46, -0.92, -0.34), (300., -0.045, -0.22, 0.00)):
    r = srow('main', t, '0.95', 'bayes', 'k_oracle_io')
    fig(f'C-bio-{int(t)}', 'stated', f'Bayes vs best fixed same info, {t:g} s, median', m, r.median_rel_diff_J_pct, 3 if t == 300. else 2)
    fig(f'C-bio-{int(t)}-lo', 'stated', '  CI95 low', lo, r.ci95_lo, 2)
    fig(f'C-bio-{int(t)}-hi', 'stated', '  CI95 high', hi, r.ci95_hi, 2)
for t, m in ((30., -0.70), (90., -2.59), (300., -3.50)):
    r = srow('main', t, '0.95', 'bayes_switch', 'k_oracle_io')
    fig(f'C-sio-{int(t)}', 'stated', f'Bayes+switch vs best fixed same info, {t:g} s', m, r.median_rel_diff_J_pct, 2)
fig('C-sio-90-ci', 'stated', '  CI low / high 90 s (-3.10, -2.18)', -3.10, srow('main', 90., '0.95', 'bayes_switch', 'k_oracle_io').ci95_lo, 2)
fig('C-sio-300-ci', 'stated', '  CI low 300 s (-5.11)', -5.11, srow('main', 300., '0.95', 'bayes_switch', 'k_oracle_io').ci95_lo, 2)
fig('C-conf-b', 'stated', 'confirmation 2001-2100, 90 s: Bayes vs same info', -0.55,
    srow('confirm', 90., '0.95', 'bayes', 'k_oracle_io').median_rel_diff_J_pct, 2)
fig('C-conf-s', 'stated', 'confirmation 2001-2100, 90 s: Bayes+switch vs same info', -2.54,
    srow('confirm', 90., '0.95', 'bayes_switch', 'k_oracle_io').median_rel_diff_J_pct, 2,
    note='-2.70 is Bayes+switch vs k_oracle (best fixed WITHOUT inspection): %.2f' %
         srow('confirm', 90., '0.95', 'bayes_switch', 'k_oracle').median_rel_diff_J_pct)
for t, s in ((30., -12), (90., -16), (300., -38)):
    fig(f'C-sk3-{int(t)}', 'stated', f'Bayes+switch vs k=3, {t:g} s (integer %)', s,
        srow('main', t, '0.95', 'bayes_switch', 'k3').median_rel_diff_J_pct, 0)
for t, s in ((30., 10), (90., 14), (300., 35)):
    fig(f'A-bk3-{int(t)}', 'stated', f'Bayes (no switch) vs k=3, {t:g} s, eta 0.95 (abs, integer %)', s,
        -srow('main', t, '0.95', 'bayes', 'k3').median_rel_diff_J_pct, 0)
for t in (30., 90., 300.):
    fig(f'A-bk3n-{int(t)}', 'stated', f'  same, no signature, {t:g} s', None, -srow('main', t, 'None', 'bayes', 'k3').median_rel_diff_J_pct, 1)
ab = [abs(srow('main', t, e, 'bayes', 'k_oracle_io').median_rel_diff_J_pct) for t in (30., 90., 300.) for e in ('None', '0.8', '0.95')]
fig('A-0-0.5', 'stated', 'max |median| Bayes vs same info over t_oh and eta', 0.5, max(ab), 1)
sw_ = [abs(srow('main', t, '0.95', 'bayes_switch', 'k_oracle_io').median_rel_diff_J_pct) for t in (30., 90., 300.)]
fig('A-sw-lo', 'stated', 'Bayes+switch vs same info, smallest median (eta 0.95)', 0.7, min(sw_), 1)
fig('A-sw-hi', 'stated', 'Bayes+switch vs same info, largest median (eta 0.95)', 3.5, max(sw_), 1)

# ======================================================================= 4. design sweep, Pareto, break-even
D = rd('design_sweep.csv')
def dsw(t, var, val, pol, ref):
    return D[(D.t_oh == t) & (D.variable == var) & (D.value == val) & (D.policy == pol) & (D.reference == ref)].median_rel_diff_J_pct.iloc[0]
fig('D-l0', 'stated', 'vs k=3 at 90 s, lambda = 0 (Bayes)', -2.5, dsw(90., 'lam', 0.0, 'bayes', 'k3'), 1)
fig('D-r0', 'stated', 'vs k=3 at 90 s, rho = 0 (Bayes)', -2.1, dsw(90., 'rho', 0.0, 'bayes', 'k3'), 1)
fig('D-l50', 'stated', 'vs k=3 at 90 s, lambda = 50 (Bayes)', -38, dsw(90., 'lam', 50.0, 'bayes', 'k3'), 0)
fig('D-l0s', 'stated', 'Bayes+switch vs k=3 at 90 s, lambda = 0', -5.3, dsw(90., 'lam', 0.0, 'bayes_switch', 'k3'), 1)
fig('D-r0s', 'stated', 'Bayes+switch vs k=3 at 90 s, rho = 0', -2.1, dsw(90., 'rho', 0.0, 'bayes_switch', 'k3'), 1)
fig('D-l50s', 'stated', 'Bayes+switch vs k=3 at 90 s, lambda = 50', -39.8, dsw(90., 'lam', 50.0, 'bayes_switch', 'k3'), 1)
io = D[D.reference == 'k_oracle_io']
fig('D-io-b', 'stated', 'design sweep: Bayes vs same info, most negative median', -1.5, io[io.policy == 'bayes'].median_rel_diff_J_pct.min(), 1)
fig('D-io-s1', 'stated', 'design sweep: Bayes+switch vs same info, least negative', -0.4, io[io.policy == 'bayes_switch'].median_rel_diff_J_pct.max(), 1)
fig('D-io-s2', 'stated', 'design sweep: Bayes+switch vs same info, most negative', -5.0, io[io.policy == 'bayes_switch'].median_rel_diff_J_pct.min(), 1)

P = rd('pareto_nominal.csv')
def eq_dmg(t, k, fam):
    Dd = P[P.t_oh == t]; fk = Dd[Dd.policy == 'fixed_k'].set_index('k')
    ok = Dd[(Dd.policy == fam) & (Dd.Pdmg <= fk.loc[k, 'Pdmg'] + 1e-12)]
    return (ok.ET.min() - fk.loc[k, 'ET']) / fk.loc[k, 'ET'] * 100, ok.ET.min() - fk.loc[k, 'ET']
fig('P-k1-b', 'stated', 'Pareto 90 s, equal damage vs k=1: Bayes', -21, eq_dmg(90., 1, 'bayes')[0], 0)
fig('P-k1-s', 'stated', 'Pareto 90 s, equal damage vs k=1: Bayes+switch', -22, eq_dmg(90., 1, 'bayes_switch')[0], 0)
fig('P-k3-b', 'stated', 'Pareto 90 s, equal damage vs k=3: Bayes', 2.2, eq_dmg(90., 3, 'bayes')[0], 1)
fig('P-k3-s', 'stated', 'Pareto 90 s, equal damage vs k=3: Bayes+switch', -2.2, eq_dmg(90., 3, 'bayes_switch')[0], 1)
for t in (30., 300.):
    for k in (1, 3):
        fig(f'P-{int(t)}-k{k}', 'stated', f'Pareto {t:g} s, equal damage vs k={k}: Bayes / best fixed same info',
            None, eq_dmg(t, k, 'bayes')[0], 1, note='best fixed same info: %.1f %%' % eq_dmg(t, k, 'fixed_io_best')[0])

B = rd('breakeven_summary.csv'); B['eta'] = es(B.eta)
g95 = B[B.eta == '0.95'].sort_values('t_oh'); x, y = g95.t_oh.values, g95.median_gain_pct.values
roots = [x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]) for i in range(len(x) - 1) if y[i] * y[i + 1] < 0]
fig('BE-lo', 'stated', 'inspection window, lower t_oh (s), linear interpolation, eta 0.95', 36, roots[0], 0)
fig('BE-hi', 'stated', 'inspection window, upper t_oh (s), linear interpolation, eta 0.95', 184, roots[1], 0)
if os.path.exists(os.path.join(R4, 'inspection_window.csv')):
    IW = rd('inspection_window.csv'); IW['eta'] = es(IW.eta)
    fig('BE-tab', 'stated', 'scripted window equals this recomputation (max |diff| s)', 0,
        max(abs(IW[IW.eta == '0.95'].t_oh_low.iloc[0] - roots[0]), abs(IW[IW.eta == '0.95'].t_oh_high.iloc[0] - roots[1])), 6)
ti = V[(V.quantity == 't_insp_breakeven_s_per_joint') & (V.sigma == 0.8) & (V.psi == 0.9)].groupby('t_oh').value.median()
for t, s in ((30., 1.0), (90., 2.8), (300., 0.4)):
    fig(f'TI-{int(t)}', 'stated', f't_insp break-even (s per joint), {t:g} s', s, ti[t], 1)

# ======================================================================= 5. robustness, variance, VoI, Sobol, thresholds
RB = rd('robustness_C2.csv').set_index('case')
comp = RB[RB.reference == 'exact DP on true model']
fig('RB-reg-lo', 'stated', 'robustness: smallest median regret, computable cases (%)', 0.2, comp.regret_median_pct.min(), 1)
fig('RB-reg-hi', 'stated', 'robustness: largest median regret (%)', 1.4, RB.regret_median_pct.max(), 1)
fig('RB-p95', 'stated', 'robustness: largest P95 regret (%)', 8.6, RB.regret_p95_pct.max(), 1)
fig('RB-max', 'stated', 'robustness: largest max regret (%)', 25, RB.regret_max_pct.max(), 0)
for c, s, dd in (('ii_state_dependent_engagement', 0.0, 1), ('iv_overestimated_30pct', -0.3, 1), ('iv_underestimated_30pct', -0.05, 2),
                 ('i_wear_10pct_per_attempt', -0.6, 1), ('iii_copula_rho0.3_DES', -0.3, 1),
                 ('v_signature_misclassified_eta0.7_assumed0.95', 0.05, 2)):
    fig(f'RB-{c[:6]}', 'stated', f'robustness {c}: Bayes - fixed same model (median %)', s,
        RB.loc[c, 'bayes_minus_fixed_same_info_median_pct'], dd)
fig('RB-v-share', 'stated', 'signature misclassified: share of sets where Bayes is worse (%)', 71,
    RB.loc['v_signature_misclassified_eta0.7_assumed0.95', 'share_bayes_worse'], 0, scale=100)
fb = L[(L.metric == 'frac_between') & (L.set == 'eval') & (L.policy == 'bayes') & (L.t_oh == 90.) & (L.eta == '0.95')].value.median()
fig('VAR', 'stated', 'between-pack share of Var(T), Bayes, 90 s, eta 0.95 (%)', 37, fb, 0, scale=100)

V['rel'] = V.value / V.J_prior * 100
ev = V[(V.quantity == 'EVPI_theta_pack_s') & (V.eta == '0.95')].groupby('t_oh')
for t, med, mx_ in ((30., 2.5, 48), (90., 6.7, 149), (300., 20.5, 348)):
    fig(f'EV-{int(t)}', 'stated', f'EVPI theta_pack median (s/pack), {t:g} s', med, ev.value.median()[t], 1)
    fig(f'EV-{int(t)}-max', 'stated', f'EVPI theta_pack max (s/pack), {t:g} s', mx_, ev.value.max()[t], 0)
fig('EV-rel-lo', 'stated', 'EVPI median relative, lowest t_oh (%)', 0.08, ev.rel.median().min(), 2)
fig('EV-rel-hi', 'stated', 'EVPI median relative, highest (%)', 0.44, ev.rel.median().max(), 2)
fig('EV-rel-max', 'stated', 'EVPI relative, MAXIMUM over sets and t_oh (eta 0.95) (%)', 5.8, ev.rel.max().max(), 1)
for t, s in ((30., 3.1), (90., 3.8)):
    fig(f'EV-rel-max-{int(t)}', 'stated', f'EVPI relative maximum, {t:g} s (%)', s, ev.rel.max()[t], 1)
fig('EV-rel-max-all', 'stated', 'EVPI relative, maximum over all eta incl. none (%)', None,
    V[V.quantity == 'EVPI_theta_pack_s'].rel.max(), 1)
vs = V[(V.quantity == 'value_signature_s') & (V.eta == '0.95')].groupby('t_oh').value.median()
vw = V[(V.quantity == 'value_signature_switch_s') & (V.eta == '0.95')].groupby('t_oh').value.median()
for t, a_, b_ in ((30., 10.8, 13.5), (90., 18.0, 25.5), (300., 1.4, 28.0)):
    fig(f'VS-{int(t)}', 'stated', f'value of signature eta 0.95 (s/pack), {t:g} s', a_, vs[t], 1)
    fig(f'VSW-{int(t)}', 'stated', f'value of signature with switching (s/pack), {t:g} s', b_, vw[t], 1)

SB = rd('sobol.csv'); s14 = SB[SB.N == 2 ** 14].set_index(['output', 'input'])
for (o, i, s1, st_) in (('J', 'ca', 0.56, 0.57), ('J', 'mu_theta', 0.20, 0.24), ('J', 'dN', 0.05, 0.07),
                        ('Pdmg', 'mu_theta', 0.35, 0.43), ('Pdmg', 'dN', 0.29, 0.37), ('Pdmg', 'mD', 0.10, 0.15)):
    fig(f'SB-{o}-{i}-S1', 'stated', f'Sobol N=2^14 {o} {i} S1', s1, s14.loc[(o, i), 'S1'], 2)
    fig(f'SB-{o}-{i}-ST', 'stated', f'Sobol N=2^14 {o} {i} ST', st_, s14.loc[(o, i), 'ST'], 2)
bad = SB[~(SB.check_no_negative & SB.check_S1_le_ST)]
fig('SB-chk14', 'stated', 'Sobol N=2^14: indices failing a check', 0, (~(SB[SB.N == 2 ** 14].check_no_negative & SB[SB.N == 2 ** 14].check_S1_le_ST)).sum(), 0)
fig('SB-chk-all', 'stated', 'Sobol N=2^12 and 2^13: negative S1 outside its CI', None, len(bad), 0,
    note='; '.join(f'N={r.N} {r.output} {r.input} S1={r.S1:.4f} [{r.S1_lo:.4f}, {r.S1_hi:.4f}]' for r in bad.itertuples()))
d1314 = (SB[SB.N == 2 ** 13].set_index(['output', 'input']).ST - s14.ST).abs().max()
fig('SB-conv', 'stated', 'Sobol |ST(2^13) - ST(2^14)| max', None, d1314, 3)

T3 = rd('thresholds_T3.csv'); T3['eta'] = es(T3.eta); t9 = T3[T3.t_oh == 90.]
fig('T3-ns', 'stated', 'threshold without signature, cleared or none (failures)', 3,
    t9[(t9.eta == 'None') & (t9.inspection != 'flagged')].k_failures_no_signature.unique()[0], 0)
st95 = t9[(t9.eta == '0.95') & (t9.inspection != 'flagged')]
fig('T3-st-lo', 'stated', 'stalls to escalate eta 0.95 (min)', 2, st95.k_stalls.min(), 0)
fig('T3-st-hi', 'stated', 'stalls to escalate eta 0.95 (max)', 3, st95.k_stalls.max(), 0)
fig('T3-ef-lo', 'stated', 'engagement failures tolerated (min)', 11, st95.k_engagement_failures.min(), 0)
fig('T3-ef-hi', 'stated', 'engagement failures tolerated (max)', 15, st95.k_engagement_failures.max(), 0)
fig('T3-flag', 'stated', 'flagged: escalate only at the cap K (stalls)', 30, t9[t9.inspection == 'flagged'].k_stalls.min(), 0)

H = rd('hypotheses_T2.csv')
fig('T2-H3U', 'stated', 'H3 share, standard strategy, minimum (%)', 98.6, H[H.strategy == 'uninformed'].H3.min(), 1, scale=100)
fig('T2-H3I', 'stated', 'H3 share, informed strategy, minimum (%)', 53, H[H.strategy == 'informed'].H3.min(), 0, scale=100)
fig('T2-H3Im', 'stated', 'H3 share, informed strategy, median (%)', 97, H[H.strategy == 'informed'].H3.median(), 0, scale=100)
fig('T2-gin', 'stated', 'gap inside H1-H4 (x1e15)', 2, H.gap_max_in.max() * 1e15, 0)
fig('T2-gout', 'stated', 'gap outside (%)', 0.25, H.gap_max_out.max(), 2, scale=100)
fig('T2-share', 'stated', 'share of positive gaps outside (%)', 3.4, H.share_gap_out_pos.max(), 1, scale=100)

# ======================================================================= 6. Qu 2024 re-analysis, Clark
Q = rd('qu_reanalysis.csv').set_index('method'); LJ = rd('qu_lojo.csv'); CK = rd('clark_check.csv')
for (m, c, s, d_) in (('M2', 'cond_success_1', 0.19, 2), ('M2', 'cond_success_2', 0.11, 2), ('M2', 'cond_success_3', 0.02, 2),
                      ('M2', 'G2_pooled', 11.7, 1), ('M2', 'p_asym_pooled', 0.003, 3), ('M2', 'p_boot_pooled', 0.0045, 4),
                      ('M2', 'G2_joint', 17.6, 1), ('M2', 'p_asym_joint', 0.024, 3), ('M2', 'p_boot_joint', 0.048, 3),
                      ('M1', 'p_boot_pooled', 0.25, 2), ('M3', 'p_boot_pooled', 0.83, 2), ('M1', 'p_boot_joint', 0.23, 2),
                      ('M3', 'p_boot_joint', 0.54, 2)):
    fig(f'Q-{m}-{c}', 'stated', f'Qu {m} {c}', s, Q.loc[m, c], d_)
fig('Q-abs-p', 'stated', 'bootstrap p, M2 pooled, as written in the abstract', 0.0045, Q.loc['M2', 'p_boot_pooled'], 4)
m2 = LJ[LJ.method == 'M2']
fig('Q-lojo', 'stated', 'one joint out: total log-score gain (nats)', 4.1, m2.diff_latent_minus_const.sum(), 1)
fig('Q-lojo-w', 'stated', 'one joint out: rotations won', 3, (m2.diff_latent_minus_const > 0).sum(), 0)
fig('Q-lojo-s', 'stated', 'one joint out: trend sign right (M2)', 4, (m2.trend_predicted == m2.trend_observed).sum(), 0)
fig('Q-lojo-s13', 'stated', 'trend sign right (M1, M3)', 7, (LJ[LJ.method != 'M2'].trend_predicted == LJ[LJ.method != 'M2'].trend_observed).sum(), 0)
p27 = float(re.search(r'P\(27/27 \| nominal\) = ([0-9.]+)', ' '.join(CK.note.astype(str))).group(1))
fig('CK-27', 'stated', 'Clark: P(27/27) at nominal values', 0.73, p27, 2)

# ======================================================================= 7. E5 (log and CSV)
E5 = pd.read_csv(os.path.join(R5, 'e5_checks.csv'))
log5 = open(os.path.join(R5, 'log_e5_checks.txt'), encoding='utf-8').read()
npass = len(re.findall(r'^PASS', log5, re.M)); nfail = len(re.findall(r'^FAIL', log5, re.M))
fig('E5-pass', 'stated', 'checks PASS in the log', 127, npass, 0)
fig('E5-fail', 'stated', 'checks FAIL in the log', 0, nfail, 0)
fig('E5-rows', 'stated', 'rows of e5_checks.csv (127 checks + informative rows)', 150, len(E5), 0,
    note='%d informative rows carry pass_=True with an empty tolerance' % E5.tol.isna().sum())
q = lambda part, pat: E5[(E5.part == part) & E5.check.str.contains(pat, regex=False)].value.iloc[0]
fig('E5-thm1', 'stated', 'Theorem 1 gap OSLA vs DP (x1e15)', 3.6, q('A', 'max |gap| OSLA vs DP') * 1e15, 1)
fig('E5-cases', 'stated', 'cases of the Theorem 1 check', 391455, int(re.search(r'(\d+) \(sample, class', log5).group(1)), 0)
for pr, s in (('none', 97.1), ('cleared', 99.5), ('flagged', 94.0)):
    fig(f'E5-cert-{pr}', 'stated', f'Theorem 1 certifies the chosen strategy, prior {pr} (%)', s, q('H', f'certified share, prior {pr}'), 1, scale=100)
fig('E5-impl', 'stated', 'implementable rule, max gap (%)', 0.11, q('H', 'end-to-end gap, prior flagged'), 2, scale=100)
mxg = lambda pr: max(q('G', f'gap outside: E4 ranges | prior {pr} | strategy U'), q('G', f'gap outside: E4 ranges | prior {pr} | strategy I'))
for pr, s in (('none', 0.25), ('cleared', 0.02), ('flagged', 1.72)):
    fig(f'E5-gap-{pr}', 'stated', f'gap outside H3, fixed strategy, prior {pr} (%)', s, mxg(pr), 2, scale=100)
fig('E5-gapH2', 'stated', 'gap outside H3, H2-relaxed sets (%)', 2.81, q('A', 'info: max gap outside'), 2, scale=100)
fig('E5-styl', 'stated', 'stylized counterexample (%)', 9.32, q('C', 'info: stylized gap'), 2, scale=100)
vsig = re.search(r'median ([0-9.]+)%, P95 ([0-9.]+)%, max ([0-9.]+)%', log5)
for k_, s, d_ in ((1, 0.17, 2), (2, 4.9, 1), (3, 10.7, 1)):
    fig(f'E5-vsig{k_}', 'stated', ['value of signature per joint median', 'P95', 'max'][k_ - 1] + ' (%)', s, float(vsig.group(k_)), d_)
pe = dict((int(k), float(v)) for k, v in re.findall(r'joint k=(\d): exact P\(esc\) = ([0-9.]+)', log5))
q95 = dict((int(k), float(v)) for k, v in re.findall(r'joint k=(\d): P\(esc\)=[0-9.]+, Q95\(T\)=([0-9.]+) s', log5))
fig('E5-pi2', 'stated', 'pi_esc exact, k = 2', 0.057, pe[2], 3)
fig('E5-pi3', 'stated', 'pi_esc exact, k = 3', 0.034, pe[3], 3)
fig('E5-q2', 'stated', 'P95 (s), k = 2', 141, q95[2], 0)
fig('E5-q3', 'stated', 'P95 (s), k = 3', 56, q95[3], 0)
fig('E5-cor2', 'stated', 'Cor. 2 (d) without the condition: cases with k* decreasing', 124, q('I', 'WITHOUT the condition'), 0)

FD = pd.DataFrame(F)
FD.to_csv(os.path.join(OUT, 'ad_figures.csv'), index=False)
print('\n' + '=' * 30, '3. STATED vs RECOMPUTED (%d figures)' % len(FD))
print(FD[['id', 'source', 'quantity', 'stated', 'recomputed', 'status']].to_string(index=False))
print('\nSUMMARY:', FD.status.value_counts().to_dict())
print('\nDIFFERS:')
for r in FD[FD.status == 'DIFFERS'].itertuples():
    print(f'  {r.id}: {r.quantity} | stated {r.stated} | recomputed {r.recomputed} | {r.note}')
