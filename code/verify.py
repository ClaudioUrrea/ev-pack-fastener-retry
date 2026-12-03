"""Verification (Appendix B of the article; hypotheses of Table 3):
  1. limit cases (sigma = psi = 1; theta -> 0; d = 0; e = 0; eta = 1 vs no signature; kappa = 0 & rho = 0);
  2. fixed-k evaluator against the geometric closed form;
  3. H1-H4 verification per strategy on parameter samples and optimality gap OSLA vs exact DP
     (inside and outside the hypotheses; counterexample to OSLA outside H3 -- Proposition 1);
  4. closed form vs DES (99 % Monte Carlo CI) on the confirmation seeds;
  5. FFT quantiles vs DES.
Writes ../results/verification.csv and ../results/hypotheses_T2.csv.
"""
import os, sys, time
import numpy as np, pandas as pd
from params import *
from model import *
from pack import pack_eval, pack_quantiles
from des import simulate

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(OUT, exist_ok=True)
rows = []


def rec(test, value, ref, tol, note=''):
    ok = bool(np.all(np.abs(np.asarray(value) - np.asarray(ref)) <= tol))
    rows.append(dict(test=test, value=float(np.max(np.abs(value))),
                     reference=float(np.max(np.abs(ref))),
                     max_abs_diff=float(np.max(np.abs(np.asarray(value) - np.asarray(ref)))), tol=tol, pass_=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {test}: diff={rows[-1]['max_abs_diff']:.3g} {note}")


Pn = as_arrays(nominal())[0]
D0 = dict(DESIGN_NOMINAL)
cls = CLASSES['cover_screw']['tman']
pi_ = lambda P: prior_state(P['mu_theta'], P['fS'])

# ---------------------------------------------------------------- 2. fixed k vs geometric closed form
for k in (1, 3, 6):
    r = joint_eval(Pn, cls, 90.0, None, D0, ('fixed', k))
    pr = r['prim']; q = pr['q'][0]; f = 1 - q
    EA = (1 - f ** k) / q
    Pesc = f ** k
    EX = EA * pr['mu'][:, 0:1] + Pesc * pr['H']
    rec(f'fixed k={k}: P_esc vs (1-q)^k', r['P_esc'], Pesc, 1e-12)
    rec(f'fixed k={k}: E[X|s] vs closed form', r['EX'], EX, 1e-9)

# ---------------------------------------------------------------- 1. limit cases
# theta -> 0: all joints nominal; Bayes with flagged/cleared irrelevant; time = per-joint nominal value
P0 = dict(Pn); P0['mu_theta'] = np.array([1e-9]); P0['nu'] = np.array([1e9])
r = pack_eval(P0, 90.0, 0.95, D0, ('osla',))
rN = joint_eval(P0, cls, 90.0, 0.95, D0, ('osla',))
rec('theta->0: Pdmg equals 1-prod G_N^n', r['Pdmg'][0],
    1 - np.prod([joint_eval(P0, c['tman'], 90.0, 0.95, D0, ('osla',))['G'][0, 0] ** c['n'] for c in CLASSES.values()]), 1e-6,
    'theta = 1e-9, so a difference of order 81e-9 is expected')
# d = 0: damage term irrelevant -> Bayes with and without damage term identical
Pd = dict(Pn); Pd['dN'] = np.array([0.0])
a = pack_eval(Pd, 90.0, 0.95, D0, ('osla',)); b = pack_eval(Pd, 90.0, 0.95, D0, ('osla_noCd',))
rec('d=0: J(Bayes) = J(Bayes without damage term)', a['J'], b['J'], 1e-9)
rec('d=0: Pdmg = 0', a['Pdmg'], 0.0, 1e-12)
# e = 0 and eta = 1: no engagement failures; signature vs no signature identical
Pe = dict(Pn); Pe['e'] = np.array([0.0])
a = pack_eval(Pe, 90.0, 1.0, D0, ('osla',)); b = pack_eval(Pe, 90.0, None, D0, ('osla',))
rec('e=0: eta=1 vs no signature (J)', a['J'], b['J'], 1e-8)
# eta = 1 with e > 0: engagement failures carry no information (H4) -> beliefs only move on stalls
lat = Lattice([U], 1.0, 5); prim = joint_primitives(Pn, cls, 90.0, 1.0, D0)
b0 = pi_(Pn); lg = [np.log(prim['e'][0])] + [np.log(prim['r'][0])]
L, _, _ = obs_lik(prim, 1.0)
bEF = belief(lat, (3, 0), b0, [np.log(L['EF'][0][0]), np.log(L['TS'][0][0])])
rec('eta=1, H4: belief after 3 engagement failures = prior', bEF, b0, 1e-12)
# sigma = psi = 1: perfect inspection; flagged joints are never nominal
Dp = dict(D0); Dp['sigma'] = 1.0; Dp['psi'] = 1.0
Lo = inspection_lik(1.0, 1.0, 1)
rec('sigma=psi=1: P(flag|N)=0 and P(flag|D,S)=1', Lo[0, 1], np.array([0, 1, 1]), 0)
# kappa = 0 and rho = 0: informed strategy identical to uninformed -> switching DP = single DP
Dk = dict(D0); Dk['kappa'] = 0.0; Dk['rho'] = 0.0
a = pack_eval(Pn, 90.0, 0.95, Dk, ('dp_switch', 10)); b = pack_eval(Pn, 90.0, 0.95, Dk, ('dp',), K=10)
rec('kappa=rho=0: switching DP = single-strategy DP (J)', a['J'], b['J'], 1e-8)

# ---------------------------------------------------------------- 3. H1-H4 and OSLA vs DP
def hyp_table(P, t_oh, eta, design, tag):
    out = []
    for c, sc in CLASSES.items():
        prim = joint_primitives(P, sc['tman'], t_oh, eta, design)
        for a, nm in ((U, 'uninformed'), (I, 'informed')):
            p = prim['q'][a] / (1 - prim['e'][a])
            H1 = (p[:, 0] >= p[:, 1]) & (p[:, 1] >= p[:, 2])
            H2 = (prim['d'][:, 0] <= prim['d'][:, 1]) & (prim['d'][:, 1] <= prim['d'][:, 2])
            g = prim['q'][a] * prim['H'] - prim['r'][a] * prim['d'] * prim['Cd'][:, None]
            H3 = (g[:, 0] >= g[:, 1] - 1e-12) & (g[:, 1] >= g[:, 2] - 1e-12)
            H4 = np.ptp(prim['e'][a], 1) < 1e-15
            # optimality gap: OSLA vs exact DP, prior = population mean, no inspection, strategy a
            b0 = pi_(P)
            latA = Lattice([a], eta, K_CAP)
            _, V = solve_dp(latA, prim, b0, eta)
            ro = evaluate(latA, prim, b0, policy_osla(prim, a), eta)
            Jo = (b0 * (ro['EX'] + ro['Estall'] * prim['d'] * prim['Cd'][:, None])).sum(1)
            gap = (Jo - V) / V
            allH = H1 & H2 & H3 & H4
            out.append(dict(set=tag, cls=c, strategy=nm, t_oh=t_oh, eta=str(eta), n=len(H1),
                            H1=H1.mean(), H2=H2.mean(), H3=H3.mean(), H4=H4.mean(), all=allH.mean(),
                            gap_max_in=float(gap[allH].max()) if allH.any() else np.nan,
                            gap_max_out=float(gap[~allH].max()) if (~allH).any() else np.nan,
                            share_gap_out_pos=float((gap[~allH] > 1e-9).mean()) if (~allH).any() else np.nan))
    return out


if __name__ == '__main__':
    t0 = time.time()
    rng = np.random.default_rng(12345)
    Ps = from_unit(rng.random((2000, len(EPI_NAMES))))
    H = []
    for t_oh in T_OH:
        for eta in ETA:
            H += hyp_table(Ps, t_oh, eta, D0, 'uniform 2000')
    # H4 violated on purpose: engagement failure increasing with severity
    Hdf = pd.DataFrame(H)
    Hdf.to_csv(os.path.join(OUT, 'hypotheses_T2.csv'), index=False)
    print(Hdf.groupby(['strategy'])[['H1', 'H2', 'H3', 'H4', 'all', 'gap_max_in', 'gap_max_out']].agg(['min', 'max']).round(4).to_string())
    rec('Theorem 1 numerical: max relative gap OSLA-DP inside H1-H4', np.nanmax(Hdf['gap_max_in']), 0.0, 1e-9,
        'cap K=30')

    # counterexample outside H3 (Proposition 1): search for the largest gap
    i = np.nanargmax(Hdf['gap_max_out'].values)
    print('largest gap outside H1-H4:', Hdf.iloc[i].to_dict())

    # ---------------------------------------------------------------- 4. closed form vs DES (confirmation seeds)
    specs = [(('fixed', 1), None), (('fixed', 3), None), (('first_stall', 3), 0.95), (('osla',), 0.95),
             (('osla',), None), (('dp_switch', 10), 0.8)]
    for spec, eta in specs:
        for seed in (2001, 2002, 2003):
            P1 = {k: v[:1] for k, v in draw(seed).items()}
            r = pack_eval(P1, 90.0, eta, D0, spec)
            T, Dm, C = simulate(P1, 90.0, eta, D0, spec, 100000, seed=seed)
            hw = 2.576 * C.std(ddof=1) / np.sqrt(len(C))
            rec(f'DES seed {seed} {spec[0]}{spec[1:] } eta={eta}: J in 99% CI', r['J'][0], C.mean(), hw,
                f'CI half-width {hw:.2f}')
            p = (Dm > 0).mean(); hwp = 2.576 * np.sqrt(p * (1 - p) / len(Dm))
            rec(f'DES seed {seed} {spec[0]} eta={eta}: Pdmg in 99% CI', r['Pdmg'][0], p, hwp)
    # ---------------------------------------------------------------- 4b. exact evaluator under deviations vs DES
    P1 = {k: v[:1] for k, v in draw(2004).items()}
    e_true = np.minimum(np.array([1.0, 1.5, 2.5]) * P1['e'][0], 0.6)
    Pb = dict(P1); Pb['mu_theta'] = P1['mu_theta'] * 1.3; Pb['pN'] = np.clip(P1['pN'] * 1.3, 0.5, 0.999)
    Pb['uD'] = np.clip(P1['uD'] * 1.3, 0.01, 1); Pb['uS'] = np.clip(P1['uS'] * 1.3, 0.01, 1); Pb['e'] = P1['e'] * 1.3
    dev = [('wear 10 %', dict(wear=0.10), dict(wear=0.10), P1, 0.95),
           ('state-dependent e (H4 violated)', dict(e_state_true=e_true[None, :]), dict(e_state=e_true), P1, 0.95),
           ('signature misclassified (eta 0.7, assumed 0.95)', dict(decide_eta=0.95), dict(eta_true=0.7), P1, 0.7),
           ('parameters overestimated 30 %', dict(true_P=P1, b0_mean=Pb['mu_theta']), dict(P_true=P1), Pb, 0.95)]
    for nm, kw_cf, kw_des, Pbel, eta_cf in dev:
        r = pack_eval(Pbel, 90.0, eta_cf, D0, ('dp',), **kw_cf)
        if 'P_true' in kw_des:
            # moments must be mixed with the TRUE theta distribution
            from pack import class_parts, assemble
            parts = {c: class_parts(Pbel, sc, 90.0, eta_cf, D0, ('dp',), **kw_cf) for c, sc in CLASSES.items()}
            for c in parts:
                parts[c] = dict(parts[c])
            r = assemble(P1, parts)
        T, Dm, C = simulate(Pbel, 90.0, 0.95, D0, ('dp',), 100000, seed=2004, **kw_des)
        hw = 2.576 * C.std(ddof=1) / np.sqrt(len(C))
        rec(f'DES under deviation [{nm}]: J in 99% CI', r['J'][0], C.mean(), hw, f'CI half-width {hw:.2f}')
        p = (Dm > 0).mean(); hwp = 2.576 * np.sqrt(p * (1 - p) / len(Dm))
        rec(f'DES under deviation [{nm}]: Pdmg in 99% CI', r['Pdmg'][0], p, hwp)
    # fixed rule with outcome-specific strategies (rival with the same information)
    spec = ('fixed_io', 3, 6, U, I)
    r = pack_eval(P1, 90.0, None, D0, spec)
    T, Dm, C = simulate(P1, 90.0, None, D0, spec, 100000, seed=2005)
    hw = 2.576 * C.std(ddof=1) / np.sqrt(len(C))
    rec('DES fixed_io (k 3 cleared U, k 6 flagged I): J in 99% CI', r['J'][0], C.mean(), hw, f'CI half-width {hw:.2f}')
    # ---------------------------------------------------------------- 5. quantiles
    for spec, eta in [(('fixed', 3), None), (('osla',), 0.95)]:
        q = pack_quantiles(Pn, 90.0, eta, D0, spec, dx=0.05)
        T, _, _ = simulate(Pn, 90.0, eta, D0, spec, 100000, seed=2010)
        rng = np.random.default_rng(1)
        bs = np.array([np.quantile(rng.choice(T, len(T)), [.5, .95, .99]) for _ in range(300)])
        lo, hi = np.quantile(bs, [0.005, 0.995], axis=0)
        for j, p in enumerate((.5, .95, .99)):
            ok = (q['q'][p] >= lo[j] - q['bound']) and (q['q'][p] <= hi[j] + q['bound'])
            rows.append(dict(test=f'quantile P{int(p*100)} {spec} eta={eta}: FFT vs DES 99% CI +/- bound',
                             value=q['q'][p], reference=float(np.quantile(T, p)),
                             max_abs_diff=abs(q['q'][p] - float(np.quantile(T, p))), tol=q['bound'], pass_=ok,
                             note=f'DES CI [{lo[j]:.1f}, {hi[j]:.1f}]'))
            print(('PASS' if ok else 'FAIL'), rows[-1]['test'], round(q['q'][p], 1), rows[-1]['note'])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'verification.csv'), index=False)
    print(f'{sum(r["pass_"] for r in rows)}/{len(rows)} passed in {time.time()-t0:.0f}s')
