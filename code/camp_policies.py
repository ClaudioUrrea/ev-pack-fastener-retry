"""Campaign C4: policy comparison on the same parameter sets, Pareto
time-damage, escalation-overhead break-even, robustness to misspecification.

Seeds (PROTOCOL C): each seed draws one epistemic parameter set (uniform, independent).
  tune {1..100}   : only to tune the best fixed retry limit (per class, same criterion J)
  eval {1001..1100}: all reported comparisons
  confirm {2001..2100}: repeat of the headline comparison (and DES spot checks in verify.py)
Policies (all on the same sets, same design and scenario):
  k1, k3                 fixed limits of published practice (Allen 2026; Qu 2024), no inspection
  first_stall            escalate at the first observed torque stall, engagement failures up to 3 attempts (Xiao 2026)
  k_tuned                best fixed k per class, tuned on 'tune' with the same objective J
  k_oracle_U             best fixed k per class and parameter set, uninformed strategy only, no inspection
  k_oracle               best fixed (strategy, k) per class AND per parameter set, no inspection (knows the true parameters)
  k_oracle_io            best (strategy, k) per inspection outcome, class and set (exact search, k = 0..cap)
                         (strongest fixed rule: same information as Bayes; isolates the value of adaptivity)
  bayes                  Bayes-optimal, one strategy per inspection outcome (exact DP; equals the closed-form rule under H1-H4)
  bayes_switch           Bayes-optimal with strategy switching (DP on (U, I) counts, same cap K_CAP = 30 as bayes,
                         so that its policy set contains every no-switching policy: switching never costs)
  bayes_noinsp           Bayes without inspection
  bayes_nodamage         closed-form rule that ignores the damage term when deciding
  bayes_nosig            Bayes that ignores the failure signature
Objective J = expected pack time + C_d x expected damage events (s-eq).  Lower is better.
"""
import os, time, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from params import *
from pack import class_parts, select_parts, class_J, assemble, pack_eval
from model import (joint_eval, joint_primitives, inspection_lik, prior_state, Lattice, evaluate, policy_fixed,
                   U, I)
from pack import _affine

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
os.makedirs(OUT, exist_ok=True)
KS = list(range(0, K_CAP + 1))           # fixed limits 0 (escalate at once) .. attempt cap
DES = DESIGN_NOMINAL


def stack(seeds):
    Ps = [draw(s) for s in seeds]
    return {k: np.concatenate([p[k] for p in Ps]) for k in Ps[0]}


def parts_all(P, t_oh, eta, design=DES):
    """Class parts of every policy for one scenario."""
    out = {}
    for c, sc in CLASSES.items():
        pc = {}
        for k in KS:
            pc[('k', k)] = class_parts(P, sc, t_oh, None, design, ('fixed', k))
        if eta is not None:
            pc['first_stall'] = class_parts(P, sc, t_oh, eta, design, ('first_stall', 3))
        pc['k_oracle_io'] = oracle_io_parts(P, sc, t_oh, design)
        pc['k_oracle'] = oracle_io_parts(P, sc, t_oh, design, inspect=False)
        pc['bayes'] = class_parts(P, sc, t_oh, eta, design, ('dp',))
        pc['bayes_switch'] = class_parts(P, sc, t_oh, eta, design, ('dp_switch', K_CAP))
        pc['bayes_noinsp'] = class_parts(P, sc, t_oh, eta, design, ('dp',), inspect=False)
        pc['bayes_nodamage'] = class_parts(P, sc, t_oh, eta, design, ('osla_noCd',))
        pc['bayes_nosig'] = pc['bayes'] if eta is None else class_parts(P, sc, t_oh, None, design, ('dp',))
        out[c] = pc
    return out


def oracle_io_parts(P, sc, t_oh, design=DES, K=K_CAP, inspect=True, P_eval=None, e_state_eval=None, wear=None):
    """Strongest fixed rule with the same information as Bayes: for each inspection outcome, the best
    (strategy, k) per parameter set. Exact and separable: per-state results of a fixed rule do not depend on
    the belief, and the objective is additive over inspection outcomes.
    The rule is chosen with the model in P (believed); if P_eval / e_state_eval / wear are given, the chosen
    rule is evaluated under that true model (robustness: fixed rule misspecified exactly like Bayes)."""
    n = len(P['pN'])
    prim = joint_primitives(P, sc['tman'], t_oh, None, design)
    deviate = P_eval is not None or e_state_eval is not None or wear is not None
    prim_t = joint_primitives(P if P_eval is None else P_eval, sc['tman'], t_oh, None, design,
                              e_state=e_state_eval) if deviate else prim
    Lo = inspection_lik(design['sigma'], design['psi'], n) if inspect else np.ones((n, 1, 3))
    pim = prior_state(P['mu_theta'], P['fS'])                         # believed E[pi(theta)] for the choice
    b0 = pim
    R, Rt = {}, {}
    for a in (U, I):
        lat = Lattice([a], None, K)
        for k in range(0, K + 1):
            pol = policy_fixed(lat, k, a, n)
            R[(a, k)] = evaluate(lat, prim, b0, pol, None)
            Rt[(a, k)] = evaluate(lat, prim, b0, pol, None, true_prim=prim_t, wear=wear) if deviate else R[(a, k)]
    keys = list(R)
    choice = []
    agg = {k_: np.zeros((n, 3)) for k_ in ('EX', 'EX2', 'Estall', 'P_esc', 'EA', 'G')}
    for o in range(Lo.shape[1]):
        cost = np.stack([(pim * Lo[:, o, :] * (R[kk]['EX'] + R[kk]['Estall'] * prim['d'] * prim['Cd'][:, None])).sum(1)
                         for kk in keys])
        idx = cost.argmin(0)
        choice.append(np.array([keys[i] for i in idx]))
        for k_ in agg:
            stackk = np.stack([Rt[kk][k_] for kk in keys])
            agg[k_] += Lo[:, o, :] * np.take_along_axis(stackk, idx[None, :, None].repeat(3, 2), 0)[0]
    ti = np.broadcast_to(np.asarray(design['t_insp'] if inspect else 0.0, float), (n,))[:, None]
    agg['EX2'] = agg['EX2'] + 2 * ti * agg['EX'] + ti ** 2
    agg['EX'] = agg['EX'] + ti
    dm = agg['Estall'] * prim_t['d']
    out = {'n': sc['n'], 'Cd': prim_t['Cd'], 'strategy': {f'choice_outcome{o}': ch for o, ch in enumerate(choice)}}
    Pm = P if P_eval is None else P_eval
    for key, Rk in (('X', agg['EX']), ('X2', agg['EX2']), ('dmg', dm), ('esc', agg['P_esc']), ('att', agg['EA']),
                    ('G', agg['G'])):
        out[key] = _affine(Pm, Rk)
    return out


def policies_from_parts(P, pa, k_tuned):
    """Assemble pack metrics for each named policy (per-sample selection for oracles)."""
    res = {}
    def asm(sel):
        return assemble(P, sel)
    res['k1'] = asm({c: pa[c][('k', 1)] for c in CLASSES})
    res['k3'] = asm({c: pa[c][('k', 3)] for c in CLASSES})
    if 'first_stall' in pa[next(iter(CLASSES))]:
        res['first_stall'] = asm({c: pa[c]['first_stall'] for c in CLASSES})
    res['k_tuned'] = asm({c: pa[c][('k', k_tuned[c])] for c in CLASSES})
    sel, sel_io, selU, kstar = {}, {}, {}, {}
    for c in CLASSES:
        sel[c] = pa[c]['k_oracle']
        Jk = np.stack([class_J(P, pa[c][('k', k)]) for k in KS])
        selU[c] = select_parts([pa[c][('k', k)] for k in KS], Jk.argmin(0))
        sel_io[c] = pa[c]['k_oracle_io']
    res['k_oracle'] = asm(sel)
    res['k_oracle_U'] = asm(selU)
    res['k_oracle_io'] = asm(sel_io)
    for nm in ('bayes', 'bayes_switch', 'bayes_noinsp', 'bayes_nodamage', 'bayes_nosig'):
        res[nm] = asm({c: pa[c][nm] for c in CLASSES})
    return res, kstar


def tune_k(P, t_oh, eta):
    k_t = {}
    for c, sc in CLASSES.items():
        Jk = [class_J(P, class_parts(P, sc, t_oh, None, DES, ('fixed', k))).mean() for k in KS]
        k_t[c] = KS[int(np.argmin(Jk))]
    return k_t


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def boot_ci_median(x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = np.median(rng.choice(x, (B, len(x))), 1)
    return np.quantile(bs, [0.025, 0.975])


def compare(sets, scenarios, long_rows, summary_rows, tag):
    Pt = stack(SEEDS['tune'])
    for t_oh, eta in scenarios:
        t0 = time.time()
        k_tuned = tune_k(Pt, t_oh, eta)
        for set_name in sets:
            seeds = list(SEEDS[set_name]); P = stack(seeds)
            pa = parts_all(P, t_oh, eta)
            res, kstar = policies_from_parts(P, pa, k_tuned)
            for pol, r in res.items():
                for i, sd in enumerate(seeds):
                    for met in ('J', 'ET', 'Pdmg', 'Edmg', 'Nesc', 'SDT', 'frac_between'):
                        long_rows.append(dict(campaign='C4_policies', set=set_name, seed=sd, t_oh=t_oh, eta=str(eta),
                                              policy=pol, metric=met, value=float(r[met][i])))
            # statistics vs references
            refs = ['k_oracle_io', 'k_tuned', 'k_oracle', 'k3', 'k1']
            pols = [p for p in res if p not in ('k_tuned',)]
            for ref in refs:
                pv, rows_tmp = [], []
                for pol in res:
                    if pol == ref:
                        continue
                    d = (res[pol]['J'] - res[ref]['J']) / res[ref]['J'] * 100
                    dd = res[pol]['J'] - res[ref]['J']
                    if np.allclose(dd, 0):
                        p = 1.0
                    else:
                        p = wilcoxon(res[pol]['J'], res[ref]['J'], zero_method='zsplit').pvalue
                    pos = (dd > 0).sum(); neg = (dd < 0).sum()
                    rbc = (neg - pos) / len(dd)                     # share better minus share worse
                    lo, hi = boot_ci_median(d)
                    rows_tmp.append(dict(tag=tag, set=set_name, t_oh=t_oh, eta=str(eta), policy=pol, reference=ref,
                                         median_rel_diff_J_pct=np.median(d), ci95_lo=lo, ci95_hi=hi,
                                         q25=np.quantile(d, .25), q75=np.quantile(d, .75),
                                         share_better=float((dd < -1e-9).mean()), share_worse=float((dd > 1e-9).mean()),
                                         effect_rank_biserial=rbc, p_wilcoxon=p,
                                         median_J=np.median(res[pol]['J']), median_J_ref=np.median(res[ref]['J']),
                                         median_ET=np.median(res[pol]['ET']), median_Pdmg=np.median(res[pol]['Pdmg']),
                                         median_Pdmg_ref=np.median(res[ref]['Pdmg'])))
                    pv.append(p)
                adj = holm(pv)
                for rr, a in zip(rows_tmp, adj):
                    rr['p_holm'] = a
                summary_rows += rows_tmp
            print(f'{tag} {set_name} t_oh={t_oh} eta={eta}: k_tuned={k_tuned} '
                  f"bayes vs k_oracle median {np.median((res['bayes']['J']-res['k_oracle']['J'])/res['k_oracle']['J']*100):.2f}% | "
                  f"vs k_oracle_io {np.median((res['bayes']['J']-res['k_oracle_io']['J'])/res['k_oracle_io']['J']*100):.2f}% | "
                  f"bayes_switch {np.median((res['bayes_switch']['J']-res['k_oracle']['J'])/res['k_oracle']['J']*100):.2f}% | "
                  f"k3 {np.median((res['k3']['J']-res['k_oracle']['J'])/res['k_oracle']['J']*100):.2f}% ({time.time()-t0:.0f}s)")


# ------------------------------------------------------------------------------------------ Pareto, break-even
def pareto(long_rows):
    """Time-damage frontier at the nominal point (eta = 0.95): every policy family traced over lam
    (fixed limits without inspection over k).  Saving at equal damage is conservative: for each target
    damage probability, the least expected time a family attains with damage probability <= target."""
    P = as_arrays(nominal())[0]
    rows = []
    lams = np.r_[0, np.logspace(-1, 3, 33)]
    for t_oh in T_OH:
        for lam in lams:
            d = dict(DES); d['lam'] = lam
            for nm, spec, eta, insp in (('bayes', ('dp',), 0.95, True), ('bayes_switch', ('dp_switch', K_CAP), 0.95, True),
                                        ('bayes_nosig', ('dp',), None, True), ('bayes_noinsp', ('dp',), 0.95, False)):
                r = pack_eval(P, t_oh, eta, d, spec, inspect=insp)
                rows.append(dict(t_oh=t_oh, policy=nm, lam=lam, k=np.nan, ET=r['ET'][0], Pdmg=r['Pdmg'][0], Edmg=r['Edmg'][0]))
            r = assemble(P, {c: oracle_io_parts(P, sc, t_oh, d) for c, sc in CLASSES.items()})
            rows.append(dict(t_oh=t_oh, policy='fixed_io_best', lam=lam, k=np.nan, ET=r['ET'][0], Pdmg=r['Pdmg'][0], Edmg=r['Edmg'][0]))
        for k in KS:
            r = pack_eval(P, t_oh, None, DES, ('fixed', k))
            rows.append(dict(t_oh=t_oh, policy='fixed_k', lam=np.nan, k=k, ET=r['ET'][0], Pdmg=r['Pdmg'][0], Edmg=r['Edmg'][0]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'pareto_nominal.csv'), index=False)

    def best_at(f, p):
        ok = f[f.Pdmg <= p + 1e-12]
        return ok.ET.min() if len(ok) else np.nan
    sav = []
    for t_oh in T_OH:
        D_ = df[df.t_oh == t_oh]
        targets = sorted(set(D_[D_.policy == 'fixed_k'].Pdmg) | set(np.linspace(0.02, 0.35, 12)))
        for p in targets:
            row = dict(t_oh=t_oh, Pdmg_target=p)
            for fam in ('fixed_k', 'fixed_io_best', 'bayes', 'bayes_switch', 'bayes_nosig', 'bayes_noinsp'):
                row['ET_' + fam] = best_at(D_[D_.policy == fam], p)
            for ref in ('fixed_k', 'fixed_io_best'):
                for fam in ('bayes', 'bayes_switch'):
                    row[f'saving_pct_{fam}_vs_{ref}'] = (row['ET_' + ref] - row['ET_' + fam]) / row['ET_' + ref] * 100
            sav.append(row)
    S = pd.DataFrame(sav)
    S.to_csv(os.path.join(OUT, 'pareto_equal_damage.csv'), index=False)
    print(S.round(2).to_string())


def breakeven(long_rows):
    """Escalation overhead t_oh above which Bayes (with inspection) beats the best fixed limit (k_oracle)."""
    P = stack(SEEDS['eval'])
    # fine steps around both ends of the inspection window (AD, 02-12-2026): the window is interpolated by script
    grid = np.r_[0, 5, 10, 20, 30, 35, 40, 45, 50, 60, 90, 120, 150, 160, 170, 180, 190, 200, 210, 220, 240, 300, 450, 600]
    G = []
    for t_oh in grid:
        for eta in ETA:
            pa = {}
            for c, sc in CLASSES.items():
                pc = {}
                pc['bayes'] = class_parts(P, sc, t_oh, eta, DES, ('dp',))
                pc['bayes_noinsp'] = class_parts(P, sc, t_oh, eta, DES, ('dp',), inspect=False)
                pa[c] = pc
            Jor = sum(class_J(P, oracle_io_parts(P, sc, t_oh, DES, inspect=False)) for c, sc in CLASSES.items())
            Jb = sum(class_J(P, pa[c]['bayes']) for c in CLASSES)
            Jn = sum(class_J(P, pa[c]['bayes_noinsp']) for c in CLASSES)
            for i, sd in enumerate(SEEDS['eval']):
                G.append(dict(seed=sd, t_oh=t_oh, eta=str(eta), J_k_oracle=Jor[i], J_bayes=Jb[i], J_bayes_noinsp=Jn[i]))
        print('breakeven grid t_oh', t_oh, 'done')
    df = pd.DataFrame(G)
    df.to_csv(os.path.join(OUT, 'breakeven_toh.csv'), index=False)
    s = df.assign(gain=(df.J_k_oracle - df.J_bayes) / df.J_k_oracle * 100,
                  gain_noinsp=(df.J_k_oracle - df.J_bayes_noinsp) / df.J_k_oracle * 100,
                  win=lambda x: x.J_bayes < x.J_k_oracle).groupby(['eta', 't_oh']).agg(
        median_gain_pct=('gain', 'median'), share_win=('win', 'mean'), median_gain_noinsp_pct=('gain_noinsp', 'median'))
    s.to_csv(os.path.join(OUT, 'breakeven_summary.csv'))
    print(s.round(3).to_string())


# ------------------------------------------------------------------------------------------ robustness
def robustness(rows_out):
    """C.2: both policies are built with the believed model and evaluated on a deviating true model.
    Reported per case: regret of Bayes against the best policy available under the truth (exact DP on the true
    model when computable), and the head-to-head difference Bayes - best fixed rule with the same information,
    where the fixed rule is ALSO chosen with the believed model (same misspecification)."""
    import model as M
    P = stack(SEEDS['eval']); n = len(P['pN'])
    t_oh, eta = SCEN_NOMINAL['t_oh'], SCEN_NOMINAL['eta']
    cases = []
    tot = lambda f: sum(f(sc) for sc in CLASSES.values())
    # (ii) engagement failure increasing with severity (violates H4): e_s = e (1, 1.5, 2.5), capped at 0.6
    e_true = np.minimum(np.stack([P['e'], 1.5 * P['e'], 2.5 * P['e']], 1), 0.6)
    J_b = tot(lambda sc: class_J(P, class_parts(P, sc, t_oh, eta, DES, ('dp',), e_state_true=e_true)))
    orig = M.joint_primitives
    def truth_dp(sc):
        M.joint_primitives = lambda Pp, tm, toh, et, ds, e_state=None: orig(Pp, tm, toh, et, ds,
                                                                              e_state=e_true if e_state is None else e_state)
        try:
            return class_J(P, class_parts(P, sc, t_oh, eta, DES, ('dp',)))
        finally:
            M.joint_primitives = orig
    J_opt = tot(truth_dp)
    J_f = tot(lambda sc: class_J(P, oracle_io_parts(P, sc, t_oh, DES, e_state_eval=e_true)))
    cases.append(('ii_state_dependent_engagement', J_b, J_opt, J_f, 'exact DP on true model'))
    # (iv) theta mean, p's and e misestimated by +/-30 %
    for sgn, nm in ((+1, 'iv_overestimated_30pct'), (-1, 'iv_underestimated_30pct')):
        Pb = dict(P)
        Pb['mu_theta'] = np.clip(P['mu_theta'] * (1 + 0.3 * sgn), 0.001, 0.95)
        Pb['pN'] = np.clip(P['pN'] * (1 + 0.3 * sgn), 0.5, 0.999)
        Pb['uD'] = np.clip(P['uD'] * (1 + 0.3 * sgn), 0.01, 1.0)
        Pb['uS'] = np.clip(P['uS'] * (1 + 0.3 * sgn), 0.01, 1.0)
        Pb['e'] = np.clip(P['e'] * (1 + 0.3 * sgn), 0.001, 0.6)
        J_b = tot(lambda sc: class_J(P, class_parts(Pb, sc, t_oh, eta, DES, ('dp',), true_P=P, b0_mean=Pb['mu_theta'])))
        J_opt = tot(lambda sc: class_J(P, class_parts(P, sc, t_oh, eta, DES, ('dp',))))
        J_f = tot(lambda sc: class_J(P, oracle_io_parts(Pb, sc, t_oh, DES, P_eval=P)))
        cases.append((nm, J_b, J_opt, J_f, 'exact DP on true model'))
    # (v) signature misclassified: Bayes assumes eta = 0.95, true eta = 0.7 (fixed rules do not use signatures)
    J_b = tot(lambda sc: class_J(P, class_parts(P, sc, t_oh, 0.7, DES, ('dp',), decide_eta=0.95)))
    J_opt = tot(lambda sc: class_J(P, class_parts(P, sc, t_oh, 0.7, DES, ('dp',))))
    J_f = tot(lambda sc: class_J(P, oracle_io_parts(P, sc, t_oh, DES)))
    cases.append(('v_signature_misclassified_eta0.7_assumed0.95', J_b, J_opt, J_f, 'exact DP on true model'))
    # (i) wear within state: p decays 10 % per attempt; truth optimum not computable
    w = 0.10
    J_b = tot(lambda sc: class_J(P, class_parts(P, sc, t_oh, eta, DES, ('dp',), wear=w)))
    J_f = tot(lambda sc: class_J(P, oracle_io_parts(P, sc, t_oh, DES, wear=w)))
    cases.append(('i_wear_10pct_per_attempt', J_b, np.minimum(J_b, J_f), J_f,
                  'min(Bayes, fixed rule) under truth: truth optimum not computable'))
    for nm, Jb, Jo, Jf, ref in cases:
        reg = (Jb - Jo) / Jo * 100
        d = (Jb - Jf) / Jf * 100
        rows_out.append(dict(case=nm, n=n, regret_median_pct=np.median(reg), regret_p95_pct=np.quantile(reg, .95),
                             regret_max_pct=reg.max(), bayes_minus_fixed_same_info_median_pct=np.median(d),
                             bayes_minus_fixed_q05_pct=np.quantile(d, .05), bayes_minus_fixed_q95_pct=np.quantile(d, .95),
                             share_bayes_better=float((Jb < Jf - 1e-9).mean()),
                             share_bayes_worse=float((Jb > Jf + 1e-9).mean()), reference=ref))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows_out[-1].items()})


def robustness_copula(rows_out, n_sets=20, n_packs=20000):
    """(iii) extra within-pack correlation (Gaussian copula, rho = 0.3): DES only (no closed form).
    Bayes vs the best fixed rule with the same information, both chosen with the closed form (no copula)."""
    from des import simulate
    t_oh, eta = SCEN_NOMINAL['t_oh'], SCEN_NOMINAL['eta']
    d = []
    for sd in list(SEEDS['eval'])[:n_sets]:
        P1 = {k: v[:1] for k, v in draw(sd).items()}
        spec = {}
        for c, sc in CLASSES.items():
            ch = oracle_io_parts(P1, sc, t_oh, DES)['strategy']
            (a0, k0), (a1, k1) = ch['choice_outcome0'][0], ch['choice_outcome1'][0]
            spec[c] = ('fixed_io', int(k0), int(k1), int(a0), int(a1))
        _, _, Cb = simulate(P1, t_oh, eta, DES, ('dp',), n_packs, seed=sd, copula_rho=0.3)
        _, _, Cf = simulate(P1, t_oh, eta, DES, spec, n_packs, seed=sd + 50000, copula_rho=0.3)
        d.append((Cb.mean() - Cf.mean()) / Cf.mean() * 100)
    d = np.array(d)
    rows_out.append(dict(case='iii_copula_rho0.3_DES', n=n_sets, regret_median_pct=np.nan, regret_p95_pct=np.nan,
                         regret_max_pct=np.nan, bayes_minus_fixed_same_info_median_pct=np.median(d),
                         bayes_minus_fixed_q05_pct=np.quantile(d, .05), bayes_minus_fixed_q95_pct=np.quantile(d, .95),
                         share_bayes_better=float((d < 0).mean()), share_bayes_worse=float((d > 0).mean()),
                         reference=f'DES {n_packs} packs per set (Monte Carlo noise included)'))
    print(rows_out[-1])


# ------------------------------------------------------------------------------------------ design sweep
def design_sweep(rows_out):
    """Design variables (not sampled, PROTOCOL C): informed-strategy gain rho, its overhead kappa and the damage
    weight lam, one at a time around the nominal design; eval seeds; t_oh in {30, 90, 300}, eta = 0.95."""
    P = stack(SEEDS['eval'])
    grid = [('rho', v) for v in (0.0, 0.3, 0.5, 0.7)] + [('kappa', v) for v in (0.25, 0.5, 1.0)] + \
           [('lam', v) for v in (0.0, 1.0, 10.0, 50.0)]
    for t_oh in T_OH:
        for var, val in grid:
            d = dict(DES); d[var] = val
            J = {}
            for nm, f in (('bayes', lambda sc: class_parts(P, sc, t_oh, 0.95, d, ('dp',))),
                          ('bayes_switch', lambda sc: class_parts(P, sc, t_oh, 0.95, d, ('dp_switch', K_CAP))),
                          ('k_oracle_io', lambda sc: oracle_io_parts(P, sc, t_oh, d)),
                          ('k_oracle', lambda sc: oracle_io_parts(P, sc, t_oh, d, inspect=False)),
                          ('k3', lambda sc: class_parts(P, sc, t_oh, None, d, ('fixed', 3))),
                          ('k1', lambda sc: class_parts(P, sc, t_oh, None, d, ('fixed', 1)))):
                J[nm] = sum(class_J(P, f(sc)) for sc in CLASSES.values())
            for nm in ('bayes', 'bayes_switch'):
                for ref in ('k_oracle_io', 'k_oracle', 'k3', 'k1'):
                    r = (J[nm] - J[ref]) / J[ref] * 100
                    rows_out.append(dict(t_oh=t_oh, eta=0.95, variable=var, value=val, policy=nm, reference=ref,
                                         median_rel_diff_J_pct=np.median(r), q25=np.quantile(r, .25), q75=np.quantile(r, .75),
                                         share_better=float((r < -1e-9).mean())))
        print('design sweep t_oh', t_oh, 'done', flush=True)


if __name__ == '__main__':
    import sys
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if part in ('compare', 'all'):
        long_rows, summ = [], []
        scen = [(t, e) for t in T_OH for e in ETA]
        compare(['eval'], scen, long_rows, summ, 'main')
        compare(['confirm'], [(SCEN_NOMINAL['t_oh'], SCEN_NOMINAL['eta'])], long_rows, summ, 'confirm')
        pd.DataFrame(long_rows).to_csv(os.path.join(OUT, 'C4_policies_long.csv'), index=False)
        pd.DataFrame(summ).to_csv(os.path.join(OUT, 'C4_policies_summary.csv'), index=False)
    if part in ('pareto', 'all'):
        pareto(None)
    if part in ('breakeven', 'all'):
        breakeven(None)
    if part in ('robust', 'all'):
        rr = []
        robustness(rr); robustness_copula(rr)
        pd.DataFrame(rr).to_csv(os.path.join(OUT, 'robustness_C2.csv'), index=False)
    if part in ('design', 'all'):
        rr = []; design_sweep(rr)
        pd.DataFrame(rr).to_csv(os.path.join(OUT, 'design_sweep.csv'), index=False)
    print(f'done in {time.time()-t0:.0f}s')
