"""Re-analysis of Qu et al. (2024), Automation 5(2):50-67, Figure 12, and cross-domain check with
Clark & Jouaneh (2025), Appl. Sci. 15:618.

Counts digitized from the publisher image (3255 x 2554 px; integer bars; n = 20 per joint): number of
repetitions that succeeded at attempt 1, 2, 3 and that failed all three (rule of Qu Sec. 4.1: fail if the
object is not found or picked up within three attempts).

B.1  constant-probability retries vs saturated multinomial, pooled (2 df) and per joint (8 df): asymptotic p
     and parametric bootstrap p (10^4 replicates, seed 4242).
B.2  Method 2 only (never used for calibration): leave-one-joint-out prediction, 4 rotations. Models fitted on
     the other three joints: (C) constant probability; (L) two-class latent mixture (the hidden-state structure
     of this paper: a well-located class with success p_g and a mislocated class with p_b). Criterion:
     out-of-sample log predictive score; additional prediction: sign of the conditional-success trend.
B.3  Clark & Jouaneh (validation only): first-attempt and two-attempt yields predicted from the calibration
     ranges of p_N and e (nominal joints), compared with the published yields.
Writes ../data/qu2024_fig12_counts.csv and ../results/qu_reanalysis.csv, qu_lojo.csv, clark_check.csv.
"""
import os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, binom
from params import EPISTEMIC

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results'); DATA = os.path.join(HERE, '..', 'data')
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)

D = {'M1': {'T1': [10, 8, 2, 0], 'T2': [15, 5, 0, 0], 'T3': [14, 5, 1, 0], 'Nut': [20, 0, 0, 0]},
     'M2': {'T1': [3, 2, 0, 15], 'T2': [4, 3, 1, 12], 'T3': [4, 2, 0, 14], 'Nut': [4, 0, 0, 16]},
     'M3': {'T1': [15, 5, 0, 0], 'T2': [16, 3, 1, 0], 'T3': [18, 2, 0, 0], 'Nut': [20, 0, 0, 0]}}
B = 10_000
sig = lambda x: 1 / (1 + np.exp(-x))


def geo(p):
    return np.array([p, (1 - p) * p, (1 - p) ** 2 * p, (1 - p) ** 3])


def ll(c, pr):
    c = np.asarray(c, float)
    return float(sum(ci * np.log(max(pi, 1e-300)) for ci, pi in zip(c, pr) if ci > 0))


def p_hat(c):
    c = np.asarray(c, float)
    den = c[0] + 2 * c[1] + 3 * c[2] + 3 * c[3]
    return c[:3].sum() / den if den > 0 else 1.0


def G2_const(c):
    c = np.asarray(c, float); n = c.sum()
    Lsat = float(sum(ci * np.log(ci / n) for ci in c if ci > 0))
    return 2 * (Lsat - ll(c, geo(p_hat(c))))


def mix_probs(w, pg, pb):
    return w * geo(pg) + (1 - w) * geo(pb)


def fit_mix(c):
    f = lambda x: -ll(c, mix_probs(sig(x[0]), sig(x[1]), sig(x[2])))
    best = min((minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
                for x0 in ([0, 2, -2], [1, 1, -3], [-1, 3, -1], [0, 0.5, -6], [2, -1, -8])), key=lambda r: r.fun)
    return sig(best.x), -best.fun


def cond_success(c):
    c = np.asarray(c, float); n = c.sum()
    risk = [n, n - c[0], n - c[0] - c[1]]
    return [c[i] / risk[i] if risk[i] > 0 else np.nan for i in range(3)]


def main():
    rng = np.random.default_rng(4242)
    # counts file
    rows = [dict(method=m, joint=j, success_attempt1=v[0], success_attempt2=v[1], success_attempt3=v[2],
                 failed_all_three=v[3], n=sum(v),
                 source='Qu et al. 2024, Automation 5(2):50-67, Fig. 12; digitized from the publisher image (3255x2554 px)')
            for m, dd in D.items() for j, v in dd.items()]
    pd.DataFrame(rows).to_csv(os.path.join(DATA, 'qu2024_fig12_counts.csv'), index=False)

    # ---------------- B.1
    res = []
    for m, dd in D.items():
        c = np.sum(list(dd.values()), axis=0)
        G = G2_const(c); p0 = p_hat(c); n = int(c.sum())
        Gb = np.array([G2_const(rng.multinomial(n, geo(p0))) for _ in range(B)])
        Gj = sum(G2_const(v) for v in dd.values())
        Gjb = np.zeros(B)
        for v in dd.values():
            pj = p_hat(v)
            Gjb += np.array([G2_const(rng.multinomial(20, geo(pj))) for _ in range(B)])
        (w, pg, pb), Lm = fit_mix(c)
        Ls = float(sum(ci * np.log(ci / n) for ci in c if ci > 0))
        cs = cond_success(c)
        def noninc(v):
            x = [y for y in cond_success(v) if not np.isnan(y)]
            return all(x[i + 1] <= x[i] + 1e-12 for i in range(len(x) - 1))
        dec_all = all(noninc(v) for v in dd.values())
        res.append(dict(method=m, counts='/'.join(map(str, c.astype(int))), cond_success_1=cs[0], cond_success_2=cs[1],
                        cond_success_3=cs[2], p_constant=p0, G2_pooled=G, df_pooled=2, p_asym_pooled=chi2.sf(G, 2),
                        p_boot_pooled=(1 + (Gb >= G - 1e-12).sum()) / (B + 1), G2_joint=Gj, df_joint=8,
                        p_asym_joint=chi2.sf(Gj, 8), p_boot_joint=(1 + (Gjb >= Gj - 1e-12).sum()) / (B + 1),
                        mix_w=w, mix_pg=pg, mix_pb=pb, LL_mix=Lm, LL_sat=Ls, LL_const=ll(c, geo(p0)),
                        AIC_const=-2 * ll(c, geo(p0)) + 2, AIC_mix=-2 * Lm + 6,
                        cond_success_nonincreasing_in_every_joint=bool(dec_all)))
    R1 = pd.DataFrame(res)
    R1.to_csv(os.path.join(OUT, 'qu_reanalysis.csv'), index=False)

    # ---------------- B.2 leave one joint out (Method 2)
    lo = []
    for m in ('M2', 'M1', 'M3'):
        dd = D[m]
        for held in dd:
            train = np.sum([v for j, v in dd.items() if j != held], axis=0)
            test = np.asarray(dd[held], float)
            pc = p_hat(train)
            (w, pg, pb), _ = fit_mix(train)
            Sc = ll(test, geo(pc)); Sl = ll(test, mix_probs(w, pg, pb))
            pred_cs = cond_success(mix_probs(w, pg, pb) * 1000)
            trend_pred = 'decreasing' if pred_cs[2] < pred_cs[0] - 1e-6 else 'non-decreasing'
            obs = cond_success(test)
            obs_v = [x for x in obs if not np.isnan(x)]
            trend_obs = ('decreasing' if len(obs_v) >= 2 and obs_v[-1] < obs_v[0] else 'non-decreasing')
            lo.append(dict(method=m, held_out=held, train_counts='/'.join(map(str, train.astype(int))),
                           test_counts='/'.join(map(str, test.astype(int))), p_const=pc, mix_w=w, mix_pg=pg, mix_pb=pb,
                           logscore_const=Sc, logscore_latent=Sl, diff_latent_minus_const=Sl - Sc,
                           trend_predicted=trend_pred, trend_observed=trend_obs, primary=(m == 'M2')))
    R2 = pd.DataFrame(lo)
    R2.to_csv(os.path.join(OUT, 'qu_lojo.csv'), index=False)

    # ---------------- B.3 Clark & Jouaneh 2025 (cross-domain validation, nominal joints)
    pN_lo, pN_hi = EPISTEMIC['pN'][:2]; e_lo, e_hi = EPISTEMIC['e'][:2]
    q_lo, q_hi = (1 - e_hi) * pN_lo, (1 - e_lo) * pN_hi
    q_nom = (1 - EPISTEMIC['e'][2]) * EPISTEMIC['pN'][2]
    cj = [dict(quantity='first-attempt yield (Method 2, per run of 9 targets)', observed='0.78-0.89 (7/9-8/9)',
               predicted_range=f'{q_lo:.3f}-{q_hi:.3f}', nominal=f'{q_nom:.3f}',
               inside=bool(q_lo <= 7 / 9 and 8 / 9 <= q_hi),
               note='binomial 95% predictive interval at nominal q: '
                    f'{binom.ppf(.025, 9, q_nom):.0f}-{binom.ppf(.975, 9, q_nom):.0f} of 9'),
          dict(quantity='cumulative yield within two attempts', observed='1.00 (27/27)',
               predicted_range=f'{1-(1-q_lo)**2:.3f}-{1-(1-q_hi)**2:.3f}', nominal=f'{1-(1-q_nom)**2:.3f}',
               inside=bool(1 - (1 - q_lo) ** 2 <= 1.0),
               note=f'P(27/27 | nominal) = {(1-(1-q_nom)**2)**27:.3f}; P(27/27 | lower end) = {(1-(1-q_lo)**2)**27:.3f}')]
    pd.DataFrame(cj).to_csv(os.path.join(OUT, 'clark_check.csv'), index=False)

    pd.set_option('display.width', 250)
    print(R1.round(4).T.to_string())
    print(R2.round(3).to_string())
    print(pd.DataFrame(cj).to_string())


if __name__ == '__main__':
    main()
