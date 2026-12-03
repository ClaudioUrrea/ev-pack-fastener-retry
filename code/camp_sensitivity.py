"""Campaign C5: Sobol indices on the closed forms, between-pack variance, value of
information (theta_pack EVPI, failure signature, inspection break-even time) and retry thresholds by class.

Sobol: only epistemic inputs (13, independent, uniform); design fixed at nominal, scenario t_oh = 90 s,
eta = 0.95; outputs J (s-eq per pack), E[T] and P(damage per pack) of the Bayes-optimal policy.
Estimators: first order (Saltelli et al. 2010), total (Jansen 1999); scrambled Sobol' points (seed 2026);
N = 2^12, 2^13, 2^14 for convergence; bootstrap 95 % CI (B = 500); automatic checks S_i <= S_Ti within CI
and no negative index outside its CI.
"""
import os, sys, time
import numpy as np, pandas as pd
from scipy.stats import qmc
from scipy.special import roots_jacobi
from params import *
from pack import pack_eval, beta_quadrature, assemble
from model import (joint_eval, joint_primitives, Lattice, solve_dp, policy_osla, belief, _logL, prior_state,
                   inspection_lik, U, I, STOP)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
DES = DESIGN_NOMINAL
NJ = sum(c['n'] for c in CLASSES.values())


def f_model(U01, t_oh=90.0, eta=0.95, chunk=8192):
    P = from_unit(U01)
    out = {'J': [], 'ET': [], 'Pdmg': []}
    for s in range(0, len(P['pN']), chunk):
        Pc = {k: v[s:s + chunk] for k, v in P.items()}
        r = pack_eval(Pc, t_oh, eta, DES, ('dp',))
        for k in out:
            out[k].append(r[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def sobol_run(m_list=(12, 13, 14), seed=2026, B=500):
    d = len(EPI_NAMES)
    rows = []
    for m in m_list:
        t0 = time.time()
        N = 2 ** m
        X = qmc.Sobol(2 * d, scramble=True, seed=seed).random(N)
        A, Bm = X[:, :d], X[:, d:]
        mats = [A, Bm] + [np.where(np.arange(d) == i, Bm, A) for i in range(d)]
        Y = f_model(np.vstack(mats))
        rng = np.random.default_rng(seed + m)
        for out in ('J', 'ET', 'Pdmg'):
            y = Y[out].reshape(d + 2, N)
            fA, fB, fAB = y[0], y[1], y[2:]
            def est(idx):
                a, b, ab = fA[idx], fB[idx], fAB[:, idx]
                V = np.var(np.r_[a, b], ddof=1)
                Si = (b * (ab - a)).mean(1) / V
                STi = 0.5 * ((a - ab) ** 2).mean(1) / V
                return Si, STi
            Si, STi = est(np.arange(N))
            bs = [est(rng.integers(0, N, N)) for _ in range(B)]
            Sb = np.array([b[0] for b in bs]); Tb = np.array([b[1] for b in bs])
            for i, nm in enumerate(EPI_NAMES):
                lo, hi = np.quantile(Sb[:, i], [.025, .975]); tlo, thi = np.quantile(Tb[:, i], [.025, .975])
                rows.append(dict(N=N, output=out, input=nm, S1=Si[i], S1_lo=lo, S1_hi=hi, ST=STi[i], ST_lo=tlo, ST_hi=thi,
                                 check_S1_le_ST=bool(lo <= thi), check_no_negative=bool(hi >= 0 and thi >= 0),
                                 sum_S1=Si.sum()))
        print(f'Sobol N=2^{m}: {time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'sobol.csv'), index=False)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ VoI
def stack(seeds):
    Ps = [draw(s) for s in seeds]
    return {k: np.concatenate([p[k] for p in Ps]) for k in Ps[0]}


def evpi_theta(P, t_oh, eta, spec=('dp',), m=16):
    """EVPI of theta_pack: J(policy with population prior) - E_theta[J(policy that knows theta)]."""
    n = len(P['pN'])
    J0 = pack_eval(P, t_oh, eta, DES, spec, pdmg=False)['J']
    TH = np.zeros((n, m)); W = np.zeros((n, m))
    for i in range(n):
        th, w = beta_quadrature(P['mu_theta'][i], P['nu'][i], m)
        TH[i], W[i] = th, w
    Jk = np.zeros(n)
    for k in range(m):
        Pk = dict(P); Pk['mu_theta'] = TH[:, k]; Pk['nu'] = np.full(n, 1e9)
        Jk += W[:, k] * pack_eval(Pk, t_oh, eta, DES, spec, b0_mean=TH[:, k], pdmg=False)['J']
    # same policy evaluated pack by pack under the prior (consistency check: equals J0 by linearity)
    return J0, Jk


def voi(rows):
    P = stack(SEEDS['eval'])
    for t_oh in T_OH:
        for eta in ETA:
            J0, Jk = evpi_theta(P, t_oh, eta)
            for i, sd in enumerate(SEEDS['eval']):
                rows.append(dict(campaign='C5_voi', quantity='EVPI_theta_pack_s', t_oh=t_oh, eta=str(eta), seed=sd,
                                 value=J0[i] - Jk[i], J_prior=J0[i]))
        # value of the failure signature (Bayes and switching), eta in {0.8, 0.95, 1.0} vs none
        base = pack_eval(P, t_oh, None, DES, ('dp',), pdmg=False)['J']
        base_sw = pack_eval(P, t_oh, None, DES, ('dp_switch', K_CAP), pdmg=False)['J']
        for eta in (0.8, 0.95, 1.0):
            Je = pack_eval(P, t_oh, eta, DES, ('dp',), pdmg=False)['J']
            Jsw = pack_eval(P, t_oh, eta, DES, ('dp_switch', K_CAP), pdmg=False)['J']
            for i, sd in enumerate(SEEDS['eval']):
                rows.append(dict(campaign='C5_voi', quantity='value_signature_s', t_oh=t_oh, eta=str(eta), seed=sd,
                                 value=base[i] - Je[i], J_prior=base[i]))
                rows.append(dict(campaign='C5_voi', quantity='value_signature_switch_s', t_oh=t_oh, eta=str(eta), seed=sd,
                                 value=base_sw[i] - Jsw[i], J_prior=base_sw[i]))
        # inspection break-even time per joint: J is affine in t_insp (policy unaffected) ->
        # t_insp* = (J_noinsp - J_insp(t_insp = 0)) / number of joints
        Jn = pack_eval(P, t_oh, 0.95, DES, ('dp',), inspect=False, pdmg=False)['J']
        for sg in DESIGN_GRID['sigma']:
            for ps in DESIGN_GRID['psi']:
                d = dict(DES); d.update(sigma=sg, psi=ps, t_insp=0.0)
                Ji = pack_eval(P, t_oh, 0.95, d, ('dp',), pdmg=False)['J']
                for i, sd in enumerate(SEEDS['eval']):
                    rows.append(dict(campaign='C5_voi', quantity='t_insp_breakeven_s_per_joint', t_oh=t_oh, eta='0.95',
                                     seed=sd, sigma=sg, psi=ps, value=(Jn[i] - Ji[i]) / NJ, J_prior=Jn[i]))
        print('VoI t_oh', t_oh, 'done', flush=True)


# ------------------------------------------------------------------------------------------------ thresholds
def thresholds(rows):
    """Retry thresholds of the Bayes rule at the nominal point (T3): for each class, scenario and inspection
    outcome, the chosen strategy and the number of failures tolerated before escalation along pure
    histories (only torque stalls / only engagement failures / any failure when no signature)."""
    P = as_arrays(nominal())[0]
    for t_oh in T_OH:
        for eta in ETA:
            for c, sc in CLASSES.items():
                prim = joint_primitives(P, sc['tman'], t_oh, eta, DES)
                pi = prior_state(P['mu_theta'], P['fS'])
                Lo = inspection_lik(DES['sigma'], DES['psi'], 1)
                for o, onm in ((None, 'no inspection'), (0, 'cleared'), (1, 'flagged')):
                    b0 = pi if o is None else (pi * Lo[:, o, :]) / (pi * Lo[:, o, :]).sum()
                    best, bv = U, None
                    for a in (U, I):
                        _, v = solve_dp(Lattice([a], eta, K_CAP), prim, b0, eta)
                        if bv is None or v[0] < bv - 1e-12:
                            best, bv = a, v[0]
                    lat = Lattice([best], eta, K_CAP)
                    act, _ = solve_dp(lat, prim, b0, eta)
                    def first_stop(path_t):
                        for dd in range(K_CAP + 1):
                            node = tuple(dd if t == path_t else 0 for t in range(lat.m))
                            if dd == K_CAP or act[dd][lat.index[dd][node]][0] == STOP:
                                return dd
                    if eta is None:
                        kF = first_stop(0); kTS = kEF = np.nan
                    else:
                        kEF = first_stop(0); kTS = first_stop(1); kF = np.nan
                    rows.append(dict(t_oh=t_oh, eta=str(eta), cls=c, inspection=onm,
                                     strategy='informed' if best == I else 'uninformed',
                                     k_failures_no_signature=kF, k_stalls=kTS, k_engagement_failures=kEF,
                                     cap=K_CAP, b0_nominal=b0[0, 0], b0_degraded=b0[0, 1], b0_seized=b0[0, 2]))


def threshold_map(rows):
    """F3: k* (failures tolerated; no signature, no inspection) over theta x C_h/c_a at the nominal point."""
    P0 = as_arrays(nominal())[0]
    sc = CLASSES['cover_screw']
    tman = sc['tman'][0] + P0['tman_q'][0] * (sc['tman'][1] - sc['tman'][0])
    for th in np.linspace(0.02, 0.6, 30):
        for ratio in np.linspace(1.0, 30.0, 30):
            P = dict(P0); P['mu_theta'] = np.array([th])
            t_oh = ratio * P['ca'][0] - tman
            if t_oh < 0:
                continue
            for eta in (None, 0.95):
                prim = joint_primitives(P, sc['tman'], t_oh, eta, DES)
                b0 = prior_state(P['mu_theta'], P['fS'])
                lat = Lattice([U], eta, K_CAP)
                act, _ = solve_dp(lat, prim, b0, eta)
                t_last = lat.m - 1
                k = next(dd for dd in range(K_CAP + 1)
                         if dd == K_CAP or act[dd][lat.index[dd][tuple(dd if t == t_last else 0 for t in range(lat.m))]][0] == STOP)
                rows.append(dict(theta=th, Ch_over_ca=ratio, t_oh=t_oh, eta=str(eta), k_star=k))


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    t0 = time.time()
    if part in ('voi', 'all'):
        rows = []; voi(rows)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'C5_voi_long.csv'), index=False)
    if part in ('thr', 'all'):
        r = []; thresholds(r); pd.DataFrame(r).to_csv(os.path.join(OUT, 'thresholds_T3.csv'), index=False)
        r = []; threshold_map(r); pd.DataFrame(r).to_csv(os.path.join(OUT, 'threshold_map_F3.csv'), index=False)
    if part in ('sobol', 'all'):
        sobol_run()
    print(f'done in {time.time()-t0:.0f}s')
