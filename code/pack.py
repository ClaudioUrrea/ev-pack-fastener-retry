"""Pack level: closed-form moments under theta_pack ~ Beta, damage probability by Gauss-Jacobi quadrature,
quantiles by FFT convolution with an explicit discretization bound, and value of pack-history information.

Conditional on theta, joints are independent; pi(theta) = (1-theta, theta(1-fS), theta fS) is affine in theta,
so E[X | theta] and E[X^2 | theta] are affine in theta and all pack moments follow from E[theta], E[theta^2].
"""
import numpy as np
from scipy.special import roots_jacobi, gammaln
from scipy.stats import gamma as gamma_dist
from params import CLASSES, CA_CV, K_CAP
from model import joint_eval, prior_state


def beta_ab(mu, nu):
    return mu * nu, (1 - mu) * nu


def beta_quadrature(mu, nu, m=64):
    """Nodes/weights for E[f(theta)], theta ~ Beta(mu nu, (1-mu) nu); exact for polynomials of degree < 2m."""
    if nu > 1e6:                                   # degenerate Beta: theta known
        return np.array([mu]), np.array([1.0])
    a, b = beta_ab(mu, nu)
    x, w = roots_jacobi(m, b - 1, a - 1)          # weight (1-x)^(b-1) (1+x)^(a-1) on [-1,1]
    th = (x + 1) / 2
    w = w / w.sum()
    return th, w


def _affine(P, R):
    """For per-state results R (n,3): coefficients (alpha, beta) with sum_s pi_s(theta) R_s = alpha + beta theta."""
    fS = P['fS']
    alpha = R[:, 0]
    beta = -R[:, 0] + (1 - fS) * R[:, 1] + fS * R[:, 2]
    return alpha, beta


def class_parts(P, cls_spec, t_oh, eta, design, spec, b0_mean=None, **kw):
    """Affine-in-theta coefficients of one joint class (per parameter set)."""
    r = joint_eval(P, cls_spec['tman'], t_oh, eta, design, spec, b0_mean=b0_mean, **kw)
    dm = r['Estall'] * r['prim']['d']
    out = {'n': cls_spec['n'], 'Cd': r['prim']['Cd'], 'strategy': r['strategy_choice']}
    for key, R in (('X', r['EX']), ('X2', r['EX2']), ('dmg', dm), ('esc', r['P_esc']), ('att', r['EA']), ('G', r['G'])):
        out[key] = _affine(P, R)
    return out


def select_parts(parts_list, idx):
    """Per-sample selection among alternative parts (idx: (n,) index into parts_list)."""
    out = dict(parts_list[0])
    for key in ('X', 'X2', 'dmg', 'esc', 'att', 'G'):
        out[key] = tuple(np.take_along_axis(np.stack([p[key][j] for p in parts_list]), idx[None, :], 0)[0]
                         for j in (0, 1))
    return out


def class_J(P, parts):
    """Class contribution to the pack objective, E_theta[n (X + C_d dmg)]."""
    Eth = P['mu_theta']
    return parts['n'] * ((parts['X'][0] + parts['X'][1] * Eth) + parts['Cd'] * (parts['dmg'][0] + parts['dmg'][1] * Eth))


def assemble(P, parts_by_class, quad=64, pdmg=True):
    """Pack metrics from class parts: closed-form moments and quadrature damage probability."""
    n = len(P['pN'])
    mu, nu = P['mu_theta'], P['nu']
    Eth = mu
    Eth2 = mu ** 2 + mu * (1 - mu) / (nu + 1)
    Vth = Eth2 - Eth ** 2
    ET = np.zeros(n); EVc = np.zeros(n); Bsum = np.zeros(n); Edmg = np.zeros(n); Jd = np.zeros(n)
    Nesc = np.zeros(n); Natt = np.zeros(n)
    for c, pt in parts_by_class.items():
        nc = pt['n']; al, be = pt['X']; ga, de = pt['X2']; da, db = pt['dmg']
        ET += nc * (al + be * Eth)
        EVc += nc * (ga + de * Eth - (al ** 2 + 2 * al * be * Eth + be ** 2 * Eth2))
        Bsum += nc * be
        Edmg += nc * (da + db * Eth); Jd += nc * pt['Cd'] * (da + db * Eth)
        Nesc += nc * (pt['esc'][0] + pt['esc'][1] * Eth); Natt += nc * (pt['att'][0] + pt['att'][1] * Eth)
    VarB = Bsum ** 2 * Vth
    VarT = EVc + VarB
    Pnd = np.full(n, np.nan)
    if pdmg:
        for i in range(n):
            th, w = beta_quadrature(mu[i], nu[i], quad)
            lg = np.zeros_like(th)
            for pt in parts_by_class.values():
                lg += pt['n'] * np.log(np.clip(pt['G'][0][i] + th * pt['G'][1][i], 1e-300, None))
            Pnd[i] = (w * np.exp(lg)).sum()
    return dict(ET=ET, VarT=VarT, SDT=np.sqrt(VarT), frac_between=VarB / VarT, Edmg=Edmg, Pdmg=1 - Pnd,
                J=ET + Jd, Jdmg=Jd, Nesc=Nesc, Natt=Natt)


def pack_eval(P, t_oh, eta, design, policy_spec, classes=CLASSES, quad=64, b0_mean=None, pdmg=True, **kw):
    """Closed-form pack metrics for arrays of parameter sets. policy_spec may be a dict class -> spec."""
    parts = {c: class_parts(P, sc, t_oh, eta, design, policy_spec[c] if isinstance(policy_spec, dict) else policy_spec,
                            b0_mean=b0_mean, **kw) for c, sc in classes.items()}
    out = assemble(P, parts, quad, pdmg)
    out['per_class'] = {c: dict(strategy=p['strategy']) for c, p in parts.items()}
    return out


def pack_eval_oracle_theta(P, t_oh, eta, design, policy_spec, classes=CLASSES, m=24, **kw):
    """Expected objective when the policy knows theta_pack (perfect pack-history information).

    E_theta[ J(theta | policy built with prior pi(theta)) ], by Gauss-Jacobi quadrature over theta.
    """
    n = len(P['pN'])
    J = np.zeros(n); ET = np.zeros(n); Pd = np.zeros(n)
    for i in range(n):
        Pi = {k: np.array([v[i]]) for k, v in P.items()}
        th, w = beta_quadrature(Pi['mu_theta'][0], Pi['nu'][0], m)
        for tk, wk in zip(th, w):
            # condition on theta: degenerate Beta at tk (nu -> inf), policy prior = tk
            Pk = dict(Pi); Pk['mu_theta'] = np.array([tk]); Pk['nu'] = np.array([1e9])
            r = pack_eval(Pk, t_oh, eta, design, policy_spec, classes, quad=4, b0_mean=np.array([tk]), **kw)
            J[i] += wk * r['J'][0]; ET[i] += wk * r['ET'][0]
    return dict(J=J, ET=ET)


# ---------------------------------------------------------------------------------------------- quantiles
def pack_quantiles(P1, t_oh, eta, design, policy_spec, probs=(0.5, 0.95, 0.99), classes=CLASSES,
                   dx=0.05, m_theta=32, **kw):
    """Quantiles of pack time T (excl. damage cost) for ONE parameter set, by FFT convolution.

    Each joint's continuous time is binned on a grid of width dx (attempt-sum cdf differences; escalation
    shift rounded to the nearest bin), and the sum of the U and I parts is binned twice, so every joint carries at most 2 dx of placement
    error; the pack quantile is therefore within +/- 2 J dx of the exact one (J joints) -- 'bound'.
    """
    P = {k: np.atleast_1d(np.asarray(v, float))[:1] for k, v in P1.items()}
    mom = pack_eval(P, t_oh, eta, design, policy_spec, classes, **kw)
    Tmax = mom['ET'][0] + 25 * mom['SDT'][0] + 50
    N = int(2 ** np.ceil(np.log2(Tmax / dx + 1)))
    th_nodes, th_w = beta_quadrature(P['mu_theta'][0], P['nu'][0], m_theta)
    joint_pmfs = {}
    k_sh = 1 / CA_CV ** 2
    J_total = 0
    for c, spec_c in classes.items():
        spec = policy_spec[c] if isinstance(policy_spec, dict) else policy_spec
        r = joint_eval(P, spec_c['tman'], t_oh, eta, design, spec, events=True, **kw)
        prim = r['prim']; H = prim['H'][0]; mu = prim['mu'][0]; ti = r['t_insp'][0]
        pmf_s = np.zeros((3, N))
        cache = {}
        for w, evs in r['events']:
            for (nU, nI, esc, pr) in evs:
                p = (w * pr)[0]
                if not p.any():
                    continue
                key = (nU, nI)
                if key not in cache:
                    cache[key] = _attempt_sum_pmf(nU, nI, k_sh, mu, dx, N)
                base = cache[key]
                for s in range(3):
                    if p[s] <= 0:
                        continue
                    shift = int(round((ti + esc * H[s]) / dx))
                    pmf_s[s] += p[s] * np.roll(base, shift)
        joint_pmfs[c] = (pmf_s, spec_c['n'])
        J_total += spec_c['n']
    cdf_mix = np.zeros(N)
    fS = P['fS'][0]
    for tk, wk in zip(th_nodes, th_w):
        pi = np.array([1 - tk, tk * (1 - fS), tk * fS])
        F = np.ones(N, complex)
        for c, (pmf_s, nc) in joint_pmfs.items():
            pj = pi @ pmf_s
            F *= np.fft.fft(pj) ** nc
        pk = np.real(np.fft.ifft(F))
        pk = np.clip(pk, 0, None)
        cdf_mix += wk * np.cumsum(pk)
    grid = (np.arange(N) + 0.5) * dx
    q = {p: float(np.interp(p, cdf_mix, grid)) for p in probs}
    return dict(q=q, bound=2 * J_total * dx, mass=float(cdf_mix[-1]), ET=float(mom['ET'][0]),
                SDT=float(mom['SDT'][0]), grid=grid, cdf=cdf_mix)


def _attempt_sum_pmf(nU, nI, k_sh, mu, dx, N):
    """pmf on the grid of Gamma(nU k, muU/k) + Gamma(nI k, muI/k) (sum of i.i.d. attempt durations)."""
    edges = np.arange(N + 1) * dx
    def g(nn, m):
        if nn == 0:
            z = np.zeros(N); z[0] = 1.0; return z
        return np.diff(gamma_dist.cdf(edges, nn * k_sh, scale=m / k_sh))
    a, b = g(nU, mu[0]), g(nI, mu[1])
    if nI == 0:
        return a
    if nU == 0:
        return b
    return np.clip(np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b))), 0, None)
