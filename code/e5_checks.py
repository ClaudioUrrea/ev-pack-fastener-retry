"""Theory checks (Appendix B of the paper): contrast every result of Section 3 with the model in model.py (unchanged).

numpy only.  Usage:  python3 e5_checks.py [A B C D E F G H I J]   (default: all parts)
Sample sets: 'E4 ranges' = the 2000 parameter sets of E4 T2 (seed 12345); 'H2 relaxed' = 600 sets
(seed 20261202) with m_D, m_S in [0.2, 5] so that H2 can fail.
  A  Theorem 1: OSLA = exact DP under H1, H3, H4 for every prior used by the model (no inspection,
     cleared, flagged), with and without H2 (H2 deliberately relaxed in a second sample set);
     DP action = OSLA action node by node; stopping set is an up-set of the count lattice.
  B  Corollary 1 (no signature): DP value = min_k J(k) for ALL samples (no hypothesis needed);
     identity J(k+1) - J(k) = -P(reach k) G(b_k); under H1, H3, H4: G(b_k) nonincreasing and
     k* = min{k : G(b_k) <= 0}.
  C  Proposition 1: stylized counterexample outside H3, E4 worst case (gap 0.25 %) reproduced, and the worst
     calibrated case after a flag.
  D  Threshold structure with signature: eta = 1 (DP action independent of engagement failures) and
     nominal thresholds per class / inspection outcome (contrast with E4 T3).
  E  Proposition 2: quantile bracketing (joint and pack) on simulated empirical distributions.
  F  Algorithm 1: lattice sizes C(K+m, m) and run times.
  G  Proposition 1: gap outside H1, H3, H4 broken down by sample set, prior (inspection outcome) and strategy.
  H  End-to-end gap of the closed rule (strategy per inspection outcome + OSLA) against the exact optimum.
  I  Corollary 2: comparative statics of k* (no signature) and of the escalation set (signature); scale invariance.
  J  Proposition 3: value of the failure signature (monotone in eta, zero at eta = 1/2, symmetric) and of the
     inspection (monotone in sigma and psi); adaptivity gain = value of the signature.
Writes ../results/e5_checks_<part>.csv; prints a log.
"""
import os, sys, glob, time, csv, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from params import *   # noqa: F401,F403
from model import *    # noqa: F401,F403
from model import _logL

OUT = os.path.join(HERE, '..', 'results'); os.makedirs(OUT, exist_ok=True)
D0 = dict(DESIGN_NOMINAL)
rows = []


def rec(check, value, ref, tol, note=''):
    v = np.asarray(value, float); r = np.asarray(ref, float)
    diff = float(np.max(np.abs(v - r))) if v.size else 0.0
    ok = diff <= tol
    rows.append(dict(check=check, value=float(np.max(np.abs(v))) if v.size else float('nan'),
                     reference=float(np.max(np.abs(r))), max_abs_diff=diff, tol=tol, pass_=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {check}: diff={diff:.3g}  {note}", flush=True)


def info(msg):
    print('      ' + msg, flush=True)


def gain(prim, a):
    """g_s = q_s^a H_s - r_s^a d_s C_d  (one-step net gain per state, before the attempt cost)."""
    return prim['q'][a] * prim['H'] - prim['r'][a] * prim['d'] * prim['Cd'][:, None]


def hyps(prim, a):
    p = prim['q'][a] / (1 - prim['e'][a])
    H1 = (p[:, 0] >= p[:, 1]) & (p[:, 1] >= p[:, 2])
    H2 = (prim['d'][:, 0] <= prim['d'][:, 1]) & (prim['d'][:, 1] <= prim['d'][:, 2])
    g = gain(prim, a)
    H3 = (g[:, 0] >= g[:, 1] - 1e-12) & (g[:, 1] >= g[:, 2] - 1e-12)
    H4 = np.ptp(prim['e'][a], 1) < 1e-15
    return H1, H2, H3, H4


def priors(P, design):
    pi = prior_state(P['mu_theta'], P['fS']); n = len(P['pN'])
    Lo = inspection_lik(design['sigma'], design['psi'], n)
    out = [('none', pi)]
    for o, lab in ((0, 'cleared'), (1, 'flagged')):
        po = pi * Lo[:, o, :]
        out.append((lab, po / po.sum(1, keepdims=True)))
    return out


def J_policy(lat, prim, b0, pol, eta):
    ro = evaluate(lat, prim, b0, pol, eta)
    return (b0 * (ro['EX'] + ro['Estall'] * prim['d'] * prim['Cd'][:, None])).sum(1)


def J_fixed(b0, prim, a, k):
    """Closed form of a fixed limit k with strategy a, no signature (Lemma 1)."""
    q = prim['q'][a]; lam_ = 1 - q
    c = prim['mu'][:, a:a + 1] + prim['r'][a] * prim['d'] * prim['Cd'][:, None]
    Js = c * (1 - lam_ ** k) / q + prim['H'] * lam_ ** k
    return (b0 * Js).sum(1)


def node_G(lat, prim, b0, eta, a):
    logL = _logL(lat, prim, eta)
    return [[osla_gain(prim, belief(lat, node, b0, logL), a) for node in L] for L in lat.layers]


def write(part):
    fn = os.path.join(OUT, f'e5_checks_{part}.csv')
    with open(fn, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f'-> {fn} ({len(rows)} rows)', flush=True)


def sample_sets():
    # 'E4 ranges' = the SAME 2000 parameter sets as E4 T2 (06 code/verify.py: default_rng(12345))
    S = {'E4 ranges': from_unit(np.random.default_rng(12345).random((2000, len(EPI_NAMES))))}
    rng = np.random.default_rng(20261202)
    N = 600
    P2 = from_unit(rng.random((N, len(EPI_NAMES))))
    P2['mD'] = rng.uniform(0.2, 5.0, N); P2['mS'] = rng.uniform(0.2, 5.0, N)   # H2 can fail
    S['H2 relaxed'] = P2
    return S


# ================================================================================================ A
def part_A():
    worst_in, worst_out, n_in, n_in_noH2 = 0.0, 0.0, 0, 0
    mism, upv = 0, 0
    for tag, P in sample_sets().items():
        for c, sc in CLASSES.items():
            for t_oh in T_OH:
                for eta in ETA:
                    prim = joint_primitives(P, sc['tman'], t_oh, eta, D0)
                    for a in (U, I):
                        H1, H2, H3, H4 = hyps(prim, a); inn = H1 & H3 & H4
                        lat = Lattice([a], eta, K_CAP)
                        for lab, b0 in priors(P, D0):
                            act, V = solve_dp(lat, prim, b0, eta)
                            Jo = J_policy(lat, prim, b0, policy_osla(prim, a), eta)
                            gap = (Jo - V) / V
                            if inn.any():
                                worst_in = max(worst_in, float(np.abs(gap[inn]).max()))
                            if (~inn).any():
                                worst_out = max(worst_out, float(gap[~inn].max()))
                            n_in += int(inn.sum()); n_in_noH2 += int((inn & ~H2).sum())
                            Gs = node_G(lat, prim, b0, eta, a)
                            for d in range(lat.K):
                                for i in range(len(lat.layers[d])):
                                    G = Gs[d][i]; stopO = G <= 0
                                    clear = np.abs(G) > 1e-9
                                    mism += int(np.sum(inn & clear & (stopO != (act[d][i] == STOP))))
                                    for t in range(lat.m):
                                        Gc = Gs[d + 1][lat.child(d, i, t)]
                                        upv += int(np.sum(inn & stopO & (Gc > 1e-12)))
        info(f'set "{tag}" done')
    rec('Thm 1: max |gap| OSLA vs DP inside H1,H3,H4 (all priors, both sets)', worst_in, 0.0, 1e-12,
        f'{n_in} (sample, class, t_oh, eta, strategy, prior) cases; {n_in_noH2} of them violate H2')
    rec('Thm 1: H2 not required (cases inside H1,H3,H4 with H2 false > 0)', float(n_in_noH2 > 0), 1.0, 0)
    rec('Thm 1: DP action = OSLA action at every node (inside, |G|>1e-9)', mism, 0, 0)
    rec('Thm 1: stopping set is an up-set (closedness) inside H1,H3,H4', upv, 0, 0)
    info(f'max gap outside H1,H3,H4 over all priors: {worst_out:.6g} (E4, root prior only: 0.0024547)')
    rows.append(dict(check='info: max gap outside (all priors)', value=worst_out, reference=0.0024547070444391693,
                     max_abs_diff=float('nan'), tol=float('nan'), pass_=True, note='not a pass/fail check'))


# ================================================================================================ B
def part_B():
    worst_val, worst_id, mono, kclose, nonuni_in, nonuni_out, n_out = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
    for tag, P in sample_sets().items():
        for c, sc in CLASSES.items():
            for t_oh in T_OH:
                prim = joint_primitives(P, sc['tman'], t_oh, None, D0)
                for a in (U, I):
                    H1, H2, H3, H4 = hyps(prim, a); inn = H1 & H3 & H4
                    lat = Lattice([a], None, K_CAP)
                    for lab, b0 in priors(P, D0):
                        _, V = solve_dp(lat, prim, b0, None)
                        Jk = np.stack([J_fixed(b0, prim, a, k) for k in range(K_CAP + 1)], 1)
                        worst_val = max(worst_val, float(np.max(np.abs(Jk.min(1) - V) / V)))
                        lam_ = 1 - prim['q'][a]; h = gain(prim, a) - prim['mu'][:, a:a + 1]
                        reach = np.stack([(b0 * lam_ ** k).sum(1) for k in range(K_CAP)], 1)
                        Gk = np.stack([(b0 * lam_ ** k * h).sum(1) for k in range(K_CAP)], 1) / reach
                        dJ = np.diff(Jk, axis=1)
                        worst_id = max(worst_id, float(np.max(np.abs(dJ + reach * Gk) / Jk[:, :1])))
                        if inn.any():
                            mono = max(mono, float(np.max(np.diff(Gk[inn], axis=1))))
                            kstar = np.where((Gk <= 0).any(1), np.argmax(Gk <= 0, 1), K_CAP)
                            Jcf = Jk[np.arange(len(kstar)), kstar]
                            kclose = max(kclose, float(np.max(np.abs(Jcf[inn] - Jk[inn].min(1)) / Jk[inn].min(1))))
                        sg = np.sign(np.where(np.abs(dJ) < 1e-12 * Jk[:, :1], 0, dJ))
                        # unimodal = J never decreases after it has increased (dJ: -,...,-,+,...,+)
                        bad = np.any(np.maximum.accumulate(sg > 0, axis=1)[:, :-1] & (sg[:, 1:] < 0), axis=1)
                        nonuni_in += int(np.sum(inn & bad)); nonuni_out += int(np.sum(~inn & bad))
                        n_out += int((~inn).sum())
    rec('Cor 1: DP value = min_k J(k), all samples, no hypothesis (rel.)', worst_val, 0.0, 1e-12)
    rec('Lemma 2: J(k+1)-J(k) = -P(reach k) G(b_k) (rel. to J(0))', worst_id, 0.0, 1e-12)
    rec('Cor 1: G(b_k) nonincreasing in k inside H1,H3,H4 (max increment)', max(mono, 0.0), 0.0, 1e-12)
    rec('Cor 1: k* = min{k: G(b_k)<=0} attains min J inside H1,H3,H4 (rel.)', kclose, 0.0, 1e-12)
    rec('Cor 1: J(k) unimodal inside H1,H3,H4 (count of violations)', nonuni_in, 0, 0)
    info(f'outside H1,H3,H4: {nonuni_out} of {n_out} cases with a non-unimodal J(k)')
    rows.append(dict(check='info: non-unimodal J(k) outside H1,H3,H4', value=nonuni_out, reference=n_out,
                     max_abs_diff=float('nan'), tol=float('nan'), pass_=True, note='count / cases'))
    # Lemma 1 against the exact evaluator (with damage term), nominal parameters
    Pn = as_arrays(nominal())[0]
    for c, sc in CLASSES.items():
        prim = joint_primitives(Pn, sc['tman'], 90.0, None, D0); b0 = prior_state(Pn['mu_theta'], Pn['fS'])
        lat = Lattice([U], None, K_CAP)
        for k in (0, 1, 3, 7):
            rec(f'Lemma 1: closed form J(k={k}) vs exact evaluator ({c})',
                J_fixed(b0, prim, U, k), J_policy(lat, prim, b0, policy_fixed(lat, k, U, 1), None), 1e-9)


# ================================================================================================ C
def chain_report(P, tman, t_oh, design, a, tag):
    prim = joint_primitives(P, tman, t_oh, None, design); b0 = prior_state(P['mu_theta'], P['fS'])
    lat = Lattice([a], None, K_CAP)
    _, V = solve_dp(lat, prim, b0, None)
    Jo = J_policy(lat, prim, b0, policy_osla(prim, a), None)
    Jk = np.stack([J_fixed(b0, prim, a, k) for k in range(K_CAP + 1)], 1)[0]
    lam_ = 1 - prim['q'][a][0]; h = (gain(prim, a) - prim['mu'][:, a:a + 1])[0]
    Gk = np.array([(b0[0] * lam_ ** k * h).sum() / (b0[0] * lam_ ** k).sum() for k in range(K_CAP)])
    k_osla = int(np.argmax(Gk <= 0)) if (Gk <= 0).any() else K_CAP
    info(f'[{tag}] p^a = {np.round(prim["q"][a][0] / (1 - prim["e"][a][0]), 4)}, H = {np.round(prim["H"][0], 2)}, '
         f'mu = {prim["mu"][0, a]:.3g}, g = {np.round(gain(prim, a)[0], 3)}, prior = {np.round(b0[0], 4)}')
    info(f'[{tag}] sign of G(b_k), k=0..10: {"".join("+" if g > 0 else "-" for g in Gk[:11])}; '
         f'k_OSLA = {k_osla}, k* = {int(Jk.argmin())}; J(k_OSLA) = {Jk[k_osla]:.4f}, min J = {Jk.min():.4f}')
    return float((Jo[0] - V[0]) / V[0]), Jk, k_osla


def part_C():
    # (1) stylized: H1, H2, H4 hold; H3 fails because escalating a seized joint is expensive
    P = {k: np.array([v]) for k, v in dict(mu_theta=0.999, nu=10.0, fS=1 / 6, pN=0.9, uD=1 / 3, uS=0.3, e=0.0,
                                         dN=0.0, mD=1.0, mS=1.0, ca=10.0, tman_q=0.0, mh=20.0).items()}
    Ds = dict(D0); Ds['lam'] = 0.0
    prim = joint_primitives(P, (10.0, 10.0), 10.0, None, Ds)
    H1, H2, H3, H4 = hyps(prim, U)
    info(f'stylized: H1={bool(H1[0])} H2={bool(H2[0])} H3={bool(H3[0])} H4={bool(H4[0])}')
    gap, Jk, k_osla = chain_report(P, (10.0, 10.0), 10.0, Ds, U, 'stylized')
    rec('Prop 1 (stylized): OSLA strictly suboptimal outside H3 (gap > 0)', float(gap > 1e-6), 1.0, 0,
        f'relative gap {gap:.4%}')
    rows.append(dict(check='info: stylized gap', value=gap, reference=float('nan'), max_abs_diff=float('nan'),
                     tol=float('nan'), pass_=True, note=f'k_OSLA={k_osla}, k*={int(Jk.argmin())}'))
    # (2) E4 worst case reproduced (verify.py: rng 12345, 2000 samples, module_bolt, informed, t_oh 30)
    rng = np.random.default_rng(12345)
    Ps = from_unit(rng.random((2000, len(EPI_NAMES))))
    tm = CLASSES['module_bolt']['tman']
    prim = joint_primitives(Ps, tm, 30.0, None, D0); b0 = prior_state(Ps['mu_theta'], Ps['fS'])
    lat = Lattice([I], None, K_CAP)
    _, V = solve_dp(lat, prim, b0, None)
    gaps = (J_policy(lat, prim, b0, policy_osla(prim, I), None) - V) / V
    j = int(np.argmax(gaps))
    rec('Prop 1 (E4 worst case): max gap reproduced', gaps[j], 0.0024547070444391693, 1e-12)
    Pj = {k: v[j:j + 1] for k, v in Ps.items()}
    info('worst-case parameters: ' + ', '.join(f'{k}={float(v[0]):.4g}' for k, v in Pj.items()))
    H1, H2, H3, H4 = hyps(prim, I)
    info(f'worst case: H1={bool(H1[j])} H2={bool(H2[j])} H3={bool(H3[j])} H4={bool(H4[j])}')
    chain_report(Pj, tm, 30.0, D0, I, 'E4 worst')
    # (3) calibrated counterexample with an inspection posterior: flagged joint, informed strategy, t_oh 30 s
    P = sample_sets()['E4 ranges']
    prim = joint_primitives(P, tm, 30.0, None, D0)
    b0 = dict(priors(P, D0))['flagged']
    lat = Lattice([I], None, K_CAP)
    _, V = solve_dp(lat, prim, b0, None)
    gaps = (J_policy(lat, prim, b0, policy_osla(prim, I), None) - V) / V
    j = int(np.argmax(gaps))
    H1, H2, H3, H4 = hyps(prim, I)
    info('flagged worst-case parameters: ' + ', '.join(f'{k}={float(v[j]):.4g}' for k, v in P.items()))
    info(f'flagged worst case: H1={bool(H1[j])} H2={bool(H2[j])} H3={bool(H3[j])} H4={bool(H4[j])}; '
         f'gap {gaps[j]:.4%}; posterior after a flag {np.round(b0[j], 4)}')
    Lo = inspection_lik(D0['sigma'], D0['psi'], 1)
    Pj = {k: v[j:j + 1] for k, v in P.items()}
    primj = joint_primitives(Pj, tm, 30.0, None, D0)
    pij = prior_state(Pj['mu_theta'], Pj['fS']) * Lo[:, 1, :]; pij = pij / pij.sum(1, keepdims=True)
    latj = Lattice([I], None, K_CAP); _, Vj = solve_dp(latj, primj, pij, None)
    Jk = np.stack([J_fixed(pij, primj, I, k) for k in range(K_CAP + 1)], 1)[0]
    hj = (gain(primj, I) - primj['mu'][:, 1:2])[0]
    phi = 1 - primj['q'][I][0]
    Gk = np.array([(pij[0] * phi ** k * hj).sum() / (pij[0] * phi ** k).sum() for k in range(K_CAP)])
    ko = int(np.argmax(Gk <= 0)) if (Gk <= 0).any() else K_CAP
    info(f'[flagged] p^I = {np.round(primj["q"][I][0] / (1 - primj["e"][I][0]), 4)}, C_h = {np.round(primj["H"][0], 2)}, '
         f'c^I = {primj["mu"][0, 1]:.4g}, g = {np.round(gain(primj, I)[0], 3)}, h = {np.round(hj, 3)}')
    info(f'[flagged] sign of G(b_k), k=0..12: {"".join("+" if g > 0 else "-" for g in Gk[:13])}; k_OSLA = {ko}, '
         f'k* = {int(Jk.argmin())}; J(k_OSLA) = {Jk[ko]:.3f}, min J = {Jk.min():.3f}, DP = {Vj[0]:.3f}')
    rec('Prop 1 (calibrated, flagged, informed, 30 s): gap of the extracted case', (Jk[ko] - Jk.min()) / Jk.min(),
        gaps[j], 1e-12, f'gap {gaps[j]:.4%}')


# ================================================================================================ D
def part_D():
    P = sample_sets()['E4 ranges']
    dep = 0; ncase = 0
    for c, sc in CLASSES.items():
        for t_oh in T_OH:
            prim = joint_primitives(P, sc['tman'], t_oh, 1.0, D0)
            for a in (U, I):
                H1, H2, H3, H4 = hyps(prim, a); inn = H1 & H3 & H4
                lat = Lattice([a], 1.0, K_CAP)
                for lab, b0 in priors(P, D0):
                    act, V = solve_dp(lat, prim, b0, 1.0)
                    for d in range(lat.K):
                        for i, (nE, nT) in enumerate(lat.layers[d]):
                            ref = act[nT][lat.index[nT][(0, nT)]]
                            dep += int(np.sum(inn & (act[d][i] != ref)))
                    ncase += int(inn.sum())
    rec('eta=1, H1,H3,H4: DP action independent of engagement-failure count', dep, 0, 0, f'{ncase} cases')
    # nominal thresholds (contrast with E4 T3)
    Pn = as_arrays(nominal())[0]
    for eta in (None, 0.95):
        for c, sc in CLASSES.items():
            prim = joint_primitives(Pn, sc['tman'], 90.0, eta, D0)
            for lab, b0 in priors(Pn, D0):
                best = None
                for a in (U, I):
                    lat = Lattice([a], eta, K_CAP); act, V = solve_dp(lat, prim, b0, eta)
                    if best is None or V[0] < best[2][0] - 1e-12:
                        best = (a, lat, V, act)
                a, lat, V, act = best
                hy = hyps(prim, a); inside = bool(hy[0][0] & hy[2][0] & hy[3][0])
                sname = 'U' if a == U else 'I'
                if eta is None:
                    st = [d for d in range(lat.K + 1) if act[d][0][0] == STOP]
                    info(f'eta=None 90 s {c:16s} {lab:8s}: strategy {sname}, k* = {st[0]} (H1,H3,H4: {inside})')
                else:
                    tau = []
                    for nE in range(0, K_CAP + 1):
                        t = [nT for nT in range(0, K_CAP - nE + 1)
                             if act[nE + nT][lat.index[nE + nT][(nE, nT)]][0] == STOP]
                        tau.append(t[0] if t else None)
                    nE0 = next((nE for nE in range(K_CAP + 1) if tau[nE] == 0), None)
                    info(f'eta=0.95 90 s {c:16s} {lab:8s}: strategy {sname}, stalls to escalate tau(0)={tau[0]}, '
                         f'tau(5)={tau[5]}, tau(10)={tau[10]}; engagement failures alone to escalate: {nE0} '
                         f'(H1,H3,H4: {inside})')


# ================================================================================================ E
def sim_joint_part(rng, prim, a, k, s, row=0):
    q = prim['q'][a][row][s]
    G = rng.geometric(q)
    A = np.minimum(G, k); Z = G > k
    shape = 1 / CA_CV ** 2; scale = prim['mu'][row, a] * CA_CV ** 2
    dur = np.zeros(len(s))
    m = A > 0
    dur[m] = rng.gamma(shape * A[m], scale)
    return dur, Z, prim['H'][row][s]


def Q(x, p):
    return float(np.quantile(x, p, method='inverted_cdf'))


def part_E():
    rng = np.random.default_rng(777)
    Pn = as_arrays(nominal())[0]
    b0 = prior_state(Pn['mu_theta'], Pn['fS'])[0]
    q = 0.95
    viol = 0; tests = 0
    # joint level, module bolt, 90 s, fixed k (uninformed)
    prim = joint_primitives(Pn, CLASSES['module_bolt']['tman'], 90.0, None, D0)
    Hmin = float(prim['H'][0].min())
    for k in range(1, 7):
        s = rng.choice(3, size=400000, p=b0)
        dur, Z, Hs = sim_joint_part(rng, prim, U, k, s)
        T = dur + Z * Hs; pe = Z.mean()
        phi = 1 - prim['q'][U][0]; pe_exact = float((b0 * phi ** k).sum())
        info(f'joint k={k}: exact P(esc) = {pe_exact:.4f} (Monte Carlo {pe:.4f})')
        q95 = Q(T, q)
        if pe > 1 - q:
            ok = q95 >= Hmin; bound = f'>= H_min = {Hmin:.1f}'
        else:
            qq = q / (1 - pe); ub = Q(dur[~Z], qq); ok = q95 <= ub; bound = f'<= Q_{qq:.4f}(A|no esc.) = {ub:.1f}'
        viol += int(not ok); tests += 1
        info(f'joint k={k}: P(esc)={pe:.4f}, Q95(T)={q95:.1f} s  [{bound}]')
    # pack level, fixed k, three t_oh
    a_b, b_b = Pn['mu_theta'][0] * Pn['nu'][0], (1 - Pn['mu_theta'][0]) * Pn['nu'][0]
    for t_oh in T_OH:
        for k in (1, 3):
            npk = 40000
            th = rng.beta(a_b, b_b, npk)
            A_ = np.zeros(npk); N_ = np.zeros(npk); T_ = np.zeros(npk); Hlo, Hhi = np.inf, 0.0
            for c, sc in CLASSES.items():
                pr = joint_primitives(Pn, sc['tman'], t_oh, None, D0)
                Hlo = min(Hlo, float(pr['H'][0].min())); Hhi = max(Hhi, float(pr['H'][0].max()))
                u = rng.random((npk, sc['n']))
                s = np.where(u < th[:, None] * Pn['fS'][0], 2, np.where(u < th[:, None], 1, 0)).ravel()
                dur, Z, Hs = sim_joint_part(rng, pr, U, k, s)
                A_ += dur.reshape(npk, -1).sum(1); N_ += Z.reshape(npk, -1).sum(1)
                T_ += (dur + Z * Hs).reshape(npk, -1).sum(1)
            lo = Hlo * Q(N_, q); hi = Q(A_, 0.975) + Hhi * Q(N_, 0.975); q95 = Q(T_, q)
            ok = lo <= q95 <= hi; viol += int(not ok); tests += 1
            info(f'pack t_oh={t_oh:.0f} k={k}: P(N>=1)={np.mean(N_ >= 1):.3f}, Q95(N)={Q(N_, q):.0f}, '
                 f'Q95(T)={q95:.0f} s in [{lo:.0f}, {hi:.0f}]')
    rec('Prop 2: quantile bracketing holds on all empirical distributions', viol, 0, 0, f'{tests} cases')


# ================================================================================================ F
def part_F():
    rng = np.random.default_rng(5)
    P = from_unit(rng.random((200, len(EPI_NAMES))))
    prim95 = joint_primitives(P, CLASSES['module_bolt']['tman'], 90.0, 0.95, D0)
    primN = joint_primitives(P, CLASSES['module_bolt']['tman'], 90.0, None, D0)
    b0 = prior_state(P['mu_theta'], P['fS'])
    for strategies, eta, K, prim in (([U], None, 30, primN), ([U], 0.95, 30, prim95), ([U, I], None, 30, primN),
                                     ([U, I], 0.95, 12, prim95), ([U, I], 0.95, 20, prim95)):
        lat = Lattice(strategies, eta, K)
        nn = sum(len(L) for L in lat.layers)
        t0 = time.time(); solve_dp(lat, prim, b0, eta); dt = time.time() - t0
        rec(f'Alg 1: nodes = C(K+m, m) (m={lat.m}, K={K})', nn, math.comb(K + lat.m, lat.m), 0,
            f'{dt:.2f} s for 200 parameter sets (vectorized)')


# ================================================================================================ G
def part_G():
    """Breakdown of the OSLA-DP gap OUTSIDE H1, H3, H4 by sample set, prior and strategy (Proposition 1)."""
    for tag, P in sample_sets().items():
        for lab_want in ('none', 'cleared', 'flagged'):
            for a, nm in ((U, 'U'), (I, 'I')):
                worst, where, npos, nout = 0.0, '', 0, 0
                for c, sc in CLASSES.items():
                    for t_oh in T_OH:
                        for eta in ETA:
                            prim = joint_primitives(P, sc['tman'], t_oh, eta, D0)
                            H1, H2, H3, H4 = hyps(prim, a); out = ~(H1 & H3 & H4)
                            if not out.any():
                                continue
                            b0 = dict(priors(P, D0))[lab_want]
                            lat = Lattice([a], eta, K_CAP)
                            _, V = solve_dp(lat, prim, b0, eta)
                            gap = (J_policy(lat, prim, b0, policy_osla(prim, a), eta) - V) / V
                            npos += int(np.sum(out & (gap > 1e-9))); nout += int(out.sum())
                            if gap[out].max() > worst:
                                worst = float(gap[out].max()); where = f'{c}, t_oh={t_oh:.0f}, eta={eta}'
                rows.append(dict(check=f'gap outside: {tag} | prior {lab_want} | strategy {nm}', value=worst,
                                 reference=float('nan'), max_abs_diff=float('nan'), tol=float('nan'), pass_=True,
                                 note=f'max at {where}; positive gap in {npos} of {nout} cases outside'))
                info(f'{tag:10s} prior={lab_want:8s} {nm}: max gap outside {worst:.4%} ({where}); '
                     f'positive in {npos}/{nout}')


# ================================================================================================ H
def part_H():
    """End-to-end gap of the implementable closed rule: strategy chosen per inspection outcome by comparing the
    OSLA values of U and I, then OSLA stopping; reference = min over strategies of the exact DP value (E4 'bayes').
    Also the variant of model.joint_eval 'osla' (strategy chosen by the DP root value).  E4 ranges only."""
    P = sample_sets()['E4 ranges']
    for lab_want in ('none', 'cleared', 'flagged'):
        w1, w2, where, ninn = 0.0, 0.0, '', 0
        cert = [0, 0]
        for c, sc in CLASSES.items():
            for t_oh in T_OH:
                for eta in ETA:
                    prim = joint_primitives(P, sc['tman'], t_oh, eta, D0)
                    b0 = dict(priors(P, D0))[lab_want]
                    V, Jo, inn = {}, {}, {}
                    for a in (U, I):
                        lat = Lattice([a], eta, K_CAP)
                        V[a] = solve_dp(lat, prim, b0, eta)[1]
                        Jo[a] = J_policy(lat, prim, b0, policy_osla(prim, a), eta)
                        h = hyps(prim, a); inn[a] = h[0] & h[2] & h[3]
                    Vopt = np.minimum(V[U], V[I])
                    rule = np.minimum(Jo[U], Jo[I])                        # closed rule, strategy by OSLA value
                    alt = np.where(V[I] < V[U] - 1e-12, Jo[I], Jo[U])     # model.joint_eval 'osla'
                    g1 = (rule - Vopt) / Vopt; g2 = (alt - Vopt) / Vopt
                    both = inn[U] & inn[I]; ninn += int(both.sum())
                    chosen_ok = np.where(Jo[I] < Jo[U], inn[I], inn[U])
                    cert[0] += int(chosen_ok.sum()); cert[1] += len(chosen_ok)
                    if both.any():
                        rec(f'H: closed rule = optimum when H1,H3,H4 hold for U and I ({c}, {t_oh:.0f} s, eta={eta}, {lab_want})',
                            np.abs(g1[both]).max(), 0.0, 1e-12)
                    if g1.max() > w1:
                        w1 = float(g1.max()); where = f'{c}, t_oh={t_oh:.0f}, eta={eta}'
                    w2 = max(w2, float(g2.max()))
        rows.append(dict(check=f'end-to-end gap, prior {lab_want}', value=w1, reference=w2, max_abs_diff=float('nan'),
                         tol=float('nan'), pass_=True, note=f'value: closed rule (max at {where}); reference: joint_eval osla'))
        info(f'prior={lab_want:8s}: max end-to-end gap closed rule {w1:.4%} ({where}); joint_eval "osla" {w2:.4%}')
        rows.append(dict(check=f'certified share, prior {lab_want}', value=cert[0] / cert[1], reference=cert[1],
                         max_abs_diff=float('nan'), tol=float('nan'), pass_=True,
                         note='share of cases where the strategy chosen by the closed rule satisfies H1, H3, H4 (Theorem 1 applies)'))
        info(f'prior={lab_want:8s}: Theorem 1 certifies the chosen strategy in {cert[0]} of {cert[1]} cases ({cert[0] / cert[1]:.2%})')


# ================================================================================================ I
def kstar_closed(prim, a, b0):
    """Formula (6): first k < K with G(b_k) <= 0, else K (no signature)."""
    phi = 1 - prim['q'][a]; h = gain(prim, a) - prim['mu'][:, a:a + 1]
    Gk = np.stack([(b0 * phi ** k * h).sum(1) for k in range(K_CAP)], 1)
    return np.where((Gk <= 0).any(1), np.argmax(Gk <= 0, 1), K_CAP)


def part_I():
    P = sample_sets()['E4 ranges']
    viol, tested, moved = {}, {}, {}

    def cmp(name, k0, k1, mask, sign):            # sign -1: expect k1 <= k0 ; +1: expect k1 >= k0
        bad = mask & ((k1 > k0) if sign < 0 else (k1 < k0))
        viol[name] = viol.get(name, 0) + int(bad.sum()); tested[name] = tested.get(name, 0) + int(mask.sum())
        moved[name] = moved.get(name, 0) + int((mask & (k1 != k0)).sum())

    def inn(pr, a):
        h = hyps(pr, a); return h[0] & h[2] & h[3]

    for c, sc in CLASSES.items():
        tm = sc['tman']
        for t_oh in T_OH:
            prim = joint_primitives(P, tm, t_oh, None, D0)
            pri = dict(priors(P, D0))
            for a in (U, I):
                m0 = inn(prim, a); k0 = kstar_closed(prim, a, pri['none'])
                P1 = dict(P); P1['mu_theta'] = P['mu_theta'] + 0.10
                cmp('(a) prevalence mu_theta +0.10 -> k* nonincreasing', k0,
                    kstar_closed(prim, a, prior_state(P1['mu_theta'], P1['fS'])), m0, -1)
                cmp('(a) flagged vs cleared, same strategy (sigma+psi>=1) -> k* nonincreasing',
                    kstar_closed(prim, a, pri['cleared']), kstar_closed(prim, a, pri['flagged']), m0, -1)
                P2 = dict(P); P2['ca'] = 1.2 * P['ca']; pr2 = joint_primitives(P2, tm, t_oh, None, D0)
                cmp('(b) attempt time c_a x1.2 -> k* nonincreasing', k0, kstar_closed(pr2, a, pri['none']), m0 & inn(pr2, a), -1)
                if a == I:
                    D5 = dict(D0); D5['kappa'] = 1.0; pr5 = joint_primitives(P, tm, t_oh, None, D5)
                    cmp('(b) informed overhead kappa 0.5 -> 1.0 -> k* nonincreasing', k0, kstar_closed(pr5, a, pri['none']),
                        m0 & inn(pr5, a), -1)
                P3 = dict(P); P3['mh'] = P['mh'] + 1.0; pr3 = joint_primitives(P3, tm, t_oh, None, D0)
                cmp('(c) seized multiplier m_h +1 -> k* nondecreasing', k0, kstar_closed(pr3, a, pri['none']), m0 & inn(pr3, a), +1)
                D4 = dict(D0); D4['lam'] = 2 * D0['lam']; pr4 = joint_primitives(P, tm, t_oh, None, D4)
                cmp('(c) damage weight lambda x2 -> k* nonincreasing', k0, kstar_closed(pr4, a, pri['none']), m0 & inn(pr4, a), -1)
        for tA, tB in ((30.0, 90.0), (90.0, 300.0)):
            pA = joint_primitives(P, tm, tA, None, D0); pB = joint_primitives(P, tm, tB, None, D0)
            for a in (U, I):
                cond = np.all(pA['q'][a] >= D0['lam'] * pA['r'][a] * pA['d'], axis=1)
                kA = kstar_closed(pA, a, prior_state(P['mu_theta'], P['fS']))
                kB = kstar_closed(pB, a, prior_state(P['mu_theta'], P['fS']))
                both = inn(pA, a) & inn(pB, a)
                cmp('(d) t_oh up, q_s >= lambda r_s d_s for all s -> k* nondecreasing', kA, kB, both & cond, +1)
                n = 'info (d) t_oh up WITHOUT the condition: cases with k* decreasing'
                viol[n] = viol.get(n, 0) + int((both & ~cond & (kB < kA)).sum()); tested[n] = tested.get(n, 0) + int((both & ~cond).sum())
    for name in viol:
        if name.startswith('info'):
            rows.append(dict(check=name, value=viol[name], reference=tested[name], max_abs_diff=float('nan'),
                             tol=float('nan'), pass_=True, note='count / cases (not a pass/fail check)'))
            info(f'{name}: {viol[name]} of {tested[name]}')
        else:
            rec(f'Cor 2 {name}', viol[name], 0, 0, f'{tested[name]} cases inside H1,H3,H4 at both values; k* moved in {moved[name]}')
    # scale invariance: multiplying every time (c_a, t_man range, t_oh) by the same factor leaves k* unchanged
    sc_bad, sc_n = 0, 0
    for c, sc in CLASSES.items():
        for t_oh in T_OH:
            for a in (U, I):
                p1 = joint_primitives(P, sc['tman'], t_oh, None, D0)
                P7 = dict(P); P7['ca'] = 1.7 * P['ca']
                p7 = joint_primitives(P7, (1.7 * sc['tman'][0], 1.7 * sc['tman'][1]), 1.7 * t_oh, None, D0)
                b0 = prior_state(P['mu_theta'], P['fS'])
                sc_bad += int(np.sum(kstar_closed(p1, a, b0) != kstar_closed(p7, a, b0))); sc_n += len(P['ca'])
    rec('Cor 2 (e) scale invariance: k* unchanged when all times x1.7', sc_bad, 0, 0, f'{sc_n} cases (no hypothesis needed)')
    # with signature: escalation sets are nested (eta = 0.95; module bolt; 90 s; 400 sets)
    Ps = {k: v[:400] for k, v in P.items()}
    prim = joint_primitives(Ps, CLASSES['module_bolt']['tman'], 90.0, 0.95, D0)
    pri = dict(priors(Ps, D0))
    P1 = dict(Ps); P1['mu_theta'] = Ps['mu_theta'] + 0.10
    nest = 0; ncase = 0
    for a in (U, I):
        lat = Lattice([a], 0.95, K_CAP); m0 = inn(prim, a)
        for bA, bB in ((pri['none'], prior_state(P1['mu_theta'], P1['fS'])), (pri['cleared'], pri['flagged'])):
            GA = node_G(lat, prim, bA, 0.95, a); GB = node_G(lat, prim, bB, 0.95, a)
            for d in range(lat.K + 1):
                for i in range(len(lat.layers[d])):
                    nest += int(np.sum(m0 & (GA[d][i] <= 0) & (GB[d][i] > 1e-12)))
            ncase += int(m0.sum())
    rec('Cor 2 with signature: escalation set grows with prevalence and after a flag (nodes violating inclusion)',
        nest, 0, 0, f'{ncase} (set, strategy, comparison) cases, all 496 nodes')


# ================================================================================================ J
def part_J():
    """Proposition 3 (Blackwell garbling): optimal value monotone in eta on [1/2, 1], equal to the no-signature
    value at eta = 1/2 and symmetric; optimal value with inspection monotone in sigma and psi (sigma + psi >= 1),
    equal to the no-inspection value at sigma + psi = 1.  Exact DP values (Algorithm 1), no hypothesis needed."""
    P = sample_sets()['E4 ranges']
    etas = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    worst_half, worst_mono, worst_sym, worst_mono_w, ncase = 0.0, 0.0, 0.0, 0.0, 0
    vos = []
    for c, sc in CLASSES.items():
        for t_oh in T_OH:
            Wd = {}
            for lab, b0 in priors(P, D0):
                Vn = {}
                for a in (U, I):
                    V = {}
                    for eta in [None] + etas + [0.3]:
                        prim = joint_primitives(P, sc['tman'], t_oh, eta, D0)
                        V[eta] = solve_dp(Lattice([a], eta, K_CAP), prim, b0, eta)[1]
                    worst_half = max(worst_half, float(np.max(np.abs(V[0.5] - V[None]) / V[None])))
                    worst_sym = max(worst_sym, float(np.max(np.abs(V[0.3] - V[0.7]) / V[0.7])))
                    for e1, e2 in zip(etas[:-1], etas[1:]):
                        worst_mono = max(worst_mono, float(np.max((V[e2] - V[e1]) / V[e1])))
                    Vn[a] = V; ncase += len(b0)
                Wd[lab] = {eta: np.minimum(Vn[U][eta], Vn[I][eta]) for eta in [None] + etas}
                for e1, e2 in zip(etas[:-1], etas[1:]):
                    worst_mono_w = max(worst_mono_w, float(np.max((Wd[lab][e2] - Wd[lab][e1]) / Wd[lab][e1])))
                if lab == 'none' and t_oh == 90.0:
                    vos.append((Wd[lab][None] - Wd[lab][0.95]) / Wd[lab][None])
    rec('Prop 3(a): V(eta = 1/2) = V(no signature) (rel.)', worst_half, 0.0, 1e-12, f'{ncase} cases')
    rec('Prop 3(a): V(eta) = V(1 - eta) (rel., eta = 0.3 vs 0.7)', worst_sym, 0.0, 1e-12)
    rec('Prop 3(a): V non-increasing in eta on [1/2, 1], fixed strategy (max rel. increase)', max(worst_mono, 0.0), 0.0, 1e-12)
    rec('Prop 3(a): same with the strategy chosen per inspection outcome', max(worst_mono_w, 0.0), 0.0, 1e-12)
    v = np.concatenate(vos)
    info(f'value of the signature eta = 0.95 per joint (90 s, no inspection, strategy chosen): median {np.median(v):.3%}, '
         f'P95 {np.quantile(v, 0.95):.3%}, max {v.max():.3%}')
    rows.append(dict(check='info: value of signature eta=0.95, 90 s, per joint (median, max)', value=float(np.median(v)),
                     reference=float(v.max()), max_abs_diff=float('nan'), tol=float('nan'), pass_=True, note='relative to J'))
    # inspection: W(sigma, psi) = sum_o P(o) min_a V_a(b_0^o)   (t_insp is a constant and is left out)
    Ps = {k: v_[:600] for k, v_ in P.items()}
    grid = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    bad, nonin, ncmp = 0.0, 0.0, 0
    for eta in (None, 0.95):
        for c in ('cover_screw', 'module_bolt'):
            prim = joint_primitives(Ps, CLASSES[c]['tman'], 90.0, eta, D0)
            pi = prior_state(Ps['mu_theta'], Ps['fS'])
            Vs = {}

            def Vmin(b):
                return np.minimum(*[solve_dp(Lattice([a], eta, K_CAP), prim, b, eta)[1] for a in (U, I)])
            W0 = Vmin(pi)
            W = {}
            for sg in grid:
                for ps in grid:
                    if sg + ps < 1 - 1e-12:
                        continue
                    Lo = inspection_lik(sg, ps, len(pi))
                    tot = np.zeros(len(pi))
                    for o in (0, 1):
                        po = pi * Lo[:, o, :]; Po = po.sum(1)
                        tot += Po * Vmin(po / np.maximum(Po[:, None], 1e-300))
                    W[(sg, ps)] = tot
                    if abs(sg + ps - 1) < 1e-12:
                        nonin = max(nonin, float(np.max(np.abs(tot - W0) / W0)))
            for (sg, ps), w in W.items():
                for (sg2, ps2), w2 in W.items():
                    if sg2 >= sg and ps2 >= ps and (sg2, ps2) != (sg, ps):
                        bad = max(bad, float(np.max((w2 - w) / w))); ncmp += 1
    rec('Prop 3(b): uninformative inspection (sigma + psi = 1) = no inspection (rel.)', nonin, 0.0, 1e-12)
    rec('Prop 3(b): optimal value non-increasing in sigma and psi (max rel. increase)', max(bad, 0.0), 0.0, 1e-12,
        f'{ncmp} ordered pairs x 600 sets, eta in {{none, 0.95}}, cover screw and module bolt, 90 s')


if __name__ == '__main__':
    parts = sys.argv[1:] or list('ABCDEFGHIJ')
    for p in parts:
        rows.clear(); t0 = time.time()
        print(f'===== part {p}', flush=True)
        {'A': part_A, 'B': part_B, 'C': part_C, 'D': part_D, 'E': part_E, 'F': part_F, 'G': part_G, 'H': part_H, 'I': part_I, 'J': part_J}[p]()
        print(f'      ({time.time() - t0:.1f} s)', flush=True)
        write(p)
