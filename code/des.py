"""Discrete-event Monte Carlo simulation of whole packs (verification only; lesson R2-4).

Every attempt draws its own duration from the class Gamma distribution (lesson R2-10); outcomes, signatures,
inspection results, damage and theta_pack are sampled; the policy is the same action table that the exact
evaluator uses.  Optional generative deviations for robustness: wear, state-dependent engagement failure,
and extra within-pack correlation (Gaussian copula on joint states).
"""
import numpy as np
from params import CLASSES, CA_CV, K_CAP
from model import (joint_primitives, prior_state, inspection_lik, Lattice, solve_dp, policy_osla,
                   policy_fixed, policy_first_stall, belief, _logL, U, I, STOP)


def _machine(lat, policy, prim, b0, eta_b):
    """Flatten a lattice + policy (one parameter set) into global node arrays."""
    offs = np.cumsum([0] + [len(L) for L in lat.layers])
    G = offs[-1]
    act = np.full(G, STOP); child = np.full((G, lat.m), -1); depth = np.zeros(G, int)
    logL = _logL(lat, prim, eta_b)
    for d, L in enumerate(lat.layers):
        for i, node in enumerate(L):
            g = offs[d] + i
            depth[g] = d
            if d < lat.K:
                b = belief(lat, node, b0, logL)
                act[g] = int(np.asarray(policy(d, node, b)).reshape(-1)[0])
                for t in range(lat.m):
                    child[g, t] = offs[d + 1] + lat.child(d, i, t)
    tidx = np.full((2, 2), -1)
    for t, (a, y) in enumerate(lat.types):
        tidx[a, 1 if y == 'TS' else 0] = t
    return dict(act=act, child=child, types=lat.types, tidx=tidx)


def build_machines(P1, cls_tman, t_oh, eta, design, spec, inspect=True, K=K_CAP):
    """One machine per inspection outcome for a single parameter set (dict of length-1 arrays)."""
    prim = joint_primitives(P1, cls_tman, t_oh, eta, design)
    pi = prior_state(P1['mu_theta'], P1['fS'])
    kind = spec[0]
    use_insp = inspect and kind in ('fixed_io', 'osla', 'osla_noCd', 'dp', 'dp_switch')
    Lo = inspection_lik(design['sigma'], design['psi'], 1) if use_insp else np.ones((1, 1, 3))
    ms = []
    for o in range(Lo.shape[1]):
        po = pi * Lo[:, o, :]; b0 = po / po.sum(1, keepdims=True)
        if kind == 'fixed':
            lat = Lattice([U], None, K); pol = policy_fixed(lat, spec[1], U, 1); eb = None
        elif kind == 'fixed_a':
            lat = Lattice([spec[2]], None, K); pol = policy_fixed(lat, spec[1], spec[2], 1); eb = None
        elif kind == 'fixed_io':
            a = spec[3 + o] if len(spec) > 3 else (U if o == 0 else I)
            lat = Lattice([a], None, K); pol = policy_fixed(lat, spec[1 + o], a, 1); eb = None
        elif kind == 'first_stall':
            lat = Lattice([U], eta, K); pol = policy_first_stall(lat, spec[1], 1); eb = eta
        elif kind in ('osla', 'osla_noCd', 'dp'):
            best_v, best = None, None
            for a in (U, I):
                _, v = solve_dp(Lattice([a], eta, K), prim, b0, eta, decide_Cd=(kind != 'osla_noCd'))
                if best_v is None or v[0] < best_v - 1e-12:
                    best_v, best = v[0], a
            lat = Lattice([best], eta, K); eb = eta
            if kind == 'dp':
                act, _ = solve_dp(lat, prim, b0, eta)
                pol = (lambda act, lat: (lambda d, node, b: act[d][lat.index[d][node]]))(act, lat)
            else:
                pol = policy_osla(prim, best, decide_Cd=(kind != 'osla_noCd'))
        elif kind == 'dp_switch':
            lat = Lattice([U, I], eta, spec[1] if len(spec) > 1 else 12); eb = eta
            act, _ = solve_dp(lat, prim, b0, eta)
            pol = (lambda act, lat: (lambda d, node, b: act[d][lat.index[d][node]]))(act, lat)
        ms.append(_machine(lat, pol, prim, b0, eb))
    return ms, prim, Lo[0], use_insp


def simulate(P1, t_oh, eta, design, spec, n_packs, seed, classes=CLASSES, wear=None, e_state=None,
             copula_rho=0.0, chunk=20000, eta_true=None, P_true=None):
    """Simulate n_packs; returns arrays T (time incl. inspection), D (damage events), C (objective).
    The policy is built with P1 and eta (believed); outcomes use P_true, eta_true, e_state, wear if given."""
    rng = np.random.default_rng(seed)
    P1 = {k: np.atleast_1d(np.asarray(v, float))[:1] for k, v in P1.items()}
    PT = P1 if P_true is None else {k: np.atleast_1d(np.asarray(v, float))[:1] for k, v in P_true.items()}
    eta_t = eta if eta_true is None else eta_true
    a_b = PT['mu_theta'][0] * PT['nu'][0]; b_b = (1 - PT['mu_theta'][0]) * PT['nu'][0]
    built = {c: build_machines(P1, sc['tman'], t_oh, eta, design, spec[c] if isinstance(spec, dict) else spec)
             for c, sc in classes.items()}
    T_all, D_all, C_all = [], [], []
    for start in range(0, n_packs, chunk):
        m = min(chunk, n_packs - start)
        theta = rng.beta(a_b, b_b, m)
        T = np.zeros(m); D = np.zeros(m); C = np.zeros(m)
        for c, sc in classes.items():
            ms, prim, Lo, use_insp = built[c]
            nj = sc['n']
            if e_state is not None or P_true is not None:
                tp = joint_primitives(PT, sc['tman'], t_oh, eta, design,
                                      e_state=None if e_state is None else np.asarray(e_state)[None, :])
            else:
                tp = prim
            # hidden states
            if copula_rho > 0:
                z = np.sqrt(copula_rho) * rng.standard_normal((m, 1)) + np.sqrt(1 - copula_rho) * rng.standard_normal((m, nj))
                from scipy.stats import norm
                u = norm.cdf(z)
            else:
                u = rng.random((m, nj))
            fS = PT['fS'][0]
            s = np.where(u < 1 - theta[:, None], 0, np.where(u < 1 - theta[:, None] * fS, 1, 2))
            s = s.ravel(); pk = np.repeat(np.arange(m), nj)
            # inspection
            if use_insp:
                pflag = Lo[1][s]
                o = (rng.random(s.size) < pflag).astype(int)
                T += design['t_insp'] * nj
            else:
                o = np.zeros(s.size, int)
            node = np.zeros(s.size, int); alive = np.ones(s.size, bool); depth = np.zeros(s.size, int)
            q = tp['q'][:, 0, :]; r = tp['r'][:, 0, :]; e = tp['e'][:, 0, :]; d = tp['d'][0]; H = tp['H'][0]
            mu = tp['mu'][0]; Cd = tp['Cd'][0]
            k_sh = 1 / CA_CV ** 2
            for step in range(K_CAP + 1):
                idx = np.nonzero(alive)[0]
                if idx.size == 0:
                    break
                for oo, mach in enumerate(ms):
                    sel = idx[o[idx] == oo]
                    if sel.size == 0:
                        continue
                    a = mach['act'][node[sel]]
                    stop = sel[a == STOP]
                    np.add.at(T, pk[stop], H[s[stop]]); alive[stop] = False
                    go = sel[a != STOP]; ag = a[a != STOP]
                    if go.size == 0:
                        continue
                    dur = rng.gamma(k_sh, mu[ag] / k_sh)
                    np.add.at(T, pk[go], dur)
                    ss = s[go]
                    qq = q[ag, ss]; rr = r[ag, ss]
                    if wear is not None:
                        f = (1 - wear) ** depth[go]
                        ee = e[ag, ss]; p = qq / (1 - ee) * f; qq = (1 - ee) * p; rr = (1 - ee) * (1 - p)
                    uu = rng.random(go.size)
                    succ = uu < qq; stall = (~succ) & (uu < qq + rr); ef = ~(succ | stall)
                    alive[go[succ]] = False
                    dmg = stall & (rng.random(go.size) < d[ss])
                    np.add.at(D, pk[go[dmg]], 1); np.add.at(C, pk[go[dmg]], Cd)
                    # observation type index
                    if mach['types'][0][1] == 'F':
                        obs = np.zeros(go.size, int)
                    else:
                        correct = rng.random(go.size) < eta_t
                        obs = np.where(correct, stall, ef).astype(int)
                    t_idx = mach['tidx'][ag, obs]
                    fail = ~succ
                    node[go[fail]] = mach['child'][node[go[fail]], t_idx[fail]]
                    depth[go[fail]] += 1
        T_all.append(T); D_all.append(D); C_all.append(T + C)
    return np.concatenate(T_all), np.concatenate(D_all), np.concatenate(C_all)
