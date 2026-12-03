"""Writes ../matlab/python_test_vectors.csv: inputs and Python pack metrics for the MATLAB/Octave check."""
import os, numpy as np, pandas as pd
from params import *
from pack import pack_eval
K = 20
rows = []
for seed in range(1001, 1041):
    P = {k: v[:1] for k, v in draw(seed).items()}
    rng = np.random.default_rng(seed + 7)
    des = dict(sigma=rng.uniform(.6, .95), psi=rng.uniform(.7, .98), t_insp=rng.choice([0., 1., 2., 5.]),
               kappa=rng.choice([.25, .5, 1.]), rho=rng.choice([.3, .5, .7]), lam=rng.choice([0., 1., 10., 50.]))
    for t_oh in (30., 300.):
        for pol, k, eta in ((1, 3, -1), (1, 1, -1), (2, 3, .95), (3, 0, -1), (3, 0, .8)):
            spec = ('fixed', k) if pol == 1 else ('first_stall', k) if pol == 2 else ('osla',)
            r = pack_eval(P, t_oh, None if eta < 0 else eta, des, spec, K=K)
            rows.append([P[n][0] for n in ['pN', 'uD', 'uS', 'e', 'dN', 'mD', 'mS', 'ca', 'tman_q', 'mh', 'mu_theta', 'nu', 'fS']]
                        + [des[n] for n in ['sigma', 'psi', 't_insp', 'kappa', 'rho', 'lam']]
                        + [t_oh, eta, pol, k, K, r['ET'][0], r['VarT'][0], r['Edmg'][0], r['J'][0], r['Nesc'][0]])
cols = ['pN', 'uD', 'uS', 'e', 'dN', 'mD', 'mS', 'ca', 'tman_q', 'mh', 'mu_theta', 'nu', 'fS', 'sigma', 'psi', 't_insp',
        'kappa', 'rho', 'lam', 't_oh', 'eta', 'policy', 'k', 'K', 'ET', 'VarT', 'Edmg', 'J', 'Nesc']
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'matlab', 'python_test_vectors.csv')
pd.DataFrame(rows, columns=cols).to_csv(out, index=False, float_format='%.17g')
print(len(rows), 'cases ->', out)
