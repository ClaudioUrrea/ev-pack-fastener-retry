function pr = ev_primitives(par, tman_lo, tman_hi, t_oh, des)
% Per-state primitives of one joint class (independent MATLAB/Octave implementation).
% States 1 = nominal, 2 = degraded, 3 = seized. Strategies 1 = uninformed, 2 = informed.
pN = par.pN;
pU = [pN, par.uD*pN, par.uS*par.uD*pN];
pI = pU; pI(2:3) = pU(2:3) + des.rho*(1 - pU(2:3));
e = par.e;
pr.q = [(1-e)*pU; (1-e)*pI];          % success
pr.r = [(1-e)*(1-pU); (1-e)*(1-pI)];  % torque stall
pr.e = [e e e; e e e];                % engagement failure (H4)
pr.d = min([par.dN, par.mD*par.dN, par.mS*par.mD*par.dN], 1);
tman = tman_lo + par.tman_q*(tman_hi - tman_lo);
pr.H = [t_oh + tman, t_oh + tman, t_oh + par.mh*tman];
pr.Cd = des.lam*(t_oh + tman);
pr.mu = [par.ca, (1 + des.kappa)*par.ca];
pr.var = (0.20*pr.mu).^2;
end
