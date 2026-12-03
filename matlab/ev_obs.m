function [L, Lef, Lts] = ev_obs(pr, a, eta)
% Observation likelihoods (rows = observation types, columns = states) for strategy a.
% eta < 0 means no signature: a single observation 'failure'.
e = pr.e(a,:); r = pr.r(a,:);
if eta < 0
    L = e + r; Lef = e; Lts = r;
else
    L   = [eta*e + (1-eta)*r; eta*r + (1-eta)*e];
    Lef = [eta*e; (1-eta)*e];
    Lts = [(1-eta)*r; eta*r];
end
end
