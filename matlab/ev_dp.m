function [act, V0] = ev_dp(pr, b0, a, eta, K)
% Exact backward induction for a single strategy a on the count lattice.
[L, ~, ~] = ev_obs(pr, a, eta); m = size(L,1);
act = cell(K+1,1); Vn = [];
for d = K:-1:0
    nn = (m == 1) + (m == 2)*(d + 1);
    Vd = zeros(nn,1); Ad = zeros(nn,1);
    for j = 1:nn
        b = ev_node_belief(b0, L, ev_counts(d, j, m));
        best = sum(b.*pr.H); ac = -1;
        if d < K
            c = pr.mu(a) + sum(b.*pr.r(a,:).*pr.d*pr.Cd);
            for t = 1:m
                c = c + sum(b.*L(t,:))*Vn(ev_child(j,t,m));
            end
            if c < best - 1e-12
                best = c; ac = a;
            end
        end
        Vd(j) = best; Ad(j) = ac;
    end
    act{d+1} = Ad; Vn = Vd;
end
V0 = Vn(1);
end
