function R = ev_eval(pr, b0, a, eta, K, pol, k, act)
% Exact forward evaluation, per hidden state. pol: 1 fixed k, 2 first stall (k = cap), 3 OSLA, 4 table.
[L, Lef, Lts] = ev_obs(pr, a, eta); m = size(L,1);
R.Pesc = zeros(1,3); R.EX = zeros(1,3); R.EX2 = zeros(1,3); R.Estall = zeros(1,3); R.G = zeros(1,3); R.EA = zeros(1,3);
mass = {ones(1,3)}; massw = {ones(1,3)};
mu = pr.mu(a); v = pr.var(a);
for d = 0:K
    nn = (m == 1) + (m == 2)*(d + 1);
    nn1 = (m == 1) + (m == 2)*(d + 2);
    nxt = repmat({zeros(1,3)}, nn1, 1); nxtw = nxt;
    for j = 1:nn
        M = mass{j}; Mw = massw{j};
        cnt = ev_counts(d, j, m);
        b = ev_node_belief(b0, L, cnt);
        go = false;
        if d < K
            switch pol
                case 1, go = d < k;
                case 2, go = (d < k) && (m == 1 || cnt(2) == 0);
                case 3, go = sum(b.*(pr.q(a,:).*pr.H - pr.r(a,:).*pr.d*pr.Cd)) - pr.mu(a) > 0;
                case 4, go = act{d+1}(j) >= 0;
            end
        end
        if ~go
            mt = d*mu + pr.H; vt = d*v;
            R.Pesc = R.Pesc + M; R.EX = R.EX + M.*mt; R.EX2 = R.EX2 + M.*(vt + mt.^2);
            R.EA = R.EA + M*d; R.G = R.G + Mw;
        else
            ms = (d+1)*mu; vs = (d+1)*v; ps = M.*pr.q(a,:);
            R.EX = R.EX + ps*ms; R.EX2 = R.EX2 + ps*(vs + ms^2); R.EA = R.EA + ps*(d+1);
            R.G = R.G + Mw.*pr.q(a,:); R.Estall = R.Estall + M.*pr.r(a,:);
            for t = 1:m
                jc = ev_child(j, t, m);
                nxt{jc} = nxt{jc} + M.*L(t,:);
                nxtw{jc} = nxtw{jc} + Mw.*(Lef(t,:) + (1 - pr.d).*Lts(t,:));
            end
        end
    end
    mass = nxt; massw = nxtw;
end
end
