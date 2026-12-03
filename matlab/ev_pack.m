function out = ev_pack(par, des, t_oh, eta, pol, k, K)
% Pack metrics (closed form over theta ~ Beta): ET, VarT, Edmg, J, Nesc. pol: 1 fixed, 2 first stall, 3 OSLA
cls = [39 3.0 12.0; 28 6.9 23.5; 14 4.0 14.2];
mu = par.mu_theta; nu = par.nu; Eth = mu; Eth2 = mu^2 + mu*(1-mu)/(nu+1);
fS = par.fS; pi0 = [1, 0, 0]; pi1 = [-1, 1-fS, fS];          % pi(theta) = pi0 + theta*pi1
ET = 0; EV = 0; B = 0; Edmg = 0; Jd = 0; Nesc = 0;
for c = 1:3
    pr = ev_primitives(par, cls(c,2), cls(c,3), t_oh, des);
    prior = [1-mu, mu*(1-fS), mu*fS];
    if pol == 3
        Lo = [des.psi, 1-des.sigma, 1-des.sigma; 1-des.psi, des.sigma, des.sigma]; ti = des.t_insp;
    else
        Lo = [1 1 1]; ti = 0;
    end
    EX = zeros(1,3); EX2 = zeros(1,3); Pe = zeros(1,3); St = zeros(1,3);
    for o = 1:size(Lo,1)
        po = prior.*Lo(o,:); b0 = po/sum(po);
        if pol == 3
            [~, vU] = ev_dp(pr, b0, 1, eta, K); [~, vI] = ev_dp(pr, b0, 2, eta, K);
            a = 1; if vI < vU - 1e-12, a = 2; end
            R = ev_eval(pr, b0, a, eta, K, 3, 0, {});
        elseif pol == 2
            R = ev_eval(pr, b0, 1, eta, K, 2, k, {});
        else
            R = ev_eval(pr, b0, 1, -1, K, 1, k, {});
        end
        EX = EX + Lo(o,:).*R.EX; EX2 = EX2 + Lo(o,:).*R.EX2; Pe = Pe + Lo(o,:).*R.Pesc; St = St + Lo(o,:).*R.Estall;
    end
    EX2 = EX2 + 2*ti*EX + ti^2; EX = EX + ti;
    n = cls(c,1);
    al = sum(pi0.*EX); be = sum(pi1.*EX); ga = sum(pi0.*EX2); de = sum(pi1.*EX2);
    dm = St.*pr.d;
    ET = ET + n*(al + be*Eth);
    EV = EV + n*(ga + de*Eth - (al^2 + 2*al*be*Eth + be^2*Eth2));
    B = B + n*be;
    Edmg = Edmg + n*(sum(pi0.*dm) + sum(pi1.*dm)*Eth);
    Jd = Jd + n*pr.Cd*(sum(pi0.*dm) + sum(pi1.*dm)*Eth);
    Nesc = Nesc + n*(sum(pi0.*Pe) + sum(pi1.*Pe)*Eth);
end
out.ET = ET; out.VarT = EV + B^2*(Eth2 - Eth^2); out.Edmg = Edmg; out.J = ET + Jd; out.Nesc = Nesc;
end
