% Python vs MATLAB/Octave agreement check (relative tolerance 1e-10).
% Reads python_test_vectors.csv (written by code/make_test_vectors.py), recomputes every case
% with this independent implementation and writes matlab_results.csv.
M = dlmread('python_test_vectors.csv', ',', 1, 0);
names = {'pN','uD','uS','e','dN','mD','mS','ca','tman_q','mh','mu_theta','nu','fS'};
res = zeros(size(M,1), 5);
for i = 1:size(M,1)
    for j = 1:numel(names), par.(names{j}) = M(i,j); end
    des.sigma = M(i,14); des.psi = M(i,15); des.t_insp = M(i,16); des.kappa = M(i,17); des.rho = M(i,18); des.lam = M(i,19);
    t_oh = M(i,20); eta = M(i,21); pol = M(i,22); k = M(i,23); K = M(i,24);
    o = ev_pack(par, des, t_oh, eta, pol, k, K);
    res(i,:) = [o.ET, o.VarT, o.Edmg, o.J, o.Nesc];
end
ref = M(:, 25:29);
rel = abs(res - ref)./max(abs(ref), 1e-12);
fprintf('cases: %d | max abs diff: %.3e | max rel diff: %.3e\n', size(M,1), max(abs(res(:)-ref(:))), max(rel(:)));
fid = fopen('matlab_results.csv','w'); fprintf(fid, 'ET,VarT,Edmg,J,Nesc\n'); fclose(fid);
dlmwrite('matlab_results.csv', res, '-append', 'precision', 17);
if max(rel(:)) <= 1e-10, disp('PASS: agreement within 1e-10 (relative)'); else, disp('FAIL'); end
