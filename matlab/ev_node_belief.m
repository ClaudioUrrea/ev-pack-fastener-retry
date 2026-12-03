function b = ev_node_belief(b0, L, counts)
% Normalized belief from observation counts (exchangeable likelihoods).
lb = log(max(b0, 1e-300));
for t = 1:numel(counts)
    if counts(t) > 0
        lb = lb + counts(t)*log(max(L(t,:), 1e-300));
    end
end
lb = lb - max(lb); b = exp(lb); b = b/sum(b);
end
