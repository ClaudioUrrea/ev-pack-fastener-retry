function c = ev_counts(d, j, m)
% Counts of the j-th node in layer d (m = 1: [d]; m = 2: [d-j+1, j-1]).
if m == 1
    c = d;
else
    c = [d - j + 1, j - 1];
end
end
