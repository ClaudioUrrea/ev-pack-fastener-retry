function jc = ev_child(j, t, m)
% Index of the child in layer d+1 after observation type t.
if m == 1
    jc = 1;
elseif t == 1
    jc = j;
else
    jc = j + 1;
end
end
