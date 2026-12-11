function gqM = g_q_Matrix(Fqd, FM_flip, N, n, L)
% gq*Matrix
gqM_full = ifft(Fqd .* FM_flip, L);   % L × r
gqM = gqM_full(n:N, :);

end