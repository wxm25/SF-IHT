function tmp_gq = g_adjoint_Proj_Tangent_g_q(q, U, V, L, N, r, inv_d, FU, FV, FU_flip, FV_flip)
qd = q .* inv_d;
n1 = size(U,1); n2 = size(V,1);
%%
Fqd = fft(qd, L);
Fqd_conj = conj(Fqd([1, L:-1:2]));
gqV = g_q_Matrix(Fqd, FV_flip, N, n2, L);
UHgq = g_q_Matrix(Fqd_conj, FU_flip, N, n1, L)';
Vm = UHgq - UHgq*V*V'; Vm = Vm';

%%
FgqV = fft(gqV, L);         % L × r
FVm = fft(conj(Vm), L);     % L × r
tmp_freq = sum(FU.*FVm, 2) + sum(FgqV.*FV, 2);
temp = ifft(tmp_freq, L);
tmp_gq = temp(1:N) .* inv_d; % g_adjoint_UsVH
% tmp_gq = ifft(FU.*FVm + FgqV.*FV) * ones(r,1) ./ d;  % g_adjoint_UsVH

end