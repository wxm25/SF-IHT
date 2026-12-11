function [U, V, s, FU, FV, Zf_N, z] = Initialization(y, B, inv_d, n1, n2, r, N, L)

tmp = B'*y.*inv_d;
opts = []; opts.eta = 1e-16; % set tolerance for lansvd
Yforward = @(z) fhmvmultiply_1D(tmp,z);
Ytranspose = @(z) fhmvmultiply_1D(conj(tmp),z);
[U,S,V] = lansvd(Yforward, Ytranspose, n1, n2, r, 'L', opts);
s = diag(S);

% Pre-calculation
FU = fft(U, L);           % L × r
FV = fft(conj(V), L);     % L × r
Zf = ifft(FU.*FV, L);     % L × r
Zf_N = Zf(1:N,:);
z = Zf_N * s .* inv_d;    % g_adjoint_UsVH

end