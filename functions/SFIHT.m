function [si, iter, rel_change, RMSE, elapsedTime, xrec] = SFIHT(y, B, N, r, max_SFIHT, max_CG, tol_SFIHT, trace_show, x_true)
% SFIHT  Superfast Iterative Hard Thresholding (Algorithm 3.2 of the paper
% "Superfast Spectral Compressed Sensing with Quadratic Convergence"
% by X. Wu, J.-F. Cai, Z. Xu, and Z. Yang).
%
% Recovers x from y = B*D*x (+ noise), where D = diag(d) and d(j)^2 is the
% number of entries on the j-th anti-diagonal of the n1-by-n2 Hankel matrix,
% n1 + n2 = N + 1. In the paper's notation, B = A*inv(D) and z = D*x.
%
% Inputs
%   y           M-by-1 measurements
%   B           M-by-N measurement matrix
%   N           signal length
%   r           number of spectral components (target rank)
%   max_SFIHT   maximum number of outer iterations (T_max)
%   max_CG      maximum number of CG iterations per outer iteration (K_max)
%   tol_SFIHT   tolerance on the relative change ||z_t - z_{t-1}|| / ||z_{t-1}||
%   trace_show  print the relative change at each iteration if true
%   x_true      ground truth, used only to compute the relative error
%
% Outputs
%   si          1 if the tolerance is reached, 0 otherwise
%   iter        number of outer iterations
%   rel_change  relative change at each outer iteration
%   RMSE        relative error ||x - x_true|| / ||x_true|| after the
%               initialization and after each outer iteration
%   elapsedTime cumulative runtime (s) after the initialization and after
%               each outer iteration
%   xrec        recovered signal
tic;
si = 0; % success indicator
if mod(N,2)
    n1 = (N+1)/2;
    d = sqrt([1:n1 n1-1:-1:1]');
else
    n1 = N / 2;
    d = sqrt([1:n1 n1 n1-1:-1:1]');
end
n2 = N+1-n1;
inv_d = 1 ./ d;
L = 2^nextpow2(N);

%% Initialization
[U, V, s, FU, FV, Zf_N, z] = Initialization(y, B, inv_d, n1, n2, r, N, L);

RMSE(1) = norm(z.*inv_d - x_true, 2) / norm(x_true, 2);  %%
elapsedTime(1) = toc;

FU_flip = fft(flipud(U), L); % Pre-calculation
FV_flip = fft(flipud(V), L);

for iter = 1 : max_SFIHT
    z_old = z;
    %% Step 1: Parameterized CG (Algorithm 3.1), all vectors in C^N
    % init
    qk = z; % q_0 = G^*(U*Sigma*V^H)
    Kqk = g_adjoint_Proj_Tangent_g_q(qk, U, V, L, N, r, inv_d, FU, FV, FU_flip, FV_flip); % G^* P_T G q_0
    rk = B'*(y - B*Kqk) - qk + Kqk; % r_0 = B^H y - q_0 - (B^H B - I) G^* P_T G q_0
    pk = rk; % p_0 = r_0
    Krk = g_adjoint_Proj_Tangent_g_q(rk, U, V, L, N, r, inv_d, FU, FV, FU_flip, FV_flip); % G^* P_T G r_0
    rKr = real(rk'*Krk); % <r_0, G^* P_T G r_0> = ||R_0||_F^2

    % computable stopping tolerance (4.9): epsilon_t = ||R_0||_F^2 / (9 sigma_r(X_t))
    tol_t = rKr / (9*s(r));

    for k = 1 : max_CG
        % w_k = p_k + (B^H B - I) G^* P_T G p_k
        Kpk = g_adjoint_Proj_Tangent_g_q(pk, U, V, L, N, r, inv_d, FU, FV, FU_flip, FV_flip); % G^* P_T G p_k
        wk = pk + B'*(B*Kpk) - Kpk;

        % alpha_k = <r_k, G^* P_T G r_k> / <G^* P_T G p_k, w_k>
        pKw = real(Kpk'*wk);
        if abs(pKw) < 1e-14
            warning('CG breakdown: <G^* P_T G p_k, w_k> too small'); %warning('on');
            break;
        end
        alpha = rKr / pKw;

        % q_{k+1}, r_{k+1}
        qk = qk + alpha * pk;
        rk = rk - alpha * wk;

        % stop criterion: ||R_{k+1}||_F < epsilon_t
        Krk = g_adjoint_Proj_Tangent_g_q(rk, U, V, L, N, r, inv_d, FU, FV, FU_flip, FV_flip); % G^* P_T G r_{k+1}
        rKr_new = real(rk'*Krk);
        if sqrt(rKr_new) < tol_t
            break;
        end

        % beta_k
        beta = rKr_new / rKr;

        % p_{k+1}
        pk = rk + beta * pk;
        rKr = rKr_new;
    end

    %% Step 2: Efficient SVD of P_T G q_{k+1} via low-rank structure (Section 3.2)
    qd = qk .* inv_d;
    Fqd = fft(qd, L);
    Fqd_conj = conj(Fqd([1, L:-1:2]));
    gqV = g_q_Matrix(Fqd, FV_flip, N, n2, L); % (G q_{k+1}) V
    UHgq = g_q_Matrix(Fqd_conj, FU_flip, N, n1, L)'; % U^H (G q_{k+1})
    C = UHgq * V;
    E = (UHgq - C * V')'; % E = (I - V V^H) (G q_{k+1})^H U
    F = gqV - U * C; % F = (I - U U^H) (G q_{k+1}) V
    [Q1,R1] = qr(E,0);  % Q1: n2*r
    [Q2,R2] = qr(F,0);
    M = [C, R1'; R2, zeros(r,r)];
    [Uc,Sc,Vc] = svd(M);

    s = diag(Sc(1:r,1:r));
    U = [U Q2] * Uc(:,1:r);
    V = [V Q1] * Vc(:,1:r);

    % Pre-calculation
    FU_flip = fft(flipud(U), L);
    FV_flip = fft(flipud(V), L);
    FU = fft(U, L);           % L × r
    FV = fft(conj(V), L);     % L × r
    Zf = ifft(FU.*FV, L);     % L × r
    Zf_N = Zf(1:N,:);

    %%
    z = Zf_N * s .* inv_d; % g_adjoint_UsVH
    rel_change(iter) = norm(z - z_old, 2) / norm(z_old, 2);
    xrec = z .* inv_d;
    RMSE(iter+1) = norm(xrec - x_true, 2) / norm(x_true, 2);
    elapsedTime(iter+1) = toc;
    if trace_show
        fprintf('Iteration %4d, rel_change = %.10f \n',iter,rel_change(iter))
    end
    if rel_change(iter) < tol_SFIHT
        si = 1;
        rel_change = rel_change(1:iter);
        break;
    end
end

end