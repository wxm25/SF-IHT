clear; clc; close all; warning('off');
addpath(genpath('functions'));
addpath(genpath('utils'));
addpath('./PROPACK/');
rng(1);

N = 127; M = 90; r = 15;

%% Generate signal and measurements
[~, x, f] = generate_signal(N, r, N, false, false); % false: without separation, false: undamped
B = (randn(M,N)+1i*randn(M,N))/sqrt(2*M);
n = (N+1)/2;
D = diag([1:n n-1:-1:1])^(1/2);
A = B*D;
y = A*x;

%% SF-IHT
max_SFIHT = 100; max_CG = 10; tol_SFIHT = 1e-8; trace_show = 1;
[si, iter, rel_change, RMSE, time, x_rec] = SFIHT(y, B, N, r, max_SFIHT, max_CG, tol_SFIHT, trace_show, x);

fprintf('Converged: %d, iterations: %d, runtime: %.4f s, relative error: %.3e\n', ...
    si, iter, time(end), RMSE(end));

%% Plot
figure;
semilogy(0:iter, RMSE, 'r-o', 'LineWidth', 2);
xlabel('Iteration number');
ylabel('Relative error');
title(sprintf('SF-IHT: N = %d, M = %d, r = %d', N, M, r));
grid on;
