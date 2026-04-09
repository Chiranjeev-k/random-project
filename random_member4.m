%   MEMBER 4 — Wiener Filter and Estimation Analysis

fprintf('\n%s\n', repmat('=', 1, 55));
fprintf('   STARTING MEMBER 4: WIENER FILTER & ESTIMATION\n');
fprintf('%s\n', repmat('=', 1, 55));

% N, signals, v_colored, b_noise, a_noise inherited from Members 1 & 2
rng(300);                        % Independent seed
s_clean   = signals(3,:)';       % AR(1) a=0.9 target signal (column vector)
N_len     = length(s_clean);
M_default = 15;                  % Default Wiener filter order

% Colored noise inherited from Member 2 — match dimensions
v_noise = v_colored(:);          % Ensure column vector
if length(v_noise) > N_len
    v_noise = v_noise(1:N_len);
elseif length(v_noise) < N_len
    v_noise = [v_noise; zeros(N_len - length(v_noise), 1)];
end

% Normalize noise to a defined variance for controlled SNR
noise_var_base = 1.0;
v_noise = sqrt(noise_var_base) * v_noise / std(v_noise);

% Observation: x[n] = s[n] + v[n]
x_obs = s_clean + v_noise;

% =========================================================
% STEP 1: Observation Model Overview
% =========================================================
figure('Name','Step 1: Observation Model','NumberTitle','off');
sgtitle('Wiener Filter Estimation — Observation Model Overview', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(3,1,1);
plot(s_clean, 'Color', [0.2 0.4 0.8], 'LineWidth', 1.0);
title(['Clean Signal  s[n]  |  Var = ', num2str(var(s_clean),'%.3f'), ...
       '   SNR = ', num2str(10*log10(var(s_clean)/var(v_noise)),'%.2f'), ' dB']);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(3,1,2);
plot(v_noise, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
title(['Colored Noise  v[n]  |  Var = ', num2str(var(v_noise),'%.3f')]);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(3,1,3);
plot(x_obs, 'Color', [0.7 0.2 0.2], 'LineWidth', 1.0);
title('Observation  x[n] = s[n] + v[n]');
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

% =========================================================
% STEP 2: Autocorrelation Matrix R_xx — Structure & Conditioning
% =========================================================
[r_xx_full, ~] = xcorr(x_obs, M_default-1, 'biased');
r_xx           = r_xx_full(M_default:end);   % Zero and positive lags
R_xx           = toeplitz(r_xx);             % Toeplitz autocorrelation matrix

% Eigenvalue analysis of R_xx
eig_vals   = sort(eig(R_xx), 'descend');
cond_num   = cond(R_xx);

figure('Name','Step 2: R_xx Matrix Analysis','NumberTitle','off');
sgtitle(['Autocorrelation Matrix R_{xx}  (Order M = ', ...
          num2str(M_default), ')'], 'FontSize', 13, 'FontWeight', 'bold');

subplot(1,3,1);
imagesc(R_xx);
colorbar; colormap('jet');
title('R_{xx} Matrix  (Toeplitz Structure)');
xlabel('Column index'); ylabel('Row index');
axis square;

subplot(1,3,2);
bar(1:M_default, eig_vals, 'FaceColor', [0.4 0.6 0.9]);
title(['Eigenvalue Spectrum  |  Condition Number = ', num2str(cond_num,'%.2f')]);
xlabel('Eigenvalue index'); ylabel('\lambda_k');
grid on;

subplot(1,3,3);
semilogy(1:M_default, eig_vals, 'b-o', 'LineWidth', 1.8, 'MarkerFaceColor','b');
title('Eigenvalue Decay (log scale)');
xlabel('Index k'); ylabel('\lambda_k  (log)');
grid on;

% =========================================================
% STEP 3: Wiener-Hopf Equation & Optimal Filter Derivation
% =========================================================
[r_dx_full, ~] = xcorr(s_clean, x_obs, M_default-1, 'biased');
r_dx           = r_dx_full(M_default:end);   % Cross-correlation vector

% Solve Wiener-Hopf: R_xx * w = r_dx
w_opt = R_xx \ r_dx;

% Theoretical minimum MSE: MMSE = R_ss[0] - w_opt' * r_dx
sigma_s2    = var(s_clean);
mmse_theory = sigma_s2 - w_opt' * r_dx;

% Apply Wiener filter
s_hat   = filter(w_opt, 1, x_obs);
residual = s_clean - s_hat;
mse_emp = mean(residual.^2);

figure('Name','Step 3: Wiener-Hopf Solution','NumberTitle','off');
sgtitle('Wiener-Hopf Solution — Optimal Filter Coefficients', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
stem(0:M_default-1, w_opt, 'filled', 'Color', [0.2 0.5 0.8], 'LineWidth', 1.4);
title(['Optimal Wiener Filter Impulse Response  h_{opt}[n]  (M = ', ...
        num2str(M_default), ')']);
xlabel('Tap index n'); ylabel('Coefficient value'); grid on;

subplot(2,1,2);
stem(0:M_default-1, r_dx, 'filled', 'Color', [0.7 0.3 0.1], 'LineWidth', 1.4);
title('Cross-Correlation Vector  r_{dx}  (Wiener-Hopf RHS)');
xlabel('Lag index'); ylabel('r_{dx}[k]'); grid on;

% =========================================================
% STEP 4: Frequency Response of Wiener Filter
% =========================================================
NFFT   = 2^nextpow2(N_len);
f_axis = (0:NFFT/2-1) / NFFT;

H_wiener = fft(w_opt, NFFT);
H_signal = fft(s_clean, NFFT);
H_noise  = fft(v_noise, NFFT);
H_obs    = fft(x_obs,   NFFT);

[psd_s, f_psd]   = pwelch(s_clean, [], [], NFFT, 1);
[psd_v, ~]       = pwelch(v_noise, [], [], NFFT, 1);
[psd_x, ~]       = pwelch(x_obs,   [], [], NFFT, 1);
[psd_hat, ~]     = pwelch(s_hat,   [], [], NFFT, 1);

% Theoretical Wiener filter frequency response:
% H_W(f) = S_sx(f) / S_xx(f) = S_ss(f) / (S_ss(f) + S_vv(f))
H_wiener_theory = psd_s ./ (psd_s + psd_v);

figure('Name','Step 4: Wiener Filter Frequency Response','NumberTitle','off');
sgtitle('Wiener Filter Frequency Response — Empirical vs Theoretical', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
plot(f_psd, 20*log10(abs(H_wiener(1:length(f_psd)))), 'b', 'LineWidth', 1.8, ...
     'DisplayName', 'Empirical |H_W(f)|');
hold on;
plot(f_psd, 20*log10(H_wiener_theory), 'r--', 'LineWidth', 1.8, ...
     'DisplayName', 'Theoretical H_W = S_{ss}/(S_{ss}+S_{vv})');
xlabel('Normalized Frequency'); ylabel('Magnitude (dB)');
title('Wiener Filter Magnitude Response');
legend('Location','northeast'); grid on;

subplot(2,1,2);
plot(f_psd, 20*log10(psd_s),   'b',   'LineWidth', 1.5, 'DisplayName', 'Signal PSD  S_{ss}');
hold on;
plot(f_psd, 20*log10(psd_v),   'k--', 'LineWidth', 1.5, 'DisplayName', 'Noise PSD   S_{vv}');
plot(f_psd, 20*log10(psd_x),   'Color',[0.6 0.6 0.6], 'LineWidth', 1.2, ...
     'DisplayName', 'Observation PSD  S_{xx}');
xlabel('Normalized Frequency'); ylabel('PSD (dB)');
title('PSD Breakdown — Wiener Filter Suppresses Noise Where S_{vv} > S_{ss}');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 5: Time-Domain Estimation Quality
% =========================================================
t_zoom = 1:400;   % Show a zoomed window for clarity

figure('Name','Step 5: Time-Domain Estimation','NumberTitle','off');
sgtitle('Wiener Filter Estimation — Time Domain', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(3,1,1);
plot(t_zoom, s_clean(t_zoom), 'b', 'LineWidth', 1.2, 'DisplayName', 'Clean  s[n]');
hold on;
plot(t_zoom, x_obs(t_zoom),   'Color',[0.7 0.7 0.7], 'LineWidth', 0.8, ...
     'DisplayName', 'Observed  x[n]');
title('Clean Signal vs Noisy Observation');
xlabel('Sample index n'); ylabel('Amplitude');
legend('Location','northeast'); grid on;

subplot(3,1,2);
plot(t_zoom, s_clean(t_zoom), 'b',   'LineWidth', 1.5, 'DisplayName', 'Clean  s[n]');
hold on;
plot(t_zoom, s_hat(t_zoom),   'r--', 'LineWidth', 1.5, 'DisplayName', 'Estimated  \hat{s}[n]');
title(['Wiener Filter Estimate vs Clean Signal  |  MSE = ', ...
        num2str(mse_emp,'%.4f'), '  (Theory: ', num2str(mmse_theory,'%.4f'), ')']);
xlabel('Sample index n'); ylabel('Amplitude');
legend('Location','northeast'); grid on;

subplot(3,1,3);
plot(t_zoom, residual(t_zoom), 'Color', [0.6 0.2 0.6], 'LineWidth', 1.0);
yline(0, 'k--', 'LineWidth', 1.2);
yline( 2*std(residual), 'r:', 'LineWidth', 1.2, 'Label', '+2\sigma');
yline(-2*std(residual), 'r:', 'LineWidth', 1.2, 'Label', '-2\sigma');
title(['Residual Error  e[n] = s[n] - \hat{s}[n]  |  Std = ', ...
        num2str(std(residual),'%.4f')]);
xlabel('Sample index n'); ylabel('Error'); grid on;

% =========================================================
% STEP 6: PSD Comparison — Noisy vs Estimated vs Clean
% =========================================================
figure('Name','Step 6: PSD Comparison','NumberTitle','off');
sgtitle('PSD Comparison — Estimation Quality in Frequency Domain', ...
        'FontSize', 13, 'FontWeight', 'bold');

plot(f_psd, 10*log10(psd_x),   'Color',[0.6 0.6 0.6], 'LineWidth', 1.2, ...
     'DisplayName', 'Noisy Observation  x[n]');
hold on;
plot(f_psd, 10*log10(psd_hat), 'r--', 'LineWidth', 1.8, ...
     'DisplayName', 'Wiener Estimate  \hat{s}[n]');
plot(f_psd, 10*log10(psd_s),   'b',   'LineWidth', 2.0, ...
     'DisplayName', 'Clean Signal  s[n]');
xlabel('Normalized Frequency'); ylabel('PSD (dB)');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 7: MSE vs Filter Order — Empirical & Theoretical MMSE Bound
% =========================================================
M_range     = 1:25;
mse_vs_M    = zeros(1, length(M_range));
mmse_vs_M   = zeros(1, length(M_range));

for mi = 1:length(M_range)
    m_i = M_range(mi);

    [r_xx_i, ~] = xcorr(x_obs, m_i-1, 'biased');
    r_xx_i      = r_xx_i(m_i:end);
    R_xx_i      = toeplitz(r_xx_i);

    [r_dx_i, ~] = xcorr(s_clean, x_obs, m_i-1, 'biased');
    r_dx_i      = r_dx_i(m_i:end);

    w_i         = R_xx_i \ r_dx_i;
    s_hat_i     = filter(w_i, 1, x_obs);

    mse_vs_M(mi)  = mean((s_clean - s_hat_i).^2);
    mmse_vs_M(mi) = sigma_s2 - w_i' * r_dx_i;   % Theoretical MMSE
end

figure('Name','Step 7: MSE vs Filter Order','NumberTitle','off');
sgtitle('MSE vs Filter Order — Empirical & Theoretical MMSE Bound', ...
        'FontSize', 13, 'FontWeight', 'bold');

plot(M_range, mse_vs_M,  'b-o', 'LineWidth', 1.8, 'MarkerFaceColor','b', ...
     'DisplayName', 'Empirical MSE');
hold on;
plot(M_range, mmse_vs_M, 'r--', 'LineWidth', 1.8, ...
     'DisplayName', 'Theoretical MMSE  (\xi_{min} = \sigma_s^2 - w^T r_{dx})');
yline(sigma_s2, 'k:', 'LineWidth', 1.5, ...
      'Label', ['No Filter MSE = ', num2str(sigma_s2,'%.3f')]);
xlabel('Filter Order M'); ylabel('Mean Square Error');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 8: Sensitivity — Noise Variance (SNR Levels)
% =========================================================
noise_var_levels  = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0];
snr_db_levels     = zeros(1, length(noise_var_levels));
mse_vs_var        = zeros(1, length(noise_var_levels));
mmse_vs_var       = zeros(1, length(noise_var_levels));

for vi = 1:length(noise_var_levels)
    nv_i   = noise_var_levels(vi);
    v_i    = sqrt(nv_i) * randn(N_len, 1);   % White noise scaled to nv_i
    x_i    = s_clean + v_i;

    snr_db_levels(vi) = 10*log10(var(s_clean) / nv_i);

    [r_xx_i, ~] = xcorr(x_i, M_default-1, 'biased');
    r_xx_i      = r_xx_i(M_default:end);
    R_xx_i      = toeplitz(r_xx_i);

    [r_dx_i, ~] = xcorr(s_clean, x_i, M_default-1, 'biased');
    r_dx_i      = r_dx_i(M_default:end);

    w_i          = R_xx_i \ r_dx_i;
    s_hat_i      = filter(w_i, 1, x_i);
    mse_vs_var(vi)  = mean((s_clean - s_hat_i).^2);
    mmse_vs_var(vi) = sigma_s2 - w_i' * r_dx_i;
end

figure('Name','Step 8: Sensitivity to Noise Variance','NumberTitle','off');
sgtitle('MSE Sensitivity to Noise Variance / SNR', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(1,2,1);
semilogy(noise_var_levels, mse_vs_var,  'b-o', 'LineWidth', 1.8, ...
         'MarkerFaceColor','b', 'DisplayName', 'Empirical MSE');
hold on;
semilogy(noise_var_levels, mmse_vs_var, 'r--', 'LineWidth', 1.8, ...
         'DisplayName', 'Theoretical MMSE');
xlabel('Noise Variance \sigma_v^2'); ylabel('MSE (log)');
title('MSE vs Noise Variance');
legend('Location','northwest'); grid on;

subplot(1,2,2);
semilogy(snr_db_levels, mse_vs_var,  'b-o', 'LineWidth', 1.8, ...
         'MarkerFaceColor','b', 'DisplayName', 'Empirical MSE');
hold on;
semilogy(snr_db_levels, mmse_vs_var, 'r--', 'LineWidth', 1.8, ...
         'DisplayName', 'Theoretical MMSE');
xlabel('Input SNR (dB)'); ylabel('MSE (log)');
title('MSE vs Input SNR');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 9: Sensitivity — Signal Correlation (AR Coefficient)
% =========================================================
a_vals_W    = [0.2, 0.4, 0.6, 0.8, 0.9];
mse_vs_a    = zeros(1, length(a_vals_W));
mmse_vs_a   = zeros(1, length(a_vals_W));

for ai = 1:length(a_vals_W)
    a_i = a_vals_W(ai);

    % Generate AR(1) signal
    w_sig_i = randn(N_len, 1);
    s_i     = zeros(N_len, 1);
    for n = 2:N_len
        s_i(n) = a_i * s_i(n-1) + w_sig_i(n);
    end

    x_i = s_i + v_noise;   % Use same base noise

    [r_xx_i, ~] = xcorr(x_i, M_default-1, 'biased');
    r_xx_i      = r_xx_i(M_default:end);
    R_xx_i      = toeplitz(r_xx_i);

    [r_dx_i, ~] = xcorr(s_i, x_i, M_default-1, 'biased');
    r_dx_i      = r_dx_i(M_default:end);

    w_i          = R_xx_i \ r_dx_i;
    s_hat_i      = filter(w_i, 1, x_i);
    mse_vs_a(ai)  = mean((s_i - s_hat_i).^2);
    mmse_vs_a(ai) = var(s_i) - w_i' * r_dx_i;
end

% =========================================================
% STEP 10: Sensitivity — Noise Bandwidth
% =========================================================
cutoffs_W   = [0.1, 0.2, 0.35, 0.5, 0.7];
mse_vs_bw   = zeros(1, length(cutoffs_W));
mmse_vs_bw  = zeros(1, length(cutoffs_W));

for bi = 1:length(cutoffs_W)
    [b_bw_W, a_bw_W] = butter(4, cutoffs_W(bi));
    v_bw_i           = filter(b_bw_W, a_bw_W, randn(N_len, 1));
    v_bw_i           = sqrt(noise_var_base) * v_bw_i / std(v_bw_i);
    x_bw_i           = s_clean + v_bw_i;

    [r_xx_i, ~] = xcorr(x_bw_i, M_default-1, 'biased');
    r_xx_i      = r_xx_i(M_default:end);
    R_xx_i      = toeplitz(r_xx_i);

    [r_dx_i, ~] = xcorr(s_clean, x_bw_i, M_default-1, 'biased');
    r_dx_i      = r_dx_i(M_default:end);

    w_i           = R_xx_i \ r_dx_i;
    s_hat_i       = filter(w_i, 1, x_bw_i);
    mse_vs_bw(bi)  = mean((s_clean - s_hat_i).^2);
    mmse_vs_bw(bi) = sigma_s2 - w_i' * r_dx_i;
end

figure('Name','Steps 9-10: Sensitivity Analysis','NumberTitle','off');
sgtitle('Wiener Filter Sensitivity — Signal Correlation & Noise Bandwidth', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(1,2,1);
plot(a_vals_W, mse_vs_a,  'b-o', 'LineWidth', 1.8, 'MarkerFaceColor','b', ...
     'DisplayName', 'Empirical MSE');
hold on;
plot(a_vals_W, mmse_vs_a, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical MMSE');
xlabel('AR Coefficient  a'); ylabel('MSE');
title(['MSE vs Signal Correlation  (M = ', num2str(M_default), ')']);
legend('Location','northwest'); grid on;

subplot(1,2,2);
plot(cutoffs_W, mse_vs_bw,  'b-s', 'LineWidth', 1.8, 'MarkerFaceColor','b', ...
     'DisplayName', 'Empirical MSE');
hold on;
plot(cutoffs_W, mmse_vs_bw, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical MMSE');
xlabel('Noise LPF Cutoff (Normalized)'); ylabel('MSE');
title(['MSE vs Noise Bandwidth  (M = ', num2str(M_default), ')']);
legend('Location','northwest'); grid on;

% =========================================================
% STEP 11: Residual Error Analysis — ACF & Gaussianity
% =========================================================
figure('Name','Step 11: Residual Error Analysis','NumberTitle','off');
sgtitle('Residual Error Analysis — ACF & Gaussianity Check', ...
        'FontSize', 13, 'FontWeight', 'bold');

[acf_res, lags_res] = xcorr(residual, 80, 'biased');

subplot(1,3,1);
plot(lags_res, acf_res, 'Color',[0.5 0.1 0.7], 'LineWidth', 1.4);
xline(0, 'k--');
yline(0, 'k:');
title('ACF of Residual Error');
xlabel('Lag k'); ylabel('R_e[k]');
grid on;
% White residual → near-zero ACF for k≠0 (optimal filter achieved)

subplot(1,3,2);
histogram(residual, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.6 0.3 0.8], 'EdgeColor', 'white');
hold on;
mu_r = mean(residual); sig_r = std(residual);
x_r  = linspace(mu_r-4*sig_r, mu_r+4*sig_r, 300);
plot(x_r, normpdf(x_r, mu_r, sig_r), 'r-', 'LineWidth', 2.0, ...
     'DisplayName', 'Gaussian Fit');
title(['Residual PDF  (\mu=', num2str(mu_r,'%.3f'), ...
       ', \sigma=', num2str(sig_r,'%.3f'), ')']);
xlabel('Error amplitude'); ylabel('Probability Density');
legend; grid on;

subplot(1,3,3);
qqplot(residual);
title('Q-Q Plot of Residual (Linearity → Gaussian)');
grid on;

% =========================================================
% SUMMARY TABLE (Console)
% =========================================================
fprintf('\n%s\n', repmat('=', 1, 65));
fprintf('  MEMBER 4 — WIENER FILTER ESTIMATION SUMMARY\n');
fprintf('%s\n', repmat('=', 1, 65));
fprintf('  %-40s : %d\n',      'Filter Order M',                M_default);
fprintf('  %-40s : %.4f\n',    'Signal Variance sigma_s^2',     sigma_s2);
fprintf('  %-40s : %.4f\n',    'Noise Variance sigma_v^2',      var(v_noise));
fprintf('  %-40s : %.2f dB\n', 'Input SNR',                     10*log10(var(s_clean)/var(v_noise)));
fprintf('  %-40s : %.4f\n',    'Empirical MSE',                  mse_emp);
fprintf('  %-40s : %.4f\n',    'Theoretical MMSE (xi_min)',      mmse_theory);
fprintf('  %-40s : %.4f\n',    'No-Filter MSE (= sigma_s^2)',    sigma_s2);
fprintf('  %-40s : %.2f%%\n',  'MSE Reduction from no-filter',  (1 - mse_emp/sigma_s2)*100);
fprintf('  %-40s : %.4f\n',    'R_xx Condition Number',          cond_num);
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  MSE vs NOISE VARIANCE SENSITIVITY  (M = %d)\n', M_default);
fprintf('  %-12s | %-12s | %-12s | %-15s\n', 'Noise Var', 'SNR (dB)', 'Emp. MSE', 'Theory MMSE');
fprintf('  %s\n', repmat('-', 1, 57));
for vi = 1:length(noise_var_levels)
    fprintf('  %-12.2f | %-12.2f | %-12.4f | %-15.4f\n', ...
            noise_var_levels(vi), snr_db_levels(vi), mse_vs_var(vi), mmse_vs_var(vi));
end
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  MSE vs SIGNAL CORRELATION  (M = %d)\n', M_default);
fprintf('  %-12s | %-12s | %-15s\n', 'AR coeff a', 'Emp. MSE', 'Theory MMSE');
fprintf('  %s\n', repmat('-', 1, 44));
for ai = 1:length(a_vals_W)
    fprintf('  %-12.2f | %-12.4f | %-15.4f\n', a_vals_W(ai), mse_vs_a(ai), mmse_vs_a(ai));
end
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  MSE vs NOISE BANDWIDTH  (M = %d)\n', M_default);
fprintf('  %-12s | %-12s | %-15s\n', 'LPF Cutoff', 'Emp. MSE', 'Theory MMSE');
fprintf('  %s\n', repmat('-', 1, 44));
for bi = 1:length(cutoffs_W)
    fprintf('  %-12.2f | %-12.4f | %-15.4f\n', cutoffs_W(bi), mse_vs_bw(bi), mmse_vs_bw(bi));
end
fprintf('%s\n\n', repmat('=', 1, 65));