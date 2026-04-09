clc; clear; close all;

%   MEMBER 1 — Signal Modeling and Statistical Validation

N        = 1000;
a_values = [0.2, 0.6, 0.9];   % AR(1) correlation coefficients
sigma_w2 = 1;                  % White noise variance (unit variance)
rng(42);                       % Fixed seed for reproducibility

% =========================================================
% STEP 1: Generate & Compare AR(1) Signals
% =========================================================
figure('Name','Step 1: AR(1) Signals','NumberTitle','off');
sgtitle('AR(1) Signals for Different Correlation Levels', 'FontSize', 13, 'FontWeight', 'bold');

signals = zeros(length(a_values), N);   % Store for reuse

for i = 1:length(a_values)
    a = a_values(i);
    w = sqrt(sigma_w2) * randn(1, N);
    s = zeros(1, N);
    for n = 2:N
        s(n) = a * s(n-1) + w(n);
    end
    signals(i,:) = s;

    subplot(length(a_values), 1, i);
    plot(s, 'Color', [0.2 0.4 0.8]);
    title(['AR(1) Signal,  a = ', num2str(a), ...
           '   |   Mean = ', num2str(mean(s),'%.3f'), ...
           ',  Var = ', num2str(var(s),'%.3f')]);
    xlabel('Sample index n');
    ylabel('Amplitude');
    grid on;
end

% =========================================================
% STEP 2: Empirical vs Theoretical ACF
% =========================================================
figure('Name','Step 2: ACF Comparison','NumberTitle','off');
sgtitle('Empirical vs Theoretical Autocorrelation (ACF)', 'FontSize', 13, 'FontWeight', 'bold');

max_lag = 100;

for i = 1:length(a_values)
    a  = a_values(i);
    s  = signals(i,:);

    % Empirical ACF (biased estimator)
    [acf, lags] = xcorr(s, max_lag, 'biased');

    % Theoretical ACF: R[k] = (sigma_w2 / (1 - a^2)) * a^|k|
    sigma_s2       = sigma_w2 / (1 - a^2);
    lags_pos       = 0:max_lag;
    theoretical_acf = sigma_s2 * a .^ abs(lags_pos);

    subplot(length(a_values), 1, i);
    plot(lags, acf, 'b', 'LineWidth', 1.2, 'DisplayName', 'Empirical ACF');
    hold on;
    plot(lags_pos, theoretical_acf, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical ACF');
    plot(-lags_pos, theoretical_acf, 'r--', 'LineWidth', 1.8, 'HandleVisibility', 'off');
    title(['ACF,  a = ', num2str(a)]);
    xlabel('Lag k');
    ylabel('R[k]');
    legend('Location','northeast');
    grid on;
end

% =========================================================
% STEP 3: Empirical vs Theoretical PSD
% =========================================================
figure('Name','Step 3: PSD Comparison','NumberTitle','off');
sgtitle('Empirical vs Theoretical PSD for Different Correlation Levels', ...
        'FontSize', 13, 'FontWeight', 'bold');

colors = [0.2 0.6 0.2;  0.8 0.4 0.0;  0.6 0.0 0.6];
f_axis = linspace(0, 0.5, 512);

for i = 1:length(a_values)
    a = a_values(i);
    s = signals(i,:);

    % Empirical PSD via Welch
    [psd_welch, f_welch] = pwelch(s, [], [], [], 1);  % normalized freq

    % Theoretical PSD: S(f) = sigma_w2 / |1 - a*e^{-j2pif}|^2
    theoretical_psd = sigma_w2 ./ abs(1 - a .* exp(-1j * 2 * pi * f_axis)).^2;

    plot(f_welch, 10*log10(psd_welch), 'Color', colors(i,:), ...
         'LineWidth', 1.2, 'DisplayName', ['Empirical, a=', num2str(a)]);
    hold on;
    plot(f_axis, 10*log10(theoretical_psd), '--', 'Color', colors(i,:), ...
         'LineWidth', 1.8, 'DisplayName', ['Theoretical, a=', num2str(a)]);
end

xlabel('Normalized Frequency (cycles/sample)');
ylabel('Power Spectral Density (dB)');
legend('Location','northeast', 'FontSize', 8);
grid on;

% =========================================================
% STEP 4: Wiener–Khinchin Theorem Validation
% =========================================================
a = 0.9;
s = signals(3,:);   % Use the a=0.9 signal (strongest correlation)

[acf_full, lags_full] = xcorr(s, 'biased');
acf_positive          = acf_full(lags_full >= 0);

% PSD from FFT of ACF (Wiener–Khinchin)
NFFT        = 2^nextpow2(2*length(acf_positive));
psd_from_acf = abs(fftshift(fft(acf_full, NFFT)));
f_wk         = linspace(-0.5, 0.5, NFFT);

% Welch PSD for same signal
[psd_welch, f_welch] = pwelch(s, [], [], NFFT, 1);

% Theoretical PSD
theoretical_psd_wk = sigma_w2 ./ abs(1 - a .* exp(-1j * 2 * pi * f_welch)).^2;

figure('Name','Step 4: Wiener–Khinchin Validation','NumberTitle','off');
sgtitle('Wiener–Khinchin Validation  (a = 0.9)', 'FontSize', 13, 'FontWeight', 'bold');

plot(f_wk,    10*log10(psd_from_acf),   'b',   'LineWidth', 1.4, 'DisplayName', 'FFT of ACF');
hold on;
plot(f_welch, 10*log10(psd_welch),      'g--', 'LineWidth', 1.4, 'DisplayName', 'Welch PSD');
plot(f_welch, 10*log10(theoretical_psd_wk), 'r-.', 'LineWidth', 2.0, 'DisplayName', 'Theoretical PSD');
xlabel('Normalized Frequency');
ylabel('Power (dB)');
legend('Location','northeast');
grid on;
xlim([0 0.5]);

% =========================================================
% STEP 5: WSS Validation — Segment-wise Mean & Variance
% =========================================================
a = 0.9;
s = signals(3,:);
K       = 10;
seg_len = floor(N / K);
seg_means = zeros(1, K);
seg_vars  = zeros(1, K);

for k = 1:K
    seg          = s((k-1)*seg_len+1 : k*seg_len);
    seg_means(k) = mean(seg);
    seg_vars(k)  = var(seg);
end

th_var = sigma_w2 / (1 - a^2);

figure('Name','Step 5: WSS Validation','NumberTitle','off');
sgtitle('WSS Validation via Segment Statistics  (a = 0.9)', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
bar(1:K, seg_means, 'FaceColor', [0.3 0.6 0.9]);
yline(0, 'r--', 'LineWidth', 1.5, 'Label', 'Theoretical Mean = 0');
title('Segment Means  (WSS ⟹ constant, ≈ 0)');
xlabel('Segment index');
ylabel('Mean');
grid on;

subplot(2,1,2);
bar(1:K, seg_vars, 'FaceColor', [0.4 0.8 0.4]);
yline(th_var, 'r--', 'LineWidth', 1.5, ...
      'Label', ['Theoretical Var = ', num2str(th_var,'%.2f')]);
title('Segment Variances vs Theoretical  (WSS ⟹ constant)');
xlabel('Segment index');
ylabel('Variance');
grid on;

% Running mean plot
running_mean = movmean(s, 50);
figure('Name','Step 5b: Running Mean','NumberTitle','off');
plot(s, 'Color', [0.6 0.6 0.6], 'DisplayName', 'Signal');
hold on;
plot(running_mean, 'r', 'LineWidth', 2, 'DisplayName', 'Running Mean (window=50)');
yline(0, 'k--', 'LineWidth', 1.2, 'Label', 'Zero Mean');
title('Signal with Running Mean — WSS Check  (a = 0.9)');
xlabel('Sample index'); ylabel('Amplitude');
legend; grid on;

% =========================================================
% STEP 6: Ergodicity — Ensemble Mean vs Time Mean
% =========================================================
M          = 200;
a          = 0.9;
ensemble   = zeros(M, N);

for m = 1:M
    w_e = sqrt(sigma_w2) * randn(1, N);
    s_e = zeros(1, N);
    for n = 2:N
        s_e(n) = a * s_e(n-1) + w_e(n);
    end
    ensemble(m,:) = s_e;
end

ensemble_mean = mean(ensemble, 1);   % mean across M realizations at each time instant
time_mean     = mean(signals(3,:));  % single-realization time average

figure('Name','Step 6: Ergodicity Check','NumberTitle','off');
sgtitle('Ergodicity Verification  (a = 0.9)', 'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
plot(ensemble_mean, 'b', 'LineWidth', 1.4, 'DisplayName', 'Ensemble Mean (across 200 realizations)');
yline(time_mean, 'r--', 'LineWidth', 1.8, 'Label', ['Time Mean = ', num2str(time_mean,'%.3f')]);
yline(0, 'k:', 'LineWidth', 1.2, 'Label', 'Theoretical Mean = 0');
title('Ensemble Mean over Time vs Time Average of Single Realization');
xlabel('Sample index n'); ylabel('Mean');
legend('Location','northeast'); grid on;

% Ensemble variance over time
ensemble_var = var(ensemble, 0, 1);   % variance across realizations at each time
subplot(2,1,2);
plot(ensemble_var, 'b', 'LineWidth', 1.4, 'DisplayName', 'Ensemble Variance (across 200 realizations)');
yline(th_var, 'r--', 'LineWidth', 1.8, 'Label', ['Theoretical Var = ', num2str(th_var,'%.2f')]);
title('Ensemble Variance over Time');
xlabel('Sample index n'); ylabel('Variance');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 7: Gaussianity Validation — Histogram & Q-Q Plot
% =========================================================
figure('Name','Step 7: Gaussianity Check','NumberTitle','off');
sgtitle('Gaussianity Validation of AR(1) Signal  (a = 0.9)', ...
        'FontSize', 13, 'FontWeight', 'bold');

s_plot = signals(3,:);
mu_s   = mean(s_plot);
sig_s  = std(s_plot);

subplot(1,2,1);
histogram(s_plot, 40, 'Normalization', 'pdf', 'FaceColor', [0.3 0.6 0.9], ...
          'EdgeColor', 'white', 'DisplayName', 'Empirical PDF');
hold on;
x_range = linspace(mu_s - 4*sig_s, mu_s + 4*sig_s, 300);
plot(x_range, normpdf(x_range, mu_s, sig_s), 'r-', 'LineWidth', 2.5, ...
     'DisplayName', ['Gaussian fit  \mu=', num2str(mu_s,'%.2f'), ...
                     ', \sigma=', num2str(sig_s,'%.2f')]);
xlabel('Amplitude'); ylabel('Probability Density');
title('Empirical PDF vs Gaussian Fit');
legend; grid on;

subplot(1,2,2);
qqplot(s_plot);
title('Q-Q Plot (Linearity confirms Gaussianity)');
grid on;

% =========================================================
% STEP 8: AR(2) — Richer Correlation with Spectral Peaks
% =========================================================
% AR(2): s[n] = a1*s[n-1] + a2*s[n-2] + w[n]
% Coefficients chosen for stability (roots inside unit circle)
ar2_configs = [1.2, -0.8;    % resonant, narrow peak
               0.9, -0.5;    % moderate resonance
               0.5, -0.3];   % mild resonance

figure('Name','Step 8: AR(2) Signals & PSDs','NumberTitle','off');
sgtitle('AR(2) Signals and PSDs (Spectral Peak Demonstration)', ...
        'FontSize', 13, 'FontWeight', 'bold');

f_ar2 = linspace(0, 0.5, 512);

for i = 1:size(ar2_configs, 1)
    a1 = ar2_configs(i,1);
    a2 = ar2_configs(i,2);

    % Check stability (poles inside unit circle)
    poles = roots([1, -a1, -a2]);
    if any(abs(poles) >= 1)
        warning('AR(2) config %d is unstable — skipping', i);
        continue;
    end

    w_ar2 = sqrt(sigma_w2) * randn(1, N);
    s_ar2 = zeros(1, N);
    for n = 3:N
        s_ar2(n) = a1*s_ar2(n-1) + a2*s_ar2(n-2) + w_ar2(n);
    end

    % Theoretical PSD: S(f) = sigma_w2 / |1 - a1*e^{-j2pif} - a2*e^{-j4pif}|^2
    H_denom      = 1 - a1.*exp(-1j*2*pi*f_ar2) - a2.*exp(-1j*4*pi*f_ar2);
    theoretical_psd_ar2 = sigma_w2 ./ abs(H_denom).^2;

    [psd_ar2, f_w_ar2] = pwelch(s_ar2, [], [], [], 1);

    % Time-domain subplot
    subplot(size(ar2_configs,1), 2, 2*i-1);
    plot(s_ar2, 'Color', colors(i,:));
    title(['AR(2): a_1=', num2str(a1), ', a_2=', num2str(a2)]);
    xlabel('Sample index n'); ylabel('Amplitude'); grid on;

    % PSD subplot
    subplot(size(ar2_configs,1), 2, 2*i);
    plot(f_w_ar2, 10*log10(psd_ar2), 'Color', colors(i,:), 'LineWidth', 1.2, ...
         'DisplayName', 'Welch PSD');
    hold on;
    plot(f_ar2, 10*log10(theoretical_psd_ar2), 'k--', 'LineWidth', 1.8, ...
         'DisplayName', 'Theoretical PSD');
    title(['AR(2) PSD: a_1=', num2str(a1), ', a_2=', num2str(a2)]);
    xlabel('Normalized Frequency'); ylabel('Power (dB)');
    legend('Location','northeast','FontSize',7); grid on;
end

% Pole-Zero plot for AR(2) example
figure('Name','Step 8b: Pole-Zero Plot','NumberTitle','off');
a1 = 1.2; a2 = -0.8;
zplane(1, [1, -a1, -a2]);
title('Pole-Zero Plot of AR(2)  (a_1=1.2, a_2=−0.8)', 'FontSize', 12);
grid on;

% =========================================================
% STEP 9: Theoretical vs Empirical Variance — Summary Table
% =========================================================
fprintf('\n%s\n', repmat('=', 1, 65));
fprintf('  AR(1) VARIANCE VALIDATION TABLE  (N = %d, sigma_w^2 = %.1f)\n', N, sigma_w2);
fprintf('%s\n', repmat('=', 1, 65));
fprintf('  %-6s | %-18s | %-18s | %-10s\n', ...
        'a', 'Theoretical Var', 'Empirical Var', 'Error (%)');
fprintf('  %s\n', repmat('-', 1, 58));

for i = 1:length(a_values)
    a       = a_values(i);
    s       = signals(i,:);
    th_v    = sigma_w2 / (1 - a^2);
    emp_v   = var(s);
    err_pct = abs(th_v - emp_v) / th_v * 100;
    fprintf('  %-6.2f | %-18.4f | %-18.4f | %-10.2f\n', a, th_v, emp_v, err_pct);
end

fprintf('%s\n\n', repmat('=', 1, 65));

% =========================================================
% STEP 10: WSS Mean & Variance Summary (Console)
% =========================================================
fprintf('%s\n', repmat('=', 1, 50));
fprintf('  WSS SUMMARY  (a = 0.9, N = %d)\n', N);
fprintf('%s\n', repmat('=', 1, 50));
fprintf('  Time Mean   : %.4f  (theoretical: 0)\n',      mean(signals(3,:)));
fprintf('  Time Variance: %.4f  (theoretical: %.4f)\n',  var(signals(3,:)), sigma_w2/(1-0.9^2));
fprintf('  Ergodic Time Mean (single realization): %.4f\n', mean(signals(3,:)));
fprintf('  Ergodic Ensemble Mean (at n=500, M=200): %.4f\n', ensemble_mean(500));
fprintf('%s\n\n', repmat('=', 1, 50));