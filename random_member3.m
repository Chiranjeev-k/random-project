%   MEMBER 3 — Matched Filter and Detection Performance

fprintf('\n%s\n', repmat('=', 1, 55));
fprintf('   STARTING MEMBER 3: MATCHED FILTER & DETECTION\n');
fprintf('%s\n', repmat('=', 1, 55));

% N, signals are inherited from Member 1
% v_colored, b_noise, a_noise are inherited from Member 2
rng(200);                          % Independent seed
s_target   = signals(3,:);         % AR(1) a=0.9 — strongest correlation
N_len      = length(s_target);
MC_trials  = 1000;                 % Monte Carlo trial count
n_thresh   = 80;                   % Number of ROC threshold sweep points

% Colored noise filter for detection (AR(1) LPF: pole at 0.8)
b_det = 1;
a_det = [1, -0.8];

% =========================================================
% STEP 1: Target Signal & Its Autocorrelation
% =========================================================
figure('Name','Step 1: Target Signal Overview','NumberTitle','off');
sgtitle('Target Signal — Time Domain & Autocorrelation', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
plot(s_target, 'Color', [0.2 0.4 0.8], 'LineWidth', 1.0);
title(['AR(1) Target Signal  (a = 0.9)  |  Mean = ', ...
        num2str(mean(s_target),'%.3f'), ...
       ',  Var = ', num2str(var(s_target),'%.3f')]);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(2,1,2);
max_lag_s = 150;
[acf_s, lags_s] = xcorr(s_target, max_lag_s, 'biased');
% Theoretical ACF overlay
a_ar = 0.9;
sigma_w2_ar = 1;
sigma_s2    = sigma_w2_ar / (1 - a_ar^2);
lags_th     = -max_lag_s:max_lag_s;
acf_th      = sigma_s2 * a_ar .^ abs(lags_th);

plot(lags_s, acf_s, 'b', 'LineWidth', 1.2, 'DisplayName', 'Empirical ACF');
hold on;
plot(lags_th, acf_th, 'r--', 'LineWidth', 1.8, 'DisplayName', 'Theoretical ACF');
title('Autocorrelation of Target Signal');
xlabel('Lag k'); ylabel('R_s[k]');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 2: Observation Model — Signal + Colored Noise
% =========================================================
w_noise          = randn(1, N_len);
colored_noise_det = filter(b_det, a_det, w_noise);

% Normalize noise to unity variance for controlled SNR
colored_noise_det = colored_noise_det / std(colored_noise_det);

x_obs = s_target + colored_noise_det;   % H1: signal present

figure('Name','Step 2: Observation Model','NumberTitle','off');
sgtitle('Observation Model: Signal, Noise, and Observed Signal', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(3,1,1);
plot(s_target, 'Color', [0.2 0.4 0.8], 'LineWidth', 1.0);
title('Target Signal  s[n]');
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(3,1,2);
plot(colored_noise_det, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
title(['Colored Noise  v[n]  |  Var = ', num2str(var(colored_noise_det),'%.3f')]);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(3,1,3);
plot(x_obs, 'Color', [0.7 0.2 0.2], 'LineWidth', 1.0);
title(['Observed Signal  x[n] = s[n] + v[n]  |  Input SNR = ', ...
        num2str(10*log10(var(s_target)/var(colored_noise_det)),'%.2f'), ' dB']);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

% =========================================================
% STEP 3: Matched Filter — Time & Frequency Domain
% =========================================================
% Impulse response: h[n] = s[N-1-n]  (time-reversed signal)
h_mf = flip(s_target);

% Filter output
y_mf_h1 = conv(x_obs,    h_mf, 'same');   % H1: signal + noise
y_mf_h0 = conv(colored_noise_det, h_mf, 'same');  % H0: noise only

% Frequency-domain view: |H_MF(f)| = |S*(f)| = |S(f)|
NFFT       = 2^nextpow2(N_len);
S_f        = fft(s_target, NFFT);
H_mf_f     = fft(h_mf,     NFFT);
f_axis_mf  = (0:NFFT/2-1) / NFFT;

figure('Name','Step 3: Matched Filter','NumberTitle','off');
sgtitle('Matched Filter — Impulse Response, Output, Frequency Response', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(3,1,1);
plot(h_mf, 'Color', [0.5 0.0 0.5], 'LineWidth', 1.0);
title('Matched Filter Impulse Response  h[n] = s[N-1-n]  (Time-Reversed Signal)');
xlabel('Sample index n'); ylabel('h[n]'); grid on;

subplot(3,1,2);
plot(y_mf_h1, 'Color', [0.8 0.4 0.1], 'LineWidth', 1.2, 'DisplayName', 'H1 Output (Signal+Noise)');
hold on;
plot(y_mf_h0, 'Color', [0.4 0.4 0.4], 'LineWidth', 1.0, 'DisplayName', 'H0 Output (Noise Only)');
xline(N_len/2, 'b--', 'LineWidth', 1.5, 'Label', 'Peak Expected at n=N/2');
title('Matched Filter Output — H1 vs H0');
xlabel('Sample index n'); ylabel('Amplitude');
legend('Location','northeast'); grid on;

subplot(3,1,3);
plot(f_axis_mf, 20*log10(abs(S_f(1:NFFT/2))),   'b',   'LineWidth', 1.5, ...
     'DisplayName', '|S(f)|  (Signal Spectrum)');
hold on;
plot(f_axis_mf, 20*log10(abs(H_mf_f(1:NFFT/2))), 'r--', 'LineWidth', 1.5, ...
     'DisplayName', '|H_{MF}(f)|  (MF Frequency Response)');
title('Matched Filter: Signal Spectrum vs Filter Frequency Response  (|H_{MF}|=|S*|)');
xlabel('Normalized Frequency'); ylabel('Magnitude (dB)');
legend('Location','northeast'); grid on;

% =========================================================
% STEP 4: SNR Computation — Input vs Output
% =========================================================
signal_out  = conv(s_target,          h_mf, 'same');
noise_out   = conv(colored_noise_det, h_mf, 'same');

snr_in_lin  = var(s_target)   / var(colored_noise_det);
snr_out_lin = var(signal_out) / var(noise_out);
snr_in_dB   = 10*log10(snr_in_lin);
snr_out_dB  = 10*log10(snr_out_lin);
snr_gain_dB = snr_out_dB - snr_in_dB;

% Theoretical maximum SNR gain for matched filter in white noise:
% SNR_out_max = 2*E/N0 where E = signal energy
% In colored noise the gain depends on the noise PSD, so we show
% the white-noise bound: SNR_gain_theory = E_s / sigma_v2
E_signal         = sum(s_target.^2);          % Signal energy
theoretical_gain = E_signal / var(colored_noise_det);  % linear

figure('Name','Step 4: SNR Analysis','NumberTitle','off');
sgtitle('SNR Analysis — Input vs Output', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
categories = {'Input SNR (dB)', 'Output SNR (dB)'};
bar([snr_in_dB, snr_out_dB], 'FaceColor', [0.3 0.6 0.9]);
set(gca, 'XTickLabel', categories);
ylabel('SNR (dB)');
title(['Input SNR = ', num2str(snr_in_dB,'%.2f'), ' dB  →  Output SNR = ', ...
        num2str(snr_out_dB,'%.2f'), ' dB  |  Gain = ', num2str(snr_gain_dB,'%.2f'), ' dB']);
grid on;

subplot(2,1,2);
% Signal energy distribution
plot(cumsum(s_target.^2), 'b', 'LineWidth', 1.5, 'DisplayName', 'Cumulative Signal Energy');
title(['Signal Energy  E = ', num2str(E_signal,'%.2f'), ...
       '   |   Theoretical SNR Gain (white noise bound) = ', ...
       num2str(10*log10(theoretical_gain),'%.2f'), ' dB']);
xlabel('Sample index n'); ylabel('Cumulative Energy');
legend; grid on;

% =========================================================
% STEP 5: Output Distribution — H0 vs H1 (Monte Carlo)
% =========================================================
% Collect max matched filter output under H0 and H1
mf_peaks_h0 = zeros(1, MC_trials);
mf_peaks_h1 = zeros(1, MC_trials);

for trial = 1:MC_trials
    w_t = randn(1, N_len);
    v_t = filter(b_det, a_det, w_t);
    v_t = v_t / std(v_t);   % Normalize noise

    y_h0 = conv(v_t,              h_mf, 'same');
    y_h1 = conv(s_target + v_t,   h_mf, 'same');

    mf_peaks_h0(trial) = max(y_h0);
    mf_peaks_h1(trial) = max(y_h1);
end

figure('Name','Step 5: Output Distributions','NumberTitle','off');
sgtitle('Matched Filter Output Distribution — H_0 vs H_1  (Monte Carlo)', ...
        'FontSize', 13, 'FontWeight', 'bold');

histogram(mf_peaks_h0, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.5 0.5 0.9], 'FaceAlpha', 0.6, 'DisplayName', 'H_0 (Noise Only)');
hold on;
histogram(mf_peaks_h1, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.9 0.4 0.3], 'FaceAlpha', 0.6, 'DisplayName', 'H_1 (Signal + Noise)');

% Gaussian fit overlays
mu0 = mean(mf_peaks_h0); s0 = std(mf_peaks_h0);
mu1 = mean(mf_peaks_h1); s1 = std(mf_peaks_h1);
x_fit = linspace(min([mf_peaks_h0, mf_peaks_h1]), max([mf_peaks_h0, mf_peaks_h1]), 300);
plot(x_fit, normpdf(x_fit, mu0, s0), 'b-',  'LineWidth', 2.0, 'DisplayName', 'H_0 Gaussian Fit');
plot(x_fit, normpdf(x_fit, mu1, s1), 'r-',  'LineWidth', 2.0, 'DisplayName', 'H_1 Gaussian Fit');

xline(0.5*(mu0+mu1), 'k--', 'LineWidth', 1.8, 'Label', 'Decision Threshold');
xlabel('Max Matched Filter Output'); ylabel('Probability Density');
legend('Location','northwest'); grid on;

% =========================================================
% STEP 6: ROC Curve — Single SNR + AUC
% =========================================================
thresholds = linspace(min([mf_peaks_h0, mf_peaks_h1]), ...
                      max([mf_peaks_h0, mf_peaks_h1]), n_thresh);
tpr = zeros(1, n_thresh);
fpr = zeros(1, n_thresh);

for k = 1:n_thresh
    th       = thresholds(k);
    tpr(k)   = mean(mf_peaks_h1 > th);   % P_D
    fpr(k)   = mean(mf_peaks_h0 > th);   % P_FA
end

% Compute AUC via trapezoidal integration
[fpr_sorted, sort_idx] = sort(fpr);
tpr_sorted = tpr(sort_idx);
auc = trapz(fpr_sorted, tpr_sorted);

figure('Name','Step 6: ROC Curve','NumberTitle','off');
sgtitle('Receiver Operating Characteristic (ROC) Curve', ...
        'FontSize', 13, 'FontWeight', 'bold');

plot(fpr_sorted, tpr_sorted, 'b-o', 'LineWidth', 2.0, 'MarkerSize', 4, ...
     'DisplayName', ['Matched Filter  (AUC = ', num2str(auc,'%.4f'), ')']);
hold on;
plot([0 1], [0 1], 'k--', 'LineWidth', 1.2, 'DisplayName', 'Random Classifier (AUC = 0.5)');
fill([fpr_sorted, fliplr(fpr_sorted)], [tpr_sorted, zeros(1,n_thresh)], ...
     'b', 'FaceAlpha', 0.08, 'EdgeColor', 'none', 'HandleVisibility','off');

xlabel('False Positive Rate  P_{FA}');
ylabel('True Positive Rate  P_D');
legend('Location','southeast'); grid on;
xlim([0 1]); ylim([0 1.05]);

% =========================================================
% STEP 7: ROC Curves Across Multiple SNR Levels
% =========================================================
snr_db_roc  = [-5, 0, 5, 10, 15];
colors_roc  = [0.8 0.2 0.2; 0.9 0.6 0.0; 0.2 0.7 0.2; 0.1 0.4 0.9; 0.5 0.0 0.7];
auc_roc     = zeros(1, length(snr_db_roc));

figure('Name','Step 7: Multi-SNR ROC','NumberTitle','off');
sgtitle('ROC Curves at Multiple SNR Levels — Matched Filter', ...
        'FontSize', 13, 'FontWeight', 'bold');
hold on;

for si = 1:length(snr_db_roc)
    snr_lin_i   = 10^(snr_db_roc(si)/10);
    noise_pwr_i = var(s_target) / snr_lin_i;

    peaks_h0_i = zeros(1, MC_trials);
    peaks_h1_i = zeros(1, MC_trials);

    for trial = 1:MC_trials
        w_i  = randn(1, N_len);
        v_i  = filter(b_det, a_det, w_i);
        v_i  = sqrt(noise_pwr_i) * v_i / std(v_i);

        y0_i = conv(v_i,              h_mf, 'same');
        y1_i = conv(s_target + v_i,   h_mf, 'same');

        peaks_h0_i(trial) = max(y0_i);
        peaks_h1_i(trial) = max(y1_i);
    end

    th_i  = linspace(min([peaks_h0_i, peaks_h1_i]), ...
                     max([peaks_h0_i, peaks_h1_i]), n_thresh);
    tpr_i = zeros(1, n_thresh);
    fpr_i = zeros(1, n_thresh);
    for k = 1:n_thresh
        tpr_i(k) = mean(peaks_h1_i > th_i(k));
        fpr_i(k) = mean(peaks_h0_i > th_i(k));
    end

    [fpr_i_s, idx_i] = sort(fpr_i);
    tpr_i_s = tpr_i(idx_i);
    auc_roc(si) = trapz(fpr_i_s, tpr_i_s);

    plot(fpr_i_s, tpr_i_s, '-', 'Color', colors_roc(si,:), 'LineWidth', 1.8, ...
         'DisplayName', ['SNR = ', num2str(snr_db_roc(si)), ' dB  (AUC=', ...
                          num2str(auc_roc(si),'%.3f'), ')']);
end

plot([0 1], [0 1], 'k--', 'LineWidth', 1.2, 'DisplayName', 'Random Classifier');
xlabel('False Positive Rate  P_{FA}');
ylabel('True Positive Rate  P_D');
legend('Location','southeast', 'FontSize', 8); grid on;
xlim([0 1]); ylim([0 1.05]);

% =========================================================
% STEP 8: Output SNR vs Input SNR — Empirical & Theoretical
% =========================================================
snr_db_sweep  = -10:2:20;
snr_out_emp   = zeros(1, length(snr_db_sweep));
snr_out_theory = zeros(1, length(snr_db_sweep));

for i = 1:length(snr_db_sweep)
    snr_lin_sw   = 10^(snr_db_sweep(i)/10);
    noise_pwr_sw = var(s_target) / snr_lin_sw;

    w_sw   = randn(1, N_len);
    v_sw   = filter(b_det, a_det, w_sw);
    v_sw   = sqrt(noise_pwr_sw) * v_sw / std(v_sw);

    s_out_sw = conv(s_target, h_mf, 'same');
    n_out_sw = conv(v_sw,     h_mf, 'same');

    snr_out_emp(i)    = 10*log10(var(s_out_sw) / var(n_out_sw));

    % Theoretical output SNR for matched filter in white noise:
    % SNR_out = E_s / N0 = E_s / noise_pwr (since noise is normalized)
    snr_out_theory(i) = 10*log10(E_signal / noise_pwr_sw);
end

figure('Name','Step 8: SNR Improvement','NumberTitle','off');
sgtitle('Matched Filter SNR Improvement — Empirical vs Theoretical Bound', ...
        'FontSize', 13, 'FontWeight', 'bold');

plot(snr_db_sweep, snr_out_emp,    'b-o', 'LineWidth', 1.8, 'MarkerFaceColor', 'b', ...
     'DisplayName', 'Empirical Output SNR');
hold on;
plot(snr_db_sweep, snr_out_theory, 'r--', 'LineWidth', 2.0, ...
     'DisplayName', 'Theoretical Bound  (E_s / N_0)');
plot(snr_db_sweep, snr_db_sweep,   'k:',  'LineWidth', 1.2, ...
     'DisplayName', 'No Gain (Output = Input)');
xlabel('Input SNR (dB)'); ylabel('Output SNR (dB)');
legend('Location','northwest'); grid on;

% =========================================================
% STEP 9: Sensitivity — Effect of Signal Correlation on Detection
% =========================================================
% How does the AR coefficient (signal correlation) affect AUC?
a_sens    = [0.2, 0.6, 0.9];
auc_sens  = zeros(1, length(a_sens));
snr_fixed = 5;   % dB
snr_lin_fixed = 10^(snr_fixed/10);

for ai = 1:length(a_sens)
    a_i = a_sens(ai);

    % Generate AR(1) signal for this correlation level
    w_sig_i = randn(1, N_len);
    s_i     = zeros(1, N_len);
    for n = 2:N_len
        s_i(n) = a_i * s_i(n-1) + w_sig_i(n);
    end

    h_i          = flip(s_i);
    noise_pwr_ai = var(s_i) / snr_lin_fixed;

    pk_h0_i = zeros(1, MC_trials);
    pk_h1_i = zeros(1, MC_trials);

    for trial = 1:MC_trials
        w_t  = randn(1, N_len);
        v_t  = filter(b_det, a_det, w_t);
        v_t  = sqrt(noise_pwr_ai) * v_t / std(v_t);

        y0 = conv(v_t,          h_i, 'same');
        y1 = conv(s_i + v_t,    h_i, 'same');

        pk_h0_i(trial) = max(y0);
        pk_h1_i(trial) = max(y1);
    end

    th_s   = linspace(min([pk_h0_i, pk_h1_i]), max([pk_h0_i, pk_h1_i]), n_thresh);
    tpr_s  = zeros(1, n_thresh);
    fpr_s  = zeros(1, n_thresh);
    for k = 1:n_thresh
        tpr_s(k) = mean(pk_h1_i > th_s(k));
        fpr_s(k) = mean(pk_h0_i > th_s(k));
    end
    [fpr_s_sorted, idx_s] = sort(fpr_s);
    tpr_s_sorted           = tpr_s(idx_s);
    auc_sens(ai)           = trapz(fpr_s_sorted, tpr_s_sorted);
end

% Sensitivity — Effect of Noise Bandwidth
cutoffs_bw  = [0.2, 0.35, 0.5, 0.65, 0.8];
auc_bw      = zeros(1, length(cutoffs_bw));

for bi = 1:length(cutoffs_bw)
    [b_bw, a_bw] = butter(4, cutoffs_bw(bi));

    pk_h0_b = zeros(1, MC_trials);
    pk_h1_b = zeros(1, MC_trials);

    for trial = 1:MC_trials
        w_t  = randn(1, N_len);
        v_t  = filter(b_bw, a_bw, w_t);
        if std(v_t) > 0
            v_t = v_t / std(v_t);
        end

        y0 = conv(v_t,              h_mf, 'same');
        y1 = conv(s_target + v_t,   h_mf, 'same');

        pk_h0_b(trial) = max(y0);
        pk_h1_b(trial) = max(y1);
    end

    th_b  = linspace(min([pk_h0_b, pk_h1_b]), max([pk_h0_b, pk_h1_b]), n_thresh);
    tpr_b = zeros(1, n_thresh);
    fpr_b = zeros(1, n_thresh);
    for k = 1:n_thresh
        tpr_b(k) = mean(pk_h1_b > th_b(k));
        fpr_b(k) = mean(pk_h0_b > th_b(k));
    end
    [fpr_b_s, idx_b] = sort(fpr_b);
    tpr_b_s           = tpr_b(idx_b);
    auc_bw(bi)        = trapz(fpr_b_s, tpr_b_s);
end

figure('Name','Step 9: Sensitivity Analysis','NumberTitle','off');
sgtitle('Detection Sensitivity — Signal Correlation & Noise Bandwidth', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(1,2,1);
bar(categorical(arrayfun(@(x) ['a=',num2str(x)], a_sens, 'UniformOutput', false)), ...
    auc_sens, 'FaceColor', [0.3 0.6 0.9]);
yline(0.5, 'r--', 'LineWidth', 1.5, 'Label', 'Random Classifier');
yline(1.0, 'k:',  'LineWidth', 1.2, 'Label', 'Perfect Detector');
title(['AUC vs Signal Correlation  (SNR = ', num2str(snr_fixed), ' dB)']);
xlabel('AR Coefficient a'); ylabel('AUC'); ylim([0 1.1]); grid on;

subplot(1,2,2);
plot(cutoffs_bw, auc_bw, '-s', 'Color', [0.7 0.2 0.5], 'LineWidth', 2.0, ...
     'MarkerFaceColor', [0.7 0.2 0.5], 'MarkerSize', 8);
yline(0.5, 'r--', 'LineWidth', 1.5, 'Label', 'Random Classifier');
yline(1.0, 'k:',  'LineWidth', 1.2, 'Label', 'Perfect Detector');
title('AUC vs Noise Bandwidth  (LPF Cutoff)');
xlabel('Normalized LPF Cutoff Frequency'); ylabel('AUC');
ylim([0 1.1]); grid on;

% =========================================================
% STEP 10: P_D vs SNR at Fixed P_FA (Operating Point)
% =========================================================
pfa_target   = 0.10;   % Fixed false alarm rate
snr_pd_sweep = -10:2:20;
pd_at_pfa    = zeros(1, length(snr_pd_sweep));

for i = 1:length(snr_pd_sweep)
    snr_lin_i  = 10^(snr_pd_sweep(i)/10);
    npwr_i     = var(s_target) / snr_lin_i;

    pk0 = zeros(1, MC_trials);
    pk1 = zeros(1, MC_trials);

    for trial = 1:MC_trials
        w_t = randn(1, N_len);
        v_t = filter(b_det, a_det, w_t);
        v_t = sqrt(npwr_i) * v_t / std(v_t);

        pk0(trial) = max(conv(v_t,            h_mf, 'same'));
        pk1(trial) = max(conv(s_target + v_t, h_mf, 'same'));
    end

    % Threshold from H0 distribution at target P_FA
    th_pfa        = quantile(pk0, 1 - pfa_target);
    pd_at_pfa(i)  = mean(pk1 > th_pfa);
end

figure('Name','Step 10: P_D vs SNR','NumberTitle','off');
sgtitle(['Detection Probability P_D vs SNR  (Fixed P_{FA} = ', ...
          num2str(pfa_target), ')', ], 'FontSize', 13, 'FontWeight', 'bold');

plot(snr_pd_sweep, pd_at_pfa, 'b-o', 'LineWidth', 2.0, 'MarkerFaceColor', 'b', ...
     'DisplayName', 'Matched Filter');
hold on;
yline(pfa_target, 'r--', 'LineWidth', 1.5, 'Label', 'P_{FA} Level');
yline(1.0,        'k:',  'LineWidth', 1.2, 'Label', 'P_D = 1');
xlabel('Input SNR (dB)'); ylabel('Detection Probability P_D');
legend('Location','southeast'); grid on;
ylim([0 1.1]);

% =========================================================
% SUMMARY TABLE (Console)
% =========================================================
fprintf('\n%s\n', repmat('=', 1, 65));
fprintf('  MEMBER 3 — MATCHED FILTER & DETECTION SUMMARY\n');
fprintf('%s\n', repmat('=', 1, 65));
fprintf('  %-35s : %.4f\n', 'Signal Energy E_s',                   E_signal);
fprintf('  %-35s : %.2f dB\n','Input SNR',                          snr_in_dB);
fprintf('  %-35s : %.2f dB\n','Output SNR',                         snr_out_dB);
fprintf('  %-35s : %.2f dB\n','SNR Gain',                           snr_gain_dB);
fprintf('  %-35s : %.2f dB\n','Theoretical SNR Gain (white noise)', ...
         10*log10(theoretical_gain));
fprintf('  %-35s : %.4f\n', 'AUC (single SNR ROC)',                 auc);
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  AUC vs Input SNR (Multi-SNR ROC Curves)\n');
fprintf('  %-12s | %-10s\n', 'SNR (dB)', 'AUC');
fprintf('  %s\n', repmat('-', 1, 26));
for si = 1:length(snr_db_roc)
    fprintf('  %-12d | %-10.4f\n', snr_db_roc(si), auc_roc(si));
end
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  AUC vs Signal Correlation  (SNR = %d dB)\n', snr_fixed);
fprintf('  %-12s | %-10s\n', 'AR coeff a', 'AUC');
fprintf('  %s\n', repmat('-', 1, 26));
for ai = 1:length(a_sens)
    fprintf('  %-12.2f | %-10.4f\n', a_sens(ai), auc_sens(ai));
end
fprintf('%s\n', repmat('-', 1, 65));
fprintf('  AUC vs Noise Bandwidth\n');
fprintf('  %-12s | %-10s\n', 'LPF Cutoff', 'AUC');
fprintf('  %s\n', repmat('-', 1, 26));
for bi = 1:length(cutoffs_bw)
    fprintf('  %-12.2f | %-10.4f\n', cutoffs_bw(bi), auc_bw(bi));
end
fprintf('%s\n\n', repmat('=', 1, 65));