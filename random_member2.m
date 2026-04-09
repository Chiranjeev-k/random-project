%   MEMBER 2 — Noise Modeling and Spectral Analysis

fprintf('\n%s\n', repmat('=', 1, 55));
fprintf('   STARTING MEMBER 2: NOISE MODELING & SPECTRAL ANALYSIS\n');
fprintf('%s\n', repmat('=', 1, 55));

% N is taken from Member 1 (N = 1000)
sigma_v2    = 1;
rng(100);                   % Independent seed from Member 1
window      = hamming(256);
noverlap    = 128;
nfft        = 512;
cutoff_freq = 0.4;          % Primary LPF cutoff (normalized, 0–1)

% =========================================================
% STEP 1: White Noise vs Colored Noise (Time Domain)
% =========================================================
v_white = sqrt(sigma_v2) * randn(1, N);

% Primary filter: 4th-order Butterworth LPF
[b_noise, a_noise] = butter(4, cutoff_freq);
v_colored          = filter(b_noise, a_noise, v_white);

figure('Name','Step 1: Noise Time Domain','NumberTitle','off');
sgtitle('Time-Domain: White Noise vs Colored Noise', 'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
plot(v_white, 'Color', [0.5 0.5 0.5]);
title(['White Gaussian Noise  |  Var = ', num2str(var(v_white),'%.3f')]);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

subplot(2,1,2);
plot(v_colored, 'Color', [0.8 0.3 0.3]);
title(['Colored Noise — Butterworth LPF  |  Var = ', num2str(var(v_colored),'%.3f')]);
xlabel('Sample index n'); ylabel('Amplitude'); grid on;

% =========================================================
% STEP 2: Filter Frequency Response — Magnitude & Phase
% =========================================================
% Visualize what the LTI system does in frequency domain
% before applying it to the noise

[H_butter, f_H] = freqz(b_noise, a_noise, nfft/2+1, 1);

figure('Name','Step 2: LTI Filter Response','NumberTitle','off');
sgtitle('LTI Filter Frequency Response (4th-Order Butterworth LPF)', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(3,1,1);
plot(f_H, 20*log10(abs(H_butter)), 'b', 'LineWidth', 1.8);
xline(cutoff_freq/2, 'r--', 'LineWidth', 1.5, 'Label', 'Cutoff');
ylabel('Magnitude (dB)'); title('Magnitude Response |H(f)|');
ylim([-80 5]); grid on;

subplot(3,1,2);
plot(f_H, angle(H_butter)*(180/pi), 'Color', [0.6 0.0 0.6], 'LineWidth', 1.8);
xline(cutoff_freq/2, 'r--', 'LineWidth', 1.5, 'Label', 'Cutoff');
ylabel('Phase (degrees)'); title('Phase Response ∠H(f)');
grid on;

subplot(3,1,3);
grpdelay(b_noise, a_noise, nfft/2+1, 1);
title('Group Delay (samples)');
grid on;

% =========================================================
% STEP 3: PSD Comparison — White vs Colored vs Theoretical
% =========================================================
[psd_white,   f_noise] = pwelch(v_white,   window, noverlap, nfft, 1);
[psd_colored, ~      ] = pwelch(v_colored, window, noverlap, nfft, 1);

% Theoretical: S_colored(f) = |H(f)|^2 * sigma_v2
theoretical_psd_colored = (abs(H_butter).^2) * sigma_v2;

% Theoretical flat PSD of white noise: sigma_v2 (constant)
theoretical_psd_white   = sigma_v2 * ones(size(f_H));

figure('Name','Step 3: PSD Comparison','NumberTitle','off');
sgtitle('PSD: White vs Colored Noise (Empirical & Theoretical)', ...
        'FontSize', 13, 'FontWeight', 'bold');

plot(f_noise, 10*log10(psd_white),   'Color',[0.5 0.5 0.5], 'LineWidth',1.2, ...
     'DisplayName','White Noise (Empirical)');
hold on;
plot(f_H, 10*log10(theoretical_psd_white), 'k:', 'LineWidth', 1.5, ...
     'DisplayName', 'White Noise (Theoretical, flat)');
plot(f_noise, 10*log10(psd_colored), 'Color',[0.8 0.3 0.3], 'LineWidth',1.5, ...
     'DisplayName','Colored Noise (Empirical)');
plot(f_H,     10*log10(theoretical_psd_colored), 'k--', 'LineWidth',2.0, ...
     'DisplayName','Colored Noise (Theoretical  S_y = |H|²·σ²)');
xline(cutoff_freq/2, 'b:', 'LineWidth',1.5, 'DisplayName','Filter Cutoff');

xlabel('Normalized Frequency (cycles/sample)');
ylabel('PSD (dB)'); legend('Location','southwest'); grid on;
ylim([-45 10]);

% =========================================================
% STEP 4: ACF of White vs Colored Noise
% =========================================================
max_lag_noise = 100;

[acf_white,   lags_n] = xcorr(v_white,   max_lag_noise, 'biased');
[acf_colored, ~     ] = xcorr(v_colored, max_lag_noise, 'biased');

% Theoretical ACF of colored noise = IFFT of theoretical PSD
acf_theoretical_colored = ifft(ifftshift( ...
    [theoretical_psd_colored; flipud(theoretical_psd_colored(2:end-1))] ...
));
acf_theoretical_colored = real(acf_theoretical_colored);
acf_theoretical_centered = [acf_theoretical_colored(end-max_lag_noise+1:end); ...
                             acf_theoretical_colored(1:max_lag_noise+1)];
lags_th = -max_lag_noise:max_lag_noise;

figure('Name','Step 4: Noise ACF','NumberTitle','off');
sgtitle('Autocorrelation: White vs Colored Noise', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
stem(lags_n, acf_white, 'Color',[0.5 0.5 0.5], 'MarkerSize',2);
title('ACF of White Noise  (≈ impulse at lag 0)');
xlabel('Lag k'); ylabel('R_v[k]'); grid on;

subplot(2,1,2);
plot(lags_n, acf_colored, 'r', 'LineWidth',1.4, 'DisplayName','Empirical ACF');
hold on;
plot(lags_th, acf_theoretical_centered(1:length(lags_th)), 'k--', ...
     'LineWidth',1.8, 'DisplayName','Theoretical ACF');
title('ACF of Colored Noise  (spread due to LTI filtering)');
xlabel('Lag k'); ylabel('R_{vc}[k]'); legend; grid on;

% =========================================================
% STEP 5: Multiple Filter Types — LPF / HPF / BPF
% =========================================================
% Show that different LTI systems produce different colored noise types

% Low-pass filter (already computed above)
v_lpf = v_colored;

% High-pass filter (same order, complementary cutoff)
[b_hp, a_hp] = butter(4, cutoff_freq, 'high');
v_hpf        = filter(b_hp, a_hp, v_white);

% Band-pass filter
[b_bp, a_bp] = butter(4, [0.2 0.5]);
v_bpf        = filter(b_bp, a_bp, v_white);

[psd_lpf, f_filt] = pwelch(v_lpf, window, noverlap, nfft, 1);
[psd_hpf, ~     ] = pwelch(v_hpf, window, noverlap, nfft, 1);
[psd_bpf, ~     ] = pwelch(v_bpf, window, noverlap, nfft, 1);

figure('Name','Step 5: Multiple Noise Types','NumberTitle','off');
sgtitle('Colored Noise via Different LTI Filters', ...
        'FontSize', 13, 'FontWeight', 'bold');

% Time domain
subplot(3,2,1); plot(v_lpf,'r'); title('LPF Colored Noise (time)'); xlabel('n'); grid on;
subplot(3,2,3); plot(v_hpf,'b'); title('HPF Colored Noise (time)'); xlabel('n'); grid on;
subplot(3,2,5); plot(v_bpf,'Color',[0.1 0.6 0.2]); title('BPF Colored Noise (time)'); xlabel('n'); grid on;

% PSD
subplot(3,2,2);
plot(f_filt, 10*log10(psd_lpf), 'r', 'LineWidth',1.5);
title('LPF Noise PSD'); xlabel('Normalized Freq'); ylabel('dB'); grid on; ylim([-45 10]);

subplot(3,2,4);
plot(f_filt, 10*log10(psd_hpf), 'b', 'LineWidth',1.5);
title('HPF Noise PSD'); xlabel('Normalized Freq'); ylabel('dB'); grid on; ylim([-45 10]);

subplot(3,2,6);
plot(f_filt, 10*log10(psd_bpf), 'Color',[0.1 0.6 0.2], 'LineWidth',1.5);
title('BPF Noise PSD'); xlabel('Normalized Freq'); ylabel('dB'); grid on; ylim([-45 10]);

% =========================================================
% STEP 6: Cross-PSD and Coherence (White Input → Colored Output)
% =========================================================
figure('Name','Step 6: Cross-PSD & Coherence','NumberTitle','off');
sgtitle('Cross-Spectral Density & Magnitude-Squared Coherence', ...
        'FontSize', 13, 'FontWeight', 'bold');

[cpsd_wc, f_cpsd] = cpsd(v_white, v_colored, window, noverlap, nfft, 1);
[coh_wc,  f_coh ] = mscohere(v_white, v_colored, window, noverlap, nfft, 1);

% Theoretical cross-PSD: P_xy(f) = H(f) * sigma_v2
% (input white noise drives the filter → output is colored noise)
theoretical_cpsd = H_butter * sigma_v2;

subplot(2,1,1);
plot(f_cpsd, 10*log10(abs(cpsd_wc)), 'Color',[0.4 0.2 0.6], 'LineWidth',1.5, ...
     'DisplayName','Empirical Cross-PSD');
hold on;
plot(f_H, 10*log10(abs(theoretical_cpsd)), 'k--', 'LineWidth',1.8, ...
     'DisplayName','Theoretical  P_{xy} = H(f)·σ²_v');
xline(cutoff_freq/2, 'b:', 'LineWidth',1.5, 'DisplayName','Cutoff');
title('Magnitude of Cross-PSD  |P_{xy}(f)|');
xlabel('Normalized Frequency'); ylabel('Magnitude (dB)');
legend; grid on;

subplot(2,1,2);
plot(f_coh, coh_wc, 'Color',[0.2 0.6 0.4], 'LineWidth',1.5);
xline(cutoff_freq/2, 'r--', 'LineWidth',1.5, 'Label','Cutoff');
yline(1, 'k:', 'LineWidth',1.2, 'Label','Coherence = 1');
title('Magnitude-Squared Coherence  C_{xy}(f)');
xlabel('Normalized Frequency'); ylabel('Coherence (0–1)');
ylim([0 1.15]); grid on;

% =========================================================
% STEP 7: Noise Stationarity Check (Segment-wise)
% =========================================================
K_noise = 10;
seg_len_n = floor(N / K_noise);
seg_means_n = zeros(1, K_noise);
seg_vars_n  = zeros(1, K_noise);

for k = 1:K_noise
    seg             = v_colored((k-1)*seg_len_n+1 : k*seg_len_n);
    seg_means_n(k)  = mean(seg);
    seg_vars_n(k)   = var(seg);
end

% Theoretical variance of filtered noise: sigma_v2 * sum(|h[n]|^2)
% = sigma_v2 * integral of |H(f)|^2 df  (Parseval's theorem)
theoretical_noise_var = sigma_v2 * sum(abs(H_butter).^2) / length(H_butter);

figure('Name','Step 7: Noise Stationarity','NumberTitle','off');
sgtitle('Colored Noise Stationarity Check (Segment-wise Statistics)', ...
        'FontSize', 13, 'FontWeight', 'bold');

subplot(2,1,1);
bar(1:K_noise, seg_means_n, 'FaceColor',[0.8 0.5 0.3]);
yline(0, 'r--', 'LineWidth',1.5, 'Label','Expected Mean = 0');
title('Segment Means (should be ≈ 0 for zero-mean noise)');
xlabel('Segment index'); ylabel('Mean'); grid on;

subplot(2,1,2);
bar(1:K_noise, seg_vars_n, 'FaceColor',[0.4 0.7 0.8]);
yline(theoretical_noise_var, 'r--', 'LineWidth',1.8, ...
      'Label',['Theoretical Var = ', num2str(theoretical_noise_var,'%.3f')]);
title('Segment Variances vs Theoretical (Parseval)');
xlabel('Segment index'); ylabel('Variance'); grid on;

% =========================================================
% STEP 8: Band Power Analysis
% =========================================================
% Quantify how much power falls in each frequency band

bands = [0.0 0.1; 0.1 0.2; 0.2 0.3; 0.3 0.4; 0.4 0.5];
band_labels = {'0.0–0.1','0.1–0.2','0.2–0.3','0.3–0.4','0.4–0.5'};
power_white   = zeros(1, size(bands,1));
power_colored = zeros(1, size(bands,1));

for b = 1:size(bands,1)
    idx = f_noise >= bands(b,1) & f_noise < bands(b,2);
    df  = f_noise(2) - f_noise(1);
    power_white(b)   = sum(psd_white(idx))   * df;
    power_colored(b) = sum(psd_colored(idx)) * df;
end

figure('Name','Step 8: Band Power','NumberTitle','off');
sgtitle('Band Power Distribution: White vs Colored Noise', ...
        'FontSize', 13, 'FontWeight', 'bold');

x_bands = 1:length(band_labels);
bar_w = bar(x_bands - 0.2, power_white,   0.35, 'FaceColor',[0.5 0.5 0.5], ...
            'DisplayName','White Noise');
hold on;
bar(x_bands + 0.2, power_colored, 0.35, 'FaceColor',[0.8 0.3 0.3], ...
    'DisplayName','Colored Noise');
set(gca, 'XTick', x_bands, 'XTickLabel', band_labels);
xlabel('Frequency Band (normalized)');
ylabel('Band Power (linear)');
legend; grid on;

% =========================================================
% STEP 9: Summary Table (Console)
% =========================================================
fprintf('\n%s\n', repmat('=', 1, 60));
fprintf('  MEMBER 2 — NOISE MODELING SUMMARY TABLE\n');
fprintf('%s\n', repmat('=', 1, 60));
fprintf('  %-30s : %.4f  (Expected ≈ %.1f)\n', 'White Noise Variance',   var(v_white),   sigma_v2);
fprintf('  %-30s : %.4f\n', 'Colored Noise Variance (LPF)',  var(v_colored));
fprintf('  %-30s : %.4f\n', 'Colored Noise Variance (HPF)',  var(v_hpf));
fprintf('  %-30s : %.4f\n', 'Colored Noise Variance (BPF)',  var(v_bpf));
fprintf('  %-30s : %.4f\n', 'Theoretical Noise Var (Parseval)', theoretical_noise_var);
fprintf('  %-30s : %s\n',   'Filter Type (primary)',         '4th-Order Butterworth LPF');
fprintf('  %-30s : %.2f\n', 'Normalized Cutoff',             cutoff_freq);
fprintf('%s\n', repmat('-', 1, 60));
fprintf('  BAND POWER BREAKDOWN\n');
fprintf('  %-12s | %-18s | %-18s\n', 'Band', 'White Power', 'Colored Power');
fprintf('  %s\n', repmat('-', 1, 52));
for b = 1:length(band_labels)
    fprintf('  %-12s | %-18.5f | %-18.5f\n', ...
            band_labels{b}, power_white(b), power_colored(b));
end
fprintf('%s\n\n', repmat('=', 1, 60));