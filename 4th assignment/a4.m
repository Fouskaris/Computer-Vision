load('vid1.mat');
template = double(vid1(:,:,1));
image = double(vid1(:,:,2));

sigmas_sq = [4, 8, 12]; % Διασπορές θορύβου
num_trials = 100;       % Αριθμός επαναλήψεων βάσει εκφώνησης
results_avg_psnr = zeros(1, length(sigmas_sq));

for s = 1:length(sigmas_sq)
    total_psnr = 0;
    sigma = sqrt(sigmas_sq(s));
    
    for trial = 1:num_trials
        % Προσθήκη θορύβου
        noisy_image = image + sigma * randn(size(image));
        
        % Κλήση αλγορίθμου (ECC μόνο για ταχύτητα στο παράδειγμα)
        [res, res_lk, MSE, rho] = ecc_lk_alignment(noisy_image, template, 1, 15, 'affine', zeros(2,3));
        
        % Υπολογισμός PSNR
        total_psnr = total_psnr + 10 * log10(255^2 / MSE(end));
    end
    results_avg_psnr(s) = total_psnr / num_trials;
    fprintf('Sigma^2 = %d, Average PSNR = %.2f\n', sigmas_sq(s), results_avg_psnr(s));
end

% Γράφημα αποτελεσμάτων
figure;
bar(sigmas_sq, results_avg_psnr);
title('Average PSNR under Gaussian Noise (100 trials)');
xlabel('\sigma^2'); ylabel('Average PSNR (dB)');