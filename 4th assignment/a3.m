% --- ΠΕΙΡΑΜΑ 1: Υψηλή Ανάλυση (vid1) ---
load('vid1.mat'); 
% Χρησιμοποιούμε το 1ο frame ως template και το 20ο ως image για "μεγάλη" παραμόρφωση
template_h = double(vid1(:,:,1)); 
image_h = double(vid1(:,:,20)); 

% Ρυθμίσεις αλγορίθμου
levels = 1; % Ξεκινάμε με 1 επίπεδο για να δούμε τη δυσκολία σύγκλισης
noi = 50;
transform = 'affine';
delta_p_init = zeros(2,3);

disp('Running Experiment: High Resolution - Large Displacement...');
[res_h, res_lk_h, MSE_h, rho_h, MSELK_h] = ecc_lk_alignment(image_h, template_h, levels, noi, transform, delta_p_init);

% --- ΠΕΙΡΑΜΑ 2: Χαμηλή Ανάλυση ---
% Σημείωση: Αν δεν έχεις το video1_low.mat, μπορείς να προσομοιώσεις χαμηλή ανάλυση
% κάνοντας downsample το vid1 (π.χ. 64x64 όπως λέει η εκφώνηση)
image_l = imresize(image_h, [64 64]);
template_l = imresize(template_h, [64 64]);

disp('Running Experiment: Low Resolution...');
[res_l, res_lk_l, MSE_l, rho_l, MSELK_l] = ecc_lk_alignment(image_l, template_l, levels, noi, transform, delta_p_init);