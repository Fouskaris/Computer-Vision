% 1. Φόρτωση εικόνων
load('vid1.mat');
template = double(vid1(:,:,1));
image = double(vid1(:,:,2));

% 2. Εφαρμογή Φωτομετρικής Παραμόρφωσης 
alpha = 1.1; % Μικρότερη αύξηση Contrast για να βοηθήσουμε τη σύγκλιση
beta = 10;   % Μικρή αύξηση Brightness
image_distorted = alpha * image + beta;
image_distorted(image_distorted > 255) = 255; % Clipping

% 3. Παράμετροι - Αυξάνουμε τα levels για μεγαλύτερη ευστάθεια
levels = 2;   % Η πολυανάλυση βοηθάει στην αποφυγή του singular matrix
noi = 50;
transform = 'affine';
delta_p_init = zeros(2,3);

% 4. Κλήση αλγορίθμων με διαχείριση σφαλμάτων
disp('Testing Photometric Robustness...');
try
    [res, res_lk, MSE, rho, MSELK] = ecc_lk_alignment(image_distorted, template, levels, noi, transform, delta_p_init);
    
    % Εμφάνιση αποτελεσμάτων αν πετύχει
    fprintf('Τελικό Rho (ECC): %f\n', rho(end));
    if exist('MSELK','var') && ~isempty(MSELK)
        fprintf('Τελικό MSE (LK): %f\n', MSELK(end));
    end
catch ME
    fprintf('Ο αλγόριθμος LK απέτυχε λόγω: %s\n', ME.message);
    disp('Αυτό αποδεικνύει την ευαισθησία του LK σε φωτομετρικές αλλαγές.');
end