clear;
clc;

sift_files = {
    'SIFT_mustang.mat'
    'SIFT_live aid.mat'
    'SIFT_michael jordan.mat'
    'SIFT_roberto carlos.mat'
    'SIFT_dali.mat'
};

ratio_thresh = 0.75;

fprintf('SIFT Descriptor Matching (All Image Pairs)\n\n');

for i = 1:length(sift_files)
    for j = i+1:length(sift_files)

        fprintf('Matching %s <-> %s\n', sift_files{i}, sift_files{j});

        A = load(sift_files{i});
        B = load(sift_files{j});

        desc1 = A.feature';   % Nx128
        desc2 = B.feature';   % Mx128

        matches = 0;

        for k = 1:size(desc1,1)
            dists = sum((desc2 - desc1(k,:)).^2, 2);
            dists = sort(dists);

            if dists(1) / dists(2) < ratio_thresh
                matches = matches + 1;
            end
        end

        fprintf('Valid matches found: %d\n\n', matches);

    end
end
