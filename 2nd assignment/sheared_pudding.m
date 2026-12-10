function q3_q4_sheared_pudding()

    I = im2double(imread('pudding.png'));
    [H, W, ~] = size(I);

    R = imref2d(size(I));

    nFrames = 60;
    k_max   = 0.2;     % μέγιστη στρέβλωση (shear)

    vw = VideoWriter('sheared_pudding.avi');
    vw.FrameRate = 25;
    open(vw);

    for t = 0:nFrames-1

        % Περιοδική μεταβολή shear
        k = k_max * sin(2*pi*t/nFrames);
        A = [1    0   0;
             k    1   0;
            -k*H  0   1];

        % Δημιουργία affine μετασχηματισμού
        tform = affine2d(A);

        % Εφαρμογή στη εικόνα
        J = imwarp(I, tform, 'OutputView', R, 'Interpolation', 'linear');

        writeVideo(vw, J);
    end

    close(vw);
    implay('sheared_pudding.avi');
end

