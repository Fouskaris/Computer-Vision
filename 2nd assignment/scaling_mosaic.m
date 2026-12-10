function q2_scaling_mosaic()

    I = imread('beach.jpg');     
    I = im2double(I);

    [H,W,~] = size(I);

    canvas = zeros(2*H, 2*W, 3);

    % πλήρες μέγεθος πάνω αριστερά
    canvas(1:H, 1:W, :) = I;

    % 0.5 scale πάνω δεξιά
    I_half = imresize(I, 0.5);
    [h2,w2,~] = size(I_half);
    canvas(1:h2, W+1:W+w2, :) = I_half;

    % 0.25 scale κάτω αριστερά
    I_quarter = imresize(I, 0.25);
    [h3,w3,~] = size(I_quarter);
    canvas(H+1:H+h3, 1:w3, :) = I_quarter;

    % 0.75 scale κάτω δεξιά
    I_075 = imresize(I, 0.75);
    [h4,w4,~] = size(I_075);
    canvas(H+1:H+h4, W+1:W+w4, :) = I_075;

    figure; imshow(canvas);
    title('Σύνθεση με πολλαπλές κλιμακώσεις');
end
