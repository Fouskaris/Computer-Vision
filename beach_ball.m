function q7_transf_beach()

    back  = im2double(imread("beach.jpg"));
    ball  = im2double(imread("ball.jpg"));
    mask0 = im2double(imread("ball_mask.jpg"));

    if size(mask0,3)==3
        mask0 = mask0(:,:,1);
    end
    mask0 = mask0 > 0.5;

    % Αντιστροφή μάσκας 
    mask0 = ~mask0;

    [Hb, Wb, ~] = size(back);

    vw = VideoWriter("transf_beach.avi");
    vw.FrameRate = 25;
    open(vw);

    nFrames = 120;

    % Αρχική και τελική θέση της μπάλας
    x_start = Wb * 0.10;
    y_start = Hb * 0.80;

    x_end   = Wb * 0.75;
    y_end   = Hb * 0.78;

    for t = 1:nFrames
        tau = (t-1)/(nFrames-1);

        %πορεία μπάλας
        x_center = (1-tau)*x_start + tau*x_end;
        y_center = (1-tau)*y_start + tau*y_end ...
                    - (Hb * 0.04) * sin(pi * tau); % μικρή αναπήδηση

        angle = 360 * 3 * tau; % 3 περιστροφές

        scale = 0.33 + 0.02*sin(2*pi*tau); % μικρή φυσική διακύμανση

        frame = place_ball(back, ball, mask0, x_center, y_center, scale, angle);

        writeVideo(vw, frame);
    end

    close(vw);
    disp("transf_beach.avi created successfully!");
end

function frame = place_ball(back, ball, mask0, x_center, y_center, scale, angle)

    [Hb, Wb, ~] = size(back);

    ball_s = imresize(ball, scale, 'bilinear');
    mask_s = imresize(mask0, scale, 'nearest');

    for c = 1:3
        temp = ball_s(:,:,c);
        temp(~mask_s) = 0;
        ball_s(:,:,c) = temp;
    end

    [Hs, Ws, ~] = size(ball_s);
    cx_s = Ws/2;
    cy_s = Hs/2;

    %Rotation 
    ball_r = imrotate(ball_s, angle, 'bilinear', 'crop');
    mask_r = imrotate(mask_s, angle, 'nearest', 'crop') > 0.5;

    x_top = round(x_center - cx_s + 1);
    y_top = round(y_center - cy_s + 1);

    rowB = max(1, y_top) : min(Hb, y_top + Hs - 1);
    colB = max(1, x_top) : min(Wb, x_top + Ws - 1);

    if isempty(rowB) || isempty(colB)
        frame = back;
        return;
    end

    rowR = rowB - y_top + 1;
    colR = colB - x_top + 1;

    mask_sub = mask_r(rowR, colR);
    frame = back;

    for c = 1:3
        back_sub = frame(rowB, colB, c);
        ball_sub = ball_r(rowR, colR, c);

        back_sub(mask_sub) = ball_sub(mask_sub);
        frame(rowB, colB, c) = back_sub;
    end

    % Cleanup
    frame(isnan(frame)) = 0;
    frame = max(min(frame,1),0);
end
