function q7_beach_ball()

    back  = im2double(imread("beach.jpg"));
    ball  = im2double(imread("ball.jpg"));
    mask0 = im2double(imread("ball_mask.jpg"));

    if size(mask0,3)==3
        mask0 = mask0(:,:,1);
    end
    mask0 = mask0 > 0.5;

    mask0 = ~mask0;

    [Hb, Wb, ~] = size(back);

    vw = VideoWriter("transf_beach_sea.avi");
    vw.FrameRate = 25;
    open(vw);

    nFrames = 120;

    % Start (στην άμμο, μπροστά)
    x_start = Wb * 0.40;
    y_start = Hb * 0.78;

    % End (προς ορίζοντα, στη θάλασσα)
    x_end = Wb * 0.52;
    y_end = Hb * 0.45;

    for t = 1:nFrames
        tau = (t-1)/(nFrames-1);

        % Θέση προς τον ορίζοντα
        x_center = (1-tau)*x_start + tau*x_end;
        y_center = (1-tau)*y_start + tau*y_end;

        % Περιστροφή 
        angle = 360 * (2 + 4*tau);

        % Κλιμάκωση (συρρίκνωση)
        scale = (1-tau)*0.35 + tau*0.03;

        frame = place_ball(back, ball, mask0, x_center, y_center, scale, angle);

        writeVideo(vw, frame);
    end

    close(vw);
    disp("✔ Έτοιμο το transf_beach_sea.avi");
end

function frame = place_ball(back, ball, mask0, x_center, y_center, scale, angle)

    [Hb, Wb, ~] = size(back);

    ball_s = imresize(ball, scale, 'bilinear');
    mask_s = imresize(mask0, scale, 'nearest');

    for c = 1:3
        temp = ball_s(:,:,c);
        temp(~mask_s) = 0;       % όπου δεν είναι μπάλα → 0
        ball_s(:,:,c) = temp;
    end

    [Hs, Ws, ~] = size(ball_s);
    cx_s = Ws/2;
    cy_s = Hs/2;

    % Περιστροφή 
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
        back_sub  = frame(rowB, colB, c);
        ball_sub  = ball_r(rowR, colR, c);

        back_sub(mask_sub) = ball_sub(mask_sub);
        frame(rowB, colB, c) = back_sub;
    end

    frame(isnan(frame)) = 0;
    frame = max(min(frame,1),0);
end
