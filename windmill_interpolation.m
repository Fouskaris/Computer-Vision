function q6_windmill_interpolation()

    back = im2double(imread('windmill_back.jpeg'));
    [Hb, Wb, ~] = size(back);

    [blade_raw, ~, alpha] = imread('windmill.png');
    blade = im2double(blade_raw);
    mask  = im2double(alpha) > 0.5;

    [H, W, ~] = size(blade);

    cx = W/2;
    cy = H/2;

    center_back_x = round(Wb*0.495) + 25;
    center_back_y = round(Hb*0.38)  + 50;

    offset_x = center_back_x - cx;
    offset_y = center_back_y - cy;

    % Interpolation methods
    methods = {'nearest', 'bilinear', 'bicubic'};
    names   = {'nearest',  'linear',   'cubic'};

    nFrames = 90;

    for m = 1:3
        
        interpMethod = methods{m};
        tag = names{m};
        
        outVideo = ['transf_windmill_' tag '.avi'];
        vw = VideoWriter(outVideo);
        vw.FrameRate = 25;
        open(vw);

        for t = 1:nFrames

            angle = (t/nFrames) * 360 * 3;

            % Rotate blade & mask
            blade_rot = imrotate(blade, angle, interpMethod, 'crop');
            mask_rot  = imrotate(mask,  angle, 'nearest',     'crop') > 0.5;

            % Start frame = background
            frame = back;

            % Compute placement regions 
            rowB = max(1, offset_y+1) : min(Hb, offset_y+H);
            colB = max(1, offset_x+1) : min(Wb, offset_x+W);

            rowR = rowB - offset_y;
            colR = colB - offset_x;

            mask_sub = mask_rot(rowR, colR);

            for c = 1:3
                back_sub  = frame(rowB, colB, c);
                blade_sub = blade_rot(rowR, colR, c);

                back_sub(mask_sub) = blade_sub(mask_sub);
                frame(rowB, colB, c) = back_sub;
            end

            frame(isnan(frame)) = 0;
            frame = max(min(frame,1),0);
            writeVideo(vw, frame);
        end

        close(vw);
        fprintf("Δημιουργήθηκε: %s\n", outVideo);
    end
end
