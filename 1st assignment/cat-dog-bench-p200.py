import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# 1. Load & resize images to common size (bench size)
# -------------------------------------------------
def load_images():
    bench = cv2.imread("bench.jpg")
    cat = cv2.imread("cat.jpg")
    dog1 = cv2.imread("dog1.jpg")
    dog2 = cv2.imread("dog2.jpg")
    p200 = cv2.imread("P200.jpg")
    trees = cv2.imread("trees.jpg")  # δική σου εικόνα

    imgs = [bench, cat, dog1, dog2, p200, trees]

    if any(img is None for img in imgs):
        raise FileNotFoundError("Κάποια εικόνα λείπει από τον φάκελο!")

    H, W = bench.shape[:2]
    imgs = [cv2.resize(img, (W, H)) for img in imgs]
    imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0 for img in imgs]

    return imgs  # [bench, cat, dog1, dog2, p200, trees]

# -------------------------------------------------
# 2. Gaussian & Laplacian pyramids
# -------------------------------------------------
def gaussian_pyramid(img, levels):
    gp = [img]
    for _ in range(1, levels):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp

def laplacian_pyramid(gp):
    lp = []
    for i in range(len(gp)-1):
        size = (gp[i].shape[1], gp[i].shape[0])
        expanded = cv2.pyrUp(gp[i+1], dstsize=size)
        expanded = expanded[:gp[i].shape[0], :gp[i].shape[1], :]
        lp.append(gp[i] - expanded)
    lp.append(gp[-1])
    return lp

def reconstruct(lp):
    img = lp[-1]
    for i in range(len(lp)-2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img, dstsize=size)
        img = img[:lp[i].shape[0], :lp[i].shape[1], :]
        img = img + lp[i]
    return np.clip(img, 0, 1)

# -------------------------------------------------
# 3. Create 6 masks (non-overlapping regions)
# -------------------------------------------------
def create_masks(H, W):
    masks = []

    # Bench (background)
    m0 = np.ones((H, W, 3), np.float32)
    masks.append(m0)

    # Cat (top-right)
    m1 = np.zeros((H, W, 3), np.float32)
    m1[:H//3, 2*W//3:, :] = 1.0
    masks.append(m1)

    # Dog1 (center)
    m2 = np.zeros((H, W, 3), np.float32)
    m2[H//3:2*H//3, W//3:2*W//3, :] = 1.0
    masks.append(m2)

    # Dog2 (bottom-right)
    m3 = np.zeros((H, W, 3), np.float32)
    m3[2*H//3:, 2*W//3:, :] = 1.0
    masks.append(m3)

    # P200 (top-left)
    m4 = np.zeros((H, W, 3), np.float32)
    m4[:H//3, :W//3, :] = 1.0
    masks.append(m4)

    # Trees (bottom-left)
    m5 = np.zeros((H, W, 3), np.float32)
    m5[2*H//3:, :W//3, :] = 1.0
    masks.append(m5)

    # Normalize so sum(masks) = 1
    M = np.sum(masks, axis=0)
    masks = [m / M for m in masks]

    return masks

# -------------------------------------------------
# 4. Blending
# -------------------------------------------------
def pyramid_blend_multiple(images, masks, levels=6):
    gp_masks = [gaussian_pyramid(m, levels) for m in masks]
    lp_images = [laplacian_pyramid(gaussian_pyramid(img, levels)) for img in images]

    blended_pyr = []
    for level in range(levels):
        B = np.zeros_like(lp_images[0][level])
        for k in range(len(images)):
            mk = gp_masks[k][level]
            B += mk * lp_images[k][level]
        blended_pyr.append(B)

    final = reconstruct(blended_pyr)
    return final

# -------------------------------------------------
# 5. Main
# -------------------------------------------------
def main():
    imgs = load_images()
    bench, cat, dog1, dog2, p200, trees = imgs

    H, W = bench.shape[:2]
    masks = create_masks(H, W)

    blended = pyramid_blend_multiple(imgs, masks, levels=6)

    plt.figure(figsize=(10,6))
    plt.imshow(blended)
    plt.title("Final Composite (Laplacian Blending)")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
