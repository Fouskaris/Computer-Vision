import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# 1. Φόρτωση & προεπεξεργασία εικόνων (grayscale)
# -------------------------------------------------
def load_images():
    # Διαβάζουμε ως gray για απλότητα
    woman = cv2.imread("woman.png", cv2.IMREAD_GRAYSCALE)
    hand = cv2.imread("hand.png", cv2.IMREAD_GRAYSCALE)

    if woman is None or hand is None:
        raise FileNotFoundError("Βεβαιώσου ότι τα woman.png και hand.png είναι στον ίδιο φάκελο με το script.")

    # Κάνουμε τις εικόνες ίδιων διαστάσεων (αν δεν είναι)
    h = min(woman.shape[0], hand.shape[0])
    w = min(woman.shape[1], hand.shape[1])
    woman = cv2.resize(woman, (w, h))
    hand = cv2.resize(hand, (w, h))

    # float32 για τις πράξεις
    woman = woman.astype(np.float32) / 255.0
    hand = hand.astype(np.float32) / 255.0

    return woman, hand


# -------------------------------------------------
# 2. Gaussian & Laplacian pyramids (για 2D εικόνες)
# -------------------------------------------------
def gaussian_pyramid(img, levels):
    gp = [img]
    for _ in range(1, levels):
        blurred = cv2.GaussianBlur(gp[-1], (5, 5), 0)
        down = cv2.pyrDown(blurred)
        gp.append(down)
    return gp


def laplacian_pyramid(gp):
    lp = []
    for i in range(len(gp) - 1):
        size = (gp[i].shape[1], gp[i].shape[0])  # (w, h)
        expanded = cv2.pyrUp(gp[i + 1], dstsize=size)
        expanded = expanded[:gp[i].shape[0], :gp[i].shape[1]]
        lap = gp[i] - expanded
        lp.append(lap)
    lp.append(gp[-1])  # το πιο "χονδρικό" επίπεδο
    return lp


def reconstruct_from_laplacian(lp):
    img = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img, dstsize=size)
        img = img[:lp[i].shape[0], :lp[i].shape[1]]
        img = img + lp[i]
    img = np.clip(img, 0.0, 1.0)
    return img


# -------------------------------------------------
# 3. Δημιουργία μάσκας m1 (κυκλική περιοχή)
# -------------------------------------------------
def create_circular_mask(shape, center_ratio=(0.45, 0.5), radius_ratio=0.35):
    """Δημιουργεί κυκλική μάσκα (1 μέσα στον κύκλο, 0 έξω)."""
    h, w = shape
    Y, X = np.ogrid[:h, :w]

    cx = int(center_ratio[0] * w)
    cy = int(center_ratio[1] * h)
    r = radius_ratio * min(h, w)

    dist_sq = (X - cx) ** 2 + (Y - cy) ** 2
    mask = np.zeros((h, w), dtype=np.float32)
    mask[dist_sq <= r ** 2] = 1.0

    # Ελαφρύ blur για ομαλότερο transition
    mask = cv2.GaussianBlur(mask, (31, 31), 0)

    # Κανονικοποίηση σε [0,1] (μπορεί να “φουσκώσει” λίγο από το blur)
    mask = np.clip(mask, 0.0, 1.0)
    return mask


# -------------------------------------------------
# 4. Pyramid blending woman + hand
# -------------------------------------------------
def pyramid_blend(woman, hand, levels=6):
    # Gaussian pyramids των εικόνων
    gp_woman = gaussian_pyramid(woman, levels)
    gp_hand = gaussian_pyramid(hand, levels)

    # Laplacian pyramids
    lp_woman = laplacian_pyramid(gp_woman)
    lp_hand = laplacian_pyramid(gp_hand)

    # Μάσκα στο αρχικό επίπεδο
    mask = create_circular_mask(woman.shape)
    # Gaussian πυραμίδα μάσκας
    gp_mask = gaussian_pyramid(mask, levels)

    blended_pyr = []
    for lw, lh, gm in zip(lp_woman, lp_hand, gp_mask):
        # προσαρμογή gm στο μέγεθος του εκάστοτε επιπέδου αν χρειάζεται
        if gm.shape != lw.shape:
            gm = cv2.resize(gm, (lw.shape[1], lw.shape[0]))
        blended = gm * lw + (1.0 - gm) * lh
        blended_pyr.append(blended)

    blended = reconstruct_from_laplacian(blended_pyr)
    return blended, mask, gp_mask, lp_woman, lp_hand, blended_pyr


# -------------------------------------------------
# 5. Demo & plots
# -------------------------------------------------
def main():
    woman, hand = load_images()
    blended, mask, gp_mask, lp_woman, lp_hand, blended_pyr = pyramid_blend(woman, hand, levels=6)

    # Αρχικές εικόνες + μάσκα + τελικό αποτέλεσμα
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 2, 1); plt.imshow(woman, cmap="gray"); plt.title("woman.png"); plt.axis("off")
    plt.subplot(2, 2, 2); plt.imshow(hand, cmap="gray"); plt.title("hand.png"); plt.axis("off")
    plt.subplot(2, 2, 3); plt.imshow(mask, cmap="gray"); plt.title("Αρχική μάσκα m1 (θολωμένη)"); plt.axis("off")
    plt.subplot(2, 2, 4); plt.imshow(blended, cmap="gray"); plt.title("Blended αποτέλεσμα (Laplacian)"); plt.axis("off")
    plt.tight_layout()
    plt.show()

    # Ενδεικτική απεικόνιση Gaussian πυραμίδας μάσκας
    plt.figure(figsize=(12, 6))
    for i, gm in enumerate(gp_mask):
        plt.subplot(2, len(gp_mask)//2 + 1, i + 1)
        plt.imshow(gm, cmap="gray")
        plt.title(f"Mask G level {i}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

    # Ενδεικτική απεικόνιση Laplacian πυραμίδων (normalized για εμφάνιση)
    def show_laplacian_pyr(lp, title_prefix):
        plt.figure(figsize=(12, 6))
        for i, L in enumerate(lp):
            L_norm = L - L.min()
            if L_norm.max() > 0:
                L_norm = L_norm / L_norm.max()
            plt.subplot(2, len(lp)//2 + 1, i + 1)
            plt.imshow(L_norm, cmap="gray")
            plt.title(f"{title_prefix} L level {i}")
            plt.axis("off")
        plt.tight_layout()
        plt.show()

    show_laplacian_pyr(lp_woman, "Woman")
    show_laplacian_pyr(lp_hand, "Hand")
    show_laplacian_pyr(blended_pyr, "Blended")

if __name__ == "__main__":
    main()
