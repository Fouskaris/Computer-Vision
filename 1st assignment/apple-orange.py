import cv2
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Βοηθητικές συναρτήσεις
# ------------------------------

def build_gaussian_pyramid(img, levels):
    """Δημιουργεί Gaussian πυραμίδα με OpenCV pyrDown."""
    gp = [img.astype(np.float32)]
    for _ in range(levels):
        img = cv2.pyrDown(img)
        gp.append(img.astype(np.float32))
    return gp

def build_laplacian_pyramid(gp):
    """Δημιουργεί Laplacian πυραμίδα από Gaussian πυραμίδα."""
    lp = []
    for i in range(len(gp) - 1):
        size = (gp[i].shape[1], gp[i].shape[0])  # (width, height)
        ge = cv2.pyrUp(gp[i + 1], dstsize=size)
        lap = gp[i] - ge
        lp.append(lap) #(Gaussian)
    lp.append(gp[-1])
    return lp

def reconstruct_from_laplacian(lp):
    """Ανακατασκευάζει εικόνα από Laplacian πυραμίδα."""
    img = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img, dstsize=size)
        img = img + lp[i]
    # clamp σε [0,255]
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)

# ------------------------------
# Κύριο πρόγραμμα
# ------------------------------

def main():
    # 1. Φόρτωση εικόνων (BGR -> RGB)
    apple = cv2.imread('apple.jpg')
    orange = cv2.imread('orange.jpg')
    if apple is None or orange is None:
        raise FileNotFoundError("Βεβαιώσου ότι apple.jpg και orange.jpg είναι στον ίδιο φάκελο με το script.")

    apple = cv2.cvtColor(apple, cv2.COLOR_BGR2RGB)
    orange = cv2.cvtColor(orange, cv2.COLOR_BGR2RGB)

    # Κόψιμο ώστε να έχουν ΑΚΡΙΒΩΣ το ίδιο μέγεθος
    h = min(apple.shape[0], orange.shape[0])
    w = min(apple.shape[1], orange.shape[1])
    apple = apple[:h, :w, :]
    orange = orange[:h, :w, :]

    # 2. Δημιουργία μάσκας m1 (αριστερό μισό μήλο, δεξί μισό πορτοκάλι)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:, :w // 2] = 1.0      # αριστερό μισό = 1 (apple)
    # m2 = 1 - mask (δε χρειάζεται να την κρατήσουμε χωριστά, θα χρησιμοποιηθεί έμμεσα)

    # 3. Gaussian πυραμίδα της μάσκας (μονό κανάλι)
    levels = 6
    gp_mask = build_gaussian_pyramid(mask, levels)

    # 4. Laplacian πυραμίδες για apple & orange
    gp_apple = build_gaussian_pyramid(apple, levels)
    gp_orange = build_gaussian_pyramid(orange, levels)

    lp_apple = build_laplacian_pyramid(gp_apple)
    lp_orange = build_laplacian_pyramid(gp_orange)

    # 5. Blending σε κάθε επίπεδο
    blended_pyr = []
    for la, lo, gm in zip(lp_apple, lp_orange, gp_mask):
        # gm: (h,w) -> (h,w,1) για να broadcast σε 3 κανάλια
        gm_expanded = gm[..., np.newaxis]
        blended = gm_expanded * la + (1.0 - gm_expanded) * lo
        blended_pyr.append(blended)

    # 6. Ανακατασκευή της τελικής blended εικόνας
    blended = reconstruct_from_laplacian(blended_pyr)

    # 7. Απλό "χωρίς ανάμιξη" για σύγκριση (απλό cut)
    simple_cut = np.zeros_like(apple)
    simple_cut[:, :w // 2, :] = apple[:, :w // 2, :]
    simple_cut[:, w // 2:, :] = orange[:, w // 2:, :]

    # 8. Εμφάνιση αποτελεσμάτων
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title('Apple')
    plt.imshow(apple)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('Orange')
    plt.imshow(orange)
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title('Blended (Laplacian Pyramid)')
    plt.imshow(blended)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # Προαιρετικά: δείξε και το απλό cut για να δεις τη διαφορά
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Απλό cut (χωρίς ανάμιξη)')
    plt.imshow(simple_cut)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title('Pyramid Blending')
    plt.imshow(blended)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()