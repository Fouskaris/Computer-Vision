import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cityscapes_dataset import Cityscapes
from pspnet import PSPNet

NUM_CLASSES = 35
MODEL_PATH = "train_epoch_200_CPU.pth"
DATA_ROOT = "cityscapes_dataset/"
VAL_LIST = "cityscapes_dataset/list/cityscapes/fine_val.txt"
N_WORKERS = 4
BATCH_SIZE = 1


def load_class_names(names_path="cityscapes_names.txt"):
    if not os.path.isfile(names_path):
        return [f"class_{i}" for i in range(NUM_CLASSES)]
    with open(names_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines()]
    # αν έχει παραπάνω γραμμές, κρατάμε τις πρώτες NUM_CLASSES
    return lines[:NUM_CLASSES]


def load_trained_model(model_path, device):
    print(f"Φόρτωση μοντέλου από: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, PSPNet):
        model = checkpoint.to(device)
        model.eval()
        print("Φορτώθηκε ολόκληρο το αντικείμενο PSPNet από το .pth")
        return model

    # Αλλιώς φτιάχνουμε νέο PSPNet και φορτώνουμε state_dict
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    model = PSPNet(
        layers=50,
        bins=(2, 3, 6, 8),
        dropout=0.1,
        classes=NUM_CLASSES,
        zoom_factor=8,
        use_ppm=True,
        criterion=criterion,
        pretrained=False
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("Φορτώθηκε state_dict στο PSPNet.")
    return model

def compute_iou_per_class(pred, gt, num_classes, ignore_index=255):
    mask = (gt != ignore_index)
    pred = pred[mask]
    gt = gt[mask]

    ious = np.full(num_classes, np.nan, dtype=np.float32)

    for c in range(num_classes):
        pred_c = (pred == c)
        gt_c = (gt == c)

        intersection = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()

        if union > 0:
            ious[c] = intersection / union
        else:
            ious[c] = np.nan

    return ious


def evaluate(model, dataloader, device):
    num_images = len(dataloader.dataset)
    print(f"Αριθμός εικόνων validation: {num_images}")

    # IoU ανά εικόνα και κλάση: (N_images, NUM_CLASSES)
    ious_per_image = np.full((num_images, NUM_CLASSES), np.nan, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for idx, (img, label) in enumerate(dataloader):
            img = img.to(device)          # (1, 3, H, W)
            label = label.to(device)      # (1, H, W)
            logits = model(img)
            # παίρνουμε την κλάση μέγιστης πιθανότητας
            pred = logits.argmax(dim=1)   # (1, H, W)

            pred_np = pred.squeeze(0).cpu().numpy().astype(np.int32)
            gt_np = label.squeeze(0).cpu().numpy().astype(np.int32)

            ious = compute_iou_per_class(pred_np, gt_np, NUM_CLASSES, ignore_index=255)
            ious_per_image[idx, :] = ious

            if (idx + 1) % 10 == 0:
                print(f"Επεξεργασία εικόνας {idx+1}/{num_images}")

    return ious_per_image  # N x C


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Χρήση συσκευής: {device}")

    val_dataset = Cityscapes(
        split="val",
        data_root=DATA_ROOT,
        data_list=VAL_LIST
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=N_WORKERS
    )

    model = load_trained_model(MODEL_PATH, device)

    ious_per_image = evaluate(model, val_loader, device)
    class_names = load_class_names("cityscapes_names.txt")

    mean_iou_per_class = np.nanmean(ious_per_image, axis=0)   # (C,)
    var_iou_per_class = np.nanvar(ious_per_image, axis=0)     # (C,)

    print("\n===== ΣΤΑΤΙΣΤΙΚΑ ΑΝΑ ΚΛΑΣΗ (IoU) =====")
    for c in range(NUM_CLASSES):
        name = class_names[c] if c < len(class_names) else f"class_{c}"
        miou_c = mean_iou_per_class[c]
        var_c = var_iou_per_class[c]
        print(f"[{c:2d}] {name:15s}  mean IoU = {miou_c:6.3f}   var = {var_c:6.3f}")

    miou_per_image = np.nanmean(ious_per_image, axis=1)   # (N_images,)

    dataset_miou_mean = np.nanmean(miou_per_image)
    dataset_miou_var = np.nanvar(miou_per_image)

    print("\n===== ΣΥΝΟΛΙΚΑ ΣΤΑΤΙΣΤΙΚΑ ΑΝΑ ΕΙΚΟΝΑ =====")
    print(f"Μέση τιμή mIoU πάνω στις εικόνες: {dataset_miou_mean:.3f}")
    print(f"Διασπορά mIoU πάνω στις εικόνες:  {dataset_miou_var:.3f}")

    # Προαιρετικά: μπορείς να εκτυπώσεις και λίγα δείγματα
    print("\nΕνδεικτικά mIoU για τις πρώτες 10 εικόνες:")
    for i in range(min(10, len(miou_per_image))):
        print(f"Εικόνα {i:3d}: mIoU = {miou_per_image[i]:.3f}")


if __name__ == "__main__":
    main()
