
This project evaluates and compares two deep learning architectures for object detection—Faster R-CNN with a ResNet-50 FPN backbone (fasterrcnn_resnet50_fpn) and Single Shot MultiBox Detector (SSD) with a VGG-16 backbone (ssd300_vgg16)—implemented in PyTorch (torchvision.models.detection) using pretrained COCO weights.

The evaluation is conducted on the MS COCO 2017 validation dataset (val2017, comprising 5,000 images across 91 object classes), where input images are preprocessed into tensors and resized to 320x213 pixels, while ground-truth bounding boxes are converted from [x, y, width, height] to [x_min, y_min, x_max, y_max] format.

During inference on a CUDA-enabled GPU with a batch size of 1, each model generates predicted bounding boxes, class labels, and confidence scores, which are sorted in descending order of confidence and matched against ground-truth annotations using an Intersection over Union (IoU) threshold of 0.5 (box_iou) to classify True Positives (TP) and False Positives (FP).

Based on these matches, a custom evaluation pipeline computes overall Precision, Recall, F1 Score, and Average Precision (AP) via 11-point/interpolated Precision-Recall curves, while also measuring per-image inference latency (0.0389s per image for SSD).

Notably, because the input images are resized to 320x213 without proportionally scaling the original COCO ground-truth bounding box coordinates, there is a spatial coordinate mismatch between the predicted boxes (in resized image space) and the target boxes (in original image space), which explains the near-zero IoU overlap and resulting evaluation scores (Precision: 0.0007, Recall: 0.0198, F1: 0.0014, AP: 0.0001), highlighting the critical importance of synchronized bounding-box and image transformations in object detection pipelines.
