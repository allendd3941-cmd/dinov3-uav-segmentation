"""Competition metric (local re-implementation) and related diagnostics.

Kaggle "Evaluation" page: "The final score is the mean IoU across all classes and
images".  Kaggle "Rules" 4c: "For classes with no pixels in both ground truth and
prediction, IoU is counted as 1.0".

=> for every image and every class c: IoU_c = |P_c & G_c| / |P_c | G_c|, defined as
1.0 when the union is empty; the score is the mean over the (image, class) grid.
The host's metric code is not public, so `dataset_miou` (the usual accumulated
confusion-matrix mIoU) is kept as an alternative hypothesis for calibration.
"""
import numpy as np

NUM_CLASSES = 16


def confusion(pred, gt, num_classes=NUM_CLASSES):
    """Confusion matrix of one image: rows = ground truth, cols = prediction."""
    idx = gt.astype(np.int64).ravel() * num_classes + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def iou_from_confusion(cm, empty_value=1.0):
    """Per-class IoU from a confusion matrix; classes with empty union get `empty_value`."""
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - inter
    out = np.full(cm.shape[0], empty_value, dtype=np.float64)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def per_image_iou(pred, gt, num_classes=NUM_CLASSES):
    """IoU of every class in one image (1.0 where the class is absent in both)."""
    return iou_from_confusion(confusion(pred, gt, num_classes))


def competition_miou(cms):
    """Competition metric from a stack of per-image confusion matrices [N, C, C]."""
    return float(np.mean([iou_from_confusion(cm) for cm in cms]))


def dataset_miou(cms):
    """Conventional mIoU: accumulate the confusion matrix over the dataset first."""
    total = np.sum(cms, axis=0)
    inter = np.diag(total).astype(np.float64)
    union = total.sum(0) + total.sum(1) - inter
    return float(np.mean(inter[union > 0] / union[union > 0]))


def breakdown(cms):
    """Split the competition metric into interpretable parts.

    For each (image, class) cell:
      present   : class has ground-truth pixels          -> IoU in [0, 1]
      absent    : class has no ground-truth pixels       -> 1 if not predicted else 0
    Returns per-class arrays so the weakest classes can be located.
    """
    cms = np.asarray(cms)
    n, c, _ = cms.shape
    gt_px = cms.sum(2)                      # [N, C] ground-truth pixels
    pr_px = cms.sum(1)                      # [N, C] predicted pixels
    ious = np.stack([iou_from_confusion(cm) for cm in cms])  # [N, C]
    present = gt_px > 0
    absent = ~present
    with np.errstate(invalid="ignore", divide="ignore"):
        res = {
            "score": float(ious.mean()),
            "per_class_score": ious.mean(0),
            "present_rate": present.mean(0),
            "iou_when_present": np.where(present.sum(0) > 0, (ious * present).sum(0) / np.maximum(present.sum(0), 1), np.nan),
            "false_alarm_rate": np.where(absent.sum(0) > 0, ((pr_px > 0) & absent).sum(0) / np.maximum(absent.sum(0), 1), np.nan),
            "miss_rate": np.where(present.sum(0) > 0, ((pr_px == 0) & present).sum(0) / np.maximum(present.sum(0), 1), np.nan),
        }
    return res


def cell_breakdown(cms):
    """Exact decomposition of the competition metric over the (image, class) cells.

    score = (1 - p) * (1 - FA) + p * X   with
      p  : share of cells whose class is present in the ground truth
      X  : mean IoU of those cells (a missed class counts as 0)
      FA : share of the remaining cells that received at least one predicted pixel
    """
    cms = np.asarray(cms)
    gt_n, pr_n = cms.sum(2), cms.sum(1)                      # [N, C] pixels per class in GT / prediction
    inter = np.diagonal(cms, axis1=1, axis2=2)
    union = gt_n + pr_n - inter
    present = gt_n > 0
    iou = inter / np.maximum(union, 1)
    return {"p_present": float(present.mean()),
            "iou_when_present": float(iou[present].mean()),
            "false_alarm_rate": float((pr_n[~present] > 0).mean()),
            "miss_rate": float((inter[present] == 0).mean())}
