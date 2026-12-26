"""Segmentation losses.

lovasz_softmax implements the Lovasz-Softmax loss of
  M. Berman, A. Rannen Triki, M. B. Blaschko, "The Lovasz-Softmax loss: a tractable surrogate
  for the optimization of the intersection-over-union measure in neural networks", CVPR 2018.
It is computed per image and over all 16 classes, which matches the competition metric
(mean over images and classes; a class that is absent from an image is penalised for every
pixel predicted as that class).
"""
import torch
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    """Gradient of the Lovasz extension of the Jaccard loss w.r.t. sorted errors (Alg. 1 of the paper)."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(logits, target, classes="all"):
    """logits [B, C, H, W], target [B, H, W] (long).  Mean over images of the mean over classes."""
    probs = F.softmax(logits, dim=1)
    total = 0.0
    for p, t in zip(probs, target):                      # per image
        p = p.flatten(1)                                 # [C, HW]
        t = t.flatten()
        losses = []
        for c in range(p.shape[0]):
            fg = (t == c).float()
            if classes == "present" and fg.sum() == 0:
                continue
            err = (fg - p[c]).abs()
            err_sorted, perm = torch.sort(err, descending=True)
            losses.append(torch.dot(err_sorted, lovasz_grad(fg[perm])))
        total = total + torch.stack(losses).mean()
    return total / len(probs)


def lovasz_softmax_batched(logits, target, ignore=255):
    """Same loss as lovasz_softmax(classes="all"), vectorised over images and classes (one GPU sort).
    Pixels labelled `ignore` (unlabelled pixels of pseudo-labelled images) get zero error and drop out."""
    c = logits.shape[1]
    valid = (target != ignore).flatten(1)[:, None].float()                  # [B, 1, N]
    probs = F.softmax(logits.float(), dim=1).flatten(2) * valid             # [B, C, N]
    fg = F.one_hot(target.flatten(1).clamp(max=c - 1), c).permute(0, 2, 1).float() * valid
    err_sorted, perm = torch.sort((fg - probs).abs(), dim=-1, descending=True)
    fg_sorted = torch.gather(fg, -1, perm)
    gts = fg_sorted.sum(-1, keepdim=True)
    jaccard = 1.0 - (gts - fg_sorted.cumsum(-1)) / (gts + (1.0 - fg_sorted).cumsum(-1))
    grad = torch.cat([jaccard[..., :1], jaccard[..., 1:] - jaccard[..., :-1]], dim=-1)
    return (err_sorted * grad).sum(-1).mean()


def segmentation_loss(logits, target, lovasz_weight=1.0):
    loss = F.cross_entropy(logits, target, ignore_index=255)
    if lovasz_weight > 0:
        loss = loss + lovasz_weight * lovasz_softmax_batched(logits, target)
    return loss
