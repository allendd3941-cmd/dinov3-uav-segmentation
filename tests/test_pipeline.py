"""Tests of the training pipeline pieces (run: python -m pytest tests -q)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from data import fold_ids, fold_of  # noqa: E402
from evaluate import batch_confusion, cell_majority  # noqa: E402
from losses import lovasz_softmax, lovasz_softmax_batched  # noqa: E402
from metric import confusion  # noqa: E402
from model import UAVSegNet, pad_to_multiple, predict_logits  # noqa: E402


def test_folds_partition_blocks():
    seen = []
    for k in range(5):
        tr, va = fold_ids(k)
        assert len(va) == 800 and len(tr) == 3200 and not set(tr) & set(va)
        assert len(set(va // 20)) == 40                      # whole blocks of 20 frames
        assert [((va // 1000) == w).sum() for w in range(4)] == [200] * 4   # balanced over the weather blocks
        seen.append(va)
    assert sorted(np.concatenate(seen)) == list(range(4000))
    assert len(fold_ids(-1)[0]) == 4000 and len(fold_ids(-1)[1]) == 0
    assert (fold_of([0, 19, 20, 99, 100]) == [0, 0, 1, 4, 0]).all()


def test_batched_lovasz_matches_reference():
    torch.manual_seed(0)
    logits = torch.randn(3, 16, 12, 10)
    target = torch.randint(0, 5, (3, 12, 10))                # classes 5..15 absent -> exercises the empty-class branch
    a, b = lovasz_softmax(logits, target), lovasz_softmax_batched(logits, target)
    assert abs(a.item() - b.item()) < 1e-5


def test_gpu_confusion_matches_metric():
    rng = np.random.RandomState(0)
    pred, gt = rng.randint(0, 16, (2, 16, 24)), rng.randint(0, 16, (2, 16, 24))
    cm = batch_confusion(torch.from_numpy(pred), torch.from_numpy(gt)).numpy()
    for k in range(2):
        assert (cm[k] == confusion(pred[k], gt[k])).all()
    lab = torch.zeros(1, 16, 16, dtype=torch.long)
    lab[0, :8, :8] = 3
    lab[0, 0, 8:] = 5
    assert cell_majority(lab).tolist() == [[[3, 0], [0, 0]]]


def test_model_shapes_and_flip_tta():
    model = UAVSegNet("vit_small_patch16_dinov3.lvd1689m", pretrained=False, widths=(8, 8, 8, 8), dec=(16, 16, 8, 8), vit_dim=16).eval()
    x = torch.randn(1, 3, 72, 100)                           # not a multiple of 16 -> padding path
    xp, (h, w) = pad_to_multiple(x)
    assert xp.shape[-2:] == (80, 112) and (h, w) == (72, 100)
    with torch.no_grad():
        out, aux = model(xp)
        assert out.shape == (1, 16, 80, 112) and aux.shape == (1, 16, 10, 14)
        plain, tta = predict_logits(model, x), predict_logits(model, x, flip=True)
        assert plain.shape == tta.shape == (1, 16, 72, 100)
        # flip TTA is symmetric: predicting the mirrored image gives the mirrored result
        tta_m = predict_logits(model, torch.flip(x, dims=[-1]), flip=True)
        assert torch.allclose(torch.flip(tta_m, dims=[-1]), tta, atol=1e-4)


def test_model_with_cnn_branch():
    from model import build_model
    a = {"backbone": "vit_small_patch16_dinov3.lvd1689m", "cnn": "convnext_atto", "vit_scale": 1.5}
    model = build_model(a, pretrained=False, train=False).eval()
    with torch.no_grad():
        out, aux = model(torch.randn(1, 3, 64, 96))
    assert out.shape == (1, 16, 64, 96) and aux.shape == (1, 16, 8, 12)
    assert model.cnn is not None
