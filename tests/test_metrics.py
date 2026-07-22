import torch

from src.geoint.metrics import batch_iou_accuracy, dice_loss, iou_score, pixel_accuracy


def test_iou_perfect_match_is_one():
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert iou_score(mask, mask) == 1.0


def test_iou_no_overlap_is_zero():
    pred = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    gt = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    assert iou_score(pred, gt) == 0.0


def test_iou_partial_overlap():
    # pred = {(0,0),(0,1)}, gt = {(0,1),(1,0)} -> intersection=1, union=3
    pred = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    gt = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert abs(iou_score(pred, gt) - (1 / 3)) < 1e-6


def test_iou_both_empty_is_one():
    empty = torch.zeros(3, 3)
    assert iou_score(empty, empty) == 1.0


def test_pixel_accuracy():
    pred = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    gt = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    # 3 of 4 pixels agree
    assert pixel_accuracy(pred, gt) == 0.75


def test_dice_loss_perfect_prediction_near_zero():
    targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    # Large-magnitude logits so sigmoid saturates near the target values.
    logits = (targets * 2 - 1) * 20
    loss = dice_loss(logits, targets)
    assert loss.item() < 0.01


def test_batch_iou_accuracy_shapes():
    logits = torch.zeros(4, 1, 8, 8)
    targets = torch.zeros(4, 1, 8, 8)
    targets[:, :, :4, :4] = 1.0
    logits[:, :, :4, :4] = 5.0  # confidently predicts the same region
    iou, acc = batch_iou_accuracy(logits, targets)
    assert 0.0 <= iou <= 1.0
    assert 0.0 <= acc <= 1.0
    assert iou > 0.9
