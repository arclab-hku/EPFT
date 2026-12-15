import torch

from torch.nn import ReLU
def box_area(boxes):
     area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
     return area


def box_iou(boxes1, boxes2):
    """
    The boxes should be in (x1, y1, x2, y2) format.

    Args:
        boxes1: (N, 4)
        boxes2: (N, 4)
    """
    area1 = box_area(boxes1)  # (N,)
    area2 = box_area(boxes2)  # (N,)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])  # (N,2)
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])  # (N,2)
    wh = (rb - lt).clamp(min=0)  # (N,2)
    inter = wh[:, 0] * wh[:, 1]  # (N,)

    union = area1 + area2 - inter
    iou = inter / (union + 1e-6)

    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    The boxes should be in (x1, y1, x2, y2) format.

    Args:
        boxes1: (N, 4)
        boxes2: (N, 4)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    # assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    # assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    
    valid_mask1 = (boxes1[:, 2:] >= boxes1[:, :2]).all(dim=-1)
    valid_mask2 = (boxes2[:, 2:] >= boxes2[:, :2]).all(dim=-1)
    valid_mask = valid_mask1 & valid_mask2
    
    boxes1 = valid_mask.to(boxes1.dtype).view(-1, 1) * boxes1
    boxes2 = valid_mask.to(boxes2.dtype).view(-1, 1) * boxes2
    
    iou, union = box_iou(boxes1, boxes2)  # (N,)
    
    lt = torch.min(boxes1[:, :2], boxes2[:, :2])  # (N,2)
    rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])  # (N,2)
    wh = (rb - lt).clamp(min=0)  # (N,2)
    area = wh[:, 0] * wh[:, 1]  # (N,)
    giou = iou - (area - union) / (area + 1e-6)  # (N,)
    
    return giou, iou


def giou_loss(boxes1, boxes2, reduction='mean', iou_reduction='mean'):
    """
    The boxes should be in (x1, y1, x2, y2) format.
    
    Args:
        boxes1: (N,4)
        boxes2: (N,4)
    """
    giou, iou = generalized_box_iou(boxes1, boxes2)
    loss = 1 - giou
    
    if reduction == 'mean':
        loss = loss.mean()
    elif reduction == 'sum':
        loss = loss.sum()
    
    if iou_reduction == 'mean':
        iou = iou.mean()
    
    return loss, iou


def clip_box(box: list, H, W, margin=2):
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    
    x1 = min(max(0, x1), W - margin)
    x2 = min(max(margin, x2), W)
    
    y1 = min(max(0, y1), H - margin)
    y2 = min(max(margin, y2), H)
    
    w = max(margin, x2 - x1)
    h = max(margin, y2 - y1)
    return torch.tensor([x1, y1, w, h])
