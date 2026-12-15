
import torch
from typing import Dict, Callable
from torch.nn.functional import sigmoid

from .epft import EPFT
from .base_functions import GIoULoss
from lib.core.actor import BaseActor
from data_utils.datapoints import BoundingBox


class EPFTActor(BaseActor):
    """Actor for training EPFT."""
    def __init__(self, 
                 net, 
                 objective: Dict[str, Callable], 
                 loss_weight: Dict[str, float], 
                 cfg):
        super().__init__(net, objective)
        self.net: EPFT
        self.loss_weight = loss_weight
        self.train_cls = cfg.params.TRAIN.get('TRAIN_CLS', False)
        if self.train_cls:
            self.train_cls_mode = cfg.params.TRAIN.TRAIN_CLS_MODE
            if self.train_cls_mode == 'iou':
                self.giou = GIoULoss(iou_reduction='none')
        self.np = self.net.np
        self.np_mode = cfg.params.TRAIN.NP_MODE
        self.cfg = cfg
        
    def train(self, mode: bool = True):
        if mode:
            if self.train_cls:
                # Freeze the norm and dropout layers
                for n, m in self.net.named_modules():
                    if 'cls' in n:
                        m.train(mode)
                    else:
                        m.eval()
            else:
                self.net.train(mode)
        else:
            self.net.train(mode)

    def __call__(self, input_data: dict, epoch: int, **kwargs):
        """
        Args:
            input_data (dict): The input data, should contain the fields: 
                - search_event: shape (N, 6) where the each row means (b_id, n_id, x, y, t, p)
                - label: shape (B,)
                - template_bbox
                - template_event
            epoch (int): The current epoch (starting from 1).
        Returns:
            loss (Tensor): The training loss.
            status (dict): Detailed losses.
        """
        if self.np == 0:
            np = 0
            np_bbox = BoundingBox.wrap_like(input_data['template_bbox'], input_data['template_bbox'].data.unsqueeze(-2))
        else:
            np_bbox = torch.cat([input_data['template_last_bbox'].data, input_data['template_bbox'].data.unsqueeze(-2)], dim=-2)  # (B, nx, np, 4)
            np_bbox = BoundingBox.wrap_like(input_data['template_bbox'], np_bbox)  # (B, nx, np, 4)
            if self.np_mode == 'default':
                np = self.np
            elif self.np_mode == 'random':
                np = torch.randint(0, self.np, (1,)).item()
            else:
                raise ValueError(f"Invalid np_mode: {self.np_mode}")
        
        # statistics for logging
        stats ={}
        
        pred_bbox, pred_cls_logit = self.net(event=input_data['search_event'], 
                                             template_event=input_data['template_event'],
                                             np_bbox=np_bbox,
                                             np=np)  # (B, nx, 4), (B, nx)
        
        if self.train_cls:
            pred_cls_logit = pred_cls_logit.view(-1)  # (B*nx,)
            
            gt_cls_label = input_data['label'].to(dtype=torch.float32)  # (B,)
            gt_cls_label = gt_cls_label.repeat_interleave(input_data['search_bbox'].shape[1])  # (B*nx,)
            # compute each event segment's num events
            event_list = input_data['search_event'].unstack_seg()
            num_events = torch.tensor([e.shape[0] for e in event_list])  # (B*nx,)
            if torch.any(num_events == 0):
                gt_cls_label[num_events == 0] = 0  # set the label to 0 if the segment has no events
            
            if self.train_cls_mode == 'cls':
                cls_loss = self.objective['cls'](pred_cls_logit, gt_cls_label)
                pred_cls = sigmoid(pred_cls_logit)
                pred_cls = (pred_cls > 0.5).float()
                
            elif self.train_cls_mode == 'iou':
                pred_bbox = pred_bbox.view(-1, 4)  # (B*nx, 4)
                
                gt_bbox = input_data['search_bbox']  # (B, nx, 4)
                gt_bbox = gt_bbox.convert_to('XYXY_NORM').data.clamp(min=0, max=1)  # (B, nx, 1, 4)
                gt_bbox = gt_bbox.data.view(-1, 4)  # (B*nx, 4)
                
                _, gt_iou = self.giou(pred_bbox, gt_bbox)
                gt_iou = gt_iou.clone().detach()
                gt_iou[gt_cls_label == 0] = 0
                
                pred_iou = sigmoid(pred_cls_logit)
                cls_loss = self.objective['cls'](pred_iou, gt_iou)
                pred_cls = (pred_iou > 0.5).float()
            
            loss = self.loss_weight['cls'] * cls_loss
            acc, prec, rec = compute_metrics(pred_cls, gt_cls_label)
            
            stats['scalar'] = {"Loss": loss.item()} 
            if self.cfg.params.DATA.SAMPLER_NEG_RATIO > 0:
                stats['scalar'].update({"Cls_Acc": acc, 
                                        "Cls_Prec": prec, 
                                        "Cls_Recall": rec})
        
        else:
            # Process boxes
            pred_bbox = pred_bbox.view(-1, 4)  # (B*nx, 4)
            
            gt_bbox = input_data['search_bbox']  # (B, nx, 4)
            gt_bbox = gt_bbox.convert_to('XYXY_NORM').data.clamp(min=0, max=1)  # (B, nx, 1, 4)
            gt_bbox = gt_bbox.data.view(-1, 4)  # (B*nx, 4)
            
            # CE Loss
            l1_loss = self.objective['l1'](pred_bbox, gt_bbox)
            # IoU Loss
            giou_loss, iou = self.objective['giou'](pred_bbox, gt_bbox)
            # Compute Loss
            loss = self.loss_weight['l1'] * l1_loss + self.loss_weight['giou'] * giou_loss

            stats['scalar'] = {"Loss": loss.item(), 
                               "L1_Loss": l1_loss.item(), 
                               "GIoU_Loss": giou_loss.item(), 
                               "IoU": iou.item()}
        
        return loss, stats


def compute_metrics(preds, labels):
    TP = torch.sum((preds == 1) & (labels == 1)).item()
    TN = torch.sum((preds == 0) & (labels == 0)).item()
    FP = torch.sum((preds == 1) & (labels == 0)).item()
    FN = torch.sum((preds == 0) & (labels == 1)).item()

    # acc
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) != 0 else 0

    # precision
    precision = TP / (TP + FP) if (TP + FP) != 0 else 0

    # recall
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0

    return accuracy, precision, recall
