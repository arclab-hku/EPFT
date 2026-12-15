import torch
# import random
# import numpy as np
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
from torch.utils.data.distributed import DistributedSampler

from lib.utils.box_ops import giou_loss
from data_utils import names2datasets, SeqLearningDataset
import data_utils.transforms as T


def build_dataloader(cfg):
    shared_seqlearning_kwargs = dict(
        num_templates=cfg.params.DATA.TEMPLATE.NUMBER,
        num_searches=cfg.params.DATA.SEARCH.NUMBER,
        max_gap=cfg.params.DATA.MAX_GAP,
        sampler_mode=cfg.params.DATA.SAMPLER_MODE,
        sampler_neg_ratio=cfg.params.DATA.SAMPLER_NEG_RATIO,
        num_last_bbox=cfg.params.DATA.NUM_LAST_BBOX,
        max_last_bbox_gap=cfg.params.DATA.MAX_LAST_BBOX_GAP,
        loadtypes = ['event'], 
        transforms_in_gpu = cfg.params.DATA.TRANSFORMS_IN_GPU, 
        multi_segment_range = cfg.params.DATA.MULTI_SEGMENT_RANGE,
        local_rank = cfg.local_rank,
    )
    # Loader for training
    train_seqlearning_kwargs = dict(
        **shared_seqlearning_kwargs, 
        transforms=T.RandomHorizontalFlip(p=0.5), 
        transforms_template=Compose([T.PosScaleJitteredCrop(cfg.params.DATA.TEMPLATE.CENTER_JITTER_FACTOR, 
                                                            cfg.params.DATA.TEMPLATE.SCALE_JITTER_STD, 
                                                            cfg.params.DATA.TEMPLATE.FACTOR), 
                                     T.JitterEvents(cfg.params.DATA.EVENT_JITTER_NUM), 
                                     T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                     T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                     T.Resize(size=cfg.params.DATA.TEMPLATE.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)]),
        transforms_search=Compose([T.PosScaleJitteredCrop(cfg.params.DATA.SEARCH.CENTER_JITTER_FACTOR, 
                                                          cfg.params.DATA.SEARCH.SCALE_JITTER_STD, 
                                                          cfg.params.DATA.SEARCH.FACTOR), 
                                   T.JitterPreviousBoundingBox(cfg.params.DATA.LAST_BBOX_CENTER_JITTER_FACTOR, cfg.params.DATA.LAST_BBOX_SCALE_JITTER_STD), 
                                   T.JitterEvents(cfg.params.DATA.EVENT_JITTER_NUM), 
                                   T.ClearEvents(cfg.params.DATA.CLEAR_EVENTS_PROB), 
                                   T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                   T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                   T.Resize(size=cfg.params.DATA.SEARCH.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)]), 
    )
    seqdataset_train = names2datasets(cfg, cfg.params.DATA.TRAIN.DATASETS_NAME, cfg.params.DATA.EVENT_SPLIT_MODE).datasets
    seqlearningdataset_train = SeqLearningDataset(
        seqdataset=seqdataset_train,
        seqdataset_ratio=list(cfg.params.DATA.TRAIN.DATASETS_RATIO),
        num_datapoints=cfg.params.DATA.TRAIN.SAMPLES_PER_EPOCH,
        **train_seqlearning_kwargs,
    )
    loader_train = DataLoader(
        dataset=seqlearningdataset_train, 
        batch_size=cfg.params.TRAIN.BATCH_SIZE, 
        shuffle=False if cfg.local_rank != -1 else True, 
        sampler=DistributedSampler(seqlearningdataset_train) if cfg.local_rank != -1 else None, 
        num_workers=cfg.params.TRAIN.NUM_WORKERS, 
        drop_last=True, 
        pin_memory=True, 
        persistent_workers=True if cfg.params.TRAIN.NUM_WORKERS > 0 else False, 
    )
    
    # Loader for validation
    if cfg.params.DATA.get('VAL') is None or cfg.params.DATA.VAL.DATASETS_NAME is None:
        loader_val = None
        return loader_train, loader_val

    val_seqlearning_kwargs = dict(
        **shared_seqlearning_kwargs, 
        transforms=T.RandomHorizontalFlip(p=0.5), 
        transforms_template=Compose([T.PosScaleJitteredCrop(cfg.params.DATA.TEMPLATE.CENTER_JITTER_FACTOR, 
                                                            cfg.params.DATA.TEMPLATE.SCALE_JITTER_STD, 
                                                            cfg.params.DATA.TEMPLATE.FACTOR), 
                                     T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                     T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                     T.Resize(size=cfg.params.DATA.TEMPLATE.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)]),
        transforms_search=Compose([T.PosScaleJitteredCrop(cfg.params.DATA.SEARCH.CENTER_JITTER_FACTOR, 
                                                          cfg.params.DATA.SEARCH.SCALE_JITTER_STD, 
                                                          cfg.params.DATA.SEARCH.FACTOR), 
                                   T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                   T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                   T.Resize(size=cfg.params.DATA.SEARCH.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)]), 
    )
    seqdataset_val = names2datasets(cfg, cfg.params.DATA.VAL.DATASETS_NAME, cfg.params.DATA.EVENT_SPLIT_MODE).datasets
    seqlearningdataset_val = SeqLearningDataset(
        seqdataset=seqdataset_val,
        seqdataset_ratio=list(cfg.params.DATA.VAL.DATASETS_RATIO),
        num_datapoints=cfg.params.DATA.VAL.SAMPLES_PER_EPOCH,
        **val_seqlearning_kwargs,
    )
    loader_val = DataLoader(
        dataset=seqlearningdataset_val, 
        batch_size=cfg.params.TRAIN.BATCH_SIZE, 
        shuffle=True, 
        num_workers=cfg.params.TRAIN.NUM_WORKERS, 
        drop_last=True, 
        pin_memory=True, 
        persistent_workers=True if cfg.params.TRAIN.NUM_WORKERS > 0 else False, 
    )

    return loader_train, loader_val


class GIoULoss(nn.Module):
    def __init__(self, reduction='mean', iou_reduction='mean'):
        super(GIoULoss, self).__init__()
        self.reduction = reduction
        self.iou_reduction = iou_reduction

    def forward(self, pred, target):
        loss, iou = giou_loss(pred, target, self.reduction, self.iou_reduction)
        return loss, iou


class FocalLoss(nn.Module):
    def __init__(self, weight=None, alpha=1., gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.register_buffer('weight', weight)
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        if self.weight is None:
            loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        else:
            loss = self.alpha * (1 - pt) ** self.gamma * ce_loss * self.weight[target]
        
        if self.reduction == 'mean':
            if self.weight is None:
                return loss.mean()
            else:
                return (loss / self.weight[target].sum()).sum()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
