import torch
import logging
from torch import optim
from torch.nn import L1Loss, BCEWithLogitsLoss, MSELoss

from lib.core.trainer import Trainer
from .actor import EPFTActor
from .epft import build_epft
from .base_functions import build_dataloader, GIoULoss


log = logging.getLogger(__name__)


def run(cfg):
    # build dataloader
    loader_train, loader_val = build_dataloader(cfg)
    
    # net
    net, pretrained_keys = build_epft(cfg)

    # Loss functions and Actors
    if cfg.params.TRAIN.get('TRAIN_CLS', False):
        if cfg.params.TRAIN.TRAIN_CLS_MODE == 'cls':
            objective = {'cls': BCEWithLogitsLoss()}
        elif cfg.params.TRAIN.TRAIN_CLS_MODE == 'iou':
            objective = {'cls': MSELoss()}
        loss_weight = {'cls': 1.}
    else:
        objective = {'l1': L1Loss(), 'giou': GIoULoss()}
        loss_weight = {'l1': cfg.params.TRAIN.L1_WEIGHT, 'giou': cfg.params.TRAIN.GIOU_WEIGHT}
    
    actor = EPFTActor(net=net, objective=objective, loss_weight=loss_weight, cfg=cfg)
    
    # Optimizer, parameters, and learning rates
    if cfg.params.TRAIN.get('TRAIN_CLS', False):
        params_to_optimize = []
        for n, p in net.named_parameters():
            if n in pretrained_keys:
                p.requires_grad = False
            else:
                if p.requires_grad:
                    params_to_optimize.append(p)
        params = [{"params": params_to_optimize}]
    else:
        params = [
            {"params": [p for n, p in net.named_parameters() if n not in pretrained_keys and p.requires_grad]},
            {
                "params": [p for n, p in net.named_parameters() if n in pretrained_keys and p.requires_grad],
                "lr": cfg.params.TRAIN.LR * cfg.params.TRAIN.ENCODER_MULTIPLIER,
            },
        ]
    if cfg.params.TRAIN.OPTIMIZER.upper() == 'ADAMW':
        optimizer = optim.AdamW(params, 
                                lr=cfg.params.TRAIN.LR, 
                                weight_decay=cfg.params.TRAIN.WEIGHT_DECAY)
    elif cfg.params.TRAIN.OPTIMIZER.upper() == 'SGD':
        optimizer = optim.SGD(params, 
                              lr=cfg.params.TRAIN.LR, 
                              weight_decay=cfg.params.TRAIN.WEIGHT_DECAY)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.params.TRAIN.OPTIMIZER}")
    lr_configs = {k.lower():v for k, v in cfg.params.TRAIN.SCHEDULER.items() if k != 'TYPE'}
    lr_scheduler = None
    lr_scheduler_step = None
    if cfg.params.TRAIN.SCHEDULER.TYPE == 'step':
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, 
                                                 step_size=lr_configs['step_size'],
                                                 gamma=lr_configs['gamma'])
    elif cfg.params.TRAIN.SCHEDULER.TYPE == 'multi_step':
        lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                      milestones=lr_configs['milestones'],
                                                      gamma=lr_configs['gamma'])
    elif cfg.params.TRAIN.SCHEDULER.TYPE == 'onecycle':  # per iteration (instead of per epoch) lr scheduler, for training from scratch
        lr_scheduler_step = optim.lr_scheduler.OneCycleLR(optimizer, 
                                                          pct_start=lr_configs['pct_start'], 
                                                          max_lr=lr_configs['max_lr'],
                                                          total_steps=cfg.params.TRAIN.EPOCH * len(loader_train))
    
    # traniner
    trainer = Trainer(cfg=cfg, 
                      loaders=[loader_train, loader_val], 
                      actor=actor, 
                      optimizer=optimizer, 
                      lr_scheduler=lr_scheduler,
                      lr_scheduler_step=lr_scheduler_step)
    
    # training process
    trainer.train()
