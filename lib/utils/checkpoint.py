import os
import glob
import torch
import logging
from torch import nn
from logging import Logger
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import List, Dict, Union, Tuple, Optional, Any, Callable, Iterable, Mapping, Set


def load_checkpoint(
    dir: str, 
    net: nn.Module, 
    ckp_id: Optional[Union[int, str]]=None, 
    optimizer: Optimizer=None, 
    lr_scheduler: Optional[_LRScheduler]=None, 
    lr_scheduler_step: Optional[_LRScheduler]=None,
    ext_fields: Optional[List[str]]=None, 
):
    
    """Load a checkpoint. Note that net, optimizer, and lr_scheduler are loaded in-place.
    Args:
        dir (str): Checkpoint directory or .pth.tar file. Relative paths are resolved
            under PROJECT_ROOT/checkpoints first, then PROJECT_ROOT.
        net (nn.Module): Network.
        ckp_id (int or str): Checkpoint ID in three different ways:
            1. `ckp_id = None`:
                Loads the given file or the latest epoch in the directory.
            2. `ckp_id = epoch_num` (int):
                Loads the network at the given epoch number (int).
            3. `ckp_id = path_to_checkpoint` (str):
                Loads a file or directory by absolute or PROJECT_ROOT-relative path.
        optimizer (Optimizer): Optimizer.
        lr_scheduler (_LRScheduler): Learning rate scheduler.
        ext_fields (List): Extra fields to load from the checkpoint.
    
    Returns:
        ext_info (Dict): Extra info loaded from the checkpoint.
        ckp_file (str): Checkpoint file path.
    """
    ext_info = {}
    if isinstance(ckp_id, str):
        ckp_file = os.path.expanduser(ckp_id)
        if not os.path.isabs(ckp_file):
            ckp_file = os.path.join(os.environ['PROJECT_ROOT'], ckp_file)
    elif ckp_id is None or isinstance(ckp_id, int):
        if dir is None:
            raise FileNotFoundError('No checkpoint file or directory specified.')
        ckp_file = os.path.expanduser(dir)
        if not os.path.isabs(ckp_file):
            root = os.environ['PROJECT_ROOT']
            path = os.path.join(root, 'checkpoints', ckp_file)
            ckp_file = path if os.path.exists(path) else os.path.join(root, ckp_file)
        if ckp_id is not None:
            ckp_file = os.path.join(ckp_file, f'ep{ckp_id:04d}.pth.tar')
    else:
        raise TypeError('`ckp_id` must be None, int, or str.')

    if os.path.isdir(ckp_file):
        ckp_list = sorted(glob.glob(os.path.join(ckp_file, '*ep*.pth.tar')))
        if not ckp_list:
            raise FileNotFoundError(f'No checkpoints found in {ckp_file}')
        ckp_file = ckp_list[-1]

    if not os.path.isfile(ckp_file):
        raise FileNotFoundError('Checkpoint file not found: {}'.format(ckp_file))
    
    ckp_dict = torch.load(ckp_file, map_location='cpu')
    
    # Load corresponding fields
    for key in ckp_dict.keys():
        if key == 'net':
            missing_keys, unexpected_keys = net.load_state_dict(ckp_dict[key], strict=False)
            ext_info['missing_keys'] = missing_keys
            ext_info['unexpected_keys'] = unexpected_keys
        elif optimizer is not None and key == 'optimizer':
            optimizer.load_state_dict(ckp_dict[key])
        elif lr_scheduler is not None and key == 'lr_scheduler':
            lr_scheduler.load_state_dict(ckp_dict[key])
        elif lr_scheduler_step is not None and key == 'lr_scheduler_step':
            lr_scheduler_step.load_state_dict(ckp_dict[key])
        else:
            if ext_fields is not None and key in ext_fields:
                ext_info[key] = ckp_dict[key]
        
    return ext_info, ckp_file


def save_checkpoint(
    dir: str, 
    net: nn.Module, 
    ckp_id: Optional[int]=None, 
    optimizer: Optimizer=None, 
    lr_scheduler: Optional[_LRScheduler]=None, 
    lr_scheduler_step: Optional[_LRScheduler]=None,
    ext_info: Optional[Dict]=None
):
    """Saves a checkpoint with network, optimizer, and lr_scheduler.
    
    Args:
        ext_info (Dict): Extra info to save.
    """
    state = {'net': net.state_dict()}
    
    if optimizer is not None:
        state.update({'optimizer': optimizer.state_dict()})
    if lr_scheduler is not None:
        state.update({'lr_scheduler': lr_scheduler.state_dict()})
    if lr_scheduler_step is not None:
        state.update({'lr_scheduler_step': lr_scheduler_step.state_dict()})
    
    if ext_info is not None:
        for key in ext_info:
            state.update({key: ext_info[key]})
    
    if ckp_id:
        ckp_file = '{}/ep{:04d}.pth.tar'.format(dir, ckp_id)
    else:
        ckp_file = '{}/ep.pth.tar'.format(dir)
    
    torch.save(state, ckp_file)
