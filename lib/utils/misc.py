import os
import re
import random
import torch
import torch.nn as nn
import torch.distributed as dist
import numpy as np


def ddp_setup():
    dist.init_process_group(backend='nccl')


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def is_DDP_model(net):
    return isinstance(net, nn.parallel.distributed.DistributedDataParallel)


def init_seeds(seed=413):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


_special_layers = (nn.BatchNorm2d, nn.LayerNorm)

def freeze_model(model: nn.Module, ignored_layers=None, only_norm=False):
    if not only_norm:
        for param in model.parameters():
            param.requires_grad = False
    for module in model.modules():
        if isinstance(module, _special_layers):
            module.eval()
    
    # layers in `ignored_layers` will be ingored
    if ignored_layers:
        for layer in ignored_layers:
            if not only_norm:
                for param in getattr(model, layer).parameters():
                    param.requires_grad = True
            for module in getattr(model, layer).modules():
                if isinstance(module, _special_layers):
                    module.train()


def unfreeze_model(model: nn.Module, layers=None, only_norm=False):
    if layers:
        # unfreeze specified layers
        for layer in layers:
            if not only_norm:
                for param in getattr(model, layer).parameters():
                    param.requires_grad = True
            for module in getattr(model, layer).modules():
                if isinstance(module, _special_layers):
                    module.train()
    else:
        # unfreeze all layers
        if not only_norm:
            for param in model.parameters():
                param.requires_grad = True
        for module in model.modules():
            if isinstance(module, _special_layers):
                module.train()


def describe_frozen_layer(model: nn.Module, logger=None):
    if logger is not None:
        logger.debug("Describe frozen layers: \n")
    else:
        print("Describe frozen layers: \n")
    
    _frozen = 'Frozen: '
    for name, param in model.named_parameters():
        if param.requires_grad == False:
            _frozen += '{}, '.format(name)
    
    if logger is not None:
        logger.debug(_frozen[:-2])
    else:
        print(_frozen[:-2])
    
    _eval = 'Eval mode: '
    for name, module in model.named_modules():
        if isinstance(module, _special_layers):
            if module.training == False:
                _eval += '{}, '.format(name)
    if logger is not None:
        logger.debug(_eval[:-2])
    else:
        print(_eval[:-2])


def num2str(num):
    if abs(num) > 1e-3:
        return '{:.4f}'.format(num)
    else:
        return '{:.4e}'.format(num)


def prune_name(name: str):
    """Prune the name of the overrided parameters, which is used as the suffix of the output folder name.
    Ignore fields with RUN_ID=number

    For example, the input name is 'p-params.TRAIN.EPOCH=20,p.TRAIN.SAVE_FREQ=-1,p=1e-10,d=~',
        then the output name is 'p-EPOCH=20,SAVE_FREQ=-1,p=1e-10,d=~'.
    """
    if not isinstance(name, str):
        name = str(name)
        
    # Ignore fields with RUN_ID=number
    name = re.sub(r'RUN_ID=\d+', '', name)
    
    ckp_dir = re.findall(r"CKP_DIR='(.*?)'", name)
    ckp_id = re.findall(r"CKP_ID=(\d+)", name)
    if len(ckp_dir) > 0 and len(ckp_id) > 0:
        output_str = f"-{ckp_dir[0].replace('/', '_')}-CKP_ID={ckp_id[0]}"
        return output_str
    
    matches = re.findall(r'(\w+)=([^,]+)', name)
    if matches:
        parts = []
        for key, value in matches:
            if key in ('CKP_DIR', 'PRETRAIN_CKP_DIR') and value.endswith('.pth.tar'):
                value = os.path.basename(value)[:-len('.pth.tar')]
            parts.append(f"{key}={value.replace('/', '_')}")
        output_str = '-' + ','.join(parts)
        return output_str
    else:
        return ''
