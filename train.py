import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__))).replace('\\', '/')
os.environ['PROJECT_ROOT'] = PROJECT_ROOT
import sys
sys.path.append(PROJECT_ROOT)

import torch
import hydra
import logging
import importlib
from omegaconf import OmegaConf, DictConfig
# torch.hub.set_dir(PROJECT_ROOT)
from torch.distributed import init_process_group, destroy_process_group, barrier

from lib.utils.misc import init_seeds, prune_name

OmegaConf.register_new_resolver("prune_name", lambda x: prune_name(x))
OmegaConf.register_new_resolver("eval", eval)
log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="configs", config_name="debug")
def main(cfg: DictConfig):
    # set local_rank for distributed training
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    init_seeds(413 + local_rank)
    if local_rank != -1:
        init_process_group(backend='nccl')
    if local_rank in [0, -1]:
        log.info('Load tracker: {}, config_name: {}.yaml, overrides: {}'.format(cfg.env.tracker, cfg.env.config, cfg.env.overrides))
        log.info('Config parameters: \n{}'.format(OmegaConf.to_yaml(cfg.params, resolve=True)))
    
    OmegaConf.set_struct(cfg, False)  # remove the struct flag to allow write access to cfg
    cfg.local_rank = local_rank
    
    if cfg.params.DATA.TRANSFORMS_IN_GPU and cfg.params.TRAIN.NUM_WORKERS > 0:
        torch.multiprocessing.set_start_method('spawn')
    expr_module = importlib.import_module('models.{}.train'.format(cfg.env.tracker))
    expr_func = getattr(expr_module, 'run')
    expr_func(cfg)
    
    if local_rank != -1:
        # barrier()
        destroy_process_group()


if __name__ == '__main__':
    main()
