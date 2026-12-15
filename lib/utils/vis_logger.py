import os
import torch
import wandb
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter
from typing import List, Dict, Union, Tuple, Optional, Any, Callable, Iterable, Mapping, Set


class VisLogger:
    """
    Currently, 'VisLogger' only supports to log:
        - scalar values (Union[int, float])
        - images (torch.Tensor, 'NCHW' format).
    """
    def __init__(self, *vis_loggers: List['BaseVisLogger']):
        self.vis_loggers = vis_loggers

    def log_scalar(self, metrics: Dict[str, Union[int, float]], step_metric_name: str):
        for vlogger in self.vis_loggers:
            vlogger.log_scalar(metrics, step_metric_name)

    def log_images(self, metrics: Dict[str, torch.Tensor], step_metric_name: str):
        for vlogger in self.vis_loggers:
            vlogger.log_images(metrics, step_metric_name)
    
    def finish(self):
        for vlogger in self.vis_loggers:
            vlogger.finish()


class BaseVisLogger:
    def log_scalar(self, metrics: Dict[str, Union[int, float]], step_metric_name: str):
        pass

    def log_images(self, metrics: Dict[str, torch.Tensor], step_metric_name: str):
        """
        Args:
            metrics (Dict[str, torch.Tensor]): The value should be a tensor of shape (N, C, H, W).
        """
        pass
    
    def finish(self):
        pass


class TensorboardLogger(BaseVisLogger):
    def __init__(self, cfg):
        self.writer = SummaryWriter(cfg.env.tensorboard.dir)

    def log_scalar(self, metrics: Dict[str, Union[int, float]], step_metric_name: str):
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, global_step=metrics[step_metric_name])

    def log_images(self, metrics: Dict[str, torch.Tensor], step_metric_name: str):
        for name, value in metrics.items():
            self.writer.add_images(name, value, global_step=metrics[step_metric_name])

    def finish(self):
        self.writer.close()


class WandbLogger(BaseVisLogger):
    def __init__(self, cfg):
        os.environ["WANDB_SILENT"] = "true"
        wandb.login(key=cfg.env.wandb.key)

        wandb.init(project=cfg.env.wandb.get('project', None), 
                   name=cfg.env.wandb.get('name', None),
                   group=cfg.env.wandb.get('group', None),)
        
        wandb.config.update(OmegaConf.to_container(cfg.params, resolve=True, throw_on_missing=True))

    def log_scalar(self, metrics: Dict[str, Union[int, float]], step_metric_name: str):
        for name in metrics.keys():
            wandb.define_metric(name, step_metric=step_metric_name)
        wandb.log(metrics)

    def log_images(self, metrics: Dict[str, torch.Tensor], step_metric_name: str):
        _metrics = {}
        for name, value in metrics.items():
            wandb.define_metric(name, step_metric=step_metric_name)
            _metrics[name] = [wandb.Image(image) for image in value]
        wandb.log(_metrics)

    def finish(self):
        wandb.finish()
