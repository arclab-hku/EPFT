import os
import glob
import time
import logging
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import OmegaConf
from typing import List, Dict, Union, Optional, Mapping

from .actor import BaseActor
from data_utils import Datapoint
from lib.utils.misc import is_DDP_model
from lib.utils.stats import AverageMeter
from lib.utils.progbar import Progbar
from lib.utils.vis_logger import VisLogger, TensorboardLogger, WandbLogger
from lib.utils.checkpoint import load_checkpoint, save_checkpoint


log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)


class Trainer:
    def __init__(
        self, 
        cfg: OmegaConf, 
        loaders: Union[DataLoader, List[DataLoader]], 
        actor: BaseActor, 
        optimizer: Optimizer, 
        lr_scheduler: Optional[_LRScheduler] = None,
        lr_scheduler_step: Optional[_LRScheduler] = None,
    ):
        self.cfg = cfg
        self.loaders = loaders
        self.actor = actor
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_step = lr_scheduler_step
        
        if not isinstance(loaders, List):
            loaders = [loaders]
        self.train_dataloader = loaders[0]
        self.val_dataloader = loaders[1] if isinstance(loaders, List) and len(loaders)>1 else None
        
        # transfer model to GPU
        self.local_rank = cfg.local_rank
        if self.local_rank != -1:
            self.actor.to(self.local_rank)
            self.actor.net = DDP(self.actor.net, device_ids=[self.local_rank], find_unused_parameters=True)
        else:
            self.local_rank = 0
            self.actor.to(self.local_rank)
        
        if self.local_rank == 0:
            vislogger_list = []
            if cfg.env.tensorboard.dir is not None:
                vislogger_list.append(TensorboardLogger(cfg))
            if cfg.env.wandb.get('key') is not None:
                vislogger_list.append(WandbLogger(cfg))
            self.vislogger = VisLogger(*vislogger_list)

        self.max_epoch = cfg.params.TRAIN.EPOCH
        
        # set checkpoint dir
        self.ckp_dir = cfg.env.checkpoints
        if self.local_rank == 0:
            if not os.path.exists(self.ckp_dir):
                try:
                    os.makedirs(self.ckp_dir)
                except:
                    pass
            log.info("Checkpoints are saved in {}".format(self.ckp_dir))
        
        # counters for logging step and epoch based statistics (index starts from 1, not 0)
        self.epoch = 0  # total epochs
        self.global_train_step = 0  # training steps
        self.global_train_example_ct = 0  # number of training examples seen
        self.global_val_step = 0  # validation steps
        self.global_val_example_ct = 0  # number of validation examples seen
        
        # statistics that need to be averaged in each epoch
        self.need_avg_scalar_stats = True if cfg.params.TRAIN.get('AVG_SCALAR_STATS', None) else False
        if self.need_avg_scalar_stats:
            self.avg_scalar_stats = {'train': {}, 'val': {}}

        # check if resume training
        # If True, note that training will be resumed from the last epoch
        if cfg.params.TRAIN.get('RESUME', False):
            # load the most recent checkpoint
            ext_info, ckp_file = load_checkpoint(
                dir=self.ckp_dir, 
                net=self.actor.net.module if is_DDP_model(self.actor.net) else self.actor.net, 
                optimizer=self.optimizer, 
                lr_scheduler=self.lr_scheduler, 
                lr_scheduler_step=self.lr_scheduler_step,
                ext_fields=['epoch']
            )
            for key in ext_info:
                setattr(self, key, ext_info[key])
            # resume counter
            self.global_train_step = self.epoch * len(self.train_dataloader)
            self.global_train_example_ct = self.epoch * len(self.train_dataloader) * self.train_dataloader.batch_size
            self.global_val_step = self.epoch * len(self.val_dataloader) if self.val_dataloader else 0
            self.global_val_example_ct = self.epoch * len(self.val_dataloader) * self.val_dataloader.batch_size \
                if self.val_dataloader else 0
            
            if self.local_rank == 0:
                log.info('Load checkpoint: {}'.format(ckp_file))

    def train(self):
        for epoch in range(self.epoch + 1, self.max_epoch+1):
            self.epoch = epoch
            
            # train
            self._run_epoch('train', self.train_dataloader)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            # save a checkpoint
            if self.local_rank == 0:
                save_freq = self.cfg.params.TRAIN.get('SAVE_FREQ', -1)
                save_start_epoch = self.cfg.params.TRAIN.get('SAVE_START_EPOCH', 0)
                save_only_model = self.cfg.params.TRAIN.get('SAVE_ONLY_MODEL', True)
                if (epoch == self.max_epoch) or (save_freq > 0 and (epoch >= save_start_epoch) and (epoch % save_freq == 0)):
                    if save_only_model:
                        save_checkpoint(dir=self.ckp_dir, 
                                        net=self.actor.net.module if is_DDP_model(self.actor.net) else self.actor.net, 
                                        ckp_id=epoch)
                    else:
                        # Useful for resuming training
                        save_checkpoint(dir=self.ckp_dir, 
                                        net=self.actor.net.module if is_DDP_model(self.actor.net) else self.actor.net, 
                                        ckp_id=epoch, 
                                        optimizer=self.optimizer, 
                                        lr_scheduler=self.lr_scheduler, 
                                        ext_info={'epoch':self.epoch})
            
            # validation
            if self.val_dataloader and self.should_val(epoch, self.cfg.params.DATA.VAL.get('EPOCH_FREQ', -1)):
                if self.local_rank == 0:
                    self._run_epoch('val', self.val_dataloader)
        
            torch.cuda.empty_cache()
        
        if self.local_rank == 0:
            log.info('[GPU0] Finish training!')
            self.vislogger.finish()
        
    def init_step_progbar(self, flag, max_step):
        progbar = Progbar(name='[GPU0] {:<5}'.format(flag), 
                          epoch=self.epoch, 
                          max_epoch=self.max_epoch, 
                          target=max_step, 
                          visible_fields=self.cfg.params.TRAIN.get('PROGBAR_STATS', None))
        return progbar

    def _run_epoch(self, flag, loader: DataLoader):
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(self.epoch)
        
        max_step = len(loader)
        
        # init progress bar
        if self.local_rank == 0:
            progbar = self.init_step_progbar(flag, max_step)
        
        self.actor.train(True if flag == 'train' else False)
        torch.set_grad_enabled(True if flag == 'train' else False)
        
        # record running time
        self.init_time()
        
        # run batch
        for step, batched_data in enumerate(loader, 1):
            if isinstance(batched_data, Mapping):
                batched_data = {k: v.to(self.local_rank) if isinstance(v, (torch.Tensor, Datapoint)) else v for k, v in batched_data.items()}
            else:
                batched_data = batched_data.to(self.local_rank)
            
            loss, stats = self.actor(batched_data, epoch=self.epoch, max_epoch=self.max_epoch)
            # check if loss is nan
            if torch.isnan(loss):
                print(f"[{self.local_rank}]: NaN loss detected in epoch {self.epoch} at step {step}, stop training")
                print(f"Current stats: {stats}")
                # saving batched_data
                save_path = os.path.join(os.getcwd(), f"nan_loss_batched_data_rank{self.local_rank}_epoch{self.epoch}_step{step}.pt")
                torch.save(batched_data, save_path)
                print(f"Saved batched_data to {save_path}")
                raise ValueError("NaN loss detected")

            # backward and update weights
            if flag == 'train':
                self.optimizer.zero_grad()
                loss.backward()
                # check if grad is nan
                is_nan_grad = False
                for name, param in self.actor.net.named_parameters():
                    if param.grad is not None and torch.isnan(param.grad).any():
                        print(f"[{self.local_rank}]: Grad in {name} is nan, stop training")
                        is_nan_grad = True
                if is_nan_grad:
                    # saving batched_data
                    save_path = os.path.join(os.getcwd(), f"nan_loss_batched_data_rank{self.local_rank}_epoch{self.epoch}_step{step}.pt")
                    torch.save(batched_data, save_path)
                    print(f"Saved batched_data to {save_path}")
                    raise ValueError("Grad is nan")

                if self.cfg.params.TRAIN.get('GRAD_CLIP_NORM', -1) > 0:
                    clip_grad_norm_(self.actor.net.parameters(), self.cfg.params.TRAIN.GRAD_CLIP_NORM)
                self.optimizer.step()
                if self.lr_scheduler_step is not None:
                    self.lr_scheduler_step.step()

            # update step based counter and avg scalar statistics
            self.update_counter(flag, loader.batch_size)
            self.update_avg_scalar_stats(flag, stats['scalar'], loader.batch_size)
            
            average_fps, batch_fps = self.compute_fps(loader.batch_size)

            # log step statistics in each rank to the logger
            self.log_stats(flag, step, max_step, average_fps, batch_fps, stats['scalar'])
            
            # update progress bar and log metrics to visualization logger
            if self.local_rank == 0:
                self.vislog_step_scalar_stats(flag, stats['scalar'])
                progbar.update(step, {k: '{:.6f}'.format(v) for k, v in stats['scalar'].items()})
        
        # log epoch-based metrics
        if self.local_rank == 0:
            self.vislog_epoch_scalar_stats(flag)
    
    def should_val(self, epoch, freq):
        if epoch == self.max_epoch:
            return True
        if isinstance(freq, int) and freq > 0:
            return epoch % freq == 0
        elif isinstance(freq, list):
            return epoch in freq
    
    def update_counter(self, flag: str, example_ct: int):
        if flag == 'train':
            self.global_train_step += 1
            self.global_train_example_ct += example_ct
        elif flag == 'val':
            self.global_val_step += 1
            self.global_val_example_ct += example_ct

    def update_avg_scalar_stats(self, flag: str, scalar_stats_dict: Dict[str, float], example_ct: int):
        # `stats` specified in `cfg.params.TRAIN.AVG_STATS` will be averaged in each epoch
        if self.need_avg_scalar_stats:
            for key, value in scalar_stats_dict.items():
                if key in self.cfg.params.TRAIN.AVG_SCALAR_STATS:
                    if key not in self.avg_scalar_stats[flag].keys():
                        self.avg_scalar_stats[flag][key] = AverageMeter()
                    self.avg_scalar_stats[flag][key].update(value, example_ct)
    
    def init_time(self):
        self.start_time = time.time()
        self.prev_time = self.start_time
    
    def compute_fps(self, batch_size):
        current_time = time.time()
        average_fps = self.global_train_example_ct / (current_time - self.start_time)
        batch_fps = batch_size / (current_time - self.prev_time)
        self.prev_time = current_time
        return average_fps, batch_fps

    def log_stats(self, flag, step, max_step, average_fps, batch_fps, scalar_stats_dict):
        """Log current avg stats to `logger`
        """
        if (step % self.cfg.params.TRAIN.LOGGER_FREQ == 0) or (step == max_step):
            print_str = '[GPU{:d}] [{:s}: {:d}/{:d} - {:d}/{:d}] '.format(
                self.local_rank, flag, self.epoch, self.max_epoch, step, max_step)
            print_str += 'Avg. FPS: {:.1f} ({:.1f}) - '.format(average_fps, batch_fps)
            
            for key, value in scalar_stats_dict.items():
                print_str += '{:s}: {:.6f} - '.format(key, value)
            log_str = print_str[:-3]
            log.debug(log_str)
    
    def vislog_step_scalar_stats(self, flag, scalar_stats_dict):
        """Log step-based scalar metrics to visualization logger
        """
        if flag == 'train':
            metrics = {'aux/global_train_step': self.global_train_step, 
                       'aux/global_train_example_ct': self.global_train_example_ct}
            if self.lr_scheduler_step is not None:
                lr_list = self.lr_scheduler_step.get_last_lr()
                for i, lr in enumerate(lr_list):
                    metrics.update({'train/lr_step_group_{}'.format(i): lr})
        elif flag == 'val':
            metrics = {'aux/global_val_step': self.global_val_step, 
                       'aux/global_val_example_ct': self.global_val_example_ct}
        metrics.update({f'{flag}/{name}': value for name, value in scalar_stats_dict.items()})
        self.vislogger.log_scalar(metrics, step_metric_name=f'aux/global_{flag}_step')
    
    def vislog_epoch_scalar_stats(self, flag):
        """Log epoch-based scalar metrics to visualization logger
        """
        metrics = {'aux/epoch': self.epoch}
        # avg scalar stats
        if self.need_avg_scalar_stats:
            for name, value in self.avg_scalar_stats[flag].items():
                value.new_epoch()  # reset 'AverageMeter' values
                metrics.update({f'{flag}/epoch_{name}': value.history[-1]})

        # learning rate
        if flag == 'train' and self.lr_scheduler is not None:
            lr_list = self.lr_scheduler.get_last_lr()
            for i, lr in enumerate(lr_list):
                metrics.update({'train/lr_group_{}'.format(i): lr})

        self.vislogger.log_scalar(metrics, step_metric_name='aux/epoch')
