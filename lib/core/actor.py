import torch
from torch import nn, device
from abc import ABC, abstractmethod
from typing import Union, Dict, Tuple


class BaseActor(ABC):
    """Base class for computing loss of batches."""
    def __init__(self, net: nn.Module, objective: Dict[str, nn.Module]):
        """
        Args:
            net: Network to train.
            objective: Loss functions.
        """
        self.net = net
        self.objective = objective
        
    @abstractmethod
    def __call__(self, data: Dict) -> Tuple[torch.Tensor, Dict[str, Dict[str, Union[float, torch.Tensor]]]]:
        """Use the `data` containing necessary fields to compute loss.
        
        The method is called in each training iteration.
        
        Return:
            loss (Tensor): The loss of the network for the input `data`.
            stats (Dict[Dict]): Statistics of interest in the computing process, with the following keys:
              - 'scalar': A dict of scalar values.
              - 'images': A dict of images.
        """
        pass
    
    def to(self, device: Union[int, device]):
        self.net.to(device)
        self.objective = {k: v.to(device) for k, v in self.objective.items()}
        
    def train(self, mode: bool=True):
        self.net.train(mode)
