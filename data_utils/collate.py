import torch
from torch.utils.data._utils.collate import default_collate_fn_map, collate
from typing import Callable, Dict, Optional, Tuple, Type, Union, List, Sequence, Iterable

from .datasets import SampleID
from .datapoints import Image, Event, BoundingBox


def stack(samples, *, stack_fn_map: Optional[Dict[Union[Type, Tuple[Type, ...]], Callable]] = None):
    """
    Functions that takes in a list of samples and puts the elements within the list
    into a tensor with an additional outer dimension.
    
    `default_stack_fn_map` provides default stack functions for Tensors, BoundingBoxes and Events. 
    
    Args:
        stack_fn_map: Optional dictionary mapping from element type 
        to the corresponding stack function.
              If the element type isn't present in this dictionary,
              this function will go through each key of the dictionary in the insertion order to
              invoke the corresponding stack function if the element type is a subclass of the key.
              Otherwise, the input samples will be left unchanged.
    """
    if isinstance(samples, Sequence):
        elem = samples[0]
        elem_type = type(elem)

        if stack_fn_map is not None:
            if elem_type in stack_fn_map:
                return stack_fn_map[elem_type](samples)

            for collate_type in stack_fn_map:
                if isinstance(elem, collate_type):
                    return stack_fn_map[collate_type](samples)
                
    return samples


def stack_tensor_fn(samples: List) -> torch.Tensor:
    return torch.stack(samples, 0)


def stack_image_fn(samples: List[Image]) -> Image:
    """Stack a list of `BoundingBox`.
    """
    image_list = [s.data for s in samples]
    stacked_image = torch.stack(image_list, 0)
    stacked_image = Image(stacked_image)
    return stacked_image


def stack_bbox_fn(samples: List[BoundingBox]) -> BoundingBox:
    """Stack a list of `BoundingBox`.
    """
    bbox_format = {getattr(s, 'format') for s in samples}
    spatial_size = {getattr(s, 'spatial_size') for s in samples}
    if len(bbox_format) > 1 or len(spatial_size) > 1:
        raise ValueError(f"Input bounding boxes must have the same format and spatial size, "
                         f"but got {bbox_format} and {spatial_size}.")
    bbox_list = [s.data for s in samples]
    stacked_bbox = torch.stack(bbox_list, 0)
    stacked_bbox = BoundingBox.wrap_like(samples[0], stacked_bbox)
    return stacked_bbox


def stack_event_fn(samples: List[Event]) -> Event:
    """Stack a list of `Event`. 
    
    If each input size in the list is `(n1xk, n2xk, ...)` (k>=4), 
    the resulting stacked tensor size will be `(n_total, k+1)` where the last dimension means
    `[e_idx, ..., x, y, t, p]`. The `e_idx` means the index of the input event in the list.
    """
    device = samples[0].device
    spatial_size = {getattr(s, 'spatial_size') for s in samples}
    target_size = {getattr(s, 'target_size') for s in samples}
    if len(target_size) > 1:
        raise ValueError(f"Input events must have the same target size, but got {target_size}.")
    
    n = len(samples)
    lengths = [s.size(0) for s in samples]
    additional_idx = torch.repeat_interleave(torch.arange(n), torch.tensor(lengths)).to(device)
    
    event_list = [s.data for s in samples]
    tmp_event = torch.cat(event_list, dim=0)
    stacked_event = torch.cat([additional_idx.unsqueeze(-1), tmp_event], dim=-1)
    stacked_event = Event.wrap_like(samples[0], 
                                    stacked_event, 
                                    spatial_size=tuple([getattr(s, 'spatial_size') for s in samples]), 
                                    t_range=tuple([getattr(s, 't_range') for s in samples]))
    
    return stacked_event


default_stack_fn_map: Dict[Union[Type, Tuple[Type, ...]], Callable] = {torch.Tensor: stack_tensor_fn}
default_stack_fn_map[Image] = stack_image_fn
default_stack_fn_map[BoundingBox] = stack_bbox_fn
default_stack_fn_map[Event] = stack_event_fn


def default_stack(samples):
    return stack(samples, stack_fn_map=default_stack_fn_map)


# Collate functions to be used in DataLoader
def collate_image_fn(batch, *, collate_fn_map: Optional[Dict[Union[Type, Tuple[Type, ...]], Callable]] = None):
    return stack_image_fn(batch)


def collate_bbox_fn(batch, *, collate_fn_map: Optional[Dict[Union[Type, Tuple[Type, ...]], Callable]] = None):
    return stack_bbox_fn(batch)


def collate_event_fn(batch, *, collate_fn_map: Optional[Dict[Union[Type, Tuple[Type, ...]], Callable]] = None):
    return stack_event_fn(batch)


def collate_sampleid_fn(batch, *, collate_fn_map: Optional[Dict[Union[Type, Tuple[Type, ...]], Callable]] = None):
    return batch


default_collate_fn_map.update({Image: collate_image_fn})
default_collate_fn_map.update({BoundingBox: collate_bbox_fn})
default_collate_fn_map.update({Event: collate_event_fn})
default_collate_fn_map.update({SampleID: collate_sampleid_fn})


def default_collate(batch):
    return collate(batch, collate_fn_map=default_collate_fn_map)
