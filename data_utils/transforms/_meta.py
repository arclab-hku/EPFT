from typing import Any, cast, Dict, List, Literal, Optional, Sequence, Tuple, Type, Union

import torch
from . import functional as F
from ._transform import Transform, _RandomApplyTransform
from data_utils.datapoints import BoundingBox, BoundingBoxFormat, Event


class LimitEvents(Transform):
    """Limit the number of events to the given number.
    """
    def __init__(self, max_num: int) -> None:
        super().__init__()
        self.max_num = max_num

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if isinstance(inpt, Event):
            return inpt.limit(self.max_num)
        else:
            return inpt


class NormalizeEventTimestamp(Transform):
    """Normalize the timestamp to the given range.
    """
    def __init__(self, norm=True, use_t_range: bool = True) -> None:
        super().__init__()
        self.norm = norm
        self.use_t_range = use_t_range

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if self.norm:
            if isinstance(inpt, Event):
                return inpt.norm_timestamp(self.use_t_range)
            else:
                return inpt
        else:
            return inpt


class RegularizeEvents(Transform):
    """Make sure events in a single segment are in the spatial range and temporal range.
    """
    def __init__(self, norm=True):
        super().__init__()
        self.norm = norm
        
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if self.norm:
            if isinstance(inpt, Event):
                return inpt.regularize()
            else:
                return inpt
        else:
            return inpt


class JitterEvents(Transform):
    """Increase or decrease events by applying a given factor.
    
    As it is required to control whether each segment is jittered, 
    `_RandomApplyTransform` class does not need to be inherited here.
    """
    def __init__(self, jitter_num: Union[float, Tuple[float, float]]):
        super().__init__()
        self.jitter_num = jitter_num
    
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if isinstance(inpt, Event):
            return inpt.jitter(self.jitter_num)
        else:
            return inpt


class ClearEvents(Transform):
    """Clear the events with a given probability.
    
    As it is required to control whether each segment is cleared, 
    `_RandomApplyTransform` class does not need to be inherited here.
    """
    def __init__(self, p: float = 0.5) -> None:
        if not (0.0 <= p <= 1.0):
            raise ValueError("`p` should be a floating point value in the interval [0.0, 1.0].")

        super().__init__()
        self.p = p
    
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if isinstance(inpt, Event):
            if torch.rand(1) >= self.p:
                return inpt
            return inpt.clear()
        else:
            return inpt
