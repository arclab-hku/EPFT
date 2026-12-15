import torch
from torch import Tensor
from numpy import ndarray
from types import ModuleType
from typing import Any, List, Optional, Tuple, Union, Sequence

from .datapoint import Datapoint


EventSpatialSize = Union[Tuple[int, int], List]
EventTimeRange = Union[Tuple[int, int], List]
EventTargetSize = Tuple[int, int]


class Event(Datapoint):
    """Event data.
    
    Args:
        data: The event data with shape (N, 4+k) where N is the number of events. 
            Each event has (x, y, t, p) where p is in {0, 1}. If k>0, it means these events 
            are stacked and the extra columns indicating the event segment index, eg. (id_k, ..., id_1, x, y, t, p).
        spatial_size (EventSpatialSize): List of height and width of each event segment.
        t_range (EventTimeRange): Time range of each event segment.
        target_size (EventSpatialSize): Target spatial size of the event segment used for transformation.
            If `spatial_size!=target_size`, it indicates that scaling is required in the subsequent transformation. 
            If `target_size=None` or `spatial_size=target_size`, it means no scaling.
    """
    
    __F: Optional[ModuleType] = None
    
    aggregation_mode = [
        'vis_frame', 'frame', 'count_image', 'timestamp_image', 'simplified_timesurface', 
        'TSLTD', 'voxel', 'aggregation', 'EST_t_constant', 'EST_t_exp', 'EST_t_linear', 'EST_t_trilinear'
    ]
    aggregation_tbins = {
        'vis_frame': 1, 'frame': 1, 'count_image': 1, 'timestamp_image': 1, 'simplified_timesurface': 1,
        'TSLTD': 1, 'voxel': 9, 'aggregation': 3, 'EST_t_constant': 9, 'EST_t_exp': 9, 
        'EST_t_linear': 9, 'EST_t_trilinear': 9
    }  # default tbins
    aggregation_channel_per_tbin = {
        'vis_frame': 3, 'frame': 1, 'count_image': 2, 'timestamp_image': 2, 'simplified_timesurface': 2,
        'TSLTD': 2, 'voxel': 1, 'aggregation': 1, 'EST_t_constant': 2, 'EST_t_exp': 2, 
        'EST_t_linear': 2, 'EST_t_trilinear': 2
    }
    # aggregation_channels = {
    #     'vis_frame': 3, 'frame': 1, 'count_image': 2, 'timestamp_image': 2, 'simplified_timesurface': 2,
    #     'TSLTD': 2, 'voxel': 9, 'aggregation': 3, 'EST_t_constant': 18, 'EST_t_exp': 18, 
    #     'EST_t_linear': 18, 'EST_t_trilinear': 18
    # }  # tbins * channel_per_tbin
    
    def __init__(self, 
                 data: Union[list, ndarray, Tensor], 
                 spatial_size: EventSpatialSize, 
                 t_range: EventTimeRange = None, 
                 target_size: EventTargetSize = None):
        
        if not isinstance(data, Tensor):
            data = torch.tensor(data)
        self.data = data
        self.spatial_size = spatial_size
        self.t_range = t_range
        self.target_size = target_size
    
    @classmethod
    def wrap_like(
        cls, 
        other, 
        tensor: torch.Tensor, 
        *, 
        spatial_size: EventSpatialSize = None, 
        t_range: EventTimeRange = None, 
        target_size: EventTargetSize = None, 
    ):
        return Event(
            tensor, 
            spatial_size=spatial_size if spatial_size is not None else other.spatial_size, 
            t_range=t_range if t_range is not None else other.t_range,
            target_size=target_size if target_size is not None else other.target_size, 
        )
    
    def __repr__(self, *, tensor_contents: Any = None) -> str:
        kwargs = dict(
            spatial_size=self.spatial_size, 
            t_range=self.t_range, 
            target_size=self.target_size, 
        )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self._make_repr(**kwargs)
    
    def to(self, *args, **kwargs):
        self.data = self.data.to(*args, **kwargs)
        return self
    
    @property
    def _F(self):
        if Event.__F is None:
            from data_utils.transforms import functional
            Event.__F = functional
        return Event.__F
    
    @property
    def extra_dim(self):
        """Get the number of event segments stacked on extra columns."""
        extra_n_dim = self.data.shape[-1] - 4
        extra_dim = () if extra_n_dim == 0 else tuple(torch.tensor(self.spatial_size).shape[:-1])
        return extra_dim
    
    @property
    def n_seg(self):
        """Get the number of event segments stacked on extra columns.
        """
        extra_n_dim = self.data.shape[-1] - 4
        if extra_n_dim == 0:
            # no extra columns, just 1 segment
            return 1
        else:
            output = tuple(torch.tensor(self.spatial_size).shape[:-1])
            # output = tuple((self[:, :extra_n_dim].max(dim=0)[0].int() + 1).tolist())
            return output
    
    ################################################
    # Some useful functions to process stacked events
    ################################################
    def get_seg(self, *index):
        """Get a event segment from the stacked events according to the given 
        indices acting on corresponding columns.
        
        Note that this function is only applicable to stacked events.
        """
        output, spatial_size, t_range = self._F.get_event_seg_fn(
            self.data,
            spatial_size=self.spatial_size,
            t_range=self.t_range,
            index=index,
        )
        output = Event.wrap_like(self, output, spatial_size=spatial_size, t_range=t_range)
        return output
    
    def squeeze_seg(self):
        """Squeeze the stacked dimensions if there is only one event segment."""
        output, spatial_size, t_range = self._F.squeeze_event_seg_fn(
            self.data,
            spatial_size=self.spatial_size,
            t_range=self.t_range,
        )
        output = Event.wrap_like(self, output, spatial_size=spatial_size, t_range=t_range)
        return output
    
    def unstack_seg(self):
        """Convert the stacked event segments to a list of event segments."""
        event_tensor_list, spatial_size_tensor, t_range_tensor, lengths = \
            self._F.unstack_event_tensor_fn(self.data,
                                            spatial_size=self.spatial_size,
                                            t_range=self.t_range)
        
        convert_to_tuple = lambda x: tuple(map(lambda y: tuple(y) if isinstance(y, Sequence) else y, x.squeeze().tolist()))
        event_list = [Event.wrap_like(self, 
                                      event_tensor_list[i],
                                      spatial_size=convert_to_tuple(spatial_size_tensor[i]),
                                      t_range=convert_to_tuple(t_range_tensor[i]),) 
                      for i in range(len(event_tensor_list))]
        
        return event_list
    
    ################################################
    # Different event representations
    ################################################
    def vis_frame(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_vis_frame(self.data, 
                                         spatial_size=self.spatial_size, 
                                         target_size=self.target_size, 
                                         event_t_range=self.t_range, 
                                         tbin=tbin,
                                         t_landmark_side=t_landmark_side, 
                                         format4d=format4d)
        return output  # shape (..., 3, h, w) or (..., nbin, 3, h, w) if format4d=True

    def frame(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_frame(self.data, 
                                     spatial_size=self.spatial_size, 
                                     target_size=self.target_size, 
                                     tbin=tbin,
                                     t_landmark_side=t_landmark_side, 
                                     format4d=format4d)
        return output  # shape (..., 1, h, w) or (..., 1, 1, h, w) if format4d=True
    
    def count_image(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_count_image(self.data, 
                                           spatial_size=self.spatial_size, 
                                           target_size=self.target_size, 
                                           tbin=tbin,
                                           t_landmark_side=t_landmark_side, 
                                           format4d=format4d)
        return output  # shape (..., 2, h, w) or (..., 1, 2, h, w) if format4d=True
    
    def timestamp_image(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_timestamp_image(self.data, 
                                               spatial_size=self.spatial_size, 
                                               target_size=self.target_size, 
                                               event_t_range=self.t_range,
                                               tbin=tbin,
                                               t_landmark_side=t_landmark_side, 
                                               format4d=format4d)
        return output  # shape (..., 2, h, w) or (..., 1, 2, h, w) if format4d=True
    
    def simplified_timesurface(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_simplified_timesurface(self.data, 
                                                      spatial_size=self.spatial_size, 
                                                      target_size=self.target_size, 
                                                      tbin=tbin, 
                                                      t_landmark_side=t_landmark_side, 
                                                      format4d=format4d)
        return output  # shape (..., 2, h, w) or (..., 1, 2, h, w) if format4d=True
    
    def TSLTD(self, tbin: int = 1, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_TSLTD(self.data, 
                                     spatial_size=self.spatial_size,
                                     target_size=self.target_size, 
                                     tbin=tbin, 
                                     t_landmark_side=t_landmark_side, 
                                     format4d=format4d)
        return output  # shape (..., 2, h, w) or (..., 1, 2, h, w) if format4d=True
    
    def voxel(self, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        output = self._F.event_voxel(self.data, 
                                     spatial_size=self.spatial_size, 
                                     target_size=self.target_size, 
                                     tbin=tbin, 
                                     t_landmark_side=t_landmark_side, 
                                     format4d=format4d)
        return output  # shape (..., 9, h, w) or (..., 9, 1, h, w) if format4d=True
    
    def aggregation(self, tbin: int = 3, t_landmark_side: str = 'right', format4d: bool = False):
        # a method used in FE108
        output = self._F.event_aggregation(self.data, 
                                           spatial_size=self.spatial_size, 
                                           target_size=self.target_size, 
                                           event_t_range=self.t_range, 
                                           tbin=tbin, 
                                           t_landmark_side=t_landmark_side, 
                                           format4d=format4d)
        return output  # shape (..., 3, h, w) or (..., 3, 1, h, w) if format4d=True
    
    def EST_t(self, kernel: str, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        """
        Args:
            kernel (str, optional): 'constant', 'exp' , 'linear' or 'trilinear'
        """
        output = self._F.event_EST_t(self.data, 
                                     spatial_size=self.spatial_size, 
                                     target_size=self.target_size, 
                                     kernel=kernel, 
                                     tbin=tbin, 
                                     t_landmark_side=t_landmark_side, 
                                     format4d=format4d)
        return output  # shape (..., 18, h, w) or (..., 9, 2, h, w) if format4d=True
    
    def EST_t_constant(self, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        return self.EST_t(kernel='constant', tbin=tbin, t_landmark_side=t_landmark_side, format4d=format4d)
    
    def EST_t_exp(self, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        return self.EST_t(kernel='exp', tbin=tbin, t_landmark_side=t_landmark_side, format4d=format4d)
    
    def EST_t_linear(self, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        return self.EST_t(kernel='linear', tbin=tbin, t_landmark_side=t_landmark_side, format4d=format4d)
    
    def EST_t_trilinear(self, tbin: int = 9, t_landmark_side: str = 'right', format4d: bool = False):
        return self.EST_t(kernel='trilinear', tbin=tbin, t_landmark_side=t_landmark_side, format4d=format4d)
    
    ################################################
    # Geometric transformations
    ################################################
    def horizontal_flip(self):
        output = self._F.horizontal_flip_event(self.data, spatial_size=self.spatial_size)
        return Event.wrap_like(self, output)
    
    def vertical_flip(self):
        output = self._F.vertical_flip_event(self.data, spatial_size=self.spatial_size)
        return Event.wrap_like(self, output)
    
    def resize(self, size: List[int]):
        output, spatial_size = self._F.resize_event(
            self.data, 
            spatial_size=self.spatial_size,
            size=size,
        )
        return Event.wrap_like(self, output, spatial_size=spatial_size)
    
    def lazily_resize(self, size: List[int]):
        """Lazily resize."""
        target_size = self._F.lazily_resize_event(size=size)
        self.target_size = target_size
        return self
    
    def limit(self, max_num: int):
        assert self.data.shape[-1] == 4, "Only single event segment is supported."
        output = self._F.limit_events_single(self.data, max_num=max_num)
        return Event.wrap_like(self, output)
    
    def norm_timestamp(self, use_t_range: bool = False):
        assert self.data.shape[-1] == 4, "Only single event segment is supported."
        output = self._F.norm_event_timestamp_single(
            self.data, 
            t_range=self.t_range if use_t_range else None
        )
        return Event.wrap_like(self, output)
    
    def regularize(self):
        assert self.data.shape[-1] == 4, "Only single event segment is supported."
        extra_n_dim = self.data.shape[-1] - 4
        if extra_n_dim > 0:
            raise ValueError("`norm_single` only supports single event segment.")
        
        output = self._F.regularize_events_single(
            self.data,
            spatial_size=self.spatial_size,
            t_range=self.t_range,
        )
        return Event.wrap_like(self, output)
    
    def jitter(self, jitter_num: Union[float, Tuple[float, float]]):
        output = self._F.jitter_events_single(
            self.data, 
            spatial_size=self.spatial_size,
            t_range=self.t_range, 
            jitter_num=jitter_num)
        return Event.wrap_like(self, output)
    
    def clear(self):
        assert self.data.shape[-1] == 4, "Only single event segment is supported."
        output = self._F.clear_events_single(self.data)
        return Event.wrap_like(self, output)
    
    def crop(self, top: int, left: int, height: int, width: int):
        output, spatial_size = self._F.crop_event(
            self.data, 
            top=top, 
            left=left, 
            height=height, 
            width=width, 
        )
        return Event.wrap_like(self, output, spatial_size=spatial_size)
    
    def pad(self, padding: Union[int, Sequence[int]]):
        output, spatial_size = self._F.pad_event(
            self.data, 
            spatial_size=self.spatial_size, 
            padding=padding,
        )
        return Event.wrap_like(self, output, spatial_size=spatial_size)
