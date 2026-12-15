import os
import math
import h5py
import torch
import hdf5plugin
import numpy as np
from glob import glob
from typing import List, Optional, Tuple, Union

from lib.utils import read_img, read_txt, read_event_h5
from data_utils.datapoints import Image, BoundingBox, BoundingBoxFormat, Event


class Sequence:
    """Class for the sequence.
    
    - `dir` input will only record all files' path within the dir to a `list`, and the data 
        will be loaded when needed.
    - `file` input will load data from the file, which will be wrapped in the corresponding class.
    """
    def __init__(
        self, 
        dataset: str, 
        name: str, 
        frame_dir: Optional[str] = None, 
        frame_ext: Optional[Union[str, List[str]]] = ['jpg', 'png', 'bmp'], 
        event_file: Optional[str] = None, 
        event_split: Optional[str] = None,  # eoe (fp), soe (bp), tf_fp, tf_bp, be
        target_class: Optional[str] = None, 
        bbox_file: Optional[str] = None, 
        visible_file: Optional[str] = None, 
        attribute_file: Optional[str] = None, 
        resolution: Optional[Tuple[int, int]] = None, 
        fps: Optional[int] = None, 
    ) -> None:
        self.dataset = dataset
        self.name = name
        self.frame_dir = frame_dir
        self.frame_ext = frame_ext
        self.event_file = event_file
        self.event_h5f = None  # load h5 file in Dataset.__getitem__() to support num_workers > 1
        self.event_split = event_split
        self.target_class = target_class
        self.bbox_file = bbox_file
        self.visible_file = visible_file
        self.attribute_file = attribute_file
        self.fps = fps
        
        self.frame_list = self.load_frame()  # list of frame paths
        
        if self.frame_list is None and (self.event_file is None or not os.path.exists(self.event_file)):
            raise ValueError(f"No frame or event data found in {self.name}.")
        
        if resolution is None and self.frame_list is not None:
            # Determine the resolution of the sequence from the first frame.
            first_frame = read_img(self.frame_list[0])
            self.resolution = (first_frame.size[1], first_frame.size[0])
        elif isinstance(resolution, (tuple, list)):
            self.resolution = resolution
        else:
            raise ValueError("The resolution of the sequence is not specified.")
        self.bbox = self.load_bbox()  # bbox data
        self.is_visible = self.check_is_visible()
        
    def __len__(self):
        if self.frame_list is not None:
            return len(self.frame_list)
        else:
            return self.bbox.shape[0]
    
    def get_bbox(self, idx: Union[int, list]) -> BoundingBox:
        """For use in `__getitem__()`."""
        if isinstance(idx, list):
            if self.event_split in ['soe', 'tf_bp']:
                # Focus on the earliest bbox
                idx = idx[0]
            else:
                # Focus on the latest bbox
                # self.event_split in ['eoe', 'tf_fp', 'be']
                idx = idx[-1]
        return BoundingBox.wrap_like(self.bbox, self.bbox.data[idx])
    
    def get_frame(self, idx: Union[int, list]) -> Image:
        """For use in `__getitem__()`."""
        if self.frame_list is None:
            return None
        if isinstance(idx, list):
            if self.event_split in ['soe', 'tf_bp']:
                # Focus on the earliest frame
                idx = idx[0]
            else:
                # Focus on the latest frame
                # self.event_split in ['eoe', 'tf_fp', 'be']
                idx = idx[-1]
        data = read_img(self.frame_list[idx])
        return Image(data)
    
    def get_event(self, idx: Union[int, list]) -> Event:
        """For use in `__getitem__()`."""
        if self.event_file is None:
            return None

        if self.event_h5f is None:
            self.open_h5f()

        if isinstance(idx, int):
            idx = [idx]

        if self.event_split == 'be':
            idx = idx[-1:]  # only consider the last event segment, act like frame data
        
        event = []
        t_range = []
        for i in idx:
            t_range_i = tuple(self.event_h5f[f't_range/{self.event_split.upper()}'][i].tolist())
            t_range.append(t_range_i)
            event_i = self.get_event_slice(t_range_i)
            if event_i is None:
                continue
            event.append(event_i)
        if len(event) == 0:
            event = torch.zeros(0, 4, dtype=torch.int32)
        else:
            event = torch.cat(event, dim=0)
        t_range = (t_range[0][0], t_range[-1][1])
        return Event(event, spatial_size=self.resolution, t_range=t_range)
    
    def open_h5f(self):
        if self.event_h5f is None:
            # Lazily load
            self.event_h5f = h5py.File(self.event_file, 'r')
            self.t_offset = self.event_h5f['t_offset'][()]  # us, if need use absolute timestamp, add t_offset to the timestamp
    
    def close_h5f(self):
        if self.event_h5f is not None:
            self.event_h5f.close()
            self.event_h5f = None

    def get_event_slice(self, t_range: Tuple[int, int]):
        """
        Args:
            t_range: (start_time_us, end_time_us)
        """
        t_start_ms, t_end_ms = get_conservative_window_ms(t_range[0], t_range[1])
        t_start_ms = max(t_start_ms, 0)
        t_start_idx = self.ms2idx(t_start_ms)
        t_end_idx = self.ms2idx(t_end_ms)
        if t_start_idx is None or t_end_idx is None:
            return None
        
        time_us_conservative = torch.from_numpy(self.event_h5f['events/t'][t_start_idx:t_end_idx])
        idx_start_offset, idx_end_offset = get_time_indices_offsets(time_us_conservative, t_range[0], t_range[1])
        idx_start = t_start_idx + idx_start_offset
        idx_end = t_start_idx + idx_end_offset

        # get event slice
        ts = time_us_conservative[idx_start_offset:idx_end_offset]
        xs = torch.from_numpy(self.event_h5f['events/x'][idx_start:idx_end])
        ys = torch.from_numpy(self.event_h5f['events/y'][idx_start:idx_end])
        ps = torch.from_numpy(self.event_h5f['events/p'][idx_start:idx_end])
        events = torch.stack([xs, ys, ts, ps], dim=1)
        return events
    
    def get_all_events(self):
        if self.event_h5f is None:
            self.open_h5f()
        xs = torch.from_numpy(self.event_h5f['events/x'][:])
        ys = torch.from_numpy(self.event_h5f['events/y'][:])
        ts = torch.from_numpy(self.event_h5f['events/t'][:])
        ps = torch.from_numpy(self.event_h5f['events/p'][:])
        events = torch.stack([xs, ys, ts, ps], dim=1)
        return events

    def ms2idx(self, t_ms: int) -> int:
        if t_ms >= self.event_h5f['ms_to_idx'].size:
            return None
        return self.event_h5f['ms_to_idx'][t_ms]
    
    def info(self, idx: Union[int, list]) -> dict:
        """
        Used in tracking mode.
        If idx is an integer, return the information of the 'idx'-th frame ((0-based)).
        Otherwise, return the concatenated information of the frames in the list.
        """
        output = {}
        if isinstance(idx, list):
            if self.event_split in ['soe', 'tf_bp']:
                # Focus on the earliest bbox
                focus_idx = idx[0]
            else:
                # Focus on the latest bbox
                # self.event_split in ['eoe', 'tf_fp', 'be']
                focus_idx = idx[-1]
        else:
            focus_idx = idx
        output['bbox'] = self.get_bbox(focus_idx)
        output['img'] = self.get_frame(focus_idx)
        output['event'] = self.get_event(idx)
        output['focus_idx'] = focus_idx
        return output
    
    def load_frame(self) -> list[str]:
        if self.frame_dir:
            if isinstance(self.frame_ext, list):
                for ext in self.frame_ext:
                    frame = sorted(glob(os.path.join(self.frame_dir, "*.{}".format(ext))))
                    if len(frame) > 0:
                        break
            else:
                frame = sorted(glob(os.path.join(self.frame_dir, "*.{}".format(self.frame_ext))))
            if len(frame) == 0:
                frame = None
        else:
            frame = None
        return frame
    
    def load_bbox(self) -> BoundingBox:
        if self.bbox_file:
            data = read_txt(self.bbox_file, delimiter=[',', ' ', '\t'])
            bbox = BoundingBox(data, format=BoundingBoxFormat.XYWH, spatial_size=self.resolution)
        else:
            bbox = None
        return bbox
    
    def check_is_visible(self) -> torch.Tensor:
        if self.visible_file:
            is_visible = read_txt(self.visible_file, delimiter=[',', ' ', '\t']).to(torch.bool).squeeze(1)
        else:
            if self.bbox is not None:
                is_visible = self.bbox.is_visible()
            else:
                is_visible = None
        return is_visible
    
    def load_attribute(self) -> torch.Tensor: 
        pass
    
    def __repr__(self):
        return "{name} ({dataset}) len={len} resolution={resolution} FPS={fps}"\
            .format(dataset=self.dataset, name=self.name, len=len(self), resolution=self.resolution, fps=self.fps)


class SequenceList(list):
    """List of sequences. 
    
    Supports:
        - The addition operator to concatenate sequence lists.
        - The index operator to get a sequence by its name or index.
    """
    def __getitem__(self, item):
        if isinstance(item, str):
            for seq in self:
                if seq.name == item:
                    return seq
            raise IndexError(f'Sequence {item} not in the list.')
        elif isinstance(item, int):
            return super(SequenceList, self).__getitem__(item)
        elif isinstance(item, (tuple, list)):
            return SequenceList([self.__getitem__(i) for i in item])
        else:
            return SequenceList(super(SequenceList, self).__getitem__(item))
    
    def __add__(self, other):
        return SequenceList(super(SequenceList, self).__add__(other))
    
    def __repr__(self) -> str:
        repr = ", ".join(f"{seq}" for seq in self)
        return f"SequenceList[{repr}]"


def get_conservative_window_ms(ts_start_us: int, ts_end_us: int) -> Tuple[int, int]:
    """Compute a conservative time window of time with millisecond resolution.
    """
    assert ts_end_us >= ts_start_us
    window_start_ms = math.floor(ts_start_us/1000)
    window_end_ms = math.ceil(ts_end_us/1000)
    return window_start_ms, window_end_ms


def get_time_indices_offsets(time_us: torch.Tensor, t_start_us: int, t_end_us: int):
    """Get the indices and offsets of the time in the time_us tensor.

    time_us[idx_start-1] < t_start_us
    time_us[idx_start] >= t_start_us
    time_us[idx_end] < t_end_us
    time_us[idx_end+1] >= t_end_us
    """
    if len(time_us) == 0:
        # array[0:0] for empty event slice
        return 0, 0
    if time_us[-1] < t_start_us or time_us[0] > t_end_us:
        # array[0:0] for empty event slice
        return 0, 0
    idx_start, idx_end = torch.searchsorted(time_us, torch.tensor([t_start_us, t_end_us]), side='left')
    return idx_start, idx_end
