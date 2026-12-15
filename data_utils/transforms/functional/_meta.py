import math
import torch
import random
import numpy as np
import torch.nn as nn
import torchvision.transforms.functional as tvf
from torchvision._utils import sequence_to_str
from torchvision.transforms import InterpolationMode
from typing import List, Dict, Optional, Tuple, Union, Sequence, Any

from data_utils.datapoints import Image, BoundingBox, BoundingBoxFormat, Event


##########################################################
####################### event data #######################
##########################################################

def _split_event_t(ts: torch.Tensor, t_range_tensor: torch.Tensor, lengths: List, t_landmark_side: str, tbin: int):
    """Split each event segment in stacked events into `tbin` intervals along temporal dimension uniformly."""
    device = ts.device
    num_seg = t_range_tensor.shape[0]
    split_t_landmarks = torch.cat([t_range_tensor[i, 0] + (t_range_tensor[i, 1] - t_range_tensor[i, 0]) * torch.arange(1, tbin, dtype=torch.float64, device=device) / tbin 
                             for i in range(num_seg)]).view(num_seg, tbin - 1)
    
    split_ind_t = torch.searchsorted(ts, split_t_landmarks, right=True if t_landmark_side=='right' else False)
    start_end_id = torch.tensor([0,] + lengths).to(device).cumsum(dim=0)
    split_ind_t = torch.cat([start_end_id[:-1].view(-1, 1), split_ind_t, start_end_id[1:].view(-1, 1)], dim=1)

    if hasattr(torch, 'tensor_split'):
        ini_t_split_list = torch.tensor_split(ts.cpu(), split_ind_t.view(-1).cpu(), dim=0)
    else:
        ini_t_split_list = np.split(ts.cpu(), split_ind_t.view(-1).cpu(), axis=0)
    invalid_id = list(range(0, len(ini_t_split_list), tbin+1))
    t_split_list = [ini_t_split_list[i] for i in range(len(ini_t_split_list)) if i not in invalid_id]
    
    # get the time bin indices for each event
    split_len = [len(e) for e in t_split_list]
    t_bins_id = torch.repeat_interleave(torch.arange(tbin, device=device).repeat(num_seg), 
                                        torch.tensor(split_len, device=device))
    assert len(t_bins_id) == len(ts), "The number of time bins is not equal to the number of events."

    t_landmarks = torch.cat([t_range_tensor[:, 0].view(-1, 1), split_t_landmarks, t_range_tensor[:, 1].view(-1, 1)], dim=1)
    
    return t_split_list, t_bins_id, t_landmarks, split_len


def _interpret_measurement(event: torch.Tensor, 
                           measurement: Dict[str, Union[int, List[int], List[List[int]], None]], 
                           ts_min: torch.Tensor, 
                           ts_max: torch.Tensor):
    """Interpret measurement method and return measurement values and base values in the event field.
    
    Args:
        measurement (dict): Measurement method in the event field, support 'count', 'polarity', and 'timestamp':
            - {'count': int}: used for 'count' measurement, such as {'count': 1} 
                where the measurement of an event is 1.
            - {'polarity': Union[List[int], List[List[int]]]}: used for 'polarity' 
                measurement, such as:
                    - {'polarity': [-1, 1]} where 
                        - -1 is for negative events, 
                        - 1  is for positive events.
                The following measurements are only applicable to the **latest events** in each bin, 
                and if not filtered in advance, the final results may be wrong:
                    - {'polarity': [0, 127, 255]} where 
                        - 0   is for negative events, 
                        - 127 is for base value, 
                        - 255 is for positive events.
                    - {'polarity': [[0, 0, 255], [255, 255, 255], [255, 0, 0]]} where 
                        - RGB=[0,   0,   255] is for negative events, 
                        - RGB=[255, 255, 255] is for base value, 
                        - RGB=[255, 0,   0  ] is for positive events.
            - {'timestamp': None}: used for 'timestamp' measurement, where the measurement 
                is the timestamp of the event.
    """
    device = event.device
    dtype = torch.float32
    
    base_val = torch.tensor([0], dtype=dtype, device=device)
    if 'count' in measurement:
        meas_val = torch.ones(event.shape[0], 1, dtype=dtype, device=device) * measurement['count']
    
    elif 'polarity' in measurement:
        meas_val = event[:, -1].clone().unsqueeze(-1)
        if len(measurement['polarity']) == 2 and not isinstance(measurement['polarity'][0], List):
            meas_val = torch.where(meas_val==0, measurement['polarity'][0], measurement['polarity'][1])
        
        elif len(measurement['polarity']) == 3 and not isinstance(measurement['polarity'][0], List):
            base_val = torch.tensor([measurement['polarity'][1]], dtype=dtype, device=device)
            meas_val = torch.where(meas_val==0, measurement['polarity'][0], measurement['polarity'][2])
        
        elif len(measurement['polarity']) == 3 and isinstance(measurement['polarity'][0], List):
            base_val = torch.tensor(measurement['polarity'][1], dtype=dtype, device=device)
            meas_val = torch.where(meas_val==0, 
                                   torch.tensor(measurement['polarity'][0], dtype=dtype, device=device), 
                                   torch.tensor(measurement['polarity'][2], dtype=dtype, device=device))

    elif 'timestamp' in measurement:
        # use normalized timestamp to avoid overflow
        except_id = (ts_min != ts_max)
        meas_val = torch.ones(event.shape[0], dtype=dtype, device=device)
        meas_val[except_id] = ((event[except_id, -2] - ts_min[except_id]) / (ts_max[except_id] - ts_min[except_id]))
        meas_val = meas_val.unsqueeze(-1)
    
    return meas_val, base_val


class ConstantKernel(nn.Module):
    """
    Input:
        normed_delta_t (Tensor): The normalized time differences.
    
    Shape:
        - Input: (*), where `*` means any number of dimensions.
        - Output: (*), same shape as the input.
    """
    def forward(self, normed_delta_t: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(normed_delta_t)
        output = output.masked_fill((normed_delta_t >= 0) & (normed_delta_t <= 1), 1)
        return output


class ExponentialKernel(nn.Module):
    """
    Input:
        normed_delta_t (Tensor): The normalized time differences.
    
    Shape:
        - Input: (*), where `*` means any number of dimensions.
        - Output: (*), same shape as the input.
    """
    def forward(self, normed_delta_t: torch.Tensor) -> torch.Tensor:
        output = torch.exp(math.log(2) * (1 - normed_delta_t)) - 1
        output = output.masked_fill((normed_delta_t < 0) | (normed_delta_t > 1), 0)
        return output


class LinearKernel(nn.Module):
    """
    Input:
        normed_delta_t (Tensor): The normalized time differences.
    
    Shape:
        - Input: (*), where `*` means any number of dimensions.
        - Output: (*), same shape as the input.
    """
    def forward(self, normed_delta_t: torch.Tensor) -> torch.Tensor:
        output = 1 - normed_delta_t
        output = output.masked_fill((normed_delta_t < 0) | (normed_delta_t > 1), 0)
        return output


class TrilinearKernel(nn.Module):
    """
    Input:
        normed_delta_t (Tensor): The normalized time differences.
    
    Shape:
        - Input: (*), where `*` means any number of dimensions.
        - Output: (*), same shape as the input.
    """
    def forward(self, normed_delta_t: torch.Tensor) -> torch.Tensor:
        output = 1 - normed_delta_t.abs()
        output = output.masked_fill((normed_delta_t < -1) | (normed_delta_t > 1), 0)
        return output



def _interpret_kernel(
        ts: torch.Tensor, 
        kernel: nn.Module, 
        t_landmarks: torch.Tensor, 
        lengths: List, 
        t_landmark_side: str = 'right', 
        t_const: str = 'bin', 
):
    """Interpret kernel values for each event.

    Args:
        kernel (nn.Module): kernel value for event field.
            - constant: constant kernel, the output is always 1
            - exp: exponential kernel
            - linear: linear kernel
        t_landmarks (torch.tensor, optional): Temporal landmarks for calculating delta time.
            Only events happened between temporal landmarks will be considered.
        t_landmark_side (str, optional): Consider events that occur between time landmarks `b` and `b+1`, if
            - 'right': calculating the delta time with the `b+1` landmark as the reference point.
            - 'left': calculating the delta time with the `b` landmark as the reference point.
        t_const (str, optional): The time constant for calculating kernel values.
            - 'bin': the time constant is the time interval between two adjacent time bins.
            - 'whole': the time constant is the time interval between the first and last event or the temporal range `event_t_range`.
    """
    device = ts.device
    dtype = torch.float32

    # other cases
    if t_landmark_side == 'right':
        delta_t = t_landmarks[:, 1:].repeat_interleave(torch.tensor(lengths).to(device), dim=0) - ts.view(-1, 1)
    elif t_landmark_side == 'left':
        delta_t = ts.view(-1, 1) - t_landmarks[:, :-1].repeat_interleave(torch.tensor(lengths).to(device), dim=0)

    delta_t = delta_t.to(dtype=dtype)

    if t_const == 'bin':
        t_const_value = t_landmarks[:, 1:2] - t_landmarks[:, 0:1]
    elif t_const == 'whole':
        t_const_value = t_landmarks[:, -1:] - t_landmarks[:, 0:1]
    t_const_value[t_const_value == 0] = 1.
    t_const_value = t_const_value.repeat_interleave(torch.tensor(lengths).to(device), dim=0)
    
    normed_delta_t = (delta_t / t_const_value).to(dtype=dtype)  # (N_total, tbin)
    kernel_val = kernel(normed_delta_t)

    return kernel_val  # (N_total, tbin)


def limit_events_single(event: torch.Tensor, max_num: int = -1):
    """Limit the number of events to `max_num` without changing the order of events.
    
    Note that this function is only applicable to a single event segment.
    
    Args:
        events (torch.Tensor): Event data with shape (N, *).
        max_num (int): Maximum number of events to keep.
    
    Returns:
        torch.Tensor: Filtered events with shpae (N_filtered, *).
    """
    N = event.shape[0]
    if max_num > 0 and N > max_num:
        ids = torch.tensor(sorted(random.sample(range(N), max_num)), device=event.device)
        event = event[ids]
    return event


def norm_event_timestamp_single(event: torch.Tensor, t_range: Tuple[int, int] = None):
    """Normalize timestamps to [0, 1].
    
    Note that this function is only applicable to a single event segment.
    """
    if event.shape[0] == 0:
        return event
    device = event.device
    dtype = torch.float32
    
    if t_range is None:
        min_t = event[0, 2]
        max_t = event[-1, 2]
    else:
        min_t = t_range[0]
        max_t = t_range[1]
    
    if min_t == max_t:
        t_norm = torch.ones(event.shape[0], dtype=dtype, device=device)
    else:
        t_norm = (event[:, 2] - min_t) / (max_t - min_t)
    
    # remove abnormal timestamps
    if t_norm.min() < 0:
        retain_indices = t_norm >= 0
        output = event[retain_indices].to(dtype=dtype)
        t_norm = t_norm[retain_indices]
    else:
        output = event.to(dtype=dtype)
    
    output[:, 2] = t_norm
    
    return output


def regularize_events_single(event: torch.Tensor, spatial_size: Tuple, t_range: Tuple):
    """Make sure events are in the spatial range and temporal range.
    Make sure event timestamps are in ascending order.
    
    Note that this function is only applicable to a single event segment.
    """
    retain_indices = (event[:, -4] >= 0) & (event[:, -4] < spatial_size[1]) & \
                        (event[:, -3] >= 0) & (event[:, -3] < spatial_size[0]) & \
                        (event[:, -2] >= t_range[0]) & (event[:, -2] <= t_range[1])
    if retain_indices.all():
        output = event
    else:
        output = event[retain_indices]
    
    ts = output[:, -2]
    ascending = torch.all(ts[1:] >= ts[:-1], dim=0)
    if not ascending:
        ind = ts.argsort(dim=0)
        output = output[ind]
    
    return output


def jitter_events_single(event: torch.Tensor, spatial_size: Tuple, t_range: Tuple, jitter_num: Union[float, Tuple[float, float]]):
    """Jitter the events.
    
    Note that this function is only applicable to a single event segment.
    Args:
        jitter_num (Union[float, Tuple[float, float]]): How much to jitter the number of events. num_factor 
            is chosen uniformly from [max(0, 1 - jitter_num), 1 + jitter_num] or the given [min, max]. 
            Should be non negative numbers.
    """
    if jitter_num == 0:
        return event
    
    if isinstance(jitter_num, float):
        if jitter_num < 0:
            raise ValueError(f"The jitter_num should be non-negative. Got {jitter_num}")
        num_factor = random.uniform(max(0, 1 - jitter_num), 1 + jitter_num)
    elif isinstance(jitter_num, tuple):
        if len(jitter_num) != 2 or (jitter_num[0] < 0 or jitter_num[1] < 0) or (jitter_num[0] > jitter_num[1]):
            raise ValueError(f"The length of jitter_num should be 2 and the values should be non-negative. Got {jitter_num}")
        num_factor = random.uniform(jitter_num[0], jitter_num[1])
    
    N = event.shape[0]
    N_jitter = int(N * num_factor)
    
    if N_jitter == N:
        return event
    elif N_jitter < N:
        # Randomly select a subset of original events
        selected_indices = torch.tensor(sorted(random.sample(range(N), N_jitter)), device=event.device, dtype=torch.long)
        event = event[selected_indices]
    else:
        # Add random correlated noise events
        N_add = N_jitter - N
        event_noise_x = torch.randint(0, spatial_size[1], (N_add,), device=event.device)
        event_noise_y = torch.randint(0, spatial_size[0], (N_add,), device=event.device)
        event_noise_t = torch.randint(t_range[0], t_range[1], (N_add,), device=event.device)
        event_noise_p = torch.randint(0, 2, (N_add,), device=event.device)  # Note that the polarity is from {0, 1}
        event_noise = torch.stack([event_noise_x, event_noise_y, event_noise_t, event_noise_p], dim=-1).to(dtype=event.dtype)
        event = torch.cat([event, event_noise], dim=0)
        # Sort the events by timestamps
        ind = event[:, -2].argsort()
        event = event[ind]
    
    return event


def clear_events_single(event: torch.Tensor):
    """Clear the events.
    
    Note that this function is only applicable to a single event segment.
    Args:
        events (torch.Tensor): Event data with shape (N, *).
    
    Returns:
        events (torch.Tensor): Event data with shape (0, *).
    """
    shape = event.shape
    event = torch.tensor([]).view(0, *shape[1:]).to(event)
    return event


def uni_pos_event(event: torch.Tensor, ascending_t: bool = True):
    device = event.device
    dtype = event.dtype
    
    extra_n_dim = event.shape[-1] - 4
    
    N = event.shape[0]
    extra_id = event[:, :extra_n_dim].int()
    yx = event[:, [-3, -4]]
    idyx = torch.cat([extra_id, yx], dim=-1)  # each row means (id1, id2, ..., y, x)
    uni_id, inverse_id, uni_counts = torch.unique(idyx, return_inverse=True, return_counts=True, dim=0)
    
    K = uni_counts.max()
    # Record timestamps and polarity occurring at unique coordinates in a matrix and use -1 for padding
    t_mat = -torch.ones((len(uni_id), K), dtype=dtype, device=device)
    p_mat = -torch.ones((len(uni_id), K), dtype=dtype, device=device)
    
    if ascending_t:
        # the timestamps in t_mat's each row are sorted in ascending order
        tot_counts = uni_counts.cumsum(dim=0)
        shifts = torch.tensor([0, *tot_counts[:-1]], device=device)
        shifts = torch.repeat_interleave(shifts, uni_counts)
        tmp_id = torch.arange(N, device=device) - shifts
    else:
        # the timestamps in t_mat's each row are sorted in descending order
        tot_counts = uni_counts.flip(dims=(0,)).cumsum(dim=0).flip(dims=(0,))
        shifts = torch.tensor([*tot_counts[1:], 0], device=device)
        shifts = torch.repeat_interleave(shifts, uni_counts)
        tmp_id = torch.arange(N, device=device).flip(dims=(0,)) - shifts
    
    occur_ind = torch.zeros_like(tmp_id)
    inv_sorted_ind = inverse_id.argsort(stable=True)
    # inv_sorted_ind = inverse_id.argsort()
    occur_ind[inv_sorted_ind] = tmp_id
    
    t_mat[inverse_id, occur_ind] = event[:, -2]
    p_mat[inverse_id, occur_ind] = event[:, -1]
    
    output = torch.stack([t_mat, p_mat], dim=0)  # (2, N_uni, K)
    return output, uni_id, inverse_id


def get_latest_event_ids(event_ids: torch.LongTensor):
    """Get the latest event ids according to `event_ids`.
    
    Args:
        event_ids (torch.LongTensor): Event indices with shape (N,*) where each row 
            indicating [y, x] (or [tbin, y, x], [..., y, x]) of each event.
    Returns:
        torch.LongTensor: Filtered event indices.
    """
    uni_ind, inverse_ind_tmp, counts_tmp = torch.unique(event_ids,
                                                        return_inverse=True,
                                                        return_counts=True,
                                                        dim=0)
    inv_sorted = inverse_ind_tmp.argsort(stable=True)
    # inv_sorted = inverse_ind_tmp.argsort()
    tot_counts = counts_tmp.cumsum(dim=0) - 1
    latest_ind = inv_sorted[tot_counts]
    return latest_ind


def get_event_seg_fn(stacked_event: torch.Tensor, spatial_size: Tuple, t_range: Tuple, index: List[int]):
    """Get the event segments from the stacked event tensor according to the given index.
    
    Note that this function is only applicable to stacked events.
    """
    extra_n_dim = stacked_event.shape[-1] - 4
    if len(index) > extra_n_dim:
        raise ValueError(f"Out of index range {index}")
    
    output = stacked_event
    for i in index:
        ids = output[:, 0] == i
        output = output[ids, 1:]
        spatial_size, t_range = spatial_size[i], t_range[i]
    
    return output, spatial_size, t_range


def squeeze_event_seg_fn(event: torch.Tensor, spatial_size: Tuple, t_range: Tuple):
    extra_n_dim = event.shape[-1] - 4
    if extra_n_dim == 0:
        # no extra columns
        return event, spatial_size, t_range
    
    extra_size = tuple(torch.tensor(spatial_size).shape[:-1])
    select_cols = [i != 1 for i in extra_size]
    if all(select_cols):
        return event, spatial_size, t_range
    else:
        select_cols = select_cols + [True,] * 4
        output = event[:, select_cols]
        convert_to_tuple = lambda x: tuple(map(lambda y: tuple(y) if isinstance(y, Sequence) else y, x.squeeze().tolist()))
        spatial_size = convert_to_tuple(torch.tensor(spatial_size))
        t_range = convert_to_tuple(torch.tensor(t_range))
        return output, spatial_size, t_range


def unstack_event_tensor_fn(stacked_event: torch.Tensor, spatial_size: Tuple, t_range: Tuple):
    """Convert the stacked event segments to a list of event segments.
    """
    device = stacked_event.device
    spatial_size_tensor = torch.tensor(spatial_size).view(-1, 2).to(device)
    
    extra_n_dim = stacked_event.shape[-1] - 4
    if extra_n_dim == 0:
        lengths = [stacked_event.shape[0]]
        if t_range is None:
            t_range_tensor = torch.tensor([[stacked_event[0, -2].item(), stacked_event[-1, -2].item() \
                                            if lengths[0] > 1 else stacked_event[-1, -2].item() + 1]]).to(device) \
                if lengths[0] > 0 else torch.tensor([[0, 1]]).to(device)  # at least two events to determine the temporal range
        else:
            t_range_tensor = torch.tensor(t_range).view(1, 2).to(device)
        
        return [stacked_event], spatial_size_tensor, t_range_tensor, lengths
    
    extra_size = tuple(torch.tensor(spatial_size).shape[:-1])
    extra_id = stacked_event[:, :extra_n_dim].int()
    uni_id, inverse_id, uni_counts = torch.unique(extra_id, return_inverse=True, return_counts=True, dim=0)
    
    full_id = torch.cartesian_prod(*[torch.arange(d) for d in extra_size]).int().to(device)
    lengths = [uni_counts[(uni_id == full_id[i]).all(dim=-1)].item() if (uni_id == full_id[i]).all(dim=-1).any() \
        else 0 for i in range(full_id.shape[0])]
    
    range_from_lengths = torch.cumsum(torch.tensor([0] + lengths), dim=0)
    if t_range is None:
        t_range_tensor = torch.tensor([[stacked_event[range_from_lengths[i], -2].item(), 
                                        stacked_event[range_from_lengths[i+1]-1, -2].item() if lengths[i] > 1 else stacked_event[range_from_lengths[i+1]-1, -2].item() + 1] 
                                       if lengths[i] > 0 else [0, 1]  # at least two events to determine the temporal range
                                       for i in range(len(lengths))]).to(device)
    else:
        t_range_tensor = torch.tensor(t_range).view(-1, 2).to(device)
    event_tensor_list = [stacked_event[range_from_lengths[i]:range_from_lengths[i+1], extra_n_dim:].clone().detach() for i in range(len(lengths))]
    
    return event_tensor_list, spatial_size_tensor, t_range_tensor, lengths


def event_field(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    measurement: Dict[str, Union[int, List[int], List[List[int]], None]], 
    kernel: nn.Module = ConstantKernel(), 
    tbin: int = 1, 
    keep_latest: bool = False, 
    t_landmark_side: str = 'right', 
    event_t_range: Tuple[int, int] = None, 
    t_const: str = 'bin'
):
    """Turn event data to specified voxel-based data.
    Args:
        event (torch.Tensor): 'ids,x,y,t,p' format with raw timestamps. 
        spatial_size (Tuple[int, int): Height and width.
        measurement (dict): Measurement method in the event field, support 'count', 'polarity', and 'timestamp'.
            Refer to the `_interpret_measurement` function for more detailed information.
        kernel (nn.Module, optional): kernel value for event field.
            Refer to the `_interpret_kernel` function for more detailed information.
        tbin (int, optional): Number of time intervals (uniform discretized time dimension).
        keep_latest (bool, optional): Whether to keep the latest event in the same pixel in each bin.
        t_landmark_side (str, optional): Consider events that occur between time landmarks `b` and `b+1`, 
            - 'right': calculating the kernel value with the `b+1` landmark as the reference point.
            - 'left': calculating the kernel value with the `b` landmark as the reference point.
        event_t_range (Tuple[int, int], optional): The temporal range of the event.
        t_const (str, optional): The time constant for calculating kernel values.
            - 'bin': the time constant is the time interval between two adjacent time bins.
            - 'whole': the time constant is the time interval between the first and last event or the temporal range `event_t_range`.
            When tbin=1, the time constant is same for 'bin' and 'whole'.
        
    Returns:
        ef (torch.Tensor): Event field with shape (..., tbin, 2, C, h, w).
        base_val (torch.Tensor): Base value with shape (C,).
    """
    device = event.device
    
    spatial_size_tensor = torch.tensor(spatial_size).view(-1, 2)
    max_spatial_size = spatial_size_tensor.max(dim=0).values
    
    extra_n_dim = event.shape[-1] - 4
    if extra_n_dim == 0:
        extra_size = ()
    else:
        extra_size = tuple(torch.tensor(spatial_size).shape[:-1])
    
    event_tensor_list, spatial_size_tensor, t_range_tensor, lengths = unstack_event_tensor_fn(event, spatial_size, event_t_range)
    
    # shift timestamps for batched processing
    ts = event[:, -2]
    ts_min = torch.repeat_interleave(t_range_tensor[:, 0], torch.tensor(lengths).to(t_range_tensor.device))
    ts_max = torch.repeat_interleave(t_range_tensor[:, 1], torch.tensor(lengths).to(t_range_tensor.device))
    shifted_ts = ts - ts_min
    shifted_t_range_tensor = t_range_tensor - t_range_tensor[:, 0:1]
    
    t_range_shift = torch.cat([torch.tensor([0]).to(t_range_tensor), shifted_t_range_tensor[:-1, 1]])
    t_range_shift = torch.cumsum(t_range_shift, dim=0)
    t_max_shift = torch.repeat_interleave(t_range_shift, torch.tensor(lengths).to(t_range_tensor.device))
    shifted_ts = shifted_ts + t_max_shift
    shifted_t_range_tensor = shifted_t_range_tensor + t_range_shift.view(-1, 1)
    ascending = (shifted_ts[1:] >= shifted_ts[:-1]).all()
    if not ascending:
        raise ValueError("The timestamps are not sorted in ascending order.")
    
    # uniformly discretize time dimension into tbin intervals
    shifted_t_split_list, t_bins_id, shifted_t_landmarks, split_len = _split_event_t(shifted_ts, shifted_t_range_tensor, lengths, t_landmark_side, tbin)
    
    # get measurement values and base values
    meas_val, base_val = _interpret_measurement(event, measurement, ts_min, ts_max)  # meas_val: (N_total, C), base_val: (C,)
    
    # get kernel values for each event
    kernel_val = _interpret_kernel(shifted_ts, kernel, shifted_t_landmarks, lengths, t_landmark_side, t_const)  # kernel_val: (N_total, tbin)
    
    # get responses from each event
    responses = meas_val.unsqueeze(1) * kernel_val.unsqueeze(-1)  # (N_total, tbin, C)
    
    if keep_latest:
        # Only keep the latest event at each pixel in each bin.
        extra_id = event[:, :extra_n_dim].int()
        yx = event[:, [-3, -4]].int()
        idtyx = torch.cat([extra_id, t_bins_id.view(-1, 1), yx], dim=-1)
        latest_ind = get_latest_event_ids(idtyx)
        
        event = event[latest_ind]
        kernel_val = kernel_val[latest_ind]
        responses = responses[latest_ind]
        
    # get unique coordinates and indices
    extra_id = event[:, :extra_n_dim].int()
    pyx = event[:, [-1, -3, -4]].int()
    uni_id, inverse_ind = torch.unique(torch.cat([extra_id, pyx], dim=-1), return_inverse=True, dim=0)
    
    # aggregate responses in the same specific coordinates
    N_uni = uni_id.shape[0]
    if N_uni == 0:
        uni_id = uni_id.view(0, extra_n_dim + 3)
    agg_val = torch.zeros((N_uni, tbin, base_val.shape[0]), device=device)  # (N, tbin, C)
    agg_val.index_add_(dim=0, index=inverse_ind, source=responses)
    
    if base_val.bool().any():
        # avoid the zero-response region is treated as the no-event region, resulting in being overwritten by the base value
        event_mask = torch.zeros((N_uni, tbin), dtype=torch.bool, device=device)  # (N, tbin)
        event_mask.index_add_(dim=0, index=inverse_ind, source=kernel_val.bool())
        no_event_mask = (event_mask == False)
        agg_val[no_event_mask, :] = base_val
    
    # draw value into the event field
    output = base_val.view(*([1,] * (len(extra_size) + 4)), -1).repeat(*extra_size, 2, *max_spatial_size, tbin, 1)  # (..., 2, h, w, tbin, C)
    uni_coords = uni_id.long().unbind(dim=-1)  # each row means (id1, id2, ..., p, y, x)
    output[uni_coords] = agg_val
    output = output.permute(*range(len(extra_size)), -2, -5, -1, -4, -3)  # shape (..., tbin, 2, C, h, w)
    
    return output, base_val


def _resize_tensor(tensor: torch.Tensor, size: List[int]):
    shape = tensor.shape
    tensor = tvf.resize(tensor.view(-1, *shape[-3:]), size=size, interpolation=InterpolationMode.BILINEAR, antialias=True)
    tensor = tensor.view(*shape[:-3], *tensor.shape[-3:])
    return tensor


def restore_event_field(
    event_field: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
):
    uni_spatial_size = torch.unique(torch.tensor(spatial_size).view(-1, 2), dim=0)
    num_uni_spatial_size = uni_spatial_size.shape[0]
    
    if num_uni_spatial_size > 1 and target_size is None:
        raise ValueError(f"The target size should be specified when the spatial size is not uniform: {spatial_size_tensor}.")
    
    # here requires event_field dimension is (..., tbin*2, c, h, w)
    extra_dim = event_field.shape[:-4]
    structure_dim = event_field.shape[-4:]
    
    event_field = event_field.view(-1, *structure_dim)
    if num_uni_spatial_size == 1:
        if target_size is not None:
            event_field = _resize_tensor(event_field, target_size)
    else:
        spatial_size_tensor = torch.tensor(spatial_size).view(-1, 2)
        num_spatial_size = spatial_size_tensor.shape[0]
        event_field_with_different_size = [event_field[i, ..., :spatial_size_tensor[i, 0], :spatial_size_tensor[i, 1]] for i in range(num_spatial_size)]
        oevent_field_resized = [_resize_tensor(out, target_size) for out in event_field_with_different_size]
        event_field = torch.stack(oevent_field_resized, dim=0)
    event_field = event_field.view(*extra_dim, *event_field.shape[-4:])
    
    return event_field


def _fuse_polarity(event_field: torch.Tensor, base_val: torch.Tensor):
    """Fuse positive and negative events into one channel.
    If use `sum()` to fuse, the base value will be added twice.
    Work for the event field with base_val != 0 and keep_latest=True.
    
    Args:
        event_field (torch.Tensor): Event field with shape (..., tbin, 2, C, h, w).
        base_val (torch.Tensor): Base value with shape (C,).
        
    Returns:
        torch.Tensor: Event field with shape (..., tbin, C, h, w).
    """
    extra_size = event_field.shape[:-5]
    extra_n_dim = len(extra_size)
    e_field = event_field.permute(*range(extra_n_dim), -5, -4, -2, -1, -3)  # (..., tbin, 2, C, h, w) -> (..., tbin, 2, h, w, C)
    neg_e_field, pos_e_field = e_field.unbind(dim=-4)
    
    neg_pos_mask = torch.all(e_field != base_val, dim=-1)  # (..., tbin, 2, h, w)
    neg_mask, pos_mask = neg_pos_mask.unbind(dim=-3)
    
    target_field = base_val.view(*([1,] * (extra_n_dim + 3)), -1).repeat(*extra_size, e_field.shape[-5], *e_field.shape[-3:-1], 1)  # (..., tbin, h, w, C)
    target_field[neg_mask, :] = neg_e_field[neg_mask, :]
    target_field[pos_mask, :] = pos_e_field[pos_mask, :]
    
    target_field = target_field.permute(*range(extra_n_dim), -4, -1, -3, -2)  # (..., tbin, C, h, w)
    
    return target_field


def event_vis_frame(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    event_t_range: Optional[Tuple[int, int]], 
    tbin: int = 1, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    """For visualization purpose."""
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"polarity": [[30, 30, 220], [255, 255, 255], [220, 30, 30]]}, 
        tbin=tbin, 
        keep_latest=True, 
        t_landmark_side=t_landmark_side, 
        event_t_range=event_t_range, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 3, h, w)
    
    output = _fuse_polarity(output, base_val)  # shape (..., 1, 3, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 3, h, w)
    return output


def event_frame(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int],
    target_size: Tuple[int, int], 
    tbin: int = 1,
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"polarity": [-1, 1]}, 
        tbin=tbin, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 1, h, w)
    
    output = output.sum(dim=-4)  # shape (..., 1, 1, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 1, h, w)
    
    return output


def event_count_image(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    tbin: int = 1,
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"count": 1}, 
        tbin=tbin, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 1, h, w)
    
    output = output.flatten(-4, -3)  # shape (..., 1, 2, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 2, h, w)
    
    return output


def event_timestamp_image(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    event_t_range: Optional[Tuple[int, int]], 
    tbin: int = 1, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"timestamp": None}, 
        tbin=tbin, 
        t_landmark_side=t_landmark_side, 
        event_t_range=event_t_range, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 1, h, w)
    
    output = output.flatten(-4, -3)  # shape (..., 1, 2, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 2, h, w)
    
    return output


def event_simplified_timesurface(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    tbin: int = 1, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"count": 1}, 
        kernel=ExponentialKernel(), 
        tbin=tbin,
        keep_latest=False, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 1, h, w)
    
    output = output.flatten(-4, -3)  # shape (..., 1, 2, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 2, h, w)
    
    return output


def event_TSLTD(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    tbin: int = 1, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"count": 255}, 
        kernel=LinearKernel(), 
        tbin=tbin,
        keep_latest=True, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 1, 2, 1, h, w)
    
    output = output.flatten(-4, -3)  # shape (..., 1, 2, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-4)  # shape (..., 2, h, w)

    return output


def event_voxel(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int],
    target_size: Tuple[int, int], 
    tbin: int = 9, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"polarity": [-1, 1]}, 
        kernel=TrilinearKernel(), 
        tbin=tbin, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 9, 2, 1, h, w)
    
    output = output.sum(dim=-4)  # shape (..., 9, 1, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-3)  # shape (..., 9, h, w)
    
    return output


def event_aggregation(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    event_t_range: Optional[Tuple[int, int]], 
    tbin: int = 3, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"polarity": [255, 127, 0]}, 
        tbin=tbin, 
        keep_latest=True, 
        t_landmark_side=t_landmark_side, 
        event_t_range=event_t_range, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 3, 2, 1, h, w)
    
    output = _fuse_polarity(output, base_val)  # shape (..., 3, 1, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.squeeze(-3)  # shape (..., 3, h, w)
    
    return output


def event_EST_t(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    target_size: Tuple[int, int], 
    kernel: str, 
    tbin: int = 9, 
    t_landmark_side: str = 'right', 
    format4d: bool = False, 
):
    """A method used in EST using timestamps as measurements.

    Args:
        kernel (str, optional): 'constant', 'exp' , 'linear' or 'trilinear'
    """
    if kernel == 'constant':
        kernel = ConstantKernel()
    elif kernel == 'exp':
        kernel = ExponentialKernel()
    elif kernel == 'linear':
        kernel = LinearKernel()
    elif kernel == 'trilinear':
        kernel = TrilinearKernel()
    
    output, base_val = event_field(
        event, 
        spatial_size, 
        measurement={"timestamp": None}, 
        kernel=kernel, 
        tbin=tbin, 
        t_landmark_side=t_landmark_side, 
    )  # shape (..., tbin, 2, C, h, w) = (..., 9, 2, 1, h, w)
    
    output = output.flatten(-4, -3)  # shape (..., 9, 2, h, w)
    output = restore_event_field(output, spatial_size, target_size)
    if not format4d:
        output = output.flatten(-4, -3)  # shape (..., 18, h, w)
    
    return output


##########################################################
###################### Bounding Box ######################
##########################################################

def box_xyxy_to_xywh(x: torch.Tensor):
    x = x.clone()
    x[..., 2:] -= x[..., :2]
    return x


def box_xyxy_to_cxcywh(x: torch.Tensor):
    x = x.clone()
    # (x2 - x1) = width, same for height
    x[..., 2:].sub_(x[..., :2])
    # (x1 * 2 + width) / 2 = x1 + width / 2 = x1 + (x2-x1)/2 = (x1 + x2)/2 = cx, same for cy
    x[..., :2].mul_(2).add_(x[..., 2:]).div_(2, rounding_mode=None if x.is_floating_point() else "floor")
    return x


def box_xywh_to_xyxy(x: torch.Tensor):
    x = x.clone()
    x[..., 2:] += x[..., :2]
    return x


def box_xywh_to_cxcywh(x: torch.Tensor):
    x = x.clone()
    # (x1 * 2 + width) / 2 = x1 + width / 2 = cx, same for cy
    x[..., :2].mul_(2).add_(x[..., 2:]).div_(2, rounding_mode=None if x.is_floating_point() else "floor")
    return x


def box_cxcywh_to_xyxy(x: torch.Tensor):
    x = x.clone()
    half_wh = x[..., 2:].div(2, rounding_mode=None if x.is_floating_point() else "floor")
    # (cx - width / 2) = x1, same for y1
    x[..., :2].sub_(half_wh)
    # (x1 + width) = x2, same for y2
    x[..., 2:].add_(x[..., :2])
    return x


def box_cxcywh_to_xywh(x: torch.Tensor):
    x = x.clone()
    half_wh = x[..., 2:].div(2, rounding_mode=None if x.is_floating_point() else "floor")
    # (cx - width / 2) = x1, same for y1
    x[..., :2].sub_(half_wh)
    return x


def convert_format_bounding_box(
    bounding_box: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    old_format: BoundingBoxFormat, 
    new_format: BoundingBoxFormat, 
):
    if isinstance(old_format, str):
        old_format = BoundingBoxFormat[old_format.upper()]
        
    if isinstance(new_format, str):
        new_format = BoundingBoxFormat[new_format.upper()]
    
    if new_format == old_format:
        return bounding_box
    
    format_converter = {
            ("XYXY", "XYWH"): box_xyxy_to_xywh, 
            ("XYXY", "CXCYWH"): box_xyxy_to_cxcywh, 
            ("XYWH", "XYXY"): box_xywh_to_xyxy, 
            ("XYWH", "CXCYWH"): box_xywh_to_cxcywh, 
            ("CXCYWH", "XYXY"): box_cxcywh_to_xyxy, 
            ("CXCYWH", "XYWH"): box_cxcywh_to_xywh, 
            ("XYXY", "XYXY"): lambda x: x, 
            ("XYWH", "XYWH"): lambda x: x, 
            ("CXCYWH", "CXCYWH"): lambda x: x, 
        }
    
    source_format = old_format.name.replace("_NORM", "")
    target_format = new_format.name.replace("_NORM", "")
    fc = format_converter.get((source_format, target_format), None)
    
    if fc is None:
        raise NotImplementedError(f"Unsupported conversion from {source_format} to {target_format}.")
    
    bounding_box = fc(bounding_box)
    
    has_normed = True if "NORM" in old_format.name else False
    need_norm = True if "NORM" in new_format.name else False
    if has_normed and not need_norm:
        bounding_box = bounding_box * torch.tensor([spatial_size[1], spatial_size[0], 
                                                    spatial_size[1], spatial_size[0]], 
                                                   dtype=bounding_box.dtype, device=bounding_box.device)
    elif not has_normed and need_norm:
        bounding_box = bounding_box / torch.tensor([spatial_size[1], spatial_size[0], 
                                                    spatial_size[1], spatial_size[0]], 
                                                   dtype=bounding_box.dtype, device=bounding_box.device)
    return bounding_box


def clamp_bounding_box(
    bounding_box: torch.Tensor, 
    format: BoundingBoxFormat, 
    spatial_size: Tuple[int, int], 
):
    in_dtype = bounding_box.dtype
    bounding_box = bounding_box.clone() if bounding_box.is_floating_point() else bounding_box.float()
    
    xyxy_boxes = convert_format_bounding_box(
        bounding_box, 
        spatial_size=spatial_size, 
        old_format=format, 
        new_format=BoundingBoxFormat.XYXY, 
    )
    xyxy_boxes[..., 0::2].clamp_(min=0, max=spatial_size[1])
    xyxy_boxes[..., 1::2].clamp_(min=0, max=spatial_size[0])
    out_boxes = convert_format_bounding_box(
        xyxy_boxes, 
        spatial_size=spatial_size, 
        old_format=BoundingBoxFormat.XYXY, 
        new_format=format, 
    )
    return out_boxes.to(in_dtype)


def is_valid_bounding_box(
    bounding_box: torch.Tensor,
    format: BoundingBoxFormat,
    spatial_size: Tuple[int, int],
):
    """The bbox's height and width should be positive."""
    xywh_boxes = convert_format_bounding_box(
        bounding_box, 
        spatial_size=spatial_size, 
        old_format=format, 
        new_format=BoundingBoxFormat.XYWH, 
    )
    valid = (xywh_boxes[..., 2] > 0) & (xywh_boxes[..., 3] > 0)
    return valid


def is_visible_bounding_box(
    bounding_box: torch.Tensor, 
    format: BoundingBoxFormat, 
    spatial_size: Tuple[int, int], 
):
    """The bbox should partially be within the image. 
    
    Returns:
        torch.Tensor(dtype=torch.bool): A boolean tensor indicating if the bbox is partially within the image.
    """
    
    # Condition 1: the width and height should be greater than 0
    c1 = is_valid_bounding_box(bounding_box, format, spatial_size)
    
    xyxy_boxes = convert_format_bounding_box(
        bounding_box, 
        spatial_size=spatial_size, 
        old_format=format, 
        new_format=BoundingBoxFormat.XYXY, 
    )
    
    # Condition 2: the bbox should be in the image (not out of view)
    c2 = (xyxy_boxes[..., 0] < spatial_size[1]) & (xyxy_boxes[..., 2] > 0) & \
         (xyxy_boxes[..., 1] < spatial_size[0]) & (xyxy_boxes[..., 3] > 0)
    
    visible = c1 & c2
    
    return visible


def get_spatial_size(inpt) -> List[int]:
    if isinstance(inpt, (Image, BoundingBox, Event)):
        return list(inpt.spatial_size)
    else:
        raise TypeError(
            f"Input should be be any TorchVision datapoint, "
            f"but got {type(inpt)} instead."
        )


def query_spatial_size(flat_inputs: List[Any]) -> Tuple[int, int]:
    sizes = {
        tuple(get_spatial_size(inpt))
        for inpt in flat_inputs
        if isinstance(
            inpt, (Image, BoundingBox, Event)
        )
    }
    if not sizes:
        raise TypeError("No image, bounding box or event was found in the sample")
    elif len(sizes) > 1:
        raise ValueError(f"Found multiple HxW dimensions in the sample: {sequence_to_str(sorted(sizes))}")
    h, w = sizes.pop()
    return h, w
