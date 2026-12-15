import torch
import random
import numpy as np
from typing import Optional, List, Union, NamedTuple

from .sequence import SequenceList, Sequence


class SampleID(NamedTuple):
    template_seq_id: int
    template_ids: List[int]
    search_seq_id: int
    search_ids: List[int]
    pos: bool  # whether the search sequence is a positive sample


def _sample_ids(ids, num):
    """Sample `num` ids from `ids` without replacement. 
    
    Returns:
        List: Sampled ids. None if not enough ids could be found.
    """
    # No enough ids
    if len(ids) == 0 or len(ids) < num:
        return None
    
    sampled_ids = sorted(np.random.choice(ids, size=num, replace=False).tolist())
    return sampled_ids


def _sample_visible_ids(
    visible: torch.Tensor, 
    num: int, 
    min_id: Optional[int] = None, 
    max_id: Optional[int] = None, 
):
    """Sample `num` visible ids between `min_id` and `max_id`.

    Args:
        visible (torch.Tensor[bool]): A 1d Tensor indicating whether the target is visible 
            for each frame.
        num (int): Number of frames to be sampled.
        min_id (int): Minimum id.
        max_id (int): Maximum id (exclusive).
    
    Returns:
        List: Sampled ids. None if not sufficient visible ids could be found.
    """
    if min_id is None or min_id < 0:
        min_id = 0
    if max_id is None or max_id > len(visible):
        max_id = len(visible)
    
    visible_ids = [i for i in range(min_id, max_id) if visible[i]]

    visible_ids = _sample_ids(visible_ids, num)
    return visible_ids


def _sample_seq(seqs: SequenceList, num_frames: int):
    """Sample a sequence that has valid enough data from `seqs`.
    """
    enough_visible_frames = False
    while not enough_visible_frames:
        # Select ids
        seq_id = random.randint(0, len(seqs) - 1)

        # Check if the sequence has enough visible frames
        seq: Sequence = seqs[seq_id]
        if seq.is_visible is not None:
            visible_ids = seq.is_visible.sum().item()
        else:
            visible_ids = len(seq)
        
        enough_visible_frames = (visible_ids >= num_frames)

    return seq_id


def make_samples(
    num_templates: int, 
    num_searches: int, 
    max_gap: Union[int, List], 
    seqs: SequenceList, 
    max_tries: int = 5, 
    mode: str = 'causal', 
    multi_segment_range: int = 1, 
) -> SampleID:
    """Generates a list of samples.

    Basic process:
        1. Randomly select a sequence
        2. Sample template_search_ids (depends on `mode`):
           - Randomly select a `base_id` (as a template id)
           - Randomly select rest template ids from the range [base_id - max_gap, base_id)
           - Randomly select search ids from the range (base_id, base_id + max_gap)
    Returns:
        SampleID
    """
    sample_id = None
    gap_increase = 0
    tries_ct = 0
    resample_seq_ct = 0
    max_num_resample_seq = 100  # Maximum number of resampling a sequence

    # Sample a sequence
    seq_id = _sample_seq(seqs, num_frames=num_templates + num_searches)
    template_seq_id = seq_id
    search_seq_id = seq_id
    
    while sample_id is None:
        if tries_ct >= max_tries:
            # Resample a sequence
            gap_increase = 0
            tries_ct = 0
            resample_seq_ct += 1
            if resample_seq_ct > max_num_resample_seq:
                raise ValueError("Cannot find available sequence.")
            
            seq_id = _sample_seq(seqs, num_frames=num_templates + num_searches)
            template_seq_id = seq_id
            search_seq_id = seq_id
        
        if mode == 'causal':
            sample_func = causal_sample
        else:
            raise NotImplementedError
        temp_sear_ids = sample_func(visible=seqs[seq_id].is_visible, seq_len=len(seqs[seq_id]), 
                                    num_templates=num_templates, num_searches=num_searches, 
                                    max_gap=max_gap, gap_increase=gap_increase, multi_segment_range=multi_segment_range)

        if temp_sear_ids is None:
            # Increase the sampling range to find enough ids
            gap_increase += 5
            tries_ct += 1
            continue
        
        sample_id = SampleID(template_seq_id, temp_sear_ids[0], search_seq_id, temp_sear_ids[1], pos=True)

    return sample_id


def make_neg_samples(
    num_templates: int, 
    num_searches: int, 
    max_gap: Union[int, List], 
    template_seqs: SequenceList, 
    all_seqs: SequenceList, 
    max_tries: int = 5, 
    multi_segment_range: int = 1, 
) -> SampleID:
    """Generates a list of samples.

    Basic process:
        1. Randomly select 2 sequences
        2. Randomly select template_ids
        3. Randomly select search_ids as negative samples
    Returns:
        SampleID
    """
    sample_id = None
    gap_increase = 0
    tries_ct = 0
    resample_seq_ct = 0
    max_num_resample_seq = 100  # Maximum number of resampling a sequence

    # Sample 2 sequences
    template_seq_id = _sample_seq(template_seqs, num_frames=num_templates)
    search_seq_id = _sample_seq(all_seqs, num_frames=num_searches)
    
    while sample_id is None:
        if tries_ct >= max_tries:
            # Resample sequences
            gap_increase = 0
            tries_ct = 0
            resample_seq_ct += 1
            if resample_seq_ct > max_num_resample_seq:
                raise ValueError("Cannot find available sequence.")
            
            template_seq_id = _sample_seq(template_seqs, num_frames=num_templates)
            search_seq_id = _sample_seq(all_seqs, num_frames=num_searches)
        
        temp_ids = naive_sample(visible=template_seqs[template_seq_id].is_visible, 
                                seq_len=len(template_seqs[template_seq_id]), 
                                num=num_templates, 
                                max_gap=max_gap if isinstance(max_gap, int) else max_gap[0],
                                gap_increase=gap_increase,
                                multi_segment_range=multi_segment_range)
        sear_ids = naive_sample(visible=torch.ones(len(all_seqs[search_seq_id]), dtype=torch.bool),  # assume all frames are visible since it's a negative sample
                                seq_len=len(all_seqs[search_seq_id]),
                                num=num_searches,
                                max_gap=max_gap if isinstance(max_gap, int) else max_gap[1],
                                gap_increase=gap_increase,
                                multi_segment_range=multi_segment_range)
        if temp_ids is None or sear_ids is None:
            temp_sear_ids = None
        else:
            temp_sear_ids = (temp_ids, sear_ids)

        if temp_sear_ids is None:
            # Increase the sampling range to find enough ids
            gap_increase += 5
            tries_ct += 1
            continue
        
        # !Note the template_seq_id is based on the template_seqs, while the search_seq_id is based on all_seqs
        sample_id = SampleID(template_seq_id, temp_sear_ids[0], search_seq_id, temp_sear_ids[1], pos=False)

    return sample_id


def naive_sample(visible: torch.Tensor, seq_len: int, num: int, max_gap: int, gap_increase:int, multi_segment_range: int):
    # Sample a base id
    if num <= 0:
        return []
    
    if multi_segment_range > 1:
        segment_num = [random.randint(1, multi_segment_range) for _ in range(num)]
    else:
        segment_num = num
    
    base_id = _sample_visible_ids(
        visible, 
        num = 1, 
        min_id = num - 1, 
        max_id = seq_len, 
    )[0]
    
    if base_id is None:
        return None
    
    # Sample rest ids
    rest_ids = _sample_visible_ids(
        visible, 
        num = num - 1, 
        min_id = base_id - max_gap - gap_increase, 
        max_id = base_id, 
    )
    
    if rest_ids is None:
        return None
    
    output_ids = rest_ids + [base_id]

    if multi_segment_range > 1:
        visible_ids = [i for i in range(len(visible)) if visible[i]]
        for i in range(num):
            visible_idx = visible_ids.index(output_ids[i])
            output_ids[i] = visible_ids[visible_idx:visible_idx + segment_num[i]]

    return output_ids


def causal_sample(visible: torch.Tensor, seq_len: int, num_templates: int, num_searches: int, max_gap: Union[int, List], gap_increase:int, multi_segment_range: int):
    """Sample template and search ids from a sequence in a causal manner.
    
    template_ids: [t_1]  [t_2]  ... (t<base_id)
    search_ids:   [t_i]  [t_j]  ... (t>=base_id)
    """
    if multi_segment_range > 1:
        template_segment_num = [random.randint(1, multi_segment_range) for _ in range(num_templates)]
        search_segment_num = [random.randint(1, multi_segment_range) for _ in range(num_searches)]
        total_search_segment_use = sum(search_segment_num)
    else:
        total_search_segment_use = num_searches
    
    # Sample a base id (used for a search id)
    base_id = _sample_visible_ids(
        visible, 
        num = 1, 
        min_id = num_templates, 
        max_id = seq_len - total_search_segment_use + 1, 
    )
    
    if base_id is None:
        return None
    else:
        base_id = base_id[0]  # only one base id is sampled
    
    if not isinstance(max_gap, int):
        max_gap_t = max_gap[0]  # max gap between template ids
        max_gap_s = max_gap[1]  # max gap between search ids
    else:
        max_gap_t = max_gap
        max_gap_s = max_gap
    
    # Sample template ids
    template_ids = _sample_visible_ids(
        visible, 
        num = num_templates, 
        min_id = base_id - max_gap_t - gap_increase, 
        max_id = base_id, 
    )
    
    if template_ids is None:
        return None
    
    # Sample search ids
    rest_search_ids = _sample_visible_ids(
        visible, 
        num = num_searches - 1, 
        min_id = base_id + 1, 
        max_id = base_id + max_gap_s + gap_increase, 
    )
    
    if rest_search_ids is None:
        return None
    
    search_ids = [base_id] + rest_search_ids
    
    if multi_segment_range > 1:
        visible_ids = [i for i in range(len(visible)) if visible[i]]
        for i in range(num_templates):
            visible_idx = visible_ids.index(template_ids[i])
            template_ids[i] = visible_ids[visible_idx:visible_idx + template_segment_num[i]]
        
        for i in range(num_searches):
            visible_idx = visible_ids.index(search_ids[i])
            search_ids[i] = visible_ids[visible_idx:visible_idx + search_segment_num[i]]
    
    return template_ids, search_ids

