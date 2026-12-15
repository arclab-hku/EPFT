import os
import copy
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from typing import Any, Callable, List, Optional, Union, Dict

from lib.utils import read_img, read_txt, read_event_h5
from data_utils.datapoints import Datapoint, Image, BoundingBox, Event
from data_utils.transforms import PosScaleJitteredCrop

from .sampler import SampleID, make_samples, make_neg_samples
from .sequence import Sequence, SequenceList
from .. import collate


class SeqDataset(Dataset):
    """Base class for making sequences datasets."""
    def __init__(
        self, 
        root: str, 
        split: str = 'train',  # train, test, all
        event_split: str = 'eoe',  # eoe (fp), soe (bp), tf_fp, tf_bp, be
    ) -> None:
        """
        Args:
            event_split (str, optional): 
                - eoe: Event are split between the timestamps of `end_of_exposure` (EOE),
                    which is suitable for forward prediction (FP) mode in event-only tracking.
                - soe: Event are split between the timestamps of `start_of_exposure` (SOE),
                    which is suitable for backward prediction (BP) mode in event-only tracking.
                - tf_fp: Event are split between the timestamps of frames (TF), and used for FP mode in tracking.
                - tf_bp: Event are split between the timestamps of frames (TF), and used for BP mode in tracking.
                - be: Event are split between the timestamps of `start_of_exposure` and `end_of_exposure` (BE),
                    which is more close to the image-based tracking.
        """
        if isinstance(root, str):
            root = os.path.expanduser(root)
        self.root = root
        self.split = split
        self.event_split = event_split.lower()
        if self.event_split not in ['eoe', 'soe', 'tf_fp', 'tf_bp', 'be']:
            raise ValueError(f'event_split {self.event_split} is not supported! Required: eoe, soe, tf_fp, tf_bp, be')
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_specs_dir = os.path.abspath(os.path.join(curr_dir, '..', 'data_specs'))
        self.seqs = self.loadseqs()
    
    @property
    def resolution(self):
        return (260, 346)  # (H,W)
    
    def loadseqs(self) -> SequenceList:
        raise NotImplementedError
    
    def __getitem__(self, index: int) -> Sequence:
        seq = self.seqs[index]
        return seq
    
    def __len__(self) -> int:
        """Indicates the total number of sequences.
        """
        return len(self.seqs)
    
    def __repr__(self) -> str:
        repr = f"{self.__class__.__name__} (split: {self.split}, mode: {self.event_split}): {len(self.seqs)} sequences"
        return repr
    
    def close_h5f(self):
        for seq in self.seqs:
            seq.close_h5f()


class SeqLearningDataset(Dataset):
    """Base class for making datasets which are compatible with single object tracking tasks.
    It is necessary to override the ``_getseqs`` and ``_loadsamples`` (if used for training) method.
    
    Modified from `torchvision.datasets.vision.VisionDataset`.
    Modifications (by Fuling Lin):
    * Add some attributes.
    * Support both training and tracking mode.
        - use `self._loadsamples()` for getting training/testing samples when training models.
        - access `self.seqs` for getting tracking sequences.
        - introduce more fine-grained data transformations:
            - `transforms`: transformations applied to all data (Highest priority)
            - `transforms_template`: transformations applied to template data
            - `transforms_search`: transformations applied to search data.
    """
    
    _repr_indent = 4
    
    def __init__(
        self, 
        seqdataset: Union[SeqDataset, list[SeqDataset]], 
        seqdataset_ratio: Union[float, list[float]] = 1.,
        num_datapoints: int = 0, 
        num_templates: int = 1, 
        num_searches: int = 1, 
        max_gap: Union[int, List] = 200, 
        sampler_mode: str = 'causal', 
        sampler_neg_ratio: float = 0.,
        num_last_bbox: int = 0, 
        max_last_bbox_gap: int = 1, 
        transforms: Optional[Callable] = None, 
        transforms_template: Optional[Callable] = None, 
        transforms_search: Optional[Callable] = None, 
        shuffle_template_params_in_seq: bool = True, 
        shuffle_search_params_in_seq: bool = True, 
        loadtypes: List[str] = ['image', 'event'],  # image, event
        transforms_in_gpu: bool = False, 
        multi_segment_range: int = 1,
        local_rank: int = 0,
    ) -> None:

        if not isinstance(seqdataset, list):
            seqdataset = [seqdataset]
        self.seqdataset = seqdataset
        self.available_seqs = SequenceList()
        self.seqdataset_len = []
        for d in seqdataset:
            self.available_seqs.extend(d.seqs)
            self.seqdataset_len.append(len(d.seqs))
        if not isinstance(seqdataset_ratio, list):
            seqdataset_ratio = [seqdataset_ratio] * len(seqdataset)
        else:
            assert len(seqdataset) == len(seqdataset_ratio), "The lengths of `seqdataset` and `seqdataset_ratio` should be the same."
        self.seqdataset_ratio = seqdataset_ratio
        self.num_datapoints = num_datapoints
        self._distribute_datapoints()
        
        self.num_templates = num_templates
        self.num_searches = num_searches
        self.max_gap = max_gap
        self.sampler_mode = sampler_mode
        self.sampler_neg_ratio = sampler_neg_ratio
        
        self.num_last_bbox = num_last_bbox  # Additional historical bboxes to be sampled
        self.max_last_bbox_gap = max_last_bbox_gap
        
        self.transforms = transforms
        self.transforms_template = transforms_template
        self.transforms_search = transforms_search
        self.shuffle_template_params_in_seq = shuffle_template_params_in_seq
        self.shuffle_search_params_in_seq = shuffle_search_params_in_seq
        
        self.loadtypes = loadtypes
        self.local_rank = local_rank
        if self.local_rank == -1:
            self.local_rank = 0
        self.transforms_in_gpu = transforms_in_gpu
        
        self.multi_segment_range = multi_segment_range
        
        # self.transforms_search_neg would be used if the search region 
        # is required to be negative and the template and search sequences are the same
        if self.sampler_neg_ratio > 0 and self.transforms_search is not None:
            t_list = []
            for t in self.transforms_search.transforms:
                t = copy.deepcopy(t)
                if isinstance(t, PosScaleJitteredCrop):
                    t.negative_crop = True
                t_list.append(t)
            self.transforms_search_neg = Compose(copy.deepcopy(t_list))
        else:
            self.transforms_search_neg = None
    
    def _distribute_datapoints(self) -> List[int]:
        num_allocated = [int(self.num_datapoints * ratio / sum(self.seqdataset_ratio)) for ratio in self.seqdataset_ratio]
        remainder = self.num_datapoints - sum(num_allocated)
        for i in range(remainder):
            num_allocated[i % len(num_allocated)] += 1
        allocated_seqdataset_id = [i for i, num in enumerate(num_allocated) for _ in range(num)]
        
        self.allocated_seqdataset_id = allocated_seqdataset_id
        self.num_allocated = num_allocated
    
    def _init_samples(self, sample_id: SampleID) -> Dict[str, Any]:
        sample_data = {
            'template_bbox'          : [], 
            'template_img'           : [], 
            'template_event'         : [], 
            'template_last_bbox'     : [],  # bboxes of the previous frames
            'template_last_bbox_dist': [],  # bboxes frame distance to the current frame
            
            'search_bbox'            : [], 
            'search_img'             : [], 
            'search_event'           : [], 
            'search_last_bbox'       : [],  # bboxes of the previous frames in the search region based on the template frame id
            'search_last_bbox_dist'  : [],
            
            'label'                  : 1 if sample_id.pos else 0,  # 0 for negative search samples, 1 for positive search samples
            'id'                     : sample_id, 
        }
        return sample_data
    
    def _loadsamples(self, sample_id: SampleID) -> Dict[str, Any]:
        """Load the sample data (e.g., img, bbox) by `sample_id`.
        
        In the returned dictionary, the key names of the relevant template data should 
        have the prefix "template_", and the key names of the relevant search data should 
        have the prefix "search_", such as `{"template_bbox": ..., "search_bbox": ..., ...}`.
        """
        sample_data = self._init_samples(sample_id)
        
        template_seq: Sequence = self.available_seqs[sample_id.template_seq_id]
        template_ids = sample_id.template_ids
        search_seq: Sequence = self.available_seqs[sample_id.search_seq_id]
        search_ids = sample_id.search_ids
        
        if template_ids is []:
            pass
        else:
            for i_temp, i in enumerate(template_ids):
                loaded_bbox = template_seq.get_bbox(i)
                sample_data['template_bbox'].append(loaded_bbox)
                
                if 'image' in self.loadtypes:
                    if template_seq.frame_list is None:
                        raise ValueError("The frame list is not available!")
                    loaded_image = template_seq.get_frame(i)
                    sample_data['template_img'].append(loaded_image)
                    
                if 'event' in self.loadtypes:
                    if template_seq.event_file is None:
                        raise ValueError("The event file is not available!")
                    loaded_event = template_seq.get_event(i)
                    if loaded_event is None or loaded_event.shape[0] == 0:
                        return None
                    sample_data['template_event'].append(loaded_event)
                    
                if self.num_last_bbox > 0:
                    template_last_bbox, template_last_bbox_dist = self._sample_last_bbox(template_seq.bbox, i, i)
                    sample_data['template_last_bbox'].append(template_last_bbox)
                    sample_data['template_last_bbox_dist'].append(template_last_bbox_dist)

        if search_ids is []:
            pass
        else:
            for i_sear, i in enumerate(search_ids):
                loaded_bbox = search_seq.get_bbox(i)
                sample_data['search_bbox'].append(loaded_bbox)
                
                if 'image' in self.loadtypes:
                    if search_seq.frame_list is None:
                        raise ValueError("The frame list is not available!")
                    loaded_image = search_seq.get_frame(i)
                    sample_data['search_img'].append(loaded_image)
                    
                if 'event' in self.loadtypes:
                    if search_seq.event_file is None:
                        raise ValueError("The event list is not available!")
                    loaded_event = search_seq.get_event(i)
                    if loaded_event is None:
                        return None
                    sample_data['search_event'].append(loaded_event)
                    
                if self.num_last_bbox > 0:
                    search_last_bbox, search_last_bbox_dist = self._sample_last_bbox(template_seq.bbox, template_ids[-1]+1, i)  # based on the last template frame id
                    sample_data['search_last_bbox'].append(search_last_bbox)
                    sample_data['search_last_bbox_dist'].append(search_last_bbox_dist)
        
        sample_data = remove_empty_lists(sample_data)
        
        return sample_data
    
    def _sample_last_bbox(self, bbox: BoundingBox, base_index: int, curr_index: int) -> BoundingBox:
        """
        Note that bbox at base_index is excluded, thus only [base_index-num_last_bbox, ..., base_index-1] are included.
        """
        bbox_id_dist = -torch.LongTensor(
            sorted(
                np.random.choice(range(1, max(self.max_last_bbox_gap, self.num_last_bbox) + 1), 
                                 size=self.num_last_bbox, replace=False).tolist(), 
                reverse=True)
            )
        bbox_lastk_id = (base_index + bbox_id_dist).clamp(min=0)
        bbox_lastk = BoundingBox.wrap_like(bbox, bbox.data[bbox_lastk_id])
        bbox_id_dist = bbox_id_dist - (curr_index - base_index)
        return bbox_lastk, bbox_id_dist
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Args:
            index (int): Index. Note that each time this method is called, a new sample is randomly
                generated and thus the `index` does nothing here. It can't be used to access a specific sample.
                
                *!Note: If the random seed and deterministic mode are set, the samples generated by different subprocesses will be same.
                In order to gerenate different samples in different subprocesses, remember to set the random seed plus the local rank in the main function.
        
        Returns:
            (Dict[Any]): Sample data, optionally transformed by the respective transforms.
        """
        seqs = self.seqdataset[self.allocated_seqdataset_id[index]].seqs
        valid = False
        
        if np.random.rand() < self.sampler_neg_ratio:
            positive_sample = False
        else:
            positive_sample = True
        
        while not valid:
            if positive_sample:
                sample_id = make_samples(num_templates=self.num_templates, num_searches=self.num_searches, 
                                         max_gap=self.max_gap, seqs=seqs, mode=self.sampler_mode, multi_segment_range=self.multi_segment_range)
                # need to shift the seq_id to the global seq_id
                sample_id = sample_id._replace(template_seq_id=sample_id.template_seq_id + sum(self.seqdataset_len[0:self.allocated_seqdataset_id[index]]),
                                               search_seq_id=sample_id.search_seq_id + sum(self.seqdataset_len[0:self.allocated_seqdataset_id[index]]))
                
            else:
                sample_id = make_neg_samples(num_templates=self.num_templates, num_searches=self.num_searches, 
                                             max_gap=self.max_gap, template_seqs=seqs, all_seqs=self.available_seqs, multi_segment_range=self.multi_segment_range)
                sample_id = sample_id._replace(template_seq_id=sample_id.template_seq_id + sum(self.seqdataset_len[0:self.allocated_seqdataset_id[index]]))
            
            sample_data = self._loadsamples(sample_id)
            if sample_data is None:
                continue
            
            if self.transforms is not None:
                sample_data = self.transforms(sample_data)
            
            if self.transforms_in_gpu:
                template_data = {}
                for k, v in sample_data.items():
                    if 'template' in k:
                        if isinstance(v, (torch.Tensor, Datapoint)):
                            template_data[k] = v.to(self.local_rank)
                        elif isinstance(v, list):
                            template_data[k] = [_v.to(self.local_rank) if isinstance(_v, (torch.Tensor, Datapoint)) else _v for _v in v]
                        else:
                            template_data[k] = v
            else:
                template_data = {k: v for k, v in sample_data.items() if 'template' in k}
            if len(template_data) != 0 and self.transforms_template is not None:
                if self.shuffle_template_params_in_seq:
                    single_template_data_list = [dict(zip(template_data.keys(), values)) for values in zip(*template_data.values())]
                    transformed_template_data_list = []
                    for i in single_template_data_list:
                        transformed_template_data_list.append(self.transforms_template(i))
                    template_data = {key: [d[key] for d in transformed_template_data_list] for key in template_data.keys()}
                else:
                    template_data = self.transforms_template(template_data)
                sample_data.update(template_data)

            if self.transforms_in_gpu:
                search_data = {}
                for k, v in sample_data.items():
                    if 'search' in k:
                        if isinstance(v, (torch.Tensor, Datapoint)):
                            search_data[k] = v.to(self.local_rank)
                        elif isinstance(v, list):
                            search_data[k] = [_v.to(self.local_rank) if isinstance(_v, (torch.Tensor, Datapoint)) else _v for _v in v]
                        else:
                            search_data[k] = v
            else:
                search_data = {k: v for k, v in sample_data.items() if 'search' in k}
            if len(search_data) != 0 and self.transforms_search is not None:
                if self.shuffle_search_params_in_seq:
                    single_search_data_list = [dict(zip(search_data.keys(), values)) for values in zip(*search_data.values())]
                    transformed_search_data_list = []
                    for i in single_search_data_list:
                        if sample_id.pos:
                            transformed_search_data_list.append(self.transforms_search(i))
                        else:
                            transformed_search_data_list.append(self.transforms_search_neg(i))
                    search_data = {key: [d[key] for d in transformed_search_data_list] for key in search_data.keys()}
                else:
                    if sample_id.pos:
                        search_data = self.transforms_search(search_data)
                    else:
                        search_data = self.transforms_search_neg(search_data)
                sample_data.update(search_data)
                
                if not sample_id.pos and (sample_id.search_seq_id == sample_id.template_seq_id):
                    for t in self.transforms_search_neg.transforms:
                        if isinstance(t, PosScaleJitteredCrop):
                            meet_neg_threshold = t.meet_neg_threshold
                            sample_data['label'] = 0 if meet_neg_threshold else 1
            
            valid = True
            # stack the samples into tensors
            sample_data = {k: collate.default_stack(v) for k, v in sample_data.items()}
        
        return sample_data

    def __len__(self) -> int:
        """Indicates the total number of training samples not the number of sequences.
        
        If you want to get the number of sequences, use `len(self.seqs)`.
        """
        return self.num_datapoints
    
    def __repr__(self) -> str:
        head = "SeqLearningDataset"
        if len(self.seqdataset) > 1:
            body = [f"Number of available seqs: {len(self.available_seqs)} ({', '.join([str(l) for l in self.seqdataset_len])})"]
        else:
            body = [f"Number of available seqs: {len(self.available_seqs)}"]
        if self.__len__() > 0:
            body += [f"Number of training datapoints: {self.num_datapoints}"]
        body += self.extra_repr().splitlines()
        if hasattr(self, "transforms") and self.transforms is not None:
            body += [f"Transforms: {repr(self.transforms)}".replace('\n', '\n    ')]
        if hasattr(self, "transforms_template") and self.transforms_template is not None:
            body += [f"Transforms for templates: {repr(self.transforms_template)}".replace('\n', '\n    ')]
        if hasattr(self, "transforms_search") and self.transforms_search is not None:
            body += [f"Transforms for searches: {repr(self.transforms_search)}".replace('\n', '\n    ')]
        lines = [head] + [" " * self._repr_indent + line for line in body]
        return "\n".join(lines)
    
    def extra_repr(self) -> str:
        return ""

    def close_h5f(self):
        for seq in self.available_seqs:
            seq.close_h5f()


def remove_empty_lists(d: dict):
    keys_to_remove = [key for key, value in d.items() if value == []]

    for key in keys_to_remove:
        del d[key]

    for key, value in d.items():
        if isinstance(value, dict):
            remove_empty_lists(value)

    return d
