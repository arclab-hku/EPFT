import os
import time
import torch
import logging
import logging.handlers
import importlib
import multiprocessing
from typing import Union, List
from abc import ABC, abstractmethod
from logging.handlers import QueueHandler, QueueListener

from lib.utils.visualization import ImageViewer
from lib.utils.io_utils import read_txt, save_txt
from data_utils.datasets.sequence import Sequence, SequenceList


log = logging.getLogger(__name__)


def worker_configurer(queue):
    h = QueueHandler(queue)
    root = logging.getLogger()
    root.addHandler(h)
    root.setLevel(logging.INFO)


class BaseTracker(ABC):
    """Base class for trackers.
    """
    @abstractmethod
    def initialize(self, info: dict) -> dict:
        """Overload this function in your tracker. This should initialize the model.
        """
        pass

    @abstractmethod
    def track(self, info: dict = None) -> dict:
        """
        Overload this function in your tracker. This should track in the frame and 
        update the model.
        """
        pass


class TrackerWrapper:
    """Wraps the tracker for evaluation and running purposes."""
    def __init__(self, 
                 cfg, 
                 run_id=None, 
                 visualization=False, 
                 display_name=None):
        
        assert run_id is None or isinstance(run_id, int)
        
        self.cfg = cfg
        self.tracker_name = cfg.env.tracker
        self.config_name = cfg.env.config
        self.run_id = run_id
        self.visualization = visualization
        self.display_name = display_name

        if self.run_id is None:
            self.results_dir = cfg.env.results_dir
        else:
            self.results_dir = cfg.env.results_dir + '/{:03d}'.format(self.run_id)
        
    def create_tracker(self, cfg):
        expr_module = importlib.import_module('models.{}.tracker'.format(self.tracker_name))
        expr_func = getattr(expr_module, 'build_tracker')
        tracker = expr_func(cfg)
        return tracker
    
    def bbox_file(self, seq: Sequence):
        return '{}/{}/{}.txt'.format(self.results_dir, seq.dataset, seq.name)
    
    def time_file(self, seq: Sequence):
        return '{}/{}/{}_time.txt'.format(self.results_dir, seq.dataset, seq.name)
    
    def res_file(self, seq: Sequence, file_name: str):
        return '{}/{}/{}_{}.txt'.format(self.results_dir, seq.dataset, seq.name, file_name)
    
    def exist_result(self, seq: Sequence, extra_info: str = ''):
        if os.path.isfile(self.bbox_file(seq)):
            if os.path.isfile(self.time_file(seq)):
                time_list = read_txt(self.time_file(seq), delimiter='\t')
                exec_time = time_list.sum()
                num_frames = time_list.shape[0]
                fps = num_frames / exec_time
            else:
                fps = -1
            log.info(f"{extra_info} {seq.name} ({seq.dataset}) - FPS: {fps:.2f} (result has existed)")
            return True
        else:
            return False
    
    def update_tracker_output(self, tracker_out: dict, tracker_out_tmp: dict, defaults=None):
        """Update `output` according to the input `tracker_out`."""
        defaults = {} if defaults is None else defaults
        for key in tracker_out.keys():
            val = tracker_out_tmp.get(key, defaults.get(key, None))
            if key in tracker_out_tmp or val is not None:
                tracker_out[key].append(val)
    
    def save_tracker_output(self, seq: Sequence, tracker_output: dict):
        """Saves the output of the tracker."""
        res_dir = os.path.join(self.results_dir, seq.dataset)
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        for key, data in tracker_output.items():
            if len(data) == 0:
                continue
            if key == 'target_bbox':
                save_txt(self.bbox_file(seq), data)
            elif key == 'time':
                save_txt(self.time_file(seq), data)
            elif key == 'focus_idx':
                save_txt(self.res_file(seq, key), data, fmt='%d')
            else:
                save_txt(self.res_file(seq, key), data)
    
    def run_dataset(self, seq_list: Union[List, SequenceList], processes=0, num_gpus=4):
        """Runs a list of trackers on a dataset.
        args:
            dataset: List of Sequence instances, forming a dataset.
        """
        if processes == 0:
            mode = 'sequential'
        else:
            mode = 'parallel'

        if mode == 'sequential':
            for seq_idx, seq in enumerate(seq_list, 1):
                self.run_sequence(seq, seq_idx, len(seq_list), num_gpus)
        elif mode == 'parallel':
            queue = multiprocessing.Manager().Queue()
            listener = QueueListener(queue, *log.root.handlers)
            listener.start()
            multiprocessing.set_start_method('spawn', force=True)
            param_list = [(seq, seq_idx, len(seq_list), num_gpus) for seq_idx, seq in enumerate(seq_list, 1)]
            with multiprocessing.Pool(processes=processes, initializer=worker_configurer, initargs=[queue]) as pool:
                pool.starmap(self.run_sequence, param_list)
            listener.stop()
    
    def run_sequence(self, seq: Sequence, seq_idx: int, total_seq_num: int, num_gpus):
        extra_info = f"[{seq_idx:03d}/{total_seq_num:03d}]"
        if self.exist_result(seq, extra_info):
            return
        
        if multiprocessing.current_process().name == 'MainProcess':
            self.cfg.local_rank = 0
        else:
            worker_name = multiprocessing.current_process().name
            worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
            rank = worker_id % num_gpus
            self.cfg.local_rank = rank

        log.info(f"{extra_info} {seq.name} ({seq.dataset}) - Tracker: {self.tracker_name} {self.config_name} {self.run_id}")
        tracker_output = self._run_sequence(seq)
        
        exec_time = sum(tracker_output['time'])
        num_frames = len(tracker_output['time'])
        fps = num_frames / exec_time
        log.info(f'{extra_info} {seq.name} ({seq.dataset}) - FPS: {fps:.2f}')

        self.save_tracker_output(seq, tracker_output)

    def _run_sequence(self, seq: Sequence):
        """
        Args:
            seq (Squence)
            
        Returns:
            dict: Each field in output is a list containing tracker prediction for each 
            frame:
                - target_bbox[i] is the predicted bounding box for frame i
                - time[i] is the processing time for frame i
        """
        self.cfg.seq_name = seq.name
        self.cfg.dataset_name = seq.dataset
        tracker: BaseTracker = self.create_tracker(self.cfg)
        t_factor = self.cfg.params.TEST.get('TIME_FACTOR', 1)  # Controls the number of fragments. If t_factor=1, it means one fragment is loaded each time.
        
        # Template dict of the data to be saved, including `target_bbox` and `time` for 
        # each frame in a list
        # focus_idx is used to know which frame is tracked when t_factor > 1 when evaluating
        tracker_out = {'target_bbox': [], 'time': [], 'focus_idx': [],
                       'x_event_num': [], 'x_event_process_time': [], 
                       'encoder_process_time': [], 'decoder_process_time': [], 
                       'conf_score': [], 'update_template': [], 'continue_seq_cnt': [], 'iou': []}
        
        # Get init information
        init_id = 0
        while True:
            if seq.event_split == 'be':
                # only 1 segment data is needed; act like frame data
                frame_num_list = list(range(init_id, init_id+1))
            else:
                frame_num_list = list(range(init_id, min(init_id+t_factor, len(seq))))  # avoid out of range since some seqs have short length
            init_info = seq.info(frame_num_list)
            start_time = time.time()
            
            # check bbox validity
            init_bbox = init_info['bbox']  # xywh
            c1 = (init_bbox.data[2] > 0) & (init_bbox.data[3] > 0)
            # spatial_size = init_info['img'].shape[-2:]  # (h, w)
            spatial_size = seq.resolution  # (h, w)
            c2 = (init_bbox.data[0] < spatial_size[1]) & (init_bbox.data[1] < spatial_size[0]) & \
                (init_bbox.data[0] + init_bbox.data[2] > 0) & (init_bbox.data[1] + init_bbox.data[3] > 0)
            valid_bbox = c1 & c2
            # check event validity
            valid_event = init_info['event'] is not None and init_info['event'].shape[0] > 0
            valid = valid_bbox & valid_event
            
            if valid:  # check if bbox is valid and print the skip info
                # valid init
                break
            else:
                print(f"Init: skip {seq.name} at frame {init_id} since visible_bbox={valid_bbox} and num_events={init_info['event'].shape[0] if init_info['event'] is not None else None}")
                init_default = {
                    'target_bbox': init_info['bbox'].data.tolist(), 
                    'time': time.time() - start_time,
                }
                if t_factor > 1:
                    init_default['focus_idx'] = init_info['focus_idx']
                self.update_tracker_output(tracker_out, {}, init_default)
                if seq.event_split == 'be':
                    init_id = init_id + 1
                else:
                    init_id = init_id + t_factor
        
        # init tracker
        tracker_out_tmp = tracker.initialize(init_info)
        if tracker_out_tmp is None:
            tracker_out_tmp = {}

        fid = init_info['focus_idx']
        if self.visualization:
            image_viewer = ImageViewer()
            images = [
                # view1 
                {
                    'img': init_info['img'].data, 
                    'bbox': [init_info['bbox'].data.tolist(),], 
                    'fid': fid + 1,  # 1-indexed
                },
                 # view2
                {
                    'img': init_info['event'].vis_frame().to(init_info['img'].dtype) 
                        if init_info.get('event', None) is not None else None
                },
            ]
            image_viewer.show(images)

        init_default = {'target_bbox': init_info['bbox'].data.tolist(), 
                        'time': time.time() - start_time}
        if t_factor > 1:
            init_default['focus_idx'] = fid
        self.update_tracker_output(tracker_out, tracker_out_tmp, init_default)
        
        if seq.event_split == 'be':
            track_start_id = init_id + 1
        else:
            track_start_id = init_id + t_factor
        for frame_num in range(track_start_id, len(seq), t_factor):
            frame_num_list = list(range(frame_num, min(frame_num+t_factor, len(seq))))
            info = seq.info(frame_num_list)
            
            start_time = time.time()
            
            # tracking in the frame
            tracker_out_tmp = tracker.track(info)
            
            fid = info['focus_idx']
            if self.visualization:
                images = [
                    # view1 
                    {
                        'img': info['img'].data, 
                        'bbox': [info['bbox'].data.tolist(), tracker_out_tmp['target_bbox']], 
                        'fid': fid + 1,  # 1-indexed
                    },
                    # view2
                    {
                        'img': info['event'].vis_frame().to(info['img'].dtype) 
                            if init_info.get('event', None) is not None else None,
                        'bbox': [info['bbox'].data.tolist(), tracker_out_tmp['target_bbox']],
                        'iou': tracker_out_tmp.get('iou', None),
                        'conf_score': tracker_out_tmp.get('conf_score', None),
                    },
                ]
                show_flag = image_viewer.show(images)
                if not show_flag:
                    break
            
            # save tracking information
            tracking_default = {'time': time.time() - start_time}
            if t_factor > 1:
                tracking_default['focus_idx'] = fid
            self.update_tracker_output(tracker_out, tracker_out_tmp, tracking_default)
        
        total_len = len(tracker_out['target_bbox'])
        for key in tracker_out.keys():
            if key in ['conf_score', 'update_template', 'continue_seq_cnt', 'iou']:
                if len(tracker_out[key]) > 0:
                    tracker_out[key] = [1,] * (total_len - len(tracker_out[key])) + tracker_out[key]  # insert the init result in the first frame if need this kind of data
        
        return tracker_out
