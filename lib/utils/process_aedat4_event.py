# Process aedat4 file to:
#   1. extract images (000x.png, if applicable)
#   2. split raw event stream into event segments between frames and save as `000x.txt` 
#      where each line means 'x,y,t,p' of an event.
#   3. extract event images (000x.png, for visualization only)
#   4. record each sequence's name, length, frame rate, number of events, etc.
#
# Note:
#  There are 4 modes to split events according to the exposure timestamps of frames:
#                     Frame 1                                      Frame 2
#       |----------|-----|-----|----------|          |----------|-----|-----|----------|   ...
#      SOF1       SOE1  TF1   EOE1       EOF1       SOF2       SOE2  TF2   EOE2       EOF2
#       ------Event 1--->|<--------------Event 2--------------------->|<---------------  # Mode 1 (based on TF)
#                  |<-Event 1->|                                |<-Event 2->|            # Mode 2 (based on BE)
#       ------Event 1--------->|<--------------Event 2--------------------->|<---------  # Mode 3 (based on EOE)
#       ---------->|<--------------Event 1--------------------->|<----Event 2----------  # Mode 4 (based on SOE)
#  
#  - Mode 1 (TF): After the timestamps of Frame 1 (TF), the captured events are all 
#  considered until the timestamps of Frame 2. These events are denoted as 'Event 2'. 
#  (i.e., `Event 2` means event data in (TF1, TF2].)
# 
#  - Mode 2 (BE): Only events between expoure timestamps (BE) are considered. These events 
#  compose an event segment and the index are the same as the frame index.
#  (i.e., `Event 1` means event data in [SOE1, EOE1], focusing on the imaging period.)
#
#  - Mode 3 (EOE): After the end of exposure (EOE) of Frame 1, the captured events are all 
#  considered until the EOE of Frame 2. These events are denoted as 'Event 2'.
#  (i.e., `Event 2` means event data in (EOE1, EOE2], focusing on the ending frame.)
#
#  - Mode 4 (SOE): After the start of exposure (SOE) of Frame 1, the captured events are all 
#  considered until the SOE of Frame 2. These events are denoted as 'Event 1'.
#  (i.e., `Event 1` means event data in [SOE1, SOE2), focusing on the starting frame.)
#
#  There are 2 tracking modes for event-only tracking: 
#      1. Forward prediction (FP): prediction at the end of event segment
#      2. Backward prediction (BP): prediction at the start of event segment
#  We will consider an additional segment of event data when using TF split mode. For example, if there are 4 frames, the processed event segments will be:
#
#                     Frame1         Frame2         Frame3         Frame4
#                      Bbox1          Bbox2          Bbox3          Bbox4
#         |<---Event1--->|<---Event2--->|<---Event3--->|<---Event4--->|<---Event5--->|
#  
#  ** For FP mode, we will consider Event[1,2,3,4] with Bbox[1,2,3,4]. For BP mode, we will consider Event[2,3,4,5] with Bbox[1,2,3,4].
#  Therefore,
#       - As for TF split mode, it can be used for both FP and BP modes: TF_FP and TF_BP.
#       - As for EOE split mode, it is more suitable for FP mode. Because it focuses more on the ending time of the event segment.
#       - As for SOE split mode, it is more suitable for BP mode. Because it focuses more on the starting time of the event segment.
#  
#  Note: For TF and EOE split modes, if the first event segment (in (TF0, TF1] or (EOE0, EOE1]), corresponding to the starting frame, is missing, 
#  the events in (TF1, TF2] (or (EOE1, EOE2]) will be treated as the initial event segment in the sequence.
#
# by Fuling Lin, HKU, 2024


from typing import List, Dict
import os
import cv2
import time
import math
import argparse
import numpy as np
import pandas as pd
from dv import AedatFile
from tqdm import tqdm
import h5py
import hdf5plugin
from collections import namedtuple

DatasetInfo = namedtuple('DatasetInfo', 
                         [
                             'sub_dir', 
                             'img_data_dir', 
                             'data_prefix', 
                             'nz', 
                             'start_id', 
                             'groundtruth_name', 
                             'pair_file', 
                             'aedat4_file',
                         ])
"""
Args:
    sub_dir (List): The sub directory of the root dir of the dataset.
    img_data_dir (str): The directory of the frame images. None means using the default format_name_start_id without checking the image name format from the first frame
    data_prefix (str): The prefix of the name of each frame image.
    nz (int): The number of digits in the name of each frame image.
    start_id (int): The id for the first frame's name.
    groundtruth_name (str): The name of the groundtruth file.
    pair_file (str): The name of the pair file, which records the start id of each sequence.
        - 'pair.txt': in the root dir of FE108
    aedat4_file (str): The name of the aedat4 file. 'events' for FE108, '[seq_name].aedat4' for VisEvent and COESOT meaning using the sequence name

FE108:
    - test.txt
    - train.txt
    - pair.txt
    - seq_1
        - img
        - events.aedat4
        - groundtruth_rect.txt

VISEVENT:
    - test_subset
        - seq_1
            - vis_imgs
                - frame000x.bmp
            - event_imgs
                - frame000x.bmp
            - [seq_1].aedat4
            - absent_label.txt
            - groundtruth.txt
    - train_subset

COESOT:
    - testing_subset
        - seq_1
            - [seq_1]_aps
                - frame000x.png/bmp
            - [seq_1]_dvs
                - frame000x.bmp
            - [seq_1].aedat4
            - absent.txt
            - groundtruth.txt
            - start_end_index.txt
    - training_subset
"""

class Dataset:
    FE108 = DatasetInfo(sub_dir=[], 
                        img_data_dir=None,  # None means using the default format_name_start_id without checking the image name format from the first frame
                        data_prefix='', 
                        nz=4, 
                        start_id=1,  # name of the first frame is 0001.png
                        groundtruth_name='groundtruth_rect.txt', 
                        pair_file='pair.txt', 
                        aedat4_file='events')
    VISEVENT = DatasetInfo(sub_dir=['test_subset', 'train_subset'], 
                           img_data_dir='vis_imgs',
                           data_prefix='frame', 
                           nz=4, 
                           start_id=0,  # 0: name of the first frame is frame0000.bmp
                           groundtruth_name='groundtruth.txt', 
                           pair_file=None, 
                           aedat4_file='[seq_name].aedat4')
    COESOT = DatasetInfo(sub_dir=['testing_subset', 'training_subset'], 
                         img_data_dir=None,
                         data_prefix='frame', 
                         nz=4, 
                         start_id=0,  # name of the first frame is frame0000.png;
                         groundtruth_name='groundtruth.txt', 
                         pair_file=None, 
                         aedat4_file='[seq_name].aedat4')
    
    OUTLIER = [
        'dvSave-2022_03_21_16_11_40', # COESOT/training_subset
    ]

    META = {'FE108': FE108, 
            'VISEVENT': VISEVENT, 
            'COESOT': COESOT}

    def __init__(self, 
                 name: str, 
                 root_dir: str, 
                 do_save_imgs: bool=False, 
                 do_save_events: bool=True, 
                 seqs_file: str=None, 
                 debug: bool=False):
        
        self.name = name.lower()
        self.root_dir = root_dir
        self.do_save_imgs = do_save_imgs
        self.do_save_events = do_save_events
        
        self.sub_dir = Dataset.META[name.upper()].sub_dir
        self.img_data_dir = Dataset.META[name.upper()].img_data_dir
        self.data_prefix = Dataset.META[name.upper()].data_prefix
        self.nz = Dataset.META[name.upper()].nz
        self.format_name_start_id = Dataset.META[name.upper()].start_id
        self.groundtruth_name = Dataset.META[name.upper()].groundtruth_name
        self.pair_file = Dataset.META[name.upper()].pair_file
        self.aedat4_file = Dataset.META[name.upper()].aedat4_file
        
        self.sequence_list = sorted(self._build_sequence_list())
        
        if seqs_file is not None:
            specific_seqs = []
            with open(seqs_file, 'r') as f:
                for line in f.readlines():
                    specific_seqs.append(line.strip())
            self.sequence_list = [seq for seq in self.sequence_list if os.path.basename(seq) in specific_seqs]
            self.overwrite_save = True
        else:
            self.overwrite_save = False
        
        if debug:
            # self.sequence_list = [self.sequence_list[i] for i in [0,1,2,-2,-1]]
            # self.sequence_list = [seq for seq in self.sequence_list if 'video_0013' in seq]  # visevent
            self.sequence_list = [self.sequence_list[i] for i in [0,]]
        
        self.seq2len_dict = self._get_seq2len()
        self.seq2startid_dict = self._get_seq2startid()  # indicate the start img id in the whole event stream
        
        self.event_h5_name = 'events'
        self.img_dirname = 'img'
        self.time_str = time.strftime("%m%d-%H%M")

        if self.sub_dir == []:
            self.seqs_info_dict = self._create_seqs_info_dict()
        else:
            self.seqs_info_dict = {}
            for sub_dir in self.sub_dir:
                self.seqs_info_dict[sub_dir] = self._create_seqs_info_dict()
        self.stat = {}
    
    def _create_seqs_info_dict(self) -> Dict:
        out_dict = {
            'abnormal_ts': [],  # seqs that have abnormal timestamps
            'no_aedat4': [],  # seqs that does not have aedat4 file
            'valid': [],  # seqs that have aedat4 file
        }
        return out_dict
    
    def _build_sequence_list(self) -> List:
        """Build a list of sequence names in the root directory.
        """
        sequnece_list = []
        if len(self.sub_dir) > 0:
            for sub_dir in self.sub_dir:
                seqs_all = os.listdir(os.path.join(self.root_dir, sub_dir))
                for seq in seqs_all:
                    seq_path = os.path.join(self.root_dir, sub_dir, seq)
                    if os.path.isdir(seq_path):
                        sequnece_list.append(seq_path)
        else:
            seqs_all = os.listdir(os.path.join(self.root_dir))
            for seq in seqs_all:
                seq_path = os.path.join(self.root_dir, seq)
                if os.path.isdir(seq_path):
                    sequnece_list.append(seq_path)
        return sequnece_list
    
    def _get_seq_name(self, seq_path) -> str:
        """Get the name of a sequence according to the root directory.
        """
        return os.path.basename(os.path.normpath(seq_path))
    
    def _get_seq2len(self) -> Dict:
        """Get the length of each sequence according to the groundtruth file.
        """
        seq2len_dict = {}
        for seq_path in self.sequence_list:
            seq_name = self._get_seq_name(seq_path)
            gt_file = os.path.join(seq_path, self.groundtruth_name)
            
            # ground_truth_rect = np.loadtxt(gt_file, delimiter=',')  # slower
            ground_truth_rect = pd.read_csv(gt_file, delimiter=',', header=None, 
                                            na_filter=False, low_memory=False).values
            num_frames = ground_truth_rect.shape[0]
            seq2len_dict[seq_name] = num_frames
        return seq2len_dict
    
    def _get_seq2startid(self) -> Dict:
        """Get the start img id in the whole event stream according to the `pair.txt`.
        """
        seq2startid_dict = {}
        if self.pair_file is None:
            for seq_path in self.sequence_list:
                seq_name = self._get_seq_name(seq_path)
                seq2startid_dict[seq_name] = 0
        elif self.pair_file in ['pair.txt']:
            seq_startid_pair_file = os.path.join(self.root_dir, self.pair_file)  # start id of seq
            if os.path.exists(seq_startid_pair_file):
                with open(seq_startid_pair_file, 'r') as f:
                    for line in f.readlines():
                        seq_name, start_frame = line.split()
                        seq2startid_dict[seq_name] = int(start_frame)
            else:
                raise FileNotFoundError(f'{seq_startid_pair_file} does not exist!')
        return seq2startid_dict
    
    def parse_events(self) -> None:
        """Parse events for a sequence and generate relevant data.
        """
        pbar = tqdm(self.sequence_list)
        for seq_id, seq_path in enumerate(pbar):
            seq_name = self._get_seq_name(seq_path)
            sub_dir = os.path.basename(os.path.dirname(seq_path))
            if sub_dir in self.sub_dir:
                seq_name_with_prefix = f'{sub_dir}/{seq_name}'
            else:
                seq_name_with_prefix = seq_name
            
            pbar.set_description('Processing ' + seq_name_with_prefix)
            self.stat[seq_name_with_prefix] = {}

            # read aedat4 file
            exist_aedat4 = False
            if '[seq_name]' in self.aedat4_file:
                event_dv_file = os.path.join(seq_path, self.aedat4_file.replace('[seq_name]', seq_name))
            else:
                event_dv_file = os.path.join(seq_path, f'{self.aedat4_file}.aedat4')
            if os.path.exists(event_dv_file):
                exist_aedat4 = True
            else:
                # find any *.aedat4 file in the sequence dir
                event_dv_file_2 = None
                for file in os.listdir(seq_path):
                    if file.endswith('.aedat4'):
                        event_dv_file_2 = os.path.join(seq_path, file)
                        exist_aedat4 = True
                        break
                print(f'    {seq_name} does not have {event_dv_file} file but find {event_dv_file_2}.')
                if event_dv_file_2 is not None:
                    event_dv_file = event_dv_file_2
            if not exist_aedat4:
                print(f'    {seq_name} does not have aedat4 file.')
                if sub_dir in self.sub_dir:
                    self.seqs_info_dict[sub_dir]['no_aedat4'].append(seq_name)
                else:
                    self.seqs_info_dict['no_aedat4'].append(seq_name)
                continue
            
            if sub_dir in self.sub_dir:
                self.seqs_info_dict[sub_dir]['valid'].append(seq_name)
            else:
                self.seqs_info_dict['valid'].append(seq_name)
            
            # load aedat4 file
            events, imgs, timestamps_dict, resolution = dv_event_loader(event_dv_file, seq_name)
            
            # check the timestamps
            for key in timestamps_dict.keys():
                refined_ts, is_after_refined = self.check_timestamps(sub_dir, seq_name, key, timestamps_dict[key])
                if is_after_refined:
                    timestamps_dict[key] = refined_ts
            
            """
            frames recored in the aedat4 file:          frame(unused)  frame(start)    frame  ... frame(end)
            the specified beginning id of the sequence:        |        start_id         |            |
            events recored in the aedat4 file:        |...-----|------------|------------|----...-----|------------|
            timestamps:                                        ts           ts           ts           ts           ts
            """
            # get valid timestamps and extract events
            num_frames = self.seq2len_dict[seq_name]
            start_id = self.seq2startid_dict[seq_name]  # start id of the first frame of the sequence in the aedat4 file.
            valid_timestamps_dict = {}
            for key in timestamps_dict.keys():
                 valid_timestamps_dict[key] = self.extract_valid_list(timestamps_dict[key], num=num_frames+2, start_id=start_id-1)

            has_additional_prev_events = False
            if len(valid_timestamps_dict['TF']) == num_frames + 2:
                # can extract additional events previous to the first frame + events after the last frame
                # (EOE0, SOEn)
                searched_id_left = np.searchsorted(events[:, 2], valid_timestamps_dict['EOE'][0], side='right')
                searched_id_right = np.searchsorted(events[:, 2], valid_timestamps_dict['SOE'][-1], side='left')
                valid_events = events[searched_id_left:searched_id_right]
                has_additional_prev_events = True
            elif len(valid_timestamps_dict['TF']) == num_frames + 1:
                # can only extract events after the first frame
                # (SOE0, SOEn)
                searched_ids = np.searchsorted(events[:, 2], [valid_timestamps_dict['SOE'][0], valid_timestamps_dict['SOE'][-1]], side='left')
                valid_events = events[searched_ids[0]:searched_ids[-1]]
            else:
                raise ValueError(f'Number of frames ({num_frames}) and number of event segments ({len(valid_timestamps_dict["TF"])-1}) are not consistent!')

            # compute the offset of the event timestamps (us)
            t_offset = np.min([valid_timestamps_dict['TF'][0], valid_timestamps_dict['SOE'][0], valid_timestamps_dict['EOE'][0]])
            valid_events[:, 2] -= t_offset
            for key in valid_timestamps_dict.keys():
                valid_timestamps_dict[key] -= t_offset
            # compute ms_to_idx to facilitate fast event extraction in any time window
            ms_to_idx = compute_ms_to_idx(valid_events[:, 2], ms_start=0)

            # record timestamps range of each event segment for different modes
            t_range = {}
            # for extracting events in the time window of [TF0, TF1] for frame1/bbox1
            t_range_tf = np.stack([valid_timestamps_dict['TF'][:-1], valid_timestamps_dict['TF'][1:]], axis=1)  # (num_frames+1, 2) or (num_frames, 2)
            t_range['TF_FP'] = t_range_tf[:-1]
            if not has_additional_prev_events:
                assert len(t_range['TF_FP']) == num_frames - 1
                ts_padding = np.array([[t_range['TF_FP'][0,0], t_range['TF_FP'][0,0]]])
                t_range['TF_FP'] = np.concatenate([ts_padding, t_range['TF_FP']])
            # [TF0, TF1] for frame0/bbox0
            t_range['TF_BP'] = t_range_tf[-num_frames:]
            # FP mode: [SOE0, EOE0] for frame0/bbox0
            t_range_be = np.stack([valid_timestamps_dict['SOE'], valid_timestamps_dict['EOE']], axis=1)  # (num_frames+2, 2) or (num_frames+1, 2)
            if has_additional_prev_events:
                t_range['BE'] = t_range_be[1:-1]
            else:
                t_range['BE'] = t_range_be[:-1]
            # FP mode: [EOE0, EOE1] for frame1/bbox1
            t_range_eoe = np.stack([valid_timestamps_dict['EOE'][:-1], valid_timestamps_dict['EOE'][1:]], axis=1)  # (num_frames+1, 2) or (num_frames, 2)
            t_range['EOE'] = t_range_eoe[:-1]
            if not has_additional_prev_events:
                assert len(t_range['EOE']) == num_frames - 1
                ts_padding = np.array([[t_range['EOE'][0,0], t_range['EOE'][0,0]]])
                t_range['EOE'] = np.concatenate([ts_padding, t_range['EOE']])
            # BP mode: [SOE0, SOE1] for frame0/bbox0
            t_range_soe = np.stack([valid_timestamps_dict['SOE'][:-1], valid_timestamps_dict['SOE'][1:]], axis=1)  # (num_frames+1, 2) or (num_frames, 2)
            t_range['SOE'] = t_range_soe[-num_frames:]
            for key in t_range.keys():
                assert len(t_range[key]) == num_frames
            
            # record statistics
            stat = self.record_stat(valid_events, seq_name=seq_name, frame_timestamp_range=t_range_tf, resolution=resolution)
            self.stat[seq_name_with_prefix].update(stat)

            # save events
            if self.do_save_events:
                if self.overwrite_save or not os.path.exists(os.path.join(seq_path, f'{self.event_h5_name}.h5')):
                    self.save_events(seq_path, valid_events, t_offset, ms_to_idx, t_range)
                else:
                    print(f'    {seq_name} already has events.h5 file.')
            
            # save images
            if self.do_save_imgs:
                if self.overwrite_save or not self.exist_data(seq_path, self.img_dirname, num_frames):
                    imgs_list = self.extract_valid_list(imgs, num_frames, start_id)
                    self.save_imgs(seq_path, imgs_list)
                else:
                    print(f'    {seq_name} already has img directory with {num_frames} frames.')
            
        # save seq info
        self.save_seq_info(self.seqs_info_dict)
        
        # save statistics
        self.save_stat(self.stat)
        
    def record_stat(self, events, seq_name, frame_timestamp_range, resolution) -> None:
        stat = {}
        num_frames = self.seq2len_dict[seq_name]
        stat['num_frames'] = num_frames
        
        conservative_range = frame_timestamp_range[1:-1]
        time_us = conservative_range[-1, -1] - conservative_range[0, 0]
        stat['fps'] = round(len(conservative_range) / (time_us * 1e-6))
        
        num_events = len(events)
        duration_us = events[-1, 2] - events[0, 2]
        stat['num_events'] = num_events
        stat['events_per_ms'] = round(num_events / (duration_us * 1e-3))
        stat['events_per_frame'] = round(num_events / len(frame_timestamp_range))
        
        stat['resolution'] = resolution
        
        return stat
    
    def extract_valid_list(self, input_list, num, start_id) -> List:
        end_id = start_id + num  # exclusive
        if start_id < 0:
            start_id = 0
        
        if end_id > len(input_list):
            end_id = len(input_list)
        
        valid_list = list(np.split(input_list, [start_id, end_id])[1])
        return valid_list
    
    def check_timestamps(self, sub_dir, seq_name, timestamp_type, timestamps):
        """Check the timestamps, such as timestamp_start_of_frame, timestamp_end_of_frame, etc.
        
        Such as VisEvent/train_subset/video_0013, the abnormal timestamp is at index 643, ie., timestamps at 642-644 = [1607354225028621, *1607352078318300*, 1607354226185960]
        """
        is_after_refined = False
        ts = np.array(timestamps)
        intervals = ts[1:] - ts[:-1]
        ascending = np.all(intervals >= 0)
        while not ascending:
            median_interval = np.median(intervals)
            magnitude = np.abs(intervals // median_interval).astype(np.int32)
            torlerance = 5
            abnormal_ids = np.where(magnitude > torlerance)[0] + 1
            refined_t = (ts[abnormal_ids[0]-1] + ts[abnormal_ids[0]+1]) // 2  # replace the abnormal timestamp with the average of the previous and next timestamps
            
            record_str = f"{seq_name} {timestamp_type}: at idx {abnormal_ids[0]}, old = {ts[abnormal_ids[0]]}, refined = {refined_t}"
            if sub_dir in self.sub_dir:
                self.seqs_info_dict[sub_dir]['abnormal_ts'].append(record_str)
            else:
                self.seqs_info_dict['abnormal_ts'].append(record_str)
            
            ts[abnormal_ids[0]] = refined_t
            
            intervals = ts[1:] - ts[:-1]
            if np.all(intervals >= 0):
                ascending = True
                is_after_refined = True
        
        refined_ts = ts.tolist()
        
        return refined_ts, is_after_refined
    
    def seq_data_save_dir(self, seq_path, subdir) -> str:
        return os.path.join(seq_path, subdir)
    
    def save_events(self, seq_path, events: np.ndarray, t_offset: int, ms_to_idx: np.ndarray, t_range: dict) -> None:
        """Save event data to h5 file
        """
        blosc_args = dict(
            **hdf5plugin.Blosc(
                cname='zstd',
                clevel=4,
                shuffle=hdf5plugin.Blosc.SHUFFLE
            )
        )
        event_h5_path = os.path.join(seq_path, f'{self.event_h5_name}.h5')
        with h5py.File(event_h5_path, 'w') as f:
            # event data
            f.create_dataset('events/x', data=events[:, 0], dtype=np.int16, **blosc_args)
            f.create_dataset('events/y', data=events[:, 1], dtype=np.int16, **blosc_args)
            f.create_dataset('events/t', data=events[:, 2], dtype=np.int32, **blosc_args)  # us, offset by t_offset
            f.create_dataset('events/p', data=events[:, 3], dtype=np.int8, **blosc_args)

            # t_offset and ms_to_idx
            f.create_dataset('t_offset', data=t_offset, dtype=np.int64)  # us
            f.create_dataset('ms_to_idx', data=ms_to_idx, dtype=np.int64, **blosc_args)

            # t_range for getting event segments
            f.create_dataset('t_range/TF_FP', data=t_range['TF_FP'], dtype=np.int32)
            f.create_dataset('t_range/TF_BP', data=t_range['TF_BP'], dtype=np.int32)
            f.create_dataset('t_range/BE', data=t_range['BE'], dtype=np.int32)
            f.create_dataset('t_range/EOE', data=t_range['EOE'], dtype=np.int32)
            f.create_dataset('t_range/SOE', data=t_range['SOE'], dtype=np.int32)
    
    def save_imgs(self, seq_path, imgs_list) -> None:
        img_dir = self.seq_data_save_dir(seq_path, self.img_dirname)
        if not os.path.exists(img_dir):
            os.mkdir(img_dir)
        for frame_id, img in enumerate(imgs_list, self.format_name_start_id):
            save_file = os.path.join(img_dir, f'{self.data_prefix}{frame_id:0{self.nz}d}.png')
            cv2.imwrite(save_file, img)
    
    def exist_data(self, seq_path, subdir, target_num_files) -> bool:
        data_dir = self.seq_data_save_dir(seq_path, subdir)
        if os.path.exists(data_dir):
            num_files = len(os.listdir(data_dir))
            if num_files == target_num_files:
                return True
            else:
                return False
    
    def save_seq_info(self, seqs_info_dict) -> None:
        if self.sub_dir == []:
            for k, v in seqs_info_dict.items():
                if v != []:
                    save_file = os.path.join(self.root_dir, f'{self.name}_{k}.txt')
                    if os.path.exists(save_file):
                        save_file = os.path.join(self.root_dir, f'{self.name}_{k}_{self.time_str}.txt')
                    with open(save_file, 'w') as f:
                        for seq in v:
                            f.write(f"{seq:s}\n")
                    print(f'=> Relevant seq info are saved to {save_file}!')
        else:
            for sub_dir, seqs_info in seqs_info_dict.items():
                for k, v in seqs_info.items():
                    if v != []:
                        save_file = os.path.join(self.root_dir, f'{self.name}_{sub_dir}_{k}.txt')
                        if os.path.exists(save_file):
                            save_file = os.path.join(self.root_dir, f'{self.name}_{sub_dir}_{k}_{self.time_str}.txt')
                        with open(save_file, 'w') as f:
                            for seq in v:
                                f.write(f"{seq:s}\n")
                        print(f'=> Relevant seq info are saved to {save_file}!')
    
    def save_stat(self, stat) -> None:
        columns = ['num_frames', 'fps', 'num_events', 'events_per_ms', 'events_per_frame', 
                   'resolution']
        df = pd.DataFrame(stat).T
        df = df.reset_index().rename(columns={'index': 'sequence_name'})
        df = df.reindex(columns=['sequence_name']+columns)
        
        tmp = df['sequence_name'].str.split('/', expand=True)
        num_extra_col = tmp.shape[-1] - 1
        if num_extra_col > 0:
            df = pd.concat([tmp, df], axis=1).drop('sequence_name', axis=1)
            df = df.rename(columns={num_extra_col: "sequence_name"})
            for key, sub_df in df.groupby(0):
                sub_df = sub_df.drop(0, axis=1)
                stat_file = os.path.join(self.root_dir, f'{self.name}_{key}_stat.csv')
                if os.path.exists(stat_file):
                    stat_file = os.path.join(self.root_dir, f'{self.name}_{key}_stat_{self.time_str}.csv')
                sub_df.to_csv(stat_file, header=True, index=False)
                print(f'=> Relevant statistics are saved to {stat_file}!')
                
                # save fps info to a single txt file
                fps_df = sub_df[['sequence_name', 'fps']]
                fps_file = os.path.join(self.root_dir, f'{self.name}_{key}_fps.txt')
                if os.path.exists(fps_file):
                    fps_file = os.path.join(self.root_dir, f'{self.name}_{key}_fps_{self.time_str}.txt')
                fps_df.to_csv(fps_file, header=False, index=False)
                print(f'=> Relevant fps info are saved to {fps_file}!')
            
        else:
            stat_file = os.path.join(self.root_dir, f'{self.name}_stat.csv')
            if os.path.exists(stat_file):
                stat_file = os.path.join(self.root_dir, f'{self.name}_stat_{self.time_str}.csv')
            df.to_csv(stat_file, header=True, index=False)
            print(f'=> Relevant statistics are saved to {stat_file}!')
            
            # save fps info to a single txt file
            fps_df = df[['sequence_name', 'fps']]
            fps_file = os.path.join(self.root_dir, f'{self.name}_fps.txt')
            if os.path.exists(fps_file):
                fps_file = os.path.join(self.root_dir, f'{self.name}_fps_{self.time_str}.txt')
            fps_df.to_csv(fps_file, header=False, index=False)
            print(f'=> Relevant fps info are saved to {fps_file}!')
        
    def delete_processed_data(self, file_or_dir_list) -> None:
        pbar = tqdm(self.sequence_list)
        for seq_id, seq_path in enumerate(pbar):
            seq_name = dataset._get_seq_name(seq_path)
            pbar.set_description(f"Erasing  {seq_name}'s {args.delete}")
            for file_or_dir in file_or_dir_list: 
                suffix = os.path.splitext(file_or_dir)[-1]
                if suffix == '':
                    # delete the dir
                    dir = self.seq_data_save_dir(seq_path, file_or_dir)
                    delete_dir(dir)
                elif suffix == '.aedat4':
                    # delete the file
                    if self.aedat4_file == '':
                        file = os.path.join(seq_path, f'{seq_name}.aedat4')
                    else:
                        file = os.path.join(seq_path, f'{self.aedat4_file}.aedat4')
                    if os.path.exists(file):
                        os.remove(file)
                else:
                    file = os.path.join(seq_path, file_or_dir)
                    if os.path.exists(file):
                        os.remove(file)


def delete_dir(dir_path):
    for root, dirs, files in os.walk(dir_path, topdown=False):
        for name in files:
            os.remove(os.path.join(root, name))
        for name in dirs:
            os.rmdir(os.path.join(root, name))
    if os.path.exists(dir_path):
        os.rmdir(dir_path)


def dv_event_loader(aedat_file: str, seq_name) -> None:
    # Indicate the path of the original aedat4 file
    try:
        with AedatFile(aedat_file) as events_dict:
            if seq_name not in Dataset.OUTLIER:
                # ndarray[('timestamp', 'x', 'y', 'polarity')]
                raw_events = np.hstack([e for e in events_dict['events'].numpy()])
            else:
                # For the sequence that may raise error when reading events from aedat4 file
                raw_events = []
                tmp_events = events_dict['events'].numpy()
                while True:
                    try:
                        element = next(tmp_events)
                    except StopIteration:
                        break
                    except Exception as e:
                        print(f"Error when reading events from aedat4 file {os.path.basename(aedat_file)} "
                            f"after timestamp {raw_events[-1]['timestamp'][-1]}: {e}, pass this event packet.")
                        continue
                    raw_events.append(element)
                raw_events = np.hstack(raw_events)
            
            x = raw_events['x']
            y = raw_events['y']
            t = raw_events['timestamp']  # us
            p = raw_events['polarity']
            
            # make sure the events are sorted by timestamp in ascending order
            sorted_idx = np.argsort(t, kind='stable')
            x = x[sorted_idx]
            y = y[sorted_idx]
            t = t[sorted_idx]
            p = p[sorted_idx]
            
            # ndarray[ndarray[int, int, int, int]] with shape Nx4
            events = np.swapaxes(np.vstack((x, y, t, p)), 0, 1)
            
            imgs = []
            imgs_t_f = []  # frame timestamp
            imgs_t_sof = []  # timestamp_start_of_frame
            imgs_t_eof = []  # timestamp_end_of_frame
            imgs_t_soe = []  # timestamp_start_of_exposure
            imgs_t_eoe = []  # timestamp_end_of_exposure
            
            for _frame_data in events_dict['frames']:
                # Get the frame data
                imgs.append(_frame_data.image)
                
                # Get the frame timestamp
                imgs_t_f.append(_frame_data.timestamp)
                imgs_t_sof.append(_frame_data.timestamp_start_of_frame)
                imgs_t_eof.append(_frame_data.timestamp_end_of_frame)
                imgs_t_soe.append(_frame_data.timestamp_start_of_exposure)
                imgs_t_eoe.append(_frame_data.timestamp_end_of_exposure)
            
            timestamps_dict = {'TF': imgs_t_f, 
                               'SOF': imgs_t_sof, 
                               'EOF': imgs_t_eof, 
                               'SOE': imgs_t_soe, 
                               'EOE': imgs_t_eoe}
            
            resolution = events_dict['events'].size
        return events, imgs, timestamps_dict, resolution
    except IOError:
        print(f'Cannot open {aedat_file}')


def compute_ms_to_idx(tss_us, ms_start=0):
    """
    tss_us: (N,) array, event timestamps in microseconds (after applying sorting and offset)
    ms_start: Integer, start time in milliseconds
    """
    ms_to_us = 1000

    ms_end = int(math.floor(tss_us.max()) / ms_to_us)
    assert ms_end >= ms_start
    ms_window = np.arange(ms_start, ms_end + 1, 1).astype(np.uint64)
    ms_to_idx = np.searchsorted(tss_us, ms_window * ms_to_us, side="left")

    assert np.all(np.asarray([(tss_us[ms_to_idx[ms]] >= ms*ms_to_us) for ms in ms_window]))
    assert np.all(np.asarray([(tss_us[ms_to_idx[ms]-1] < ms*ms_to_us) for ms in ms_window if ms_to_idx[ms] >= 1]))
    
    return ms_to_idx


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process events according aedat4 file.')
    parser.add_argument('--name', default='fe108', type=str, help='Dataset name.')
    parser.add_argument('--path', default='data/fe108', type=str, help='Dataset dir with seqs.')
    parser.add_argument('--save_imgs', action='store_true', help='Save images.')
    parser.add_argument('--save_events', action='store_true', help='Save events.')
    parser.add_argument('--seqs_file', type=str, default=None, help='A file containing specific sequences to process.')
    parser.add_argument('--debug', action='store_true', help='Debug mode. Just process the first sequence.')
    
    parser.add_argument('--delete', '-d', type=str, nargs='+', default=None, help='Delete \
        the dirs in each sequence, e.g., `-d event event_vis_img event_t_range.txt` will delete `event` and `event_vis_img` dirs and `event_t_range.txt` file in \
        each sequence.')
    
    args = parser.parse_args()
    
    dataset = Dataset(args.name, 
                      args.path, 
                      do_save_imgs=args.save_imgs, 
                      do_save_events=args.save_events, 
                      seqs_file=args.seqs_file, 
                      debug=args.debug)

    if not args.delete:
        dataset.parse_events()
    else:
        dataset.delete_processed_data(args.delete)
