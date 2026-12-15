import os
import sys
import yaml
import h5py
import torch
import hdf5plugin
import cv2 as cv
import numpy as np
import pandas as pd
import PIL.Image as PILImage
# import jpeg4py

from dv import AedatFile
from typing import Iterable


def print_msg(message):
    """Print the message to stdout."""
    sys.stdout.write(message)
    sys.stdout.flush()


def print_dict_info(data, keys=None):
    """Print dict info with keys."""
    for k, v in data.items():
        if keys is not None and k not in keys:
            continue
        
        len_info = ''
        elem_type = ''
        elem_dtype = ''
        others = ''
        if v is not None:
            if isinstance(v, (list, tuple)):
                len_info = f'len: {len(v)}'
                elem_type = f'elem: {type(v[0])}'
                try:
                    elem_dtype = f'{v[0].dtype}'
                except:
                    elem_dtype = ''
                
                if isinstance(v[0], str):
                    len_info = ''
                    elem_type = ''
                    others = f'{v}'
                elif isinstance(v[0], tuple):
                    others = f'1st elem: {v[0]}'
                else:
                    try:
                        others = f'{v[0].shape}'
                    except:
                        others = ''
            else:
                len_info = ''
                elem_type = f'elem: {type(v)}'
                try:
                    elem_dtype = f'{v.dtype}'
                except:
                    elem_dtype = ''
                
                if isinstance(v, str):
                    elem_type = ''
                    others = f'{v}'
                elif isinstance(v, tuple):
                    others = f'{v}'
                else:
                    try:
                        others = f'{v.shape}'
                    except:
                        others = ''
        
        print(f"{k:<25} | {len_info:<10} | {elem_type:<30} | {elem_dtype:<14} | {others}")


def jpeg4py_loader(path):
    """Read jpeg image using [jpeg4py](https://github.com/ajkxyz/jpeg4py)."""
    try:
        return jpeg4py.JPEG(path).decode()
    except IOError:
        print('Cannot open {}'.format(path))


def opencv_loader(path):
    """Read image using opencv and return it in RGB format."""
    try:
        im = cv.imread(path, cv.IMREAD_COLOR)  # BGR format
        return cv.cvtColor(im, cv.COLOR_BGR2RGB)
    except IOError:
        print('Cannot open {}'.format(path))


def imread_indexed(path):
    """Load indexed image with given filename. Used to read segmentation annotations."""
    im = PILImage.open(path)
    annotation = np.atleast_3d(im)[...,0]
    return annotation


def txt_loader(path, delimiter=',', backend='pandas', dtype=np.float32):
    """Used to load bounding boxes or events from txt file.
    
    - For bbox: each line is a bbox with format (x,y,w,h).
    - For event: each line is an event with format (t,x,y,p).
    
    Returns:
        np.ndarray
    """
    if not os.path.exists(path):
        raise IOError("Cannot open '{}'".format(path))
    
    if not isinstance(delimiter, (list, tuple)):
        delimiter = [delimiter, ]
    
    if os.path.getsize(path) > 0:
        for d in delimiter:
            try:
                if backend == 'numpy':
                    ground_truth_rect = np.loadtxt(path, delimiter=d, dtype=dtype)
                    return ground_truth_rect
                elif backend == 'pandas':
                    # can not process empty file
                    ground_truth_rect = pd.read_csv(path, delimiter=d, dtype=dtype, 
                                header=None, na_filter=False, low_memory=False).values
                    return ground_truth_rect
            except:
                pass
    else:
        return np.zeros((0, 4), dtype=np.float32)  # for empty events


def dv_event_loader(aedat_file: str) -> None:
    # Indicate the path of the original aedat4 file
    try:
        with AedatFile(aedat_file) as events_dict:
            # ndarray[('timestamp', 'x', 'y', 'polarity')]
            raw_events = np.hstack([e for e in events_dict['events'].numpy()])
            
            t = raw_events['timestamp']
            x = raw_events['x']
            y = raw_events['y']
            p = raw_events['polarity']
            
            # ndarray[ndarray[int, int, int, int]] with shape Nx4
            events = np.swapaxes(np.vstack((t, x, y, p)), 0, 1)
            
            imgs = []
            imgs_start_t = []  # timestamp_start_of_frame
            for _frame_data in events_dict['frames']:
                
                # Get the frame data
                imgs.append(_frame_data.image)
                
                # Get the frame timestamp
                imgs_start_t.append(_frame_data.timestamp_start_of_frame)
            
            resolution = events_dict['events'].size
            
        return events, imgs, imgs_start_t, resolution
    except IOError:
        print('Cannot open {}'.format(aedat_file))


def read_yaml(yaml_file):
    with open(yaml_file, 'r') as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    return data


#################################################

def read_txt(
    file_name: str, 
    delimiter: str = ',', 
    backend: str = 'pandas', 
    dtype=np.float32, 
    num_cols: int = 4, 
):
    """Load data from txt file.
    
    Returns:
        torch.Tensor
    """
    if file_name is None:
        return None
    
    if not os.path.exists(file_name):
        raise IOError("Cannot open '{}'".format(file_name))
    
    if not isinstance(delimiter, Iterable):
        delimiter = [delimiter, ]
    
    if os.path.getsize(file_name) > 0:
        for d in delimiter:
            try:
                if backend == 'numpy':
                    txt_data = np.loadtxt(file_name, delimiter=d, dtype=dtype)
                    return torch.tensor(txt_data)
                elif backend == 'pandas':
                    # can not process empty file
                    txt_data = pd.read_csv(file_name, delimiter=d,
                                header=None, na_filter=False, low_memory=False).values.astype(dtype)
                    return torch.tensor(txt_data)
            except:
                pass
    else:
        return torch.tensor(np.zeros(shape=(0, num_cols), dtype=dtype))  # for empty files


def save_txt(file_name: str, data: list, fmt='%f'):
    data = np.array(data).astype(float)
    np.savetxt(file_name, data, delimiter='\t', fmt=fmt)


def read_img(file_name: str) -> PILImage.Image:
    img = PILImage.open(file_name)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def read_event_h5(file_name: str):
    with h5py.File(file_name, "r") as f:
        x = f["x"][:]
        y = f["y"][:]
        t = f["t"][:]
        p = f["p"][:]
        t_range = f["t_range"][:]
        event = np.stack([x, y, t, p], axis=1)
        
        event = torch.tensor(event)
        t_range = tuple(t_range.tolist())
    
    return event, t_range
