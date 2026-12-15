import os
import re
import glob
import torch
import numpy as np
from tqdm import tqdm
from collections import namedtuple

from lib.utils.io_utils import read_txt
from data_utils.datasets.sequence import Sequence, SequenceList


Tracker = namedtuple('Tracker', ['result_path', 'name', 'run_id', 'display_name'])


def trackerlist(result_path: str, parameter_name: str, run_ids = None, display_name: str = None):
    """Generate list of trackers.
    args:
        result_path: Path to the result files.
        parameter_name: Name of parameter file.
        run_ids: A single or list of run_ids.
        display_name: Name to be displayed in the result plots.
    """
    if run_ids is None or isinstance(run_ids, int):
        run_ids = [run_ids]
    return [Tracker(result_path, parameter_name, run_id, display_name) for run_id in run_ids]


def calc_err_center(pred_bb, anno_bb, normalized=False):
    pred_center = pred_bb[:, :2] + 0.5 * (pred_bb[:, 2:] - 1.0)
    anno_center = anno_bb[:, :2] + 0.5 * (anno_bb[:, 2:] - 1.0)

    if normalized:
        pred_center = pred_center / anno_bb[:, 2:]
        anno_center = anno_center / anno_bb[:, 2:]

    err_center = ((pred_center - anno_center)**2).sum(1).sqrt()
    return err_center


def calc_iou_overlap(pred_bb, anno_bb):
    tl = torch.max(pred_bb[:, :2], anno_bb[:, :2])
    br = torch.min(pred_bb[:, :2] + pred_bb[:, 2:] - 1.0, anno_bb[:, :2] + anno_bb[:, 2:] - 1.0)
    sz = (br - tl + 1.0).clamp(0)

    # Area
    intersection = sz.prod(dim=1)
    union = pred_bb[:, 2:].prod(dim=1) + anno_bb[:, 2:].prod(dim=1) - intersection

    return intersection / union


def calc_seq_err_robust(pred_bb: torch.Tensor, 
                        anno_bb: torch.Tensor, 
                        dataset: str, 
                        target_visible=None):
    pred_bb = pred_bb.clone()

    if torch.isnan(anno_bb).any():
        if dataset == 'uav':
            pass
        else:
            raise Exception('Warning: NaNs in annotation')

    # Check if invalid values are present
    # if torch.isnan(pred_bb).any() or (pred_bb[:, 2:] < 0.0).any():
    #     raise Exception('Error: Invalid results')

    # Check if invalid values are present
    if (pred_bb[:, 2:] == 0.0).any():
        for i in range(1, pred_bb.shape[0]):
            if ((pred_bb[i, 2:] == 0.0).any() or torch.isnan(pred_bb[i, :]).any()) and not torch.isnan(anno_bb[i, :]).any():
                pred_bb[i, :] = pred_bb[i-1, :]

    if pred_bb.shape[0] != anno_bb.shape[0]:
        if dataset == 'lasot':
            if pred_bb.shape[0] > anno_bb.shape[0]:
                # For monkey-17, there is a mismatch for some trackers.
                pred_bb = pred_bb[:anno_bb.shape[0], :]
            else:
                raise Exception('Mis-match in tracker prediction and GT lengths')
        else:
            print('Warning: Mis-match in tracker prediction and GT lengths')
            if pred_bb.shape[0] > anno_bb.shape[0]:
                pred_bb = pred_bb[:anno_bb.shape[0], :]
            else:
                pad = torch.zeros((anno_bb.shape[0] - pred_bb.shape[0], 4)).type_as(pred_bb)
                pred_bb = torch.cat((pred_bb, pad), dim=0)

    pred_bb[0, :] = anno_bb[0, :]

    if target_visible is not None:
        target_visible = target_visible.bool().squeeze(1) if target_visible.dim() == 2 and target_visible.shape[1] == 1 else target_visible.bool()
        valid = ((anno_bb > 0.0).sum(1) == 4) & target_visible
    else:
        valid = ((anno_bb > 0.0).sum(1) == 4)

    err_center = calc_err_center(pred_bb, anno_bb)
    err_center_normalized = calc_err_center(pred_bb, anno_bb, normalized=True)
    err_overlap = calc_iou_overlap(pred_bb, anno_bb)

    # handle invalid anno cases
    if dataset in ['uav', 'COESOT', 'FE108', 'VisEvent']:
        err_center[~valid] = -1.0
    else:
        err_center[~valid] = float("Inf")
    err_center_normalized[~valid] = -1.0
    err_overlap[~valid] = -1.0

    if dataset == 'lasot':
        err_center_normalized[~target_visible] = float("Inf")
        err_center[~target_visible] = float("Inf")

    if torch.isnan(err_overlap).any():
        raise Exception('Nans in calculated overlap')
    return err_overlap, err_center, err_center_normalized, valid


def extract_results(trackers: list[Tracker], 
                    dataset: SequenceList, 
                    report_name, 
                    skip_missing_seq=False, 
                    plot_bin_gap=0.05, 
                    exclude_invalid_frames=False, 
                    verbose=True) -> dict:
    """
    Returns:
        dict: Dictionary with results.
    """
    threshold_set_overlap = torch.arange(0.0, 1.0 + plot_bin_gap, plot_bin_gap, dtype=torch.float64)
    threshold_set_center = torch.arange(0, 51, dtype=torch.float64)
    threshold_set_center_norm = torch.arange(0, 51, dtype=torch.float64) / 100.0

    avg_overlap_all = torch.zeros((len(dataset), len(trackers)), dtype=torch.float64)
    ave_success_rate_plot_overlap = torch.zeros((len(dataset), len(trackers), threshold_set_overlap.numel()),
                                                dtype=torch.float32)
    ave_success_rate_plot_center = torch.zeros((len(dataset), len(trackers), threshold_set_center.numel()),
                                               dtype=torch.float32)
    ave_success_rate_plot_center_norm = torch.zeros((len(dataset), len(trackers), threshold_set_center.numel()),
                                                    dtype=torch.float32)
    fps_all = torch.ones((len(dataset), len(trackers))) * -1
    time_per_frame_all = torch.ones((len(dataset), len(trackers))) * -1
    x_event_num_per_segment_all = torch.ones((len(dataset), len(trackers))) * -1
    x_event_time_per_segment_all = torch.ones((len(dataset), len(trackers))) * -1
    x_event_rate_all = torch.ones((len(dataset), len(trackers))) * -1
    encoder_time_per_segment_all = torch.ones((len(dataset), len(trackers))) * -1
    decoder_time_per_segment_all = torch.ones((len(dataset), len(trackers))) * -1
    
    valid_sequence = torch.ones(len(dataset), dtype=torch.uint8)

    for seq_id, seq in enumerate(tqdm(dataset)):
        # Load anno
        seq: Sequence
        anno_bb = seq.bbox.data
        for trk_id, trk in enumerate(trackers):
            target_visible = None
            # Load results
            if trk.run_id is None:
                base_results_path = '{}/{}/{}/{}'.format(trk.result_path, trk.name, seq.dataset, seq.name)
                txt_files = glob.glob(os.path.join(trk.result_path, trk.name, seq.dataset, '*.txt'))
                if len(txt_files) == 0:
                    base_results_path = '{}/{}/{}'.format(trk.result_path, trk.name, seq.name)
            else:
                base_results_path = '{}/{}/{:03d}/{}/{}'.format(trk.result_path, trk.name, trk.run_id, seq.dataset, seq.name)
                txt_files = glob.glob(os.path.join(trk.result_path, trk.name, trk.run_id, seq.dataset, '*.txt'))
                if len(txt_files) == 0:
                    base_results_path = '{}/{}/{:03d}/{}'.format(trk.result_path, trk.name, trk.run_id, seq.name)

            results_path = '{}.txt'.format(base_results_path)
            focus_idx_results_path = '{}_focus_idx.txt'.format(base_results_path)
            time_results_path = '{}_time.txt'.format(base_results_path)
            x_event_num_results_path = '{}_x_event_num.txt'.format(base_results_path)
            x_event_time_results_path = '{}_x_event_process_time.txt'.format(base_results_path)
            encoder_time_results_path = '{}_encoder_process_time.txt'.format(base_results_path)
            decoder_time_results_path = '{}_decoder_process_time.txt'.format(base_results_path)
            
            if os.path.isfile(results_path):
                pred_bb = read_txt(results_path, delimiter=('\t', ','), dtype=np.float64)
            else:
                if skip_missing_seq:
                    valid_sequence[seq_id] = 0
                    break
                else:
                    raise Exception('Result not found. {}'.format(results_path))
            
            # Controls the loading bboxes. For evaluating results with TIME_FACTORs.
            if os.path.isfile(focus_idx_results_path):
                focus_idx_list = read_txt(focus_idx_results_path, delimiter='\t', dtype=np.int64).squeeze(1)  # (N,)
            else:
                focus_idx_list = torch.arange(anno_bb.shape[0])
            anno_bb_time_factor = anno_bb[focus_idx_list]  # used for evaluating the tracker
                
            if os.path.isfile(time_results_path):
                time_list = read_txt(time_results_path, delimiter='\t')
                exec_time = time_list.sum()
                num_frames = time_list.shape[0]
                fps = num_frames / exec_time
                time_per_frame = exec_time / num_frames
            else:
                fps = -1
                time_per_frame = -1
                
            if os.path.isfile(x_event_num_results_path):
                x_event_num_list = read_txt(x_event_num_results_path, delimiter='\t')
                x_event_num = x_event_num_list.sum()
                num_segments = x_event_num_list.shape[0]
                x_event_num_per_segment = x_event_num / num_segments
            else:
                x_event_num_per_segment = -1
                
            if os.path.isfile(x_event_time_results_path):
                x_event_time_list = read_txt(x_event_time_results_path, delimiter='\t')
                x_event_time = x_event_time_list.sum()
                num_segments = x_event_time_list.shape[0]
                x_event_time_per_segment = x_event_time / num_segments
            else:
                x_event_time_per_segment = -1
            x_event_rate = x_event_num / x_event_time if x_event_num_per_segment > 0 and x_event_time_per_segment > 0 else -1  # events per second
            
            if os.path.isfile(encoder_time_results_path):
                encoder_time_list = read_txt(encoder_time_results_path, delimiter='\t')
                encoder_time = encoder_time_list.sum()
                num_segments = encoder_time_list.shape[0]
                encoder_time_per_segment = encoder_time / num_segments
            else:
                encoder_time_per_segment = -1
                
            if os.path.isfile(decoder_time_results_path):
                decoder_time_list = read_txt(decoder_time_results_path, delimiter='\t')
                decoder_time = decoder_time_list.sum()
                num_segments = decoder_time_list.shape[0]
                decoder_time_per_segment = decoder_time / num_segments
            else:
                decoder_time_per_segment = -1

            # Calculate measures
            err_overlap, err_center, err_center_normalized, valid_frame = calc_seq_err_robust(
                pred_bb, anno_bb_time_factor, seq.dataset, target_visible=None)

            avg_overlap_all[seq_id, trk_id] = err_overlap[valid_frame].mean()

            # if want to align the results using Evaluation Toolkit in Matlab (such as LaSOT, COESOT, etc.),
            # need to use the target_visible to filter the frames
            if seq.dataset in ['COESOT', 'FE108', 'VisEvent']:
                target_visible = seq.is_visible[focus_idx_list].bool()
                err_overlap = err_overlap[target_visible]
                err_center = err_center[target_visible]
                err_center_normalized = err_center_normalized[target_visible]

            if exclude_invalid_frames:
                seq_length = valid_frame.long().sum()
            else:
                seq_length = anno_bb_time_factor.shape[0]

            if seq_length <= 0:
                raise Exception('Seq length zero')

            ave_success_rate_plot_overlap[seq_id, trk_id, :] = (err_overlap.view(-1, 1) > threshold_set_overlap.view(1, -1)).sum(0).float() / seq_length
            ave_success_rate_plot_center[seq_id, trk_id, :] = (err_center.view(-1, 1) <= threshold_set_center.view(1, -1)).sum(0).float() / seq_length
            ave_success_rate_plot_center_norm[seq_id, trk_id, :] = (err_center_normalized.view(-1, 1) <= threshold_set_center_norm.view(1, -1)).sum(0).float() / seq_length
            fps_all[seq_id, trk_id] = fps
            time_per_frame_all[seq_id, trk_id] = time_per_frame
            x_event_num_per_segment_all[seq_id, trk_id] = x_event_num_per_segment
            x_event_time_per_segment_all[seq_id, trk_id] = x_event_time_per_segment
            x_event_rate_all[seq_id, trk_id] = x_event_rate
            encoder_time_per_segment_all[seq_id, trk_id] = encoder_time_per_segment
            decoder_time_per_segment_all[seq_id, trk_id] = decoder_time_per_segment

    if verbose: print('\n\nComputed results over {} / {} sequences'.format(valid_sequence.long().sum().item(), valid_sequence.shape[0]))

    # Prepare dictionary for saving data
    seq_names = [s.name for s in dataset]
    tracker_names = [{'name': t.name, 'run_id': t.run_id, 'disp_name': t.display_name or t.name} for t in trackers]
    
    eval_data = {'sequences': seq_names, 
                 'trackers': tracker_names,
                 'valid_sequence': valid_sequence.tolist(),
                 'ave_success_rate_plot_overlap': ave_success_rate_plot_overlap.tolist(),
                 'ave_success_rate_plot_center': ave_success_rate_plot_center.tolist(),
                 'ave_success_rate_plot_center_norm': ave_success_rate_plot_center_norm.tolist(),
                 'avg_overlap_all': avg_overlap_all.tolist(),
                 'fps_all': fps_all.tolist(),
                 'time_per_frame_all': time_per_frame_all.tolist(),
                 'x_event_num_per_segment_all': x_event_num_per_segment_all.tolist(),
                 'x_event_time_per_segment_all': x_event_time_per_segment_all.tolist(),
                 'x_event_rate_all': x_event_rate_all.tolist(),
                 'encoder_time_per_segment_all': encoder_time_per_segment_all.tolist(),
                 'decoder_time_per_segment_all': decoder_time_per_segment_all.tolist(),
                 'threshold_set_overlap': threshold_set_overlap.tolist(),
                 'threshold_set_center': threshold_set_center.tolist(),
                 'threshold_set_center_norm': threshold_set_center_norm.tolist()}

    return eval_data
