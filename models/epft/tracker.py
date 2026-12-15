import math
import time
import torch
import logging
import numpy as np
from torch import Tensor
from torch.nn.functional import sigmoid
from typing import Dict, List, Any, Callable, Tuple
from torchvision.transforms import Compose

import data_utils.transforms as T
import data_utils.transforms.functional as F
from lib.utils.checkpoint import load_checkpoint
from lib.core.tracker import BaseTracker
from lib.utils.box_ops import generalized_box_iou
from data_utils import default_stack, Datapoint, BoundingBox

from .epft import build_epft
from .misc import construct_gauss_spatial, KalmanFilter


log = logging.getLogger(__name__)


class EPFT_Tracker(BaseTracker):
    def __init__(self, cfg):
        net, _ = build_epft(cfg, train=False)
        ext_info, _ = load_checkpoint(dir=cfg.params.TEST.CKP_DIR, net=net, ckp_id=cfg.params.TEST.CKP_ID)
        assert ext_info['missing_keys'] == [], f"Missing keys: {ext_info['missing_keys']}"
        
        self.local_rank = cfg.local_rank
        self.net = net.to(self.local_rank)
        self.net.eval()
        
        self.nz = net.nz
        self.np = net.np
        self.np_track = cfg.params.TEST.NP  # number of previous bboxes for tracking
        self.continue_seq_cnt = 1
        
        self.transforms = Compose([T.PosScaleJitteredCrop(0, 0, cfg.params.DATA.SEARCH.FACTOR), 
                                   T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                   T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                   T.Resize(size=cfg.params.DATA.SEARCH.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)])
        self.crop_ratio = cfg.params.DATA.SEARCH.FACTOR
        self.output_sz = cfg.params.DATA.SEARCH.SIZE
        if self.nz > 0:
            self.transforms_z = Compose([T.PosScaleJitteredCrop(0, 0, cfg.params.DATA.TEMPLATE.FACTOR), 
                                         T.LimitEvents(max_num=cfg.params.DATA.MAX_EVENTS), 
                                         T.NormalizeEventTimestamp(norm=cfg.params.DATA.NORM_EVENT_TIMESTAMP), 
                                         T.Resize(size=cfg.params.DATA.TEMPLATE.SIZE, lazily_resize_event=cfg.params.DATA.LAZILY_RESIZE_EVENT)])
        
        self.enable_KF = cfg.params.TEST.ENABLE_KF
        if self.enable_KF:
            self.KF = KalmanFilter(dt=1, process_variance=1e-1, measurement_variance=1)
        
        if cfg.params.TEST.WINDOW:
            self.need_penalty_window = True
            self.sigma_factor = cfg.params.TEST.WINDOW_SIGMA_FACTOR
        else:
            self.need_penalty_window = False
            self.penalty_window = None
        
        # Online update settings
        if self.np_track > 0 and self.net.cls_head is not None:
            self.np_init_threshold = cfg.params.TEST.NP_INIT_THRESHOLD
        else:
            self.np_init_threshold = 0.
        
        if self.net.cls_head is not None:
            if cfg.params.TEST.UPDATE_INTERVALS is not None and cfg.params.TEST.UPDATE_INTERVALS > 0:
                self.need_update_z = True
                self.update_early_template = cfg.params.TEST.UPDATE_EARLY_TEMPLATE
                self.update_intervals = cfg.params.TEST.UPDATE_INTERVALS
                self.update_threshold = cfg.params.TEST.UPDATE_THRESHOLD
            else:
                self.need_update_z = False
        else:
            self.need_update_z = False
        
        self.frame_id = None
        self.state = None
    
    def organize_data(self, data: Dict[str, Any]):
        """Organize the transformed data for tracking."""
        data = {k: v.to(self.local_rank) if isinstance(v, Datapoint) else v for k, v in data.items()}
        for k, v in data.items():
            if 'event' in k or 'bbox' in k:
                data[k] = default_stack([default_stack([v])])
        return data
    
    def initialize(self, info: dict):
        event = info['event']
        H, W = event.spatial_size
        self.frame_id = 0
        
        self.z_feat_list = []
        if self.nz > 0:
            # 1. Extract the template region
            z_data = {
                'event': event, 
                'base_bbox': info['bbox'],  # as the base bbox for the cropping option
            }
            z_data = self.transforms_z(z_data)
            z_data = self.organize_data(z_data)
            
            # 2. Extract the features
            with torch.no_grad():
                z = z_data['event']
                z_event_feat = self.net.event_embed(z)  # (1, 1, C, H, W)
                z_feat = self.net.patch_embed(z_event_feat.reshape(-1, *z_event_feat.shape[-3:]))  # (1, Lz, d)
            
            for i in range(self.nz):
                self.z_feat_list.append(z_feat)
        
        self.state = info['bbox'].data.tolist()  # XYWH format
        return None

    def update_np_bbox(self):
        """Update `np_bbox` with the last predicted bbox.
        """
        last_bbox = torch.tensor(self.state).view(1, 4)  # XYWH coordinates in full frame with shape (1, 4)
        if self.np > 0:
            if self.frame_id == 1:
                # pad the np_bbox with the earliest bbox if the number of stored bbox is less than the required number
                np_bbox = last_bbox.repeat(self.np, 1)  # (k, 4)
            else:
                np_bbox = torch.cat([self.np_bbox, last_bbox], dim=0)
                # remove the earliest bbox
                if np_bbox.shape[0] > self.np:
                    np_bbox = np_bbox[-self.np:]
        else:
            np_bbox = last_bbox.clone()
        
        return np_bbox
    
    def construct_penalty_window(self, last_xywh_bbox: Tensor, feat_sz: int, sz: int):
        """Construct the penalty window for 'top-left' prediction map based on the last bbox.
        
        Args:
            last_xywh_bbox: The last bbox in XYWH format in the search region.
        """
        tl_pos = last_xywh_bbox[..., :2].view(-1, 2) * (feat_sz / sz)
        br_pos = (last_xywh_bbox[..., :2] + last_xywh_bbox[..., 2:]).view(-1, 2) * (feat_sz / sz)
        
        tl_bias = tl_pos - feat_sz / 2
        br_bias = br_pos - feat_sz / 2
        center_bias = torch.cat([tl_bias, br_bias], dim=0)
        
        target_sz = last_xywh_bbox[..., 2:].view(-1, 2) * (feat_sz / sz)
        sigma = (target_sz * self.sigma_factor).repeat(2, 1)
        
        penalty_window = construct_gauss_spatial(feat_sz, sigma, center_bias)
        
        penalty_window = penalty_window.view(2, -1, feat_sz, feat_sz)
        penalty_window = penalty_window.transpose(0, 1).contiguous()  # shape (b*nx, 2, feat_sz, feat_sz)
        
        return penalty_window
        
    def map_pred_bbox(self, pred_bbox: Tensor, img_size: Tuple[int, int]):
        """
        Map the predicted normed bbox in the search region to the bbox in the full image
        based on the displacement relative to the center of the search region.
        
        Args:
            img_size (Tuple): Height and width of the full image.
        
        Returns:
            raw_pred_bbox (BoundingBox): The raw predicted bbox (xywh) in the full image.
            processed_pred_bbox (List): The processed predicted bbox (xywh) in the full image.
        """
        # 1. Compute the predicted normed bbox in CXCYWH format in the search region
        pred_bbox = pred_bbox.squeeze()  # (4,)
        pred_norm_bbox = F.box_xyxy_to_cxcywh(pred_bbox)
        
        # 2. Compute the side length of the search region
        w, h = self.state[2], self.state[3]
        side = math.ceil(math.sqrt(w * h) * self.crop_ratio)
        
        # 3. Compute the predicted bbox in CXCYWH format in the search region
        pred_bbox_in_search_region = (pred_norm_bbox * side).tolist()  # CXCYWH
        
        # 4. Compute the displacement relative to the center of the search region
        disp_x = pred_bbox_in_search_region[0] - side / 2
        disp_y = pred_bbox_in_search_region[1] - side / 2
        
        # 5. Compute the predicted bbox in the full image
        last_bbox_cxcywh = F.box_xywh_to_cxcywh(torch.tensor(self.state)).tolist()
        pred_bbox = [last_bbox_cxcywh[0] + disp_x, 
                     last_bbox_cxcywh[1] + disp_y, 
                     pred_bbox_in_search_region[2], 
                     pred_bbox_in_search_region[3]]
        
        # 6. Convert the predicted bbox to XYWH BoundingBox format
        pred_bbox = BoundingBox(pred_bbox, format='CXCYWH', spatial_size=img_size)
        raw_pred_bbox = pred_bbox.convert_to('XYWH')
        
        # 7. Kalman Filter
        if self.enable_KF:
            if self.frame_id == 1:
                self.KF.x[:4] = torch.tensor([self.state[0] + self.state[2] / 2, 
                                              self.state[1] + self.state[3] / 2, 
                                              self.state[2], 
                                              self.state[3]], dtype=torch.float32)
            filtered_bbox_cxcywh = self.KF.step(pred_bbox.data.tolist())
            filtered_bbox = BoundingBox(filtered_bbox_cxcywh, format='CXCYWH', spatial_size=img_size)
            raw_pred_bbox = filtered_bbox.convert_to('XYWH')
        
        # 8. Clamp the predicted bbox
        processed_pred_bbox = raw_pred_bbox.clamp_bbox().data.tolist()
        if int(processed_pred_bbox[2]) < 1:
            processed_pred_bbox[2] = 5
        if int(processed_pred_bbox[3]) < 1:
            processed_pred_bbox[3] = 5
        
        return raw_pred_bbox, processed_pred_bbox

    def track(self, info):
        track_stat = {}
        
        # only 'event' and last predicted bbox is required for tracking
        H, W = info['event'].spatial_size
        self.frame_id += 1
        
        # 1. Extract search region and compute the prior bboxes based on the search region
        self.np_bbox = self.update_np_bbox()
        x_data = {
            'event': info['event'], 
            'base_bbox': BoundingBox(self.state, format='XYWH', spatial_size=(H, W)),  # as the base bbox for the cropping option
            'np_bbox': BoundingBox(self.np_bbox, format='XYWH', spatial_size=(H, W)),
        }
        x_data = self.transforms(x_data)
        x_data = self.organize_data(x_data)
        with torch.no_grad():
            # 2. Extract the features
            x = x_data['event']
            x_event_num = x.shape[0]
            x_event_feat = self.net.event_embed(x)  # (1, 1, C, H, W)
            
            x_feat = self.net.patch_embed(x_event_feat.reshape(-1, *x_event_feat.shape[-3:]))  # (1, Lx, d)
            
            # 3. Combine search and memory feats
            z_feat = torch.cat(self.z_feat_list, dim=1) if self.nz > 0 else None  # (1, nz*Lz, d)
            xz_feat = self.net.xz_combine(1, x_feat, self.nz, z_feat)  # (1, L, d), L = Lx or Lx+nz*Lz
            
            # 4. Encoder
            xz = self.net.forward_encoder(xz_feat)  # (1, Lx, d)
            
            # 5. Prepare decoder inputs
            tgt = self.net.prepare_dec_embeddings(x_data['np_bbox'], np=self.np_track)  # (1, np+1, d_dec)
            if self.continue_seq_cnt <= self.np_track:
                np = self.continue_seq_cnt
            else:
                np = self.np_track
            
            # 6. Construct penalty window
            if self.need_penalty_window:
                self.penalty_window = self.construct_penalty_window(x_data['np_bbox'].data[:,:,-1:,:], 
                                                                    self.net.feat_sz_x, 
                                                                    self.net.size_x)
            
            # 7. Decoder
            pred_bbox, pred_cls_logit = self.net.forward_decoder(tgt, xz, np, penalty_window=self.penalty_window)  # (B*nx, 1, 4), (B*nx, 1)
            
            self.continue_seq_cnt += 1
        
        # 8. Compute the predicted bbox in the full image
        raw_pred_bbox, processed_pred_bbox = self.map_pred_bbox(pred_bbox, img_size=(H, W))
        self.state = processed_pred_bbox
        
        # 9. Online update
        conf_score = None  # for logging stats
        if pred_cls_logit is not None:
            conf_score = sigmoid(pred_cls_logit).sum().item()
        if conf_score is not None and conf_score <= self.np_init_threshold:
            curr_continue_seq_cnt = self.continue_seq_cnt  # for logging stats
            self.continue_seq_cnt = 0
        has_updated_z = False  # for logging stats
        if self.need_update_z:
            if (self.frame_id % self.update_intervals == 0) and (conf_score > self.update_threshold):
                z_data = {
                    'event': info['event'], 
                    'base_bbox': BoundingBox(self.state, format='XYWH', spatial_size=(H, W)),  # as the base bbox for the cropping option
                }
                z_data = self.transforms_z(z_data)
                z_data = self.organize_data(z_data)
                
                with torch.no_grad():
                    z = z_data['event']
                    z_event_feat = self.net.event_embed(z)  # (1, 1, C, H, W)
                    z_feat = self.net.patch_embed(z_event_feat.reshape(-1, *z_event_feat.shape[-3:]))  # (1, Lz, d)
                
                self.z_feat_list.append(z_feat)  # [z0, z1, z2]
                if len(self.z_feat_list) > self.nz:
                    if self.update_early_template:
                        self.z_feat_list.pop(0)  # remove the earliest template
                    else:
                        self.z_feat_list.pop(1)  # remove the earliest template except the first one
                has_updated_z = True
        
        # 10. Record the tracking statistics
        # track_stat['x_event_num'] = x_event_num
        track_stat['target_bbox'] = processed_pred_bbox
        if conf_score is not None:
            track_stat['conf_score'] = conf_score
        if self.need_update_z:
            track_stat['update_template'] = 1 if has_updated_z else 0
        if self.np_track > 0 and self.np_init_threshold > 0:
            track_stat['continue_seq_cnt'] = curr_continue_seq_cnt
        if info.get('bbox', None) is not None:
            gt_bbox_xyxy = info['bbox'].convert_to('XYXY').data.view(1, 4)
            pred_bbox_xyxy = BoundingBox.wrap_like(info['bbox'], torch.tensor(processed_pred_bbox)).convert_to('XYXY').data.view(1, 4)
            _, iou = generalized_box_iou(gt_bbox_xyxy, pred_bbox_xyxy)
            iou = iou.item()
            track_stat['iou'] = iou
        
        return track_stat


def build_tracker(cfg):
    return EPFT_Tracker(cfg)
