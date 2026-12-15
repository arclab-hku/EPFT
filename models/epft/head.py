import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops.misc import FrozenBatchNorm2d

from .misc import Mlp


def conv(
    in_planes, 
    out_planes, 
    kernel_size=3, 
    stride=1, 
    padding=1, 
    dilation=1,
    freeze_bn=False
):
    norm_layer = FrozenBatchNorm2d if freeze_bn else nn.BatchNorm2d
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, 
                  padding=padding, dilation=dilation, bias=True),
        norm_layer(out_planes),
        nn.ReLU()
    )


class CornerPredictor(nn.Module):
    def __init__(self, inplanes=256, channel=256, feat_sz=20, stride=16, freeze_bn=False):
        super().__init__()
        self.feat_sz = feat_sz
        self.stride = stride
        self.img_sz = feat_sz * stride
        
        # mesh-grid
        self.indice = torch.arange(0, self.feat_sz).view(-1, 1) * self.stride
        coord_x = self.indice.repeat((self.feat_sz, 1)).view((self.feat_sz * self.feat_sz,)).float()
        coord_y = self.indice.repeat((1, self.feat_sz)).view((self.feat_sz * self.feat_sz,)).float()
        
        self.register_buffer('coord_x', coord_x)
        self.register_buffer('coord_y', coord_y)
        
        # top-left corner
        self.tl_layers = nn.Sequential(
            conv(inplanes, channel, freeze_bn=freeze_bn),
            conv(channel, channel // 2, freeze_bn=freeze_bn),
            conv(channel // 2, channel // 4, freeze_bn=freeze_bn),
            conv(channel // 4, channel // 8, freeze_bn=freeze_bn),
            nn.Conv2d(channel // 8, 1, kernel_size=1)
        )
        
        # bottom-right corner
        self.br_layers = nn.Sequential(
            conv(inplanes, channel, freeze_bn=freeze_bn),
            conv(channel, channel // 2, freeze_bn=freeze_bn),
            conv(channel // 2, channel // 4, freeze_bn=freeze_bn),
            conv(channel // 4, channel // 8, freeze_bn=freeze_bn),
            nn.Conv2d(channel // 8, 1, kernel_size=1)
        )
        
    def forward(self, x, penalty_window=None):
        """
        Args:
            penalty_window (Tensor): with shape (b, 2, h, w)
        """
        score_map_tl, score_map_br = self.get_score_map(x)
        if penalty_window is not None:
            penalty_window_tl = penalty_window[:, 0:1]
            penalty_window_br = penalty_window[:, 1:2]
        else:
            penalty_window_tl, penalty_window_br = None, None
        coord_x_tl, coord_y_tl, prob_map_tl = self.soft_argmax(score_map_tl, penalty_window_tl)
        coord_x_br, coord_y_br, prob_map_br = self.soft_argmax(score_map_br, penalty_window_br)
        return torch.stack((coord_x_tl, coord_y_tl, coord_x_br, coord_y_br), dim=1) \
            / self.img_sz
    
    def get_score_map(self, x):
        # top-left corner
        x_tl = self.tl_layers(x)
        
        # bottom-right corner
        x_br = self.br_layers(x)
        
        return x_tl, x_br
    
    def soft_argmax(self, score_map, penalty_window=None):
        score_vec = score_map.view((-1, self.feat_sz * self.feat_sz))  # (bs, feat_sz*feat_sz)
        
        if penalty_window is not None:
            penalty_vec = penalty_window.view((-1, self.feat_sz * self.feat_sz))
            prob_vec = F.softmax(score_vec, dim=1)
            prob_vec = prob_vec * (penalty_vec / penalty_vec.sum(dim=1, keepdim=True))
            prob_vec = prob_vec / prob_vec.sum(dim=1, keepdim=True)
        else:
            prob_vec = F.softmax(score_vec, dim=1)
        
        prob_map = prob_vec.view((-1, self.feat_sz, self.feat_sz))
        
        expected_x = torch.sum((self.coord_x * prob_vec), dim=1)
        expected_y = torch.sum((self.coord_y * prob_vec), dim=1)
        return expected_x, expected_y, prob_map


def build_bbox_head(cfg, stride):
    return CornerPredictor(
        inplanes=cfg.params.MODEL.DECODER.DIM,
        channel=cfg.params.MODEL.BBOX_HEAD.CONV1_CHANNEL,
        feat_sz=cfg.params.DATA.SEARCH.SIZE // stride,
        stride=stride,
    )


class ClsPredictor(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, num_layers=3, dropout=0., model_type='avg'):
        super().__init__()
        self.model_type = model_type
        
        if self.model_type == 'avg':
            self.fc_norm = nn.LayerNorm(input_dim)
            self.mlp = Mlp(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1, num_layers=num_layers, dropout=dropout)
        elif self.model_type == 'hs':
            self.mlp = Mlp(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1, num_layers=num_layers, dropout=dropout)
        
    def forward(self, x):
        if self.model_type == 'avg':
            x = x.mean(dim=1)
            x = self.fc_norm(x)
            pred_cls_logit = self.mlp(x)
        elif self.model_type == 'hs':
            pred_cls_logit = self.mlp(x)
        return pred_cls_logit


def build_cls_head(cfg, dim):
    return ClsPredictor(input_dim=dim, 
                        hidden_dim=cfg.params.MODEL.CLS_HEAD.HIDDEN_DIM, 
                        num_layers=cfg.params.MODEL.CLS_HEAD.NUM_LAYERS,
                        dropout=cfg.params.MODEL.CLS_HEAD.DROPOUT,
                        model_type=cfg.params.MODEL.CLS_HEAD.TYPE)
