import os
import torch
import logging
import torch_scatter
from torch import nn
from timm.layers import Mlp
from timm.models.layers import trunc_normal_

from data_utils import Event
from data_utils.transforms.functional import event_field, resize_image_tensor, restore_event_field
from lib.utils.misc import is_main_process
from lib.utils.pos_embed import get_sinusoid_encoding_table
from .misc import ESTLearnableKernel, init_est_kernel, EmbedMLP


log = logging.getLogger(__name__)


class HCEventEmbed(nn.Module):
    """Handcrafted event embedding."""
    def __init__(self, aggregation_mode: str, tbin: int = None, t_landmark_side: str = 'right'):
        """
        Args:
            aggregation_mode (str): Aggregation mode for event datapoint. Supported modes are:
                'vis_frame', 'frame', 'count_image', 'timestamp_image', 'simplified_timesurface', 'TSLTD', 
                'voxel', 'aggregation', 'EST_t_constant', 'EST_t_exp', 'EST_t_linear', 'EST_t_trilinear'.
        """
        super().__init__()
        if aggregation_mode not in Event.aggregation_mode:
            raise ValueError(f"Event datapoint doesn't support aggregation mode '{aggregation_mode}'")
        self.aggregation_mode = aggregation_mode
        self.t_landmark_side = t_landmark_side
        if tbin is None:
            self.tbin = Event.aggregation_tbins[aggregation_mode]  # default temporal bin size
        else:
            self.tbin = tbin
        self.channel_per_tbin = Event.aggregation_channel_per_tbin[aggregation_mode]
        self.dim = self.tbin * self.channel_per_tbin
    
    def forward(self, event: Event):
        output = getattr(event, self.aggregation_mode)(tbin=self.tbin, t_landmark_side=self.t_landmark_side)  # (..., tbin*c, h, w)
        
        if self.aggregation_mode in ['vis_frame', 'aggregation', 'TSLTD']:
            output = output / 255.  # normalize to [0, 1]
        
        return output


class EST(nn.Module):
    """Event spike tensor.
    """
    def __init__(self, 
                 tbin: int = 9, 
                 mlp_layers: list[int] = [1, 100, 100, 1], 
                 t_landmark_side: str = 'right', 
                 use_event_t_range: bool = False):
        """
        Args:
            tbin (int): discretization temporal bins
            max_num_events (int): Maximum number of events to keep. If -1, all events are kept.
        """
        super().__init__()
        self.tbin = tbin
        self.value_layer = ESTLearnableKernel(mlp_layers, 'leakyrelu')
        self.measurement = {'timestamp': None}
        self.t_landmark_side = t_landmark_side
        self.use_event_t_range = use_event_t_range
        self.channel_per_tbin = 2
        self.dim = self.tbin * self.channel_per_tbin
    
    def forward(self, event: Event):
        output, base_val = event_field(
            event.data, 
            event.spatial_size, 
            measurement=self.measurement, 
            kernel=self.value_layer, 
            tbin=self.tbin, 
            t_landmark_side=self.t_landmark_side, 
            event_t_range=event.t_range if self.use_event_t_range else None, 
        )  # output shape (..., tbin, 2, 1, h, w)
        
        output = output.flatten(-5, -4)  # (..., tbin*2, 1, h, w)
        output = restore_event_field(output, event.spatial_size, event.target_size)
        output = output.squeeze(-3)  # (..., tbin*2, h, w)
        
        return output


def conv(
    in_planes, 
    out_planes, 
    kernel_size=3, 
    stride=1, 
    padding=1, 
    dilation=1,
    bias=True,
):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, 
                  padding=padding, dilation=dilation, bias=bias),
        nn.BatchNorm2d(out_planes),
        nn.ReLU()
    )


class EventEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        t = 2 * (torch.arange(dim, dtype=torch.float32) // 2)
        t =  t / dim
        t = 1. / (10000 ** t)
        self.register_buffer('t', t)
    
    def forward(self, tp):
        ts = tp[:, 0]
        ps = (tp[:, 1] * 2) - 1  # from p in {0, 1} to {-1, 1}
        embed = torch.einsum('i,j->ij', ts, self.t)  # (n, d)
        embed[:, 0::2] = embed[:, 0::2].sin()
        embed[:, 1::2] = embed[:, 1::2].cos()
        embed = embed * ps[:, None]
        return embed


class EPF(nn.Module):
    """Event perturbation field.
    """
    def __init__(self, 
                 dim: int = 3,
                 num_heads: int = 1,
                 proj_drop: float = 0.,
                 mlp_ratio: int = 4,
                 depth: int = 3,
                 window_size: int = 1,
                 sincos_embed: bool = False, 
                 norm: str = None,
                 act: str = None,
                 stable: bool = True, 
                 t_landmark_flag: str = None,   # 'left', 'right', 'mlp'
                 spa_act: bool = False,
                 manual_norm: bool = False,
                 spa_output_act: bool = False):
        """
        Args:
            embed_mlp (list): [hidden_channels, ...].
            stable (bool): If False, use fast version of batched implementation but with unstable memory GPU usage because of different origin spatial sizes of each segment.
        """
        super().__init__()
        self.dim = dim
        self.sincos_embed = sincos_embed
        if sincos_embed is False:
            self.embed = nn.Linear(2, dim, bias=True)
        else:
            self.embed = EventEmbed(dim)
        
        self.event_probe = nn.Parameter(torch.zeros(dim))
        
        self.blocks = nn.ModuleList([
            EPFBlock(dim=dim, num_heads=num_heads, proj_drop=proj_drop, mlp_ratio=mlp_ratio, t_landmark_flag=t_landmark_flag) 
            for _ in range(depth)]
        )
        self.window_size = window_size
        if window_size > 1:
            self.window_pos_embed = nn.Parameter(torch.zeros(self.window_size, self.window_size, dim))
        
        self.depth = depth
        if norm == 'in':
            self.norm = nn.InstanceNorm2d(dim)
        elif norm == 'bn':
            self.norm = nn.BatchNorm2d(dim)
        else:
            self.norm = None
        
        if act == 'relu':
            self.act = nn.ReLU()
        elif act == 'tanh':
            self.act = nn.Tanh()
        elif act == 'softsign':
            self.act = nn.Softsign()
        else:
            self.act = None
        
        if spa_act:
            self.spa_act = nn.Sequential(
                conv(dim, 2*dim),
                nn.Conv2d(2*dim, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )
        else:
            self.spa_act = None
        
        if spa_output_act:
            self.spa_output_act = nn.Sequential(
                conv(dim, dim),
                conv(dim, dim),
                nn.Conv2d(dim, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )
        else:
            self.spa_output_act = None
        
        if manual_norm:
            self.manual_norm = MinMaxNormLayer()
        else:
            self.manual_norm = None
        
        self.stable = stable
        self.initialize_weights()
    
    def initialize_weights(self):
        if self.event_probe is not None:
            trunc_normal_(self.event_probe, std=.02)
        if self.window_size > 1:
            # window_pos_embed = torch.from_numpy(get_2d_sincos_pos_embed(self.dim, self.window_size)).float()
            window_pos_embed = torch.from_numpy(get_sinusoid_encoding_table(self.window_size ** 2, self.dim)).float()
            self.window_pos_embed.data.copy_(window_pos_embed.view(self.window_size, self.window_size, self.dim))

    def forward(self, event: Event):
        """
        Returns:
            epf (Tensor): (dim, H, W)
        """
        dtype = torch.float32
        device = event.device
        
        extra_n_dim = event.shape[-1] - 4
        if extra_n_dim == 0:
            extra_size = ()
        else:
            extra_size = event.n_seg
        
        spatial_size_tensor = torch.tensor(event.spatial_size).view(-1, 2)  # (n_seg, 2)
        num_seg = spatial_size_tensor.shape[0]
        uni_spatial_size = torch.unique(spatial_size_tensor, dim=0)
        num_uni_spatial_size = uni_spatial_size.shape[0]
        if num_uni_spatial_size > 1 and event.target_size is None:
            raise ValueError(f"The target size should be specified when the spatial size is not uniform: {spatial_size_tensor}.")
        
        # init epf
        if num_seg == 1:
            output_size = tuple(spatial_size_tensor[0].int().tolist())
            epf = torch.zeros(*(extra_size + output_size), self.dim, device=device)
        else:
            if self.stable:
                epf_list = [torch.zeros(*(spatial_size_tensor[i].tolist() + [self.dim]), device=device) for i in range(num_seg)]
            else:
                max_spatial_size = spatial_size_tensor.max(dim=0).values
                output_size = tuple(max_spatial_size.int().tolist())
                epf = torch.zeros(*(extra_size + output_size), self.dim, device=device)
        
        if event.shape[0] == 0:  # no event
            if event.target_size is not None:
                epf = torch.zeros(*extra_size, self.dim, *event.target_size, device=device)
            else:
                epf = torch.zeros(*extra_size, self.dim, *uni_spatial_size[0].tolist(), device=device)
            epf = epf.view(-1, *epf.shape[-3:])  # (x, C, H, W)
        else:
            # get unique coordinates and indices
            extra_id = event.data[:, :extra_n_dim].int()
            yx = event.data[:, [-3, -4]].int()
            idyx = torch.cat([extra_id, yx], dim=-1)  # each row means (id1, id2, ..., y, x)
            uni_id, inverse_id, uni_counts = torch.unique(idyx, return_inverse=True, return_counts=True, dim=0)
            N_uni = uni_id.shape[0]
            
            if num_seg > 1 and self.stable:
                extra_id_strides = torch.cumprod(torch.tensor([*extra_size, 1], device=device).flip(-1), dim=-1).flip(-1)[..., 1:]
                id_encode = (uni_id[:, :extra_n_dim] * extra_id_strides).sum(dim=-1)
                uni_id_encode, uni_id_counts = torch.unique(id_encode, return_counts=True, dim=0)
                counts_table = torch.full((num_seg,), 0, dtype=torch.long, device=device)
                counts_table[uni_id_encode] = uni_id_counts
            
            # forward blocks
            event_embed = self.embed(event.data[:, -2:].to(dtype))  # (N, dim)
            tgt_uni = self.event_probe.repeat(N_uni, 1)  # (N_uni, dim)
            for i in range(self.depth):
                tgt_uni = self.blocks[i](tgt_uni=tgt_uni, memory=event_embed, inverse_ind=inverse_id, time=event.data[:, -2])  # (N_uni, dim)
                
                if self.spa_act is not None:
                    # draw value into epf
                    if num_seg == 1 or not self.stable:
                        uni_coords = uni_id.long().unbind(dim=-1)  # each row means (id1, id2, ..., y, x)
                        epf[uni_coords] = tgt_uni  # epf shape (..., H, W, C)
                        epf = epf.view(-1, *epf.shape[-3:]).permute(0, 3, 1, 2)  # (x, C, H, W)
                        epf = epf * self.spa_act(epf)
                        epf = epf.permute(0, 2, 3, 1).reshape(*extra_size, *epf.shape[-2:], self.dim)  # (..., H, W, C)
                        tgt_uni = epf[uni_coords]
                    else:
                        for i in range(num_seg):
                            c12 = torch.cat([torch.zeros((1,), dtype=torch.long, device=device), counts_table.cumsum(dim=0)])
                            epf_list[i][uni_id[c12[i]:c12[i+1], -2:].long().unbind(dim=-1)] = tgt_uni[c12[i]:c12[i+1]]  # shape (H, W, C)
                            epf_list[i] = epf_list[i].view(-1, *epf_list[i].shape[-3:]).permute(0, 3, 1, 2)  # (x, C, H, W)
                            epf_list[i] = epf_list[i] * self.spa_act(epf_list[i])
                            epf_list[i] = epf_list[i][0].permute(1, 2, 0)  # (H, W, C)
                            tgt_uni[c12[i]:c12[i+1]] = epf_list[i][uni_id[c12[i]:c12[i+1], -2:].long().unbind(dim=-1)]
            
            # draw value into the event perturbation field and conv to get the final tgt
            if num_seg == 1 or not self.stable:
                if self.spa_act is None:
                    uni_coords = uni_id.long().unbind(dim=-1)  # each row means (id1, id2, ..., y, x)
                    epf[uni_coords] = tgt_uni  # epf shape (..., H, W, C)
                epf = epf.permute(*range(len(epf.shape))[:-3], -1, -3, -2)  # (..., C, H, W)
            else:
                for i in range(num_seg):
                    if self.spa_act is None:
                        c12 = torch.cat([torch.zeros((1,), dtype=torch.long, device=device), counts_table.cumsum(dim=0)])
                        epf_list[i][uni_id[c12[i]:c12[i+1], -2:].long().unbind(dim=-1)] = tgt_uni[c12[i]:c12[i+1]]  # shape (H, W, C)
                    epf_list[i] = epf_list[i].permute(2, 0, 1)  # (C, H, W)
            
            if num_uni_spatial_size == 1 and event.target_size is not None:
                if num_seg > 1 and self.stable:
                    epf = torch.stack(epf_list, dim=0)
                epf = epf.view(-1, *epf.shape[-3:])
                epf = resize_image_tensor(epf, event.target_size)
            else:
                if self.stable:
                    epf = torch.stack([resize_image_tensor(epf_list[i], event.target_size) for i in range(num_seg)], dim=0)
                else:
                    num_spatial_size = spatial_size_tensor.shape[0]
                    epf = torch.stack([
                            resize_image_tensor(epf[i, ..., :spatial_size_tensor[i, 0], :spatial_size_tensor[i, 1]], event.target_size) 
                            for i in range(num_spatial_size)
                        ], dim=0)
        
        if self.manual_norm is not None:
            epf = self.manual_norm(epf)
        if self.norm is not None:
            epf = self.norm(epf)
        if self.act is not None:
            epf = self.act(epf)
        if self.spa_output_act is not None:
            act = self.spa_output_act(epf)
            epf = epf * act
        
        epf = epf.view(*extra_size, *epf.shape[-3:])
        return epf


class MinMaxNormLayer(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        """
        Args:
            x: (N, C, H, W)
        """
        x_shape = x.shape
        x = x.reshape(x_shape[0], -1)
        for i in range(x.shape[0]):
            nozero_mask = (x[i] != 0)
            num_nonzeros = nozero_mask.sum(dim=-1)
            if torch.all(num_nonzeros > 0):
                vx_max = x[i][nozero_mask].max(dim=-1)[0]
                vx_min = x[i][nozero_mask].min(dim=-1)[0]
                x[i][nozero_mask] = (x[i][nozero_mask] - vx_min) / (vx_max - vx_min + 1e-6)
        x = x.reshape(x_shape)
        return x


class EPFBlock(nn.Module):
    def __init__(self, 
                 dim: int = 9,
                 num_heads: int = 3,
                 proj_drop: float = 0.,
                 mlp_ratio: int = 4, 
                 t_landmark_flag: str = None):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, 2 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        self.t_landmark_flag = t_landmark_flag
        if t_landmark_flag == 'mlp':
            self.time_prior = nn.Sequential(nn.Linear(1, dim), nn.ReLU(), nn.Linear(dim, num_heads), nn.Sigmoid())
        
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=proj_drop,
        )
        
        self.norm1 = nn.LayerNorm(self.dim)
        self.norm2 = nn.LayerNorm(self.dim)

    def forward(self, 
                tgt_uni: torch.Tensor, 
                memory: torch.Tensor, 
                inverse_ind: torch.Tensor, 
                time: torch.Tensor = None):
        """
        Args:
            tgt_uni (Tensor): (N_uni, dim)
            memory (Tensor): (N, dim)
            inverse_ind (Tensor): (N,), the indices to restore the original order of the unique coordinates
        
        Returns:
            tgt (Tensor): (N_uni, dim)
            all_events_attn (Tensor): (N, num_heads)
        """
        device = tgt_uni.device
        N_uni = tgt_uni.shape[0]
        N = memory.shape[0]
        
        tgt_uni2 = self.q(tgt_uni).reshape(N_uni, self.num_heads, self.head_dim).permute(1, 0, 2)  # (num_heads, N_uni, head_dim)
        kv = self.kv(memory).reshape(N, 2, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k, v = kv.unbind(0)  # (num_heads, N, head_dim)
        
        if self.t_landmark_flag == 'left':
            v = (1 - time.unsqueeze(-1)) * v
        elif self.t_landmark_flag == 'right':
            v = time.unsqueeze(-1) * v
        elif self.t_landmark_flag == 'mlp':
            v = self.time_prior(time.unsqueeze(-1)).transpose(0,1).unsqueeze(-1) * v
        
        event_attn = torch.sum(tgt_uni2[:, inverse_ind] * k, dim=-1, keepdim=True)  # (num_heads, N, 1)
        event_attn_softmax = torch_scatter.scatter_softmax(event_attn, inverse_ind, dim=1)  # (num_heads, N, 1)
        
        tgt_uni2 = torch.zeros((self.num_heads, N_uni, self.head_dim), device=device)
        tgt_uni2.index_add_(dim=1, index=inverse_ind, source=event_attn_softmax * v)
        tgt_uni2 = tgt_uni2 * self.scale
        # or
        # tgt2 = torch_scatter.scatter(event_attn_softmax * v, inverse_ind, dim=1) * self.scale
        
        tgt_uni2 = tgt_uni2.transpose(0, 1).reshape(N_uni, self.dim)  # (N_uni, dim)
        tgt_uni2 = self.proj_drop(self.proj(tgt_uni2))  # (N_uni, dim)
        
        # add & norm
        tgt_uni = tgt_uni + tgt_uni2
        tgt_uni = self.norm1(tgt_uni)
        
        # feed-forward + add & norm
        tgt_uni = tgt_uni + self.mlp(tgt_uni)
        tgt_uni = self.norm2(tgt_uni)
        
        return tgt_uni


def build_event_embed(cfg, train=True):
    if cfg.params.MODEL.EVENT_EMBED.TYPE == 'hc':
        event_embed = HCEventEmbed(aggregation_mode=cfg.params.MODEL.EVENT_EMBED.AGGREGATION_MODE,
                                   tbin=cfg.params.MODEL.EVENT_EMBED.get('TBIN', None),
                                   t_landmark_side=cfg.params.MODEL.EVENT_EMBED.T_LANDMARK_SIDE)

    elif cfg.params.MODEL.EVENT_EMBED.TYPE == 'est':
        event_embed = EST(tbin=cfg.params.MODEL.EVENT_EMBED.TBIN,
                          mlp_layers=cfg.params.MODEL.EVENT_EMBED.MLP_LAYERS,
                          t_landmark_side=cfg.params.MODEL.EVENT_EMBED.T_LANDMARK_SIDE,
                          use_event_t_range=cfg.params.MODEL.EVENT_EMBED.USE_EVENT_T_RANGE)
        
        if train and cfg.params.MODEL.EVENT_EMBED.PRETRAIN_KERNEL and is_main_process():
            if cfg.params.MODEL.EVENT_EMBED.PRETRAIN_KERNEL_FILE is None:
                model_dir = os.path.join(torch.hub.get_dir(), 'checkpoints')
                pretrain_kernel_file = os.path.join(model_dir, 'est_pretrained_kernel.pth')
                
            if os.path.isfile(pretrain_kernel_file):
                log.info(f"Loading pretrained weights for EST kernel from {pretrain_kernel_file}")
                event_embed.value_layer.load_state_dict(torch.load(pretrain_kernel_file))
            else:
                log.info(f"Pretraining and loading weights for EST kernel")
                model_dir = os.path.dirname(pretrain_kernel_file)
                if not os.path.exists(model_dir):
                    os.makedirs(model_dir)
                init_est_kernel(event_embed.value_layer, event_embed.tbin, device='cuda')
                torch.save(event_embed.value_layer.state_dict(), pretrain_kernel_file)
                
            for module in event_embed.value_layer.modules():
                if isinstance(module, nn.Linear):
                    module.skip_init = True
    
    elif cfg.params.MODEL.EVENT_EMBED.TYPE == 'epf':
        event_embed = EPF(dim=cfg.params.MODEL.EVENT_EMBED.DIM,
                          num_heads=cfg.params.MODEL.EVENT_EMBED.NHEAD,
                          proj_drop=cfg.params.MODEL.EVENT_EMBED.PROJ_DROP,
                          mlp_ratio=cfg.params.MODEL.EVENT_EMBED.MLP_RATIO,
                          depth=cfg.params.MODEL.EVENT_EMBED.DEPTH,
                          sincos_embed=cfg.params.MODEL.EVENT_EMBED.SINCOS_EMBED,
                          norm=cfg.params.MODEL.EVENT_EMBED.NORM,
                          act=cfg.params.MODEL.EVENT_EMBED.ACT,
                          stable=cfg.params.MODEL.EVENT_EMBED.STABLE,
                          t_landmark_flag=cfg.params.MODEL.EVENT_EMBED.T_LANDMARK_FLAG,
                          spa_act=cfg.params.MODEL.EVENT_EMBED.SPA_ACT,
                          manual_norm=cfg.params.MODEL.EVENT_EMBED.MANUAL_NORM,
                          spa_output_act=cfg.params.MODEL.EVENT_EMBED.SPA_OUTPUT_ACT)
    
    else:
        raise ValueError(f"Unsupported event embedding type '{cfg.params.MODEL.EVENT_EMBED.TYPE}'")
    
    return event_embed
