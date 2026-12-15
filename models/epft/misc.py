import math
import logging
import torch
from torch import nn
import torch.nn.functional as F
from typing import Tuple, Union
from tqdm import tqdm, trange
from torchvision.ops.misc import FrozenBatchNorm2d

from lib.utils.misc import is_main_process
from lib.utils.pos_embed import get_sinusoid_encoding_table
from data_utils.datapoints import BoundingBox
from data_utils.transforms.functional._meta import _split_event_t, _interpret_measurement
from data_utils.transforms.functional import TrilinearKernel


log = logging.getLogger(__name__)


class Mlp(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout=0.):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList()
        for i, (n, k) in enumerate(zip([input_dim] + h, h + [output_dim])):
            self.layers.append(nn.Linear(n, k))
            if i < num_layers - 1:
                self.layers.append(nn.ReLU())
                if dropout > 0:
                    self.layers.append(nn.Dropout(dropout))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class BBoxEmbedding(nn.Module):
    def __init__(self, channels, bn=True):
        super().__init__()
        n = len(channels)
        self.layers = nn.ModuleList()
        for i in range(1, n):
            self.layers.append(nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
            if i < (n-1):
                if bn:
                    self.layers.append(nn.BatchNorm1d(channels[i]))
                self.layers.append(nn.ReLU())
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Embed2Word(nn.Module):
    def __init__(self, vocab_size, weight, bias=True):
        """
        Args:
            weight (Tensor): (vocab_size, d)
        """
        super().__init__()
        self.weight = weight
        if bias:
            self.bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.register_parameter('bias', None)
        
    def forward(self, x):
        """
        Args:
            x (Tensor): (*, d)
        """
        x = F.linear(x, self.weight, self.bias)
        return x


class Word2Embed(nn.Module):
    def __init__(self, vocab_size, dim, dropout_rate=0):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        x = self.word_embeddings(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x


def generate_square_subsequent_mask(sz):
    """Generate a square mask for the sequence. The masked positions are filled with float('-inf').
        Unmasked positions are filled with float(0.0).
    """
    #each token only can see tokens before them
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask


def construct_gauss_spatial(sz: Union[int, torch.Tensor], sigma: torch.Tensor, center: torch.Tensor):
    """The origin is in the middle of the image.
    
    Args:
        sigma (Tensor): shape (n, 2)
        center (Tensor): shape (n, 2)
    """
    n = sigma.shape[0]
    if isinstance(sz, int):
        sz = torch.tensor([sz, sz]).to(sigma.device)
        
    k1 = torch.arange(-(sz[0]-1)/2, (sz[0]+1)/2).to(sigma.device)
    k2 = torch.arange(-(sz[1]-1)/2, (sz[1]+1)/2).to(sigma.device)
    
    center1 = k1.view(1, -1) - center[:, 0].view(n, 1)
    center2 = k2.view(1, -1) - center[:, 1].view(n, 1)
    
    sigma1 = sigma[:, 0].view(n, 1)
    sigma2 = sigma[:, 1].view(n, 1)
    
    g1 = torch.exp(-1.0/(2*sigma1**2) * center1**2) # / (sigma1 * (2 * math.pi)**0.5)
    g2 = torch.exp(-1.0/(2*sigma2**2) * center2**2) # / (sigma1 * (2 * math.pi)**0.5)
    
    gauss = g1.view(n, 1, -1) * g2.view(n, -1, 1)

    return gauss


def get_target_gauss(bbox: BoundingBox, feat_sz: int, sz: int, sigma_factor: float = 1/4):
    """
    Args:
        bbox (BoundingBox): shape (..., 4)
    
    Returns:
        Tensor: shape (..., feat_sz, feat_sz)
    """
    bbox = bbox.convert_to('CXCYWH')
    bbox_shape = bbox.shape
    
    # compute based on the feature map size
    pos = bbox[..., :2].view(-1, 2) * (feat_sz / sz)  
    target_sz = bbox[..., 2:].view(-1, 2) * (feat_sz / sz)
    center_bias = pos - feat_sz / 2
    sigma = target_sz * sigma_factor
    
    bbox_gauss = construct_gauss_spatial(feat_sz, sigma, center_bias)
    bbox_gauss = bbox_gauss.view(*bbox_shape[:-1], *bbox_gauss.shape[-2:])
    
    return bbox_gauss


def load_pretrained_conv(model, state_dict, in_chans, target_conv_name=None, conv_name='patch_embed.proj'):
    """Load pretrained weights from the specified conv.
    """
    if target_conv_name is None:
        target_conv_name = conv_name
    if is_main_process():
        log.info(f"Loading '{conv_name}' weights into '{target_conv_name}'")
    
    target_state_dict = {}
    conv_weight = state_dict[conv_name + '.weight']
    if in_chans == 1:
        if is_main_process():
            log.info(f"Converting first conv ({conv_name}) pretrained weights from 3 to 1 channel")
        # Some weights are in torch.half, ensure it's float for sum on CPU
        conv_type = conv_weight.dtype
        conv_weight = conv_weight.float()
        O, I, J, K = conv_weight.shape  # I=3
        conv_weight = conv_weight.sum(dim=1, keepdim=True)
        conv_weight = conv_weight.to(conv_type)
    elif in_chans != 3:
        conv_type = conv_weight.dtype
        conv_weight = conv_weight.float()
        O, I, J, K = conv_weight.shape
        # NOTE this strategy should be better than random init, but there could be other combinations of
        # the original RGB input layer weights that'd work better for specific cases.
        if is_main_process():
            log.info(f"Repeating first conv ({conv_name}) weights {in_chans} times in channel dim")
        repeat = int(math.ceil(in_chans / 3))
        conv_weight = conv_weight.repeat(1, repeat, 1, 1)[:, :in_chans, :, :]
        conv_weight *= (3 / float(in_chans))
        conv_weight = conv_weight.to(conv_type)

    target_state_dict[target_conv_name + '.weight'] = conv_weight
    target_state_dict[target_conv_name + '.bias'] = state_dict[conv_name + '.bias']
    
    missing_keys, unexpected_keys = model.load_state_dict(target_state_dict, strict=False)
    assert unexpected_keys == [], f"Unexpected keys in the model: {unexpected_keys}"


def load_pretrained_pos_embed(model, state_dict, num_patches_search=None, num_template=0, num_patches_template=None, rank=0):
    if is_main_process():
        log.info(f"Loading 'pos_embed' weights")
    
    pe = state_dict['pos_embed'][:, 1:, :]  # ignore the cls token
    b_pe, hw_pe, c_pe = pe.shape
    
    side_pe = int(math.sqrt(hw_pe))
    pe_2D = pe.reshape([b_pe, side_pe, side_pe, c_pe]).permute([0, 3, 1, 2])
    
    if num_patches_search <= 0:
        num_patches_search = None
    if num_patches_search is not None:
        side_num_patches_search = int(math.sqrt(num_patches_search))
        if side_pe != side_num_patches_search:
            pe_s_2D = nn.functional.interpolate(pe_2D, [side_num_patches_search, side_num_patches_search], align_corners=True, mode='bicubic')
            pe_s = torch.flatten(pe_s_2D.permute([0, 2, 3, 1]), 1, 2)
        else:
            pe_s = pe
    
    if num_patches_template <= 0:
        num_patches_template = None
    if num_patches_template is not None:
        side_num_patches_template = int(math.sqrt(num_patches_template))
        if side_pe != side_num_patches_template:
            pe_t_2D = nn.functional.interpolate(pe_2D, [side_num_patches_template, side_num_patches_template], align_corners=True, mode='bicubic')
            pe_t = torch.flatten(pe_t_2D.permute([0, 2, 3, 1]), 1, 2)
        else:
            pe_t = pe
        pe_t = torch.cat([pe_t,]*num_template, dim=1)
    
    if num_patches_search is not None and num_patches_template is not None:
        pe_xz = torch.cat((pe_s, pe_t), dim=1)
        model.pos_embed.data.copy_(pe_xz)
    elif num_patches_search is not None and num_patches_template is None:
        model.pos_embed.data.copy_(pe_s)
    elif num_patches_search is None and num_patches_template is not None:
        model.pos_embed.data.copy_(pe_t)


class ESTLearnableKernel(nn.Module):
    """Simple multi-layer perceptron (MLP).
    
    Input:
        normed_delta_t (Tensor): The normalized time differences.
    
    Shape:
        - Input: (*), where `*` means any number of dimensions.
        - Output: (*), same shape as the input.
    """
    def __init__(self, mlp_layers: list[int], activation: str='leakyrelu', drop: float=0.):
        """
        Args:
            mlp_layers (list): [in_channels, hidden_channels, ..., out_channels].
            activation (str): 'relu' or 'leakyrelu'.
            drop (float): dropout rate.
        """
        super().__init__()
        self.fc = nn.ModuleList()
        self.activation = _get_activation_fn(activation)
        self.dropout = nn.ModuleList()

        in_channels = mlp_layers[0]
        for out_channels in mlp_layers[1:]:
            self.fc.append(nn.Linear(in_channels, out_channels))
            self.dropout.append(nn.Dropout(drop))
            in_channels = out_channels
        
    def forward(self, x):
        x = x.unsqueeze(-1)  # (*x.shape, 1)
        for i in range(len(self.fc[:-1])):
            x = self.fc[i](x)
            x = self.activation(x)
            x = self.dropout[i](x)
        x = self.fc[-1](x)
        x = self.dropout[-1](x)
        x = x.squeeze(-1)  # restore to original shape
        return x


class EmbedMLP(nn.Module):
    def __init__(self, mlp_layers: list[int], activation: str='gelu', drop: float=0.):
        """
        Args:
            mlp_layers (list): [in_channels, hidden_channels, ..., out_channels].
            activation (str): 'relu' or 'leakyrelu'.
            drop (float): dropout rate.
        """
        super().__init__()
        self.fc = nn.ModuleList()
        self.activation = _get_activation_fn(activation)
        self.dropout = nn.ModuleList()

        in_channels = mlp_layers[0]
        for out_channels in mlp_layers[1:]:
            self.fc.append(nn.Linear(in_channels, out_channels))
            self.dropout.append(nn.Dropout(drop))
            in_channels = out_channels
        
    def forward(self, x):
        for i in range(len(self.fc[:-1])):
            x = self.fc[i](x)
            x = self.activation(x)
            x = self.dropout[i](x)
        x = self.fc[-1](x)
        x = self.dropout[-1](x)
        return x


def _get_activation_fn(activation):
    """Return an activation function given a string.
    """
    if activation == "relu":
        return nn.ReLU()
    if activation == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.1)
    if activation == "silu":
        return nn.SiLU()
    if activation == "gelu":
        return nn.GELU()
    raise RuntimeError(F"Activation should be relu/leakyrelu, not {activation}.")


def init_est_kernel(value_layer: nn.Module, tbin: int, device='cpu'):
    value_layer = value_layer.to(device)
    delta_ts = torch.zeros((2000, 1)).to(device)
    optim = torch.optim.Adam(value_layer.parameters(), lr=1e-2)
    trikernel = TrilinearKernel().to(device)

    with trange(1000, desc='Pretraining ESTLearnableKernel', ncols=100) as t:
        for i in t:
            optim.zero_grad()
            
            delta_ts.uniform_(-1, 1)
            
            """The time constant is the same as a bin width, which is 1/nbin, thus
            normed_delta_ts = delta_ts / (1/nbin) = delta_ts * self.nbin.
            Note that the time constant is 1/(nbin-1) in the original EST implementation.
            """
            normed_delta_ts = delta_ts * tbin
            
            # gt
            gt_values = trikernel(normed_delta_ts)
            
            # pred
            values = value_layer(delta_ts)

            # optimize
            loss = (values - gt_values).pow(2).sum()
            loss.backward()
            optim.step()
            
            t.set_postfix(loss=loss.item())


def multi_hot(labels: torch.LongTensor, num_classes=-1):
    """Generate multi-hot labels.
    
    Args:
        labels (torch.LongTensor): The input labels with shape (N, K). The class indices should be 
            in the range [0, C-1] and -1 in the labels means the class is ignored and is used as padding.
        num_classes (int): The number of classes.
        
    Returns:
        torch.Tensor: The multi-hot labels with shape (N, C).
    """
    if num_classes == -1:
        num_classes = labels.max().item() + 2  # +1 for the padding class
    else:
        num_classes += 1
    tmp = labels + 1
    multi_hot = torch.zeros((labels.shape[0], num_classes), dtype=torch.float32, device=labels.device)
    multi_hot.scatter_(1, tmp.long(), 1)
    multi_hot = multi_hot[:, 1:]
    
    return multi_hot


class KalmanFilter:
    def __init__(self, dt, process_variance, measurement_variance):
        self.dt = dt

        self.F = torch.tensor([[1, 0, 0, 0, dt, 0, 0, 0],
                               [0, 1, 0, 0, 0, dt, 0, 0],
                               [0, 0, 1, 0, 0, 0, dt, 0],
                               [0, 0, 0, 1, 0, 0, 0, dt],
                               [0, 0, 0, 0, 1, 0, 0, 0],
                               [0, 0, 0, 0, 0, 1, 0, 0],
                               [0, 0, 0, 0, 0, 0, 1, 0],
                               [0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32)

        self.H = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0],
                               [0, 1, 0, 0, 0, 0, 0, 0],
                               [0, 0, 1, 0, 0, 0, 0, 0],
                               [0, 0, 0, 1, 0, 0, 0, 0]], dtype=torch.float32)

        self.Q = process_variance * torch.eye(8, dtype=torch.float32)

        self.R = measurement_variance * torch.eye(4, dtype=torch.float32)

        self.P = torch.eye(8, dtype=torch.float32)

        self.x = torch.zeros(8, dtype=torch.float32)

    def f(self, x):
        return torch.matmul(self.F, x)

    def h(self, x):
        return torch.matmul(self.H, x)

    def jacobian_f(self, x):
        return self.F

    def jacobian_h(self, x):
        return self.H

    def predict(self):
        self.x = self.f(self.x)
        F = self.jacobian_f(self.x)
        self.P = torch.matmul(torch.matmul(F, self.P), F.T) + self.Q

    def update(self, z):
        H = self.jacobian_h(self.x)
        y = z - self.h(self.x)
        S = torch.matmul(torch.matmul(H, self.P), H.T) + self.R
        K = torch.matmul(torch.matmul(self.P, H.T), torch.inverse(S))
        self.x = self.x + torch.matmul(K, y)
        I = torch.eye(8, dtype=torch.float32)
        self.P = torch.matmul((I - torch.matmul(K, H)), self.P)

    def step(self, bbox):
        z = torch.tensor(bbox, dtype=torch.float32)
        self.predict()
        self.update(z)

        # (cx, cy, w, h)
        return self.x[:4]
