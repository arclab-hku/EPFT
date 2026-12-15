import torch
from torch import nn


class ConvPatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding
    """
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.in_chans = in_chans
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2).contiguous()  # NCHW -> NLC
        return x


class DWSConv2d(nn.Module):
    """ Depthwise separable convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class DWSConvPatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding
    """
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768, mode='conv'):
        super().__init__()
        self.in_chans = in_chans
        self.proj = DWSConv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2).contiguous()  # NCHW -> NLC
        return x


def build_patch_embed(cfg, patch_size, in_chans, embed_dim):
    if cfg.params.MODEL.PATCH_EMBED.TYPE == 'conv':
        patch_embed = ConvPatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
    elif cfg.params.MODEL.PATCH_EMBED.TYPE == 'dwsconv':
        patch_embed = DWSConvPatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
    else:
        raise NotImplementedError(f"Unkown patch embedding type {cfg.params.MODEL.PATCH_EMBED.TYPE}")
    
    return patch_embed
