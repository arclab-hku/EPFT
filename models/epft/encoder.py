import torch
import torch.nn as nn
from functools import partial
from typing import Callable, Optional
from timm.models.vision_transformer import Block


class ViTBlock(nn.Module):
    """ Vision Transformer Blocks
    """
    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.,
        proj_drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        norm_layer: Optional[Callable] = nn.LayerNorm,
        arch: Optional[str] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.arch = arch
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                qk_norm=False,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x


_vit_cfg = {
    'vit_base_patch16': dict(patch_size=16, embed_dim=768, depth=12, num_heads=12,
                             url='https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth'),
    'vit_large_patch16': dict(patch_size=16, embed_dim=1024, depth=24, num_heads=16,
                              url='https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_large.pth'),
    'vit_huge_patch14': dict(patch_size=14, embed_dim=1280, depth=32, num_heads=16,
                             url='https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_huge.pth'),
}


def build_vitencoder(cfg):
    arch = cfg.params.MODEL.ENCODER.TYPE
    if arch not in _vit_cfg.keys():
        raise ValueError()
    encoder = ViTBlock(embed_dim=_vit_cfg[arch]['embed_dim'],
                       depth=_vit_cfg[arch]['depth'],
                       num_heads=_vit_cfg[arch]['num_heads'],
                       arch=arch)
    return encoder
