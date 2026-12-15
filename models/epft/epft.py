import math
import logging
import torch
from torch import nn, Tensor
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
from timm.models.layers import trunc_normal_
from typing import Optional, Union

from data_utils.datapoints import Event, BoundingBox
from lib.utils.misc import is_main_process
from lib.utils.checkpoint import load_checkpoint
from .event_embed import EPF, build_event_embed
from .patch_embed import build_patch_embed
from .encoder import ViTBlock, build_vitencoder, _vit_cfg
from .decoder import Decoder, build_decoder
from .head import build_bbox_head, build_cls_head
from .misc import load_pretrained_conv, load_pretrained_pos_embed, Mlp, construct_gauss_spatial


log = logging.getLogger(__name__)


class EPFT(nn.Module):
    """Base class for EPFT."""
    def __init__(
        self,
        event_embed: EPF,
        patch_embed: nn.Module,
        encoder: ViTBlock,
        decoder: Decoder,
        bbox_head: nn.Module,
        cls_head: Union[nn.Module, None],
        size_x: int = 256,
        size_z: int = 128,
        nz: int = 1,
        np: int = 0,
        np_sigma_factor: float = 1/4,
        add_seg_id: bool = True,
    ):
        super().__init__()
        self.event_embed = event_embed
        self.patch_embed = patch_embed
        self.encoder = encoder
        self.decoder = decoder
        self.bbox_head = bbox_head
        self.cls_head = cls_head
        
        self.d_enc = encoder.embed_dim
        self.d_dec = decoder.d_model
        
        self.size_x = size_x  # size of search event segments
        self.size_z = size_z  # size of memory event segments
        self.nz = nz  # num of memory event segments
        
        self.np = np  # num of prior bboxes to use
        self.np_sigma_factor = np_sigma_factor
        
        self.add_seg_id = add_seg_id
        
        # Position Embedding for patch embeddings
        patch_size=_vit_cfg[encoder.arch]['patch_size']
        self.feat_sz_x = self.size_x // patch_size
        self.Lx = self.feat_sz_x ** 2
        self.feat_sz_z = self.size_z // patch_size
        self.Lz = self.feat_sz_z ** 2 if self.nz > 0 else 0
        self.pos_embed = nn.Parameter(torch.zeros(1, self.Lx + self.nz * self.Lz, self.d_enc))
        if self.nz == 0:
            self.add_seg_id = False  # no need to add segment id embedding
        if self.add_seg_id:
            self.id_embed = nn.Parameter(torch.zeros(1, 1 + (self.nz > 0), self.d_enc))
        
        # BBox Encoding
        if self.np > 0:
            self.np_encoding = Mlp(self.Lz, self.d_dec, self.d_dec, 1, False)
        else:
            self.np_encoding = None
        
        # Bottleneck for adjusting the encoder output dimension to the decoder input dimension
        if self.d_enc != self.d_dec:
            self.enc2dec_bottleneck = nn.Linear(self.d_enc, self.d_dec)
        
        # Decoder
        self.target_token = nn.Parameter(torch.zeros(1, 1, self.d_dec))
        self.L_dec = self.np + 1
        self.dec_query_pos = nn.Parameter(torch.zeros(1, self.L_dec, self.d_dec))
        self.dec_memory_pos = nn.Parameter(torch.zeros(1, self.Lx, self.d_dec))
        
        self.apply(self._init_weights)
        self.init_weights()
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear) and not hasattr(module, 'skip_init'):
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def init_weights(self):
        trunc_normal_(self.pos_embed, std=.02)
        if self.add_seg_id:
            trunc_normal_(self.id_embed, std=.02)
        
        if self.np_encoding is not None:
            for p in self.np_encoding.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        
        trunc_normal_(self.target_token)
        trunc_normal_(self.dec_query_pos)
        trunc_normal_(self.dec_memory_pos)
    
    def bbox_embedding(self, bbox: BoundingBox, feat_sz: int, sz: int):
        B, n, np = bbox.shape[:-1]
        assert n == 1, f"Only support n=1, but got n={n}"
        bbox_cxcywh = bbox.convert_to('CXCYWH')
        # compute based on the feature map size
        pos = bbox_cxcywh.data[..., :2].view(-1, 2) * (feat_sz / sz)
        sz = bbox_cxcywh.data[..., 2:].view(-1, 2) * (feat_sz / sz)
        center_bias = pos - feat_sz / 2
        sigma = sz * self.np_sigma_factor
        bbox_gauss = construct_gauss_spatial(feat_sz, sigma, center_bias)
        bbox_gauss = bbox_gauss.view(B, n, np, *bbox_gauss.shape[-2:])  # (B, n, np, feat_sz, feat_sz)
        bbox_enc = self.np_encoding(bbox_gauss.view(B, n, np, -1))  # (B, n, np, d_enc)
        return bbox_enc
    
    def prepare_dec_embeddings(self, np_bbox: BoundingBox, nx: int = 1, np: Optional[int] = None):
        B, n = np_bbox.shape[:2]
        assert n == 1, f"Only support n=1, but got n={n}"
        if np is None:
            np = np_bbox.shape[-2]
        if np > 0:
            prior_seqs = self.bbox_embedding(np_bbox, self.feat_sz_z, self.size_z)  # (B, 1, np, d_dec)
            dec_seqs = prior_seqs.view(B, np, self.d_dec)  # (B, np, d_dec)
            dec_seqs = torch.cat([dec_seqs, self.target_token.expand(B, 1, self.d_dec)], dim=1)  # (B, np+1, d_dec)
        else:
            dec_seqs = self.target_token.expand(B, 1, self.d_dec)  # (B, 1, d_dec)
        
        dec_seqs = torch.repeat_interleave(dec_seqs, nx, dim=0)  # (B*nx, np+1, d_dec)
        
        return dec_seqs
    
    def gen_seq_mask(self, sz: int, num_visible_pre_bbox: int):
        mask = torch.zeros(sz, sz)
        
        num_invisible_pre_seq = max(self.np - num_visible_pre_bbox, 0)
        mask[:, :num_invisible_pre_seq] = 1
        
        # True indicates that the corresponding position is not allowed to attend.
        mask = torch.zeros_like(mask).masked_fill_(mask.bool(), float("-inf"))
        return mask
    
    def xz_combine(self, nx: int, x_feat: Tensor, nz: int = 0, z_feat: Optional[Tensor] = None):
        """
        Args:
            x_feat (Tensor): Patches of x with shape (B*nx, Lx, d)
            z_feat (Optional[Tensor], optional): shape (B*nz, Lz, d). Defaults to None.
        """
        if nz > 0:
            x_feat = x_feat.view(-1, nx, self.Lx, self.d_enc)
            z_feat = z_feat.view(-1,  1, nz * self.Lz, self.d_enc)
            x_feat = torch.cat([x_feat, z_feat.expand(-1, nx, -1, -1)], dim=2)  # (B, nx, Lx+nz*Lz, d)
            xz_feat = x_feat.view(-1, self.Lx + nz * self.Lz, self.d_enc)  # (B*nx, Lx+nz*Lz, d)
        else:
            xz_feat = x_feat
        
        return xz_feat
    
    def forward_encoder(self, xz_feat: Tensor):
        """
        Args:
            xz_feat: shape (B*nx, L, d), L = Lx or Lx+nz*Lz
        Returns:
            xz: shape (B*nx, L, d)
        """
        if self.add_seg_id:
            id_embed = torch.cat([self.id_embed[:, 0:1].expand(-1, self.Lx, -1), 
                                  self.id_embed[:, 1:2].expand(-1, self.nz * self.Lz, -1)], dim=1)
            xz_feat_with_pos = xz_feat + self.pos_embed + id_embed
        else:
            xz_feat_with_pos = xz_feat + self.pos_embed
        
        xz = self.encoder(xz_feat_with_pos)  # (B*nx, L, d)
        
        return xz
    
    def forward_decoder(self, tgt: Tensor, xz: Tensor, np: int = 0, penalty_window: Optional[Tensor] = None):
        """
        Args:
            tgt (Tensor): shape (b, L_dec, d)
            xz (Tensor): shape (b, L, d)
            np (int): num_visible_pre_bbox
        
        Returns:
            Tensor: shape (b, 1, 4)
            Tensor: shape (b, 1, 1)
        """
        # Align the dimensions of the encoder and decoder
        memory = xz[:, :self.Lx]
        if self.d_enc != self.d_dec:
            memory = self.enc2dec_bottleneck(memory)  # (b, Lx, d_dec)
        
        tgt_mask = self.gen_seq_mask(self.L_dec, np).to(tgt.device)  # (L_dec, L_dec)
        
        # output shape: (1, b, L_dec, d_dec)
        hs = self.decoder(tgt=tgt.permute(1,0,2),  # batch_first=False
                          memory=memory.permute(1,0,2),
                          pos=self.dec_memory_pos.permute(1,0,2),
                          query_pos=self.dec_query_pos.permute(1,0,2),
                          tgt_mask=tgt_mask)
        hs = hs[-1, :, -1:, :]  # only the last token is needed
        
        # Head prediction
        pred_bbox = self.forward_bbox_head(hs, memory, penalty_window)  # (B*nx, 1, 4), (B*nx, 1)
        
        if self.cls_head is not None:
            if self.cls_head.model_type == 'avg':
                pred_cls_logit = self.cls_head(xz[:, :self.Lx])  # (B*nx, 1, 1)
            elif self.cls_head.model_type == 'hs':
                pred_cls_logit = self.cls_head(hs)
        else:
            pred_cls_logit = None
        
        return pred_bbox, pred_cls_logit
    
    def forward_bbox_head(self, hs, memory, penalty_window):
        enc_output = memory  # (b, L, d)
        dec_output = hs.transpose(1, 2)  # (b, d, Lh), Lh=1
        att = torch.matmul(enc_output, dec_output)  # (b, L, Lh)
        # (b, L, d, 1) (b, L, 1, Lh) -> (b, L, d, Lh) -> (b, Lh, d, L)
        output = (enc_output.unsqueeze(-1) * att.unsqueeze(-2)).permute((0, 3, 2, 1)).contiguous()
        bs, nq, d, hw = output.size()
        output_feat = output.view(-1, d, self.feat_sz_x, self.feat_sz_x)  # (b, d, H, W)
        
        pred_bbox = self.bbox_head(output_feat, penalty_window).view(bs, nq, 4)  # (b, Lh, 4)
        return pred_bbox
    
    def forward(self, event: Event, template_event: Event, np_bbox: BoundingBox, np: int = 0):
        """
        Args:
            event (Event): The input event data with `B` batches, each with `nx` consecutive segments.
            template_event (Event): The input event memory data.
            np_bbox (BoundingBox): The prior bounding boxes with shape (B, nz, k, 4).
                `k` means the number of prior bounding boxes, and `bbox_start[:,:,-1,:]` means the latest bbox.
        """
        x, z = event, template_event
        B, nx = x.n_seg
        nz = self.nz
        if self.np == 0:
            np_bbox = BoundingBox.wrap_like(np_bbox, torch.zeros(B, 1, 0, 4))
        else:
            np_bbox = BoundingBox.wrap_like(np_bbox, np_bbox.data[:, -1:])  # (B, 1, np, 4)
        
        # 1. Event Embedding
        x_event_feat = self.event_embed(x)  # (B, nx, C, H, W)
        if nz > 0 and z is not None:
            z_event_feat = self.event_embed(z)  # (B, nz, C, H, W)
        else:
            z_event_feat = None
        
        # 2. Patch Embedding
        x_feat = self.patch_embed(x_event_feat.reshape(-1, *x_event_feat.shape[-3:]))  # (B*nx, Lx, d)
        if z_event_feat is not None:
            z_feat = self.patch_embed(z_event_feat.reshape(-1, *z_event_feat.shape[-3:]))  # (B*nz, Lz, d)
        else:
            z_feat = None
        
        # 3. Combine search and memory feats
        xz_feat = self.xz_combine(nx, x_feat, nz, z_feat)  # (B*nx, L, d), L = Lx or Lx+nz*Lz
        
        # 4. Encoder
        xz = self.forward_encoder(xz_feat)  # (B*nx, Lx, d)
        
        # 5. Decoder
        tgt = self.prepare_dec_embeddings(np_bbox, nx)  # (B*nx, np+1, d_dec)
        pred_bbox, pred_cls_logit = self.forward_decoder(tgt, xz, np)  # (B*nx, 1, 4), (B*nx, 1)
        pred_bbox = pred_bbox.view(B, nx, 4)  # (B, nx, 4)
        if pred_cls_logit is not None:
            pred_cls_logit = pred_cls_logit.view(B, nx)  # (B, nx)
        return pred_bbox, pred_cls_logit


def build_epft(cfg, train=True):
    event_embed = build_event_embed(cfg, train)
    patch_embed = build_patch_embed(cfg,
                                    patch_size=_vit_cfg[cfg.params.MODEL.ENCODER.TYPE]['patch_size'],
                                    in_chans=event_embed.dim,
                                    embed_dim=_vit_cfg[cfg.params.MODEL.ENCODER.TYPE]['embed_dim'])
    encoder = build_vitencoder(cfg)
    decoder = build_decoder(cfg)
    bbox_head = build_bbox_head(cfg, stride=_vit_cfg[encoder.arch]['patch_size'])
    if cfg.params.TRAIN.get('TRAIN_CLS', False):
        if cfg.params.MODEL.CLS_HEAD.TYPE == 'avg':
            cls_head = build_cls_head(cfg, dim=encoder.embed_dim)
        elif cfg.params.MODEL.CLS_HEAD.TYPE == 'hs':
            cls_head = build_cls_head(cfg, dim=decoder.d_model)
        else:
            raise ValueError(f"Invalid TRAIN_CLS_MODE: {cfg.params.MODEL.CLS_HEAD.TYPE}")
    else:
        cls_head = None
    
    model = EPFT(
        event_embed=event_embed,
        patch_embed=patch_embed,
        encoder=encoder,
        decoder=decoder,
        bbox_head=bbox_head,
        cls_head=cls_head,
        
        size_x=cfg.params.DATA.SEARCH.SIZE,
        size_z=cfg.params.DATA.TEMPLATE.SIZE,
        nz=cfg.params.DATA.TEMPLATE.NUMBER,
        np=cfg.params.MODEL.NP,
        np_sigma_factor=cfg.params.MODEL.NP_SIGMA_FACTOR,
        
        add_seg_id=cfg.params.MODEL.ADD_SEG_ID,
    )
    
    pretrained_keys = []
    if train:
        if cfg.params.TRAIN.get('TRAIN_CLS', False):
            if is_main_process():
                log.info("Loading pretrained EPFT weights")
            ext_info, _ = load_checkpoint(dir=cfg.params.TRAIN.PRETRAIN_CKP_DIR, net=model, ckp_id=cfg.params.TRAIN.PRETRAIN_CKP_ID)
            missing_keys = ext_info['missing_keys']
            pretrained_keys.extend([k for k in model.state_dict().keys() if k not in missing_keys])
        else:
            if cfg.params.MODEL.ENCODER.PRETRAIN:
                pretrained_model_url = _vit_cfg[encoder.arch]['url']
                if is_main_process():
                    log.info(f"Loading pretrained weights from pretrained MAE")
                    # only do download in the main process
                    state_dict = model_zoo.load_url(pretrained_model_url, map_location='cpu', progress=True)
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                state_dict = model_zoo.load_url(pretrained_model_url, map_location='cpu')
                state_dict = state_dict['model']
                
                # Load blocks weights
                missing_keys, _ = model.encoder.load_state_dict(state_dict, strict=False)
                assert missing_keys == [], f"Missing keys in the pretrained model: {missing_keys}"
                pretrained_keys.extend([f'encoder.{k}' for k in model.encoder.state_dict().keys()])
                
                # Load patch_embed weights
                if cfg.params.MODEL.PATCH_EMBED.TYPE == 'conv' and cfg.params.MODEL.ENCODER.BOOTSTRAP_PATCH_EMBED:
                    load_pretrained_conv(model, state_dict=state_dict, 
                                        in_chans=model.patch_embed.in_chans, 
                                        conv_name='patch_embed.proj')
                    pretrained_keys.extend([f'patch_embed.{k}' for k in list(model.patch_embed.state_dict().keys())])
                
                # Load pos_embed weights
                load_pretrained_pos_embed(model, state_dict, num_patches_search=model.Lx, num_template=model.nz, num_patches_template=model.Lz)
                pretrained_keys.append('x_inner_pe')
                if model.nz > 0:
                    pretrained_keys.append('z_inner_pe')
    
    return model, pretrained_keys
